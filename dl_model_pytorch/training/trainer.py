"""Training loop with validation feedback.

Each epoch the model is evaluated on held-out validation MSAs. That feedback
drives:
  * early stopping (patience = early_stopping_patience), restoring the best weights;
  * ReduceLROnPlateau (patience = lr_patience, factor = lr_factor, floor = min_lr);
  * optional per-MSA Spearman / Kendall tracking (track_val_ranking).
Which validation number drives this is train.early_stopping_metric: the loss
(default) or a selection / ranking metric (top-1 / top-3 regret, Kendall, Spearman).
Like Keras, the reported losses include the L1/L2 weight penalty.
"""
from __future__ import annotations

import copy
import logging
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from dl_model_pytorch.config.config import ModelConfig, TrainConfig
from dl_model_pytorch.data.dataset import Split
from dl_model_pytorch.evaluation.metrics import per_msa_correlations, selection_metrics
from dl_model_pytorch.training.batching import (PerMSABatchSampler, PopulationBatchSampler,
                                                RandomBatchSampler, group_chunks)
from dl_model_pytorch.training.losses import build_loss
from dl_model_pytorch.training.model import MLPRegressor

logger = logging.getLogger(__name__)


@dataclass
class TrainResult:
    model: MLPRegressor
    history: dict = field(default_factory=dict)   # per-epoch lists: loss, val_loss, lr, ...
    best_epoch: int = 0
    best_val_loss: float = float("nan")
    stopped_early: bool = False
    monitor: str = "val_loss"                     # what early stopping watched
    best_monitor_value: float = float("nan")      # its value at the best epoch


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def rank_pct(x: torch.Tensor) -> torch.Tensor:
    """(average rank - 1) / (n - 1) along dim 0, like rank_within_groups for a single group.
    Re-ranking already rank-scaled values gives the same result as ranking the raw values."""
    n = x.shape[0]
    if n < 2:
        return torch.zeros_like(x)
    squeeze = x.dim() == 1
    x2 = x[:, None] if squeeze else x
    out = torch.empty_like(x2)
    for c in range(0, x2.shape[1], 32):          # column chunks keep the n x n x d comparison small
        v = x2[:, c:c + 32]
        less = (v[None, :, :] < v[:, None, :]).sum(dim=1)
        equal = (v[None, :, :] == v[:, None, :]).sum(dim=1)
        out[:, c:c + 32] = (less + (equal + 1) / 2.0 - 1.0) / (n - 1)
    return out[:, 0] if squeeze else out


def zscore(x: torch.Tensor) -> torch.Tensor:
    """(x - mean) / std (ddof 0) along dim 0; constant columns become 0, like zscore_within_groups."""
    std = x.std(dim=0, unbiased=False)
    z = (x - x.mean(dim=0)) / torch.where(std > 0, std, torch.ones_like(std))
    return torch.where(std > 0, z, torch.zeros_like(z))


def _rescale(x: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "rank":
        return rank_pct(x)
    if kind == "zscore":
        return zscore(x)
    return x            # "standard": global scaling / raw labels, nothing to redo per population


# monitor name -> (metric key, sign); the trainer minimises sign * value
_MONITORS = {
    "val_loss": ("val_loss", 1.0),
    "val_top1_regret": ("val_top1_regret", 1.0),
    "val_top3_regret": ("val_top3_regret", 1.0),
    "val_top1_rank_regret": ("val_top1_rank_regret", 1.0),
    "val_top3_rank_regret": ("val_top3_rank_regret", 1.0),
    "val_kendall": ("val_kendall", -1.0),
    "val_spearman": ("val_spearman", -1.0),
}


def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Trainer:
    def __init__(self, train_cfg: TrainConfig, model_cfg: ModelConfig, verbose: bool = True,
                 feature_scaler: str = "rank", label_scaler: str = "rank"):
        self.cfg = train_cfg
        self.model_cfg = model_cfg
        self.verbose = verbose
        # how features / labels were scaled per MSA; used to re-scale population batches
        self.feature_scaler = feature_scaler
        self.label_scaler = label_scaler
        self._rescale_batches = (train_cfg.batch_generation == "population" and train_cfg.population_rescale)
        self.device = resolve_device(train_cfg.device)
        self.loss_fn = build_loss(train_cfg)

    # ------------------------------------------------------------------ public
    def fit(self, train: Split, val: Split) -> TrainResult:
        cfg = self.cfg
        set_seed(cfg.seed)
        model = MLPRegressor(train.X.shape[1], self.model_cfg.hidden_units, self.model_cfg.dropout,
                             norm=self.model_cfg.norm).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-7)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=cfg.lr_factor, patience=cfg.lr_patience,
            threshold=1e-4, threshold_mode="abs", min_lr=cfg.min_lr)

        X_tr, y_tr = self._tensors(train)
        X_val, y_val = self._tensors(val)
        train_batches = self._train_sampler(train)
        val_batches = self._eval_batches(val)

        history: dict[str, list] = {"loss": [], "val_loss": [], "lr": []}
        monitor = cfg.early_stopping_metric
        if monitor not in _MONITORS:
            raise ValueError(f"Unknown early_stopping_metric '{monitor}', expected one of {list(_MONITORS)}")
        key, sign = _MONITORS[monitor]
        cand = val.aligners != "true" if val.aligners is not None else np.ones(len(val), dtype=bool)
        track_selection = val.y_raw is not None and bool(np.isfinite(val.y_raw[cand]).any())
        if "regret" in monitor and not track_selection:
            raise ValueError(f"early_stopping_metric={monitor} needs raw labels on the validation split")
        val_pops = self._val_populations(val, cand) if track_selection and cfg.val_population_size > 0 else None
        best_score, best_loss, best_state, best_epoch, wait = float("inf"), float("nan"), None, 0, 0
        stopped_early = False

        for epoch in range(1, cfg.epochs + 1):
            t0 = time.time()
            train_loss = self._train_epoch(model, optimizer, X_tr, y_tr, train_batches, epoch)
            val_loss = self.evaluate_loss(model, X_val, y_val, val_batches)
            lr = optimizer.param_groups[0]["lr"]
            history["loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["lr"].append(lr)

            msg = f"epoch {epoch:3d}/{cfg.epochs}  loss={train_loss:.5f}  val_loss={val_loss:.5f}  lr={lr:.2e}"
            current = {"val_loss": val_loss}
            if cfg.track_val_ranking or monitor in ("val_kendall", "val_spearman") or track_selection:
                val_pred = model.predict(X_val)
            if cfg.track_val_ranking or monitor in ("val_kendall", "val_spearman"):
                if val_pops is not None and monitor in ("val_kendall", "val_spearman"):
                    # rank correlations are scale-free: raw labels of each population suffice
                    pop_ids, X_pop, y_pop = val_pops
                    rank = per_msa_correlations(pop_ids, y_pop, model.predict(X_pop), top_k=cfg.top_k)
                else:
                    rank = per_msa_correlations(val.groups, val.y, val_pred, top_k=cfg.top_k)
                for k in ("avg_per_msa_spearman", "avg_per_msa_kendall"):
                    name = f"val_{k.removeprefix('avg_per_msa_')}"
                    history.setdefault(name, []).append(rank[k])
                    current[name] = rank[k]
                msg += f"  val_spearman={rank['avg_per_msa_spearman']:.4f}  val_kendall={rank['avg_per_msa_kendall']:.4f}"
            if track_selection:
                if val_pops is None:
                    sel = selection_metrics(val.groups[cand], val.y_raw[cand], val_pred[cand], ks=(1, 3))
                else:
                    pop_ids, X_pop, y_pop = val_pops
                    sel = selection_metrics(pop_ids, y_pop, model.predict(X_pop), ks=(1, 3))
                for k in ("top1_regret", "top3_regret", "top1_rank_regret", "top3_rank_regret",
                          "top1_hit_percentage"):
                    history.setdefault(f"val_{k}", []).append(sel[k])
                    current[f"val_{k}"] = sel[k]
                msg += (f"  val_top1_regret={sel['top1_regret']:.5f}  val_top3_regret={sel['top3_regret']:.5f}"
                        f"  val_top1_rank_regret={sel['top1_rank_regret']:.3f}"
                        f"  val_top3_rank_regret={sel['top3_rank_regret']:.3f}")
            if self.verbose:
                logger.info("%s  (%.1fs)", msg, time.time() - t0)

            if not np.isfinite(val_loss):
                raise FloatingPointError(f"Non-finite validation loss at epoch {epoch}")
            score = sign * current[key]
            if score < best_score - (1e-12 if key == "val_loss" else 0.0):
                best_score, best_loss, best_epoch, wait = score, val_loss, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                wait += 1
                if wait >= cfg.early_stopping_patience:
                    stopped_early = True
                    if self.verbose:
                        logger.info("Early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
                    break
            scheduler.step(score)

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        if self.verbose and monitor != "val_loss":
            logger.info("Best epoch %d by %s = %.5f", best_epoch, monitor, sign * best_score)
        return TrainResult(model=model, history=history, best_epoch=best_epoch,
                           best_val_loss=best_loss, stopped_early=stopped_early,
                           monitor=monitor, best_monitor_value=sign * best_score)

    @torch.no_grad()
    def evaluate_loss(self, model: MLPRegressor, X: torch.Tensor, y: torch.Tensor, batches) -> float:
        """Size-weighted mean loss over fixed batches (plus the weight penalty, as in Keras)."""
        model.eval()
        total, n = 0.0, 0
        for idx in batches:
            Xb, yb = self._batch(X, y, idx)
            loss = self.loss_fn(model(Xb), yb)
            total += float(loss) * len(idx)
            n += len(idx)
        penalty = float(model.weight_penalty(self.cfg.l1, self.cfg.l2))
        return total / max(n, 1) + penalty

    def split_loss(self, model: MLPRegressor, split: Split) -> float:
        """Loss over every row of a split (e.g. the test set), in per-MSA chunks for per_msa training."""
        X, y = self._tensors(split)
        if self.cfg.batch_generation == "population":   # every candidate of a group as one population
            batches = self._eval_batches(split, whole_groups=True)
        elif self.cfg.batch_generation == "per_msa":
            batches = group_chunks(split.groups, self.cfg.batch_size)
        else:
            batches = list(RandomBatchSampler(len(split), self.cfg.batch_size, shuffle=False))
        return self.evaluate_loss(model, X, y, batches)

    # ------------------------------------------------------------------ internals
    def _tensors(self, split: Split) -> tuple[torch.Tensor, torch.Tensor]:
        X = torch.as_tensor(split.X, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(split.y, dtype=torch.float32, device=self.device)
        return X, y

    def population_metrics(self, model, split: Split, size: int, draws: int, seed_offset: int = 3) -> dict:
        """Selection metrics (k = 1, 3) on `draws` random populations of `size` candidates per group
        of `split`, each re-scaled within the population; keys prefixed with "pop_"."""
        if split.y_raw is None or len(split) == 0:
            return {}
        cand = split.aligners != "true" if split.aligners is not None else np.ones(len(split), dtype=bool)
        if not np.isfinite(split.y_raw[cand]).any():
            return {}
        pop_ids, X_pop, y_pop = self._val_populations(split, cand, size, draws, seed_offset)
        pred = model.predict(X_pop)
        sel = selection_metrics(pop_ids, y_pop, pred, ks=(1, 3))
        rank = per_msa_correlations(pop_ids, y_pop, pred, top_k=self.cfg.top_k)
        sel["kendall"], sel["spearman"] = rank["avg_per_msa_kendall"], rank["avg_per_msa_spearman"]
        return {f"pop_{k}": v for k, v in sel.items()} | {"pop_size": size, "pop_draws": draws}

    def _val_populations(self, val: Split, cand: np.ndarray, n: int | None = None, draws: int | None = None,
                         seed_offset: int = 2):
        """Fixed populations of n (default val_population_size) candidates per group, scaled within
        each population: (population ids, scaled features, raw labels), concatenated."""
        cfg = self.cfg
        n = n or cfg.val_population_size
        draws = draws or cfg.val_population_draws
        sampler = PopulationBatchSampler(
            val.groups, min_size=n, max_size=n, repeats=draws, aligners=val.aligners,
            per_aligner=cfg.per_aligner, fixed=True, seed=None if cfg.seed is None else cfg.seed + seed_offset)
        ids, xs, ys = [], [], []
        for i, idx in enumerate(sampler._batches):
            idx = idx[cand[idx] & np.isfinite(val.y_raw[idx])]
            if len(idx) < 2:
                continue
            x = torch.as_tensor(val.X[idx], dtype=torch.float64)
            xs.append(_rescale(x, self.feature_scaler).numpy().astype(np.float32))
            ys.append(val.y_raw[idx])
            ids.append(np.full(len(idx), i))
        if self.verbose:
            logger.info("Validation selection metrics on %d populations of <= %d candidates", len(xs), n)
        return np.concatenate(ids), np.concatenate(xs), np.concatenate(ys)

    def _batch(self, X: torch.Tensor, y: torch.Tensor, idx) -> tuple[torch.Tensor, torch.Tensor]:
        idx_t = torch.as_tensor(idx, device=self.device)
        Xb, yb = X[idx_t], y[idx_t]
        if self._rescale_batches:
            Xb, yb = _rescale(Xb, self.feature_scaler), _rescale(yb, self.label_scaler)
        return Xb, yb

    def _population_sampler(self, split: Split, fixed: bool, seed, whole_groups: bool = False):
        cfg = self.cfg
        return PopulationBatchSampler(
            split.groups, min_size=10 ** 9 if whole_groups else cfg.population_min,
            max_size=0 if whole_groups else cfg.population_max,
            repeats=1 if whole_groups else cfg.population_repeats,
            aligners=split.aligners, per_aligner=cfg.per_aligner, fixed=fixed, seed=seed)

    def _train_sampler(self, split: Split):
        cfg = self.cfg
        if cfg.batch_generation == "population":
            return self._population_sampler(split, fixed=False, seed=cfg.seed)
        if cfg.batch_generation == "per_msa":
            return PerMSABatchSampler(
                split.groups, cfg.batch_size, aligners=split.aligners, repeats=cfg.repeats,
                mixed_portion=cfg.mixed_portion, per_aligner=cfg.per_aligner,
                only_intra_msa=cfg.only_intra_msa, seed=cfg.seed)
        if cfg.batch_generation == "random":
            return RandomBatchSampler(len(split), cfg.batch_size, shuffle=True, seed=cfg.seed,
                                      aligners=split.aligners, per_aligner=cfg.per_aligner)
        raise ValueError(f"Unknown batch_generation '{cfg.batch_generation}'")

    def _eval_batches(self, split: Split, whole_groups: bool = False) -> list[np.ndarray]:
        """Validation/test batches are built the same way as training batches, but fixed."""
        cfg = self.cfg
        if cfg.batch_generation == "population":
            seed = None if cfg.seed is None else cfg.seed + 1
            return list(self._population_sampler(split, fixed=True, seed=seed, whole_groups=whole_groups)._batches)
        if cfg.batch_generation == "per_msa":
            try:
                sampler = PerMSABatchSampler(
                    split.groups, cfg.batch_size, aligners=split.aligners, repeats=1,
                    mixed_portion=cfg.mixed_portion, per_aligner=cfg.per_aligner,
                    only_intra_msa=cfg.only_intra_msa, fixed=True,
                    seed=None if cfg.seed is None else cfg.seed + 1)
                return list(sampler._batches)
            except ValueError:   # every group is small: fall back to per-MSA chunks
                return group_chunks(split.groups, cfg.batch_size)
        return list(RandomBatchSampler(len(split), cfg.batch_size, shuffle=False,
                                       aligners=split.aligners, per_aligner=cfg.per_aligner))

    def _progress(self, sampler, epoch: int):
        """Within-epoch progress bar (tqdm) when verbose; plain iteration otherwise."""
        if not self.verbose:
            return sampler
        try:
            from tqdm.auto import tqdm
        except ImportError:
            return sampler
        return tqdm(sampler, total=len(sampler), desc=f"epoch {epoch}/{self.cfg.epochs}",
                    unit="batch", leave=False, mininterval=0.5)

    def _train_epoch(self, model, optimizer, X, y, sampler, epoch: int = 0) -> float:
        model.train()
        total, n = 0.0, 0
        for idx in self._progress(sampler, epoch):
            if len(idx) < 2:   # BatchNorm needs at least two rows in training mode
                continue
            Xb, yb = self._batch(X, y, idx)
            loss = self.loss_fn(model(Xb), yb) + model.weight_penalty(self.cfg.l1, self.cfg.l2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
            n += len(idx)
        return total / max(n, 1)
