"""Typed configuration for every stage, loadable from a single YAML file.

A YAML file has one optional section per dataclass in `ExperimentConfig`
(data, features, model, train, output, shap, optuna). Unknown keys raise an
error so that typos never pass silently.
"""
from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import yaml

TrueScoreName = Literal["ssp_from_true", "dseq_from_true", "dpos_from_true", "RF_phangorn_norm"]


@dataclass
class DataConfig:
    features_file: str = ""
    true_score_name: str = "dseq_from_true"

    # Train/test split is done on whole MSA groups (code1), never on rows.
    test_size: float = 0.2
    random_state: int = 42          # seed for the train/test split and taxa balancing

    # Fixed group sets (paths are relative to the directory you run from). Each file is a CSV
    # with a code1 column (e.g. a features file) or one code1 per line.
    # groups_file: use only these MSA groups (applied before balancing / filtering).
    # test_groups_file: these groups are the test set (test_size / random_state then ignored).
    groups_file: Optional[str] = None
    test_groups_file: Optional[str] = None

    # Validation MSAs are held out from the training MSAs (for early stopping / LR schedule).
    val_size: float = 0.2
    val_random_state: int = 42

    # Use only this fraction of the training MSAs (data-size saturation analysis).
    train_fraction: float = 1.0

    # Keep only rows of these aligners, e.g. [mafft] for a MAFFT-specific model (null = all).
    # Uses the file's `aligner` column when present, otherwise infers it from `code`.
    # Saved in the checkpoint and applied again at prediction time.
    aligners: Optional[list] = None

    deduplicated: bool = False
    empirical: bool = False         # empirical: no taxa balancing, only a min-MSAs threshold
    min_rows_per_code_after_dedup: int = 1
    number_of_msas_threshold_simulated: int = 1
    number_of_msas_threshold_empirical: int = 1


@dataclass
class FeatureConfig:
    # None -> every numeric column that is not a label / id / excluded column.
    # A list of names, or the name of a preset in constants.FEATURE_PRESETS (e.g. "small").
    include: Optional[Any] = None
    exclude: list = field(default_factory=list)
    remove_correlated: bool = False
    corr_threshold: float = 0.90

    # model2: rank / rank.  model1: standard / standard.  See data/scaling.py.
    scaler_features: Literal["standard", "rank", "zscore"] = "rank"
    scaler_labels: Literal["standard", "rank", "zscore"] = "rank"
    # Grouping for per-group label scaling. "msa": within each MSA group (code1).
    # "msa_aligner": within each MSA group AND aligner, so each aligner's alternatives
    # span the full 0..1 range (trains within-aligner ranking; predictions are then
    # comparable only among alternatives of the same aligner).
    label_rank_by: Literal["msa", "msa_aligner"] = "msa"


LossName = Literal[
    "mse",
    "custom_mse",                  # model2: MSE + MSE over the true top-k
    "mse_with_topk_rank_loss",
    "ranknet_loss",
    "hybrid_mse_ranknet_loss",
    "hybrid_mse_ranknet_dynamic",
    "kendall_loss",
    "listnet_loss",
    "approx_ndcg_loss",
    "hybrid_mse_approx_ndcg_loss",
    "weighted_ranknet_loss",
    "hybrid_weighted_ranknet_loss",
    "listnet_top",                 # top-focused ListNet (lower = better, temperature-sharpened)
    "hybrid_mse_listnet_top",      # alpha * MSE + (1 - alpha) * listnet_top
]


@dataclass
class ModelConfig:
    hidden_units: list = field(default_factory=lambda: [190, 180, 256])  # zeros are skipped
    dropout: float = 0.32
    # "batch" (as in TF), "layer" or "none". Prefer "layer" with train.per_aligner=true.
    norm: Literal["batch", "layer", "none"] = "batch"


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 64
    learning_rate: float = 2.2e-3
    l1: float = 0.0                  # L1 penalty on hidden-layer weights (0 = off)
    l2: float = 0.0                  # L2 penalty on hidden-layer weights (0 = off)

    loss_fn: LossName = "custom_mse"
    # Loss parameters (each loss uses the subset it needs, see training/losses.py).
    top_k: int = 8
    mse_weight: float = 1.0
    ranking_weight: float = 0.28
    alpha: float = 0.5
    beta: float = 0.2
    eps: float = 1e-6
    margin: float = 0.0
    topk_weight_decay: float = 0.3
    listnet_temperature: float = 0.05  # listnet_top: smaller = probability mass on fewer best MSAs

    # "per_msa": every batch comes from one MSA (model2). "random": shuffled rows (model1).
    # "population": every batch is a random sub-population of one MSA group's candidates
    #   (size drawn uniformly in [population_min, population_max]), like one generation of
    #   an evolutionary search; the true/reference MSA is never in a population.
    batch_generation: Literal["per_msa", "random", "population"] = "per_msa"
    repeats: int = 1                # build batches from each MSA this many times per epoch
    mixed_portion: float = 0.0       # fraction of each MSA's full batches moved to the mixed pool
    # Only rows from the same aligner share a batch ("true" MSA rows excluded).
    # per_msa: same MSA and same aligner.  random: same aligner, any MSA.
    per_aligner: bool = False
    only_intra_msa: bool = True      # False -> also train on mixed (cross-MSA) batches
    # population batching only
    population_min: int = 20         # smallest sub-population
    population_max: int = 0          # largest sub-population (0 = the whole group)
    population_repeats: int = 4      # sub-populations drawn per group (per aligner if per_aligner) per epoch
    population_rescale: bool = True  # re-scale features and labels within each sub-population, as at inference

    # Feedback from the validation set.
    early_stopping_patience: int = 5
    lr_patience: int = 3
    lr_factor: float = 0.5
    min_lr: float = 1e-6
    track_val_ranking: bool = True   # per-epoch per-MSA Spearman/Kendall on validation MSAs
    # What early stopping, best-epoch restore and ReduceLROnPlateau watch. The selection
    # metrics use the raw true score of real candidates (true MSA excluded).
    # *_rank_regret: candidates truly better than the pick (scale-free; every group weighs the same).
    early_stopping_metric: Literal["val_loss", "val_top1_regret", "val_top3_regret",
                                   "val_top1_rank_regret", "val_top3_rank_regret",
                                   "val_kendall", "val_spearman"] = "val_loss"
    # 0: validation top-k regret is measured on whole validation groups. N > 0: on
    # val_population_draws fixed random populations of N candidates per validation group,
    # re-scaled within each population (as a search would score them). With N > 0,
    # val_kendall / val_spearman are also measured within those populations.
    val_population_size: int = 0
    val_population_draws: int = 10
    # N > 0: after training, also report selection metrics on eval_population_draws random
    # populations of N candidates per validation and test group (other draws than the early-
    # stopping ones): val/test "pop_top{1,3}_regret", "pop_top{1,3}_hit_percentage",
    # "pop_kendall", "pop_spearman" (mean within-population rank correlation).
    eval_population_size: int = 0
    eval_population_draws: int = 50

    seed: Optional[int] = 42
    device: str = "cpu"              # "cpu", "cuda", "mps" or "auto"


@dataclass
class OutputConfig:
    out_dir: str = "dl_model_pytorch/out"
    run_id: str = "run0"
    verbose: bool = True

    save_model: bool = True
    save_predictions: bool = True
    save_plots: bool = True
    save_scaled_csv: bool = False      # rank-scaled train/test matrices
    save_features_csv: bool = False    # full preprocessed table (large)
    save_test_features: bool = True    # raw rows of the test MSAs (input for pick-best / subsampling)


@dataclass
class ShapConfig:
    enabled: bool = False
    sample_n: int = 1500          # test rows to explain
    background_n: int = 100       # background rows for the masker / expectation
    method: Literal["permutation", "gradient"] = "permutation"
    max_display: int = 40
    seed: int = 42


@dataclass
class OptunaConfig:
    n_trials: int = 50
    n_jobs: int = 1
    study_mode: Literal[
        "minimize_val_loss",
        "maximize_val_corr",
        "maximize_val_corr_and_top50",
        "maximize_val_kendall",
        "maximize_val_topk_corr",
        "minimize_val_top1_regret",
        "minimize_val_top4_regret",
        "maximize_val_top4_hit",
        "minimize_val_top3_regret",
        "minimize_val_pop_top1_regret",   # on populations of train.eval_population_size
        "minimize_val_pop_top3_regret",
        "minimize_val_pop_top1_rank_regret",
        "minimize_val_pop_top3_rank_regret",
        "maximize_val_pop_kendall",       # smoother and more reliable than the regrets
        "maximize_val_pop_spearman",
    ] = "minimize_val_loss"
    seed: int = 42
    tune_architecture: bool = True   # layers, dropout, lr, batch size, regularization
    tune_loss: bool = True           # top_k, ranking_weight
    epochs: Optional[int] = None     # override train.epochs during tuning
    evaluate_base: bool = True       # also score the config's own parameters (baseline.json)
    # Objective noise control. cv_folds >= 2: every trial is trained cv_folds times on a group
    # k-fold of the train + validation groups (test held out) and scored by the mean over folds.
    # seeds_per_trial > 1: every fold is also trained with that many seeds (seed, seed+1, ...).
    cv_folds: int = 0
    seeds_per_trial: int = 1
    prune: bool = True               # with cv_folds/seeds: stop trials whose running mean is below the median


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    shap: ShapConfig = field(default_factory=ShapConfig)
    optuna: OptunaConfig = field(default_factory=OptunaConfig)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, raw: dict) -> "ExperimentConfig":
        raw = raw or {}
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config sections: {sorted(unknown)}")
        kwargs = {}
        for f in fields(cls):
            section_cls = f.default_factory  # type: ignore[misc]
            kwargs[f.name] = _build_section(section_cls, raw.get(f.name) or {}, f.name)
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with open(path) as fh:
            return cls.from_dict(yaml.safe_load(fh))

    def to_dict(self) -> dict:
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    def replace(self, **sections: dict) -> "ExperimentConfig":
        """Copy with some fields changed, e.g. cfg.replace(train={"epochs": 5})."""
        updates = {}
        for name, values in sections.items():
            current = getattr(self, name)
            updates[name] = dataclasses.replace(current, **values)
        return dataclasses.replace(self, **updates)


def _build_section(section_cls, values: dict, name: str):
    allowed = {f.name for f in fields(section_cls)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in section '{name}': {sorted(unknown)}. Allowed: {sorted(allowed)}")
    obj = section_cls(**values)
    assert is_dataclass(obj)
    return obj
