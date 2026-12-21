"""Regression and learning-to-rank losses. All take (pred, target) as 1-D tensors.

Convention: a smaller target is better (distance from the true MSA), so the
"top-k" items are the k smallest targets.
"""
from __future__ import annotations

from functools import partial
from typing import Callable

import torch
import torch.nn.functional as F

from dl_model_pytorch.config.config import TrainConfig

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


# ----------------------------------------------------------------- building blocks
def _mse(pred, target):
    return torch.mean((pred - target) ** 2)


def _topk_mse(pred, target, top_k: int):
    """MSE restricted to the rows with the k smallest targets."""
    k = min(int(top_k), target.numel())
    idx = torch.topk(target, k, largest=False).indices
    return torch.mean((pred[idx] - target[idx]) ** 2)


def _pairwise_diffs(pred, target):
    return target[:, None] - target[None, :], pred[:, None] - pred[None, :]


def _topk_hinge(pred, target, top_k: int, margin: float):
    """Push predictions of the true top-k below those of all other rows by `margin`."""
    n = target.numel()
    k = min(int(top_k), n)
    topk_idx = torch.topk(target, k, largest=False).indices
    loss = F.relu(margin + pred[topk_idx][:, None] - pred[None, :])
    non_topk = torch.ones(n, device=pred.device)
    non_topk[topk_idx] = 0.0
    return torch.mean(loss * non_topk[None, :])


def _ranknet(pred, target, margin: float, eps: float):
    """P(i ranked before j) = sigmoid(pred_j - pred_i - margin); target S = [y_i < y_j].

    Note: the TF version used sigmoid(pred_i - pred_j), which rewarded the reverse
    order (higher prediction for better MSAs). That is fixed here.
    """
    diff_true, diff_pred = _pairwise_diffs(pred, target)
    s = (diff_true < 0).float()
    p = torch.sigmoid(-diff_pred - margin)
    return torch.mean(-(s * torch.log(p + eps) + (1 - s) * torch.log(1 - p + eps)))


def _approx_ndcg(pred, target, eps: float):
    """Differentiable NDCG where lower target = better and lower prediction = ranked higher.

    The TF original used gain 2**target - 1 and ranked the highest prediction first, which
    concentrated the NDCG emphasis on the *worst* MSAs (largest dseq). Here the relevance is
    target.max() - target (best MSA = highest gain) and the soft rank puts the lowest
    prediction first, so the position discount focuses on the best MSAs.
    """
    diff_pred = pred[:, None] - pred[None, :]
    soft_rank = torch.sigmoid(diff_pred).sum(dim=-1) + 0.5          # ~1 for the lowest prediction
    relevance = target.max() - target
    gains = torch.pow(2.0, relevance) - 1.0
    dcg = torch.sum(gains / torch.log2(1.0 + soft_rank))
    ideal = torch.pow(2.0, torch.sort(relevance, descending=True).values) - 1.0
    positions = torch.arange(1, target.numel() + 1, device=pred.device, dtype=pred.dtype)
    idcg = torch.sum(ideal / torch.log2(1.0 + positions))
    return 1.0 - dcg / (idcg + eps)


def _rank_weights(target, decay: float):
    ranks = torch.argsort(torch.argsort(target)).float()   # 0 = best (smallest target)
    item_w = torch.exp(-decay * ranks)
    return (item_w[:, None] + item_w[None, :]) / 2.0


def _weighted_ranknet(pred, target, decay: float, eps: float):
    diff_true, diff_pred = _pairwise_diffs(pred, target)
    s = (diff_true < 0).float()
    p = torch.sigmoid(-diff_pred)
    w = _rank_weights(target, decay)
    loss = -w * (s * torch.log(p + eps) + (1 - s) * torch.log(1 - p + eps))
    return loss.sum() / (w.sum() + eps)


# ----------------------------------------------------------------- losses
def mse(pred, target):
    return _mse(pred, target)


def custom_mse(pred, target, top_k: int, mse_weight: float, ranking_weight: float):
    """model2 loss: mse_weight * MSE + ranking_weight * MSE on the true top-k."""
    return mse_weight * _mse(pred, target) + ranking_weight * _topk_mse(pred, target, top_k)


def mse_with_topk_rank_loss(pred, target, top_k: int, ranking_weight: float, margin: float):
    return _mse(pred, target) + ranking_weight * _topk_hinge(pred, target, top_k, margin)


def ranknet_loss(pred, target, margin: float, eps: float):
    return _ranknet(pred, target, margin, eps)


def hybrid_mse_ranknet_loss(pred, target, alpha: float, margin: float, eps: float):
    return alpha * _mse(pred, target) + (1 - alpha) * _ranknet(pred, target, margin, eps)


def hybrid_mse_ranknet_dynamic(pred, target, alpha: float, margin: float, eps: float):
    m = _mse(pred, target)
    r = _ranknet(pred, target, margin, eps)
    ratio = (r / (m + eps)).detach()
    a = torch.clamp(alpha / (1.0 + ratio), 0.9, 0.995)
    return a * m + (1 - a) * r


def kendall_loss(pred, target):
    diff_true, diff_pred = _pairwise_diffs(pred, target)
    return 1.0 - torch.mean(torch.sign(diff_true) * torch.tanh(diff_pred))


def listnet_loss(pred, target):
    """ListNet top-one cross-entropy with lower target = better.

    The TF original used softmax(target), putting most probability on the worst MSAs (largest
    dseq). Negating both sides keeps predictions on the label scale while the "top-one"
    probability now belongs to the best (smallest) MSAs.
    """
    return -torch.sum(torch.softmax(-target, dim=-1) * torch.log(torch.softmax(-pred, dim=-1) + 1e-10))


def approx_ndcg_loss(pred, target, eps: float):
    return _approx_ndcg(pred, target, eps)


def hybrid_mse_approx_ndcg_loss(pred, target, alpha: float, eps: float):
    return alpha * _mse(pred, target) + (1 - alpha) * _approx_ndcg(pred, target, eps)


def weighted_ranknet_loss(pred, target, topk_weight_decay: float, eps: float):
    return _weighted_ranknet(pred, target, topk_weight_decay, eps)


def hybrid_weighted_ranknet_loss(pred, target, topk_weight_decay: float, alpha: float, beta: float,
                                 margin: float, eps: float):
    pairwise = _weighted_ranknet(pred, target, topk_weight_decay, eps)
    best = (target == target.min()).float()
    best_class = -torch.mean(best * torch.log(torch.sigmoid(-pred) + eps))
    margin_loss = torch.mean((1 - best) * F.relu(margin - (pred - pred.min())))
    return pairwise + alpha * best_class + beta * margin_loss


def listnet_top(pred, target, listnet_temperature: float):
    """Top-focused ListNet for selection (lower target = better).

    Cross-entropy between the "which MSA is best" distributions softmax(-target / T) and
    softmax(-pred / T). With a small temperature T almost all true probability sits on the
    few best MSAs of the batch, so the loss is driven by putting them first; the order among
    poor MSAs barely matters. Use with single-group batches (per_msa or population).
    """
    t = listnet_temperature
    true_p = torch.softmax(-target / t, dim=-1)
    return -torch.sum(true_p * torch.log_softmax(-pred / t, dim=-1))


def hybrid_mse_listnet_top(pred, target, alpha: float, listnet_temperature: float):
    return alpha * _mse(pred, target) + (1 - alpha) * listnet_top(pred, target, listnet_temperature)


# ----------------------------------------------------------------- factory
_PARAMS = {
    "mse": (),
    "custom_mse": ("top_k", "mse_weight", "ranking_weight"),
    "mse_with_topk_rank_loss": ("top_k", "ranking_weight", "margin"),
    "ranknet_loss": ("margin", "eps"),
    "hybrid_mse_ranknet_loss": ("alpha", "margin", "eps"),
    "hybrid_mse_ranknet_dynamic": ("alpha", "margin", "eps"),
    "kendall_loss": (),
    "listnet_loss": (),
    "approx_ndcg_loss": ("eps",),
    "hybrid_mse_approx_ndcg_loss": ("alpha", "eps"),
    "weighted_ranknet_loss": ("topk_weight_decay", "eps"),
    "hybrid_weighted_ranknet_loss": ("topk_weight_decay", "alpha", "beta", "margin", "eps"),
    "listnet_top": ("listnet_temperature",),
    "hybrid_mse_listnet_top": ("alpha", "listnet_temperature"),
}
LOSS_NAMES = tuple(_PARAMS)


def loss_params(cfg: TrainConfig) -> dict:
    """The TrainConfig fields the configured loss actually uses."""
    if cfg.loss_fn not in _PARAMS:
        raise ValueError(f"Unknown loss_fn '{cfg.loss_fn}'. Options: {LOSS_NAMES}")
    return {p: getattr(cfg, p) for p in _PARAMS[cfg.loss_fn]}


def build_loss(cfg: TrainConfig) -> LossFn:
    fn = globals()[cfg.loss_fn]
    return partial(fn, **loss_params(cfg))
