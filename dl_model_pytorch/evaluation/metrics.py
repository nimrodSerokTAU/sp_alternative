"""Prediction quality metrics, global and per MSA group.

Convention: smaller true score / smaller prediction = better MSA.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr


def _safe_corr(fn, a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.unique(a).size < 2 or np.unique(b).size < 2:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(fn(a, b)[0])


def _mean(values: list) -> float:
    vals = [v for v in values if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _median(values: list) -> float:
    vals = [v for v in values if np.isfinite(v)]
    return float(np.median(vals)) if vals else float("nan")


def per_msa_correlations(groups, y_true, y_pred, top_k: int = 8, with_kendall: bool = True) -> dict:
    """Average correlations computed inside each MSA group.

    avg_per_msa_topk_corr uses the top_k rows with the smallest *predictions*.
    """
    df = pd.DataFrame({"g": np.asarray(groups), "t": np.asarray(y_true, dtype=float),
                       "p": np.asarray(y_pred, dtype=float)})
    pear, topk, spear, kend = [], [], [], []
    for _, g in df.groupby("g", sort=False):
        t, p = g["t"].to_numpy(), g["p"].to_numpy()
        pear.append(_safe_corr(pearsonr, t, p))
        spear.append(_safe_corr(spearmanr, t, p))
        if with_kendall:
            kend.append(_safe_corr(kendalltau, t, p))
        best = np.argsort(p, kind="stable")[:top_k]
        topk.append(_safe_corr(pearsonr, t[best], p[best]))
    out = {
        "avg_per_msa_corr": _mean(pear),
        "median_per_msa_corr": _median(pear),
        "avg_per_msa_topk_corr": _mean(topk),
        "avg_per_msa_spearman": _mean(spear),
    }
    if with_kendall:
        out["avg_per_msa_kendall"] = _mean(kend)
    return out


def top_n_hit_rate(groups, y_true, y_pred, top_n: int = 50) -> float:
    """% of MSA groups where the row with the best prediction is among the top_n by true score."""
    df = pd.DataFrame({"g": np.asarray(groups), "t": np.asarray(y_true, dtype=float),
                       "p": np.asarray(y_pred, dtype=float)})
    hits = []
    for _, g in df.groupby("g", sort=False):
        chosen_true = g["t"].to_numpy()[np.argmin(g["p"].to_numpy())]
        rank = 1 + int((g["t"] < chosen_true).sum())   # best rank among ties
        hits.append(rank <= min(top_n, len(g)))
    return float(100.0 * np.mean(hits)) if hits else 0.0


def within_aligner_metrics(groups, y_true, y_pred, aligners) -> dict:
    """Ranking quality among the alternatives of one aligner inside each MSA group.

    Overall per-MSA correlations can look high just because the model separates
    aligners (e.g. BAli-Phy alternatives are much closer to the true MSA). These
    metrics show how well it orders alternatives *of the same aligner*.
    """
    df = pd.DataFrame({"g": np.asarray(groups), "t": np.asarray(y_true, dtype=float),
                       "p": np.asarray(y_pred, dtype=float), "a": np.asarray(aligners)})
    out, spearmans = {}, []
    for aligner in sorted(a for a in df["a"].unique() if a != "true"):
        sub = df[df["a"] == aligner]
        rho = per_msa_correlations(sub["g"], sub["t"], sub["p"], with_kendall=False)["avg_per_msa_spearman"]
        out[f"within_{aligner}_spearman"] = rho
        out[f"within_{aligner}_top1_percentage"] = top_n_hit_rate(sub["g"], sub["t"], sub["p"], top_n=1)
        spearmans.append(rho)
    out["within_aligner_spearman"] = _mean(spearmans)
    return out


def selection_metrics(groups, y_raw, y_pred, ks=(1, 3, 4, 10)) -> dict:
    """How good is choosing the k best-predicted MSAs of each group, on the raw (unscaled) true score?

    top{k}_hit_percentage : % of groups where the model's top-k contains a truly best MSA (ties count)
    top{k}_regret         : mean over groups of (best true score in the model's top-k - best true score)
    top{k}_mean_score     : mean over groups of the best true score in the model's top-k
    Scale-free versions (every group weighs the same, whatever its spread of true scores):
    top{k}_rank_regret     : mean number of candidates truly better than the best of the top-k (0 = hit)
    top{k}_rank_regret_pct : the same divided by (group size - 1): 0 = best, 1 = worst candidate
    top{k}_norm_regret     : regret / (median - best true score of the group), i.e. in units of
                             the group's typical gap to its best (0 when the median is the best)
    Pass only real candidates (exclude the true/reference MSA).
    """
    df = pd.DataFrame({"g": np.asarray(groups), "t": np.asarray(y_raw, dtype=float),
                       "p": np.asarray(y_pred, dtype=float)})
    df = df[np.isfinite(df["t"])]
    if df.empty:
        return {}
    df = df.sort_values(["g", "p"], kind="stable")
    df["pos"] = df.groupby("g", sort=False).cumcount()
    best = df.groupby("g", sort=False)["t"].min()
    gap = df.groupby("g", sort=False)["t"].median() - best
    size = df.groupby("g", sort=False).size()
    out = {}
    for k in ks:
        got = df[df["pos"] < k].groupby("g", sort=False)["t"].min()
        better = rank_regret(df["g"], df["t"], got)
        out[f"top{k}_hit_percentage"] = float(100.0 * (got == best).mean())
        out[f"top{k}_regret"] = float((got - best).mean())
        out[f"top{k}_mean_score"] = float(got.mean())
        out[f"top{k}_rank_regret"] = float(better.mean())
        out[f"top{k}_rank_regret_pct"] = float((better / (size - 1).clip(lower=1)).mean())
        out[f"top{k}_norm_regret"] = float(normalized_regret(got - best, gap).mean())
    return out


def rank_regret(groups, true_scores, picked: pd.Series) -> pd.Series:
    """Per group: how many candidates have a strictly better (lower) true score than `picked`
    (a Series indexed by group). Ties with the pick do not count, so a hit is 0."""
    d = pd.DataFrame({"g": np.asarray(groups), "t": np.asarray(true_scores, dtype=float)})
    d["pick"] = d["g"].map(picked)
    return (d["t"] < d["pick"]).groupby(d["g"], sort=False).sum().reindex(picked.index).astype(float)


def normalized_regret(regret: pd.Series, gap: pd.Series) -> pd.Series:
    """regret / (median - best); 0 where the group has no gap (median == best)."""
    gap = gap.reindex(regret.index)
    return (regret / gap.where(gap > 0)).fillna(0.0)


def evaluate_predictions(groups, y_true, y_pred, top_k: int = 8, aligners=None, y_raw=None) -> dict:
    """Metrics on the scaled labels; with `aligners`, the true/reference MSA ("true") is excluded
    from the hit rates and selection metrics (it is never a real candidate). With `y_raw`,
    selection metrics on the unscaled score are added."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    groups = np.asarray(groups)
    cand = np.ones(len(y_true), dtype=bool) if aligners is None else (np.asarray(aligners) != "true")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r, p = pearsonr(y_true, y_pred) if np.unique(y_true).size > 1 else (np.nan, np.nan)
    out = {
        "mse": float(np.mean((y_true - y_pred) ** 2)),
        "pearson_r": float(r),
        "pearson_p": float(p),
        **per_msa_correlations(groups, y_true, y_pred, top_k=top_k),
        "top1_percentage": top_n_hit_rate(groups[cand], y_true[cand], y_pred[cand], top_n=1),
        "top50_percentage": top_n_hit_rate(groups[cand], y_true[cand], y_pred[cand], top_n=50),
    }
    if y_raw is not None:
        out.update(selection_metrics(groups[cand], np.asarray(y_raw, dtype=float)[cand], y_pred[cand]))
    if aligners is not None:
        out.update(within_aligner_metrics(groups, y_true, y_pred, aligners))
    return out
