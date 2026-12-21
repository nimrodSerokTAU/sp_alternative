"""Selection quality on random candidate populations (simulated evolutionary-search generations).

For every population size N and every draw, each MSA group's real candidates (the
true/reference MSA excluded) are subsampled to N rows. That sub-population is what a
search would hand to the model: features are rank/z-scaled *within the population*
(Predictor does this per code1, and each population gets its own code1), the model
scores it, and each selector keeps its top k. Nothing about the population is assumed
to be known in advance (no default MSA).

Per selection the result records:
  hit    : the top k contains a best MSA of the population (ties count)
  regret : best true score in the top k - best true score in the population (0 = perfect)
  picked : best true score in the top k
Selectors: each model, "oracle" (always 0 regret), "random" (k random candidates) and,
optionally, single feature columns (e.g. the SoP score, higher = better).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from dl_model_pytorch.config.constants import ALIGNER_COL, CODE_COL, GROUP_COL
from dl_model_pytorch.evaluation.metrics import normalized_regret, rank_regret

logger = logging.getLogger(__name__)
POP_COL = "_population"


def RankEnsemble(members: list):
    """Several models as one selector (mean within-population rank); see EnsemblePredictor."""
    from dl_model_pytorch.pipeline.predictor import EnsemblePredictor
    return EnsemblePredictor(members)


def elite_pool(df: pd.DataFrame, target: str, fraction: float, min_keep: int = 2) -> pd.DataFrame:
    """The best ceil(fraction * n) rows (at least min_keep) of every group by true score (lower = better)."""
    parts = []
    for _, rows in df.groupby(GROUP_COL, sort=False):
        keep = max(int(np.ceil(fraction * len(rows))), min(min_keep, len(rows)))
        parts.append(rows.sort_values(target, kind="stable").head(keep).sort_index())
    return pd.concat(parts).reset_index(drop=True)


def sample_populations(df: pd.DataFrame, size: int, draw: int, rng: np.random.Generator) -> pd.DataFrame:
    """One population per MSA group: min(size, n) random candidates, keyed `<code1>#<draw>`."""
    parts = []
    for g, rows in df.groupby(GROUP_COL, sort=False):
        n = len(rows)
        take = rows if n <= size else rows.iloc[np.sort(rng.choice(n, size, replace=False))]
        parts.append(take.assign(**{POP_COL: f"{g}#{draw}"}))
    return pd.concat(parts, ignore_index=True)


def _topk_records(pop: pd.DataFrame, score: np.ndarray, target: str, ks, selector: str,
                  lower_is_better: bool = True) -> list[dict]:
    d = pd.DataFrame({"pop": pop[POP_COL].to_numpy(), "g": pop[GROUP_COL].to_numpy(),
                      "t": pop[target].to_numpy(dtype=float),
                      "s": score if lower_is_better else -np.asarray(score, dtype=float)})
    d = d.sort_values(["pop", "s"], kind="stable")
    d["pos"] = d.groupby("pop", sort=False).cumcount()
    best = d.groupby("pop", sort=False)["t"].min()
    gap = d.groupby("pop", sort=False)["t"].median() - best
    size = d.groupby("pop", sort=False).size()
    group = d.groupby("pop", sort=False)["g"].first()
    out = []
    for k in ks:
        got = d[d["pos"] < k].groupby("pop", sort=False)["t"].min()
        better = rank_regret(d["pop"], d["t"], got)
        norm = normalized_regret(got - best, gap)
        out.extend({"selector": selector, "k": k, "population": p, "group": group[p], "n": int(size[p]),
                    "picked": float(got[p]), "best": float(best[p]), "regret": float(got[p] - best[p]),
                    "hit": bool(got[p] == best[p]), "rank_regret": float(better[p]),
                    "rank_regret_pct": float(better[p] / max(int(size[p]) - 1, 1)),
                    "norm_regret": float(norm[p])} for p in got.index)
    return out


def evaluate_populations(predictors: dict, df: pd.DataFrame, target: str, sizes, draws: int = 20,
                         ks=(1, 3), seed: int = 0, feature_selectors: dict | None = None,
                         elite_fraction: float = 1.0) -> pd.DataFrame:
    """Per-population records for every selector. `predictors` maps a name to a Predictor;
    `feature_selectors` maps a column name to "max" or "min" (which end is better).
    elite_fraction < 1: populations are drawn only from the best ceil(fraction * n) candidates of
    each group by true score (at least the largest population size), mimicking later generations
    of a search whose candidates are already good and close to each other."""
    if ALIGNER_COL in df.columns:
        df = df[df[ALIGNER_COL] != "true"]
    df = df.dropna(subset=[target]).reset_index(drop=True)
    if elite_fraction < 1.0:
        df = elite_pool(df, target, elite_fraction, min_keep=max(sizes))
    feature_selectors = feature_selectors or {}
    rng = np.random.default_rng(seed)
    records = []
    for size in sizes:
        for draw in range(draws):
            start = len(records)
            pop = sample_populations(df, size, draw, rng)
            # the population id becomes the group, so per-MSA scaling happens within the population
            as_groups = pop.drop(columns=[GROUP_COL]).rename(columns={POP_COL: GROUP_COL})
            for name, predictor in predictors.items():
                score = predictor.predict_table(as_groups, compute_metrics=False).predictions["predicted_score"]
                records += _topk_records(pop, score.to_numpy(), target, ks, name)
            for col, better in feature_selectors.items():
                records += _topk_records(pop, pop[col].to_numpy(dtype=float), target, ks, f"{better} {col}",
                                         lower_is_better=(better == "min"))
            records += _topk_records(pop, rng.random(len(pop)), target, ks, "random")
            records += _topk_records(pop, pop[target].to_numpy(dtype=float), target, ks, "oracle")
            for r in records[start:]:
                r["population_size"], r["draw"] = size, draw
        logger.info("population size %s done (%d draws)", size, draws)
    return pd.DataFrame(records)


def summarize(records: pd.DataFrame) -> pd.DataFrame:
    """Mean hit % and regret per requested population size, k and selector."""
    g = records.groupby(["population_size", "k", "selector"])
    extra = {f"mean_{c}": (c, "mean") for c in ("rank_regret", "rank_regret_pct", "norm_regret")
             if c in records.columns}
    return g.agg(hit_percentage=("hit", lambda x: 100.0 * x.mean()), mean_regret=("regret", "mean"),
                 median_regret=("regret", "median"), **extra, mean_picked=("picked", "mean"),
                 mean_population_size=("n", "mean"), populations=("population", "nunique")).reset_index()


def paired_vs(records: pd.DataFrame, reference: str, metric: str = "regret") -> pd.DataFrame:
    """Each selector against `reference` on the same populations.

    better / worse / equal count populations. The p-value is a Wilcoxon signed-rank test on the
    per-MSA-group mean regret difference (populations drawn from the same group are not
    independent, so the group is the unit of the test). `metric`: regret, rank_regret,
    rank_regret_pct or norm_regret."""
    from scipy.stats import wilcoxon
    key = ["population_size", "k", "population"]
    ref = records[records["selector"] == reference].set_index(key)[metric]
    rows = []
    for (size, k, sel), r in records[records["selector"] != reference].groupby(["population_size", "k", "selector"]):
        r = r.set_index(key)
        diff = r[metric] - ref.reindex(r.index)
        per_group = diff.groupby(r["group"]).mean()
        nz = per_group[per_group != 0].dropna()
        p = float(wilcoxon(nz).pvalue) if len(nz) >= 6 else float("nan")
        rows.append({"population_size": size, "k": k, "selector": sel, "reference": reference, "metric": metric,
                     "better": int((diff < 0).sum()), "worse": int((diff > 0).sum()),
                     "equal": int((diff == 0).sum()), "mean_regret_diff": float(diff.mean()),
                     "groups_better": int((per_group < 0).sum()), "groups_worse": int((per_group > 0).sum()),
                     "wilcoxon_p_groups": p})
    return pd.DataFrame(rows)
