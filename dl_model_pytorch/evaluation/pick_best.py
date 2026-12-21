"""Pick-best analysis: for each MSA group, does the alternative MSA chosen by the
model (lowest predicted score) beat the default aligner output and the one
chosen by the sum-of-pairs score (highest SoP)?

Comparisons are made on the true score (smaller = closer to the true MSA).

Per aligner (MAFFT / PRANK / MUSCLE / BAli-Phy): predicted choice vs that
aligner's default MSA (and optionally vs the SoP choice).
Overall: predicted choice vs SoP choice over all alternatives (and optionally the defaults).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dl_model_pytorch.config.constants import (  # noqa: E402
    ALIGNER_COL, CODE_COL, DEFAULT_ALIGNER_PATTERNS, GROUP_COL, PREDICTED_SCORE_COL, SOP_SCORE_PROTEIN, TAXA_COL,
)
from dl_model_pytorch.data.io import read_features  # noqa: E402
from dl_model_pytorch.data.preprocess import add_aligner_column  # noqa: E402

logger = logging.getLogger(__name__)

ALIGNERS = {"mafft": "MAFFT", "prank": "PRANK", "muscle": "Muscle", "baliphy": "BAli-Phy"}
# how to reduce several matching default MSAs to one score
_DEFAULT_REDUCER = {"mafft": "first", "prank": "first", "muscle": "min", "baliphy": "first"}
_EXCLUDED_CODE_PARTS = ("original", "concat", "_alt_")


@dataclass
class PickBestConfig:
    features_file: str
    prediction_file: str
    true_score_name: str = "dseq_from_true"
    sop_score_name: str = SOP_SCORE_PROTEIN
    out_dir: str = "dl_model_pytorch/out/pick_best"
    subset: Optional[int] = None            # sample this many alternatives per group/aligner before picking
    compare_sop_per_aligner: bool = False   # include SoP in the per-aligner comparison
    include_defaults_in_overall: bool = False
    min_taxa: int = 3
    seed: Optional[int] = None


def _winner(pred: float, sop: float, default: float) -> object:
    """Winner of a three-way comparison (lower is better); NaN where undecidable."""
    if sop < pred and sop <= default:
        return "SoP"
    if default < pred and default < sop:
        return "Default"
    if pred < sop and pred < default:
        return "Predicted"
    if pred == sop == default:
        return "Tie(all three)"
    if pred < default and pred == sop:
        return "Tie(predicted and SoP)"
    if pred < sop and pred == default:
        return "Tie(predicted and default)"
    return np.nan


def _overall_winner(pred: float, sop: float, defaults: list[float]) -> str:
    scores = [s for s in [pred, sop, *defaults] if np.isfinite(s)]
    best = min(scores)
    if pred == best and sop == best:
        return "Tie(predicted and SoP)"
    if pred == best:
        return "Predicted"
    if sop == best:
        return "SoP"
    return "Default"


class PickBest:
    def __init__(self, cfg: PickBestConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.scores: Optional[pd.DataFrame] = None
        self.winners: Optional[pd.DataFrame] = None
        self.overall: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------ data
    def load(self) -> pd.DataFrame:
        cfg = self.cfg
        features = read_features(cfg.features_file)
        preds = pd.read_csv(cfg.prediction_file, dtype={CODE_COL: str, GROUP_COL: str})
        df = features.drop(columns=[PREDICTED_SCORE_COL], errors="ignore").merge(
            preds[[CODE_COL, GROUP_COL, PREDICTED_SCORE_COL]], on=[CODE_COL, GROUP_COL], how="inner")
        if df.empty:
            raise ValueError("No rows matched between the features file and the predictions file")

        t = cfg.true_score_name
        df = df[df[t] != "ERROR"].copy()
        df[t] = df[t].astype(float)
        df = df[df[CODE_COL] != df[GROUP_COL]]                                    # drop the true MSA
        df = df[~df[CODE_COL].str.contains("test_original", na=False)]
        if TAXA_COL in df.columns:
            df = df[df[TAXA_COL] >= cfg.min_taxa]
        if ALIGNER_COL not in df.columns:
            df = add_aligner_column(df)
        return df.reset_index(drop=True)

    def _pick(self, df: pd.DataFrame) -> tuple[float, float]:
        """True score of the min-predicted row and of the max-SoP row."""
        if df.empty:
            return np.nan, np.nan
        if self.cfg.subset:
            df = df.sample(n=min(self.cfg.subset, len(df)), random_state=int(self.rng.integers(1 << 31)))
        t = self.cfg.true_score_name
        return (float(df.loc[df[PREDICTED_SCORE_COL].idxmin(), t]),
                float(df.loc[df[self.cfg.sop_score_name].idxmax(), t]))

    def _default_score(self, df: pd.DataFrame, aligner: str) -> float:
        vals = df.loc[df[CODE_COL].str.contains(DEFAULT_ALIGNER_PATTERNS[aligner], regex=True), self.cfg.true_score_name]
        if vals.empty:
            return np.nan
        return float(vals.min() if _DEFAULT_REDUCER[aligner] == "min" else vals.iloc[0])

    # ------------------------------------------------------------------ run
    def run(self) -> "PickBest":
        df = self.load()
        if self.cfg.sop_score_name not in df.columns:
            raise ValueError(f"SoP column '{self.cfg.sop_score_name}' not found. Set sop_score_name "
                             f"(e.g. 'sp_NucleotidesPAM250_GO_-1.5_GE_0' for nucleotides).")
        excluded = "|".join(_EXCLUDED_CODE_PARTS)
        score_rows, winner_rows, overall_rows = [], [], []

        for code1, g in df.groupby(GROUP_COL, sort=False):
            g = g[~g[CODE_COL].str.contains(excluded, case=False, na=False)]
            srow = {"code": code1}
            wrow = {"code": code1}
            defaults = []
            for key, label in ALIGNERS.items():
                pred, sop = self._pick(g[g[ALIGNER_COL] == key])
                default = self._default_score(g, key)
                defaults.append(default)
                srow.update({f"{key}_predicted": pred, f"{key}_sop": sop, f"{key}_default": default})
                sop_cmp = sop if self.cfg.compare_sop_per_aligner else np.inf
                wrow[label] = _winner(pred, sop_cmp, default) if np.isfinite(pred) else np.nan

            pred, sop = self._pick(g)
            srow.update({"overall_predicted": pred, "overall_sop": sop})
            score_rows.append(srow)
            winner_rows.append(wrow)
            if np.isfinite(pred) or np.isfinite(sop):
                overall_rows.append({"code": code1, "overall_winner": _overall_winner(
                    pred, sop, defaults if self.cfg.include_defaults_in_overall else [])})

        self.scores = pd.DataFrame(score_rows)
        self.winners = pd.DataFrame(winner_rows)
        self.overall = pd.DataFrame(overall_rows)
        return self

    # ------------------------------------------------------------------ outputs
    def summary(self) -> dict:
        out = {"n_groups": int(len(self.overall))}
        out.update({f"overall_{k}": int(v) for k, v in self.overall["overall_winner"].value_counts().items()})
        for label in ALIGNERS.values():
            for k, v in self.winners[label].value_counts().items():
                out[f"{label}_{k}"] = int(v)
        return out

    def save(self, tag: str = "v0") -> Path:
        out = Path(self.cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.scores.to_csv(out / f"pick_best_scores_{tag}.csv", index=False)
        self.winners.to_csv(out / f"pick_me_trio_{tag}.csv", index=False)
        self.overall.to_csv(out / f"pick_me_trio_overall_{tag}.csv", index=False)
        self._plot(self.winners.drop(columns="code"), out / f"pick_me_trio_plot_{tag}.png",
                   "Distribution of winners for each aligner", x_label="MSA aligner")
        order = ["SoP", "Predicted", "Tie(predicted and SoP)", "Default"]
        self._plot(self.overall.drop(columns="code"), out / f"pick_me_trio_overall_plot_{tag}.png",
                   "Distribution of overall winners", order=order)
        return out

    @staticmethod
    def _plot(df: pd.DataFrame, path: Path, title: str, x_label: str = "", order: list | None = None) -> None:
        counts = df.apply(lambda c: c.value_counts()).fillna(0)
        if order is not None:   # fixed legend order; "Default" only shown when it occurs
            counts = counts.reindex([o for o in order if o != "Default" or o in counts.index], fill_value=0)
        pct = counts / len(df) * 100
        fig, ax = plt.subplots(figsize=(10, 6))
        pct.T.plot(kind="bar", stacked=True, ax=ax)
        for p in ax.patches:
            if p.get_height() > 0:
                ax.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2, p.get_y() + p.get_height() / 2),
                            ha="center", va="center", fontsize=10)
        ax.set_ylabel("Percentage (%)")
        ax.set_xlabel(x_label)
        ax.set_title(title)
        ax.legend(title=None, loc="upper left", fontsize=11)
        plt.xticks(rotation=45)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


def run_pick_best(cfg: PickBestConfig, tag: str = "v0") -> PickBest:
    pb = PickBest(cfg).run()
    pb.save(tag)
    logger.info("Pick-best summary: %s", pb.summary())
    return pb


def aggregate_runs(runs: list[PickBest]) -> pd.DataFrame:
    """Share of each winner over repeated runs (useful with `subset` sampling)."""
    rows = []
    for i, pb in enumerate(runs):
        row = {"run": i}
        row.update(pb.summary())
        rows.append(row)
    return pd.DataFrame(rows).fillna(0)
