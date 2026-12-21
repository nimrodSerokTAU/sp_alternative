"""Compare trained runs that share the same test MSA groups (same file and data.random_state).

For every run it reads metrics.json and the pick-best outputs (running pick-best
first if <run>/pick_best/ is missing). Then it compares each run with the first
(reference) run, group by group, on the true score of the MSA each model picks.
Lower is better. Reported: mean/median picked score, groups where the run's
pick is better / worse / equal, and a Wilcoxon signed-rank p-value.

    python -m dl_model_pytorch.scripts.compare_runs \
        dl_model_pytorch/out/orthomam_model2 dl_model_pytorch/out/orthomam_ranknet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

try:
    from dl_model_pytorch.scripts._common import setup_logging
except ImportError:
    from _common import setup_logging  # type: ignore

from dl_model_pytorch.config.constants import SOP_SCORE_PROTEIN
from dl_model_pytorch.data.preprocess import add_aligner_column
from dl_model_pytorch.evaluation.metrics import selection_metrics, top_n_hit_rate, within_aligner_metrics
from dl_model_pytorch.evaluation.pick_best import PickBest, PickBestConfig

METRICS = ["avg_per_msa_corr", "median_per_msa_corr", "avg_per_msa_spearman", "avg_per_msa_kendall",
           "avg_per_msa_topk_corr", "pearson_r", "mse", "best_epoch"]
PICK_COLUMNS = {"overall": "overall_predicted", "MAFFT": "mafft_predicted", "PRANK": "prank_predicted",
                "Muscle": "muscle_predicted", "BAli-Phy": "baliphy_predicted"}


def ensure_pick_best(run: Path, sop: str) -> Path:
    pb_dir = run / "pick_best"
    if not (pb_dir / "pick_best_scores_v0.csv").exists():
        cfg = PickBestConfig(features_file=str(run / "test_features.csv"),
                             prediction_file=str(run / "predictions.csv"), out_dir=str(pb_dir),
                             sop_score_name=sop)
        PickBest(cfg).run().save("v0")
    return pb_dir


def _recomputed(run: Path) -> dict:
    """Selection and within-aligner metrics recomputed from predictions, with the true/reference MSA
    excluded from the candidates (also correct for runs saved before these metrics existed)."""
    preds = pd.read_csv(run / "predictions.csv", dtype={"code": str, "code1": str})
    if "aligner" not in preds.columns:
        rows = pd.read_csv(run / "test_features.csv", dtype={"code": str, "code1": str})
        rows = add_aligner_column(rows) if "aligner" not in rows.columns else rows
        preds = preds.merge(rows[["code", "code1", "aligner"]], on=["code", "code1"], how="left")
        preds["aligner"] = preds["aligner"].astype(str).str.lower()
    target = [c for c in preds.columns if c.endswith("_scaled")][0]
    raw = target[: -len("_scaled")]
    cand = preds[preds["aligner"] != "true"]
    out = {"top1_percentage": top_n_hit_rate(cand["code1"], cand[target], cand["predicted_score"], 1),
           "top50_percentage": top_n_hit_rate(cand["code1"], cand[target], cand["predicted_score"], 50)}
    out.update(selection_metrics(cand["code1"], cand[raw], cand["predicted_score"]))
    m = within_aligner_metrics(preds["code1"], preds[target], preds["predicted_score"], preds["aligner"])
    keep = ["within_aligner_spearman"] + sorted(k for k in m if k.endswith("_spearman") and k != "within_aligner_spearman") \
        + sorted(k for k in m if k.endswith("_top1_percentage"))
    return out | {k: m[k] for k in keep}


def winner_counts(pb_dir: Path) -> dict:
    out = {}
    overall = pd.read_csv(pb_dir / "pick_me_trio_overall_v0.csv")["overall_winner"].value_counts()
    out.update({f"overall: {k}": int(v) for k, v in overall.items()})
    trio = pd.read_csv(pb_dir / "pick_me_trio_v0.csv")
    for col in [c for c in trio.columns if c != "code"]:
        out.update({f"{col}: {k}": int(v) for k, v in trio[col].value_counts().items()})
    return out


def paired(ref: pd.Series, other: pd.Series) -> dict:
    both = pd.concat([ref, other], axis=1, keys=["ref", "run"]).dropna()
    if both.empty:
        return {}
    d = both["run"] - both["ref"]
    p = wilcoxon(d[d != 0]).pvalue if (d != 0).sum() >= 5 else np.nan
    return {"n_groups": len(both), "mean_ref": both["ref"].mean(), "mean_run": both["run"].mean(),
            "median_ref": both["ref"].median(), "median_run": both["run"].median(),
            "run_better": int((d < 0).sum()), "run_worse": int((d > 0).sum()), "equal": int((d == 0).sum()),
            "wilcoxon_p": p}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run directories; the first is the reference")
    p.add_argument("--sop-score", default=SOP_SCORE_PROTEIN)
    p.add_argument("--out", help="directory for the comparison CSVs (default: <first run>/comparison)")
    args = p.parse_args(argv)
    setup_logging(False)

    runs = [Path(r) for r in args.runs]
    names = [r.name for r in runs]
    out_dir = Path(args.out) if args.out else runs[0] / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics, winners, scores = {}, {}, {}
    for run, name in zip(runs, names):
        m = json.loads((run / "metrics.json").read_text())["test"]
        metrics[name] = {k: m.get(k) for k in METRICS}
        metrics[name].update(_recomputed(run))
        pb_dir = ensure_pick_best(run, args.sop_score)
        winners[name] = winner_counts(pb_dir)
        scores[name] = pd.read_csv(pb_dir / "pick_best_scores_v0.csv").set_index("code")

    groups = [set(s.index) for s in scores.values()]
    if any(g != groups[0] for g in groups):
        print("WARNING: runs have different test MSA groups; paired comparisons use the shared groups only.")

    metric_table = pd.DataFrame(metrics)
    winner_table = pd.DataFrame(winners).fillna(0).astype(int)
    print("\n=== Test metrics (per-MSA metrics are on the scaled labels) ===")
    print(metric_table.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n=== Pick-best winner counts ===")
    print(winner_table.to_string())

    ref_name = names[0]
    ref = scores[ref_name]
    rows = []
    # baselines: SoP pick and default MSAs (same for every run with the same test groups)
    for label, col in [("SoP pick (overall)", "overall_sop"), ("MAFFT default", "mafft_default"),
                       ("PRANK default", "prank_default"), ("MUSCLE default", "muscle_default"),
                       ("BAli-Phy default", "baliphy_default")]:
        if col in ref:
            rows.append({"run": "baseline", "scope": label, "mean_run": ref[col].mean(), "median_run": ref[col].median()})
    for name in names[1:]:
        for scope, col in PICK_COLUMNS.items():
            res = paired(ref[col], scores[name][col])
            if res:
                rows.append({"run": name, "scope": f"{scope} pick vs {ref_name}", **res})
    paired_table = pd.DataFrame(rows)
    print(f"\n=== True score of the picked MSA (lower = better), paired by MSA group vs '{ref_name}' ===")
    print(paired_table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    metric_table.to_csv(out_dir / "metrics.csv")
    winner_table.to_csv(out_dir / "pick_best_winners.csv")
    paired_table.to_csv(out_dir / "paired_picks.csv", index=False)
    print(f"\nSaved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
