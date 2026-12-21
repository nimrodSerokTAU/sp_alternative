"""How well do trained models pick the best k MSAs from random candidate populations?

Simulates the generations of an evolutionary MSA search: for each population size N,
every test MSA group is subsampled `--draws` times to N candidates (true MSA excluded),
features are scaled within each population, and every model (plus baselines) keeps its
top k. No default MSA is assumed. Reports hit %, regret (true score of the best of the
top k minus the population's best), rank regret (how many candidates are truly better than
that pick: scale-free, every group weighs the same) and normalized regret (regret / the
population's median gap to its best) per model, k and N, and paired comparisons against the
first model on each.

    python -m dl_model_pytorch.scripts.population_eval \\
        dl_model_pytorch/out/orthomam_mafft_model2 dl_model_pytorch/out/orthomam_mafft_population \\
        --sizes 10 20 50 100 400 --draws 20 --ks 1 3 \\
        --feature-selector max:sp_HENIKOFF_with_gaps_BLOSUM62_GO_-6_GE_-0.2

Arguments are run directories (with model.pt). Candidates come from the first run's
test_features.csv unless --features-file is given; the groups used are those present in
every run's test set, so no model is evaluated on MSAs it was trained on. Outputs go to
--out (default: <first run>/population_eval/).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

try:
    from dl_model_pytorch.scripts._common import setup_logging
except ImportError:
    from _common import setup_logging  # type: ignore

from dl_model_pytorch.config.config import DataConfig
from dl_model_pytorch.config.constants import GROUP_COL, SOP_SCORE_NUCLEOTIDE, SOP_SCORE_PROTEIN
from dl_model_pytorch.data.io import read_features
from dl_model_pytorch.data.preprocess import preprocess
from dl_model_pytorch.evaluation.population import RankEnsemble, evaluate_populations, paired_vs, summarize
from dl_model_pytorch.pipeline.predictor import Predictor

logger = logging.getLogger("population_eval")


def _test_groups(run: Path) -> set | None:
    f = run / "test_features.csv"
    if not f.exists():
        return None
    return set(pd.read_csv(f, usecols=[GROUP_COL], dtype={GROUP_COL: str})[GROUP_COL])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run directories (each with model.pt); the first is the reference")
    p.add_argument("--names", nargs="+", help="display names for the runs (default: directory names)")
    p.add_argument("--features-file", help="candidates to sample from (default: first run's test_features.csv)")
    p.add_argument("--aligners", nargs="+", help="only these aligners' candidates (default: first model's training aligners)")
    p.add_argument("--sizes", nargs="+", type=int, default=[10, 20, 50, 100, 400], help="population sizes")
    p.add_argument("--draws", type=int, default=20, help="populations per group and size")
    p.add_argument("--ks", nargs="+", type=int, default=[1, 3], help="how many MSAs are kept")
    p.add_argument("--feature-selector", action="append", default=[], metavar="max:COL|min:COL",
                   help="single-column baseline; 'max' = higher is better (the SoP score is added if present)")
    p.add_argument("--ensemble", action="append", default=[], metavar="NAME=RUN1,RUN2,...",
                   help="extra selector: mean within-population rank over these runs' models (e.g. seeds)")
    p.add_argument("--elite-fraction", type=float, default=1.0,
                   help="sample populations only from the best fraction of each group's candidates by true "
                        "score (e.g. 0.1), a proxy for later, refined generations (default 1 = all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="output directory")
    args = p.parse_args(argv)

    runs = [Path(r) for r in args.runs]
    names = args.names or [r.name for r in runs]
    if len(names) != len(runs):
        raise SystemExit("--names needs one name per run")
    out = Path(args.out) if args.out else runs[0] / "population_eval"
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(True, out / "population_eval.log")

    predictors = {n: Predictor(r / "model.pt") for n, r in zip(names, runs)}
    first = predictors[names[0]]
    ensemble_runs = []
    for item in args.ensemble:
        name, _, members = item.partition("=")
        member_runs = [Path(m) for m in members.split(",") if m]
        if not name or len(member_runs) < 2:
            raise SystemExit(f"--ensemble expects NAME=RUN1,RUN2[,...], got '{item}'")
        predictors[name] = RankEnsemble([Predictor(r / "model.pt") for r in member_runs])
        ensemble_runs += member_runs
    targets = {m.target for pr in predictors.values() for m in getattr(pr, "members", [pr])}
    if len(targets) > 1:
        raise SystemExit(f"Runs predict different targets: {targets}")
    target = first.target

    features_file = args.features_file or runs[0] / "test_features.csv"
    aligners = args.aligners if args.aligners else first.aligners
    needed = sorted({f for pr in predictors.values() for f in pr.feature_names})
    raw = read_features(features_file)
    df = preprocess(raw, DataConfig(features_file=str(features_file), true_score_name=target, aligners=aligners),
                    predict_mode=True, required_cols=needed + [target])

    groups = set(df[GROUP_COL])
    for r in runs + ensemble_runs:
        tg = _test_groups(r)
        if tg is not None:
            groups &= tg
    if not groups:
        raise SystemExit("No MSA group is in every run's test set: were the runs trained with the same data split?")
    if len(groups) < df[GROUP_COL].nunique():
        logger.info("Using the %d groups shared by every run's test set (of %d in the file)",
                    len(groups), df[GROUP_COL].nunique())
    df = df[df[GROUP_COL].isin(groups)]

    selectors = {}
    for item in args.feature_selector:
        how, _, col = item.partition(":")
        if how not in ("max", "min") or not col:
            raise SystemExit(f"--feature-selector expects max:COL or min:COL, got '{item}'")
        selectors[col] = how
    for sop in (SOP_SCORE_PROTEIN, SOP_SCORE_NUCLEOTIDE):
        if sop in df.columns and sop not in selectors and df[sop].notna().all():
            selectors[sop] = "max"
            break
    missing = [c for c in selectors if c not in df.columns]
    if missing:
        raise SystemExit(f"Feature selector columns not in the data: {missing}")

    logger.info("%d groups, %d candidates, aligners=%s, sizes=%s, draws=%d, k=%s",
                df[GROUP_COL].nunique(), len(df), aligners or "all", args.sizes, args.draws, args.ks)
    records = evaluate_populations(predictors, df, target, args.sizes, args.draws, args.ks, args.seed, selectors,
                                   elite_fraction=args.elite_fraction)
    summary = summarize(records)
    paired = pd.concat([paired_vs(records, names[0], m) for m in ("regret", "rank_regret", "norm_regret")],
                       ignore_index=True)

    records.to_csv(out / "population_records.csv", index=False)
    summary.to_csv(out / "population_summary.csv", index=False)
    paired.to_csv(out / f"population_paired_vs_{names[0]}.csv", index=False)
    (out / "population_eval_args.json").write_text(json.dumps(vars(args), indent=2, default=str))
    _plot(summary, out / "population_regret.png")

    pd.set_option("display.width", 200)
    for k in args.ks:
        s = summary[summary["k"] == k]
        print(f"\n=== top-{k}: mean regret (lower is better) by population size ===")
        print(s.pivot(index="selector", columns="population_size", values="mean_regret").round(5).to_string())
        print(f"\n=== top-{k}: mean rank regret (candidates truly better than the pick; scale-free) ===")
        print(s.pivot(index="selector", columns="population_size", values="mean_rank_regret").round(3).to_string())
        print(f"\n=== top-{k}: % of populations where a best MSA is kept ===")
        print(s.pivot(index="selector", columns="population_size", values="hit_percentage").round(1).to_string())
    if len(names) > 1 or selectors:
        cols = ["metric", "population_size", "k", "selector", "groups_better", "groups_worse",
                "mean_regret_diff", "wilcoxon_p_groups"]
        print(f"\n=== paired vs {names[0]} (per MSA group, negative diff = lower regret than {names[0]}) ===")
        print(paired[~paired["selector"].isin(["oracle", "random"])][cols].round(5).to_string(index=False))
    logger.info("Saved results to %s", out)


def _plot(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = sorted(summary["k"].unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(6 * len(ks), 4), squeeze=False)
    for ax, k in zip(axes[0], ks):
        s = summary[(summary["k"] == k) & (summary["selector"] != "oracle")]
        for sel, r in s.groupby("selector"):
            ax.plot(r["population_size"], r["mean_regret"], marker="o", label=sel)
        ax.set_xscale("log")
        ax.set_xlabel("Population size")
        ax.set_ylabel("Mean regret (true score above population best)")
        ax.set_title(f"Best of the top {k}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
