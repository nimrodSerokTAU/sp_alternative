"""Pick-best analysis: model choice vs default aligners vs SoP (replaces pickbest_main.py).

    python -m dl_model_pytorch.scripts.pick_best \
        --features-file out/run0/test_features.csv --predictions out/run0/predictions.csv \
        --out-dir out/run0/pick_best
    # nucleotides:  --sop-score sp_NucleotidesPAM250_GO_-1.5_GE_0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from dl_model_pytorch.scripts._common import setup_logging
except ImportError:
    from _common import setup_logging  # type: ignore

from dl_model_pytorch.config.constants import SOP_SCORE_PROTEIN
from dl_model_pytorch.evaluation.pick_best import PickBest, PickBestConfig, aggregate_runs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features-file", required=True, help="features with true scores and the SoP column")
    p.add_argument("--predictions", required=True, help="CSV with code1, code, predicted_score")
    p.add_argument("--true-score-name", default="dseq_from_true")
    p.add_argument("--sop-score", default=SOP_SCORE_PROTEIN)
    p.add_argument("--out-dir", default="dl_model_pytorch/out/pick_best")
    p.add_argument("--subset", type=int, default=None, help="sample N alternatives per group before picking")
    p.add_argument("--num-trials", type=int, default=1, help="repeat (useful with --subset)")
    p.add_argument("--compare-sop-per-aligner", action="store_true")
    p.add_argument("--include-defaults-in-overall", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)
    setup_logging(log_file=Path(args.out_dir) / "pick_best.log")

    cfg = PickBestConfig(
        features_file=args.features_file, prediction_file=args.predictions,
        true_score_name=args.true_score_name, sop_score_name=args.sop_score, out_dir=args.out_dir,
        subset=args.subset, compare_sop_per_aligner=args.compare_sop_per_aligner,
        include_defaults_in_overall=args.include_defaults_in_overall, seed=args.seed)

    runs = []
    for i in range(args.num_trials):
        pb = PickBest(cfg).run()
        pb.save(f"v{i}")
        runs.append(pb)
        print(json.dumps(pb.summary(), indent=2))
    if args.num_trials > 1:
        aggregate_runs(runs).to_csv(Path(args.out_dir) / "pick_best_all_runs.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
