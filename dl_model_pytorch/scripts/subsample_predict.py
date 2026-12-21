"""How does pick-best quality depend on the number of alternative MSAs per group?

For each N in --sample-sizes, sample up to N rows per code1 from the test set,
always keeping the default MSAs of each aligner, predict with a trained model
(per-MSA rank scaling is recomputed on the subsample) and run pick-best.
Outputs go to <out-dir>/n<N>/ plus <out-dir>/subsampling_summary.csv.

    python -m dl_model_pytorch.scripts.subsample_predict --model out/run0/model.pt \
        --test-file out/run0/test_features.csv --out-dir out/run0/subsampling
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from dl_model_pytorch.scripts._common import setup_logging
except ImportError:
    from _common import setup_logging  # type: ignore

from dl_model_pytorch.config.constants import (
    ALIGNER_COL, CODE_COL, DEFAULT_ALIGNER_PATTERNS, GROUP_COL, SOP_SCORE_PROTEIN,
)
from dl_model_pytorch.data.io import read_features
from dl_model_pytorch.evaluation.pick_best import PickBest, PickBestConfig
from dl_model_pytorch.pipeline.predictor import Predictor

DEFAULT_SAMPLE_SIZES = [20, 50, 100, 200, 400, 800, 1600]


def is_default_msa(codes: pd.Series) -> pd.Series:
    pattern = "|".join(f"(?:{p})" for p in DEFAULT_ALIGNER_PATTERNS.values())
    return codes.str.contains(pattern, regex=True, na=False)


def sample_per_group(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Up to n rows per code1: all default MSAs plus a random sample of the rest."""
    default = is_default_msa(df[CODE_COL])
    rest = df[~default].sample(frac=1.0, random_state=seed)
    n_defaults = default.groupby(df[GROUP_COL]).sum()
    quota = (n - rest[GROUP_COL].map(n_defaults)).clip(lower=0)
    rest = rest[rest.groupby(GROUP_COL).cumcount() < quota]
    return pd.concat([df[default], rest]).sort_index().reset_index(drop=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--test-file", required=True, help="raw test rows, e.g. <run>/test_features.csv")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sample-sizes", type=int, nargs="+", default=DEFAULT_SAMPLE_SIZES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sop-score", default=SOP_SCORE_PROTEIN)
    p.add_argument("--no-pickbest", action="store_true")
    args = p.parse_args(argv)
    setup_logging(log_file=Path(args.out_dir) / "subsample_predict.log")

    predictor = Predictor(args.model)
    full = read_features(args.test_file)
    base = Path(args.out_dir)
    rows = []

    for n in sorted(args.sample_sizes):
        n_out = base / f"n{n}"
        n_out.mkdir(parents=True, exist_ok=True)
        subset = sample_per_group(full, n, args.seed)
        subset_csv = n_out / "subset_features.csv"
        subset.to_csv(subset_csv, index=False)

        res = predictor.predict_file(subset_csv)
        pred_csv = n_out / "predictions.csv"
        res.predictions.to_csv(pred_csv, index=False)

        row = {"n_per_code1": n, "n_rows_total": len(subset), "n_code1": subset[GROUP_COL].nunique(),
               **{f"metric_{k}": v for k, v in res.metrics.items()}}
        if ALIGNER_COL in subset.columns:
            for aligner, cnt in subset[ALIGNER_COL].value_counts().items():
                row[f"n_{aligner}_total"] = int(cnt)

        if not args.no_pickbest:
            try:
                pb = PickBest(PickBestConfig(features_file=str(subset_csv), prediction_file=str(pred_csv),
                                             true_score_name=predictor.target, sop_score_name=args.sop_score,
                                             out_dir=str(n_out))).run()
                pb.save("v0")
                row.update(pb.summary())
            except Exception as exc:  # keep going for the other sample sizes
                row["pickbest_error"] = str(exc)
        rows.append(row)
        print(f"n={n}: {len(subset)} rows, metrics={res.metrics.get('avg_per_msa_corr')}")

    summary = pd.DataFrame(rows).set_index("n_per_code1")
    summary.to_csv(base / "subsampling_summary.csv")
    print(f"Summary: {base / 'subsampling_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
