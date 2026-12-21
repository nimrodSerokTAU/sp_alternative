"""Describe a features table after preprocessing: MSA groups per taxa count,
alternatives per aligner, and which columns would be used as features.

    python -m dl_model_pytorch.scripts.summarize_data --features-file features.csv
"""
from __future__ import annotations

import argparse

try:
    from dl_model_pytorch.scripts._common import add_config_args, load_config, setup_logging
except ImportError:
    from _common import add_config_args, load_config, setup_logging  # type: ignore

from dl_model_pytorch.data.dataset import load_table
from dl_model_pytorch.data.features import select_feature_columns
from dl_model_pytorch.evaluation.summary import summarize_dataset


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--save", help="write the summary table to this CSV")
    args = p.parse_args(argv)
    cfg = load_config(args)
    setup_logging(True)

    table = load_table(cfg.data)
    summary = summarize_dataset(table)
    print(summary.to_string(index=False))
    features = select_feature_columns(table, cfg.features)
    print(f"\n{len(features)} feature columns:\n" + ", ".join(features))
    if args.save:
        summary.to_csv(args.save, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
