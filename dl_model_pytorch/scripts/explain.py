"""SHAP feature importance for a trained checkpoint on any features file
(replaces explain_features.py / plot_features_importance.py).

    python -m dl_model_pytorch.scripts.explain --model out/run0/model.pt \
        --features-file out/run0/test_features.csv --out-dir out/run0/shap_test --sample-n 2000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from dl_model_pytorch.scripts._common import setup_logging
except ImportError:
    from _common import setup_logging  # type: ignore

from dl_model_pytorch.config.config import ShapConfig
from dl_model_pytorch.config.constants import CODE_COL, GROUP_COL
from dl_model_pytorch.evaluation.shap_explain import explain
from dl_model_pytorch.pipeline.predictor import Predictor


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--features-file", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sample-n", type=int, default=1500)
    p.add_argument("--background-n", type=int, default=100)
    p.add_argument("--method", choices=["permutation", "gradient"], default="permutation")
    p.add_argument("--max-display", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    setup_logging(log_file=Path(args.out_dir) / "explain.log")

    predictor = Predictor(args.model)
    res = predictor.predict_file(args.features_file, compute_metrics=False)
    X = pd.DataFrame(res.X, columns=res.feature_names)
    cfg = ShapConfig(enabled=True, sample_n=args.sample_n, background_n=args.background_n,
                     method=args.method, max_display=args.max_display, seed=args.seed)
    importance = explain(predictor.model, X, cfg, args.out_dir, ids=res.predictions[[CODE_COL, GROUP_COL]])
    print(importance.head(20).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
