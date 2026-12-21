"""Predict with a trained checkpoint (replaces predict_pretrained_main.py).

    python -m dl_model_pytorch.scripts.predict --model out/run0/model.pt \
        --features-file new_features.csv --out-dir out/predictions --run-id new --top-k 3

    # ensemble: several checkpoints (or run directories) -> mean within-group rank
    python -m dl_model_pytorch.scripts.predict --model out/runs/D_seed1 out/runs/D_seed2 ... \
        --features-file new_features.csv --top-k 3

    # which columns must the features file contain?
    python -m dl_model_pytorch.scripts.predict --model out/run0/model.pt --list-features

Lower predicted_score = better MSA; scores are comparable only within one code1 group.
With several models, predicted_score is the members' mean rank percentile in the group
(1/n = best) and each member's raw score is in score_<i>.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from dl_model_pytorch.scripts._common import setup_logging
except ImportError:
    from _common import setup_logging  # type: ignore

from dl_model_pytorch.pipeline.predictor import EnsemblePredictor, load_predictor


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, nargs="+",
                   help="checkpoint .pt written by train.py, or its run directory; give several for a rank ensemble")
    p.add_argument("--features-file", help="features table (.csv or .parquet) of the MSAs to score")
    p.add_argument("--list-features", action="store_true",
                   help="print the columns the model needs (and its settings) and exit")
    p.add_argument("--top-k", type=int, default=0,
                   help="also write the k best-predicted MSAs of every code1 group to selected_top<k>_<run_id>.csv")
    p.add_argument("--out-dir", default="dl_model_pytorch/out/predictions")
    p.add_argument("--run-id", default="0")
    p.add_argument("--no-metrics", action="store_true", help="skip metrics even if labels are present")
    p.add_argument("--all-aligners", action="store_true",
                   help="predict all rows even if the model was trained on a subset of aligners")
    p.add_argument("--device", default="cpu")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    if args.list_features:
        predictor = load_predictor(args.model, device=args.device)
        info = {"required_id_columns": ["code", "code1"], "feature_columns": predictor.feature_names,
                "n_features": len(predictor.feature_names), "aligner_filter": predictor.aligners,
                "feature_scaling": predictor.scaler.kind, "target": predictor.target}
        if isinstance(predictor, EnsemblePredictor):
            info["ensemble_members"] = predictor.model_paths
        print(json.dumps(info, indent=2))
        return 0
    if not args.features_file:
        p.error("--features-file is required (unless --list-features)")
    setup_logging(not args.quiet, log_file=Path(args.out_dir) / f"predict_{args.run_id}.log")

    predictor = load_predictor(args.model, device=args.device)
    res = predictor.predict_file(args.features_file, compute_metrics=not args.no_metrics,
                                 apply_aligner_filter=not args.all_aligners)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / f"predictions_{args.run_id}.csv"
    preds = res.predictions
    preds["rank_in_group"] = preds.groupby("code1")["predicted_score"].rank(method="first").astype(int)
    preds.to_csv(pred_path, index=False)
    if args.top_k > 0:
        top = preds[preds["rank_in_group"] <= args.top_k].sort_values(["code1", "rank_in_group"])
        top.to_csv(out / f"selected_top{args.top_k}_{args.run_id}.csv", index=False)
    if res.metrics:
        (out / f"metrics_{args.run_id}.json").write_text(json.dumps(res.metrics, indent=2))
    print(json.dumps({"predictions_csv": str(pred_path), "n_rows": len(res.predictions),
                      "n_models": len(getattr(predictor, "members", [predictor])),
                      "metrics": res.metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
