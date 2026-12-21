"""Train and evaluate a model (replaces dl_model/scripts/run_experiment_main.py).

    python -m dl_model_pytorch.scripts.train --config dl_model_pytorch/configs/model2.yaml \
        --features-file path/to/features.csv --run-id orthomam_m2
"""
from __future__ import annotations

import argparse
import json

try:
    from dl_model_pytorch.scripts._common import add_config_args, load_config, run_dir, setup_logging
except ImportError:  # run as a plain file
    from _common import add_config_args, load_config, run_dir, setup_logging  # type: ignore

from dl_model_pytorch.pipeline.experiment import Experiment


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--shap", action="store_true", help="enable SHAP explanations")
    p.add_argument("--no-shap", action="store_true", help="disable SHAP explanations")
    args = p.parse_args(argv)

    cfg = load_config(args)
    if args.shap or args.no_shap:
        cfg = cfg.replace(shap={"enabled": bool(args.shap)})
    setup_logging(cfg.output.verbose, log_file=run_dir(cfg) / "train.log")
    if not cfg.data.features_file:
        p.error("no features file: set data.features_file in the config or pass --features-file")

    result = Experiment(cfg).run()
    print(json.dumps({"test": result.metrics, "validation": result.val_metrics}, indent=2))
    print(f"Artifacts: {result.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
