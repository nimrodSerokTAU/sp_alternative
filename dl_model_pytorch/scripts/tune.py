"""Optuna hyperparameter search (replaces optuna_tune.py).

    python -m dl_model_pytorch.scripts.tune --config dl_model_pytorch/configs/model2.yaml \
        --features-file features.csv --run-id optuna_m2 --n-trials 50 --study-mode minimize_val_loss

Writes optuna_trials_*.csv (updated after every trial), best_config.yaml and
interactive optuna_*.html plots to <out_dir>/<run_id>/. Train the best model with:
    python -m dl_model_pytorch.scripts.train --config <out_dir>/<run_id>/best_config.yaml
"""
from __future__ import annotations

import argparse

try:
    from dl_model_pytorch.scripts._common import add_config_args, load_config, run_dir, setup_logging
except ImportError:
    from _common import add_config_args, load_config, run_dir, setup_logging  # type: ignore

from dl_model_pytorch.pipeline.tuning import DIRECTIONS, tune


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--n-trials", type=int)
    p.add_argument("--n-jobs", type=int)
    p.add_argument("--study-mode", choices=sorted(DIRECTIONS))
    p.add_argument("--epochs", type=int, help="epochs per trial")
    args = p.parse_args(argv)

    cfg = load_config(args)
    overrides = {k: v for k, v in {"n_trials": args.n_trials, "n_jobs": args.n_jobs,
                                   "study_mode": args.study_mode, "epochs": args.epochs}.items() if v is not None}
    if args.run_id is None:
        overrides_out = {"run_id": f"optuna_{(overrides.get('study_mode') or cfg.optuna.study_mode)}"}
        cfg = cfg.replace(output=overrides_out)
    cfg = cfg.replace(optuna=overrides)
    setup_logging(True, log_file=run_dir(cfg) / "tune.log")
    if not cfg.data.features_file:
        p.error("no features file: set data.features_file in the config or pass --features-file")

    study = tune(cfg)
    completed = [t for t in study.trials if t.value is not None]
    if completed:
        print(f"Best value: {study.best_value:.5f}")
        print(f"Best params: {study.best_trial.params}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
