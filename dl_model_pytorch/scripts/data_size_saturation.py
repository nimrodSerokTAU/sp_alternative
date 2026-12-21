"""Data-size saturation: train on growing fractions of the training MSAs
(fixed test set) and see where test performance stops improving.

    python -m dl_model_pytorch.scripts.data_size_saturation --config dl_model_pytorch/configs/model2.yaml \
        --features-file features.csv --fractions 0.1 0.2 0.4 0.6 0.8 1.0 --repeats 3

Writes saturation_results.csv (one row per fraction x repeat),
saturation_summary.csv (mean/std) and saturation_*.png to <out_dir>/<run_id>/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from dl_model_pytorch.scripts._common import add_config_args, load_config, setup_logging
except ImportError:
    from _common import add_config_args, load_config, setup_logging  # type: ignore

from dl_model_pytorch.data.dataset import load_table, prepare_data
from dl_model_pytorch.evaluation.plots import plot_metric_curve
from dl_model_pytorch.pipeline.experiment import Experiment

METRICS = ["avg_per_msa_corr", "avg_per_msa_spearman", "avg_per_msa_topk_corr", "pearson_r",
           "top1_percentage", "top50_percentage", "test_loss"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
    p.add_argument("--repeats", type=int, default=3, help="different subsamples / seeds per fraction")
    args = p.parse_args(argv)

    cfg = load_config(args)
    if args.run_id is None:
        cfg = cfg.replace(output={"run_id": "saturation"})
    out_dir = Path(cfg.output.out_dir) / cfg.output.run_id
    setup_logging(True, log_file=out_dir / "saturation.log")
    out_dir.mkdir(parents=True, exist_ok=True)

    table = load_table(cfg.data)          # read once, re-split per fraction
    rows = []
    for frac in sorted(args.fractions):
        for rep in range(args.repeats):
            seed = cfg.data.random_state + rep
            run_cfg = cfg.replace(
                data={"train_fraction": frac, "val_random_state": seed},
                train={"seed": seed},
                # keep the test MSAs fixed: random_state is unchanged
                output={"run_id": f"{cfg.output.run_id}/frac{frac:g}_rep{rep}", "save_model": False,
                        "save_predictions": False, "save_test_features": False, "save_plots": False,
                        "save_scaled_csv": False, "save_features_csv": False, "verbose": False},
                shap={"enabled": False})
            data = prepare_data(run_cfg, table)
            res = Experiment(run_cfg).run(data=data)
            row = {"fraction": frac, "repeat": rep, "n_train_groups": len(set(data.train.groups)),
                   "n_train_rows": len(data.train), **{m: res.metrics.get(m) for m in METRICS}}
            rows.append(row)
            print(row)
            pd.DataFrame(rows).to_csv(out_dir / "saturation_results.csv", index=False)

    results = pd.DataFrame(rows)
    summary = results.groupby("fraction").agg(["mean", "std"]).drop(columns="repeat", level=0)
    summary.to_csv(out_dir / "saturation_summary.csv")

    x = summary[("n_train_groups", "mean")].to_numpy()
    corr = ["avg_per_msa_corr", "avg_per_msa_spearman", "avg_per_msa_topk_corr"]
    plot_metric_curve(x, {m: summary[(m, "mean")] for m in corr}, out_dir / "saturation_correlation.png",
                      "training MSA groups", "test correlation", errors={m: summary[(m, "std")] for m in corr})
    hits = ["top1_percentage", "top50_percentage"]
    plot_metric_curve(x, {m: summary[(m, "mean")] for m in hits}, out_dir / "saturation_hits.png",
                      "training MSA groups", "% of test MSA groups", errors={m: summary[(m, "std")] for m in hits})
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
