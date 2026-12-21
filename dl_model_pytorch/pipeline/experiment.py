"""End-to-end training run: data -> train -> evaluate -> save artifacts.

Everything a run produces is written to <output.out_dir>/<output.run_id>/:
  config.yaml            resolved config (re-run with --config <this file>)
  model.pt               checkpoint (weights + feature list + scaler + config)
  metrics.json           test and validation metrics
  history.csv            per-epoch loss / val_loss / lr / val ranking metrics
  predictions.csv        code1, code, predicted_score (+ true score) for test MSAs
  test_features.csv      raw rows of the test MSAs (input for pick-best / subsampling)
  loss_curve.png, pred_vs_true.png, pred_vs_true_density.png
  shap/                  SHAP outputs (if shap.enabled)
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dl_model_pytorch.config.config import ExperimentConfig
from dl_model_pytorch.config.constants import CODE_COL, GROUP_COL, PREDICTED_SCORE_COL
from dl_model_pytorch.data.dataset import PreparedData, prepare_data
from dl_model_pytorch.evaluation import plots
from dl_model_pytorch.evaluation.metrics import evaluate_predictions
from dl_model_pytorch.training.checkpoint import save_checkpoint
from dl_model_pytorch.training.trainer import Trainer, TrainResult

logger = logging.getLogger(__name__)


@dataclass
class ExperimentResult:
    metrics: dict          # test-set metrics (on scaled labels)
    val_metrics: dict      # validation-set metrics (used for model selection / tuning)
    train: TrainResult
    predictions: pd.DataFrame
    run_dir: Path


class Experiment:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.run_dir = Path(cfg.output.out_dir) / cfg.output.run_id

    def run(self, data: PreparedData | None = None, table: pd.DataFrame | None = None) -> ExperimentResult:
        """`data` / `table` let callers (tuning, saturation) reuse already-loaded data."""
        cfg, out = self.cfg, self.cfg.output
        data = data if data is not None else prepare_data(cfg, table)
        logger.info("Features: %d | train rows %d | val rows %d | test rows %d",
                    len(data.feature_names), len(data.train), len(data.val), len(data.test))

        trainer = Trainer(cfg.train, cfg.model, verbose=out.verbose,
                          feature_scaler=cfg.features.scaler_features, label_scaler=cfg.features.scaler_labels)
        result = trainer.fit(data.train, data.val)
        model = result.model

        y_pred_test = model.predict(data.test.X)
        y_pred_val = model.predict(data.val.X)
        metrics = {
            "test_loss": trainer.split_loss(model, data.test),
            "val_loss": result.best_val_loss,
            "best_epoch": result.best_epoch,
            "early_stopping_metric": result.monitor,
            "best_monitor_value": result.best_monitor_value,
            "epochs_run": len(result.history["loss"]),
            "n_features": len(data.feature_names),
            **evaluate_predictions(data.test.groups, data.test.y, y_pred_test, top_k=cfg.train.top_k,
                                   aligners=data.test.aligners, y_raw=data.test.y_raw),
        }
        val_metrics = evaluate_predictions(data.val.groups, data.val.y, y_pred_val, top_k=cfg.train.top_k,
                                           aligners=data.val.aligners, y_raw=data.val.y_raw)
        if cfg.train.eval_population_size > 0:
            n, draws = cfg.train.eval_population_size, cfg.train.eval_population_draws
            metrics.update(trainer.population_metrics(model, data.test, n, draws, seed_offset=4))
            val_metrics.update(trainer.population_metrics(model, data.val, n, draws, seed_offset=3))
        logger.info("Test metrics: %s", _fmt(metrics))

        predictions = data.test.meta[[GROUP_COL, CODE_COL]].copy()
        predictions[PREDICTED_SCORE_COL] = y_pred_test
        predictions[data.target] = data.test.y_raw
        predictions[f"{data.target}_scaled"] = data.test.y

        self._save(data, result, metrics, val_metrics, predictions)
        return ExperimentResult(metrics, val_metrics, result, predictions, self.run_dir)

    # ------------------------------------------------------------------ artifacts
    def _save(self, data: PreparedData, result: TrainResult, metrics: dict, val_metrics: dict,
              predictions: pd.DataFrame) -> None:
        cfg, out = self.cfg, self.cfg.output
        wants_files = any([out.save_model, out.save_predictions, out.save_plots, out.save_scaled_csv,
                           out.save_features_csv, out.save_test_features, cfg.shap.enabled])
        if not wants_files:
            return
        d = self.run_dir
        d.mkdir(parents=True, exist_ok=True)
        cfg.to_yaml(d / "config.yaml")
        (d / "metrics.json").write_text(json.dumps({"test": metrics, "validation": val_metrics}, indent=2))
        history = pd.DataFrame(result.history)
        history.insert(0, "epoch", np.arange(1, len(history) + 1))
        history.to_csv(d / "history.csv", index=False)

        if out.save_model:
            save_checkpoint(d / "model.pt", result.model, data.scaler, target=data.target,
                            label_scaler=cfg.features.scaler_labels, config=cfg.to_dict(),
                            extra={"metrics": metrics})
        if out.save_predictions:
            predictions.to_csv(d / "predictions.csv", index=False)
        if out.save_test_features:
            data.test.rows.to_csv(d / "test_features.csv", index=False)
        if out.save_features_csv:
            pd.concat([data.train.rows, data.val.rows, data.test.rows]).to_csv(d / "features_preprocessed.csv", index=False)
        if out.save_scaled_csv:
            for name, split in (("train", data.train), ("val", data.val), ("test", data.test)):
                df = pd.DataFrame(split.X, columns=data.scaler.output_names)
                df[CODE_COL], df[GROUP_COL] = split.meta[CODE_COL].values, split.meta[GROUP_COL].values
                df[f"{data.target}_scaled"] = split.y
                df.to_csv(d / f"{name}_scaled.csv", index=False)
        if out.save_plots:
            label = f"{data.target} ({cfg.features.scaler_labels}-scaled)"
            plots.plot_history(result.history, d / "loss_curve.png")
            plots.plot_predicted_vs_true(predictions[f"{data.target}_scaled"], predictions[PREDICTED_SCORE_COL],
                                         d / "pred_vs_true.png", title=f"{cfg.train.loss_fn}: predicted vs. true",
                                         y_label=label)
            plots.plot_density(predictions[f"{data.target}_scaled"], predictions[PREDICTED_SCORE_COL],
                               d / "pred_vs_true_density.png", y_label=label)
        if cfg.shap.enabled:
            from dl_model_pytorch.evaluation.shap_explain import explain

            X_named = pd.DataFrame(data.test.X, columns=data.feature_names)
            explain(result.model, X_named, cfg.shap, d / "shap", ids=data.test.meta[[CODE_COL, GROUP_COL]])
        logger.info("Run artifacts written to %s", d)


def _fmt(d: dict) -> str:
    return ", ".join(f"{k}={v:.4f}" if isinstance(v, float) and np.isfinite(v) else f"{k}={v}" for k, v in d.items())
