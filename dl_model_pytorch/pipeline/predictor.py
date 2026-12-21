"""Inference with a saved checkpoint on any features table.

The checkpoint stores the feature list it was trained on, so the input file
may contain extra columns (they are ignored). Missing ones raise an error.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dl_model_pytorch.config.config import DataConfig
from dl_model_pytorch.config.constants import ALIGNER_COL, CODE_COL, GROUP_COL, PREDICTED_SCORE_COL
from dl_model_pytorch.data.dataset import label_groups
from dl_model_pytorch.data.io import read_features
from dl_model_pytorch.data.preprocess import preprocess
from dl_model_pytorch.data.scaling import scale_labels
from dl_model_pytorch.evaluation.metrics import evaluate_predictions
from dl_model_pytorch.training.checkpoint import load_checkpoint
from dl_model_pytorch.training.trainer import resolve_device

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    predictions: pd.DataFrame     # code1, code, predicted_score (+ true / scaled true score if available)
    metrics: dict                 # empty when the input has no labels
    X: np.ndarray                 # scaled feature matrix, row-aligned with predictions
    feature_names: list


class Predictor:
    def __init__(self, model_path: str | Path, device: str = "cpu"):
        self.model, self.scaler, self.checkpoint = load_checkpoint(model_path, resolve_device(device))
        self.target: str = self.checkpoint["target"]
        self.label_scaler: str = self.checkpoint["label_scaler"]
        self.top_k: int = self.checkpoint["config"]["train"]["top_k"]
        self.label_rank_by: str = self.checkpoint["config"]["features"].get("label_rank_by", "msa")

    @property
    def feature_names(self) -> list:
        return list(self.scaler.feature_names)

    def predict_table(self, df: pd.DataFrame, compute_metrics: bool = True) -> PredictionResult:
        """`df` must already be preprocessed (or be a raw table; see predict_file)."""
        X = self.scaler.transform(df)
        y_pred = self.model.predict(X)
        preds = df[[GROUP_COL, CODE_COL]].reset_index(drop=True).copy()
        preds[PREDICTED_SCORE_COL] = y_pred

        metrics: dict = {}
        if ALIGNER_COL in df.columns:
            preds[ALIGNER_COL] = df[ALIGNER_COL].to_numpy()
        if self.target in df.columns:
            y_scaled = scale_labels(df[self.target], label_groups(df, self.label_rank_by), self.label_scaler)
            preds[self.target] = df[self.target].to_numpy()
            preds[f"{self.target}_scaled"] = y_scaled
            if compute_metrics:
                metrics = evaluate_predictions(preds[GROUP_COL], y_scaled, y_pred, top_k=self.top_k,
                                               aligners=preds.get(ALIGNER_COL), y_raw=preds[self.target])
        return PredictionResult(preds, metrics, X, self.feature_names)

    @property
    def aligners(self):
        """Aligner filter the model was trained with (None = all aligners)."""
        return self.checkpoint["config"]["data"].get("aligners")

    def predict_file(self, features_file: str | Path, compute_metrics: bool = True,
                     apply_aligner_filter: bool = True) -> PredictionResult:
        """Predict a features file. Rows are filtered to the training aligners by default, because
        per-MSA rank scaling depends on which rows a group contains."""
        raw = read_features(features_file)
        missing = [c for c in self.feature_names if c not in raw.columns]
        if missing:
            raise ValueError(f"{features_file} lacks {len(missing)} features the model was trained on: {missing[:20]}")
        # inference: keep every row (no dedup filtering or balancing)
        data_cfg = DataConfig(features_file=str(features_file), true_score_name=self.target,
                              aligners=self.aligners if apply_aligner_filter else None)
        df = preprocess(raw, data_cfg, predict_mode=True, required_cols=self.feature_names)
        logger.info("Predicting %d rows (%d MSA groups) from %s", len(df), df[GROUP_COL].nunique(), features_file)
        return self.predict_table(df, compute_metrics)


def resolve_model_path(path: str | Path) -> Path:
    """A checkpoint file, or a run directory containing model.pt."""
    p = Path(path)
    return p / "model.pt" if p.is_dir() else p


class EnsemblePredictor:
    """Several checkpoints (e.g. the same configuration trained with different seeds) used as one model.

    The score of an MSA is the mean, over members, of its rank percentile within its code1 group
    under that member (rank / group size, so 1/n = best, 1 = worst). Averaging ranks rather than raw
    scores makes members with differently scaled outputs comparable. Lower = better and scores are
    relative within code1, as for a single model. Members' own scores are kept in `score_<i>`.

    `models`: checkpoint paths, run directories (containing model.pt) or loaded Predictors.
    """

    def __init__(self, models, device: str = "cpu"):
        models = list(models)
        if not models:
            raise ValueError("EnsemblePredictor needs at least one model")
        self.members = [m if isinstance(m, Predictor) else Predictor(resolve_model_path(m), device=device)
                        for m in models]
        paths = ["<loaded Predictor>" if isinstance(m, Predictor) else str(resolve_model_path(m)) for m in models]
        self.model_paths = paths
        first = self.members[0]
        for p, m in zip(paths[1:], self.members[1:]):
            if m.target != first.target:
                raise ValueError(f"{p} predicts {m.target}, {paths[0]} predicts {first.target}")
            if (m.aligners or None) != (first.aligners or None):
                logger.warning("%s was trained on aligners %s, %s on %s; filtering with the first",
                               p, m.aligners, paths[0], first.aligners)
        self.target = first.target
        self.label_scaler = first.label_scaler
        self.top_k = first.top_k
        self.label_rank_by = first.label_rank_by
        self.scaler = first.scaler  # for reporting only; every member scales its own features

    @property
    def feature_names(self) -> list:
        seen: dict = {}
        for m in self.members:
            seen.update(dict.fromkeys(m.feature_names))
        return list(seen)

    @property
    def aligners(self):
        return self.members[0].aligners

    def predict_table(self, df: pd.DataFrame, compute_metrics: bool = True) -> PredictionResult:
        df = df.reset_index(drop=True)
        groups = df[GROUP_COL]
        preds = df[[GROUP_COL, CODE_COL]].copy()
        ranks = []
        for i, m in enumerate(self.members):
            score = m.predict_table(df, compute_metrics=False).predictions[PREDICTED_SCORE_COL].to_numpy()
            preds[f"score_{i}"] = score
            ranks.append(pd.Series(score).groupby(groups).rank(method="average").to_numpy())
        # mean integer rank first, one division after: equal mean ranks stay exactly equal
        y_pred = np.mean(ranks, axis=0) / groups.map(groups.value_counts()).to_numpy()
        preds.insert(2, PREDICTED_SCORE_COL, y_pred)

        metrics: dict = {}
        if ALIGNER_COL in df.columns:
            preds[ALIGNER_COL] = df[ALIGNER_COL].to_numpy()
        if self.target in df.columns:
            y_scaled = scale_labels(df[self.target], label_groups(df, self.label_rank_by), self.label_scaler)
            preds[self.target] = df[self.target].to_numpy()
            preds[f"{self.target}_scaled"] = y_scaled
            if compute_metrics:
                metrics = evaluate_predictions(groups, y_scaled, y_pred, top_k=self.top_k,
                                               aligners=preds.get(ALIGNER_COL), y_raw=preds[self.target])
                metrics["n_members"] = len(self.members)
        return PredictionResult(preds, metrics, np.empty((len(df), 0)), self.feature_names)

    def predict_file(self, features_file: str | Path, compute_metrics: bool = True,
                     apply_aligner_filter: bool = True) -> PredictionResult:
        raw = read_features(features_file)
        missing = [c for c in self.feature_names if c not in raw.columns]
        if missing:
            raise ValueError(f"{features_file} lacks {len(missing)} features the models were trained on: {missing[:20]}")
        data_cfg = DataConfig(features_file=str(features_file), true_score_name=self.target,
                              aligners=self.aligners if apply_aligner_filter else None)
        df = preprocess(raw, data_cfg, predict_mode=True, required_cols=self.feature_names)
        logger.info("Predicting %d rows (%d MSA groups) from %s with an ensemble of %d models",
                    len(df), df[GROUP_COL].nunique(), features_file, len(self.members))
        return self.predict_table(df, compute_metrics)


def load_predictor(model_paths, device: str = "cpu"):
    """One path -> Predictor; several -> EnsemblePredictor. Paths may be run directories."""
    if isinstance(model_paths, (str, Path)):
        model_paths = [model_paths]
    paths = [resolve_model_path(p) for p in model_paths]
    return Predictor(paths[0], device=device) if len(paths) == 1 else EnsemblePredictor(paths, device=device)
