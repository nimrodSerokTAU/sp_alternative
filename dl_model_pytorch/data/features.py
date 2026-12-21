"""Choose which columns are model inputs. Works with any feature set: by default
every numeric column that is not a label or identifier is a feature."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from dl_model_pytorch.config.config import FeatureConfig
from dl_model_pytorch.config.constants import FEATURE_PRESETS, ID_COLS, LABEL_COLS

logger = logging.getLogger(__name__)


def select_feature_columns(train_df: pd.DataFrame, cfg: FeatureConfig) -> list[str]:
    """Decide the feature columns from the training data only."""
    if cfg.include is not None:
        include = FEATURE_PRESETS[cfg.include] if isinstance(cfg.include, str) else list(cfg.include)
        missing = [c for c in include if c not in train_df.columns]
        if missing:
            raise ValueError(f"Requested feature columns not found: {missing}")
        cols = [c for c in include if c not in cfg.exclude]
    else:
        non_features = set(LABEL_COLS) | set(ID_COLS) | set(cfg.exclude)
        candidates = [c for c in train_df.columns if c not in non_features]
        non_numeric = [c for c in candidates if not pd.api.types.is_numeric_dtype(train_df[c])]
        if non_numeric:
            logger.warning("Ignoring non-numeric columns: %s", non_numeric)
        cols = [c for c in candidates if c not in non_numeric]

    if cfg.remove_correlated:
        cols = _drop_correlated(train_df[cols], cfg.corr_threshold)

    if not cols:
        raise ValueError("No feature columns selected")
    logger.info("Using %d feature columns", len(cols))
    return cols


def _drop_correlated(X: pd.DataFrame, threshold: float) -> list[str]:
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    to_drop = [c for c in upper.columns if (upper[c] > threshold).any()]
    if to_drop:
        logger.info("Dropping %d correlated features (|r| > %.2f): %s", len(to_drop), threshold, to_drop)
    return [c for c in X.columns if c not in to_drop]
