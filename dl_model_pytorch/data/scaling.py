"""Feature and label scaling.

Feature scalers
  standard : global z-score fitted on the training rows (model1)
  rank     : per-MSA rank percentile, (rank - 1) / (n - 1) with average ties (model2)
  zscore   : per-MSA z-score

Label scalers
  standard : raw labels, unchanged (model1)
  rank     : per-MSA rank percentile (model2)
  zscore   : per-MSA z-score

Per-MSA scalers are stateless. The standard scaler stores mean/std, which are
written into the model checkpoint, so no separate scaler file is needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

SCALER_TYPES = ("standard", "rank", "zscore")


def rank_within_groups(values: pd.DataFrame | pd.Series, groups: pd.Series):
    if not values.index.equals(groups.index):
        raise ValueError("values and groups must share the same index")
    ranks = values.groupby(groups).rank(method="average")
    sizes = groups.map(groups.value_counts()).astype(np.float64)
    denom = (sizes - 1.0).where(sizes > 1, np.nan)
    if isinstance(ranks, pd.DataFrame):
        scaled = ranks.sub(1.0).div(denom, axis=0)
    else:
        scaled = (ranks - 1.0) / denom
    return scaled.fillna(0.0)


def zscore_within_groups(values: pd.DataFrame | pd.Series, groups: pd.Series):
    if not values.index.equals(groups.index):
        raise ValueError("values and groups must share the same index")
    grouped = values.groupby(groups)
    mean = grouped.transform("mean")
    std = grouped.transform("std", ddof=0)
    scaled = (values - mean) / std.where(std > 0, np.nan)
    return scaled.fillna(0.0)


@dataclass
class FeatureScaler:
    kind: str
    feature_names: list
    group_col: str = "code1"
    mean_: Optional[list] = None
    scale_: Optional[list] = None

    def __post_init__(self):
        if self.kind not in SCALER_TYPES:
            raise ValueError(f"Unknown feature scaler '{self.kind}', expected one of {SCALER_TYPES}")

    def fit(self, df: pd.DataFrame) -> "FeatureScaler":
        if self.kind == "standard":
            X = df[self.feature_names].to_numpy(dtype=np.float64)
            mean = X.mean(axis=0)
            std = X.std(axis=0)
            std[std == 0] = 1.0
            self.mean_, self.scale_ = mean.tolist(), std.tolist()
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_names if c not in df.columns]
        if missing:
            raise ValueError(f"Input is missing {len(missing)} feature columns the model needs: {missing[:20]}")
        X = df[self.feature_names]
        if self.kind == "standard":
            if self.mean_ is None:
                raise RuntimeError("Standard scaler has not been fitted")
            out = (X.to_numpy(dtype=np.float64) - np.asarray(self.mean_)) / np.asarray(self.scale_)
        elif self.kind == "rank":
            out = rank_within_groups(X, df[self.group_col]).to_numpy()
        else:
            out = zscore_within_groups(X.astype(np.float64), df[self.group_col]).to_numpy()
        return out.astype(np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    @property
    def output_names(self) -> list:
        return list(self.feature_names) if self.kind == "standard" else [f"{f}_{self.kind}" for f in self.feature_names]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "feature_names": list(self.feature_names), "group_col": self.group_col,
                "mean_": self.mean_, "scale_": self.scale_}

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureScaler":
        return cls(**d)


def scale_labels(y: pd.Series, groups: pd.Series, kind: str) -> np.ndarray:
    y = y.astype(np.float64)
    if kind == "standard":
        out = y
    elif kind == "rank":
        out = rank_within_groups(y, groups)
    elif kind == "zscore":
        out = zscore_within_groups(y, groups)
    else:
        raise ValueError(f"Unknown label scaler '{kind}', expected one of {SCALER_TYPES}")
    return out.to_numpy(dtype=np.float32)
