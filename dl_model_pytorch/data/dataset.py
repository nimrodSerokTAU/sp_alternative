"""Turn a features table into scaled train / validation / test splits.

All splits are made on whole MSA groups (code1), so no MSA group is ever
shared between train, validation and test.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from dl_model_pytorch.config.config import DataConfig, ExperimentConfig
from dl_model_pytorch.config.constants import ALIGNER_COL, CODE_COL, GROUP_COL
from dl_model_pytorch.data.features import select_feature_columns
from dl_model_pytorch.data.io import read_features
from dl_model_pytorch.data.preprocess import preprocess
from dl_model_pytorch.data.scaling import FeatureScaler, scale_labels

logger = logging.getLogger(__name__)


@dataclass
class Split:
    X: np.ndarray            # (n, n_features) float32, scaled
    y: np.ndarray            # (n,) float32, scaled labels
    y_raw: np.ndarray        # (n,) float64, labels before scaling
    meta: pd.DataFrame       # code, code1, aligner (row-aligned with X)
    rows: pd.DataFrame       # unscaled input rows

    def __len__(self) -> int:
        return len(self.y)

    @property
    def groups(self) -> np.ndarray:
        return self.meta[GROUP_COL].to_numpy()

    @property
    def aligners(self) -> np.ndarray:
        return self.meta[ALIGNER_COL].to_numpy()


@dataclass
class PreparedData:
    train: Split
    val: Split
    test: Split
    scaler: FeatureScaler
    target: str

    @property
    def feature_names(self) -> list:
        return list(self.scaler.feature_names)


def read_group_list(path: str) -> set:
    """code1 values from a CSV with a code1 column, or from a plain list (one per line)."""
    head = pd.read_csv(path, nrows=0)
    if GROUP_COL in head.columns:
        values = pd.read_csv(path, usecols=[GROUP_COL], dtype={GROUP_COL: str})[GROUP_COL]
    else:
        values = pd.read_csv(path, header=None, dtype=str)[0]
    return set(values.dropna().astype(str).str.strip())


def load_table(cfg: DataConfig) -> pd.DataFrame:
    df = read_features(cfg.features_file)
    logger.info("Read %d rows, %d MSA groups from %s", len(df), df[GROUP_COL].nunique(), cfg.features_file)
    if cfg.groups_file:
        keep = read_group_list(cfg.groups_file)
        missing = keep - set(df[GROUP_COL].astype(str))
        df = df[df[GROUP_COL].astype(str).isin(keep)].reset_index(drop=True)
        logger.info("groups_file %s: kept %d rows, %d MSA groups (%d listed groups not in the features file)",
                    cfg.groups_file, len(df), df[GROUP_COL].nunique(), len(missing))
    df = preprocess(df, cfg)
    logger.info("After preprocessing: %d rows, %d MSA groups", len(df), df[GROUP_COL].nunique())
    return df


def split_groups(df: pd.DataFrame, cfg: DataConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = np.sort(df[GROUP_COL].unique())
    if cfg.test_groups_file:
        listed = read_group_list(cfg.test_groups_file)
        is_test = np.array([str(g) in listed for g in groups])
        train_groups, test_groups = groups[~is_test], groups[is_test]
        logger.info("test_groups_file %s: %d test groups (%d listed groups are not in the data)",
                    cfg.test_groups_file, len(test_groups), len(listed) - len(test_groups))
    else:
        train_groups, test_groups = train_test_split(groups, test_size=cfg.test_size, random_state=cfg.random_state)

    if cfg.train_fraction < 1.0:
        rng = np.random.default_rng(cfg.random_state)
        n_keep = max(2, int(round(len(train_groups) * cfg.train_fraction)))
        train_groups = rng.choice(train_groups, size=n_keep, replace=False)

    fit_groups, val_groups = train_test_split(train_groups, test_size=cfg.val_size, random_state=cfg.val_random_state)
    pick = lambda g: df[df[GROUP_COL].isin(set(g))].reset_index(drop=True)  # noqa: E731
    fit_df, val_df, test_df = pick(fit_groups), pick(val_groups), pick(test_groups)
    logger.info("MSA groups: train=%d val=%d test=%d | rows: train=%d val=%d test=%d",
                len(fit_groups), len(val_groups), len(test_groups), len(fit_df), len(val_df), len(test_df))
    return fit_df, val_df, test_df


def prepare_cv_folds(cfg: ExperimentConfig, n_folds: int, table: pd.DataFrame | None = None,
                     seed: int | None = None) -> list[PreparedData]:
    """Group k-fold over the train + validation MSA groups; the test groups stay held out (the same
    as in prepare_data). Fold i validates on the i-th part and trains on the rest, with the
    feature scaler refitted on its own training groups."""
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    if table is None:
        table = load_table(cfg.data)
    target = cfg.data.true_score_name
    fit_df, val_df, test_df = split_groups(table, cfg.data)
    pool = pd.concat([fit_df, val_df], ignore_index=True)
    groups = np.sort(pool[GROUP_COL].unique())
    rng = np.random.default_rng(cfg.data.val_random_state if seed is None else seed)
    parts = np.array_split(rng.permutation(groups), n_folds)
    kind, by = cfg.features.scaler_labels, cfg.features.label_rank_by
    folds = []
    for i, part in enumerate(parts):
        is_val = pool[GROUP_COL].isin(set(part))
        tr, va = pool[~is_val].reset_index(drop=True), pool[is_val].reset_index(drop=True)
        feature_cols = select_feature_columns(tr, cfg.features)
        scaler = FeatureScaler(cfg.features.scaler_features, feature_cols, GROUP_COL).fit(tr)
        folds.append(PreparedData(train=make_split(tr, scaler, target, kind, by),
                                  val=make_split(va, scaler, target, kind, by),
                                  test=make_split(test_df, scaler, target, kind, by),
                                  scaler=scaler, target=target))
        logger.info("CV fold %d/%d: train=%d groups, val=%d groups", i + 1, n_folds,
                    tr[GROUP_COL].nunique(), len(part))
    return folds


def label_groups(df: pd.DataFrame, label_rank_by: str = "msa") -> pd.Series:
    """Group key used for per-group label scaling."""
    if label_rank_by == "msa":
        return df[GROUP_COL]
    if label_rank_by == "msa_aligner":
        return df[GROUP_COL].astype(str) + "|" + df[ALIGNER_COL].astype(str)
    raise ValueError(f"Unknown label_rank_by '{label_rank_by}'")


def make_split(df: pd.DataFrame, scaler: FeatureScaler, target: str, label_scaler: str,
               label_rank_by: str = "msa") -> Split:
    has_target = target in df.columns
    y_raw = df[target].to_numpy(dtype=np.float64) if has_target else np.full(len(df), np.nan)
    y = (scale_labels(df[target], label_groups(df, label_rank_by), label_scaler) if has_target
         else y_raw.astype(np.float32))
    meta = df[[CODE_COL, GROUP_COL, ALIGNER_COL]].reset_index(drop=True)
    return Split(X=scaler.transform(df), y=y, y_raw=y_raw, meta=meta, rows=df)


def prepare_data(cfg: ExperimentConfig, table: pd.DataFrame | None = None) -> PreparedData:
    """Build scaled splits. Pass `table` (from load_table) to skip re-reading the file."""
    if table is None:
        table = load_table(cfg.data)
    target = cfg.data.true_score_name
    if target not in table.columns:
        raise ValueError(f"Target column '{target}' not in the features table")

    fit_df, val_df, test_df = split_groups(table, cfg.data)
    feature_cols = select_feature_columns(fit_df, cfg.features)
    scaler = FeatureScaler(cfg.features.scaler_features, feature_cols, GROUP_COL).fit(fit_df)
    kind, by = cfg.features.scaler_labels, cfg.features.label_rank_by
    return PreparedData(
        train=make_split(fit_df, scaler, target, kind, by),
        val=make_split(val_df, scaler, target, kind, by),
        test=make_split(test_df, scaler, target, kind, by),
        scaler=scaler,
        target=target,
    )
