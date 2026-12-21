"""Row-level cleaning: aligner tagging, duplicate handling, dataset balancing."""
from __future__ import annotations

import logging

import pandas as pd

from dl_model_pytorch.config.config import DataConfig
from dl_model_pytorch.config.constants import ALIGNER_COL, CODE_COL, GROUP_COL, TAXA_COL

logger = logging.getLogger(__name__)

_NOT_MAFFT = ("muscle", "prank", "_true.fas", "true_tree.txt", "bali_phy", "baliphy", "original")


def assign_aligner(code: str, code1: str) -> str:
    """Infer which aligner produced an MSA from its file code."""
    if code == code1:
        return "true"
    code_l = code.lower()
    if not any(s in code_l for s in _NOT_MAFFT):
        return "mafft"
    if "muscle" in code_l:
        return "muscle"
    if "prank" in code_l:
        return "prank"
    if "bali_phy" in code_l or "baliphy" in code_l:
        return "baliphy"
    return "true"


def add_aligner_column(df: pd.DataFrame) -> pd.DataFrame:
    """Use the input's `aligner` column when present (lower-cased); otherwise infer it from the codes."""
    df = df.copy()
    derived = pd.Series([assign_aligner(c, c1) for c, c1 in zip(df[CODE_COL], df[GROUP_COL])], index=df.index)
    if ALIGNER_COL in df.columns:
        given = df[ALIGNER_COL].astype("string").str.strip().str.lower()
        df[ALIGNER_COL] = given.fillna(derived).astype(str)
    else:
        df[ALIGNER_COL] = derived
    return df


def filter_aligners(df: pd.DataFrame, aligners) -> pd.DataFrame:
    """Keep only rows of the given aligners (None = keep all)."""
    if not aligners:
        return df
    wanted = {a.lower() for a in aligners}
    unknown = wanted - set(df[ALIGNER_COL].unique())
    if unknown:
        raise ValueError(f"Aligners {sorted(unknown)} not found; available: {sorted(df[ALIGNER_COL].unique())}")
    out = df[df[ALIGNER_COL].isin(wanted)].copy()
    logger.info("Aligner filter %s: kept %d of %d rows", sorted(wanted), len(out), len(df))
    return out


def preprocess(df: pd.DataFrame, cfg: DataConfig, predict_mode: bool = False,
               required_cols: list | None = None) -> pd.DataFrame:
    """Clean a raw features table.

    predict_mode=True keeps every row (no dedup filtering, no balancing): use it for inference.
    required_cols: drop rows with missing values only in these columns (default: any column).
    """
    df = add_aligner_column(df)
    df = filter_aligners(df, cfg.aligners)
    target = cfg.true_score_name

    if target in df.columns and df[target].dtype == object:
        # e.g. RF distances that failed to compute are stored as "ERROR"
        df = df[df[target] != "ERROR"].copy()
        df[target] = df[target].astype(float)

    if not predict_mode:
        df = _handle_duplicates(df, cfg)
        if target != "RF_phangorn_norm":
            df = _balance(df, cfg)

    n_before = len(df)
    df = df.dropna(subset=required_cols)
    if len(df) < n_before:
        logger.info("Dropped %d rows with missing values", n_before - len(df))
    return df.reset_index(drop=True)


def _handle_duplicates(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    content_cols = [c for c in df.columns if c != CODE_COL]
    deduped = df.drop_duplicates(subset=content_cols)
    if cfg.deduplicated:
        return deduped

    # Keep duplicates, but drop MSA groups left with too few distinct rows.
    sizes = deduped.groupby(GROUP_COL).size()
    too_small = sizes[sizes < cfg.min_rows_per_code_after_dedup].index
    if len(too_small):
        logger.info("Removing %d MSA groups with < %d distinct rows. Examples: %s",
                    len(too_small), cfg.min_rows_per_code_after_dedup, list(too_small[:10]))
    return df[~df[GROUP_COL].isin(too_small)].copy()


def _balance(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Simulated data: keep the same number of MSA groups for every taxa count.
    Empirical data: only drop groups with too few alternative MSAs."""
    counts = df[GROUP_COL].value_counts()
    threshold = cfg.number_of_msas_threshold_empirical if cfg.empirical else cfg.number_of_msas_threshold_simulated
    df = df[df[GROUP_COL].isin(counts[counts >= threshold].index)].copy()
    if cfg.empirical:
        return df

    groups_per_taxa = df[[GROUP_COL, TAXA_COL]].drop_duplicates().groupby(TAXA_COL)[GROUP_COL].unique()
    n_keep = int(min(len(g) for g in groups_per_taxa))
    selected: set[str] = set()
    for _, groups in groups_per_taxa.items():
        selected.update(pd.Series(groups).sample(n=n_keep, random_state=cfg.random_state).tolist())

    logger.info("Balanced by taxa: %d MSA groups per taxa value, %d groups total", n_keep, len(selected))
    return df[df[GROUP_COL].isin(selected)].copy()
