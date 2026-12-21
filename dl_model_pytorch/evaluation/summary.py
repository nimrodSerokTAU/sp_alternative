"""Describe a features table: MSA groups per taxa count and rows per aligner."""
from __future__ import annotations

import pandas as pd

from dl_model_pytorch.config.constants import ALIGNER_COL, CODE_COL, GROUP_COL, TAXA_COL


def summarize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """One row per taxa count: number of MSA groups, and mean alternatives per group for each aligner."""
    per_group = df.groupby([TAXA_COL, GROUP_COL, ALIGNER_COL])[CODE_COL].nunique().unstack(fill_value=0)
    out = per_group.groupby(level=TAXA_COL).mean().add_prefix("mean_n_")
    out.insert(0, "n_groups", df.groupby(TAXA_COL)[GROUP_COL].nunique())
    out.insert(1, "n_rows", df.groupby(TAXA_COL).size())
    return out.reset_index()
