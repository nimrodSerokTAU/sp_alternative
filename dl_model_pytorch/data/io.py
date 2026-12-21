from __future__ import annotations

from pathlib import Path

import pandas as pd

from dl_model_pytorch.config.constants import CODE_COL, GROUP_COL


def read_features(path: str | Path) -> pd.DataFrame:
    """Read a features table (.csv or .parquet); id columns are read as strings."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path, dtype={CODE_COL: str, GROUP_COL: str})
    else:
        raise ValueError(f"Unsupported features file type '{suffix}': {path}")

    missing = {CODE_COL, GROUP_COL} - set(df.columns)
    if missing:
        raise ValueError(f"Features file is missing required columns {sorted(missing)}: {path}")
    df[CODE_COL] = df[CODE_COL].astype(str)
    df[GROUP_COL] = df[GROUP_COL].astype(str)
    return df
