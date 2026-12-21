import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dl_model_pytorch.config.config import ExperimentConfig  # noqa: E402
from dl_model_pytorch.config.constants import SOP_SCORE_PROTEIN  # noqa: E402


def make_table(n_groups: int = 24, rows_per_group: int = 90, seed: int = 0) -> pd.DataFrame:
    """Synthetic features table: the label depends on two features inside each group."""
    rng = np.random.default_rng(seed)
    parts = []
    for g in range(n_groups):
        n = rows_per_group
        codes = [f"MSA.MAFFT.aln.alt_{i}" for i in range(n - 4)]
        codes[:20] = [f"prank_alt_{i}" for i in range(20)]
        codes[20:40] = [f"muscle_alt_{i}" for i in range(20)]
        codes += ["MSA.MAFFT.aln.With_Names", "MSA.PRANK.aln.best.fas", "MSA.MUSCLE.aln.best.1.fas", f"G{g}"]
        f1, f2, noise = rng.normal(size=(3, n))
        offset = rng.normal() * 5                      # group-level shift: only ranks are informative
        label = 0.1 + 0.05 * (f1 + 0.5 * f2) + 0.01 * noise + 0.2 * rng.random()
        parts.append(pd.DataFrame({
            "code1": f"G{g}", "code": codes, "taxa_num": 10 + (g % 3) * 5,
            "dseq_from_true": label, "ssp_from_true": label * 2, "dpos_from_true": label * 3,
            "feat_a": f1 + offset, "feat_b": f2 * 3 + offset, "feat_noise": rng.normal(size=n),
            SOP_SCORE_PROTEIN: -label + 0.05 * rng.normal(size=n),
        }))
    return pd.concat(parts, ignore_index=True)


@pytest.fixture
def table() -> pd.DataFrame:
    return make_table()


@pytest.fixture
def features_csv(tmp_path, table) -> Path:
    path = tmp_path / "features.csv"
    table.to_csv(path, index=False)
    return path


@pytest.fixture
def small_cfg(tmp_path, features_csv) -> ExperimentConfig:
    return ExperimentConfig.from_dict({
        "data": {"features_file": str(features_csv), "random_state": 1},
        "model": {"hidden_units": [16, 8], "dropout": 0.1},
        "train": {"epochs": 4, "batch_size": 16, "learning_rate": 0.01},
        "output": {"out_dir": str(tmp_path / "out"), "run_id": "test", "verbose": False},
        "shap": {"enabled": False, "sample_n": 30, "background_n": 10},
    })
