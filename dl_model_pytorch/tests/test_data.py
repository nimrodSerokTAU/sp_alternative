import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from dl_model_pytorch.config.config import DataConfig, ExperimentConfig, FeatureConfig
from dl_model_pytorch.data.dataset import prepare_data
from dl_model_pytorch.data.features import select_feature_columns
from dl_model_pytorch.data.preprocess import assign_aligner, preprocess
from dl_model_pytorch.data.scaling import FeatureScaler, rank_within_groups, scale_labels, zscore_within_groups


def _reference_rank(values, groups):
    """The original dl_model implementation (scipy rankdata per group)."""
    out = np.zeros(len(values))
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        v = values[idx]
        out[idx] = 0.0 if len(v) == 1 else (rankdata(v, method="average") - 1) / (len(v) - 1)
    return out


def test_rank_matches_original_implementation():
    rng = np.random.default_rng(0)
    groups = pd.Series(rng.choice(["a", "b", "c", "single"], size=200, p=[0.4, 0.3, 0.295, 0.005]))
    values = pd.Series(rng.integers(0, 10, size=200).astype(float))   # many ties
    got = rank_within_groups(values, groups).to_numpy()
    np.testing.assert_allclose(got, _reference_rank(values.to_numpy(), groups.to_numpy()))


def test_singleton_group_maps_to_zero():
    out = rank_within_groups(pd.Series([5.0, 1.0, 2.0]), pd.Series(["a", "b", "b"]))
    assert out.tolist() == [0.0, 0.0, 1.0]


def test_zscore_within_groups():
    v = pd.Series([1.0, 2.0, 3.0, 7.0, 7.0])
    g = pd.Series(["a", "a", "a", "b", "b"])
    out = zscore_within_groups(v, g).to_numpy()
    np.testing.assert_allclose(out[:3], (np.array([1, 2, 3]) - 2) / np.std([1, 2, 3]))
    np.testing.assert_allclose(out[3:], 0.0)   # zero variance -> 0


def test_standard_scaler_roundtrip(table):
    s = FeatureScaler("standard", ["feat_a", "feat_b"]).fit(table)
    X = s.transform(table)
    np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-5)
    s2 = FeatureScaler.from_dict(s.to_dict())
    np.testing.assert_allclose(s2.transform(table), X)


def test_label_scaling_kinds(table):
    raw = scale_labels(table["dseq_from_true"], table["code1"], "standard")
    np.testing.assert_allclose(raw, table["dseq_from_true"].to_numpy(), rtol=1e-6)
    ranked = scale_labels(table["dseq_from_true"], table["code1"], "rank")
    assert ranked.min() == 0.0 and ranked.max() == 1.0


def test_feature_selection_is_generic(table):
    table = table.assign(new_feature=1.0, a_text_column="x")
    cols = select_feature_columns(table, FeatureConfig())
    assert "new_feature" in cols
    for c in ("code", "code1", "dseq_from_true", "ssp_from_true", "dpos_from_true", "a_text_column"):
        assert c not in cols
    assert "feat_noise" not in select_feature_columns(table, FeatureConfig(exclude=["feat_noise"]))
    assert select_feature_columns(table, FeatureConfig(include=["feat_a"])) == ["feat_a"]


def test_assign_aligner():
    assert assign_aligner("G1", "G1") == "true"
    assert assign_aligner("MSA.MAFFT.aln.alt_3", "G1") == "mafft"
    assert assign_aligner("MSA.MUSCLE.aln.best.1.fas", "G1") == "muscle"
    assert assign_aligner("prank_x", "G1") == "prank"
    assert assign_aligner("bali_phy_1", "G1") == "baliphy"


def test_balancing_equalises_groups_per_taxa(table):
    table = table[~((table.taxa_num == 10) & (table.code1.isin(["G0", "G3"])))]
    df = preprocess(table, DataConfig(random_state=0))
    per_taxa = df.groupby("taxa_num")["code1"].nunique()
    assert per_taxa.nunique() == 1


def test_splits_are_disjoint_by_group(small_cfg):
    data = prepare_data(small_cfg)
    tr, va, te = set(data.train.groups), set(data.val.groups), set(data.test.groups)
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert data.train.X.dtype == np.float32
    assert data.train.X.min() >= 0 and data.train.X.max() <= 1   # rank-scaled


def test_unknown_config_key_rejected():
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict({"train": {"batchsize": 3}})
