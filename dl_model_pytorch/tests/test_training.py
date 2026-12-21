import numpy as np
import pytest
import torch

from dl_model_pytorch.config.config import TrainConfig
from dl_model_pytorch.training import losses
from dl_model_pytorch.training.batching import PerMSABatchSampler, RandomBatchSampler, group_chunks
from dl_model_pytorch.training.model import MLPRegressor


def test_per_msa_batches_are_single_group_and_full():
    groups = np.array(["a"] * 50 + ["b"] * 33 + ["c"] * 10)   # c has <= batch_size rows -> skipped
    s = PerMSABatchSampler(groups, batch_size=16, seed=0)
    batches = list(s)
    assert len(batches) == 50 // 16 + 33 // 16
    for b in batches:
        assert len(b) == 16
        assert len(set(groups[b])) == 1
    assert "c" not in {groups[b[0]] for b in batches}


def test_mixed_batches_and_repeats():
    groups = np.array(["a"] * 50 + ["b"] * 40)
    s = PerMSABatchSampler(groups, batch_size=16, only_intra_msa=False, repeats=2, seed=0)
    batches = list(s)
    intra = 2 * (50 // 16 + 40 // 16)
    leftovers = 2 * (50 % 16 + 40 % 16)
    assert len(batches) == intra + leftovers // 16


def test_per_aligner_batches():
    groups = np.array(["a"] * 60)
    aligners = np.array(["mafft"] * 40 + ["prank"] * 18 + ["true"] * 2)
    s = PerMSABatchSampler(groups, batch_size=8, aligners=aligners, per_aligner=True, seed=0)
    for b in s:
        assert len(set(aligners[b])) == 1 and aligners[b[0]] != "true"


def test_random_per_aligner_batches():
    groups = np.repeat(["a", "b", "c"], 30)
    aligners = np.tile(["mafft"] * 12 + ["prank"] * 17 + ["true"], 3)
    s = RandomBatchSampler(len(groups), 8, seed=0, aligners=aligners, per_aligner=True)
    batches = list(s)
    assert len(batches) == len(s)
    rows = np.concatenate(batches)
    assert sorted(rows.tolist()) == sorted(np.flatnonzero(aligners != "true").tolist())
    for b in batches:
        assert len(set(aligners[b])) == 1
    assert any(len(set(groups[b])) > 1 for b in batches)   # mixes MSA groups


def test_sampler_errors_when_no_batches():
    with pytest.raises(ValueError):
        PerMSABatchSampler(np.array(["a"] * 5), batch_size=8)


def test_group_chunks_cover_all_rows():
    groups = np.array(["a"] * 20 + ["b"] * 7)
    chunks = group_chunks(groups, 8)
    assert sorted(np.concatenate(chunks).tolist()) == list(range(27))


def test_random_sampler_covers_all_rows():
    assert sorted(np.concatenate(list(RandomBatchSampler(25, 8, seed=0))).tolist()) == list(range(25))


def test_custom_mse_matches_definition():
    target = torch.tensor([0.5, 0.1, 0.9, 0.0, 0.3])
    pred = torch.tensor([0.4, 0.3, 0.7, 0.2, 0.3])
    got = losses.custom_mse(pred, target, top_k=2, mse_weight=1.0, ranking_weight=0.5)
    mse = torch.mean((pred - target) ** 2)
    top2 = torch.tensor([3, 1])   # smallest targets
    expected = mse + 0.5 * torch.mean((pred[top2] - target[top2]) ** 2)
    assert torch.isclose(got, expected)


@pytest.mark.parametrize("name", losses.LOSS_NAMES)
def test_every_loss_is_finite_and_differentiable(name):
    torch.manual_seed(0)
    cfg = TrainConfig(loss_fn=name)
    fn = losses.build_loss(cfg)
    pred = torch.rand(16, requires_grad=True)
    target = torch.rand(16)
    value = fn(pred, target)
    value.backward()
    assert torch.isfinite(value) and pred.grad is not None


def test_ranking_losses_prefer_correct_order():
    target = torch.linspace(0, 1, 10)
    for name in ["ranknet_loss", "kendall_loss", "weighted_ranknet_loss", "listnet_loss",
                 "approx_ndcg_loss", "hybrid_mse_approx_ndcg_loss"]:
        fn = losses.build_loss(TrainConfig(loss_fn=name))
        assert fn(target * 3, target) < fn(-target * 3, target), name


def test_listwise_losses_focus_on_best():
    """Lower target = better: swapping the two best rows must cost more than swapping the two worst."""
    target = torch.linspace(0, 1, 10)
    swap_best, swap_worst = target.clone(), target.clone()
    swap_best[[0, 1]] = target[[1, 0]]
    swap_worst[[8, 9]] = target[[9, 8]]
    for name in ["listnet_loss", "approx_ndcg_loss"]:
        fn = losses.build_loss(TrainConfig(loss_fn=name))
        assert fn(swap_best * 5, target) > fn(swap_worst * 5, target), name


def test_model_shapes_and_penalty():
    m = MLPRegressor(5, [8, 0, 4], dropout=0.1)
    assert m.hidden_units == [8, 4]
    assert m(torch.rand(3, 5)).shape == (3,)
    assert float(m.weight_penalty(0, 0)) == 0
    assert float(m.weight_penalty(1e-3, 1e-3)) > 0
    assert m.predict(np.random.rand(7, 5)).shape == (7,)


def test_listnet_top_focuses_on_best():
    target = torch.linspace(0, 1, 20)
    swap_best, swap_worst = target.clone(), target.clone()
    swap_best[[0, 1]] = target[[1, 0]]
    swap_worst[[18, 19]] = target[[19, 18]]
    fn = losses.build_loss(TrainConfig(loss_fn="listnet_top", listnet_temperature=0.05))
    assert fn(target, target) <= fn(swap_worst, target) < fn(swap_best, target)   # bottom swaps ~free
    assert fn(swap_best, target) - fn(target, target) > 100 * (fn(swap_worst, target) - fn(target, target))
    hybrid = losses.build_loss(TrainConfig(loss_fn="hybrid_mse_listnet_top"))
    assert hybrid(target, target) < hybrid(-target, target)


def test_population_sampler():
    from dl_model_pytorch.training.batching import PopulationBatchSampler
    groups = np.repeat(["a", "b", "c"], [50, 30, 3])
    aligners = np.where(np.arange(83) % 10 == 0, "true", "mafft")
    s = PopulationBatchSampler(groups, min_size=5, max_size=20, repeats=3, aligners=aligners, seed=0)
    batches = list(s)
    assert len(batches) == len(s) == 9
    for b in batches:
        assert len(set(groups[b])) == 1                       # one MSA group per population
        assert "true" not in set(aligners[b])                 # the true MSA is never a candidate
        assert len(b) == len(set(b))                          # no duplicates
        n_cand = int(((groups == groups[b[0]]) & (aligners != "true")).sum())
        assert min(5, n_cand) <= len(b) <= min(20, n_cand)
    whole = PopulationBatchSampler(groups, min_size=10 ** 9, repeats=1, aligners=aligners, fixed=True)
    assert sorted(len(b) for b in whole._batches) == [2, 27, 45]


def test_rank_pct_matches_rank_within_groups():
    import pandas as pd
    from dl_model_pytorch.data.scaling import rank_within_groups, zscore_within_groups
    from dl_model_pytorch.training.trainer import rank_pct, zscore
    rng = np.random.default_rng(0)
    x = np.round(rng.normal(size=(40, 70)), 1)                 # ties included
    x[:, 3] = 1.0                                              # constant column
    g = pd.Series(["g"] * 40)
    df = pd.DataFrame(x)
    expect_rank = rank_within_groups(df, g).to_numpy()
    expect_z = zscore_within_groups(df, g).to_numpy()
    xt = torch.tensor(x, dtype=torch.float64)
    assert np.allclose(rank_pct(xt).numpy(), expect_rank)
    assert np.allclose(zscore(xt).numpy(), expect_z)
    # re-ranking already rank-scaled values = ranking the raw values
    assert np.allclose(rank_pct(torch.tensor(expect_rank)).numpy(), expect_rank)
    assert np.allclose(rank_pct(xt[:, 0]).numpy(), expect_rank[:, 0])
