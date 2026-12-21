import json

import pytest

import numpy as np
import pandas as pd

from dl_model_pytorch.config.config import ExperimentConfig
from dl_model_pytorch.config.constants import SOP_SCORE_PROTEIN
from dl_model_pytorch.evaluation.metrics import evaluate_predictions, top_n_hit_rate
from dl_model_pytorch.evaluation.pick_best import PickBest, PickBestConfig, _winner
from dl_model_pytorch.pipeline.experiment import Experiment
from dl_model_pytorch.pipeline.predictor import Predictor
from dl_model_pytorch.pipeline.tuning import tune


def test_train_predict_roundtrip(small_cfg):
    res = Experiment(small_cfg).run()
    d = res.run_dir
    for name in ("model.pt", "metrics.json", "history.csv", "predictions.csv", "test_features.csv",
                 "config.yaml", "loss_curve.png", "pred_vs_true.png"):
        assert (d / name).exists(), name
    assert res.metrics["avg_per_msa_corr"] > 0.5            # the signal is easy to learn
    assert {"val_spearman", "val_kendall"} <= set(res.train.history)

    # the saved config reproduces the run config
    assert ExperimentConfig.from_yaml(d / "config.yaml").to_dict() == small_cfg.to_dict()

    # reloading the checkpoint and predicting the test rows gives the same predictions
    pred = Predictor(d / "model.pt").predict_file(d / "test_features.csv")
    saved = pd.read_csv(d / "predictions.csv", dtype={"code": str, "code1": str})
    merged = saved.merge(pred.predictions, on=["code1", "code"], suffixes=("_train", "_reload"))
    assert len(merged) == len(saved)
    np.testing.assert_allclose(merged.predicted_score_train, merged.predicted_score_reload, atol=1e-5)
    assert abs(pred.metrics["avg_per_msa_corr"] - res.metrics["avg_per_msa_corr"]) < 1e-6


def test_predictor_ignores_extra_columns(small_cfg, tmp_path):
    res = Experiment(small_cfg).run()
    rows = pd.read_csv(res.run_dir / "test_features.csv", dtype={"code": str, "code1": str})
    rows["brand_new_feature"] = np.nan          # unrelated column with NaNs must not drop rows
    path = tmp_path / "with_extra.csv"
    rows.to_csv(path, index=False)
    assert len(Predictor(res.run_dir / "model.pt").predict_file(path).predictions) == len(rows)


def test_model1_configuration(small_cfg):
    cfg = small_cfg.replace(features={"scaler_features": "standard", "scaler_labels": "standard"},
                            train={"loss_fn": "mse", "batch_generation": "random"},
                            output={"run_id": "m1"})
    res = Experiment(cfg).run()
    pred = Predictor(res.run_dir / "model.pt").predict_file(res.run_dir / "test_features.csv")
    assert np.isfinite(pred.metrics["mse"])


def test_aligner_specific_model(small_cfg, tmp_path):
    cfg = small_cfg.replace(data={"aligners": ["mafft"]}, train={"batch_size": 8}, output={"run_id": "mafft"})
    res = Experiment(cfg).run()
    test_rows = pd.read_csv(res.run_dir / "test_features.csv")
    assert set(test_rows.aligner) == {"mafft"}
    # predicting a file with all aligners re-applies the MAFFT filter (unless disabled)
    full = pd.read_csv(small_cfg.data.features_file, dtype={"code": str, "code1": str})
    full = full[full.code1.isin(test_rows.code1.astype(str).unique())]
    path = tmp_path / "all_aligners.csv"
    full.to_csv(path, index=False)
    p = Predictor(res.run_dir / "model.pt")
    assert len(p.predict_file(path).predictions) == len(test_rows)
    assert len(p.predict_file(path, apply_aligner_filter=False).predictions) == len(full)


def test_label_rank_by_msa_aligner_and_within_aligner_metrics(small_cfg):
    cfg = small_cfg.replace(features={"label_rank_by": "msa_aligner"}, output={"run_id": "msa_aligner"})
    res = Experiment(cfg).run()
    preds = res.predictions.merge(pd.read_csv(res.run_dir / "test_features.csv", dtype={"code": str, "code1": str})
                                  [["code", "code1", "aligner"]], on=["code", "code1"])
    # every (group, aligner) with >1 row spans the full 0..1 rank range
    rng = preds[preds.aligner != "true"].groupby(["code1", "aligner"])["dseq_from_true_scaled"].agg(["min", "max"])
    assert (rng["min"] == 0).all() and (rng["max"] == 1).all()
    for k in ("within_mafft_spearman", "within_prank_spearman", "within_aligner_spearman"):
        assert k in res.metrics
    pred = Predictor(res.run_dir / "model.pt").predict_file(res.run_dir / "test_features.csv")
    assert abs(pred.metrics["within_aligner_spearman"] - res.metrics["within_aligner_spearman"]) < 1e-6


def test_given_aligner_column_is_used(table):
    from dl_model_pytorch.config.config import DataConfig
    from dl_model_pytorch.data.preprocess import preprocess
    t = table.assign(aligner="MAFFT")
    t.loc[t.index[:10], "aligner"] = "Prank"
    df = preprocess(t, DataConfig(aligners=["prank"]), predict_mode=True)
    assert len(df) == 10 and set(df.aligner) == {"prank"}


def test_per_aligner_training_in_both_modes(small_cfg):
    for mode in ("per_msa", "random"):
        for norm in ("batch", "layer", "none"):
            cfg = small_cfg.replace(train={"batch_generation": mode, "per_aligner": True, "batch_size": 8, "epochs": 2},
                                    model={"norm": norm}, output={"run_id": f"pa_{mode}_{norm}"})
            res = Experiment(cfg).run()
            assert np.isfinite(res.metrics["test_loss"])
            p = Predictor(res.run_dir / "model.pt")
            assert p.model.norm == norm


def test_shap_outputs(small_cfg):
    for method in ("permutation", "gradient"):
        cfg = small_cfg.replace(shap={"enabled": True, "method": method}, output={"run_id": f"shap_{method}"})
        res = Experiment(cfg).run()
        imp = pd.read_csv(res.run_dir / "shap" / "shap_importance.csv")
        assert set(imp.feature) == {"taxa_num", "feat_a", "feat_b", "feat_noise", "sp_BLOSUM62_GO_-10_GE_-0.5"}
        assert imp.iloc[0].feature in {"feat_a", "sp_BLOSUM62_GO_-10_GE_-0.5"}
        raw = pd.read_csv(res.run_dir / "shap" / "shap_raw.csv")
        assert {"code", "code1"} <= set(raw.columns)


def test_tune_runs(small_cfg):
    cfg = small_cfg.replace(optuna={"n_trials": 2, "epochs": 2}, output={"run_id": "tune"})
    study = tune(cfg)
    assert len(study.trials) == 2
    out = cfg.output
    tune_dir = __import__("pathlib").Path(out.out_dir) / "tune"
    assert (tune_dir / "best_config.yaml").exists()
    baseline = json.loads((tune_dir / "baseline.json").read_text())
    assert baseline["study_mode"] == "minimize_val_loss" and np.isfinite(baseline["objective"])
    # best_config.yaml must be loadable and trainable
    best = ExperimentConfig.from_yaml(tune_dir / "best_config.yaml")
    assert best.train.loss_fn == small_cfg.train.loss_fn


def test_metrics_top_n():
    groups = ["a"] * 4 + ["b"] * 4
    y_true = [0.1, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1]
    y_pred = [0.0, 1, 1, 1, 1, 1, 1, 0.0]    # both groups pick their best row
    assert top_n_hit_rate(groups, y_true, y_pred, top_n=1) == 100.0
    m = evaluate_predictions(groups, y_true, y_pred, top_k=2)
    assert m["top1_percentage"] == 100.0


def test_selection_metrics_exclude_true_msa():
    from dl_model_pytorch.evaluation.metrics import selection_metrics
    groups = ["a"] * 5
    raw = [0.0, 0.02, 0.01, 0.03, 0.01]            # row 0 is the true MSA (dseq 0)
    pred = [0.0, 0.1, 0.4, 0.2, 0.3]               # model ranks the true MSA first, then row 1, 3, 4, 2
    aligners = ["true", "mafft", "mafft", "mafft", "mafft"]
    m = evaluate_predictions(groups, raw, pred, aligners=aligners, y_raw=raw)
    assert m["top1_percentage"] == 0.0             # true MSA no longer counts as a hit
    assert m["top1_regret"] == pytest.approx(0.01)  # picked 0.02, best candidate 0.01
    assert m["top4_hit_percentage"] == 100.0       # rows 1,3,4,2 contain a 0.01 (tie counts)
    s = selection_metrics(["a", "a"], [0.01, 0.01], [0.5, 0.1])
    assert s["top1_hit_percentage"] == 100.0       # ties with the best count as a hit


def test_winner_logic():
    inf = np.inf
    assert _winner(0.1, inf, 0.2) == "Predicted"
    assert _winner(0.3, inf, 0.2) == "Default"
    assert _winner(0.2, inf, 0.2) == "Tie(predicted and default)"
    assert _winner(0.3, 0.1, 0.2) == "SoP"


def test_pick_best(small_cfg, tmp_path):
    res = Experiment(small_cfg).run()
    cfg = PickBestConfig(features_file=str(res.run_dir / "test_features.csv"),
                         prediction_file=str(res.run_dir / "predictions.csv"), out_dir=str(tmp_path / "pb"))
    pb = PickBest(cfg).run()
    pb.save("v0")
    s = pb.summary()
    assert s["n_groups"] == res.predictions.code1.nunique()
    assert (tmp_path / "pb" / "pick_me_trio_v0.csv").exists()
    assert (tmp_path / "pb" / "pick_me_trio_overall_plot_v0.png").exists()
    json.dumps(s)


def test_population_training_and_selection_early_stopping(small_cfg, tmp_path):
    cfg = small_cfg.replace(
        data={"aligners": ["mafft"]},
        train={"batch_generation": "population", "population_min": 5, "population_repeats": 2,
               "loss_fn": "listnet_top", "early_stopping_metric": "val_top3_regret", "epochs": 3},
        output={"run_id": "population"})
    res = Experiment(cfg).run()
    assert res.metrics["early_stopping_metric"] == "val_top3_regret"
    hist = pd.read_csv(res.run_dir / "history.csv")
    assert {"val_top1_regret", "val_top3_regret"} <= set(hist.columns)
    best = hist["val_top3_regret"].iloc[res.metrics["best_epoch"] - 1]
    assert best == pytest.approx(hist["val_top3_regret"].min())
    assert res.metrics["best_monitor_value"] == pytest.approx(best)
    assert "top3_regret" in res.metrics

    # simulated generations: compare against a per_msa model on the same split
    base = Experiment(small_cfg.replace(data={"aligners": ["mafft"]}, output={"run_id": "base"})).run()
    from dl_model_pytorch.scripts import population_eval
    out = tmp_path / "popeval"
    population_eval.main([str(base.run_dir), str(res.run_dir), "--sizes", "5", "20", "--draws", "2",
                          "--ks", "1", "3", "--out", str(out)])
    summary = pd.read_csv(out / "population_summary.csv")
    assert {"base", "population", "random", "oracle", f"max {SOP_SCORE_PROTEIN}"} <= set(summary.selector)
    assert (summary[summary.selector == "oracle"].mean_regret == 0).all()
    assert set(summary.population_size) == {5, 20}
    assert (out / "population_regret.png").exists()


@pytest.mark.parametrize("es", ["val_kendall", "val_top1_regret"])
def test_early_stopping_metrics_with_default_batching(small_cfg, es):
    res = Experiment(small_cfg.replace(train={"early_stopping_metric": es},
                                       output={"run_id": f"es_{es}"})).run()
    assert res.metrics["early_stopping_metric"] == es


def test_val_populations_and_ensemble(small_cfg, tmp_path):
    runs = []
    for seed in (1, 2):
        cfg = small_cfg.replace(
            data={"aligners": ["mafft"]},
            train={"batch_generation": "population", "population_min": 10, "population_max": 10,
                   "population_repeats": 3, "loss_fn": "listnet_top", "seed": seed, "epochs": 2,
                   "early_stopping_metric": "val_top3_regret", "val_population_size": 10,
                   "val_population_draws": 3},
            output={"run_id": f"pop10_s{seed}"})
        res = Experiment(cfg).run()
        assert "val_top3_regret" in pd.read_csv(res.run_dir / "history.csv").columns
        runs.append(str(res.run_dir))
    from dl_model_pytorch.scripts import population_eval
    out = tmp_path / "ens"
    population_eval.main(runs + ["--sizes", "10", "--draws", "2", "--ensemble", f"ens={','.join(runs)}",
                                 "--out", str(out)])
    summary = pd.read_csv(out / "population_summary.csv")
    assert "ens" in set(summary.selector)


def test_ensemble_predictor_and_cli(small_cfg, tmp_path):
    from dl_model_pytorch.pipeline.predictor import EnsemblePredictor, load_predictor
    from dl_model_pytorch.scripts import predict
    runs = [Experiment(small_cfg.replace(train={"seed": s, "epochs": 2}, output={"run_id": f"ens_s{s}"})).run().run_dir
            for s in (1, 2, 3)]
    feats = runs[0] / "test_features.csv"
    assert isinstance(load_predictor(runs[0]), Predictor)
    ens = load_predictor(runs)
    assert isinstance(ens, EnsemblePredictor) and len(ens.members) == 3
    res = ens.predict_file(feats)
    preds = res.predictions
    assert {"score_0", "score_1", "score_2"} <= set(preds.columns)
    # mean of members' within-group rank percentiles
    expected = sum(preds.groupby("code1")[f"score_{i}"].rank(pct=True) for i in range(3)) / 3
    np.testing.assert_allclose(preds["predicted_score"], expected)
    assert preds["predicted_score"].between(0, 1).all()
    assert res.metrics["n_members"] == 3 and "top1_regret" in res.metrics
    # a one-member ensemble orders MSAs exactly like the model itself
    single = Predictor(runs[0] / "model.pt").predict_file(feats).predictions
    one = EnsemblePredictor([runs[0]]).predict_file(feats).predictions
    assert (single.groupby("code1")["predicted_score"].rank().to_numpy()
            == one.groupby("code1")["predicted_score"].rank().to_numpy()).all()

    out = tmp_path / "pred"
    assert predict.main(["--model", *map(str, runs), "--features-file", str(feats), "--out-dir", str(out),
                         "--run-id", "ens", "--top-k", "3", "--quiet"]) == 0
    top = pd.read_csv(out / "selected_top3_ens.csv")
    assert top.groupby("code1").size().max() <= 3 and "score_2" in top.columns
    assert predict.main(["--model", *map(str, runs), "--list-features"]) == 0


def test_population_objective_for_tuning(small_cfg):
    cfg = small_cfg.replace(
        data={"aligners": ["mafft"]},
        train={"batch_generation": "population", "population_min": 5, "population_max": 10,
               "population_repeats": 2, "epochs": 2, "eval_population_size": 10, "eval_population_draws": 3,
               "early_stopping_metric": "val_top3_regret", "val_population_size": 10, "val_population_draws": 2},
        optuna={"n_trials": 2, "study_mode": "minimize_val_pop_top3_regret", "epochs": 2})
    res = Experiment(cfg).run()
    for m in (res.metrics, res.val_metrics):
        assert {"pop_top1_regret", "pop_top3_regret", "pop_top3_hit_percentage"} <= set(m)
        assert m["pop_top3_regret"] <= m["pop_top1_regret"]
    study = tune(cfg)
    assert any(t.value is not None for t in study.trials)
    assert {"population_min", "population_max"} <= set(study.trials[0].params)


def test_tuning_with_cv_folds_and_pop_kendall(small_cfg):
    from dl_model_pytorch.data.dataset import prepare_cv_folds
    cfg = small_cfg.replace(
        data={"aligners": ["mafft"]},
        train={"batch_generation": "population", "population_min": 5, "population_max": 10,
               "population_repeats": 2, "epochs": 2, "eval_population_size": 10, "eval_population_draws": 2,
               "early_stopping_metric": "val_kendall", "val_population_size": 10, "val_population_draws": 2},
        optuna={"n_trials": 2, "study_mode": "maximize_val_pop_kendall", "epochs": 2, "cv_folds": 3,
                "seeds_per_trial": 2})
    folds = prepare_cv_folds(cfg, 3)
    val_groups = [set(f.val.groups) for f in folds]
    assert not (val_groups[0] & val_groups[1]) and not (set(folds[0].train.groups) & val_groups[0])
    assert set(folds[0].test.groups) == set(folds[1].test.groups)
    assert not (set(folds[0].test.groups) & set().union(*val_groups))
    study = tune(cfg)
    done = [t for t in study.trials if t.value is not None]
    assert done and done[0].user_attrs["n_runs"] == 6 and "val_pop_kendall" in done[0].user_attrs
    assert -1 <= done[0].value <= 1


def test_rank_and_normalized_regret():
    from dl_model_pytorch.evaluation.metrics import selection_metrics
    # group a: true 0.1 0.2 0.3 0.4 0.5, model ranks the 3rd best first; group b: hit
    groups = ["a"] * 5 + ["b"] * 3
    y = [0.1, 0.2, 0.3, 0.4, 0.5, 0.0, 1.0, 2.0]
    pred = [3, 2, 1, 4, 5, 1, 2, 3]
    m = selection_metrics(groups, y, pred, ks=(1, 3))
    assert m["top1_rank_regret"] == pytest.approx((2 + 0) / 2)
    assert m["top1_rank_regret_pct"] == pytest.approx((2 / 4 + 0) / 2)
    assert m["top1_norm_regret"] == pytest.approx((0.2 / 0.2 + 0) / 2)
    assert m["top3_rank_regret"] == 0 and m["top3_norm_regret"] == 0


def test_elite_pool_and_rank_regret_early_stopping(small_cfg):
    from dl_model_pytorch.evaluation.population import elite_pool
    df = pd.DataFrame({"code1": ["a"] * 10 + ["b"] * 4, "t": list(range(10)) + [3, 2, 1, 0]})
    e = elite_pool(df, "t", 0.2, min_keep=3)
    assert sorted(e[e.code1 == "a"].t) == [0, 1, 2] and sorted(e[e.code1 == "b"].t) == [0, 1, 2]
    cfg = small_cfg.replace(data={"aligners": ["mafft"]},
                            train={"epochs": 2, "early_stopping_metric": "val_top3_rank_regret",
                                   "val_population_size": 10, "val_population_draws": 2})
    res = Experiment(cfg).run()
    assert "val_top3_rank_regret" in pd.read_csv(res.run_dir / "history.csv").columns
    assert res.metrics["early_stopping_metric"] == "val_top3_rank_regret"
