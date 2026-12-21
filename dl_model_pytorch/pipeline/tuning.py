"""Hyperparameter search with Optuna.

Data are loaded and scaled once and shared by all trials. Every objective is
measured on the validation MSAs, never on the test set, so the test metrics
stay an unbiased estimate. They are still logged per trial for reference.

With optuna.cv_folds >= 2 a trial is scored by the mean over a group k-fold of the
train + validation groups (and with seeds_per_trial > 1, over several training seeds),
which makes noisy objectives such as top-k regret far more reliable. User attributes
are then fold/seed means, plus "objective_sd" and "n_runs".
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import numpy as np
import optuna

from dl_model_pytorch.config.config import ExperimentConfig
from dl_model_pytorch.data.dataset import PreparedData, prepare_cv_folds, prepare_data
from dl_model_pytorch.pipeline.experiment import Experiment

logger = logging.getLogger(__name__)

_LAYER_CHOICES = [0, 8, 16, 32, 64, 128, 256, 512]
_FIRST_LAYER_CHOICES = [8, 16, 32, 64, 128, 256, 512]

DIRECTIONS = {
    "minimize_val_loss": "minimize",
    "maximize_val_corr": "maximize",
    "maximize_val_corr_and_top50": "maximize",
    "maximize_val_kendall": "maximize",
    "maximize_val_topk_corr": "maximize",
    "minimize_val_top1_regret": "minimize",
    "minimize_val_top4_regret": "minimize",
    "maximize_val_top4_hit": "maximize",
    "minimize_val_top3_regret": "minimize",
    "minimize_val_pop_top1_regret": "minimize",
    "minimize_val_pop_top3_regret": "minimize",
    "minimize_val_pop_top1_rank_regret": "minimize",
    "minimize_val_pop_top3_rank_regret": "minimize",
    "maximize_val_pop_kendall": "maximize",
    "maximize_val_pop_spearman": "maximize",
}


def suggest(trial: optuna.Trial, cfg: ExperimentConfig) -> ExperimentConfig:
    """Sample a trial configuration from the search space."""
    opt = cfg.optuna
    train, model = {}, {}

    if opt.tune_architecture:
        model["hidden_units"] = [
            trial.suggest_categorical("units_1", _FIRST_LAYER_CHOICES),
            trial.suggest_categorical("units_2", _FIRST_LAYER_CHOICES),
            trial.suggest_categorical("units_3", _LAYER_CHOICES),
            trial.suggest_categorical("units_4", _LAYER_CHOICES),
        ]
        model["dropout"] = trial.suggest_float("dropout", 0.1, 0.4)
        if cfg.train.per_aligner:   # BatchNorm is a poor fit for single-aligner batches
            model["norm"] = trial.suggest_categorical("norm", ["batch", "layer", "none"])
        train["learning_rate"] = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
        train["batch_size"] = trial.suggest_categorical("batch_size", [8, 32, 64, 128, 256])
        reg = trial.suggest_categorical("regularizer", ["l1", "l2", "l1_l2"])
        train["l1"] = trial.suggest_float("l1", 1e-7, 1e-4, log=True) if reg in ("l1", "l1_l2") else 0.0
        train["l2"] = trial.suggest_float("l2", 1e-7, 1e-4, log=True) if reg in ("l2", "l1_l2") else 0.0

    if opt.tune_loss:
        loss = cfg.train.loss_fn
        if loss in ("custom_mse", "mse_with_topk_rank_loss"):
            train["top_k"] = trial.suggest_int("top_k", 2, 10)
            train["ranking_weight"] = trial.suggest_float("ranking_weight", 0.1, 10.0, log=True)
        if loss == "mse_with_topk_rank_loss":
            train["margin"] = trial.suggest_float("margin", 0.0, 0.5)
        if loss in ("hybrid_mse_ranknet_loss", "hybrid_mse_ranknet_dynamic"):
            train["alpha"] = trial.suggest_float("alpha", 0.90, 0.995)
            train["eps"] = trial.suggest_float("eps", 1e-6, 1e-3, log=True)
        if loss == "ranknet_loss":
            train["eps"] = trial.suggest_float("eps", 1e-6, 1e-3, log=True)
            train["margin"] = trial.suggest_float("margin", 0.0, 0.5)
        if loss in ("approx_ndcg_loss", "hybrid_mse_approx_ndcg_loss"):
            train["eps"] = 1e-10
            if loss == "hybrid_mse_approx_ndcg_loss":
                train["alpha"] = trial.suggest_float("alpha", 0.1, 0.9)
        if loss in ("weighted_ranknet_loss", "hybrid_weighted_ranknet_loss"):
            train["topk_weight_decay"] = trial.suggest_float("topk_weight_decay", 0.05, 1.0)
            train["eps"] = trial.suggest_float("eps", 1e-6, 1e-3, log=True)
        if loss in ("listnet_top", "hybrid_mse_listnet_top"):
            train["listnet_temperature"] = trial.suggest_float("listnet_temperature", 0.01, 0.3, log=True)
            if loss == "hybrid_mse_listnet_top":
                train["alpha"] = trial.suggest_float("alpha", 0.05, 0.9)
        if cfg.train.batch_generation == "population":
            if cfg.train.population_max > 0:   # target-sized populations: tune the size range around it
                train["population_min"] = trial.suggest_categorical("population_min", [5, 10, 20])
                train["population_max"] = trial.suggest_categorical("population_max", [20, 30, 50])
                train["population_repeats"] = trial.suggest_categorical("population_repeats", [10, 20, 40])
            else:
                train["population_min"] = trial.suggest_categorical("population_min", [5, 10, 20, 50])
        if loss == "hybrid_weighted_ranknet_loss":
            train["alpha"] = trial.suggest_float("alpha", 0.1, 1.0)
            train["beta"] = trial.suggest_float("beta", 0.0, 1.0)
            train["margin"] = trial.suggest_float("margin", 0.0, 0.5)

    if opt.epochs is not None:
        train["epochs"] = opt.epochs
    output = {"run_id": f"trial_{trial.number}", "save_model": False, "save_predictions": False,
              "save_plots": False, "save_scaled_csv": False, "save_features_csv": False,
              "save_test_features": False, "verbose": False}
    return cfg.replace(train=train, model=model, output=output, shap={"enabled": False})


def objective_value(study_mode: str, val_loss: float, val_metrics: dict) -> float:
    if study_mode == "minimize_val_loss":
        return val_loss
    if study_mode == "maximize_val_corr":
        return val_metrics["avg_per_msa_corr"]
    if study_mode == "maximize_val_corr_and_top50":
        return 0.5 * val_metrics["avg_per_msa_corr"] + val_metrics["top50_percentage"] / 100.0
    if study_mode == "maximize_val_kendall":
        return val_metrics["avg_per_msa_kendall"]
    if study_mode == "maximize_val_topk_corr":
        return val_metrics["avg_per_msa_topk_corr"]
    if study_mode == "minimize_val_top1_regret":
        return val_metrics["top1_regret"]
    if study_mode == "minimize_val_top4_regret":
        return val_metrics["top4_regret"]
    if study_mode == "minimize_val_top3_regret":
        return val_metrics["top3_regret"]
    if study_mode in ("minimize_val_pop_top1_regret", "minimize_val_pop_top3_regret",
                      "minimize_val_pop_top1_rank_regret", "minimize_val_pop_top3_rank_regret",
                      "maximize_val_pop_kendall", "maximize_val_pop_spearman"):
        key = study_mode.replace("minimize_val_", "").replace("maximize_val_", "")
        if key not in val_metrics:
            raise ValueError(f"{study_mode} needs train.eval_population_size > 0")
        return val_metrics[key]
    if study_mode == "maximize_val_top4_hit":
        return val_metrics["top4_hit_percentage"]
    raise ValueError(f"Unknown study_mode '{study_mode}'")


def _mean_dicts(dicts: list) -> dict:
    keys = [k for k, v in dicts[0].items() if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)]
    return {k: float(np.nanmean([d.get(k, np.nan) for d in dicts])) for k in keys}


def score_config(run_cfg: ExperimentConfig, folds: list, trial: optuna.Trial | None = None):
    """Train `run_cfg` on every fold (x seeds_per_trial seeds) and return
    (mean objective, sd, mean validation metrics, mean test metrics, number of runs).
    With a trial and pruning on, the running mean is reported after each run."""
    opt = run_cfg.optuna
    n_seeds = max(1, opt.seeds_per_trial)
    base_seed = run_cfg.train.seed if run_cfg.train.seed is not None else 42
    n_runs = len(folds) * n_seeds
    values, vals, tests = [], [], []
    for fi, data in enumerate(folds):
        for si in range(n_seeds):
            c = run_cfg.replace(train={"seed": base_seed + si}) if n_seeds > 1 else run_cfg
            res = Experiment(c).run(data=data)
            value = objective_value(opt.study_mode, res.metrics["val_loss"], res.val_metrics)
            if not np.isfinite(value):
                raise FloatingPointError(f"non-finite objective (fold {fi + 1}, seed {base_seed + si})")
            values.append(float(value))
            vals.append(res.val_metrics)
            tests.append(res.metrics)
            if trial is not None and opt.prune and n_runs > 1:
                trial.report(float(np.mean(values)), len(values) - 1)
                if trial.should_prune():
                    raise optuna.TrialPruned(f"running mean {np.mean(values):.5f} after {len(values)} of {n_runs} runs")
    return float(np.mean(values)), float(np.std(values)), _mean_dicts(vals), _mean_dicts(tests), len(values)


def tune(cfg: ExperimentConfig, data: PreparedData | None = None) -> optuna.Study:
    opt = cfg.optuna
    if opt.cv_folds >= 2:
        folds = prepare_cv_folds(cfg, opt.cv_folds)
    else:
        folds = [data if data is not None else prepare_data(cfg)]
    n_runs = len(folds) * max(1, opt.seeds_per_trial)
    logger.info("Objective %s: mean over %d fold(s) x %d seed(s) per trial", opt.study_mode, len(folds),
                max(1, opt.seeds_per_trial))
    out_dir = Path(cfg.output.out_dir) / cfg.output.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    trials_csv = out_dir / f"optuna_trials_{opt.study_mode}_{cfg.train.loss_fn}.csv"
    lock = threading.Lock()

    def objective(trial: optuna.Trial) -> float:
        trial_cfg = suggest(trial, cfg)
        try:
            value, sd, val_metrics, test_metrics, runs = score_config(trial_cfg, folds, trial)
        except (ValueError, FloatingPointError) as exc:   # e.g. batch_size too large, diverged
            logger.warning("Trial %d pruned: %s", trial.number, exc)
            raise optuna.TrialPruned(str(exc)) from exc
        for k, v in val_metrics.items():
            trial.set_user_attr(f"val_{k}", v)
        for k, v in test_metrics.items():
            trial.set_user_attr(f"test_{k}", v)
        trial.set_user_attr("objective_sd", sd)
        trial.set_user_attr("n_runs", runs)
        return value

    def save_progress(study: optuna.Study, _trial) -> None:
        with lock:
            study.trials_dataframe().to_csv(trials_csv, index=False)

    baseline = _evaluate_base(cfg, folds, out_dir) if opt.evaluate_base else None

    pruner = (optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1)
              if opt.prune and n_runs > 1 else optuna.pruners.NopPruner())
    study = optuna.create_study(direction=DIRECTIONS[opt.study_mode],
                                sampler=optuna.samplers.TPESampler(seed=opt.seed), pruner=pruner)
    study.optimize(objective, n_trials=opt.n_trials, n_jobs=opt.n_jobs, callbacks=[save_progress])

    save_progress(study, None)
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if completed:
        logger.info("Best trial #%d value=%.5f params=%s", study.best_trial.number, study.best_value,
                    study.best_trial.params)
        if baseline is not None:
            values = np.array([t.value for t in completed])
            better = (values < baseline) if DIRECTIONS[opt.study_mode] == "minimize" else (values > baseline)
            logger.info("Your config (baseline) scored %.5f; %d of %d trials beat it; best trial %.5f",
                        baseline, int(better.sum()), len(completed), study.best_value)
        _best_config(cfg, study).to_yaml(out_dir / "best_config.yaml")
        _save_plots(study, out_dir)
    logger.info("Trials written to %s", trials_csv)
    return study


def _evaluate_base(cfg: ExperimentConfig, folds: list, out_dir: Path) -> float | None:
    """Score the config's own hyperparameters with the same objective, data and epoch budget as the trials."""
    opt = cfg.optuna
    base = cfg.replace(
        train={"epochs": opt.epochs} if opt.epochs is not None else {},
        output={"run_id": "baseline", "save_model": False, "save_predictions": False, "save_plots": False,
                "save_scaled_csv": False, "save_features_csv": False, "save_test_features": False,
                "verbose": False},
        shap={"enabled": False})
    logger.info("Scoring your config's parameters as a baseline ...")
    try:
        value, sd, val_metrics, test_metrics, runs = score_config(base, folds)
    except (ValueError, FloatingPointError) as exc:
        logger.warning("Baseline run failed: %s", exc)
        return None
    (out_dir / "baseline.json").write_text(json.dumps({
        "study_mode": opt.study_mode, "objective": value, "objective_sd": sd, "n_runs": runs,
        "params": {"model": base.to_dict()["model"], "train": base.to_dict()["train"]},
        "validation": val_metrics, "test": test_metrics}, indent=2))
    logger.info("Baseline objective (%s) = %.5f (sd %.5f over %d runs)", opt.study_mode, value, sd, runs)
    return value


def _best_config(cfg: ExperimentConfig, study: optuna.Study) -> ExperimentConfig:
    """Config with the best trial's parameters, ready for scripts/train.py."""
    best = suggest(optuna.trial.FixedTrial(study.best_trial.params), cfg)
    return best.replace(output={k: getattr(cfg.output, k) for k in vars(cfg.output)} | {"run_id": "best"},
                        shap={"enabled": cfg.shap.enabled})


def _save_plots(study: optuna.Study, out_dir: Path) -> None:
    try:
        import optuna.visualization as vis
    except ImportError:
        return
    plots = {
        "optimization_history": vis.plot_optimization_history,
        "param_importances": vis.plot_param_importances,
        "slice": vis.plot_slice,
        "parallel_coordinate": vis.plot_parallel_coordinate,
        "contour": vis.plot_contour,
        "edf": vis.plot_edf,
    }
    for name, fn in plots.items():
        try:
            fn(study).write_html(str(out_dir / f"optuna_{name}.html"))
        except Exception as exc:  # plots need >1 completed trial, plotly, etc.
            logger.debug("Skipping optuna plot %s: %s", name, exc)
