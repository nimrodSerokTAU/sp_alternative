"""SHAP feature attributions for a trained model.

method="permutation": model-agnostic Shapley estimates (shap.Explainer with an
                      Independent masker). Closest to exact, slower.
method="gradient":    expected gradients (shap.GradientExplainer). Fast, for differentiable nets.

Writes to out_dir:
  shap_summary.png, shap_bar.png, shap_waterfall_0.png
  shap_importance.csv  mean |SHAP| etc. per feature, ranked
  shap_raw.csv         one row per explained sample (with code / code1)
  shap_values.pkl      the shap.Explanation object
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import torch  # noqa: E402

from dl_model_pytorch.config.config import ShapConfig  # noqa: E402
from dl_model_pytorch.training.model import MLPRegressor  # noqa: E402

logger = logging.getLogger(__name__)


class _TwoDimOutput(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x).unsqueeze(-1)


def compute_shap(model: MLPRegressor, X: pd.DataFrame, cfg: ShapConfig) -> tuple[shap.Explanation, pd.Index]:
    """Explain a random subset of X; returns the Explanation and the explained row index."""
    model.eval()
    rng = np.random.default_rng(cfg.seed)
    sample_idx = np.sort(rng.choice(len(X), size=min(cfg.sample_n, len(X)), replace=False))
    background_idx = rng.choice(len(X), size=min(cfg.background_n, len(X)), replace=False)
    X_sample = X.iloc[sample_idx]
    background = X.iloc[background_idx].to_numpy(dtype=np.float32)
    names = list(X.columns)

    if cfg.method == "permutation":
        def f(arr: np.ndarray) -> np.ndarray:
            return model.predict(np.asarray(arr, dtype=np.float32))

        masker = shap.maskers.Independent(background, max_samples=len(background))
        explainer = shap.Explainer(f, masker, feature_names=names, algorithm="permutation", seed=cfg.seed)
        explanation = explainer(X_sample.to_numpy(dtype=np.float32))
        explanation.feature_names = names
    elif cfg.method == "gradient":
        device = next(model.parameters()).device
        wrapped = _TwoDimOutput(model).eval()
        bg = torch.as_tensor(background, device=device)
        explainer = shap.GradientExplainer(wrapped, bg)
        values = explainer.shap_values(torch.as_tensor(X_sample.to_numpy(dtype=np.float32), device=device))
        values = np.asarray(values).reshape(len(X_sample), len(names))
        base = float(model.predict(background).mean())
        explanation = shap.Explanation(values=values, base_values=np.full(len(X_sample), base),
                                       data=X_sample.to_numpy(), feature_names=names)
    else:
        raise ValueError(f"Unknown SHAP method '{cfg.method}'")
    return explanation, X_sample.index


def importance_table(explanation: shap.Explanation) -> pd.DataFrame:
    v = np.asarray(explanation.values)
    df = pd.DataFrame({
        "feature": explanation.feature_names,
        "mean_abs_shap": np.abs(v).mean(axis=0),
        "mean_shap": v.mean(axis=0),
        "std_shap": v.std(axis=0),
        "max_abs_shap": np.abs(v).max(axis=0),
    }).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def save_shap_outputs(explanation: shap.Explanation, out_dir: str | Path, ids: pd.DataFrame | None = None,
                      max_display: int = 40) -> pd.DataFrame:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(explanation, out / "shap_values.pkl")

    importance = importance_table(explanation)
    importance.to_csv(out / "shap_importance.csv", index=False)

    raw = pd.DataFrame(explanation.values, columns=explanation.feature_names)
    if ids is not None:
        raw = pd.concat([ids.reset_index(drop=True), raw], axis=1)
    raw.to_csv(out / "shap_raw.csv", index=False)

    # summary plot labels carry the mean |SHAP| value, as in the old feature-importance scripts
    labelled = [f"{n}: {v:.3f}" for n, v in zip(explanation.feature_names, np.abs(explanation.values).mean(0))]
    shap.summary_plot(explanation.values, explanation.data, feature_names=labelled,
                      max_display=max_display, show=False)
    plt.savefig(out / "shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close("all")

    shap.plots.bar(explanation, max_display=max_display, show=False)
    plt.savefig(out / "shap_bar.png", dpi=300, bbox_inches="tight")
    plt.close("all")

    shap.plots.waterfall(explanation[0], max_display=max_display, show=False)
    plt.savefig(out / "shap_waterfall_0.png", dpi=300, bbox_inches="tight")
    plt.close("all")

    logger.info("SHAP outputs written to %s", out)
    return importance


def explain(model: MLPRegressor, X: pd.DataFrame, cfg: ShapConfig, out_dir: str | Path,
            ids: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute SHAP values on a subset of X and save all outputs. `ids` is row-aligned with X."""
    explanation, idx = compute_shap(model, X, cfg)
    ids_subset = None if ids is None else ids.reset_index(drop=True).iloc[X.index.get_indexer(idx)]
    return save_shap_outputs(explanation, out_dir, ids_subset, cfg.max_display)
