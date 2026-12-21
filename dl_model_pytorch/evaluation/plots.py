from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import gaussian_kde, pearsonr  # noqa: E402


def plot_history(history: dict, path: str | Path) -> None:
    """Training/validation loss per epoch, plus validation ranking metrics if tracked."""
    rank_keys = [k for k in ("val_spearman", "val_kendall") if k in history]
    regret_keys = [k for k in ("val_top1_regret", "val_top3_regret") if k in history]
    n_panels = 1 + bool(rank_keys) + bool(regret_keys)
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4), squeeze=False)
    epochs = np.arange(1, len(history["loss"]) + 1)

    ax = axes[0, 0]
    ax.plot(epochs, history["loss"], label="Training loss")
    ax.plot(epochs, history["val_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()

    if rank_keys:
        ax = axes[0, 1]
        for k in rank_keys:
            ax.plot(epochs, history[k], label=k.replace("val_", "Validation per-MSA "))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Correlation")
        ax.legend()

    if regret_keys:
        ax = axes[0, n_panels - 1]
        for k in regret_keys:
            ax.plot(epochs, history[k], label=k.replace("val_", "Validation ").replace("_", " "))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Regret (true score above best candidate)")
        ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_predicted_vs_true(y_true, y_pred, path: str | Path, title: str = "Predicted vs. true",
                           y_label: str = "True score") -> None:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    if len(y_true) < 2:
        return
    r = pearsonr(y_pred, y_true)[0] if np.unique(y_true).size > 1 else np.nan
    mse = float(np.mean((y_true - y_pred) ** 2))

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_true, y_pred, s=6, alpha=0.4, edgecolors="none")
    lo, hi = y_true.min(), y_true.max()
    ax.plot([lo, hi], [lo, hi], color="red", linestyle="--", linewidth=1)
    ax.text(0.03, 0.97, f"Pearson r = {r:.3f}\nMSE = {mse:.5f}", transform=ax.transAxes, va="top", fontsize=12)
    ax.set_xlabel(y_label)
    ax.set_ylabel("Predicted")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_density(y_true, y_pred, path: str | Path, y_label: str = "True score", max_points: int = 50_000,
                 seed: int = 0) -> None:
    """Predicted vs true coloured by point density (KDE on a subsample, for speed)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    if len(y_true) > max_points:
        keep = np.random.default_rng(seed).choice(len(y_true), max_points, replace=False)
        y_true, y_pred = y_true[keep], y_pred[keep]
    if len(y_true) < 3 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return
    xy = np.vstack([y_pred, y_true])
    density = gaussian_kde(xy, bw_method=0.1)(xy)
    order = np.argsort(density)
    r = pearsonr(y_pred, y_true)[0]

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(y_pred[order], y_true[order], c=density[order], cmap="plasma", s=6, edgecolors="none")
    fig.colorbar(sc, ax=ax).set_label("Density")
    ax.text(0.03, 0.97, f"Pearson r = {r:.3f}", transform=ax.transAxes, va="top", fontsize=13, weight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel(y_label)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_metric_curve(x, ys: dict, path: str | Path, x_label: str, y_label: str, errors: dict | None = None,
                      log_x: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, y in ys.items():
        err = None if errors is None else errors.get(name)
        ax.errorbar(x, y, yerr=err, marker="o", capsize=3, label=name)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
