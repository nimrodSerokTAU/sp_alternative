"""A single-file model checkpoint holding everything inference needs:
weights, architecture, the feature scaler (feature order, standard-scaler
stats), label scaling, target name and the full training config."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from dl_model_pytorch.data.scaling import FeatureScaler
from dl_model_pytorch.training.model import MLPRegressor

FORMAT_VERSION = 1


def save_checkpoint(path: str | Path, model: MLPRegressor, scaler: FeatureScaler, *,
                    target: str, label_scaler: str, config: dict, extra: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": FORMAT_VERSION,
        "architecture": model.architecture(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "scaler": scaler.to_dict(),
        "target": target,
        "label_scaler": label_scaler,
        "config": config,
        "extra": extra or {},
    }, path)
    return path


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[MLPRegressor, FeatureScaler, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    if ckpt.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format: {ckpt.get('format_version')}")
    model = MLPRegressor(**ckpt["architecture"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, FeatureScaler.from_dict(ckpt["scaler"]), ckpt
