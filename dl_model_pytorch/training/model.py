"""MLP regressor: [Linear -> Norm -> PReLU -> Dropout] x N -> Linear(1).

Norm is BatchNorm by default (as in the TF model). Use norm="layer" or "none"
when batches are homogeneous (e.g. per_aligner=True): BatchNorm then removes
the per-batch (per-aligner) mean during training but not at inference.

Initialisation and BatchNorm settings mirror the Keras defaults of the
original model (Glorot-uniform weights, zero bias, BN eps 1e-3 / momentum 0.99,
PReLU slopes starting at 0).
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class MLPRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_units: Sequence[int], dropout: float, norm: str = "batch"):
        super().__init__()
        if norm not in ("batch", "layer", "none"):
            raise ValueError(f"Unknown norm '{norm}', expected batch, layer or none")
        self.norm = norm
        self.input_dim = int(input_dim)
        self.hidden_units = [int(u) for u in hidden_units if u and u > 0]
        self.dropout = float(dropout)

        layers: list[nn.Module] = []
        d = self.input_dim
        for units in self.hidden_units:
            layers += [
                nn.Linear(d, units),
                _norm_layer(norm, units),
                nn.PReLU(num_parameters=units, init=0.0),
                nn.Dropout(self.dropout),
            ]
            d = units
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x)).squeeze(-1)

    def weight_penalty(self, l1: float, l2: float) -> torch.Tensor:
        """Keras-style kernel regularisation on hidden layers: l1*sum|w| + l2*sum(w^2)."""
        penalty = torch.zeros((), device=self.head.weight.device)
        if l1 == 0 and l2 == 0:
            return penalty
        for m in self.body:
            if isinstance(m, nn.Linear):
                if l1:
                    penalty = penalty + l1 * m.weight.abs().sum()
                if l2:
                    penalty = penalty + l2 * m.weight.pow(2).sum()
        return penalty

    def architecture(self) -> dict:
        return {"input_dim": self.input_dim, "hidden_units": self.hidden_units, "dropout": self.dropout,
                "norm": self.norm}

    @torch.no_grad()
    def predict(self, X, batch_size: int = 8192) -> "torch.Tensor":
        """Predict in eval mode for a numpy array or tensor; returns a numpy array."""
        was_training = self.training
        self.eval()
        device = self.head.weight.device
        X = torch.as_tensor(X, dtype=torch.float32)
        out = [self(X[i:i + batch_size].to(device)).cpu() for i in range(0, len(X), batch_size)]
        self.train(was_training)
        return torch.cat(out).numpy() if out else torch.empty(0).numpy()


def _norm_layer(norm: str, units: int) -> nn.Module:
    if norm == "batch":
        return nn.BatchNorm1d(units, eps=1e-3, momentum=0.01)
    if norm == "layer":
        return nn.LayerNorm(units, eps=1e-3)
    return nn.Identity()
