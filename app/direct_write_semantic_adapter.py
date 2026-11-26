"""Small zero-initialized representation adapter for PG-473."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class DirectWriteSemanticAdapter(nn.Module):
    """Map bounded source facts to an existing hidden state residual.

    The final projection starts at zero, so the adapter is exactly the parent
    representation before training.  It adds no action, rule or payload head.
    """

    def __init__(self, feature_dim: int, d_model: int, hidden_dim: int = 64) -> None:
        super().__init__()
        if int(feature_dim) <= 0 or int(d_model) <= 0:
            raise ValueError("feature_dim and d_model must be positive")
        self.norm = nn.LayerNorm(int(feature_dim))
        self.projection = nn.Sequential(
            nn.Linear(int(feature_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(d_model)),
        )
        final = self.projection[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 2:
            raise ValueError("direct-write features must have shape [N, F]")
        residual = self.projection(self.norm(features.float()))
        if not bool(torch.isfinite(residual).all()):
            raise RuntimeError("direct-write adapter produced non-finite output")
        return residual


__all__ = ["DirectWriteSemanticAdapter"]
