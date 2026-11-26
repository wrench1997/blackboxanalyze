"""Small factorized residual adapter for existing structural evidence.

The adapter keeps the existing root/call output heads and hidden width.  It
only provides a separate linear route for the already validated effect
feature block, initialized to zero so the parent function is an exact
starting point.  It is a representation adapter, not a rule head or an
inference-time safety override.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class FactorizedEvidenceResidual(nn.Module):
    """Map a bounded effect-feature block into the existing hidden state."""

    def __init__(self, effect_feature_dim: int, d_model: int) -> None:
        super().__init__()
        if int(effect_feature_dim) <= 0 or int(d_model) <= 0:
            raise ValueError("effect_feature_dim and d_model must be positive")
        self.effect_feature_dim = int(effect_feature_dim)
        self.d_model = int(d_model)
        self.projection = nn.Linear(self.effect_feature_dim, self.d_model, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, effect_features: Tensor) -> Tensor:
        if effect_features.ndim != 2:
            raise ValueError("effect_features must be 2-D")
        if int(effect_features.shape[1]) != self.effect_feature_dim:
            raise ValueError(
                f"expected {self.effect_feature_dim} effect features, "
                f"got {effect_features.shape[1]}"
            )
        result = self.projection(effect_features.float())
        if not bool(torch.isfinite(result).all()):
            raise ValueError("factorized evidence residual is not finite")
        return result


__all__ = ["FactorizedEvidenceResidual"]
