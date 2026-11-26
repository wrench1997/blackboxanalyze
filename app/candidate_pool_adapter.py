"""Small candidate-pool residual adapter for the existing root/call slots.

The adapter compares a line representation with the mean representation of
the *same source case's* parser-candidate pool.  It is a model-side residual
path, not a rule or a new output head.  The pool is built from source-derived
candidate rows by the experiment runner and never contains labels, package
names, advisory data, or evaluator answers.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class CandidatePoolResidualAdapter(nn.Module):
    """Map line/pool/relative hidden states into the existing hidden space."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        width = int(d_model)
        if width <= 0:
            raise ValueError("d_model must be positive")
        self.projection = nn.Sequential(
            nn.Linear(width * 3, width),
            nn.GELU(),
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
        )

    def forward(self, hidden: Tensor, pool_hidden: Tensor) -> Tensor:
        if hidden.ndim != 2 or pool_hidden.ndim != 2:
            raise ValueError("hidden and pool_hidden must be rank-2 tensors")
        if hidden.shape != pool_hidden.shape:
            raise ValueError("hidden and pool_hidden must have the same shape")
        return self.projection(
            torch.cat([hidden, pool_hidden, hidden - pool_hidden], dim=-1)
        )


__all__ = ["CandidatePoolResidualAdapter"]
