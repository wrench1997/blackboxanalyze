"""Training-only loss for fused structural counterfactuals.

The caller computes the two scores through the model's normal text-plus-
structure forward path.  This helper only supplies the existing root-slot
margin loss; it creates no output head, source code, runtime call, or
evaluator label.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def fused_structural_counterfactual_pair_loss(
    positive_score: Tensor,
    negative_score: Tensor,
    *,
    margin: float = 0.75,
) -> Tensor:
    """Prefer the relation-present score in the existing fused root slot."""

    if positive_score.ndim != 0 or negative_score.ndim != 0:
        raise ValueError("positive_score and negative_score must be scalar tensors")
    if not torch.isfinite(positive_score) or not torch.isfinite(negative_score):
        raise ValueError("counterfactual scores must be finite")
    if float(margin) < 0.0:
        raise ValueError("margin must be non-negative")
    return F.softplus(float(margin) - positive_score + negative_score)


__all__ = ["fused_structural_counterfactual_pair_loss"]
