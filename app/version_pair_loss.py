"""Small training-only loss for source-controlled vulnerable/fixed pairs.

The function operates on scores from the existing root-cause slot.  Pair
selection is performed by the evaluator-side source alignment code; this
module receives no package name, advisory, target line, runtime answer, or
payload and adds no inference head.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def version_counterfactual_pair_loss(
    vulnerable_score: Tensor,
    fixed_score: Tensor,
    *,
    margin: float = 1.0,
) -> Tensor:
    """Require a vulnerable training root to outrank its fixed counterpart."""

    if vulnerable_score.numel() != 1 or fixed_score.numel() != 1:
        raise ValueError("version pair scores must each be scalar")
    if not torch.isfinite(vulnerable_score).all() or not torch.isfinite(fixed_score).all():
        raise ValueError("version pair scores must be finite")
    return F.softplus(float(margin) - vulnerable_score.reshape(()) + fixed_score.reshape(()))


__all__ = ["version_counterfactual_pair_loss"]
