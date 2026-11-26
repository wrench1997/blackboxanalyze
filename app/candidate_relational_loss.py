"""Candidate-relative losses for offline source localization.

The loss uses the existing root labels only to select the positive training
candidate.  It chooses source-similar negatives from the already available
line-local feature block and applies a pairwise margin to the existing root
score.  It adds no inference head, no rule, and no target-side information.
"""

from __future__ import annotations

from typing import List, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


def source_matched_negative_positions(
    source_features: Tensor,
    labels: Tensor,
    *,
    max_negatives: int = 8,
) -> Tensor:
    """Return negative positions nearest to the positive source signature."""

    if source_features.ndim != 2 or labels.ndim != 1:
        raise ValueError("source_features must be 2-D and labels must be 1-D")
    if source_features.shape[0] != labels.shape[0]:
        raise ValueError("source_features and labels must have equal rows")
    positive = labels > 0.5
    negative = ~positive
    if not bool(positive.any()) or not bool(negative.any()):
        return torch.empty(0, dtype=torch.long, device=labels.device)
    anchor = source_features[positive].float().mean(dim=0, keepdim=True)
    distances = (source_features[negative].float() - anchor).pow(2).mean(dim=1)
    negative_positions = torch.nonzero(negative, as_tuple=False).flatten()
    count = min(max(int(max_negatives), 1), int(negative_positions.numel()))
    return negative_positions[torch.argsort(distances)[:count]]


def source_matched_pair_loss(
    scores: Tensor,
    labels: Tensor,
    source_features: Tensor,
    *,
    margin: float = 0.75,
    max_negatives: int = 8,
) -> Tensor:
    """Penalize the existing score slot when matched decoys outrank the root."""

    if scores.ndim != 1 or labels.ndim != 1:
        raise ValueError("scores and labels must be 1-D")
    if scores.shape != labels.shape or scores.shape[0] != source_features.shape[0]:
        raise ValueError("scores, labels and source_features must have aligned rows")
    positive = labels > 0.5
    matched = source_matched_negative_positions(
        source_features,
        labels,
        max_negatives=max_negatives,
    )
    if not bool(positive.any()) or matched.numel() == 0:
        return scores.new_zeros(())
    positive_score = scores[positive].mean()
    return F.softplus(float(margin) - positive_score + scores[matched]).mean()


__all__ = [
    "source_matched_negative_positions",
    "source_matched_pair_loss",
]
