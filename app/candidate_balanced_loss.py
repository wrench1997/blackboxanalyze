"""Training-only candidate balancing for offline source localization.

The existing root slot is supervised both against every dependency line and
against the smaller parser-candidate pool.  On large packages the first
objective can dominate, while the actual ambiguity is often among several
same-entry write candidates.  This module selects close, same-entry negatives
using source-derived structural features and applies a pair loss to the
existing root score only.

It adds no output head, inference rule, package identity, source-pair answer,
runtime answer, payload, or external-target capability.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor
from torch.nn import functional as F


DEFAULT_ENTRY_SCOPE_FEATURE_INDEX = 82


def same_scope_hard_negative_positions(
    features: Tensor,
    labels: Tensor,
    *,
    entry_scope_feature_index: int = DEFAULT_ENTRY_SCOPE_FEATURE_INDEX,
    max_negatives: int = 8,
) -> Tensor:
    """Select close non-positive candidates from the positive's entry scope."""

    if features.ndim != 2 or labels.ndim != 1:
        raise ValueError("features must be 2-D and labels must be 1-D")
    if int(features.shape[0]) != int(labels.shape[0]):
        raise ValueError("features and labels must have aligned rows")
    scope = int(entry_scope_feature_index)
    if scope < 0 or scope >= int(features.shape[1]):
        raise ValueError("entry scope feature index is outside features")
    positive = labels > 0.5
    negative = ~positive
    if not bool(positive.any()) or not bool(negative.any()):
        return torch.empty(0, dtype=torch.long, device=labels.device)

    anchor = features[positive].float().mean(dim=0, keepdim=True)
    positive_in_entry = float(features[positive, scope].float().mean().item()) >= 0.5
    if positive_in_entry:
        negative = negative & (features[:, scope].float() >= 0.5)
    positions = torch.nonzero(negative, as_tuple=False).flatten()
    if positions.numel() == 0:
        return positions
    distances = (features[positions].float() - anchor).pow(2).mean(dim=1)
    count = min(max(int(max_negatives), 1), int(positions.numel()))
    return positions[torch.argsort(distances)[:count]]


def same_scope_candidate_pair_loss(
    scores: Tensor,
    labels: Tensor,
    features: Tensor,
    *,
    margin: float = 0.75,
    max_negatives: int = 8,
    entry_scope_feature_index: int = DEFAULT_ENTRY_SCOPE_FEATURE_INDEX,
) -> Tuple[Tensor, int]:
    """Contrast the positive root with close same-entry candidate negatives."""

    if scores.ndim != 1 or labels.ndim != 1:
        raise ValueError("scores and labels must be 1-D")
    if scores.shape != labels.shape or int(scores.shape[0]) != int(features.shape[0]):
        raise ValueError("scores, labels and features must have aligned rows")
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("scores must be finite")
    selected = same_scope_hard_negative_positions(
        features,
        labels,
        entry_scope_feature_index=entry_scope_feature_index,
        max_negatives=max_negatives,
    )
    positive = labels > 0.5
    if not bool(positive.any()) or selected.numel() == 0:
        return scores.new_zeros(()), 0
    positive_score = scores[positive].mean()
    loss = F.softplus(
        float(margin) - positive_score + scores[selected]
    ).mean()
    return loss, int(selected.numel())


__all__ = [
    "DEFAULT_ENTRY_SCOPE_FEATURE_INDEX",
    "same_scope_candidate_pair_loss",
    "same_scope_hard_negative_positions",
]
