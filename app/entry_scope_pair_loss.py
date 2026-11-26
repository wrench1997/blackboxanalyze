"""Training-only entry-scope contrast for offline JavaScript localization.

The existing ranker can see verified enclosing-entry facts, but its ordinary
listwise objective does not give a distinct penalty to a reachable helper
outside the observed entry scope.  This module selects that source-derived
hard-negative relation during training and applies it to the existing
``root_cause`` score.  It adds no output head, inference rule, package
identity, advisory, expected line, evaluator answer, or runtime data.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor
from torch.nn import functional as F


ENTRY_SCOPE_FEATURE_INDEX = 82


def entry_scope_mismatch_positions(
    features: Tensor,
    labels: Tensor,
    *,
    entry_scope_feature_index: int = ENTRY_SCOPE_FEATURE_INDEX,
    max_negatives: int = 8,
) -> Tensor:
    """Select label-free scope-mismatched negative positions.

    The positive training label only identifies the anchor root.  A pair is
    formed only when the anchor is statically inside a verified entry scope
    and the negative is a candidate outside that scope.  This conservative
    direction avoids asserting that an arbitrary helper is always wrong.
    """

    if features.ndim != 2 or labels.ndim != 1:
        raise ValueError("features must be 2-D and labels must be 1-D")
    if features.shape[0] != labels.shape[0]:
        raise ValueError("features and labels must have equal rows")
    index = int(entry_scope_feature_index)
    if index < 0 or index >= int(features.shape[1]):
        raise ValueError("entry scope feature index is outside the feature block")

    positive = labels > 0.5
    negative = ~positive
    if not bool(positive.any()) or not bool(negative.any()):
        return torch.empty(0, dtype=torch.long, device=labels.device)

    positive_scope = float(features[positive, index].float().mean().item()) >= 0.5
    if not positive_scope:
        return torch.empty(0, dtype=torch.long, device=labels.device)

    mismatch = negative & (features[:, index].float() < 0.5)
    positions = torch.nonzero(mismatch, as_tuple=False).flatten()
    if positions.numel() == 0:
        return positions

    # Prefer negatives whose remaining source signature is close to the
    # positive anchor.  This keeps the relation a hard-negative contrast and
    # avoids flooding the objective with obviously unrelated lines.
    anchor = features[positive].float().mean(dim=0, keepdim=True)
    distances = (features[positions].float() - anchor).pow(2).mean(dim=1)
    count = min(max(int(max_negatives), 1), int(positions.numel()))
    return positions[torch.argsort(distances)[:count]]


def entry_scope_pair_loss(
    scores: Tensor,
    labels: Tensor,
    features: Tensor,
    *,
    margin: float = 0.75,
    max_negatives: int = 8,
    entry_scope_feature_index: int = ENTRY_SCOPE_FEATURE_INDEX,
) -> Tuple[Tensor, int]:
    """Return an existing-root-slot contrast and selected-pair count."""

    if scores.ndim != 1 or labels.ndim != 1:
        raise ValueError("scores and labels must be 1-D")
    if scores.shape != labels.shape or scores.shape[0] != features.shape[0]:
        raise ValueError("scores, labels and features must have aligned rows")
    positive = labels > 0.5
    matched = entry_scope_mismatch_positions(
        features,
        labels,
        entry_scope_feature_index=entry_scope_feature_index,
        max_negatives=max_negatives,
    )
    if not bool(positive.any()) or matched.numel() == 0:
        return scores.new_zeros(()), 0
    positive_score = scores[positive].mean()
    loss = F.softplus(
        float(margin) - positive_score + scores[matched]
    ).mean()
    return loss, int(matched.numel())


__all__ = [
    "ENTRY_SCOPE_FEATURE_INDEX",
    "entry_scope_mismatch_positions",
    "entry_scope_pair_loss",
]
