"""Bounded train-only structural counterfactual templates.

The templates are feature-space pairs, not source code and not evaluator
answers.  They change only the two existing effect-provenance relation
coordinates so the existing root slot can learn a controlled structural
contrast.  They are never included in model context or holdout evidence.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import Tensor


def make_effect_relation_template_pair(
    anchor_features: Tensor,
    *,
    effect_feature_dim: int = 16,
    relation_indices: Sequence[int] = (14, 15),
) -> Tuple[Tensor, Tensor]:
    """Return ``(relation_present, relation_absent)`` feature-space twins."""

    if anchor_features.ndim != 1 or anchor_features.numel() < int(effect_feature_dim):
        raise ValueError("anchor_features must be a 1-D full structural vector")
    relation = tuple(int(index) for index in relation_indices)
    if not relation or min(relation) < 0 or max(relation) >= int(effect_feature_dim):
        raise ValueError("relation_indices outside effect block")
    positive = anchor_features.detach().clone().float()
    negative = positive.clone()
    start = int(positive.numel()) - int(effect_feature_dim)
    for index in relation:
        positive[start + index] = 1.0
        negative[start + index] = 0.0
    return positive, negative


def make_effect_bundle_template_pair(
    anchor_features: Tensor,
    *,
    effect_feature_dim: int = 16,
    changed_indices: Sequence[int] = (3, 4, 5, 12, 13, 14, 15),
) -> Tuple[Tensor, Tensor]:
    """Return twins for the complete call-result-to-effect feature bundle.

    The indices describe existing source-derived effect coordinates only:
    RHS-call/effect flow, nonconstant effect flow, and caller-to-callee
    relation.  The pair remains a train-only feature-space construction.
    """

    if anchor_features.ndim != 1 or anchor_features.numel() < int(effect_feature_dim):
        raise ValueError("anchor_features must be a 1-D full structural vector")
    changed = tuple(int(index) for index in changed_indices)
    if not changed or min(changed) < 0 or max(changed) >= int(effect_feature_dim):
        raise ValueError("changed_indices outside effect block")
    positive = anchor_features.detach().clone().float()
    negative = positive.clone()
    start = int(positive.numel()) - int(effect_feature_dim)
    for index in changed:
        positive[start + index] = 1.0
        negative[start + index] = 0.0
    return positive, negative


__all__ = [
    "make_effect_bundle_template_pair",
    "make_effect_relation_template_pair",
]
