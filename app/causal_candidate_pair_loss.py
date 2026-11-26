"""Training-only hard negatives for causal candidate alignment.

The caller supplies a bounded source-derived effect block and existing root
scores.  The helper selects negatives that are structurally close to the
positive but lack the observed effectful-callee relation, then applies a
pairwise loss to the existing root slot.  It never creates an inference head,
reads a package/advisory, or emits a payload.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


def causal_candidate_pair_loss(
    scores: Tensor,
    labels: Tensor,
    effect_features: Tensor,
    *,
    relation_indices: Sequence[int] = (14, 15),
    margin: float = 1.0,
    max_negatives: int = 4,
) -> Tensor:
    """Penalize close candidates that lack a causal callee relation.

    ``labels`` is used only by the training caller to identify the positive
    candidate.  All selection facts come from ``effect_features``.  When the
    positive does not have a positive relation marker, this loss is a no-op.
    """

    if scores.ndim != 1 or labels.ndim != 1 or effect_features.ndim != 2:
        raise ValueError("scores, labels and effect_features have invalid rank")
    if scores.shape[0] != labels.shape[0] or scores.shape[0] != effect_features.shape[0]:
        raise ValueError("scores, labels and effect_features must be aligned")
    if not torch.isfinite(scores).all() or not torch.isfinite(effect_features).all():
        raise ValueError("scores and effect_features must be finite")
    positive = labels > 0.5
    negative = ~positive
    if not bool(positive.any()) or not bool(negative.any()):
        return scores.new_zeros(())
    relation = tuple(int(index) for index in relation_indices)
    if not relation or min(relation) < 0 or max(relation) >= effect_features.shape[1]:
        raise ValueError("relation_indices outside effect feature block")
    positive_relation = effect_features[positive][:, relation].float().mean(dim=0).mean()
    if float(positive_relation.detach().item()) <= 0.5:
        return scores.new_zeros(())

    negative_positions = torch.nonzero(negative, as_tuple=False).flatten()
    negative_features = effect_features[negative_positions].float()
    # Match on every non-relation effect factor first.  This makes the pair a
    # controlled structural comparison rather than an arbitrary decoy.
    keep = [index for index in range(effect_features.shape[1]) if index not in relation]
    if keep:
        anchor = effect_features[positive][:, keep].float().mean(dim=0, keepdim=True)
        distance = (negative_features[:, keep] - anchor).pow(2).mean(dim=1)
    else:
        distance = negative_features.new_zeros((negative_features.shape[0],))
    lacks_relation = negative_features[:, relation].float().mean(dim=1) < 0.5
    eligible = torch.nonzero(lacks_relation, as_tuple=False).flatten()
    if eligible.numel() == 0:
        eligible = torch.arange(negative_positions.numel(), device=negative_positions.device)
    count = min(max(int(max_negatives), 1), int(eligible.numel()))
    matched = negative_positions[eligible[torch.argsort(distance[eligible])[:count]]]
    return F.softplus(
        float(margin) - scores[positive].mean() + scores[matched]
    ).mean()


__all__ = ["causal_candidate_pair_loss"]
