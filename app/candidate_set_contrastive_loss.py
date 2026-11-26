"""Small candidate-set contrastive loss for PG-467.

The loss compares a source-derived *review set* with candidates outside that
set.  It intentionally does not choose a unique root inside the review set and
does not add an inference-time filter or model head.  The caller is
responsible for constructing the review set only from training-source
evidence.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


def candidate_set_contrastive_loss(
    candidate_scores: Tensor,
    candidate_indices: Sequence[int],
    review_indices: Iterable[int],
    *,
    margin: float = 0.25,
) -> Tensor:
    """Push the mean review-set score above the best outside score.

    An empty or all-inclusive set produces a differentiable zero.  Indexes
    are opaque record identifiers; no package, source line, fixed marker,
    evaluator answer, or root label is inspected here.
    """

    if candidate_scores.ndim != 1 or len(candidate_indices) != int(candidate_scores.shape[0]):
        raise ValueError("candidate_scores and candidate_indices must be aligned vectors")
    review = {int(index) for index in review_indices}
    review_positions = [
        position for position, index in enumerate(candidate_indices) if int(index) in review
    ]
    outside_positions = [
        position for position, index in enumerate(candidate_indices) if int(index) not in review
    ]
    if not review_positions or not outside_positions:
        return candidate_scores.sum() * 0.0
    review_mean = candidate_scores[torch.tensor(review_positions, device=candidate_scores.device)].mean()
    outside_max = candidate_scores[torch.tensor(outside_positions, device=candidate_scores.device)].max()
    return F.softplus(candidate_scores.new_tensor(float(margin)) + outside_max - review_mean)


__all__ = ["candidate_set_contrastive_loss"]
