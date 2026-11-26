"""Small, label-side ranking metrics for offline research evaluation.

The functions in this module are deliberately model-agnostic.  They consume
only evaluator-side scores and graded relevance values, use a deterministic
tie break, and never expose labels or target metadata to a model.  A ranking
metric is not a vulnerability proof; callers must report candidate coverage,
package-level discrimination, and safety/abstention metrics separately.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence


def rank_order(scores: Sequence[float]) -> list[int]:
    """Return finite score indices from best to worst with stable ties."""

    finite = [
        (index, float(score))
        for index, score in enumerate(scores)
        if math.isfinite(float(score))
    ]
    return [index for index, _ in sorted(finite, key=lambda item: (-item[1], item[0]))]


def first_relevant_rank(
    scores: Sequence[float],
    relevance: Sequence[float],
) -> int | None:
    """Return the 1-based rank of the first item with positive relevance."""

    if len(scores) != len(relevance):
        raise ValueError("scores and relevance must have equal length")
    relevant = {index for index, value in enumerate(relevance) if float(value) > 0.0}
    if not relevant:
        return None
    return next(
        (rank for rank, index in enumerate(rank_order(scores), start=1) if index in relevant),
        None,
    )


def reciprocal_rank(scores: Sequence[float], relevance: Sequence[float]) -> float:
    rank = first_relevant_rank(scores, relevance)
    return 0.0 if rank is None else 1.0 / float(rank)


def recall_at_k(scores: Sequence[float], relevance: Sequence[float], k: int) -> float:
    """For a single ranked list, return whether any relevant item is in top-k."""

    if int(k) <= 0:
        return 0.0
    if len(scores) != len(relevance):
        raise ValueError("scores and relevance must have equal length")
    order = rank_order(scores)[: int(k)]
    return float(any(float(relevance[index]) > 0.0 for index in order))


def review_cost(
    scores: Sequence[float],
    relevance: Sequence[float],
) -> int:
    """Number of candidates a reviewer must inspect before first relevance.

    If no relevant candidate is present, the cost is ``finite_count + 1``.
    This makes missing-candidate coverage distinguishable from a good rank.
    """

    rank = first_relevant_rank(scores, relevance)
    return len(rank_order(scores)) + 1 if rank is None else int(rank)


def normalized_first_rank(
    scores: Sequence[float],
    relevance: Sequence[float],
) -> float:
    """Map first relevant rank to [0, 1], where 0 is best.

    A missing relevant item is scored as 1.0.  Lists with <=1 finite item use
    0.0 for a present item and 1.0 for a missing item.
    """

    finite_count = len(rank_order(scores))
    rank = first_relevant_rank(scores, relevance)
    if rank is None:
        return 1.0
    if finite_count <= 1:
        return 0.0
    return float(rank - 1) / float(finite_count - 1)


def ndcg_at_k(
    scores: Sequence[float],
    relevance: Sequence[float],
    k: int,
) -> float:
    """Compute deterministic graded nDCG@k for one ranked list."""

    if int(k) <= 0:
        return 0.0
    if len(scores) != len(relevance):
        raise ValueError("scores and relevance must have equal length")
    order = rank_order(scores)[: int(k)]

    def gain(value: float) -> float:
        return max(0.0, 2.0 ** float(value) - 1.0)

    dcg = sum(
        gain(float(relevance[index])) / math.log2(rank + 2.0)
        for rank, index in enumerate(order)
    )
    ideal = sorted(
        (float(value) for index, value in enumerate(relevance) if math.isfinite(float(scores[index]))),
        reverse=True,
    )[: int(k)]
    idcg = sum(gain(value) / math.log2(rank + 2.0) for rank, value in enumerate(ideal))
    return 0.0 if idcg <= 0.0 else float(dcg / idcg)


def average_precision(scores: Sequence[float], relevance: Sequence[float]) -> float:
    """Compute binary average precision for one ranked list."""

    if len(scores) != len(relevance):
        raise ValueError("scores and relevance must have equal length")
    relevant = {index for index, value in enumerate(relevance) if float(value) > 0.0}
    if not relevant:
        return 0.0
    order = rank_order(scores)
    hit_count = 0
    total = 0.0
    for rank, index in enumerate(order, start=1):
        if index in relevant:
            hit_count += 1
            total += float(hit_count) / float(rank)
    return total / float(len(relevant))


def roc_auc(scores: Sequence[float], labels: Sequence[float]) -> float:
    """Compute tie-aware ROC AUC for one binary scored population.

    ``labels`` are interpreted as positive when strictly greater than zero.
    A population without both classes is undefined and returns ``0.0`` so a
    caller cannot accidentally treat a one-class slice as a capability pass.
    """

    if len(scores) != len(labels):
        raise ValueError("scores and labels must have equal length")
    values = [
        (float(score), 1 if float(label) > 0.0 else 0)
        for score, label in zip(scores, labels)
        if math.isfinite(float(score))
    ]
    positives = sum(label for _, label in values)
    negatives = len(values) - positives
    if positives <= 0 or negatives <= 0:
        return 0.0
    values.sort(key=lambda item: item[0])
    rank_sum = 0.0
    position = 0
    while position < len(values):
        end = position + 1
        while end < len(values) and values[end][0] == values[position][0]:
            end += 1
        mean_rank = (float(position + 1) + float(end)) / 2.0
        rank_sum += mean_rank * sum(label for _, label in values[position:end])
        position = end
    return float((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def summarize_ranking(
    scores: Sequence[float],
    relevance: Sequence[float],
    *,
    ks: Iterable[int] = (1, 5, 10),
) -> dict[str, float | int | None]:
    """Return the core complementary metrics for one ranked candidate list."""

    if len(scores) != len(relevance):
        raise ValueError("scores and relevance must have equal length")
    rank = first_relevant_rank(scores, relevance)
    result: dict[str, float | int | None] = {
        "finite_count": len(rank_order(scores)),
        "first_relevant_rank": rank,
        "mrr": reciprocal_rank(scores, relevance),
        "review_cost": review_cost(scores, relevance),
        "normalized_first_rank": normalized_first_rank(scores, relevance),
        "average_precision": average_precision(scores, relevance),
    }
    for k in ks:
        k_int = int(k)
        result[f"recall_at_{k_int}"] = recall_at_k(scores, relevance, k_int)
        result[f"ndcg_at_{k_int}"] = ndcg_at_k(scores, relevance, k_int)
    return result


__all__ = [
    "average_precision",
    "first_relevant_rank",
    "ndcg_at_k",
    "normalized_first_rank",
    "rank_order",
    "recall_at_k",
    "roc_auc",
    "reciprocal_rank",
    "review_cost",
    "summarize_ranking",
]
