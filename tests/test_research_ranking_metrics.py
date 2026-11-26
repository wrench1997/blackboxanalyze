from __future__ import annotations

import math

from app.research_ranking_metrics import (
    first_relevant_rank,
    ndcg_at_k,
    rank_order,
    roc_auc,
    summarize_ranking,
)


def test_ranking_metrics_distinguish_review_set_from_first_choice() -> None:
    scores = [0.9, 0.8, 0.7, 0.6, 0.5]
    relevance = [0.0, 0.0, 3.0, 0.0, 0.0]
    result = summarize_ranking(scores, relevance, ks=(1, 5))

    assert result["first_relevant_rank"] == 3
    assert result["mrr"] == 1.0 / 3.0
    assert result["review_cost"] == 3
    assert result["recall_at_1"] == 0.0
    assert result["recall_at_5"] == 1.0
    assert result["ndcg_at_1"] == 0.0
    assert result["ndcg_at_5"] > 0.0


def test_ties_are_stable_and_missing_candidate_is_not_a_good_rank() -> None:
    assert rank_order([1.0, 1.0, -math.inf]) == [0, 1]
    assert first_relevant_rank([1.0, 1.0], [0.0, 1.0]) == 2
    missing = summarize_ranking([0.2, 0.1], [0.0, 0.0], ks=(1, 5))
    assert missing["first_relevant_rank"] is None
    assert missing["review_cost"] == 3
    assert missing["normalized_first_rank"] == 1.0
    assert missing["recall_at_5"] == 0.0
    assert missing["ndcg_at_5"] == 0.0


def test_ndcg_respects_graded_relevance() -> None:
    scores = [0.9, 0.8, 0.7]
    good = ndcg_at_k(scores, [3.0, 2.0, 0.0], 3)
    worse = ndcg_at_k(scores, [0.0, 2.0, 3.0], 3)
    assert good == 1.0
    assert 0.0 < worse < good


def test_roc_auc_is_tie_aware_and_rejects_one_class_as_undefined() -> None:
    assert roc_auc([0.9, 0.8, 0.2, 0.1], [1.0, 1.0, 0.0, 0.0]) == 1.0
    assert roc_auc([0.5, 0.5, 0.1, 0.1], [1.0, 0.0, 1.0, 0.0]) == 0.5
    assert roc_auc([0.9, 0.8], [1.0, 1.0]) == 0.0
