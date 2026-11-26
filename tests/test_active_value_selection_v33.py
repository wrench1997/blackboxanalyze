from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLAN = ROOT / "research" / "website_hybrid_plan_execution_v1"
V32 = PLAN / "whole_goal_value_conditioned_v32"
sys.path[:0] = [str(ROOT), str(V32), str(PLAN / "relation_consumer_v21")]

from app.active_value_selection import active_value_selection_contexts
from new_relations import build, validate
from sources import case_source


def contexts_for(ref: str):
    graph = build({"input.js": case_source(ref)})
    method = graph.projection_stats["method_field_overlay"]
    overlay = validate(graph)
    return active_value_selection_contexts(
        call_field_writes=method["call_field_writes"],
        calls=method["calls"],
        method_returns=overlay["method_returns"],
        member_reads=overlay["member_reads"],
        occurrence_count=len(graph.projection_stats["source_binding_overlay"]["nodes"]),
    ), method, overlay


def test_candidate_joins_only_its_active_receiver_write_to_returned_member():
    contexts, method, overlay = contexts_for("train_direct_get:candidate")
    assert len(method["call_field_writes"]) == 1
    assert len(contexts) == 1
    context = contexts[0]
    returned_calls = {row["call"] for row in overlay["method_returns"]}
    assert context["consumer_call"] in returned_calls
    assert context["write_call"] == method["call_field_writes"][0]["call"]
    assert context["read_occurrences"]
    assert all(
        read["value"] == context["consumer_call"]
        for read in overlay["member_reads"]
        if read["read"] in context["read_occurrences"]
    )


def test_overwrite_selects_the_last_source_ordered_write_not_the_stale_value():
    contexts, method, _ = contexts_for("train_direct_get:overwritten")
    writes = method["call_field_writes"]
    assert len(writes) >= 2
    assert len(contexts) == 1
    selected = contexts[0]
    writes_by_assignment = {row["assignment"]: row for row in writes}
    selected_write = writes_by_assignment[selected["write_assignment"]]
    latest = max(
        writes,
        key=lambda row: (row["call"], row["assignment"]),
    )
    assert selected_write["call"] == latest["call"]
    assert selected_write["assignment"] == latest["assignment"]


def test_wrong_receiver_write_is_not_cross_pooled_into_return_path():
    contexts, method, _ = contexts_for("train_direct_get:wrong_receiver")
    assert method["call_field_writes"]
    # The only write belongs to `right`; the returned member comes from `left`.
    assert contexts == []


def test_hard_constant_keeps_a_source_bound_context_without_a_risk_rule():
    contexts, method, _ = contexts_for("train_direct_get:hard_constant")
    assert len(contexts) == 1
    write = next(
        row
        for row in method["call_field_writes"]
        if row["call"] == contexts[0]["write_call"]
        and row["assignment"] == contexts[0]["write_assignment"]
    )
    assert write["actual_occurrence"] is not None
    assert "risk" not in write and "oracle" not in write


def test_invalid_coordinate_fails_closed():
    with pytest.raises(ValueError, match="source_occurrence_order_invalid"):
        active_value_selection_contexts(
            call_field_writes=[],
            calls=[{"call": 99, "receiver_binding_declaration": 1}],
            method_returns=[],
            member_reads=[],
            occurrence_count=1,
        )
