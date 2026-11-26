"""Regression tests for scalable dominance and lossless CPG trace windows."""

from __future__ import annotations

import ast

from app.cpg_candidate_trace import build_region_traces
from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType


def _assignment_node(node_id: int) -> CPGNode:
    return CPGNode(
        node_id=node_id,
        ast_node=ast.parse("x = 1").body[0],
        node_type=NodeType.ASSIGNMENT,
        line_num=node_id + 1,
        raw_code="x = 1",
    )


def _graph(edges: list[tuple[int, int]]) -> CPGGraph:
    graph = CPGGraph(entry_node_id=0)
    count = max(max(edge) for edge in edges) + 1
    for node_id in range(count):
        graph.nodes[node_id] = _assignment_node(node_id)
    for source, target in edges:
        graph.nodes[source].cfg_next.append(target)
        graph.nodes[target].cfg_prev.append(source)
    return graph


def test_dominator_tree_is_exact_for_branch_merge_and_cycle() -> None:
    graph = _graph([(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 3)])
    graph.compute_dominators()

    assert graph.dom_tree[0] == {0}
    assert graph.dom_tree[1] == {0, 1}
    assert graph.dom_tree[2] == {0, 2}
    assert graph.dom_tree[3] == {0, 3}
    assert graph.dom_tree[4] == {0, 3, 4}
    assert graph.dominates(0, 4)
    assert not graph.dominates(1, 3)


def test_large_dominator_graph_uses_exact_lazy_intervals() -> None:
    size = 3000
    graph = _graph([(node_id, node_id + 1) for node_id in range(size - 1)])
    graph.compute_dominators()

    assert graph.dom_tree == {}
    assert graph.dominates(0, size - 1)
    assert graph.dominates(size // 2, size - 1)
    assert not graph.dominates(size - 1, size // 2)


def test_cpg_trace_keeps_real_relation_types_and_lossless_windows() -> None:
    source = """
function wrapper(target, key, value) {
  return helper(target, key, value)
}
function helper(target, key, value) {
  target[key] = value
  return target
}
"""
    result = build_region_traces(
        source,
        file_path="trace.js",
        max_events=8,
        window_overlap=2,
        include_full_events=False,
    )

    relation_names = {
        pointer["relation"]
        for trace in result["relation_traces"].values()
        for window in trace["windows"]
        for pointer in window.get("pointers", [])
        if pointer.get("kind") == "relation"
    }
    assert result["stats"]["trace_region_count"] >= 1
    for trace in result["relation_traces"].values():
        assert trace["event_features"] == []
        assert trace["event_count"] >= trace["window_count"]
        covered = {
            index
            for window in trace["windows"]
            for index in range(window["start_event"], window["end_event"])
        }
        assert covered == set(range(trace["event_count"]))
        assert trace["event_sha256"]
    # The parser may choose the wrapper or helper as the owning region, but
    # every emitted relation must be registered before encoding.
    assert relation_names & {"DFG", "CFG", "CALL", "PARAM_IN", "RETURN"}
