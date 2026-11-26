"""Anonymous analysis-scope channels for PG-531.

PG-530 proved that parser facts changed correctly between matched variants,
but its anonymous candidate pool had no indication of which public/API scope
was under review.  This module appends four bounded role channels to the
PG-530 event.  The role is derived from an explicit analysis-scope input
(public entrypoint/call-boundary selection), never from a vulnerability label,
source text, function name or evaluator answer.
"""
from __future__ import annotations

from typing import Any

from app.causal_event_projection_v2 import EVENT_DIM_V2, augment_events
from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType


ENTRYPOINT_EXTRA_DIM = 4
EVENT_DIM_V3 = EVENT_DIM_V2 + ENTRYPOINT_EXTRA_DIM


def _scope(node: CPGNode) -> str:
    return str(node.scope_qualname or node.scope_id or "")


def _leaf(scope: str) -> str:
    return scope.split(".")[-1] if scope else ""


def _ordered_nodes(graph: CPGGraph) -> list[CPGNode]:
    return sorted(graph.nodes.values(), key=lambda item: (item.start_byte, item.end_byte, item.node_id))


def _analysis_scopes(graph: CPGGraph, analysis_entrypoint: str) -> set[str]:
    if not str(analysis_entrypoint).strip():
        raise ValueError("PG-531 analysis entrypoint is empty")
    scopes = {
        _scope(node)
        for node in graph.nodes.values()
        if _leaf(_scope(node)) == str(analysis_entrypoint)
    }
    if not scopes:
        raise ValueError("PG-531 analysis entrypoint is not represented in CPG")
    return scopes


def _node_role(node: CPGNode, scopes: set[str]) -> list[float]:
    scope = _scope(node)
    in_scope = float(scope in scopes)
    return [
        in_scope,
        float(in_scope and node.node_type == NodeType.FUNCTION_DEF),
        float(in_scope and node.node_type == NodeType.PARAMETER),
        float(in_scope and node.node_type in {NodeType.STATE_MUTATION, NodeType.SINK_OPERATION}),
    ]


def _relation_role(
    pointer: dict[str, Any],
    *,
    nodes: list[CPGNode],
    scopes: set[str],
) -> list[float]:
    source_index = int(pointer.get("source_index", -1))
    target_index = int(pointer.get("target_index", -1))
    if not (0 <= source_index < len(nodes) and 0 <= target_index < len(nodes)):
        raise ValueError("PG-531 relation pointer out of range")
    source_in = float(_scope(nodes[source_index]) in scopes)
    target_in = float(_scope(nodes[target_index]) in scopes)
    return [
        source_in,
        target_in,
        float(source_in != target_in),
        float(str(pointer.get("relation", "")) == "CALL"),
    ]


def augment_entrypoint_events(
    graph: CPGGraph,
    base_events: list[list[float]],
    pointers: list[dict[str, Any]],
    *,
    analysis_entrypoint: str,
) -> list[list[float]]:
    """Append role channels while preserving PG-530 event order losslessly."""

    if len(base_events) != len(pointers):
        raise ValueError("PG-531 event/pointer cardinality drift")
    nodes = _ordered_nodes(graph)
    scopes = _analysis_scopes(graph, analysis_entrypoint)
    result: list[list[float]] = []
    for event, pointer in zip(base_events, pointers):
        if len(event) != EVENT_DIM_V2:
            raise ValueError("PG-531 PG-530 event width drift")
        if pointer.get("kind") == "node":
            node_index = int(pointer.get("node_index", -1))
            if not 0 <= node_index < len(nodes):
                raise ValueError("PG-531 node pointer drift")
            role = _node_role(nodes[node_index], scopes)
        elif pointer.get("kind") == "relation":
            role = _relation_role(pointer, nodes=nodes, scopes=scopes)
        else:
            raise ValueError("PG-531 unknown pointer kind")
        if len(role) != ENTRYPOINT_EXTRA_DIM or any(value not in {0.0, 1.0} for value in role):
            raise ValueError("PG-531 analysis-scope role contract drift")
        result.append([float(value) for value in event] + role)
    return result


__all__ = ["ENTRYPOINT_EXTRA_DIM", "EVENT_DIM_V3", "augment_entrypoint_events"]
