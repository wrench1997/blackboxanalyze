"""Relation-aware anonymous event projection for PG-530.

The legacy 112-dimensional event remains the first part of every event.  This
module appends bounded parser-owned structural channels so a path reader can
see DFG alias provenance and parameter-position relationships without seeing
identifiers, source text, coordinates, labels or evaluator answers.
"""
from __future__ import annotations

from typing import Any

from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType
from app.continuous_causal_note_dataset import EVENT_DIM as BASE_EVENT_DIM


EXTRA_EVENT_DIM = 16
EVENT_DIM_V2 = BASE_EVENT_DIM + EXTRA_EVENT_DIM
NODE_TYPE_VALUES = tuple(node_type.value for node_type in NodeType)


def _scope(node: CPGNode) -> str:
    return str(node.scope_qualname or node.scope_id or "")


def _ordered_nodes(graph: CPGGraph) -> list[CPGNode]:
    return sorted(graph.nodes.values(), key=lambda item: (item.start_byte, item.end_byte, item.node_id))


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _kind_code(node: CPGNode | None) -> float:
    if node is None:
        return 0.0
    try:
        index = NODE_TYPE_VALUES.index(node.node_type.value)
    except ValueError:
        return 0.0
    return _bounded(index / max(1, len(NODE_TYPE_VALUES) - 1))


def _parameter_positions(nodes: list[CPGNode]) -> dict[int, int]:
    by_scope: dict[str, list[CPGNode]] = {}
    for node in nodes:
        if node.node_type == NodeType.PARAMETER:
            by_scope.setdefault(_scope(node), []).append(node)
    result: dict[int, int] = {}
    for scope, parameters in by_scope.items():
        for index, node in enumerate(sorted(parameters, key=lambda item: (item.start_byte, item.node_id))):
            result[int(node.node_id)] = index
    return result


def _dfg_depth(graph: CPGGraph, node: CPGNode, *, max_depth: int = 8) -> int:
    frontier = [int(node.node_id)]
    visited: set[int] = set()
    depth = 0
    while frontier and depth < max_depth:
        next_frontier: list[int] = []
        for node_id in frontier:
            if node_id in visited:
                continue
            visited.add(node_id)
            current = graph.nodes.get(node_id)
            if current is not None:
                next_frontier.extend(int(value) for value in current.dfg_sources)
        if next_frontier:
            depth += 1
        frontier = next_frontier
    return depth


def _node_extra(node: CPGNode, *, parameter_positions: dict[int, int], graph: CPGGraph) -> list[float]:
    fact = node.semantic_fact or {}
    comparisons = fact.get("comparisons") or fact.get("comparison_facts") or []
    parameter_position = parameter_positions.get(int(node.node_id), -1)
    return [
        _bounded(len(comparisons) / 4.0),
        _bounded(len(fact.get("predicate_source_node_ids") or []) / 4.0),
        _bounded(len(node.dfg_sources) / 8.0),
        _bounded(len(node.control_dependencies) / 4.0),
        _bounded((parameter_position + 1) / 8.0) if parameter_position >= 0 else 0.0,
        _bounded(len(node.var_defs) / 4.0),
        _bounded(len(node.var_uses) / 8.0),
        _bounded(_dfg_depth(graph, node) / 8.0),
    ]


def _relation_extra(
    pointer: dict[str, Any],
    *,
    nodes: list[CPGNode],
    parameter_positions: dict[int, int],
) -> list[float]:
    source_index = int(pointer.get("source_index", -1))
    target_index = int(pointer.get("target_index", -1))
    source = nodes[source_index] if 0 <= source_index < len(nodes) else None
    target = nodes[target_index] if 0 <= target_index < len(nodes) else None
    relation = str(pointer.get("relation", ""))
    return [
        _kind_code(source),
        _kind_code(target),
        float(relation == "DFG"),
        _bounded(float(pointer.get("variable_slot", 0)) / 8.0),
        _bounded((parameter_positions.get(int(source.node_id), -1) + 1) / 8.0) if source is not None and int(source.node_id) in parameter_positions else 0.0,
        _bounded((parameter_positions.get(int(target.node_id), -1) + 1) / 8.0) if target is not None and int(target.node_id) in parameter_positions else 0.0,
        float(source is not None and target is not None and _scope(source) == _scope(target)),
        float(relation in {"CONTROL_TRUE", "CONTROL_BODY"}),
    ]


def augment_events(
    graph: CPGGraph,
    base_events: list[list[float]],
    pointers: list[dict[str, Any]],
) -> list[list[float]]:
    """Append 16 bounded structural channels without changing event order."""

    if len(base_events) != len(pointers):
        raise ValueError("PG-530 event/pointer cardinality drift")
    nodes = _ordered_nodes(graph)
    parameter_positions = _parameter_positions(nodes)
    result: list[list[float]] = []
    for event, pointer in zip(base_events, pointers):
        if len(event) != BASE_EVENT_DIM:
            raise ValueError("PG-530 base event width drift")
        if pointer.get("kind") == "node":
            node_index = int(pointer.get("node_index", -1))
            if not 0 <= node_index < len(nodes):
                raise ValueError("PG-530 node pointer drift")
            extra = _node_extra(nodes[node_index], parameter_positions=parameter_positions, graph=graph) + [0.0] * 8
        elif pointer.get("kind") == "relation":
            extra = [0.0] * 8 + _relation_extra(pointer, nodes=nodes, parameter_positions=parameter_positions)
        else:
            raise ValueError("PG-530 unknown pointer kind")
        if len(extra) != EXTRA_EVENT_DIM or any(not 0.0 <= float(value) <= 1.0 for value in extra):
            raise ValueError("PG-530 extra event feature contract drift")
        result.append([float(value) for value in event] + extra)
    return result
