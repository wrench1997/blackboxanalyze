"""Parser-owned causal evidence for an offline identifiability preflight.

This module deliberately produces an evaluator/audit view.  It does not make
a vulnerability claim and it is never copied into model_input.  The purpose
is to answer a narrower question: did the AST/CFG/DFG/CPG builder preserve
enough causal facts for an anonymous path representation to distinguish a
guard, its predicate polarity, and the value reaching an effect?
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType


def _scope(node: CPGNode) -> str:
    return str(node.scope_qualname or node.scope_id or "")


def _ordered_nodes(graph: CPGGraph) -> list[CPGNode]:
    return sorted(graph.nodes.values(), key=lambda item: (item.start_byte, item.end_byte, item.node_id))


def _source_closure(graph: CPGGraph, start_ids: Iterable[int], *, scope: str) -> set[int]:
    """Return DFG ancestors in the same lexical scope, including starts."""

    result: set[int] = set()
    stack = [int(value) for value in start_ids]
    while stack:
        node_id = stack.pop()
        if node_id in result:
            continue
        node = graph.nodes.get(node_id)
        if node is None or _scope(node) != scope:
            continue
        result.add(node_id)
        stack.extend(int(value) for value in node.dfg_sources)
    return result


def _parameter_positions(graph: CPGGraph, *, scope: str) -> dict[int, int]:
    parameters = sorted(
        (node for node in graph.nodes.values() if _scope(node) == scope and node.node_type == NodeType.PARAMETER),
        key=lambda item: (item.start_byte, item.node_id),
    )
    return {int(node.node_id): index for index, node in enumerate(parameters)}


def _parameter_names(graph: CPGGraph, *, scope: str) -> dict[str, int]:
    parameters = sorted(
        (node for node in graph.nodes.values() if _scope(node) == scope and node.node_type == NodeType.PARAMETER),
        key=lambda item: (item.start_byte, item.node_id),
    )
    result: dict[str, int] = {}
    for index, node in enumerate(parameters):
        for name in node.var_defs:
            result[str(name)] = index
    return result


def _parameter_sources(
    graph: CPGGraph,
    node: CPGNode | None,
    *,
    scope: str,
) -> set[int]:
    if node is None:
        return set()
    positions = _parameter_positions(graph, scope=scope)
    closure = _source_closure(graph, [node.node_id], scope=scope)
    return {positions[node_id] for node_id in closure if node_id in positions}


def _event_index_map(pointers: list[dict[str, Any]]) -> dict[int, int]:
    return {
        int(pointer["node_index"]): index
        for index, pointer in enumerate(pointers)
        if pointer.get("kind") == "node" and "node_index" in pointer
    }


def _node_event_index(nodes: list[CPGNode], pointers: list[dict[str, Any]]) -> dict[int, int]:
    by_node_index = _event_index_map(pointers)
    return {
        int(node.node_id): int(by_node_index[index])
        for index, node in enumerate(nodes)
        if index in by_node_index
    }


def _return_reaches_effect(graph: CPGGraph, effect: CPGNode, *, scope: str) -> bool:
    """Use CFG reachability only; do not infer a returned value from a name."""

    return any(
        node.node_type == NodeType.RETURN_VAL
        and _scope(node) == scope
        and graph.is_reachable(effect.node_id, node.node_id)
        for node in graph.nodes.values()
    )


def _guard_record(
    graph: CPGGraph,
    guard: CPGNode,
    effect: CPGNode,
    *,
    node_events: dict[int, int],
    parameter_names: dict[str, int],
) -> dict[str, Any]:
    scope = _scope(effect)
    fact = guard.semantic_fact or {}
    comparisons = [
        {
            "operator": str(item.get("operator", "")),
            "literal": str(item.get("literal", "")),
            "expression": str(item.get("expression", "")),
        }
        for item in fact.get("comparisons", [])
        if isinstance(item, dict)
    ]
    checked_params = _parameter_sources(graph, guard, scope=scope)
    effect_params = _parameter_sources(graph, effect, scope=scope)
    direct_checked = {
        int(parameter_names[name])
        for name in fact.get("guard_uses", [])
        if str(name) in parameter_names
    }
    checked_params.update(direct_checked)
    branches = [str(branch) for _, branch in guard.control_dependencies]
    return {
        "event_index": node_events.get(int(guard.node_id), -1),
        "node_id": int(guard.node_id),
        "scope": scope,
        "dominates_effect": bool(graph.dominates(guard.node_id, effect.node_id)),
        "branches": branches,
        "comparisons": comparisons,
        "predicate_source_node_ids": [int(value) for value in fact.get("predicate_source_node_ids", [])],
        "checked_parameter_positions": sorted(checked_params),
        "effect_parameter_positions": sorted(effect_params),
        "checked_to_effect_binding_match": bool(checked_params & effect_params),
        "dfg_source_count": len(_source_closure(graph, [guard.node_id], scope=scope)),
    }


def project_candidate_evidence(
    graph: CPGGraph,
    *,
    pointers: list[dict[str, Any]],
    candidate_event_indices: list[int],
    target_function: str,
) -> dict[str, Any]:
    """Project typed causal observations for every parser candidate."""

    nodes = _ordered_nodes(graph)
    node_events = _node_event_index(nodes, pointers)
    event_to_node = {
        int(event_index): node
        for node_id, event_index in node_events.items()
        for node in [graph.nodes[node_id]]
    }
    target_nodes = [node for node in nodes if _scope(node).split(".")[-1] == target_function]
    if not target_nodes:
        raise ValueError("causal evidence target scope is absent")
    target_scope = _scope(target_nodes[0])
    parameter_names = _parameter_names(graph, scope=target_scope)
    candidates: list[dict[str, Any]] = []
    for candidate_event in candidate_event_indices:
        effect = event_to_node.get(int(candidate_event))
        if effect is None:
            raise ValueError(f"candidate event has no parser node: {candidate_event}")
        effect_scope = _scope(effect)
        guards = [
            graph.nodes[guard_id]
            for guard_id, _ in effect.control_dependencies
            if guard_id in graph.nodes and _scope(graph.nodes[guard_id]) == effect_scope
        ]
        guard_records = [
            _guard_record(
                graph,
                guard,
                effect,
                node_events=node_events,
                parameter_names=parameter_names if effect_scope == target_scope else _parameter_names(graph, scope=effect_scope),
            )
            for guard in guards
        ]
        comparisons = [item for record in guard_records for item in record["comparisons"]]
        operators = sorted({str(item["operator"]) for item in comparisons if str(item["operator"])})
        binding_values = [record["checked_to_effect_binding_match"] for record in guard_records]
        candidates.append(
            {
                "candidate_event_index": int(candidate_event),
                "node_id": int(effect.node_id),
                "node_type": str(effect.node_type.value),
                "scope": effect_scope,
                "scope_is_target": bool(effect_scope == target_scope),
                "guard_event_indices": [int(record["event_index"]) for record in guard_records],
                "guard_count": len(guard_records),
                "guard_dominates_effect": bool(guard_records) and all(record["dominates_effect"] for record in guard_records),
                "predicate_operators": operators,
                "predicate_operator_class": (
                    "positive" if any(op in {">", ">="} for op in operators)
                    else "nonpositive" if any(op in {"<", "<="} for op in operators)
                    else "equality" if any(op in {"==", "===", "!=", "!=="} for op in operators)
                    else "none"
                ),
                "checked_to_effect_binding_match": (
                    bool(all(binding_values)) if binding_values else None
                ),
                "checked_parameter_positions": sorted({
                    value
                    for record in guard_records
                    for value in record["checked_parameter_positions"]
                }),
                "effect_parameter_positions": sorted(_parameter_sources(graph, effect, scope=effect_scope)),
                "dfg_source_count": len(_source_closure(graph, [effect.node_id], scope=effect_scope)),
                "return_cfg_reachable": _return_reaches_effect(graph, effect, scope=effect_scope),
                "guards": guard_records,
                "evidence_complete": True,
            }
        )
    return {
        "schema_version": "pg529-causal-evidence-v1",
        "target_function": target_function,
        "target_scope": target_scope,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "fact_names": [
            "guard_count",
            "guard_dominates_effect",
            "predicate_operator_class",
            "checked_to_effect_binding_match",
            "effect_parameter_positions",
            "return_cfg_reachable",
        ],
        "source_of_facts": "AST/CFG/DFG/CPG parser graph only",
    }


def anonymous_candidate_features(
    events: list[list[float]],
    paths: list[list[int]],
    *,
    node_offset: int,
    node_type_count: int,
    relation_offset: int,
    relation_type_count: int,
    operator_offset: int,
    operator_count: int,
) -> list[float]:
    """Summarize only the features present in the model-facing event view."""

    if not paths:
        raise ValueError("candidate has empty causal path")
    selected = [events[index] for index in paths]
    width = len(selected[0])
    if any(len(item) != width for item in selected):
        raise ValueError("candidate path event width drift")
    mean_values = [sum(item[col] for item in selected) / len(selected) for col in range(width)]
    max_values = [max(item[col] for item in selected) for col in range(width)]
    final = list(selected[-1])
    has_guard = any(max_values[node_offset + index] > 0.5 for index in range(node_type_count) if node_offset + index < width)
    relation_start = relation_offset
    relation_end = min(width, relation_offset + relation_type_count)
    op_start = operator_offset
    op_end = min(width, operator_offset + operator_count)
    structural = [
        float(len(paths)),
        float(has_guard),
        float(any(value > 0.5 for value in max_values[relation_start:relation_end])),
        float(any(value > 0.5 for value in max_values[op_start:op_end])),
    ]
    return mean_values + max_values + final + structural
