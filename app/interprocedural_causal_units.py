"""Interprocedural source-causal units for PG-464.

PG-463 showed that joining local guard/DFG facts is not enough when the
parser leaves named calls and returned effects disconnected.  This module
adds a conservative, source-only resolver for same-file function targets and
their effect summaries, plus a dominance-backed guard closure.  It never
uses labels or runtime answers to build a unit and never creates a candidate.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from app.cpg_engine.ast_dataflow import NodeType
from app.source_causal_units import _control_facts, _function_body, _scope_depth
from app.source_semantic_projection import (
    _DYNAMIC_WRITE,
    _actual_line,
    _file_for_record,
    _is_strong_guard,
    _native_owner,
    _nodes_at_record,
    _static_effect_regions,
    _static_edges,
    _static_owner,
    build_full_source_projection,
    source_semantic_descriptor,
    source_semantic_score,
)


_WRITE_NODES = frozenset({NodeType.ASSIGNMENT, NodeType.STATE_MUTATION})
_CALLISH_NODES = frozenset({NodeType.CALL_EXPR, NodeType.SINK_OPERATION})
_HIGHER_ORDER_CALL = re.compile(r"\)\s*\(")


def _records(item: Any) -> Tuple[Any, ...]:
    return tuple(getattr(getattr(item, "base", None), "records", ()) or ())


def _dynamic_write_node(node: Any) -> bool:
    return bool(
        getattr(node, "node_type", None) in _WRITE_NODES
        and _DYNAMIC_WRITE.search(str(getattr(node, "raw_code", "")))
    )


def _function_nodes(graph: Any, scope: str) -> Tuple[Any, ...]:
    prefix = str(scope)
    return tuple(
        node
        for node in tuple(getattr(graph, "nodes", {}).values())
        if str(getattr(node, "scope_qualname", "")) == prefix
        or str(getattr(node, "scope_qualname", "")).startswith(prefix + ".")
    )


def _resolve_call_targets(graph: Any, calls: Sequence[str]) -> Tuple[Any, ...]:
    function_nodes = dict(getattr(graph, "function_nodes", {}) or {})
    resolved: Dict[int, Any] = {}
    for call in calls:
        text = str(call)
        leaf = text.rsplit(".", 1)[-1]
        target_id = function_nodes.get(text)
        if target_id is None:
            target_id = function_nodes.get(leaf)
        if target_id is None:
            continue
        target = getattr(graph, "nodes", {}).get(int(target_id))
        if target is not None and getattr(target, "node_type", None) == NodeType.FUNCTION_DEF:
            resolved[int(target_id)] = target
    return tuple(resolved[key] for key in sorted(resolved))


def _effect_summary(graph: Any, target: Any) -> Dict[str, Any]:
    scope = str(getattr(target, "scope_qualname", ""))
    body = _function_nodes(graph, scope)
    writes = [node for node in body if _dynamic_write_node(node)]
    returns = [node for node in body if getattr(node, "node_type", None) == NodeType.RETURN_VAL]
    sink_calls = [
        node
        for node in body
        if getattr(node, "node_type", None) in _CALLISH_NODES
        and bool(getattr(node, "calls", ()))
    ]
    return {
        "dynamic_write_count": len(writes),
        "has_dynamic_write": bool(writes),
        "return_count": len(returns),
        "return_calls": bool(any(getattr(node, "calls", ()) for node in returns)),
        "sink_call_count": len(sink_calls),
        "effect_summary": (
            "dynamic_write"
            if writes
            else "sink_call"
            if sink_calls
            else "return"
            if returns
            else "none"
        ),
    }


def _dominating_guard_facts(graph: Any, node: Any) -> Dict[str, Any]:
    scope = str(getattr(node, "scope_qualname", ""))
    candidate_guards = [
        guard
        for guard in tuple(getattr(graph, "nodes", {}).values())
        if getattr(guard, "node_type", None) == NodeType.GUARD_COND
        and str(getattr(guard, "scope_qualname", "")) == scope
        and int(getattr(guard, "line_num", 0)) <= int(getattr(node, "line_num", 0))
        and graph.dominates(int(getattr(guard, "node_id", -1)), int(getattr(node, "node_id", -1)))
    ]
    direct = {
        int(guard_id): str(branch)
        for guard_id, branch in tuple(getattr(node, "control_dependencies", ()) or ())
    }
    rows = []
    for guard in sorted(candidate_guards, key=lambda value: (int(getattr(value, "line_num", 0)), int(getattr(value, "node_id", -1)))):
        fact = getattr(guard, "semantic_fact", {}) or {}
        rows.append(
            {
                "line": int(getattr(guard, "line_num", 0)),
                "branch": direct.get(int(getattr(guard, "node_id", -1)), "dominated"),
                "terminating": bool(fact.get("terminates")),
                "reserved": bool(_is_strong_guard(guard)),
                "direct": int(getattr(guard, "node_id", -1)) in direct,
            }
        )
    return {
        "dominating_guard_count": len(rows),
        "dominating_guards": tuple(rows),
        "dominating_guard_coverage": bool(rows),
        "dominating_reserved_count": sum(int(row["reserved"]) for row in rows),
        "dominating_rejecting_count": sum(int(row["terminating"] and row["branch"] in {"true", "dominated"}) for row in rows),
        "dominating_guard_shape": tuple(
            (row["branch"], row["terminating"], row["reserved"], row["direct"])
            for row in rows
        ),
    }


def _unit_key(base: Mapping[str, Any], extra: Mapping[str, Any]) -> Tuple[Any, ...]:
    return (
        str(extra.get("native_primary_node_type", "")),
        str(extra.get("write_shape", "")),
        bool(extra.get("resolved_effectful_call")),
        bool(extra.get("returned_effect_summary")),
        bool(extra.get("higher_order_call")),
        bool(extra.get("recursive_call")),
        tuple(extra.get("dominating_guard_shape", ()) or ()),
        bool(extra.get("after_loop")),
        bool(extra.get("terminal_write")),
        min(int(base.get("native_dfg_source_count", 0) or 0), 8),
    )


def interprocedural_unit_descriptor(
    item: Any,
    index: int,
    source_files: Sequence[Any],
    *,
    static_owner: Any = None,
    static_effect_regions: Optional[set[int]] = None,
    static_adjacency: Optional[Mapping[int, Sequence[int]]] = None,
) -> Dict[str, Any]:
    records = _records(item)
    record = records[int(index)]
    base_owner = static_owner if static_owner is not None else _static_owner(item, record)
    base = source_semantic_descriptor(
        item,
        int(index),
        source_files,
        static_owner=base_owner,
        static_effect_regions=static_effect_regions,
        static_adjacency=static_adjacency,
    )
    base["source_semantic_score"] = float(source_semantic_score(base))
    source_file = _file_for_record(item, record, source_files)
    if source_file is None:
        unit = {
            "native_primary_node_type": "missing",
            "write_shape": "missing",
            "resolved_call_count": 0,
            "resolved_effective_call_count": 0,
            "resolved_effectful_call": False,
            "returned_effect_summary": False,
            "higher_order_call": False,
            "recursive_call": False,
            "after_loop": False,
            "terminal_write": False,
            "dominating_guard_count": 0,
            "dominating_guard_coverage": False,
            "dominating_reserved_count": 0,
            "dominating_rejecting_count": 0,
            "dominating_guards": (),
            "dominating_guard_shape": (),
            "unit_key": ("missing",),
        }
        unit["score"] = float(base["source_semantic_score"])
        return {**base, **unit}
    owner = _native_owner(item, record, source_file, base_owner)
    nodes = _nodes_at_record(item, record, source_file, owner)
    graph = source_file.graph
    node = nodes[0] if nodes else None
    calls = tuple(
        sorted(
            {
                str(call)
                for value in nodes
                for call in tuple(getattr(value, "calls", ()) or ())
                if str(call)
            }
        )
    )
    targets = _resolve_call_targets(graph, calls)
    summaries = tuple(_effect_summary(graph, target) for target in targets)
    guard_facts = _dominating_guard_facts(graph, node) if node is not None else {
        "dominating_guard_count": 0,
        "dominating_guards": (),
        "dominating_guard_coverage": False,
        "dominating_reserved_count": 0,
        "dominating_rejecting_count": 0,
        "dominating_guard_shape": (),
    }
    predecessor_nodes = tuple(
        graph.nodes[int(previous)]
        for value in nodes
        for previous in tuple(getattr(value, "cfg_prev", ()) or ())
        if int(previous) in graph.nodes
    )
    owner_scope = str(owner.scope if owner is not None else "")
    owner_parts = set(owner_scope.split("."))
    recursive_call = any(str(call).rsplit(".", 1)[-1] in owner_parts for call in calls)
    write_node = bool(any(getattr(value, "node_type", None) in _WRITE_NODES for value in nodes))
    terminal_write = bool(write_node and nodes and all(not tuple(getattr(value, "cfg_next", ()) or ()) for value in nodes))
    after_loop = bool(any(getattr(value, "node_type", None) == NodeType.LOOP_STMT for value in predecessor_nodes))
    returned_effect_summary = bool(any(summary["return_calls"] or summary["has_dynamic_write"] for summary in summaries))
    higher_order = bool(_HIGHER_ORDER_CALL.search(str(getattr(node, "raw_code", "")))) if node is not None else False
    score = float(base["source_semantic_score"])
    score += 1.00 * float(write_node)
    score += 1.50 * float(any(summary["has_dynamic_write"] for summary in summaries))
    score += 1.25 * float(returned_effect_summary)
    score += 1.25 * float(recursive_call)
    score += 1.00 * float(higher_order)
    score += 0.90 * float(after_loop)
    score += 0.40 * float(terminal_write)
    score += 0.45 * float(guard_facts["dominating_guard_coverage"])
    score += 0.60 * float(guard_facts["dominating_reserved_count"] > 0)
    score -= 0.75 * float(not write_node)
    score -= 0.25 * float(guard_facts["dominating_guard_count"])
    unit: Dict[str, Any] = {
        "native_primary_node_id": int(getattr(node, "node_id", -1)) if node is not None else -1,
        "native_primary_node_type": str(getattr(node, "node_type", "")) if node is not None else "",
        "native_owner_scope": owner_scope,
        "scope_depth": _scope_depth(owner_scope),
        "write_shape": "dynamic_write" if bool(base.get("dynamic_write")) and write_node else "dynamic_nonwrite" if bool(base.get("dynamic_write")) else "other",
        "write_node": write_node,
        "resolved_call_count": len(targets),
        "resolved_effective_call_count": sum(int(summary["has_dynamic_write"]) for summary in summaries),
        "resolved_effectful_call": bool(any(summary["has_dynamic_write"] for summary in summaries)),
        "returned_effect_summary": returned_effect_summary,
        "higher_order_call": higher_order,
        "recursive_call": recursive_call,
        "after_loop": after_loop,
        "terminal_write": terminal_write,
        "dominating_guard_count": int(guard_facts["dominating_guard_count"]),
        "dominating_guard_coverage": bool(guard_facts["dominating_guard_coverage"]),
        "dominating_reserved_count": int(guard_facts["dominating_reserved_count"]),
        "dominating_rejecting_count": int(guard_facts["dominating_rejecting_count"]),
        "dominating_guards": tuple(guard_facts["dominating_guards"]),
        "dominating_guard_shape": tuple(guard_facts["dominating_guard_shape"]),
        "callee_effect_summaries": summaries,
    }
    unit["unit_key"] = _unit_key(base, unit)
    unit["score"] = round(float(score), 6)
    return {**base, **unit}


def project_interprocedural_units(item: Any) -> Dict[str, Any]:
    source_files = build_full_source_projection(item)
    records = _records(item)
    static_graph = getattr(getattr(item, "base", None), "static_graph", None)
    owners = {index: _static_owner(item, record) for index, record in enumerate(records)}
    effect_regions = _static_effect_regions(item)
    adjacency = _static_edges(static_graph)
    descriptors = {
        int(index): interprocedural_unit_descriptor(
            item,
            int(index),
            source_files,
            static_owner=owners[int(index)],
            static_effect_regions=effect_regions,
            static_adjacency=adjacency,
        )
        for index, record in enumerate(records)
        if bool(getattr(record, "is_dependency", False))
        and bool(getattr(record, "property_write_candidate", False))
    }
    counts = Counter(repr(value.get("unit_key")) for value in descriptors.values())
    return {
        "source_files": tuple(
            {
                "source_path": value.source_path,
                "source_sha256": value.source_sha256,
                "node_count": len(getattr(value.graph, "nodes", {})),
                "function_count": len(value.functions),
            }
            for value in source_files
        ),
        "descriptors": descriptors,
        "source_file_count": len(source_files),
        "source_node_count": sum(len(getattr(value.graph, "nodes", {})) for value in source_files),
        "candidate_count": len(descriptors),
        "unit_count": len(counts),
        "unit_collision_count": sum(1 for value in counts.values() if value > 1),
    }


__all__ = ["interprocedural_unit_descriptor", "project_interprocedural_units"]
