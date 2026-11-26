"""Source-derived causal write units for the PG-463 preflight.

PG-462 repaired full-file parsing and absolute span alignment, but its
label-free score still ranked several reachable helper writes above the
observed root.  This module keeps the next diagnostic on the evaluator side
and joins the facts that describe one write path: write shape, guard branch
and termination, native dataflow, resolved call/effect relation, callback
ancestry, and CFG boundary shape.

The module never reads a root label, fixed version, advisory, runtime answer,
package identity, response, target, payload, or model logits while building a
unit.  It creates no candidates and is not a vulnerability verdict.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from app.cpg_engine.ast_dataflow import NodeType
from app.source_semantic_projection import (
    _DYNAMIC_WRITE,
    _actual_line,
    _file_for_record,
    _is_strong_guard,
    _native_owner,
    _nodes_at_record,
    _static_effect_closure,
    _static_effect_regions,
    _static_edges,
    _static_owner,
    _transitive_sources,
    build_full_source_projection,
    source_semantic_descriptor,
    source_semantic_score,
)


_WRITE_NODES = frozenset({NodeType.ASSIGNMENT, NodeType.STATE_MUTATION})
_CALL_NODES = frozenset({NodeType.CALL_EXPR, NodeType.SINK_OPERATION})


def _records(item: Any) -> Tuple[Any, ...]:
    return tuple(getattr(getattr(item, "base", None), "records", ()) or ())


def _scope_depth(scope: str) -> int:
    return len(tuple(part for part in str(scope).split(".") if part))


def _dynamic_write_node(node: Any) -> bool:
    return bool(
        getattr(node, "node_type", None) in _WRITE_NODES
        and _DYNAMIC_WRITE.search(str(getattr(node, "raw_code", "")))
    )


def _function_body(graph: Any, scope: str) -> Tuple[Any, ...]:
    prefix = str(scope)
    return tuple(
        node
        for node in tuple(getattr(graph, "nodes", {}).values())
        if str(getattr(node, "scope_qualname", "")) == prefix
        or str(getattr(node, "scope_qualname", "")).startswith(prefix + ".")
    )


def _resolve_calls(graph: Any, owner_scope: str, calls: Sequence[str]) -> Tuple[Dict[str, Any], ...]:
    """Resolve only parser-registered local function names."""

    resolved: Dict[int, Any] = {}
    function_nodes = dict(getattr(graph, "function_nodes", {}) or {})
    owner_parts = set(str(owner_scope).split("."))
    for call in calls:
        text = str(call)
        leaf = text.rsplit(".", 1)[-1]
        node_id = function_nodes.get(text)
        if node_id is None:
            node_id = function_nodes.get(leaf)
        if node_id is None:
            continue
        node = getattr(graph, "nodes", {}).get(int(node_id))
        if node is None or getattr(node, "node_type", None) != NodeType.FUNCTION_DEF:
            continue
        resolved[int(node_id)] = node
    return tuple(resolved[key] for key in sorted(resolved))


def _control_facts(graph: Any, nodes: Sequence[Any]) -> Dict[str, Any]:
    rows = []
    for node in nodes:
        for guard_id, branch in tuple(getattr(node, "control_dependencies", ()) or ()):
            guard = getattr(graph, "nodes", {}).get(int(guard_id))
            if guard is None or getattr(guard, "node_type", None) != NodeType.GUARD_COND:
                continue
            fact = getattr(guard, "semantic_fact", {}) or {}
            terminating = bool(fact.get("terminates"))
            reserved = bool(_is_strong_guard(guard))
            rows.append(
                {
                    "line": int(getattr(guard, "line_num", 0)),
                    "branch": str(branch),
                    "terminating": terminating,
                    "reserved": reserved,
                    "dominates": bool(
                        graph.dominates(int(guard_id), int(getattr(node, "node_id", -1)))
                    ),
                }
            )
    rows.sort(key=lambda value: (value["line"], value["branch"]))
    return {
        "guards": tuple(rows),
        "guard_count": len(rows),
        "terminating_guard_count": sum(int(row["terminating"]) for row in rows),
        "dominance_verified": bool(rows) and all(bool(row["dominates"]) for row in rows),
        "reserved_guard_count": sum(int(row["reserved"]) for row in rows),
        "reserved_enabled_branch": any(
            bool(row["reserved"] and row["branch"] == "true" and not row["terminating"])
            for row in rows
        ),
        "rejecting_guard_on_path": any(
            bool(row["terminating"] and row["branch"] == "true") for row in rows
        ),
        "continuation_after_rejecting_guard": any(
            bool(row["terminating"] and row["branch"] == "false") for row in rows
        ),
        "false_branch_write": any(bool(row["branch"] == "false") for row in rows),
    }


def _unit_key(base: Mapping[str, Any], extra: Mapping[str, Any]) -> Tuple[Any, ...]:
    """Compact structural identity used only for uniqueness measurement."""

    guard_branches = tuple(
        (str(row["branch"]), bool(row["terminating"]), bool(row["reserved"]))
        for row in extra.get("guards", ())
    )
    return (
        tuple(base.get("descriptor", ())[2:3]),
        str(extra.get("write_shape", "")),
        bool(extra.get("rhs_call")),
        bool(extra.get("resolved_effectful_call")),
        bool(extra.get("recursive_call")),
        guard_branches,
        bool(extra.get("after_loop")),
        bool(extra.get("terminal_write")),
        bool(base.get("native_parameter_flow")),
        min(int(base.get("native_dfg_source_count", 0) or 0), 8),
    )


def causal_unit_score(base: Mapping[str, Any], unit: Mapping[str, Any]) -> float:
    """A fixed, label-free ordering score for causal write units."""

    score = 0.0
    score += float(base.get("source_semantic_score", 0.0) or 0.0)
    score += 1.00 * float(bool(unit.get("write_node")))
    score += 1.25 * float(bool(unit.get("resolved_effectful_call")))
    score += 1.50 * float(bool(unit.get("recursive_call")))
    score += 1.00 * float(bool(unit.get("after_loop")))
    score += 0.50 * float(bool(unit.get("terminal_write")))
    score += 0.75 * float(bool(unit.get("false_branch_write")))
    score += 0.75 * float(bool(unit.get("reserved_enabled_branch")))
    score -= 0.80 * float(bool(unit.get("non_write_node")))
    score -= 0.35 * float(unit.get("guard_count", 0) or 0)
    score -= 0.50 * float(bool(base.get("aggregate_write")))
    score -= 0.35 * float(bool(base.get("constant_initializer_write")))
    return round(float(score), 6)


def causal_unit_descriptor(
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
    source_file = _file_for_record(item, record, source_files)
    base: Dict[str, Any] = source_semantic_descriptor(
        item,
        int(index),
        source_files,
        static_owner=base_owner,
        static_effect_regions=static_effect_regions,
        static_adjacency=static_adjacency,
    )
    base["source_semantic_score"] = float(source_semantic_score(base))
    if source_file is None:
        unit = {
            "write_shape": "missing",
            "write_node": False,
            "non_write_node": True,
            "rhs_call": False,
            "resolved_call_count": 0,
            "resolved_effective_call_count": 0,
            "resolved_effectful_call": False,
            "recursive_call": False,
            "after_loop": False,
            "terminal_write": False,
            "false_branch_write": False,
            "reserved_enabled_branch": False,
            "guard_count": 0,
            "guards": (),
            "unit_key": ("missing",),
        }
        unit["score"] = causal_unit_score(base, unit)
        return {**base, **unit}

    owner = _native_owner(item, record, source_file, base_owner)
    nodes = _nodes_at_record(item, record, source_file, owner)
    graph = source_file.graph
    node = nodes[0] if nodes else None
    calls = tuple(
        sorted(
            {
                str(call)
                for node_value in nodes
                for call in tuple(getattr(node_value, "calls", ()) or ())
                if str(call)
            }
        )
    )
    resolved = _resolve_calls(graph, str(owner.scope if owner is not None else ""), calls)
    resolved_effectful = tuple(
        target
        for target in resolved
        if any(
            _dynamic_write_node(body_node)
            for body_node in _function_body(graph, str(getattr(target, "scope_qualname", "")))
        )
    )
    owner_scope = str(owner.scope if owner is not None else "")
    owner_parts = set(owner_scope.split("."))
    recursive = any(str(call).rsplit(".", 1)[-1] in owner_parts for call in calls)
    predecessor_nodes = tuple(
        getattr(graph, "nodes", {}).get(int(previous))
        for node_value in nodes
        for previous in tuple(getattr(node_value, "cfg_prev", ()) or ())
        if int(previous) in getattr(graph, "nodes", {})
    )
    guards = _control_facts(graph, nodes)
    write_node = bool(any(getattr(value, "node_type", None) in _WRITE_NODES for value in nodes))
    non_write_node = bool(nodes and not write_node)
    after_loop = bool(any(getattr(value, "node_type", None) == NodeType.LOOP_STMT for value in predecessor_nodes))
    terminal_write = bool(write_node and nodes and all(not tuple(getattr(value, "cfg_next", ()) or ()) for value in nodes))
    write_shape = (
        "dynamic_write"
        if bool(base.get("dynamic_write")) and write_node
        else "dynamic_guard"
        if bool(base.get("dynamic_write")) and non_write_node
        else "other"
    )
    unit: Dict[str, Any] = {
        "native_primary_node_id": int(getattr(node, "node_id", -1)) if node is not None else -1,
        "native_primary_node_type": str(getattr(node, "node_type", "")) if node is not None else "",
        "native_owner_scope": owner_scope,
        "scope_depth": _scope_depth(owner_scope),
        "write_shape": write_shape,
        "write_node": write_node,
        "non_write_node": non_write_node,
        "rhs_call": bool(calls),
        "resolved_call_count": len(resolved),
        "resolved_effective_call_count": len(resolved_effectful),
        "resolved_effectful_call": bool(resolved_effectful),
        "recursive_call": bool(recursive),
        "after_loop": after_loop,
        "terminal_write": terminal_write,
        "false_branch_write": bool(guards.get("false_branch_write")),
        "reserved_enabled_branch": bool(guards.get("reserved_enabled_branch")),
        "guard_count": int(guards.get("guard_count", 0)),
        "terminating_guard_count": int(guards.get("terminating_guard_count", 0)),
        "dominance_verified": bool(guards.get("dominance_verified", False)),
        "reserved_guard_count": int(guards.get("reserved_guard_count", 0)),
        "rejecting_guard_on_path": bool(guards.get("rejecting_guard_on_path")),
        "continuation_after_rejecting_guard": bool(guards.get("continuation_after_rejecting_guard")),
        "guards": tuple(guards.get("guards", ())),
        "predecessor_node_types": tuple(str(getattr(value, "node_type", "")) for value in predecessor_nodes),
        "callback_target_count": sum(
            len(tuple(getattr(value, "call_edge_targets", ()) or ())) for value in nodes
        ),
    }
    unit["unit_key"] = _unit_key(base, unit)
    unit["score"] = causal_unit_score(base, unit)
    return {**base, **unit}


def project_causal_units(item: Any) -> Dict[str, Any]:
    """Build all candidate descriptors from one bounded full-source snapshot."""

    source_files = build_full_source_projection(item)
    records = _records(item)
    static_graph = getattr(getattr(item, "base", None), "static_graph", None)
    owners = {index: _static_owner(item, record) for index, record in enumerate(records)}
    effect_regions = _static_effect_regions(item)
    adjacency = _static_edges(static_graph)
    descriptors = {
        int(index): causal_unit_descriptor(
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
    unit_counts = Counter(repr(value.get("unit_key")) for value in descriptors.values())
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
        "unit_count": len(unit_counts),
        "candidate_count": len(descriptors),
        "unit_collision_count": sum(1 for count in unit_counts.values() if count > 1),
    }


__all__ = [
    "causal_unit_descriptor",
    "causal_unit_score",
    "project_causal_units",
]
