"""Source-only semantic identity for computed writes.

PG-472 showed that a permutation-invariant candidate-set adapter does not
repair the cross-family miss.  The next bounded repair is to make the native
source facts explicit for one common, language-neutral relation:

    input/key/value flow -> computed write, optionally through a same-file
    call or recursive callee.

This module is evaluator-side representation code.  It never reads a root
label, fixed-version marker, advisory, runtime answer, package identity or
model output while constructing features.  Ambiguous calls and missing
parser facts remain unknown/zero.  The numeric block is safe to append to an
existing ranker, but this module does not make a security verdict.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor

from app.cpg_engine.ast_dataflow import NodeType
from app.interprocedural_provenance import (
    _actual_line,
    _cached_source_files,
    _field,
    _file_for_record,
    _identifiers,
    _is_call,
    _named,
    _native_owner,
    _nodes_at_record,
    _resolve_calls,
    _scope_depth,
    _static_owner_node,
    _static_owner,
    _text,
    _units,
)
from app.parameter_return_provenance import _assignment_parts


DIRECT_WRITE_FEATURE_NAMES: Tuple[str, ...] = (
    "source_file_available",
    "native_owner_available",
    "assignment_node",
    "computed_lhs",
    "dynamic_key_lhs",
    "key_identifier_present",
    "key_parameter_flow",
    "key_tainted_flow",
    "receiver_parameter_flow",
    "value_parameter_flow",
    "rhs_call",
    "call_resolved",
    "call_ambiguous",
    "call_effectful",
    "call_effectful_transitive",
    "call_statement_effect",
    "recursive_call",
    "callee_return_path",
    "guard_present",
    "guard_controls_key",
    "guard_dominates",
    "guard_terminates",
    "terminal_write",
    "loop_context",
    "owner_entry",
    "owner_boundary",
    "owner_effect_density",
    "relative_write_position",
    "write_is_leaf",
    "write_is_aggregate",
    "write_is_constant",
    "scope_depth",
    "span_length",
    "native_dfg_source_count",
    "key_flow_depth",
    "value_flow_depth",
)
DIRECT_WRITE_FEATURE_DIM = len(DIRECT_WRITE_FEATURE_NAMES)

_WRITE_NODES = frozenset({NodeType.ASSIGNMENT, NodeType.STATE_MUTATION})
_LITERAL_KEY_TYPES = frozenset(
    {
        "string",
        "number",
        "regex",
        "template_string",
        "true",
        "false",
        "null",
    }
)


def _contains_call(node: Any) -> bool:
    if node is None:
        return False
    stack = [node]
    while stack:
        current = stack.pop()
        if _is_call(current):
            return True
        stack.extend(reversed(_named(current)))
    return False


def _call_names(node: Any, source: str) -> Tuple[str, ...]:
    result: Set[str] = set()
    if node is None:
        return ()
    stack = [node]
    while stack:
        current = stack.pop()
        if _is_call(current):
            function = _field(current, "function")
            value = _text(source, function).strip()
            if value:
                result.add(value)
        stack.extend(reversed(_named(current)))
    return tuple(sorted(result))


def _subscript_parts(left: Any) -> Tuple[Any, Any]:
    if str(getattr(left, "type", "")) != "subscript_expression":
        return None, None
    return (
        _field(left, "argument") or _field(left, "object"),
        _field(left, "index") or _field(left, "property"),
    )


def _dynamic_key(left: Any) -> Tuple[bool, bool, Any, Any]:
    receiver, key = _subscript_parts(left)
    if receiver is None or key is None:
        return False, False, receiver, key
    key_type = str(getattr(key, "type", ""))
    has_expression = bool(
        key_type in {"identifier", "member_expression", "subscript_expression", "call_expression"}
        or _named(key)
        or _contains_call(key)
    )
    # A named expression is dynamic.  Literal bracket keys are structural
    # writes, but not computed input/key bindings.
    return True, bool(key_type not in _LITERAL_KEY_TYPES and has_expression), receiver, key


def _scope_nodes(graph: Any, scope: str, *, include_children: bool = True) -> Tuple[Any, ...]:
    prefix = str(scope)
    return tuple(
        node
        for node in tuple(getattr(graph, "nodes", {}).values())
        if str(getattr(node, "scope_qualname", "")) == prefix
        or (include_children and str(getattr(node, "scope_qualname", "")).startswith(prefix + "."))
    )


def _dynamic_write_nodes(graph: Any, scope: str) -> Tuple[Any, ...]:
    source = str(getattr(graph, "raw_source_code", ""))
    result: List[Any] = []
    for node in _scope_nodes(graph, scope):
        if getattr(node, "node_type", None) not in _WRITE_NODES:
            continue
        fact = getattr(node, "semantic_fact", {}) or {}
        if fact.get("kind") == "computed_write" and bool(fact.get("dynamic_key")):
            result.append(node)
            continue
        left, _right = _assignment_parts(getattr(node, "ast_node", None))
        _computed, dynamic, _receiver, _key = _dynamic_key(left)
        if dynamic:
            result.append(node)
    return tuple(result)


def _return_nodes(graph: Any, scope: str) -> Tuple[Any, ...]:
    return tuple(
        node
        for node in _scope_nodes(graph, scope)
        if getattr(node, "node_type", None) == NodeType.RETURN_VAL
    )


def _incoming_dfg(graph: Any) -> Dict[int, Tuple[Tuple[int, str], ...]]:
    result: Dict[int, List[Tuple[int, str]]] = {}
    for edge in tuple(getattr(graph, "edges", ()) or ()):
        if str(getattr(edge, "edge_type", "")) != "DFG":
            continue
        source = int(getattr(edge, "source_id", -1))
        target = int(getattr(edge, "target_id", -1))
        if source < 0 or target < 0:
            continue
        result.setdefault(target, []).append((source, str(getattr(edge, "variable", "") or "")))
    return {key: tuple(value) for key, value in result.items()}


def _role_flow(
    graph: Any,
    nodes: Sequence[Any],
    names: Sequence[str],
    *,
    limit: int = 48,
) -> Dict[str, Any]:
    """Follow a named role through native DFG edges without guessing."""

    wanted = {str(value) for value in names if str(value)}
    if not wanted:
        return {"parameter": False, "tainted": False, "depth": 0.0, "source_count": 0}
    by_id = {
        int(getattr(node, "node_id", -1)): node
        for node in tuple(getattr(graph, "nodes", {}).values())
        if int(getattr(node, "node_id", -1)) >= 0
    }
    incoming = _incoming_dfg(graph)
    queue: List[Tuple[int, int]] = []
    seen: Dict[int, int] = {}
    for node in nodes:
        for source_id, variable in incoming.get(int(getattr(node, "node_id", -1)), ()):
            if variable in wanted:
                queue.append((source_id, 1))
    while queue and len(seen) < limit:
        current, depth = queue.pop(0)
        if current not in by_id:
            continue
        prior = seen.get(current)
        if prior is not None and prior <= depth:
            continue
        seen[current] = depth
        for source_id, _variable in incoming.get(current, ()):
            queue.append((source_id, depth + 1))
    source_nodes = tuple(by_id[value] for value in seen if value in by_id)
    return {
        "parameter": any(getattr(node, "node_type", None) == NodeType.PARAMETER for node in source_nodes),
        "tainted": any(bool(getattr(node, "is_tainted", False)) for node in source_nodes),
        "depth": min(1.0, max(seen.values(), default=0) / 8.0),
        "source_count": len(source_nodes),
    }


def _call_effect(
    graph: Any,
    owner_scope: str,
    call_names: Sequence[str],
    *,
    depth: int = 0,
) -> Tuple[bool, bool, bool, bool, bool]:
    """Return direct/transitive effect, resolution, ambiguity and recursion."""

    if not call_names:
        return False, False, False, False, False
    resolved, ambiguous = _resolve_calls(graph, owner_scope, call_names)
    if not resolved:
        return False, False, False, bool(ambiguous), False
    direct = False
    transitive = False
    return_path = False
    recursive = False
    owner_leaf = str(owner_scope).rsplit(".", 1)[-1]
    for target in resolved:
        target_scope = str(getattr(target, "scope_qualname", ""))
        writes = _dynamic_write_nodes(graph, target_scope)
        if writes:
            direct = True
        if _return_nodes(graph, target_scope):
            return_path = True
        recursive = recursive or target_scope == owner_scope or target_scope.rsplit(".", 1)[-1] == owner_leaf
        # A small bounded closure captures helper -> helper -> write, but
        # unresolved/ambiguous dispatch remains unknown instead of positive.
        if writes:
            continue
        nested_names = tuple(
            call
            for node in _scope_nodes(graph, target_scope)
            for call in tuple(getattr(node, "calls", ()) or ())
            if str(call)
        )
        nested = nested_resolved = nested_ambiguous = False
        if nested_names and depth < 3:
            nested, _nested_transitive, nested_resolved, nested_ambiguous, _nested_recursive = _call_effect(
                graph,
                target_scope,
                nested_names,
                depth=depth + 1,
            )
        if nested and nested_resolved and not nested_ambiguous:
            transitive = True
        elif nested and not nested_ambiguous:
            transitive = True
    return direct, transitive, bool(resolved), bool(ambiguous), return_path or direct


def _guard_facts(graph: Any, nodes: Sequence[Any], key_names: Sequence[str]) -> Tuple[float, float, float, float, float]:
    guard_ids = {
        int(guard_id)
        for node in nodes
        for guard_id, _branch in tuple(getattr(node, "control_dependencies", ()) or ())
        if int(guard_id) >= 0
    }
    guards = [getattr(graph, "nodes", {}).get(value) for value in guard_ids]
    guards = [value for value in guards if value is not None]
    if not guards:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    wanted = {str(value) for value in key_names if str(value)}
    controls_key = False
    dominates = True
    terminates = False
    for guard in guards:
        uses = set(str(value) for value in tuple(getattr(guard, "var_uses", ()) or ()))
        condition = _field(getattr(guard, "ast_node", None), "condition")
        uses.update(_identifiers(condition, str(getattr(graph, "raw_source_code", ""))))
        controls_key = controls_key or bool(wanted.intersection(uses))
        terminates = terminates or bool((getattr(guard, "semantic_fact", {}) or {}).get("terminates"))
        dominates = dominates and all(
            bool(graph.dominates(int(getattr(guard, "node_id", -1)), int(getattr(node, "node_id", -1))))
            for node in nodes
        )
    return (
        min(1.0, len(guards) / 4.0),
        float(controls_key),
        float(dominates),
        float(any(bool((getattr(guard, "semantic_fact", {}) or {}).get("terminates")) for guard in guards)),
        float(terminates and controls_key),
    )


def _first_assignment(nodes: Sequence[Any]) -> Tuple[Any, Any, Any]:
    for node in nodes:
        left, right = _assignment_parts(getattr(node, "ast_node", None))
        if left is not None or right is not None:
            return node, left, right
    return None, None, None


def _span(node: Any) -> Tuple[int, int]:
    ast_node = getattr(node, "ast_node", None)
    return int(getattr(ast_node, "start_byte", -1)), int(getattr(ast_node, "end_byte", -1))


def _identity(source_file: Any, owner: Any, nodes: Sequence[Any], record: Any) -> str:
    starts = tuple(_span(node) for node in nodes)
    raw = "|".join(
        (
            str(getattr(source_file, "source_path", "")),
            str(getattr(owner, "scope", "") if owner is not None else ""),
            repr(starts),
        )
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _empty_descriptor(item: Any, record: Any) -> Dict[str, Any]:
    return {
        "source_file_available": False,
        "native_owner_available": False,
        "native_owner_ambiguous": False,
        "source_line": int(_actual_line(item, record)),
        "native_scope": "",
        "native_node_ids": (),
        "native_span_start": -1,
        "native_span_end": -1,
        "native_end_line": 0,
        "native_ast_type": "",
        "identity": "",
        **{name: 0.0 for name in DIRECT_WRITE_FEATURE_NAMES},
    }


def direct_write_descriptor(
    item: Any,
    index: int,
    source_files: Sequence[Any],
) -> Dict[str, Any]:
    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    record = records[int(index)]
    source_file = _file_for_record(item, record, source_files)
    if source_file is None:
        return _empty_descriptor(item, record)
    static_owner = _static_owner(item, record)
    owner = _native_owner(item, record, source_file, static_owner)
    if owner is None:
        result = _empty_descriptor(item, record)
        result["source_file_available"] = True
        result["native_owner_ambiguous"] = bool(
            sum(int(value.start_line <= _actual_line(item, record) <= value.end_line) for value in source_file.functions) > 1
        )
        return result
    nodes = _nodes_at_record(item, record, source_file, owner)
    graph = source_file.graph
    result = _empty_descriptor(item, record)
    result.update(
        {
            "source_file_available": True,
            "native_owner_available": True,
            "native_scope": str(owner.scope),
            "native_node_ids": tuple(int(getattr(node, "node_id", -1)) for node in nodes),
            "identity": _identity(source_file, owner, nodes, record),
            "scope_depth": float(_scope_depth(owner.scope)),
        }
    )
    if not nodes:
        return result

    node, left, right = _first_assignment(nodes)
    if node is not None:
        result.update(
            {
                "native_span_start": int(getattr(node, "start_byte", -1)),
                "native_span_end": int(getattr(node, "end_byte", -1)),
                "native_end_line": int(getattr(node, "end_line", 0)),
                "native_ast_type": str(getattr(node, "ast_type", "") or ""),
            }
        )
    source = str(getattr(graph, "raw_source_code", ""))
    computed, dynamic, receiver_node, key_node = _dynamic_key(left)
    key_names = _identifiers(key_node, source)
    receiver_names = _identifiers(receiver_node, source)
    value_names = _identifiers(right, source)
    key_flow = _role_flow(graph, nodes, key_names)
    receiver_flow = _role_flow(graph, nodes, receiver_names)
    value_flow = _role_flow(graph, nodes, value_names)
    call_names = tuple(
        sorted(
            set(
                str(call)
                for current in nodes
                for call in tuple(getattr(current, "calls", ()) or ())
                if str(call)
            ).union(_call_names(right, source))
        )
    )
    call_in_assignment = bool(_contains_call(right))
    call_in_statement = bool(
        any(
            _is_call(getattr(current, "ast_node", None))
            or int((getattr(current, "semantic_fact", {}) or {}).get("call_count", 0) or 0) > 0
            for current in nodes
        )
    )
    direct_effect, transitive_effect, resolved, ambiguous, return_path = _call_effect(
        graph,
        owner.scope,
        call_names,
    )
    native_targets = tuple(
        int(target_id)
        for current in nodes
        for target_id in tuple(getattr(current, "call_edge_targets", ()) or ())
        if int(target_id) in getattr(graph, "nodes", {})
    )
    native_target_nodes = tuple(
        graph.nodes[target_id] for target_id in dict.fromkeys(native_targets)
    )
    native_direct = any(
        bool(_dynamic_write_nodes(graph, str(getattr(target, "scope_qualname", ""))))
        for target in native_target_nodes
    )
    native_return = any(
        bool(getattr(target, "return_out_edges", ()))
        or bool(
            getattr(graph, "function_returns", {}).get(
                str(getattr(target, "scope_qualname", "")), ()
            )
        )
        for target in native_target_nodes
    )
    direct_effect = bool(direct_effect or native_direct)
    resolved = bool(resolved or native_targets)
    return_path = bool(return_path or native_return)
    guard_present, guard_controls_key, guard_dominates, _terminating_guard, guard_terminates = _guard_facts(
        graph,
        nodes,
        key_names,
    )
    owner_writes = _dynamic_write_nodes(graph, owner.scope)
    owner_effect_density = min(1.0, len(owner_writes) / 8.0)
    line = int(_actual_line(item, record))
    relative_position = min(
        1.0,
        max(0.0, (line - int(owner.start_line)) / max(1, int(owner.end_line) - int(owner.start_line))),
    )
    span_start, span_end = _span(node)
    span_length = min(1.0, max(0, span_end - span_start) / 512.0)
    terminal = bool(
        any(getattr(current, "node_type", None) in _WRITE_NODES for current in nodes)
        and all(not tuple(getattr(current, "cfg_next", ()) or ()) for current in nodes)
    )
    static_owner_node = _static_owner_node(item, record)
    result.update(
        {
            "assignment_node": float(node is not None and left is not None),
            "computed_lhs": float(computed),
            "dynamic_key_lhs": float(dynamic),
            "key_identifier_present": float(bool(key_names)),
            "key_parameter_flow": float(bool(key_flow["parameter"])),
            "key_tainted_flow": float(bool(key_flow["tainted"])),
            "receiver_parameter_flow": float(bool(receiver_flow["parameter"])),
            "value_parameter_flow": float(bool(value_flow["parameter"])),
            "rhs_call": float(call_in_assignment),
            "call_resolved": float(resolved),
            "call_ambiguous": float(ambiguous),
            "call_effectful": float(direct_effect),
            "call_effectful_transitive": float(transitive_effect),
            "call_statement_effect": float(call_in_statement and (direct_effect or transitive_effect)),
            "recursive_call": float(
                any(
                    str(call).rsplit(".", 1)[-1] == str(owner.scope).rsplit(".", 1)[-1]
                    for call in call_names
                )
            ),
            "callee_return_path": float(return_path),
            "guard_present": float(guard_present),
            "guard_controls_key": float(guard_controls_key),
            "guard_dominates": float(guard_dominates),
            "guard_terminates": float(guard_terminates),
            "terminal_write": float(terminal),
            "loop_context": float(bool(getattr(record, "loop_context", False))),
            "owner_entry": float(bool(getattr(static_owner_node, "entry", False))) if static_owner_node is not None else 0.0,
            "owner_boundary": float(bool(getattr(static_owner_node, "reaches_boundary", False))) if static_owner_node is not None else 0.0,
            "owner_effect_density": float(owner_effect_density),
            "relative_write_position": float(relative_position),
            "write_is_leaf": float(bool(getattr(record, "leaf_write_like", False))),
            "write_is_aggregate": float(bool(getattr(record, "aggregate_write", False))),
            "write_is_constant": float(bool(getattr(record, "constant_initializer_write", False))),
            "scope_depth": float(_scope_depth(owner.scope)),
            "span_length": float(span_length),
            "native_dfg_source_count": min(
                1.0,
                sum(len(tuple(getattr(current, "dfg_sources", ()) or ())) for current in nodes) / 16.0,
            ),
            "key_flow_depth": float(key_flow["depth"]),
            "value_flow_depth": float(value_flow["depth"]),
        }
    )
    return result


def descriptor_to_tensor(descriptor: Mapping[str, Any]) -> List[float]:
    result: List[float] = []
    for name in DIRECT_WRITE_FEATURE_NAMES:
        value = descriptor.get(name, 0.0)
        try:
            number = 1.0 if isinstance(value, bool) and value else float(value)
        except (TypeError, ValueError):
            number = 0.0
        if isinstance(value, bool):
            number = 1.0 if value else 0.0
        result.append(max(0.0, min(1.0, number)))
    return result


def project_direct_write_semantics(item: Any) -> Dict[str, Any]:
    """Project every row through one immutable native source snapshot."""

    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    if not records:
        raise ValueError("direct-write projection requires source records")
    files = _cached_source_files(item)
    descriptors = {
        int(index): direct_write_descriptor(item, int(index), files)
        for index in range(len(records))
    }
    features = torch.tensor(
        [descriptor_to_tensor(descriptors[index]) for index in range(len(records))],
        dtype=torch.float32,
    )
    if features.shape != (len(records), DIRECT_WRITE_FEATURE_DIM):
        raise RuntimeError("PG-473 direct-write feature shape contract failed")
    if not bool(torch.isfinite(features).all()) or float(features.min()) < 0.0 or float(features.max()) > 1.0:
        raise RuntimeError("PG-473 direct-write features must be finite and bounded")
    return {
        "features": features,
        "descriptors": descriptors,
        "source_files": tuple(
            {
                "source_path": value.source_path,
                "source_sha256": value.source_sha256,
                "node_count": len(getattr(value.graph, "nodes", {})),
                "function_count": len(value.functions),
                "diagnostic_count": len(tuple(getattr(value.graph, "diagnostics", ()) or ())),
            }
            for value in files
        ),
        "source_file_count": len(files),
        "source_node_count": sum(len(getattr(value.graph, "nodes", {})) for value in files),
        "unknown_owner_count": sum(int(not row.get("native_owner_available", False)) for row in descriptors.values()),
        "dynamic_write_count": sum(int(float(row.get("dynamic_key_lhs", 0.0)) > 0.5) for row in descriptors.values()),
    }


__all__ = [
    "DIRECT_WRITE_FEATURE_DIM",
    "DIRECT_WRITE_FEATURE_NAMES",
    "descriptor_to_tensor",
    "direct_write_descriptor",
    "project_direct_write_semantics",
]
