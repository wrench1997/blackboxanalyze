"""Conservative source-only provenance features for PG-468.

The previous diagnostics could locate a broad causal region, but several
candidate writes shared the same region.  This module separates the three
parts of a computed write (receiver, key and value) and follows parser-backed
DFG edges into local parameters and same-file callees.  It is a numeric
representation adapter only: it does not read a fixed version, diff marker,
root annotation, evaluator answer, package identity, runtime response,
target, payload or model output.  Unresolved or ambiguous relations remain
zero/unknown rather than being guessed.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor

from app.cpg_engine.ast_dataflow import NodeType
from app.source_semantic_projection import (
    NativeSourceFile,
    _file_for_record,
    _native_owner,
    _nodes_at_record,
    _static_owner,
    _units,
    _source_paths,
    _actual_line,
    build_full_source_projection,
)


PROVENANCE_FEATURE_NAMES: Tuple[str, ...] = (
    "source_file_available",
    "native_owner_available",
    "native_owner_ambiguous",
    "computed_write",
    "dot_write",
    "receiver_identifier",
    "key_identifier",
    "value_identifier",
    "receiver_parameter_flow",
    "key_parameter_flow",
    "value_parameter_flow",
    "receiver_tainted_flow",
    "key_tainted_flow",
    "value_tainted_flow",
    "receiver_flow_depth",
    "key_flow_depth",
    "value_flow_depth",
    "rhs_call",
    "rhs_call_resolved",
    "rhs_call_ambiguous",
    "rhs_callee_dynamic_effect",
    "rhs_callee_return_path",
    "recursive_call",
    "unresolved_call",
    "write_is_leaf",
    "write_is_aggregate",
    "write_is_constant",
    "guard_count",
    "terminating_guard",
    "guard_dominates",
    "cfg_branch_shape",
    "after_loop",
    "terminal_write",
    "scope_depth",
    "same_scope_write_density",
    "static_owner_entry",
    "static_owner_reaches_boundary",
    "static_owner_entry_known",
    "static_owner_boundary_known",
    "static_owner_effective_callee",
    "static_owner_callee_count",
    "call_target_reaches_boundary",
    "call_target_cross_file",
    "call_target_ambiguous",
    "call_argument_count",
    "call_first_argument_parameter_flow",
    "call_second_argument_parameter_flow",
)
PROVENANCE_FEATURE_DIM = len(PROVENANCE_FEATURE_NAMES)

_WRITE_NODES = frozenset({NodeType.ASSIGNMENT, NodeType.STATE_MUTATION})
_FUNCTION_NODES = frozenset({NodeType.FUNCTION_DEF})
_RETURN_NODES = frozenset({NodeType.RETURN_VAL})
_SOURCE_CACHE: Dict[Tuple[Tuple[str, int, int], ...], Tuple[NativeSourceFile, ...]] = {}


def _text(source: str, node: Any) -> str:
    if node is None:
        return ""
    try:
        return source.encode("utf-8")[node.start_byte:node.end_byte].decode(
            "utf-8", errors="replace"
        )
    except Exception:
        return ""


def _field(node: Any, name: str) -> Any:
    if node is None:
        return None
    try:
        return node.child_by_field_name(name)
    except Exception:
        return None


def _named(node: Any) -> Tuple[Any, ...]:
    try:
        return tuple(node.named_children)
    except Exception:
        return ()


def _identifiers(node: Any, source: str) -> Tuple[str, ...]:
    result: Set[str] = set()
    if node is None:
        return ()
    stack = [node]
    while stack:
        current = stack.pop()
        kind = str(getattr(current, "type", ""))
        if kind in {
            "identifier",
            "property_identifier",
            "shorthand_property_identifier_pattern",
            "private_property_identifier",
        }:
            value = _text(source, current).strip()
            if value:
                result.add(value)
        stack.extend(reversed(_named(current)))
    return tuple(sorted(result))


def _assignment_parts(node: Any) -> Tuple[Any, Any]:
    kind = str(getattr(node, "type", ""))
    if kind in {"assignment_expression", "augmented_assignment_expression"}:
        return _field(node, "left"), _field(node, "right")
    if kind == "variable_declarator":
        return _field(node, "name"), _field(node, "value")
    return None, None


def _is_call(node: Any) -> bool:
    return str(getattr(node, "type", "")) == "call_expression"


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
            fn = _field(current, "function")
            value = _text(source, fn).strip()
            if value:
                result.add(value)
        stack.extend(reversed(_named(current)))
    return tuple(sorted(result))


def _scope_depth(scope: str) -> float:
    return min(1.0, len(tuple(part for part in str(scope).split(".") if part)) / 6.0)


def _cached_source_files(item: Any) -> Tuple[NativeSourceFile, ...]:
    """Reuse immutable parser snapshots across the four package variants."""

    key_rows: List[Tuple[str, int, int]] = []
    for path in _source_paths(item):
        try:
            stat = path.stat()
            key_rows.append((str(path).replace("\\", "/").casefold(), int(stat.st_size), int(stat.st_mtime_ns)))
        except OSError:
            key_rows.append((str(path).replace("\\", "/").casefold(), -1, -1))
    key = tuple(key_rows)
    cached = _SOURCE_CACHE.get(key)
    if cached is not None:
        return cached
    parsed = build_full_source_projection(item)
    _SOURCE_CACHE[key] = parsed
    # Keep this bounded in case a caller evaluates many independent packages.
    if len(_SOURCE_CACHE) > 64:
        _SOURCE_CACHE.pop(next(iter(_SOURCE_CACHE)))
    return parsed


def _node_by_id(graph: Any) -> Dict[int, Any]:
    return {
        int(getattr(node, "node_id", -1)): node
        for node in tuple(getattr(graph, "nodes", {}).values())
        if int(getattr(node, "node_id", -1)) >= 0
    }


def _incoming_dfg(graph: Any) -> Dict[int, Tuple[Tuple[int, str], ...]]:
    result: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    for edge in tuple(getattr(graph, "edges", ()) or ()):
        if str(getattr(edge, "edge_type", "")) != "DFG":
            continue
        source = int(getattr(edge, "source_id", -1))
        target = int(getattr(edge, "target_id", -1))
        if source < 0 or target < 0:
            continue
        result[target].append((source, str(getattr(edge, "variable", "") or "")))
    return {key: tuple(value) for key, value in result.items()}


def _source_roles(
    graph: Any,
    nodes: Sequence[Any],
    role_names: Mapping[str, Sequence[str]],
    *,
    limit: int = 48,
) -> Dict[str, Dict[str, Any]]:
    """Follow native DFG edges separately for receiver/key/value names."""

    by_id = _node_by_id(graph)
    incoming = _incoming_dfg(graph)
    output: Dict[str, Dict[str, Any]] = {}
    for role, names in role_names.items():
        wanted = {str(value) for value in names if str(value)}
        queue: deque[Tuple[int, int]] = deque()
        seen: Dict[int, int] = {}
        for node in nodes:
            nid = int(getattr(node, "node_id", -1))
            for source_id, variable in incoming.get(nid, ()):
                if not wanted or variable in wanted:
                    queue.append((source_id, 1))
        while queue and len(seen) < limit:
            current, depth = queue.popleft()
            if current not in by_id:
                continue
            prior = seen.get(current)
            if prior is not None and prior <= depth:
                continue
            seen[current] = depth
            for source_id, _variable in incoming.get(current, ()):
                queue.append((source_id, depth + 1))
        source_nodes = tuple(by_id[nid] for nid in seen if nid in by_id)
        output[role] = {
            "nodes": source_nodes,
            "parameter": any(
                getattr(node, "node_type", None) == NodeType.PARAMETER
                for node in source_nodes
            ),
            "tainted": any(bool(getattr(node, "is_tainted", False)) for node in source_nodes),
            "depth": min(1.0, max(seen.values(), default=0) / 8.0),
        }
    return output


def _resolve_calls(graph: Any, owner_scope: str, names: Sequence[str]) -> Tuple[Tuple[Any, ...], bool]:
    """Resolve only unique same-file function names."""

    functions = [
        node
        for node in tuple(getattr(graph, "nodes", {}).values())
        if getattr(node, "node_type", None) in _FUNCTION_NODES
    ]
    resolved: Dict[int, Any] = {}
    ambiguous = False
    owner_parts = tuple(str(owner_scope).split("."))
    for call in names:
        leaf = str(call).rsplit(".", 1)[-1]
        exact = [
            node
            for node in functions
            if str(getattr(node, "scope_qualname", "")) == str(call)
            or str(getattr(node, "scope_qualname", "")).rsplit(".", 1)[-1] == leaf
        ]
        # Prefer the nearest lexical function, but refuse ties.  A tie is an
        # unknown dispatch rather than a guessed callee.
        exact.sort(
            key=lambda node: (
                0 if str(getattr(node, "scope_qualname", "")).startswith(".".join(owner_parts)) else 1,
                len(str(getattr(node, "scope_qualname", "")).split(".")),
                int(getattr(node, "node_id", -1)),
            )
        )
        if not exact:
            continue
        best_rank = (
            0 if str(getattr(exact[0], "scope_qualname", "")).startswith(".".join(owner_parts)) else 1,
            len(str(getattr(exact[0], "scope_qualname", "")).split(".")),
        )
        best = [
            node
            for node in exact
            if (
                0 if str(getattr(node, "scope_qualname", "")).startswith(".".join(owner_parts)) else 1,
                len(str(getattr(node, "scope_qualname", "")).split(".")),
            )
            == best_rank
        ]
        if len(best) != 1:
            ambiguous = True
            continue
        target = best[0]
        resolved[int(getattr(target, "node_id", -1))] = target
    return tuple(resolved[key] for key in sorted(resolved)), bool(ambiguous)


def _function_body(graph: Any, scope: str) -> Tuple[Any, ...]:
    prefix = str(scope)
    return tuple(
        node
        for node in tuple(getattr(graph, "nodes", {}).values())
        if str(getattr(node, "scope_qualname", "")) == prefix
    )


def _static_owner_node(item: Any, record: Any) -> Any:
    static = getattr(getattr(item, "base", None), "static_graph", None)
    if static is None:
        return None
    model_path = str(getattr(record, "file_path", "")).replace("\\", "/").casefold()
    actual_line = int(_actual_line(item, record))
    actual_path = ""
    for unit in _units(item):
        if str(getattr(unit, "model_path", "")) == str(getattr(record, "file_path", "")):
            actual_path = str(getattr(unit, "actual_source_path", "")).replace("\\", "/").casefold()
            break
    candidates = [
        node
        for node in tuple(getattr(static, "nodes", ()) or ())
        if (
            str(getattr(node, "source_path", "")).replace("\\", "/").casefold()
            in {actual_path, model_path}
            and int(getattr(node, "start_line", 0)) <= actual_line <= int(getattr(node, "end_line", -1))
        )
    ]
    return min(
        candidates,
        key=lambda node: (
            int(getattr(node, "end_line", 0)) - int(getattr(node, "start_line", 0)),
            int(getattr(node, "node_id", -1)),
        ),
    ) if candidates else None


def _static_call_targets(item: Any, record: Any, owner_node: Any, calls: Sequence[str]) -> Tuple[Tuple[Any, ...], bool]:
    static = getattr(getattr(item, "base", None), "static_graph", None)
    if static is None or owner_node is None or not calls:
        return (), False
    wanted = {str(value).rsplit(".", 1)[-1] for value in calls if str(value)}
    targets = [
        node
        for target_id in tuple(getattr(owner_node, "direct_callees", ()) or ())
        for node in (getattr(static, "nodes", ())[int(target_id)] if 0 <= int(target_id) < len(getattr(static, "nodes", ())) else None,)
        if node is not None and str(getattr(node, "name", "")) in wanted
    ]
    unique: Dict[int, Any] = {int(getattr(node, "node_id", -1)): node for node in targets}
    return tuple(unique[key] for key in sorted(unique)), bool(len(unique) > 1)


def _has_dynamic_effect(nodes: Sequence[Any]) -> bool:
    for node in nodes:
        raw = str(getattr(node, "raw_code", ""))
        if getattr(node, "node_type", None) in _WRITE_NODES and "[" in raw and "]" in raw and "=" in raw:
            return True
    return False


def _has_return_path(nodes: Sequence[Any]) -> bool:
    return any(
        getattr(node, "node_type", None) in _RETURN_NODES
        and bool(getattr(node, "var_uses", ()) or getattr(node, "calls", ()))
        for node in nodes
    )


def _guard_shape(nodes: Sequence[Any], graph: Any) -> Tuple[float, float, float]:
    guard_ids = {
        int(guard_id)
        for node in nodes
        for guard_id, _branch in tuple(getattr(node, "control_dependencies", ()) or ())
    }
    guards = [getattr(graph, "nodes", {}).get(value) for value in guard_ids]
    guards = [value for value in guards if value is not None]
    terminating = float(any(bool((getattr(node, "semantic_fact", {}) or {}).get("terminates")) for node in guards))
    branches = float(min(1.0, len(guard_ids) / 4.0))
    dominates = float(
        bool(guards)
        and all(
            bool(graph.dominates(int(getattr(guard, "node_id", -1)), int(getattr(node, "node_id", -1))))
            for guard in guards
            for node in nodes
        )
    )
    return branches, terminating, dominates


def _descriptor_for_record(
    item: Any,
    index: int,
    source_files: Sequence[NativeSourceFile],
) -> Dict[str, Any]:
    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    record = records[int(index)]
    static_owner = _static_owner(item, record)
    source_file = _file_for_record(item, record, source_files)
    base: Dict[str, Any] = {
        "source_file_available": bool(source_file is not None),
        "native_owner_available": False,
        "native_owner_ambiguous": False,
        "computed_write": False,
        "dot_write": False,
        "receiver_identifier": False,
        "key_identifier": False,
        "value_identifier": False,
        "receiver_parameter_flow": False,
        "key_parameter_flow": False,
        "value_parameter_flow": False,
        "receiver_tainted_flow": False,
        "key_tainted_flow": False,
        "value_tainted_flow": False,
        "receiver_flow_depth": 0.0,
        "key_flow_depth": 0.0,
        "value_flow_depth": 0.0,
        "rhs_call": False,
        "rhs_call_resolved": False,
        "rhs_call_ambiguous": False,
        "rhs_callee_dynamic_effect": False,
        "rhs_callee_return_path": False,
        "recursive_call": False,
        "unresolved_call": False,
        "write_is_leaf": bool(getattr(record, "leaf_write_like", False)),
        "write_is_aggregate": bool(getattr(record, "aggregate_write", False)),
        "write_is_constant": bool(getattr(record, "constant_initializer_write", False)),
        "guard_count": 0.0,
        "terminating_guard": 0.0,
        "guard_dominates": 0.0,
        "cfg_branch_shape": 0.0,
        "after_loop": 0.0,
        "terminal_write": 0.0,
        "scope_depth": 0.0,
        "same_scope_write_density": 0.0,
        "static_owner_entry": 0.0,
        "static_owner_reaches_boundary": 0.0,
        "static_owner_entry_known": 0.0,
        "static_owner_boundary_known": 0.0,
        "static_owner_effective_callee": 0.0,
        "static_owner_callee_count": 0.0,
        "call_target_reaches_boundary": 0.0,
        "call_target_cross_file": 0.0,
        "call_target_ambiguous": 0.0,
        "call_argument_count": 0.0,
        "call_first_argument_parameter_flow": 0.0,
        "call_second_argument_parameter_flow": 0.0,
        "source_line": int(_actual_line(item, record)),
    }
    if source_file is None:
        return base
    owner = _native_owner(item, record, source_file, static_owner)
    line = int(_actual_line(item, record))
    containing = [
        value
        for value in source_file.functions
        if value.start_line <= line <= value.end_line
    ]
    base["native_owner_ambiguous"] = len(containing) > 1 and owner is None
    if owner is None:
        return base
    base["native_owner_available"] = True
    base["scope_depth"] = _scope_depth(owner.scope)
    nodes = _nodes_at_record(item, record, source_file, owner)
    graph = source_file.graph
    if not nodes:
        return base
    ast_node = next(
        (node.ast_node for node in nodes if _assignment_parts(getattr(node, "ast_node", None)) != (None, None)),
        None,
    )
    left, right = _assignment_parts(ast_node)
    source = str(getattr(graph, "raw_source_code", ""))
    receiver: Tuple[str, ...] = ()
    key: Tuple[str, ...] = ()
    value: Tuple[str, ...] = ()
    left_kind = str(getattr(left, "type", ""))
    if left_kind == "subscript_expression":
        base["computed_write"] = True
        receiver_node = _field(left, "argument") or _field(left, "object")
        key_node = _field(left, "index") or _field(left, "property")
        receiver = _identifiers(receiver_node, source)
        key = _identifiers(key_node, source)
    elif left_kind in {"member_expression", "optional_member_expression"}:
        base["dot_write"] = True
        receiver = _identifiers(_field(left, "object"), source)
    else:
        receiver = _identifiers(left, source)
    value = _identifiers(right, source)
    base["receiver_identifier"] = bool(receiver)
    base["key_identifier"] = bool(key)
    base["value_identifier"] = bool(value)
    role_flow = _source_roles(
        graph,
        nodes,
        {"receiver": receiver, "key": key, "value": value},
    )
    for role in ("receiver", "key", "value"):
        facts = role_flow[role]
        base[f"{role}_parameter_flow"] = bool(facts["parameter"])
        base[f"{role}_tainted_flow"] = bool(facts["tainted"])
        base[f"{role}_flow_depth"] = float(facts["depth"])
    calls = tuple(
        sorted(
            {
                str(call)
                for node in nodes
                for call in tuple(getattr(node, "calls", ()) or ())
                if str(call)
            }
        )
    )
    rhs_calls = _call_names(right, source)
    if rhs_calls:
        calls = tuple(sorted(set(calls).union(rhs_calls)))
    base["rhs_call"] = bool(_contains_call(right))
    resolved, ambiguous = _resolve_calls(graph, owner.scope, calls)
    base["rhs_call_ambiguous"] = bool(ambiguous)
    base["rhs_call_resolved"] = bool(base["rhs_call"] and resolved and not ambiguous)
    base["unresolved_call"] = bool(calls and not resolved)
    owner_parts = set(str(owner.scope).split("."))
    base["recursive_call"] = bool(
        any(str(call).rsplit(".", 1)[-1] in owner_parts for call in calls)
    )
    for target in resolved:
        body = _function_body(graph, str(getattr(target, "scope_qualname", "")))
        base["rhs_callee_dynamic_effect"] = bool(base["rhs_callee_dynamic_effect"] or _has_dynamic_effect(body))
        base["rhs_callee_return_path"] = bool(base["rhs_callee_return_path"] or _has_return_path(body))
    static_owner = _static_owner_node(item, record)
    if static_owner is not None:
        base["static_owner_entry"] = float(bool(getattr(static_owner, "entry", False)))
        base["static_owner_reaches_boundary"] = float(bool(getattr(static_owner, "reaches_boundary", False)))
        base["static_owner_entry_known"] = float(getattr(static_owner, "entry_distance", None) is not None)
        base["static_owner_boundary_known"] = float(getattr(static_owner, "boundary_distance", None) is not None)
        base["static_owner_callee_count"] = min(1.0, len(tuple(getattr(static_owner, "direct_callees", ()) or ())) / 8.0)
        static_targets, static_ambiguous = _static_call_targets(item, record, static_owner, calls)
        base["call_target_ambiguous"] = float(static_ambiguous)
        base["static_owner_effective_callee"] = float(
            any(bool(getattr(target, "reaches_boundary", False)) for target in static_targets)
        )
        base["call_target_reaches_boundary"] = float(
            any(bool(getattr(target, "reaches_boundary", False)) for target in static_targets)
        )
        owner_path = str(getattr(static_owner, "source_path", "")).replace("\\", "/").casefold()
        base["call_target_cross_file"] = float(
            any(str(getattr(target, "source_path", "")).replace("\\", "/").casefold() != owner_path for target in static_targets)
        )
        # Call arguments are structural only.  We retain whether the first
        # two actual arguments have a native DFG parameter source; no names or
        # argument text enter the feature block.
        first_call = next((value for value in _named(ast_node) if _is_call(value)), None)
        if first_call is None and _is_call(ast_node):
            first_call = ast_node
        arguments = _field(first_call, "arguments") if first_call is not None else None
        argument_nodes = _named(arguments)
        base["call_argument_count"] = min(1.0, len(argument_nodes) / 8.0)
        argument_flows = _source_roles(
            graph,
            nodes,
            {
                "arg0": _identifiers(argument_nodes[0], source) if len(argument_nodes) > 0 else (),
                "arg1": _identifiers(argument_nodes[1], source) if len(argument_nodes) > 1 else (),
            },
        )
        base["call_first_argument_parameter_flow"] = float(argument_flows["arg0"]["parameter"])
        base["call_second_argument_parameter_flow"] = float(argument_flows["arg1"]["parameter"])
    guard_shape = _guard_shape(nodes, graph)
    base["cfg_branch_shape"], base["terminating_guard"], base["guard_dominates"] = guard_shape
    base["guard_count"] = min(
        1.0,
        len({int(guard_id) for node in nodes for guard_id, _ in tuple(getattr(node, "control_dependencies", ()) or ())}) / 4.0,
    )
    predecessor_ids = {
        int(previous)
        for node in nodes
        for previous in tuple(getattr(node, "cfg_prev", ()) or ())
    }
    predecessors = [getattr(graph, "nodes", {}).get(value) for value in predecessor_ids]
    predecessors = [value for value in predecessors if value is not None]
    base["after_loop"] = float(any(getattr(value, "node_type", None) == NodeType.LOOP_STMT for value in predecessors))
    base["terminal_write"] = float(
        bool(any(getattr(value, "node_type", None) in _WRITE_NODES for value in nodes))
        and all(not tuple(getattr(value, "cfg_next", ()) or ()) for value in nodes)
    )
    scope_nodes = _function_body(graph, owner.scope)
    writes = [
        value
        for value in scope_nodes
        if getattr(value, "node_type", None) in _WRITE_NODES
        and "[" in str(getattr(value, "raw_code", ""))
        and "]" in str(getattr(value, "raw_code", ""))
    ]
    base["same_scope_write_density"] = min(1.0, len(writes) / 12.0)
    return base


def descriptor_to_tensor(descriptor: Mapping[str, Any]) -> List[float]:
    result: List[float] = []
    for name in PROVENANCE_FEATURE_NAMES:
        value = descriptor.get(name, 0.0)
        if isinstance(value, bool):
            number = 1.0 if value else 0.0
        else:
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = 0.0
        result.append(max(0.0, min(1.0, number)))
    return result


def project_interprocedural_provenance(item: Any) -> Dict[str, Any]:
    """Build a bounded numeric block for every line record."""

    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    if not records:
        raise ValueError("provenance projection requires source records")
    files = _cached_source_files(item)
    descriptors = {
        int(index): _descriptor_for_record(item, int(index), files)
        for index in range(len(records))
    }
    rows = [descriptor_to_tensor(descriptors[index]) for index in range(len(records))]
    features = torch.tensor(rows, dtype=torch.float32)
    if features.shape != (len(records), PROVENANCE_FEATURE_DIM):
        raise RuntimeError("PG-468 provenance feature shape contract failed")
    if not bool(torch.isfinite(features).all()) or float(features.min()) < 0.0 or float(features.max()) > 1.0:
        raise RuntimeError("PG-468 provenance features must be finite and bounded")
    return {
        "features": features,
        "descriptors": descriptors,
        "source_files": tuple(
            {
                "source_path": value.source_path,
                "source_sha256": value.source_sha256,
                "node_count": len(getattr(value.graph, "nodes", {})),
                "function_count": len(value.functions),
            }
            for value in files
        ),
        "source_file_count": len(files),
        "source_node_count": sum(len(getattr(value.graph, "nodes", {})) for value in files),
        "unknown_owner_count": sum(int(not row["native_owner_available"]) for row in descriptors.values()),
        "ambiguous_owner_count": sum(int(row["native_owner_ambiguous"]) for row in descriptors.values()),
        "candidate_count": sum(
            int(bool(getattr(record, "is_dependency", False)) and bool(getattr(record, "property_write_candidate", False)))
            for record in records
        ),
    }


def append_interprocedural_provenance(item: Any, features: Tensor, projection: Optional[Mapping[str, Any]] = None) -> Tensor:
    """Append the source-only block without changing row alignment."""

    if features.ndim != 2:
        raise ValueError("base features must be a matrix")
    active = projection or project_interprocedural_provenance(item)
    suffix = active["features"].to(device=features.device)
    if int(suffix.shape[0]) != int(features.shape[0]):
        raise ValueError("provenance rows do not match base features")
    return torch.cat([features.float(), suffix.float()], dim=1)


__all__ = [
    "PROVENANCE_FEATURE_DIM",
    "PROVENANCE_FEATURE_NAMES",
    "append_interprocedural_provenance",
    "descriptor_to_tensor",
    "project_interprocedural_provenance",
]
