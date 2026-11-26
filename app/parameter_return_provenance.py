"""Parser-backed parameter/return binding facts for PG-470.

PG-469 showed that a broad static call path is not enough to identify the
causal write.  This module narrows the relation to one source assignment:

    computed-write <- direct call -> unique same-file callee
                       -> parameters / returned value / computed writes

All values exposed to a model are bounded numeric facts.  Source paths,
function names, identifiers, labels, fixed-version markers, runtime answers,
and evaluator answers stay in evaluator-side descriptors only.  If the
parser cannot establish a relation uniquely, the relation is encoded as
unknown rather than guessed.  The module never executes source code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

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
    _source_roles,
    _static_owner,
    _text,
    _units,
)


BINDING_FEATURE_NAMES: Tuple[str, ...] = (
    "assignment_present",
    "computed_lhs",
    "dynamic_key_lhs",
    "direct_rhs_call",
    "callee_name_known",
    "callee_unique",
    "callee_ambiguous",
    "argument_count",
    "callee_parameter_count",
    "argument_arity_compatible",
    "arg0_position_bound",
    "arg1_position_bound",
    "arg2_position_bound",
    "callee_return_present",
    "callee_return_value_present",
    "callee_return_parameter_flow",
    "callee_computed_write_present",
    "callee_dynamic_write_present",
    "callee_returns_written_value",
    "call_result_consumed_by_computed_write",
    "call_result_consumed_by_dynamic_key",
    "callee_return_count",
    "callee_computed_write_count",
    "recursive_callee",
    "binding_complete",
    "binding_unknown",
    "write_terminal",
    "write_nested_scope",
    "write_state_mutation",
    "write_has_control_dependency",
    "write_receiver_parameter_flow",
    "write_key_parameter_flow",
    "write_value_parameter_flow",
    "write_scope_return_present",
)
BINDING_FEATURE_DIM = len(BINDING_FEATURE_NAMES)


_ASSIGNMENT_TYPES = frozenset({"assignment_expression", "augmented_assignment_expression", "variable_declarator"})
_FUNCTION_TYPES = frozenset({NodeType.FUNCTION_DEF})


def _assignment_parts(node: Any) -> Tuple[Any, Any]:
    kind = str(getattr(node, "type", ""))
    if kind in {"assignment_expression", "augmented_assignment_expression"}:
        return _field(node, "left"), _field(node, "right")
    if kind == "variable_declarator":
        return _field(node, "name"), _field(node, "value")
    return None, None


def _first_assignment(nodes: Sequence[Any]) -> Tuple[Any, Any, Any]:
    for node in nodes:
        ast_node = getattr(node, "ast_node", None)
        left, right = _assignment_parts(ast_node)
        if left is not None or right is not None:
            return node, left, right
    return None, None, None


def _first_direct_call(node: Any) -> Any:
    """Return a call only when the assignment RHS is a direct call.

    A nested call inside an object/conditional expression is not treated as a
    caller-to-result binding because doing so would overstate the proof.
    Parentheses are transparent; other wrappers remain unknown.
    """

    if node is None:
        return None
    if _is_call(node):
        return node
    if str(getattr(node, "type", "")) == "parenthesized_expression":
        children = _named(node)
        return _first_direct_call(children[0]) if len(children) == 1 else None
    return None


def _function_candidates(graph: Any, callee_leaf: str) -> Tuple[Any, ...]:
    return tuple(
        node
        for node in tuple(getattr(graph, "nodes", {}).values())
        if getattr(node, "node_type", None) in _FUNCTION_TYPES
        and str(getattr(node, "scope_qualname", "")).rsplit(".", 1)[-1] == str(callee_leaf)
    )


def _resolve_unique_callee(graph: Any, owner_scope: str, call_node: Any) -> Tuple[Optional[Any], bool, str]:
    """Resolve a same-file callee with lexical-scope preference.

    The returned boolean is ambiguity, and the string is the leaf name.  A
    function with the same leaf in two equally plausible scopes is unknown.
    """

    function_node = _field(call_node, "function")
    call_text = _text(str(getattr(graph, "raw_source_code", "")), function_node).strip()
    leaf = call_text.rsplit(".", 1)[-1] if call_text else ""
    if not leaf:
        return None, False, ""
    candidates = list(_function_candidates(graph, leaf))
    if not candidates:
        return None, False, leaf

    owner_parts = tuple(part for part in str(owner_scope).split(".") if part)
    prefixes = [".".join(owner_parts[:offset]) for offset in range(len(owner_parts), -1, -1)]
    for prefix in prefixes:
        expected = f"{prefix}.{leaf}" if prefix else leaf
        matches = [node for node in candidates if str(getattr(node, "scope_qualname", "")) == expected]
        if len(matches) == 1:
            return matches[0], False, leaf
        if len(matches) > 1:
            return None, True, leaf

    # A top-level function is a valid lexical fallback.  For non-top-level
    # duplicate definitions, refuse a guessed dispatch.
    top_level = [node for node in candidates if "." not in str(getattr(node, "scope_qualname", ""))]
    if len(top_level) == 1:
        return top_level[0], False, leaf
    return None, len(candidates) > 1, leaf


def _parameter_nodes(function_ast: Any) -> Tuple[Any, ...]:
    params = _field(function_ast, "parameters") or _field(function_ast, "parameter")
    return _named(params)


def _return_nodes(graph: Any, scope: str) -> Tuple[Any, ...]:
    return tuple(
        node
        for node in tuple(getattr(graph, "nodes", {}).values())
        if str(getattr(node, "scope_qualname", "")) == str(scope)
        and getattr(node, "node_type", None) == NodeType.RETURN_VAL
    )


def _write_nodes(graph: Any, scope: str) -> Tuple[Any, ...]:
    return tuple(
        node
        for node in tuple(getattr(graph, "nodes", {}).values())
        if str(getattr(node, "scope_qualname", "")) == str(scope)
        and getattr(node, "node_type", None) in {NodeType.ASSIGNMENT, NodeType.STATE_MUTATION}
    )


def _scope_subtree_nodes(graph: Any, scope: str) -> Tuple[Any, ...]:
    """Return a lexical function subtree, including parser-visible callbacks."""

    prefix = str(scope)
    return tuple(
        node
        for node in tuple(getattr(graph, "nodes", {}).values())
        if (
            str(getattr(node, "scope_qualname", "")) == prefix
            or str(getattr(node, "scope_qualname", "")).startswith(prefix + ".")
        )
    )


def _lhs_shape(left: Any, source: str) -> Tuple[bool, bool, Tuple[str, ...]]:
    kind = str(getattr(left, "type", ""))
    if kind != "subscript_expression":
        return False, False, ()
    receiver_node = _field(left, "argument") or _field(left, "object")
    key_node = _field(left, "index") or _field(left, "property")
    receiver_names = _identifiers(receiver_node, source)
    key_names = _identifiers(key_node, source)
    # String/numeric literal keys are not dynamic-key bindings.  Any named
    # expression is retained as a structural fact, not as text.
    return True, bool(key_names), receiver_names


def _return_value_ast(node: Any) -> Any:
    ast_node = getattr(node, "ast_node", None)
    children = _named(ast_node)
    return children[0] if children else None


def _callee_semantics(graph: Any, callee: Any, source: str) -> Dict[str, Any]:
    scope = str(getattr(callee, "scope_qualname", ""))
    function_ast = getattr(callee, "ast_node", None)
    parameters = _parameter_nodes(function_ast)
    parameter_names: Set[str] = set()
    for parameter in parameters:
        parameter_names.update(_identifiers(parameter, source))

    returns = _return_nodes(graph, scope)
    # A JavaScript closure can perform the actual write in a callback while
    # the enclosing function returns the object that callback mutates.  The
    # native adapter records those as child lexical scopes.  Include only
    # that callee's subtree; never merge sibling/top-level functions.
    writes = _scope_subtree_nodes(graph, scope)
    writes = tuple(
        node
        for node in writes
        if getattr(node, "node_type", None) in {NodeType.ASSIGNMENT, NodeType.STATE_MUTATION}
    )
    computed_writes: List[Tuple[Any, Any, Tuple[str, ...]]] = []
    for node in writes:
        left, _right = _assignment_parts(getattr(node, "ast_node", None))
        computed, dynamic, receiver_names = _lhs_shape(left, source)
        if computed:
            computed_writes.append((node, left, receiver_names))

    return_identifiers: Set[str] = set()
    return_value_present = False
    return_parameter_flow = False
    for node in returns:
        value = _return_value_ast(node)
        if value is None:
            continue
        return_value_present = True
        identifiers = set(_identifiers(value, source))
        return_identifiers.update(identifiers)
        return_parameter_flow = return_parameter_flow or bool(identifiers & parameter_names)

    # Follow parser-visible simple aliases in the callee subtree.  This is
    # needed for patterns such as ``recipient = result`` inside a callback
    # followed by ``return result``.  The alias relation is structural and
    # label-free; unresolved expressions simply do not add an edge.
    aliases: Dict[str, Set[str]] = {}
    for node in writes:
        left, right = _assignment_parts(getattr(node, "ast_node", None))
        if left is None or right is None or str(getattr(left, "type", "")) != "identifier":
            continue
        left_names = _identifiers(left, source)
        right_names = _identifiers(right, source)
        if len(left_names) == 1 and len(right_names) == 1:
            left_name = next(iter(left_names))
            right_name = next(iter(right_names))
            aliases.setdefault(left_name, set()).add(right_name)
            aliases.setdefault(right_name, set()).add(left_name)
    related = set(return_identifiers)
    queue = list(related)
    while queue:
        current = queue.pop()
        for neighbor in aliases.get(current, set()):
            if neighbor not in related:
                related.add(neighbor)
                queue.append(neighbor)
    returned_written_value = any(
        bool(related & set(receiver_names))
        for _node, _left, receiver_names in computed_writes
    )
    dynamic_write_count = 0
    for _node, left, _receiver_names in computed_writes:
        _computed, dynamic, _names = _lhs_shape(left, source)
        dynamic_write_count += int(dynamic)

    return {
        "parameter_count": len(parameters),
        "return_count": len(returns),
        "return_present": bool(returns),
        "return_value_present": return_value_present,
        "return_parameter_flow": return_parameter_flow,
        "computed_write_count": len(computed_writes),
        "dynamic_write_count": dynamic_write_count,
        "computed_write_present": bool(computed_writes),
        "dynamic_write_present": bool(dynamic_write_count),
        "returns_written_value": returned_written_value,
        "parameter_names": tuple(sorted(parameter_names)),
    }


def _descriptor(item: Any, index: int, source_files: Sequence[Any]) -> Dict[str, Any]:
    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    record = records[int(index)]
    values: Dict[str, Any] = {name: 0.0 for name in BINDING_FEATURE_NAMES}
    values.update(
        {
            "parameter_index_bindings": (),
            "callee_scope": "",
            "callee_node_id": -1,
            "source_path": "",
            "assignment_node_id": -1,
            "semantic_kind": "unknown",
            "native_scope": "",
            "actual_line": int(_actual_line(item, record)),
        }
    )
    source_file = _file_for_record(item, record, source_files)
    if source_file is None:
        values["binding_unknown"] = 1.0
        return values
    static_owner = _static_owner(item, record)
    native_owner = _native_owner(item, record, source_file, static_owner)
    nodes = _nodes_at_record(item, record, source_file, native_owner)
    if not nodes:
        values["binding_unknown"] = 1.0
        return values
    assignment_node, left, right = _first_assignment(nodes)
    if assignment_node is None or left is None or right is None:
        return values
    values["assignment_present"] = 1.0
    source = str(getattr(source_file.graph, "raw_source_code", ""))
    computed, dynamic, _key_names = _lhs_shape(left, source)
    values["computed_lhs"] = float(computed)
    values["dynamic_key_lhs"] = float(dynamic)
    call_node = _first_direct_call(right)
    values["direct_rhs_call"] = float(call_node is not None)
    values["assignment_node_id"] = int(getattr(assignment_node, "node_id", -1))
    values["source_path"] = str(getattr(source_file, "source_path", ""))
    values["native_scope"] = str(getattr(native_owner, "scope", ""))
    values["semantic_kind"] = "computed_call_result" if computed and call_node is not None else "assignment"
    values["call_result_consumed_by_computed_write"] = float(
        computed and str(getattr(right, "type", "")) == "call_expression"
    )
    values["call_result_consumed_by_dynamic_key"] = float(
        values["call_result_consumed_by_computed_write"] and dynamic
    )
    values["write_terminal"] = float(
        bool(nodes)
        and any(
            getattr(node, "node_type", None) in {NodeType.ASSIGNMENT, NodeType.STATE_MUTATION}
            and not tuple(getattr(node, "cfg_next", ()) or ())
            for node in nodes
        )
    )
    values["write_nested_scope"] = float("." in str(getattr(native_owner, "scope", "")))
    values["write_state_mutation"] = float(
        any(getattr(node, "node_type", None) == NodeType.STATE_MUTATION for node in nodes)
    )
    values["write_has_control_dependency"] = float(
        any(bool(getattr(node, "control_dependencies", ())) for node in nodes)
    )
    receiver_node = _field(left, "argument") or _field(left, "object")
    key_node = _field(left, "index") or _field(left, "property")
    value_names = _identifiers(right, source)
    role_flow = _source_roles(
        source_file.graph,
        nodes,
        {
            "receiver": _identifiers(receiver_node, source),
            "key": _identifiers(key_node, source),
            "value": value_names,
        },
    )
    for role in ("receiver", "key", "value"):
        values[f"write_{role}_parameter_flow"] = float(role_flow[role]["parameter"])
    values["write_scope_return_present"] = float(bool(_return_nodes(source_file.graph, str(getattr(native_owner, "scope", "")))))
    if call_node is None or native_owner is None:
        values["binding_unknown"] = float(computed and call_node is None)
        return values

    callee, ambiguous, leaf = _resolve_unique_callee(
        source_file.graph,
        str(getattr(native_owner, "scope", "")),
        call_node,
    )
    values["callee_name_known"] = float(bool(leaf))
    values["callee_ambiguous"] = float(ambiguous)
    values["callee_unique"] = float(callee is not None and not ambiguous)
    arguments = _field(call_node, "arguments")
    argument_nodes = _named(arguments)
    values["argument_count"] = min(1.0, len(argument_nodes) / 8.0)
    if callee is None:
        values["binding_unknown"] = 1.0
        return values

    semantics = _callee_semantics(source_file.graph, callee, source)
    values["callee_parameter_count"] = min(1.0, float(semantics["parameter_count"]) / 8.0)
    values["argument_arity_compatible"] = float(
        len(argument_nodes) <= int(semantics["parameter_count"])
        and int(semantics["parameter_count"]) > 0
    )
    parameter_bindings: List[int] = []
    for offset in range(3):
        bound = offset < len(argument_nodes) and offset < int(semantics["parameter_count"])
        values[f"arg{offset}_position_bound"] = float(bound)
        if bound:
            parameter_bindings.append(offset)
    values["parameter_index_bindings"] = tuple(parameter_bindings)
    values["callee_return_present"] = float(semantics["return_present"])
    values["callee_return_value_present"] = float(semantics["return_value_present"])
    values["callee_return_parameter_flow"] = float(semantics["return_parameter_flow"])
    values["callee_computed_write_present"] = float(semantics["computed_write_present"])
    values["callee_dynamic_write_present"] = float(semantics["dynamic_write_present"])
    values["callee_returns_written_value"] = float(semantics["returns_written_value"])
    values["callee_return_count"] = min(1.0, float(semantics["return_count"]) / 8.0)
    values["callee_computed_write_count"] = min(1.0, float(semantics["computed_write_count"]) / 8.0)
    owner_scope = str(getattr(native_owner, "scope", ""))
    owner_parts = set(part for part in owner_scope.split(".") if part)
    values["recursive_callee"] = float(str(getattr(callee, "scope_qualname", "")).split(".")[-1] in owner_parts)
    values["binding_complete"] = float(
        bool(
            values["direct_rhs_call"]
            and values["callee_unique"]
            and values["callee_return_present"]
            and values["callee_computed_write_present"]
        )
    )
    values["callee_scope"] = str(getattr(callee, "scope_qualname", ""))
    values["callee_node_id"] = int(getattr(callee, "node_id", -1))
    return values


def descriptor_to_tensor(descriptor: Mapping[str, Any]) -> List[float]:
    result: List[float] = []
    for name in BINDING_FEATURE_NAMES:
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


def binding_unit_descriptor(descriptor: Mapping[str, Any]) -> Tuple[Any, ...]:
    """Return a source identity descriptor for evaluator-side diagnostics."""

    return (
        str(descriptor.get("source_path", "")),
        int(descriptor.get("assignment_node_id", -1) or -1),
        str(descriptor.get("semantic_kind", "unknown")),
        int(descriptor.get("callee_node_id", -1) or -1),
        str(descriptor.get("callee_scope", "")),
    )


def project_parameter_return_provenance(item: Any) -> Dict[str, Any]:
    """Build one bounded binding block for every model record."""

    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    if not records:
        raise ValueError("parameter/return provenance requires source records")
    files = _cached_source_files(item)
    descriptors = {
        int(index): _descriptor(item, int(index), files)
        for index in range(len(records))
    }
    features = torch.tensor(
        [descriptor_to_tensor(descriptors[index]) for index in range(len(records))],
        dtype=torch.float32,
    )
    if features.shape != (len(records), BINDING_FEATURE_DIM):
        raise RuntimeError("PG-470 binding feature shape contract failed")
    if not bool(torch.isfinite(features).all()) or float(features.min()) < 0.0 or float(features.max()) > 1.0:
        raise RuntimeError("PG-470 binding features must be finite and bounded")
    return {
        "features": features,
        "descriptors": descriptors,
        "source_file_count": len(files),
        "binding_known_count": sum(int(float(row["callee_unique"]) > 0.5) for row in descriptors.values()),
        "binding_complete_count": sum(int(float(row["binding_complete"]) > 0.5) for row in descriptors.values()),
        "unknown_count": sum(int(float(row["binding_unknown"]) > 0.5) for row in descriptors.values()),
    }


__all__ = [
    "BINDING_FEATURE_DIM",
    "BINDING_FEATURE_NAMES",
    "binding_unit_descriptor",
    "descriptor_to_tensor",
    "project_parameter_return_provenance",
]
