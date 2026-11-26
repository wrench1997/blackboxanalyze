"""Label-free dataflow-to-side-effect features for JS localization.

PG-446 establishes that the observed application call reaches the candidate
function, but path membership alone does not distinguish a causal mutation
from a reachable helper.  This module projects the next semantic relation:
whether a dynamic key/value reaches an effect-shaped statement and whether a
call result is consumed by that write.

The projector is deliberately source/CPG only.  It does not read an expected
line, a fixed guard, a package advisory, a runtime answer, or a vulnerability
label.  Labels are used only by an external evaluator when measuring the
feature's identifiability.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from app.cpg_engine.ast_dataflow import NodeType
from app.observed_call_path import ObservedCallPath, build_observed_call_path


EFFECT_PROVENANCE_FEATURE_NAMES: Tuple[str, ...] = (
    "effect_candidate",
    "dynamic_key_effect",
    "dynamic_value_flow",
    "rhs_call_effect",
    "rhs_call_on_observed_path",
    "resolved_call_result",
    "dfg_key_source",
    "dfg_value_source",
    "effect_node",
    "guard_controls_effect",
    "unguarded_effect",
    "observed_effect_path",
    "nonconstant_effect",
    "call_to_effectful_callee",
    "call_to_observed_effectful_callee",
    "callee_effect_proximity",
)
EFFECT_PROVENANCE_FEATURE_DIM = len(EFFECT_PROVENANCE_FEATURE_NAMES)

_LHS_RE = re.compile(
    r"(?:^|=\s*)([A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*)"
    r"\s*\[\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\]"
)
_CALL_RE = re.compile(
    r"(?<![A-Za-z0-9_$.])([A-Za-z_$][A-Za-z0-9_$]*)\s*\("
)
_RHS_CALL_RE = re.compile(
    r"=\s*(?:[A-Za-z_$][A-Za-z0-9_$]*\s*\.\s*)*"
    r"[A-Za-z_$][A-Za-z0-9_$]*\s*\("
)
_KEY_WORDS = ("key", "prop", "property", "name", "field", "root", "path", "chain")
_VALUE_WORDS = ("value", "val", "leaf", "newvalue", "data", "input")
_EFFECT_NODE_TYPES = frozenset({
    NodeType.ASSIGNMENT,
    NodeType.STATE_MUTATION,
    NodeType.SINK_OPERATION,
    NodeType.CALL_EXPR,
})


def _records(item: Any) -> Tuple[Any, ...]:
    return tuple(getattr(getattr(item, "base", None), "records", ()) or ())


def _graph(item: Any) -> Any:
    return getattr(getattr(item, "base", None), "base", None).graph


def _static_graph(item: Any) -> Any:
    return getattr(getattr(item, "base", None), "static_graph", None)


def _node_by_line(item: Any) -> Dict[Tuple[str, int], Tuple[Any, ...]]:
    graph = _graph(item)
    result: Dict[Tuple[str, int], List[Any]] = defaultdict(list)
    for file_path, subgraph in getattr(graph, "file_subgraphs", {}).items():
        for node in subgraph.nodes.values():
            result[(str(file_path).replace("\\", "/"), int(node.line_num))].append(node)
    return {key: tuple(value) for key, value in result.items()}


def _line_parts(raw_code: str) -> Tuple[bool, str, str, Tuple[str, ...]]:
    line = str(raw_code or "").strip()
    match = _LHS_RE.search(line)
    direct_write = bool(match)
    receiver = str(match.group(1)) if match else ""
    key_name = str(match.group(2)).lower() if match else ""
    calls = tuple(sorted(set(match.group(1) for match in _CALL_RE.finditer(line))))
    return direct_write, receiver, key_name, calls


def _key_like(name: str, line: str) -> bool:
    lower = str(name or "").lower()
    text = str(line or "").lower()
    return bool(lower and (lower in {"k", "p"} or any(word in lower for word in _KEY_WORDS))) or bool(
        any(re.search(rf"\b{re.escape(word)}\b", text) for word in _KEY_WORDS)
    )


def _value_like(line: str) -> bool:
    text = str(line or "").lower()
    return bool(any(re.search(rf"\b{re.escape(word)}\b", text) for word in _VALUE_WORDS))


def _unit_node_id(item: Any, record: Any) -> Optional[int]:
    graph = _static_graph(item)
    if graph is None:
        return None
    value = getattr(graph, "unit_node_ids", {}).get(str(getattr(record, "file_path", "")))
    return int(value) if value is not None else None


def _actual_line(item: Any, record: Any) -> int:
    """Map a model record back to its source span without using labels."""

    for unit in _units(item):
        if str(getattr(unit, "model_path", "")) == str(getattr(record, "file_path", "")):
            return int(getattr(unit, "start_line", 1)) + int(
                getattr(record, "line_num", 1)
            ) - 1
    return int(getattr(record, "line_num", 1))


def _units(item: Any) -> Tuple[Any, ...]:
    return tuple(getattr(getattr(item, "base", None), "units", ()) or ())


def _static_nodes_containing_line(item: Any, record: Any) -> Tuple[Any, ...]:
    """Return lexical static function nodes containing one source record."""

    graph = _static_graph(item)
    if graph is None:
        return ()
    unit = next(
        (
            value
            for value in _units(item)
            if str(getattr(value, "model_path", ""))
            == str(getattr(record, "file_path", ""))
        ),
        None,
    )
    if unit is None:
        return ()
    source_path = str(getattr(unit, "actual_source_path", "")).replace("\\", "/").casefold()
    actual_line = _actual_line(item, record)
    return tuple(
        node
        for node in tuple(getattr(graph, "nodes", ()) or ())
        if str(getattr(node, "source_path", "")).replace("\\", "/").casefold()
        == source_path
        and int(getattr(node, "start_line", 0)) <= actual_line
        <= int(getattr(node, "end_line", -1))
    )


def _record_effect_map(item: Any) -> Dict[Tuple[str, int], bool]:
    """Index source-backed dynamic writes for callee-span inspection."""

    result: Dict[Tuple[str, int], bool] = {}
    for record in _records(item):
        source = ""
        for unit in _units(item):
            if str(getattr(unit, "model_path", "")) == str(getattr(record, "file_path", "")):
                source = str(getattr(unit, "actual_source_path", "")).replace("\\", "/").casefold()
                break
        if not source:
            continue
        result[(source, _actual_line(item, record))] = bool(
            getattr(record, "property_write_candidate", False)
            and getattr(record, "dynamic_key_like", False)
        )
    return result


def _callee_effect_relation(
    item: Any,
    record: Any,
    calls: Sequence[str],
    path: ObservedCallPath,
    *,
    effect_map: Optional[Mapping[Tuple[str, int], bool]] = None,
) -> Tuple[bool, bool, float]:
    """Project caller->callee->write relations from the static graph.

    A call line is effectful only when a resolved direct callee's source span
    contains a dynamic-key write record.  The relation is intentionally
    conservative: unresolved dispatch, function-name guesses, and evaluator
    annotations do not create a positive fact.
    """

    graph = _static_graph(item)
    if graph is None or not calls:
        return False, False, 0.0
    nodes = tuple(getattr(graph, "nodes", ()) or ())
    node_by_id = {
        int(getattr(node, "node_id", -1)): node
        for node in nodes
        if int(getattr(node, "node_id", -1)) >= 0
    }
    call_names = {str(name).split(".")[-1] for name in calls}
    active_effect_map = effect_map if effect_map is not None else _record_effect_map(item)
    path_ids = set(path.observed_path_node_ids)
    containing = _static_nodes_containing_line(item, record)
    matched: List[Tuple[Any, Any, bool]] = []
    for caller in containing:
        for target_id in tuple(getattr(caller, "direct_callees", ()) or ()):
            callee = node_by_id.get(int(target_id))
            if callee is None or str(getattr(callee, "name", "")) not in call_names:
                continue
            source = str(getattr(callee, "source_path", "")).replace("\\", "/").casefold()
            effectful = any(
                active_effect_map.get((source, line), False)
                for line in range(
                    int(getattr(callee, "start_line", 0)),
                    int(getattr(callee, "end_line", -1)) + 1,
                )
            )
            if effectful:
                matched.append(
                    (
                        caller,
                        callee,
                        int(caller.node_id) in path_ids and int(target_id) in path_ids,
                    )
                )
    if not matched:
        return False, False, 0.0
    observed = any(on_path for _caller, _callee, on_path in matched)
    proximity = max(
        max(
            1.0 / (1.0 + float(path.path_hops.get(int(getattr(caller, "node_id", -1)), 99))),
            1.0 / (1.0 + float(path.path_hops.get(int(getattr(callee, "node_id", -1)), 99))),
        )
        for caller, callee, on_path in matched
        if on_path
    ) if observed else 0.0
    return True, observed, min(float(proximity), 1.0)


def _resolved_call_on_path(
    item: Any,
    record: Any,
    calls: Sequence[str],
    path: ObservedCallPath,
) -> bool:
    graph = _static_graph(item)
    if graph is None:
        return False
    node_id = _unit_node_id(item, record)
    if node_id is None or not 0 <= node_id < len(graph.nodes):
        return False
    node = graph.nodes[node_id]
    call_names = {str(name).split(".")[-1] for name in calls}
    return bool(
        call_names
        and any(
            str(getattr(graph.nodes[target], "name", "")) in call_names
            and int(target) in set(path.observed_path_node_ids)
            for target in getattr(node, "direct_callees", ())
            if 0 <= int(target) < len(graph.nodes)
        )
    )


def _dfg_sources_have_kind(nodes: Sequence[Any], *, kind: str) -> bool:
    for node in nodes:
        if not getattr(node, "dfg_sources", ()):
            continue
        # The direct source list is enough for this bounded projector.  The
        # graph builder already records the transitive assignments in the
        # record's uses, while refusing to invent unresolved edges.
        if kind == "key" and any(
            any(word in str(use).lower() for word in _KEY_WORDS)
            for use in getattr(node, "var_uses", ())
        ):
            return True
        if kind == "value" and any(
            any(word in str(use).lower() for word in _VALUE_WORDS)
            for use in getattr(node, "var_uses", ())
        ):
            return True
    return False


def build_effect_provenance_features(
    item: Any,
    *,
    path: Optional[ObservedCallPath] = None,
) -> Tensor:
    """Return bounded ``(record_count, EFFECT_PROVENANCE_FEATURE_DIM)`` facts."""

    records = _records(item)
    if not records:
        raise ValueError("effect provenance requires source records")
    active_path = path or build_observed_call_path(item)
    nodes_by_line = _node_by_line(item)
    graph = _static_graph(item)
    path_ids = set(active_path.observed_path_node_ids)
    effect_map = _record_effect_map(item)
    rows: List[List[float]] = []
    for index, record in enumerate(records):
        line = str(getattr(record, "raw_code", "") or "").strip()
        direct_write, receiver, key_name, calls = _line_parts(line)
        nodes = nodes_by_line.get(
            (str(getattr(record, "file_path", "")).replace("\\", "/"), int(getattr(record, "line_num", 0))),
            (),
        )
        node_ids = {int(getattr(node, "node_id", -1)) for node in nodes}
        effect_node = bool(any(getattr(node, "node_type", None) in _EFFECT_NODE_TYPES for node in nodes))
        key_effect = bool(
            getattr(record, "property_write_candidate", False)
            and getattr(record, "dynamic_key_like", False)
            and direct_write
        )
        rhs_call = bool(direct_write and _RHS_CALL_RE.search(line))
        resolved_call = bool(rhs_call and _resolved_call_on_path(item, record, calls, active_path))
        callee_effectful, callee_observed, callee_proximity = _callee_effect_relation(
            item, record, calls, active_path, effect_map=effect_map
        )
        dfg_key = bool(key_effect and _dfg_sources_have_kind(nodes, kind="key"))
        dfg_value = bool(getattr(record, "value_passthrough_write", False) and _dfg_sources_have_kind(nodes, kind="value"))
        observed_effect_path = bool(key_effect and node_ids & path_ids)
        guard_controls = bool(
            any(getattr(node, "control_dependencies", ()) for node in nodes)
            or getattr(record, "guard_dominates_effect", False)
        )
        unguarded = bool(key_effect and not getattr(record, "guard_before_line", False) and not getattr(record, "safe_define_property", False) and not getattr(record, "null_prototype_boundary", False))
        rows.append([
            float(bool(getattr(record, "property_write_candidate", False))),
            float(key_effect),
            float(bool(_value_like(line) and getattr(record, "dynamic_key_like", False))),
            float(rhs_call),
            float(bool(resolved_call)),
            float(bool(rhs_call and getattr(record, "dynamic_key_like", False))),
            float(dfg_key),
            float(dfg_value),
            float(effect_node),
            float(guard_controls),
            float(unguarded),
            float(observed_effect_path),
            float(bool(rhs_call and not getattr(record, "aggregate_write", False) and not getattr(record, "constant_initializer_write", False))),
            float(callee_effectful),
            float(callee_observed),
            float(callee_proximity),
        ])
    result = torch.tensor(rows, dtype=torch.float32)
    if result.shape != (len(records), EFFECT_PROVENANCE_FEATURE_DIM):
        raise RuntimeError("effect provenance feature shape contract failed")
    if not bool(torch.isfinite(result).all()) or float(result.min()) < 0.0 or float(result.max()) > 1.0:
        raise RuntimeError("effect provenance features must be finite and bounded")
    return result


def append_effect_provenance_features(item: Any, features: Tensor) -> Tensor:
    """Append the bounded effect block to an existing line-aligned tensor."""

    if features.ndim != 2 or int(features.shape[0]) != len(_records(item)):
        raise ValueError("effect provenance rows do not match source records")
    suffix = build_effect_provenance_features(item).to(device=features.device)
    return torch.cat([features.float(), suffix], dim=1)


__all__ = [
    "EFFECT_PROVENANCE_FEATURE_DIM",
    "EFFECT_PROVENANCE_FEATURE_NAMES",
    "append_effect_provenance_features",
    "build_effect_provenance_features",
]
