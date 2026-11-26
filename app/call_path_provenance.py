"""Source-only call-path identity block for PG-469.

PG-468 separated local receiver/key/value flow, but indirect helper calls in
large packages still shared nearly identical local descriptors.  This module
adds bounded static-package-graph path distances and per-argument flow facts.
It is representation-only; unresolved calls are encoded as unknown and no
fixed-version, root label, evaluator answer, target, response or payload is
consulted.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch
from torch import Tensor

from app.cpg_engine.ast_dataflow import NodeType
from app.interprocedural_provenance import (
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
    _source_roles,
    _static_call_targets,
    _static_owner,
    _static_owner_node,
    _text,
)


CALL_PATH_FEATURE_NAMES: Tuple[str, ...] = (
    "owner_entry_known",
    "owner_entry_distance",
    "owner_boundary_known",
    "owner_boundary_distance",
    "owner_entry_path_count",
    "target_entry_known",
    "target_entry_distance",
    "target_boundary_known",
    "target_boundary_distance",
    "target_entry_path_count",
    "target_reaches_boundary",
    "target_cross_file",
    "target_ambiguous",
    "argument_count",
    "arg0_identifier",
    "arg1_identifier",
    "arg2_identifier",
    "arg0_direct_parameter_flow",
    "arg1_direct_parameter_flow",
    "arg2_direct_parameter_flow",
    "arg0_flow_depth",
    "arg1_flow_depth",
    "arg2_flow_depth",
)
CALL_PATH_FEATURE_DIM = len(CALL_PATH_FEATURE_NAMES)


def _first_call(node: Any) -> Any:
    if node is None:
        return None
    if _is_call(node):
        return node
    for child in _named(node):
        found = _first_call(child)
        if found is not None:
            return found
    return None


def _norm_distance(value: Any) -> Tuple[float, float]:
    if value is None:
        return 0.0, 0.0
    try:
        return 1.0, min(1.0, max(0.0, float(value) / 8.0))
    except (TypeError, ValueError):
        return 0.0, 0.0


def _descriptor(item: Any, index: int, source_files: Sequence[Any]) -> Dict[str, Any]:
    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    record = records[int(index)]
    values: Dict[str, Any] = {name: 0.0 for name in CALL_PATH_FEATURE_NAMES}
    source_file = _file_for_record(item, record, source_files)
    if source_file is None:
        return values
    static_owner = _static_owner(item, record)
    native_owner = _native_owner(item, record, source_file, static_owner)
    nodes = _nodes_at_record(item, record, source_file, native_owner)
    if not nodes:
        return values
    owner_node = _static_owner_node(item, record)
    if owner_node is not None:
        owner_entry_known, owner_entry_distance = _norm_distance(getattr(owner_node, "entry_distance", None))
        owner_boundary_known, owner_boundary_distance = _norm_distance(getattr(owner_node, "boundary_distance", None))
        values.update(
            {
                "owner_entry_known": owner_entry_known,
                "owner_entry_distance": owner_entry_distance,
                "owner_boundary_known": owner_boundary_known,
                "owner_boundary_distance": owner_boundary_distance,
                "owner_entry_path_count": min(1.0, float(getattr(owner_node, "entry_path_count", 0) or 0) / 8.0),
            }
        )
    graph = source_file.graph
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
    call_node = next((_first_call(getattr(node, "ast_node", None)) for node in nodes if _first_call(getattr(node, "ast_node", None)) is not None), None)
    arguments = _field(call_node, "arguments") if call_node is not None else None
    argument_nodes = _named(arguments)
    values["argument_count"] = min(1.0, len(argument_nodes) / 8.0)
    arg_names = [
        _identifiers(argument_nodes[offset], str(getattr(graph, "raw_source_code", "")))
        if offset < len(argument_nodes)
        else ()
        for offset in range(3)
    ]
    for offset in range(3):
        values[f"arg{offset}_identifier"] = float(bool(arg_names[offset]))
    flows = _source_roles(
        graph,
        nodes,
        {f"arg{offset}": arg_names[offset] for offset in range(3)},
    )
    for offset in range(3):
        facts = flows[f"arg{offset}"]
        values[f"arg{offset}_direct_parameter_flow"] = float(
            bool(facts["parameter"] and float(facts["depth"]) <= 0.125)
        )
        values[f"arg{offset}_flow_depth"] = float(facts["depth"])
    resolved, ambiguous = _resolve_calls(
        graph,
        str(native_owner.scope if native_owner is not None else ""),
        calls,
    )
    static_targets, static_ambiguous = _static_call_targets(item, record, owner_node, calls)
    values["target_ambiguous"] = float(bool(ambiguous or static_ambiguous))
    for target in static_targets:
        target_entry_known, target_entry_distance = _norm_distance(getattr(target, "entry_distance", None))
        target_boundary_known, target_boundary_distance = _norm_distance(getattr(target, "boundary_distance", None))
        values["target_entry_known"] = max(values["target_entry_known"], target_entry_known)
        values["target_entry_distance"] = max(values["target_entry_distance"], target_entry_distance)
        values["target_boundary_known"] = max(values["target_boundary_known"], target_boundary_known)
        values["target_boundary_distance"] = max(values["target_boundary_distance"], target_boundary_distance)
        values["target_entry_path_count"] = max(
            values["target_entry_path_count"],
            min(1.0, float(getattr(target, "entry_path_count", 0) or 0) / 8.0),
        )
        values["target_reaches_boundary"] = max(
            values["target_reaches_boundary"],
            float(bool(getattr(target, "reaches_boundary", False))),
        )
        values["target_cross_file"] = max(
            values["target_cross_file"],
            float(
                str(getattr(target, "source_path", "")).replace("\\", "/").casefold()
                != str(getattr(owner_node, "source_path", "")).replace("\\", "/").casefold()
            ),
        )
    if not static_targets and resolved:
        values["target_ambiguous"] = max(values["target_ambiguous"], 1.0)
    return values


def descriptor_to_tensor(descriptor: Mapping[str, Any]) -> List[float]:
    result: List[float] = []
    for name in CALL_PATH_FEATURE_NAMES:
        try:
            value = float(descriptor.get(name, 0.0))
        except (TypeError, ValueError):
            value = 0.0
        result.append(max(0.0, min(1.0, value)))
    return result


def project_call_path_provenance(item: Any) -> Dict[str, Any]:
    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    if not records:
        raise ValueError("call-path provenance requires source records")
    files = _cached_source_files(item)
    descriptors = {
        int(index): _descriptor(item, int(index), files)
        for index in range(len(records))
    }
    features = torch.tensor(
        [descriptor_to_tensor(descriptors[index]) for index in range(len(records))],
        dtype=torch.float32,
    )
    if features.shape != (len(records), CALL_PATH_FEATURE_DIM):
        raise RuntimeError("PG-469 call-path feature shape contract failed")
    if not bool(torch.isfinite(features).all()) or float(features.min()) < 0.0 or float(features.max()) > 1.0:
        raise RuntimeError("PG-469 call-path features must be finite and bounded")
    return {
        "features": features,
        "descriptors": descriptors,
        "source_file_count": len(files),
        "source_node_count": sum(len(getattr(value.graph, "nodes", {})) for value in files),
        "unknown_count": sum(int(not any(float(value) > 0.0 for value in row)) for row in features.tolist()),
    }


__all__ = [
    "CALL_PATH_FEATURE_DIM",
    "CALL_PATH_FEATURE_NAMES",
    "descriptor_to_tensor",
    "project_call_path_provenance",
]
