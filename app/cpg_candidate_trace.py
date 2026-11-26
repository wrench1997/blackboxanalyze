"""Detailed, label-free AST/CFG/DFG traces for candidate regions.

The existing logic-region projection is intentionally compact: it exposes a
16-value count vector and a raw-source page view.  This module keeps the
underlying CPG facts in an ordered numeric event trace so a model can observe
node roles and graph relations without serializing source text, labels, CVE
names or evaluator answers.  The returned pointer digest is sidecar evidence
for human review; it is not passed to the model.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from typing import Any, Iterable

from app.cpg_engine.ast_dataflow import CPGNode, NodeType
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.logic_region_projection import project_regions_from_graph


NODE_TYPES = tuple(node_type.value for node_type in NodeType)
RELATION_TYPES = (
    "AST_PARENT",
    "CFG",
    "DFG",
    "CALL",
    "PARAM_IN",
    "RETURN",
    "DOM",
    "CONTROL_TRUE",
    "CONTROL_FALSE",
    "CONTROL_BODY",
    "CONTROL_TRY",
    "CONTROL_CATCH",
    "CONTROL_OTHER",
)
EVENT_DIM = 48
NODE_TYPE_OFFSET = 1
ROLE_OFFSET = NODE_TYPE_OFFSET + len(NODE_TYPES)
ROLE_NAMES = (
    "own",
    "effect",
    "guard",
    "return",
    "source",
    "sink",
    "state_mutation",
    "call",
    "loop",
    "raise",
    "parameter",
    "terminating",
)
SCALAR_OFFSET = ROLE_OFFSET + len(ROLE_NAMES)
SCALAR_COUNT = EVENT_DIM - SCALAR_OFFSET


def _clip(value: float, lower: float = -1.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, float(value)))


def _norm_count(value: int, scale: float = 8.0) -> float:
    return _clip(math.log1p(max(0, int(value))) / math.log1p(scale))


def _node_depth(node_id: int, nodes: dict[int, CPGNode]) -> int:
    depth = 0
    seen: set[int] = set()
    current = nodes.get(node_id)
    while current is not None and current.ast_parent_id is not None:
        parent_id = int(current.ast_parent_id)
        if parent_id in seen:
            break
        seen.add(parent_id)
        depth += 1
        current = nodes.get(parent_id)
    return depth


def _node_role_flags(node: CPGNode, own_ids: set[int], effect_ids: set[int]) -> list[float]:
    fact = node.semantic_fact or {}
    node_type = node.node_type
    return [
        float(node.node_id in own_ids),
        float(node.node_id in effect_ids),
        float(node_type == NodeType.GUARD_COND),
        float(node_type == NodeType.RETURN_VAL),
        float(node_type == NodeType.SOURCE_INPUT),
        float(node_type in {NodeType.SINK_OPERATION, NodeType.STATE_MUTATION}),
        float(node_type == NodeType.STATE_MUTATION),
        float(bool(node.calls) or bool(node.call_edge_targets)),
        float(node_type == NodeType.LOOP_STMT),
        float(node_type == NodeType.RAISE_STMT),
        float(node_type == NodeType.PARAMETER),
        float(bool(fact.get("terminates"))),
    ]


def _node_event(node: CPGNode, *, index: int, node_count: int, source_length: int,
                nodes: dict[int, CPGNode],
                own_ids: set[int], effect_ids: set[int],
                incoming: dict[int, list[Any]], outgoing: dict[int, list[Any]]) -> list[float]:
    value = [0.0] * EVENT_DIM
    value[0] = 1.0
    try:
        type_index = NODE_TYPES.index(node.node_type.value)
    except ValueError as exc:
        raise ValueError("unregistered CPG node type") from exc
    value[NODE_TYPE_OFFSET + type_index] = 1.0
    value[ROLE_OFFSET:ROLE_OFFSET + len(ROLE_NAMES)] = _node_role_flags(node, own_ids, effect_ids)
    fact = node.semantic_fact or {}
    scalar = [
        _clip(float(node.start_byte) / max(1, source_length), 0.0, 1.0),
        _clip(float(node.end_byte) / max(1, source_length), 0.0, 1.0),
        _clip(float(node.line_num) / max(1, node_count), 0.0, 1.0),
        _clip(float(node.end_line) / max(1, node_count), 0.0, 1.0),
        _norm_count(_node_depth(node.node_id, nodes)),
        _norm_count(len(str(node.scope_qualname).split(".")) if node.scope_qualname else 0),
        _norm_count(len(node.cfg_prev)),
        _norm_count(len(node.cfg_next)),
        _norm_count(len(node.dfg_sources)),
        _norm_count(len(node.call_edge_targets)),
        _norm_count(len(node.control_dependencies)),
        _norm_count(len(incoming.get(node.node_id, ())) + len(outgoing.get(node.node_id, ()))),
        _norm_count(len(node.var_defs) + len(node.var_uses)),
        _norm_count(len(fact.get("comparisons", ()))),
        _clip(float(index) / max(1, node_count - 1), 0.0, 1.0),
        float(bool(node.ast_parent_id)),
    ]
    if len(scalar) != SCALAR_COUNT:
        raise AssertionError("CPG node scalar contract drift")
    value[SCALAR_OFFSET:] = scalar
    return value


def _relation_event(relation: str, source: CPGNode, target: CPGNode, *, source_index: int,
                    target_index: int, node_count: int, source_length: int,
                    child_slot: int | None = None) -> list[float]:
    value = [0.0] * EVENT_DIM
    value[0] = 0.0
    try:
        relation_index = RELATION_TYPES.index(relation)
    except ValueError as exc:
        raise ValueError("unregistered CPG relation type") from exc
    relation_offset = 1
    value[relation_offset + relation_index] = 1.0
    scalar = [
        _clip(float(source_index) / max(1, node_count - 1), 0.0, 1.0),
        _clip(float(target_index) / max(1, node_count - 1), 0.0, 1.0),
        _clip(float(target_index - source_index) / max(1, node_count - 1)),
        _clip(float(target.start_byte - source.start_byte) / max(1, source_length)),
        float(bool(child_slot is not None)),
        _clip(float(child_slot or 0) / 16.0, 0.0, 1.0),
        _clip(float(NODE_TYPES.index(source.node_type.value)) / max(1, len(NODE_TYPES) - 1), 0.0, 1.0),
        _clip(float(NODE_TYPES.index(target.node_type.value)) / max(1, len(NODE_TYPES) - 1), 0.0, 1.0),
        float(source.scope_qualname == target.scope_qualname),
        float(source.node_id != target.node_id),
        float(source.node_id in target.call_edge_targets),
        float(target.node_id in source.call_edge_targets),
        float(bool(source.var_defs) or bool(source.var_uses)),
        float(bool(target.var_defs) or bool(target.var_uses)),
        0.0,
        0.0,
    ]
    if len(scalar) != SCALAR_COUNT:
        raise AssertionError("CPG relation scalar contract drift")
    value[SCALAR_OFFSET:] = scalar
    return value


def _child_slot(source: CPGNode, target: CPGNode) -> int | None:
    parent = getattr(target.ast_node, "parent", None)
    if parent is None:
        return None
    for index, child in enumerate(getattr(parent, "named_children", ())):
        if int(getattr(child, "start_byte", -1)) == int(getattr(source.ast_node, "start_byte", -2)):
            return index
        if int(getattr(child, "start_byte", -1)) == int(getattr(target.ast_node, "start_byte", -2)):
            return index
    return None


def _event_windows(events: list[list[float]], pointers: list[dict[str, Any]],
                   *, window_size: int, overlap: int) -> list[dict[str, Any]]:
    """Partition a complete event stream into overlapping, lossless windows."""

    if window_size <= 0 or overlap < 0 or overlap >= window_size:
        raise ValueError("invalid CPG trace window contract")
    if len(events) != len(pointers) or not events:
        raise ValueError("empty or mismatched CPG event stream")
    stride = window_size - overlap
    windows: list[dict[str, Any]] = []
    start = 0
    while start < len(events):
        end = min(len(events), start + window_size)
        window_events = events[start:end]
        window_pointers = pointers[start:end]
        windows.append({
            "start_event": int(start),
            "end_event": int(end),
            "event_count": len(window_events),
            "event_features": window_events,
            # Pointers are audit-side metadata.  Training adapters must read
            # only ``event_features`` and never receive source coordinates or
            # node identifiers.
            "pointers": window_pointers,
            "pointer_sha256": hashlib.sha256(
                json.dumps(window_pointers, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "event_sha256": hashlib.sha256(
                json.dumps(window_events, separators=(",", ":")).encode()
            ).hexdigest(),
        })
        if end >= len(events):
            break
        start += stride
    covered = set()
    for window in windows:
        covered.update(range(int(window["start_event"]), int(window["end_event"])))
    if covered != set(range(len(events))):
        raise AssertionError("CPG trace windows do not cover the complete stream")
    return windows


def _trace_for_region(graph: Any, region: Any, source_length: int, *, include_relations: bool,
                      max_events: int, window_overlap: int = 128,
                      include_full_events: bool = True) -> dict[str, Any]:
    evidence_ids = set(int(value) for value in region.evidence_node_ids)
    own_ids = set(int(value) for value in region.own_node_ids)
    effect_ids = set(int(value) for value in region.effect_node_ids)
    nodes = graph.nodes
    if not evidence_ids or any(node_id not in nodes for node_id in evidence_ids):
        raise ValueError("CPG region evidence node is missing")
    ordered = sorted((nodes[node_id] for node_id in evidence_ids),
                     key=lambda node: (int(node.start_byte), int(node.end_byte), int(node.node_id)))
    index = {node.node_id: position for position, node in enumerate(ordered)}
    incoming: dict[int, list[Any]] = defaultdict(list)
    outgoing: dict[int, list[Any]] = defaultdict(list)
    for edge in graph.edges:
        if int(edge.source_id) in evidence_ids and int(edge.target_id) in evidence_ids:
            incoming[int(edge.target_id)].append(edge)
            outgoing[int(edge.source_id)].append(edge)

    events: list[list[float]] = []
    pointers: list[dict[str, Any]] = []
    for position, node in enumerate(ordered):
        events.append(_node_event(node, index=position, node_count=len(ordered),
                                  nodes=nodes,
                                  source_length=source_length, own_ids=own_ids,
                                  effect_ids=effect_ids, incoming=incoming, outgoing=outgoing))
        pointers.append({"kind": "node", "node_id": int(node.node_id),
                         "start_byte": int(node.start_byte), "end_byte": int(node.end_byte),
                         "node_type": node.node_type.value})
        if not include_relations:
            continue
        relation_rows: list[tuple[int, int, str, int | None, Any]] = []
        for edge in incoming.get(node.node_id, ()):
            relation_rows.append((int(edge.source_id), int(edge.target_id), str(edge.edge_type), None, edge))
        for guard_id, branch in node.control_dependencies:
            if int(guard_id) in evidence_ids:
                branch_key = str(branch).lower()
                relation_name = {
                    "true": "CONTROL_TRUE",
                    "false": "CONTROL_FALSE",
                    "body": "CONTROL_BODY",
                    "try": "CONTROL_TRY",
                    "catch": "CONTROL_CATCH",
                }.get(branch_key, "CONTROL_OTHER")
                relation_rows.append((int(guard_id), int(node.node_id),
                                      relation_name, None, None))
        parent_id = node.ast_parent_id
        if parent_id is not None and int(parent_id) in evidence_ids:
            parent = nodes[int(parent_id)]
            relation_rows.append((int(parent.node_id), int(node.node_id), "AST_PARENT",
                                  _child_slot(parent, node), None))
        seen: set[tuple[int, int, str, int | None]] = set()
        for source_id, target_id, relation, slot, edge in sorted(
                relation_rows, key=lambda row: (index.get(row[0], 0), index.get(row[1], 0), row[2])):
            key = (source_id, target_id, relation, slot)
            if key in seen:
                continue
            seen.add(key)
            source = nodes[source_id]
            target = nodes[target_id]
            events.append(_relation_event(relation, source, target,
                                          source_index=index[source_id], target_index=index[target_id],
                                          node_count=len(ordered), source_length=source_length,
                                          child_slot=slot))
            pointer = {"kind": "relation", "source_id": source_id, "target_id": target_id,
                       "relation": relation}
            if edge is not None and edge.variable is not None:
                pointer["variable_present"] = True
            pointers.append(pointer)
    if not events:
        raise ValueError("empty CPG trace")
    if len(events) != len(pointers):
        raise AssertionError("CPG trace pointer/event mismatch")
    pointer_sha256 = hashlib.sha256(json.dumps(pointers, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    event_sha256 = hashlib.sha256(json.dumps(events, separators=(",", ":")).encode()).hexdigest()
    windows = _event_windows(events, pointers, window_size=int(max_events), overlap=int(window_overlap))
    return {
        "region_id": region.region_id,
        # Full streams can be very large.  The default keeps the old API;
        # PG experiments may request windows only and persist the full stream
        # as a separate audit sidecar instead of duplicating it in the dataset.
        "event_features": events if include_full_events else [],
        "event_count": len(events),
        "node_count": len(ordered),
        "relation_count": sum(pointer["kind"] == "relation" for pointer in pointers),
        "pointer_sha256": pointer_sha256,
        "event_sha256": event_sha256,
        "pointer_count": len(pointers),
        "window_size": int(max_events),
        "window_overlap": int(window_overlap),
        "window_count": len(windows),
        "windows": windows,
    }


def build_region_traces(source: str, *, file_path: str = "", max_events: int = 768,
                        window_overlap: int = 128, include_full_events: bool = True) -> dict[str, Any]:
    """Build complete node/edge streams plus lossless overlapping windows.

    ``max_events`` is a per-window budget, never a global truncation limit.
    Every event is covered by at least one returned window.  The full event
    arrays can be omitted from the in-memory result for large bundles while
    retaining hashes and all model-sized windows.
    """

    graph = JavaScriptCPGBuilder(source, file_path=file_path).build()
    regions, stats = project_regions_from_graph(source, graph, file_path=file_path)
    source_length = len(source.encode("utf-8"))
    node_traces = {}
    relation_traces = {}
    for region in regions:
        node = _trace_for_region(graph, region, source_length, include_relations=False,
                                 max_events=max_events, window_overlap=window_overlap,
                                 include_full_events=include_full_events)
        relation = _trace_for_region(graph, region, source_length, include_relations=True,
                                     max_events=max_events, window_overlap=window_overlap,
                                     include_full_events=include_full_events)
        node_traces[region.region_id] = node
        relation_traces[region.region_id] = relation
    return {
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "region_ids": [region.region_id for region in regions],
        "node_traces": node_traces,
        "relation_traces": relation_traces,
        "stats": dict(stats, trace_region_count=len(regions),
                       max_node_events=max((row["event_count"] for row in node_traces.values()), default=0),
                       max_relation_events=max((row["event_count"] for row in relation_traces.values()), default=0),
                       max_node_window_events=max((row["window_size"] for row in node_traces.values()), default=0),
                       max_relation_window_events=max((row["window_size"] for row in relation_traces.values()), default=0),
                       total_node_windows=sum(row["window_count"] for row in node_traces.values()),
                       total_relation_windows=sum(row["window_count"] for row in relation_traces.values()),
                       relation_event_count=sum(row["relation_count"] for row in relation_traces.values())),
    }


__all__ = [
    "EVENT_DIM",
    "NODE_TYPES",
    "RELATION_TYPES",
    "build_region_traces",
]
