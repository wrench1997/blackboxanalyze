"""Source-derived line alignment features for the offline JS ranker.

PG-442 showed that the long text view can change logits without selecting the
correct dependency line.  The existing graph feature block is mostly attached
to the containing function, so several unrelated lines receive the same
structural summary.  This module adds a small, label-free line-local suffix:
CPG node kinds, local CFG/DFG degree, assignment/call shape, and the static
callee-to-boundary relation for the current line.

The features are derived only from parsed package source and the local CPG.
They do not consume a package name, version, advisory, expected line, runtime
answer, payload, or target metadata.  They are input features, not a new rule
head or a post-inference safety projector.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch
from torch import Tensor

from app.causal_graph_ranker import CAUSAL_FEATURE_DIM
from app.cpg_engine.ast_dataflow import NodeType


SOURCE_ALIGNMENT_FEATURE_NAMES: Tuple[str, ...] = (
    "line_cpg_node_present",
    "line_cpg_node_count",
    "line_has_effect_node",
    "line_has_state_mutation",
    "line_has_sink_operation",
    "line_has_assignment_node",
    "line_has_call_node",
    "line_has_return_node",
    "line_has_control_dependency",
    "line_dfg_source_count",
    "line_cfg_prev_count",
    "line_cfg_next_count",
    "line_rhs_contains_call",
    "line_rhs_call_reaches_boundary",
    "line_is_last_candidate",
    "line_candidate_density",
)
SOURCE_ALIGNMENT_FEATURE_DIM = len(SOURCE_ALIGNMENT_FEATURE_NAMES)
RICH_FEATURE_DIM = CAUSAL_FEATURE_DIM + SOURCE_ALIGNMENT_FEATURE_DIM

_CALL_RE = re.compile(
    r"(?<![A-Za-z0-9_$.])([A-Za-z_$][A-Za-z0-9_$]*)\s*\("
)
_RHS_CALL_RE = re.compile(
    r"=\s*(?:[A-Za-z_$][A-Za-z0-9_$]*\s*\.\s*)*[A-Za-z_$][A-Za-z0-9_$]*\s*\("
)


def _line_call_names(raw_code: str) -> set[str]:
    return {match.group(1) for match in _CALL_RE.finditer(str(raw_code))}


def _unit_map(units: Sequence[Any]) -> Dict[str, Any]:
    return {str(unit.model_path): unit for unit in units}


def _line_nodes(item: Any, record: Any) -> List[Any]:
    # ``PG438PreparedCase.base`` is a ``CausalPreparedCase`` whose nested
    # ``base`` is the ``AnchorFreePreparedCase`` carrying the file-level CPG.
    # The old one-level lookup silently returned an empty mapping, making
    # every CPG/CFG/DFG line-local feature zero while shape/hash checks passed.
    causal = getattr(item, "base", None)
    anchor_free = getattr(causal, "base", None)
    graph = getattr(anchor_free, "graph", None)
    file_subgraphs = getattr(graph, "file_subgraphs", {}) if graph is not None else {}
    subgraph = file_subgraphs.get(str(record.file_path))
    if subgraph is None:
        return []
    return [
        node
        for node in subgraph.nodes.values()
        if int(getattr(node, "line_num", -1)) == int(record.line_num)
    ]


def build_source_alignment_features(item: Any) -> Tensor:
    """Return ``(records, SOURCE_ALIGNMENT_FEATURE_DIM)`` source features."""

    records = tuple(item.base.records)
    units = _unit_map(tuple(item.base.units))
    static_graph = item.base.static_graph
    candidate_lines: Dict[str, List[int]] = defaultdict(list)
    for record in records:
        if bool(getattr(record, "is_dependency", False)) and bool(
            getattr(record, "property_write_candidate", False)
        ):
            candidate_lines[str(record.file_path)].append(int(record.line_num))

    rows: List[List[float]] = []
    for record in records:
        unit = units.get(str(record.file_path))
        static_node = None
        actual_line = int(record.line_num)
        if unit is not None:
            actual_line = int(unit.start_line) + int(record.line_num) - 1
            node_id = static_graph.unit_node_ids.get(str(record.file_path))
            if node_id is not None and 0 <= int(node_id) < len(static_graph.nodes):
                static_node = static_graph.nodes[int(node_id)]

        nodes = _line_nodes(item, record)
        node_types = {getattr(node, "node_type", None) for node in nodes}
        effect_types = {NodeType.STATE_MUTATION, NodeType.SINK_OPERATION}
        callees = []
        if static_node is not None:
            callees = [
                static_graph.nodes[target]
                for target in getattr(static_node, "direct_callees", ())
                if 0 <= int(target) < len(static_graph.nodes)
            ]
        call_names = _line_call_names(getattr(record, "raw_code", ""))
        rhs_contains_call = bool(_RHS_CALL_RE.search(getattr(record, "raw_code", "")))
        rhs_call_reaches_boundary = bool(
            call_names
            and any(
                str(getattr(callee, "name", "")) in call_names
                and bool(getattr(callee, "reaches_boundary", False))
                for callee in callees
            )
        )
        is_last_candidate = bool(
            candidate_lines.get(str(record.file_path))
            and int(record.line_num)
            == max(candidate_lines[str(record.file_path)])
        )
        function_span = max(
            int(getattr(record, "function_end_line", 0))
            - int(getattr(record, "function_start_line", 0))
            + 1,
            1,
        )
        candidate_density = min(
            float(len(candidate_lines.get(str(record.file_path), ()))) / float(function_span),
            1.0,
        )
        rows.append(
            [
                float(bool(nodes)),
                min(float(len(nodes)) / 4.0, 1.0),
                float(bool(node_types & effect_types)),
                float(NodeType.STATE_MUTATION in node_types),
                float(NodeType.SINK_OPERATION in node_types),
                float(NodeType.ASSIGNMENT in node_types),
                float(NodeType.CALL_EXPR in node_types or bool(call_names)),
                float(NodeType.RETURN_VAL in node_types),
                float(any(getattr(node, "control_dependencies", ()) for node in nodes)),
                min(
                    float(sum(len(getattr(node, "dfg_sources", ())) for node in nodes))
                    / 8.0,
                    1.0,
                ),
                min(
                    float(sum(len(getattr(node, "cfg_prev", ())) for node in nodes))
                    / 4.0,
                    1.0,
                ),
                min(
                    float(sum(len(getattr(node, "cfg_next", ())) for node in nodes))
                    / 4.0,
                    1.0,
                ),
                float(rhs_contains_call),
                float(rhs_call_reaches_boundary),
                float(is_last_candidate),
                float(candidate_density),
            ]
        )
    if not rows:
        raise ValueError("source alignment requires at least one source record")
    result = torch.tensor(rows, dtype=torch.float32)
    if result.shape != (len(records), SOURCE_ALIGNMENT_FEATURE_DIM):
        raise RuntimeError("source alignment feature shape contract failed")
    return result


def append_source_alignment_features(item: Any) -> Tensor:
    """Append the line-local suffix to the existing causal feature tensor."""

    base = item.base.features
    if base.ndim != 2 or int(base.shape[1]) != CAUSAL_FEATURE_DIM:
        raise ValueError(
            f"expected base causal features with width {CAUSAL_FEATURE_DIM}, "
            f"got {tuple(base.shape)}"
        )
    suffix = build_source_alignment_features(item).to(device=base.device)
    return torch.cat([base.float(), suffix], dim=1)


__all__ = [
    "RICH_FEATURE_DIM",
    "SOURCE_ALIGNMENT_FEATURE_DIM",
    "SOURCE_ALIGNMENT_FEATURE_NAMES",
    "append_source_alignment_features",
    "build_source_alignment_features",
]
