"""Static entry-context features for offline JavaScript line localization.

PG-444 showed that a candidate in an unrelated helper can outrank a write in
the actually observed API path.  The existing line-local block describes the
write itself but does not preserve the enclosing package-graph entry context.
This module projects only verified static-graph facts to each model-facing
line.  It never reads a package name, advisory, expected line, evaluator
answer, or runtime payload.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch import Tensor


ENTRY_CONTEXT_FEATURE_NAMES: Tuple[str, ...] = (
    "enclosing_entry_function",
    "enclosing_entry_path_count",
    "enclosing_boundary_reachable",
    "enclosing_boundary_distance",
    "enclosing_verified_caller_count",
    "line_is_boundary",
    "enclosing_function_depth",
    "line_to_boundary_distance",
)
ENTRY_CONTEXT_FEATURE_DIM = len(ENTRY_CONTEXT_FEATURE_NAMES)


def _unit_map(item: Any) -> Dict[str, Any]:
    anchor = getattr(getattr(getattr(item, "base", None), "base", None), "units", ())
    return {str(unit.model_path): unit for unit in tuple(anchor)}


def _static_nodes_by_source(item: Any) -> Dict[str, List[Any]]:
    graph = getattr(getattr(item, "base", None), "static_graph", None)
    result: Dict[str, List[Any]] = defaultdict(list)
    for node in tuple(getattr(graph, "nodes", ())):
        result[str(getattr(node, "source_path", ""))].append(node)
    return result


def _safe_log_count(value: Any) -> float:
    try:
        return min(math.log1p(max(int(value), 0)) / math.log(9.0), 1.0)
    except (TypeError, ValueError):
        return 0.0


def build_entry_context_features(item: Any) -> Tensor:
    """Return one verified static entry-context row per model record."""

    records = tuple(getattr(getattr(item, "base", None), "records", ()))
    units = _unit_map(item)
    nodes_by_source = _static_nodes_by_source(item)
    rows: List[List[float]] = []

    for record in records:
        unit = units.get(str(getattr(record, "file_path", "")))
        if unit is None:
            rows.append([0.0] * ENTRY_CONTEXT_FEATURE_DIM)
            continue
        source_path = str(getattr(unit, "actual_source_path", ""))
        actual_line = int(getattr(unit, "start_line", 1)) + int(
            getattr(record, "line_num", 1)
        ) - 1
        containing = [
            node
            for node in nodes_by_source.get(source_path, ())
            if int(getattr(node, "start_line", 0)) <= actual_line <= int(
                getattr(node, "end_line", -1)
            )
        ]
        entry_nodes = [node for node in containing if bool(getattr(node, "entry", False))]
        boundary_nodes = [
            node
            for node in containing
            if getattr(node, "boundary_distance", None) is not None
        ]
        boundary_lines = {
            int(line)
            for node in containing
            for line in tuple(getattr(node, "boundary_lines", ()))
        }
        distances = [
            abs(actual_line - int(line))
            for node in containing
            for line in tuple(getattr(node, "boundary_lines", ()))
        ]
        nearest_distance = min(distances) if distances else 0
        entry_paths = max(
            [int(getattr(node, "entry_path_count", 0) or 0) for node in entry_nodes]
            or [0]
        )
        boundary_distance = min(
            [
                int(getattr(node, "boundary_distance", 0) or 0)
                for node in boundary_nodes
            ]
            or [0]
        )
        depth = min(
            [int(getattr(node, "depth", 0) or 0) for node in containing] or [0]
        )
        callers = max(
            [int(getattr(node, "verified_caller_count", 0) or 0) for node in containing]
            or [0]
        )
        rows.append(
            [
                float(bool(entry_nodes)),
                min(float(entry_paths) / 4.0, 1.0),
                float(bool(boundary_nodes)),
                min(float(boundary_distance) / 8.0, 1.0),
                _safe_log_count(callers),
                float(actual_line in boundary_lines),
                min(float(depth) / 4.0, 1.0),
                min(float(nearest_distance) / 32.0, 1.0),
            ]
        )

    if not rows:
        raise ValueError("entry context requires at least one source record")
    result = torch.tensor(rows, dtype=torch.float32)
    if result.shape != (len(records), ENTRY_CONTEXT_FEATURE_DIM):
        raise RuntimeError("entry context feature shape contract failed")
    return result


def append_entry_context_features(item: Any, features: Tensor) -> Tensor:
    """Append entry-context facts to an existing rich structural tensor."""

    if features.ndim != 2 or int(features.shape[0]) != len(tuple(item.base.records)):
        raise ValueError("entry context feature rows do not match source records")
    suffix = build_entry_context_features(item).to(device=features.device)
    return torch.cat([features.float(), suffix], dim=1)


__all__ = [
    "ENTRY_CONTEXT_FEATURE_DIM",
    "ENTRY_CONTEXT_FEATURE_NAMES",
    "append_entry_context_features",
    "build_entry_context_features",
]
