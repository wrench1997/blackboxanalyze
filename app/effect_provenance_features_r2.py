"""Corrected source-path alignment for the PG-447 effect feature block.

The original effect projector mixed node identifiers from the native CPG with
identifiers from ``StaticPackageGraph`` when constructing
``observed_effect_path``.  Those identifier spaces are intentionally
independent, so the intersection was always empty.  This adapter keeps the
historical 16-dimensional feature contract and replaces only that coordinate
using static-graph nodes selected by source span.

No labels, package identity, advisory data, runtime answers, or raw response
content are used here.  The old projector remains untouched so historical
PG-447/448 artifacts stay reproducible.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import Tensor

from app.effect_provenance_features import (
    EFFECT_PROVENANCE_FEATURE_DIM,
    EFFECT_PROVENANCE_FEATURE_NAMES,
    _static_nodes_containing_line,
    build_effect_provenance_features,
)
from app.observed_call_path import ObservedCallPath, build_observed_call_path


OBSERVED_EFFECT_PATH_INDEX = EFFECT_PROVENANCE_FEATURE_NAMES.index(
    "observed_effect_path"
)


def build_corrected_effect_provenance_features(
    item: Any,
    *,
    path: Optional[ObservedCallPath] = None,
) -> Tensor:
    """Return the historical effect block with span-aligned path evidence."""

    active_path = path or build_observed_call_path(item)
    result = build_effect_provenance_features(item, path=active_path).clone()
    path_ids = set(int(node_id) for node_id in active_path.observed_path_node_ids)
    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    if result.shape != (len(records), EFFECT_PROVENANCE_FEATURE_DIM):
        raise RuntimeError("corrected effect feature shape contract failed")

    for index, record in enumerate(records):
        # The old coordinate already encodes the source-derived dynamic-key
        # effect predicate.  Only repair the graph-ID alignment term.
        if float(result[index, 1].item()) <= 0.5:
            result[index, OBSERVED_EFFECT_PATH_INDEX] = 0.0
            continue
        static_nodes = _static_nodes_containing_line(item, record)
        result[index, OBSERVED_EFFECT_PATH_INDEX] = float(
            any(
                int(getattr(node, "node_id", -1)) in path_ids
                for node in static_nodes
            )
        )

    if not bool(torch.isfinite(result).all()) or float(result.min()) < 0.0 or float(result.max()) > 1.0:
        raise RuntimeError("corrected effect features must be finite and bounded")
    return result


def append_corrected_effect_provenance_features(item: Any, features: Tensor) -> Tensor:
    """Append the corrected 16-dimensional block to parent features."""

    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    if features.ndim != 2 or int(features.shape[0]) != len(records):
        raise ValueError("corrected effect rows do not match source records")
    suffix = build_corrected_effect_provenance_features(item).to(features.device)
    return torch.cat([features.float(), suffix], dim=1)


__all__ = [
    "EFFECT_PROVENANCE_FEATURE_DIM",
    "EFFECT_PROVENANCE_FEATURE_NAMES",
    "OBSERVED_EFFECT_PATH_INDEX",
    "append_corrected_effect_provenance_features",
    "build_corrected_effect_provenance_features",
]
