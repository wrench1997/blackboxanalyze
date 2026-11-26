"""Hop-sensitive observed-effect path coordinate for PG-455.

PG-454 repaired the identifier-space mismatch in the effect provenance block,
but its binary ``observed_effect_path`` coordinate still treated the whole
lexical/callback closure as equally near to the observed entry.  That made a
flat helper reached several hops away indistinguishable from the nested
callback that actually performed the observed write.

This revision keeps the historical 16-dimensional block and changes only the
existing coordinate: a dynamic-key effect is marked observed when its
source-span function is on the verified path within one hop of the observed
entry.  The threshold is a bounded representation choice, not a package or
line rule; unknown/unresolved paths remain zero.  No labels, advisory data,
runtime answers, raw responses, or new output heads are used.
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
OBSERVED_PATH_HOP_THRESHOLD = 1


def build_hop_sensitive_effect_provenance_features(
    item: Any,
    *,
    path: Optional[ObservedCallPath] = None,
) -> Tensor:
    """Return the effect block with a bounded, span-aligned path proximity."""

    active_path = path or build_observed_call_path(item)
    result = build_effect_provenance_features(item, path=active_path).clone()
    records = tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    if result.shape != (len(records), EFFECT_PROVENANCE_FEATURE_DIM):
        raise RuntimeError("hop-sensitive effect feature shape contract failed")

    for index, record in enumerate(records):
        if float(result[index, 1].item()) <= 0.5:
            result[index, OBSERVED_EFFECT_PATH_INDEX] = 0.0
            continue
        containing = _static_nodes_containing_line(item, record)
        hops = [
            int(active_path.path_hops.get(int(getattr(node, "node_id", -1)), 99))
            for node in containing
            if int(getattr(node, "node_id", -1)) in set(active_path.observed_path_node_ids)
        ]
        result[index, OBSERVED_EFFECT_PATH_INDEX] = float(
            any(0 <= hop <= OBSERVED_PATH_HOP_THRESHOLD for hop in hops)
        )

    if (
        not bool(torch.isfinite(result).all())
        or float(result.min()) < 0.0
        or float(result.max()) > 1.0
    ):
        raise RuntimeError("hop-sensitive effect features must be finite and bounded")
    return result


def append_hop_sensitive_effect_provenance_features(
    item: Any,
    features: Tensor,
) -> Tensor:
    """Append the hop-sensitive 16-dimensional block to parent features."""

    if features.ndim != 2 or int(features.shape[0]) != len(
        tuple(getattr(getattr(item, "base", None), "records", ()) or ())
    ):
        raise ValueError("hop-sensitive effect rows do not match source records")
    suffix = build_hop_sensitive_effect_provenance_features(item).to(features.device)
    return torch.cat([features.float(), suffix], dim=1)


__all__ = [
    "EFFECT_PROVENANCE_FEATURE_DIM",
    "EFFECT_PROVENANCE_FEATURE_NAMES",
    "OBSERVED_EFFECT_PATH_INDEX",
    "OBSERVED_PATH_HOP_THRESHOLD",
    "append_hop_sensitive_effect_provenance_features",
    "build_hop_sensitive_effect_provenance_features",
]
