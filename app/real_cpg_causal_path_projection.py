"""PG-557 causal-relation path diagnostics for real JavaScript CPGs.

This module is deliberately a representation adapter, not a detector.  It
selects the PG-553 target-anchored layout and exposes only evaluator-side
diagnostics about which parser-owned relation events reach a candidate path.
The model-facing window remains the existing anonymous numeric contract from
``real_cpg_window_projection``: no source text, package identity, coordinates,
labels, CVE data, or evaluator answer are added.

The important distinction is between a relation being present somewhere in a
file and the relation being available on the bounded path used to score one
candidate.  PG-552 proved the former was not enough: its relation block came
after node events and could be invisible to an early candidate.  PG-557 makes
that path-level property measurable without adding a security/rule head.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from app.continuous_causal_note_dataset import EVENT_DIM, RELATION_OFFSET, RELATION_TYPES
from app.real_cpg_evidence_layout import (
    project_tree_target_anchored,
    project_file_target_anchored,
)
from app.real_cpg_window_projection import (
    FileProjection,
    TreeProjection,
    model_view,
    project_file,
    project_tree,
)


# These are the relations that can carry a value, control, or call fact into a
# candidate.  AST/DOM are still retained in the event stream but are not used
# as evidence for the causal-path gate.
CAUSAL_RELATION_TYPES = frozenset(
    {
        "CFG",
        "DFG",
        "CALL",
        "PARAM_IN",
        "RETURN",
        "CONTROL_TRUE",
        "CONTROL_FALSE",
        "CONTROL_BODY",
        "CONTROL_OTHER",
    }
)


def relation_type_for_event(event: Sequence[float]) -> str | None:
    """Decode a relation event from the anonymous categorical prefix.

    This function consumes only the already-sanitized numeric event.  A node
    event has no relation one-hot set and therefore returns ``None``.
    """

    if len(event) < RELATION_OFFSET + len(RELATION_TYPES):
        raise ValueError("PG-557 event width is smaller than relation contract")
    active = [
        relation
        for index, relation in enumerate(RELATION_TYPES)
        if float(event[RELATION_OFFSET + index]) >= 0.5
    ]
    if len(active) > 1:
        raise ValueError("PG-557 event has multiple relation categories")
    return active[0] if active else None


def relation_types_for_path(file_projection: FileProjection, candidate_slot: int) -> tuple[str, ...]:
    """Return relation categories appearing on one evaluator-side path."""

    slot = int(candidate_slot)
    if slot < 0 or slot >= len(file_projection.candidates):
        raise IndexError("candidate slot outside projection")
    path = file_projection.paths[slot]
    result: list[str] = []
    for event_index in path:
        index = int(event_index)
        if index < 0 or index >= len(file_projection.events):
            raise ValueError("candidate path contains an invalid event index")
        relation = relation_type_for_event(file_projection.events[index])
        if relation is not None:
            result.append(relation)
    return tuple(result)


def _candidate_prefix_relation_types(file_projection: FileProjection, candidate_slot: int) -> tuple[str, ...]:
    candidate = file_projection.candidates[int(candidate_slot)]
    result: list[str] = []
    for index, event in enumerate(file_projection.events[: int(candidate.event_index) + 1]):
        relation = relation_type_for_event(event)
        if relation is not None:
            result.append(relation)
    return tuple(result)


def _path_contract(
    file_projection: FileProjection,
    candidate_slot: int,
    *,
    relation_by_event_index: Mapping[int, tuple[int, int, str, str | None]] | None = None,
    prefix_relation_count: int | None = None,
    prefix_causal_relation_count: int | None = None,
) -> dict[str, Any]:
    candidate = file_projection.candidates[int(candidate_slot)]
    path = [int(value) for value in file_projection.paths[int(candidate_slot)]]
    path_set = set(path)
    if relation_by_event_index is None:
        relation_by_event_index = {
            int(event_index): key
            for key, event_index in file_projection.relation_event_indices.items()
        }
    relation_keys = [
        relation_by_event_index[index]
        for index in path
        if index in path_set and index in relation_by_event_index
    ]
    relation_types = relation_types_for_path(file_projection, int(candidate_slot))
    causal_types = [item for item in relation_types if item in CAUSAL_RELATION_TYPES]
    targeted_causal = [
        key
        for key in relation_keys
        if str(key[2]) in CAUSAL_RELATION_TYPES and int(key[1]) == int(candidate.node_id)
    ]
    if prefix_relation_count is None or prefix_causal_relation_count is None:
        prefix_types = _candidate_prefix_relation_types(file_projection, int(candidate_slot))
        prefix_relation_count = len(prefix_types)
        prefix_causal_relation_count = sum(
            item in CAUSAL_RELATION_TYPES for item in prefix_types
        )
    endpoint_valid = bool(path) and path[-1] == int(candidate.event_index)
    unique = len(path) == len(set(path))
    return {
        "path_length": len(path),
        "endpoint_valid": endpoint_valid,
        "unique_event_indices": unique,
        "relation_event_count": len(relation_types),
        "causal_relation_event_count": len(causal_types),
        "targeted_causal_relation_event_count": len(targeted_causal),
        "relation_types": sorted(set(relation_types)),
        "causal_relation_types": sorted(set(causal_types)),
        "prefix_relation_event_count": int(prefix_relation_count),
        "prefix_causal_relation_event_count": int(prefix_causal_relation_count),
    }


def candidate_path_diagnostics(file_projection: FileProjection) -> dict[str, Any]:
    """Summarize path-level relation visibility without exposing source data."""

    relation_by_event_index = {
        int(event_index): key
        for key, event_index in file_projection.relation_event_indices.items()
    }
    event_relations = [relation_type_for_event(event) for event in file_projection.events]
    prefix_relation_count = 0
    prefix_causal_relation_count = 0
    next_event = 0
    rows: list[dict[str, Any]] = []
    for index, candidate in enumerate(file_projection.candidates):
        end = min(len(event_relations), int(candidate.event_index) + 1)
        while next_event < end:
            relation = event_relations[next_event]
            if relation is not None:
                prefix_relation_count += 1
                prefix_causal_relation_count += int(relation in CAUSAL_RELATION_TYPES)
            next_event += 1
        rows.append(
            _path_contract(
                file_projection,
                index,
                relation_by_event_index=relation_by_event_index,
                prefix_relation_count=prefix_relation_count,
                prefix_causal_relation_count=prefix_causal_relation_count,
            )
        )
    count = len(rows)
    relation_counts = Counter(
        relation
        for row in rows
        for relation in row["relation_types"]
    )
    causal_counts = Counter(
        relation
        for row in rows
        for relation in row["causal_relation_types"]
    )

    def rate(predicate: Any) -> float:
        return sum(bool(predicate(row)) for row in rows) / count if count else 0.0

    return {
        "candidate_count": count,
        "relation_count": int(file_projection.relation_count),
        "event_count": int(file_projection.event_count),
        "path_endpoint_valid_rate": rate(lambda row: row["endpoint_valid"]),
        "path_unique_rate": rate(lambda row: row["unique_event_indices"]),
        "path_relation_visible_rate": rate(lambda row: row["relation_event_count"] > 0),
        "path_causal_relation_visible_rate": rate(lambda row: row["causal_relation_event_count"] > 0),
        "path_targeted_causal_visible_rate": rate(
            lambda row: row["targeted_causal_relation_event_count"] > 0
        ),
        "candidate_prefix_relation_visible_rate": rate(
            lambda row: row["prefix_relation_event_count"] > 0
        ),
        "candidate_prefix_causal_visible_rate": rate(
            lambda row: row["prefix_causal_relation_event_count"] > 0
        ),
        "path_relation_events_mean": (
            sum(int(row["relation_event_count"]) for row in rows) / count if count else 0.0
        ),
        "path_causal_relation_events_mean": (
            sum(int(row["causal_relation_event_count"]) for row in rows) / count if count else 0.0
        ),
        "path_relation_type_counts": {str(key): int(value) for key, value in sorted(relation_counts.items())},
        "path_causal_relation_type_counts": {str(key): int(value) for key, value in sorted(causal_counts.items())},
    }


def target_candidate_slots(
    file_projection: FileProjection,
    *,
    candidate_file: str,
    target_lines: Sequence[int],
    tolerance: int = 0,
) -> list[int]:
    """Resolve evaluator-side target lines to anonymous candidate slots."""

    lines = [int(value) for value in target_lines]
    return [
        index
        for index, candidate in enumerate(file_projection.candidates)
        if str(candidate.file) == str(candidate_file)
        and any(abs(int(candidate.line) - line) <= int(tolerance) for line in lines)
    ]


def target_path_diagnostics(
    projection: TreeProjection,
    *,
    candidate_file: str,
    target_lines: Sequence[int],
    tolerance: int = 0,
) -> dict[str, Any]:
    """Summarize path evidence for an evaluator-side target set."""

    matched: list[dict[str, Any]] = []
    for file_projection in projection.files:
        relation_by_event_index = {
            int(event_index): key
            for key, event_index in file_projection.relation_event_indices.items()
        }
        for slot in target_candidate_slots(
            file_projection,
            candidate_file=candidate_file,
            target_lines=target_lines,
            tolerance=tolerance,
        ):
            matched.append(
                _path_contract(
                    file_projection,
                    slot,
                    relation_by_event_index=relation_by_event_index,
                )
            )
    count = len(matched)

    def rate(key: str) -> float:
        return sum(bool(row.get(key)) for row in matched) / count if count else 0.0

    return {
        "count": count,
        "path_endpoint_valid_rate": rate("endpoint_valid"),
        "path_unique_rate": rate("unique_event_indices"),
        "path_relation_visible_rate": rate("relation_event_count"),
        "path_causal_relation_visible_rate": rate("causal_relation_event_count"),
        "path_targeted_causal_visible_rate": rate("targeted_causal_relation_event_count"),
        "path_relation_events_mean": (
            sum(int(row["relation_event_count"]) for row in matched) / count if count else 0.0
        ),
        "path_causal_relation_events_mean": (
            sum(int(row["causal_relation_event_count"]) for row in matched) / count if count else 0.0
        ),
        "relation_types": sorted({item for row in matched for item in row["relation_types"]}),
        "causal_relation_types": sorted(
            {item for row in matched for item in row["causal_relation_types"]}
        ),
    }


def anonymous_model_view_contract(window: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and return a bounded contract summary for one model window."""

    view = model_view(window)
    if any(isinstance(value, str) for value in view.values()):
        raise ValueError("PG-557 model view contains text")
    events = view.get("events")
    if not isinstance(events, list):
        raise ValueError("PG-557 model view events must be a list")
    for event in events:
        if not isinstance(event, list) or len(event) != EVENT_DIM:
            raise ValueError("PG-557 anonymous event width drift")
    return {
        "allowed_keys": sorted(view),
        "event_count": int(view.get("event_count", 0)),
        "event_dim": int(view.get("event_dim", 0)),
        "candidate_count": len(list(view.get("candidate_event_indices", []))),
        "path_count": len(list(view.get("paths", []))),
        "contains_text": False,
    }


def project_tree_causal_path(
    tree: Any,
    *,
    max_files: int = 400,
    max_file_bytes: int = 250_000,
) -> TreeProjection:
    """Project a tree with the PG-557 target-anchored causal-path layout."""

    return project_tree_target_anchored(
        tree,
        max_files=max_files,
        max_file_bytes=max_file_bytes,
    )


__all__ = [
    "CAUSAL_RELATION_TYPES",
    "anonymous_model_view_contract",
    "candidate_path_diagnostics",
    "project_file",
    "project_file_target_anchored",
    "project_tree",
    "project_tree_causal_path",
    "project_tree_target_anchored",
    "relation_type_for_event",
    "relation_types_for_path",
    "target_candidate_slots",
    "target_path_diagnostics",
]
