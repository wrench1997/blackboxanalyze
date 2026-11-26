"""Revision-consistent, same-task HTTP and DOM-action evidence snapshots.

The snapshot is a transfer contract between the persistent browser task ledger
and source-row adapters.  It contains only the already-projected, value-free
observations plus bounded scope metadata; callers must not build the two axes
from different event reads.
"""
from __future__ import annotations

import uuid
from collections.abc import Mapping

from .browser_action_projection import (
    MAX_TASK_EVENT_WINDOW as MAX_BROWSER_ACTION_EVENT_WINDOW,
    project_task_browser_actions,
    validate_browser_action_history_projection,
)
from .browser_source_successor import normalize_task_http_history_for_model
from .http_history_projection import MAX_TASK_EVENT_WINDOW, project_task_http_history


SNAPSHOT_SCHEMA = "bba-task-browser-evidence-snapshot-v1"


def _canonical_uuid(value: object) -> str | None:
    try:
        normalized = str(uuid.UUID(value))
    except (TypeError, ValueError, AttributeError):
        return None
    return normalized if normalized == value else None


def project_task_browser_evidence_snapshot(store, task: Mapping[str, object], *,
        current_source_capture_id: str) -> dict[str, object]:
    """Read one task revision once, then project both browser evidence axes."""
    if not isinstance(task, Mapping):
        raise ValueError("invalid_browser_evidence_task")
    task_id = task.get("id")
    revision = task.get("revision")
    capture_id = _canonical_uuid(current_source_capture_id)
    if (_canonical_uuid(task_id) is None or type(revision) is not int or revision < 1 or
            capture_id is None):
        raise ValueError("invalid_browser_evidence_scope")

    after = max(0, revision - MAX_TASK_EVENT_WINDOW)
    event_rows = store.event_list(task_id, after, MAX_TASK_EVENT_WINDOW)
    if not isinstance(event_rows, (list, tuple)):
        raise ValueError("invalid_browser_evidence_event_window")

    bounded_rows = []
    seen = set()
    for row in event_rows:
        if (not isinstance(row, Mapping) or row.get("task_id") != task_id or
                type(row.get("sequence")) is not int or row["sequence"] < 1):
            raise ValueError("invalid_browser_evidence_event_window")
        sequence = row["sequence"]
        if sequence in seen:
            raise ValueError("invalid_browser_evidence_event_window")
        seen.add(sequence)
        if after < sequence <= revision:
            bounded_rows.append(row)
    bounded_rows.sort(key=lambda row: row["sequence"])
    if [row["sequence"] for row in bounded_rows] != list(range(after + 1, revision + 1)):
        raise ValueError("incomplete_browser_evidence_event_window")
    known_capture_ids = {
        row.get("payload", {}).get("capture_id")
        for row in bounded_rows
        if row.get("type") == "browser_source_analysis" and isinstance(row.get("payload"), Mapping)
    }
    if capture_id not in known_capture_ids:
        raise ValueError("browser_evidence_capture_not_in_task")

    # Both projectors consume the exact same ledger snapshot and revision.
    http_history = project_task_http_history(store, task, event_rows=event_rows)
    browser_actions = project_task_browser_actions(store, task, event_rows=event_rows,
        current_capture_id=capture_id)
    return {
        "schema": SNAPSHOT_SCHEMA,
        "task_id": task_id,
        "task_revision": revision,
        "current_source_capture_id": capture_id,
        "event_window": {
            "after_exclusive": after,
            "through_inclusive": revision,
            "event_count": len(bounded_rows),
            "window_truncated": revision > MAX_TASK_EVENT_WINDOW,
        },
        "browser_http_history_projection": http_history,
        "browser_action_history_projection": browser_actions,
    }


def validate_browser_task_evidence_snapshot(snapshot: Mapping[str, object], *,
        current_source_capture_id: str) -> dict[str, object]:
    """Validate a snapshot before a source-row adapter consumes either axis."""
    required = {
        "schema", "task_id", "task_revision", "current_source_capture_id",
        "event_window", "browser_http_history_projection",
        "browser_action_history_projection",
    }
    if not isinstance(snapshot, Mapping) or set(snapshot) != required:
        raise ValueError("invalid_browser_evidence_snapshot")
    task_id = _canonical_uuid(snapshot.get("task_id"))
    capture_id = _canonical_uuid(snapshot.get("current_source_capture_id"))
    expected_capture_id = _canonical_uuid(current_source_capture_id)
    revision = snapshot.get("task_revision")
    if (snapshot.get("schema") != SNAPSHOT_SCHEMA or task_id is None or capture_id is None or
            expected_capture_id is None or capture_id != expected_capture_id or
            type(revision) is not int or revision < 1):
        raise ValueError("invalid_browser_evidence_scope")

    after = max(0, revision - MAX_TASK_EVENT_WINDOW)
    window = snapshot.get("event_window")
    if (not isinstance(window, Mapping) or set(window) != {
            "after_exclusive", "through_inclusive", "event_count", "window_truncated"} or
            window.get("after_exclusive") != after or
            window.get("through_inclusive") != revision or
            window.get("event_count") != revision - after or
            window.get("window_truncated") is not (revision > MAX_TASK_EVENT_WINDOW)):
        raise ValueError("invalid_browser_evidence_event_window")

    http_history = snapshot.get("browser_http_history_projection")
    if not isinstance(http_history, Mapping):
        raise ValueError("invalid_browser_http_history_snapshot")
    # The normalizer enforces the bounded row shape and strips capture IDs and
    # route literals before this projection can enter model context.
    normalized_http = normalize_task_http_history_for_model(dict(http_history),
        current_capture_id=capture_id)
    if normalized_http.get("window_truncated") is not (revision > MAX_TASK_EVENT_WINDOW):
        raise ValueError("invalid_browser_http_history_snapshot")

    actions = validate_browser_action_history_projection(
        snapshot.get("browser_action_history_projection"),
        expected_window_truncated=revision > MAX_BROWSER_ACTION_EVENT_WINDOW,
    )
    if actions["window_truncated"] != (revision > MAX_TASK_EVENT_WINDOW):
        raise ValueError("invalid_browser_action_history_snapshot")

    return {
        "schema": SNAPSHOT_SCHEMA,
        "task_id": task_id,
        "task_revision": revision,
        "current_source_capture_id": capture_id,
        "event_window": dict(window),
        "browser_http_history_projection": dict(http_history),
        "browser_action_history_projection": actions,
    }


__all__ = [
    "SNAPSHOT_SCHEMA",
    "project_task_browser_evidence_snapshot",
    "validate_browser_task_evidence_snapshot",
]
