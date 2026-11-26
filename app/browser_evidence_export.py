"""Turn a task-ledger export into a validated browser-evidence snapshot.

`app/pg331_browser_axes.py` can attach the two browser axes to a PG-331 observation, but only from a
snapshot that passes `validate_browser_task_evidence_snapshot`.  Nothing in the repo produced such a
file for an arbitrary task: the desktop app projects the snapshot in-process while building a
successor context, and then drops it.

This module closes that gap without touching the app: given a bounded ledger export
(`{"task": {...}, "events": [...]}`) it rebuilds the snapshot through the *same* projector the app
uses, re-validates it, and returns a JSON-ready document with digests.  A ledger export is exactly
what the desktop task store already holds (`event_list`), so a run only has to dump those rows.

Nothing here reads a target, starts a container, or invents an event: the projector derives both
axes from the ledger rows it is given, and the snapshot is refused if the capture/revision window is
inconsistent.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from .browser_task_evidence import (
    project_task_browser_evidence_snapshot,
    validate_browser_task_evidence_snapshot,
)

LEDGER_SCHEMA = "bba-task-ledger-export-v1"


class _LedgerStore:
    """Minimal stand-in for the task store: the projector only needs `event_list`."""

    def __init__(self, events: list[Mapping[str, Any]]) -> None:
        self._events = [dict(event) for event in events]

    def event_list(self, task_id: str, after: int, limit: int) -> list[dict[str, Any]]:
        return [event for event in self._events if event.get("task_id") == task_id]


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def snapshot_from_ledger(document: Mapping[str, Any], *, current_source_capture_id: str) -> dict[str, Any]:
    """Project and validate a snapshot from a ledger export.

    Raises ``ValueError`` for a malformed export, an inconsistent window, or a capture that does not
    belong to the task -- a bad export must not degrade into an empty snapshot.
    """
    if not isinstance(document, Mapping) or str(document.get("schema", "")) != LEDGER_SCHEMA:
        raise ValueError("invalid_ledger_export_schema")
    task = document.get("task")
    events = document.get("events")
    if not isinstance(task, Mapping) or not isinstance(events, list) or not events:
        raise ValueError("invalid_ledger_export_shape")
    snapshot = project_task_browser_evidence_snapshot(
        _LedgerStore(events), task, current_source_capture_id=current_source_capture_id)
    validated = validate_browser_task_evidence_snapshot(
        snapshot, current_source_capture_id=current_source_capture_id)
    http_events = validated["browser_http_history_projection"].get("recent_observations") or []
    action_events = validated["browser_action_history_projection"].get("events") or []
    return {
        "schema": "bba-pg331-browser-evidence-export-v1",
        "derived_from": "task_ledger_export",
        "ledger_schema": LEDGER_SCHEMA,
        "task_id": validated["task_id"],
        "task_revision": validated["task_revision"],
        "current_source_capture_id": validated["current_source_capture_id"],
        "event_window": dict(validated["event_window"]),
        "counts": {"ledger_events": len(events), "http_observations": len(http_events),
                   "browser_actions": len(action_events)},
        "snapshot": validated,
        "snapshot_sha256": hashlib.sha256(_canonical(validated)).hexdigest(),
        # The export re-derives the axes from ledger rows; it is evidence of *those rows*, and says
        # nothing about whether the rows describe a real browser session.
        "attestation": "derived_from_ledger_export_only",
    }


__all__ = ["LEDGER_SCHEMA", "snapshot_from_ledger"]
