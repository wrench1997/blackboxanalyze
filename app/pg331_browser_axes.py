"""Attach the two browser evidence axes to a PG-331 observation, without inventing data.

The PG-331 gate counts a *presence token* per axis, so a row can pass while both browser axes are
`not_observed` (the audit reports that as `hollow_axes`).  The missing piece was a narrow, tested
boundary that takes the already-projected browser evidence from the desktop task ledger and puts it
into a PG-331 observation:

* the input must be a **validated** `bba-task-browser-evidence-snapshot-v1` for the capture being
  described, otherwise the attach is refused (no silent, half-projected attach);
* the HTTP side is re-projected with the model-safe normalizer, which strips capture ids and route
  literals -- the raw projection never enters a row;
* the action side is already model-shaped and is copied as-is.

This module makes no network calls and reads no target.  It only moves two already-abstract
projections one step to the right, so a collector can do:

    capture  ->  attach_browser_axes(observation, snapshot, current_source_capture_id=...)  ->  row

`browser_axis_state()` reports what the *tokenizer* would say about the two axes, so a collector can
refuse to call a hollow row "observed".
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .browser_source_successor import normalize_task_http_history_for_model
from .browser_task_evidence import validate_browser_task_evidence_snapshot
# The capture manifest is derived from the same token stream, so reuse the one implementation
# instead of writing a second projector that can drift from it.
from .pg331_loopback_adapter import _field_capture_manifest
from .pg331_web_tokenizer import tokenize_web_observation

AXES = ("browser_http_history", "browser_action_history")
PRESENCE = {"browser_http_history": "http_history_presence",
            "browser_action_history": "browser_action_history_presence"}
# Written by `app/browser_evidence_export.py`; accepted here so a run can dump that file directly.
EXPORT_SCHEMA = "bba-pg331-browser-evidence-export-v1"


def attach_browser_axes(observation: Mapping[str, Any], snapshot: Mapping[str, Any], *,
                        current_source_capture_id: str) -> dict[str, Any]:
    """Return a copy of ``observation`` carrying both validated browser axes.

    Accepts either a bare snapshot or the wrapper that
    `app/browser_evidence_export.py` writes (`schema=bba-pg331-browser-evidence-export-v1`); the
    wrapper is unwrapped so a run can dump the export straight to disk.  The wrapper's `attestation`
    is deliberately **not** copied onto the observation: the source-row collector rejects any
    observation key that is not a known axis (`unsupported axes`), so provenance stays in the export
    file rather than riding along as a pseudo-axis.

    Raises ``ValueError`` when the snapshot is not a valid, revision-consistent snapshot for this
    capture -- a failed validation must not degrade into "attach nothing and look fine".
    """
    if not isinstance(observation, Mapping):
        raise ValueError("invalid_pg331_observation")
    if isinstance(snapshot, Mapping) and str(snapshot.get("schema", "")) == EXPORT_SCHEMA:
        inner = snapshot.get("snapshot")
        if not isinstance(inner, Mapping):
            raise ValueError("invalid_browser_evidence_export")
        snapshot = inner
    validated = validate_browser_task_evidence_snapshot(
        snapshot, current_source_capture_id=current_source_capture_id)
    http_model = normalize_task_http_history_for_model(
        dict(validated["browser_http_history_projection"]),
        current_capture_id=current_source_capture_id)
    merged = dict(observation)
    merged["browser_http_history"] = http_model
    merged["browser_action_history"] = dict(validated["browser_action_history_projection"])
    return merged


def browser_axes_manifest(observation: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Capture-manifest rows for the two browser axes, derived from the emitted tokens.

    A collector that attaches axes **must** refresh the manifest for them: the source-row contract
    refuses a manifest that disagrees with the tokens (`field_manifest_mismatch:*`).  Returning only
    these two axes keeps the caller's other entries untouched.
    """
    full = _field_capture_manifest(dict(observation))
    return {axis: dict(full[axis]) for axis in AXES if axis in full}


def browser_axis_state(observation: Mapping[str, Any]) -> dict[str, Any]:
    """What the tokenizer says about the two browser axes -- presence value and event count class."""
    tokens = [str(token) for token in tokenize_web_observation(dict(observation))["context_tokens"]]

    def value(key: str) -> str:
        prefix = key + "="
        for token in tokens:
            if token.startswith(prefix):
                return token[len(prefix):]
        return "absent"

    http = value(PRESENCE["browser_http_history"])
    action = value(PRESENCE["browser_action_history"])
    return {
        "http_presence": http,
        "action_presence": action,
        "http_observation_count": value("browser_http_history_field_observation_count"),
        "action_count": value("browser_action_history_field_action_count"),
        # A presence token of `observed` with zero events is still an empty axis; report both so a
        # caller cannot mistake "the axis is modelled" for "the axis carries evidence".
        "http_observed": http == "observed",
        "action_observed": action == "observed",
    }


__all__ = ["AXES", "PRESENCE", "attach_browser_axes", "browser_axis_state"]
