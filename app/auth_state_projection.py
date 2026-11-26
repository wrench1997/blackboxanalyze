"""Project the app's own session-import observation onto the PG-331 `auth_state` axis.

`audit_events` already records, for every task that logs in inside its isolated browser partition, a
`session_import_observed` payload whose `auth` block is exactly the nine-field `auth_state`
observation PG-331 expects (`state`, `import_mode`, `session_role_class`, `auth_scope_class`,
`cookie_count_bucket`, the three cookie/credential booleans, `classification_basis`).  Until now
nothing carried those rows into a source row, so `auth_state` stayed `not_observed` even for tasks
that really did authenticate.

This module is a **projection**, not a new observation: it copies the recorded values, converts the
three booleans to the ontology's `present`/`absent` words, and keeps the app's own caveat that the
classification is a naming heuristic and says nothing about privilege or vulnerability.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

AUTH_STATE_FIELDS = (
    "state",
    "import_mode",
    "session_role_class",
    "auth_scope_class",
    "cookie_count_bucket",
    "credential_class_present",
    "secure_cookie_present",
    "http_only_cookie_present",
    "classification_basis",
)
_BOOLEAN_FIELDS = ("credential_class_present", "secure_cookie_present", "http_only_cookie_present")
AUTH_ATTESTATION = "projected_from_session_import_events"


def _boolean_word(value: Any) -> str:
    if isinstance(value, bool):
        return "present" if value else "absent"
    text = str(value).casefold()
    if text in {"present", "absent", "unknown"}:
        return text
    return "unknown"


def auth_state_from_ledger(document: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the observed `auth_state` fields plus provenance, or ``None`` when nothing observed.

    The *last* `session_import_observed` event wins: it describes the session closest to the capture
    being collected.  An `auth_state` of anything but ``observed`` is not turned into an observation
    -- a not-observed session must stay not-observed.
    """
    if not isinstance(document, Mapping):
        raise ValueError("invalid_ledger_export_shape")
    events = document.get("events")
    if not isinstance(events, list):
        raise ValueError("invalid_ledger_export_shape")
    latest: Mapping[str, Any] | None = None
    latest_sequence = -1
    for event in events:
        if not isinstance(event, Mapping) or str(event.get("type")) != "session_import_observed":
            continue
        payload = event.get("payload")
        if not isinstance(payload, Mapping):
            continue
        auth = payload.get("auth")
        if not isinstance(auth, Mapping) or str(auth.get("auth_state")) != "observed":
            continue
        sequence = int(event.get("sequence") or 0)
        if sequence >= latest_sequence:
            latest_sequence, latest = sequence, payload
    if latest is None:
        return None
    auth = dict(latest.get("auth") or {})
    source = latest.get("source") if isinstance(latest.get("source"), Mapping) else {}
    fields: dict[str, str] = {
        "state": "observed",
        "import_mode": str(source.get("mode") or "unknown"),
        "session_role_class": str(auth.get("session_role_class") or "unknown"),
        "auth_scope_class": str(auth.get("auth_scope_class") or "unknown"),
        "cookie_count_bucket": str(auth.get("cookie_count_bucket") or "unknown"),
        "classification_basis": str(auth.get("classification_basis") or "unknown"),
    }
    for field in _BOOLEAN_FIELDS:
        fields[field] = _boolean_word(auth.get(field))
    return {
        "fields": {field: fields[field] for field in AUTH_STATE_FIELDS},
        "attestation": AUTH_ATTESTATION,
        "sequence": latest_sequence,
        "imported_cookie_count": latest.get("imported_cookie_count"),
        "raw_cookie_persisted": latest.get("raw_cookie_persisted"),
        "session_secret_persisted": latest.get("session_secret_persisted"),
        # The app's own caveat, carried verbatim in substance.
        "note": "cookie-name-shape heuristic only: not proof of privilege and not evidence of a vulnerability",
    }


__all__ = ["AUTH_ATTESTATION", "AUTH_STATE_FIELDS", "auth_state_from_ledger"]
