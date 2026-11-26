"""`session_import_observed` -> `auth_state` axis, projected (not re-observed).

The desktop task ledger already stores, for every task that authenticated inside its isolated
browser partition, an `auth` block that is exactly PG-331's nine-field `auth_state` observation
modulo the three booleans (`present`/`absent` instead of `true`/`false`).  `app/auth_state_projection.py`
copies those values; these tests pin the copy, the boolean words, "last observed wins", and the
refusal to turn an unobserved session into an observation.

The ledgers here are synthetic unit fixtures; they prove the projection, not that any session existed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for candidate in (ROOT, ROOT / "scripts"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from app.auth_state_projection import AUTH_STATE_FIELDS, auth_state_from_ledger  # noqa: E402


def _session(*, sequence: int, observed: bool, authenticated: bool = True,
             cookie: bool = True, imported: int = 1) -> dict:
    return {
        "task_id": "task-a", "sequence": sequence, "type": "session_import_observed",
        "payload": {
            "schema": "bba-task-session-import-v1",
            "mode": "in_app_login",
            "imported_cookie_count": imported,
            "raw_cookie_persisted": False,
            "session_secret_persisted": False,
            "auth": {
                "schema": "bba-task-session-import-v1.auth-state",
                "auth_state": "observed" if observed else "not_observed",
                "session_role_class": "authenticated" if authenticated else "anonymous",
                "auth_scope_class": "single_origin" if observed else "unknown",
                "cookie_count_bucket": "one" if cookie else "zero",
                "credential_class_present": cookie if observed else False,
                "secure_cookie_present": False,
                "http_only_cookie_present": cookie if observed else False,
                "classification_basis": "cookie_name_shape_heuristic_v1",
            },
            "source": {"schema": "bba-task-session-intake-v1.source", "mode": "in_app_login"},
        },
    }


def _ledger(*events: dict) -> dict:
    return {"schema": "bba-task-ledger-export-v1", "task": {"id": "task-a", "revision": len(events)},
            "events": [{"task_id": "task-a", "sequence": 1, "type": "task_created", "payload": {}}, *events]}


def test_projection_carries_all_nine_fields_and_converts_booleans() -> None:
    projection = auth_state_from_ledger(_ledger(_session(sequence=2, observed=True)))
    assert projection is not None
    fields = projection["fields"]
    assert tuple(fields) == AUTH_STATE_FIELDS
    assert fields["state"] == "observed"
    assert fields["import_mode"] == "in_app_login"
    assert fields["session_role_class"] == "authenticated"
    assert fields["credential_class_present"] == "present"
    assert fields["secure_cookie_present"] == "absent"
    assert fields["http_only_cookie_present"] == "present"
    assert all(isinstance(value, str) for value in fields.values())
    assert projection["attestation"] == "projected_from_session_import_events"
    assert projection["raw_cookie_persisted"] is False
    assert projection["session_secret_persisted"] is False
    assert "heuristic" in projection["note"]


def test_the_last_observed_session_wins() -> None:
    ledger = _ledger(
        _session(sequence=2, observed=False, authenticated=False, cookie=False, imported=0),
        _session(sequence=4, observed=True),
        _session(sequence=6, observed=False, authenticated=False, cookie=False, imported=0),
    )
    projection = auth_state_from_ledger(ledger)
    assert projection is not None
    assert projection["sequence"] == 4
    assert projection["fields"]["state"] == "observed"
    assert projection["fields"]["session_role_class"] == "authenticated"


def test_no_observed_session_projects_to_none() -> None:
    assert auth_state_from_ledger(_ledger(_session(sequence=2, observed=False, cookie=False))) is None
    assert auth_state_from_ledger(_ledger()) is None


def test_a_caller_supplied_session_is_not_upgraded() -> None:
    """`cookie_jar` intake is caller-supplied; the payload says not_observed, so we do not invent it."""
    event = _session(sequence=2, observed=False, cookie=True)
    event["payload"]["source"]["mode"] = "cookie_jar"
    assert auth_state_from_ledger(_ledger(event)) is None


def test_the_projection_is_json_serializable_and_carries_no_secret_values() -> None:
    import json

    projection = auth_state_from_ledger(_ledger(_session(sequence=2, observed=True)))
    blob = json.dumps(projection, ensure_ascii=False)
    for probe in ("cookie=", "session=", "MDSV", "Set-Cookie", "Authorization"):
        assert probe.lower() not in blob.lower()
    assert "present" in blob and "absent" in blob


def test_a_malformed_ledger_is_refused() -> None:
    with pytest.raises(ValueError, match="invalid_ledger_export_shape"):
        auth_state_from_ledger({"events": "not-a-list"})
    with pytest.raises(ValueError, match="invalid_ledger_export_shape"):
        auth_state_from_ledger(None)  # type: ignore[arg-type]
