"""In-app login can be refreshed from the task's own browser partition.

The recommended mode is ``in_app_login``: the user logs in *inside* the task's
isolated Chromium partition and the application reads nothing.  Taken alone that
means the model can never be told the user is authenticated — it would sit at
``observed_unauthenticated`` forever while the browser is fully logged in.

So the desktop may read the partition back and hand the resulting cookies to the
API as the *observation* of that partition.  These tests pin the resulting
contract:

* declaring in-app login reads nothing and records "observed, anonymous";
* observing an empty partition is a fact, not a failed import (unlike a
  cookie-jar request, where nothing applicable is a refusal);
* observing a logged-in partition records "observed, authenticated";
* scoping, redaction and refusal semantics are unchanged for cookie jars, and no
  cookie name or value is ever persisted.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.audit_task_store import AuditTaskStore, metadata            # noqa: E402
from app.audit_tasks_api import get_audit_store, router              # noqa: E402

FIXTURE = "http://127.0.0.1:19793"
COOKIE_NAME = "bba_test_session"
COOKIE_VALUE = "value-that-must-never-be-persisted"


def _client(engine) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: AuditTaskStore(engine)
    return TestClient(app)


@pytest.fixture()
def client():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    metadata.create_all(engine)
    try:
        yield _client(engine)
    finally:
        engine.dispose()


def _new_task(client: TestClient) -> str:
    response = client.post("/api/audit/tasks",
                           json={"lane_mode": "website_only", "target_url": FIXTURE})
    assert response.status_code == 202, response.text
    return response.json()["id"]


def _import(client: TestClient, task_id: str, body: dict):
    return client.post(f"/api/audit/tasks/{task_id}/session/import", json=body)


def _session(client: TestClient, task_id: str) -> dict:
    response = client.get(f"/api/audit/tasks/{task_id}/report")
    assert response.status_code == 200, response.text
    return response.json()["session_import"]


def _partition_cookie(value: str = COOKIE_VALUE) -> dict:
    """What the desktop sends after reading the task partition back."""
    return {"name": COOKIE_NAME, "value": value, "domain": "127.0.0.1", "path": "/"}


# ---------------------------------------------------------------------------
# declaring the mode reads nothing
# ---------------------------------------------------------------------------

def test_declaring_in_app_login_reads_nothing_and_stays_anonymous(client):
    task_id = _new_task(client)
    response = _import(client, task_id, {"mode": "in_app_login"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["cookies"] == []
    assert body["audit"]["imported_cookie_count"] == 0
    assert body["audit"]["auth"]["auth_state"] == "not_observed"
    assert body["recorded_event"]["kind"] == "session_import_observed"

    session = _session(client, task_id)
    # observed (an import happened) but unauthenticated (nothing was found)
    assert session["state"] == "observed_unauthenticated"
    assert session["session_role_class"] == "anonymous"
    assert session["model_context_effect"] == "auth_axis_observed_no_session"


def test_in_app_login_requires_no_consent_because_it_reads_nothing(client):
    task_id = _new_task(client)
    assert _import(client, task_id, {"mode": "in_app_login"}).status_code == 200


# ---------------------------------------------------------------------------
# observing the partition
# ---------------------------------------------------------------------------

def test_observing_a_logged_in_partition_records_authenticated(client):
    task_id = _new_task(client)
    _import(client, task_id, {"mode": "in_app_login"})

    observed = _import(client, task_id,
                       {"mode": "in_app_login", "cookies": [_partition_cookie()]})
    assert observed.status_code == 200, observed.text
    body = observed.json()
    assert [cookie["name"] for cookie in body["cookies"]] == [COOKIE_NAME]
    assert body["audit"]["auth"]["session_role_class"] == "authenticated"

    session = _session(client, task_id)
    assert session["state"] == "observed_authenticated"
    assert session["model_context_effect"] == "auth_axis_observed"
    assert session["imported_cookie_count"] == 1


def test_observing_an_empty_partition_is_a_fact_not_a_refusal(client):
    """The user may have logged in and out; that is "still anonymous", not an error."""
    task_id = _new_task(client)
    response = _import(client, task_id, {"mode": "in_app_login", "cookies": []})
    assert response.status_code == 200, response.text
    assert response.json()["cookies"] == []
    session = _session(client, task_id)
    assert session["state"] == "observed_unauthenticated"
    assert session["model_context_effect"] == "auth_axis_observed_no_session"


def test_a_partition_cookie_for_another_host_is_dropped_not_fatal(client):
    """Observing a partition can legitimately yield nothing applicable."""
    task_id = _new_task(client)
    response = _import(client, task_id, {
        "mode": "in_app_login",
        "cookies": [{"name": COOKIE_NAME, "value": COOKIE_VALUE, "domain": "example.com"}],
    })
    assert response.status_code == 200, response.text
    assert response.json()["cookies"] == []
    assert _session(client, task_id)["state"] == "observed_unauthenticated"


def test_refreshing_with_the_same_observation_is_idempotent(client):
    task_id = _new_task(client)
    body = {"mode": "in_app_login", "cookies": [_partition_cookie()]}
    first = _import(client, task_id, body).json()
    second = _import(client, task_id, body).json()
    assert first["recorded_event"]["duplicate"] is False
    assert second["recorded_event"]["duplicate"] is True


def test_logging_out_is_recorded_as_a_return_to_anonymous(client):
    """A second observation must be able to move the state backwards honestly."""
    task_id = _new_task(client)
    _import(client, task_id, {"mode": "in_app_login", "cookies": [_partition_cookie()]})
    assert _session(client, task_id)["state"] == "observed_authenticated"

    _import(client, task_id, {"mode": "in_app_login", "cookies": []})
    session = _session(client, task_id)
    assert session["state"] == "observed_unauthenticated"
    assert session["session_role_class"] == "anonymous"


# ---------------------------------------------------------------------------
# nothing about the cookie survives
# ---------------------------------------------------------------------------

def test_the_observation_persists_no_cookie_name_or_value(client):
    task_id = _new_task(client)
    _import(client, task_id, {"mode": "in_app_login", "cookies": [_partition_cookie()]})
    serialised = json.dumps(client.get(f"/api/audit/tasks/{task_id}/report").json(),
                            ensure_ascii=False)
    assert COOKIE_VALUE not in serialised
    assert COOKIE_NAME not in serialised

    events = client.get(f"/api/audit/tasks/{task_id}/events").json()
    assert COOKIE_VALUE not in json.dumps(events, ensure_ascii=False)
    assert COOKIE_NAME not in json.dumps(events, ensure_ascii=False)


def test_the_response_returns_the_cookie_once_and_says_no_store(client):
    task_id = _new_task(client)
    response = _import(client, task_id,
                       {"mode": "in_app_login", "cookies": [_partition_cookie()]})
    # The desktop needs the value to install it into the partition, so it is
    # returned exactly once and the response is marked uncacheable.
    assert response.json()["cookies"][0]["value"] == COOKIE_VALUE
    assert response.headers.get("cache-control") == "no-store"


# ---------------------------------------------------------------------------
# cookie-jar semantics are untouched
# ---------------------------------------------------------------------------

def test_cookie_jar_with_nothing_applicable_is_still_refused(client):
    """The empty-tolerant branch must not leak into the paste-a-jar mode."""
    task_id = _new_task(client)
    response = _import(client, task_id, {
        "mode": "cookie_jar", "consent": True,
        "cookies": [{"name": COOKIE_NAME, "value": COOKIE_VALUE, "domain": "example.com"}],
    })
    assert response.status_code == 400
    assert response.json()["detail"] == "no_cookie_applies_to_origin"
    # nothing was recorded, so the task has no session event at all
    assert _session(client, task_id)["state"] == "not_observed"


def test_cookie_jar_still_requires_a_list(client):
    task_id = _new_task(client)
    response = _import(client, task_id, {"mode": "cookie_jar", "consent": True})
    assert response.status_code == 400
    assert response.json()["detail"] == "cookies_missing"


def test_a_malformed_cookie_entry_is_rejected_for_both_modes(client):
    """Rejected by the schema or by the intake — either way, nothing is recorded."""
    task_id = _new_task(client)
    for mode in ("cookie_jar", "in_app_login"):
        response = _import(client, task_id, {"mode": mode, "consent": True,
                                             "cookies": "not-a-list"})
        assert response.status_code in (400, 422), mode
        assert _session(client, task_id)["state"] == "not_observed"


def test_origin_still_cannot_be_supplied_by_the_request(client):
    task_id = _new_task(client)
    for mode in ("cookie_jar", "in_app_login"):
        response = _import(client, task_id, {"mode": mode, "consent": True,
                                             "origin": "http://127.0.0.1:1",
                                             "cookies": [_partition_cookie()]})
        # `extra='forbid'` refuses it at the schema; the intake refuses it again
        # if it ever got through.  The invariant under test is that no session
        # was recorded for the task either way.
        assert response.status_code == 422, mode
        assert _session(client, task_id)["state"] == "not_observed"


# ---------------------------------------------------------------------------
# transitions back to an earlier state must still be recorded
# ---------------------------------------------------------------------------

def test_logging_out_again_is_recorded_not_deduplicated_against_history(client):
    """anonymous -> authenticated -> anonymous must end at anonymous.

    Deduplicating against *every* historical payload treats the final observation as
    a repeat of the first one and writes nothing, leaving the newest event saying
    `authenticated`. The report would then claim a session the user no longer has —
    exactly the thing the report is supposed to be trusted for.
    """
    task_id = _new_task(client)
    assert _import(client, task_id, {"mode": "in_app_login", "cookies": []}).status_code == 200
    assert _session(client, task_id)["session_role_class"] == "anonymous"
    assert _import(client, task_id, {"mode": "in_app_login",
                                     "cookies": [_partition_cookie()]}).status_code == 200
    assert _session(client, task_id)["session_role_class"] == "authenticated"
    cleared = _import(client, task_id, {"mode": "in_app_login", "cookies": []})
    assert cleared.status_code == 200
    assert _session(client, task_id)["session_role_class"] == "anonymous"


def test_repeating_the_same_observation_is_still_a_no_op(client):
    """Idempotency survives: only the *latest* payload is compared."""
    task_id = _new_task(client)
    first = _import(client, task_id, {"mode": "in_app_login",
                                      "cookies": [_partition_cookie()]})
    assert first.status_code == 200
    second = _import(client, task_id, {"mode": "in_app_login",
                                       "cookies": [_partition_cookie()]})
    assert second.status_code == 200
    assert _session(client, task_id)["session_role_class"] == "authenticated"
