"""The observed login state must reach the model, abstractly and honestly.

Two failures this pins down:

* the session used to reach DeepSeek only through a page-capture successor, so a
  task with a session but no capture looked exactly like a task nobody had looked
  at (the model answered "I see no session");
* an "authenticated" token on its own invites the model to treat a login as
  permission to probe, or worse as evidence of a vulnerability.

So the projection is asserted on content, not just presence: the state must be
distinguishable, cookie material must be absent, and the claim boundary must
travel with every state.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.audit_task_store import AuditTaskStore, metadata  # noqa: E402
from app.deepseek_task_chat import (  # noqa: E402
    _SESSION_CLAIM_BOUNDARY, build_task_context, project_session_state)
from app.task_session_intake import audit_record, intake  # noqa: E402

COOKIE_VALUE = "value-that-must-never-reach-the-model"
COOKIE_NAME = "sid"


@pytest.fixture()
def store():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    metadata.create_all(engine)
    try:
        yield AuditTaskStore(engine)
    finally:
        engine.dispose()


def _task(store) -> dict:
    return store.create("http://127.0.0.1:19793/", max_actions=5, lane_mode="website_only")


def _cookie(**overrides) -> dict:
    cookie = {"name": COOKIE_NAME, "value": COOKIE_VALUE, "domain": "127.0.0.1",
              "path": "/", "secure": False, "httpOnly": True, "sameSite": "Lax",
              "expires": time.time() + 3600}
    cookie.update(overrides)
    return cookie


def _observe(store, task_id, cookies) -> dict:
    material = intake(request={"mode": "in_app_login", "consent": True,
                              "cookies": cookies},
                      origin="http://127.0.0.1:19793", lane="website_only")
    store.record_session_import(task_id, audit_record(material))
    return build_task_context(store, store.get(task_id))["session"]


def test_absent_observation_is_not_observed_and_forbids_assumptions():
    session = project_session_state(None)
    assert session["state"] == "not_observed"
    # "nobody looked" must not be read as "the browser is anonymous".
    assert "Do not assume" in session["note"]
    assert session["claim_boundary"] == _SESSION_CLAIM_BOUNDARY


def test_authenticated_session_is_visible_in_the_context_deepseek_reads(store):
    task = _task(store)
    session = _observe(store, task["id"], [_cookie()])
    assert session["state"] == "observed_authenticated"
    assert session["session_role_class"] == "authenticated"
    assert session["imported_cookie_count"] == 1
    # The HttpOnly fact is useful and abstract; the cookie itself is not.
    assert session["http_only_cookie_present"] is True
    assert session["classification_basis"] == "cookie_name_shape_heuristic_v1"


def test_empty_partition_is_observed_anonymous_not_not_observed(store):
    task = _task(store)
    session = _observe(store, task["id"], [])
    # Two different facts, kept apart: the task-level state records that an
    # observation happened (`observed_unauthenticated`), while the auth axis records
    # that no authentication material was seen (`auth_state=not_observed`). Reading
    # only one of them would either hide the look or invent a session.
    assert session["state"] == "observed_unauthenticated"
    assert session["auth_state"] == "not_observed"
    assert session["session_role_class"] == "anonymous"
    assert session["imported_cookie_count"] == 0


def test_cookie_name_and_value_never_reach_the_model_context(store):
    task = _task(store)
    _observe(store, task["id"], [_cookie()])
    blob = json.dumps(build_task_context(store, store.get(task["id"])), ensure_ascii=False)
    assert COOKIE_VALUE not in blob
    assert COOKIE_NAME not in blob


def test_claim_boundary_travels_with_every_state():
    assert project_session_state(None)["claim_boundary"] == _SESSION_CLAIM_BOUNDARY
    observed = project_session_state({"mode": "in_app_login", "imported_cookie_count": 1,
                                      "auth": {"auth_state": "observed",
                                               "session_role_class": "authenticated"}})
    assert observed["claim_boundary"] == _SESSION_CLAIM_BOUNDARY
    assert "not evidence of a vulnerability" in observed["claim_boundary"]


def test_unexpected_auth_fields_are_not_forwarded():
    """Only the whitelisted abstracts travel; a future field cannot leak by default."""
    session = project_session_state({
        "mode": "cookie_jar", "imported_cookie_count": 2,
        "auth": {"auth_state": "observed", "session_role_class": "authenticated",
                 "cookie_names": ["sid", "csrf"], "raw": "secret"}})
    assert "cookie_names" not in session
    assert "raw" not in session
    assert session["mode"] == "cookie_jar"


def test_logging_out_is_reflected_in_the_context(store):
    task = _task(store)
    assert _observe(store, task["id"], [_cookie()])["state"] == "observed_authenticated"
    # Clearing the partition must downgrade the state the model sees, otherwise the
    # model would keep believing in a session the user no longer has.
    assert _observe(store, task["id"], [])["state"] == "observed_unauthenticated"
