"""API contract for task-scoped session import.

Two properties matter more than the happy path:

* a request cannot name a different origin than the task it is bound to, and
* the profile listing cannot disclose a filesystem path.

Both are asserted here against the real router, a real (temporary) SQLite store
and the real intake code.  No installed browser is read: the ``browser_profile``
cases use a synthetic profile, and the cookie-jar cases need no profile at all.
"""

from __future__ import annotations

import base64
import json
import sqlite3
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

CHROME_COOKIE_SCHEMA = """
CREATE TABLE cookies (
  host_key TEXT, name TEXT, value TEXT, encrypted_value BLOB,
  path TEXT, expires_utc INTEGER, is_secure INTEGER, is_httponly INTEGER,
  samesite INTEGER
)
"""


def _client(engine) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: AuditTaskStore(engine)
    return TestClient(app)


@pytest.fixture()
def engine():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    metadata.create_all(engine)
    try:
        yield engine
    finally:
        engine.dispose()


def _new_task(client: TestClient, *, lane: str = "website_only",
              target: str | None = FIXTURE) -> str:
    body: dict = {"lane_mode": lane}
    if target is not None:
        body["target_url"] = target
    response = client.post("/api/audit/tasks", json=body)
    assert response.status_code == 202, response.text
    return response.json()["id"]


def _synthetic_profile(local_appdata: Path, entries) -> None:
    """Build a real Chrome-shaped profile with real DPAPI + AES-GCM values."""
    import win32crypt
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    from app.browser_profile_directory import FAMILIES

    user_data = local_appdata / Path(FAMILIES["chrome"])
    profile = user_data / "Default"
    (profile / "Network").mkdir(parents=True)
    key = bytes(range(32))
    protected = win32crypt.CryptProtectData(key, None, None, None)
    (user_data / "Local State").write_text(json.dumps({
        "os_crypt": {"encrypted_key": base64.b64encode(b"DPAPI" + protected).decode()},
    }), encoding="utf-8")

    connection = sqlite3.connect(profile / "Network" / "Cookies")
    connection.execute(CHROME_COOKIE_SCHEMA)
    for entry in entries:
        nonce = b"0123456789ab"
        encrypted = b"v10" + nonce + AESGCM(key).encrypt(nonce, entry["value"].encode(),
                                                        b"v10")
        connection.execute(
            "INSERT INTO cookies VALUES (?,?,?,?,?,?,?,?,?)",
            (entry["domain"], entry["name"], "", encrypted, "/",
             13_300_000_000_000_000, 1, 1, 1))
    connection.commit()
    connection.close()


# --------------------------------------------------------------------------
# listing
# --------------------------------------------------------------------------

def test_profile_listing_is_path_free_and_uncached(engine, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    _synthetic_profile(tmp_path, [{"domain": "127.0.0.1", "name": "sid", "value": "v"}])

    client = _client(engine)
    response = client.get("/api/audit/tasks/session/profiles")

    assert response.status_code == 200
    assert response.headers.get("cache-control") == "no-store"
    payload = response.json()
    assert payload["path_disclosed"] is False
    assert payload["profiles"], "synthetic profile should be listed"
    text = response.text.casefold()
    assert "appdata" not in text
    assert "user data" not in text


# --------------------------------------------------------------------------
# import
# --------------------------------------------------------------------------

def test_in_app_login_is_accepted_and_reads_nothing(engine):
    client = _client(engine)
    task_id = _new_task(client)

    response = client.post(f"/api/audit/tasks/{task_id}/session/import",
                           json={"mode": "in_app_login"})

    assert response.status_code == 200, response.text
    assert response.headers.get("cache-control") == "no-store"
    payload = response.json()
    assert payload["origin"] == FIXTURE
    assert payload["cookies"] == []
    assert payload["audit"]["auth"]["auth_state"] == "not_observed"
    assert payload["audit"]["session_secret_persisted"] is False
    assert payload["audit"]["raw_cookie_persisted"] is False


def test_import_refuses_a_body_that_names_an_origin(engine):
    """The origin belongs to the task; the schema rejects an override outright."""
    client = _client(engine)
    task_id = _new_task(client)

    response = client.post(f"/api/audit/tasks/{task_id}/session/import",
                           json={"mode": "in_app_login",
                                 "origin": "http://127.0.0.1:18761"})
    assert response.status_code == 422, response.text


def test_consent_is_required_before_any_credential_is_read(engine, tmp_path,
                                                           monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    _synthetic_profile(tmp_path, [{"domain": "127.0.0.1", "name": "sid", "value": "v"}])
    client = _client(engine)
    task_id = _new_task(client)

    response = client.post(f"/api/audit/tasks/{task_id}/session/import",
                           json={"mode": "browser_profile",
                                 "profile_handle": "0" * 16})
    assert response.status_code == 400
    assert response.json()["detail"] == "consent_required"


def test_unknown_profile_handle_is_refused_with_a_stable_code(engine):
    client = _client(engine)
    task_id = _new_task(client)

    response = client.post(f"/api/audit/tasks/{task_id}/session/import",
                           json={"mode": "browser_profile", "consent": True,
                                 "profile_handle": "f" * 16})
    assert response.status_code == 400
    assert response.json()["detail"] == "unknown_profile_handle"


def test_browser_profile_import_returns_only_the_task_origin_cookies(
        engine, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    _synthetic_profile(tmp_path, [
        {"domain": "127.0.0.1", "name": "sid", "value": "local-secret"},
        {"domain": "elsewhere.test", "name": "foreign", "value": "foreign-secret"},
    ])
    client = _client(engine)
    task_id = _new_task(client)

    listing = client.get("/api/audit/tasks/session/profiles").json()
    importable = [row for row in listing["profiles"] if row["importable"]]
    assert importable, "synthetic profile should be importable"

    response = client.post(f"/api/audit/tasks/{task_id}/session/import",
                           json={"mode": "browser_profile", "consent": True,
                                 "profile_handle": importable[0]["handle"]})
    assert response.status_code == 200, response.text
    payload = response.json()

    assert {cookie["name"] for cookie in payload["cookies"]} == {"sid"}
    assert "foreign-secret" not in response.text
    assert payload["audit"]["imported_cookie_count"] == 1
    assert payload["audit"]["origin"] == FIXTURE


def test_cookie_jar_import_scopes_and_dedups(engine):
    client = _client(engine)
    task_id = _new_task(client)

    response = client.post(f"/api/audit/tasks/{task_id}/session/import",
                           json={"mode": "cookie_jar", "consent": True,
                                 "cookies": [
                                     {"name": "a", "value": "1", "domain": "127.0.0.1"},
                                     {"name": "a", "value": "1", "domain": "127.0.0.1"},
                                     {"name": "b", "value": "2", "domain": "evil.test"},
                                 ]})
    assert response.status_code == 200, response.text
    assert [cookie["name"] for cookie in response.json()["cookies"]] == ["a"]


def test_cookie_jar_with_nothing_applicable_fails_closed(engine):
    client = _client(engine)
    task_id = _new_task(client)

    response = client.post(f"/api/audit/tasks/{task_id}/session/import",
                           json={"mode": "cookie_jar", "consent": True,
                                 "cookies": [{"name": "b", "value": "2",
                                              "domain": "evil.test"}]})
    assert response.status_code == 400
    assert response.json()["detail"] == "no_cookie_applies_to_origin"


def test_source_only_task_has_no_session_lane(engine):
    client = _client(engine)
    task_id = _new_task(client, lane="source_only", target=None)

    response = client.post(f"/api/audit/tasks/{task_id}/session/import",
                           json={"mode": "in_app_login"})
    assert response.status_code == 409
    assert response.json()["detail"] == "source_only_task_has_no_session"


def test_unknown_task_is_not_found(engine):
    client = _client(engine)
    response = client.post("/api/audit/tasks/00000000-0000-4000-8000-000000000000/session/import",
                           json={"mode": "in_app_login"})
    assert response.status_code == 404
