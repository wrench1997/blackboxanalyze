"""Contract tests for the task-scoped session intake.

The point of this file is to make the two rules that are easy to get wrong
un-gettable-wrong:

* the origin must come from the task, so a request that mentions an origin is
  refused outright;
* nothing that could carry a secret leaves the intake except the abstract auth
  projection.

The synthetic profile used here is a real Chrome-shaped profile with a real
DPAPI-wrapped master key and real AES-GCM cookie values, so the decrypt path is
exercised rather than mocked.  It is built in a temp directory; no installed
browser is read.
"""

from __future__ import annotations

import base64
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ORIGIN = "https://app.example.test"

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="DPAPI is Windows-only")

CHROME_COOKIE_SCHEMA = """
CREATE TABLE cookies (
  host_key TEXT, name TEXT, value TEXT, encrypted_value BLOB,
  path TEXT, expires_utc INTEGER, is_secure INTEGER, is_httponly INTEGER,
  samesite INTEGER
)
"""


def _user_data_root(root: Path, family: str = "chrome") -> Path:
    """The layout directory discovery walks, taken from the module's own table."""
    from app.browser_profile_directory import FAMILIES

    return root / Path(FAMILIES[family])


def _build_synthetic_profile(root: Path, entries, *, family: str = "chrome",
                             label: str = "Default") -> Path:
    """Create the real ``<root>/<vendor/product>/User Data/<label>`` layout.

    The relative path comes from the module's own table, so the fixture cannot
    drift from the layout the discovery code actually walks.
    """
    import win32crypt
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    user_data = _user_data_root(root, family)
    profile = user_data / label
    (profile / "Network").mkdir(parents=True)
    key = bytes(range(32))
    protected = win32crypt.CryptProtectData(key, None, None, None)
    (user_data / "Local State").write_text(json.dumps({
        "os_crypt": {"encrypted_key": base64.b64encode(b"DPAPI" + protected).decode()},
    }), encoding="utf-8")

    connection = sqlite3.connect(profile / "Network" / "Cookies")
    connection.execute(CHROME_COOKIE_SCHEMA)
    for entry in entries:
        plaintext = entry["value"].encode()
        nonce = b"0123456789ab"
        encrypted = b"v10" + nonce + AESGCM(key).encrypt(nonce, plaintext, b"v10")
        connection.execute(
            "INSERT INTO cookies VALUES (?,?,?,?,?,?,?,?,?)",
            (entry["domain"], entry["name"], "", encrypted, "/",
             13_300_000_000_000_000, 1, 1, 1))
    connection.commit()
    connection.close()
    return profile


@pytest.fixture()
def fake_localappdata(tmp_path, monkeypatch):
    """Point the directory at a temp LOCALAPPDATA so discovery is deterministic."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    return tmp_path


# --------------------------------------------------------------------------
# profile directory
# --------------------------------------------------------------------------

def test_profile_handle_is_deterministic_and_carries_no_path():
    from app.browser_profile_directory import profile_handle

    first = profile_handle("chrome", "Default")
    second = profile_handle("chrome", "Default")
    assert first == second
    assert len(first) == 16
    assert first != profile_handle("edge", "Default")
    assert "appdata" not in first.casefold()


def test_profile_handle_rejects_unknown_family_and_label():
    from app.browser_profile_directory import profile_handle

    with pytest.raises(Exception) as family:
        profile_handle("netscape", "Default")
    assert "unsupported_browser_family" in str(family.value)
    with pytest.raises(Exception) as label:
        profile_handle("chrome", "Profile 99")
    assert "unsupported_profile_label" in str(label.value)


def test_resolve_profile_refuses_unknown_handle_and_returns_no_path():
    from app.browser_profile_directory import resolve_profile

    resolved = resolve_profile(
        __import__("app.browser_profile_directory", fromlist=["x"]).profile_handle(
            "edge", "Profile 2"))
    assert resolved == {"family": "edge", "label": "Profile 2"}
    assert all("\\" not in value and "/" not in value for value in resolved.values())

    with pytest.raises(Exception) as error:
        resolve_profile("0" * 16)
    assert "unknown_profile_handle" in str(error.value)


def test_listing_never_discloses_a_path(fake_localappdata):
    from app.browser_profile_directory import list_profiles
    from app.task_session_intake import profiles_payload

    _build_synthetic_profile(fake_localappdata, [
        {"domain": "app.example.test", "name": "session", "value": "abc"},
    ])
    listing = list_profiles()
    assert listing["profiles"], "synthetic profile should be discovered"

    text = json.dumps(listing).casefold()
    assert "appdata" not in text
    assert "user data" not in text
    assert ":\\" not in text
    assert listing["path_disclosed"] is False

    # the outward payload must also survive the explicit leak check
    profiles_payload()


def test_internal_profiles_are_not_offered(fake_localappdata):
    from app.browser_profile_directory import list_profiles

    _build_synthetic_profile(fake_localappdata, [
        {"domain": "app.example.test", "name": "session", "value": "abc"},
    ])
    # System Profile exists on disk but must never become a user choice
    (_user_data_root(fake_localappdata) / "System Profile").mkdir()

    listing = list_profiles()
    labels = {row["label"] for row in listing["profiles"]}
    assert "System Profile" not in labels

    with_internal = list_profiles(include_internal=True)
    internal = [row for row in with_internal["profiles"] if row["label"] == "System Profile"]
    assert internal and internal[0]["importable"] is False
    assert internal[0]["unavailable_reason"] == "internal_profile"

    # a handle exists for it (the listing needs one) but the path resolver
    # refuses, which is what actually stops an import from targeting it
    from app.browser_profile_directory import profile_path, resolve_profile

    assert resolve_profile(internal[0]["handle"]) == {"family": "chrome",
                                                     "label": "System Profile"}
    with pytest.raises(Exception) as refusal:
        profile_path("chrome", "System Profile")
    assert "internal_profile_not_importable" in str(refusal.value)


def test_profile_without_cookie_db_is_listed_but_not_importable(fake_localappdata):
    from app.browser_profile_directory import list_profiles

    bare = _user_data_root(fake_localappdata) / "Profile 3"
    bare.mkdir(parents=True)
    (_user_data_root(fake_localappdata) / "Local State").write_text(
        json.dumps({"os_crypt": {"encrypted_key": "x"}}), encoding="utf-8")
    listing = list_profiles()
    row = next(r for r in listing["profiles"] if r["label"] == "Profile 3")
    assert row["importable"] is False
    assert row["unavailable_reason"] == "cookies_db_missing"


def test_assert_no_path_leak_catches_an_absolute_path():
    from app.browser_profile_directory import assert_no_path_leak

    assert_no_path_leak({"family": "chrome", "label": "Default"})
    with pytest.raises(Exception) as error:
        assert_no_path_leak({"profile_dir": r"C:\Users\someone\AppData\Local\x"})
    assert "path_leak" in str(error.value) or "absolute_path" in str(error.value)


def test_cookie_domain_scoping_matches_host_only_and_parent_domains():
    """The same rule the Electron installer enforces, asserted on the Python side.

    A bare public suffix must never match, and a single-label host must still
    work as an exact match — otherwise a future ``localhost`` lab would silently
    lose its session.
    """
    from app.chrome_profile_cookies import _domain_applies as reader_rule
    from app.task_session_import import _domain_applies as intake_rule

    for rule in (reader_rule, intake_rule):
        assert rule("127.0.0.1", "127.0.0.1") is True
        assert rule(".example.test", "app.example.test") is True
        assert rule("example.test", "app.example.test") is True
        assert rule("evil.test", "app.example.test") is False
        assert rule(".com", "anything.com") is False
        assert rule("example.test", "notexample.test") is False
        assert rule("localhost", "localhost") is True
        assert rule("localhost", "app.localhost") is False
        assert rule("", "app.example.test") is False


def test_a_browser_locked_cookie_db_reports_an_actionable_code(fake_localappdata,
                                                              monkeypatch):
    """A running Chromium locks its Cookies DB with a share mode that denies even
    read access. That is a *recoverable* state the user causes by leaving the
    browser open, so it must not be reported as a generic unreadable database.
    """
    import shutil

    import app.chrome_profile_cookies as reader

    _build_synthetic_profile(fake_localappdata, [
        {"domain": "app.example.test", "name": "session", "value": "v"},
    ])
    from app.browser_profile_directory import profile_path

    locked = OSError(13, "sharing violation")
    locked.winerror = 32          # ERROR_SHARING_VIOLATION

    def refuse(_source, _destination):
        raise locked

    monkeypatch.setattr(shutil, "copy2", refuse)
    with pytest.raises(reader.ProfileCookieError) as error:
        reader.read_origin_cookies(profile_path("chrome", "Default"), ORIGIN,
                                   consent=True)
    assert str(error.value) == "cookies_db_locked_by_browser"


def test_an_ordinary_permission_error_stays_a_generic_unreadable(fake_localappdata,
                                                                monkeypatch):
    """ACCESS_DENIED must not be mislabelled as "close your browser"."""
    import shutil

    import app.chrome_profile_cookies as reader

    _build_synthetic_profile(fake_localappdata, [
        {"domain": "app.example.test", "name": "session", "value": "v"},
    ])
    from app.browser_profile_directory import profile_path

    denied = OSError(13, "access denied")
    denied.winerror = 5           # ERROR_ACCESS_DENIED

    def refuse(_source, _destination):
        raise denied

    monkeypatch.setattr(shutil, "copy2", refuse)
    with pytest.raises(reader.ProfileCookieError) as error:
        reader.read_origin_cookies(profile_path("chrome", "Default"), ORIGIN,
                                   consent=True)
    assert str(error.value) == "cookies_db_unreadable"


def test_the_locked_code_is_allowlisted_by_the_api_layer():
    from app.task_session_intake import FAILURE_CODES

    assert "cookies_db_locked_by_browser" in FAILURE_CODES


# --------------------------------------------------------------------------
# intake: origin ownership and consent
# --------------------------------------------------------------------------

def test_request_may_not_supply_an_origin():
    """Origin is a property of the task; a request that names one is refused."""
    from app.task_session_intake import validate_request

    for key in ("origin", "target_origin", "url", "host", "domain"):
        with pytest.raises(Exception) as error:
            validate_request({"mode": "in_app_login", key: "https://elsewhere.test"})
        assert "origin_must_come_from_task" in str(error.value)


def test_consent_is_required_for_modes_that_read_credentials():
    from app.task_session_intake import validate_request

    for mode in ("cookie_jar", "browser_profile"):
        with pytest.raises(Exception) as missing:
            validate_request({"mode": mode, "profile_handle": "a" * 16, "cookies": []})
        assert "consent_required" in str(missing.value)

        with pytest.raises(Exception) as falsy:
            validate_request({"mode": mode, "consent": "yes", "profile_handle": "a" * 16,
                              "cookies": []})
        assert "consent_required" in str(falsy.value)


def test_in_app_login_needs_no_consent_and_reads_nothing():
    from app.task_session_intake import intake

    material = intake(request={"mode": "in_app_login"}, origin=ORIGIN, lane="website_only")
    assert material["cookies"] == []
    assert material["auth"]["auth_state"] == "not_observed"
    assert material["auth"]["session_role_class"] == "anonymous"
    assert "No credential was read" in material["auth"]["note"] or \
        "reads nothing" in material["source"]["note"]


def test_source_only_task_refuses_a_session():
    from app.task_session_intake import intake

    with pytest.raises(Exception) as error:
        intake(request={"mode": "in_app_login"}, origin=ORIGIN, lane="source_only")
    assert "source_only_task_has_no_session" in str(error.value)


def test_invalid_mode_and_payload_are_refused():
    from app.task_session_intake import validate_request

    with pytest.raises(Exception) as bad_mode:
        validate_request({"mode": "steal_everything"})
    assert "invalid_import_mode" in str(bad_mode.value)

    with pytest.raises(Exception) as bad_payload:
        validate_request([1, 2, 3])
    assert "invalid_payload" in str(bad_payload.value)


# --------------------------------------------------------------------------
# intake: real decrypt path
# --------------------------------------------------------------------------

def test_browser_profile_intake_scopes_to_the_task_origin(fake_localappdata):
    from app.task_session_intake import audit_record, intake

    _build_synthetic_profile(fake_localappdata, [
        {"domain": "app.example.test", "name": "session", "value": "secret-a"},
        {"domain": ".example.test", "name": "sid", "value": "secret-b"},
        {"domain": "elsewhere.test", "name": "foreign", "value": "secret-c"},
    ])

    from app.browser_profile_directory import list_profiles
    handle = next(r["handle"] for r in list_profiles()["profiles"] if r["importable"])

    material = intake(request={"mode": "browser_profile", "consent": True,
                                "profile_handle": handle},
                      origin=ORIGIN, lane="website_only")

    names = {cookie["name"] for cookie in material["cookies"]}
    assert names == {"session", "sid"}, "cookies for another host must be dropped"
    assert material["origin"] == ORIGIN
    assert material["source"]["path_disclosed"] is False

    audit = audit_record(material)
    blob = json.dumps(audit)
    assert "secret-a" not in blob and "secret-b" not in blob and "secret-c" not in blob

    # the source record must not carry the raw material back out.  Checking for
    # the literal name "session" would be a false positive: the schema string
    # itself contains "task-session-intake".
    assert not ({"cookies", "values", "names"} & set(audit["source"]))
    assert "cookies" not in audit
    assert audit["imported_cookie_count"] == 2
    assert audit["raw_cookie_persisted"] is False
    assert audit["session_secret_persisted"] is False
    assert audit["auth"]["auth_state"] == "observed"
    assert "not evidence of a vulnerability" in audit["claim_boundary"]


def test_profile_intake_refuses_a_handle_that_does_not_exist(fake_localappdata):
    from app.task_session_intake import intake

    with pytest.raises(Exception) as error:
        intake(request={"mode": "browser_profile", "consent": True,
                        "profile_handle": "f" * 16},
               origin=ORIGIN, lane="website_only")
    assert "unknown_profile_handle" in str(error.value)


def test_cookie_jar_intake_drops_foreign_domains_and_dedups():
    from app.task_session_intake import intake

    material = intake(request={
        "mode": "cookie_jar", "consent": True,
        "cookies": [
            {"name": "a", "value": "1", "domain": "app.example.test"},
            {"name": "a", "value": "1", "domain": "app.example.test"},   # duplicate
            {"name": "b", "value": "2", "domain": ".example.test"},
            {"name": "c", "value": "3", "domain": "evil.test"},
            {"name": "d", "value": "4", "domain": ".com"},               # bare suffix
        ],
    }, origin=ORIGIN, lane="website_only")

    assert [cookie["name"] for cookie in material["cookies"]] == ["a", "b"]


def test_cookie_jar_with_nothing_applicable_fails_closed():
    from app.task_session_intake import intake

    with pytest.raises(Exception) as error:
        intake(request={"mode": "cookie_jar", "consent": True,
                        "cookies": [{"name": "c", "value": "3", "domain": "evil.test"}]},
               origin=ORIGIN, lane="website_only")
    assert "no_cookie_applies_to_origin" in str(error.value)


def test_audit_record_redacts_raw_material_and_requires_a_valid_projection():
    """``audit_record`` takes raw material on purpose — its *output* must be safe.

    ``redact_for_audit`` needs the cookies in order to count them, so refusing
    raw input here would be the wrong contract.  What must hold is that nothing
    secret survives, and that a material whose ``auth`` is not a real
    projection is refused rather than passed through.
    """
    from app.task_session_intake import audit_record

    material = {
        "origin": ORIGIN, "mode": "cookie_jar", "lane": "website_only",
        "auth": __import__("app.task_session_import", fromlist=["x"]).classify_auth_state(
            [{"name": "session", "value": "v", "domain": "app.example.test"}], ORIGIN),
        "cookies": [{"name": "session", "value": "super-secret-value"}],
        "source": {"schema": "x", "mode": "cookie_jar"},
    }
    record = audit_record(material)
    assert record["imported_cookie_count"] == 1
    assert "super-secret-value" not in json.dumps(record)
    assert "session" not in json.dumps(record["source"])
    assert record["raw_cookie_persisted"] is False

    broken = dict(material)
    broken["auth"] = {"auth_state": "observed"}   # not a real projection
    with pytest.raises(Exception):
        audit_record(broken)
