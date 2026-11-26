"""Contract tests for the authenticated-session import layer.

These tests never touch a real browser profile and never read a real credential.
The Chrome-profile tests build a synthetic profile with a DPAPI-wrapped AES key
so the real decryption path is exercised without exposing user data.
"""
from __future__ import annotations

import base64
import json
import sqlite3
import sys
from pathlib import Path

import pytest

from app.task_session_import import (
    MAX_ORIGIN_COOKIES, MODES, SCHEMA, SessionImportError,
    canonical_origin, classify_auth_state, public_projection, redact_for_audit,
    validate_import,
)

ORIGIN = "https://app.example.test"


def cookie(name, value="v", domain="app.example.test", **extra):
    base = {"name": name, "value": value, "domain": domain, "path": "/"}
    base.update(extra)
    return base


# --------------------------------------------------------------------------- #
# origin handling
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("raw,expected", [
    ("https://app.example.test", "https://app.example.test"),
    ("https://app.example.test/", "https://app.example.test"),
    ("https://APP.example.test:443", "https://app.example.test"),
    ("http://127.0.0.1:8080", "http://127.0.0.1:8080"),
])
def test_origin_is_canonicalized(raw, expected):
    assert canonical_origin(raw) == expected


@pytest.mark.parametrize("raw", [
    "ftp://app.example.test", "https://app.example.test/path",
    "https://user:pw@app.example.test", "https://app.example.test/?q=1",
    "https://app.example.test/#f", "", None, "not-a-url",
])
def test_bad_origins_are_rejected(raw):
    with pytest.raises(SessionImportError):
        canonical_origin(raw)


# --------------------------------------------------------------------------- #
# in-app login (the default, zero credential exposure)
# --------------------------------------------------------------------------- #

def test_in_app_login_imports_nothing_and_says_so():
    material = validate_import({"mode": "in_app_login"}, origin=ORIGIN)
    assert material["mode"] == "in_app_login"
    assert material["cookies"] == []
    assert material["auth"]["auth_state"] == "not_observed"
    assert material["auth"]["session_role_class"] == "anonymous"
    assert "isolated browser partition" in material["auth"]["note"]


def test_in_app_login_can_report_back_what_the_task_partition_holds():
    """Declaring in-app login reads nothing; *observing* it may carry the partition.

    The old contract made ``in_app_login`` ignore supplied cookies outright.  That
    also made the recommended mode permanently unauthenticated: the user logs in
    inside the task partition, the browser is authenticated, and the model could
    never be told.  So a supplied list is now the observation of that partition.

    The safety property that mattered is unchanged and asserted here: selecting
    the mode still reads nothing from disk, origin scoping still applies, and no
    name or value is persisted.
    """
    declared = validate_import({"mode": "in_app_login"}, origin=ORIGIN)
    assert declared["cookies"] == []
    assert declared["auth"]["auth_state"] == "not_observed"

    observed = validate_import(
        {"mode": "in_app_login", "cookies": [cookie("session", "secret")]},
        origin=ORIGIN)
    assert [entry["name"] for entry in observed["cookies"]] == ["session"]
    assert observed["auth"]["auth_state"] == "observed"
    assert observed["auth"]["session_role_class"] == "authenticated"

    # a cookie for another host is scoped out, and an emptied partition is a
    # recorded fact rather than a refusal
    assert validate_import(
        {"mode": "in_app_login", "cookies": [cookie("sid", domain="elsewhere.test")]},
        origin=ORIGIN)["cookies"] == []
    assert validate_import({"mode": "in_app_login", "cookies": []},
                           origin=ORIGIN)["auth"]["auth_state"] == "not_observed"

    # the audit projection never carries the material
    audit = redact_for_audit(observed)
    assert audit["raw_cookie_persisted"] is False
    assert "secret" not in json.dumps(audit)


def test_in_app_login_does_not_read_a_browser_profile_even_if_asked():
    """The mode must not become a back door to the profile reader."""
    material = validate_import(
        {"mode": "in_app_login", "profile_handle": "chrome/does-not-matter"},
        origin=ORIGIN)
    assert material["cookies"] == []
    assert material["auth"]["auth_state"] == "not_observed"


# --------------------------------------------------------------------------- #
# cookie jar import
# --------------------------------------------------------------------------- #

def test_cookie_jar_keeps_only_origin_applicable_cookies():
    material = validate_import({"mode": "cookie_jar", "cookies": [
        cookie("session", domain="app.example.test"),
        cookie("sid", domain=".example.test"),
        cookie("other", domain="elsewhere.test"),
        cookie("broad", domain=".com"),
        cookie("suffix_trap", domain="evilapp.example.test"),
    ]}, origin=ORIGIN)
    names = {row["name"] for row in material["cookies"]}
    assert names == {"session", "sid"}
    assert material["auth"]["auth_state"] == "observed"


def test_a_parent_domain_cookie_is_multi_origin_scoped():
    material = validate_import({"mode": "cookie_jar", "cookies": [
        cookie("session", domain=".example.test"),
    ]}, origin=ORIGIN)
    assert material["auth"]["auth_scope_class"] == "multi_origin"


def test_single_origin_scope_when_all_cookies_are_exact_host():
    material = validate_import({"mode": "cookie_jar", "cookies": [
        cookie("session"), cookie("csrf"),
    ]}, origin=ORIGIN)
    assert material["auth"]["auth_scope_class"] == "single_origin"


def test_duplicate_cookies_are_deduplicated():
    material = validate_import({"mode": "cookie_jar", "cookies": [
        cookie("session", "a"), cookie("session", "b"),
    ]}, origin=ORIGIN)
    assert len(material["cookies"]) == 1


def test_no_applicable_cookie_is_rejected():
    with pytest.raises(SessionImportError) as error:
        validate_import({"mode": "cookie_jar", "cookies": [
            cookie("session", domain="elsewhere.test")]}, origin=ORIGIN)
    assert str(error.value) == "no_cookie_applies_to_origin"


def test_cookie_count_is_capped():
    with pytest.raises(SessionImportError) as error:
        validate_import({"mode": "cookie_jar", "cookies": [
            cookie(f"c{index}") for index in range(MAX_ORIGIN_COOKIES + 1)]},
            origin=ORIGIN)
    assert str(error.value) == "cookie_count_over_limit"


@pytest.mark.parametrize("payload", [
    {}, {"mode": "nope"}, {"mode": "cookie_jar"}, "not-a-mapping",
])
def test_invalid_import_requests_are_rejected(payload):
    with pytest.raises(SessionImportError):
        validate_import(payload, origin=ORIGIN)


# --------------------------------------------------------------------------- #
# auth classification
# --------------------------------------------------------------------------- #

def test_anonymous_when_no_cookie_applies():
    auth = classify_auth_state([], ORIGIN)
    assert auth["session_role_class"] == "anonymous"
    assert auth["auth_state"] == "not_observed"
    assert auth["cookie_count_bucket"] == "zero"


def test_session_cookie_classifies_as_authenticated():
    auth = classify_auth_state([cookie("PHPSESSID")], ORIGIN)
    assert auth["session_role_class"] == "authenticated"


def test_privilege_hint_classifies_as_privileged():
    auth = classify_auth_state([cookie("PHPSESSID"), cookie("admin_role")], ORIGIN)
    assert auth["session_role_class"] == "privileged"


def test_unrecognized_cookie_is_unknown_not_authenticated():
    auth = classify_auth_state([cookie("theme")], ORIGIN)
    assert auth["session_role_class"] == "unknown"
    assert auth["credential_class_present"] is True


def test_classification_is_labelled_as_a_heuristic():
    auth = classify_auth_state([cookie("PHPSESSID")], ORIGIN)
    assert auth["classification_basis"] == "cookie_name_shape_heuristic_v1"
    assert "not proof of privilege" in auth["note"]


@pytest.mark.parametrize("count,bucket", [(1, "one"), (5, "few"), (11, "many")])
def test_count_buckets(count, bucket):
    cookies = [cookie(f"c{index}") for index in range(count)]
    assert classify_auth_state(cookies, ORIGIN)["cookie_count_bucket"] == bucket


def test_secure_and_http_only_flags_are_summarized():
    auth = classify_auth_state(
        [cookie("session", secure=True, httpOnly=True)], ORIGIN)
    assert auth["secure_cookie_present"] is True
    assert auth["http_only_cookie_present"] is True


# --------------------------------------------------------------------------- #
# redaction
# --------------------------------------------------------------------------- #

def test_public_projection_refuses_raw_material():
    auth = classify_auth_state([cookie("session")], ORIGIN)
    for forbidden in ("cookies", "cookie_jar", "values", "names"):
        with pytest.raises(SessionImportError):
            public_projection({**auth, forbidden: ["x"]})


def test_audit_record_contains_no_cookie_name_or_value():
    material = validate_import({"mode": "cookie_jar", "cookies": [
        cookie("session", "super-secret-value")]}, origin=ORIGIN)
    record = redact_for_audit(material)
    serialized = json.dumps(record)
    assert "super-secret-value" not in serialized
    # No cookie name may survive: the record carries only counts and classes.
    assert "cookies" not in record
    assert "name" not in record and "value" not in record
    assert record["raw_cookie_persisted"] is False
    assert record["imported_cookie_count"] == 1
    assert record["schema"] == SCHEMA + ".audit"


def test_audit_record_is_json_serializable():
    material = validate_import({"mode": "in_app_login"}, origin=ORIGIN)
    json.dumps(redact_for_audit(material))


# --------------------------------------------------------------------------- #
# Chrome profile reader (synthetic profile; no real credential is touched)
# --------------------------------------------------------------------------- #

pytestmark_win = pytest.mark.skipif(
    sys.platform != "win32", reason="Chrome cookie decryption is Windows-specific")

CHROME_COOKIE_SCHEMA = """
CREATE TABLE cookies (
  host_key TEXT, name TEXT, value TEXT, encrypted_value BLOB,
  path TEXT, expires_utc INTEGER, is_secure INTEGER, is_httponly INTEGER,
  samesite INTEGER
)
"""


def _build_synthetic_profile(root: Path, entries) -> Path:
    """Create a Chrome-shaped profile whose cookies are really encrypted."""
    import win32crypt
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    profile = root / "Default"
    (profile / "Network").mkdir(parents=True)
    key = bytes(range(32))
    protected = win32crypt.CryptProtectData(key, None, None, None)
    (profile / "Local State").write_text(json.dumps({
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


@pytestmark_win
def test_profile_reader_requires_explicit_consent(tmp_path: Path):
    from app.chrome_profile_cookies import ProfileCookieError, read_origin_cookies
    with pytest.raises(ProfileCookieError) as error:
        read_origin_cookies(tmp_path, ORIGIN)
    assert str(error.value) == "consent_required"


@pytestmark_win
def test_profile_reader_rejects_missing_profile(tmp_path: Path):
    from app.chrome_profile_cookies import ProfileCookieError, read_origin_cookies
    with pytest.raises(ProfileCookieError) as error:
        read_origin_cookies(tmp_path / "nope", ORIGIN, consent=True)
    assert str(error.value) == "profile_not_found"


@pytestmark_win
def test_profile_reader_decrypts_only_origin_cookies(tmp_path: Path):
    from app.chrome_profile_cookies import public_summary, read_origin_cookies
    profile = _build_synthetic_profile(tmp_path, [
        {"domain": "app.example.test", "name": "session", "value": "abc"},
        {"domain": ".example.test", "name": "sid", "value": "def"},
        {"domain": "elsewhere.test", "name": "foreign", "value": "zzz"},
    ])
    result = read_origin_cookies(profile, ORIGIN, consent=True)
    names = {row["name"] for row in result["cookies"]}
    assert names == {"session", "sid"}
    assert result["decrypted_cookie_count"] == 2
    assert result["values_persisted"] is False
    assert result["auth"]["auth_state"] == "observed"

    summary = public_summary(result)
    serialized = json.dumps(summary)
    assert "abc" not in serialized and "def" not in serialized
    # No cookie array and no per-cookie field may appear at any depth.
    assert "cookies" not in summary
    assert "name" not in summary and "value" not in summary
    assert summary["values_persisted"] is False


@pytestmark_win
def test_profile_reader_reports_app_bound_encryption_instead_of_guessing(tmp_path: Path):
    from app.chrome_profile_cookies import (
        ProfileCookieError, read_origin_cookies,
    )
    import win32crypt

    profile = tmp_path / "Default"
    (profile / "Network").mkdir(parents=True)
    key = bytes(range(32))
    protected = win32crypt.CryptProtectData(key, None, None, None)
    (profile / "Local State").write_text(json.dumps({
        "os_crypt": {"encrypted_key": base64.b64encode(b"DPAPI" + protected).decode()},
    }), encoding="utf-8")
    connection = sqlite3.connect(profile / "Network" / "Cookies")
    connection.execute(CHROME_COOKIE_SCHEMA)
    connection.execute(
        "INSERT INTO cookies VALUES (?,?,?,?,?,?,?,?,?)",
        ("app.example.test", "session", "", b"v20" + b"x" * 40, "/",
         13_300_000_000_000_000, 1, 1, 1))
    connection.commit()
    connection.close()

    # The only cookie is v20, so nothing decrypts and the reader fails closed
    # rather than returning an empty-looking authenticated session.
    with pytest.raises(ProfileCookieError) as error:
        read_origin_cookies(profile, ORIGIN, consent=True)
    assert str(error.value) == "no_cookie_applies_to_origin"


@pytestmark_win
def test_profile_reader_never_returns_a_cookie_for_another_host(tmp_path: Path):
    from app.chrome_profile_cookies import ProfileCookieError, read_origin_cookies
    profile = _build_synthetic_profile(tmp_path, [
        {"domain": "elsewhere.test", "name": "foreign", "value": "zzz"},
    ])
    with pytest.raises(ProfileCookieError) as error:
        read_origin_cookies(profile, ORIGIN, consent=True)
    assert str(error.value) == "no_cookie_applies_to_origin"


@pytestmark_win
def test_chrome_expiry_is_converted_to_unix_seconds():
    from app.chrome_profile_cookies import _chrome_expiry
    # 1601-01-01 + 0 → None (already expired / unset)
    assert _chrome_expiry(0) is None
    assert _chrome_expiry(None) is None
    # 13_300_000_000_000_000 µs since 1601 → a positive unix timestamp
    value = _chrome_expiry(13_300_000_000_000_000)
    assert type(value) is int and value > 0
