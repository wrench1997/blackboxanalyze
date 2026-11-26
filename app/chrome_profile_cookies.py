"""Read origin-scoped cookies from an installed Chrome/Edge profile (Windows).

This exists so the user can say "I am already logged in over there" and let the
task's isolated browser inherit **only** the cookies for one exact origin.

Security posture
----------------
* Requires explicit ``consent=True`` from the caller. There is no implicit path.
* Reads Chrome's ``Local State`` master key, unwraps it with DPAPI (the user's own
  account), and AES-GCM decrypts cookie values **in memory only**.
* Copies the ``Cookies`` SQLite file to a temporary directory before reading,
  because Chrome keeps it locked; the copy is removed afterwards.
* Returns only cookies whose domain applies to the exact origin. Everything else
  is dropped, never carried.
* Never logs, prints or persists a cookie name or value. Callers must install the
  cookies into the task partition and discard them immediately.
* Chrome's newer app-bound encryption (``v20`` prefix) is not supported; the
  reader reports it and fails closed rather than guessing.
"""
from __future__ import annotations

import base64
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "bba-chrome-profile-cookies-v1"

CHROME_TIME_EPOCH_OFFSET_SECONDS = 11_644_473_600  # 1601-01-01 → 1970-01-01

_SAME_SITE = {-1: "unspecified", 0: "no_restriction", 1: "lax", 2: "strict"}


class ProfileCookieError(RuntimeError):
    """Raised with a stable, allowlisted code."""


def _fail(code: str) -> None:
    raise ProfileCookieError(code)


#: Windows `ERROR_SHARING_VIOLATION`.  A running Chromium holds the Cookies DB
#: with a share mode that denies even read access, so copying it fails with this
#: rather than an ordinary permission error.
_ERROR_SHARING_VIOLATION = 32


def _is_sharing_violation(error: OSError) -> bool:
    """Is the running browser holding this file?

    Measured on Windows 11 with Chrome 131 running: opening
    the profile's `Network/Cookies` file for read raises **PermissionError with
    winerror=5 (ACCESS_DENIED)**, not ERROR_SHARING_VIOLATION (32). Chrome opens the
    database with a share mode that denies read access outright, and Windows reports
    that as access-denied.

    Only checking for 32 meant the real cause fell through to
    `cookies_db_unreadable`, and the caller then reported `no_cookie_applies_to_origin`
    -- "this profile has no cookies for that site" -- for a file that was never read
    at all. That is the wrong answer in the most expensive way: the user goes looking
    for a login they think is missing when the fix is to close the browser.

    ACCESS_DENIED from an ACL would also land here. That is acceptable: both cases
    need the same first action (close the browser), and the message says so while
    naming the file, so an ACL problem is still diagnosable.
    """
    if getattr(error, "winerror", None) == _ERROR_SHARING_VIOLATION:
        return True
    return isinstance(error, PermissionError)


def _find_local_state(profile_dir: Path) -> Path:
    for candidate in (profile_dir / "Local State", profile_dir.parent / "Local State"):
        if candidate.is_file():
            return candidate
    _fail("local_state_missing")


def _find_cookies_db(profile_dir: Path) -> Path:
    for candidate in (profile_dir / "Network" / "Cookies", profile_dir / "Cookies"):
        if candidate.is_file():
            return candidate
    _fail("cookies_db_missing")


def _master_key(local_state: Path) -> bytes:
    import win32crypt

    try:
        state = json.loads(local_state.read_text(encoding="utf-8"))
        encoded = state["os_crypt"]["encrypted_key"]
        blob = base64.b64decode(encoded)
    except (OSError, KeyError, ValueError, TypeError):
        _fail("local_state_unreadable")
    if not blob.startswith(b"DPAPI"):
        _fail("local_state_key_not_dpapi")
    try:
        _description, key = win32crypt.CryptUnprotectData(blob[5:], None, None, None)
    except Exception:  # noqa: BLE001 - any DPAPI failure is the same refusal
        _fail("key_decrypt_failed")
    if len(key) != 32:
        _fail("key_length_unexpected")
    return key


def _decrypt_value(encrypted: bytes, key: bytes) -> tuple[str, str]:
    """Return ``(plaintext, prefix_class)`` or raise ``ProfileCookieError``."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    if not encrypted:
        return "", "empty"
    prefix = encrypted[:3]
    if prefix in (b"v10", b"v11"):
        try:
            plain = AESGCM(key).decrypt(encrypted[3:15], encrypted[15:], prefix)
        except Exception:  # noqa: BLE001
            _fail("cookie_decrypt_failed")
        return plain.decode("utf-8", errors="replace"), prefix.decode()
    if prefix == b"v20":
        _fail("app_bound_encryption_unsupported")
    # Legacy Chrome on Windows stored the whole value under DPAPI.
    import win32crypt

    try:
        _description, plain = win32crypt.CryptUnprotectData(encrypted, None, None, None)
    except Exception:  # noqa: BLE001
        _fail("cookie_decrypt_failed")
    return plain.decode("utf-8", errors="replace"), "dpapi_legacy"


def _chrome_expiry(expires_utc: Any) -> int | None:
    if type(expires_utc) is not int or expires_utc <= 0:
        return None
    seconds = expires_utc // 1_000_000 - CHROME_TIME_EPOCH_OFFSET_SECONDS
    return seconds if seconds > 0 else None


def _domain_applies(domain: str, host: str) -> bool:
    """True when a cookie for ``domain`` would be sent to ``host``.

    An exact host match always applies — including a single-label host such as
    ``localhost``, where the cookie is host-only and cannot reach anything else.
    A *parent-domain* match additionally requires the domain to contain a dot,
    so a bare public suffix (``.com``) cannot match every ``anything.com``.
    """
    domain = (domain or "").strip().lower().lstrip(".")
    if not domain:
        return False
    if host == domain:
        return True
    if "." not in domain:
        return False
    return host.endswith("." + domain)


def read_origin_cookies(profile_dir: str | Path, origin: str, *,
                        consent: bool = False) -> dict[str, Any]:
    """Extract cookies for exactly ``origin`` from an installed browser profile."""
    from app.task_session_import import canonical_origin, classify_auth_state

    if consent is not True:
        _fail("consent_required")
    exact_origin = canonical_origin(origin)
    from urllib.parse import urlsplit
    host = (urlsplit(exact_origin).hostname or "").lower()

    directory = Path(profile_dir)
    if not directory.is_dir():
        _fail("profile_not_found")

    local_state = _find_local_state(directory)
    cookies_db = _find_cookies_db(directory)
    key = _master_key(local_state)

    cookies: list[dict[str, Any]] = []
    skipped = 0
    prefixes: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="bba-chrome-cookies-") as temporary:
        # Chrome holds the DB open; read a copy and never touch the original.
        #
        # `shutil.copy2` copies metadata as well as bytes, and the metadata step asks for a
        # handle the running browser will not grant -- so a read-only copy failed with
        # ERROR_SHARING_VIOLATION even though the file itself is readable. Measured on this
        # machine with Chrome running: `open(path, 'rb').read(16)` succeeds and returns
        # b'SQLite format 3\x00', while copy2 raises. So copy the bytes, not the metadata.
        #
        # The fallback below still reports `cookies_db_locked_by_browser` when even a plain
        # read fails, because that is a real state (an exclusive lock, or a permissions
        # problem) and the user can act on it.
        copy = Path(temporary) / "Cookies"
        try:
            with open(cookies_db, "rb") as source, open(copy, "wb") as sink:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    sink.write(chunk)
        except OSError as error:
            if _is_sharing_violation(error):
                _fail("cookies_db_locked_by_browser")
            _fail("cookies_db_unreadable")
        try:
            connection = sqlite3.connect(f"file:{copy.as_posix()}?mode=ro", uri=True)
        except sqlite3.Error:
            _fail("cookies_db_unreadable")
        try:
            rows = connection.execute(
                "SELECT host_key, name, value, encrypted_value, path, expires_utc, "
                "is_secure, is_httponly, samesite FROM cookies").fetchall()
        except sqlite3.Error:
            _fail("cookies_schema_unexpected")
        finally:
            connection.close()

    for (host_key, name, value, encrypted_value, path, expires_utc,
            is_secure, is_httponly, samesite) in rows:
        if not _domain_applies(str(host_key or ""), host):
            continue
        plaintext = str(value or "")
        if not plaintext and encrypted_value:
            try:
                plaintext, prefix = _decrypt_value(bytes(encrypted_value), key)
            except ProfileCookieError as error:
                code = str(error)
                if code == "app_bound_encryption_unsupported":
                    prefixes.add("v20")
                skipped += 1
                continue
            prefixes.add(prefix)
        if not plaintext:
            skipped += 1
            continue
        cookies.append({
            "name": str(name),
            "value": plaintext,
            "domain": str(host_key),
            "path": str(path or "/"),
            "secure": bool(is_secure),
            "http_only": bool(is_httponly),
            "same_site": _SAME_SITE.get(samesite if type(samesite) is int else -1,
                                        "unspecified"),
            "expires": _chrome_expiry(expires_utc),
        })

    if not cookies:
        # 区分「这个 profile 里没有该站点的 cookie」和「有 cookie 但一条都解不开」。
        #
        # 实测：Chrome 131 里 kongfz 的 4 条 cookie 全是 v20（App-Bound），
        # 每条都抛 app_bound_encryption_unsupported 被 skip 掉，cookies 为空，
        # 于是这里报 no_cookie_applies_to_origin —— 用户去翻浏览器找登录，而真相是
        # 加密方式读不了，翻也白翻。两个错误码给的操作完全不同，不能混。
        if skipped and "v20" in prefixes:
            _fail("app_bound_encryption_unsupported")
        if skipped:
            _fail("cookie_decrypt_failed")
        _fail("no_cookie_applies_to_origin")

    return {
        "schema": SCHEMA,
        "origin": exact_origin,
        "profile_kind": "chromium_family",
        "cookies": cookies,
        "decrypted_cookie_count": len(cookies),
        "skipped_undecryptable_count": skipped,
        "unsupported_encryption_prefixes": sorted(prefixes & {"v20"}),
        "values_persisted": False,
        "auth": classify_auth_state(cookies, exact_origin),
    }


def public_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    """Counts and the abstract auth projection only — no names, no values."""
    return {
        "schema": SCHEMA + ".summary",
        "origin": result.get("origin"),
        "profile_kind": result.get("profile_kind"),
        "imported_cookie_count": int(result.get("decrypted_cookie_count") or 0),
        "skipped_undecryptable_count": int(result.get("skipped_undecryptable_count") or 0),
        "unsupported_encryption_prefixes": list(
            result.get("unsupported_encryption_prefixes") or []),
        "values_persisted": False,
        "auth": result.get("auth") or {},
    }
