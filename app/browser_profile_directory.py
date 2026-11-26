"""Discover installed Chromium-family browser profiles, without exposing paths.

Why this module exists
----------------------
The desktop must let a user say "I am already logged in over there" and have the
task's isolated browser inherit **only** the cookies for the task's exact
origin.  Two things have to be true for that to be safe:

* the window/renderer never learns a filesystem path, because a path is a
  capability hint and there is no product reason to hand it out;
* the identity the UI holds must be stable enough to be selected again, but
  must not be a reversible encoding of the path.

So a profile is identified by ``(family, label)`` — the same pair a user
recognises from Chrome's own profile picker — and the handle handed outward is
``sha256("bba-profile-v1|family|label")`` truncated to 16 hex characters.  It is
deterministic (a restart keeps the same handle) and it carries no path
information beyond what the label already says.

Nothing here opens the cookie database, reads the master key, or inspects a
cookie name or value.  Reading cookies is
:mod:`app.chrome_profile_cookies`, and it requires explicit consent plus a
resolved path — which only this module can produce.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "bba-browser-profile-directory-v1"

#: vendor/product relative to %LOCALAPPDATA%, already including ``User Data``.
#:
#: The ``User Data`` level is load-bearing: an earlier probe omitted it and
#: reported zero profiles on a machine that has two.
FAMILIES: dict[str, str] = {
    "chrome": "Google/Chrome/User Data",
    "chrome_beta": "Google/Chrome Beta/User Data",
    "chrome_dev": "Google/Chrome Dev/User Data",
    "edge": "Microsoft/Edge/User Data",
    "brave": "BraveSoftware/Brave-Browser/User Data",
    "chromium": "Chromium/User Data",
}

FAMILY_LABELS = {
    "chrome": "Google Chrome",
    "chrome_beta": "Google Chrome Beta",
    "chrome_dev": "Google Chrome Dev",
    "edge": "Microsoft Edge",
    "brave": "Brave",
    "chromium": "Chromium",
}

#: Chromium's own internal profiles.  They exist on disk but are not a user's
#: logged-in browsing profile, so they are never offered for import.
INTERNAL_LABELS = frozenset({"System Profile", "Guest Profile"})

#: Labels Chromium actually uses, so a stray directory cannot become a choice.
KNOWN_LABELS = ("Default",) + tuple(f"Profile {i}" for i in range(1, 31))

_HANDLE_PREFIX = "bba-profile-v1"


class ProfileDirectoryError(RuntimeError):
    """Raised with a stable, allowlisted code."""


def _fail(code: str) -> None:
    raise ProfileDirectoryError(code)


def profile_handle(family: str, label: str) -> str:
    """Stable, path-free handle for one profile.

    Internal labels are accepted here because they are real Chromium profile
    folders and the listing needs a handle for them; what must not happen is
    *importing* one, and :func:`profile_path` enforces that.
    """
    if family not in FAMILIES:
        _fail("unsupported_browser_family")
    if label not in KNOWN_LABELS and label not in INTERNAL_LABELS:
        _fail("unsupported_profile_label")
    digest = hashlib.sha256(f"{_HANDLE_PREFIX}|{family}|{label}".encode("utf-8"))
    return digest.hexdigest()[:16]


def _local_appdata() -> Path | None:
    raw = os.environ.get("LOCALAPPDATA") or ""
    return Path(raw) if raw else None


def _user_data_root(family: str) -> Path | None:
    if family not in FAMILIES:
        return None
    local = _local_appdata()
    if local is None:
        return None
    return local / FAMILIES[family]


def _cookies_db(profile_dir: Path) -> Path | None:
    for candidate in (profile_dir / "Network" / "Cookies", profile_dir / "Cookies"):
        if candidate.is_file():
            return candidate
    return None


def _has_dpapi_master_key(user_data_root: Path) -> bool:
    """True when ``Local State`` declares an ``os_crypt.encrypted_key``.

    Only the field's presence is checked; the key itself is never read here.
    """
    import json

    local_state = user_data_root / "Local State"
    if not local_state.is_file():
        return False
    try:
        state = json.loads(local_state.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return "encrypted_key" in (state.get("os_crypt") or {})


def _size_bucket(size: int | None) -> str:
    if size is None:
        return "absent"
    if size == 0:
        return "empty"
    if size < 64 * 1024:
        return "tiny"
    if size < 1024 * 1024:
        return "small"
    return "large"


def _age_bucket(mtime: float | None) -> str:
    if not mtime:
        return "unknown"
    import time

    days = (time.time() - mtime) / 86400.0
    if days < 1:
        return "today"
    if days < 7:
        return "this_week"
    if days < 30:
        return "this_month"
    if days < 180:
        return "this_half_year"
    return "older"


def list_profiles(*, include_internal: bool = False) -> dict[str, Any]:
    """Enumerate selectable profiles as abstraction-only records.

    Returns no filesystem path.  A record is only offered for import when it has
    both a cookie database and a DPAPI-wrapped master key, because without
    either the import would fail anyway and saying so moves the failure earlier.
    """
    records: list[dict[str, Any]] = []
    absent: list[str] = []
    dpapi_cache: dict[str, bool] = {}

    for family in FAMILIES:
        root = _user_data_root(family)
        if root is None or not root.is_dir():
            absent.append(family)
            continue
        if family not in dpapi_cache:
            dpapi_cache[family] = _has_dpapi_master_key(root)

        for label in KNOWN_LABELS + tuple(sorted(INTERNAL_LABELS)):
            profile_dir = root / label
            if not profile_dir.is_dir():
                continue
            internal = label in INTERNAL_LABELS
            if internal and not include_internal:
                continue
            cookies = _cookies_db(profile_dir)
            cookies_size = cookies.stat().st_size if cookies else None
            importable = bool(cookies) and dpapi_cache[family] and not internal
            records.append({
                "schema": SCHEMA + ".profile",
                "handle": profile_handle(family, label),
                "family": family,
                "family_label": FAMILY_LABELS[family],
                "label": label,
                "display_name": f"{FAMILY_LABELS[family]} · {label}",
                "internal_profile": internal,
                "importable": importable,
                "cookies_db_present": bool(cookies),
                "cookies_size_bucket": _size_bucket(cookies_size),
                "cookies_last_write": _age_bucket(
                    cookies.stat().st_mtime if cookies else None),
                "dpapi_master_key_present": dpapi_cache[family],
                "unavailable_reason": (
                    None if importable else
                    "internal_profile" if internal else
                    "cookies_db_missing" if not cookies else
                    "dpapi_master_key_missing"),
                "path_disclosed": False,
            })

    records.sort(key=lambda row: (not row["importable"], row["family"], row["label"]))
    return {
        "schema": SCHEMA,
        "profiles": records,
        "family_absent": sorted(absent),
        "importable_count": sum(1 for row in records if row["importable"]),
        "path_disclosed": False,
        "note": (
            "Handles are sha256(family|label) truncated: deterministic, and they "
            "carry no filesystem path. No cookie database was opened."
        ),
    }


def resolve_profile(handle: Any) -> dict[str, str]:
    """Map a handle back to ``{family, label}`` without ever returning a path.

    Raises when the handle matches nothing, so a caller cannot smuggle an
    arbitrary path through this surface.  Internal Chromium profiles resolve
    (so the listing stays consistent) but :func:`profile_path` refuses them.
    """
    if not isinstance(handle, str) or not handle:
        _fail("invalid_profile_handle")
    for family in FAMILIES:
        for label in KNOWN_LABELS + tuple(sorted(INTERNAL_LABELS)):
            if profile_handle(family, label) == handle:
                return {"family": family, "label": label}
    _fail("unknown_profile_handle")


def profile_path(family: str, label: str) -> Path:
    """Resolve a path for the *cookie reader only*.

    Kept separate from :func:`resolve_profile` and from every outward-facing
    record: the import pipeline is the only caller, and it discards the path as
    soon as the reader returns.  Internal profiles are refused here, which is
    what stops them from ever being imported.
    """
    if family not in FAMILIES:
        _fail("unsupported_browser_family")
    if label in INTERNAL_LABELS:
        _fail("internal_profile_not_importable")
    if label not in KNOWN_LABELS:
        _fail("unsupported_profile_label")
    root = _user_data_root(family)
    if root is None:
        _fail("local_appdata_unavailable")
    directory = root / label
    if not directory.is_dir():
        _fail("profile_not_found")
    return directory


def assert_no_path_leak(payload: Mapping[str, Any]) -> None:
    """Fail closed if an outward record ever starts carrying a path."""
    text = repr(payload)
    lowered = text.casefold()
    for marker in ("localappdata", "appdata\\local", "appdata\\\\local",
                   "/user data/", "\\user data\\"):
        if marker in lowered:
            _fail(f"path_leak:{marker}")
    for value in payload.values() if isinstance(payload, Mapping) else ():
        if isinstance(value, str) and (":\\" in value or value.startswith("/")):
            _fail("absolute_path_in_record")
