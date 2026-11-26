"""Authenticated-session import contract for task-bound investigation.

Three supported ways to get an authenticated session into a task, in increasing
order of credential exposure:

1. ``in_app_login`` (default, safest) — the user logs in inside the task's own
   isolated Chromium partition. No credential is ever read by Python; the
   session already lives where the browser needs it.
2. ``cookie_jar`` — the user supplies an exported cookie jar (e.g. from a
   browser extension). Only cookies that apply to the task's exact origin are
   kept, in memory.
3. ``browser_profile`` — the user names an installed Chrome/Edge profile; only
   cookies for the task's exact origin are extracted (see
   :mod:`app.chrome_profile_cookies`).

Hard rules, enforced here and by every caller:

* Imported material is **session secret**, never evidence. Cookie names and
  values must not reach the task event store, the report, the model context or
  any log. Only the abstract projection from :func:`public_projection` may.
* Everything is scoped to one exact http(s) origin. Cookies for any other
  domain are dropped rather than carried.
* Nothing is written to disk by this module.

The abstract projection is deliberately coarse: it answers "is there an
authenticated session for this origin, and roughly what kind" without revealing
which cookie carries it. That is what a model may reason about; the probe
binder still uses the browser's own cookie jar, not this data.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlsplit

SCHEMA = "bba-task-session-import-v1"

MODES = frozenset({"in_app_login", "cookie_jar", "browser_profile"})

#: Cap on how many origin cookies we will consider for one task.
MAX_ORIGIN_COOKIES = 200

#: Cookie-name shape classes. Names are matched here and then discarded; only the
#: resulting class may travel further. This is a naming heuristic, not proof of
#: privilege, and is labelled as such.
_SESSION_NAME_HINTS = (
    "session", "sess", "sid", "auth", "token", "jwt", "login", "remember",
    "credential", "identity", "passport", "ticket", "sso", "csrf",
)
_PRIVILEGE_NAME_HINTS = (
    "admin", "superuser", "root", "privilege", "priv", "role", "scope", "grant",
)

#: Session ids that every visitor gets, logged in or not.
#:
#: `PHPSESSID` is PHP's default session cookie: the server sets it on the first request
#: to hold a cart and a CSRF token, long before anyone types a password. kongfz.com hands
#: one to every anonymous visitor, so matching "sess" inside it reported `authenticated`
#: for a browser showing 登录 / 注册 -- the panel said 已登录 while the page disagreed,
#: which is worse than saying nothing at all.
#:
#: A cookie whose *entire* name is one of these carries no login claim. A name that only
#: contains one as a substring (`sessionid`, `user_session`, `ASP.NET_SessionId`) still
#: does, because those are application-defined and usually are the real thing.
_ANONYMOUS_SESSION_COOKIES = frozenset({
    "phpsessid", "jsessionid", "aspsessionid", "cfid", "cftoken",
})
_SECURE_PREFIXES = ("__secure-", "__host-")

ROLE_CLASSES = frozenset({"anonymous", "authenticated", "privileged", "unknown"})
SCOPE_CLASSES = frozenset({"single_origin", "multi_origin", "unknown"})
COOKIE_COUNT_BUCKETS = frozenset({"zero", "one", "few", "many"})


class SessionImportError(ValueError):
    """Raised with a stable, allowlisted code."""


def _fail(code: str) -> None:
    raise SessionImportError(code)


def canonical_origin(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail("invalid_origin")
    parsed = urlsplit(value.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        _fail("invalid_origin")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        _fail("invalid_origin")
    if parsed.path not in {"", "/"}:
        _fail("invalid_origin")
    host = parsed.hostname.lower()
    port = parsed.port
    default = 80 if parsed.scheme == "http" else 443
    if ":" in host:
        host = "[" + host + "]"
    return f"{parsed.scheme}://{host}" + (f":{port}" if port and port != default else "")


def _host_of(origin: str) -> str:
    host = urlsplit(origin).hostname or ""
    return host.lower()


def _domain_applies(domain: str, host: str) -> bool:
    """True when a cookie domain would be sent to ``host``.

    An exact host match always applies — including a single-label host such as
    ``localhost``, where the cookie is host-only and cannot reach anything else.
    A *parent-domain* match additionally requires the domain to contain a dot:
    ``evil.com`` must not accept a cookie scoped to ``.com``.
    """
    domain = domain.strip().lower().lstrip(".")
    if not domain:
        return False
    if host == domain:
        return True
    if "." not in domain:
        return False
    return host.endswith("." + domain)


def _normalize_cookie(entry: Mapping[str, Any], origin: str) -> dict[str, Any] | None:
    """Return a normalized cookie only if it applies to ``origin``."""
    if not isinstance(entry, Mapping):
        return None
    name = entry.get("name")
    value = entry.get("value")
    if not isinstance(name, str) or not name or len(name) > 256:
        return None
    if not isinstance(value, str) or len(value) > 8192:
        return None
    domain = entry.get("domain") or _host_of(origin)
    if not isinstance(domain, str) or not _domain_applies(domain, _host_of(origin)):
        return None
    path = entry.get("path") or "/"
    if not isinstance(path, str) or not path.startswith("/"):
        path = "/"
    expires = entry.get("expires")
    if expires is not None and (type(expires) is not int or expires < 0):
        expires = None
    return {
        "name": name,
        "value": value,
        "domain": domain,
        "path": path,
        "secure": bool(entry.get("secure", False)),
        "http_only": bool(entry.get("httpOnly", entry.get("http_only", False))),
        "same_site": str(entry.get("sameSite", entry.get("same_site", "unspecified")) or
                         "unspecified").casefold(),
        "expires": expires,
    }


def _cookie_name_class(name: str) -> str:
    lowered = name.casefold()
    if lowered.startswith(_SECURE_PREFIXES):
        lowered = lowered.split("-", 2)[-1]
    # Checked before the hints: a bare `PHPSESSID` matches "sess" but proves nothing,
    # because the server issues it to visitors who have not logged in.
    if lowered in _ANONYMOUS_SESSION_COOKIES:
        return "unknown"
    if any(hint in lowered for hint in _PRIVILEGE_NAME_HINTS):
        return "privileged"
    if any(hint in lowered for hint in _SESSION_NAME_HINTS):
        return "authenticated"
    return "unknown"


def _count_bucket(count: int) -> str:
    if count <= 0:
        return "zero"
    if count == 1:
        return "one"
    if count <= 10:
        return "few"
    return "many"


def classify_auth_state(cookies: Sequence[Mapping[str, Any]],
                        origin: str) -> dict[str, Any]:
    """Derive the abstract auth projection. Never returns names or values."""
    origin_host = _host_of(origin)
    scoped = [cookie for cookie in cookies
              if _domain_applies(str(cookie.get("domain") or origin_host), origin_host)]
    classes = {_cookie_name_class(str(cookie.get("name") or "")) for cookie in scoped}
    if not scoped:
        role = "anonymous"
    elif "privileged" in classes:
        role = "privileged"
    elif "authenticated" in classes:
        role = "authenticated"
    else:
        role = "unknown"

    domains = {str(cookie.get("domain") or "").lstrip(".").casefold() for cookie in scoped}
    if not domains:
        scope = "unknown"
    elif domains <= {origin_host}:
        scope = "single_origin"
    else:
        scope = "multi_origin"

    return {
        "schema": SCHEMA + ".auth-state",
        "auth_state": "observed" if scoped else "not_observed",
        "session_role_class": role,
        "auth_scope_class": scope,
        "cookie_count_bucket": _count_bucket(len(scoped)),
        "credential_class_present": bool(scoped),
        "secure_cookie_present": any(cookie.get("secure") is True for cookie in scoped),
        "http_only_cookie_present": any(
            cookie.get("http_only", cookie.get("httpOnly", False)) is True
            for cookie in scoped),
        "classification_basis": "cookie_name_shape_heuristic_v1",
        "note": (
            "Naming heuristic only: it is not proof of privilege, and a session "
            "cookie is not evidence of a vulnerability."
        ),
    }


def public_projection(material: Mapping[str, Any]) -> dict[str, Any]:
    """The only shape allowed to leave this module.

    Refuses to emit anything if the material still carries a raw name or value.
    """
    for forbidden in ("cookies", "cookie_jar", "values", "names"):
        if forbidden in material:
            _fail(f"raw_material_in_projection:{forbidden}")
    projection = dict(material)
    if projection.get("schema") != SCHEMA + ".auth-state":
        _fail("projection_schema_mismatch")
    for key, value in projection.items():
        if isinstance(value, str) and len(value) > 200:
            _fail(f"projection_field_too_long:{key}")
    return projection


def validate_import(payload: Mapping[str, Any], *, origin: str) -> dict[str, Any]:
    """Validate one import request and return scoped, in-memory material.

    Returns ``{"origin", "mode", "cookies", "auth": projection}``. The caller
    installs ``cookies`` into the task's isolated browser partition and must
    discard them immediately afterwards.
    """
    if not isinstance(payload, Mapping):
        _fail("invalid_payload")
    mode = payload.get("mode")
    if mode not in MODES:
        _fail("invalid_import_mode")
    exact_origin = canonical_origin(origin)

    if mode == "in_app_login" and "cookies" not in payload:
        # Nothing is imported; the session appears in the task partition when the
        # user logs in there. Report that honestly instead of pretending.
        auth = classify_auth_state([], exact_origin)
        auth["note"] = (
            "In-app login selected: the session lives only in this task's isolated "
            "browser partition. No credential was read by the application."
        )
        return {"origin": exact_origin, "mode": mode, "cookies": [], "auth": auth}

    raw = payload.get("cookies")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        _fail("cookies_missing")
    if len(raw) > MAX_ORIGIN_COOKIES:
        _fail("cookie_count_over_limit")

    scoped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for entry in raw:
        cookie = _normalize_cookie(entry, exact_origin)
        if cookie is None:
            continue
        key = (cookie["name"], cookie["domain"].lstrip(".").casefold(), cookie["path"])
        if key in seen:
            continue
        seen.add(key)
        scoped.append(cookie)

    if not scoped:
        if mode == "in_app_login":
            # The partition *was* observed and held no session cookie.  That is a
            # fact about the user's login state, not a failed import, so it must be
            # recordable — otherwise the model could never be told "still anonymous"
            # and would stay at `not_observed` forever.
            return {"origin": exact_origin, "mode": mode, "cookies": [],
                    "auth": classify_auth_state([], exact_origin)}
        _fail("no_cookie_applies_to_origin")

    return {
        "origin": exact_origin,
        "mode": mode,
        "cookies": scoped,
        "auth": classify_auth_state(scoped, exact_origin),
    }


def redact_for_audit(material: Mapping[str, Any]) -> dict[str, Any]:
    """Audit-safe record: mode, origin, counts and the abstract auth projection."""
    return {
        "schema": SCHEMA + ".audit",
        "origin": material.get("origin"),
        "mode": material.get("mode"),
        "imported_cookie_count": len(material.get("cookies") or []),
        "auth": public_projection(material.get("auth") or {}),
        "raw_cookie_persisted": False,
    }


# ---------------------------------------------------------------------------
# Tokenizer axis
# ---------------------------------------------------------------------------

#: Fields the tokenizer's `auth_state` axis declares, in its own vocabulary.
#: Stated here so the mapping lives in one place; a contract test asserts this
#: tuple matches the tokenizer, so the two cannot drift apart silently.
AUTH_AXIS_FIELDS = (
    "state", "import_mode", "session_role_class", "auth_scope_class",
    "cookie_count_bucket", "credential_class_present", "secure_cookie_present",
    "http_only_cookie_present", "classification_basis",
)

_ROLE_VALUES = frozenset({"anonymous", "authenticated", "privileged", "unknown"})
_SCOPE_VALUES = frozenset({"single_origin", "multi_origin", "unknown"})
_COUNT_BUCKETS = frozenset({"zero", "one", "few", "many", "unknown"})


def _presence(value: Any) -> str:
    """``True``/``False`` become vocabulary words, not Python booleans.

    ``classify_auth_state`` reports these as booleans while the tokenizer's
    vocabulary uses present/absent/unknown.  Passing a raw boolean through would
    produce a token outside the vocabulary, so the conversion is explicit.
    """
    if value is True:
        return "present"
    if value is False:
        return "absent"
    return "unknown"


def _one_of(value: Any, allowed: frozenset[str]) -> str:
    return value if isinstance(value, str) and value in allowed else "unknown"


def not_observed_auth_axis() -> dict[str, str]:
    """The axis for a task with no usable session record.

    ``state=not_observed`` is deliberately different from
    ``session_role_class=anonymous``: the first says nobody verified the session,
    the second says a session was verified to be absent.  Collapsing them would
    let the model believe an unverified task is definitely anonymous.
    """
    return {
        "state": "not_observed",
        "import_mode": "not_observed",
        "session_role_class": "unknown",
        "auth_scope_class": "unknown",
        "cookie_count_bucket": "unknown",
        "credential_class_present": "unknown",
        "secure_cookie_present": "unknown",
        "http_only_cookie_present": "unknown",
        "classification_basis": "not_observed",
    }


def auth_axis_from_audit(record: Any) -> dict[str, str] | None:
    """Map a stored audit projection onto the tokenizer's auth axis.

    ``None`` means "do not emit the axis at all", which the tokenizer renders as
    ``auth_state_presence=not_observed``.  That is the correct rendering for a
    task where no import was ever recorded — and it is *not* the same as a
    recorded import that found no session, which emits
    ``auth_state_presence=observed`` with ``auth_state_field_state=not_observed``.
    Keeping those apart stops "nobody checked" from reading as "checked, none".
    """
    if not isinstance(record, Mapping):
        return None
    auth = record.get("auth")
    if not isinstance(auth, Mapping):
        return None
    state = auth.get("auth_state")
    if state not in {"observed", "not_observed"}:
        return None
    mode = record.get("mode")
    basis = auth.get("classification_basis")
    return {
        "state": state,
        "import_mode": mode if isinstance(mode, str) and mode in MODES else "unknown",
        "session_role_class": _one_of(auth.get("session_role_class"), _ROLE_VALUES),
        "auth_scope_class": _one_of(auth.get("auth_scope_class"), _SCOPE_VALUES),
        "cookie_count_bucket": _one_of(auth.get("cookie_count_bucket"), _COUNT_BUCKETS),
        "credential_class_present": _presence(auth.get("credential_class_present")),
        "secure_cookie_present": _presence(auth.get("secure_cookie_present")),
        "http_only_cookie_present": _presence(auth.get("http_only_cookie_present")),
        "classification_basis": (
            "cookie_name_shape_heuristic_v1"
            if basis == "cookie_name_shape_heuristic_v1" else
            "not_observed" if basis == "not_observed" else "unknown"),
    }
