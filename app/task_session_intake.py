"""Task-scoped authenticated-session intake.

This is the single seam where an external browser session may enter a task.
It composes three already-tested pieces and adds the rules that only make sense
together:

    app.browser_profile_directory   which profiles exist (no paths outward)
    app.chrome_profile_cookies      decrypt one origin's cookies (needs consent)
    app.task_session_import         origin scoping, dedup, caps, auth projection

Rules enforced here, and nowhere else
-------------------------------------
1. **Origin comes from the task, not from the request.**  A caller cannot point
   the intake at a different site than the task it is bound to.  ``origin`` is a
   parameter of :func:`intake` supplied by the API from the persisted task row;
   :func:`validate_request` rejects any request payload that even mentions an
   origin.
2. **Reading credentials requires explicit consent.**  ``in_app_login`` reads
   nothing, so it needs no consent; the two import modes do, and the flag must
   be a literal ``True``.
3. **Only one exact origin's cookies survive.**  Everything else is dropped by
   the reader and by the validator; nothing is carried across domains.
4. **Nothing is persisted.**  The returned ``cookies`` live in memory for the
   caller to install into the task's isolated browser partition and then
   discard.  Only :func:`audit_record` may travel further, and it is built from
   the abstract projection.
5. **A source-only task has no browser session.**  Importing into one is
   refused rather than silently ignored.

What this deliberately does not do
----------------------------------
It does not widen what the desktop may do with the session.  A real website task
stays passive (``GET/HEAD/OPTIONS``); the active probe path is still hard-bound
to a disposable ``LocalFixture``.  Importing a session makes the *observation*
authenticated, not the *probe*.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from app import browser_profile_directory as directory
from app import chrome_profile_cookies as profile_cookies
from app import task_session_import as session_import

SCHEMA = "bba-task-session-intake-v1"

MODES = session_import.MODES

#: Modes that read a credential store and therefore need explicit consent.
CONSENT_REQUIRED_MODES = frozenset({"cookie_jar", "browser_profile"})

#: Keys a caller must not supply; origin is derived from the task.
_FORBIDDEN_REQUEST_KEYS = frozenset({
    "origin", "target_origin", "url", "host", "domain",
})

#: Stable refusal codes this module can emit.
FAILURE_CODES = frozenset({
    "invalid_payload", "invalid_import_mode", "consent_required",
    "origin_must_come_from_task", "source_only_task_has_no_session",
    "invalid_profile_handle", "unknown_profile_handle",
    "unsupported_browser_family", "unsupported_profile_label",
    "local_appdata_unavailable", "profile_not_found",
    "local_state_missing", "cookies_db_missing", "cookies_db_unreadable",
    "cookies_db_locked_by_browser",
    "cookies_schema_unexpected", "local_state_unreadable",
    "local_state_key_not_dpapi", "key_decrypt_failed", "key_length_unexpected",
    "cookie_decrypt_failed", "app_bound_encryption_unsupported",
    "no_cookie_applies_to_origin", "cookies_missing",
    "cookie_count_over_limit", "invalid_origin",
})


class SessionIntakeError(ValueError):
    """Raised with a stable, allowlisted code."""


def _fail(code: str) -> None:
    raise SessionIntakeError(code)


def validate_request(payload: Any) -> dict[str, Any]:
    """Validate the request shape without touching any credential store."""
    if not isinstance(payload, Mapping):
        _fail("invalid_payload")
    for key in payload:
        if str(key).casefold() in _FORBIDDEN_REQUEST_KEYS:
            _fail("origin_must_come_from_task")
    mode = payload.get("mode")
    if mode not in MODES:
        _fail("invalid_import_mode")

    request: dict[str, Any] = {"mode": mode}

    if mode in CONSENT_REQUIRED_MODES:
        if payload.get("consent") is not True:
            _fail("consent_required")

    if mode == "browser_profile":
        handle = payload.get("profile_handle")
        if not isinstance(handle, str) or not handle:
            _fail("invalid_profile_handle")
        request["profile_handle"] = handle

    # `cookie_jar` must carry a list.  `in_app_login` may carry one too: the
    # desktop reads the task partition after the user logs in there, and hands
    # the resulting cookies back as the *observation* of that partition.  It is
    # optional because "selected in-app login, nothing read yet" is a real state.
    if mode in ("cookie_jar", "in_app_login"):
        raw = payload.get("cookies")
        if raw is None:
            if mode == "cookie_jar":
                _fail("cookies_missing")
        elif not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            _fail("cookies_missing")
        else:
            request["cookies"] = list(raw)

    return request


def intake(*, request: Mapping[str, Any], origin: str, lane: str,
           ) -> dict[str, Any]:
    """Produce scoped, in-memory session material for one task.

    ``origin`` and ``lane`` must be supplied by the API from the persisted task
    row, never from the client.  The returned ``cookies`` are for immediate
    installation into the task partition and must not be persisted or logged.
    """
    validated = validate_request(request)
    mode = validated["mode"]

    if lane == "source_only":
        _fail("source_only_task_has_no_session")

    source: dict[str, Any] = {"schema": SCHEMA + ".source", "mode": mode}

    if mode == "browser_profile":
        handle = validated["profile_handle"]
        resolved = directory.resolve_profile(handle)
        path = directory.profile_path(resolved["family"], resolved["label"])
        try:
            read = profile_cookies.read_origin_cookies(path, origin, consent=True)
        except profile_cookies.ProfileCookieError as error:
            code = str(error)
            _fail(code if code in FAILURE_CODES else "cookie_decrypt_failed")
        material_payload = {"mode": mode, "cookies": read["cookies"]}
        source.update({
            "profile_handle": handle,
            "family": resolved["family"],
            "profile_label": resolved["label"],
            "decrypted_cookie_count": read["decrypted_cookie_count"],
            "skipped_undecryptable_count": read["skipped_undecryptable_count"],
            "unsupported_encryption_prefixes": list(
                read.get("unsupported_encryption_prefixes") or []),
            "path_disclosed": False,
        })
    elif mode == "cookie_jar":
        material_payload = {"mode": mode, "cookies": list(validated["cookies"])}
        source["caller_supplied_cookie_count"] = len(material_payload["cookies"])
    else:  # in_app_login
        material_payload = {"mode": mode}
        source["note"] = (
            "in_app_login reads nothing: the session is created by the user "
            "inside this task's isolated browser partition."
        )
        observed = validated.get("cookies")
        if observed is not None:
            # A later pass: the desktop read the partition and is reporting what
            # is actually there now.  Values are classified and dropped; only the
            # abstract projection is recorded.
            material_payload["cookies"] = list(observed)
            source["caller_supplied_cookie_count"] = len(observed)
            source["observed_from"] = "task_partition"

    try:
        material = session_import.validate_import(material_payload, origin=origin)
    except session_import.SessionImportError as error:
        code = str(error).split(":", 1)[0]
        _fail(code if code in FAILURE_CODES else "no_cookie_applies_to_origin")

    return {
        "schema": SCHEMA,
        "origin": material["origin"],
        "mode": mode,
        "lane": lane,
        "cookies": material["cookies"],
        "auth": material["auth"],
        "source": source,
    }


def audit_record(material: Mapping[str, Any]) -> dict[str, Any]:
    """The only shape that may be stored, reported or shown to a model."""
    base = session_import.redact_for_audit(material)
    base["schema"] = SCHEMA + ".audit"
    base["lane"] = material.get("lane")
    base["source"] = {
        key: value for key, value in (material.get("source") or {}).items()
        if key not in {"cookies", "values", "names"}
    }
    base["session_secret_persisted"] = False
    base["claim_boundary"] = (
        "An authenticated session changes what the browser can observe. It is "
        "not evidence of a vulnerability, and it does not enable active probing "
        "on a real website: that path stays bound to a disposable local fixture."
    )
    return base


def profiles_payload() -> dict[str, Any]:
    """Directory listing, already path-free."""
    listing = directory.list_profiles()
    directory.assert_no_path_leak({
        "profiles": [
            {key: value for key, value in row.items() if key != "display_name"}
            for row in listing["profiles"]
        ],
    })
    return listing
