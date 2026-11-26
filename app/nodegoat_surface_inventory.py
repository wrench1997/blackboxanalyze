"""PG-590 declared surface inventory for the pinned NodeGoat target.

Why this module exists
----------------------
The shape selector needs to know *where* a value can land before it can reason
about *which syntax* to send.  Until now that knowledge was prose in the design
docs, which meant a new lane had to be argued from memory and an unprobed sink
could silently be treated as "no effect".  This module makes the map a closed,
machine-checkable asset:

* every entry is derived from a **pinned image source read** (template file and
  line are recorded), not from theory;
* `runtime_status` separates what a browser probe actually confirmed from what
  is only declared;
* `promotion_backlog()` names the probe-confirmed sinks that the collector does
  **not** yet emit, so that gap is visible instead of being mistaken for
  "no such sink";
* nothing here is a vulnerability, a finding, or an accuracy statement.

Hard boundaries
---------------
* `writes_state=True` surfaces are never `runtime_confirmed` — a stateful lane
  needs its own clean/teardown attestation and is out of scope for the
  stateless fresh-container protocol.
* `blocked_by_network_none` covers surfaces that require outbound traffic; the
  collector runs `--network none`, so it must not pretend to have observed them.
* `sanitized_by_library` records a surface whose output passes through a
  library sanitizer.  It is deliberately *not* an assertion about the
  sanitizer's strength.
"""

from __future__ import annotations

from typing import Any, Mapping

from app.pg590_candidate_probe import OBSERVED_SINK_REFS, SINK_CAPABILITY

SCHEMA = "bba-pg590-nodegoat-surface-inventory-v1"

IMAGE = "nirocr/nodegoat@sha256:1384d404f1eb89ba218a5988cccde902bb6b606e3ec70f60b185183f9639c392"
#: Bare hex, mirroring the collector's `IMAGE.rsplit("@sha256:", 1)[1]` convention.
IMAGE_DIGEST = IMAGE.rsplit("@sha256:", 1)[1]

#: The single pinned-source reason every entry below exists: the template engine
#: does not escape interpolated values.
SOURCE_ASSERTIONS: tuple[dict[str, Any], ...] = (
    {"file": "server.js", "line": 137, "text": "autoescape: false",
     "why": "swig interpolation is raw for every template in this image"},
    {"file": "server.js", "line": 10, "text": "// const helmet = require(\"helmet\")",
     "why": "the whole helmet block (incl. contentSecurityPolicy) is commented out"},
    {"file": "server.js", "line": 72, "text": "bodyParser.urlencoded({extended: false})",
     "why": "POST bodies reach the handlers the inventory names as `body` drivers"},
    {"file": "server.js", "line": 127, "text": "marked.setOptions({sanitize: true})",
     "why": "the /memos markdown output passes through marked's sanitizer"},
)

#: Where a driver value comes from.  Kept closed so a new surface cannot invent
#: a role that the Rule-IR does not model.
DRIVER_SOURCES = ("body", "query", "path", "stored", "response_body")

#: Closed status vocabulary.  Only `runtime_confirmed` may be cited as evidence
#: that a value lands; the rest are explicitly *not* observations.
RUNTIME_STATUSES = (
    "runtime_confirmed",       # a loopback probe saw the value break the attribute
    "declared_not_observed",   # source says the position exists; nothing probed it
    "blocked_by_network_none",  # would need outbound traffic; collector forbids it
    "sanitized_by_library",    # output passes a library sanitizer; strength unprobed
)

_PROFILE_PROBE = "research/pg590_sink_probe_v1/20261031-084749/probe.json"
_PAGE2_PROBE = "research/pg590_page2_probe_v1/stage.json"

#: Every entry is one (page, element position, driver) triple read from the
#: pinned image.  `essential=True` marks the positions the current collector can
#: reach with its signup/login/profile flow.
SURFACES: tuple[dict[str, Any], ...] = (
    # --- /profile: the lane the collector already exercises -------------------
    {"surface_id": "profile_anchor_href",
     "sink_ref": "dom_anchor_href", "page": "/profile",
     "template": "views/profile.html", "template_line": 78,
     "position": "<a href=\"{{firstNameSafeString}}\">",
     "driver_field": "firstName", "driver_source": "body",
     "transport": "POST", "route": "/profile",
     "requires_auth": True, "writes_state": False,
     "runtime_status": "runtime_confirmed", "evidence": _PROFILE_PROBE},
    {"surface_id": "profile_input_first_name",
     "sink_ref": "dom_input_value", "page": "/profile",
     "template": "views/profile.html", "template_line": 41,
     "position": "<input ... value=\"{{firstNameSafeString}}\">",
     "driver_field": "firstName", "driver_source": "body",
     "transport": "POST", "route": "/profile",
     "requires_auth": True, "writes_state": False,
     "runtime_status": "runtime_confirmed", "evidence": _PROFILE_PROBE},

    # --- /profile siblings: same sink class, different parameter role ---------
    *({"surface_id": f"profile_input_{field}",
       "sink_ref": "dom_input_value", "page": "/profile",
       "template": "views/profile.html", "template_line": line,
       "position": f"<input ... value=\"{{{{{field}}}}}\">",
       "driver_field": field, "driver_source": "body",
       "transport": "POST", "route": "/profile",
       "requires_auth": True, "writes_state": False,
       "runtime_status": "declared_not_observed", "evidence": None}
      for field, line in (("lastName", 45), ("ssn", 49), ("dob", 53),
                          ("bankAcc", 57), ("bankRouting", 61),
                          ("address", 66), ("website", 70))),

    # --- /login: public, stateless, no database write ------------------------
    {"surface_id": "login_input_user_name",
     "sink_ref": "dom_input_value", "page": "/login",
     "template": "views/login.html", "template_line": 110,
     "position": "<input ... id=\"userName\" name=\"userName\" value=\"{{userName}}\">",
     "driver_field": "userName", "driver_source": "body",
     "transport": "POST", "route": "/login",
     "requires_auth": False, "writes_state": False,
     "runtime_status": "runtime_confirmed", "evidence": _PAGE2_PROBE,
     "note": "re-rendered on the noSuchUser and invalidPassword branches only"},
    {"surface_id": "login_input_password",
     "sink_ref": "dom_input_value", "page": "/login",
     "template": "views/login.html", "template_line": 115,
     "position": "<input ... id=\"password\" name=\"password\" value=\"{{password}}\">",
     "driver_field": "password", "driver_source": "stored",
     "transport": "POST", "route": "/login",
     "requires_auth": False, "writes_state": False,
     "runtime_status": "declared_not_observed", "evidence": None,
     "note": "the handler always passes password: \"\" on the error branches"},

    # --- /signup: public, stateless, no database write -----------------------
    {"surface_id": "signup_input_user_name",
     "sink_ref": "dom_input_value", "page": "/signup",
     "template": "views/signup.html", "template_line": 75,
     "position": "<input ... id=\"userName\" value=\"{{userName}}\">",
     "driver_field": "userName", "driver_source": "body",
     "transport": "POST", "route": "/signup",
     "requires_auth": False, "writes_state": False,
     "runtime_status": "runtime_confirmed", "evidence": _PAGE2_PROBE},
    {"surface_id": "signup_input_email",
     "sink_ref": "dom_input_value", "page": "/signup",
     "template": "views/signup.html", "template_line": 102,
     "position": "<input ... id=\"email\" value=\"{{email}}\">",
     "driver_field": "email", "driver_source": "body",
     "transport": "POST", "route": "/signup",
     "requires_auth": False, "writes_state": False,
     "runtime_status": "runtime_confirmed", "evidence": _PAGE2_PROBE},
    *({"surface_id": f"signup_input_{field}",
       "sink_ref": "dom_input_value", "page": "/signup",
       "template": "views/signup.html", "template_line": line,
       "position": f"<input ... value=\"{{{{{field}}}}}\">",
       "driver_field": field, "driver_source": "stored",
       "transport": "POST", "route": "/signup",
       "requires_auth": False, "writes_state": False,
       "runtime_status": "declared_not_observed", "evidence": None,
       "note": "the error render omits this key, so the field renders empty"}
      for field, line in (("firstName", 80), ("lastName", 86),
                          ("password", 91), ("verify", 96))),

    # --- /allocations: authenticated, read-only, path-parameter driver ------
    {"surface_id": "allocations_form_action",
     "sink_ref": "dom_form_action", "page": "/allocations/:userId",
     "template": "views/allocations.html", "template_line": 15,
     "position": "<form action=\"/allocations/{{userId}}\" method=\"get\">",
     "driver_field": "userId", "driver_source": "path",
     "transport": "GET", "route": "/allocations/:userId",
     "requires_auth": True, "writes_state": False,
     "runtime_status": "runtime_confirmed", "evidence": _PAGE2_PROBE,
     "note": "the DAO runs parseInt(userId) first, so the segment must start "
             "with a digit that matches a seeded allocation"},
    {"surface_id": "layout_allocations_anchor_href",
     "sink_ref": "dom_anchor_href", "page": "/allocations/:userId",
     "template": "views/layout.html", "template_line": 56,
     "position": "<a id=\"allocations-menu-link\" href=\"/allocations/{{userId}}\">",
     "driver_field": "userId", "driver_source": "path",
     "transport": "GET", "route": "/allocations/:userId",
     "requires_auth": True, "writes_state": False,
     "runtime_status": "declared_not_observed", "evidence": None,
     "note": "same render variable as allocations_form_action"},

    # --- out of scope for the stateless protocol ----------------------------
    {"surface_id": "layout_user_dropdown_text",
     "sink_ref": "dom_text_node", "page": "*",
     "template": "views/layout.html", "template_line": 75,
     "position": "<a ...>{{firstName}} {{lastName}} <b class=\"caret\"></b></a>",
     "driver_field": "firstName", "driver_source": "stored",
     "transport": "GET", "route": "*",
     "requires_auth": True, "writes_state": True,
     "runtime_status": "declared_not_observed", "evidence": None,
     "note": "needs a persisted profile value, i.e. a database write"},
    {"surface_id": "memos_marked_output",
     "sink_ref": "dom_text_node", "page": "/memos",
     "template": "views/memos.html", "template_line": 31,
     "position": "{{ marked(doc.memo) }}",
     "driver_field": "memo", "driver_source": "body",
     "transport": "POST", "route": "/memos",
     "requires_auth": True, "writes_state": True,
     "runtime_status": "sanitized_by_library", "evidence": None,
     "note": "stored via MemosDAO and rendered through marked with sanitize: true"},
    {"surface_id": "research_response_body",
     "sink_ref": "dom_text_node", "page": "/research",
     "template": "routes/research.js", "template_line": 25,
     "position": "res.write(body)  // fetched from req.query.url + req.query.symbol",
     "driver_field": "symbol", "driver_source": "response_body",
     "transport": "GET", "route": "/research",
     "requires_auth": True, "writes_state": False,
     "runtime_status": "blocked_by_network_none", "evidence": None,
     "note": "needle.get() needs outbound traffic; the collector runs --network none"},
)

_REQUIRED_KEYS = ("surface_id", "sink_ref", "page", "template", "template_line",
                  "position", "driver_field", "driver_source", "transport",
                  "route", "requires_auth", "writes_state", "runtime_status")


def surfaces() -> list[dict[str, Any]]:
    """Every declared surface, as plain dicts (deep-copied)."""
    return [dict(row) for row in SURFACES]


def surface_ids() -> list[str]:
    return [row["surface_id"] for row in SURFACES]


def get(surface_id: str) -> dict[str, Any]:
    for row in SURFACES:
        if row["surface_id"] == surface_id:
            return dict(row)
    raise KeyError(f"unknown_surface_id:{surface_id}")


def confirmed() -> list[dict[str, Any]]:
    return [dict(row) for row in SURFACES if row["runtime_status"] == "runtime_confirmed"]


def confirmed_sink_refs() -> list[str]:
    return sorted({row["sink_ref"] for row in SURFACES
                   if row["runtime_status"] == "runtime_confirmed"})


def collector_supported_sink_refs() -> list[str]:
    """Sinks the candidate-probe contract already accepts (`OBSERVED_SINK_REFS`)."""
    return sorted(OBSERVED_SINK_REFS)


def promotion_backlog() -> list[str]:
    """Probe-confirmed sinks the collector cannot emit yet.

    Non-empty is a *named gap*, not a silent one: a sink here has runtime
    evidence but no lane that can produce a source row for it, so it must not be
    added to `OBSERVED_SINK_REFS` before the lane exists.
    """
    return sorted(set(confirmed_sink_refs()) - set(OBSERVED_SINK_REFS))


def stateful_sink_refs() -> list[str]:
    return sorted({row["sink_ref"] for row in SURFACES if row["writes_state"]})


def validate() -> dict[str, Any]:
    """Fail closed on a malformed or over-claiming inventory."""
    seen: set[str] = set()
    problems: list[str] = []
    for row in SURFACES:
        missing = [key for key in _REQUIRED_KEYS if key not in row]
        if missing:
            problems.append(f"missing_keys:{row.get('surface_id', '?')}:{','.join(missing)}")
            continue
        sid = str(row["surface_id"])
        if sid in seen:
            problems.append(f"duplicate_surface_id:{sid}")
        seen.add(sid)
        if row["sink_ref"] not in SINK_CAPABILITY:
            problems.append(f"sink_ref_not_declared:{sid}:{row['sink_ref']}")
        if row["driver_source"] not in DRIVER_SOURCES:
            problems.append(f"driver_source_not_declared:{sid}:{row['driver_source']}")
        if row["runtime_status"] not in RUNTIME_STATUSES:
            problems.append(f"runtime_status_not_declared:{sid}:{row['runtime_status']}")
        if row["transport"] not in {"GET", "POST"}:
            problems.append(f"transport_not_declared:{sid}:{row['transport']}")
        if not isinstance(row["template_line"], int) or row["template_line"] <= 0:
            problems.append(f"template_line_invalid:{sid}")
        if row["runtime_status"] == "runtime_confirmed":
            if not row.get("evidence"):
                problems.append(f"confirmed_without_evidence:{sid}")
            if row["writes_state"]:
                problems.append(f"confirmed_but_stateful:{sid}")
        if row["writes_state"] and row["runtime_status"] == "runtime_confirmed":
            problems.append(f"stateful_lane_must_not_be_confirmed:{sid}")
        for key in ("accuracy_evaluated", "finding_authority", "execution_granted",
                    "vulnerability_confirmed", "promotion_allowed"):
            if key in row and row[key] not in (False, None):
                problems.append(f"authority_flag_not_closed:{sid}:{key}")
    overlap = set(promotion_backlog()) & set(OBSERVED_SINK_REFS)
    if overlap:
        problems.append("backlog_overlaps_collector_support:" + ",".join(sorted(overlap)))
    return {"schema": SCHEMA, "valid": not problems, "problems": problems,
            "surface_count": len(SURFACES),
            "confirmed_surface_count": len(confirmed()),
            "confirmed_sink_refs": confirmed_sink_refs(),
            "collector_supported_sink_refs": collector_supported_sink_refs(),
            "promotion_backlog": promotion_backlog(),
            "stateful_sink_refs": stateful_sink_refs(),
            "accuracy_evaluated": False,
            "finding_authority": False,
            "execution_granted": False,
            "promotion_allowed": False}


def summary() -> dict[str, Any]:
    """Bounded projection safe for the desktop capability panel / report."""
    audit = validate()
    return {
        "schema": SCHEMA,
        "image": IMAGE,
        "image_digest": IMAGE_DIGEST,
        "source_basis": "pinned_image_source_read",
        "surface_count": audit["surface_count"],
        "confirmed_surface_count": audit["confirmed_surface_count"],
        "confirmed_sink_refs": audit["confirmed_sink_refs"],
        "promotion_backlog": audit["promotion_backlog"],
        "stateful_sink_refs": audit["stateful_sink_refs"],
        "valid": audit["valid"],
        "accuracy_evaluated": False,
        "finding_authority": False,
        "execution_granted": False,
        "promotion_allowed": False,
    }


def assert_consistent(probe_stage: Mapping[str, Any]) -> None:
    """Cross-check the inventory against the recorded page-2 probe stage file.

    Raises ValueError when the inventory claims a `runtime_confirmed` surface that
    the probe stage does not attest, or vice versa.
    """
    probe = probe_stage.get("probe") or {}
    login = probe.get("post_login_bad_user") or {}
    signup = probe.get("post_signup_firstname_error") or {}
    alloc = probe.get("allocations_digit_prefixed") or []
    attested = {
        "login_input_user_name": bool(login.get("injected_attribute_present")),
        "signup_input_user_name": bool(signup.get("userName_injected_attribute_present")),
        "signup_input_email": bool(signup.get("email_injected_attribute_present")),
        "allocations_form_action": any(row.get("injected_attribute_present") for row in alloc),
    }
    for sid, ok in attested.items():
        row = get(sid)
        if row["runtime_status"] == "runtime_confirmed" and not ok:
            raise ValueError(f"inventory_confirms_surface_probe_did_not:{sid}")
        if row["runtime_status"] != "runtime_confirmed" and ok:
            raise ValueError(f"probe_attests_surface_inventory_does_not:{sid}")
