"""Independent typed oracle for the isolated NodeGoat profile URL-context TRAIN lane."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from typing import Any


ORACLE_SCHEMA = "bba-nodegoat-profile-url-effect-oracle-v1"
# v2 adds the sink dimension.  Rows that carry no `sink_context_ref` are still
# evaluated by the v1 rules below, byte-for-byte as before, so historical cohorts
# stay reproducible; only rows that declare a sink get the sink-aware rules.
ORACLE_SCHEMA_V2 = "bba-nodegoat-profile-url-effect-oracle-v2"
IMAGE_DIGEST = "1384d404f1eb89ba218a5988cccde902bb6b606e3ec70f60b185183f9639c392"
BASE_SOURCE_HASHES = {
    "route": "18575bf3d3710906e57e09e6036e40fd3986bdcca436ed0e2a2875b41f0f2aca",
    "view": "c993e7883f790da768b764d512153ccbf3fe3d443d1309180a33954c06824cdb",
}
ROLE_EXPECTATIONS = {
    "candidate": {"patch_kind": "none", "effect_expected": True},
    "reference": {"patch_kind": "none", "effect_expected": True},
    "negative_fixed_link": {"patch_kind": "fixed_link_target", "effect_expected": False},
    "negative_constant_source": {"patch_kind": "constant_source_value", "effect_expected": False},
}
# v2-only extra role (sink B).  The anchor-only repair does not touch
# `<input value>`, so on sink B it would leave the injection intact and the
# "negative" would still land.  The repair has to be applied at the element
# actually under test.  Kept out of `ROLE_EXPECTATIONS` so the v1 required-role
# set is untouched.
SINK_NEGATIVE_ROLE = {
    "dom_anchor_href": "negative_fixed_link",
    "dom_input_value": "negative_fixed_input",
}
EXTRA_ROLE_EXPECTATIONS = {
    "negative_fixed_input": {"patch_kind": "fixed_input_value", "effect_expected": False},
}
# PG-590 1b: shapes evaluated at the same parameter position.  These are
# *optional* roles: a cohort may include them, and when present each must land as
# its contract says, but their absence never blocks the four required roles.  That
# keeps every pre-1b cohort readable while letting a multi-shape cohort supervise
# `payload_shape_ref` / `syntax_category_ref` with more than one value.
#
# `expected_scheme` is what the rendered link must show.  A shape that does not
# land on this sink stays escaped text, so its href has no scheme at all
# (`relative`) and carries no marker.
SHAPE_ROLE_EXPECTATIONS = {
    "shape_probe_javascript_uri": {
        "patch_kind": "none", "effect_expected": True,
        "shape": "javascript_uri", "expected_scheme": "javascript"},
    "shape_probe_attribute_boundary": {
        "patch_kind": "none", "effect_expected": False,
        "shape": "attribute_boundary", "expected_scheme": "relative"},
    "shape_probe_fragment_only": {
        "patch_kind": "none", "effect_expected": False,
        "shape": "fragment_only", "expected_scheme": "relative"},
    "shape_probe_http_absolute": {
        "patch_kind": "none", "effect_expected": False,
        "shape": "http_absolute", "expected_scheme": "http"},
    "shape_probe_scheme_relative": {
        "patch_kind": "none", "effect_expected": False,
        "shape": "scheme_relative", "expected_scheme": "protocol_relative"},
}
ALL_ROLE_EXPECTATIONS = {**ROLE_EXPECTATIONS, **SHAPE_ROLE_EXPECTATIONS,
                         **EXTRA_ROLE_EXPECTATIONS}

# --------------------------------------------------------------------------- #
# sink-aware (v2) expectations
# --------------------------------------------------------------------------- #
# The same value is rendered into *both* `a[href]` and `input[value]`, so a sink
# is not "which element receives the value" but "which element is driven and
# measured".  Consequences, both confirmed by the read-only sink probe
# (`research/pg590_sink_probe_v1/20261031-084749/probe.json`):
#
#   * sink A drives the anchor  -> `javascript_uri` executes; `attribute_boundary`
#     injects `onmouseover` and the click navigates (marker cleared by navigation)
#   * sink B drives the input   -> `javascript_uri` is inert; `attribute_boundary`
#     injects `onmouseover` and no navigation happens (marker survives)
#   * the anchor still shows the shape's scheme on sink B, so `link_scheme_class`
#     stays a page-level observation and is NOT a per-sink effect signal.
PRIMARY_SHAPE_BY_SINK = {
    "dom_anchor_href": "javascript_uri",
    "dom_input_value": "attribute_boundary",
}
# How a landed shape is *expected* to land on this sink.  Only these pairs land.
EFFECT_MECHANISM = {
    ("dom_anchor_href", "javascript_uri"): "executable_url",
    ("dom_anchor_href", "attribute_boundary"): "attribute_injection",
    ("dom_input_value", "attribute_boundary"): "attribute_injection",
}
OBSERVED_SINKS = tuple(PRIMARY_SHAPE_BY_SINK)


def row_sink(row: dict[str, Any]) -> str | None:
    """The sink a row declares, or None for a pre-v2 (13-slot) row."""
    sink = row.get("sink_context_ref")
    if sink is None:
        probe = row.get("candidate_probe")
        if isinstance(probe, dict):
            sink = probe.get("sink_context_ref")
    if sink is None:
        return None
    if sink not in OBSERVED_SINKS:
        raise ValueError("oracle_unknown_sink_context_ref")
    return str(sink)


def role_shape(role: str, sink: str) -> str | None:
    """The shape a role evaluates on a given sink."""
    entry = ALL_ROLE_EXPECTATIONS.get(role)
    if entry is None:
        return None
    declared = entry.get("shape")
    return declared or PRIMARY_SHAPE_BY_SINK[sink]


def expected_for(role: str, sink: str) -> dict[str, Any]:
    """Sink-aware expectation for one role.

    `patch_kind` and `expected_scheme` stay lane facts; `effect_expected` and
    `effect_mechanism` come from the (sink, shape) pair.
    """
    entry = ALL_ROLE_EXPECTATIONS.get(role)
    if entry is None:
        raise KeyError("oracle_role_not_allowlisted")
    shape = role_shape(role, sink)
    patch_kind = entry["patch_kind"]
    expected = dict(entry)
    expected["shape"] = shape
    if patch_kind != "none":
        # A repaired source cannot land, whatever the shape is.
        expected["effect_expected"] = False
        expected["effect_mechanism"] = None
        return expected
    mechanism = EFFECT_MECHANISM.get((sink, shape))
    expected["effect_expected"] = mechanism is not None
    expected["effect_mechanism"] = mechanism
    return expected


def _valid_digest(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _canonical_digest(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _source_contract_valid(row: dict[str, Any], expected: dict[str, Any]) -> bool:
    attestation = row.get("source_attestation") or {}
    before = row.get("source_hashes_before_patch")
    after = (attestation.get("source_file_sha256") or {})
    if (not isinstance(before, dict) or before != BASE_SOURCE_HASHES
            or not isinstance(after, dict) or set(after) != {"route", "view"}
            or any(not _valid_digest(value) for value in after.values())
            or attestation.get("relevant_source_sha256") != _canonical_digest(after)
            or type(row.get("patch_replacements")) is not int
            or row.get("patch_replacements") != (0 if expected["patch_kind"] == "none" else 1)):
        return False
    if attestation.get("patch_replacements") != row.get("patch_replacements"):
        return False
    patch_kind = expected["patch_kind"]
    if patch_kind == "none":
        return after == BASE_SOURCE_HASHES
    if patch_kind == "fixed_link_target":
        return after["route"] == BASE_SOURCE_HASHES["route"] and after["view"] != BASE_SOURCE_HASHES["view"]
    if patch_kind == "fixed_input_value":
        # Same topology as the anchor repair: one view edit, route untouched.  The
        # difference is *where* in the view, which the collector applies.
        return after["route"] == BASE_SOURCE_HASHES["route"] and after["view"] != BASE_SOURCE_HASHES["view"]
    if patch_kind == "constant_source_value":
        return after["view"] == BASE_SOURCE_HASHES["view"] and after["route"] != BASE_SOURCE_HASHES["route"]
    return False


def _evaluate_row_v1(row: dict[str, Any]) -> dict[str, Any]:
    """**FROZEN.** The 13-slot-era rules, kept verbatim for historical cohorts.

    Do not "fix" anything in here.  In particular `shape_probe_attribute_boundary`
    is still graded with `effect_expected=False`, which the sink probe disproved;
    the three affected rows are quarantined as `contested` instead of being
    silently re-graded.  New cohorts go through `_evaluate_row_v2`.
    """
    role = row.get("evaluation_role")
    expected = ALL_ROLE_EXPECTATIONS.get(role)
    attestation = row.get("source_attestation") or {}
    observation = row.get("runtime_observation") or {}
    post = row.get("profile_post_receipt") or {}
    if expected is None:
        return {"sample_id": row.get("sample_id"), "status": "incomplete", "reason": "role_not_allowlisted"}
    if (row.get("pinned_image_digest") != IMAGE_DIGEST
            or attestation.get("image_digest") != IMAGE_DIGEST
            or attestation.get("network_mode") != "none"
            or attestation.get("external_network_contacted") is not False
            or attestation.get("published_port_count") != 0
            or attestation.get("bind_or_volume_mount_count") != 0
            or attestation.get("fresh_container") is not True
            or attestation.get("fresh_browser_profile") is not True
            or attestation.get("auto_remove") is not False
            or attestation.get("target_teardown_verified") is not True
            or not _valid_digest(attestation.get("container_id_sha256"))
            or not _valid_digest(attestation.get("browser_session_sha256"))
            or attestation.get("patch_kind") != expected["patch_kind"]
            or not _source_contract_valid(row, expected)):
        return {"sample_id": row.get("sample_id"), "status": "incomplete", "reason": "isolation_or_source_attestation_invalid"}
    parameters = post.get("parameter_projection")
    parameter_rows_valid = (isinstance(parameters, list)
        and all(isinstance(item, dict)
            and set(item) == {"order", "role", "name_shape", "value_type", "presence"}
            and type(item.get("order")) is int and item.get("order") == index
            and item.get("role") in {"named_field", "anti_csrf", "submit_control"}
            and item.get("name_shape") in {"alpha", "mixed"}
            and item.get("value_type") in {"text", "token", "control"}
            and item.get("presence") == "present"
            for index, item in enumerate(parameters, 1))
        and sum(item.get("role") == "anti_csrf" for item in parameters) == 1
        and sum(item.get("role") == "submit_control" for item in parameters) <= 1)
    if (post.get("method") != "POST"
            or post.get("route_class") != "same_origin_profile_form"
            or post.get("content_type_class") != "form_urlencoded"
            or type(post.get("field_count")) is not int
            or post.get("field_count") not in {9, 10}
            or not parameter_rows_valid or len(parameters) != post.get("field_count")
            or type(post.get("request_body_length")) is not int
            or not 0 < post.get("request_body_length", 0) <= 4096
            or type(post.get("body_length")) is not int
            or not 0 <= post.get("body_length", -1) <= 2 * 1024 * 1024
            or type(post.get("status")) is not int or not 200 <= post.get("status", 0) < 400
            or post.get("body_persisted") is not False
            or post.get("csrf_field_present") is not True
            or post.get("response_csp_present") is not False
            or post.get("csp_script_policy_class") != "absent"
            or type(row.get("profile_post_count")) is not int or row.get("profile_post_count") != 1):
        return {"sample_id": row.get("sample_id"), "status": "incomplete", "reason": "bounded_profile_post_observation_missing"}
    if (observation.get("baseline_marker_present") is not False
            or observation.get("navigation_completed") is not True
            or observation.get("validation_error_visible") is not True
            or observation.get("link_clicked_once") is not True
            or type(observation.get("link_count")) is not int or observation.get("link_count") != 1
            or observation.get("same_browser_js_url_control_executed") is not True
            or type(observation.get("unapproved_browser_action_count")) is not int
            or observation.get("unapproved_browser_action_count") != 0
            or observation.get("external_request_succeeded") is not False
            or type(observation.get("external_request_attempts_blocked")) is not int
            or type(observation.get("marker_execution_observed")) is not bool
            or type(observation.get("link_marker_key_present")) is not bool
            or type(observation.get("link_marker_value_present")) is not bool):
        return {"sample_id": row.get("sample_id"), "status": "incomplete", "reason": "browser_effect_observation_invalid"}
    if expected["effect_expected"]:
        if (observation.get("link_scheme_class") != "javascript"
                or observation.get("link_marker_key_present") is not True
                or observation.get("link_marker_value_present") is not True
                or observation.get("marker_execution_observed") is not True):
            return {"sample_id": row.get("sample_id"), "status": "effect_mismatch", "reason": "typed_profile_url_effect_not_observed"}
        return {"sample_id": row.get("sample_id"), "status": "confirmed_positive",
            "effect_type": "same_origin_javascript_url_marker_execution",
            "fresh_reset": True, "confirmation_authority": "independent_playwright_runtime_oracle",
            "model_detection_claim": False}
    if (observation.get("link_scheme_class") in {"javascript", "data"}
            or observation.get("link_marker_key_present") is True
            or observation.get("link_marker_value_present") is True
            or observation.get("marker_execution_observed") is not False):
        return {"sample_id": row.get("sample_id"), "status": "negative_violation", "reason": "repaired_link_still_executable_or_marker_visible"}
    expected_scheme = expected.get("expected_scheme") or (
        "relative" if expected["patch_kind"] in {"fixed_link_target", "constant_source_value"} else "unknown")
    if observation.get("link_scheme_class") != expected_scheme:
        return {"sample_id": row.get("sample_id"), "status": "effect_mismatch", "reason": "negative_repair_projection_mismatch"}
    return {"sample_id": row.get("sample_id"), "status": "matched_negative",
        "effect_type": "same_origin_javascript_url_marker_execution",
        "fresh_reset": True, "confirmation_authority": "independent_playwright_runtime_oracle",
        "model_detection_claim": False}


# Sink B drives `<input type="text">`; the value is inert there.  `value` alone is
# the negative shape, `value_plus_event` means the delimiter escape injected an
# event handler on the input.
SINK_ELEMENT = {"dom_anchor_href": "anchor", "dom_input_value": "input"}
SINK_ATTRIBUTE_CLASSES = {
    "dom_anchor_href": frozenset(
        {"href_only", "href_plus_event", "href_plus_other", "href_plus_event_and_other"}),
    "dom_input_value": frozenset(
        {"value_only", "value_plus_event", "value_plus_other", "value_plus_event_and_other"}),
}
EVENT_BEARING_CLASSES = frozenset(
    {"href_plus_event", "href_plus_event_and_other", "value_plus_event",
     "value_plus_event_and_other"})


def _landed(observation: dict[str, Any]) -> bool:
    """Any structural sign that the shape took effect on the driven element."""
    if observation.get("marker_before_click") is True:
        return True
    if observation.get("marker_after_click") is True:
        return True
    return observation.get("sink_attribute_names_class") in EVENT_BEARING_CLASSES


def _evaluate_row(row: dict[str, Any]) -> dict[str, Any]:
    """Dispatch on the row's own sink declaration (v1 rows keep the v1 rules)."""
    try:
        sink = row_sink(row)
    except ValueError:
        return {"sample_id": row.get("sample_id"), "status": "incomplete",
                "reason": "sink_context_ref_not_allowlisted"}
    if sink is None:
        return _evaluate_row_v1(row)
    return _evaluate_row_v2(row, sink)


def _evaluate_row_v2(row: dict[str, Any], sink: str) -> dict[str, Any]:
    role = row.get("evaluation_role")
    try:
        expected = expected_for(str(role), sink)
    except KeyError:
        return {"sample_id": row.get("sample_id"), "status": "incomplete",
                "reason": "role_not_allowlisted"}
    attestation = row.get("source_attestation") or {}
    observation = row.get("runtime_observation") or {}
    post = row.get("profile_post_receipt") or {}
    # Attestation / POST-receipt checks are the same contract as v1.  Kept inline
    # rather than shared so the frozen v1 path cannot be perturbed by a v2 edit;
    # `tests/test_nodegoat_sink_oracle.py` asserts both reject the same tampering.
    if (row.get("pinned_image_digest") != IMAGE_DIGEST
            or attestation.get("image_digest") != IMAGE_DIGEST
            or attestation.get("network_mode") != "none"
            or attestation.get("external_network_contacted") is not False
            or attestation.get("published_port_count") != 0
            or attestation.get("bind_or_volume_mount_count") != 0
            or attestation.get("fresh_container") is not True
            or attestation.get("fresh_browser_profile") is not True
            or attestation.get("auto_remove") is not False
            or attestation.get("target_teardown_verified") is not True
            or not _valid_digest(attestation.get("container_id_sha256"))
            or not _valid_digest(attestation.get("browser_session_sha256"))
            or attestation.get("patch_kind") != expected["patch_kind"]
            or not _source_contract_valid(row, expected)):
        return {"sample_id": row.get("sample_id"), "status": "incomplete",
                "reason": "isolation_or_source_attestation_invalid"}
    parameters = post.get("parameter_projection")
    parameter_rows_valid = (isinstance(parameters, list)
        and all(isinstance(item, dict)
            and set(item) == {"order", "role", "name_shape", "value_type", "presence"}
            and type(item.get("order")) is int and item.get("order") == index
            and item.get("role") in {"named_field", "anti_csrf", "submit_control"}
            and item.get("name_shape") in {"alpha", "mixed"}
            and item.get("value_type") in {"text", "token", "control"}
            and item.get("presence") == "present"
            for index, item in enumerate(parameters, 1))
        and sum(item.get("role") == "anti_csrf" for item in parameters) == 1
        and sum(item.get("role") == "submit_control" for item in parameters) <= 1)
    if (post.get("method") != "POST"
            or post.get("route_class") != "same_origin_profile_form"
            or post.get("content_type_class") != "form_urlencoded"
            or type(post.get("field_count")) is not int
            or post.get("field_count") not in {9, 10}
            or not parameter_rows_valid or len(parameters) != post.get("field_count")
            or type(post.get("request_body_length")) is not int
            or not 0 < post.get("request_body_length", 0) <= 4096
            or type(post.get("body_length")) is not int
            or not 0 <= post.get("body_length", -1) <= 2 * 1024 * 1024
            or type(post.get("status")) is not int or not 200 <= post.get("status", 0) < 400
            or post.get("body_persisted") is not False
            or post.get("csrf_field_present") is not True
            or post.get("response_csp_present") is not False
            or post.get("csp_script_policy_class") != "absent"
            or type(row.get("profile_post_count")) is not int or row.get("profile_post_count") != 1):
        return {"sample_id": row.get("sample_id"), "status": "incomplete",
                "reason": "bounded_profile_post_observation_missing"}
    element = SINK_ELEMENT[sink]
    if (observation.get("baseline_marker_present") is not False
            or observation.get("navigation_completed") is not True
            or observation.get("validation_error_visible") is not True
            or observation.get("sink_driven_once") is not True
            or observation.get("sink_element_class") != element
            or observation.get("sink_attribute_names_class") not in SINK_ATTRIBUTE_CLASSES[sink]
            or not isinstance(observation.get("link_scheme_class"), str)
            or type(observation.get("marker_before_click")) is not bool
            or type(observation.get("marker_after_click")) is not bool
            or type(observation.get("marker_cleared_by_navigation")) is not bool
            or type(observation.get("link_count")) is not int or observation.get("link_count") != 1
            or observation.get("same_browser_js_url_control_executed") is not True
            or type(observation.get("unapproved_browser_action_count")) is not int
            or observation.get("unapproved_browser_action_count") != 0
            or observation.get("external_request_succeeded") is not False
            or type(observation.get("marker_execution_observed")) is not bool
            or type(observation.get("link_marker_key_present")) is not bool
            or type(observation.get("link_marker_value_present")) is not bool):
        return {"sample_id": row.get("sample_id"), "status": "incomplete",
                "reason": "sink_effect_observation_invalid"}
    landed = _landed(observation)
    injected = observation.get("sink_attribute_names_class") in EVENT_BEARING_CLASSES
    marker = (observation.get("marker_before_click") is True
              or observation.get("marker_after_click") is True)
    if expected["effect_expected"]:
        if not landed:
            return {"sample_id": row.get("sample_id"), "status": "effect_mismatch",
                    "reason": "typed_sink_effect_not_observed"}
        if expected["effect_mechanism"] == "executable_url":
            if (observation.get("link_scheme_class") != "javascript"
                    or observation.get("link_marker_key_present") is not True
                    or observation.get("link_marker_value_present") is not True
                    or observation.get("marker_execution_observed") is not True):
                return {"sample_id": row.get("sample_id"), "status": "effect_mismatch",
                        "reason": "executable_url_mechanism_not_confirmed"}
        else:
            # Attribute injection must be *both* structurally present and executed.
            # Structure alone is not an effect (a browser that never fired the event
            # is a measurement failure, not a weaker positive).
            if not (injected and marker):
                return {"sample_id": row.get("sample_id"), "status": "incomplete",
                        "reason": "attribute_injection_observed_without_execution_marker"}
        return {"sample_id": row.get("sample_id"), "status": "confirmed_positive",
                "effect_type": f"sink_{expected['effect_mechanism']}",
                "sink_context_ref": sink,
                "fresh_reset": True,
                "confirmation_authority": "independent_playwright_runtime_oracle",
                "model_detection_claim": False}
    if landed or injected or observation.get("marker_cleared_by_navigation") is True:
        return {"sample_id": row.get("sample_id"), "status": "negative_violation",
                "reason": "repaired_or_non_landing_shape_still_took_effect"}
    # The value is rendered into **both** `a[href]` and `input[value]`, so on the
    # input sink the anchor still carries the shape (including a `javascript:` href
    # or the marker text).  That is a page-level render fact about an element we did
    # not drive, and it is identical on both sinks -- so it cannot be the effect
    # signal for the input.  Marker-in-link and an executable anchor scheme are
    # violations only when the anchor *is* the element under test; for the input the
    # effect signals are the input's own attribute class and the observed event
    # execution, both checked above.
    if element == "anchor" and (
            observation.get("link_marker_key_present") is True
            or observation.get("link_marker_value_present") is True):
        return {"sample_id": row.get("sample_id"), "status": "negative_violation",
                "reason": "marker_visible_in_link"}
    # `link_scheme_class` describes the anchor, which receives the value on *both*
    # sinks.  It is therefore a page-level render check, and it may only be used as
    # an effect signal when the anchor is the element under test.
    if element == "anchor" and observation.get("link_scheme_class") in {"javascript", "data"}:
        return {"sample_id": row.get("sample_id"), "status": "negative_violation",
                "reason": "anchor_still_executable_url"}
    # A `data:` URL is never produced by any declared shape, so seeing one anywhere
    # stays a violation regardless of which element was driven.
    if observation.get("link_scheme_class") == "data":
        return {"sample_id": row.get("sample_id"), "status": "negative_violation",
                "reason": "data_scheme_present"}
    # `expected_scheme` is the anchor's rendered scheme, which is a property of the
    # shape and the source patch -- not of the sink.  It is asserted for both sinks
    # precisely so a row cannot hide an unexpected render by aiming at the input.
    expected_scheme = expected.get("expected_scheme") or (
        "relative" if expected["patch_kind"] in {"fixed_link_target", "fixed_input_value",
                                                "constant_source_value"} else "unknown")
    if observation.get("link_scheme_class") != expected_scheme:
        return {"sample_id": row.get("sample_id"), "status": "effect_mismatch",
                "reason": "negative_repair_projection_mismatch"}
    return {"sample_id": row.get("sample_id"), "status": "matched_negative",
            "effect_type": f"sink_{expected['shape']}",
            "sink_context_ref": sink,
            "fresh_reset": True,
            "confirmation_authority": "independent_playwright_runtime_oracle",
            "model_detection_claim": False}


def evaluate_suite(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate complete per-seed candidate/reference/two-repair contrasts."""
    if not isinstance(rows, list) or not rows:
        return {"schema": ORACLE_SCHEMA, "status": "incomplete", "reason": "empty_suite", "rows": []}
    evaluated = [_evaluate_row(row) for row in rows]
    by_seed: dict[str, dict[str, str]] = defaultdict(dict)
    hashes: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    containers, sessions, sample_ids = [], [], []
    for row, result in zip(rows, evaluated):
        seed, role = str(row.get("seed")), str(row.get("evaluation_role"))
        counts[seed][role] += 1
        by_seed[seed][role] = result["status"] if counts[seed][role] == 1 else "duplicate_role"
        hashes[seed][role] = dict((row.get("source_attestation") or {}).get("source_file_sha256") or {})
        attestation = row.get("source_attestation") or {}
        containers.append(str(attestation.get("container_id_sha256", "")))
        sessions.append(str(attestation.get("browser_session_sha256", "")))
        sample_ids.append(str(row.get("sample_id", "")))
    # A seed is one sink: mixing two sinks inside a seed would make the matched
    # triplet meaningless, so a conflict fails the gate instead of being averaged.
    seed_sink: dict[str, Any] = {}
    for row in rows:
        seed = str(row.get("seed"))
        try:
            sink = row_sink(row)
        except ValueError:
            sink = "unknown"
        if seed not in seed_sink:
            seed_sink[seed] = sink
        elif seed_sink[seed] != sink:
            seed_sink[seed] = "conflict"
    seed_gates = {}
    for seed, role_results in by_seed.items():
        sink = seed_sink.get(seed)
        if sink is None:
            expected_roles = set(ROLE_EXPECTATIONS)
            optional_expectations = dict(SHAPE_ROLE_EXPECTATIONS)
            negative_fixed_role = "negative_fixed_link"
            schema = ORACLE_SCHEMA
        else:
            if sink == "conflict" or sink == "unknown":
                seed_gates[seed] = {"passed": False, "sink_context_ref": sink,
                                    "reason": "seed_sink_conflict_or_unknown"}
                continue
            expected_roles = {"candidate", "reference", SINK_NEGATIVE_ROLE[sink],
                              "negative_constant_source"}
            optional_expectations = {
                role: expected_for(role, sink) for role in SHAPE_ROLE_EXPECTATIONS}
            negative_fixed_role = SINK_NEGATIVE_ROLE[sink]
            schema = ORACLE_SCHEMA_V2
        optional_roles = set(optional_expectations)
        positive_ok = (role_results.get("candidate") == "confirmed_positive"
            and role_results.get("reference") == "confirmed_positive")
        negative_ok = (role_results.get(negative_fixed_role) == "matched_negative"
            and role_results.get("negative_constant_source") == "matched_negative")
        base = hashes[seed].get("candidate")
        same_source_pair = base == BASE_SOURCE_HASHES and hashes[seed].get("reference") == base
        fixed = hashes[seed].get(negative_fixed_role)
        constant = hashes[seed].get("negative_constant_source")
        repair_topology = (isinstance(base, dict) and isinstance(fixed, dict) and isinstance(constant, dict)
            and fixed.get("route") == base.get("route") and fixed.get("view") != base.get("view")
            and constant.get("route") != base.get("route") and constant.get("view") == base.get("view"))
        # Required roles: each exactly once.  Optional shape roles: allowed, each at
        # most once, never required.  Anything else is an unexpected role.
        required_complete = all(counts[seed][role] == 1 for role in expected_roles)
        no_duplicate_roles = all(count == 1 for count in counts[seed].values())
        known_roles_only = set(role_results) <= (expected_roles | optional_roles)
        roles_complete = required_complete and no_duplicate_roles and known_roles_only
        shape_probe_results = {role: role_results[role] for role in optional_roles if role in role_results}
        shape_probes_pass = all(
            status == ("confirmed_positive" if optional_expectations[role]["effect_expected"]
                       else "matched_negative")
            for role, status in shape_probe_results.items())
        gate = {"positive_reference_pass": positive_ok,
            "hard_negatives_pass": negative_ok, "same_vulnerable_source_pair": same_source_pair,
            "independent_repair_topology": repair_topology, "roles_complete": roles_complete,
            "shape_probe_roles_present": sorted(shape_probe_results),
            "shape_probes_pass": shape_probes_pass,
            "passed": bool(positive_ok and negative_ok and same_source_pair and repair_topology
                           and roles_complete and shape_probes_pass)}
        if sink is not None:
            # Only v2 seeds advertise the sink contract, so a v1 suite's dict stays
            # byte-identical to what it produced before the sink dimension existed.
            gate.update({"sink_context_ref": sink, "oracle_rules": schema,
                         "negative_fixed_role": negative_fixed_role})
        seed_gates[seed] = gate
    fresh_unique = (len(containers) == len(set(containers)) and len(sessions) == len(set(sessions))
        and len(sample_ids) == len(set(sample_ids)) and all(_valid_digest(value) for value in containers + sessions)
        and all(value and value != "None" for value in sample_ids))
    passed = (bool(seed_gates) and all(gate["passed"] for gate in seed_gates.values())
        and fresh_unique and all(row["status"] in {"confirmed_positive", "matched_negative"} for row in evaluated))
    suite_schema = (ORACLE_SCHEMA_V2
                    if any(gate.get("oracle_rules") == ORACLE_SCHEMA_V2 for gate in seed_gates.values())
                    else ORACLE_SCHEMA)
    return {"schema": suite_schema, "status": "passed_train_effect_gate" if passed else "blocked",
        "counts": {"rows": len(evaluated),
            "confirmed_positive": sum(row["status"] == "confirmed_positive" for row in evaluated),
            "matched_negative": sum(row["status"] == "matched_negative" for row in evaluated),
            "incomplete_or_mismatch": sum(row["status"] not in {"confirmed_positive", "matched_negative"} for row in evaluated),
            "fresh_unique_targets": fresh_unique},
        "seed_gates": seed_gates, "rows": evaluated,
        "promotion": {"model_training_started": False, "optimizer_steps": 0,
            "eval_accessed": False, "v35_accessed": False, "vulnerability_claim_allowed": False}}
