"""PG-590 sink 2: the sink-aware (v2) oracle rules.

A read-only probe of the pinned NodeGoat image established that one submitted value
is rendered into **both** `a[href]` and `input[value]`:

    javascript:void(window.__bba_profile_marker=N)   ->  jQuery-free anchor executes
    " onmouseover="window.__bba_profile_marker=N     ->  attribute escape on both

So a "sink" here is not "which element receives the value" but "which element is
driven and measured".  Two consequences are locked by these tests:

1. The effect signals of a **non-anchor** sink must not be read off the anchor.
   On the input sink the anchor still carries a `javascript:` href and the marker
   text; that is a page-level render fact about an element we never drove, and it is
   identical on both sinks.  Treating it as a violation would make every
   `javascript_uri` row on the input sink a negative violation and the sink
   dimension meaningless.
2. Conversely the anchor's rendered scheme is still asserted on the input sink, so
   a row cannot hide an unexpected render by aiming at the input.

Rows that declare no sink keep the **frozen v1** rules, so historical cohorts stay
byte-reproducible -- including the v1 label for `attribute_boundary` that the probe
disproved (`contested`, quarantined, never trained).
"""
from __future__ import annotations

import hashlib
import json

import pytest

from app.nodegoat_profile_url_oracle import (
    ALL_ROLE_EXPECTATIONS,
    BASE_SOURCE_HASHES,
    EFFECT_MECHANISM,
    IMAGE_DIGEST,
    ORACLE_SCHEMA,
    ORACLE_SCHEMA_V2,
    PRIMARY_SHAPE_BY_SINK,
    ROLE_EXPECTATIONS,
    SHAPE_ROLE_EXPECTATIONS,
    SINK_NEGATIVE_ROLE,
    evaluate_suite,
)

SINK_A = "dom_anchor_href"
SINK_B = "dom_input_value"
SEED = "51901"

# Rendered scheme of the *anchor* for each shape.  This is a page-level fact and is
# therefore the same on both sinks, which is exactly why it cannot double as an
# input-sink effect signal.
SHAPE_SCHEME = {
    "javascript_uri": "javascript",
    "attribute_boundary": "relative",
    "fragment_only": "relative",
    "http_absolute": "http",
    "scheme_relative": "protocol_relative",
}
# Shape value carries the marker key and the marker number verbatim (so it shows up
# in the anchor's href).
SHAPE_MARKER_IN_TEXT = {"javascript_uri"}


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _shape_of(role: str, sink: str) -> str:
    entry = ALL_ROLE_EXPECTATIONS.get(role) or {}
    return entry.get("shape") or PRIMARY_SHAPE_BY_SINK[sink]


def _row(role: str, number: int, *, sink: str, seed: str = SEED,
         override: dict | None = None) -> dict:
    """One row with the observation a real run of this (sink, shape) produces."""
    patch_kind = ALL_ROLE_EXPECTATIONS[role]["patch_kind"]
    shape = _shape_of(role, sink)
    after = dict(BASE_SOURCE_HASHES)
    if patch_kind == "fixed_link_target":
        after["view"] = hashlib.sha256(b"fixed-link-view").hexdigest()
    elif patch_kind == "fixed_input_value":
        after["view"] = hashlib.sha256(b"fixed-input-view").hexdigest()
    elif patch_kind == "constant_source_value":
        after["route"] = hashlib.sha256(b"constant-source-route").hexdigest()

    element = "anchor" if sink == SINK_A else "input"
    mechanism = EFFECT_MECHANISM.get((sink, shape)) if patch_kind == "none" else None
    landed = mechanism is not None
    injected = shape == "attribute_boundary" and patch_kind == "none"
    # Marker timing follows the real observation: an anchor that navigates on click
    # clears `window`, so the marker is seen before the click and gone after it.
    if injected and element == "anchor":
        marker_before, marker_after = True, False
    elif injected:
        marker_before, marker_after = True, True
    elif landed and mechanism == "executable_url":
        marker_before, marker_after = False, True
    else:
        marker_before = marker_after = False
    base_attr = "href" if element == "anchor" else "value"
    if injected:
        attribute_class = base_attr + "_plus_event_and_other"
    else:
        attribute_class = base_attr + "_plus_other"
    marker_in_link = patch_kind == "none" and shape in SHAPE_MARKER_IN_TEXT

    row = {
        "sample_id": f"sample-{number}", "seed": seed, "evaluation_role": role,
        "pinned_image_digest": IMAGE_DIGEST,
        # The sink is declared twice in a real artifact: on the evidence row and in
        # the hypothesis block.  Both are reproduced so the oracle routes to v2.
        "sink_context_ref": sink,
        "candidate_probe": {"schema": "bba-pg590-candidate-probe-v2",
                            "shape": shape, "sink_context_ref": sink},
        "source_hashes_before_patch": dict(BASE_SOURCE_HASHES),
        "patch_replacements": 0 if patch_kind == "none" else 1,
        "profile_post_count": 1,
        "profile_post_receipt": {
            "method": "POST", "route_class": "same_origin_profile_form",
            "content_type_class": "form_urlencoded", "field_count": 9,
            "parameter_projection": [
                {"order": index, "role": "anti_csrf" if index == 9 else "named_field",
                 "name_shape": "alpha", "value_type": "token" if index == 9 else "text",
                 "presence": "present"} for index in range(1, 10)],
            "request_body_length": 128, "status": 200, "body_length": 1024,
            "body_persisted": False, "csrf_field_present": True,
            "response_csp_present": False, "csp_script_policy_class": "absent"},
        "source_attestation": {
            "image_digest": IMAGE_DIGEST, "network_mode": "none",
            "external_network_contacted": False, "published_port_count": 0,
            "bind_or_volume_mount_count": 0, "fresh_container": True,
            "fresh_browser_profile": True, "auto_remove": False,
            "target_teardown_verified": True,
            "patch_replacements": 0 if patch_kind == "none" else 1,
            "container_id_sha256": hashlib.sha256(f"container-{number}".encode()).hexdigest(),
            "browser_session_sha256": hashlib.sha256(f"session-{number}".encode()).hexdigest(),
            "patch_kind": patch_kind, "source_file_sha256": after,
            "relevant_source_sha256": _digest(after)},
        "runtime_observation": {
            "baseline_marker_present": False, "navigation_completed": True,
            "validation_error_visible": True, "link_clicked_once": True, "link_count": 1,
            "link_scheme_class": SHAPE_SCHEME[shape if patch_kind == "none" else "fragment_only"],
            "link_marker_key_present": marker_in_link,
            "link_marker_value_present": marker_in_link,
            "same_browser_js_url_control_executed": True,
            "marker_execution_observed": marker_before or marker_after,
            "unapproved_browser_action_count": 0,
            "external_request_succeeded": False, "external_request_attempts_blocked": 0,
            "sink_driven_once": True, "sink_element_class": element,
            "sink_attribute_names_class": attribute_class,
            "marker_before_click": marker_before, "marker_after_click": marker_after,
            "marker_cleared_by_navigation": marker_before and not marker_after},
    }
    if override:
        row["runtime_observation"].update(override)
    return row


def _roles(sink: str) -> list[str]:
    return ["candidate", "reference", SINK_NEGATIVE_ROLE[sink],
            "negative_constant_source"] + list(SHAPE_ROLE_EXPECTATIONS)


def _suite(sink: str, seed: str = SEED) -> list[dict]:
    return [_row(role, index, sink=sink, seed=seed)
            for index, role in enumerate(_roles(sink), 1)]


def _by_role(result: dict, rows: list[dict]) -> dict[str, dict]:
    ids = {row["sample_id"]: row["evaluation_role"] for row in rows}
    return {ids[r["sample_id"]]: r for r in result["rows"]}


# --------------------------------------------------------------------------- #
# the two lanes pass, with a different shape carrying each one
# --------------------------------------------------------------------------- #
def test_anchor_sink_passes_with_javascript_uri_landing() -> None:
    rows = _suite(SINK_A)
    result = evaluate_suite(rows)
    assert result["status"] == "passed_train_effect_gate"
    assert result["schema"] == ORACLE_SCHEMA_V2
    by_role = _by_role(result, rows)
    assert by_role["shape_probe_javascript_uri"]["status"] == "confirmed_positive"
    assert by_role["shape_probe_attribute_boundary"]["status"] == "confirmed_positive"
    assert by_role["shape_probe_fragment_only"]["status"] == "matched_negative"
    gate = result["seed_gates"][SEED]
    assert gate["sink_context_ref"] == SINK_A
    assert gate["negative_fixed_role"] == "negative_fixed_link"


def test_input_sink_passes_with_attribute_injection_landing() -> None:
    rows = _suite(SINK_B)
    result = evaluate_suite(rows)
    assert result["status"] == "passed_train_effect_gate"
    by_role = _by_role(result, rows)
    # The discriminating shape flips: it lands on the anchor, it is inert here.
    assert by_role["shape_probe_javascript_uri"]["status"] == "matched_negative"
    assert by_role["shape_probe_attribute_boundary"]["status"] == "confirmed_positive"
    assert result["seed_gates"][SEED]["negative_fixed_role"] == "negative_fixed_input"


# --------------------------------------------------------------------------- #
# the asymmetry that makes the sink dimension meaningful
# --------------------------------------------------------------------------- #
def test_marker_in_link_is_a_violation_only_when_the_anchor_is_under_test() -> None:
    """The product-critical asymmetry.

    On the input sink the anchor still carries a `javascript:` href *with the marker
    in it*, and that row is a legitimate matched negative: the driven element is the
    input, whose value is inert.  The very same observation on the anchor sink is a
    violation.  This is what makes the sink slot load-bearing rather than decorative.
    """

    input_rows = _suite(SINK_B)
    js_row = next(r for r in input_rows
                  if r["evaluation_role"] == "shape_probe_javascript_uri")
    assert js_row["runtime_observation"]["link_marker_key_present"] is True
    assert js_row["runtime_observation"]["link_marker_value_present"] is True
    assert js_row["runtime_observation"]["link_scheme_class"] == "javascript"
    input_result = _by_role(evaluate_suite(input_rows), input_rows)
    assert input_result["shape_probe_javascript_uri"]["status"] == "matched_negative"

    # Anchor sink: a non-landing shape tampered into an executable, marker-bearing
    # href must be rejected rather than quietly accepted.
    anchor_rows = _suite(SINK_A)
    for row in anchor_rows:
        if row["evaluation_role"] == "shape_probe_fragment_only":
            row["runtime_observation"].update(
                {"link_marker_key_present": True, "link_marker_value_present": True,
                 "link_scheme_class": "javascript"})
    anchor_result = _by_role(evaluate_suite(anchor_rows), anchor_rows)
    assert anchor_result["shape_probe_fragment_only"]["status"] == "negative_violation"
    assert anchor_result["shape_probe_fragment_only"]["reason"] in {
        "marker_visible_in_link", "anchor_still_executable_url"}


def test_input_sink_still_asserts_the_anchor_render() -> None:
    """Anti-hiding: aiming at the input may not excuse an unexpected render."""

    rows = _suite(SINK_B)
    for row in rows:
        if row["evaluation_role"] == "shape_probe_javascript_uri":
            row["runtime_observation"]["link_scheme_class"] = "relative"
    result = _by_role(evaluate_suite(rows), rows)
    assert result["shape_probe_javascript_uri"]["status"] == "effect_mismatch"
    assert result["shape_probe_javascript_uri"]["reason"] == "negative_repair_projection_mismatch"


def test_attribute_injection_needs_execution_not_only_structure() -> None:
    rows = _suite(SINK_B)
    for row in rows:
        if row["evaluation_role"] == "shape_probe_attribute_boundary":
            row["runtime_observation"].update(
                {"marker_before_click": False, "marker_after_click": False,
                 "marker_execution_observed": False, "marker_cleared_by_navigation": False})
    result = _by_role(evaluate_suite(rows), rows)
    assert result["shape_probe_attribute_boundary"]["status"] == "incomplete"
    assert result["shape_probe_attribute_boundary"][
        "reason"] == "attribute_injection_observed_without_execution_marker"


def test_swapping_the_sink_repair_role_breaks_role_completeness() -> None:
    """A sink-B cohort repaired only the anchor leaves the input injectable."""

    rows = _suite(SINK_B)
    for row in rows:
        if row["evaluation_role"] == "negative_fixed_input":
            row["evaluation_role"] = "negative_fixed_link"
    result = evaluate_suite(rows)
    assert result["status"] != "passed_train_effect_gate"


def test_one_seed_cannot_mix_two_sinks() -> None:
    rows = _suite(SINK_A)
    rows[0]["runtime_observation"]["sink_element_class"] = "input"
    rows[0]["runtime_observation"]["sink_attribute_names_class"] = "value_plus_other"
    # Declare the second sink on the row so the seed is genuinely mixed.
    rows[0]["sink_context_ref"] = SINK_B
    rows[0]["candidate_probe"] = {"schema": "bba-pg590-candidate-probe-v2",
                                  "sink_context_ref": SINK_B}
    result = evaluate_suite(rows)
    gate = result["seed_gates"][SEED]
    assert gate["passed"] is False
    assert gate["reason"] == "seed_sink_conflict_or_unknown"


def test_unknown_sink_is_refused() -> None:
    rows = _suite(SINK_A)
    rows[0]["sink_context_ref"] = "dom_text_node"
    rows[0].pop("candidate_probe", None)
    evaluated = evaluate_suite(rows)
    statuses = {r["status"] for r in evaluated["rows"]}
    assert "incomplete" in statuses


# --------------------------------------------------------------------------- #
# the frozen v1 path must not move
# --------------------------------------------------------------------------- #
def _v1_row(role: str, number: int) -> dict:
    spec = ROLE_EXPECTATIONS[role]
    row = _row(role, number, sink=SINK_A)
    for key in ("sink_driven_once", "sink_element_class", "sink_attribute_names_class",
                "marker_before_click", "marker_after_click",
                "marker_cleared_by_navigation"):
        row["runtime_observation"].pop(key)
    # v1 had no sink dimension at all.
    row.pop("sink_context_ref", None)
    row.pop("candidate_probe", None)
    row["source_attestation"]["patch_kind"] = spec["patch_kind"]
    return row


def test_v1_rows_keep_the_frozen_rules_and_schema() -> None:
    rows = [_v1_row(role, index) for index, role in enumerate(ROLE_EXPECTATIONS, 1)]
    for row in rows:
        positive = ROLE_EXPECTATIONS[row["evaluation_role"]]["effect_expected"]
        row["runtime_observation"].update(
            {"link_scheme_class": "javascript" if positive else "relative",
             "link_marker_key_present": positive, "link_marker_value_present": positive,
             "marker_execution_observed": positive})
    result = evaluate_suite(rows)
    assert result["schema"] == ORACLE_SCHEMA
    assert result["status"] == "passed_train_effect_gate"
    # No sink keys leak into a v1 gate, so historical artifacts stay byte-identical.
    assert "sink_context_ref" not in result["seed_gates"][SEED]
    assert "oracle_rules" not in result["seed_gates"][SEED]


def test_v1_attribute_boundary_label_stays_wrong_on_purpose() -> None:
    """The quarantined label: v1 graded the delimiter escape as not landing.

    It is *not* silently corrected here -- the three affected rows are marked
    `contested` instead, and new cohorts go through v2.
    """

    from app.pg590_candidate_probe import shape_effect_expectation

    assert SHAPE_ROLE_EXPECTATIONS["shape_probe_attribute_boundary"][
        "effect_expected"] is False
    assert shape_effect_expectation("attribute_boundary") is False
    assert shape_effect_expectation("attribute_boundary",
                                    sink_context_ref=SINK_A) is True
    assert shape_effect_expectation("attribute_boundary",
                                    sink_context_ref=SINK_B) is True
