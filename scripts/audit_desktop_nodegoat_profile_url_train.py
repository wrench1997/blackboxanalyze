"""Read-only integrity and contract audit for the profile URL TRAIN artifacts."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.audit_web_observation import SUCCESSOR_INPUT_SCHEMA, encode_successor
from app.nodegoat_profile_url_oracle import ALL_ROLE_EXPECTATIONS, evaluate_suite
from app.pg331_web_tokenizer import tokenize_web_observation
from app.pg590_candidate_probe import TARGET_SLOT_ORDER_WITH_SINK
from scripts.desktop_train_browser_source import (
    COLLECTOR_ID as BROWSER_SOURCE_COLLECTOR_ID,
    COLLECTOR_SCHEMA as BROWSER_SOURCE_COLLECTOR_SCHEMA,
    UNMATCHED_DOM_REASONS,
    UNMATCHED_RUNTIME_REASONS,
)
from scripts.run_desktop_nodegoat_profile_url_train import (
    DEFAULT_SHAPE, OUTPUT_ROOT, RAW_DENY, RUNNER_VERSION, SCHEMA,
    SHAPE_ROLE_SHAPES, TARGET_SLOT_ORDER, TARGET_SLOT_PROVENANCE, _canonical,
    _full_rule_ir_target, render_rule_ir_target_tokens, rule_ir_target_for_shape,
)

# Stated here, not imported, so a collector-side widening of the training set is caught
# by the audit instead of being silently blessed.  These mirror the PG-590 1b contract:
# a pre-probe example is (page captured before the probe, hypothesis) -> target, so only
# roles whose outcome that pair decides may contribute training rows.  A repaired-source
# control only becomes distinguishable after the POST, so it is evaluator-only evidence.
EXPECTED_PRE_PROBE_ELIGIBLE = frozenset({
    "candidate",
    "reference",
    "shape_probe_javascript_uri",
    "shape_probe_attribute_boundary",
    "shape_probe_fragment_only",
    "shape_probe_http_absolute",
    "shape_probe_scheme_relative",
})
EXPECTED_PRE_PROBE_EXCLUDED = frozenset({
    "negative_fixed_link",
    "negative_fixed_input",
    "negative_constant_source",
})


def _row_sink(target_row: dict[str, Any]) -> str | None:
    """The sink a row declares, or None for a pre-v2 (13-slot) row.

    Read from the row's own probe so a historical v1 cohort is always audited
    against the contract it was collected under.
    """
    probe = target_row.get("candidate_probe")
    sink = probe.get("sink_context_ref") if isinstance(probe, dict) else None
    if sink is None:
        sink = target_row.get("sink_context_ref")
    return sink if isinstance(sink, str) else None


def _expected_target_for(target_row: dict[str, Any], status: str) -> dict[str, Any]:
    """Rebuild the expected target for one row from its declared shape **and sink**.

    A shape probe's negative means "this shape does not land", so it is not a
    negative control.  Every other role keeps the pre-1b meaning where a
    `matched_negative` came from a repaired source.
    """
    shape = target_row.get("candidate_shape", DEFAULT_SHAPE)
    sink = _row_sink(target_row)
    if target_row.get("evaluation_role") in SHAPE_ROLE_SHAPES:
        return rule_ir_target_for_shape(
            shape, effect_observed=status == "confirmed_positive",
            sink_context_ref=sink)
    return _full_rule_ir_target(status, shape, sink_context_ref=sink)


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("artifact_not_object:" + path.name)
    return value


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _target_slot_mismatches(
    target_by_id: dict[str, dict[str, Any]],
    input_rows: list[dict[str, Any]],
    oracle_status: dict[str, str],
    *,
    gate_passed: bool,
) -> list[str]:
    """Validate the 13-slot Rule-IR targets against an independently rebuilt map.

    Extracted from the main audit so the slot contract can be unit-tested without
    constructing a full run artifact.
    """
    mismatches: list[str] = []
    expected_targets: dict[str, dict[str, Any]] = {}
    if gate_passed:
        expected_targets = {
            sample_id: _expected_target_for(row, oracle_status[sample_id])
            for sample_id, row in target_by_id.items()
            if oracle_status.get(sample_id) in {"confirmed_positive", "matched_negative"}
        }
    if _identical_input_target_conflict(input_rows, expected_targets):
        mismatches.append("oracle_targets_conflict_for_identical_model_input")
    for sample_id, row in target_by_id.items():
        tokens = row.get("target_tokens") or []
        if expected_targets:
            expected_rule_ir = expected_targets.get(sample_id)
            expected = (render_rule_ir_target_tokens(expected_rule_ir)
                        if expected_rule_ir else ["[TARGET_BOS]", "[TARGET_EOS]"])
            if tokens != expected:
                mismatches.append("target_label_oracle_mismatch:" + sample_id)
            # The declared target object and its provenance must agree with the
            # emitted tokens; otherwise a row could carry a valid token list but
            # a different (or unlabelled) slot map.
            if expected_rule_ir:
                # Slot list derived from the row's *own* sink declaration, so a v1
                # row is checked against 13 slots and a v2 row against 14.  The
                # probe block is not always persisted beside the target row (only
                # `sink_context_ref` is), so the sink -- not the probe -- decides.
                order = (list(TARGET_SLOT_ORDER_WITH_SINK) if _row_sink(row) is not None
                         else list(TARGET_SLOT_ORDER))
                provenance = {slot: TARGET_SLOT_PROVENANCE[slot] for slot in order}
                if row.get("target") != expected_rule_ir:
                    mismatches.append("target_slot_map_mismatch:" + sample_id)
                if row.get("slot_provenance") != provenance:
                    mismatches.append("target_slot_provenance_mismatch:" + sample_id)
                if row.get("slot_order") != order:
                    mismatches.append("target_slot_order_mismatch:" + sample_id)
                if len(expected_rule_ir) != len(order) or set(expected_rule_ir) != set(order):
                    mismatches.append("target_slot_count_mismatch:" + sample_id)
        elif tokens:
            mismatches.append("premature_oracle_target_emission:" + sample_id)
        if row.get("included_in_model_context") is not False or row.get("included_in_model_trace") is not False:
            mismatches.append("target_sidecar_boundary_mismatch:" + sample_id)
    return mismatches


def _expected_report_status(scope: str, oracle_status: str) -> str:
    if oracle_status != "passed_train_effect_gate":
        return "typed_effect_gate_blocked"
    if scope == "single_seed_pilot":
        return "single_seed_diagnostic_passed"
    if scope == "three_seed_train_cohort":
        return "typed_effect_cohort_passed"
    return "unknown_scope"


def _identical_input_target_conflict(input_rows: list[dict[str, Any]],
                                    expected_targets: dict[str, dict[str, Any]]) -> bool:
    """Reject contradictory oracle-derived labels for identical *training* inputs.

    Two identities matter and must not be conflated:

    * ``input_sha256`` -- the page-observation identity produced by
      ``encode_successor``.  Its meaning is unchanged.
    * ``train_input_sha256`` -- the training-example identity, which also covers
      the ``candidate_probe`` hypothesis.  PG-590 1b evaluates several shapes at
      the same parameter position, so two rows may share a page but differ in the
      shape they are asking about; those are *different* training examples and are
      allowed to carry different targets.

    The check therefore compares the full 13-slot target per training-example
    identity.  Rows without a hypothesis block fall back to the page identity, so
    pre-1b cohorts keep exactly the old semantics.
    """
    actions_by_input: dict[str, set[str]] = {}
    for row in input_rows:
        sample_id = str(row.get("sample_id"))
        model_input = row.get("input") if isinstance(row.get("input"), dict) else {}
        identity = (row.get("train_input_sha256")
                    or model_input.get("train_input_sha256")
                    or model_input.get("input_sha256"))
        target = expected_targets.get(sample_id)
        if not isinstance(identity, str) or not identity or not isinstance(target, dict) or not target:
            continue
        actions_by_input.setdefault(identity, set()).add(_canonical(target).hex())
    return any(len(actions) > 1 for actions in actions_by_input.values())


def _whole_page_input_contract_mismatches(inputs: dict[str, Any],
                                          input_rows: list[dict[str, Any]]) -> list[str]:
    """Require both the dataset declaration and every row to use current v3."""
    mismatches = []
    contract = inputs.get("model_input_contract")
    if not isinstance(contract, dict) or contract.get("whole_page_input_schema") != SUCCESSOR_INPUT_SCHEMA:
        mismatches.append("whole_page_input_schema_contract_mismatch")
    if (not isinstance(contract, dict)
            or contract.get("javascript_source") != "same_task_chromium_cdp_debugger_script_source"
            or contract.get("source_capture_receipt_schema") != BROWSER_SOURCE_COLLECTOR_SCHEMA
            or contract.get("source_capture_receipt_required") is not True):
        mismatches.append("browser_javascript_collection_contract_mismatch")
    for row in input_rows:
        model_input = row.get("input") if isinstance(row.get("input"), dict) else {}
        if model_input.get("schema") != SUCCESSOR_INPUT_SCHEMA:
            mismatches.append("stale_or_invalid_model_input_schema:" + str(row.get("sample_id")))
    return mismatches


def _browser_source_capture_receipt_mismatches(row: dict[str, Any],
                                               evidence_row: dict[str, Any]) -> list[str]:
    receipt = row.get("browser_source_capture_receipt")
    model_input = row.get("input") if isinstance(row.get("input"), dict) else {}
    observations = model_input.get("observations") if isinstance(model_input.get("observations"), dict) else {}
    javascript = observations.get("javascript_surface") if isinstance(observations.get("javascript_surface"), dict) else {}
    source_attestation = evidence_row.get("source_attestation") if isinstance(evidence_row.get("source_attestation"), dict) else {}
    if not isinstance(receipt, dict):
        return ["browser_source_capture_receipt_missing"]
    expected = {
        "schema": BROWSER_SOURCE_COLLECTOR_SCHEMA,
        "collector": "playwright_cdp_debugger_script_parsed",
        "script_source_method": "Debugger.getScriptSource",
        "same_task_main_frame": True,
        "side_fetch_count": 0,
        "network_replay_count": 0,
        "raw_source_persisted": False,
        "input_schema": SUCCESSOR_INPUT_SCHEMA,
        "input_sha256": model_input.get("input_sha256"),
        "source_coverage": javascript.get("source_coverage_class"),
        "captured_script_count": javascript.get("captured_script_count"),
        "omitted_script_count": javascript.get("omitted_script_count"),
    }
    mismatches = ["browser_source_capture_receipt_mismatch:" + key
        for key, value in expected.items() if receipt.get(key) != value]
    if (receipt.get("page_session_sha256") != source_attestation.get("browser_session_sha256")
            or not isinstance(receipt.get("page_session_sha256"), str)
            or len(receipt["page_session_sha256"]) != 64):
        mismatches.append("browser_source_capture_session_binding_mismatch")
    state = receipt.get("script_dom_binding_state")
    if state not in {"matched_by_url_and_source_fingerprint", "partial"}:
        mismatches.append("browser_source_capture_binding_state_invalid")
    if javascript.get("source_coverage_class") == "parsed_main_frame_scripts" and state != "matched_by_url_and_source_fingerprint":
        mismatches.append("browser_source_capture_complete_state_mismatch")
    count_fields = ("dom_script_element_count", "runtime_script_count", "matched_inline_count",
        "inventory_truncated_count", "source_unavailable_count", "matched_external_count",
        "unmatched_dom_count", "unmatched_runtime_count")
    if any(type(receipt.get(field)) is not int or receipt[field] < 0 for field in count_fields):
        mismatches.append("browser_source_capture_counts_invalid")
    elif (receipt["matched_inline_count"] + receipt["matched_external_count"] > receipt["runtime_script_count"]
            or receipt["unmatched_runtime_count"] != receipt["runtime_script_count"]
                - receipt["matched_inline_count"] - receipt["matched_external_count"]):
        mismatches.append("browser_source_capture_counts_inconsistent")
    reasons = receipt.get("unmatched_runtime_reason_counts")
    if (not isinstance(reasons, dict) or set(reasons) != set(UNMATCHED_RUNTIME_REASONS)
            or any(type(reasons.get(key)) is not int or reasons[key] < 0 for key in UNMATCHED_RUNTIME_REASONS)
            or sum(reasons.values()) != receipt.get("unmatched_runtime_count")):
        mismatches.append("browser_source_capture_reason_counts_invalid")
    # Added as an optional, additive receipt detail so older immutable v2 rows
    # remain auditable. New runner rows always include the full bounded taxonomy.
    dom_reasons = receipt.get("unmatched_dom_reason_counts")
    if dom_reasons is not None and (
            not isinstance(dom_reasons, dict)
            or set(dom_reasons) != set(UNMATCHED_DOM_REASONS)
            or any(type(dom_reasons.get(key)) is not int or dom_reasons[key] < 0
                for key in UNMATCHED_DOM_REASONS)
            or sum(dom_reasons.values()) != receipt.get("unmatched_dom_count")):
        mismatches.append("browser_source_capture_dom_reason_counts_invalid")
    return mismatches


def _source_collection_protocol_mismatches(protocol: dict[str, Any]) -> list[str]:
    expected = {
        "receipt_schema": BROWSER_SOURCE_COLLECTOR_SCHEMA,
        "collector": BROWSER_SOURCE_COLLECTOR_ID,
        "source_method": "Debugger.getScriptSource",
        "same_task_main_frame": True,
        "side_fetches": False,
    }
    if protocol.get("runner_version") != RUNNER_VERSION:
        return ["runner_version_mismatch"]
    if protocol.get("javascript_collection") != expected:
        return ["javascript_source_collection_protocol_mismatch"]
    return []


def _pre_probe_training_set_mismatches(inputs: dict[str, Any],
                                       input_rows: list[dict[str, Any]],
                                       evidence_rows: list[dict[str, Any]]) -> list[str]:
    """Verify the pre-probe training set is exactly the declared role subset.

    PG-590 1b trains on (page-before-the-probe, hypothesis).  Only roles whose outcome is
    decided by that pair may enter the training inputs; a repaired-source control only
    becomes distinguishable *after* the POST, so admitting it would give one input two
    contradictory targets.

    The expected role sets are stated here rather than imported from the collector, so a
    silent widening of the training set on the collector side is caught instead of being
    blessed.  Every excluded case must still exist as evaluator evidence, which keeps the
    typed oracle gate honest.
    """
    reasons: list[str] = []
    contract = inputs.get("pre_probe_contract")
    if not isinstance(contract, dict):
        return ["pre_probe_contract_missing"]
    evidence_by_id = {str(row.get("sample_id")): row for row in evidence_rows}
    evidence_roles = {str(row.get("evaluation_role")) for row in evidence_rows}
    declared_eligible = contract.get("eligible_roles")
    declared_excluded = contract.get("excluded_roles")
    if declared_eligible != sorted(EXPECTED_PRE_PROBE_ELIGIBLE):
        reasons.append("pre_probe_eligible_roles_mismatch")
    # The exclusion list is a function of the cohort, not of the collector's global
    # role universe: a sink-B cohort repairs a different element and therefore has a
    # different negative role.  What must hold is that every role the cohort actually
    # uses is *classified*, and that no post-probe-only role leaks into training.
    if not isinstance(declared_excluded, list):
        reasons.append("pre_probe_excluded_roles_mismatch")
    else:
        declared_excluded_set = {str(role) for role in declared_excluded}
        allowed_excluded = set(ALL_ROLE_EXPECTATIONS) - set(EXPECTED_PRE_PROBE_ELIGIBLE)
        if not declared_excluded_set <= allowed_excluded:
            reasons.append("pre_probe_excluded_role_not_recognized")
        unclassified = ((evidence_roles | declared_excluded_set)
                        - set(EXPECTED_PRE_PROBE_ELIGIBLE) - declared_excluded_set)
        if unclassified:
            reasons.append("pre_probe_cohort_role_unclassified:"
                           + ",".join(sorted(unclassified)))
        if declared_excluded != sorted(declared_excluded_set):
            reasons.append("pre_probe_excluded_roles_not_sorted")
    if contract.get("excluded_cases_remain_in_evidence_and_oracle") is not True:
        reasons.append("pre_probe_excluded_cases_not_retained_as_evidence")

    # Every excluded case must be recorded with a reason, so "excluded" is never an
    # unexplained gap that could hide a deleted control.
    recorded_excluded: set[str] = set()
    for entry in contract.get("excluded_cases") or []:
        if not isinstance(entry, dict) or not entry.get("reason"):
            reasons.append("pre_probe_exclusion_without_reason")
            continue
        recorded_excluded.add(str(entry.get("sample_id")))
    roles_by_id: dict[str, set[str]] = {}
    for sample_id, row in evidence_by_id.items():
        roles_by_id.setdefault(str(row.get("evaluation_role")), set()).add(sample_id)
    for role in sorted(EXPECTED_PRE_PROBE_EXCLUDED & evidence_roles):
        if not roles_by_id.get(role, set()) & recorded_excluded:
            reasons.append("pre_probe_excluded_case_unrecorded:" + role)

    input_roles = set()
    for row in input_rows:
        sample_id = str(row.get("sample_id"))
        evidence_row = evidence_by_id.get(sample_id)
        if evidence_row is None:
            reasons.append("pre_probe_row_without_evidence:" + sample_id)
            continue
        role = str(evidence_row.get("evaluation_role"))
        input_roles.add(role)
        if role not in EXPECTED_PRE_PROBE_ELIGIBLE:
            reasons.append("post_probe_only_role_in_training_inputs:" + role)
        if row.get("pre_probe_train_eligible") is not True:
            reasons.append("training_row_not_marked_pre_probe_eligible:" + sample_id)
    # Every eligible role present in the cohort must actually contribute training rows.
    for role in sorted(EXPECTED_PRE_PROBE_ELIGIBLE & evidence_roles):
        if role not in input_roles:
            reasons.append("pre_probe_eligible_role_missing_from_training_inputs:" + role)
    return reasons


def _expected_preflight_for_row(*, row: dict[str, Any], model_input: dict[str, Any],
                                contract: dict[str, Any],
                                compatibility) -> dict[str, Any]:
    """Recompute the preflight using the contract the row actually claims.

    Two Model A contracts coexist and every row records which one produced its
    preflight.  The flat decoder window is the original contract; the chunk-aware
    candidate additionally gates the hypothesis block spliced into the plan.  Checking
    a chunked row against the flat contract would report a mismatch that is really a
    mode confusion rather than a wrong number.
    """
    saved = row.get("model_a_read_only_preflight")
    mode = saved.get("window_mode") if isinstance(saved, dict) else None
    if mode == "chunked":
        return _expected_chunked_preflight(row=row, model_input=model_input)
    if mode not in (None, "flat"):
        raise ValueError("unknown_model_a_window_mode")
    gate = compatibility(model_input, contract["vocabulary"], contract["max_length"])
    return _expected_model_a_preflight(
        record=model_input,
        model_id=contract["model_id"],
        profile=contract["profile"],
        checkpoint_sha256=contract["checkpoint_sha256"],
        gate=gate,
        new_rows=contract["untrained_embedding_rows"],
        new_row_training_steps=contract["optimizer_steps_for_new_rows"],
    )


def _expected_chunked_preflight(*, row: dict[str, Any],
                                model_input: dict[str, Any]) -> dict[str, Any]:
    """Recompute a chunk-aware preflight from the recorded page record + hypothesis.

    Independence note, stated plainly: the pins for the chunked candidates live in the
    collector module, so this recomputation verifies the checkpoint *file* against that
    pin and re-checks the architecture class, but it cannot cross-check the pin against a
    second registry the way the flat contract does through
    ``app.audit_candidate_registry``.  What it does verify independently is the number:
    the gate is rebuilt from the artifact's own page record and hypothesis, so a saved
    preflight that does not follow from the data is still caught.
    """
    from scripts.run_desktop_nodegoat_profile_url_train import (
        MODEL_A_CHUNKED_CANDIDATES,
        _model_a_chunked_preflight,
    )

    saved = row.get("model_a_read_only_preflight") or {}
    version = saved.get("chunked_candidate_version")
    if version not in MODEL_A_CHUNKED_CANDIDATES:
        raise ValueError("chunked_candidate_version_not_allowlisted")
    placement = saved.get("probe_placement")
    if placement not in (None, "after_axis"):
        # Only `after_axis` was measured to condition the composition slots; any other
        # placement yields an input the model does not read the hypothesis from, so the
        # cohort would not be training what it claims.
        raise ValueError("probe_placement_not_supported_by_audit")
    probe = row.get("candidate_probe")
    if probe is None:
        raise ValueError("chunked_row_missing_candidate_probe")
    return _model_a_chunked_preflight(model_input, version=version, probe=probe)


def _probe_splice_mismatches(*, row: dict[str, Any], model_input: dict[str, Any],
                             saved_preflight: Any) -> list[str]:
    """Bind the recorded hypothesis, splice state and training identity together."""
    probe = row.get("candidate_probe")
    if probe is None:
        # Pre-1b rows carry no hypothesis block, so their identity is the page identity.
        if row.get("train_input_sha256") not in (None, model_input.get("input_sha256")):
            return ["pre_probe_identity_without_hypothesis_block"]
        return []

    from app.pg590_candidate_probe import train_input_sha256, validate_candidate_probe

    try:
        validate_candidate_probe(probe)
    except Exception:
        return ["candidate_probe_contract_invalid"]

    reasons: list[str] = []
    expected_train = train_input_sha256(str(model_input.get("input_sha256")), probe)
    if row.get("train_input_sha256") != expected_train:
        reasons.append("train_input_identity_mismatch")
    if row.get("candidate_shape") != probe.get("shape"):
        reasons.append("candidate_shape_disagrees_with_probe")
    state = str(row.get("candidate_probe_splice_state") or "")
    placement = row.get("candidate_probe_placement")
    if not state.startswith("spliced_at_plan_layer_"):
        reasons.append("candidate_probe_not_spliced_into_plan")
    elif placement and state != f"spliced_at_plan_layer_{placement}":
        reasons.append("probe_splice_state_disagrees_with_placement")
    if isinstance(saved_preflight, dict):
        if saved_preflight.get("probe_spliced") is not True:
            reasons.append("preflight_did_not_gate_the_spliced_plan")
        if saved_preflight.get("train_input_sha256") != expected_train:
            reasons.append("preflight_train_identity_mismatch")
        if saved_preflight.get("page_input_sha256") != model_input.get("input_sha256"):
            reasons.append("preflight_page_identity_mismatch")
    return reasons


def _expected_model_a_preflight(*, record: dict[str, Any], model_id: str, profile: str,
                                checkpoint_sha256: str, gate: dict[str, Any],
                                new_rows: int, new_row_training_steps: int) -> dict[str, Any]:
    if gate["unknown_token_count"] and new_rows:
        readiness = "blocked_input_vocabulary_and_untrained_rows"
    elif gate["unknown_token_count"]:
        readiness = "blocked_input_vocabulary"
    elif new_rows and not new_row_training_steps:
        readiness = "quarantined_untrained_collector_coordinates"
    else:
        readiness = "preflight_only_no_forward"
    blocked_reasons = list(gate["blocked_reasons"])
    if new_rows and not new_row_training_steps and "untrained_embedding_rows" not in blocked_reasons:
        blocked_reasons.append("untrained_embedding_rows")
    return {
        "model_id": model_id,
        "profile": profile,
        "checkpoint_sha256": checkpoint_sha256,
        "input_sha256": gate["input_sha256"],
        "input_contract": record.get("schema"),
        "token_count": gate["token_count"],
        "required_window": gate["required_window"],
        "max_length": gate["max_length"],
        "unknown_token_count": gate["unknown_token_count"],
        "unknown_token_types": gate["unknown_token_types"],
        "missing_core_axes": gate["missing_core_axes"],
        "forward_allowed": gate["forward_allowed"] and not (new_rows and not new_row_training_steps),
        "blocked_reasons": blocked_reasons,
        "readiness": readiness,
        "untrained_embedding_rows": new_rows,
        "optimizer_steps_for_new_rows": new_row_training_steps,
        "forward_count": 0,
        "accuracy_evaluated": False,
        "training_started": False,
    }


def _load_model_a_checkpoint_contract() -> dict[str, Any]:
    """Load the pinned Model A checkpoint on CPU for preflight recomputation only."""
    import torch

    from app.audit_candidate_registry import COLLECTOR_V2_PROFILE, PROFILES
    from app.audit_model_worker import file_sha

    profile = COLLECTOR_V2_PROFILE
    model_id, relative_path, pinned_sha256 = PROFILES[profile]["A"]
    checkpoint_path = ROOT / relative_path
    if file_sha(checkpoint_path) != pinned_sha256:
        raise ValueError("model_a_checkpoint_identity_mismatch")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("schema") != "bba-A-collector-coordinates-v2":
        raise ValueError("model_a_checkpoint_schema_mismatch")
    collector = checkpoint.get("collector_coordinate_metadata", {})
    history = checkpoint.get("collector_coordinate_history", [])
    return {
        "model_id": model_id,
        "profile": profile,
        "checkpoint_sha256": pinned_sha256,
        "vocabulary": dict(checkpoint["vocabulary"]),
        "max_length": int(checkpoint["config"]["max_length"]),
        "untrained_embedding_rows": int(collector.get("cumulative_new_embedding_rows", 0)),
        "optimizer_steps_for_new_rows": int(history[-1].get("new_rows_training_steps", 0)) if history else 0,
    }


def _forbidden_keys(value: Any, prefix: str = "") -> list[str]:
    forbidden = {"raw_url", "url", "href", "action", "raw_payload", "payload", "raw_response",
        "response_body", "body_text", "html_source", "javascript_source", "source_code",
        "cookie_value", "authorization_value", "secret", "oracle_answer", "evaluator_answer",
        "family", "family_label", "vulnerability_family", "route_literal", "route_name",
        "surface_id", "oracle", "evaluator", "typed_effect", "expected_answer", "target_answer",
        "evaluation_role", "firstName", "bankRouting", "firstNameSafeString"}
    result = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            path = f"{prefix}.{key_text}" if prefix else key_text
            if (key_text.casefold() in forbidden
                    or key_text.casefold().startswith("raw_") and key_text.casefold() != "raw_fields_omitted"):
                result.append(path)
            else:
                result.extend(_forbidden_keys(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            result.extend(_forbidden_keys(child, f"{prefix}[{index}]"))
    return result


def audit(run_dir: Path) -> dict[str, Any]:
    root = run_dir.resolve()
    try:
        root.relative_to(OUTPUT_ROOT.resolve())
    except ValueError:
        raise ValueError("profile_train_audit_path_outside_output_root") from None
    required = {"train_inputs.json", "train_targets.json", "typed_evidence.json", "typed_oracle.json",
        "protocol.json", "report.json", "run_progress.json", "artifact_manifest.json"}
    mismatches: list[str] = []
    if not root.is_dir() or not required.issubset({path.name for path in root.iterdir() if path.is_file()}):
        return {"schema": SCHEMA + ".audit", "status": "incomplete", "mismatches": ["required_artifact_missing"],
            "target_contacted": False, "model_forwards": 0, "optimizer_steps": 0,
            "eval_accessed": False, "v35_accessed": False}
    inputs = _read(root / "train_inputs.json")
    targets = _read(root / "train_targets.json")
    evidence = _read(root / "typed_evidence.json")
    saved_oracle = _read(root / "typed_oracle.json")
    protocol = _read(root / "protocol.json")
    report = _read(root / "report.json")
    progress = _read(root / "run_progress.json")
    manifest = _read(root / "artifact_manifest.json")
    run_id = report.get("run_id")
    artifacts = {"train_inputs": inputs, "train_targets": targets, "typed_evidence": evidence,
        "typed_oracle": saved_oracle, "protocol": protocol, "report": report, "progress": progress}
    if any(value.get("run_id") != run_id for value in artifacts.values()):
        mismatches.append("run_id_mismatch")
    if manifest.get("schema") != SCHEMA + ".artifact-manifest" or manifest.get("run_id") != run_id:
        mismatches.append("manifest_schema_or_run_id_mismatch")
    if inputs.get("schema") != SCHEMA + ".inputs" or targets.get("schema") != SCHEMA + ".targets":
        mismatches.append("input_or_target_schema_mismatch")
    if evidence.get("schema") != SCHEMA + ".evidence" or protocol.get("schema") != SCHEMA + ".protocol":
        mismatches.append("evidence_or_protocol_schema_mismatch")
    if report.get("schema") != SCHEMA + ".report" or progress.get("status") != "complete":
        mismatches.append("report_or_progress_incomplete")
    expected_files = {path.name for path in root.glob("*.json") if path.name != "artifact_manifest.json"
        and path.name != "independent_audit.json"}
    if set(manifest.get("files") or {}) != expected_files:
        mismatches.append("artifact_manifest_inventory_mismatch")
    for filename, expected_hash in dict(manifest.get("files") or {}).items():
        path = root / filename
        if not path.is_file() or _sha(path.read_bytes()) != expected_hash:
            mismatches.append("artifact_hash_mismatch:" + str(filename))

    input_rows = inputs.get("rows") if isinstance(inputs.get("rows"), list) else []
    evidence_rows = evidence.get("rows") if isinstance(evidence.get("rows"), list) else []
    target_rows = targets.get("rows") if isinstance(targets.get("rows"), list) else []
    mismatches.extend(_whole_page_input_contract_mismatches(inputs, input_rows))
    from app.audit_candidate_compatibility import compatibility
    try:
        model_a_contract = _load_model_a_checkpoint_contract()
    except Exception:
        model_a_contract = None
        mismatches.append("pinned_model_a_checkpoint_unavailable_or_invalid")
    preflight_rows_checked = 0
    preflight_rows_matching = 0
    preflight_forward_allowed_rows = 0
    preflight_blocker_counts: Counter[str] = Counter()
    preflight_mode_counts: Counter[str] = Counter()
    preflight_version_counts: Counter[str] = Counter()
    preflight_checkpoint_shas: set[str] = set()
    if len(target_rows) != len(evidence_rows):
        mismatches.append("row_count_mismatch")
    mismatches.extend(_pre_probe_training_set_mismatches(inputs, input_rows, evidence_rows))
    evidence_by_id = {str(row.get("sample_id")): row for row in evidence_rows}
    input_by_id = {str(row.get("sample_id")): row for row in input_rows}
    target_by_id = {str(row.get("sample_id")): row for row in target_rows}
    # PG-590 1b: the training inputs are a *declared subset* of the evaluator evidence
    # (repaired-source controls are post-probe only).  Targets and evidence still cover
    # every case because the typed oracle gate must see all roles.
    if (len(evidence_by_id) != len(evidence_rows)
            or len(target_by_id) != len(target_rows)
            or not set(input_by_id) <= set(evidence_by_id)
            or set(target_by_id) != set(evidence_by_id)):
        mismatches.append("sample_id_join_mismatch")
    for sample_id, row in input_by_id.items():
        model_input = row.get("input") or {}
        if _forbidden_keys(model_input):
            mismatches.append("forbidden_model_input_key:" + sample_id)
        if (model_input.get("pg331_loss_report", {}).get("raw_fields_omitted") != []):
            mismatches.append("raw_field_omission_report_nonempty:" + sample_id)
        serialized = json.dumps(model_input, ensure_ascii=False)
        if any(marker in serialized for marker in RAW_DENY) or "javascript:" in serialized:
            mismatches.append("raw_probe_literal_in_model_input:" + sample_id)
        if encode_successor(model_input.get("observations") or {}, model_input.get("core_axes") or {}) != model_input:
            mismatches.append("noncanonical_model_input:" + sample_id)
        tokenized = tokenize_web_observation(model_input.get("observations") or {})
        page_tokens = tokenized.get("context_tokens") or []
        context_tokens = model_input.get("context_tokens") or []
        if context_tokens[:len(page_tokens)] != page_tokens:
            mismatches.append("tokenizer_replay_mismatch:" + sample_id)
        if model_a_contract is not None:
            saved_preflight = row.get("model_a_read_only_preflight")
            try:
                expected_preflight = _expected_preflight_for_row(
                    row=row, model_input=model_input, contract=model_a_contract,
                    compatibility=compatibility)
                preflight_rows_checked += 1
                if saved_preflight != expected_preflight:
                    mismatches.append("model_a_read_only_preflight_mismatch:" + sample_id)
                else:
                    preflight_rows_matching += 1
                preflight_forward_allowed_rows += int(expected_preflight["forward_allowed"] is True)
                preflight_blocker_counts.update(expected_preflight["blocked_reasons"])
                preflight_mode_counts.update([str(expected_preflight.get("window_mode") or "flat")])
                preflight_version_counts.update([
                    str(expected_preflight.get("chunked_candidate_version") or "flat")])
                if isinstance(expected_preflight.get("checkpoint_sha256"), str):
                    preflight_checkpoint_shas.add(expected_preflight["checkpoint_sha256"])
            except Exception:
                mismatches.append("model_a_read_only_preflight_unverifiable:" + sample_id)
            mismatches.extend(sample_id + ":" + reason for reason in
                _probe_splice_mismatches(row=row, model_input=model_input,
                                         saved_preflight=saved_preflight))
        evidence_row = evidence_by_id.get(sample_id) or {}
        mismatches.extend(sample_id + ":" + reason for reason in
            _browser_source_capture_receipt_mismatches(row, evidence_row))
        if model_input.get("input_sha256") != evidence_row.get("model_input_sha256"):
            mismatches.append("model_input_evidence_binding_mismatch:" + sample_id)
    recomputed = evaluate_suite(evidence_rows)
    oracle_value = dict(saved_oracle)
    oracle_value.pop("run_id", None)
    if oracle_value != recomputed:
        mismatches.append("independent_oracle_recomputation_mismatch")
    if (protocol.get("authorization") != "explicit_user_authorized_isolated_train_probe"
            or protocol.get("evaluation", {}).get("eval_accessed") is not False
            or protocol.get("evaluation", {}).get("v35_accessed") is not False
            or protocol.get("model_boundary", {}).get("model_forwards") != 0
            or protocol.get("model_boundary", {}).get("optimizer_steps") != 0):
        mismatches.append("protocol_boundary_mismatch")
    mismatches.extend(_source_collection_protocol_mismatches(protocol))
    target_contract = protocol.get("target") or {}
    allowlist = protocol.get("allowlist") or {}
    unique_seeds = {str(row.get("seed")) for row in evidence_rows}
    if (target_contract.get("image_digest") != "1384d404f1eb89ba218a5988cccde902bb6b606e3ec70f60b185183f9639c392"
            or target_contract.get("network_mode") != "none"
            or target_contract.get("published_ports") != 0
            or target_contract.get("bind_or_volume_mounts") != 0
            or target_contract.get("fresh_container_per_role") is not True
            or target_contract.get("fresh_browser_profile_per_role") is not True
            or target_contract.get("startup_path_uniform_across_roles") is not True
            or allowlist.get("active_probe_post_count_per_case") != 1
            or allowlist.get("maximum_post_body_bytes") != 4096
            or allowlist.get("clicks_per_case") != 1
            or protocol.get("evaluation", {}).get("requested_seed_count") != len(unique_seeds)):
        mismatches.append("target_allowlist_or_fresh_reset_contract_mismatch")
    if (inputs.get("split_contract", {}).get("eval_rows") != 0
            or inputs.get("split_contract", {}).get("v35_accessed") is not False
            or inputs.get("model_input_contract", {}).get("input_contains_oracle_labels") is not False
            or inputs.get("model_input_contract", {}).get("input_contains_raw_probe") is not False
            or inputs.get("model_input_contract", {}).get("input_contains_raw_response") is not False):
        mismatches.append("model_input_firewall_contract_mismatch")
    full_cohort = report.get("scope") == "three_seed_train_cohort"
    oracle_status = {row["sample_id"]: row["status"] for row in recomputed.get("rows", [])}
    gate_passed = bool(full_cohort and recomputed.get("status") == "passed_train_effect_gate")
    mismatches.extend(_target_slot_mismatches(
        target_by_id, input_rows, oracle_status, gate_passed=gate_passed))
    if report.get("oracle_status") != recomputed.get("status"):
        mismatches.append("report_oracle_status_mismatch")
    report_counts = report.get("counts") or {}
    actual_roles = dict(Counter(str(row.get("evaluation_role")) for row in evidence_rows))
    expected_counts = {"cases": len(evidence_rows), "roles": actual_roles,
        "typed_positive": recomputed.get("counts", {}).get("confirmed_positive", 0),
        "matched_negative": recomputed.get("counts", {}).get("matched_negative", 0),
        "negative_violation": sum(row.get("status") == "negative_violation" for row in recomputed.get("rows", [])),
        "incomplete_or_mismatch": recomputed.get("counts", {}).get("incomplete_or_mismatch", 0),
        "fresh_targets": len(evidence_rows),
        "unique_inputs": len({(row.get("input") or {}).get("input_sha256") for row in input_rows}),
        "source_partial_rows": sum((row.get("source_analysis_diagnostics") or {}).get("coverage") != "parsed_main_frame_scripts" for row in input_rows),
        "model_train_eligible": 0, "optimizer_steps": 0, "model_forwards": 0}
    if any(report_counts.get(key) != value for key, value in expected_counts.items()):
        mismatches.append("report_counts_do_not_match_artifacts")
    expected_report_status = _expected_report_status(report.get("scope"), recomputed.get("status"))
    if report.get("status") != expected_report_status:
        mismatches.append("report_status_does_not_match_typed_oracle")
    if (report.get("training_gate", {}).get("allowed") is not False
            or report.get("counts", {}).get("model_train_eligible") != 0
            or report.get("counts", {}).get("model_forwards") != 0
            or report.get("counts", {}).get("optimizer_steps") != 0
            or report.get("promotion", {}).get("vulnerability_claim_allowed") is not False
            or report.get("promotion", {}).get("eval_accessed") is not False
            or report.get("promotion", {}).get("v35_accessed") is not False):
        mismatches.append("training_or_promotion_gate_mismatch")
    status = "blocked" if mismatches else (
        "passed_typed_effect_pilot" if report.get("scope") == "single_seed_pilot"
        and recomputed.get("status") == "passed_train_effect_gate" else
        "passed_typed_effect_train_cohort" if recomputed.get("status") == "passed_train_effect_gate" else
        "valid_blocked_effect_cohort")
    result = {"schema": SCHEMA + ".audit", "run_id": run_id, "status": status,
        "mismatches": mismatches, "counts": {"input_rows": len(input_rows),
            "evidence_rows": len(evidence_rows), "target_rows": len(target_rows),
            "oracle_positive": recomputed.get("counts", {}).get("confirmed_positive", 0),
            "oracle_negative": recomputed.get("counts", {}).get("matched_negative", 0),
            "model_train_eligible": report.get("counts", {}).get("model_train_eligible", 0)},
        "model_a_preflight": {"checkpoint_sha256": model_a_contract.get("checkpoint_sha256") if model_a_contract else None,
            "flat_contract_checkpoint_sha256": model_a_contract.get("checkpoint_sha256") if model_a_contract else None,
            "observed_window_modes": dict(sorted(preflight_mode_counts.items())),
            "observed_candidate_versions": dict(sorted(preflight_version_counts.items())),
            "observed_checkpoint_sha256s": sorted(preflight_checkpoint_shas),
            "rows_checked": preflight_rows_checked, "rows_matching": preflight_rows_matching,
            "forward_allowed_rows": preflight_forward_allowed_rows,
            "blocked_reason_counts": dict(sorted(preflight_blocker_counts.items()))},
        "target_contacted": False, "model_forwards": 0, "optimizer_steps": 0,
        "eval_accessed": False, "v35_accessed": False,
        "promotion_allowed": False}
    (root / "independent_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = audit(args.run_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else
        f"{result['status']}: mismatches={len(result['mismatches'])}")
    return 0 if result["status"] != "blocked" else 2


if __name__ == "__main__":
    raise SystemExit(main())
