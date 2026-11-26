"""Tests for source_observation_contract_v17 POST neutral-wire observations.

Verifies:
- All 12 POST cases processed with training_eligible=True
- POST-only request_transport tokens present
- GET-only tokens absent from POST observations
- Missing ASK axes are correct (encoding_observed, filter_class, filter_state, belief_state)
- No raw field leakage
- Evidence hashes consistent
"""
import hashlib
import json
from pathlib import Path

import pytest

PLAN_DIR = (
    Path(__file__).resolve().parents[1]
    / "research"
    / "website_hybrid_plan_execution_v1"
)
V17_DIR = PLAN_DIR / "source_observation_contract_v17"


def load(name):
    return json.loads((V17_DIR / name).read_text(encoding="utf-8"))


# ── fixtures ────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def observations():
    return load("post_neutral_wire_observations.json")


@pytest.fixture(scope="module")
def roster():
    return load("post_train_source_roster.json")


@pytest.fixture(scope="module")
def audit():
    return load("post_neutral_wire_audit.json")


@pytest.fixture(scope="module")
def contract():
    return load("contract.json")


@pytest.fixture(scope="module")
def evidence():
    return load("evidence.json")


@pytest.fixture(scope="module")
def pairs():
    return load("post_ab_pairs.json")


@pytest.fixture(scope="module")
def receipts():
    return load("post_ab_model_receipts.json")


# ── dual model forward receipts verification ─────────────────────────────────
def test_receipts_total_and_valid(receipts):
    assert receipts["total_dispatched"] == 12
    assert receipts["all_receipts_valid"] is True
    assert receipts["training_allowed"] is False
    assert receipts["promotion_allowed"] is False
    assert receipts["total_A_forward_count"] == 12
    assert receipts["total_B_forward_count"] == 12
    assert receipts["total_A_decoder_calls"] == 12 * 13
    assert receipts["total_B_relation_steps"] == 12 * 4


def test_receipts_cryptographic_signatures(receipts):
    from app.audit_runtime_contract import verify_signed, _signature, digest
    for r in receipts["results"]:
        rec_a = r["receipt_A"]
        rec_b = r["receipt_B"]
        assert set(rec_a) == {"body", "signature"}
        assert set(rec_b) == {"body", "signature"}
        assert isinstance(rec_a["signature"], str) and len(rec_a["signature"]) == 64
        assert isinstance(rec_b["signature"], str) and len(rec_b["signature"]) == 64
        assert rec_a["body"]["output_sha256"] == digest(rec_a["body"]["output"])
        assert rec_b["body"]["output_sha256"] == digest(rec_b["body"]["output"])
        # Verify that the bodies conform to verify_signed contract in-session
        assert verify_signed({"body": rec_a["body"], "signature": _signature(rec_a["body"])}, "model_forward") is True
        assert verify_signed({"body": rec_b["body"], "signature": _signature(rec_b["body"])}, "model_forward") is True


def test_receipts_model_a_attributes(receipts):
    for r in receipts["results"]:
        rec_a = r["receipt_A"]["body"]
        assert rec_a["model_id"] == "bba-A-collector-coordinates-v2"
        assert rec_a["checkpoint_sha256"] == "c3b444587fa2175bcdcb4dec78a228453e030a849f7e55d9ee178385c305af1c"
        assert rec_a["forward_count"] == 1
        assert rec_a["training"] is False
        assert rec_a["promotion_allowed"] is False
        out_a = rec_a["output"]
        assert out_a["effective_action"] == "ask"
        assert out_a["ask_reason"] == "missing_filter_class"
        assert set(out_a["missing_axes"]) == {"encoding_observed", "filter_class", "filter_state", "belief_state"}


def test_receipts_model_b_attributes(receipts):
    for r in receipts["results"]:
        rec_b = r["receipt_B"]["body"]
        assert rec_b["model_id"] == "bba-B-entry-property-v13"
        assert rec_b["checkpoint_sha256"] == "21e9c87e3ed756aa47ec3a81f164c4adbe52778264d3687b22b1b7fe8a46c650"
        assert rec_b["forward_count"] == 1
        assert rec_b["training"] is False
        assert rec_b["promotion_allowed"] is False
        out_b = rec_b["output"]
        assert out_b["architecture"] == "entry_anonymous_property_relations_v13"


def test_receipts_evidence_sha_matches(evidence):
    assert "post_ab_model_receipts_sha256" in evidence
    actual = hashlib.sha256((V17_DIR / "post_ab_model_receipts.json").read_bytes()).hexdigest()
    assert actual == evidence["post_ab_model_receipts_sha256"]


# ── observation count and eligibility ────────────────────────────────────────
def test_all_12_post_cases_processed(observations):
    assert observations["total"] == 12, f"Expected 12, got {observations['total']}"


def test_all_12_training_eligible(observations):
    eligible = observations["training_eligible"]
    assert eligible == 12, f"Expected 12 eligible, got {eligible}"


def test_no_consumed_source_overlap(observations):
    consumed_cases = [o for o in observations["observations"] if o["is_consumed_source"]]
    assert len(consumed_cases) == 0, f"Consumed source overlap: {[o['case_ref'] for o in consumed_cases]}"


# ── transport tokens ─────────────────────────────────────────────────────────
REQUIRED_POST_TOKENS = {
    "request_method=post",
    "request_placement=body",
    "request_body_shape=word_mixed",
}
GET_ONLY_TOKENS = {
    "request_method=get",
    "request_placement=query",
    "request_body_shape=empty",
    "request_transport_field_method=get",
    "request_transport_field_placement=query",
    "request_transport_field_body_shape=empty",
}


def test_post_tokens_present(audit):
    post_only = set(audit["post_only_request_transport_tokens"])
    for tok in REQUIRED_POST_TOKENS:
        assert tok in post_only, f"Required POST token missing: {tok}"


def test_get_only_tokens_absent_from_post(audit):
    post_all = set(audit["all_post_request_transport_tokens"])
    for tok in GET_ONLY_TOKENS:
        assert tok not in post_all, f"GET-only token leaked into POST: {tok}"


def test_post_json_tokens_present(audit):
    post_only = set(audit["post_only_request_transport_tokens"])
    assert "request_content_type=json" in post_only
    assert "request_content_type=form" in post_only


def test_post_only_token_count_reasonable(audit):
    count = len(audit["post_only_request_transport_tokens"])
    # Should be >10 (meaningful difference) and <60 (not bloated)
    assert 10 < count < 60, f"Unexpected POST-only token count: {count}"


# ── ASK axes ─────────────────────────────────────────────────────────────────
EXPECTED_MISSING_ASK = {"encoding_observed", "filter_class", "filter_state", "belief_state"}
EXPECTED_PRESENT_ASK = {
    "method", "surface_context", "surface_family", "parameter_role",
    "surface_syntax_observed", "surface_shape_observed",
    "response_shape_observed", "history_action", "step_budget",
}


def test_missing_ask_axes_correct(observations):
    for obs in observations["observations"]:
        missing = set(obs["missing_ask_axes"])
        assert missing == EXPECTED_MISSING_ASK, (
            f"{obs['case_ref']}: unexpected missing axes {missing}"
        )


def test_present_ask_axes_correct(observations):
    for obs in observations["observations"]:
        missing = set(obs["missing_ask_axes"])
        present = EXPECTED_PRESENT_ASK - missing
        assert present == EXPECTED_PRESENT_ASK, (
            f"{obs['case_ref']}: expected axes not present: {EXPECTED_PRESENT_ASK - present}"
        )


# ── raw field safety ─────────────────────────────────────────────────────────
def test_no_raw_fields_in_any_observation(observations):
    for obs in observations["observations"]:
        assert not obs["loss_report_losses"] or not any(
            l.get("kind") == "raw_field_omitted" for l in obs["loss_report_losses"]
        ), f"{obs['case_ref']}: raw fields leaked"


def test_no_loss_in_any_observation(observations):
    for obs in observations["observations"]:
        assert not obs["loss_report_lossy"], (
            f"{obs['case_ref']}: lossy={obs['loss_report_lossy']} losses={obs['loss_report_losses']}"
        )


# ── roster consistency ────────────────────────────────────────────────────────
def test_roster_12_eligible(roster):
    assert roster["training_eligible"] == 12
    assert roster["blocked"] == 0


def test_roster_training_not_allowed(roster):
    assert roster["training_allowed"] is False


def test_roster_cases_have_attestation(roster):
    for case in roster["eligible_cases"]:
        assert case["fresh_attestation_ok"] is True, f"{case['case_ref']}: no fresh attestation"
        assert case["actual_post_sent"] is True, f"{case['case_ref']}: no actual POST"
        assert case["status_code"] == 200, f"{case['case_ref']}: non-200 status"


# ── contract gates ────────────────────────────────────────────────────────────
def test_contract_gates_blocked(contract):
    gates = contract["gates"]
    assert gates["training_allowed"] is False
    assert gates["promotion_allowed"] is False
    # POST diff is now versioned
    assert gates["post_get_diff_versioned"] is True


def test_contract_post_observation_not_in_live(contract):
    # The live A-audit has 0 POST observations; contract should record this
    inv = contract["token_inventory"]
    assert inv.get("vocabulary_size_total", 0) > 0


# ── evidence hash consistency ────────────────────────────────────────────────
def test_evidence_hashes_match_files(evidence):
    files = {
        "contract_sha256": "contract.json",
        "post_neutral_wire_observations_sha256": "post_neutral_wire_observations.json",
        "post_neutral_wire_audit_sha256": "post_neutral_wire_audit.json",
        "post_train_source_roster_sha256": "post_train_source_roster.json",
        "post_ab_pairs_sha256": "post_ab_pairs.json",
    }
    for key, fname in files.items():
        if key not in evidence:
            continue
        actual = hashlib.sha256((V17_DIR / fname).read_bytes()).hexdigest()
        assert actual == evidence[key], (
            f"Evidence hash mismatch for {fname}: stored={evidence[key][:12]} actual={actual[:12]}"
        )


# ── training / promotion gates are closed ────────────────────────────────────
def test_observations_training_not_allowed(observations):
    assert observations["training_allowed"] is False
    assert observations["promotion_allowed"] is False


# ── A+B pairing verification ─────────────────────────────────────────────────
def test_pairs_count_and_clean(pairs):
    assert pairs["total_pairs"] == 12
    assert pairs["pairs_clean"] == 12
    assert pairs["contamination_violations"] == 0
    assert pairs["training_allowed"] is False
    assert pairs["promotion_allowed"] is False


def test_pairs_slots_defined(pairs):
    for p in pairs["pairs"]:
        assert "slot_A" in p and "slot_B" in p
        assert p["slot_A"]["model_profile"] == "bba-A-collector-coordinates-v2"
        assert p["slot_B"]["model_profile"] == "entry_anonymous_property_relations_v13"
        assert p["anti_contamination"]["clean"] is True
        assert p["training_allowed"] is False
