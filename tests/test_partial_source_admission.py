"""Contract tests for the bounded partial-source TRAIN admission tier.

The tier must be *bounded*: it may tolerate only policy-caused, quantified
source gaps, and it may never upgrade a row to full source admission or grant
forward / promotion / accuracy / finding authority.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from app.partial_source_admission import (
    MAX_UNMATCHED_DOM_FRACTION, SCHEMA, STRATUM, TIER,
    admit_run, assess_source_bound, assess_typed_completeness, validate_admitted_rows,
)

ROOT = Path(__file__).resolve().parents[1]
REAL_RUN = ROOT / "research/desktop_nodegoat_profile_url_train_v1/run-20261030-151725-bb3375ca"

ROLES = ("candidate", "reference", "negative_fixed_link", "negative_constant_source")


def _diagnostics(**overrides):
    base = {
        "schema": "bba-source-analysis-diagnostics-v2",
        "coverage": "partial",
        "observed_script_count": 9,
        "omitted_script_count": 0,
        "parsed_ast_node_count": 1200,
        "parse_status_counts": {"parsed": 9},
        "cpg_status_counts": {"projected": 9},
        "cpg_unavailable_reason_counts": {},
    }
    base.update(overrides)
    return base


def _receipt(**overrides):
    base = {
        "script_dom_binding_state": "partial",
        "dom_script_element_count": 9,
        "captured_script_count": 9,
        "omitted_script_count": 0,
        "source_unavailable_count": 0,
        "inventory_truncated_count": 0,
        "side_fetch_count": 0,
        "network_replay_count": 0,
        "raw_source_persisted": False,
        "same_task_main_frame": True,
        "unmatched_dom_count": 1,
        "unmatched_dom_reason_counts": {
            "source_unavailable": 0,
            "external_source_out_of_scope_or_unsupported": 1,
            "external_source_not_runtime_matched": 0,
            "inline_source_not_runtime_matched": 0,
            "dom_source_unavailable": 0,
            "inventory_truncated": 0,
        },
        "unmatched_runtime_count": 1,
        "unmatched_runtime_reason_counts": {
            "source_url_marker_excluded": 0,
            "script_url_missing": 1,
            "script_url_out_of_scope_or_unsupported": 0,
            "source_count_limit": 0,
            "source_capacity_limit": 0,
            "source_fetch_failed": 0,
            "captured_without_unique_dom_match": 0,
        },
    }
    base.update(overrides)
    return base


def _plan(**overrides):
    base = {"schema": "bba-chunked-whole-page-plan-v1", "context_sha256": "a" * 64,
            "segment_capacity": 1024, "segment_count": 11, "max_segment_tokens": 262,
            "context_token_count": 2583, "lossless": True}
    base.update(overrides)
    return base


def _attestation(index, **overrides):
    base = {
        "container_id_sha256": f"{index:02d}" + "c" * 62,
        "browser_session_sha256": f"{index:02d}" + "b" * 62,
        "image_digest": "1384d404f1eb89ba218a5988cccde902bb6b606e3ec70f60b185183f9639c392",
        "implementation": "Node.js",
        "network_mode": "none",
        "external_network_contacted": False,
        "published_port_count": 0,
        "bind_or_volume_mount_count": 0,
        "fresh_container": True,
        "fresh_browser_profile": True,
        "target_teardown_verified": True,
        "raw_response_persisted": False,
        "javascript_source_persisted": False,
        "credentials_persisted": False,
        "cookies_persisted": False,
    }
    base.update(overrides)
    return base


def build_run(root: Path) -> Path:
    """A minimal well-formed run that the bounded tier must accept."""
    root.mkdir(parents=True, exist_ok=True)
    inputs, targets, evidence, oracle_rows = [], [], [], []
    for index, role in enumerate(ROLES):
        sample = f"train-{index:04d}"
        inputs.append({
            "sample_id": sample,
            "input": {"input_sha256": f"{index:02d}" + "i" * 62,
                      "context_tokens": [f"tok{index}_{n}" for n in range(40)],
                      "core_missing_axes": ["filter_state"],
                      "required_window": 2647},
            "source_analysis_diagnostics": _diagnostics(),
            "browser_source_capture_receipt": _receipt(),
            "chunked_input_plan": _plan(),
            "model_a_read_only_preflight": {"forward_allowed": False,
                                              "forward_count": 0,
                                              "training_started": False,
                                              "accuracy_evaluated": False},
        })
        targets.append({"sample_id": sample,
                        "target_tokens": [f"target{index}_{n}" for n in range(8)],
                        "included_in_model_context": False,
                        "included_in_model_trace": False})
        evidence.append({"sample_id": sample, "evaluation_role": role,
                         "source_attestation": _attestation(index)})
        oracle_rows.append({
            "sample_id": sample,
            "status": "confirmed_positive" if role in ("candidate", "reference") else "matched_negative",
            "effect_type": "same_origin_javascript_url_marker_execution",
            "fresh_reset": True,
            "model_detection_claim": False,
        })
    _write(root, "train_inputs.json", {"run_id": "synthetic-run", "rows": inputs})
    _write(root, "train_targets.json",
           {"labels_emitted_only_after_full_three_seed_gate": False, "rows": targets})
    _write(root, "typed_evidence.json", {"rows": evidence})
    _write(root, "typed_oracle.json", {
        "status": "passed_train_effect_gate",
        "counts": {"rows": 4, "confirmed_positive": 2, "matched_negative": 2,
                   "incomplete_or_mismatch": 0, "fresh_unique_targets": True},
        "seed_gates": {"51901": {"passed": True, "roles_complete": True}},
        "rows": oracle_rows,
    })
    _write(root, "report.json", {"counts": {"model_forwards": 0},
                                 "promotion": {"model_training_started": False}})
    _write(root, "independent_audit.json",
           {"status": "passed_typed_effect_train_cohort", "mismatches": []})
    return root


def _write(root: Path, name: str, payload) -> None:
    (root / name).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _mutate(root: Path, name: str, mutate) -> None:
    payload = json.loads((root / name).read_text(encoding="utf-8"))
    mutate(payload)
    _write(root, name, payload)


@pytest.fixture()
def run_dir(tmp_path: Path) -> Path:
    return build_run(tmp_path / "run")


# --------------------------------------------------------------------------- #
# positive
# --------------------------------------------------------------------------- #

def test_bounded_partial_source_run_is_admitted(run_dir: Path):
    artifact = admit_run(run_dir)
    assert artifact["status"] == "passed_bounded_partial_source_admission"
    assert artifact["blockers"] == []
    assert artifact["tier"] == TIER
    assert artifact["r4_stratification_key"] == STRATUM
    assert artifact["counts"]["admitted_rows"] == 4
    assert artifact["counts"]["rejected_rows"] == 0
    assert validate_admitted_rows(artifact)["valid"] is True


def test_admission_never_grants_authority(run_dir: Path):
    artifact = admit_run(run_dir)
    for flag in ("training_execution_allowed", "full_source_admission",
                 "accuracy_evaluated", "promotion_allowed",
                 "finding_authority", "execution_granted"):
        assert artifact[flag] is False, flag
    for row in artifact["rows"]:
        for flag in ("training_execution_allowed", "full_source_admission",
                     "accuracy_evaluated", "promotion_allowed",
                     "finding_authority", "execution_granted", "forward_allowed"):
            assert row[flag] is False, (row["sample_id"], flag)


def test_every_admitted_row_carries_the_permanent_tag(run_dir: Path):
    artifact = admit_run(run_dir)
    for row in artifact["rows"]:
        assert row["admission_tier"] == TIER
        assert row["source_partial"] is True
        assert row["source_coverage"] == "partial"
        assert row["r4_stratification_key"] == STRATUM
        assert row["tolerated_source_gaps"]["dom"] == {
            "external_source_out_of_scope_or_unsupported": 1}
        assert row["tolerated_source_gaps"]["runtime"] == {"script_url_missing": 1}


def test_insufficient_flat_window_is_recorded_not_truncated(run_dir: Path):
    artifact = admit_run(run_dir)
    assert artifact["counts"]["rows_with_insufficient_flat_window"] == 4
    for row in artifact["rows"]:
        assert row["flat_window_insufficient"] is True
        assert row["chunked_input_plan_lossless"] is True
        assert row["chunked_input_plan"]["lossless"] is True


# --------------------------------------------------------------------------- #
# bounded source: what must be rejected
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("coverage", ["complete", "none", "unknown", "unavailable"])
def test_source_coverage_must_be_bounded_partial(run_dir: Path, coverage: str):
    _mutate(run_dir, "train_inputs.json", lambda p: [
        row["source_analysis_diagnostics"].__setitem__("coverage", coverage)
        for row in p["rows"]])
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"
    assert artifact["counts"]["admitted_rows"] == 0


def test_omitted_scripts_block_the_tier(run_dir: Path):
    _mutate(run_dir, "train_inputs.json", lambda p: [
        row["source_analysis_diagnostics"].__setitem__("omitted_script_count", 1)
        for row in p["rows"]])
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


def test_a_script_that_failed_to_parse_blocks_the_tier(run_dir: Path):
    _mutate(run_dir, "train_inputs.json", lambda p: [
        row["source_analysis_diagnostics"].__setitem__(
            "parse_status_counts", {"parsed": 8, "parse_failed": 1})
        for row in p["rows"]])
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


def test_an_unavailable_cpg_blocks_the_tier(run_dir: Path):
    _mutate(run_dir, "train_inputs.json", lambda p: [
        row["source_analysis_diagnostics"].__setitem__(
            "cpg_status_counts", {"projected": 8, "unavailable": 1})
        for row in p["rows"]])
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


@pytest.mark.parametrize("bucket", ["source_unavailable", "dom_source_unavailable",
                                    "inventory_truncated"])
def test_real_dom_source_loss_blocks_the_tier(run_dir: Path, bucket: str):
    def mutate(payload):
        for row in payload["rows"]:
            receipt = row["browser_source_capture_receipt"]
            receipt["unmatched_dom_reason_counts"][bucket] = 1
            receipt["unmatched_dom_count"] = 2
    _mutate(run_dir, "train_inputs.json", mutate)
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


@pytest.mark.parametrize("bucket", ["source_fetch_failed", "source_count_limit",
                                    "source_capacity_limit",
                                    "script_url_out_of_scope_or_unsupported",
                                    "source_url_marker_excluded"])
def test_real_runtime_source_loss_blocks_the_tier(run_dir: Path, bucket: str):
    def mutate(payload):
        for row in payload["rows"]:
            receipt = row["browser_source_capture_receipt"]
            receipt["unmatched_runtime_reason_counts"][bucket] = 1
            receipt["unmatched_runtime_count"] = 2
    _mutate(run_dir, "train_inputs.json", mutate)
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


def test_unmatched_dom_fraction_is_bounded(run_dir: Path):
    def mutate(payload):
        for row in payload["rows"]:
            receipt = row["browser_source_capture_receipt"]
            receipt["unmatched_dom_count"] = 4          # 4/9 > 1/3
            receipt["unmatched_dom_reason_counts"] = {
                "external_source_out_of_scope_or_unsupported": 4}
    _mutate(run_dir, "train_inputs.json", mutate)
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"
    assert any("unmatched_dom_fraction_over_bound" in r
               for row in artifact["rejected"] for r in row["reasons"])
    assert MAX_UNMATCHED_DOM_FRACTION == pytest.approx(1 / 3)


def test_a_lossy_chunked_plan_blocks_the_tier(run_dir: Path):
    _mutate(run_dir, "train_inputs.json", lambda p: [
        row["chunked_input_plan"].__setitem__("lossless", False) for row in p["rows"]])
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


def test_a_segment_over_capacity_blocks_the_tier(run_dir: Path):
    _mutate(run_dir, "train_inputs.json", lambda p: [
        row["chunked_input_plan"].__setitem__("max_segment_tokens", 4096)
        for row in p["rows"]])
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


def test_receipt_must_reconcile_with_its_buckets(run_dir: Path):
    def mutate(payload):
        for row in payload["rows"]:
            row["browser_source_capture_receipt"]["unmatched_runtime_count"] = 5
    _mutate(run_dir, "train_inputs.json", mutate)
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


def test_raw_source_persistence_blocks_the_tier(run_dir: Path):
    _mutate(run_dir, "train_inputs.json", lambda p: [
        row["browser_source_capture_receipt"].__setitem__("raw_source_persisted", True)
        for row in p["rows"]])
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


# --------------------------------------------------------------------------- #
# typed / fresh / negative completeness: never bounded
# --------------------------------------------------------------------------- #

def test_a_negative_violation_blocks_the_tier(run_dir: Path):
    _mutate(run_dir, "typed_oracle.json",
            lambda p: p["counts"].__setitem__("incomplete_or_mismatch", 1))
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"
    assert "oracle_incomplete_or_mismatch_present" in artifact["blockers"]


def test_reference_must_also_be_confirmed(run_dir: Path):
    _mutate(run_dir, "typed_oracle.json",
            lambda p: p["counts"].__setitem__("confirmed_positive", 1))
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


def test_a_matched_negative_is_required(run_dir: Path):
    _mutate(run_dir, "typed_oracle.json",
            lambda p: p["counts"].__setitem__("matched_negative", 0))
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


def test_a_failed_seed_gate_blocks_the_tier(run_dir: Path):
    _mutate(run_dir, "typed_oracle.json",
            lambda p: p["seed_gates"]["51901"].__setitem__("passed", False))
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


def test_a_reused_container_identity_blocks_the_tier(run_dir: Path):
    def mutate(payload):
        first = payload["rows"][0]["source_attestation"]["container_id_sha256"]
        for row in payload["rows"][1:]:
            row["source_attestation"]["container_id_sha256"] = first
    _mutate(run_dir, "typed_evidence.json", mutate)
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"
    assert "container_identity_reused_across_roles" in artifact["blockers"]


def test_a_reused_browser_session_blocks_the_tier(run_dir: Path):
    def mutate(payload):
        first = payload["rows"][0]["source_attestation"]["browser_session_sha256"]
        for row in payload["rows"][1:]:
            row["source_attestation"]["browser_session_sha256"] = first
    _mutate(run_dir, "typed_evidence.json", mutate)
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


@pytest.mark.parametrize("field,value", [
    ("network_mode", "bridge"),
    ("published_port_count", 1),
    ("bind_or_volume_mount_count", 1),
    ("fresh_container", False),
    ("fresh_browser_profile", False),
    ("target_teardown_verified", False),
    ("external_network_contacted", True),
    ("raw_response_persisted", True),
    ("javascript_source_persisted", True),
    ("credentials_persisted", True),
    ("cookies_persisted", True),
])
def test_isolation_or_privacy_violation_blocks_the_tier(run_dir: Path, field, value):
    _mutate(run_dir, "typed_evidence.json",
            lambda p: p["rows"][0]["source_attestation"].__setitem__(field, value))
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


def test_two_implementations_block_the_tier(run_dir: Path):
    _mutate(run_dir, "typed_evidence.json",
            lambda p: p["rows"][1]["source_attestation"].__setitem__(
                "image_digest", "f" * 64))
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"
    assert "implementation_image_not_single" in artifact["blockers"]


# --------------------------------------------------------------------------- #
# target hygiene and label gate
# --------------------------------------------------------------------------- #

def test_a_target_leaking_into_model_context_blocks_the_tier(run_dir: Path):
    _mutate(run_dir, "train_targets.json",
            lambda p: p["rows"][0].__setitem__("included_in_model_context", True))
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"
    assert artifact["counts"]["admitted_rows"] == 3


def test_withheld_labels_are_reported_as_a_label_gate(run_dir: Path):
    _mutate(run_dir, "train_targets.json", lambda p: (
        p.__setitem__("labels_emitted_only_after_full_three_seed_gate", True),
        [row.__setitem__("target_tokens", []) for row in p["rows"]]))
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"
    assert "labels_withheld_until_full_three_seed_cohort" in artifact["blockers"]


def test_a_ready_input_is_not_a_provenance_violation(run_dir: Path):
    """Readiness must not be used as a provenance proxy.

    `forward_allowed` becomes true once the vocabulary and the chunk aggregation are
    trained.  Rejecting on it would discard exactly the rows a successful migration just
    made usable, so the tier must keep accepting a ready input as long as nothing actually
    forwarded or trained.
    """
    _mutate(run_dir, "train_inputs.json", lambda p: [
        row["model_a_read_only_preflight"].__setitem__("forward_allowed", True)
        for row in p["rows"]])
    artifact = admit_run(run_dir)
    assert artifact["status"] == "passed_bounded_partial_source_admission"
    assert artifact["blockers"] == []
    # The tier's own promise is unchanged: the artifact still declares forward_allowed
    # false, because admission is not a forward and not an accuracy result.
    assert all(row["forward_allowed"] is False for row in artifact["rows"])


def test_a_model_forward_in_the_source_row_blocks_the_tier(run_dir: Path):
    _mutate(run_dir, "train_inputs.json", lambda p: [
        row["model_a_read_only_preflight"].__setitem__("forward_count", 1)
        for row in p["rows"]])
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"
    assert any(blocker.startswith("preflight_forward_count_nonzero:")
               for blocker in artifact["blockers"])


def test_training_during_the_source_run_blocks_the_tier(run_dir: Path):
    _mutate(run_dir, "train_inputs.json", lambda p: [
        row["model_a_read_only_preflight"].__setitem__("training_started", True)
        for row in p["rows"]])
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"
    assert any(blocker.startswith("preflight_training_started:")
               for blocker in artifact["blockers"])


def test_an_accuracy_claim_in_the_source_row_blocks_the_tier(run_dir: Path):
    _mutate(run_dir, "train_inputs.json", lambda p: [
        row["model_a_read_only_preflight"].__setitem__("accuracy_evaluated", True)
        for row in p["rows"]])
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"
    assert any(blocker.startswith("preflight_accuracy_claimed:")
               for blocker in artifact["blockers"])


# --------------------------------------------------------------------------- #
# audit gate
# --------------------------------------------------------------------------- #

def test_an_unpassed_independent_audit_blocks_the_tier(run_dir: Path):
    _mutate(run_dir, "independent_audit.json",
            lambda p: p.__setitem__("status", "blocked"))
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


def test_audit_mismatches_block_the_tier(run_dir: Path):
    _mutate(run_dir, "independent_audit.json",
            lambda p: p.__setitem__("mismatches", ["input_hash_mismatch"]))
    artifact = admit_run(run_dir)
    assert artifact["status"] == "blocked"


# --------------------------------------------------------------------------- #
# tag permanence
# --------------------------------------------------------------------------- #

def test_validation_rejects_a_stripped_source_partial_tag(run_dir: Path):
    artifact = admit_run(run_dir)
    tampered = copy.deepcopy(artifact)
    del tampered["rows"][0]["source_partial"]
    result = validate_admitted_rows(tampered)
    assert result["valid"] is False
    assert any("source_partial_tag_missing" in issue for issue in result["issues"])


def test_validation_rejects_an_upgraded_full_source_admission(run_dir: Path):
    artifact = admit_run(run_dir)
    tampered = copy.deepcopy(artifact)
    tampered["rows"][0]["full_source_admission"] = True
    result = validate_admitted_rows(tampered)
    assert result["valid"] is False
    assert any("full_source_admission_not_false" in issue for issue in result["issues"])


def test_validation_rejects_a_changed_stratification_key(run_dir: Path):
    artifact = admit_run(run_dir)
    tampered = copy.deepcopy(artifact)
    tampered["r4_stratification_key"] = "full_source"
    result = validate_admitted_rows(tampered)
    assert result["valid"] is False


def test_validation_rejects_missing_tokens(run_dir: Path):
    artifact = admit_run(run_dir)
    tampered = copy.deepcopy(artifact)
    tampered["rows"][0]["target_tokens"] = []
    result = validate_admitted_rows(tampered)
    assert result["valid"] is False
    assert any("target_tokens_missing" in issue for issue in result["issues"])


def test_source_bound_assessment_is_pure(run_dir: Path):
    """The assessment helper must not mutate its input."""
    payload = json.loads((run_dir / "train_inputs.json").read_text(encoding="utf-8"))
    snapshot = copy.deepcopy(payload)
    assess_source_bound(payload["rows"][0])
    assert payload == snapshot


def test_typed_assessment_requires_every_role_to_be_fresh(run_dir: Path):
    evidence = json.loads((run_dir / "typed_evidence.json").read_text(encoding="utf-8"))
    oracle = json.loads((run_dir / "typed_oracle.json").read_text(encoding="utf-8"))
    assert assess_typed_completeness(evidence["rows"], oracle)["accepted"] is True
    evidence["rows"][0]["source_attestation"]["fresh_container"] = False
    result = assess_typed_completeness(evidence["rows"], oracle)
    assert result["accepted"] is False


# --------------------------------------------------------------------------- #
# the real three-seed cohort (skipped when the artifacts are absent)
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(not (REAL_RUN / "admitted_train.json").is_file(),
                    reason="real R3b admitted artifact not present")
def test_real_three_seed_cohort_is_admitted_and_tagged():
    artifact = json.loads((REAL_RUN / "admitted_train.json").read_text(encoding="utf-8"))
    assert artifact["schema"] == SCHEMA
    assert artifact["status"] == "passed_bounded_partial_source_admission"
    assert artifact["tier"] == TIER
    assert artifact["counts"]["admitted_rows"] == 12
    assert artifact["counts"]["rejected_rows"] == 0
    assert artifact["counts"]["implementations"] == ["Node.js"]
    assert validate_admitted_rows(artifact)["valid"] is True
    for row in artifact["rows"]:
        assert row["source_partial"] is True
        assert row["source_coverage"] == "partial"
        assert row["admission_tier"] == TIER
        assert row["r4_stratification_key"] == STRATUM
        assert row["full_source_admission"] is False
        assert row["training_execution_allowed"] is False
        assert row["chunked_input_plan"]["lossless"] is True
