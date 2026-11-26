"""Independent, read-only gate for PyGoat Model A TRAIN inputs.

This audit never contacts Docker, a website, DeepSeek, Chromium, or EVAL. It
recomputes the canonical input, deterministic policy target, pinned-checkpoint
OOV/capacity preflight, and dataset/report digests from saved artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.audit_candidate_compatibility import compatibility
from app.audit_candidate_registry import COLLECTOR_V2_PROFILE, PROFILES
from app.audit_model_worker import file_sha
from app.audit_policy_supervision import policy_targets
from app.audit_runtime_contract import digest
from app.browser_source_successor import encode_successor
from app.chunked_page_input import build_chunked_page_plan
from app.pg331_web_tokenizer import STATIC_AXIS_ORDER, _raw_field_paths


EXPECTED_IMAGE_DIGEST = "d3d9fd5c11e9cede607116165996580cc203c73ee18c639f7d49cea6ff1e1fb4"
EXPECTED_SOURCE_GROUP = "pygoat-django-v2.0.1"
SUPPORTED_SCHEMAS = {
    "bba-desktop-model-a-pygoat-train-collection-v1",
    "bba-desktop-model-a-pygoat-train-collection-v2",
    "bba-desktop-model-a-pygoat-train-collection-v3",
}
SCHEMA_V1 = "bba-desktop-model-a-pygoat-train-collection-v1"
SCHEMA_V2 = "bba-desktop-model-a-pygoat-train-collection-v2"
SCHEMA_V3 = "bba-desktop-model-a-pygoat-train-collection-v3"
CHUNKED_SEGMENT_CAPACITY = 1024
CHUNKED_MAX_SEGMENTS = 128


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _oov_counts(check: dict[str, Any]) -> tuple[int, int]:
    """Return (occurrences, distinct token types) without conflating them."""
    return int(check["unknown_token_count"]), len(set(check["unknown_token_types"]))


def _collection_provenance_mismatches(collection_schema: str, row: dict[str, Any],
                                      record: dict[str, Any]) -> list[str]:
    failure_feedback = record.get("observations", {}).get("failure_feedback", {})
    if collection_schema == SCHEMA_V1:
        # v1 copied local browser-policy aborts into the target's failure axis.
        if failure_feedback.get("failure_class") == "blocked":
            return ["collector_policy_block_mislabeled_as_target_failure"]
        return []
    if collection_schema not in {SCHEMA_V2, SCHEMA_V3}:
        return []

    mismatches: list[str] = []
    diagnostics = row.get("collector_policy_diagnostics")
    expected_diagnostic_keys = {
        "schema", "measurement_window", "blocked_method_or_origin_count",
        "blocked_unapproved_route_count", "model_input_included",
    }
    valid_diagnostics = (
        isinstance(diagnostics, dict)
        and set(diagnostics) == expected_diagnostic_keys
        and diagnostics.get("schema") == "bba-browser-collection-policy-diagnostics-v1"
        and diagnostics.get("measurement_window") == "navigation_through_source_capture"
        and type(diagnostics.get("blocked_method_or_origin_count")) is int
        and diagnostics["blocked_method_or_origin_count"] >= 0
        and type(diagnostics.get("blocked_unapproved_route_count")) is int
        and diagnostics["blocked_unapproved_route_count"] >= 0
        and diagnostics.get("model_input_included") is False
    )
    if not valid_diagnostics:
        mismatches.append("collector_policy_diagnostics_invalid")
    expected_failure_fields = (
        "failure_class", "failure_stage", "error_shape", "parse_error_class",
        "encoding_error_class", "redirect_error_class", "blocked_reason_class",
        "environment_failure_class", "previous_action", "next_action",
        "repair_delta_axis", "repair_outcome",
    )
    if (any(failure_feedback.get(name) != "not_observed" for name in expected_failure_fields)
            or failure_feedback.get("timeout_ms") is not None):
        mismatches.append("unobserved_failure_axis_claimed_as_target_evidence")
    return mismatches


def _load_checkpoint() -> tuple[dict[str, int], int, str]:
    import torch
    model_id, relative, pinned_sha = PROFILES[COLLECTOR_V2_PROFILE]["A"]
    path = ROOT / relative
    if file_sha(path) != pinned_sha:
        raise ValueError("model_a_checkpoint_identity_mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("schema") != "bba-A-collector-coordinates-v2":
        raise ValueError("model_a_checkpoint_schema_mismatch")
    return dict(checkpoint["vocabulary"]), int(checkpoint["config"]["max_length"]), pinned_sha


def audit(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir).resolve()
    try:
        path.relative_to(ROOT / "research" / "desktop_model_a_train_pygoat_v1")
    except ValueError:
        raise ValueError("audit_path_outside_pygoat_training_runs") from None
    dataset_path, report_path = path / "train_inputs.json", path / "report.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    vocabulary, max_length, candidate_sha = _load_checkpoint()
    blockers: list[str] = []
    mismatches: list[str] = []

    recorded_dataset_sha = dataset.get("dataset_sha256")
    dataset_payload = dict(dataset)
    dataset_payload.pop("dataset_sha256", None)
    dataset_sha_ok = recorded_dataset_sha == _sha(dataset_payload)
    if not dataset_sha_ok:
        mismatches.append("dataset_digest_mismatch")
    recorded_report_sha = report.get("report_sha256")
    report_payload = dict(report)
    report_payload.pop("report_sha256", None)
    report_sha_ok = recorded_report_sha == _sha(report_payload)
    if not report_sha_ok:
        mismatches.append("report_digest_mismatch")

    collection_schema = dataset.get("schema")
    if collection_schema not in SUPPORTED_SCHEMAS:
        mismatches.append("dataset_schema_mismatch")
    if report.get("run_id") != path.name.removeprefix("run-"):
        mismatches.append("run_id_mismatch")
    source = dataset.get("source", {})
    contract = dataset.get("collection_contract", {})
    split = dataset.get("split_contract", {})
    if source.get("image_digest") != EXPECTED_IMAGE_DIGEST or report.get("image_digest") != EXPECTED_IMAGE_DIGEST:
        mismatches.append("pinned_image_mismatch")
    if source.get("source_group") != EXPECTED_SOURCE_GROUP or source.get("implementation") != "Django":
        mismatches.append("source_group_mismatch")
    if source.get("network_mode") != "none" or source.get("external_network") is not False or source.get("bind_or_volume_mounts") is not False or source.get("published_ports") is not False:
        mismatches.append("isolation_contract_mismatch")
    if source.get("container_attestation", {}).get("network_mode") != "none":
        mismatches.append("container_attestation_mismatch")
    if split.get("split") != "train" or split.get("heldout_rows_used") != 0 or split.get("eval_rows_read") != 0 or split.get("v35_candidates_touched") is not False:
        mismatches.append("split_isolation_mismatch")
    if contract.get("methods_sent") != ["GET"] or contract.get("forms_submitted") != 0 or contract.get("active_probes") != 0 or contract.get("oracle_calls") != 0:
        mismatches.append("collection_boundary_mismatch")
    if contract.get("accuracy_evaluated") is not False or contract.get("vulnerability_capability_training_allowed") is not False:
        mismatches.append("unsupported_capability_claim")
    if report.get("model_a_checkpoint_sha256") != candidate_sha or dataset.get("model", {}).get("checkpoint_sha256") != candidate_sha:
        mismatches.append("candidate_checkpoint_binding_mismatch")
    if report.get("container_teardown_verified") is not True:
        blockers.append("container_teardown_not_verified")

    rows = dataset.get("rows")
    if not isinstance(rows, list):
        raise ValueError("train_rows_missing")
    recomputed: list[dict[str, Any]] = []
    all_oov_types: set[str] = set()
    for row in rows:
        if row.get("split") != "train" or row.get("source_group") != EXPECTED_SOURCE_GROUP:
            mismatches.append("row_split_or_source_mismatch")
        if row.get("vulnerability_label") != "not_assigned" or row.get("oracle") != "not_evaluated":
            mismatches.append("row_contains_unreviewed_vulnerability_label")
        record = row.get("input")
        if not isinstance(record, dict) or encode_successor(record.get("observations", {}), record.get("core_axes", {})) != record:
            mismatches.append("noncanonical_model_input")
            continue
        mismatches.extend(_collection_provenance_mismatches(collection_schema, row, record))
        if _raw_field_paths(record.get("observations", {})):
            mismatches.append("raw_or_evaluator_field_in_input")
        token_values = record.get("context_tokens", [])
        if (not isinstance(token_values, list) or any(
                not isinstance(token, str) or not re.fullmatch(r"[a-z0-9_.:-]+=[a-z0-9_.:-]+", token)
                or any(marker in token.casefold() for marker in ("http://", "https://", "<script", "javascript:", "select ", "union ", " or 1=1"))
                for token in token_values)):
            mismatches.append("raw_or_malformed_context_token")
        present_axes = set(record.get("observations", {}))
        if not set(STATIC_AXIS_ORDER).issubset(present_axes):
            blockers.append("observation_axis_missing")
        target = policy_targets(record)
        if target != row.get("target_values"):
            mismatches.append("deterministic_policy_target_mismatch")
        expected_tokens = ["[TARGET_BOS]", *[f"{slot}={target[slot]}" for slot in row.get("target_values", {})], "[TARGET_EOS]"]
        if row.get("target_tokens") != expected_tokens:
            mismatches.append("target_token_projection_mismatch")
        check = compatibility(record, vocabulary, max_length)
        if check != row.get("input_compatibility"):
            mismatches.append("checkpoint_preflight_mismatch")
        try:
            chunked = build_chunked_page_plan(record,
                max_segment_tokens=CHUNKED_SEGMENT_CAPACITY,
                max_segments=CHUNKED_MAX_SEGMENTS)
        except (TypeError, ValueError):
            chunked = None
            blockers.append("chunked_input_plan_failed")
        expected_chunked = None if chunked is None else {
            "schema": chunked.schema,
            "context_sha256": chunked.context_sha256,
            "segment_capacity": CHUNKED_SEGMENT_CAPACITY,
            "max_segments": CHUNKED_MAX_SEGMENTS,
            "segment_count": len(chunked.segments),
            "max_segment_tokens": chunked.max_segment_tokens,
            "context_token_count": chunked.context_token_count,
            "axis_segment_index": chunked.axis_segment_index,
            "lossless": chunked.lossless,
        }
        if collection_schema == SCHEMA_V3 and row.get("chunked_input_plan") != expected_chunked:
            mismatches.append("chunked_input_plan_mismatch")
        oov_occurrences, distinct_oov_types = _oov_counts(check)
        all_oov_types.update(check["unknown_token_types"])
        recomputed.append({
            "input_sha256": record["input_sha256"],
            "token_count": len(record["context_tokens"]),
            "required_window": record["required_window"],
            "oov_occurrences": oov_occurrences,
            "oov_types": distinct_oov_types,
            "missing_core_axes": list(record["core_missing_axes"]),
            "missing_core_axis_count": len(record["core_missing_axes"]),
            "tokenizer_lossy": bool(record["pg331_loss_report"].get("lossy")),
            "chunked_segment_count": len(chunked.segments) if chunked else None,
            "chunked_max_segment_tokens": chunked.max_segment_tokens if chunked else None,
            "chunked_lossless": bool(chunked and chunked.lossless),
            "training_eligible": bool(record.get("training_eligible")),
            "target_next_action": target.get("next_action"),
        })

    unique_inputs = len({row["input_sha256"] for row in recomputed})
    duplicate_rows = len(recomputed) - unique_inputs
    capacity_rows = sum(row["required_window"] > max_length for row in recomputed)
    oov_rows = sum(row["oov_occurrences"] > 0 for row in recomputed)
    incomplete_rows = sum(row["missing_core_axis_count"] > 0 for row in recomputed)
    lossy_rows = sum(row["tokenizer_lossy"] for row in recomputed)
    chunked_rows_over_capacity = sum(
        row["chunked_segment_count"] is None
        or row["chunked_segment_count"] > CHUNKED_MAX_SEGMENTS
        or row["chunked_max_segment_tokens"] is None
        or row["chunked_max_segment_tokens"] > CHUNKED_SEGMENT_CAPACITY
        or not row["chunked_lossless"]
        for row in recomputed)
    if not recomputed:
        blockers.append("no_train_rows")
    if capacity_rows:
        blockers.append("candidate_context_capacity_exceeded")
    if oov_rows:
        blockers.append("checkpoint_vocabulary_oov")
    if incomplete_rows:
        blockers.append("required_core_observations_missing")
    if lossy_rows:
        blockers.append("tokenizer_loss_present")
    if collection_schema == SCHEMA_V3:
        if dataset.get("model", {}).get("chunked_architecture") != "ChunkedAxisComposedModel-v1":
            mismatches.append("chunked_architecture_identity_mismatch")
        if dataset.get("model", {}).get("chunked_architecture_checkpoint_exists") is not False:
            mismatches.append("unverified_chunked_checkpoint_claim")
        if dataset.get("model", {}).get("chunked_segment_capacity") != CHUNKED_SEGMENT_CAPACITY or \
                dataset.get("model", {}).get("chunked_max_segments") != CHUNKED_MAX_SEGMENTS:
            mismatches.append("chunked_capacity_contract_mismatch")
        if chunked_rows_over_capacity:
            blockers.append("chunked_input_capacity_exceeded")
        blockers.append("chunked_candidate_checkpoint_unavailable")
    if any(row["target_next_action"] != "ask" for row in recomputed):
        blockers.append("policy_targets_not_uniformly_safe_ask")
    if any(row["training_eligible"] for row in recomputed):
        mismatches.append("collector_marked_row_training_eligible_without_audit")
    counts = {
        "rows": len(recomputed), "unique_inputs": unique_inputs, "duplicate_rows": duplicate_rows,
        "rows_over_candidate_capacity": capacity_rows, "rows_with_oov": oov_rows,
        "oov_token_occurrences": sum(row["oov_occurrences"] for row in recomputed),
        "distinct_oov_token_types": len(all_oov_types),
        "rows_with_missing_axes": incomplete_rows, "rows_with_tokenizer_loss": lossy_rows,
        "chunked_rows_over_capacity": chunked_rows_over_capacity,
        "rows_eligible_for_training": sum(row["training_eligible"] for row in recomputed),
    }
    # Cross-check the fields the collector actually writes; audit-only
    # derived quantities such as duplicate_rows and rows are not report fields.
    for key, value in counts.items():
        if key in dataset.get("counts", {}) and dataset["counts"][key] != value:
            mismatches.append(f"collector_count_mismatch:{key}")
    if report.get("counts") != dataset.get("counts") or report.get("request_counts") != dataset.get("observed_request_counts"):
        mismatches.append("report_dataset_summary_mismatch")

    if mismatches:
        status = "audit_failed"
        next_action = "exclude this collection artifact; correct observation provenance and recollect under the v2 contract"
    elif blockers:
        status = "diagnostic_only_blocked"
        if collection_schema == SCHEMA_V3 and not chunked_rows_over_capacity:
            next_action = ("Lossless chunked input fits the observed pages, but the pinned legacy Model A checkpoint is incompatible and "
                "no trained chunked checkpoint exists. Capture missing same-origin source/required observations, build a TRAIN-only vocabulary, "
                "and collect independently typed candidate/reference/repaired-negative TRAIN evidence before any optimizer step.")
        else:
            next_action = "repair whole-page context capacity and vocabulary, then collect independently typed positive/negative TRAIN evidence before any Model A optimizer step"
    else:
        # Even a clean policy dataset does not establish vulnerability
        # accuracy; a separate typed positive/negative evaluation is required.
        status = "policy_train_inputs_audited_pending_accuracy_contract"
        next_action = "freeze a fresh independent EVAL cohort and establish the accuracy contract before training or promotion"
    result = {
        "schema": "bba-desktop-model-a-pygoat-train-independent-audit-v2",
        "run_id": report.get("run_id"), "status": status,
        "dataset_sha256": recorded_dataset_sha, "report_sha256": recorded_report_sha,
        "candidate_checkpoint_sha256": candidate_sha,
        "candidate_max_length": max_length,
        "counts": counts,
        "blockers": sorted(set(blockers)), "mismatches": sorted(set(mismatches)),
        "scope": {"split": "train", "audit_target_contacted": False, "audit_docker_contacted": False,
            "train_collection_target_contacted": bool(source.get("target_contacted")),
            "evaluation_candidates_read": False, "v35_candidates_touched": False,
            "model_forwarded": False, "optimizer_steps": 0, "accuracy_evaluated": False,
            "vulnerability_labels_present": False, "vulnerability_claim_allowed": False},
        "integrity": {"dataset_digest_valid": dataset_sha_ok, "report_digest_valid": report_sha_ok,
            "checkpoint_identity_valid": True},
        "row_summaries": recomputed,
        "next_action": next_action,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = audit(args.run_dir)
    # Keep the original v1 audit immutable as evidence of the earlier gate.
    out = Path(args.run_dir) / "independent_audit_v2.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else
          f"PYGOAT_TRAIN_AUDIT status={result['status']} rows={result['counts']['rows']} "
          f"unique={result['counts']['unique_inputs']} blocked={len(result['blockers'])} output={out}")
    return 0 if result["status"] != "audit_failed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
