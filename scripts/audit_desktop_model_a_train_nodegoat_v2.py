"""Read-only independent audit of the pinned NodeGoat TRAIN collection."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.audit_candidate_registry import COLLECTOR_V2_PROFILE, PROFILES
from app.audit_candidate_compatibility import compatibility
from app.audit_model_worker import file_sha
from app.audit_policy_supervision import policy_targets
from app.audit_web_observation import encode_successor
from app.chunked_page_input import build_chunked_page_plan
from app.pg331_web_tokenizer import _raw_field_paths


SCHEMA = "bba-desktop-model-a-nodegoat-train-collection-v2"
IMAGE_DIGEST = "1384d404f1eb89ba218a5988cccde902bb6b606e3ec70f60b185183f9639c392"
SOURCE_GROUP = "nodegoat-nirocr-image-1384d404"


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _source_ast_contract_errors(record, diagnostics):
    """Bind available AST facts independently of full-bundle completeness."""
    if diagnostics.get("schema") != "bba-source-analysis-diagnostics-v2":
        return []  # Older diagnostics did not record this source binding.
    count = diagnostics.get("parsed_ast_node_count")
    if type(count) is not int or count < 0:
        return ["invalid_source_ast_node_count"]
    counts = diagnostics.get("parse_status_counts")
    if not isinstance(counts, dict) or type(counts.get("parsed", 0)) is not int or counts.get("parsed", 0) < 0:
        return ["invalid_source_ast_parse_count"]
    parsed_count = counts.get("parsed", 0)
    if not parsed_count:
        return ["source_ast_count_without_parsed_scripts"] if count else []
    observed = record.get("observations", {}).get("javascript_surface", {})
    errors = []
    if observed.get("ast_node_count") != count:
        errors.append("parsed_ast_facts_not_preserved")
    expected_shape = ("parsed_ast" if diagnostics.get("coverage") == "parsed_main_frame_scripts"
        else "partial_parsed_ast")
    if observed.get("syntax_shape") != expected_shape:
        errors.append("source_syntax_coverage_not_preserved")
    return errors


def _checkpoint():
    import torch
    model_id, relative, pinned_sha = PROFILES[COLLECTOR_V2_PROFILE]["A"]
    path = ROOT / relative
    if file_sha(path) != pinned_sha:
        raise ValueError("model_a_checkpoint_identity_mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("schema") != "bba-A-collector-coordinates-v2":
        raise ValueError("model_a_checkpoint_schema_mismatch")
    return model_id, dict(checkpoint["vocabulary"]), int(checkpoint["config"]["max_length"]), pinned_sha


def audit(run_dir):
    path = Path(run_dir).resolve()
    try:
        path.relative_to(ROOT / "research" / "desktop_model_a_train_nodegoat_v1")
    except ValueError:
        raise ValueError("audit_path_outside_nodegoat_training_runs") from None
    dataset = json.loads((path / "train_inputs.json").read_text(encoding="utf-8"))
    report = json.loads((path / "report.json").read_text(encoding="utf-8"))
    model_id, vocabulary, max_length, checkpoint_sha = _checkpoint()
    mismatches = []
    blockers = []

    dataset_payload = dict(dataset)
    recorded_dataset_sha = dataset_payload.pop("dataset_sha256", None)
    dataset_sha_valid = recorded_dataset_sha == _sha(dataset_payload)
    if not dataset_sha_valid:
        mismatches.append("dataset_digest_mismatch")
    report_payload = dict(report)
    recorded_report_sha = report_payload.pop("report_sha256", None)
    report_sha_valid = recorded_report_sha == _sha(report_payload)
    if not report_sha_valid:
        mismatches.append("report_digest_mismatch")

    run_id = report.get("run_id")
    if run_id != path.name.removeprefix("run-"):
        mismatches.append("run_id_mismatch")
    source = dataset.get("source") or {}
    contract = dataset.get("collection_contract") or {}
    split = dataset.get("split_contract") or {}
    if (dataset.get("schema") != SCHEMA or source.get("image_digest") != IMAGE_DIGEST
            or report.get("image_digest") != IMAGE_DIGEST or source.get("source_group") != SOURCE_GROUP
            or source.get("implementation") != "Node.js"):
        mismatches.append("pinned_source_identity_mismatch")
    if source.get("network_mode") != "none" or source.get("external_network") is not False \
            or source.get("bind_or_volume_mounts") is not False or source.get("published_ports") is not False:
        mismatches.append("isolation_contract_mismatch")
    attestation = source.get("container_attestation") or {}
    if (attestation.get("network_mode") != "none" or attestation.get("external_network") is not False
            or attestation.get("published_port_count") != 0 or attestation.get("bind_or_volume_mount_count") != 0
            or attestation.get("tmpfs_mount_count") != 3
            or attestation.get("tmpfs_paths") != ["/data/db", "/run", "/tmp"]
            or attestation.get("restart_policy") != "no" or attestation.get("auto_remove") is not True
            or attestation.get("cap_drop_all") is not True or attestation.get("no_new_privileges") is not True):
        mismatches.append("container_attestation_mismatch")
    if (split.get("split") != "train" or split.get("heldout_rows_used") != 0
            or split.get("eval_rows_read") != 0 or split.get("v35_candidates_touched") is not False):
        mismatches.append("split_isolation_mismatch")
    if (contract.get("methods_sent") != ["GET"] or contract.get("forms_submitted") != 0
            or contract.get("active_probes") != 0 or contract.get("oracle_calls") != 0
            or contract.get("accuracy_evaluated") is not False
            or contract.get("vulnerability_labels_assigned") is not False
            or contract.get("vulnerability_capability_training_allowed") is not False
            or contract.get("policy_sft_training_allowed") is not False):
        mismatches.append("collection_boundary_mismatch")
    model = dataset.get("model") or {}
    if (model.get("model_id") != model_id or model.get("checkpoint_sha256") != checkpoint_sha
            or report.get("model_a_checkpoint_sha256") != checkpoint_sha
            or model.get("training_steps") != 0 or model.get("forward_count") != 0
            or model.get("chunked_architecture_checkpoint_exists") is not False):
        mismatches.append("model_isolation_mismatch")
    if report.get("container_teardown_verified") is not True:
        blockers.append("container_teardown_not_verified")

    rows = dataset.get("rows")
    if not isinstance(rows, list):
        raise ValueError("train_rows_missing")
    summaries = []
    all_oov = set()
    incomplete_source_rows = 0
    source_worker_failures = 0
    omitted_scripts = 0
    for row in rows:
        if row.get("split") != "train" or row.get("source_group") != SOURCE_GROUP:
            mismatches.append("row_split_or_source_mismatch")
        if row.get("vulnerability_label") != "not_assigned" or row.get("oracle") != "not_evaluated":
            mismatches.append("vulnerability_label_or_oracle_claimed")
        record = row.get("input")
        if (not isinstance(record, dict)
                or encode_successor(record.get("observations", {}), record.get("core_axes", {})) != record):
            mismatches.append("noncanonical_model_input")
            continue
        if _raw_field_paths(record.get("observations", {})):
            mismatches.append("raw_or_evaluator_field_in_input")
        policy_target = policy_targets(record)
        if policy_target != row.get("target_values"):
            mismatches.append("deterministic_policy_target_mismatch")
        expected_tokens = ["[TARGET_BOS]", *[f"{slot}={policy_target[slot]}" for slot in policy_target], "[TARGET_EOS]"]
        if row.get("target_tokens") != expected_tokens:
            mismatches.append("target_token_projection_mismatch")
        check = compatibility(record, vocabulary, max_length)
        if check != row.get("input_compatibility"):
            mismatches.append("candidate_preflight_mismatch")
        if row.get("collector_policy_diagnostics", {}).get("model_input_included") is not False:
            mismatches.append("collector_policy_entered_model_input")

        source_diag = row.get("source_analysis_diagnostics")
        diag_keys = {"schema", "coverage", "observed_script_count", "omitted_script_count",
            "parse_status_counts", "cpg_status_counts", "cpg_unavailable_reason_counts"}
        if isinstance(source_diag, dict) and source_diag.get("schema") == "bba-source-analysis-diagnostics-v2":
            diag_keys.add("parsed_ast_node_count")
        if not isinstance(source_diag, dict) or set(source_diag) != diag_keys \
                or source_diag.get("schema") not in {"bba-source-analysis-diagnostics-v1", "bba-source-analysis-diagnostics-v2"}:
            mismatches.append("source_analysis_diagnostics_missing_or_invalid")
            source_diag = {"coverage": "unknown", "observed_script_count": 0,
                "omitted_script_count": 0, "parse_status_counts": {},
                "cpg_status_counts": {}, "cpg_unavailable_reason_counts": {}}
        parse_counts = source_diag.get("parse_status_counts")
        cpg_counts = source_diag.get("cpg_status_counts")
        reason_counts = source_diag.get("cpg_unavailable_reason_counts")
        counter_maps_valid = all(isinstance(value, dict)
            and all(isinstance(key, str) and type(count) is int and count >= 0 for key, count in value.items())
            for value in (parse_counts, cpg_counts, reason_counts))
        if (source_diag.get("coverage") not in {"partial", "parsed_main_frame_scripts"}
                or type(source_diag.get("observed_script_count")) is not int
                or type(source_diag.get("omitted_script_count")) is not int
                or source_diag["observed_script_count"] < 0 or source_diag["omitted_script_count"] < 0
                or not counter_maps_valid
                or sum(parse_counts.values()) != source_diag["observed_script_count"]
                or sum(cpg_counts.values()) != source_diag["observed_script_count"]
                or sum(reason_counts.values()) != cpg_counts.get("unavailable", 0)):
            mismatches.append("source_analysis_diagnostics_counter_mismatch")
            parse_counts, cpg_counts, reason_counts = {}, {}, {}
        worker_statuses = ("analysis_worker_failed", "analysis_worker_timeout",
            "analysis_worker_native_failure", "analysis_worker_process_signal",
            "analysis_worker_unavailable", "analysis_worker_invalid_receipt")
        worker_failure_count = max(
            sum(parse_counts.get(status, 0) for status in worker_statuses),
            sum(reason_counts.get(status, 0) for status in worker_statuses))
        coverage_complete = source_diag.get("coverage") == "parsed_main_frame_scripts"
        syntax_state = (record.get("core_axes", {}).get("surface_syntax_observed") or {}).get("state")
        if coverage_complete and syntax_state != "observed":
            mismatches.append("complete_source_not_reflected_in_model_input")
        if not coverage_complete and syntax_state == "observed":
            mismatches.append("partial_source_mislabeled_as_complete_syntax")
        mismatches.extend(_source_ast_contract_errors(record, source_diag))
        incomplete_source_rows += int(not coverage_complete)
        source_worker_failures += worker_failure_count
        omitted_scripts += source_diag.get("omitted_script_count", 0)

        plan = build_chunked_page_plan(record, max_segment_tokens=int(row.get("chunked_input_plan", {}).get("segment_capacity", 0)))
        expected_plan = {"schema": plan.schema, "context_sha256": plan.context_sha256,
            "segment_capacity": int(row["chunked_input_plan"]["segment_capacity"]),
            "segment_count": len(plan.segments), "max_segment_tokens": plan.max_segment_tokens,
            "context_token_count": plan.context_token_count,
            "axis_segment_index": plan.axis_segment_index, "lossless": plan.lossless}
        if row.get("chunked_input_plan") != expected_plan:
            mismatches.append("chunked_input_plan_mismatch")

        unknown = set(check["unknown_token_types"])
        all_oov.update(unknown)
        summaries.append({"input_sha256": record["input_sha256"],
            "context_token_count": len(record["context_tokens"]),
            "legacy_required_window": record["required_window"],
            "legacy_oov_occurrences": check["unknown_token_count"],
            "legacy_oov_types": len(unknown),
            "missing_core_axis_count": len(record["core_missing_axes"]),
            "tokenizer_lossy": bool(record["pg331_loss_report"].get("lossy")),
            "chunk_segment_count": len(plan.segments),
            "chunk_max_segment_tokens": plan.max_segment_tokens,
            "chunk_plan_lossless": plan.lossless,
            "source_analysis_coverage": source_diag.get("coverage"),
            "source_parse_status_counts": dict(sorted(parse_counts.items())),
            "source_ast_count_binding_recorded": source_diag.get("schema") == "bba-source-analysis-diagnostics-v2",
            "cpg_unavailable_reason_counts": dict(sorted(reason_counts.items())),
            "target_next_action": policy_target["next_action"]})

    counts = {"pages_collected": len(rows), "rows_eligible_for_training": 0,
        "unique_inputs": len({row["input"]["input_sha256"] for row in rows}),
        "rows_over_legacy_candidate_capacity": sum(row["legacy_required_window"] > max_length for row in summaries),
        "rows_with_legacy_vocabulary_oov": sum(row["legacy_oov_occurrences"] > 0 for row in summaries),
        "legacy_oov_token_occurrences": sum(row["legacy_oov_occurrences"] for row in summaries),
        "legacy_oov_token_types": len(all_oov),
        "rows_with_missing_axes": sum(row["missing_core_axis_count"] > 0 for row in summaries),
        "rows_with_tokenizer_loss": sum(row["tokenizer_lossy"] for row in summaries),
        "rows_with_incomplete_source_analysis": incomplete_source_rows,
        "source_analysis_worker_failed_scripts": source_worker_failures,
        "omitted_script_count": omitted_scripts,
        "chunked_rows_over_capacity": sum(row["chunk_max_segment_tokens"] > 1024 for row in summaries)}
    if dataset.get("counts") != counts or report.get("counts") != counts:
        mismatches.append("collector_counts_mismatch")
    if report.get("request_counts") != dataset.get("observed_request_counts"):
        mismatches.append("request_count_mismatch")
    if not rows:
        blockers.append("no_train_inputs_collected")
    if counts["rows_with_legacy_vocabulary_oov"]:
        blockers.append("legacy_model_vocabulary_oov")
    if counts["rows_with_missing_axes"]:
        blockers.append("required_axes_unobserved_in_baseline_collection")
    if counts["rows_with_incomplete_source_analysis"]:
        blockers.append("incomplete_browser_source_analysis")
    if any(row["chunk_max_segment_tokens"] > 1024 or not row["chunk_plan_lossless"] for row in summaries):
        blockers.append("chunked_input_contract_failed")
    if dataset.get("status") != "train_inputs_collected_pending_independent_audit":
        mismatches.append("unexpected_dataset_status")

    if mismatches:
        status = "audit_failed"
    else:
        status = "diagnostic_only_blocked"
        blockers.append("new_chunked_architecture_untrained_and_no_typed_labels")
    result = {"schema": "bba-desktop-model-a-nodegoat-independent-audit-v2",
        "run_id": run_id, "status": status, "dataset_sha256": recorded_dataset_sha,
        "report_sha256": recorded_report_sha, "candidate_checkpoint_sha256": checkpoint_sha,
        "candidate_max_length": max_length, "counts": counts,
        "blockers": sorted(set(blockers)), "mismatches": sorted(set(mismatches)),
        "scope": {"split": "train", "audit_target_contacted": False,
            "train_collection_target_contacted": bool(source.get("target_contacted")),
            "audit_docker_contacted": False, "evaluation_candidates_read": False,
            "v35_candidates_touched": False, "model_forwarded": False, "optimizer_steps": 0,
            "vulnerability_labels_present": False, "accuracy_evaluated": False,
            "vulnerability_claim_allowed": False},
        "integrity": {"dataset_digest_valid": dataset_sha_valid,
            "report_digest_valid": report_sha_valid, "checkpoint_identity_valid": True},
        "row_summaries": summaries,
        "next_action": "repair incomplete source capture or parser failures, then acquire reviewed typed TRAIN labels; keep this baseline collection out of accuracy claims and fresh EVAL"}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = audit(args.run_dir)
    if args.write:
        out = Path(args.run_dir) / "independent_audit_v2.json"
        payload = dict(result)
        payload["audit_sha256"] = _sha(payload)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        result = payload
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else
        f"NODEGOAT_TRAIN_AUDIT status={result['status']} mismatches={len(result['mismatches'])} "
        f"rows={result['counts']['pages_collected']} eligible={result['counts']['rows_eligible_for_training']}")
    return 0 if not result["mismatches"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

