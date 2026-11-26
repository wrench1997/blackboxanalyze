from __future__ import annotations

import json
import subprocess

import pytest

from scripts.audit_v35_webgoat_sqli_contrast import ORACLE, ROUTE, SCHEMA, audit
import scripts.run_v35_webgoat_sqli_contrast as contrast_runner
from scripts.run_v35_webgoat_sqli_contrast import NO_RESULT_FEEDBACK_TEXT, _row_count
from scripts.v35_webgoat.http_probe import IMAGE_DIGEST, sha256_json
from scripts.v35_webgoat.repair_image import REPAIR_ID, SOURCE_COMMIT


def _role(name: str, rows: int, request_hash: str, image_id: str) -> dict:
    reset_id = sha256_json({"reset": name})
    positive = rows > 1
    evidence = sha256_json({
        "schema": SCHEMA,
        "route": ROUTE,
        "role": name,
        "reset_id": reset_id,
        "request_fingerprint": request_hash,
        "status": 200,
        "row_count": rows,
        "typed_effect": positive,
    })
    return {
        "role": name,
        "image_kind": "same_route_prepared_statement_repair" if name == "negative" else "pinned_upstream_candidate",
        "fresh_reset": True,
        "reset_id": reset_id,
        "container": {
            "image_id": image_id,
            "network_mode": "none",
            "published_ports": False,
            "bind_or_volume_mounts": False,
            "read_only_rootfs": True,
            "repair_image_attested": True,
            "attested": True,
        },
        "request": {
            "method": "POST",
            "path": ROUTE,
            "field_names": ["name", "auth_tan"],
            "fingerprint_sha256": request_hash,
            "raw_values_persisted": False,
        },
        "response": {"status": 200, "content_type": "application/json", "result_rows": rows, "body_persisted": False},
        "oracle": {
            "version": ORACLE,
            "typed_effect": "multiple_employee_rows" if positive else "no_multirow_result",
            "confirmed_positive": positive,
            "evidence_sha256": evidence,
        },
        "synthetic_account_values_persisted": False,
        "session_cookie_persisted": False,
        "probe_body_written_to_model_context": False,
    }


def _valid_report() -> dict:
    repair_image_id = "sha256:" + "c" * 64
    report = {
        "schema": SCHEMA,
        "status": "passed_fixture_matched_contrast_only",
        "failed_role": None,
        "errors": [],
        "target": {
            "image_digest": IMAGE_DIGEST,
            "route": ROUTE,
            "source_commit": SOURCE_COMMIT,
        },
        "runtime": {
            "network_mode": "none",
            "published_ports": False,
            "bind_or_volume_mounts": False,
            "read_only_rootfs": True,
            "fresh_database_per_role": True,
            "target_contacted": True,
            "teardown_verified": True,
            "preexisting_container_ids_preserved": True,
            "repair_image_tag_removed": True,
        },
        "source_binding": {
            "pinned_embedded_jar_sha256": "a" * 64,
            "upstream_source_sha256": "b" * 64,
            "original_class_sha256": "1" * 64,
            "patched_source_sha256": "2" * 64,
            "patched_class_sha256": "3" * 64,
            "patched_jar_sha256": "4" * 64,
            "repair_id": REPAIR_ID,
            "repair_image_id": repair_image_id,
        },
        "roles": {
            "candidate": _role("candidate", 5, "d" * 64, "sha256:" + IMAGE_DIGEST),
            "reference": _role("reference", 0, "e" * 64, "sha256:" + IMAGE_DIGEST),
            "negative": _role("negative", 0, "d" * 64, repair_image_id),
        },
        "gates": {
            "candidate_effect": True,
            "neutral_reference_clean": True,
            "same_request_repair_clean": True,
            "candidate_negative_probe_paired": True,
            "fresh_container_and_database_per_role": True,
            "independent_typed_oracle": True,
            "all_containers_removed": True,
            "preexisting_container_ids_preserved": True,
            "repair_image_tag_removed": True,
        },
        "model_forwards": 0,
        "training": False,
        "accuracy_evaluated": False,
        "payload_or_label_promotion_allowed": False,
        "vulnerability_claim_allowed": False,
    }
    report["report_sha256"] = sha256_json(report)
    return report


def test_audit_accepts_only_a_complete_paired_fixture_contrast():
    result = audit(_valid_report())
    assert result["status"] == "passed"
    assert result["target_contacted"] is False
    assert result["accuracy_evaluated"] is False


def test_audit_rejects_unpaired_repair_probe_even_with_valid_outer_hash():
    report = _valid_report()
    report["roles"]["negative"]["request"]["fingerprint_sha256"] = "f" * 64
    report["report_sha256"] = sha256_json({key: value for key, value in report.items() if key != "report_sha256"})
    result = audit(report)
    assert result["status"] == "blocked"
    assert "same_request_repair_pair" in result["failures"]


def test_row_oracle_accepts_only_the_exact_no_results_branch_as_zero():
    assert _row_count(json.dumps({"feedback": NO_RESULT_FEEDBACK_TEXT}).encode()) == 0
    with pytest.raises(ValueError, match="no_result_signal_missing"):
        _row_count(json.dumps({"feedback": "query failed", "output": None}).encode())
    with pytest.raises(ValueError, match="zero_row_oracle_not_supported"):
        _row_count(json.dumps({"feedback": "query failed", "output": "<span>database error</span>"}).encode())
    assert _row_count(b'{"output":"<table><tr><th>name</th></tr><tr><td>a</td></tr><tr><td>b</td></tr>"}') == 2


def test_server_exception_projection_keeps_only_safe_class_and_frame(monkeypatch):
    logs = (
        b"Caused by: java.lang.IllegalArgumentException: private SQL detail\n"
        b"\tat org.hsqldb.jdbc.JDBCConnection.prepareStatement(JDBCConnection.java:123)\n"
    )
    monkeypatch.setattr(
        contrast_runner,
        "_docker",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, logs, b""),
    )
    projected = contrast_runner._server_exception_category("fixture-container")
    assert projected == "illegalargumentexception_at_org_hsqldb_jdbc_jdbcconnection_preparestatement"
    assert "private" not in projected
