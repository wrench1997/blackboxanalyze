from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import audit_desktop_xssmaze_dom_level7_typed_eval as audit
from scripts import run_desktop_xssmaze_dom_level7_typed_eval as runner


def _isolation() -> dict:
    return {
        "verified": True,
        "target": {
            "network_mode": "none",
            "published_ports": False,
            "non_tmpfs_mount_count": 0,
            "rootfs_read_only": True,
            "cap_drop_all": True,
            "no_new_privileges": True,
            "runtime_user": "2:2",
        },
        "browser": {
            "shares_target_network_namespace": True,
            "published_ports": False,
            "mount_count": 0,
            "rootfs_read_only": True,
            "cap_drop_all": True,
            "no_new_privileges": True,
            "runtime_user": runner.BROWSER_UID,
        },
    }


def _valid_report(tmp_path: Path) -> tuple[dict, Path]:
    root = tmp_path
    source_dir = root / "research" / "desktop_model_a_train_xssmaze_v1" / "browser_source_preflight" / "run-source"
    source_dir.mkdir(parents=True)
    source_path = source_dir / "report.json"
    source_report = {
        "schema": "bba-desktop-xssmaze-browser-source-preflight-v1",
        "status": "diagnostic_only_passed",
        "source_page_selector": "dom-level7",
        "target_catalog_contacted": False,
        "page_capture": {"candidate_assessment": {
            "complete_local_javascript_source": True,
            "training_eligible": False,
        }},
    }
    source_bytes = (json.dumps(source_report) + "\n").encode()
    source_path.write_bytes(source_bytes)
    roles = [
        ("candidate", "active_fragment_canary", 1, False),
        ("reference", "benign_fragment_reference", 0, False),
        ("hard_negative", "same_canary_with_csp_block", 0, True),
    ]
    lanes = []
    for index, (role, input_class, count, csp) in enumerate(roles):
        lanes.append({
            "role": role,
            "input_class": input_class,
            "status": "typed_match",
            "http_method": "GET",
            "route_path_sha256": runner.ROUTE_PATH_SHA256,
            "expected_oracle_requests": count,
            "observed_oracle_requests": count,
            "sidecar_request_count": count,
            "browser_exit_code": 0,
            "browser_output_shape": {
                "svg_element_count": 0 if role == "reference" else 1,
                "onload_attribute_count": 0 if role == "reference" else 1,
                "token_marker_present": role != "reference",
                "token_in_script": False,
                "token_in_body_text": False,
                "percent_encoded_svg_marker_present": False,
                "html_entity_svg_marker_present": False,
                "output_truncated": False,
            },
            "document_preflight": {
                "status": 200,
                "content_type_class": "html",
                "csp_header_present": csp,
            },
            "fresh_container": True,
            "page_and_payload_persisted": False,
            "target_container_id_sha256": f"{index + 1:064x}",
            "browser_container_id_sha256": f"{index + 4:064x}",
            "isolation_attestation": _isolation(),
        })
    report = {
        "schema": runner.SCHEMA,
        "status": "diagnostic_only_typed_eval_passed",
        "target_image": runner.pinned.TARGET_IMAGE,
        "target_source_revision": runner.pinned.TARGET_REVISION,
        "browser_image": runner.BROWSER_IMAGE,
        "browser_image_id": runner.BROWSER_IMAGE_ID,
        "route_selector": "dom-level7",
        "route_path_sha256": runner.ROUTE_PATH_SHA256,
        "oracle_kind": "loopback_sidecar_exact_token_request",
        "negative_control_kind": "same_route_csp_script_none",
        "lanes": lanes,
        "target_catalog_contacted": False,
        "target_answer_key_contacted": False,
        "raw_payload_or_url_or_page_or_response_persisted": False,
        "model_forwards": 0,
        "deepseek_plan_attempts": 0,
        "optimizer_steps": 0,
        "training_eligible": False,
        "labels_used_for_training": False,
        "eval_accessed": False,
        "v35_accessed": False,
        "accuracy_evaluated": False,
        "target_contacted_public": False,
        "external_network": False,
        "fresh_container_per_lane": True,
        "cleanup_verified": True,
        "cleanup_failures": [],
        "failures": [],
        "source_preflight": {
            "path": str(source_path.relative_to(root)).replace("\\", "/"),
            "sha256": hashlib.sha256(source_bytes).hexdigest(),
        },
    }
    report_path = root / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report, report_path


def test_independent_audit_accepts_only_the_full_typed_triplet(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    report, report_path = _valid_report(tmp_path)
    result = audit.audit_report(report, report_path)
    assert result["status"] == "passed"
    assert [lane["role"] for lane in result["lanes"]] == ["candidate", "reference", "hard_negative"]
    assert result["accuracy_evaluated"] is False
    assert result["training_eligible"] is False


def test_independent_audit_rejects_missing_positive_or_missing_csp_negative(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    report, report_path = _valid_report(tmp_path)
    report["lanes"][0]["observed_oracle_requests"] = 0
    report["lanes"][2]["document_preflight"]["csp_header_present"] = False
    result = audit.audit_report(report, report_path)
    assert result["status"] == "blocked"
    assert "candidate_typed_effect_mismatch" in result["failures"]
    assert "hard_negative_document_preflight_invalid" in result["failures"]


def test_independent_audit_checks_dom_injection_shape_even_when_oracle_matches(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    report, report_path = _valid_report(tmp_path)
    report["lanes"][0]["browser_output_shape"]["onload_attribute_count"] = 0
    result = audit.audit_report(report, report_path)
    assert result["status"] == "blocked"
    assert "candidate_browser_output_shape_invalid" in result["failures"]


def test_independent_audit_rejects_raw_oracle_payload_and_target_url(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    report, report_path = _valid_report(tmp_path)
    report["lanes"][0]["target_url"] = "http://127.0.0.1:3000/dom/level7/#<svg/onload=...>"
    result = audit.audit_report(report, report_path)
    assert result["status"] == "blocked"
    assert "raw_payload_route_or_csp_value_persisted" in result["failures"]
    assert "raw_lane_value_persisted" in result["failures"]
