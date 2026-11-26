from __future__ import annotations

import json

from scripts import audit_desktop_xssmaze_browser_oracle_pilot as audit
from scripts import run_desktop_xssmaze_browser_oracle_pilot as pilot


def _valid_report() -> dict:
    source_preflight = pilot._preflight_evidence()
    lanes = []
    for index, (role, method, label, hits) in enumerate(
        (("candidate", "GET", True, 1), ("reference", "POST", True, 1), ("negative", "GET", False, 0)),
        start=1,
    ):
        target_id = f"{index:064x}"
        lanes.append({
            "role": role,
            "status": "execution_observed",
            "case_id": f"{index + 10:064x}",
            "route_path_sha256": f"{index + 20:064x}",
            "http_method": method,
            "target_catalog_class": "reflected-html" if label else "non-xss-control",
            "target_catalog_reach": "server",
            "target_catalog_exploitable": label,
            "delivery_axes": ["body" if method == "POST" else "query"],
            "execution_oracle": "separate_loopback_sidecar_request_listener",
            "oracle_hit_count": hits,
            "browser_exit_code": 0,
            "browser_output_bytes_discarded": 200,
            "fresh_container": True,
            "target_container_id_sha256": f"{index + 30:064x}",
            "browser_container_id_sha256": f"{index + 40:064x}",
            "isolation_attestation": {
                "verified": True,
                "target": {
                    "network_mode": "none", "published_ports": False,
                    "non_tmpfs_mount_count": 0, "rootfs_read_only": True,
                    "cap_drop_all": True, "no_new_privileges": True, "runtime_user": "2:2",
                },
                "browser": {
                    "network_mode": f"container:{target_id}", "shares_target_network_namespace": True,
                    "published_ports": False, "mount_count": 0, "rootfs_read_only": True,
                    "cap_drop_all": True, "no_new_privileges": True,
                    "runtime_user": pilot.BROWSER_UID,
                },
                "target_failures": [], "browser_failures": [],
            },
            "catalog_response_bytes": 396005,
            "catalog_response_sha256": "f" * 64,
            "raw_catalog_or_page_or_probe_persisted": False,
        })
    return {
        "schema": "bba-desktop-xssmaze-browser-oracle-pilot-v2",
        "status": "diagnostic_only_execution_oracle_passed",
        "target_image": pilot.pinned.TARGET_IMAGE,
        "target_source_revision": pilot.pinned.TARGET_REVISION,
        "browser_image": pilot.BROWSER_IMAGE,
        "browser_image_id": pilot.BROWSER_IMAGE_ID,
        "source_preflight": source_preflight,
        "catalog_projection_request": {"method": "GET", "path": "/map/json", "query": "", "answer_key_joined": False},
        "catalog_labels_are_target_self_reported": True,
        "catalog_labels_used_only_for_evaluator_lane_selection": True,
        "model_visible": False,
        "negative_control_kind": "source_catalog_non_xss_control_not_patched_repair",
        "lanes": lanes,
        "ask_lane": "not_evaluated_no_model_invocation",
        "model_forwards": 0,
        "deepseek_plan_attempts": 0,
        "optimizer_steps": 0,
        "training_allowed": False,
        "training_eligible": False,
        "labels_used_for_training": False,
        "eval_accessed": False,
        "v35_accessed": False,
        "accuracy_evaluated": False,
        "raw_payload_or_page_persisted": False,
        "target_contacted_public": False,
        "external_network": False,
        "fresh_container_per_lane": True,
        "cleanup_verified": True,
        "cleanup_failures": [],
        "failures": [],
    }


def test_audit_passes_only_the_complete_isolated_candidate_reference_control_pilot(tmp_path):
    report = _valid_report()
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False) + "\n", encoding="utf-8")
    result = audit.audit_report(report, path)
    assert result["status"] == "passed"
    assert result["lane_count"] == 3
    assert result["accuracy_evaluated"] is False


def test_audit_rejects_network_leak_or_persisted_target_url(tmp_path):
    report = _valid_report()
    report["lanes"][0]["isolation_attestation"]["browser"]["published_ports"] = True
    report["lanes"][1]["url"] = "http://127.0.0.1:3000/raw"
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False) + "\n", encoding="utf-8")
    result = audit.audit_report(report, path)
    assert result["status"] == "blocked"
    assert "candidate_isolation_fields_invalid" in result["failures"]
    assert "raw_marker_or_route_persisted" in result["failures"]

