import hashlib
import json

import pytest

from scripts.audit_v35_pwnshop_prototype_pollution_contrast import APP, DB, NODE, audit_contrast
from scripts.run_v35_pwnshop_prototype_pollution_contrast import patched_app_source


def _valid_reports():
    rows = {}
    for lane, status in {
        "candidate": "candidate_prototype_marker_persisted_across_requests",
        "reference": "reference_clean_no_prototype_marker",
        "hard_negative": "matched_hard_negative_no_prototype_marker",
    }.items():
        negative = lane == "hard_negative"
        reference = lane == "reference"
        network = f"bba-v35-pp-{lane}-net"
        candidate_effect = lane == "candidate"
        clean_effect = not candidate_effect
        rows[lane] = {
            "schema": "bba-v35-pwnshop-prototype-pollution-lane-v1",
            "lane": lane,
            "status": status,
            "target_image": "bba-v35-pwnshop-pp-fixed:test" if negative else APP,
            "database_image": DB,
            "health_helper_image": NODE,
            "network_internal_only": True,
            "network_name": network,
            "published_ports": False,
            "host_mounts": False,
            "fresh_app_container": True,
            "fresh_database_container": True,
            "database_tmpfs_only": True,
            "target_contacted": True,
            "raw_request_persisted_in_report": False,
            "raw_response_persisted_in_report": False,
            "synthetic_credentials_persisted_in_report": False,
            "probe_value_written_to_temporary_target_audit_log": True,
            "temporary_target_database_discarded_after_lane": True,
            "model_forwards": 0,
            "training": False,
            "accuracy_evaluated": False,
            "promotion_allowed": False,
            "vulnerability_claim_allowed": False,
            "teardown_verified": True,
            "network_teardown_verified": True,
            "preexisting_container_ids_preserved": True,
            "probe": {
                "method": "POST",
                "path": "/search/filters",
                "content_type": "application/json",
                "fixture_id": "neutral_default_filter_v1" if reference else "same_falsey_proto_property_v1",
                "sha256": "b" * 64 if reference else "a" * 64,
                "raw_value_persisted_in_report": False,
                "raw_value_written_to_temporary_target_audit_log": True,
                "model_context_included": False,
            },
            "observation": {
                "registration_status": 302,
                "login_redirect_class": "verify_otp",
                "otp_verified": True,
                "baseline_status": 200,
                "baseline_marker_present": False,
                "post_status": 200,
                "post_marker_present": candidate_effect,
                "post_marker_matches_empty_value": candidate_effect,
                "after_status": 200,
                "after_marker_persisted": candidate_effect,
                "filter_defaults_preserved": True,
                "candidate_effect": candidate_effect,
                "clean_effect": clean_effect,
            },
            "containers": [
                {
                    "name": f"{lane}-db",
                    "id": f"{lane}-db-id",
                    "image_id": "sha256:" + DB.split("@sha256:", 1)[1],
                    "network_mode": network,
                    "published_ports": False,
                    "bind_mounts": False,
                    "mount_types": ["tmpfs", "tmpfs"],
                },
                {
                    "name": f"{lane}-app",
                    "id": f"{lane}-app-id",
                    "image_id": "sha256:fixed" if negative else "sha256:" + APP.split("@sha256:", 1)[1],
                    "network_mode": network,
                    "published_ports": False,
                    "bind_mounts": False,
                    "mount_types": [],
                },
            ],
        }
    rows["hard_negative"]["fixed_image_patch"] = {
        "tag": "bba-v35-pwnshop-pp-fixed:test",
        "image_id": "sha256:fixed",
        "base_image": APP,
        "patched_file": "src/app.js",
        "patched_file_sha256": hashlib.sha256(patched_app_source().encode("utf-8")).hexdigest(),
    }
    rows["hard_negative"]["temporary_image_tag_removed"] = True
    return rows


def _write_reports(tmp_path, rows):
    paths = {}
    for lane, row in rows.items():
        path = tmp_path / f"{lane}.json"
        path.write_text(json.dumps(row), encoding="utf-8")
        paths[lane] = path
    return paths


def test_repair_drops_non_default_keys_before_lodash_merge():
    patched = patched_app_source()

    assert "Object.prototype.hasOwnProperty.call(DEFAULT_FILTERS, key)" in patched
    assert "_.merge({}, DEFAULT_FILTERS, safePrefs)" in patched
    assert "_.merge({}, DEFAULT_FILTERS, userPrefs)" not in patched


def test_contrast_audit_accepts_falsey_cross_request_effect_and_repair(tmp_path):
    result = audit_contrast(_write_reports(tmp_path, _valid_reports()))

    assert result["status"] == "passed_candidate_reference_hard_negative_contrast_only"
    assert result["candidate_prototype_marker_persisted_across_requests"] is True
    assert result["reference_clean"] is True
    assert result["same_input_repaired_negative_clean"] is True
    assert result["fresh_container_count"] == 6
    assert result["fresh_internal_network_count"] == 3
    assert result["accuracy_evaluated"] is False
    assert result["vulnerability_claim_allowed"] is False


@pytest.mark.parametrize("defect", ["changed_repair_input", "reused_container", "external_network", "negative_pollution", "unrecorded_probe_log"])
def test_contrast_audit_rejects_invalid_evidence(tmp_path, defect):
    rows = _valid_reports()
    if defect == "changed_repair_input":
        rows["hard_negative"]["probe"]["sha256"] = "c" * 64
    elif defect == "reused_container":
        rows["reference"]["containers"][0]["id"] = rows["candidate"]["containers"][0]["id"]
    elif defect == "external_network":
        rows["candidate"]["network_internal_only"] = False
    elif defect == "negative_pollution":
        rows["hard_negative"]["observation"]["after_marker_persisted"] = True
    else:
        rows["candidate"]["probe_value_written_to_temporary_target_audit_log"] = False

    result = audit_contrast(_write_reports(tmp_path, rows))

    assert result["status"] == "blocked_contrast_contract"
