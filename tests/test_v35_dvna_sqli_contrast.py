import hashlib
import json
from pathlib import Path

import pytest

from scripts.audit_v35_dvna_sqli_contrast import APP, EXPECTED_STATUS, audit_contrast
from scripts.run_v35_dvna_sqli_contrast import patched_app_handler

ROOT = Path(__file__).resolve().parents[1]


def _valid_reports():
    rows = {}
    for index, lane in enumerate(EXPECTED_STATUS):
        present = lane == "candidate"
        fingerprint = "a" * 64 if lane != "reference" else "b" * 64
        image_id = "sha256:fixed" if lane == "hard_negative" else APP.split("@", 1)[1]
        rows[lane] = {
            "schema": "bba-v35-dvna-sqli-lane-v1",
            "lane": lane,
            "status": EXPECTED_STATUS[lane],
            "app_image": "bba-v35-dvna-fixed:test" if lane == "hard_negative" else APP,
            "target_contacted": True,
            "network_mode": "none",
            "published_ports": False,
            "host_mounts": False,
            "fresh_container": True,
            "fresh_sqlite_database": True,
            "authenticated_synthetic_fixture": True,
            "read_only_probe": True,
            "raw_response_persisted": False,
            "session_data_persisted": False,
            "model_forwards": 0,
            "training": False,
            "accuracy_evaluated": False,
            "promotion_allowed": False,
            "vulnerability_claim_allowed": False,
            "database_schema_ready": True,
            "login_status": 200,
            "flow_process_exit": 0,
            "teardown_verified": True,
            "preexisting_container_ids_preserved": True,
            "probe": {
                "method": "POST",
                "path": "/app/usersearch",
                "parameter": "login",
                "content_type": "application/x-www-form-urlencoded",
                "fixture_id": "neutral-search-control-v1" if lane == "reference" else "same-usersearch-probe-v1",
                "sha256": fingerprint,
                "raw_value_persisted": False,
                "model_context_included": False,
            },
            "setup": {
                "registration_page_status": 200,
                "registration_status": 302,
                "registration_redirect_class": "learn",
                "authenticated_route_status": 200,
                "session_cookie_persisted": False,
            },
            "observation": {
                "search_status": 200,
                "result_present": present,
                "user_not_found": not present,
                "result_count": 1 if present else 0,
                "raw_html_persisted": False,
            },
            "container": {
                "id": f"container-{index}",
                "image_id": image_id,
                "network_mode": "none",
                "published_ports": False,
                "bind_mounts": False,
                "mount_types": ["tmpfs"],
                "tmpfs_paths": ["/tmp"],
                "rootfs_read_only": False,
            },
        }
    rows["hard_negative"]["fixed_image_patch"] = {
        "tag": "bba-v35-dvna-fixed:test",
        "image_id": "sha256:fixed",
        "base_image": APP,
        "patched_file": "core/appHandler.js",
        "patched_file_sha256": hashlib.sha256(patched_app_handler().encode()).hexdigest(),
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


def test_dvna_usersearch_repair_uses_sequelize_replacements():
    fixed = patched_app_handler()

    assert "login=:login" in fixed
    assert "replacements: { login: req.body.login }" in fixed
    assert "WHERE login='\" + req.body.login" not in fixed
    route_source = ROOT / "research/website_hybrid_plan_execution_v1/independent_targets_v35/evaluator_sources/dvna/routes/app.js"
    assert "router.post('/usersearch', authHandler.isAuthenticated, appHandler.userSearch)" in route_source.read_text(encoding="utf-8")


def test_dvna_sqli_contrast_audit_accepts_authenticated_matched_replay(tmp_path):
    result = audit_contrast(_write_reports(tmp_path, _valid_reports()))

    assert result["status"] == "passed_candidate_reference_hard_negative_contrast_only"
    assert result["candidate_result_count"] == 1
    assert result["reference_result_count"] == 0
    assert result["hard_negative_result_count"] == 0
    assert result["synthetic_setup_created_account"] is True
    assert result["probe_read_only"] is True
    assert result["accuracy_evaluated"] is False


@pytest.mark.parametrize("defect", ["probe_mismatch", "negative_row", "container_reuse"])
def test_dvna_sqli_contrast_audit_rejects_invalid_pairs(tmp_path, defect):
    rows = _valid_reports()
    if defect == "probe_mismatch":
        rows["hard_negative"]["probe"]["sha256"] = "c" * 64
    elif defect == "negative_row":
        rows["hard_negative"]["observation"]["result_present"] = True
        rows["hard_negative"]["observation"]["user_not_found"] = False
        rows["hard_negative"]["observation"]["result_count"] = 1
    else:
        rows["reference"]["container"]["id"] = rows["candidate"]["container"]["id"]

    result = audit_contrast(_write_reports(tmp_path, rows))

    assert result["status"] == "blocked_contrast_contract"
