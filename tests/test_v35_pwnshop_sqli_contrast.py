import json
import hashlib

import pytest

from scripts.audit_v35_pwnshop_sqli_contrast import (
    APP,
    DB_ID,
    EXPECTED_STATUS,
    NODE,
    NODE_ID,
    audit_contrast,
)
from scripts.run_v35_pwnshop_sqli_contrast import patched_app_source


def _valid_reports() -> dict[str, dict]:
    rows = {}
    for lane in EXPECTED_STATUS:
        query_sha = "a" * 64 if lane != "reference" else "b" * 64
        app_image = "sha256:fixed-image" if lane == "hard_negative" else APP.split("@", 1)[1]
        count = 3 if lane == "candidate" else 0
        rows[lane] = {
            "schema": "bba-v35-pwnshop-sqli-lane-v1",
            "lane": lane,
            "status": EXPECTED_STATUS[lane],
            "health_status": 200,
            "health_helper_image": NODE,
            "health_helper_image_id": NODE_ID,
            "target_contacted": True,
            "network_internal": True,
            "published_ports": False,
            "host_mounts": False,
            "fresh_container": True,
            "fresh_database": True,
            "read_only_probe": True,
            "raw_response_persisted": False,
            "model_forwards": 0,
            "training": False,
            "accuracy_evaluated": False,
            "promotion_allowed": False,
            "vulnerability_claim_allowed": False,
            "teardown_verified": True,
            "network_teardown_verified": True,
            "preexisting_container_ids_preserved": True,
            "probe": {
                "method": "GET",
                "path": "/search",
                "parameter": "q",
                "fixture_id": "neutral-search-control-v1" if lane == "reference" else "same-search-probe-v1",
                "sha256": query_sha,
                "raw_value_persisted": False,
                "model_context_included": False,
            },
            "observation": {
                "http_status": 200,
                "result_count": count,
                "rendered_card_count": count,
                "response_body_persisted": False,
            },
            "containers": [
                {"id": f"{lane}-db", "image_id": DB_ID, "published_ports": False, "mount_types": []},
                {"id": f"{lane}-app", "image_id": app_image, "published_ports": False, "mount_types": []},
            ],
        }
    rows["hard_negative"]["fixed_image_patch"] = {
        "image_id": "sha256:fixed-image",
        "base_image": APP,
        "patched_file": "src/app.js",
        "patched_file_sha256": hashlib.sha256(patched_app_source().encode()).hexdigest(),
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


def test_pwnshop_search_repair_binds_both_like_terms_and_preserves_route_source():
    patched = patched_app_source()

    assert 'WHERE name LIKE ? OR description LIKE ?' in patched
    assert 'db.query(sqlQuery, [searchPattern, searchPattern]' in patched
    assert "LIKE '%${query}%'" not in patched
    assert "app.get('/search', searchLimiter" in patched


def test_pwnshop_sql_contrast_audit_accepts_matched_candidate_reference_and_repair(tmp_path):
    result = audit_contrast(_write_reports(tmp_path, _valid_reports()))

    assert result["status"] == "passed_candidate_reference_hard_negative_contrast_only"
    assert result["candidate_result_count"] == 3
    assert result["reference_result_count"] == 0
    assert result["hard_negative_result_count"] == 0
    assert result["accuracy_evaluated"] is False
    assert result["vulnerability_claim_allowed"] is False


@pytest.mark.parametrize("defect", ["different_probe", "reused_container", "negative_effect"])
def test_pwnshop_sql_contrast_audit_rejects_invalid_evidence(tmp_path, defect):
    rows = _valid_reports()
    if defect == "different_probe":
        rows["hard_negative"]["probe"]["sha256"] = "c" * 64
    elif defect == "reused_container":
        rows["reference"]["containers"][0]["id"] = rows["candidate"]["containers"][0]["id"]
    else:
        rows["hard_negative"]["observation"]["result_count"] = 1
        rows["hard_negative"]["observation"]["rendered_card_count"] = 1

    result = audit_contrast(_write_reports(tmp_path, rows))

    assert result["status"] == "blocked_contrast_contract"
