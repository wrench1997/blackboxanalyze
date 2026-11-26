import hashlib
import json

import pytest

from scripts.audit_v35_dvna_dom_xss_contrast import APP, REQUIRED_ROUTES, audit_contrast
from scripts.run_v35_dvna_dom_xss_contrast import is_allowed_relay_request, patched_adminusers


def _valid_reports() -> dict[str, dict]:
    rows = {}
    for lane, status in {
        "candidate": "candidate_typed_dom_execution_observed",
        "reference": "reference_clean_no_typed_execution",
        "hard_negative": "matched_hard_negative_text_only",
    }.items():
        negative = lane == "hard_negative"
        neutral = lane == "reference"
        marker = "typed" if not neutral else "neutral"
        rows[lane] = {
            "schema": "bba-v35-dvna-dom-xss-lane-v1",
            "lane": lane,
            "status": status,
            "target_image": "bba-v35-dvna-domxss-fixed:test" if negative else APP,
            "target_contacted": True,
            "network_mode": "none",
            "published_ports": False,
            "host_mounts": False,
            "loopback_relay": {"bind_host": "127.0.0.1", "target_port_published": False},
            "fresh_container": True,
            "fresh_sqlite_database": True,
            "raw_request_persisted": False,
            "raw_response_persisted": False,
            "model_forwards": 0,
            "training": False,
            "accuracy_evaluated": False,
            "promotion_allowed": False,
            "vulnerability_claim_allowed": False,
            "teardown_verified": True,
            "preexisting_container_ids_preserved": True,
            "typed_effect": lane == "candidate",
            "reference_control": neutral,
            "matched_hard_negative": negative,
            "probe": {
                "method": "POST",
                "path": "/app/useredit",
                "stored_source": "user.name",
                "sink_route": "/app/admin/users",
                "sink_api_route": "/app/admin/usersapi",
                "fixture_id": "neutral-user-name-v1" if neutral else "same-stored-name-value-v1",
                "sha256": "b" * 64 if neutral else "a" * 64,
                "raw_value_persisted": False,
                "model_context_included": False,
            },
            "browser": {
                "engine": "Chromium",
                "browser_origin_loopback_only": True,
                "page_status": 200,
                "page_path": "/app/admin/users",
                "registration_complete": True,
                "account_id_seen": True,
                "update_complete": True,
                "users_api_seen": True,
                "typed_dom_execution_observed": lane == "candidate",
                "visible_value_text_observed": lane != "candidate",
                "external_network_attempts_blocked_count": 0,
                "external_network_attempt_hosts": [],
                "request_receipts": [{"method": method, "path": path} for method, path in REQUIRED_ROUTES],
                "relay_receipts": [
                    {"method": method, "path": path, "status": 302 if (method, path) == ("POST", "/register") else 200}
                    for method, path in REQUIRED_ROUTES
                ] + ([{"method": "GET", "path": "/__bba_xss_probe_missing.png", "status": 404}] if lane == "candidate" else []),
                "browser_request_count": 5,
                "relay_request_count": 6 if lane == "candidate" else 5,
                "relay_denied_route_count": 0,
                "response_body_persisted": False,
                "browser_error_class": None,
            },
            "container": {
                "id": f"{lane}-container",
                "image_id": "sha256:fixed-image" if negative else "sha256:" + APP.split("@sha256:", 1)[1],
                "network_mode": "none",
                "published_ports": False,
                "bind_mounts": False,
                "mount_types": ["tmpfs"],
            },
        }
    rows["hard_negative"]["fixed_image_patch"] = {
        "tag": "bba-v35-dvna-domxss-fixed:test",
        "image_id": "sha256:fixed-image",
        "base_image": APP,
        "patched_file": "views/app/adminusers.ejs",
        "patched_file_sha256": hashlib.sha256(patched_adminusers().encode("utf-8")).hexdigest(),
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


def test_repair_uses_text_content_for_each_untrusted_table_field():
    patched = patched_adminusers()

    assert "c_name.textContent = users[i].name;" in patched
    assert "c_email.textContent = users[i].email;" in patched
    assert "c_name.innerHTML = users[i].name;" not in patched
    assert "c_email.innerHTML = users[i].email;" not in patched
    assert patched.count("c_id.innerHTML = users[i].id;") == 1


def test_loopback_relay_allows_read_only_versioned_assets_but_no_mutation_routes():
    assert is_allowed_relay_request("GET", "/assets/fa/fonts/fontawesome-webfont.woff2", "v=4.7.0")
    assert not is_allowed_relay_request("POST", "/assets/fa/fonts/fontawesome-webfont.woff2", "v=4.7.0")
    assert not is_allowed_relay_request("GET", "/app/admin/usersapi", "unexpected=1")
    assert not is_allowed_relay_request("POST", "/app/useredit", "unexpected=1")


def test_dvna_dom_xss_contrast_audit_accepts_fresh_browser_positive_and_repair(tmp_path):
    result = audit_contrast(_write_reports(tmp_path, _valid_reports()))

    assert result["status"] == "passed_candidate_reference_hard_negative_contrast_only"
    assert result["candidate_typed_dom_execution"] is True
    assert result["reference_clean"] is True
    assert result["same_input_repaired_negative_text_only"] is True
    assert result["fresh_container_count"] == 3
    assert result["accuracy_evaluated"] is False
    assert result["vulnerability_claim_allowed"] is False


@pytest.mark.parametrize("defect", ["different_repair_input", "reused_container", "unsafe_network", "negative_execution", "missing_flow_receipt", "missing_relay_receipt"])
def test_dvna_dom_xss_audit_rejects_invalid_evidence(tmp_path, defect):
    rows = _valid_reports()
    if defect == "different_repair_input":
        rows["hard_negative"]["probe"]["sha256"] = "c" * 64
    elif defect == "reused_container":
        rows["reference"]["container"]["id"] = rows["candidate"]["container"]["id"]
    elif defect == "unsafe_network":
        rows["candidate"]["container"]["network_mode"] = "bridge"
    elif defect == "negative_execution":
        rows["hard_negative"]["browser"]["typed_dom_execution_observed"] = True
    elif defect == "missing_relay_receipt":
        rows["candidate"]["browser"]["relay_receipts"] = []
    else:
        rows["reference"]["browser"]["request_receipts"] = []

    result = audit_contrast(_write_reports(tmp_path, rows))

    assert result["status"] == "blocked_contrast_contract"
