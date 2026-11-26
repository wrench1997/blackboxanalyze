from __future__ import annotations

import json

import pytest

from scripts import preflight_desktop_dvna_browser_source as preflight
from scripts import preflight_desktop_xssmaze_browser_source as browser_source


def test_dvna_preflight_requires_explicit_opt_in_before_docker(monkeypatch):
    monkeypatch.delenv(preflight.RUN_ENV, raising=False)

    def forbidden_docker(*_args, **_kwargs):
        raise AssertionError("Docker must not be touched without explicit opt-in")

    monkeypatch.setattr(preflight.docker_support, "_docker", forbidden_docker)
    report = preflight.run_preflight()

    assert report["status"] == "blocked_explicit_opt_in_required"
    assert report["target_contacted"] is False
    assert report["login_document_captured"] is False
    assert report["model_forwards"] == 0
    assert report["training_eligible"] is False


def test_dvna_target_isolation_rejects_network_ports_binds_and_non_tmpfs_mounts():
    base = {
        "Image": preflight.TARGET_IMAGE_ID,
        "Config": {"Labels": {"bba.research-run": "run-1"}},
        "HostConfig": {
            "NetworkMode": "none", "ReadonlyRootfs": True, "Binds": [],
            "PortBindings": {}, "CapDrop": ["ALL"],
            "SecurityOpt": ["no-new-privileges"], "Privileged": False,
        },
        "Mounts": [{"Type": "tmpfs"}],
    }
    assert preflight._target_failures(base, expected_run_id="run-1") == []

    for host_update, mounts, expected in (
        ({"NetworkMode": "bridge"}, base["Mounts"], "target_network_mode"),
        ({"PortBindings": {"9090/tcp": [{"HostPort": "9090"}]}}, base["Mounts"], "target_bind_or_port"),
        ({"Binds": ["C:/Users:/host"]}, base["Mounts"], "target_bind_or_port"),
        ({}, [{"Type": "bind", "Destination": "/app"}], "target_non_tmpfs_mount"),
    ):
        candidate = json.loads(json.dumps(base))
        candidate["HostConfig"].update(host_update)
        candidate["Mounts"] = mounts
        assert expected in preflight._target_failures(candidate, expected_run_id="run-1")


def test_dvna_capture_allows_only_exact_login_document_and_same_origin_js():
    origin = preflight.ORIGIN
    paths = (preflight.LOGIN_PATH,)
    assert browser_source._request_policy(
        "GET", origin + "/login", "Document", expected_origin=origin, document_paths=paths,
    ) == "allowed_document_get"
    assert browser_source._request_policy(
        "GET", origin + "/assets/login.js", "Script", expected_origin=origin, document_paths=paths,
    ) == "allowed_script_get"
    assert browser_source._request_policy(
        "GET", origin + "/learn", "Document", expected_origin=origin, document_paths=paths,
    ) == "blocked_document_route"
    assert browser_source._request_policy(
        "GET", origin + "/login?next=/", "Document", expected_origin=origin, document_paths=paths,
    ) == "blocked_document_route"
    assert browser_source._request_policy(
        "POST", origin + "/login", "Document", expected_origin=origin, document_paths=paths,
    ) == "blocked_method"
    assert browser_source._request_policy(
        "GET", "https://example.invalid/login.js", "Script", expected_origin=origin, document_paths=paths,
    ) == "blocked_external_origin"


def test_capture_summary_keeps_only_redacted_source_and_route_projection():
    summary = preflight._capture_summary({
        "schema": "bba-browser-source-analysis-v1",
        "classification": "static_surfaces_not_vulnerability_evidence",
        "coverage": "parsed_main_frame_scripts",
        "input_sha256": "a" * 64,
        "origin": preflight.ORIGIN,
        "page_path": "/login/private-user-specific",
        "backend_source": "not_provided",
        "dom": {"element_count": 22, "form_count": 1, "control_count": 2,
                "link_count": 1, "script_element_count": 1, "inline_event_handler_count": 0},
        "document_structure": {"doctype": "html", "html_lang": "present", "title_shape": "alpha",
            "head_count": 1, "meta_count": 2, "section_count": 0},
        "omitted_script_count": 0,
        "scripts": [{
            "path": "/assets/private-login.js",
            "source": "secret javascript content",
            "source_sha256": "b" * 64,
            "byte_length": 21,
            "parse_status": "parsed",
            "ast_node_count": 8,
            "surfaces": [{"category": "dom_text_write", "line": 2, "column": 3}],
            "cpg": {"status": "projected", "model_binding": "not_registered"},
        }],
    }, {
        "document_response": {"status": 200, "mime_class": "html", "encoded_bytes": 512},
        "chrome_exit_code": 0,
        "chrome_exit_observed": True,
        "chrome_shutdown_forced": False,
    })
    rendered = json.dumps(summary)

    assert "secret javascript content" not in rendered
    assert "/login/private-user-specific" not in rendered
    assert "/assets/private-login.js" not in rendered
    assert summary["main_document"]["route_class"] == "login_page"
    assert summary["main_document"]["status"] == 200
    assert summary["browser_capture"]["chrome_exit_observed"] is True
    assert summary["candidate_assessment"]["training_eligible"] is False
    assert summary["candidate_assessment"]["interactive_input_surface_observed"] is True


def test_login_readiness_probe_is_one_fixed_get_and_does_not_read_response_body():
    assert "path:'/login'" in preflight._LOGIN_GET_JS
    assert "res.resume()" in preflight._LOGIN_GET_JS
    assert "res.on('data'" not in preflight._LOGIN_GET_JS
    assert ".submit(" not in preflight._LOGIN_GET_JS
    assert "POST" not in preflight._LOGIN_GET_JS


def test_reused_browser_capture_is_still_loopback_scoped(monkeypatch: pytest.MonkeyPatch):
    seen = {}

    def capture(browser_name, *, origin, page_path, allowed_document_paths):
        seen.update({
            "browser_name": browser_name,
            "origin": origin,
            "page_path": page_path,
            "allowed_document_paths": allowed_document_paths,
        })
        return {"capture": {}, "telemetry": {}}

    monkeypatch.setattr(preflight.browser_source, "capture_page", capture)
    result = preflight._capture_login_page("isolated-browser")

    assert result["capture"] == {}
    assert seen == {
        "browser_name": "isolated-browser",
        "origin": "http://127.0.0.1:9090",
        "page_path": "/login",
        "allowed_document_paths": ["/login"],
    }
