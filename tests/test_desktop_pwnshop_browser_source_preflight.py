from __future__ import annotations

import json

import pytest

from scripts import preflight_desktop_pwnshop_browser_source as preflight
from scripts import preflight_desktop_xssmaze_browser_source as browser_source


def test_pwnshop_preflight_requires_explicit_opt_in_before_docker(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(preflight.RUN_ENV, raising=False)

    def forbidden_docker(*_args, **_kwargs):
        raise AssertionError("Docker must remain untouched without explicit opt-in")

    monkeypatch.setattr(preflight.docker_support, "_docker", forbidden_docker)
    report = preflight.run_preflight()

    assert report["status"] == "blocked_explicit_opt_in_required"
    assert report["target_contacted"] is False
    assert report["login_document_captured"] is False
    assert report["training_eligible"] is False
    assert report["accuracy_evaluated"] is False


def test_pwnshop_container_gate_requires_readonly_internal_network_and_tmpfs_only():
    value = {
        "Image": preflight.APP_IMAGE_ID,
        "Config": {"Labels": {"bba.research-run": "run-1"}},
        "HostConfig": {
            "NetworkMode": "run-net", "ReadonlyRootfs": True, "Binds": [],
            "PortBindings": {}, "CapDrop": ["ALL"],
            "SecurityOpt": ["no-new-privileges:true"], "Privileged": False,
        },
        "Mounts": [{"Type": "tmpfs", "Destination": "/tmp"}],
    }
    assert preflight._target_failures(value, preflight.APP_IMAGE_ID, "run-1", "run-net") == []
    assert "target_network" in preflight._target_failures(value, preflight.APP_IMAGE_ID, "run-1", "other-net")

    changed = json.loads(json.dumps(value))
    changed["HostConfig"]["ReadonlyRootfs"] = False
    assert "target_readonly_rootfs" in preflight._target_failures(
        changed, preflight.APP_IMAGE_ID, "run-1", "run-net",
    )
    changed = json.loads(json.dumps(value))
    changed["Mounts"].append({"Type": "bind", "Destination": "/app"})
    assert "target_non_tmpfs_mount" in preflight._target_failures(
        changed, preflight.APP_IMAGE_ID, "run-1", "run-net",
    )


def test_pwnshop_network_gate_requires_internal_flag_and_run_label(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        preflight.docker_support,
        "_docker",
        lambda *_args: json.dumps([{"Internal": True, "Labels": {"bba.research-run": "run-1"}}]),
    )
    assert preflight._network_is_internal("run-net", "run-1") is True
    assert preflight._network_is_internal("run-net", "run-2") is False


def test_pwnshop_browser_capture_is_fixed_to_loopback_login_only(monkeypatch: pytest.MonkeyPatch):
    seen = {}

    def capture(browser_name, *, origin, page_path, allowed_document_paths):
        seen.update({"browser": browser_name, "origin": origin, "page_path": page_path,
                     "allowed_document_paths": allowed_document_paths})
        return {"capture": {}, "telemetry": {}}

    monkeypatch.setattr(preflight.browser_source, "capture_page", capture)
    result = preflight._capture_login_page("isolated-browser")

    assert result["capture"] == {}
    assert seen == {
        "browser": "isolated-browser",
        "origin": "http://127.0.0.1:3000",
        "page_path": "/login",
        "allowed_document_paths": ["/login"],
    }
    assert browser_source._request_policy(
        "POST", preflight.ORIGIN + "/login", "Document",
        expected_origin=preflight.ORIGIN, document_paths=(preflight.LOGIN_PATH,),
    ) == "blocked_method"


def test_pwnshop_report_projection_never_retains_page_source_or_path():
    summary = preflight._capture_summary({
        "schema": "bba-browser-source-analysis-v1",
        "classification": "static_surfaces_not_vulnerability_evidence",
        "coverage": "parsed_main_frame_scripts",
        "input_sha256": "a" * 64,
        "page_path": "/login/private",
        "dom": {"element_count": 20, "form_count": 1, "control_count": 3,
                "link_count": 2, "script_element_count": 2, "inline_event_handler_count": 0},
        "document_structure": {"doctype": "html", "html_lang": "present", "title_shape": "mixed",
            "head_count": 1, "meta_count": 1, "section_count": 0},
        "omitted_script_count": 0,
        "scripts": [{
            "path": "/js/private.js", "source": "sensitive JavaScript source",
            "source_sha256": "b" * 64, "byte_length": 27, "parse_status": "parsed",
            "ast_node_count": 9, "surfaces": [],
            "cpg": {"status": "projected", "model_binding": "not_registered"},
        }],
    }, {"document_response": {"status": 200, "mime_class": "html", "encoded_bytes": 900}})
    encoded = json.dumps(summary)

    assert "sensitive JavaScript source" not in encoded
    assert "/login/private" not in encoded
    assert "/js/private.js" not in encoded
    assert summary["candidate_assessment"]["training_eligible"] is False
    assert summary["candidate_assessment"]["interactive_input_surface_observed"] is True


def test_pwnshop_readiness_probe_is_get_login_only_and_discards_body():
    assert "path:'/login'" in preflight._LOGIN_GET_JS
    assert "res.resume()" in preflight._LOGIN_GET_JS
    assert "res.on('data'" not in preflight._LOGIN_GET_JS
    assert "POST" not in preflight._LOGIN_GET_JS
    assert ".submit(" not in preflight._LOGIN_GET_JS


def test_cleanup_waits_for_auto_removed_containers_instead_of_racing_docker_rm(monkeypatch: pytest.MonkeyPatch):
    present = iter((True, True, False))
    commands = []
    monkeypatch.setattr(preflight, "_container_exists", lambda _name: next(present))
    monkeypatch.setattr(preflight.docker_support, "_inspect", lambda _name: {
        "Image": preflight.BROWSER_IMAGE_ID,
        "Config": {"Labels": {"bba.research-run": "run-1"}},
        "State": {"Running": True},
    })
    monkeypatch.setattr(preflight.docker_support, "_docker", lambda *args: commands.append(args) or "")
    monkeypatch.setattr(preflight.time, "sleep", lambda _seconds: None)

    assert preflight._cleanup_container(
        "browser", started=True, remove_on_stop=True,
        expected_image_id=preflight.BROWSER_IMAGE_ID, run_id="run-1",
    ) is True
    assert commands == [("stop", "--time", "2", "browser")]


def test_cleanup_removes_only_a_stopped_owned_container_without_auto_remove(monkeypatch: pytest.MonkeyPatch):
    present = iter((True, True, False))
    commands = []
    monkeypatch.setattr(preflight, "_container_exists", lambda _name: next(present))
    monkeypatch.setattr(preflight.docker_support, "_inspect", lambda _name: {
        "Image": preflight.APP_IMAGE_ID,
        "Config": {"Labels": {"bba.research-run": "run-1"}},
        "State": {"Running": False},
    })
    monkeypatch.setattr(preflight.docker_support, "_docker", lambda *args: commands.append(args) or "")
    monkeypatch.setattr(preflight.time, "sleep", lambda _seconds: None)

    assert preflight._cleanup_container(
        "app", started=True, remove_on_stop=False,
        expected_image_id=preflight.APP_IMAGE_ID, run_id="run-1",
    ) is True
    assert commands == [("rm", "app")]


def test_cleanup_waits_for_auto_removed_containers_instead_of_racing_docker_rm(monkeypatch: pytest.MonkeyPatch):
    present = iter((True, True, False))
    commands = []
    monkeypatch.setattr(preflight, "_container_exists", lambda _name: next(present))
    monkeypatch.setattr(preflight.docker_support, "_inspect", lambda _name: {
        "Image": preflight.BROWSER_IMAGE_ID,
        "Config": {"Labels": {"bba.research-run": "run-1"}},
        "State": {"Running": True},
    })
    monkeypatch.setattr(preflight.docker_support, "_docker", lambda *args: commands.append(args) or "")
    monkeypatch.setattr(preflight.time, "sleep", lambda _seconds: None)

    assert preflight._cleanup_container(
        "browser", started=True, remove_on_stop=True,
        expected_image_id=preflight.BROWSER_IMAGE_ID, run_id="run-1",
    ) is True
    assert commands == [("stop", "--time", "2", "browser")]


def test_cleanup_removes_only_a_stopped_owned_container_without_auto_remove(monkeypatch: pytest.MonkeyPatch):
    present = iter((True, True, False))
    commands = []
    monkeypatch.setattr(preflight, "_container_exists", lambda _name: next(present))
    monkeypatch.setattr(preflight.docker_support, "_inspect", lambda _name: {
        "Image": preflight.APP_IMAGE_ID,
        "Config": {"Labels": {"bba.research-run": "run-1"}},
        "State": {"Running": False},
    })
    monkeypatch.setattr(preflight.docker_support, "_docker", lambda *args: commands.append(args) or "")
    monkeypatch.setattr(preflight.time, "sleep", lambda _seconds: None)

    assert preflight._cleanup_container(
        "app", started=True, remove_on_stop=False,
        expected_image_id=preflight.APP_IMAGE_ID, run_id="run-1",
    ) is True
    assert commands == [("rm", "app")]
