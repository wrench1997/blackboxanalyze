from __future__ import annotations

from scripts import run_desktop_xssmaze_browser_oracle_pilot as pilot


def _endpoints() -> list[dict]:
    return [
        {
            "name": "positive-get",
            "url": "/safe-looking/get/?query=old",
            "method": "GET",
            "params": ["query"],
            "vuln": {"class": "reflected-html", "reach": "server", "delivery": ["query"], "exploitable": True},
        },
        {
            "name": "positive-post",
            "url": "/safe-looking/post/",
            "method": "POST",
            "params": ["content"],
            "vuln": {"class": "reflected-html", "reach": "server", "delivery": ["body"], "exploitable": True},
        },
        {
            "name": "negative-get",
            "url": "/safe-looking/control/?query=old",
            "method": "GET",
            "params": ["query"],
            "vuln": {"class": "non-xss-control", "reach": "server", "delivery": ["query"], "exploitable": False},
        },
    ]


def test_lane_selection_requires_source_declared_server_case_and_expected_transport():
    endpoints = _endpoints()
    assert pilot.select_lane_case(endpoints, "candidate")["method"] == "GET"
    assert pilot.select_lane_case(endpoints, "reference")["method"] == "POST"
    assert pilot.select_lane_case(endpoints, "negative")["vuln"]["exploitable"] is False

    endpoints[0]["vuln"]["reach"] = "client"
    try:
        pilot.select_lane_case(endpoints[:1], "candidate")
    except pilot.PilotContractError as exc:
        assert str(exc) == "lane_case_unavailable:candidate"
    else:
        raise AssertionError("client-only case must not enter request-only lane")


def test_get_lane_injects_only_the_selected_parameter_and_returns_no_raw_receipt_fields():
    row = pilot.select_lane_case(_endpoints(), "candidate")
    config = pilot.build_lane_config(row, "candidate", "a" * 32)
    assert config["mode"] == "get"
    assert config["target_url"].startswith("http://127.0.0.1:3000/safe-looking/get/")
    assert "query=old" not in config["target_url"]
    assert "127.0.0.1%3A3001%2Foracle%2F" in config["target_url"]
    assert "name" not in config and "vulnerability_class" not in config


def test_post_lane_builds_a_form_without_crossing_the_loopback_scope():
    row = pilot.select_lane_case(_endpoints(), "reference")
    config = pilot.build_lane_config(row, "reference", "b" * 32)
    assert config["mode"] == "post"
    assert config["action"] == "http://127.0.0.1:3000/safe-looking/post/"
    assert config["fields"] == [{"name": "content", "value": config["fields"][0]["value"]}]
    assert "fetch('http://127.0.0.1:3001/oracle/" in config["fields"][0]["value"]
    assert "name" not in config and "url" not in config


def test_external_target_route_is_rejected():
    row = _endpoints()[0]
    row["url"] = "//example.invalid/submit"
    try:
        pilot.build_lane_config(row, "candidate", "c" * 32)
    except pilot.PilotContractError as exc:
        assert str(exc) == "external_route_rejected"
    else:
        raise AssertionError("external destination must fail closed")


def test_browser_helper_uses_the_pinned_headless_binary_and_loopback_only_oracle():
    script = pilot._browser_script()
    assert pilot.CHROME in script
    assert "u.pathname==='/oracle/'+token" in script
    assert "__CHROME__" not in script


def test_exec_capture_encodes_json_stdin_without_logging_it(monkeypatch):
    captured = {}

    class Result:
        stdout = b"{}"

    def fake_run(args, **kwargs):
        captured["args"] = args
        captured["input"] = kwargs["input"]
        captured["capture_output"] = kwargs["capture_output"]
        return Result()

    monkeypatch.setattr(pilot.subprocess, "run", fake_run)
    assert pilot._exec_capture("container", "script", input_text='{"marker":"kept in stdin"}') == b"{}"
    assert captured["input"] == b'{"marker":"kept in stdin"}'
    assert captured["capture_output"] is True
    assert "kept in stdin" not in " ".join(captured["args"])


def test_isolation_projection_records_target_and_browser_runtime_contracts():
    target_id = "a" * 64
    target = {
        "Id": target_id,
        "Image": pilot.pinned.TARGET_IMAGE_ID,
        "Config": {"User": "2:2"},
        "HostConfig": {
            "NetworkMode": "none", "PortBindings": None, "ReadonlyRootfs": True,
            "CapDrop": ["ALL"], "SecurityOpt": ["no-new-privileges"],
        },
        "Mounts": [{"Type": "tmpfs", "Destination": "/tmp"}],
    }
    browser = {
        "Image": pilot.BROWSER_IMAGE_ID,
        "Config": {"User": pilot.BROWSER_UID},
        "HostConfig": {
            "NetworkMode": f"container:{target_id}", "PortBindings": None, "ReadonlyRootfs": True,
            "CapDrop": ["ALL"], "SecurityOpt": ["no-new-privileges"],
        },
        "Mounts": [],
    }
    projection = pilot._isolation_projection(target, browser, "target")
    assert projection["verified"] is True
    assert projection["target"]["network_mode"] == "none"
    assert projection["target"]["non_tmpfs_mount_count"] == 0
    assert projection["browser"]["shares_target_network_namespace"] is True
    assert projection["browser"]["mount_count"] == 0

    browser["HostConfig"]["NetworkMode"] = "bridge"
    rejected = pilot._isolation_projection(target, browser, "target")
    assert rejected["verified"] is False
    assert "shared_target_network_namespace" in rejected["browser_failures"]


def test_opt_in_gate_runs_before_docker(monkeypatch):
    monkeypatch.delenv("BBA_DESKTOP_XSSMAZE_BROWSER_PILOT", raising=False)

    def forbidden_docker_call(*_args, **_kwargs):
        raise AssertionError("explicit opt-in gate must run before Docker access")

    monkeypatch.setattr(pilot, "_docker", forbidden_docker_call)
    report = pilot.run_pilot()
    assert report["status"] == "blocked_explicit_opt_in_required"
    assert report["model_forwards"] == 0
    assert report["training_allowed"] is False
