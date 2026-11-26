from __future__ import annotations

import subprocess

from scripts import preflight_desktop_dvwa_browser_source as runner


def test_pinned_dvwa_target_is_distinct_from_frozen_v35_inventory():
    assert runner.APP_IMAGE.startswith("ghcr.io/digininja/dvwa@sha256:")
    assert runner.APP_IMAGE.removesuffix(runner.APP_IMAGE_ID) == "ghcr.io/digininja/dvwa@"
    assert runner.DB_IMAGE == runner.DB_REPO_DIGEST
    assert runner.RUN_ENV == "BBA_DESKTOP_DVWA_BROWSER_SOURCE_PREFLIGHT"
    assert runner.ORIGIN == "http://127.0.0.1"
    assert runner.LOGIN_PATH == "/login.php"


def test_opt_in_gate_is_required_and_stays_diagnostic_only(monkeypatch):
    monkeypatch.delenv(runner.RUN_ENV, raising=False)
    report = runner.run_preflight()
    assert report["status"] == "blocked_explicit_opt_in_required"
    assert report["target_contacted"] is False
    assert report["training_eligible"] is False
    assert report["model_forwards"] == 0
    assert report["eval_accessed"] is False
    assert report["v35_accessed"] is False


def test_target_isolation_contract_accepts_only_fresh_internal_tmpfs_container():
    value = {
        "Image": runner.APP_IMAGE_ID,
        "HostConfig": {
            "NetworkMode": "bba-dvwa-source-test-net",
            "ReadonlyRootfs": True,
            "PortBindings": {},
            "Binds": [],
            "CapDrop": ["ALL"],
            "SecurityOpt": ["no-new-privileges:true"],
            "Privileged": False,
        },
        "Mounts": [{"Type": "tmpfs", "Destination": "/tmp"}],
        "Config": {"Labels": {"bba.research-run": "test-run"}},
    }
    assert runner._target_failures(value, runner.APP_IMAGE_ID, "test-run", "bba-dvwa-source-test-net") == []

    value["HostConfig"]["PortBindings"] = {"80/tcp": [{"HostPort": "4280"}]}
    assert "target_published_port_or_bind" in runner._target_failures(
        value, runner.APP_IMAGE_ID, "test-run", "bba-dvwa-source-test-net",
    )


def test_app_creation_passes_env_values_out_of_process_args_and_uses_safe_security_level(monkeypatch):
    app_env = runner._application_environment("fresh-db", "secret-for-test")
    captured = {}

    def fake_docker_with_env(values, *args, **kwargs):
        captured["values"] = dict(values)
        captured["args"] = list(args)
        return "container-id"

    monkeypatch.setattr(runner, "_docker_with_env", fake_docker_with_env)
    assert runner._create_app_container("fresh-app", ["--network", "fresh-net"], app_env) == "container-id"

    assert captured["values"] == app_env
    assert app_env["DEFAULT_SECURITY_LEVEL"] == "impossible"
    assert "secret-for-test" not in " ".join(captured["args"])
    assert "-e" in captured["args"]
    for key in app_env:
        assert key in captured["args"]
    assert "low" not in app_env.values()


def test_created_but_not_started_app_container_is_removed_by_its_run(monkeypatch):
    exists = True
    removed = []

    monkeypatch.setattr(runner, "_container_exists", lambda name: exists)
    monkeypatch.setattr(runner.docker_support, "_inspect", lambda name: {
        "Image": runner.APP_IMAGE_ID,
        "Config": {"Labels": {"bba.research-run": "run-1"}},
        "State": {"Running": False},
    })

    def fake_docker(*args, **kwargs):
        nonlocal exists
        removed.append(args)
        if args[0] == "rm":
            exists = False
        return ""

    monkeypatch.setattr(runner.docker_support, "_docker", fake_docker)
    assert runner._cleanup_container(
        "fresh-app", created_by_run=True, remove_on_stop=False,
        expected_image_id=runner.APP_IMAGE_ID, run_id="run-1",
    ) is True
    assert removed == [("rm", "fresh-app")]


def test_mariadb_readiness_retries_transient_initialization_failure(monkeypatch):
    replies = iter([subprocess.CalledProcessError(1, ["docker", "exec"]), "mysqld is alive\n"])

    def fake_ping(*args, **kwargs):
        result = next(replies)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(runner, "_docker_with_env", fake_ping)
    monkeypatch.setattr(runner.docker_support, "_inspect", lambda name: {"State": {"Running": True}})
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)

    result = runner._wait_for_mariadb("fresh-db", "not-in-args", timeout_seconds=5)
    assert result == {"attempts": 2, "transient_nonzero_pings": 1, "transient_ping_timeouts": 0}


def test_report_contract_never_claims_training_from_a_login_page_preflight():
    report = runner._empty_report("run", "diagnostic_only_passed")
    assert report["scope"] == "authorized_local_dvwa_login_source_only_browser_preflight"
    assert report["training_eligible"] is False
    assert report["raw_html_javascript_or_response_persisted"] is False
    assert report["credentials_in_research_artifacts"] is False
    assert report["credentials_retained_after_cleanup"] is None
    assert report["form_submissions"] == 0
    assert report["non_get_requests_allowed"] == 0
    assert report["accuracy_evaluated"] is False
