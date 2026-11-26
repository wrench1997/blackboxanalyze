import subprocess

import pytest

from scripts import run_desktop_packaged_postgres_restart_e2e as runner
from scripts import desktop_main_task_api_recovery_inside as recovery
from scripts.desktop_agent_receipt_contract import valid_safe_navigation_receipt_chain


def test_screenshot_free_contract_rejects_capture_or_image(tmp_path):
    safe = {"screenshots_disabled": True, "screenshot_capture_requested": False,
            "screenshot_capture_api_calls": 0}
    runner._require_screenshot_free(safe, tmp_path)
    with pytest.raises(runner.E2EError, match="screenshot_free_contract_failed"):
        runner._require_screenshot_free({**safe, "screenshot_capture_api_calls": 1}, tmp_path)
    (tmp_path / "unexpected.png").write_bytes(b"not an actual screenshot")
    with pytest.raises(runner.E2EError, match="screenshot_free_contract_failed"):
        runner._require_screenshot_free(safe, tmp_path)


def test_packaged_postgres_runner_requires_explicit_opt_in(monkeypatch, tmp_path):
    monkeypatch.delenv("BBA_DESKTOP_POSTGRES_PACKAGE_E2E", raising=False)
    monkeypatch.setattr(runner, "OUTPUT_BASE", tmp_path / "no-run")
    monkeypatch.setattr(runner, "_provider_health", lambda: pytest.fail("health check must not run"))
    with pytest.raises(runner.E2EError, match="explicit_BBA_DESKTOP_POSTGRES_PACKAGE_E2E_1_required"):
        runner.run()
    assert not (tmp_path / "no-run").exists()


def test_recovery_script_requires_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("BBA_DESKTOP_POSTGRES_PACKAGE_E2E", raising=False)
    with pytest.raises(recovery.RecoveryError, match="explicit_BBA_DESKTOP_POSTGRES_PACKAGE_E2E_1_required"):
        recovery.run()


def test_recovered_report_keeps_absent_accuracy_fields_explicitly_not_evaluated():
    report = {"verdict": {"status": "not_evaluated"}, "model_authorized_probe": False}
    candidate_rows = [{"accuracy_evaluated": False, "promotion_allowed": False}]
    assert recovery.report_claims_no_model_accuracy(report, candidate_rows)
    assert not recovery.report_claims_no_model_accuracy(
        {**report, "accuracy_evaluated": True}, candidate_rows)
    assert not recovery.report_claims_no_model_accuracy(
        report, [{"accuracy_evaluated": False, "promotion_allowed": True}])
    assert not recovery.report_claims_no_model_accuracy(report, [])


def test_tcp_relay_command_can_only_reach_owned_container_loopback_postgres():
    assert runner.DockerExecTcpRelay._docker_command("0123456789abcdef") == [
        "docker", "exec", "-i", "0123456789abcdef", "nc", "127.0.0.1", "5432"
    ]
    with pytest.raises(ValueError, match="container_id_must_be_hex"):
        runner.DockerExecTcpRelay("blackbox-adversarial-db")
    with pytest.raises(ValueError, match="postgres_only_target_port_supported"):
        runner.DockerExecTcpRelay("0123456789abcdef", target_port=8000)


def test_tcp_relay_stores_bounded_error_categories_not_raw_stderr():
    assert runner.DockerExecTcpRelay._stderr_category(
        b"nc: connect failed: Connection refused"
    ) == "connection_refused"
    assert runner.DockerExecTcpRelay._stderr_category(b"") == "empty"
    assert runner.DockerExecTcpRelay._stderr_category(b"private-detail") == "other_stderr"


def test_packaged_agent_contract_accepts_one_bounded_read_only_history_followup():
    task_id = "owned-task"
    plan = lambda tool: {"task_id": task_id, "decision": "call_tool", "tool_name": tool,
                         "execution_authority": False, "finding_authority": False}
    receipt = lambda tool: {"task_id": task_id, "tool_name": tool,
                            "execution_authority": False, "finding_authority": False}
    answer = {"task_id": task_id, "decision": "answer", "tool_name": None,
              "execution_authority": False, "finding_authority": False}
    plans = [plan("navigate_safe_link"), plan("inspect_http_history"), answer]
    tools = [receipt("navigate_safe_link"), receipt("inspect_http_history")]
    assert valid_safe_navigation_receipt_chain(plans, tools, task_id)
    assert valid_safe_navigation_receipt_chain(
        [plan("navigate_safe_link"), answer], [receipt("navigate_safe_link")], task_id)
    assert not valid_safe_navigation_receipt_chain(
        [plan("inspect_http_history"), answer], [receipt("inspect_http_history")], task_id)
    assert not valid_safe_navigation_receipt_chain(
        [plan("navigate_safe_link"), plan("inspect_http_history"), plan("inspect_http_history"), answer],
        [receipt("navigate_safe_link"), receipt("inspect_http_history"), receipt("inspect_http_history")],
        task_id)
    assert not valid_safe_navigation_receipt_chain(
        [plan("navigate_safe_link"), answer], [receipt("navigate_safe_link")], "other-task")


def test_postgres_container_attestation_rejects_published_ports(monkeypatch):
    valid = subprocess.CompletedProcess([], 0,
        '{"/tmp":{},"/var/run/postgresql":{}}|[]|{}|true|owned-internal|'
        '[{"Type":"volume","Name":"test-volume","Destination":"/var/lib/postgresql/data","RW":true}]', '')
    monkeypatch.setattr(runner.pg_base, "_run", lambda *args, **kwargs: valid)
    contract = runner._verify_postgres_container("0123456789abcdef", "owned-internal", "test-volume")
    assert contract["published_ports"] == 0
    assert contract["network_internal"] is True
    port_mapping = subprocess.CompletedProcess([], 0,
        '{"/tmp":{},"/var/run/postgresql":{}}|[]|{"5432/tcp":[{"HostIp":"0.0.0.0","HostPort":"5432"}]}|'
        'true|owned-internal|[{"Type":"volume","Name":"test-volume","Destination":"/var/lib/postgresql/data","RW":true}]', '')
    monkeypatch.setattr(runner.pg_base, "_run", lambda *args, **kwargs: port_mapping)
    with pytest.raises(runner.E2EError, match="postgres_container_isolation_contract_failed"):
        runner._verify_postgres_container("0123456789abcdef", "owned-internal", "test-volume")


def test_postgres_readiness_requires_four_consecutive_successes(monkeypatch):
    calls = []
    monkeypatch.setattr(runner.pg_base, "_run", lambda *args, **kwargs: calls.append(args) or
                        subprocess.CompletedProcess([], 0, "accepting connections", ""))
    monkeypatch.setattr(runner.time, "sleep", lambda *_: None)
    runner._pg_ready("0123456789abcdef", timeout=5)
    assert len(calls) == 4


def test_runner_source_has_no_publish_or_image_pull_path():
    source = (runner.ROOT / "scripts" / "run_desktop_packaged_postgres_restart_e2e.py").read_text(encoding="utf-8")
    assert '"--internal"' in source
    assert '"--network", network_name' in source
    assert '"docker", "exec", "-i", container_id, "nc", "127.0.0.1", "5432"' in source
    assert '"docker", "pull"' not in source
    assert '"--publish"' not in source and '"-p"' not in source
