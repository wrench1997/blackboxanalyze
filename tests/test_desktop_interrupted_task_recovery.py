"""Packaged Electron recovery of an expired task worker on temporary local services."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

from fastapi import FastAPI
import pytest
from sqlalchemy import create_engine, update
import uvicorn

from tests.desktop_e2e_support import resolve_packaged_executable
from app.audit_task_store import AuditTaskStore, metadata, tasks, actions
from app.audit_tasks_api import get_audit_store, router
from app.audit_runtime_contract import issue_preflight, _signature
from app.audit_local_fixture import LocalFixture
from app.audit_local_adapter import LocalBrowserAdapter


def _run_packaged_restore(repo, desktop, store, task_id, user_data, evidence,
                          *, run_id: str, expect_expired_action: bool = False):
    api_sock = socket.socket()
    api_sock.bind(("127.0.0.1", 0))
    api_port = api_sock.getsockname()[1]
    api = FastAPI()
    api.include_router(router)
    api.dependency_overrides[get_audit_store] = lambda: store
    api_server = uvicorn.Server(uvicorn.Config(api, log_level="error", lifespan="off"))
    api_thread = threading.Thread(target=api_server.run, kwargs={"sockets": [api_sock]}, daemon=True)

    env = dict(os.environ,
        BBA_DESKTOP_E2E="1",
        BBA_TASK_API_ORIGIN=f"http://127.0.0.1:{api_port}",
        BBA_DESKTOP_TEST_USER_DATA_DIR=str(user_data),
        BBA_SMOKE_EVIDENCE_DIR=str(evidence),
        BBA_RESTORE_EXPECT_INTERRUPTED_RECOVERY="1",
        BBA_RESTORE_EXPECT_EXPIRED_ACTION_RECOVERY="1" if expect_expired_action else "0",
        BBA_RESTORE_RUN_ID=run_id,
    )
    packaged = resolve_packaged_executable(repo, desktop)
    command = ([str(packaged), "--smoke-restore"] if packaged else
        ["node", "node_modules/electron/cli.js", ".", "--smoke-restore"])

    try:
        api_thread.start()
        for _ in range(150):
            if api_server.started:
                break
            time.sleep(0.02)
        assert api_server.started, "temporary SQLite task API did not start"
        run = subprocess.run(command, cwd=desktop, env=env,
            capture_output=True, text=True, timeout=90)
        assert run.returncode == 0, run.stdout + "\n" + run.stderr
        return json.loads((evidence / "restore-smoke.json").read_text(encoding="utf-8"))
    finally:
        api_server.should_exit = True
        if api_thread.ident is not None:
            api_thread.join(timeout=5)
        api_sock.close()
        assert api_thread.ident is None or not api_thread.is_alive()


def _assert_recovery_capture_contract(report, evidence: Path):
    if os.environ.get("BBA_SMOKE_NO_SCREENSHOTS") == "1":
        assert report["screenshots_disabled"] is True
        assert report["screenshot_capture_api_calls"] == 0
        assert report["workbench_captured"] is False
        assert report["desktop_window_captured"] is False
        assert list(evidence.glob("*.png")) == []
    else:
        assert (evidence / "restore-workbench.png").is_file()


def test_desktop_startup_reconciles_expired_preflight_without_redispatch(tmp_path: Path):
    if os.environ.get("BBA_DESKTOP_E2E") != "1":
        pytest.skip("set BBA_DESKTOP_E2E=1 for the loopback Electron recovery test")
    if not shutil.which("node"):
        pytest.skip("Node runtime unavailable")

    repo = Path(__file__).resolve().parents[1]
    desktop = repo / "desktop"
    electron_cli = desktop / "node_modules" / "electron" / "cli.js"
    if not electron_cli.is_file():
        pytest.skip("desktop Electron dependencies are not installed")

    # Use the same fixed loopback origin admitted by Electron's target policy.
    # Recovery sends no request to it; only the temporary task API is contacted.
    target_origin = "http://127.0.0.1:19793"

    user_data = tmp_path / "electron-user-data"
    user_data.mkdir(parents=True)
    configured_evidence = os.environ.get("BBA_SMOKE_EVIDENCE_DIR")
    evidence = Path(configured_evidence).resolve() if configured_evidence else tmp_path / "interrupted-recovery"
    if evidence.exists() and any(evidence.iterdir()):
        raise AssertionError("BBA_SMOKE_EVIDENCE_DIR must be empty for the isolated recovery run")
    evidence.mkdir(parents=True, exist_ok=True)

    engine = create_engine("sqlite:///" + str(tmp_path / "interrupted-task.sqlite"))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.control(store.create(target_origin)["id"], "start")
    (user_data / "last-audit-task.json").write_text(json.dumps({
        "schema": "bba-desktop-last-task-v1", "task_id": task["id"],
    }), encoding="utf-8")
    store.claim_preflight(task["id"])
    claimed = store.get(task["id"])
    config = dict(claimed["config"])
    config["preflight_worker"] = dict(config["preflight_worker"], expires_at=1)
    with engine.begin() as connection:
        connection.execute(update(tasks).where(tasks.c.id == task["id"]).values(config=config))

    try:
        report = _run_packaged_restore(repo, desktop, store, task["id"], user_data, evidence,
            run_id="interrupted-recovery-local-e2e")
        assert report["passed"] is True, report
        recovery = report["interrupted_recovery"]
        assert {key: recovery[key] for key in (
            "tested", "passed", "status_before", "status_after",
            "action_dispatch_events", "automatic_redispatch",
        )} == {
            "tested": True, "passed": True, "status_before": "preflight",
            "status_after": "failed", "action_dispatch_events": 0,
            "automatic_redispatch": False,
        }
        assert recovery["action_statuses"] == []
        assert isinstance(recovery["recovery_event_sequence"], int)
        assert report["recoverySummaryVisible"] is True
        assert "没有动作被派发" in report["recoverySummaryText"]
        assert "漏洞结论：未评估" in report["recoverySummaryText"]
        assert report["network_actions"] == 0
        recovered = store.get(task["id"])
        assert recovered["status"] == "failed"
        assert store.action_list(task["id"]) == []
        assert store.report(task["id"])["verdict"]["status"] == "not_evaluated"
        assert any(row["type"] == "preflight_worker_expired" for row in store.event_list(task["id"]))
        _assert_recovery_capture_contract(report, evidence)
    finally:
        engine.dispose()


def test_desktop_startup_reconciles_expired_action_as_unknown_without_redispatch(tmp_path: Path,
                                                                                    monkeypatch):
    if os.environ.get("BBA_DESKTOP_E2E") != "1":
        pytest.skip("set BBA_DESKTOP_E2E=1 for the loopback Electron recovery test")
    if not shutil.which("node"):
        pytest.skip("Node runtime unavailable")

    repo = Path(__file__).resolve().parents[1]
    desktop = repo / "desktop"
    electron_cli = desktop / "node_modules" / "electron" / "cli.js"
    if not electron_cli.is_file():
        pytest.skip("desktop Electron dependencies are not installed")

    target_origin = "http://127.0.0.1:19793"
    user_data = tmp_path / "electron-user-data"
    user_data.mkdir(parents=True)
    configured_evidence = os.environ.get("BBA_SMOKE_EVIDENCE_DIR")
    evidence = Path(configured_evidence).resolve() if configured_evidence else tmp_path / "expired-action-recovery"
    if evidence.exists() and any(evidence.iterdir()):
        raise AssertionError("BBA_SMOKE_EVIDENCE_DIR must be empty for the isolated recovery run")
    evidence.mkdir(parents=True, exist_ok=True)

    engine = create_engine("sqlite:///" + str(tmp_path / "interrupted-action.sqlite"))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.control(store.create(target_origin)["id"], "start")
    target = LocalFixture.__new__(LocalFixture)
    target.origin = target_origin
    target.session_id = "expired-action-session"
    target.script_sha256 = "a" * 64
    target.attestation = {
        "source_sha256": target.script_sha256, "network": "none",
        "readonly_root": True, "mounts": [], "container_id": "expired-action-fixture",
    }
    monkeypatch.setattr(target, "verify", lambda: True)
    monkeypatch.setattr("app.audit_local_fixture.session_live",
        lambda session_id, origin, source_hash:
            (session_id, origin, source_hash) ==
            (target.session_id, target.origin, target.script_sha256))
    model_receipts = []
    for slot in ("A", "B"):
        body = {"kind": "model_forward", "slot": slot, "forward_count": 1,
                "source_sha256": target.script_sha256}
        model_receipts.append({"body": body, "signature": _signature(body)})
    grant = issue_preflight(task, target, model_receipts)
    store.transition(task["id"], "discovering", preflight_receipt=grant)
    action = store.propose_action(task["id"], "expired-action-recovery",
        LocalBrowserAdapter(None).specification(target))
    store.dispatch_local(task["id"], action["id"], grant)
    with engine.begin() as connection:
        connection.execute(update(actions).where(actions.c.id == action["id"]).values(lease_until=1))
    (user_data / "last-audit-task.json").write_text(json.dumps({
        "schema": "bba-desktop-last-task-v1", "task_id": task["id"],
    }), encoding="utf-8")

    try:
        report = _run_packaged_restore(repo, desktop, store, task["id"], user_data, evidence,
            run_id="expired-action-recovery-local-e2e", expect_expired_action=True)
        assert report["passed"] is True, report
        recovery = report["interrupted_recovery"]
        assert recovery["tested"] is True and recovery["passed"] is True
        assert recovery["status_before"] == "discovering" and recovery["status_after"] == "partial"
        assert recovery["action_dispatch_events"] == 1
        assert recovery["action_statuses"] == ["unknown_outcome"]
        assert isinstance(recovery["recovery_event_sequence"], int) and recovery["recovery_event_sequence"] > 0
        assert recovery["automatic_redispatch"] is False
        assert report["recoverySummaryVisible"] is True
        assert "结果未知" in report["recoverySummaryText"]
        assert "未自动重发" in report["recoverySummaryText"]
        recovered = store.get(task["id"])
        assert recovered["status"] == "partial"
        actions_after = store.action_list(task["id"])
        assert len(actions_after) == 1 and actions_after[0]["status"] == "unknown_outcome"
        events = store.event_list(task["id"])
        dispatched = [row for row in events if row["type"] == "action_dispatched"]
        reconciliation = next(row for row in events
            if row["type"] == "task_reconciled_after_interruption")
        assert len(dispatched) == 1 and dispatched[0]["sequence"] < reconciliation["sequence"]
        assert reconciliation["payload"]["automatic_redispatch"] is False
        assert reconciliation["payload"]["actions"] == [{
            "action_id": action["id"], "status": "unknown_outcome", "automatic_redispatch": False,
        }]
        assert store.report(task["id"])["verdict"]["status"] == "not_evaluated"
        assert report["network_actions"] == 0
        _assert_recovery_capture_contract(report, evidence)
    finally:
        engine.dispose()
