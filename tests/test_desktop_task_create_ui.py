"""Rendered task creation path using an isolated HTTP target and SQLite store."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI
from sqlalchemy import create_engine

from app.audit_task_store import AuditTaskStore, metadata
from app.audit_tasks_api import get_audit_store, router
from tests.desktop_e2e_support import resolve_packaged_executable


def test_task_creation_button_persists_and_opens_loopback_target(tmp_path: Path):
    if os.environ.get("BBA_DESKTOP_E2E") != "1":
        pytest.skip("set BBA_DESKTOP_E2E=1 for the isolated Electron task-creation flow")
    if not shutil.which("node"):
        pytest.skip("Node runtime unavailable")

    repo = Path(__file__).resolve().parents[1]
    desktop = repo / "desktop"
    electron_cli = desktop / "node_modules" / "electron" / "cli.js"
    packaged = resolve_packaged_executable(repo, desktop)
    if packaged is None and not electron_cli.is_file():
        pytest.skip("desktop Electron dependencies are not installed")

    class FixtureHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler interface
            self.server.request_paths.append(self.path)
            if self.path != "/":
                self.send_error(404)
                return
            body = (
                "<!doctype html><html><head><meta charset='utf-8'>"
                "<title>Disposable task fixture</title></head>"
                "<body><h1>BBA_TASK_CREATE_UI_FIXTURE</h1>"
                "<p>Passive page-load evidence only.</p></body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    target_server = None
    # Keep the user's known 19791 browser fixture out of the fallback list.
    for allowed_port in (19793, 18761, 18762):
        try:
            target_server = ThreadingHTTPServer(("127.0.0.1", allowed_port), FixtureHandler)
            break
        except OSError:
            continue
    if target_server is None:
        pytest.skip("no free app-allowlisted loopback fixture port")
    target_server.request_paths = []
    target_origin = f"http://127.0.0.1:{target_server.server_port}"
    target_thread = threading.Thread(target=target_server.serve_forever, daemon=True)
    target_thread.start()

    engine = create_engine("sqlite:///" + str(tmp_path / "task-create-ui.sqlite"))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store

    api_socket = socket.socket()
    api_socket.bind(("127.0.0.1", 0))
    api_port = api_socket.getsockname()[1]
    api_socket.listen(128)
    api_app_server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
    api_thread = threading.Thread(
        target=api_app_server.run, kwargs={"sockets": [api_socket]}, daemon=True
    )
    api_thread.start()

    persistent_evidence = os.environ.get("BBA_TASK_CREATE_UI_EVIDENCE_DIR")
    evidence = Path(persistent_evidence).resolve() if persistent_evidence else tmp_path / "electron-evidence"
    if persistent_evidence:
        evidence.mkdir(parents=True, exist_ok=False)
    else:
        evidence.mkdir()
    user_data = tmp_path / "electron-user-data"
    live_agent = os.environ.get("BBA_SMOKE_TASK_CREATE_LIVE_AGENT") == "1"
    live_agent_action = os.environ.get("BBA_SMOKE_TASK_CREATE_AGENT_ACTION", "answer")
    assert live_agent_action in {"answer", "http_history"}
    env = dict(
        os.environ,
        BBA_DESKTOP_E2E="1",
        BBA_TASK_API_ORIGIN=f"http://127.0.0.1:{api_port}",
        BBA_SMOKE_OFFLINE_BACKEND="0",
        BBA_SMOKE_NO_SCREENSHOTS="1",
        BBA_SMOKE_FOREGROUND_CAPTURE="0",
        BBA_SMOKE_TASK_CREATE_LIVE_AGENT="1" if live_agent else "0",
        BBA_SMOKE_TASK_CREATE_AGENT_ACTION=live_agent_action,
        BBA_SMOKE_TASK_CREATE_TARGET_URL=target_origin + "/",
        BBA_DESKTOP_TEST_USER_DATA_DIR=str(user_data),
        BBA_SMOKE_EVIDENCE_DIR=str(evidence),
    )

    try:
        for _ in range(150):
            if api_app_server.started:
                break
            if not api_thread.is_alive():
                raise AssertionError("isolated task API server exited before startup")
            time.sleep(0.02)
        assert api_app_server.started, "isolated task API server did not start"

        try:
            command = (
                [str(packaged), "--smoke", "--smoke-task-create-ui"]
                if packaged
                else ["node", "node_modules/electron/cli.js", ".", "--smoke", "--smoke-task-create-ui"]
            )
            result = subprocess.run(
                command,
                cwd=desktop,
                env=env,
                capture_output=True,
                text=True,
                timeout=240 if live_agent else 90,
            )
        except subprocess.TimeoutExpired as error:
            progress_path = evidence / "task-create-ui-progress.json"
            progress = progress_path.read_text(encoding="utf-8") if progress_path.is_file() else "missing"
            raise AssertionError(f"Electron task-create UI timed out; progress={progress}") from error
        report_path = evidence / "task-create-ui.json"
        assert report_path.is_file(), result.stdout + "\n" + result.stderr
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert result.returncode == 0, result.stdout + "\n" + result.stderr + "\n" + json.dumps(report)
        assert report["status"] == "passed", report
        assert report["task_api_status"] == "ready"
        assert report["screenshots_disabled"] is True
        assert report["screenshot_capture_requested"] is False
        assert report["screenshot_capture_api_calls"] == 0
        assert report["png_artifacts"] == 0
        assert report["window_captured"] is False
        assert report["window_visible"] is False
        assert not list(evidence.glob("*.png"))
        assert report["preexisting_task_count"] == 0
        assert report["task_status"] == "created"
        assert report["task_origin"] == target_origin
        assert report["task_list_contains_task"] is True
        assert report["task_row_visible_in_ui"] is True
        assert report["task_row_visible_in_panel"] is True
        assert report["active_task_bound"] is True
        assert report["browser_page_loaded"] is True
        assert report["browser_observation_event_count"] > 0
        assert report["http_observation_count"] > 0
        assert report["browser_action_count"] == 0
        assert report["verdict"] == "not_evaluated"
        if live_agent:
            agent = report["deepseek_live_agent"]
            assert agent["passed"] is True, agent
            assert agent["task_bound"] is True
            assert agent["provider"] == "loopback_8861"
            assert agent["model"] == "DeepSeek-V4-Flash-0731"
            assert agent["plan_receipt_count"] >= 1
            assert len(agent["receipt_projection"]["plans"]) == agent["plan_receipt_count"]
            for receipt in agent["receipt_projection"]["plans"]:
                assert receipt["task_id"] == report["task_id"]
                assert receipt["provider"] == "loopback_8861"
                assert receipt["model"] == "DeepSeek-V4-Flash-0731"
                assert receipt["execution_authority"] is receipt["finding_authority"] is False
                assert all(len(receipt[field]) == 64 for field in (
                    "request_sha256", "task_context_sha256", "plan_sha256", "model_output_sha256"))
            assert len(agent["receipt_projection"]["tools"]) == agent["tool_receipt_count"]
            assert all(value in {"answer", "ask", "call_tool"} for value in agent["plan_decisions"])
            assert set(agent["tool_names"]).issubset({"analyze_current_page", "inspect_http_history"})
            assert agent["action"] == live_agent_action
            assert agent["expected_tool_satisfied"] is True
            assert agent["active_probe_count"] == agent["browser_action_count"] == 0
            assert agent["verdict"] == "not_evaluated"
            assert report["provider_calls"] >= 1
            assert report["probe_actions"] == 0
            if live_agent_action == "http_history":
                assert "call_tool" in agent["plan_decisions"]
                assert agent["plan_decisions"][-1] in {"answer", "ask"}
                assert "inspect_http_history" in agent["tool_names"]
                assert report["provider_calls"] >= 2
                history = next(row for row in agent["receipt_projection"]["tools"]
                               if row["tool_name"] == "inspect_http_history")
                assert history["task_id"] == report["task_id"]
                assert len(history["history_projection_sha256"]) == 64
                assert history["observation_count"] > 0
        else:
            assert report["model_forwards"] == report["provider_calls"] == report["probe_actions"] == 0
        persisted = AuditTaskStore(engine)
        task = persisted.get(report["task_id"])
        assert task["status"] == "created" and task["target_origin"] == target_origin
        assert persisted.action_list(task["id"]) == []
        saved_report = persisted.report(task["id"])
        assert saved_report["verdict"]["status"] == "not_evaluated"
        assert saved_report["analysis_evidence"]["http"]["observation_count"] > 0
        if live_agent:
            plans = saved_report["deepseek_agent_plan_receipts"]
            assert plans and all(row["task_id"] == task["id"] for row in plans)
            assert all(row["provider"] == "loopback_8861" for row in plans)
            assert not saved_report["deepseek_agent_plan_failures"]
            assert not saved_report["deepseek_agent_tool_failures"]
        assert "/" in target_server.request_paths
    finally:
        api_app_server.should_exit = True
        api_thread.join(timeout=5)
        api_socket.close()
        target_server.shutdown()
        target_server.server_close()
        target_thread.join(timeout=5)
        engine.dispose()
