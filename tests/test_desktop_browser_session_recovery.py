"""Opt-in Electron restart test for same-task Chromium session recovery.

The fixture and task API are bound only to loopback. No vulnerability probes,
DeepSeek calls, model forwards, or persistent project database are involved.
"""

from __future__ import annotations

import http.cookies
import json
import os
import shutil
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from fastapi import FastAPI
import pytest
from sqlalchemy import create_engine
import uvicorn

from tests.desktop_e2e_support import resolve_packaged_executable
from app.audit_task_store import AuditTaskStore, metadata
from app.audit_tasks_api import get_audit_store, router


def _assert_session_capture_contract(report, evidence: Path):
    if os.environ.get("BBA_SMOKE_NO_SCREENSHOTS") == "1":
        assert report["screenshots_disabled"] is True
        assert report["screenshot_capture_api_calls"] == 0
        assert report["workbench_captured"] is False
        assert report.get("desktop_window_captured", False) is False
        assert report.get("automation_display_captured", False) is False
        assert list(evidence.glob("*.png")) == []
    else:
        assert report["desktop_window_captured"] is True
        desktop_capture = evidence / "browser-session-desktop-window.png"
        assert desktop_capture.is_file() and desktop_capture.stat().st_size > 1024
        assert report["automation_display_captured"] is True
        automation_capture = evidence / "normal-chat-bottom-automation-window.png"
        assert automation_capture.is_file() and automation_capture.stat().st_size > 1024


class _SessionFixtureHandler(BaseHTTPRequestHandler):
    server_version = "BBA-Loopback-Session-Fixture/1"

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        request = urlsplit(self.path)
        if request.path == "/set":
            marker = parse_qs(request.query).get("marker", [""])[0]
            if not marker or not marker.isascii() or not marker.replace("-", "").isalnum():
                self.send_error(400)
                return
            body = "session cookie set"
            set_cookie = f"sid={marker}; Path=/; Max-Age=3600; HttpOnly; SameSite=Lax"
        elif request.path == "/read":
            cookie = http.cookies.SimpleCookie()
            cookie.load(self.headers.get("Cookie", ""))
            value = cookie.get("sid")
            body = f"sid={value.value}" if value else "no session cookie"
            set_cookie = None
        else:
            self.send_error(404)
            return

        encoded = f"<!doctype html><html><body><pre>{body}</pre></body></html>".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        if set_cookie:
            self.send_header("Set-Cookie", set_cookie)
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, _format, *_args):
        return


def test_task_chromium_session_restores_after_electron_restart_when_opted_in(
    tmp_path: Path,
):
    if os.environ.get("BBA_DESKTOP_E2E") != "1":
        pytest.skip("set BBA_DESKTOP_E2E=1 for the loopback Electron restart test")
    if not shutil.which("node"):
        pytest.skip("Node runtime unavailable")

    repo = Path(__file__).resolve().parents[1]
    desktop = repo / "desktop"
    electron_cli = desktop / "node_modules" / "electron" / "cli.js"
    if not electron_cli.is_file():
        pytest.skip("desktop Electron dependencies are not installed")

    target_origin = "http://127.0.0.1:19793"
    try:
        target_server = ThreadingHTTPServer(("127.0.0.1", 19793), _SessionFixtureHandler)
    except OSError:
        pytest.skip("authorized loopback fixture port 19793 is already occupied; leaving it untouched")
    target_thread = threading.Thread(target=target_server.serve_forever, daemon=True)
    target_thread.start()

    engine = create_engine("sqlite:///" + str(tmp_path / "session-recovery.sqlite"))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create(target_origin)
    marker = "resume-" + os.urandom(8).hex()

    api_sock = socket.socket()
    api_sock.bind(("127.0.0.1", 0))
    api_port = api_sock.getsockname()[1]
    api = FastAPI()
    api.include_router(router)
    api.dependency_overrides[get_audit_store] = lambda: store
    api_server = uvicorn.Server(uvicorn.Config(api, log_level="error", lifespan="off"))
    api_thread = threading.Thread(
        target=api_server.run, kwargs={"sockets": [api_sock]}, daemon=True
    )
    api_thread.start()

    user_data = tmp_path / "electron-user-data"
    configured_evidence = os.environ.get("BBA_SMOKE_EVIDENCE_DIR")
    evidence = Path(configured_evidence).resolve() if configured_evidence else tmp_path / "browser-session-recovery"
    if evidence.exists() and any(evidence.iterdir()):
        raise AssertionError("BBA_SMOKE_EVIDENCE_DIR must be an empty directory for this isolated run")
    evidence.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        BBA_DESKTOP_E2E="1",
        BBA_TASK_API_ORIGIN=f"http://127.0.0.1:{api_port}",
        BBA_DESKTOP_TEST_USER_DATA_DIR=str(user_data),
        BBA_SMOKE_EVIDENCE_DIR=str(evidence),
        BBA_SESSION_TASK_ID=task["id"],
        BBA_SESSION_COOKIE_MARKER=marker,
        BBA_SESSION_EXPECT_COOKIE_MARKER=marker,
        BBA_SESSION_FINAL_URL=f"{target_origin}/read",
        BBA_SESSION_EXPECT_URL=f"{target_origin}/read",
        BBA_SESSION_UI_DISPLAY_CHECK="1",
    )
    packaged = resolve_packaged_executable(repo, desktop)
    if packaged:
        setup_command = [str(packaged), "--smoke-session-setup"]
        restore_command = [str(packaged), "--smoke-session-restore"]
    else:
        setup_command = ["node", "node_modules/electron/cli.js", ".", "--smoke-session-setup"]
        restore_command = ["node", "node_modules/electron/cli.js", ".", "--smoke-session-restore"]

    try:
        for _ in range(150):
            if api_server.started:
                break
            time.sleep(0.02)
        assert api_server.started, "temporary SQLite task API did not start"

        setup = subprocess.run(
            setup_command, cwd=desktop, env=env, capture_output=True, text=True, timeout=90
        )
        assert setup.returncode == 0, setup.stdout + "\n" + setup.stderr
        setup_report = json.loads((evidence / "browser-session-setup.json").read_text())
        assert setup_report["status"] == "passed", setup_report
        assert setup_report["task_id"] == task["id"]
        assert setup_report["initial_cookie_empty"] is True
        assert setup_report["assigned_cookie_present"] is True
        assert setup_report["encrypted_page_location_saved"] is True
        assert setup_report["task_observations_persisted"] is True
        assert setup_report["probe_actions"] == 0
        assert setup_report["model_forwards"] == setup_report["deepseek_calls"] == 0

        persisted = (user_data / "browser-sessions" / f"{task['id']}.json").read_text()
        assert target_origin not in persisted and marker not in persisted

        restore = subprocess.run(
            restore_command, cwd=desktop, env=env, capture_output=True, text=True, timeout=90
        )
        assert restore.returncode == 0, restore.stdout + "\n" + restore.stderr
        restore_report = json.loads((evidence / "browser-session-restore.json").read_text())
        assert restore_report["status"] == "passed", restore_report
        assert restore_report["task_id"] == task["id"]
        assert restore_report["task_record_restored"] is True
        assert restore_report["browser_bound"] is True
        assert restore_report["encrypted_page_reopened"] is True
        assert restore_report["expected_task_cookie_present"] is True
        assert restore_report["probe_actions"] == 0
        assert restore_report["model_forwards"] == restore_report["deepseek_calls"] == 0
        assert restore_report["unexpected_action_replay"] is False
        assert restore_report["session_recovery_notice_visible"] is True
        assert restore_report["automation_display_fixture"] == {
            "chatToolCards": 0,
            "chatUserMessages": 1,
            "chatAssistantMessages": 1,
            "bottomToolCards": 1,
            "activeTab": "automation",
        }
        _assert_session_capture_contract(restore_report, evidence)
        assert store.action_list(task["id"]) == []
    finally:
        api_server.should_exit = True
        api_thread.join(timeout=5)
        api_sock.close()
        target_server.shutdown()
        target_server.server_close()
        target_thread.join(timeout=5)
        engine.dispose()
        assert not api_thread.is_alive()
        assert not target_thread.is_alive()
