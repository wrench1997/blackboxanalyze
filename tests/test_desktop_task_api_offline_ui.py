"""Opt-in Electron smoke for the task-service offline message."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from tests.desktop_e2e_support import resolve_packaged_executable


def test_offline_task_api_shows_actionable_message_without_fallback(tmp_path: Path):
    if os.environ.get("BBA_DESKTOP_E2E") != "1":
        pytest.skip("set BBA_DESKTOP_E2E=1 for the isolated Electron UI smoke")
    if not shutil.which("node"):
        pytest.skip("Node runtime unavailable")

    repo = Path(__file__).resolve().parents[1]
    desktop = repo / "desktop"
    electron_cli = desktop / "node_modules" / "electron" / "cli.js"
    if not electron_cli.is_file():
        pytest.skip("desktop Electron dependencies are not installed")

    # Reserve an ephemeral loopback port, then close it: the app gets a known
    # refused local origin without touching the user's configured task service.
    port_socket = socket.socket()
    port_socket.bind(("127.0.0.1", 0))
    api_port = port_socket.getsockname()[1]
    port_socket.close()

    configured_evidence = os.environ.get("BBA_SMOKE_EVIDENCE_DIR")
    evidence = Path(configured_evidence) if configured_evidence else tmp_path / "task-api-offline-evidence"
    if evidence.exists() and any(evidence.iterdir()):
        raise AssertionError("BBA_SMOKE_EVIDENCE_DIR must be an empty directory for this isolated run")
    evidence.mkdir()
    user_data = tmp_path / "electron-user-data"
    env = dict(
        os.environ,
        BBA_DESKTOP_E2E="1",
        BBA_TASK_API_ORIGIN=f"http://127.0.0.1:{api_port}",
        BBA_SMOKE_OFFLINE_BACKEND="0",
        BBA_SMOKE_NO_SCREENSHOTS="1",
        BBA_DESKTOP_TEST_USER_DATA_DIR=str(user_data),
        BBA_SMOKE_EVIDENCE_DIR=str(evidence),
    )
    packaged = resolve_packaged_executable(repo, desktop)
    if packaged:
        command = [str(packaged), "--smoke", "--smoke-task-api-offline"]
    else:
        command = ["node", "node_modules/electron/cli.js", ".", "--smoke", "--smoke-task-api-offline"]

    result = subprocess.run(command, cwd=desktop, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    report = json.loads((evidence / "task-api-offline-ui.json").read_text(encoding="utf-8"))
    assert report["status"] == "passed", report
    assert report["task_api_origin"] == f"http://127.0.0.1:{api_port}"
    assert report["task_api_health"] == "offline"
    assert report["header_task_api_status"] == "offline"
    assert report["header_status_verified"] is True
    assert "任务 API 未连接" in report["header_status_text"]
    assert report["visible_error"].startswith(f"任务 API http://127.0.0.1:{api_port} 当前无法连接")
    assert report["user_guidance_visible"] is True
    assert report["raw_network_diagnostic_leaked"] is False
    assert report["probe_actions"] == report["model_forwards"] == report["deepseek_calls"] == 0
    assert report["screenshots_disabled"] is True
    assert report["screenshot_capture_api_calls"] == report["png_artifacts"] == 0
    assert report["window_captured"] is False
    assert list(evidence.rglob("*.png")) == []

    # Electron must not have silently started an API listener on the unavailable port.
    verify_socket = socket.socket()
    verify_socket.bind(("127.0.0.1", api_port))
    verify_socket.close()
