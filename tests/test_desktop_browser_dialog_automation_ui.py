"""Opt-in screenshot-free Electron smoke for task-bound browser dialog outcomes."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from tests.desktop_e2e_support import resolve_packaged_executable


def test_browser_dialog_resolution_is_visible_in_automation_panel_without_screenshots(tmp_path: Path):
    if os.environ.get("BBA_DESKTOP_E2E") != "1":
        pytest.skip("set BBA_DESKTOP_E2E=1 for the isolated screenshot-free Electron UI smoke")

    repo = Path(__file__).resolve().parents[1]
    desktop = repo / "desktop"
    packaged = resolve_packaged_executable(repo, desktop) if os.environ.get("BBA_DESKTOP_STAGED_PACKAGE") == "1" else None
    electron_cli = desktop / "node_modules" / "electron" / "cli.js"
    if packaged is None and not shutil.which("node"):
        pytest.skip("Node runtime unavailable")
    if packaged is None and not electron_cli.is_file():
        pytest.skip("desktop Electron dependencies are not installed")

    # Bind the smoke to a closed loopback port. It cannot inspect or mutate the
    # user's task API, database, browser profile, or target fixture.
    port_socket = socket.socket()
    port_socket.bind(("127.0.0.1", 0))
    api_port = port_socket.getsockname()[1]
    port_socket.close()

    configured_evidence = os.environ.get("BBA_SMOKE_EVIDENCE_DIR")
    evidence = Path(configured_evidence).resolve() if configured_evidence else tmp_path / "dialog-automation-evidence"
    if evidence.exists() and any(evidence.iterdir()):
        raise AssertionError("BBA_SMOKE_EVIDENCE_DIR must be empty for this isolated run")
    evidence.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        BBA_DESKTOP_E2E="1",
        BBA_TASK_API_ORIGIN=f"http://127.0.0.1:{api_port}",
        BBA_SMOKE_OFFLINE_BACKEND="1",
        BBA_SMOKE_CAPABILITY_API_EXPECTED_STATUS="",
        BBA_SMOKE_NO_SCREENSHOTS="1",
        BBA_DESKTOP_TEST_USER_DATA_DIR=str(tmp_path / "electron-user-data"),
        BBA_SMOKE_EVIDENCE_DIR=str(evidence),
    )
    command = [str(packaged), "--smoke", "--smoke-dialog-automation-ui-dom"] if packaged else [
        "node", "node_modules/electron/cli.js", ".", "--smoke", "--smoke-dialog-automation-ui-dom",
    ]
    result = subprocess.run(
        command,
        cwd=desktop,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    report = json.loads((evidence / "task-capability-ui.json").read_text(encoding="utf-8"))
    assert report["status"] == "passed", report
    assert report["mode"] == "browser_dialog_automation_panel_dom_only"
    assert report["automation_dialog_event_path"] == "workbench_ipc_task_server_event"
    assert report["automation_dialog_initial_card_count"] == 0
    assert report["automation_dialog_unrelated_task_event_ignored"] is True
    assert report["browser_dialog_gate_reason_notice_rendered"] is True
    assert report["browser_dialog_gate_reason_private_fields_rendered"] is False
    assert report["automation_dialog_resolution_rendered"] is True
    assert report["automation_dialog_resolution_card_count"] == 1
    assert "不是漏洞确认" in report["automation_dialog_resolution_text"]
    assert "持久任务事件 #9" in report["automation_dialog_resolution_text"]
    assert report["automation_dialog_resolution_private_fields_rendered"] is False
    assert report["screenshot_capture_requested"] is False
    assert report["screenshot_api_calls"] == 0
    assert report["window_captured"] is False
    assert report["model_forwards"] == report["provider_calls"] == report["probe_actions"] == 0
    assert not list(evidence.glob("*.png"))
    if os.environ.get("BBA_SMOKE_REQUIRE_NATIVE_KEYBOARD") == "1":
        native_keyboard = report.get("native_keyboard_focus_test") or {}
        assert native_keyboard.get("status") == "passed", report
        assert native_keyboard.get("vertical_focus_visible") is True, report
        assert native_keyboard.get("horizontal_focus_visible") is True, report
        assert native_keyboard.get("vertical_tab_step", 0) > 0, report
        assert native_keyboard.get("horizontal_tab_step", 0) > native_keyboard.get("vertical_tab_step", 0), report
        assert report["splitter_accessibility"]["keyboard_focus_indicator_visible"] is True, report
        assert report["keyboard_focus_indicator_not_assessed_dom_only"] is False, report

    verify_socket = socket.socket()
    verify_socket.bind(("127.0.0.1", api_port))
    verify_socket.close()
