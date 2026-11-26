"""Opt-in rendered Electron smoke for task receipts and separate source inventory."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from tests.desktop_e2e_support import resolve_packaged_executable


def test_capabilities_panel_separates_task_receipts_from_source_inventory(tmp_path: Path):
    if os.environ.get("BBA_DESKTOP_E2E") != "1":
        pytest.skip("set BBA_DESKTOP_E2E=1 for the isolated Electron UI smoke")
    if not shutil.which("node"):
        pytest.skip("Node runtime unavailable")

    repo = Path(__file__).resolve().parents[1]
    desktop = repo / "desktop"
    electron_cli = desktop / "node_modules" / "electron" / "cli.js"
    if not electron_cli.is_file():
        pytest.skip("desktop Electron dependencies are not installed")

    # Force the app away from the user's persistent task API. Only the expected
    # loopback health check to this closed ephemeral port can occur; source inventory
    # is user-triggered and must not issue a request merely because the panel rendered.
    port_socket = socket.socket()
    port_socket.bind(("127.0.0.1", 0))
    api_port = port_socket.getsockname()[1]
    port_socket.close()

    configured_evidence = os.environ.get("BBA_SMOKE_EVIDENCE_DIR")
    evidence = Path(configured_evidence) if configured_evidence else tmp_path / "capabilities-evidence"
    if evidence.exists() and any(evidence.iterdir()):
        raise AssertionError("BBA_SMOKE_EVIDENCE_DIR must be an empty directory for this isolated run")
    evidence.mkdir()
    env = dict(
        os.environ,
        BBA_DESKTOP_E2E="1",
        BBA_TASK_API_ORIGIN=f"http://127.0.0.1:{api_port}",
        BBA_SMOKE_OFFLINE_BACKEND="1",
        BBA_SMOKE_CAPABILITY_API_EXPECTED_STATUS="",
        BBA_SMOKE_NO_SCREENSHOTS="1",
        BBA_SMOKE_FOREGROUND_CAPTURE="0",
        BBA_DESKTOP_TEST_USER_DATA_DIR=str(tmp_path / "electron-user-data"),
        BBA_SMOKE_EVIDENCE_DIR=str(evidence),
    )
    packaged = resolve_packaged_executable(repo, desktop) if os.environ.get("BBA_DESKTOP_STAGED_PACKAGE") == "1" else None
    command = [str(packaged), "--smoke", "--smoke-capability-ui-dom"] if packaged else [
        "node", "node_modules/electron/cli.js", ".", "--smoke", "--smoke-capability-ui-dom"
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
    assert report["synthetic_display_fixture"] is True
    assert report["synthetic_fixture_notice_visible"] is True
    assert report["cards"] == 10
    assert report["primary_cards"] == 4
    assert report["model_a_blocked_visible"] is True
    assert report["oracle_not_evaluated_visible"] is True
    assert report["panel_scrollable"] is True
    assert report["selected_tab"] == "models"
    assert report["supplemental_details_collapsed"] is True
    assert report["supplemental_details_expandable"] is True
    assert report["expanded_cards"] == 6
    assert report["unsupported_legacy_claim"] is False
    assert report["source_inventory_no_target_actions"] is True
    assert re.search(r"不(?:会)?访问目标网站", report["source_inventory_note"])
    assert report["splitter_drag"]["vertical_drag_worked"] is True
    assert report["splitter_drag"]["horizontal_drag_worked"] is True
    assert all(
        value for key, value in report["splitter_accessibility"].items()
        if key != "keyboard_focus_indicator_visible"
    )
    assert report["keyboard_focus_indicator_not_assessed_dom_only"] is True
    assert report["no_model_forward_or_provider_call"] is True
    assert report["no_probe_action"] is True
    assert report["task_api_status"] == "not_checked"
    assert report["task_api_status_verified"] is True
    assert report["screenshot_capture_requested"] is False
    assert report["screenshot_api_calls"] == 0
    assert report["window_captured"] is False
    assert not list(evidence.glob("*.png"))

    verify_socket = socket.socket()
    verify_socket.bind(("127.0.0.1", api_port))
    verify_socket.close()
