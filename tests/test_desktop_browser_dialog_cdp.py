"""Real Chromium task-gated dialog dismissal and visible-canary receipt E2E."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


def test_real_chromium_dialog_waits_for_automation_gate_then_is_redacted_and_resumes(tmp_path: Path):
    if os.environ.get("BBA_DESKTOP_E2E") != "1":
        pytest.skip("set BBA_DESKTOP_E2E=1 for the isolated loopback Electron test")
    node = shutil.which("node")
    if not node:
        pytest.skip("Node runtime unavailable")

    repo = Path(__file__).resolve().parents[1]
    desktop = repo / "desktop"
    electron_cli = desktop / "node_modules" / "electron" / "cli.js"
    if not electron_cli.is_file():
        pytest.skip("desktop Electron dependencies are not installed")

    report_path = tmp_path / "verification.json"
    env = dict(
        os.environ,
        BBA_DESKTOP_TEST_USER_DATA_DIR=str(tmp_path / "electron-user-data"),
        BBA_BROWSER_DIALOG_CDP_REPORT=str(report_path),
    )
    result = subprocess.run(
        [node, str(electron_cli), str(desktop / "browser-dialog-cdp-smoke.cjs")],
        cwd=desktop,
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "passed", report
    assert report["mode"] == "real_chromium_local_dialog_cdp"
    assert report["scope"] == "127.0.0.1 disposable fixture only"
    assert report["source_capture_ready"] is True
    assert report["opening_disposition"] == "left_open_for_user"
    assert report["automation_gate_initially_enabled"] is False
    assert report["same_task_binding"] is True
    assert report["automation_gate_enabled_after_opening"] is True
    assert report["resolution_disposition"] == "dismissed"
    assert report["same_dialog_resolution"] is True
    assert report["page_resumed_after_dismissal"] is True
    assert report["private_message_excluded"] is True
    assert report["resolution_message_excluded"] is True
    assert report["probe_receipt_status"] == "completed"
    assert report["probe_dialog_count"] == 1
    assert report["probe_expected_nonce_matches"] == 1
    assert report["probe_nonce_sha256_matches"] is True
    assert report["probe_dialog_dismiss_commands"] == 1
    assert report["probe_dialog_event_count"] == 1
    assert report["probe_dialog_disposition"] == "dismissed"
    assert report["probe_dialog_message_excluded"] is True
    assert report["probe_nonce_excluded"] is True
    assert report["fixture_requests_within_allowlist"] is True
    assert report["local_visible_probe_runs"] == 1
    assert report["external_scanner_probe_actions"] == 0
    assert report["task_api_requests"] == 0
    assert report["model_forwards"] == 0
    assert report["provider_calls"] == 0
    assert report["screenshot_calls"] == 0
    assert "bba-private-dialog-marker" not in json.dumps(report)
