"""Opt-in rendered Electron check against the real read-only task API health route."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from tests.desktop_e2e_support import resolve_packaged_executable


def test_task_api_ready_state_is_visible_in_electron(tmp_path: Path):
    if os.environ.get("BBA_DESKTOP_LIVE_API_E2E") != "1":
        pytest.skip("set BBA_DESKTOP_LIVE_API_E2E=1 for a read-only live API UI check")
    if not shutil.which("node"):
        pytest.skip("Node runtime unavailable")

    repo = Path(__file__).resolve().parents[1]
    desktop = repo / "desktop"
    packaged_executable = resolve_packaged_executable(repo, desktop)
    if packaged_executable:
        command = [str(packaged_executable), "--smoke", "--smoke-capability-ui"]
    else:
        electron_cli = desktop / "node_modules" / "electron" / "cli.js"
        if not electron_cli.is_file():
            pytest.skip("desktop Electron dependencies are not installed")
        command = ["node", "node_modules/electron/cli.js", ".", "--smoke", "--smoke-capability-ui"]

    origin = "http://127.0.0.1:8000"
    configured_origin = os.environ.get("BBA_TASK_API_ORIGIN", origin)
    if configured_origin != origin:
        raise AssertionError("live UI check is pinned to the local loopback task API")

    configured_evidence = os.environ.get("BBA_SMOKE_EVIDENCE_DIR")
    evidence = Path(configured_evidence) if configured_evidence else tmp_path / "live-api-evidence"
    if evidence.exists() and any(evidence.iterdir()):
        raise AssertionError("BBA_SMOKE_EVIDENCE_DIR must be an empty directory for this run")
    evidence.mkdir(parents=True, exist_ok=True)

    env = dict(
        os.environ,
        BBA_DESKTOP_E2E="1",
        BBA_TASK_API_ORIGIN=origin,
        BBA_SMOKE_OFFLINE_BACKEND="0",
        BBA_SMOKE_CAPABILITY_API_EXPECTED_STATUS="ready",
        BBA_SMOKE_FOREGROUND_CAPTURE="1",
        BBA_DESKTOP_TEST_USER_DATA_DIR=str(tmp_path / "electron-user-data"),
        BBA_SMOKE_EVIDENCE_DIR=str(evidence),
    )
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
    assert report["task_api_status"] == "ready"
    assert report["task_api_status_verified"] is True
    assert "任务 API 可达" in report["task_api_status_label"]
    assert report["task_api_scope_status_verified"] is True
    assert report["task_api_authorized_scope_status"] in {"current", "outdated"}
    if report["task_api_authorized_scope_status"] == "outdated":
        assert "授权网站服务需更新" in report["task_api_status_label"]
    else:
        assert "授权网站服务需更新" not in report["task_api_status_label"]
    assert report["scope_warning_matches_status"] is True
    assert report["task_api_planner_contract_status"] in {"current", "outdated"}
    if report["task_api_planner_contract_status"] == "outdated":
        assert "计划合同过旧" in report["task_api_status_label"]
        assert "任务服务可用" not in report["task_api_status_label"]
    else:
        assert "计划合同过旧" not in report["task_api_status_label"]
    assert report["no_model_forward_or_provider_call"] is True
    assert report["no_probe_action"] is True
    assert report["synthetic_display_fixture"] is True
    assert report["synthetic_fixture_notice_visible"] is True
    assert report["model_forwards"] == report["provider_calls"] == report["probe_actions"] == 0
    # The status line must name the real DeepSeek transport instead of always
    # claiming a local bridge.
    assert report["task_api_status_label"].startswith(
        ("DeepSeek 公网直连", "DeepSeek 桥接", "DeepSeek 未配置"))
    if os.environ.get("BBA_SMOKE_NO_SCREENSHOTS") == "1":
        # Screenshot-free runs cannot prove pixels; they must prove that no
        # capture was requested and no artifact was produced.
        assert report["screenshot_capture_requested"] is False
        assert report["screenshot_api_calls"] == 0
        assert report["window_captured"] is False
        assert not list(evidence.glob("*.png"))
    else:
        assert (evidence / "task-capabilities-window.png").is_file()
        assert (evidence / "task-capabilities-expanded-window.png").is_file()
