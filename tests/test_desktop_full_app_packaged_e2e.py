import pytest

from scripts import run_desktop_full_app_packaged_e2e as runner


def test_packaged_e2e_requires_explicit_opt_in_before_process_start(monkeypatch):
    monkeypatch.delenv("BBA_DESKTOP_FULL_APP_PACKAGE_E2E", raising=False)
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: pytest.fail("test process must not start"))
    with pytest.raises(runner.E2EError, match="explicit_BBA_DESKTOP_FULL_APP_PACKAGE_E2E_1_required"):
        runner.run()


def test_packaged_executable_must_remain_in_exact_staged_layout(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    dist = tmp_path / "desktop" / "dist"
    executable = dist / "windows-delivery-fixture" / "win-unpacked" / "Blackbox Analyze.exe"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"test executable marker")
    assert runner._validated_executable(str(executable)) == executable.resolve()
    research_executable = tmp_path / "research" / "desktop_interactive_workbench_v1" / "windows-delivery-fixture" / "win-unpacked" / "Blackbox Analyze.exe"
    research_executable.parent.mkdir(parents=True)
    research_executable.write_bytes(b"test executable marker")
    assert runner._validated_executable(str(research_executable)) == research_executable.resolve()
    outside = tmp_path / "outside.exe"
    outside.write_bytes(b"not in staging")
    with pytest.raises(runner.E2EError, match="executable_must_be_under_desktop_dist"):
        runner._validated_executable(str(outside))


def test_report_artifact_format_matches_packaged_e2e_mode(tmp_path):
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    html, screenshot = runner._report_artifact_paths(evidence_dir, agent_mode=False)
    markdown, agent_screenshot = runner._report_artifact_paths(evidence_dir, agent_mode=True)
    assert html.name == "task-evidence-report.html"
    assert markdown.name == "task-evidence-report.md"
    assert screenshot == agent_screenshot == evidence_dir / "task-report-export-panel.png"


def test_model_a_preflight_keeps_actual_input_and_promotion_gates():
    valid = {
        "readiness": "blocked_input_vocabulary_and_untrained_rows",
        "forward_count": 0,
        "unknown_token_count": 250,
        "untrained_embedding_rows": 11898,
        "accuracy_evaluated": False,
        "promotion_allowed": False,
    }
    assert runner._valid_model_a_preflight(valid)
    for missing_or_wrong in (
        {key: value for key, value in valid.items() if key != "unknown_token_count"},
        dict(valid, forward_count=1),
        dict(valid, promotion_allowed=True),
        dict(valid, unknown_token_count=True),
    ):
        assert not runner._valid_model_a_preflight(missing_or_wrong)


def test_runner_uses_full_app_route_and_only_task_report_export_scope():
    source = (runner.ROOT / "tests" / "test_desktop_task_listing.py").read_text(encoding="utf-8")
    assert "BBA_SMOKE_FULL_APP_MAIN" in source
    assert "from app.main import app as http_app" in source
    runner_source = (runner.ROOT / "scripts" / "run_desktop_full_app_packaged_e2e.py").read_text(encoding="utf-8")
    assert 'child_env["BBA_SMOKE_TASK_REPORT_EXPORT_ONLY"] = "1"' in runner_source
    assert '"BBA_SMOKE_REQUIRE_RENDERED_CHROMIUM": "1"' in runner_source
    assert '"BBA_SMOKE_AGENT_SAFE_NAV": "1"' in runner_source
    assert '"task-evidence-report.md" if agent_mode else "task-evidence-report.html"' in runner_source
    assert '"task_report": str(report_path.relative_to(ROOT))' in runner_source
    assert '"model_forwards": (sum(row.get("forward_count", 0) for row in candidates) +' in runner_source
