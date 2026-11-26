import pytest

from scripts import desktop_main_task_api_inside as inside
from scripts import run_desktop_main_task_api_smoke as runner


def test_full_app_smoke_requires_explicit_opt_in_before_temp_resources(monkeypatch):
    monkeypatch.delenv("BBA_DESKTOP_APP_MAIN_E2E", raising=False)
    with pytest.raises(runner.SmokeError, match="explicit_BBA_DESKTOP_APP_MAIN_E2E_1_required"):
        runner.run()


def test_inside_smoke_requires_a_runner_owned_sqlite_path(monkeypatch, tmp_path):
    monkeypatch.setenv("BBA_DESKTOP_APP_MAIN_E2E", "1")
    monkeypatch.setenv("BBA_MAIN_TASK_DB_ROOT", str(tmp_path))
    monkeypatch.setenv("BBA_MAIN_TASK_DB_PATH", str(tmp_path / "task.db"))
    monkeypatch.setenv("DATABASE_URL", "postgresql://not-for-this-smoke")
    with pytest.raises(inside.SmokeError, match="temporary_sqlite_url_contract_invalid"):
        inside.run()


def test_full_app_smoke_uses_the_real_main_entrypoint_without_docker():
    source = (runner.ROOT / "scripts" / "desktop_main_task_api_inside.py").read_text(encoding="utf-8")
    assert "from app.main import app" in source
    assert "from app.audit_task_store import metadata" in source
    assert "metadata.create_all(engine)" in source
    assert "from fastapi.testclient import TestClient" in source


def test_main_registers_preflight_shutdown_handler_on_router():
    from app.main import app, _close_audit_preflight_service

    assert _close_audit_preflight_service in app.router.on_shutdown
