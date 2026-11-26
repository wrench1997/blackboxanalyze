import os
import subprocess
import sys

import pytest

from scripts import run_desktop_pg_report_export_e2e as runner


def test_runner_requires_explicit_opt_in_before_any_resource_action(monkeypatch):
    monkeypatch.delenv("BBA_DESKTOP_PG_REPORT_E2E", raising=False)
    monkeypatch.setattr(runner, "_run", lambda *args, **kwargs: pytest.fail("docker must not run"))

    with pytest.raises(runner.E2EError, match="explicit_BBA_DESKTOP_PG_REPORT_E2E_1_required"):
        runner.run()


def test_database_url_redaction_removes_passwords():
    text = "OperationalError at postgresql+psycopg2://bba_e2e:unit-test-secret@bba-db:5432/bba_audit_e2e"
    redacted = runner._redact(text)
    assert "unit-test-secret" not in redacted
    assert "[REDACTED]" in redacted


def test_staged_runtime_uses_required_env_and_excludes_local_env_and_db_fallback(tmp_path):
    runner._write_runtime_context(tmp_path)
    staged_session = (tmp_path / "app" / "db" / "session.py").read_text(encoding="utf-8")
    staged_ini = (tmp_path / "alembic.ini").read_text(encoding="utf-8")
    assert 'DATABASE_URL = os.environ.get("DATABASE_URL")' in staged_session
    assert "DATABASE_URL_required_for_disposable_e2e" in staged_session
    assert "postgresql+psycopg2://invalid:invalid@bba-db:5432/invalid" in staged_ini
    wrapper = (tmp_path / "desktop_pg_report_export_api.py").read_text(encoding="utf-8")
    assert "from app.audit_tasks_api import router" in wrapper
    assert not list(tmp_path.rglob(".env"))
    assert not (tmp_path / "requirements.txt").exists()


def test_staged_task_api_imports_without_repository_or_database_access(tmp_path):
    runner._write_runtime_context(tmp_path)
    env = dict(os.environ, DATABASE_URL="postgresql+psycopg2://invalid:invalid@127.0.0.1:1/invalid",
               PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-I", "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); import desktop_pg_report_export_api",
         str(tmp_path)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_persistence_fixture_task_is_accepted_without_target_contact():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from app.audit_task_store import AuditTaskStore, metadata
    from app.audit_tasks_api import get_audit_store, router

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    metadata.create_all(engine)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: AuditTaskStore(engine)
    try:
        with TestClient(app) as client:
            body = {"target_url": "http://127.0.0.1:19793/persistence-smoke-only", "max_actions": 1}
            assert client.post("/api/audit/tasks", json=body).status_code == 202
            body["target_url"] = "http://127.0.0.1:1/persistence-smoke-only"
            assert client.post("/api/audit/tasks", json=body).status_code == 400
    finally:
        engine.dispose()
