from __future__ import annotations

import sys
import os
from types import SimpleNamespace

from app.environment import load_project_env
from scripts import run_desktop_task_api


def test_project_env_loads_missing_keys_and_preserves_process_values(tmp_path, monkeypatch):
    monkeypatch.delenv("BBA_TEST_ENV_FROM_FILE", raising=False)
    monkeypatch.setenv("BBA_TEST_ENV_PRECEDENCE", "process")
    (tmp_path / ".env").write_text(
        "# comment\nBBA_TEST_ENV_FROM_FILE=from-file\n"
        "BBA_TEST_ENV_PRECEDENCE=file\nmalformed\n",
        encoding="utf-8",
    )

    load_project_env(tmp_path)

    assert os.environ["BBA_TEST_ENV_FROM_FILE"] == "from-file"
    assert os.environ["BBA_TEST_ENV_PRECEDENCE"] == "process"


def test_task_api_launcher_uses_loopback_and_does_not_migrate(monkeypatch):
    loaded = []
    started = {}
    monkeypatch.setattr(run_desktop_task_api, "load_project_env", lambda root: loaded.append(root))
    monkeypatch.setitem(
        sys.modules,
        "uvicorn",
        SimpleNamespace(run=lambda app, **kwargs: started.update(app=app, **kwargs)),
    )

    run_desktop_task_api.main()

    assert loaded == [run_desktop_task_api.ROOT]
    assert started == {
        "app": "app.main:app",
        "host": "127.0.0.1",
        "port": 8000,
        "access_log": False,
    }
