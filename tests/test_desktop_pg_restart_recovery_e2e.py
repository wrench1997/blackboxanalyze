import json
import subprocess

import pytest

from scripts import desktop_pg_report_export_inside as inside
from scripts import run_desktop_pg_restart_recovery_e2e as runner
from scripts import run_desktop_pg_report_export_e2e as base


def test_runner_requires_explicit_opt_in_before_docker(monkeypatch):
    monkeypatch.delenv("BBA_DESKTOP_PG_RESTART_E2E", raising=False)
    monkeypatch.setattr(base, "_run", lambda *args, **kwargs: pytest.fail("docker must not run"))
    with pytest.raises(base.E2EError, match="explicit_BBA_DESKTOP_PG_RESTART_E2E_1_required"):
        runner.run()


def test_restart_phase_helpers_require_their_own_opt_in(monkeypatch):
    monkeypatch.delenv("BBA_DESKTOP_PG_RESTART_E2E", raising=False)
    monkeypatch.setattr(inside, "_validated_database_url", lambda: pytest.fail("DB must not be contacted"))
    with pytest.raises(inside.CheckError, match="explicit_BBA_DESKTOP_PG_RESTART_E2E_1_required"):
        inside.seed_database_restart_record()
    with pytest.raises(inside.CheckError, match="explicit_BBA_DESKTOP_PG_RESTART_E2E_1_required"):
        inside.verify_database_restart_record("synthetic-task-id")


def test_staged_service_restart_driver_uses_two_explicit_phases(tmp_path):
    base._write_runtime_context(tmp_path)
    staged_driver = tmp_path / "scripts" / "desktop_pg_service_restart_inside.py"
    staged_driver.write_text(
        (runner.ROOT / "scripts" / "desktop_pg_service_restart_inside.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    dockerfile = tmp_path / "Dockerfile"
    text = dockerfile.read_text(encoding="utf-8")
    text = text.replace(
        'CMD ["python", "/app/scripts/desktop_pg_report_export_inside.py"]',
        'COPY scripts/desktop_pg_service_restart_inside.py ./scripts/desktop_pg_service_restart_inside.py\n'
        'CMD ["python", "/app/scripts/desktop_pg_report_export_inside.py"]',
    )
    dockerfile.write_text(text, encoding="utf-8")
    assert staged_driver.exists()
    assert "phase == \"seed\"" in staged_driver.read_text(encoding="utf-8")
    assert "phase == \"verify\"" in staged_driver.read_text(encoding="utf-8")
    assert "COPY scripts/desktop_pg_service_restart_inside.py" in text
    assert not list(tmp_path.rglob(".env"))


def test_postgres_container_attestation_accepts_only_owned_named_data_volume(monkeypatch):
    config = {
        "/var/run/postgresql": "rw,noexec,nosuid,size=16m",
        "/tmp": "rw,noexec,nosuid,size=16m",
    }
    mounts = [{"Type": "volume", "Name": "bba-pgr-vol-test",
               "Destination": "/var/lib/postgresql/data", "RW": True}]
    output = "|".join([json.dumps(config), "[]", "{}", "true", "bba-pgr-net-test", json.dumps(mounts)])
    monkeypatch.setattr(base, "_run", lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, output, ""))
    attestation = runner._verify_pg_container("container-id", "bba-pgr-net-test", "bba-pgr-vol-test")
    assert attestation["named_volume_mount"] == "/var/lib/postgresql/data"
    mounts.append({"Type": "bind", "Name": "", "Destination": "/user-data", "RW": True})
    bad_output = "|".join([json.dumps(config), "[]", "{}", "true", "bba-pgr-net-test", json.dumps(mounts)])
    monkeypatch.setattr(base, "_run", lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, bad_output, ""))
    with pytest.raises(base.E2EError, match="postgres_container_isolation_contract_failed"):
        runner._verify_pg_container("container-id", "bba-pgr-net-test", "bba-pgr-vol-test")


def test_volume_recovery_requires_matching_run_label(monkeypatch):
    def fake_run(args, **kwargs):
        output = "bba-pgr-vol-test|other-run\n" if "volume" in args else ""
        return subprocess.CompletedProcess(args, 0, output, "")
    monkeypatch.setattr(base, "_run", fake_run)
    assert runner._recover_volume("bba-pgr-vol-test", "current-run") is None

