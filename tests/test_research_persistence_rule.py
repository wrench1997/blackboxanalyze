"""Unit coverage for database-first research artifact persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.db.research_store import (
    ResearchPersistenceError,
    persist_json_then_write,
    validate_research_payload,
)


class _FakeSession:
    def __init__(self, *, fail_commit: bool = False) -> None:
        self.rows = {}
        self.fail_commit = fail_commit
        self.events = []

    def get(self, model, key):
        self.events.append("get")
        return self.rows.get(key)

    def add(self, row) -> None:
        self.events.append("add")
        self.rows[row.artifact_id] = row

    def commit(self) -> None:
        self.events.append("commit")
        if self.fail_commit:
            raise RuntimeError("database unavailable")

    def rollback(self) -> None:
        self.events.append("rollback")

    def close(self) -> None:
        self.events.append("close")


def test_forbidden_material_is_rejected_before_database_access() -> None:
    with pytest.raises(ResearchPersistenceError, match="forbidden"):
        validate_research_payload({"experiment_id": "PG-test", "request_body": "blocked"})


def test_database_commit_precedes_atomic_file_publish(tmp_path: Path) -> None:
    session = _FakeSession()
    target = tmp_path / "research" / "report.json"
    result = persist_json_then_write(
        target,
        {"experiment_id": "PG-test", "local_only": True, "promotion": {"training_promotion_allowed": False}},
        experiment_id="PG-test",
        artifact_kind="report",
        session_factory=lambda: session,
        workspace_root=tmp_path,
    )
    assert result["database_first"] is True
    assert result["file_written"] is True
    assert target.exists()
    assert session.events.index("commit") < len(session.events)
    assert session.events[-1] == "close"


def test_database_failure_does_not_publish_or_overwrite_file(tmp_path: Path) -> None:
    session = _FakeSession(fail_commit=True)
    target = tmp_path / "report.json"
    target.write_text("old\n", encoding="utf-8")
    with pytest.raises(ResearchPersistenceError, match="PostgreSQL"):
        persist_json_then_write(
            target,
            {"experiment_id": "PG-test", "local_only": True},
            experiment_id="PG-test",
            artifact_kind="report",
            session_factory=lambda: session,
            workspace_root=tmp_path,
        )
    assert target.read_text(encoding="utf-8") == "old\n"
    assert session.events[-1] == "close"


def test_storage_policy_rejects_external_access_and_open_promotion() -> None:
    with pytest.raises(ResearchPersistenceError, match="external target"):
        validate_research_payload({"runtime_policy": {"external_target_access": True}})
    with pytest.raises(ResearchPersistenceError, match="promotion flag"):
        validate_research_payload({"promotion": {"vulnerability_claim_allowed": True}})


def test_frontend_privacy_contract_allows_only_false_declarations() -> None:
    validate_research_payload(
        {
            "frontend_contract": {
                "privacy": {
                    "raw_payload": False,
                    "credentials": False,
                }
            }
        }
    )
    with pytest.raises(ResearchPersistenceError, match="forbidden"):
        validate_research_payload(
            {"frontend_contract": {"privacy": {"raw_payload": "sample"}}}
        )
