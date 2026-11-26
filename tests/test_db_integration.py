"""Integration Tests for Red-Blue Adversarial PostgreSQL Database & Alembic Migrations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import func, select

from app.db.models import (
    AdversarialSample,
    DatasetRegistry,
    EvaluationRun,
    SampleEvaluationLog,
)
from app.db.repository import AdversarialDatasetRepository
from app.db.session import SessionLocal, check_database_health


def test_database_healthcheck() -> None:
    """Verifies connection to the PostgreSQL Docker container."""
    health = check_database_health()
    assert health["status"] == "healthy"
    assert health["database"] == "blackbox_adversarial"
    assert "PostgreSQL" in health["version"]


def test_dataset_registry_and_samples_counts() -> None:
    """Verifies that the ingested dataset registry and samples match 10k scale."""
    db = SessionLocal()
    try:
        repo = AdversarialDatasetRepository(db)
        stats = repo.get_summary_statistics("pg417_aar_dataset_v1")

        assert stats["total_samples"] == 10000
        assert stats["vulnerable_samples"] == 5000
        assert stats["clean_samples"] == 5000
        assert stats["adversarially_mutated_samples"] == 3810

        # Check split counts
        train_samples = repo.get_split_samples("pg417_aar_dataset_v1", "train")
        dev_samples = repo.get_split_samples("pg417_aar_dataset_v1", "dev")
        holdout_samples = repo.get_split_samples("pg417_aar_dataset_v1", "holdout")

        assert len(train_samples) == 6000
        assert len(dev_samples) == 1200
        assert len(holdout_samples) == 2800
    finally:
        db.close()


def test_jsonb_mutation_types_gin_query() -> None:
    """Tests JSONB GIN index queries on mutation types."""
    db = SessionLocal()
    try:
        repo = AdversarialDatasetRepository(db)
        opaque_samples = repo.get_mutated_samples_by_type("pg417_aar_dataset_v1", "opaque_predicate")
        flatten_samples = repo.get_mutated_samples_by_type("pg417_aar_dataset_v1", "control_flow_flattening")
        guard_inv_samples = repo.get_mutated_samples_by_type("pg417_aar_dataset_v1", "guard_inversion_dummy")

        assert len(opaque_samples) > 0
        assert len(flatten_samples) > 0
        assert len(guard_inv_samples) > 0

        for s in opaque_samples[:5]:
            assert "opaque_predicate" in s.mutation_types
    finally:
        db.close()


def test_evaluation_runs_stored() -> None:
    """Verifies that multi-seed evaluation runs are stored with all honest metrics."""
    db = SessionLocal()
    try:
        stmt = select(EvaluationRun).where(EvaluationRun.experiment_id == "PG-417-AAR-adversarial-auto-remediation")
        runs = list(db.scalars(stmt).all())

        assert len(runs) >= 3
        seeds = {r.seed for r in runs}
        assert {40901, 40902, 40903}.issubset(seeds)

        for r in runs:
            assert 0.0 <= r.vulnerability_detection_rate <= 1.0
            assert 0.0 <= r.adversarial_mutation_robustness_rate <= 1.0
            assert 0.0 <= r.ast_localization_rate_vuln_only <= 1.0
            assert 0.0 <= r.remediation_closure_rate <= 1.0
            assert len(r.report_sha256) == 64
    finally:
        db.close()
