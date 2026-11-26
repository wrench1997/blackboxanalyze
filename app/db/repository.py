"""Repository Data Access Layer for Red-Blue Adversarial Dataset & Evaluations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import (
    AdversarialSample,
    DatasetRegistry,
    EvaluationRun,
    SampleEvaluationLog,
)


class AdversarialDatasetRepository:
    """Provides structured querying, batch ingestion, and slice extraction for Red-Blue samples."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # -------------------------------------------------------------------------
    # Dataset Registry Operations
    # -------------------------------------------------------------------------
    def register_dataset(
        self,
        dataset_id: str,
        total_rows: int,
        split_counts: Dict[str, int],
        vocabulary_size: int,
        sha256_checksum: str,
        schema_version: str = "pg417-aar-dataset-v1",
    ) -> DatasetRegistry:
        """Registers or updates a dataset version entry."""
        reg = self.session.get(DatasetRegistry, dataset_id)
        if reg is None:
            reg = DatasetRegistry(
                dataset_id=dataset_id,
                schema_version=schema_version,
                total_rows=total_rows,
                split_counts=split_counts,
                vocabulary_size=vocabulary_size,
                sha256_checksum=sha256_checksum,
            )
            self.session.add(reg)
        else:
            reg.total_rows = total_rows
            reg.split_counts = split_counts
            reg.vocabulary_size = vocabulary_size
            reg.sha256_checksum = sha256_checksum
            reg.schema_version = schema_version
        self.session.flush()
        return reg

    # -------------------------------------------------------------------------
    # Sample Ingestion & Batch Upsert
    # -------------------------------------------------------------------------
    def bulk_insert_samples(
        self,
        dataset_id: str,
        sample_rows: List[Dict[str, Any]],
        batch_size: int = 1000,
    ) -> int:
        """Bulk inserts or updates adversarial samples."""
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        inserted = 0
        for i in range(0, len(sample_rows), batch_size):
            batch = sample_rows[i : i + batch_size]
            dicts = []
            for r in batch:
                dicts.append({
                    "sample_id": r["sample_id"],
                    "dataset_id": dataset_id,
                    "split": r["split"],
                    "rule_id": r["rule_id"],
                    "rule_target": r["rule_target"],
                    "is_vulnerable": r["is_vulnerable"],
                    "is_adversarially_mutated": r.get("is_adversarially_mutated", False),
                    "mutation_types": r.get("mutation_types", []),
                    "domain": r.get("domain", "unknown"),
                    "topology_idx": r.get("topology_idx", 0),
                    "code_snippet": r.get("code_snippet", ""),
                    "vulnerable_code_stmt": r.get("vulnerable_code_stmt", "none"),
                    "taint_target": float(r.get("taint_target", 0.0)),
                    "patch_strategy_target": r.get("patch_strategy_target", "NOOP_SAFE"),
                    "cpg_node_types": r.get("cpg_node_types", []),
                    "cpg_taint_statuses": r.get("cpg_taint_statuses", []),
                    "cpg_rel_matrix": r.get("cpg_rel_matrix", []),
                    "cpg_node_mask": r.get("cpg_node_mask", []),
                    "context_tokens": r.get("context_tokens", []),
                    "target_values": r.get("target_values", {}),
                    "extra_metadata": {
                        k: v for k, v in r.items()
                        if k not in (
                            "sample_id", "split", "rule_id", "rule_target", "is_vulnerable",
                            "is_adversarially_mutated", "mutation_types", "domain", "topology_idx",
                            "code_snippet", "vulnerable_code_stmt", "taint_target",
                            "patch_strategy_target", "cpg_node_types", "cpg_taint_statuses",
                            "cpg_rel_matrix", "cpg_node_mask", "context_tokens", "target_values",
                        )
                    },
                })
            stmt = pg_insert(AdversarialSample).values(dicts)
            stmt = stmt.on_conflict_do_update(
                index_elements=["sample_id"],
                set_={
                    "code_snippet": stmt.excluded.code_snippet,
                    "is_vulnerable": stmt.excluded.is_vulnerable,
                    "is_adversarially_mutated": stmt.excluded.is_adversarially_mutated,
                    "mutation_types": stmt.excluded.mutation_types,
                    "vulnerable_code_stmt": stmt.excluded.vulnerable_code_stmt,
                    "patch_strategy_target": stmt.excluded.patch_strategy_target,
                    "cpg_rel_matrix": stmt.excluded.cpg_rel_matrix,
                    "target_values": stmt.excluded.target_values,
                },
            )
            self.session.execute(stmt)
            self.session.commit()
            inserted += len(dicts)
        return inserted


    # -------------------------------------------------------------------------
    # Slice Queries for Training & Hard-Negative Mining
    # -------------------------------------------------------------------------
    def get_split_samples(self, dataset_id: str, split: str) -> List[AdversarialSample]:
        """Fetches all samples for a specific dataset split (train/dev/holdout)."""
        stmt = (
            select(AdversarialSample)
            .where(AdversarialSample.dataset_id == dataset_id, AdversarialSample.split == split)
            .order_by(AdversarialSample.sample_id)
        )
        return list(self.session.scalars(stmt).all())

    def get_mutated_samples_by_type(
        self, dataset_id: str, mutation_type: str
    ) -> List[AdversarialSample]:
        """Queries mutated samples that contain a specific red-team mutation string."""
        stmt = (
            select(AdversarialSample)
            .where(
                AdversarialSample.dataset_id == dataset_id,
                AdversarialSample.mutation_types.contains([mutation_type]),
            )
        )
        return list(self.session.scalars(stmt).all())

    def get_summary_statistics(self, dataset_id: str) -> Dict[str, Any]:
        """Computes summary statistics directly using PostgreSQL aggregation."""
        total = self.session.scalar(
            select(func.count(AdversarialSample.sample_id)).where(AdversarialSample.dataset_id == dataset_id)
        )
        vuln_count = self.session.scalar(
            select(func.count(AdversarialSample.sample_id)).where(
                AdversarialSample.dataset_id == dataset_id,
                AdversarialSample.is_vulnerable == True,
            )
        )
        mutated_count = self.session.scalar(
            select(func.count(AdversarialSample.sample_id)).where(
                AdversarialSample.dataset_id == dataset_id,
                AdversarialSample.is_adversarially_mutated == True,
            )
        )
        return {
            "dataset_id": dataset_id,
            "total_samples": total or 0,
            "vulnerable_samples": vuln_count or 0,
            "clean_samples": (total or 0) - (vuln_count or 0),
            "adversarially_mutated_samples": mutated_count or 0,
        }
