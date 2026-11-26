"""SQLAlchemy ORM Data Models for Red-Blue Adversarial Dataset & Evaluation Tracking."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Table,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from app.db.session import Base


class DatasetRegistry(Base):
    """Tracks dataset versions, total row counts, splits, and cryptographic integrity hashes."""

    __tablename__ = "dataset_registries"

    dataset_id = Column(String(128), primary_key=True, index=True)
    schema_version = Column(String(64), nullable=False, default="pg417-aar-dataset-v1")
    total_rows = Column(Integer, nullable=False)
    split_counts = Column(JSONB, nullable=False)
    vocabulary_size = Column(Integer, nullable=False)
    sha256_checksum = Column(String(64), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    samples = relationship("AdversarialSample", back_populates="dataset", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<DatasetRegistry dataset_id='{self.dataset_id}' rows={self.total_rows}>"


class AdversarialSample(Base):
    """Core table for Red-Blue Adversarial Code Samples, CPG AST graphs, mutations, and labels."""

    __tablename__ = "adversarial_samples"

    sample_id = Column(String(128), primary_key=True, index=True)
    dataset_id = Column(String(128), ForeignKey("dataset_registries.dataset_id", ondelete="CASCADE"), nullable=False, index=True)

    split = Column(String(32), nullable=False, index=True)  # train, dev, holdout
    rule_id = Column(String(64), nullable=False, index=True)  # SEC-LOGIC-001 ~ SEC-LOGIC-008
    rule_target = Column(String(64), nullable=False, index=True)  # SEC-LOGIC-xxx or SEC-SAFE
    is_vulnerable = Column(Boolean, nullable=False, index=True)
    is_adversarially_mutated = Column(Boolean, nullable=False, index=True)

    # Red Team Attack Attributes
    mutation_types = Column(JSONB, nullable=False, default=list)  # list of applied mutation strings
    domain = Column(String(64), nullable=False, default="unknown", index=True)  # ecommerce, banking, etc.
    topology_idx = Column(Integer, nullable=False, default=0)

    # Code Snippet & AST Localization
    code_snippet = Column(Text, nullable=False)
    vulnerable_code_stmt = Column(String(64), nullable=False, default="none", index=True)

    # Taint & Patch Targets
    taint_target = Column(Float, nullable=False, default=0.0)
    patch_strategy_target = Column(String(64), nullable=False, default="NOOP_SAFE", index=True)

    # CPG Graph & Token Representations (JSONB for rapid querying and indexing)
    cpg_node_types = Column(JSONB, nullable=False)
    cpg_taint_statuses = Column(JSONB, nullable=False)
    cpg_rel_matrix = Column(JSONB, nullable=False)
    cpg_node_mask = Column(JSONB, nullable=False)
    context_tokens = Column(JSONB, nullable=False)
    target_values = Column(JSONB, nullable=False)
    extra_metadata = Column(JSONB, nullable=False, default=dict)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    dataset = relationship("DatasetRegistry", back_populates="samples")
    eval_logs = relationship("SampleEvaluationLog", back_populates="sample", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_samples_domain_rule", "domain", "rule_id"),
        Index("idx_samples_split_vuln", "split", "is_vulnerable"),
        Index("idx_samples_mutated_types", "mutation_types", postgresql_using="gin"),
        Index("idx_samples_target_values", "target_values", postgresql_using="gin"),
    )

    def __repr__(self) -> str:
        return f"<AdversarialSample {self.sample_id} ({self.split}, vuln={self.is_vulnerable}, rule={self.rule_id})>"


class EvaluationRun(Base):
    """Tracks neural model multi-seed evaluation benchmark runs and comprehensive metrics."""

    __tablename__ = "evaluation_runs"

    run_id = Column(Integer, primary_key=True, autoincrement=True)
    experiment_id = Column(String(128), nullable=False, index=True)
    seed = Column(Integer, nullable=False, index=True)

    # Core Benchmark Rates
    vulnerability_detection_rate = Column(Float, nullable=False)
    secure_whitelist_approval_rate = Column(Float, nullable=False)
    adversarial_mutation_robustness_rate = Column(Float, nullable=False)

    # AST Localization (Inflated vs Vuln-Only)
    ast_localization_rate = Column(Float, nullable=False)
    ast_localization_rate_vuln_only = Column(Float, nullable=False)

    # Rule Classification
    rule_classification_accuracy = Column(Float, nullable=False)
    rule_classification_accuracy_in_distribution = Column(Float, nullable=False)
    rule_classification_accuracy_ood = Column(Float, nullable=False)
    rule_classification_accuracy_vuln_only = Column(Float, nullable=False)

    # Taint Balanced Sensitivity / Specificity
    taint_reachability_tpr = Column(Float, nullable=False)
    taint_reachability_tnr = Column(Float, nullable=False)
    taint_reachability_balanced_accuracy = Column(Float, nullable=False)
    taint_reachability_accuracy = Column(Float, nullable=False)

    # Patch & Remediation Closure
    patch_synthesis_accuracy = Column(Float, nullable=False)
    patch_synthesis_accuracy_vuln_only = Column(Float, nullable=False)
    remediation_closure_rate = Column(Float, nullable=False)

    # Full Report Payload
    full_report_json = Column(JSONB, nullable=False)
    report_sha256 = Column(String(64), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    sample_logs = relationship("SampleEvaluationLog", back_populates="evaluation_run", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<EvaluationRun id={self.run_id} exp={self.experiment_id} seed={self.seed}>"


class ResearchArtifact(Base):
    """Durable, hash-bound JSON artifacts produced by offline research runs.

    This table is deliberately separate from the legacy adversarial-training
    tables.  It stores reports, audits, datasets and bounded ledger records as
    one immutable artifact envelope; the research writer commits this row
    before it publishes the corresponding workspace file.
    """

    __tablename__ = "research_artifacts"

    artifact_id = Column(String(64), primary_key=True, index=True)
    experiment_id = Column(String(128), nullable=False, index=True)
    artifact_kind = Column(String(64), nullable=False, index=True)
    artifact_path = Column(Text, nullable=False)
    file_sha256 = Column(String(64), nullable=False, index=True)
    content_sha256 = Column(String(64), nullable=False)
    artifact_json = Column(JSONB, nullable=False)
    local_only = Column(Boolean, nullable=False, default=True)
    promotion_blocked = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    __table_args__ = (
        Index("idx_research_artifacts_experiment_kind", "experiment_id", "artifact_kind"),
    )

    def __repr__(self) -> str:
        return f"<ResearchArtifact {self.artifact_id[:12]} exp={self.experiment_id} kind={self.artifact_kind}>"


class SampleEvaluationLog(Base):
    """Per-sample prediction audit logs for forensic inspection of false positives and false negatives."""

    __tablename__ = "sample_evaluation_logs"

    log_id = Column(BigInteger, primary_key=True, autoincrement=True)
    run_id = Column(Integer, ForeignKey("evaluation_runs.run_id", ondelete="CASCADE"), nullable=False, index=True)
    sample_id = Column(String(128), ForeignKey("adversarial_samples.sample_id", ondelete="CASCADE"), nullable=False, index=True)

    predicted_action = Column(String(64), nullable=False)
    predicted_safe = Column(String(64), nullable=False)
    predicted_rule = Column(String(64), nullable=False)
    predicted_stmt = Column(String(64), nullable=False)
    predicted_taint = Column(Boolean, nullable=False)
    predicted_patch = Column(String(64), nullable=False)

    verification_passed = Column(Boolean, nullable=False, default=False)
    is_false_positive = Column(Boolean, nullable=False, default=False, index=True)
    is_false_negative = Column(Boolean, nullable=False, default=False, index=True)

    evaluated_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    evaluation_run = relationship("EvaluationRun", back_populates="sample_logs")
    sample = relationship("AdversarialSample", back_populates="eval_logs")

    __table_args__ = (
        Index("idx_eval_logs_run_fp_fn", "run_id", "is_false_positive", "is_false_negative"),
    )

    def __repr__(self) -> str:
        return f"<SampleEvaluationLog log_id={self.log_id} sample={self.sample_id}>"


class AdversarialEpisode(Base):
    """Tracks autonomous Red-Blue self-play game episodes, MCTS trajectories, and policy evolutions."""

    __tablename__ = "adversarial_episodes"

    episode_id = Column(Integer, primary_key=True, autoincrement=True)
    step_index = Column(Integer, nullable=False, index=True)
    rule_id = Column(String(64), nullable=False, index=True)
    is_vulnerable = Column(Boolean, nullable=False, index=True)

    # Red Team Actions & Policy
    red_mutation_types = Column(JSONB, nullable=False, default=list)
    red_reward = Column(Float, nullable=False)
    red_evasion_successful = Column(Boolean, nullable=False)

    # Blue Team Actions & MCTS
    blue_predicted_rule = Column(String(64), nullable=False)
    blue_confidence = Column(Float, nullable=False)
    blue_mcts_depth = Column(Integer, nullable=False)
    blue_mcts_simulations = Column(Integer, nullable=False)
    blue_action_trajectory = Column(JSONB, nullable=False, default=list)
    blue_remediation_passed = Column(Boolean, nullable=False)
    blue_reward = Column(Float, nullable=False)

    # Game Outcome
    winner = Column(String(32), nullable=False)  # "RED_TEAM", "BLUE_TEAM", "DRAW"
    elapsed_ms = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    __table_args__ = (
        Index("idx_episodes_step_rule", "step_index", "rule_id"),
        Index("idx_episodes_winner", "winner"),
    )

    def __repr__(self) -> str:
        return f"<AdversarialEpisode ep={self.episode_id} step={self.step_index} winner={self.winner}>"


class SandboxTrajectory(Base):
    """Tracks multi-round ReAct autonomous penetration testing episodes on real/mock sandboxes."""

    __tablename__ = "sandbox_trajectories"

    trajectory_id = Column(Integer, primary_key=True, autoincrement=True)
    target_name = Column(String(128), nullable=False, index=True)
    vuln_family = Column(String(64), nullable=False, index=True)
    attempt_round = Column(Integer, nullable=False, default=1)
    strategy_applied = Column(String(64), nullable=False)
    payload_sample = Column(Text, nullable=False)
    thought_reasoning = Column(Text, nullable=False)
    observation_summary = Column(Text, nullable=False)
    reflexion_content = Column(Text, nullable=False)
    is_success = Column(Boolean, nullable=False, index=True)
    reward_score = Column(Float, nullable=False, default=0.0)
    response_status = Column(Integer, nullable=False, default=200)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    __table_args__ = (
        Index("idx_sandbox_target_family", "target_name", "vuln_family"),
        Index("idx_sandbox_success", "is_success"),
    )

    def __repr__(self) -> str:
        return f"<SandboxTrajectory id={self.trajectory_id} target={self.target_name} family={self.vuln_family} success={self.is_success}>"
