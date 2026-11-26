"""Initial Red-Blue Adversarial Database Schema.

Revision ID: 001_initial_schema
Revises: None
Create Date: 2026-08-27 11:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Table: dataset_registries
    op.create_table(
        "dataset_registries",
        sa.Column("dataset_id", sa.String(length=128), nullable=False),
        sa.Column("schema_version", sa.String(length=64), nullable=False),
        sa.Column("total_rows", sa.Integer(), nullable=False),
        sa.Column("split_counts", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("vocabulary_size", sa.Integer(), nullable=False),
        sa.Column("sha256_checksum", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("dataset_id"),
    )
    op.create_index("ix_dataset_registries_dataset_id", "dataset_registries", ["dataset_id"], unique=False)

    # 2. Table: adversarial_samples
    op.create_table(
        "adversarial_samples",
        sa.Column("sample_id", sa.String(length=128), nullable=False),
        sa.Column("dataset_id", sa.String(length=128), nullable=False),
        sa.Column("split", sa.String(length=32), nullable=False),
        sa.Column("rule_id", sa.String(length=64), nullable=False),
        sa.Column("rule_target", sa.String(length=64), nullable=False),
        sa.Column("is_vulnerable", sa.Boolean(), nullable=False),
        sa.Column("is_adversarially_mutated", sa.Boolean(), nullable=False),
        sa.Column("mutation_types", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("domain", sa.String(length=64), nullable=False),
        sa.Column("topology_idx", sa.Integer(), nullable=False),
        sa.Column("code_snippet", sa.Text(), nullable=False),
        sa.Column("vulnerable_code_stmt", sa.String(length=64), nullable=False),
        sa.Column("taint_target", sa.Float(), nullable=False),
        sa.Column("patch_strategy_target", sa.String(length=64), nullable=False),
        sa.Column("cpg_node_types", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("cpg_taint_statuses", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("cpg_rel_matrix", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("cpg_node_mask", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("context_tokens", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("target_values", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("extra_metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["dataset_id"], ["dataset_registries.dataset_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("sample_id"),
    )
    op.create_index("ix_adversarial_samples_dataset_id", "adversarial_samples", ["dataset_id"], unique=False)
    op.create_index("ix_adversarial_samples_domain", "adversarial_samples", ["domain"], unique=False)
    op.create_index("ix_adversarial_samples_is_adversarially_mutated", "adversarial_samples", ["is_adversarially_mutated"], unique=False)
    op.create_index("ix_adversarial_samples_is_vulnerable", "adversarial_samples", ["is_vulnerable"], unique=False)
    op.create_index("ix_adversarial_samples_patch_strategy_target", "adversarial_samples", ["patch_strategy_target"], unique=False)
    op.create_index("ix_adversarial_samples_rule_id", "adversarial_samples", ["rule_id"], unique=False)
    op.create_index("ix_adversarial_samples_rule_target", "adversarial_samples", ["rule_target"], unique=False)
    op.create_index("ix_adversarial_samples_sample_id", "adversarial_samples", ["sample_id"], unique=False)
    op.create_index("ix_adversarial_samples_split", "adversarial_samples", ["split"], unique=False)
    op.create_index("ix_adversarial_samples_vulnerable_code_stmt", "adversarial_samples", ["vulnerable_code_stmt"], unique=False)
    op.create_index("idx_samples_domain_rule", "adversarial_samples", ["domain", "rule_id"], unique=False)
    op.create_index("idx_samples_split_vuln", "adversarial_samples", ["split", "is_vulnerable"], unique=False)
    op.create_index("idx_samples_mutated_types", "adversarial_samples", ["mutation_types"], unique=False, postgresql_using="gin")
    op.create_index("idx_samples_target_values", "adversarial_samples", ["target_values"], unique=False, postgresql_using="gin")

    # 3. Table: evaluation_runs
    op.create_table(
        "evaluation_runs",
        sa.Column("run_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("experiment_id", sa.String(length=128), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("vulnerability_detection_rate", sa.Float(), nullable=False),
        sa.Column("secure_whitelist_approval_rate", sa.Float(), nullable=False),
        sa.Column("adversarial_mutation_robustness_rate", sa.Float(), nullable=False),
        sa.Column("ast_localization_rate", sa.Float(), nullable=False),
        sa.Column("ast_localization_rate_vuln_only", sa.Float(), nullable=False),
        sa.Column("rule_classification_accuracy", sa.Float(), nullable=False),
        sa.Column("rule_classification_accuracy_in_distribution", sa.Float(), nullable=False),
        sa.Column("rule_classification_accuracy_ood", sa.Float(), nullable=False),
        sa.Column("rule_classification_accuracy_vuln_only", sa.Float(), nullable=False),
        sa.Column("taint_reachability_tpr", sa.Float(), nullable=False),
        sa.Column("taint_reachability_tnr", sa.Float(), nullable=False),
        sa.Column("taint_reachability_balanced_accuracy", sa.Float(), nullable=False),
        sa.Column("taint_reachability_accuracy", sa.Float(), nullable=False),
        sa.Column("patch_synthesis_accuracy", sa.Float(), nullable=False),
        sa.Column("patch_synthesis_accuracy_vuln_only", sa.Float(), nullable=False),
        sa.Column("remediation_closure_rate", sa.Float(), nullable=False),
        sa.Column("full_report_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("report_sha256", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("run_id"),
    )
    op.create_index("ix_evaluation_runs_experiment_id", "evaluation_runs", ["experiment_id"], unique=False)
    op.create_index("ix_evaluation_runs_seed", "evaluation_runs", ["seed"], unique=False)

    # 4. Table: sample_evaluation_logs
    op.create_table(
        "sample_evaluation_logs",
        sa.Column("log_id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.Integer(), nullable=False),
        sa.Column("sample_id", sa.String(length=128), nullable=False),
        sa.Column("predicted_action", sa.String(length=64), nullable=False),
        sa.Column("predicted_safe", sa.String(length=64), nullable=False),
        sa.Column("predicted_rule", sa.String(length=64), nullable=False),
        sa.Column("predicted_stmt", sa.String(length=64), nullable=False),
        sa.Column("predicted_taint", sa.Boolean(), nullable=False),
        sa.Column("predicted_patch", sa.String(length=64), nullable=False),
        sa.Column("verification_passed", sa.Boolean(), nullable=False),
        sa.Column("is_false_positive", sa.Boolean(), nullable=False),
        sa.Column("is_false_negative", sa.Boolean(), nullable=False),
        sa.Column("evaluated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["evaluation_runs.run_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["sample_id"], ["adversarial_samples.sample_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("log_id"),
    )
    op.create_index("ix_sample_evaluation_logs_is_false_negative", "sample_evaluation_logs", ["is_false_negative"], unique=False)
    op.create_index("ix_sample_evaluation_logs_is_false_positive", "sample_evaluation_logs", ["is_false_positive"], unique=False)
    op.create_index("ix_sample_evaluation_logs_run_id", "sample_evaluation_logs", ["run_id"], unique=False)
    op.create_index("ix_sample_evaluation_logs_sample_id", "sample_evaluation_logs", ["sample_id"], unique=False)
    op.create_index("idx_eval_logs_run_fp_fn", "sample_evaluation_logs", ["run_id", "is_false_positive", "is_false_negative"], unique=False)


def downgrade() -> None:
    op.drop_table("sample_evaluation_logs")
    op.drop_table("evaluation_runs")
    op.drop_table("adversarial_samples")
    op.drop_table("dataset_registries")
