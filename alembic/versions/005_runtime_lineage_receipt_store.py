"""Add durable, private runtime-lineage receipts and one-use nonce ledger.

The migration is additive: existing task/event rows and revision contracts are
left intact. Downgrade refuses to erase any consumed nonce or private receipt.
"""
from alembic import op
import sqlalchemy as sa


revision = "005_runtime_lineage_store"
# NOTE: Alembic's own `alembic_version.version_num` column is VARCHAR(32).  The first
# identifier used here was "005_runtime_lineage_receipt_store" (33 characters), which
# made `alembic upgrade head` fail on PostgreSQL with
# `StringDataRightTruncation: value too long for type character varying(32)` *after*
# the DDL had already run.  Keep every revision identifier at 32 characters or fewer.
down_revision = "004_explicit_task_evidence_lanes"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "runtime_lineage_manifests",
        sa.Column("task_id", sa.String(36), nullable=False),
        sa.Column("manifest_sha256", sa.String(64), nullable=False),
        sa.Column("manifest_id", sa.String(36), nullable=False),
        sa.Column("base_revision", sa.Integer(), nullable=False),
        sa.Column("source_event_sequence", sa.Integer(), nullable=False),
        sa.Column("dependency_event_sequence", sa.Integer(), nullable=False),
        sa.Column("receipt", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("task_id", "manifest_sha256",
            name="pk_runtime_lineage_manifests"),
        sa.UniqueConstraint("task_id", "manifest_id",
            name="uq_runtime_lineage_manifest_id"),
        sa.ForeignKeyConstraint(["task_id"], ["audit_tasks.id"],
            name="fk_runtime_lineage_manifest_task"),
        sa.ForeignKeyConstraint(["task_id", "source_event_sequence"],
            ["audit_events.task_id", "audit_events.sequence"],
            name="fk_runtime_lineage_manifest_source_event"),
        sa.ForeignKeyConstraint(["task_id", "dependency_event_sequence"],
            ["audit_events.task_id", "audit_events.sequence"],
            name="fk_runtime_lineage_manifest_dependency_event"),
    )
    op.create_table(
        "runtime_lineage_nonce_uses",
        sa.Column("nonce_sha256", sa.String(64), nullable=False),
        sa.Column("task_id", sa.String(36), nullable=False),
        sa.Column("manifest_sha256", sa.String(64), nullable=False),
        sa.Column("token_sha256", sa.String(64), nullable=False),
        sa.Column("run_ref", sa.String(36), nullable=False),
        sa.Column("role_ref", sa.String(36), nullable=False),
        sa.Column("reset_ref", sa.String(36), nullable=False),
        sa.Column("observation_ref", sa.String(36), nullable=False),
        sa.Column("consumed_event_sequence", sa.Integer(), nullable=False),
        sa.Column("consumed_at", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("nonce_sha256",
            name="pk_runtime_lineage_nonce_uses"),
        sa.UniqueConstraint("task_id", "manifest_sha256",
            name="uq_runtime_lineage_nonce_per_manifest"),
        sa.UniqueConstraint("observation_ref",
            name="uq_runtime_lineage_observation_ref"),
        sa.ForeignKeyConstraint(["task_id", "manifest_sha256"],
            ["runtime_lineage_manifests.task_id", "runtime_lineage_manifests.manifest_sha256"],
            name="fk_runtime_lineage_nonce_manifest"),
        sa.ForeignKeyConstraint(["task_id", "consumed_event_sequence"],
            ["audit_events.task_id", "audit_events.sequence"],
            name="fk_runtime_lineage_nonce_event"),
    )
    op.create_table(
        "runtime_lineage_private_receipts",
        sa.Column("task_id", sa.String(36), nullable=False),
        sa.Column("manifest_sha256", sa.String(64), nullable=False),
        sa.Column("event_sequence", sa.Integer(), nullable=False),
        sa.Column("receipt_kind", sa.String(16), nullable=False),
        sa.Column("receipt_sha256", sa.String(64), nullable=False),
        sa.Column("receipt", sa.JSON(), nullable=False),
        sa.Column("stored_at", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("task_id", "event_sequence",
            name="pk_runtime_lineage_private_receipts"),
        sa.UniqueConstraint("task_id", "manifest_sha256", "receipt_kind",
            name="uq_runtime_lineage_receipt_kind"),
        sa.ForeignKeyConstraint(["task_id", "manifest_sha256"],
            ["runtime_lineage_manifests.task_id", "runtime_lineage_manifests.manifest_sha256"],
            name="fk_runtime_lineage_receipt_manifest"),
        sa.ForeignKeyConstraint(["task_id", "event_sequence"],
            ["audit_events.task_id", "audit_events.sequence"],
            name="fk_runtime_lineage_receipt_event"),
    )


def downgrade():
    bind = op.get_bind()
    for table_name in ("runtime_lineage_nonce_uses", "runtime_lineage_private_receipts"):
        row_count = bind.execute(sa.text(
            f"SELECT COUNT(*) FROM {table_name}")).scalar_one()
        if row_count:
            raise RuntimeError("cannot downgrade after runtime-lineage evidence was persisted")
    op.drop_table("runtime_lineage_private_receipts")
    op.drop_table("runtime_lineage_nonce_uses")
    op.drop_table("runtime_lineage_manifests")
