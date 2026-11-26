"""Database-first durable research artifacts.

Revision ID: 002_research_artifacts
Revises: 001_initial_schema
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "002_research_artifacts"
down_revision: Union[str, None] = "001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "research_artifacts",
        sa.Column("artifact_id", sa.String(length=64), nullable=False),
        sa.Column("experiment_id", sa.String(length=128), nullable=False),
        sa.Column("artifact_kind", sa.String(length=64), nullable=False),
        sa.Column("artifact_path", sa.Text(), nullable=False),
        sa.Column("file_sha256", sa.String(length=64), nullable=False),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column("artifact_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("local_only", sa.Boolean(), nullable=False),
        sa.Column("promotion_blocked", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("artifact_id"),
    )
    op.create_index("ix_research_artifacts_artifact_id", "research_artifacts", ["artifact_id"], unique=False)
    op.create_index("ix_research_artifacts_experiment_id", "research_artifacts", ["experiment_id"], unique=False)
    op.create_index("ix_research_artifacts_artifact_kind", "research_artifacts", ["artifact_kind"], unique=False)
    op.create_index("ix_research_artifacts_file_sha256", "research_artifacts", ["file_sha256"], unique=False)
    op.create_index("idx_research_artifacts_experiment_kind", "research_artifacts", ["experiment_id", "artifact_kind"], unique=False)


def downgrade() -> None:
    op.drop_table("research_artifacts")
