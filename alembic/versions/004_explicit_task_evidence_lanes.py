"""Add explicit source, website, and joined task lanes.

This migration is intentionally manual. Source-only tasks have no website
origin, so the existing origin column must become nullable. Existing tasks are
classified as joined to preserve their historical mixed-evidence behavior.
"""
from alembic import op
import sqlalchemy as sa


revision = '004_explicit_task_evidence_lanes'
down_revision = '003_website_audit_tasks'
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table('audit_tasks') as batch:
        batch.add_column(sa.Column('lane_mode', sa.String(32), nullable=False,
            server_default='joined'))
        batch.alter_column('target_origin', existing_type=sa.String(512), nullable=True)


def downgrade():
    bind = op.get_bind()
    null_origins = bind.execute(sa.text(
        "SELECT COUNT(*) FROM audit_tasks WHERE target_origin IS NULL")).scalar_one()
    if null_origins:
        raise RuntimeError('cannot downgrade while source-only tasks without target_origin exist')
    with op.batch_alter_table('audit_tasks') as batch:
        batch.drop_column('lane_mode')
        batch.alter_column('target_origin', existing_type=sa.String(512), nullable=False)
