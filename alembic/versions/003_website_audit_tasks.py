"""Website audit task/action/event foundation. No automatic activation."""
from alembic import op
from sqlalchemy import (Column, Float, ForeignKey, Integer, JSON, MetaData,
                        String, Table, UniqueConstraint)

# Frozen revision schema: later runtime metadata changes must not rewrite 003.
metadata = MetaData()
Table('audit_tasks', metadata,
    Column('id', String(36), primary_key=True),
    Column('target_origin', String(512), nullable=False),
    Column('status', String(32), nullable=False),
    Column('revision', Integer, nullable=False),
    Column('config', JSON, nullable=False),
    Column('created_at', Float, nullable=False))
Table('audit_actions', metadata,
    Column('id', String(36), primary_key=True),
    Column('task_id', String(36), ForeignKey('audit_tasks.id'), nullable=False),
    Column('idempotency_key', String(128), nullable=False),
    Column('spec', JSON, nullable=False),
    Column('spec_sha256', String(64), nullable=False),
    Column('status', String(32), nullable=False),
    Column('worker', String(128)), Column('lease_until', Float),
    UniqueConstraint('task_id', 'idempotency_key', name='uq_audit_action_idempotency'))
Table('audit_events', metadata,
    Column('task_id', String(36), ForeignKey('audit_tasks.id'), primary_key=True),
    Column('sequence', Integer, primary_key=True),
    Column('type', String(64), nullable=False),
    Column('payload', JSON, nullable=False),
    Column('created_at', Float, nullable=False))

revision = '003_website_audit_tasks'
down_revision = '002_research_artifacts'
branch_labels = None
depends_on = None

def upgrade():
    metadata.create_all(bind=op.get_bind())

def downgrade():
    metadata.drop_all(bind=op.get_bind())
