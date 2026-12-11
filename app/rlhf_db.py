"""SQLAlchemy 2.0 Database Layer for BlackBoxAnalyze DPO & RLHF Platform.

Supports PostgreSQL (via RLHF_DATABASE_URL / DATABASE_URL) for production LLM data
storage, with automatic zero-config SQLite fallback when PostgreSQL is unavailable.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker

from app.environment import load_project_env

BASE_DIR = Path(__file__).resolve().parent.parent
load_project_env(BASE_DIR)

DEFAULT_SQLITE_PATH = BASE_DIR / "artifacts" / "rlhf_platform" / "annotations.db"
RLHFBase = declarative_base()


class RLHFTask(RLHFBase):
    """DPO / RLHF / RLVR annotation task with CPG evidence and split metadata."""

    __tablename__ = "rlhf_tasks"

    task_id = Column(String(128), primary_key=True, index=True)
    task_type = Column(String(64), nullable=False, index=True, default="audit_reasoning")
    title = Column(String(320), nullable=False)
    rule_id = Column(String(64), nullable=False, index=True, default="SEC-SAFE")
    language = Column(String(32), nullable=False, default="python")
    source_origin = Column(String(256), nullable=False, default="manual")
    split = Column(String(32), nullable=False, index=True, default="train")
    group_key = Column(String(256), nullable=False, default="")
    messages = Column(JSON, nullable=False, default=list)
    prompt = Column(Text, nullable=False)
    context_code = Column(Text, nullable=False, default="")
    cpg_evidence = Column(JSON, nullable=False, default=dict)
    response_a = Column(Text, nullable=False)
    response_b = Column(Text, nullable=False)
    model_a = Column(String(128), nullable=False, default="Model-A")
    model_b = Column(String(128), nullable=False, default="Model-B")
    status = Column(String(32), nullable=False, index=True, default="pending")
    priority = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    annotations = relationship("RLHFAnnotation", back_populates="task", cascade="all, delete-orphan")


class RLHFAnnotation(RLHFBase):
    """Human / Verifier preference and multi-dimensional reward record."""

    __tablename__ = "rlhf_annotations"

    annotation_id = Column(String(128), primary_key=True, index=True)
    task_id = Column(String(128), ForeignKey("rlhf_tasks.task_id", ondelete="CASCADE"), nullable=False, index=True)
    annotator = Column(String(128), nullable=False, index=True, default="security-auditor")
    mode = Column(String(32), nullable=False, default="dpo_rlhf")
    preference = Column(String(32), nullable=False, index=True)
    margin = Column(Integer, nullable=False, default=2)
    chosen_text = Column(Text, nullable=False, default="")
    rejected_text = Column(Text, nullable=False, default="")
    gold_override = Column(Text, nullable=False, default="")
    reward_a = Column(Float, nullable=False, default=0.0)
    reward_b = Column(Float, nullable=False, default=0.0)
    dimensions = Column(JSON, nullable=False, default=dict)
    step_rewards = Column(JSON, nullable=False, default=dict)
    verified_rule_id = Column(String(64), nullable=False, default="")
    critique = Column(Text, nullable=False, default="")
    hallucination_flag = Column(Boolean, nullable=False, default=False)
    record_sha256 = Column(String(64), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    task = relationship("RLHFTask", back_populates="annotations")


class RLHFDatasetSnapshot(RLHFBase):
    """Immutable versioned dataset snapshot for reproducible LLM post-training."""

    __tablename__ = "rlhf_dataset_snapshots"

    snapshot_id = Column(String(128), primary_key=True, index=True)
    name = Column(String(128), nullable=False, unique=True)
    format = Column(String(64), nullable=False)
    split = Column(String(32), nullable=False, default="all")
    record_count = Column(Integer, nullable=False, default=0)
    dataset_sha256 = Column(String(64), nullable=False)
    qa_summary = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))


Index("idx_rlhf_ann_task_created", RLHFAnnotation.task_id, RLHFAnnotation.created_at)


_ENGINE_CACHE: dict[str, Engine] = {}
_ACTIVE_BACKEND: str = "sqlite"


def _resolve_database_url(db_path: Optional[Path] = None) -> tuple[str, str]:
    """Return (sqlalchemy_url, backend_label), preferring PostgreSQL when reachable."""
    if db_path is not None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path}", "sqlite"

    pg_url = os.getenv("RLHF_DATABASE_URL") or os.getenv("DATABASE_URL")
    if pg_url and pg_url.startswith("postgresql"):
        try:
            probe = create_engine(pg_url, connect_args={"connect_timeout": 2}, pool_pre_ping=True)
            with probe.connect() as conn:
                conn.execute(text("SELECT 1"))
            probe.dispose()
            return pg_url, "postgresql"
        except Exception:
            pass

    sqlite_target = Path(os.getenv("BBA_RLHF_DB_PATH") or DEFAULT_SQLITE_PATH)
    sqlite_target.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{sqlite_target}", "sqlite"


def get_engine(db_path: Optional[Path] = None) -> Engine:
    global _ACTIVE_BACKEND
    url, backend = _resolve_database_url(db_path)
    _ACTIVE_BACKEND = backend
    if url not in _ENGINE_CACHE:
        if url.startswith("sqlite"):
            engine = create_engine(url, connect_args={"check_same_thread": False}, echo=False)
        else:
            engine = create_engine(url, pool_size=10, max_overflow=20, pool_pre_ping=True, echo=False)
        RLHFBase.metadata.create_all(bind=engine)
        _ENGINE_CACHE[url] = engine
    return _ENGINE_CACHE[url]


def get_backend_info(db_path: Optional[Path] = None) -> dict[str, str]:
    engine = get_engine(db_path)
    return {
        "backend": _ACTIVE_BACKEND,
        "dialect": engine.dialect.name,
        "driver": engine.dialect.driver,
    }


@contextmanager
def db_session(db_path: Optional[Path] = None) -> Iterator[Session]:
    engine = get_engine(db_path)
    SessionCls = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = SessionCls()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
