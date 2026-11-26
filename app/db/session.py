"""SQLAlchemy 2.0 Database Session and Engine Management."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, declarative_base, sessionmaker
from app.environment import load_project_env

ROOT = Path(__file__).resolve().parents[2]

# Load the same project-local configuration used by the LLM client before the
# database URL is frozen into the SQLAlchemy engine. Explicit process variables
# still take precedence over values in .env.
load_project_env(ROOT)

# Read from environment or fallback to standard docker credentials
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres_sec_2026@localhost:5432/blackbox_adversarial",
)

if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
        echo=False,
    )
else:
    engine = create_engine(
        DATABASE_URL,
        pool_size=10,
        max_overflow=20,
        pool_pre_ping=True,
        pool_recycle=3600,
        echo=False,
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db() -> Generator[Session, None, None]:
    """FastAPI/Context Dependency for providing a transactional database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Context manager for transactional scopes."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_database_health() -> Dict[str, Any]:
    """Performs a quick SELECT 1 query to verify database connectivity."""
    with engine.connect() as conn:
        result = conn.execute(text("SELECT version();")).scalar()
        db_name = conn.execute(text("SELECT current_database();")).scalar()
        return {
            "status": "healthy",
            "database": db_name,
            "version": result,
            "url": DATABASE_URL.split("@")[-1],  # hide credentials
        }
