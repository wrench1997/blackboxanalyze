"""Database-first persistence for research JSON artifacts.

The research lane must survive process restarts without silently degrading to
file-only storage.  ``persist_json_then_write`` therefore commits a bounded,
hash-bound artifact to the local Docker PostgreSQL database first and writes a
workspace JSON copy only after the commit succeeds.  No network, package code,
browser or target is involved in this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

from app.db.models import ResearchArtifact
from app.db.session import ROOT, SessionLocal


RESEARCH_ARTIFACT_SCHEMA = "research-artifact-v1"
MAX_ARTIFACT_BYTES = 32 * 1024 * 1024

# These are exact data-bearing keys, not broad substring filters.  For
# example, ``payload_catalog_promotion_allowed`` remains a safe bounded flag,
# while a literal request/payload body is never copied to PostgreSQL.
FORBIDDEN_RESEARCH_KEYS = frozenset(
    {
        "raw_body",
        "raw_response_body",
        "response_body",
        "body_preview",
        "request_body",
        "raw_payload",
        "payload",
        "payload_text",
        "payload_sample",
        "password",
        "passwd",
        "secret",
        "authorization",
        "cookie",
        "session_cookie",
        "credential",
        "credentials",
        "access_token",
        "refresh_token",
    }
)


class ResearchPersistenceError(RuntimeError):
    """Raised when a research artifact cannot be durably committed."""


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _serialized_json(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _walk_keys(value: Any, path: str = ""):
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}" if path else key_text
            yield child_path, key_text.casefold()
            yield from _walk_keys(child, child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_keys(child, f"{path}[{index}]")


def validate_research_payload(payload: Mapping[str, Any]) -> None:
    """Validate the non-secret, local-only storage contract before DB access."""

    if not isinstance(payload, dict):
        raise ResearchPersistenceError("research artifact must be a JSON object")
    # The frontend contract uses the same names as the storage deny-list to
    # make the UI privacy boundary explicit.  A literal ``false`` declaration
    # under that one contract path is metadata, not sensitive material.  Keep
    # every other occurrence (and any non-false value) forbidden.
    frontend_privacy = payload.get("frontend_contract", {}).get("privacy", {})
    if not isinstance(frontend_privacy, dict):
        frontend_privacy = {}
    forbidden = []
    for path, key in _walk_keys(payload):
        if key not in FORBIDDEN_RESEARCH_KEYS:
            continue
        if (
            path.startswith("frontend_contract.privacy.")
            and key in frontend_privacy
            and frontend_privacy.get(key) is False
        ):
            continue
        forbidden.append(f"{path} ({key})")
    forbidden.sort()
    if forbidden:
        raise ResearchPersistenceError("research artifact contains forbidden fields: " + ", ".join(forbidden))
    if payload.get("local_only") is False:
        raise ResearchPersistenceError("research artifact requires local_only=true")
    runtime_policy = payload.get("runtime_policy")
    if isinstance(runtime_policy, dict) and runtime_policy.get("external_target_access") is True:
        raise ResearchPersistenceError("research artifact cannot record external target access as allowed")
    promotion = payload.get("promotion")
    if isinstance(promotion, dict):
        for key, value in promotion.items():
            if str(key).endswith("_allowed") and value is True:
                raise ResearchPersistenceError(f"research artifact promotion flag must remain false: {key}")
    if len(_canonical(payload).encode("utf-8")) > MAX_ARTIFACT_BYTES:
        raise ResearchPersistenceError("research artifact exceeds bounded JSON capacity")


def _relative_workspace_path(path: Path, workspace_root: Path) -> str:
    resolved_root = Path(workspace_root).resolve()
    resolved_path = Path(path).resolve()
    try:
        return str(resolved_path.relative_to(resolved_root)).replace("\\", "/")
    except ValueError as exc:
        raise ResearchPersistenceError("research artifact path must stay inside workspace") from exc


class ResearchArtifactStore:
    """Small DB adapter with no file-only fallback."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], Any] = SessionLocal,
        workspace_root: Path = ROOT,
    ) -> None:
        self.session_factory = session_factory
        self.workspace_root = Path(workspace_root).resolve()

    def persist_json(
        self,
        path: Path,
        payload: Mapping[str, Any],
        *,
        experiment_id: str,
        artifact_kind: str,
        serialized: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        if not str(experiment_id).strip():
            raise ResearchPersistenceError("experiment_id is required")
        if not str(artifact_kind).strip():
            raise ResearchPersistenceError("artifact_kind is required")
        validate_research_payload(payload)
        artifact_path = _relative_workspace_path(Path(path), self.workspace_root)
        encoded = serialized if serialized is not None else _serialized_json(payload)
        if len(encoded) > MAX_ARTIFACT_BYTES:
            raise ResearchPersistenceError("serialized research artifact exceeds bounded capacity")
        file_sha256 = _sha256(encoded)
        content_sha256 = _sha256(_canonical(payload).encode("utf-8"))
        artifact_id = _sha256(
            f"{RESEARCH_ARTIFACT_SCHEMA}\0{experiment_id}\0{artifact_kind}\0{artifact_path}\0{file_sha256}".encode("utf-8")
        )
        session = None
        try:
            session = self.session_factory()
            existing = session.get(ResearchArtifact, artifact_id)
            if existing is None:
                session.add(
                    ResearchArtifact(
                        artifact_id=artifact_id,
                        experiment_id=str(experiment_id),
                        artifact_kind=str(artifact_kind),
                        artifact_path=artifact_path,
                        file_sha256=file_sha256,
                        content_sha256=content_sha256,
                        artifact_json=dict(payload),
                        local_only=True,
                        promotion_blocked=True,
                    )
                )
            else:
                if existing.file_sha256 != file_sha256 or existing.content_sha256 != content_sha256:
                    raise ResearchPersistenceError("artifact hash collision or mutable artifact id detected")
            session.commit()
        except ResearchPersistenceError:
            if session is not None:
                session.rollback()
            raise
        except Exception as exc:
            if session is not None:
                try:
                    session.rollback()
                except Exception:
                    pass
            raise ResearchPersistenceError(f"PostgreSQL research persistence failed: {exc}") from exc
        finally:
            if session is not None:
                session.close()
        return {
            "schema_version": RESEARCH_ARTIFACT_SCHEMA,
            "artifact_id": artifact_id,
            "experiment_id": str(experiment_id),
            "artifact_kind": str(artifact_kind),
            "artifact_path": artifact_path,
            "file_sha256": file_sha256,
            "content_sha256": content_sha256,
            "database_first": True,
            "file_fallback": False,
        }


def _atomic_write(path: Path, data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, target)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def persist_json_then_write(
    path: Path,
    payload: Mapping[str, Any],
    *,
    experiment_id: str,
    artifact_kind: str,
    session_factory: Callable[[], Any] = SessionLocal,
    workspace_root: Path = ROOT,
) -> Dict[str, Any]:
    """Commit to PostgreSQL, then atomically publish the JSON file.

    The ordering is intentional: if PostgreSQL is unavailable or the payload
    violates the storage contract, the target file is left untouched.
    """

    encoded = _serialized_json(payload)
    result = ResearchArtifactStore(
        session_factory=session_factory,
        workspace_root=workspace_root,
    ).persist_json(
        Path(path),
        payload,
        experiment_id=experiment_id,
        artifact_kind=artifact_kind,
        serialized=encoded,
    )
    _atomic_write(Path(path), encoded)
    result["file_written"] = True
    return result


def persist_existing_json(
    path: Path,
    *,
    experiment_id: str,
    artifact_kind: str,
    session_factory: Callable[[], Any] = SessionLocal,
    workspace_root: Path = ROOT,
) -> Dict[str, Any]:
    """Backfill an already-written JSON artifact without rewriting it."""

    target = Path(path)
    if not target.exists():
        raise ResearchPersistenceError(f"research artifact file not found: {target}")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise ResearchPersistenceError(f"research artifact is not valid JSON: {target}") from exc
    return ResearchArtifactStore(
        session_factory=session_factory,
        workspace_root=workspace_root,
    ).persist_json(
        target,
        payload,
        experiment_id=experiment_id,
        artifact_kind=artifact_kind,
        serialized=target.read_bytes(),
    )


__all__ = [
    "FORBIDDEN_RESEARCH_KEYS",
    "MAX_ARTIFACT_BYTES",
    "RESEARCH_ARTIFACT_SCHEMA",
    "ResearchArtifactStore",
    "ResearchPersistenceError",
    "persist_existing_json",
    "persist_json_then_write",
    "validate_research_payload",
]
