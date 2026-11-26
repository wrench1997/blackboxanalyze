"""Durable, fail-closed binding of runtime-lineage receipts to audit task events.

This is an opt-in research adapter. It adds append-only sidecar tables to the
existing task-store metadata but does not expose receipts through public task
events or make them model context. Use the Alembic 005 migration for existing
databases; never call create_all against a user's database as a migration.
"""
from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping

from sqlalchemy import (Column, Float, ForeignKey, ForeignKeyConstraint, Integer,
    JSON, PrimaryKeyConstraint, String, Table, UniqueConstraint, insert, inspect,
    select, update)
from sqlalchemy.exc import IntegrityError
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .audit_task_store import (AuditTaskStore, TaskConflict, TaskError, events,
    metadata, task_lane_mode, tasks)
from .runtime_lineage_contract import (COVERAGE_SCHEMA, MANIFEST_SCHEMA, ORACLE_SCHEMA,
    TRACE_SCHEMA, _file_ref, digest, verify_request_token, verify_signed)
from .runtime_lineage_verifier import (_COVERAGE_KEYS, _ORACLE_KEYS, _TRACE_KEYS,
    _valid_coverage, _valid_manifest_body, _valid_oracle, _valid_trace_events)


runtime_lineage_manifests = Table("runtime_lineage_manifests", metadata,
    Column("task_id", String(36), nullable=False),
    Column("manifest_sha256", String(64), nullable=False),
    Column("manifest_id", String(36), nullable=False),
    Column("base_revision", Integer, nullable=False),
    Column("source_event_sequence", Integer, nullable=False),
    Column("dependency_event_sequence", Integer, nullable=False),
    Column("receipt", JSON, nullable=False),
    Column("created_at", Float, nullable=False),
    PrimaryKeyConstraint("task_id", "manifest_sha256",
        name="pk_runtime_lineage_manifests"),
    UniqueConstraint("task_id", "manifest_id",
        name="uq_runtime_lineage_manifest_id"),
    ForeignKeyConstraint(["task_id"], ["audit_tasks.id"],
        name="fk_runtime_lineage_manifest_task"),
    ForeignKeyConstraint(["task_id", "source_event_sequence"],
        ["audit_events.task_id", "audit_events.sequence"],
        name="fk_runtime_lineage_manifest_source_event"),
    ForeignKeyConstraint(["task_id", "dependency_event_sequence"],
        ["audit_events.task_id", "audit_events.sequence"],
        name="fk_runtime_lineage_manifest_dependency_event"),
)

runtime_lineage_nonce_uses = Table("runtime_lineage_nonce_uses", metadata,
    Column("nonce_sha256", String(64), primary_key=True),
    Column("task_id", String(36), nullable=False),
    Column("manifest_sha256", String(64), nullable=False),
    Column("token_sha256", String(64), nullable=False),
    Column("run_ref", String(36), nullable=False),
    Column("role_ref", String(36), nullable=False),
    Column("reset_ref", String(36), nullable=False),
    Column("observation_ref", String(36), nullable=False),
    Column("consumed_event_sequence", Integer, nullable=False),
    Column("consumed_at", Float, nullable=False),
    UniqueConstraint("task_id", "manifest_sha256",
        name="uq_runtime_lineage_nonce_per_manifest"),
    UniqueConstraint("observation_ref",
        name="uq_runtime_lineage_observation_ref"),
    ForeignKeyConstraint(["task_id", "manifest_sha256"],
        ["runtime_lineage_manifests.task_id", "runtime_lineage_manifests.manifest_sha256"],
        name="fk_runtime_lineage_nonce_manifest"),
    ForeignKeyConstraint(["task_id", "consumed_event_sequence"],
        ["audit_events.task_id", "audit_events.sequence"],
        name="fk_runtime_lineage_nonce_event"),
)

runtime_lineage_private_receipts = Table("runtime_lineage_private_receipts", metadata,
    Column("task_id", String(36), nullable=False),
    Column("manifest_sha256", String(64), nullable=False),
    Column("event_sequence", Integer, nullable=False),
    Column("receipt_kind", String(16), nullable=False),
    Column("receipt_sha256", String(64), nullable=False),
    Column("receipt", JSON, nullable=False),
    Column("stored_at", Float, nullable=False),
    PrimaryKeyConstraint("task_id", "event_sequence",
        name="pk_runtime_lineage_private_receipts"),
    UniqueConstraint("task_id", "manifest_sha256", "receipt_kind",
        name="uq_runtime_lineage_receipt_kind"),
    ForeignKeyConstraint(["task_id", "manifest_sha256"],
        ["runtime_lineage_manifests.task_id", "runtime_lineage_manifests.manifest_sha256"],
        name="fk_runtime_lineage_receipt_manifest"),
    ForeignKeyConstraint(["task_id", "event_sequence"],
        ["audit_events.task_id", "audit_events.sequence"],
        name="fk_runtime_lineage_receipt_event"),
)


_PROTECTED_KEYS = frozenset({
    "selection_sha256", "dependency_selection_sha256", "authorization_sha256",
    "fixture_sha256", "build_sha256", "deployment_sha256", "manifest_sha256",
    "python_runtime_sha256",
})
_RECEIPT_CONFIG = {
    "trace": (TRACE_SCHEMA, "runtime_lineage_trace", _TRACE_KEYS, 2),
    "coverage": (COVERAGE_SCHEMA, "runtime_lineage_coverage", _COVERAGE_KEYS, 3),
    "oracle": (ORACLE_SCHEMA, "runtime_lineage_oracle", _ORACLE_KEYS, 4),
}
_SCHEMA_TABLES = frozenset({
    "runtime_lineage_manifests", "runtime_lineage_nonce_uses",
    "runtime_lineage_private_receipts",
})


def _valid_uuid(value) -> bool:
    if not isinstance(value, str) or len(value) != 36:
        return False
    try:
        import uuid
        return str(uuid.UUID(value)) == value
    except (TypeError, ValueError, AttributeError):
        return False


def _valid_hash(value) -> bool:
    return (isinstance(value, str) and len(value) == 64 and
        all(char in "0123456789abcdef" for char in value))


def _protected_from_manifest(manifest: Mapping) -> dict:
    return {key: manifest[key] for key in _PROTECTED_KEYS}


def _event_binding_payload(manifest: Mapping, token: Mapping, event_type: str,
        *, token_sha256: str | None = None, receipt_sha256: str | None = None) -> dict:
    payload = _protected_from_manifest(manifest)
    payload.update({key: token[key] for key in
        ("run_ref", "role_ref", "reset_ref", "observation_ref", "nonce_sha256")})
    payload["event_type"] = event_type
    if event_type == "runtime_lineage_nonce_consumed":
        payload["manifest_id"] = manifest["manifest_id"]
        payload["token_sha256"] = token_sha256
    else:
        payload["receipt_sha256"] = receipt_sha256
    return payload


class RuntimeLineageTaskStore:
    """Atomically consume runtime request nonces and persist private receipts.

    Every consumed nonce adds a public digest-only task event and a globally
    unique nonce row in the same DB transaction. A crash after that commit burns
    the nonce; the run is incomplete and must not be automatically replayed.
    """

    def __init__(self, engine):
        self.engine = engine
        self.task_store = AuditTaskStore(engine)

    def assert_schema_ready(self) -> None:
        try:
            present = set(inspect(self.engine).get_table_names())
        except Exception:
            raise TaskError("runtime_lineage_schema_unready") from None
        if not _SCHEMA_TABLES.issubset(present):
            raise TaskError("runtime_lineage_schema_unready")

    @staticmethod
    def _lock_task(conn, task_id: str) -> dict:
        # The no-op update takes a database write lock before reading the task.
        # It serializes nonce consumption across SQLite processes; PostgreSQL
        # also acquires the task row lock. The actual revision still advances
        # only through AuditTaskStore._event's compare-and-swap update.
        changed = conn.execute(update(tasks).where(tasks.c.id == task_id).values(
            revision=tasks.c.revision))
        if changed.rowcount != 1:
            from .audit_task_store import MissingTask
            raise MissingTask("task_not_found")
        row = conn.execute(select(tasks).where(tasks.c.id == task_id)
            .with_for_update()).mappings().first()
        if row is None:
            from .audit_task_store import MissingTask
            raise MissingTask("task_not_found")
        return dict(row)

    @staticmethod
    def _task_event(conn, task_id: str, sequence: int):
        return conn.execute(select(events).where(events.c.task_id == task_id,
            events.c.sequence == sequence)).mappings().first()

    @staticmethod
    def _event_sequences(conn, task_id: str):
        return list(conn.execute(select(events.c.sequence).where(
            events.c.task_id == task_id).order_by(events.c.sequence)).scalars())

    def _validated_manifest(self, manifest_receipt: dict,
            manifest_public_keys: Mapping[str, Ed25519PublicKey]) -> dict:
        body = verify_signed(manifest_receipt, manifest_public_keys, MANIFEST_SCHEMA)
        if body is None or not _valid_manifest_body(body):
            raise TaskError("runtime_lineage_manifest_invalid")
        return body

    def register_manifest(self, manifest_receipt: dict, *,
            manifest_public_keys: Mapping[str, Ed25519PublicKey]) -> dict:
        """Persist a signed manifest only at the exact current source/dependency revision."""
        self.assert_schema_ready()
        body = self._validated_manifest(manifest_receipt, manifest_public_keys)
        task_id = body["task_id"]
        with self.engine.begin() as conn:
            task = self._lock_task(conn, task_id)
            if (task["status"] != "created" or
                    task_lane_mode(task) not in {"source_only", "joined"} or
                    task["revision"] != body["base_revision"]):
                raise TaskConflict("runtime_lineage_manifest_stale_task_revision")
            sequences = self._event_sequences(conn, task_id)
            if sequences != list(range(1, task["revision"] + 1)):
                raise TaskConflict("runtime_lineage_task_event_history_incomplete")

            source_row = self._task_event(conn, task_id, body["source_event_sequence"])
            if source_row is None or source_row["type"] != "repository_source_analysis":
                raise TaskConflict("runtime_lineage_source_event_missing")
            source_payload = source_row["payload"]
            source_binding = source_payload.get("binding") if isinstance(source_payload, dict) else None
            source_auth = source_payload.get("source_authorization") if isinstance(source_payload, dict) else None
            source_candidates = (source_payload.get("taint_paths")
                if isinstance(source_payload, dict) else None)
            matching_candidate = [row for row in source_candidates
                if isinstance(row, dict) and row.get("evidence_kind") == "ordered_cpg_path" and
                row.get("evidence_state") == "complete" and
                row.get("evidence_hash") == body["candidate_digest"]] \
                if isinstance(source_candidates, list) else []
            if (not isinstance(source_binding, dict) or
                    source_binding.get("task_id") != task_id or
                    source_binding.get("selection_sha256") != body["selection_sha256"] or
                    len(matching_candidate) != 1 or
                    not isinstance(source_auth, dict) or
                    digest(source_auth) != body["authorization_sha256"]):
                raise TaskConflict("runtime_lineage_source_or_authorization_binding_mismatch")
            latest_source = conn.execute(select(events.c.sequence, events.c.payload).where(
                events.c.task_id == task_id,
                events.c.type == "repository_source_analysis").order_by(
                    events.c.sequence.desc())).mappings().first()
            if latest_source is None or latest_source["sequence"] != body["source_event_sequence"]:
                raise TaskConflict("runtime_lineage_source_snapshot_not_latest")

            latest_dependency = conn.execute(select(events.c.sequence, events.c.payload).where(
                events.c.task_id == task_id,
                events.c.type == "repository_dependency_analysis").order_by(
                    events.c.sequence.desc())).mappings().first()
            if latest_dependency is None:
                raise TaskConflict("runtime_lineage_dependency_event_missing")
            dependency_payload = latest_dependency["payload"]
            dependency_binding = (dependency_payload.get("binding")
                if isinstance(dependency_payload, dict) else None)
            if (not isinstance(dependency_binding, dict) or
                    dependency_binding.get("task_id") != task_id or
                    dependency_binding.get("selection_sha256") !=
                        body["dependency_selection_sha256"] or
                    latest_dependency["sequence"] > body["base_revision"]):
                raise TaskConflict("runtime_lineage_dependency_snapshot_mismatch")

            existing = conn.execute(select(runtime_lineage_manifests).where(
                runtime_lineage_manifests.c.task_id == task_id,
                runtime_lineage_manifests.c.manifest_sha256 == body["manifest_sha256"]
            )).mappings().first()
            if existing is not None:
                if existing["receipt"] != manifest_receipt:
                    raise TaskConflict("runtime_lineage_manifest_payload_conflict")
                return {"manifest_sha256": body["manifest_sha256"],
                    "base_revision": body["base_revision"], "duplicate": True}

            conn.execute(insert(runtime_lineage_manifests).values(
                task_id=task_id, manifest_sha256=body["manifest_sha256"],
                manifest_id=body["manifest_id"], base_revision=body["base_revision"],
                source_event_sequence=body["source_event_sequence"],
                dependency_event_sequence=latest_dependency["sequence"],
                receipt=manifest_receipt, created_at=time.time()))
        return {"manifest_sha256": body["manifest_sha256"],
            "base_revision": body["base_revision"], "duplicate": False}

    def consume_request_token(self, token: str, *,
            correlation_public_keys: Mapping[str, Ed25519PublicKey],
            manifest_public_keys: Mapping[str, Ed25519PublicKey], now: int | None = None) -> dict:
        """Atomically burn a signed request nonce and append its task event."""
        self.assert_schema_ready()
        try:
            binding = verify_request_token(token, correlation_public_keys, now=now)
        except (TypeError, ValueError):
            raise TaskError("runtime_lineage_request_token_invalid") from None
        token_sha256 = hashlib.sha256(token.encode("ascii")).hexdigest()
        try:
            with self.engine.begin() as conn:
                task = self._lock_task(conn, binding["task_id"])
                used = conn.execute(select(runtime_lineage_nonce_uses.c.nonce_sha256).where(
                    runtime_lineage_nonce_uses.c.nonce_sha256 == binding["nonce_sha256"]
                )).first()
                if used is not None:
                    raise TaskConflict("runtime_lineage_nonce_replay")
                manifest_row = conn.execute(select(runtime_lineage_manifests).where(
                    runtime_lineage_manifests.c.task_id == binding["task_id"],
                    runtime_lineage_manifests.c.manifest_sha256 == binding["manifest_sha256"]
                )).mappings().first()
                if manifest_row is None:
                    raise TaskConflict("runtime_lineage_manifest_not_registered")
                manifest_receipt = manifest_row["receipt"]
                manifest = self._validated_manifest(manifest_receipt, manifest_public_keys)
                identity_fields = (
                    "task_id", "base_revision", "selection_sha256", "dependency_selection_sha256",
                    "manifest_sha256", "python_runtime_sha256", "fixture_sha256", "build_sha256",
                    "deployment_sha256", "authorization_sha256",
                )
                if (not all(binding.get(key) == manifest.get(key) for key in identity_fields) or
                        task["revision"] != manifest["base_revision"] or
                        manifest_row["manifest_id"] != manifest["manifest_id"] or
                        task["status"] != "created"):
                    raise TaskConflict("runtime_lineage_nonce_task_or_manifest_stale")
                payload = _event_binding_payload(manifest, binding,
                    "runtime_lineage_nonce_consumed", token_sha256=token_sha256)
                event_sequence = task["revision"] + 1
                self.task_store._event(conn, task, "runtime_lineage_nonce_consumed", payload)
                conn.execute(insert(runtime_lineage_nonce_uses).values(
                    nonce_sha256=binding["nonce_sha256"], task_id=binding["task_id"],
                    manifest_sha256=binding["manifest_sha256"], token_sha256=token_sha256,
                    run_ref=binding["run_ref"], role_ref=binding["role_ref"],
                    reset_ref=binding["reset_ref"], observation_ref=binding["observation_ref"],
                    consumed_event_sequence=event_sequence, consumed_at=time.time()))
        except IntegrityError:
            with self.engine.connect() as conn:
                replay = conn.execute(select(runtime_lineage_nonce_uses.c.nonce_sha256).where(
                    runtime_lineage_nonce_uses.c.nonce_sha256 == binding["nonce_sha256"]
                )).first()
            if replay is not None:
                raise TaskConflict("runtime_lineage_nonce_replay") from None
            raise TaskConflict("runtime_lineage_nonce_store_conflict") from None
        return {"consumed": True, "task_id": binding["task_id"],
            "manifest_sha256": binding["manifest_sha256"],
            "nonce_sha256": binding["nonce_sha256"],
            "event_sequence": event_sequence, "token_sha256": token_sha256}

    def append_receipt(self, receipt: dict, *, receipt_kind: str,
            public_keys: Mapping[str, Ed25519PublicKey],
            manifest_public_keys: Mapping[str, Ed25519PublicKey]) -> dict:
        """Append one signed receipt and its private body in one task-store transaction."""
        self.assert_schema_ready()
        config = _RECEIPT_CONFIG.get(receipt_kind)
        if config is None:
            raise TaskError("runtime_lineage_receipt_kind_invalid")
        schema, event_type, body_keys, offset = config
        body = verify_signed(receipt, public_keys, schema)
        if body is None or set(body) != body_keys:
            raise TaskError("runtime_lineage_receipt_signature_or_schema_invalid")
        if ((body.get("signer_key_id") is not None and
                receipt.get("signer_key_id") != body.get("signer_key_id")) or
                type(body.get("event_sequence")) is not int or
                body.get("event_revision") != body.get("event_sequence") or
                body.get("event_type") != event_type):
            raise TaskError("runtime_lineage_receipt_event_contract_invalid")
        task_id = body.get("task_id")
        manifest_sha256 = body.get("manifest_sha256")
        if not isinstance(task_id, str) or not _valid_hash(manifest_sha256):
            raise TaskError("runtime_lineage_receipt_binding_invalid")

        with self.engine.begin() as conn:
            task = self._lock_task(conn, task_id)
            manifest_row = conn.execute(select(runtime_lineage_manifests).where(
                runtime_lineage_manifests.c.task_id == task_id,
                runtime_lineage_manifests.c.manifest_sha256 == manifest_sha256
            )).mappings().first()
            if manifest_row is None:
                raise TaskConflict("runtime_lineage_manifest_not_registered")
            manifest_receipt = manifest_row["receipt"]
            manifest = verify_signed(manifest_receipt, manifest_public_keys, MANIFEST_SCHEMA)
            if manifest is None or not _valid_manifest_body(manifest):
                raise TaskConflict("runtime_lineage_manifest_signature_invalid")
            nonce = conn.execute(select(runtime_lineage_nonce_uses).where(
                runtime_lineage_nonce_uses.c.task_id == task_id,
                runtime_lineage_nonce_uses.c.manifest_sha256 == manifest_sha256
            )).mappings().first()
            if nonce is None:
                raise TaskConflict("runtime_lineage_nonce_not_consumed")
            identity_fields = (
                "task_id", "base_revision", "selection_sha256", "dependency_selection_sha256",
                "manifest_sha256", "python_runtime_sha256", "fixture_sha256", "build_sha256",
                "deployment_sha256", "authorization_sha256",
            )
            run_fields = ("run_ref", "role_ref", "reset_ref", "observation_ref", "nonce_sha256")
            if (not all(body.get(key) == manifest.get(key) for key in identity_fields) or
                    not all(body.get(key) == nonce.get(key) for key in run_fields) or
                    body["event_sequence"] != manifest["base_revision"] + offset or
                    task["revision"] != body["event_sequence"] - 1):
                raise TaskConflict("runtime_lineage_receipt_task_or_sequence_stale")

            trace_row = None
            coverage_row = None
            if receipt_kind in {"coverage", "oracle"}:
                trace_row = conn.execute(select(runtime_lineage_private_receipts).where(
                    runtime_lineage_private_receipts.c.task_id == task_id,
                    runtime_lineage_private_receipts.c.manifest_sha256 == manifest_sha256,
                    runtime_lineage_private_receipts.c.receipt_kind == "trace"
                )).mappings().first()
                if trace_row is None:
                    raise TaskConflict("runtime_lineage_trace_receipt_missing")
            if receipt_kind == "oracle":
                coverage_row = conn.execute(select(runtime_lineage_private_receipts).where(
                    runtime_lineage_private_receipts.c.task_id == task_id,
                    runtime_lineage_private_receipts.c.manifest_sha256 == manifest_sha256,
                    runtime_lineage_private_receipts.c.receipt_kind == "coverage"
                )).mappings().first()
                if coverage_row is None:
                    raise TaskConflict("runtime_lineage_coverage_receipt_missing")
            if receipt_kind == "trace":
                if (not _valid_trace_events(body, manifest) or
                        body.get("correlation_token_sha256") != nonce["token_sha256"]):
                    raise TaskConflict("runtime_lineage_trace_receipt_invalid")
            elif receipt_kind == "coverage":
                if (not _valid_coverage(body, manifest, trace_row["receipt"],
                        trace_row["receipt"]["body"])):
                    raise TaskConflict("runtime_lineage_coverage_receipt_invalid")
            elif receipt_kind == "oracle":
                trace_receipt = trace_row["receipt"]
                coverage_receipt = coverage_row["receipt"]
                if (not _valid_oracle(body, receipt) or
                        body.get("trace_receipt_sha256") != digest(trace_receipt) or
                        body.get("coverage_receipt_sha256") != digest(coverage_receipt)):
                    raise TaskConflict("runtime_lineage_oracle_receipt_invalid")

            receipt_sha256 = digest(receipt)
            payload = _event_binding_payload(manifest, body, event_type,
                receipt_sha256=receipt_sha256)
            self.task_store._event(conn, task, event_type, payload)
            conn.execute(insert(runtime_lineage_private_receipts).values(
                task_id=task_id, manifest_sha256=manifest_sha256,
                event_sequence=body["event_sequence"], receipt_kind=receipt_kind,
                receipt_sha256=receipt_sha256, receipt=receipt, stored_at=time.time()))
        return {"stored": True, "receipt_kind": receipt_kind,
            "event_sequence": body["event_sequence"], "receipt_sha256": receipt_sha256}

    def load_verification_bundle(self, task_id: str, manifest_sha256: str) -> dict:
        """Read persisted receipts and public event digests without mutating task state."""
        self.assert_schema_ready()
        if not _valid_uuid(task_id) or not _valid_hash(manifest_sha256):
            raise TaskError("runtime_lineage_bundle_lookup_invalid")
        with self.engine.connect() as conn:
            task_row = conn.execute(select(tasks).where(tasks.c.id == task_id)).mappings().first()
            manifest_row = conn.execute(select(runtime_lineage_manifests).where(
                runtime_lineage_manifests.c.task_id == task_id,
                runtime_lineage_manifests.c.manifest_sha256 == manifest_sha256
            )).mappings().first()
            if task_row is None or manifest_row is None:
                raise TaskError("runtime_lineage_bundle_not_found")
            manifest_receipt = manifest_row["receipt"]
            manifest = manifest_receipt.get("body") if isinstance(manifest_receipt, dict) else {}
            base_revision = manifest.get("base_revision") if isinstance(manifest, dict) else None
            current_revision = task_row["revision"]
            source_row = self._task_event(conn, task_id, manifest_row["source_event_sequence"])
            dependency_row = self._task_event(conn, task_id, manifest_row["dependency_event_sequence"])
            source_payload = source_row["payload"] if source_row is not None else None
            dependency_payload = dependency_row["payload"] if dependency_row is not None else None
            source_binding = source_payload.get("binding") if isinstance(source_payload, dict) else None
            source_auth = source_payload.get("source_authorization") if isinstance(source_payload, dict) else None
            source_candidates = (source_payload.get("taint_paths")
                if isinstance(source_payload, dict) else None)
            dependency_binding = (dependency_payload.get("binding")
                if isinstance(dependency_payload, dict) else None)
            store_checks = {
                "manifest_record_matches": (manifest_row["manifest_sha256"] == manifest_sha256 and
                    isinstance(manifest, dict) and manifest.get("manifest_sha256") == manifest_sha256 and
                    manifest_row["manifest_id"] == manifest.get("manifest_id") and
                    manifest_row["base_revision"] == base_revision),
                "source_event_matches": (source_row is not None and
                    source_row["type"] == "repository_source_analysis" and
                    isinstance(source_binding, dict) and
                    source_binding.get("selection_sha256") == manifest.get("selection_sha256") and
                    isinstance(source_auth, dict) and
                    digest(source_auth) == manifest.get("authorization_sha256") and
                    isinstance(source_candidates, list) and sum(
                        isinstance(row, dict) and row.get("evidence_kind") == "ordered_cpg_path" and
                        row.get("evidence_state") == "complete" and
                        row.get("evidence_hash") == manifest.get("candidate_digest")
                        for row in source_candidates) == 1),
                "dependency_event_matches": (dependency_row is not None and
                    dependency_row["type"] == "repository_dependency_analysis" and
                    isinstance(dependency_binding, dict) and
                    dependency_binding.get("selection_sha256") ==
                        manifest.get("dependency_selection_sha256")),
            }
            latest_source = conn.execute(select(events.c.sequence).where(
                events.c.task_id == task_id,
                events.c.type == "repository_source_analysis").order_by(
                    events.c.sequence.desc())).scalar()
            latest_dependency = conn.execute(select(events.c.sequence).where(
                events.c.task_id == task_id,
                events.c.type == "repository_dependency_analysis").order_by(
                    events.c.sequence.desc())).scalar()
            store_checks["latest_source_and_dependency_events_match"] = bool(
                latest_source == manifest_row["source_event_sequence"] and
                latest_dependency == manifest_row["dependency_event_sequence"])
            source_file_refs = {}
            if isinstance(source_binding, dict) and isinstance(source_binding.get("files"), list):
                for source_file in source_binding["files"]:
                    if (isinstance(source_file, dict) and
                            isinstance(source_file.get("path"), str) and
                            _valid_hash(source_file.get("sha256"))):
                        ref = _file_ref(task_id, manifest.get("selection_sha256"),
                            source_file["path"], source_file["sha256"])
                        source_file_refs[ref] = source_file["sha256"]
            manifest_files = manifest.get("file_bindings") if isinstance(manifest, dict) else None
            store_checks["manifest_file_hashes_match_task_source_event"] = bool(
                isinstance(manifest_files, list) and manifest_files and
                all(isinstance(row, dict) and
                    source_file_refs.get(row.get("file_ref")) == row.get("file_sha256")
                    for row in manifest_files))
            nonce = conn.execute(select(runtime_lineage_nonce_uses).where(
                runtime_lineage_nonce_uses.c.task_id == task_id,
                runtime_lineage_nonce_uses.c.manifest_sha256 == manifest_sha256
            )).mappings().first()
            nonce_event = (self._task_event(conn, task_id, nonce["consumed_event_sequence"])
                if nonce is not None else None)
            nonce_payload = nonce_event["payload"] if nonce_event is not None else None
            store_checks["nonce_event_matches"] = bool(nonce is not None and nonce_event is not None and
                nonce_event["type"] == "runtime_lineage_nonce_consumed" and
                isinstance(nonce_payload, dict) and
                nonce_payload.get("nonce_sha256") == nonce["nonce_sha256"] and
                nonce_payload.get("token_sha256") == nonce["token_sha256"] and
                nonce_payload.get("manifest_id") == manifest_row["manifest_id"] and
                nonce_payload.get("manifest_sha256") == manifest_sha256 and
                nonce_payload.get("event_type") == nonce_event["type"])

            receipt_rows = conn.execute(select(runtime_lineage_private_receipts).where(
                runtime_lineage_private_receipts.c.task_id == task_id,
                runtime_lineage_private_receipts.c.manifest_sha256 == manifest_sha256
            ).order_by(runtime_lineage_private_receipts.c.event_sequence)).mappings().all()
            receipts = {row["receipt_kind"]: row["receipt"] for row in receipt_rows}
            receipt_links_ok = True
            for row in receipt_rows:
                event_row = self._task_event(conn, task_id, row["event_sequence"])
                event_payload = event_row["payload"] if event_row is not None else None
                if (event_row is None or not isinstance(event_payload, dict) or
                        event_payload.get("receipt_sha256") != row["receipt_sha256"] or
                        digest(row["receipt"]) != row["receipt_sha256"] or
                        event_row["type"] != f"runtime_lineage_{row['receipt_kind']}"):
                    receipt_links_ok = False
            store_checks["private_receipts_match_public_digests"] = receipt_links_ok
            stored_event_rows = [dict(row) for row in conn.execute(select(events).where(
                events.c.task_id == task_id, events.c.sequence > base_revision,
                events.c.sequence <= current_revision).order_by(events.c.sequence)).mappings()]
            # audit_events stores sequence, not a duplicate revision column;
            # AuditTaskStore._event advances the task revision to that exact
            # sequence in the same transaction. Project that invariant into
            # the verifier's explicit revision contract.
            event_rows = [{"task_id": row["task_id"], "sequence": row["sequence"],
                "revision": row["sequence"], "type": row["type"],
                "payload": row["payload"]} for row in stored_event_rows]
        current_protected = _protected_from_manifest(manifest) if isinstance(manifest, dict) else {}
        if isinstance(source_binding, dict):
            current_protected["selection_sha256"] = source_binding.get("selection_sha256")
        if isinstance(dependency_binding, dict):
            current_protected["dependency_selection_sha256"] = dependency_binding.get("selection_sha256")
        if isinstance(source_auth, dict):
            current_protected["authorization_sha256"] = digest(source_auth)
        current_protected["manifest_sha256"] = manifest_row["manifest_sha256"]
        return {
            "manifest_receipt": manifest_receipt,
            "trace_receipt": receipts.get("trace"),
            "coverage_receipt": receipts.get("coverage"),
            "oracle_receipt": receipts.get("oracle"),
            "event_rows": event_rows,
            "current_revision": current_revision,
            "current_protected": current_protected,
            "store_checks": store_checks,
            "freshness_gaps": [
                "current_authorization_liveness_not_attested",
                "current_fixture_build_deployment_not_independently_attested",
            ],
        }


__all__ = [
    "RuntimeLineageTaskStore", "runtime_lineage_manifests",
    "runtime_lineage_nonce_uses", "runtime_lineage_private_receipts",
]
