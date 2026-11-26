"""Read-only child-process verifier for persisted runtime-lineage receipts.

The worker receives public keys only and reads its bundle from a SQLite file in
query-only mode. This is process isolation for local fixture evaluation, not an
independent OS account, host, signer, or operator trust domain.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from sqlalchemy import create_engine, event

from .audit_task_store import TaskError
from .runtime_lineage_contract import canonical_json, python_runtime_sha256
from .runtime_lineage_task_store import RuntimeLineageTaskStore
from .runtime_lineage_verifier import verify_runtime_lineage


REQUEST_SCHEMA = "bba-runtime-lineage-child-verifier-request-v1"
RESULT_SCHEMA = "bba-runtime-lineage-child-verifier-result-v1"
MAX_REQUEST_BYTES = 256 * 1024
MAX_RESULT_BYTES = 2 * 1024 * 1024
PUBLIC_KEY_KINDS = ("manifest", "runtime", "coverage", "oracle")


def _decode_key_rings(value: object) -> dict[str, dict[str, Ed25519PublicKey]]:
    if not isinstance(value, dict) or set(value) != set(PUBLIC_KEY_KINDS):
        raise ValueError("public_key_rings_invalid")
    result = {}
    for kind in PUBLIC_KEY_KINDS:
        ring = value[kind]
        if not isinstance(ring, dict) or not ring or len(ring) > 32:
            raise ValueError("public_key_ring_invalid")
        decoded = {}
        for key_id, encoded in ring.items():
            if (not isinstance(key_id, str) or not key_id or len(key_id) > 64 or
                    not isinstance(encoded, str) or len(encoded) > 128):
                raise ValueError("public_key_entry_invalid")
            try:
                raw = base64.b64decode(encoded, validate=True)
                if len(raw) != 32:
                    raise ValueError
                decoded[key_id] = Ed25519PublicKey.from_public_bytes(raw)
            except (ValueError, TypeError):
                raise ValueError("public_key_entry_invalid") from None
        result[kind] = decoded
    return result


def _verify_request(request: object) -> dict:
    expected = {"schema", "database_path", "task_id", "manifest_sha256", "public_keys"}
    if (not isinstance(request, dict) or set(request) != expected or
            request.get("schema") != REQUEST_SCHEMA or
            not isinstance(request.get("database_path"), str) or
            not isinstance(request.get("task_id"), str) or
            not isinstance(request.get("manifest_sha256"), str)):
        raise ValueError("verifier_request_invalid")
    database_path = Path(request["database_path"]).resolve(strict=True)
    if not database_path.is_file():
        raise ValueError("verifier_database_not_found")
    rings = _decode_key_rings(request["public_keys"])

    # Open SQLite without creating a missing file, then enforce query-only on
    # every pooled connection. No task-store API is allowed to mutate here.
    uri = "file:" + database_path.as_posix() + "?mode=ro"
    raw_connection = sqlite3.connect(uri, uri=True, timeout=10,
        check_same_thread=False)
    raw_connection.execute("PRAGMA query_only=ON")
    if raw_connection.execute("PRAGMA query_only").fetchone() != (1,):
        raw_connection.close()
        raise ValueError("verifier_database_not_read_only")
    engine = create_engine("sqlite://", creator=lambda: raw_connection,
        pool_pre_ping=False)
    try:
        store = RuntimeLineageTaskStore(engine)
        bundle = store.load_verification_bundle(request["task_id"],
            request["manifest_sha256"])
        report = verify_runtime_lineage(
            manifest_receipt=bundle["manifest_receipt"],
            trace_receipt=bundle["trace_receipt"],
            coverage_receipt=bundle["coverage_receipt"],
            oracle_receipt=bundle["oracle_receipt"],
            manifest_public_keys=rings["manifest"],
            runtime_public_keys=rings["runtime"],
            coverage_public_keys=rings["coverage"],
            oracle_public_keys=rings["oracle"],
            current_revision=bundle["current_revision"],
            event_rows=bundle["event_rows"],
            current_protected=bundle["current_protected"])
        checks = bundle["store_checks"]
        coordinate_state = report.get("state", "incomplete")
        report["coordinate_observation_state"] = coordinate_state
        if not all(value is True for value in checks.values()):
            report.update(state="incomplete", reason="task_store_binding_incomplete",
                task_store_binding_checks=checks)
        else:
            report["task_store_binding_checks"] = checks
            report["task_store_binding"] = "persisted_sidecar_and_append_only_task_events"
        runtime_matches = (bundle["manifest_receipt"].get("body", {}).get(
            "python_runtime_sha256") == python_runtime_sha256())
        report["verifier_python_runtime_matches_manifest"] = runtime_matches
        report["task_event_snapshot_freshness"] = "verified" if all(
            value is True for value in checks.values()) else "incomplete"
        freshness_gaps = list(bundle["freshness_gaps"])
        if not runtime_matches:
            freshness_gaps.append("verifier_python_runtime_mismatch")
        report["freshness_status"] = "incomplete" if freshness_gaps else "verified"
        report["freshness_gaps"] = freshness_gaps
        if freshness_gaps and coordinate_state in {"matched_coordinates", "partial_coordinates"}:
            report.update(state="incomplete",
                reason="current_external_state_attestation_missing")
        report["verifier_trust_domain_independent"] = False
        report["verifier_process_scope"] = "separate_child_process_same_host_same_os_account"
        report["sidecar_confidentiality_scope"] = "same_database_api_projection_only"
        report["os_level_read_isolation"] = False
        return {"schema": RESULT_SCHEMA, "process_id": os.getpid(),
            "parent_process_id": os.getppid(), "private_key_material_received": False,
            "database_connection_query_only": True,
            "sqlite_open_mode": "read_only_uri",
            "os_level_read_isolation": False, "report": report}
    finally:
        engine.dispose()


def _invalid_result(reason: str) -> dict:
    return {"schema": RESULT_SCHEMA, "process_id": os.getpid(),
        "parent_process_id": os.getppid(), "private_key_material_received": False,
        "database_connection_query_only": False,
        "sqlite_open_mode": "unverified",
        "os_level_read_isolation": False,
        "report": {"schema": "bba-runtime-lineage-evidence-v3", "state": "incomplete",
            "reason": reason, "finding_authority": False, "model_context_allowed": False,
            "accuracy_evaluated": False, "promotion_allowed": False,
            "value_continuity": "not_established",
            "verifier_trust_domain_independent": False}}


def _child_main() -> int:
    raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
    if len(raw) > MAX_REQUEST_BYTES:
        result = _invalid_result("verifier_request_too_large")
    else:
        try:
            request = json.loads(raw.decode("ascii"))
            if canonical_json(request) != raw:
                raise ValueError("verifier_request_not_canonical")
            result = _verify_request(request)
        except (TaskError, OSError, RuntimeError, TypeError, ValueError,
                sqlite3.Error) as error:
            reason = str(error) if str(error).startswith("runtime_lineage_") else \
                "verifier_process_input_or_store_invalid"
            result = _invalid_result(reason)
    output = canonical_json(result)
    if len(output) > MAX_RESULT_BYTES:
        output = canonical_json(_invalid_result("verifier_result_too_large"))
    sys.stdout.buffer.write(output)
    sys.stdout.buffer.flush()
    return 0


def _serialize_public_keys(rings: dict) -> dict:
    result = {}
    for kind in PUBLIC_KEY_KINDS:
        result[kind] = {}
        for key_id, key in rings[kind].items():
            from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
            raw = key.public_bytes(Encoding.Raw, PublicFormat.Raw)
            result[kind][key_id] = base64.b64encode(raw).decode("ascii")
    return result


def verify_persisted_in_child(*, engine, task_id: str, manifest_sha256: str,
        manifest_public_keys: dict, runtime_public_keys: dict,
        coverage_public_keys: dict, oracle_public_keys: dict,
        timeout_seconds: float = 20) -> dict:
    """Start a fresh read-only verifier process for one persisted SQLite run."""
    if engine.dialect.name != "sqlite" or engine.url.database in {None, ":memory:"}:
        return {"state": "incomplete", "reason": "child_verifier_requires_file_backed_sqlite",
            "finding_authority": False, "model_context_allowed": False,
            "accuracy_evaluated": False, "promotion_allowed": False,
            "value_continuity": "not_established"}
    database_path = Path(engine.url.database).resolve()
    if not database_path.is_file():
        return {"state": "incomplete", "reason": "child_verifier_database_missing",
            "finding_authority": False, "model_context_allowed": False,
            "accuracy_evaluated": False, "promotion_allowed": False,
            "value_continuity": "not_established"}
    request = {"schema": REQUEST_SCHEMA, "database_path": str(database_path),
        "task_id": task_id, "manifest_sha256": manifest_sha256,
        "public_keys": _serialize_public_keys({
            "manifest": manifest_public_keys, "runtime": runtime_public_keys,
            "coverage": coverage_public_keys, "oracle": oracle_public_keys})}
    env = {key: os.environ[key] for key in (
        "PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT") if key in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    repo_root = Path(__file__).resolve().parents[1]
    venv_site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    python_path = [str(repo_root)]
    if venv_site_packages.is_dir():
        python_path.insert(0, str(venv_site_packages))
    env["PYTHONPATH"] = os.pathsep.join(python_path)
    # On Windows, a venv's Scripts/python.exe can be a redirect launcher whose
    # PID is not the interpreter that runs the module. Launch the base runtime
    # directly and place the venv site-packages on PYTHONPATH so Popen.pid is
    # the actual verifier OS process PID.
    verifier_executable = getattr(sys, "_base_executable", sys.executable)
    try:
        process = subprocess.Popen([verifier_executable, "-m",
            "app.runtime_lineage_verifier_worker"], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=str(repo_root), env=env)
        try:
            stdout, _stderr = process.communicate(input=canonical_json(request),
                timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            return {"state": "incomplete", "reason": "child_verifier_unavailable_or_timeout",
                "finding_authority": False, "model_context_allowed": False,
                "accuracy_evaluated": False, "promotion_allowed": False,
                "value_continuity": "not_established"}
    except OSError:
        return {"state": "incomplete", "reason": "child_verifier_unavailable_or_timeout",
            "finding_authority": False, "model_context_allowed": False,
            "accuracy_evaluated": False, "promotion_allowed": False,
            "value_continuity": "not_established"}
    if process.returncode != 0 or len(stdout) > MAX_RESULT_BYTES:
        return {"state": "incomplete", "reason": "child_verifier_process_failed",
            "finding_authority": False, "model_context_allowed": False,
            "accuracy_evaluated": False, "promotion_allowed": False,
            "value_continuity": "not_established"}
    try:
        result = json.loads(stdout.decode("ascii"))
    except (ValueError, UnicodeError):
        return {"state": "incomplete", "reason": "child_verifier_output_invalid",
            "finding_authority": False, "model_context_allowed": False,
            "accuracy_evaluated": False, "promotion_allowed": False,
            "value_continuity": "not_established"}
    if (not isinstance(result, dict) or result.get("schema") != RESULT_SCHEMA or
            result.get("process_id") != process.pid or process.pid == os.getpid() or
            not isinstance(result.get("report"), dict)):
        return {"state": "incomplete", "reason": "child_verifier_process_identity_invalid",
            "child_result_schema": result.get("schema") if isinstance(result, dict) else None,
            "child_process_id": result.get("process_id") if isinstance(result, dict) else None,
            "child_parent_process_id": result.get("parent_process_id") if isinstance(result, dict) else None,
            "launched_process_id": process.pid,
            "child_report_is_mapping": isinstance(result.get("report"), dict) if isinstance(result, dict) else False,
            "caller_process_id": os.getpid(),
            "finding_authority": False, "model_context_allowed": False,
            "accuracy_evaluated": False, "promotion_allowed": False,
            "value_continuity": "not_established"}
    result["child_parent_process_id_matches_caller"] = (
        result.get("parent_process_id") == os.getpid())
    return result


if __name__ == "__main__":
    raise SystemExit(_child_main())


__all__ = ["verify_persisted_in_child"]
