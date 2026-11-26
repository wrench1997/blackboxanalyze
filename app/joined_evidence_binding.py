"""Auditable, fail-closed joins between source, build, deployment and runtime facts.

Build/deployment attestations are signed outside this service. Trust anchors are
provided by the operator through BBA_JOINED_ATTESTATION_TRUST_KEYS_JSON. This
module never treats co-presence, a hash alone, or a self-asserted key as proof.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import time
import uuid
from collections.abc import Mapping
from urllib.parse import urlsplit

ATTESTATION_SCHEMA = "bba-build-deployment-attestation-v1"
ATTESTATION_SCHEMA_V2 = "bba-build-deployment-attestation-v2"
ATTESTATION_EVENT = "joined_build_deployment_attestation"
TRUST_KEYS_ENV = "BBA_JOINED_ATTESTATION_TRUST_KEYS_JSON"
MAX_TRUST_STORE_CHARS = 8192
MAX_ATTESTATION_BYTES = 16 * 1024
MAX_ATTESTATION_TTL_SECONDS = 30 * 24 * 60 * 60
MAX_RUNTIME_EVENT_REFS = 64
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_KEY_ID = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\Z")
_RUNTIME_EVENT_TYPES = frozenset({
    "browser_source_analysis", "browser_observation_batch",
    "browser_response_page_binding_batch", "browser_action_batch",
    "browser_dialog_batch", "browser_interception_batch",
})
_ATTESTATION_FIELDS_V1 = frozenset({
    "schema", "attestation_id", "task_id", "source_selection_sha256",
    "build_manifest_sha256", "build_artifact_sha256",
    "deployment_manifest_sha256", "deployment_instance_sha256",
    "target_origin", "issued_at", "expires_at", "signer_key_id", "signature",
})
_ATTESTATION_FIELDS_V2 = _ATTESTATION_FIELDS_V1 | frozenset({
    "dependency_selection_sha256", "repository_root_binding_sha256",
})


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True,
        separators=(",", ":"), allow_nan=False).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _duplicate_rejecting_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate_key")
        value[key] = item
    return value


def trusted_key_store(raw=None, *, env_name=TRUST_KEYS_ENV):
    """Parse only an operator supplied, bounded Ed25519 public-key map."""
    if raw is None:
        raw = os.environ.get(env_name)
    if raw is None or raw == "":
        return {"state": "unconfigured", "keys": {}, "sha256": None}
    if not isinstance(raw, str) or len(raw) > MAX_TRUST_STORE_CHARS:
        return {"state": "invalid", "keys": {}, "sha256": None}
    try:
        parsed = json.loads(raw, object_pairs_hook=_duplicate_rejecting_object)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {"state": "invalid", "keys": {}, "sha256": None}
    if not isinstance(parsed, dict) or not 1 <= len(parsed) <= 32:
        return {"state": "invalid", "keys": {}, "sha256": None}
    keys = {}
    normalized = {}
    for key_id, encoded in parsed.items():
        if not isinstance(key_id, str) or not _KEY_ID.fullmatch(key_id) or not isinstance(encoded, str):
            return {"state": "invalid", "keys": {}, "sha256": None}
        try:
            public_key = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError):
            return {"state": "invalid", "keys": {}, "sha256": None}
        if len(public_key) != 32:
            return {"state": "invalid", "keys": {}, "sha256": None}
        keys[key_id] = public_key
        normalized[key_id] = base64.b64encode(public_key).decode("ascii")
    return {"state": "current", "keys": keys, "sha256": digest(normalized)}


def _canonical_origin(value):
    if not isinstance(value, str) or not value or len(value) > 512:
        return False
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        return False
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or
            parsed.username is not None or parsed.password is not None or
            parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
        return False
    host = parsed.hostname.lower()
    default_port = 80 if parsed.scheme == "http" else 443
    canonical_netloc = f"[{host}]" if ":" in host else host
    if port is not None and port != default_port:
        canonical_netloc += f":{port}"
    return value == f"{parsed.scheme}://{canonical_netloc}"


def _valid_uuid(value):
    try:
        return isinstance(value, str) and _UUID.fullmatch(value) is not None and str(uuid.UUID(value)) == value
    except (ValueError, AttributeError):
        return False


def _valid_attestation_shape(attestation):
    if not isinstance(attestation, Mapping):
        return False
    fields = (_ATTESTATION_FIELDS_V1 if attestation.get("schema") == ATTESTATION_SCHEMA else
              _ATTESTATION_FIELDS_V2 if attestation.get("schema") == ATTESTATION_SCHEMA_V2 else None)
    if fields is None or set(attestation) != fields:
        return False
    try:
        if len(canonical_json(dict(attestation))) > MAX_ATTESTATION_BYTES:
            return False
    except (TypeError, ValueError, UnicodeError):
        return False
    if not _valid_uuid(attestation.get("attestation_id")) or not _valid_uuid(attestation.get("task_id")):
        return False
    hash_fields = ["source_selection_sha256", "build_manifest_sha256", "build_artifact_sha256",
                   "deployment_manifest_sha256", "deployment_instance_sha256"]
    if attestation.get("schema") == ATTESTATION_SCHEMA_V2:
        hash_fields.extend(("dependency_selection_sha256", "repository_root_binding_sha256"))
    for field in hash_fields:
        if not isinstance(attestation.get(field), str) or not _HASH.fullmatch(attestation[field]):
            return False
    if not _canonical_origin(attestation.get("target_origin")):
        return False
    issued_at, expires_at = attestation.get("issued_at"), attestation.get("expires_at")
    if (type(issued_at) is not int or type(expires_at) is not int or issued_at < 0 or
            expires_at <= issued_at or expires_at - issued_at > MAX_ATTESTATION_TTL_SECONDS):
        return False
    key_id = attestation.get("signer_key_id")
    signature = attestation.get("signature")
    if not isinstance(key_id, str) or not _KEY_ID.fullmatch(key_id) or not isinstance(signature, str):
        return False
    try:
        return len(base64.b64decode(signature, validate=True)) == 64
    except (ValueError, TypeError):
        return False


def verify_attestation(attestation, *, task_id, selection_sha256, target_origin,
                       dependency_selection_sha256=None, repository_root_binding_sha256=None,
                       now=None, key_store=None):
    """Return a bounded verification result; invalid inputs never raise."""
    store = key_store if isinstance(key_store, dict) else trusted_key_store()
    result = {"state": "invalid", "reason": "invalid_attestation_shape",
              "attestation_sha256": None, "trust_store_sha256": store.get("sha256")}
    if not _valid_attestation_shape(attestation):
        return result
    body = {key: value for key, value in attestation.items() if key != "signature"}
    try:
        attestation_hash = digest({"body": body, "signature": attestation["signature"]})
    except (TypeError, ValueError, UnicodeError):
        return result
    result.update(attestation_sha256=attestation_hash,
        signer_key_id=attestation["signer_key_id"],
        source_selection_sha256=attestation["source_selection_sha256"],
        build_manifest_sha256=attestation["build_manifest_sha256"],
        build_artifact_sha256=attestation["build_artifact_sha256"],
        deployment_manifest_sha256=attestation["deployment_manifest_sha256"],
        deployment_instance_sha256=attestation["deployment_instance_sha256"],
        target_origin=attestation["target_origin"],
        issued_at=attestation["issued_at"], expires_at=attestation["expires_at"])
    if attestation["schema"] == ATTESTATION_SCHEMA_V2:
        result.update(dependency_selection_sha256=attestation["dependency_selection_sha256"],
            repository_root_binding_sha256=attestation["repository_root_binding_sha256"])
    if attestation["task_id"] != task_id:
        return {**result, "state": "incomplete", "reason": "task_binding_mismatch"}
    if attestation["source_selection_sha256"] != selection_sha256:
        return {**result, "state": "incomplete", "reason": "source_snapshot_mismatch"}
    if dependency_selection_sha256 is not None and attestation["schema"] == ATTESTATION_SCHEMA:
        return {**result, "state": "incomplete", "reason": "dependency_snapshot_attestation_required"}
    if attestation["schema"] == ATTESTATION_SCHEMA_V2:
        if not isinstance(dependency_selection_sha256, str) or not _HASH.fullmatch(dependency_selection_sha256):
            return {**result, "state": "incomplete", "reason": "dependency_snapshot_unavailable"}
        if not isinstance(repository_root_binding_sha256, str) or not _HASH.fullmatch(repository_root_binding_sha256):
            return {**result, "state": "incomplete", "reason": "repository_root_binding_unavailable"}
        if attestation["dependency_selection_sha256"] != dependency_selection_sha256:
            return {**result, "state": "incomplete", "reason": "dependency_snapshot_mismatch"}
        if attestation["repository_root_binding_sha256"] != repository_root_binding_sha256:
            return {**result, "state": "incomplete", "reason": "repository_root_binding_mismatch"}
    if attestation["target_origin"] != target_origin:
        return {**result, "state": "incomplete", "reason": "target_origin_mismatch"}
    store_state = store.get("state")
    if store_state != "current":
        return {**result, "state": "incomplete",
            "reason": "trust_store_unconfigured" if store_state == "unconfigured" else "trust_store_invalid"}
    public_key = store.get("keys", {}).get(attestation["signer_key_id"])
    if not isinstance(public_key, bytes):
        return {**result, "state": "incomplete", "reason": "signer_key_untrusted"}
    current = int(time.time()) if now is None else now
    if type(current) is not int:
        return {**result, "state": "incomplete", "reason": "verification_time_invalid"}
    if attestation["issued_at"] > current + 300 or attestation["expires_at"] <= current:
        return {**result, "state": "incomplete", "reason": "attestation_outside_validity_window"}
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        Ed25519PublicKey.from_public_bytes(public_key).verify(
            base64.b64decode(attestation["signature"], validate=True), canonical_json(body))
    except ImportError:
        return {**result, "state": "incomplete", "reason": "signature_verifier_unavailable"}
    except (InvalidSignature, ValueError, TypeError, UnicodeError):
        return {**result, "state": "incomplete", "reason": "signature_invalid"}
    return {**result, "state": "verified", "reason": None}


def public_attestation_event_payload(attestation):
    """Redact the signed body before an event can cross the API/renderer boundary."""
    if not _valid_attestation_shape(attestation):
        return {"classification": "joined_attestation_redacted",
            "attestation_sha256": None, "state": "payload_incomplete"}
    body = {key: value for key, value in attestation.items() if key != "signature"}
    return {"classification": "joined_attestation_redacted",
        "attestation_sha256": digest({"body": body, "signature": attestation["signature"]}),
        "signer_key_id": attestation["signer_key_id"],
        "source_selection_sha256": attestation["source_selection_sha256"],
        "dependency_selection_sha256": attestation.get("dependency_selection_sha256"),
        "repository_root_binding_sha256": attestation.get("repository_root_binding_sha256")}


def _runtime_event_reference(row):
    try:
        recorded_at = row.get("created_at")
        if type(recorded_at) not in {int, float} or not math.isfinite(recorded_at):
            recorded_at = None
        body = {key: row.get(key) for key in ("task_id", "sequence", "type", "created_at", "payload")}
        return {"event_sequence": row["sequence"], "event_type": row["type"],
            "event_sha256": digest(body), "event_recorded_at": recorded_at}
    except (KeyError, TypeError, ValueError, UnicodeError):
        return None


def _runtime_refs(event_rows, task_id, revision):
    refs = []
    for row in event_rows:
        if (not isinstance(row, Mapping) or row.get("task_id") != task_id or
                type(row.get("sequence")) is not int or row["sequence"] < 1 or
                row["sequence"] > revision or
                row.get("type") not in _RUNTIME_EVENT_TYPES):
            continue
        ref = _runtime_event_reference(row)
        if ref is not None:
            refs.append(ref)
    refs.sort(key=lambda item: item["event_sequence"])
    return refs


def _event_binding_rows(event_rows, task_id, revision):
    return [row for row in event_rows if isinstance(row, Mapping) and
        row.get("task_id") == task_id and row.get("type") == ATTESTATION_EVENT and
        type(row.get("sequence")) is int and 1 <= row["sequence"] <= revision]


def project_joined_evidence_binding(task, event_rows, repository_evidence, *, dependency_evidence=None,
                                    key_store=None, now=None):
    """Build a task-revision snapshot without inferring missing deployment edges."""
    task_id = task.get("id") if isinstance(task, Mapping) else None
    revision = task.get("revision") if isinstance(task, Mapping) else None
    lane = task.get("lane_mode", "joined") if isinstance(task, Mapping) else "joined"
    base = {"schema": "bba-joined-evidence-binding-v2", "task_id": task_id,
        "task_revision": revision, "lane_mode": lane, "state": "not_established",
        "source_snapshot": {"state": "not_observed", "selection_sha256": None,
            "source_event_sequence": None, "selected_file_count": None},
        "dependency_snapshot": {"state": "not_observed", "selection_sha256": None,
            "dependency_event_sequence": None, "selected_file_count": None},
        "source_dependency_binding": {"state": "not_required", "same_native_root_assertion": "not_required",
            "root_binding_sha256": None, "attestation_covers_pair": False,
            "cryptographic_root_proof": False},
        "build": {"state": "not_provided", "manifest_sha256": None, "artifact_sha256": None},
        "deployment": {"state": "not_provided", "manifest_sha256": None,
            "instance_sha256": None, "target_origin_match": "not_established"},
        "runtime": {"state": "not_observed", "timestamp_basis": "local_event_recorded_at",
            "event_count": 0, "attested_window_event_count": 0,
            "event_refs": [], "event_refs_omitted": 0,
            "attested_window_event_refs": [], "attested_window_refs_omitted": 0},
        "attestation": {"state": "not_provided", "sha256": None,
            "signer_key_id": None, "trust_store_sha256": None},
        "established_relations": [], "route_to_handler": "not_established",
        "finding_authority": False, "execution_authority": False}
    if (not isinstance(task, Mapping) or type(revision) is not int or revision < 0 or
            not isinstance(event_rows, (list, tuple)) or not isinstance(repository_evidence, Mapping)):
        return {**base, "state": "incomplete", "reason": "invalid_projection_input"}
    if lane != "joined":
        state = "source_only_no_website" if lane == "source_only" else "website_only_no_source"
        return {**base, "state": state}
    source_sha = repository_evidence.get("selection_sha256")
    source_state = repository_evidence.get("state", "unknown")
    base["source_snapshot"] = {"state": source_state,
        "selection_sha256": source_sha if isinstance(source_sha, str) and _HASH.fullmatch(source_sha) else None,
        "source_event_sequence": repository_evidence.get("source_event_sequence"),
        "selected_file_count": repository_evidence.get("selected_file_count")}
    source_root_binding = repository_evidence.get("repository_root_binding")
    source_root_sha = (source_root_binding.get("sha256") if isinstance(source_root_binding, Mapping) else None)
    source_root_observed = (isinstance(source_root_binding, Mapping) and
        source_root_binding.get("state") == "native_explicit_directory_selection_asserted" and
        isinstance(source_root_sha, str) and _HASH.fullmatch(source_root_sha))
    dependency_contract_provided = isinstance(dependency_evidence, Mapping)
    dependency_evidence = dependency_evidence if dependency_contract_provided else {}
    dependency_state = dependency_evidence.get("state", "not_observed")
    dependency_observed = (dependency_state != "not_observed" or
        dependency_contract_provided and dependency_evidence.get("event_window_complete") is not True)
    dependency_sha = dependency_evidence.get("selection_sha256")
    dependency_root_binding = dependency_evidence.get("repository_root_binding")
    dependency_root_sha = (dependency_root_binding.get("sha256")
        if isinstance(dependency_root_binding, Mapping) else None)
    dependency_root_observed = (isinstance(dependency_root_binding, Mapping) and
        dependency_root_binding.get("state") == "native_explicit_directory_selection_asserted" and
        isinstance(dependency_root_sha, str) and _HASH.fullmatch(dependency_root_sha))
    base["dependency_snapshot"] = {"state": dependency_state,
        "selection_sha256": dependency_sha if isinstance(dependency_sha, str) and _HASH.fullmatch(dependency_sha) else None,
        "dependency_event_sequence": dependency_evidence.get("dependency_event_sequence"),
        "selected_file_count": dependency_evidence.get("selected_file_count")}
    if not dependency_observed:
        base["source_dependency_binding"] = {"state": "not_required",
            "same_native_root_assertion": "not_required", "root_binding_sha256": None,
            "attestation_covers_pair": False, "cryptographic_root_proof": False}
    elif source_root_observed and dependency_root_observed:
        same_root = source_root_sha == dependency_root_sha
        base["source_dependency_binding"] = {
            "state": "native_root_assertion_matched" if same_root else "native_root_assertion_mismatch",
            "same_native_root_assertion": "matched" if same_root else "mismatched",
            "root_binding_sha256": source_root_sha if same_root else None,
            "attestation_covers_pair": False, "cryptographic_root_proof": False,
        }
    else:
        base["source_dependency_binding"] = {"state": "incomplete",
            "same_native_root_assertion": "not_established", "root_binding_sha256": None,
            "attestation_covers_pair": False, "cryptographic_root_proof": False}
    runtime_refs = _runtime_refs(event_rows, task_id, revision)
    base["runtime"] = {**base["runtime"], "state": "observed" if runtime_refs else "not_observed",
        "event_count": len(runtime_refs), "event_refs": runtime_refs[-MAX_RUNTIME_EVENT_REFS:],
        "event_refs_omitted": max(0, len(runtime_refs) - MAX_RUNTIME_EVENT_REFS)}
    attestations = _event_binding_rows(event_rows, task_id, revision)
    if not attestations:
        return base
    latest_sequence = max(row["sequence"] for row in attestations)
    latest = [row for row in attestations if row["sequence"] == latest_sequence]
    if len(latest) != 1:
        return {**base, "state": "incomplete", "reason": "ambiguous_attestation_event"}
    attestation = latest[0].get("payload")
    verification = verify_attestation(attestation, task_id=task_id,
        selection_sha256=source_sha, target_origin=task.get("target_origin"),
        dependency_selection_sha256=(dependency_sha if dependency_observed and
            dependency_state in {"resolved_lockfile_inventory", "partial_lockfile_inventory"} else
            "0" * 64 if dependency_observed else None),
        repository_root_binding_sha256=(source_root_sha if source_root_observed else None),
        now=now, key_store=key_store)
    if dependency_observed and source_root_observed and dependency_root_observed and source_root_sha != dependency_root_sha:
        verification = {**verification, "state": "incomplete", "reason": "repository_root_binding_mismatch"}
    elif dependency_observed and not (source_root_observed and dependency_root_observed):
        verification = {**verification, "state": "incomplete", "reason": "repository_root_binding_unavailable"}
    base["attestation"] = {"state": verification["state"],
        "sha256": verification.get("attestation_sha256"),
        "signer_key_id": verification.get("signer_key_id"),
        "trust_store_sha256": verification.get("trust_store_sha256"),
        "reason": verification.get("reason"),
        "schema": attestation.get("schema") if isinstance(attestation, Mapping) else None,
        "dependency_selection_sha256": verification.get("dependency_selection_sha256"),
        "repository_root_binding_sha256": verification.get("repository_root_binding_sha256")}
    if verification["state"] != "verified" or source_state != "static_candidates":
        return {**base, "state": "not_established",
            "reason": verification.get("reason") or "source_snapshot_incomplete"}
    base["build"] = {"state": "attested", "manifest_sha256": verification["build_manifest_sha256"],
        "artifact_sha256": verification["build_artifact_sha256"]}
    target_match = verification["target_origin"] == task.get("target_origin")
    base["deployment"] = {"state": "attested", "manifest_sha256": verification["deployment_manifest_sha256"],
        "instance_sha256": verification["deployment_instance_sha256"],
        "target_origin_match": "matched" if target_match else "mismatched"}
    valid_runtime = [ref for ref in runtime_refs if type(ref.get("event_recorded_at")) in {int, float} and
        verification["issued_at"] <= ref["event_recorded_at"] <= verification["expires_at"]]
    base["runtime"] = {**base["runtime"], "attested_window_event_count": len(valid_runtime),
        "attested_window_event_refs": valid_runtime[-MAX_RUNTIME_EVENT_REFS:],
        "attested_window_refs_omitted": max(0, len(valid_runtime) - MAX_RUNTIME_EVENT_REFS)}
    relations = ["source_snapshot_to_build", "build_to_deployment"]
    if attestation.get("schema") == ATTESTATION_SCHEMA_V2:
        relations.append("selected_dependency_snapshot_to_signed_build")
        base["source_dependency_binding"] = {**base["source_dependency_binding"],
            "state": "signed_pair_verified", "attestation_covers_pair": True,
            "cryptographic_root_proof": False}
    if valid_runtime:
        relations.append("deployment_to_runtime_event_recording_window")
    runtime_state = ("deployment_runtime_event_recorded_in_window" if valid_runtime else
        "deployment_verified_runtime_events_outside_window" if runtime_refs else
        "deployment_verified_no_runtime_event_in_window")
    base.update(state=runtime_state,
        established_relations=relations)
    return base


def graph_binding_projection(task, binding):
    """Return only cryptographically established nodes/edges for the task graph."""
    if not isinstance(binding, Mapping) or binding.get("lane_mode") != "joined" or not binding.get("established_relations"):
        return {"nodes": [], "edges": []}
    task_id = task["id"]
    source_sha = binding.get("source_snapshot", {}).get("selection_sha256")
    if not isinstance(source_sha, str) or not _HASH.fullmatch(source_sha):
        return {"nodes": [], "edges": []}
    snapshot_id = "repository-snapshot:" + source_sha
    build_sha = binding["build"].get("artifact_sha256")
    deployment_sha = binding["deployment"].get("instance_sha256")
    if not isinstance(build_sha, str) or not _HASH.fullmatch(build_sha) or not isinstance(deployment_sha, str) or not _HASH.fullmatch(deployment_sha):
        return {"nodes": [], "edges": []}
    build_id = "build-artifact:" + build_sha
    deployment_id = "deployment-instance:" + deployment_sha
    refs = binding.get("runtime", {}).get("attested_window_event_refs", [])
    included = [row for row in refs if isinstance(row, Mapping) and
        type(row.get("event_recorded_at")) in {int, float} and type(row.get("event_sequence")) is int and
        isinstance(row.get("event_sha256"), str) and _HASH.fullmatch(row["event_sha256"])]
    nodes = [{"id": build_id, "type": "BuildArtifact",
        "manifest_sha256": binding["build"]["manifest_sha256"], "artifact_sha256": build_sha},
        {"id": deployment_id, "type": "DeploymentInstance",
            "manifest_sha256": binding["deployment"]["manifest_sha256"],
            "instance_sha256": deployment_sha, "target_origin_match": "matched"}]
    edges = [{"source": snapshot_id, "target": build_id,
        "relation": "SIGNED_BUILD_FROM_SOURCE_SNAPSHOT",
        "attestation_sha256": binding["attestation"].get("sha256")},
        {"source": build_id, "target": deployment_id,
            "relation": "SIGNED_DEPLOYMENT_OF_BUILD",
            "attestation_sha256": binding["attestation"].get("sha256")}]
    dependency_sha = binding.get("dependency_snapshot", {}).get("selection_sha256")
    if (binding.get("attestation", {}).get("schema") == ATTESTATION_SCHEMA_V2 and
            isinstance(dependency_sha, str) and _HASH.fullmatch(dependency_sha)):
        dependency_id = "dependency-snapshot:" + dependency_sha
        nodes.append({"id": dependency_id, "type": "DependencySnapshot",
            "selection_sha256": dependency_sha})
        edges.append({"source": dependency_id, "target": build_id,
            "relation": "SIGNED_BUILD_FROM_SELECTED_DEPENDENCY_SNAPSHOT",
            "attestation_sha256": binding["attestation"].get("sha256")})
    for ref in included:
        if ref["event_recorded_at"] < 0 or ref["event_recorded_at"] > 1e12:
            continue
        event_id = "runtime-event:" + ref["event_sha256"]
        nodes.append({"id": event_id, "type": "RuntimeObservationEvent",
            "event_sequence": ref["event_sequence"], "event_type": ref["event_type"],
            "event_sha256": ref["event_sha256"], "time_basis": "local_event_recorded_at"})
        edges.append({"source": deployment_id, "target": event_id,
            "relation": "RUNTIME_EVENT_RECORDED_DURING_ATTESTED_DEPLOYMENT_WINDOW",
            "event_sequence": ref["event_sequence"],
            "attestation_sha256": binding["attestation"].get("sha256")})
    return {"nodes": nodes, "edges": edges}
