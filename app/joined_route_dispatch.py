"""Signed, fixture-scoped route dispatch receipts for joined source/runtime evidence.

The receipt proves only that an operator-trusted local tracer observed a direct
FastAPI handler return for one loopback fixture request. It does not prove a
vulnerability, data flow, or general production route mapping.
"""
from __future__ import annotations

import base64
import math
import os
import re
import time
import uuid
from collections.abc import Mapping
from urllib.parse import urlsplit

from .joined_evidence_binding import canonical_json, digest, trusted_key_store
from . import repository_route_analysis as route_analysis

ROUTE_DISPATCH_SCHEMA = "bba-route-dispatch-attestation-v1"
ROUTE_DISPATCH_EVENT = "joined_route_dispatch_attestation"
ROUTE_TRACE_TRUST_KEYS_ENV = "BBA_JOINED_RUNTIME_TRACE_TRUST_KEYS_JSON"
MAX_ROUTE_DISPATCH_BYTES = 8192
MAX_ROUTE_TRACE_TTL_SECONDS = 300
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_KEY_ID = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\Z")
_FIELDS = frozenset({
    "schema", "attestation_id", "task_id", "source_selection_sha256",
    "route_manifest_sha256", "deployment_attestation_sha256",
    "deployment_instance_sha256", "target_origin", "observation_id",
    "route_ref", "handler_ref", "method", "status", "dispatch_state",
    "issued_at", "expires_at", "signer_key_id", "signature",
})


def route_trace_trust_store(raw=None):
    return trusted_key_store(raw, env_name=ROUTE_TRACE_TRUST_KEYS_ENV)


def _valid_uuid(value):
    try:
        return isinstance(value, str) and _UUID.fullmatch(value) is not None and str(uuid.UUID(value)) == value
    except (ValueError, AttributeError):
        return False


def _loopback_origin(value):
    if not isinstance(value, str) or not value or len(value) > 512:
        return False
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    is_loopback = host in {"localhost", "127.0.0.1", "::1"}
    if (parsed.scheme != "http" or not is_loopback or parsed.username is not None or
            parsed.password is not None or parsed.path not in {"", "/"} or
            parsed.query or parsed.fragment):
        return False
    default_port = 80
    netloc = f"[{host}]" if ":" in host else host
    if port is not None and port != default_port:
        netloc += f":{port}"
    return value == f"http://{netloc}"


def _valid_shape(attestation):
    if not isinstance(attestation, Mapping) or set(attestation) != _FIELDS:
        return False
    try:
        if len(canonical_json(dict(attestation))) > MAX_ROUTE_DISPATCH_BYTES:
            return False
    except (TypeError, ValueError, UnicodeError):
        return False
    if (attestation.get("schema") != ROUTE_DISPATCH_SCHEMA or
            not _valid_uuid(attestation.get("attestation_id")) or
            not _valid_uuid(attestation.get("task_id")) or
            not _valid_uuid(attestation.get("observation_id"))):
        return False
    for field in ("source_selection_sha256", "route_manifest_sha256",
            "deployment_attestation_sha256", "deployment_instance_sha256",
            "route_ref", "handler_ref"):
        if not isinstance(attestation.get(field), str) or not _HASH.fullmatch(attestation[field]):
            return False
    method = attestation.get("method")
    if not isinstance(method, str) or not re.fullmatch(r"[A-Z]{1,12}", method):
        return False
    if type(attestation.get("status")) is not int or not 100 <= attestation["status"] <= 599:
        return False
    if attestation.get("dispatch_state") != "handler_returned_response":
        return False
    issued_at, expires_at = attestation.get("issued_at"), attestation.get("expires_at")
    if (type(issued_at) is not int or type(expires_at) is not int or issued_at < 0 or
            expires_at <= issued_at or expires_at - issued_at > MAX_ROUTE_TRACE_TTL_SECONDS):
        return False
    key_id = attestation.get("signer_key_id")
    signature = attestation.get("signature")
    if not isinstance(key_id, str) or not _KEY_ID.fullmatch(key_id) or not isinstance(signature, str):
        return False
    try:
        return len(base64.b64decode(signature, validate=True)) == 64
    except (ValueError, TypeError):
        return False


def route_matches_path(route, method, path):
    return route_analysis.route_matches_observation(route, method, path)


def matched_route(route_inventory, method, path):
    if not isinstance(route_inventory, Mapping):
        return None, "route_inventory_missing"
    matches = [route for route in route_inventory.get("routes", [])
        if route_matches_path(route, method, path)]
    if len(matches) != 1:
        return None, "route_match_ambiguous" if matches else "route_match_missing"
    return matches[0], None


def verify_route_dispatch_attestation(attestation, *, task_id, selection_sha256,
        route_inventory, deployment_attestation_sha256, deployment_instance_sha256,
        target_origin, observation, event_recorded_at, observation_recorded_at,
        key_store=None, now=None, historical=False):
    """Verify signature plus the exact task, source, deployment, route and observation join."""
    store = key_store if isinstance(key_store, dict) else route_trace_trust_store()
    result = {"state": "invalid", "reason": "invalid_route_dispatch_shape",
        "attestation_sha256": None, "trust_store_sha256": store.get("sha256")}
    if not _valid_shape(attestation):
        return result
    body = {key: value for key, value in attestation.items() if key != "signature"}
    try:
        attestation_hash = digest({"body": body, "signature": attestation["signature"]})
    except (TypeError, ValueError, UnicodeError):
        return result
    result.update(attestation_sha256=attestation_hash, signer_key_id=attestation["signer_key_id"])
    if attestation["task_id"] != task_id:
        return {**result, "state": "incomplete", "reason": "task_binding_mismatch"}
    if attestation["source_selection_sha256"] != selection_sha256:
        return {**result, "state": "incomplete", "reason": "source_snapshot_mismatch"}
    if (not isinstance(route_inventory, Mapping) or
            attestation["route_manifest_sha256"] != route_inventory.get("route_manifest_sha256")):
        return {**result, "state": "incomplete", "reason": "route_manifest_mismatch"}
    if attestation["deployment_attestation_sha256"] != deployment_attestation_sha256:
        return {**result, "state": "incomplete", "reason": "deployment_attestation_mismatch"}
    if attestation["deployment_instance_sha256"] != deployment_instance_sha256:
        return {**result, "state": "incomplete", "reason": "deployment_instance_mismatch"}
    if attestation["target_origin"] != target_origin or not _loopback_origin(target_origin):
        return {**result, "state": "incomplete", "reason": "loopback_origin_required"}
    if (not isinstance(observation, Mapping) or
            observation.get("observation_id") != attestation["observation_id"] or
            observation.get("method") != attestation["method"] or
            observation.get("status") != attestation["status"]):
        return {**result, "state": "incomplete", "reason": "observation_binding_mismatch"}
    route, route_error = matched_route(route_inventory, attestation["method"], observation.get("path"))
    if route_error:
        return {**result, "state": "incomplete", "reason": route_error}
    if (route.get("route_ref") != attestation["route_ref"] or
            route.get("handler_ref") != attestation["handler_ref"]):
        return {**result, "state": "incomplete", "reason": "route_handler_binding_mismatch"}
    if type(event_recorded_at) not in {int, float} or not math.isfinite(event_recorded_at):
        return {**result, "state": "incomplete", "reason": "event_time_missing"}
    if type(observation_recorded_at) not in {int, float} or not math.isfinite(observation_recorded_at):
        return {**result, "state": "incomplete", "reason": "observation_time_missing"}
    recorded_at = attestation["issued_at"]
    if (abs(recorded_at - event_recorded_at) > 60 or
            abs(recorded_at - observation_recorded_at) > 120):
        return {**result, "state": "incomplete", "reason": "event_time_mismatch"}
    store_state = store.get("state")
    if store_state != "current":
        return {**result, "state": "incomplete",
            "reason": "trust_store_unconfigured" if store_state == "unconfigured" else "trust_store_invalid"}
    public_key = store.get("keys", {}).get(attestation["signer_key_id"])
    if not isinstance(public_key, bytes):
        return {**result, "state": "incomplete", "reason": "signer_key_untrusted"}
    current = (recorded_at if historical else (int(time.time()) if now is None else now))
    if (type(current) is not int or attestation["issued_at"] > current or
            attestation["expires_at"] <= current):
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
    return {**result, "state": "verified", "reason": None,
        "route_ref": route["route_ref"], "handler_ref": route["handler_ref"],
        "method": attestation["method"], "status": attestation["status"],
        "observation_id": attestation["observation_id"],
        "signer_key_id": attestation["signer_key_id"]}


def public_route_dispatch_payload(attestation):
    """Never expose the signed body or signature to the renderer/event API."""
    if not _valid_shape(attestation):
        return {"classification": "joined_route_dispatch_redacted",
            "attestation_sha256": None, "state": "payload_incomplete"}
    body = {key: value for key, value in attestation.items() if key != "signature"}
    return {"classification": "joined_route_dispatch_redacted",
        "attestation_sha256": digest({"body": body, "signature": attestation["signature"]}),
        "route_manifest_sha256": attestation["route_manifest_sha256"],
        "route_ref": attestation["route_ref"], "handler_ref": attestation["handler_ref"],
        "observation_id": attestation["observation_id"], "method": attestation["method"],
        "status": attestation["status"], "signer_key_id": attestation["signer_key_id"]}


def project_route_dispatch_evidence(task, event_rows, repository_evidence,
        joined_binding, route_inventory, *, key_store=None):
    """Re-verify all persisted proof and publish only fixture-scoped summaries."""
    task_id = task.get("id") if isinstance(task, Mapping) else None
    revision = task.get("revision") if isinstance(task, Mapping) else None
    base = {"schema": "bba-route-dispatch-evidence-v1", "task_id": task_id,
        "task_revision": revision,
        "source_selection_sha256": (repository_evidence.get("selection_sha256")
            if isinstance(repository_evidence, Mapping) else None),
        "state": "not_observed",
        "classification": "fixture_route_dispatch_not_vulnerability_evidence",
        "dispatch_count": 0, "dispatches": [], "dispatches_omitted": 0,
        "finding_authority": False, "execution_authority": False,
        "vulnerability_state": "not_evaluated"}
    if (not isinstance(task, Mapping) or type(revision) is not int or revision < 0 or
            not isinstance(event_rows, (list, tuple)) or not isinstance(repository_evidence, Mapping) or
            not isinstance(joined_binding, Mapping)):
        return {**base, "state": "incomplete", "reason": "invalid_projection_input"}
    if task.get("lane_mode", "joined") != "joined":
        return {**base, "state": "incomplete", "reason": "joined_lane_required"}
    if (repository_evidence.get("state") != "static_candidates" or
            joined_binding.get("attestation", {}).get("state") != "verified" or
            joined_binding.get("deployment", {}).get("state") != "attested"):
        return {**base, "state": "not_established", "reason": "source_or_deployment_not_verified"}
    if not route_analysis.validate_route_inventory_receipt(route_inventory,
            task_id=task_id, selection_sha256=repository_evidence.get("selection_sha256")):
        return {**base, "state": "incomplete", "reason": "route_inventory_missing_or_invalid"}
    observations = {}
    observation_times = {}
    observation_sources = {}
    duplicate_observations = set()
    for row in event_rows:
        if (not isinstance(row, Mapping) or row.get("task_id") != task_id or
                row.get("type") != "browser_observation_batch" or
                type(row.get("sequence")) is not int or row["sequence"] > revision):
            continue
        payload = row.get("payload")
        if not isinstance(payload, Mapping):
            continue
        observation_source = payload.get("source")
        if observation_source == "disposable_fixture_test_client":
            if os.environ.get("BBA_ALLOW_DISPOSABLE_TESTCLIENT_OBSERVATIONS") != "1":
                continue
        elif observation_source not in {"desktop_chromium_user_session",
                "isolated_playwright_chromium"}:
            continue
        for observation in payload.get("observations", []):
            if not isinstance(observation, Mapping) or not _valid_uuid(observation.get("observation_id")):
                continue
            key = observation["observation_id"]
            if key in observations:
                duplicate_observations.add(key)
            else:
                observations[key] = observation
                observation_times[key] = row.get("created_at")
                observation_sources[key] = observation_source
    proofs = [row for row in event_rows if isinstance(row, Mapping) and
        row.get("task_id") == task_id and row.get("type") == ROUTE_DISPATCH_EVENT and
        type(row.get("sequence")) is int and 1 <= row["sequence"] <= revision]
    if not proofs:
        return base
    valid = []
    invalid_reasons = []
    for row in proofs:
        attestation = row.get("payload")
        observation_id = attestation.get("observation_id") if isinstance(attestation, Mapping) else None
        observation = observations.get(observation_id)
        if observation_id in duplicate_observations:
            invalid_reasons.append("observation_id_ambiguous")
            continue
        result = verify_route_dispatch_attestation(attestation, task_id=task_id,
            selection_sha256=repository_evidence.get("selection_sha256"),
            route_inventory=route_inventory,
            deployment_attestation_sha256=joined_binding.get("attestation", {}).get("sha256"),
            deployment_instance_sha256=joined_binding.get("deployment", {}).get("instance_sha256"),
            target_origin=task.get("target_origin"), observation=observation,
            event_recorded_at=row.get("created_at"),
            observation_recorded_at=observation_times.get(observation_id),
            key_store=key_store, historical=True)
        if result.get("state") != "verified":
            invalid_reasons.append(result.get("reason") or "invalid_route_dispatch")
            continue
        valid.append({key: result[key] for key in (
            "attestation_sha256", "route_ref", "handler_ref", "method", "status",
            "observation_id", "signer_key_id")})
        valid[-1]["event_sequence"] = row["sequence"]
        valid[-1]["observation_source"] = observation_sources.get(result["observation_id"], "unknown")
        valid[-1]["observation_ref"] = digest([
            task_id, "browser-observation-v1", result["observation_id"]])
    valid.sort(key=lambda row: (row["observation_id"], row["route_ref"]))
    if not valid:
        allowed_reasons = {"observation_id_ambiguous", "route_match_ambiguous", "route_match_missing",
            "route_handler_binding_mismatch", "observation_binding_mismatch", "event_time_mismatch",
            "event_time_missing", "observation_time_missing", "task_binding_mismatch",
            "source_snapshot_mismatch", "route_manifest_mismatch", "deployment_attestation_mismatch",
            "deployment_instance_mismatch", "loopback_origin_required", "trust_store_unconfigured",
            "trust_store_invalid", "signer_key_untrusted", "signature_invalid",
            "signature_verifier_unavailable", "attestation_outside_validity_window",
            "invalid_route_dispatch_shape"}
        reason = next((item for item in invalid_reasons if item in allowed_reasons), "invalid_route_dispatch")
        return {**base, "state": "incomplete", "dispatch_count": len(proofs), "reason": reason}
    return {**base, "state": "verified_for_disposable_fixture",
        "dispatch_count": len(valid), "dispatches": valid[-32:],
        "dispatches_omitted": max(0, len(valid) - 32),
        "reason": "trusted_local_tracer_and_loopback_fixture_only"}
