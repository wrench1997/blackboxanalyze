"""Fail-closed verifier for fixture-only runtime coordinate receipts.

The verifier establishes signed, ordered coordinate overlap only. The local
``sys.setprofile`` corroborating channel is same-process evidence, not an
independent trust domain, and this module never establishes value flow.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from .runtime_lineage_contract import (
    COVERAGE_SCHEMA, MANIFEST_SCHEMA, ORACLE_SCHEMA, TRACE_SCHEMA,
    _KEY_ID, _valid_hash, _valid_uuid, digest, verify_signed,
)

_EVENT_TYPES = frozenset({
    "runtime_lineage_nonce_consumed", "runtime_lineage_trace",
    "runtime_lineage_coverage", "runtime_lineage_oracle",
})
_PROTECTED_KEYS = frozenset({
    "selection_sha256", "dependency_selection_sha256", "authorization_sha256",
    "fixture_sha256", "build_sha256", "deployment_sha256", "manifest_sha256",
    "python_runtime_sha256",
})
_EVENT_PAYLOAD_KEYS = _PROTECTED_KEYS | frozenset({
    "run_ref", "role_ref", "reset_ref", "observation_ref", "nonce_sha256",
    "event_type", "receipt_sha256",
})
_NONCE_EVENT_PAYLOAD_KEYS = _PROTECTED_KEYS | frozenset({
    "run_ref", "role_ref", "reset_ref", "observation_ref", "nonce_sha256",
    "event_type", "manifest_id", "token_sha256",
})
_MANIFEST_KEYS = frozenset({
    "schema", "manifest_id", "task_id", "base_revision", "selection_sha256",
    "source_event_sequence", "candidate_ref", "candidate_digest", "candidate_node_count",
    "candidate_nodes", "expected_scope_refs", "scope_bindings", "file_bindings",
    "fixture_sha256", "build_sha256", "deployment_sha256", "authorization_sha256",
    "dependency_selection_sha256", "coverage_scope", "created_at", "signer_key_id",
    "python_runtime_sha256", "manifest_sha256",
})
_TRACE_KEYS = frozenset({
    "schema", "task_id", "base_revision", "event_sequence", "event_revision", "event_type",
    "selection_sha256", "manifest_sha256", "fixture_sha256", "build_sha256",
    "deployment_sha256", "authorization_sha256", "dependency_selection_sha256",
    "python_runtime_sha256",
    "run_ref", "role_ref", "reset_ref", "observation_ref", "nonce_sha256",
    "correlation_token_sha256", "started_at", "finished_at", "trace_hook_installed",
    "trace_hook_survived_action", "source_hashes_match_before", "source_hashes_match_after",
    "action_completed", "action_failure_code", "trace_event_count", "events_dropped",
    "truncated", "events", "loaded_module_code_sha256", "value_fields_recorded", "coverage_claim",
})
_COVERAGE_KEYS = frozenset({
    "schema", "task_id", "base_revision", "event_sequence", "event_revision", "event_type",
    "selection_sha256", "manifest_sha256", "fixture_sha256", "build_sha256",
    "deployment_sha256", "authorization_sha256", "dependency_selection_sha256",
    "python_runtime_sha256",
    "run_ref", "role_ref", "reset_ref", "observation_ref", "nonce_sha256", "trace_receipt_sha256",
    "started_at", "finished_at", "run_started_marker", "run_finished_marker",
    "profile_hook_installed", "profile_hook_survived_action", "single_request_thread_scope",
    "thread_creation_monitor", "thread_start_calls", "thread_creation_monitor_intact",
    "thread_scope_complete", "source_hashes_match_before", "source_hashes_match_after",
    "loaded_module_code_hashes_match",
    "expected_scope_refs", "observed_scope_refs", "profile_event_count", "events_dropped",
    "truncated", "events", "coverage_method", "coverage_scope", "trust_scope",
    "loaded_code_origin",
})
_ORACLE_KEYS = frozenset({
    "schema", "task_id", "base_revision", "run_ref", "role_ref", "reset_ref",
    "observation_ref", "selection_sha256", "dependency_selection_sha256", "manifest_sha256",
    "fixture_sha256", "build_sha256", "deployment_sha256", "authorization_sha256",
    "python_runtime_sha256", "nonce_sha256", "event_sequence", "event_revision", "event_type", "effect_status",
    "effect_type", "reset_attestation_sha256", "trace_receipt_sha256",
    "coverage_receipt_sha256", "fixture_instance_ref", "fresh_reset", "baseline_clean",
    "teardown_verified", "evaluation_only", "finding_authority", "issued_at", "signer_key_id",
})


def validate_revision_window(*, task_id: str, run_ref: str, base_revision: int,
        current_revision: int, event_rows, expected_protected: Mapping[str, str]) -> dict:
    """Prove a contiguous, same-run event suffix with unchanged fingerprints."""
    if (not _valid_uuid(task_id) or not _valid_uuid(run_ref) or
            type(base_revision) is not int or type(current_revision) is not int or
            base_revision < 0 or current_revision < base_revision or
            not isinstance(event_rows, (list, tuple)) or not isinstance(expected_protected, Mapping)):
        return {"state": "incomplete", "reason": "revision_window_input_invalid"}
    if (set(expected_protected) != _PROTECTED_KEYS or
            not all(_valid_hash(value) for value in expected_protected.values())):
        return {"state": "incomplete", "reason": "protected_fingerprint_incomplete"}

    indexed = {}
    for row in event_rows:
        if not isinstance(row, Mapping):
            return {"state": "incomplete", "reason": "event_history_row_invalid"}
        sequence = row.get("sequence")
        revision = row.get("revision")
        if type(sequence) is not int or type(revision) is not int:
            return {"state": "incomplete", "reason": "event_history_sequence_invalid"}
        if not base_revision < sequence <= current_revision:
            continue
        if (set(row) != {"task_id", "sequence", "revision", "type", "payload"} or
                sequence in indexed or row.get("task_id") != task_id or revision != sequence):
            return {"state": "mismatch", "reason": "event_history_task_or_sequence_mismatch"}
        event_type = row.get("type")
        if event_type not in _EVENT_TYPES:
            return {"state": "incomplete", "reason": "unclassified_event_after_base"}
        payload = row.get("payload")
        expected_payload_keys = (_NONCE_EVENT_PAYLOAD_KEYS if
            event_type == "runtime_lineage_nonce_consumed" else _EVENT_PAYLOAD_KEYS)
        if not isinstance(payload, Mapping) or set(payload) != expected_payload_keys:
            return {"state": "incomplete", "reason": "event_payload_contract_incomplete"}
        if (payload.get("event_type") != row.get("type") or
                payload.get("run_ref") != run_ref or
                not all(payload.get(key) == value for key, value in expected_protected.items()) or
                not all(_valid_uuid(payload.get(key)) for key in
                    ("run_ref", "role_ref", "reset_ref", "observation_ref")) or
                not _valid_hash(payload.get("nonce_sha256")) or
                (event_type == "runtime_lineage_nonce_consumed" and
                    (not _valid_uuid(payload.get("manifest_id")) or
                     not _valid_hash(payload.get("token_sha256")))) or
                (event_type != "runtime_lineage_nonce_consumed" and
                    not _valid_hash(payload.get("receipt_sha256")))):
            return {"state": "mismatch", "reason": "protected_or_run_binding_changed"}
        indexed[sequence] = row

    expected_sequences = list(range(base_revision + 1, current_revision + 1))
    if sorted(indexed) != expected_sequences:
        return {"state": "incomplete", "reason": "event_history_gap_or_missing_page"}
    return {"state": "proven", "base_revision": base_revision,
        "current_revision": current_revision,
        "event_sequence_start": base_revision + 1 if current_revision > base_revision else None,
        "event_sequence_end": current_revision if current_revision > base_revision else None,
        "event_count": current_revision - base_revision}


def _identity_matches(body: dict, manifest: dict, token: dict) -> bool:
    static_fields = (
        "task_id", "base_revision", "selection_sha256", "dependency_selection_sha256",
        "manifest_sha256", "python_runtime_sha256", "fixture_sha256", "build_sha256", "deployment_sha256",
        "authorization_sha256",
    )
    run_fields = ("run_ref", "role_ref", "reset_ref", "observation_ref", "nonce_sha256")
    return (all(body.get(name) == manifest.get(name) == token.get(name) for name in static_fields) and
        all(body.get(name) == token.get(name) for name in run_fields))


def _valid_manifest_body(body: dict) -> bool:
    if (set(body) != _MANIFEST_KEYS or body.get("schema") != MANIFEST_SCHEMA or
            not _valid_uuid(body.get("task_id")) or not _valid_uuid(body.get("manifest_id")) or
            type(body.get("base_revision")) is not int or body["base_revision"] < 0 or
            type(body.get("source_event_sequence")) is not int or
            not 1 <= body["source_event_sequence"] <= body["base_revision"] or
            type(body.get("created_at")) is not int or
            not _KEY_ID.fullmatch(body.get("signer_key_id", "")) or
            body.get("coverage_scope") !=
                "python_coordinate_trace_plus_function_entry_profile_same_thread_only_v3" or
            not all(_valid_hash(body.get(name)) for name in (
                "selection_sha256", "candidate_ref", "candidate_digest", "fixture_sha256",
                "build_sha256", "deployment_sha256", "authorization_sha256",
                "dependency_selection_sha256", "python_runtime_sha256", "manifest_sha256"))):
        return False
    check = dict(body)
    recorded = check.pop("manifest_sha256")
    if digest(check) != recorded:
        return False

    files = body.get("file_bindings")
    scopes = body.get("scope_bindings")
    points = body.get("candidate_nodes")
    expected_scopes = body.get("expected_scope_refs")
    if (not isinstance(files, list) or len(files) < 2 or not isinstance(scopes, dict) or
            not isinstance(points, list) or len(points) < 3 or
            len(points) != body.get("candidate_node_count") or
            not isinstance(expected_scopes, list) or expected_scopes != sorted(scopes)):
        return False
    if any(not isinstance(row, dict) or set(row) != {"file_ref", "file_sha256", "module_code_sha256"} or
            not _valid_hash(row.get("file_ref")) or not _valid_hash(row.get("file_sha256")) or
            not _valid_hash(row.get("module_code_sha256"))
            for row in files):
        return False
    if len({row["file_ref"] for row in files}) != len(files):
        return False
    files_by_ref = {row["file_ref"]: row["file_sha256"] for row in files}
    if any(not isinstance(ref, str) or not _valid_hash(ref) or not isinstance(row, dict) or
            set(row) != {"file_ref", "file_sha256", "code_sha256"} or
            files_by_ref.get(row.get("file_ref")) != row.get("file_sha256")
            or not _valid_hash(row.get("code_sha256"))
            for ref, row in scopes.items()):
        return False

    if [row.get("index") for row in points if isinstance(row, dict)] != list(range(len(points))):
        return False
    seen_nodes = set()
    for index, point in enumerate(points):
        expected_role = "source" if index == 0 else "sink" if index == len(points) - 1 else "intermediate"
        if (not isinstance(point, dict) or set(point) != {"index", "node_ref", "file_ref",
                "file_sha256", "code_sha256", "line", "end_line", "scope_ref", "node_role"} or
                not _valid_hash(point.get("node_ref")) or point["node_ref"] in seen_nodes or
                files_by_ref.get(point.get("file_ref")) != point.get("file_sha256") or
                point.get("scope_ref") not in scopes or
                scopes[point["scope_ref"]] != {"file_ref": point["file_ref"],
                    "file_sha256": point["file_sha256"], "code_sha256": point["code_sha256"]} or
                not _valid_hash(point.get("code_sha256")) or
                type(point.get("line")) is not int or type(point.get("end_line")) is not int or
                point["line"] < 1 or point["end_line"] < point["line"] or
                point.get("node_role") != expected_role):
            return False
        seen_nodes.add(point["node_ref"])
    return len({point["file_ref"] for point in points}) >= 2


def _valid_trace_events(body: dict, manifest: dict) -> bool:
    if (set(body) != _TRACE_KEYS or body.get("schema") != TRACE_SCHEMA or
            body.get("event_type") != "runtime_lineage_trace" or
            body.get("trace_hook_installed") is not True or
            body.get("trace_hook_survived_action") is not True or
            body.get("source_hashes_match_before") is not True or
            body.get("source_hashes_match_after") is not True or
            body.get("action_completed") is not True or body.get("action_failure_code") is not None or
            body.get("value_fields_recorded") is not False or
            body.get("coverage_claim") != "not_established_by_producer"):
        return False
    events = body.get("events")
    expected_modules = {row["file_ref"]: row["module_code_sha256"]
        for row in manifest["file_bindings"]}
    if (not isinstance(events, list) or body.get("trace_event_count") != len(events) or
            type(body.get("events_dropped")) is not int or body["events_dropped"] != 0 or
            body.get("truncated") is not False or type(body.get("started_at")) is not int or
            type(body.get("finished_at")) is not int or body["finished_at"] < body["started_at"] or
            not _valid_hash(body.get("correlation_token_sha256")) or
            body.get("loaded_module_code_sha256") != expected_modules or
            body.get("python_runtime_sha256") != manifest.get("python_runtime_sha256")):
        return False
    point_by_index = {point["index"]: point for point in manifest["candidate_nodes"]}
    scope_bindings = manifest["scope_bindings"]
    seen_nodes = set()
    for sequence, event in enumerate(events, 1):
        if (not isinstance(event, dict) or set(event) != {"trace_sequence", "node_index", "node_ref",
                "node_role", "file_ref", "file_sha256", "code_sha256", "line", "event_kind"} or
                type(event.get("trace_sequence")) is not int or event["trace_sequence"] != sequence or
                type(event.get("node_index")) is not int):
            return False
        point = point_by_index.get(event["node_index"])
        if (point is None or event.get("node_ref") != point["node_ref"] or
                event.get("node_ref") in seen_nodes or event.get("node_role") != point["node_role"] or
                event.get("file_ref") != point["file_ref"] or
                event.get("file_sha256") != point["file_sha256"] or
                event.get("code_sha256") != point["code_sha256"] or
                not _valid_hash(event.get("code_sha256")) or
                scope_bindings.get(point["scope_ref"], {}).get("code_sha256") != event.get("code_sha256") or
                type(event.get("line")) is not int or
                not point["line"] <= event["line"] <= point["end_line"] or
                event.get("event_kind") not in {"function_entry", "line_hit"}):
            return False
        seen_nodes.add(event["node_ref"])
    return True


def _valid_coverage(body: dict, manifest: dict, trace_receipt: dict, trace: dict) -> bool:
    events = body.get("events")
    expected_scopes = manifest.get("expected_scope_refs")
    exact_method = "process_local_sys_setprofile_function_entry_second_channel_v3"
    exact_scope = "python_function_entry_only_same_thread_only"
    exact_trust = "distinct_callback_and_signing_key_same_process_not_independent_trust_domain"
    if (set(body) != _COVERAGE_KEYS or body.get("schema") != COVERAGE_SCHEMA or
            body.get("event_type") != "runtime_lineage_coverage" or
            body.get("trace_receipt_sha256") != digest(trace_receipt) or
            body.get("run_started_marker") is not True or body.get("run_finished_marker") is not True or
            body.get("profile_hook_installed") is not True or
            body.get("profile_hook_survived_action") is not True or
            body.get("single_request_thread_scope") is not True or
            body.get("thread_creation_monitor") != "threading.Thread.start_v1" or
            type(body.get("thread_start_calls")) is not int or body["thread_start_calls"] != 0 or
            body.get("thread_creation_monitor_intact") is not True or
            body.get("thread_scope_complete") is not False or
            body.get("source_hashes_match_before") is not True or
            body.get("source_hashes_match_after") is not True or
            body.get("loaded_module_code_hashes_match") is not True or
            body.get("loaded_code_origin") != "source_compiled_module_code_hash_match" or
            body.get("python_runtime_sha256") != manifest.get("python_runtime_sha256") or
            body.get("coverage_method") != exact_method or body.get("coverage_scope") != exact_scope or
            body.get("trust_scope") != exact_trust or
            type(body.get("events_dropped")) is not int or body["events_dropped"] != 0 or
            body.get("truncated") is not False or not isinstance(expected_scopes, list) or
            body.get("expected_scope_refs") != expected_scopes or
            not isinstance(events, list) or body.get("profile_event_count") != len(events) or
            body.get("observed_scope_refs") != sorted({row.get("scope_ref") for row in events
                if isinstance(row, dict)}) or
            type(body.get("started_at")) is not int or type(body.get("finished_at")) is not int or
            body["started_at"] > trace.get("started_at", -1) or
            body["finished_at"] < trace.get("finished_at", 0)):
        return False
    files_by_ref = {row["file_ref"]: row["file_sha256"] for row in manifest["file_bindings"]}
    scope_bindings = manifest["scope_bindings"]
    for sequence, event in enumerate(events, 1):
        if (not isinstance(event, dict) or set(event) != {"profile_sequence", "scope_ref", "file_ref",
                "file_sha256", "code_sha256", "event_kind"} or type(event.get("profile_sequence")) is not int or
                event["profile_sequence"] != sequence or event.get("scope_ref") not in expected_scopes or
                event.get("scope_ref") not in scope_bindings or
                scope_bindings[event["scope_ref"]].get("file_ref") != event.get("file_ref") or
                scope_bindings[event["scope_ref"]].get("code_sha256") != event.get("code_sha256") or
                files_by_ref.get(event.get("file_ref")) != event.get("file_sha256") or
                not _valid_hash(event.get("code_sha256")) or
                event.get("event_kind") != "python_function_call"):
            return False
    return True


def _valid_oracle(body: dict, receipt: dict) -> bool:
    return (set(body) == _ORACLE_KEYS and body.get("schema") == ORACLE_SCHEMA and
        body.get("event_type") == "runtime_lineage_oracle" and
        body.get("effect_status") in {"effect_observed", "no_effect_observed", "not_evaluated"} and
        body.get("effect_type") in {"logic_state_transition", "dom_script_execution", "response_shape_change"} and
        body.get("fresh_reset") is True and body.get("baseline_clean") is True and
        body.get("teardown_verified") is True and body.get("evaluation_only") is True and
        body.get("finding_authority") is False and
        _valid_hash(body.get("reset_attestation_sha256")) and
        _valid_hash(body.get("trace_receipt_sha256")) and
        _valid_hash(body.get("coverage_receipt_sha256")) and
        _valid_uuid(body.get("fixture_instance_ref")) and
        type(body.get("issued_at")) is int and
        body.get("signer_key_id") == receipt.get("signer_key_id"))


def verify_runtime_lineage(*, manifest_receipt: dict, trace_receipt: dict,
        coverage_receipt: dict, oracle_receipt: dict,
        manifest_public_keys: Mapping[str, Ed25519PublicKey],
        runtime_public_keys: Mapping[str, Ed25519PublicKey],
        coverage_public_keys: Mapping[str, Ed25519PublicKey],
        oracle_public_keys: Mapping[str, Ed25519PublicKey],
        current_revision: int, event_rows, current_protected: Mapping[str, str]) -> dict:
    """Verify bound receipts and return coordinate-only, non-authoritative evidence."""
    report = {"schema": "bba-runtime-lineage-evidence-v3", "state": "incomplete",
        "finding_authority": False, "model_context_allowed": False,
        "accuracy_evaluated": False, "promotion_allowed": False,
        "value_continuity": "not_established",
        "coverage_trust_scope": "same_process_second_channel_not_independent_trust_domain",
        "loaded_code_origin": "not_established"}
    manifest = verify_signed(manifest_receipt, manifest_public_keys, MANIFEST_SCHEMA)
    trace = verify_signed(trace_receipt, runtime_public_keys, TRACE_SCHEMA)
    coverage = verify_signed(coverage_receipt, coverage_public_keys, COVERAGE_SCHEMA)
    oracle = verify_signed(oracle_receipt, oracle_public_keys, ORACLE_SCHEMA)
    if any(body is None for body in (manifest, trace, coverage, oracle)):
        report["reason"] = "receipt_signature_or_schema_invalid"
        return report
    signer_ids = {manifest_receipt["signer_key_id"], trace_receipt["signer_key_id"],
        coverage_receipt["signer_key_id"], oracle_receipt["signer_key_id"]}
    signer_key_rings = (manifest_public_keys, runtime_public_keys, coverage_public_keys, oracle_public_keys)
    signer_receipts = (manifest_receipt, trace_receipt, coverage_receipt, oracle_receipt)
    try:
        signer_fingerprints = {
            hashlib.sha256(signer_key_rings[index][receipt["signer_key_id"]].public_bytes(
                Encoding.Raw, PublicFormat.Raw)).hexdigest()
            for index, receipt in enumerate(signer_receipts)}
    except (KeyError, AttributeError, TypeError):
        report.update(state="incomplete", reason="signer_key_material_invalid")
        return report
    if (len(signer_ids) != 4 or manifest.get("signer_key_id") != manifest_receipt.get("signer_key_id") or
            oracle.get("signer_key_id") != oracle_receipt.get("signer_key_id") or
            len(signer_fingerprints) != 4):
        report.update(state="incomplete", reason="signer_key_material_or_manifest_identity_invalid")
        return report
    report["signer_identity_separation"] = "four_distinct_public_key_fingerprints"
    if not _valid_manifest_body(manifest):
        report["reason"] = "manifest_contract_invalid"
        return report

    token_identity = {key: trace.get(key) for key in (
        "task_id", "base_revision", "selection_sha256", "dependency_selection_sha256",
        "manifest_sha256", "python_runtime_sha256", "fixture_sha256", "build_sha256", "deployment_sha256",
        "authorization_sha256", "run_ref", "role_ref", "reset_ref", "observation_ref",
        "nonce_sha256")}
    if not all(_identity_matches(body, manifest, token_identity)
            for body in (trace, coverage, oracle)):
        report.update(state="mismatch", reason="cross_task_role_run_or_snapshot_binding")
        return report
    if (trace.get("event_type") != "runtime_lineage_trace" or
            coverage.get("event_type") != "runtime_lineage_coverage" or
            oracle.get("event_type") != "runtime_lineage_oracle" or
            any(type(body.get("event_sequence")) is not int or
                type(body.get("event_revision")) is not int or
                body["event_revision"] != body["event_sequence"] or
                body["event_sequence"] <= manifest["base_revision"]
                for body in (trace, coverage, oracle)) or
            not trace["event_sequence"] < coverage["event_sequence"] < oracle["event_sequence"]):
        report.update(state="mismatch", reason="event_sequence_binding_invalid")
        return report
    if (not _valid_trace_events(trace, manifest) or
            not _valid_coverage(coverage, manifest, trace_receipt, trace) or
            not _valid_oracle(oracle, oracle_receipt) or
            oracle.get("trace_receipt_sha256") != digest(trace_receipt) or
            oracle.get("coverage_receipt_sha256") != digest(coverage_receipt)):
        report["reason"] = "trace_coverage_or_oracle_contract_incomplete"
        return report

    expected_protected = {key: manifest[key] for key in _PROTECTED_KEYS}
    if (not isinstance(current_protected, Mapping) or set(current_protected) != _PROTECTED_KEYS or
            any(current_protected.get(key) != value for key, value in expected_protected.items())):
        report.update(state="mismatch", reason="protected_snapshot_changed")
        return report
    history = validate_revision_window(task_id=manifest["task_id"], run_ref=trace["run_ref"],
        base_revision=manifest["base_revision"], current_revision=current_revision,
        event_rows=event_rows, expected_protected=expected_protected)
    if history["state"] != "proven":
        report.update(state=history["state"], reason=history.get("reason"), revision_history=history)
        return report

    nonce_rows = [row for row in event_rows if isinstance(row, Mapping) and
        row.get("type") == "runtime_lineage_nonce_consumed" and
        type(row.get("sequence")) is int and
        manifest["base_revision"] < row["sequence"] <= current_revision]
    if len(nonce_rows) > 1:
        report.update(state="mismatch", reason="correlation_nonce_consumption_ambiguous",
            revision_history=history)
        return report
    durable_nonce = bool(nonce_rows)
    receipt_start = manifest["base_revision"] + (2 if durable_nonce else 1)
    run_sequences = {trace["event_sequence"]: ("runtime_lineage_trace", digest(trace_receipt)),
        coverage["event_sequence"]: ("runtime_lineage_coverage", digest(coverage_receipt)),
        oracle["event_sequence"]: ("runtime_lineage_oracle", digest(oracle_receipt))}
    if durable_nonce:
        nonce_row = nonce_rows[0]
        nonce_payload = nonce_row.get("payload")
        if (nonce_row.get("sequence") != manifest["base_revision"] + 1 or
                not isinstance(nonce_payload, Mapping) or
                nonce_payload.get("manifest_id") != manifest.get("manifest_id") or
                nonce_payload.get("token_sha256") != trace.get("correlation_token_sha256") or
                any(nonce_payload.get(key) != trace.get(key) for key in (
                    "run_ref", "role_ref", "reset_ref", "observation_ref", "nonce_sha256"))):
            report.update(state="mismatch", reason="durable_nonce_event_binding_mismatch",
                revision_history=history)
            return report
    expected_run_sequences = set(range(receipt_start, current_revision + 1))
    if (len(run_sequences) != 3 or set(run_sequences) != expected_run_sequences or
            current_revision != manifest["base_revision"] + (4 if durable_nonce else 3)):
        report.update(state="incomplete", reason="run_event_suffix_not_exactly_bound",
            revision_history=history)
        return report
    by_sequence = {row["sequence"]: row for row in event_rows
        if isinstance(row, Mapping) and type(row.get("sequence")) is int and
        manifest["base_revision"] < row["sequence"] <= current_revision}
    for sequence, (event_type, receipt_hash) in run_sequences.items():
        row = by_sequence.get(sequence)
        payload = row.get("payload") if isinstance(row, Mapping) else None
        if (not isinstance(payload, Mapping) or row.get("type") != event_type or
                payload.get("receipt_sha256") != receipt_hash or
                payload.get("role_ref") != trace["role_ref"] or
                payload.get("reset_ref") != trace["reset_ref"] or
                payload.get("observation_ref") != trace["observation_ref"] or
                payload.get("nonce_sha256") != trace["nonce_sha256"]):
            report.update(state="mismatch", reason="event_history_receipt_digest_mismatch",
                revision_history=history)
            return report
    for row in event_rows:
        if not isinstance(row, Mapping):
            continue
        payload = row.get("payload")
        if (isinstance(payload, Mapping) and payload.get("nonce_sha256") == trace["nonce_sha256"] and
                row.get("sequence") not in (set(run_sequences) |
                    ({nonce_rows[0]["sequence"]} if durable_nonce else set()))):
            report.update(state="mismatch", reason="correlation_nonce_replay_detected",
                revision_history=history)
            return report

    points = manifest["candidate_nodes"]
    observed = [event["node_index"] for event in trace["events"]]
    expected_indices = list(range(len(points)))
    all_in_order = observed == expected_indices
    seen_node_refs = {event["node_ref"] for event in trace["events"]}
    sink = points[-1]
    sink_scope_observed = sink["scope_ref"] in coverage["observed_scope_refs"]
    if all_in_order:
        state = "matched_coordinates"
        relation = "ordered_runtime_coordinates_overlap_static_candidate"
        execution_basis = "ordered_coordinate_sequence_only"
    elif sink["node_ref"] not in seen_node_refs and not sink_scope_observed:
        state = "incomplete"
        relation = "not_established"
        execution_basis = "not_established"
    else:
        state = "partial_coordinates"
        relation = "not_established"
        execution_basis = "not_established"

    report.update(state=state, task_id=manifest["task_id"],
        base_revision=manifest["base_revision"], current_revision=current_revision,
        run_ref=trace["run_ref"], role_ref=trace["role_ref"], reset_ref=trace["reset_ref"],
        observation_ref=trace["observation_ref"], candidate_ref=manifest["candidate_ref"],
        selection_sha256=manifest["selection_sha256"], coordinate_relation=relation,
        execution_basis=execution_basis, observed_candidate_node_indices=observed,
        sink_function_scope_observed=sink_scope_observed,
        durable_nonce_consumption=("task_event_store_atomic" if durable_nonce else "not_established"),
        verifier_trust_domain_independent=False,
        negative_inference_allowed=False,
        effect_oracle_status=oracle["effect_status"], effect_type=oracle["effect_type"],
        reason=("sink_scope_not_observed_under_thread_scoped_coverage"
            if state == "incomplete" and not sink_scope_observed else None),
        coverage_method=coverage["coverage_method"], coverage_scope=coverage["coverage_scope"],
        loaded_code_origin="source_compiled_module_code_hash_match",
        revision_history=history, trace_receipt_sha256=digest(trace_receipt),
        coverage_receipt_sha256=digest(coverage_receipt), oracle_receipt_sha256=digest(oracle_receipt))
    return report


__all__ = ["validate_revision_window", "verify_runtime_lineage"]
