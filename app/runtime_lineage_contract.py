"""Typed contracts for fixture-only, value-free runtime coordinate evidence."""
from __future__ import annotations

import ast
import base64
import hashlib
import importlib.util
import json
import re
import sys
import types
import time
import uuid
from pathlib import Path
from typing import Mapping

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from . import repository_whitebox

MANIFEST_SCHEMA = "bba-runtime-coordinate-manifest-v3"
TOKEN_SCHEMA = "bba-runtime-coordinate-correlation-v3"
TRACE_SCHEMA = "bba-runtime-coordinate-trace-v3"
COVERAGE_SCHEMA = "bba-runtime-coordinate-coverage-v3"
ORACLE_SCHEMA = "bba-runtime-coordinate-oracle-v3"
MAX_TOKEN_SECONDS = 60
MAX_TRACE_EVENTS = 2048
MAX_COVERAGE_EVENTS = 8192
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_KEY_ID = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\Z")


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True,
        separators=(",", ":"), allow_nan=False).encode("ascii")


def digest(value) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _valid_hash(value) -> bool:
    return isinstance(value, str) and _HASH.fullmatch(value) is not None


def _valid_uuid(value) -> bool:
    return isinstance(value, str) and _UUID.fullmatch(value) is not None


def _file_ref(task_id: str, selection_sha256: str, path: str, file_sha256: str) -> str:
    body = json.dumps([task_id, selection_sha256, path, file_sha256],
        ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def _signature(body: dict, private_key: Ed25519PrivateKey, signer_key_id: str) -> dict:
    if not isinstance(private_key, Ed25519PrivateKey) or not _KEY_ID.fullmatch(signer_key_id or ""):
        raise ValueError("runtime_lineage_signer_invalid")
    return {"body": body, "signer_key_id": signer_key_id,
        "signature": base64.b64encode(private_key.sign(canonical_json(body))).decode("ascii")}


def verify_signed(receipt, public_keys: Mapping[str, Ed25519PublicKey], schema: str):
    if (not isinstance(receipt, dict) or set(receipt) != {"body", "signer_key_id", "signature"} or
            not isinstance(receipt.get("body"), dict) or not _KEY_ID.fullmatch(receipt.get("signer_key_id", ""))):
        return None
    key = public_keys.get(receipt["signer_key_id"])
    if not isinstance(key, Ed25519PublicKey):
        return None
    try:
        signature = base64.b64decode(receipt["signature"], validate=True)
        if len(signature) != 64:
            return None
        key.verify(signature, canonical_json(receipt["body"]))
    except (InvalidSignature, ValueError, TypeError):
        return None
    body = receipt["body"]
    if body.get("schema") != schema:
        return None
    return body


def _scope_descriptor(source: str, line: int) -> tuple[int, str]:
    tree = ast.parse(source)
    matches = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            end = getattr(node, "end_lineno", node.lineno)
            if node.lineno <= line <= end:
                name = getattr(node, "name", "<lambda>")
                matches.append((end - node.lineno, node.lineno, name))
    if not matches:
        raise ValueError("runtime_lineage_candidate_scope_unmapped")
    _, first_line, name = min(matches)
    return first_line, name


def _scope_ref(file_ref: str, source: str, line: int) -> str:
    first_line, name = _scope_descriptor(source, line)
    return digest(["python_scope_v1", file_ref, first_line, name])


def _code_sha256(code: types.CodeType) -> str:
    if not isinstance(code, types.CodeType):
        raise ValueError("runtime_lineage_compiled_code_invalid")
    def constant(value):
        if isinstance(value, types.CodeType):
            return {"code_sha256": _code_sha256(value)}
        if value is None or isinstance(value, (bool, int, str)):
            return value
        if isinstance(value, bytes):
            return {"bytes_hex": value.hex()}
        if isinstance(value, float):
            return {"float_hex": value.hex()}
        if isinstance(value, complex):
            return {"complex_hex": [value.real.hex(), value.imag.hex()]}
        if value is Ellipsis:
            return {"sentinel": "ellipsis"}
        if value is NotImplemented:
            return {"sentinel": "not_implemented"}
        if isinstance(value, tuple):
            return {"tuple": [constant(item) for item in value]}
        if isinstance(value, frozenset):
            items = [constant(item) for item in value]
            return {"frozenset": sorted(items, key=canonical_json)}
        raise ValueError("runtime_lineage_code_constant_unsupported")

    line_table = getattr(code, "co_linetable", None)
    if line_table is None:
        line_table = getattr(code, "co_lnotab", b"")
    payload = {
        "filename": code.co_filename, "name": code.co_name,
        "qualname": getattr(code, "co_qualname", code.co_name),
        "firstlineno": code.co_firstlineno, "bytecode_hex": code.co_code.hex(),
        "constants": [constant(value) for value in code.co_consts],
        "names": list(code.co_names), "varnames": list(code.co_varnames),
        "freevars": list(code.co_freevars), "cellvars": list(code.co_cellvars),
        "argcount": code.co_argcount, "posonlyargcount": code.co_posonlyargcount,
        "kwonlyargcount": code.co_kwonlyargcount, "nlocals": code.co_nlocals,
        "stacksize": code.co_stacksize, "flags": code.co_flags,
        "linetable_hex": line_table.hex(),
        "exceptiontable_hex": getattr(code, "co_exceptiontable", b"").hex(),
    }
    return digest(payload)


def python_runtime_sha256() -> str:
    return digest({"implementation": sys.implementation.name,
        "version": list(sys.version_info[:3]), "optimization": sys.flags.optimize,
        "bytecode_magic": importlib.util.MAGIC_NUMBER.hex()})


def _nested_code_objects(code: types.CodeType):
    yield code
    for value in code.co_consts:
        if isinstance(value, types.CodeType):
            yield from _nested_code_objects(value)


def build_instrumentation_manifest(*, task_id: str, base_revision: int,
        selection_id: str, source_event_sequence: int, selected_files: list[dict], analysis: dict,
        candidate_index: int, runtime_files: Mapping[str, str | Path],
        fixture_sha256: str, build_sha256: str, deployment_sha256: str,
        authorization_sha256: str, dependency_selection_sha256: str | None,
        signer_key_id: str, private_key: Ed25519PrivateKey):
    """Bind a complete static CPG candidate to exact local runtime files.

    Source text is consumed only to revalidate the repository analysis and is
    never copied into the returned manifest.
    """
    binding, selected = repository_whitebox.validate_selection(task_id, selection_id, selected_files)
    if (not isinstance(analysis, dict) or analysis.get("binding") != binding or
            not repository_whitebox._valid_receipt(analysis, binding) or
            type(base_revision) is not int or base_revision < 0 or
            type(source_event_sequence) is not int or source_event_sequence < 1 or source_event_sequence > base_revision or
            not all(_valid_hash(item) for item in
                (fixture_sha256, build_sha256, deployment_sha256, authorization_sha256)) or
            not _valid_hash(dependency_selection_sha256) or
            type(candidate_index) is not int or candidate_index < 0 or
            candidate_index >= len(analysis.get("taint_paths", []))):
        raise ValueError("runtime_lineage_manifest_input_incomplete")
    candidate = analysis["taint_paths"][candidate_index]
    if (candidate.get("evidence_kind") != "ordered_cpg_path" or
            candidate.get("evidence_state") != "complete" or
            len(candidate.get("path_nodes", [])) < 3 or
            len({node.get("file_path") for node in candidate["path_nodes"]}) < 2 or
            len(candidate.get("ordered_relations", [])) != len(candidate["path_nodes"]) - 1):
        raise ValueError("runtime_lineage_requires_complete_cross_file_cpg_candidate")
    selected_hashes = {row["path"]: row["sha256"] for row in binding["files"]}
    runtime_paths = {}
    for path in {node["file_path"] for node in candidate["path_nodes"]}:
        runtime_path = Path(runtime_files[path])
        if runtime_path.is_symlink():
            raise ValueError("runtime_lineage_source_symlink_rejected")
        try:
            resolved = runtime_path.resolve(strict=True)
            actual_hash = hashlib.sha256(resolved.read_bytes()).hexdigest()
        except (OSError, RuntimeError):
            raise ValueError("runtime_lineage_source_file_unavailable") from None
        if selected_hashes.get(path) != actual_hash:
            raise ValueError("runtime_lineage_source_hash_mismatch")
        runtime_paths[_file_ref(task_id, binding["selection_sha256"], path, actual_hash)] = resolved
    if len(runtime_paths) < 2:
        raise ValueError("runtime_lineage_cross_file_sources_required")

    candidate_file_refs = {}
    compiled_modules = {}
    nested_by_file = {}
    for path in {node["file_path"] for node in candidate["path_nodes"]}:
        file_hash = selected_hashes[path]
        file_ref = _file_ref(task_id, binding["selection_sha256"], path, file_hash)
        filename = str(runtime_paths[file_ref])
        try:
            module_code = compile(selected[path], filename, "exec", dont_inherit=True,
                optimize=sys.flags.optimize)
        except (SyntaxError, TypeError, ValueError):
            raise ValueError("runtime_lineage_source_compile_failed") from None
        candidate_file_refs[path] = file_ref
        compiled_modules[file_ref] = _code_sha256(module_code)
        nested_by_file[file_ref] = list(_nested_code_objects(module_code))

    points = []
    scopes = {}
    for index, node in enumerate(candidate["path_nodes"]):
        path = node["file_path"]
        source = selected[path]
        file_hash = selected_hashes[path]
        ref = _file_ref(task_id, binding["selection_sha256"], path, file_hash)
        if node.get("file_ref") != ref or node.get("index") != index:
            raise ValueError("runtime_lineage_candidate_file_binding_mismatch")
        scope_ref = _scope_ref(ref, source, node["line"])
        scope_start, scope_name = _scope_descriptor(source, node["line"])
        matching_code = [code for code in nested_by_file[ref]
            if code.co_firstlineno == scope_start and code.co_name == scope_name]
        if len(matching_code) != 1:
            raise ValueError("runtime_lineage_scope_code_ambiguous")
        scope_code_sha256 = _code_sha256(matching_code[0])
        scopes[scope_ref] = {"file_ref": ref, "file_sha256": file_hash,
            "code_sha256": scope_code_sha256}
        points.append({"index": index,
            "node_ref": digest([candidate["evidence_hash"], index, node]),
            "file_ref": ref, "file_sha256": file_hash,
            "line": node["line"], "end_line": node["end_line"],
            "scope_ref": scope_ref, "code_sha256": scope_code_sha256,
            "node_role": "source" if index == 0 else "sink" if index == len(candidate["path_nodes"]) - 1 else "intermediate"})
    body = {
        "schema": MANIFEST_SCHEMA, "manifest_id": str(uuid.uuid4()),
        "task_id": task_id, "base_revision": base_revision,
        "selection_sha256": binding["selection_sha256"],
        "source_event_sequence": source_event_sequence,
        "candidate_ref": digest([task_id, binding["selection_sha256"], candidate["evidence_hash"], candidate_index]),
        "candidate_digest": candidate["evidence_hash"],
        "candidate_node_count": len(points), "candidate_nodes": points,
        "expected_scope_refs": sorted(scopes), "scope_bindings": scopes,
        "file_bindings": sorted([{"file_ref": candidate_file_refs[path],
            "file_sha256": selected_hashes[path],
            "module_code_sha256": compiled_modules[candidate_file_refs[path]]}
            for path in candidate_file_refs], key=lambda row: row["file_ref"]),
        "fixture_sha256": fixture_sha256, "build_sha256": build_sha256,
        "deployment_sha256": deployment_sha256,
        "authorization_sha256": authorization_sha256,
        "dependency_selection_sha256": dependency_selection_sha256,
        "python_runtime_sha256": python_runtime_sha256(),
        "coverage_scope": "python_coordinate_trace_plus_function_entry_profile_same_thread_only_v3",
        "created_at": int(time.time()), "signer_key_id": signer_key_id,
    }
    body["manifest_sha256"] = digest(body)
    return _signature(body, private_key, signer_key_id), runtime_paths


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,8192}", value):
        raise ValueError("runtime_lineage_token_invalid")
    data = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    if _b64url(data) != value:
        raise ValueError("runtime_lineage_token_invalid")
    return data


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_key")
        result[key] = value
    return result


def issue_request_token(manifest_receipt: dict, *, run_ref: str, role_ref: str,
        reset_ref: str, observation_ref: str, signer_key_id: str,
        private_key: Ed25519PrivateKey, now: int | None = None, ttl_seconds: int = 30) -> str:
    manifest = manifest_receipt.get("body") if isinstance(manifest_receipt, dict) else None
    if (not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA or
            manifest.get("manifest_sha256") != digest({key: value for key, value in manifest.items()
                if key != "manifest_sha256"}) or
            not _valid_hash(manifest.get("dependency_selection_sha256")) or
            not _valid_hash(manifest.get("python_runtime_sha256")) or
            not all(_valid_uuid(value) for value in (run_ref, role_ref, reset_ref, observation_ref)) or
            type(ttl_seconds) is not int or not 1 <= ttl_seconds <= MAX_TOKEN_SECONDS):
        raise ValueError("runtime_lineage_token_binding_invalid")
    issued_at = int(time.time()) if now is None else now
    body = {"schema": TOKEN_SCHEMA, "task_id": manifest["task_id"],
        "base_revision": manifest["base_revision"],
        "selection_sha256": manifest["selection_sha256"],
        "dependency_selection_sha256": manifest.get("dependency_selection_sha256"),
        "manifest_sha256": manifest["manifest_sha256"],
        "python_runtime_sha256": manifest["python_runtime_sha256"],
        "fixture_sha256": manifest["fixture_sha256"], "build_sha256": manifest["build_sha256"],
        "deployment_sha256": manifest["deployment_sha256"],
        "authorization_sha256": manifest["authorization_sha256"],
        "run_ref": run_ref, "role_ref": role_ref, "reset_ref": reset_ref,
        "observation_ref": observation_ref,
        "nonce_sha256": hashlib.sha256(uuid.uuid4().bytes).hexdigest(),
        "issued_at": issued_at, "expires_at": issued_at + ttl_seconds,
        "signer_key_id": signer_key_id}
    if not _KEY_ID.fullmatch(signer_key_id or "") or not isinstance(private_key, Ed25519PrivateKey):
        raise ValueError("runtime_lineage_token_signer_invalid")
    payload = canonical_json(body)
    return _b64url(payload) + "." + _b64url(private_key.sign(payload))


def verify_request_token(token: str, public_keys: Mapping[str, Ed25519PublicKey], *, now: int | None = None) -> dict:
    if not isinstance(token, str) or len(token) > 12288 or token.count(".") != 1:
        raise ValueError("runtime_lineage_token_invalid")
    encoded, signature_part = token.split(".")
    raw, signature = _b64url_decode(encoded), _b64url_decode(signature_part)
    try:
        body = json.loads(raw.decode("ascii"), object_pairs_hook=_reject_duplicate_keys)
    except (ValueError, UnicodeError, json.JSONDecodeError):
        raise ValueError("runtime_lineage_token_invalid") from None
    if not isinstance(body, dict) or canonical_json(body) != raw or body.get("schema") != TOKEN_SCHEMA:
        raise ValueError("runtime_lineage_token_invalid")
    key = public_keys.get(body.get("signer_key_id"))
    try:
        if not isinstance(key, Ed25519PublicKey) or len(signature) != 64:
            raise InvalidSignature
        key.verify(signature, raw)
    except (InvalidSignature, ValueError, TypeError):
        raise ValueError("runtime_lineage_token_untrusted") from None
    current = int(time.time()) if now is None else now
    expected_fields = {"schema", "task_id", "base_revision", "selection_sha256",
        "dependency_selection_sha256", "manifest_sha256", "fixture_sha256", "build_sha256",
        "deployment_sha256", "authorization_sha256", "python_runtime_sha256", "run_ref", "role_ref", "reset_ref",
        "observation_ref", "nonce_sha256", "issued_at", "expires_at", "signer_key_id"}
    if (set(body) != expected_fields or
            type(body.get("issued_at")) is not int or type(body.get("expires_at")) is not int or
            body["expires_at"] <= current or body["issued_at"] > current + 2 or
            body["expires_at"] - body["issued_at"] > MAX_TOKEN_SECONDS or
            not all(_valid_uuid(body.get(name)) for name in
                ("task_id", "run_ref", "role_ref", "reset_ref", "observation_ref")) or
            type(body.get("base_revision")) is not int or body["base_revision"] < 0 or
            not all(_valid_hash(body.get(name)) for name in
                ("selection_sha256", "dependency_selection_sha256", "manifest_sha256",
                 "fixture_sha256", "build_sha256", "deployment_sha256",
                 "authorization_sha256", "python_runtime_sha256", "nonce_sha256"))):
        raise ValueError("runtime_lineage_token_expired_or_incomplete")
    return body


def issue_typed_oracle_receipt(binding: dict, *, event_sequence: int, effect_status: str,
        effect_type: str, reset_attestation_sha256: str, fixture_instance_ref: str,
        trace_receipt_sha256: str, coverage_receipt_sha256: str,
        baseline_clean: bool, teardown_verified: bool, signer_key_id: str,
        private_key: Ed25519PrivateKey) -> dict:
    if (not isinstance(binding, dict) or type(event_sequence) is not int or
            event_sequence <= binding.get("base_revision", -1) or
            not _valid_hash(reset_attestation_sha256) or not _valid_uuid(fixture_instance_ref) or
            not _valid_hash(trace_receipt_sha256) or not _valid_hash(coverage_receipt_sha256) or
            baseline_clean is not True or teardown_verified is not True):
        raise ValueError("runtime_lineage_oracle_sequence_or_reset_invalid")
    if effect_status not in {"effect_observed", "no_effect_observed", "not_evaluated"}:
        raise ValueError("runtime_lineage_oracle_status_invalid")
    if effect_type not in {"logic_state_transition", "dom_script_execution", "response_shape_change"}:
        raise ValueError("runtime_lineage_oracle_type_invalid")
    body = {"schema": ORACLE_SCHEMA, "task_id": binding["task_id"],
        "base_revision": binding["base_revision"], "run_ref": binding["run_ref"],
        "role_ref": binding["role_ref"], "reset_ref": binding["reset_ref"],
        "observation_ref": binding["observation_ref"],
        "selection_sha256": binding["selection_sha256"],
        "dependency_selection_sha256": binding["dependency_selection_sha256"],
        "manifest_sha256": binding["manifest_sha256"],
        "python_runtime_sha256": binding["python_runtime_sha256"],
        "fixture_sha256": binding["fixture_sha256"], "build_sha256": binding["build_sha256"],
        "deployment_sha256": binding["deployment_sha256"],
        "authorization_sha256": binding["authorization_sha256"],
        "nonce_sha256": binding["nonce_sha256"],
        "event_sequence": event_sequence, "event_revision": event_sequence,
        "event_type": "runtime_lineage_oracle",
        "effect_status": effect_status, "effect_type": effect_type,
        "reset_attestation_sha256": reset_attestation_sha256,
        "trace_receipt_sha256": trace_receipt_sha256,
        "coverage_receipt_sha256": coverage_receipt_sha256,
        "fixture_instance_ref": fixture_instance_ref, "fresh_reset": True,
        "baseline_clean": baseline_clean, "teardown_verified": teardown_verified,
        "evaluation_only": True, "finding_authority": False,
        "issued_at": int(time.time()), "signer_key_id": signer_key_id}
    return _signature(body, private_key, signer_key_id)
