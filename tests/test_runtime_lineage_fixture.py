"""Fresh loopback controls for value-free static/runtime coordinate joins."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib
import json
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from app import repository_whitebox
from app.runtime_lineage_contract import (
    _signature, build_instrumentation_manifest, digest, issue_request_token,
    issue_typed_oracle_receipt, verify_request_token,
)
from app.runtime_lineage_producer import PythonCallCoverageSupervisor, PythonCoordinateProducer
from app.runtime_lineage_verifier import verify_runtime_lineage


TASK_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
SELECTION_ID = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
OTHER_TASK_ID = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
_FIXED_HASH = lambda label: hashlib.sha256(label.encode("utf-8")).hexdigest()


def _fixture_files(*, repaired: bool = False) -> list[dict]:
    service_body = ('''\
from repos.account_repo import AccountRepo

class WalletService:
    def process_withdrawal(self, acc_id, amount, mode, feature_enabled):
        if feature_enabled:
            pass
        if mode == "skip":
            return "neutral"
        repo = AccountRepo()
        return repo.deduct_balance(acc_id, amount)
''' if not repaired else '''\
class WalletService:
    def process_withdrawal(self, acc_id, amount, mode, feature_enabled):
        if feature_enabled:
            pass
        return "neutral"
''')
    return [
        {"path": "controllers/wallet_api.py", "source": '''\
from services.wallet_service import WalletService

def handle_withdraw_request(user_input_id, amount, mode, feature_enabled):
    service = WalletService()
    return service.process_withdrawal(user_input_id, amount, mode, feature_enabled)
'''},
        {"path": "services/wallet_service.py", "source": service_body},
        {"path": "repos/account_repo.py", "source": '''\
class _FixtureStore:
    def __init__(self):
        self.effect_count = 0

    def execute(self, _fixed_operation, _amount, _acc_id):
        self.effect_count += 1
        return self.effect_count

store = _FixtureStore()

class AccountRepo:
    def deduct_balance(self, acc_id, amount):
        return store.execute("SYNTHETIC_FIXED_OPERATION", amount, acc_id)
'''},
    ]


@pytest.fixture(scope="module")
def keys():
    private = {
        "manifest": Ed25519PrivateKey.generate(),
        "correlation": Ed25519PrivateKey.generate(),
        "trace": Ed25519PrivateKey.generate(),
        "coverage": Ed25519PrivateKey.generate(),
        "oracle": Ed25519PrivateKey.generate(),
    }
    public = {name: key.public_key() for name, key in private.items()}
    ids = {name: f"runtime-{name}" for name in private}
    return {"private": private, "public": public, "ids": ids}


@pytest.fixture(scope="module")
def static_case():
    files = _fixture_files()
    analysis = repository_whitebox.analyze_selection(TASK_ID, SELECTION_ID, files, timeout=30)
    assert analysis["status"] == "static_candidate_analysis", analysis
    candidates = [(index, row) for index, row in enumerate(analysis.get("taint_paths", []))
        if row.get("evidence_kind") == "ordered_cpg_path" and
        row.get("evidence_state") == "complete" and len(row.get("path_nodes", [])) >= 3 and
        row.get("sink_file") == "repos/account_repo.py" and
        len({node.get("file_path") for node in row["path_nodes"]}) >= 2]
    assert candidates, analysis.get("taint_paths")
    return files, analysis, candidates[0][0], candidates[0][1]


def _write_source_tree(root: Path, files: list[dict]) -> dict[str, Path]:
    runtime_files = {}
    for row in files:
        path = root / Path(row["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(row["source"].encode("utf-8"))
        runtime_files[row["path"]] = path
    for package in ("controllers", "services", "repos"):
        (root / package / "__init__.py").write_bytes(b"")
    return runtime_files


def _fresh_import_scope(root: Path):
    names = ("controllers", "services", "repos")
    previous = {name: module for name, module in list(sys.modules.items())
        if any(name == root_name or name.startswith(root_name + ".") for root_name in names)}
    for name in list(previous):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    return previous


def _restore_import_scope(root: Path, previous: dict):
    names = ("controllers", "services", "repos")
    for name in list(sys.modules):
        if any(name == root_name or name.startswith(root_name + ".") for root_name in names):
            sys.modules.pop(name, None)
    for name, module in previous.items():
        sys.modules[name] = module
    try:
        sys.path.remove(str(root))
    except ValueError:
        pass
    importlib.invalidate_caches()


def _manifest(root: Path, files: list[dict], analysis: dict, candidate_index: int,
        keys: dict):
    runtime_files = _write_source_tree(root, files)
    receipt, runtime_paths = build_instrumentation_manifest(
        task_id=TASK_ID, base_revision=2, selection_id=SELECTION_ID,
        source_event_sequence=1, selected_files=files, analysis=analysis,
        candidate_index=candidate_index, runtime_files=runtime_files,
        fixture_sha256=_FIXED_HASH("loopback-fixture-v2"),
        build_sha256=_FIXED_HASH("fixture-build-v2"),
        deployment_sha256=_FIXED_HASH("ephemeral-loopback-deployment-v2"),
        authorization_sha256=_FIXED_HASH("authorized-test-fixture-v2"),
        dependency_selection_sha256=_FIXED_HASH("no-external-dependencies-v2"),
        signer_key_id=keys["ids"]["manifest"], private_key=keys["private"]["manifest"])
    return receipt, runtime_paths


def _event_rows(manifest: dict, receipts: tuple[dict, dict, dict]) -> list[dict]:
    protected_keys = ("selection_sha256", "dependency_selection_sha256", "authorization_sha256",
        "fixture_sha256", "build_sha256", "deployment_sha256", "manifest_sha256",
        "python_runtime_sha256")
    rows = []
    for receipt in receipts:
        body = receipt["body"]
        payload = {key: manifest["body"][key] for key in protected_keys}
        payload.update({key: body[key] for key in
            ("run_ref", "role_ref", "reset_ref", "observation_ref", "nonce_sha256")})
        payload.update(event_type=body["event_type"], receipt_sha256=digest(receipt))
        rows.append({"task_id": body["task_id"], "sequence": body["event_sequence"],
            "revision": body["event_revision"], "type": body["event_type"], "payload": payload})
    return sorted(rows, key=lambda row: row["sequence"])


def _run_role(tmp_path: Path, *, role: str, mode: str, canary: str,
        files: list[dict], analysis: dict, candidate_index: int, keys: dict,
        spawn_thread: bool = False) -> dict:
    root = tmp_path / role
    manifest_receipt, runtime_paths = _manifest(root, files, analysis, candidate_index, keys)
    now = int(time.time())
    run_ref, role_ref, reset_ref, observation_ref = (str(uuid.uuid4()) for _ in range(4))
    token = issue_request_token(manifest_receipt, run_ref=run_ref, role_ref=role_ref,
        reset_ref=reset_ref, observation_ref=observation_ref,
        signer_key_id=keys["ids"]["correlation"], private_key=keys["private"]["correlation"],
        now=now, ttl_seconds=30)
    correlation_keys = {keys["ids"]["correlation"]: keys["public"]["correlation"]}
    binding = verify_request_token(token, correlation_keys, now=now)
    producer = PythonCoordinateProducer(manifest_receipt,
        manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]},
        runtime_paths=runtime_paths, private_key=keys["private"]["trace"],
        signer_key_id=keys["ids"]["trace"], correlation_public_keys=correlation_keys)
    supervisor = PythonCallCoverageSupervisor(manifest_receipt,
        manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]},
        runtime_paths=runtime_paths, private_key=keys["private"]["coverage"],
        signer_key_id=keys["ids"]["coverage"], correlation_public_keys=correlation_keys)
    previous = _fresh_import_scope(root)
    handler_calls = 0
    result_state = {"typed_state": "not_evaluated"}

    def action():
        async def handle_client(reader, writer):
            nonlocal handler_calls
            raw_headers = await reader.readuntil(b"\r\n\r\n")
            first_line, *header_lines = raw_headers.split(b"\r\n")
            headers = {}
            for line in header_lines:
                if b":" in line:
                    name, value = line.split(b":", 1)
                    headers[name.decode("ascii").lower()] = value.decode("ascii").strip()
            request_binding = verify_request_token(headers["x-bba-correlation"],
                correlation_keys, now=now)
            if request_binding["observation_ref"] != observation_ref:
                raise AssertionError("fixture_request_observation_binding_mismatch")
            target = first_line.decode("ascii").split(" ")[1]
            query = parse_qs(urlsplit(target).query, keep_blank_values=True)
            from controllers.wallet_api import handle_withdraw_request
            from repos import account_repo
            handler_calls += 1
            outcome = handle_withdraw_request(
                query["acc_id"][0], query["amount"][0], query["mode"][0],
                query["feature_enabled"][0] == "enabled")
            result_state["typed_state"] = ("effect_observed" if account_repo.store.effect_count else
                "no_effect_observed")
            response_body = json.dumps({"typed_state": result_state["typed_state"]},
                separators=(",", ":")).encode("ascii")
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                str(len(response_body)).encode("ascii") + b"\r\nConnection: close\r\n\r\n" + response_body)
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async def serve_one_request():
            server = await asyncio.start_server(handle_client, "127.0.0.1", 0, limit=8192)
            try:
                port = server.sockets[0].getsockname()[1]
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                path = "/?" + urlencode({"acc_id": canary, "amount": "fixed-amount",
                    "mode": mode, "feature_enabled": "enabled"})
                request = (f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n" +
                    f"X-BBA-Correlation: {token}\r\nConnection: close\r\n\r\n")
                writer.write(request.encode("ascii"))
                await writer.drain()
                response = await reader.read()
                writer.close()
                await writer.wait_closed()
                body = response.split(b"\r\n\r\n", 1)[1]
                return json.loads(body.decode("ascii"))["typed_state"]
            finally:
                server.close()
                await server.wait_closed()

        typed_state = asyncio.run(serve_one_request())
        if spawn_thread:
            worker = threading.Thread(target=lambda: None)
            worker.start()
            worker.join()
        return typed_state

    try:
        _, trace_receipt, coverage_receipt = supervisor.capture(token, producer, action,
            coverage_event_sequence=4, trace_event_sequence=3, now=now)
    finally:
        _restore_import_scope(root, previous)
    effect_status = result_state["typed_state"]
    oracle_receipt = issue_typed_oracle_receipt(binding, event_sequence=5,
        effect_status=effect_status, effect_type="logic_state_transition",
        reset_attestation_sha256=_FIXED_HASH(f"fresh-reset-{role}"),
        fixture_instance_ref=str(uuid.uuid4()),
        trace_receipt_sha256=digest(trace_receipt), coverage_receipt_sha256=digest(coverage_receipt),
        baseline_clean=True, teardown_verified=True,
        signer_key_id=keys["ids"]["oracle"], private_key=keys["private"]["oracle"])
    event_rows = _event_rows(manifest_receipt, (trace_receipt, coverage_receipt, oracle_receipt))
    current_protected = {key: manifest_receipt["body"][key] for key in (
        "selection_sha256", "dependency_selection_sha256", "authorization_sha256",
        "fixture_sha256", "build_sha256", "deployment_sha256", "manifest_sha256",
        "python_runtime_sha256")}
    report = verify_runtime_lineage(manifest_receipt=manifest_receipt,
        trace_receipt=trace_receipt, coverage_receipt=coverage_receipt,
        oracle_receipt=oracle_receipt,
        manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]},
        runtime_public_keys={keys["ids"]["trace"]: keys["public"]["trace"]},
        coverage_public_keys={keys["ids"]["coverage"]: keys["public"]["coverage"]},
        oracle_public_keys={keys["ids"]["oracle"]: keys["public"]["oracle"]},
        current_revision=5, event_rows=event_rows, current_protected=current_protected)
    return {"manifest": manifest_receipt, "runtime_paths": runtime_paths, "token": token,
        "producer": producer, "supervisor": supervisor, "trace": trace_receipt,
        "coverage": coverage_receipt, "oracle": oracle_receipt, "event_rows": event_rows,
        "current_protected": current_protected, "report": report,
        "handler_calls": handler_calls, "action_result": result_state["typed_state"],
        "observation_ref": observation_ref, "role_ref": role_ref}


def _verify_again(case: dict, keys: dict, *, trace=None, coverage=None, oracle=None,
        event_rows=None) -> dict:
    return verify_runtime_lineage(manifest_receipt=case["manifest"],
        trace_receipt=trace or case["trace"], coverage_receipt=coverage or case["coverage"],
        oracle_receipt=oracle or case["oracle"],
        manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]},
        runtime_public_keys={keys["ids"]["trace"]: keys["public"]["trace"]},
        coverage_public_keys={keys["ids"]["coverage"]: keys["public"]["coverage"]},
        oracle_public_keys={keys["ids"]["oracle"]: keys["public"]["oracle"]},
        current_revision=5, event_rows=case["event_rows"] if event_rows is None else event_rows,
        current_protected=case["current_protected"])


def test_loopback_fresh_candidate_reference_negative_and_raw_value_firewall(
        tmp_path, static_case, keys):
    files, analysis, candidate_index, candidate = static_case
    candidate_value = "LOCAL_CANARY_CANDIDATE_7fb13d"
    reference_value = "LOCAL_CANARY_REFERENCE_b8420c"
    negative_value = "LOCAL_CANARY_NEGATIVE_aa9f12"
    candidate_run = _run_role(tmp_path, role="candidate", mode="go", canary=candidate_value,
        files=files, analysis=analysis, candidate_index=candidate_index, keys=keys)
    reference_run = _run_role(tmp_path, role="reference", mode="go", canary=reference_value,
        files=files, analysis=analysis, candidate_index=candidate_index, keys=keys)
    negative_run = _run_role(tmp_path, role="matched-negative", mode="skip", canary=negative_value,
        files=files, analysis=analysis, candidate_index=candidate_index, keys=keys)

    for run in (candidate_run, reference_run):
        assert run["handler_calls"] == 1
        assert run["action_result"] == "effect_observed"
        assert run["report"]["state"] == "matched_coordinates", run["report"].get("reason")
        assert run["report"]["coordinate_relation"] == "ordered_runtime_coordinates_overlap_static_candidate"
        assert run["report"]["execution_basis"] == "ordered_coordinate_sequence_only"
        assert run["report"]["value_continuity"] == "not_established"
        assert run["report"]["finding_authority"] is False
        assert run["report"]["promotion_allowed"] is False
    assert candidate_run["report"]["observed_candidate_node_indices"] == \
        reference_run["report"]["observed_candidate_node_indices"]
    service_source = next(row["source"] for row in files
        if row["path"] == "services/wallet_service.py")
    unrelated_guard_line = next(index for index, line in enumerate(service_source.splitlines(), 1)
        if line.strip() == "if feature_enabled:")
    service_file_hash = hashlib.sha256(service_source.encode("utf-8")).hexdigest()
    service_file_ref = next(row["file_ref"] for row in candidate_run["manifest"]["body"]["file_bindings"]
        if row["file_sha256"] == service_file_hash)
    assert all(not (event["file_ref"] == service_file_ref and event["line"] == unrelated_guard_line)
        for event in candidate_run["trace"]["body"]["events"])
    assert candidate["guard_coverage"] == "not_semantically_evaluated"

    assert negative_run["handler_calls"] == 1
    assert negative_run["action_result"] == "no_effect_observed"
    assert negative_run["report"]["state"] == "incomplete", negative_run["report"]
    assert negative_run["report"]["reason"] == "sink_scope_not_observed_under_thread_scoped_coverage"
    assert negative_run["report"]["coordinate_relation"] == "not_established"
    assert negative_run["report"]["negative_inference_allowed"] is False
    assert negative_run["report"]["effect_oracle_status"] == "no_effect_observed"

    serialized = json.dumps([candidate_run["trace"], candidate_run["coverage"],
        candidate_run["oracle"], candidate_run["report"], reference_run["trace"],
        negative_run["trace"]], sort_keys=True)
    for raw in (candidate_value, reference_value, negative_value, "fixed-amount"):
        assert raw not in serialized
    assert candidate_run["report"]["coverage_trust_scope"] == \
        "same_process_second_channel_not_independent_trust_domain"


def test_revision_gap_or_signed_truncation_cannot_become_a_negative_or_positive(
        tmp_path, static_case, keys):
    files, analysis, candidate_index, _ = static_case
    run = _run_role(tmp_path, role="gap-control", mode="go", canary="LOCAL_CANARY_GAP_601e",
        files=files, analysis=analysis, candidate_index=candidate_index, keys=keys)
    assert run["report"]["state"] == "matched_coordinates", run["report"].get("reason")
    missing_middle = [row for row in run["event_rows"] if row["sequence"] != 4]
    gap_report = _verify_again(run, keys, event_rows=missing_middle)
    assert gap_report["state"] == "incomplete"
    assert gap_report["reason"] == "event_history_gap_or_missing_page"

    truncated_trace_body = copy.deepcopy(run["trace"]["body"])
    truncated_trace_body["events_dropped"] = 1
    truncated_trace_body["truncated"] = True
    truncated_trace = _signature(truncated_trace_body, keys["private"]["trace"], keys["ids"]["trace"])
    adjusted_coverage_body = copy.deepcopy(run["coverage"]["body"])
    adjusted_coverage_body["trace_receipt_sha256"] = digest(truncated_trace)
    adjusted_coverage = _signature(adjusted_coverage_body, keys["private"]["coverage"],
        keys["ids"]["coverage"])
    adjusted_oracle_body = copy.deepcopy(run["oracle"]["body"])
    adjusted_oracle_body["trace_receipt_sha256"] = digest(truncated_trace)
    adjusted_oracle_body["coverage_receipt_sha256"] = digest(adjusted_coverage)
    adjusted_oracle = _signature(adjusted_oracle_body, keys["private"]["oracle"], keys["ids"]["oracle"])
    adjusted_rows = _event_rows(run["manifest"], (truncated_trace, adjusted_coverage, adjusted_oracle))
    truncated_report = _verify_again(run, keys, trace=truncated_trace,
        coverage=adjusted_coverage, oracle=adjusted_oracle, event_rows=adjusted_rows)
    assert truncated_report["state"] == "incomplete"
    assert truncated_report["reason"] == "trace_coverage_or_oracle_contract_incomplete"

    changed_code_trace_body = copy.deepcopy(run["trace"]["body"])
    changed_code_trace_body["events"][0]["code_sha256"] = "0" * 64
    changed_code_trace = _signature(changed_code_trace_body,
        keys["private"]["trace"], keys["ids"]["trace"])
    changed_code_coverage_body = copy.deepcopy(run["coverage"]["body"])
    changed_code_coverage_body["trace_receipt_sha256"] = digest(changed_code_trace)
    changed_code_coverage = _signature(changed_code_coverage_body,
        keys["private"]["coverage"], keys["ids"]["coverage"])
    changed_code_oracle_body = copy.deepcopy(run["oracle"]["body"])
    changed_code_oracle_body["trace_receipt_sha256"] = digest(changed_code_trace)
    changed_code_oracle_body["coverage_receipt_sha256"] = digest(changed_code_coverage)
    changed_code_oracle = _signature(changed_code_oracle_body,
        keys["private"]["oracle"], keys["ids"]["oracle"])
    changed_code_rows = _event_rows(run["manifest"],
        (changed_code_trace, changed_code_coverage, changed_code_oracle))
    changed_code_report = _verify_again(run, keys, trace=changed_code_trace,
        coverage=changed_code_coverage, oracle=changed_code_oracle, event_rows=changed_code_rows)
    assert changed_code_report["state"] == "incomplete"
    assert changed_code_report["reason"] == "trace_coverage_or_oracle_contract_incomplete"


def test_thread_start_invalidates_thread_scoped_coverage(tmp_path, static_case, keys):
    files, analysis, candidate_index, _ = static_case
    run = _run_role(tmp_path, role="thread-control", mode="go",
        canary="LOCAL_CANARY_THREAD_f304", files=files, analysis=analysis,
        candidate_index=candidate_index, keys=keys, spawn_thread=True)
    assert run["coverage"]["body"]["thread_start_calls"] == 1
    assert run["coverage"]["body"]["thread_scope_complete"] is False
    assert run["report"]["state"] == "incomplete"
    assert run["report"]["reason"] == "trace_coverage_or_oracle_contract_incomplete"


def test_cross_role_oracle_claim_replay_and_source_version_fail_closed(tmp_path, static_case, keys):
    files, analysis, candidate_index, _ = static_case
    run = _run_role(tmp_path, role="binding-control", mode="go", canary="LOCAL_CANARY_BIND_9fd2",
        files=files, analysis=analysis, candidate_index=candidate_index, keys=keys)

    cross_role_body = copy.deepcopy(run["trace"]["body"])
    cross_role_body["role_ref"] = str(uuid.uuid4())
    cross_role_trace = _signature(cross_role_body, keys["private"]["trace"], keys["ids"]["trace"])
    cross_role_report = _verify_again(run, keys, trace=cross_role_trace)
    assert cross_role_report["state"] == "mismatch"

    false_reset_body = copy.deepcopy(run["oracle"]["body"])
    false_reset_body["fresh_reset"] = False
    false_reset_oracle = _signature(false_reset_body, keys["private"]["oracle"], keys["ids"]["oracle"])
    false_reset_report = _verify_again(run, keys, oracle=false_reset_oracle)
    assert false_reset_report["state"] == "incomplete"

    with pytest.raises(ValueError, match="role_already_used"):
        run["supervisor"].capture(run["token"], run["producer"], lambda: None,
            coverage_event_sequence=7, trace_event_sequence=6)

    # A fresh verifier instance cannot turn the same role's persisted receipts
    # into a second valid suffix; duplicate nonce use is rejected in task history.
    replay_rows = copy.deepcopy(run["event_rows"])
    replay_rows.extend(copy.deepcopy(run["event_rows"]))
    replay_report = _verify_again(run, keys, event_rows=replay_rows)
    assert replay_report["state"] in {"mismatch", "incomplete"}
    prior_nonce_reuse = copy.deepcopy(run["event_rows"][0])
    prior_nonce_reuse["sequence"] = 1
    prior_nonce_reuse["revision"] = 1
    nonce_report = _verify_again(run, keys,
        event_rows=[prior_nonce_reuse, *run["event_rows"]])
    assert nonce_report["state"] == "mismatch"
    assert nonce_report["reason"] == "correlation_nonce_replay_detected"

    aliased_coverage = _signature(copy.deepcopy(run["coverage"]["body"]),
        keys["private"]["trace"], keys["ids"]["coverage"])
    aliased_oracle_body = copy.deepcopy(run["oracle"]["body"])
    aliased_oracle_body["coverage_receipt_sha256"] = digest(aliased_coverage)
    aliased_oracle = _signature(aliased_oracle_body,
        keys["private"]["oracle"], keys["ids"]["oracle"])
    aliased_rows = _event_rows(run["manifest"],
        (run["trace"], aliased_coverage, aliased_oracle))
    same_material_report = verify_runtime_lineage(
        manifest_receipt=run["manifest"], trace_receipt=run["trace"],
        coverage_receipt=aliased_coverage, oracle_receipt=aliased_oracle,
        manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]},
        runtime_public_keys={keys["ids"]["trace"]: keys["public"]["trace"]},
        coverage_public_keys={keys["ids"]["coverage"]: keys["public"]["trace"]},
        oracle_public_keys={keys["ids"]["oracle"]: keys["public"]["oracle"]},
        current_revision=5, event_rows=aliased_rows,
        current_protected=run["current_protected"])
    assert same_material_report["state"] == "incomplete"
    assert same_material_report["reason"] == "signer_key_material_or_manifest_identity_invalid"

    root = tmp_path / "stale-source"
    manifest_receipt, runtime_paths = _manifest(root, files, analysis, candidate_index, keys)
    changed_row = manifest_receipt["body"]["file_bindings"][0]
    changed = runtime_paths[changed_row["file_ref"]]
    changed.write_text(changed.read_text(encoding="utf-8") + "\n# changed after manifest\n", encoding="utf-8")
    with pytest.raises(ValueError, match="producer_configuration_invalid"):
        PythonCoordinateProducer(manifest_receipt,
            manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]},
            runtime_paths=runtime_paths,
            private_key=keys["private"]["trace"], signer_key_id=keys["ids"]["trace"],
            correlation_public_keys={keys["ids"]["correlation"]: keys["public"]["correlation"]})


def test_repaired_snapshot_removes_static_path_and_cannot_reuse_old_manifest(
        tmp_path, static_case, keys):
    original_files, _, _, _ = static_case
    repaired_files = _fixture_files(repaired=True)
    repaired_analysis = repository_whitebox.analyze_selection(
        TASK_ID, SELECTION_ID, repaired_files, timeout=30)
    assert repaired_analysis["status"] == "static_candidate_analysis", repaired_analysis
    repaired_paths = [row for row in repaired_analysis.get("taint_paths", [])
        if row.get("evidence_kind") == "ordered_cpg_path" and
        row.get("evidence_state") == "complete" and
        row.get("sink_file") == "repos/account_repo.py"]
    assert repaired_paths == []

    old_analysis = repository_whitebox.analyze_selection(TASK_ID, SELECTION_ID,
        original_files, timeout=30)
    old_candidate = next(index for index, row in enumerate(old_analysis.get("taint_paths", []))
        if row.get("evidence_kind") == "ordered_cpg_path" and
        row.get("evidence_state") == "complete" and row.get("sink_file") == "repos/account_repo.py")
    # The prior manifest must reject the changed source even if a caller tries
    # to reuse its CPG candidate and correlation token.
    old_root = tmp_path / "old-snapshot"
    old_manifest, old_runtime_paths = _manifest(old_root, original_files, old_analysis, old_candidate, keys)
    repaired_root = tmp_path / "repaired-snapshot"
    repaired_runtime_files = _write_source_tree(repaired_root, repaired_files)
    old_file_path_by_hash = {hashlib.sha256(row["source"].encode()).hexdigest(): row["path"]
        for row in original_files}
    changed_runtime_paths = {file_ref: repaired_runtime_files[
        old_file_path_by_hash[old_file_row["file_sha256"]]]
        for old_file_row in old_manifest["body"]["file_bindings"]
        for file_ref in [old_file_row["file_ref"]]}
    with pytest.raises(ValueError, match="source_hash_mismatch|producer_configuration_invalid"):
        PythonCoordinateProducer(old_manifest,
            manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]},
            runtime_paths=changed_runtime_paths,
            private_key=keys["private"]["trace"], signer_key_id=keys["ids"]["trace"],
            correlation_public_keys={keys["ids"]["correlation"]: keys["public"]["correlation"]})
