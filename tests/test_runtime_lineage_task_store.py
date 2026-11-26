"""End-to-end persistence, restart, concurrency, and migration controls.

All target traffic in these tests is an ephemeral 127.0.0.1 synthetic fixture;
all database writes use tmp_path-owned SQLite files.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from sqlalchemy import Column, MetaData, String, Table, create_engine, inspect, select

from app import repository_whitebox
from app.audit_task_store import (AuditTaskStore, TaskConflict, actions, events,
    metadata, tasks)
from app.runtime_lineage_contract import (build_instrumentation_manifest, digest,
    issue_request_token, issue_typed_oracle_receipt, verify_request_token)
from app.runtime_lineage_producer import (PythonCallCoverageSupervisor,
    PythonCoordinateProducer)
from app.runtime_lineage_task_store import (RuntimeLineageTaskStore,
    runtime_lineage_nonce_uses, runtime_lineage_private_receipts)
from app.runtime_lineage_verifier_worker import verify_persisted_in_child


def _fixture_files() -> list[dict]:
    return [
        {"path": "controllers/wallet_api.py", "source": '''\
from services.wallet_service import WalletService

def handle_withdraw_request(user_input_id, amount, mode, feature_enabled):
    service = WalletService()
    return service.process_withdrawal(user_input_id, amount, mode, feature_enabled)
'''},
        {"path": "services/wallet_service.py", "source": '''\
from repos.account_repo import AccountRepo

class WalletService:
    def process_withdrawal(self, acc_id, amount, mode, feature_enabled):
        if feature_enabled:
            pass
        if mode == "skip":
            return "neutral"
        repo = AccountRepo()
        return repo.deduct_balance(acc_id, amount)
'''},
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


def _private_keys() -> dict:
    private = {name: Ed25519PrivateKey.generate() for name in
        ("manifest", "correlation", "trace", "coverage", "oracle")}
    public = {name: key.public_key() for name, key in private.items()}
    ids = {name: f"lineage-{name}" for name in private}
    return {"private": private, "public": public, "ids": ids}


def _write_source_tree(root: Path, files: list[dict]) -> dict[str, Path]:
    result = {}
    for row in files:
        path = root / Path(row["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(row["source"].encode("utf-8"))
        result[row["path"]] = path
    for package in ("controllers", "services", "repos"):
        (root / package / "__init__.py").write_bytes(b"")
    return result


def _install_fixture_imports(root: Path) -> dict:
    names = ("controllers", "services", "repos")
    previous = {name: module for name, module in list(sys.modules.items())
        if any(name == prefix or name.startswith(prefix + ".") for prefix in names)}
    for name in list(previous):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    return previous


def _restore_fixture_imports(root: Path, previous: dict) -> None:
    names = ("controllers", "services", "repos")
    for name in list(sys.modules):
        if any(name == prefix or name.startswith(prefix + ".") for prefix in names):
            sys.modules.pop(name, None)
    for name, module in previous.items():
        sys.modules[name] = module
    try:
        sys.path.remove(str(root))
    except ValueError:
        pass
    importlib.invalidate_caches()


def _prepare_task_lineage(store: AuditTaskStore, lineage_store: RuntimeLineageTaskStore,
        keys: dict, *, database_root: Path, mode: str) -> dict:
    files = _fixture_files()
    task = store.create(lane_mode="source_only")
    task_id = task["id"]
    source_selection_id = str(uuid.uuid4())
    source_auth = {"authorization_id": str(uuid.uuid4()), "confirmed": True,
        "confirmation_surface": "native_main_dialog"}
    _, stored_analysis, duplicate = store.record_repository_source(task_id,
        source_selection_id, files, source_authorization=source_auth)
    assert duplicate is False and stored_analysis["status"] == "static_candidate_analysis"
    analysis = repository_whitebox.analyze_selection(task_id, source_selection_id, files)
    assert analysis["status"] == "static_candidate_analysis"
    assert analysis["binding"] == stored_analysis["binding"]
    candidate_rows = [(index, row) for index, row in enumerate(analysis["taint_paths"])
        if row.get("evidence_kind") == "ordered_cpg_path" and
        row.get("evidence_state") == "complete" and len(row.get("path_nodes", [])) >= 3 and
        row.get("sink_file") == "repos/account_repo.py" and
        len({node.get("file_path") for node in row["path_nodes"]}) >= 2]
    assert candidate_rows, analysis.get("taint_paths")
    candidate_index, _candidate = candidate_rows[0]
    public_events = store.event_list(task_id)
    source_event = next(row for row in public_events
        if row["type"] == "repository_source_analysis")
    dependency_selection_id = str(uuid.uuid4())
    dependency_auth = {"authorization_id": str(uuid.uuid4()), "confirmed": True,
        "confirmation_surface": "native_main_dialog"}
    package_manifest = {"name": "runtime-lineage-fixture", "version": "1.0.0"}
    package_lock = {"name": package_manifest["name"], "lockfileVersion": 3,
        "packages": {"": package_manifest}}
    dependency_files = [
        {"path": "package.json", "source": json.dumps(package_manifest, separators=(",", ":"))},
        {"path": "package-lock.json", "source": json.dumps(package_lock, separators=(",", ":"))},
    ]
    _, dependency_result, dependency_duplicate = store.record_repository_dependencies(
        task_id, dependency_selection_id, dependency_files,
        source_authorization=dependency_auth)
    assert not dependency_duplicate
    assert dependency_result["binding"]["selection_sha256"]
    source_event_sequence = source_event["sequence"]
    task_revision = store.get(task_id)["revision"]
    root = database_root / mode
    runtime_files = _write_source_tree(root, files)
    manifest_receipt, runtime_paths = build_instrumentation_manifest(
        task_id=task_id, base_revision=task_revision,
        selection_id=source_selection_id, source_event_sequence=source_event_sequence,
        selected_files=files, analysis=analysis, candidate_index=candidate_index,
        runtime_files=runtime_files,
        fixture_sha256=hashlib.sha256(b"isolated-loopback-fixture-v1").hexdigest(),
        build_sha256=hashlib.sha256(b"local-python-fixture-build-v1").hexdigest(),
        deployment_sha256=hashlib.sha256(b"ephemeral-local-loopback-deployment-v1").hexdigest(),
        authorization_sha256=digest(source_event["payload"]["source_authorization"]),
        dependency_selection_sha256=dependency_result["binding"]["selection_sha256"],
        signer_key_id=keys["ids"]["manifest"], private_key=keys["private"]["manifest"])
    registered = lineage_store.register_manifest(manifest_receipt,
        manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]})
    assert registered["duplicate"] is False
    now = int(time.time())
    token_ids = [str(uuid.uuid4()) for _ in range(4)]
    token = issue_request_token(manifest_receipt, run_ref=token_ids[0],
        role_ref=token_ids[1], reset_ref=token_ids[2], observation_ref=token_ids[3],
        signer_key_id=keys["ids"]["correlation"],
        private_key=keys["private"]["correlation"], now=now, ttl_seconds=30)
    return {"task_id": task_id, "files": files, "analysis": analysis,
        "candidate_index": candidate_index, "source_event_sequence": source_event_sequence,
        "source_selection_id": source_selection_id,
        "manifest": manifest_receipt, "manifest_body": manifest_receipt["body"],
        "runtime_paths": runtime_paths, "runtime_root": root,
        "token": token, "token_binding": verify_request_token(token,
            {keys["ids"]["correlation"]: keys["public"]["correlation"]}, now=now),
        "now": now}


def _run_local_role(lineage_store: RuntimeLineageTaskStore, keys: dict,
        case: dict, *, mode: str, canary: str) -> dict:
    binding = case["token_binding"]
    producer = PythonCoordinateProducer(case["manifest"],
        manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]},
        runtime_paths=case["runtime_paths"], private_key=keys["private"]["trace"],
        signer_key_id=keys["ids"]["trace"],
        correlation_public_keys={keys["ids"]["correlation"]: keys["public"]["correlation"]})
    supervisor = PythonCallCoverageSupervisor(case["manifest"],
        manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]},
        runtime_paths=case["runtime_paths"], private_key=keys["private"]["coverage"],
        signer_key_id=keys["ids"]["coverage"],
        correlation_public_keys={keys["ids"]["correlation"]: keys["public"]["correlation"]})
    correlation_keys = {keys["ids"]["correlation"]: keys["public"]["correlation"]}
    result_state = {"effect_status": "not_evaluated"}
    handler_calls = 0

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
                correlation_keys, now=case["now"])
            if request_binding["observation_ref"] != binding["observation_ref"]:
                raise AssertionError("fixture_request_observation_binding_mismatch")
            target = first_line.decode("ascii").split(" ")[1]
            query = parse_qs(urlsplit(target).query, keep_blank_values=True)
            from controllers.wallet_api import handle_withdraw_request
            from repos import account_repo
            handler_calls += 1
            handle_withdraw_request(query["acc_id"][0], query["amount"][0],
                query["mode"][0], True)
            result_state["effect_status"] = ("effect_observed" if account_repo.store.effect_count
                else "no_effect_observed")
            response_body = json.dumps({"effect_status": result_state["effect_status"]},
                separators=(",", ":")).encode("ascii")
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                str(len(response_body)).encode("ascii") +
                b"\r\nConnection: close\r\n\r\n" + response_body)
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async def serve_one_request():
            server = await asyncio.start_server(handle_client, "127.0.0.1", 0, limit=8192)
            try:
                port = server.sockets[0].getsockname()[1]
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                path = "/?" + urlencode({"acc_id": canary, "amount": "fixed-amount",
                    "mode": mode})
                request = (f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n" +
                    f"X-BBA-Correlation: {case['token']}\r\nConnection: close\r\n\r\n")
                writer.write(request.encode("ascii"))
                await writer.drain()
                response = await reader.read()
                writer.close()
                await writer.wait_closed()
                return json.loads(response.split(b"\r\n\r\n", 1)[1].decode("ascii"))[
                    "effect_status"]
            finally:
                server.close()
                await server.wait_closed()

        return asyncio.run(serve_one_request())

    previous = _install_fixture_imports(case["runtime_root"])
    try:
        base_revision = case["manifest_body"]["base_revision"]
        typed_state, trace_receipt, coverage_receipt = supervisor.capture(
            case["token"], producer, action,
            trace_event_sequence=base_revision + 2,
            coverage_event_sequence=base_revision + 3, now=case["now"])
    finally:
        _restore_fixture_imports(case["runtime_root"], previous)
    assert handler_calls == 1
    assert typed_state == result_state["effect_status"]
    lineage_store.append_receipt(trace_receipt, receipt_kind="trace",
        public_keys={keys["ids"]["trace"]: keys["public"]["trace"]},
        manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]})
    lineage_store.append_receipt(coverage_receipt, receipt_kind="coverage",
        public_keys={keys["ids"]["coverage"]: keys["public"]["coverage"]},
        manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]})
    oracle_receipt = issue_typed_oracle_receipt(binding,
        event_sequence=base_revision + 4, effect_status=typed_state,
        effect_type="logic_state_transition",
        reset_attestation_sha256=hashlib.sha256(
            f"fresh-reset-{binding['role_ref']}".encode()).hexdigest(),
        fixture_instance_ref=str(uuid.uuid4()),
        trace_receipt_sha256=digest(trace_receipt),
        coverage_receipt_sha256=digest(coverage_receipt),
        baseline_clean=True, teardown_verified=True,
        signer_key_id=keys["ids"]["oracle"], private_key=keys["private"]["oracle"])
    lineage_store.append_receipt(oracle_receipt, receipt_kind="oracle",
        public_keys={keys["ids"]["oracle"]: keys["public"]["oracle"]},
        manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]})
    return {"trace": trace_receipt, "coverage": coverage_receipt,
        "oracle": oracle_receipt, "effect_status": typed_state}


def _public_bytes(key) -> bytes:
    return key.public_bytes(Encoding.Raw, PublicFormat.Raw)


def _nonce_consumer_process(database_path: str, token: str, manifest_key_id: str,
        manifest_key_b64: str, correlation_key_id: str, correlation_key_b64: str,
        ready_queue, start_event, result_queue) -> None:
    engine = create_engine("sqlite:///" + Path(database_path).as_posix(),
        connect_args={"timeout": 20, "check_same_thread": False})
    try:
        manifest_key = Ed25519PublicKey.from_public_bytes(
            base64.b64decode(manifest_key_b64, validate=True))
        correlation_key = Ed25519PublicKey.from_public_bytes(
            base64.b64decode(correlation_key_b64, validate=True))
        store = RuntimeLineageTaskStore(engine)
        ready_queue.put(os.getpid())
        if not start_event.wait(15):
            result_queue.put({"state": "failed", "error": "start_timeout"})
            return
        try:
            result = store.consume_request_token(token,
                correlation_public_keys={correlation_key_id: correlation_key},
                manifest_public_keys={manifest_key_id: manifest_key})
            result_queue.put({"state": "consumed", "pid": os.getpid(),
                "event_sequence": result["event_sequence"]})
        except TaskConflict as error:
            result_queue.put({"state": "rejected", "pid": os.getpid(),
                "error": str(error)})
    finally:
        engine.dispose()


def _race_nonce_consumers(engine, token: str, keys: dict) -> list[dict]:
    ctx = multiprocessing.get_context("spawn")
    ready_queue = ctx.Queue()
    result_queue = ctx.Queue()
    start_event = ctx.Event()
    args = (str(Path(engine.url.database).resolve()), token,
        keys["ids"]["manifest"], base64.b64encode(
            _public_bytes(keys["public"]["manifest"])).decode("ascii"),
        keys["ids"]["correlation"], base64.b64encode(
            _public_bytes(keys["public"]["correlation"])).decode("ascii"),
        ready_queue, start_event, result_queue)
    processes = [ctx.Process(target=_nonce_consumer_process, args=args) for _ in range(2)]
    for process in processes:
        process.start()
    try:
        ready = [ready_queue.get(timeout=20) for _ in processes]
        start_event.set()
        results = [result_queue.get(timeout=30) for _ in processes]
        for process in processes:
            process.join(30)
        assert all(process.exitcode == 0 for process in processes), [
            process.exitcode for process in processes]
        assert len(set(ready)) == 2
        return results
    finally:
        start_event.set()
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)


def _prepare_next_role(store: AuditTaskStore, lineage_store: RuntimeLineageTaskStore,
        keys: dict, prior: dict, *, database_root: Path, role: str) -> dict:
    base_revision = store.get(prior["task_id"])["revision"]
    runtime_root = database_root / role
    runtime_paths = _write_source_tree(runtime_root, prior["files"])
    source_event = next(row for row in store.event_list(prior["task_id"])
        if row["type"] == "repository_source_analysis")
    dependency_event = next(row for row in store.event_list(prior["task_id"])
        if row["type"] == "repository_dependency_analysis")
    manifest_receipt, runtime_paths = build_instrumentation_manifest(
        task_id=prior["task_id"], base_revision=base_revision,
        selection_id=prior["source_selection_id"],
        source_event_sequence=source_event["sequence"], selected_files=prior["files"],
        analysis=prior["analysis"], candidate_index=prior["candidate_index"],
        runtime_files=runtime_paths,
        fixture_sha256=hashlib.sha256(b"isolated-loopback-fixture-v1").hexdigest(),
        build_sha256=hashlib.sha256(b"local-python-fixture-build-v1").hexdigest(),
        deployment_sha256=hashlib.sha256(b"ephemeral-local-loopback-deployment-v1").hexdigest(),
        authorization_sha256=digest(source_event["payload"]["source_authorization"]),
        dependency_selection_sha256=dependency_event["payload"]["binding"]["selection_sha256"],
        signer_key_id=keys["ids"]["manifest"], private_key=keys["private"]["manifest"])
    lineage_store.register_manifest(manifest_receipt,
        manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]})
    now = int(time.time())
    ids = [str(uuid.uuid4()) for _ in range(4)]
    token = issue_request_token(manifest_receipt, run_ref=ids[0], role_ref=ids[1],
        reset_ref=ids[2], observation_ref=ids[3],
        signer_key_id=keys["ids"]["correlation"],
        private_key=keys["private"]["correlation"], now=now, ttl_seconds=30)
    return {"task_id": prior["task_id"], "files": prior["files"],
        "analysis": prior["analysis"], "candidate_index": prior["candidate_index"],
        "source_selection_id": prior["source_selection_id"],
        "manifest": manifest_receipt, "manifest_body": manifest_receipt["body"],
        "runtime_paths": runtime_paths, "runtime_root": runtime_root,
        "token": token, "token_binding": verify_request_token(token,
            {keys["ids"]["correlation"]: keys["public"]["correlation"]}, now=now),
        "now": now}


def _start_first_role(store: AuditTaskStore, lineage_store: RuntimeLineageTaskStore,
        keys: dict, *, database_root: Path) -> dict:
    case = _prepare_task_lineage(store, lineage_store, keys,
        database_root=database_root, mode="candidate")
    # Remember the source selection so later roles can bind a fresh base revision
    # to the same current source/dependency events.
    source_event = next(row for row in store.event_list(case["task_id"])
        if row["type"] == "repository_source_analysis")
    case["source_selection_id"] = source_event["payload"]["binding"]["selection_id"]
    return case


def _public_key_rings(keys: dict) -> dict:
    return {
        "manifest": {keys["ids"]["manifest"]: keys["public"]["manifest"]},
        "runtime": {keys["ids"]["trace"]: keys["public"]["trace"]},
        "coverage": {keys["ids"]["coverage"]: keys["public"]["coverage"]},
        "oracle": {keys["ids"]["oracle"]: keys["public"]["oracle"]},
    }


def _verify_child(engine, case: dict, keys: dict) -> dict:
    rings = _public_key_rings(keys)
    return verify_persisted_in_child(engine=engine, task_id=case["task_id"],
        manifest_sha256=case["manifest_body"]["manifest_sha256"],
        manifest_public_keys=rings["manifest"], runtime_public_keys=rings["runtime"],
        coverage_public_keys=rings["coverage"], oracle_public_keys=rings["oracle"])


@pytest.fixture
def task_store(tmp_path):
    database_path = tmp_path / "lineage-tasks.sqlite"
    engine = create_engine("sqlite:///" + database_path.as_posix(),
        connect_args={"timeout": 20, "check_same_thread": False})
    metadata.create_all(engine)
    yield engine, AuditTaskStore(engine), RuntimeLineageTaskStore(engine)
    engine.dispose()


def test_persisted_candidate_negative_restart_and_public_event_firewall(task_store, tmp_path):
    engine, store, lineage_store = task_store
    keys = _private_keys()
    candidate_case = _start_first_role(store, lineage_store, keys, database_root=tmp_path)
    consume_results = _race_nonce_consumers(engine, candidate_case["token"], keys)
    assert sorted(row["state"] for row in consume_results) == ["consumed", "rejected"]
    winner = next(row for row in consume_results if row["state"] == "consumed")
    assert winner["event_sequence"] == candidate_case["manifest_body"]["base_revision"] + 1
    assert next(row for row in consume_results if row["state"] == "rejected")["error"] == \
        "runtime_lineage_nonce_replay"

    candidate_canary = "LOCAL_CANARY_PERSISTED_CANDIDATE_d745ec"
    candidate_run = _run_local_role(lineage_store, keys, candidate_case,
        mode="go", canary=candidate_canary)
    candidate_child = _verify_child(engine, candidate_case, keys)
    assert "process_id" in candidate_child, {key: candidate_child.get(key) for key in (
        "reason", "child_result_schema", "child_process_id", "launched_process_id",
        "child_report_is_mapping", "caller_process_id")}
    assert candidate_child["process_id"] != os.getpid()
    assert type(candidate_child["child_parent_process_id_matches_caller"]) is bool
    assert candidate_child["private_key_material_received"] is False
    assert candidate_child["database_connection_query_only"] is True
    assert candidate_child["os_level_read_isolation"] is False
    assert candidate_child["report"]["state"] == "incomplete", candidate_child
    assert candidate_child["report"]["coordinate_observation_state"] == "matched_coordinates", {
        key: candidate_child["report"].get(key) for key in (
            "reason", "task_store_binding_checks", "revision_history",
            "durable_nonce_consumption", "trace_receipt_sha256")}
    assert candidate_child["report"]["reason"] == "current_external_state_attestation_missing"
    assert candidate_child["report"]["freshness_status"] == "incomplete"
    assert candidate_child["report"]["sidecar_confidentiality_scope"] == \
        "same_database_api_projection_only"
    assert candidate_child["report"]["durable_nonce_consumption"] == "task_event_store_atomic"
    assert candidate_child["report"]["task_store_binding"] == \
        "persisted_sidecar_and_append_only_task_events"
    assert candidate_child["report"]["value_continuity"] == "not_established"
    assert candidate_child["report"]["finding_authority"] is False
    assert candidate_child["report"]["promotion_allowed"] is False
    assert candidate_child["report"]["verifier_trust_domain_independent"] is False
    assert candidate_run["effect_status"] == "effect_observed"

    negative_case = _prepare_next_role(store, lineage_store, keys, candidate_case,
        database_root=tmp_path, role="matched-negative")
    lineage_store.consume_request_token(negative_case["token"],
        correlation_public_keys={keys["ids"]["correlation"]: keys["public"]["correlation"]},
        manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]},
        now=negative_case["now"])
    negative_canary = "LOCAL_CANARY_PERSISTED_NEGATIVE_816b2a"
    negative_run = _run_local_role(lineage_store, keys, negative_case,
        mode="skip", canary=negative_canary)
    negative_child = _verify_child(engine, negative_case, keys)
    assert negative_run["effect_status"] == "no_effect_observed"
    assert negative_child["report"]["state"] == "incomplete"
    assert negative_child["report"]["reason"] == \
        "sink_scope_not_observed_under_thread_scoped_coverage"
    assert negative_child["report"]["negative_inference_allowed"] is False
    assert negative_child["report"]["effect_oracle_status"] == "no_effect_observed"

    task_events = store.event_list(candidate_case["task_id"])
    encoded_events = json.dumps(task_events, sort_keys=True)
    for raw in (candidate_canary, negative_canary, "fixed-amount"):
        assert raw not in encoded_events
    assert "effect_status" not in encoded_events
    assert all(row["type"] != "runtime_lineage_oracle" or
        "effect_status" not in row["payload"] for row in task_events)
    with engine.connect() as conn:
        private_rows = conn.execute(select(runtime_lineage_private_receipts).where(
            runtime_lineage_private_receipts.c.task_id == candidate_case["task_id"]
        )).mappings().all()
        nonce_rows = conn.execute(select(runtime_lineage_nonce_uses).where(
            runtime_lineage_nonce_uses.c.task_id == candidate_case["task_id"]
        )).mappings().all()
    assert len(nonce_rows) == 2
    assert {row["receipt_kind"] for row in private_rows} == {"trace", "coverage", "oracle"}
    assert candidate_run["effect_status"] in json.dumps(
        [row["receipt"] for row in private_rows], sort_keys=True)


def test_consumed_nonce_survives_restart_and_interrupted_run_stays_incomplete(
        task_store, tmp_path):
    engine, store, lineage_store = task_store
    keys = _private_keys()
    case = _start_first_role(store, lineage_store, keys, database_root=tmp_path)
    lineage_store.consume_request_token(case["token"],
        correlation_public_keys={keys["ids"]["correlation"]: keys["public"]["correlation"]},
        manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]},
        now=case["now"])
    task_id = case["task_id"]
    manifest_sha = case["manifest_body"]["manifest_sha256"]
    engine.dispose()

    restarted_engine = create_engine("sqlite:///" +
        Path(engine.url.database).as_posix(),
        connect_args={"timeout": 20, "check_same_thread": False})
    try:
        restarted_store = RuntimeLineageTaskStore(restarted_engine)
        with pytest.raises(TaskConflict, match="runtime_lineage_nonce_replay"):
            restarted_store.consume_request_token(case["token"],
                correlation_public_keys={keys["ids"]["correlation"]: keys["public"]["correlation"]},
                manifest_public_keys={keys["ids"]["manifest"]: keys["public"]["manifest"]},
                now=case["now"])
        child = verify_persisted_in_child(engine=restarted_engine, task_id=task_id,
            manifest_sha256=manifest_sha,
            **{f"{kind}_public_keys": _public_key_rings(keys)[kind]
                for kind in ("manifest", "runtime", "coverage", "oracle")})
        assert child["report"]["state"] == "incomplete"
        assert child["report"]["finding_authority"] is False
        assert child["report"]["value_continuity"] == "not_established"
        with restarted_engine.connect() as conn:
            task_events = list(conn.execute(select(events).where(
                events.c.task_id == task_id).order_by(events.c.sequence)).mappings())
            nonce_rows = list(conn.execute(select(runtime_lineage_nonce_uses).where(
                runtime_lineage_nonce_uses.c.task_id == task_id)).mappings())
        assert len(nonce_rows) == 1
        consumed = [row for row in task_events
            if row["type"] == "runtime_lineage_nonce_consumed"]
        assert len(consumed) == 1
        assert child["report"]["reason"] == "receipt_signature_or_schema_invalid"
    finally:
        restarted_engine.dispose()


def _run_alembic(database_path: Path, target: str) -> subprocess.CompletedProcess:
    env = {key: os.environ[key] for key in (
        "PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT") if key in os.environ}
    env["DATABASE_URL"] = "sqlite:///" + database_path.resolve().as_posix()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    root = Path(__file__).resolve().parents[1]
    return subprocess.run([sys.executable, "-m", "alembic", "-c",
        str(root / "alembic.ini"), "upgrade", target], cwd=str(root), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45, check=False)


def test_alembic_005_adds_sidecars_without_rewriting_existing_task_history(tmp_path):
    database_path = tmp_path / "preexisting-v4.sqlite"
    database_url = "sqlite:///" + database_path.resolve().as_posix()
    engine = create_engine(database_url)
    task_id = str(uuid.uuid4())
    version_metadata = MetaData()
    version_table = Table("alembic_version", version_metadata,
        Column("version_num", String(32), primary_key=True))
    try:
        metadata.create_all(engine, tables=[tasks, actions, events])
        version_metadata.create_all(engine)
        with engine.begin() as conn:
            conn.execute(version_table.insert().values(
                version_num="004_explicit_task_evidence_lanes"))
            conn.execute(tasks.insert().values(id=task_id, target_origin=None,
                lane_mode="source_only", status="created", revision=1,
                config={}, created_at=time.time()))
            conn.execute(events.insert().values(task_id=task_id, sequence=1,
                type="task_created", payload={"lane_mode": "source_only"},
                created_at=time.time()))
        with engine.connect() as conn:
            old_events = [dict(row) for row in conn.execute(
                select(events).where(events.c.task_id == task_id)).mappings()]
    finally:
        engine.dispose()

    after = _run_alembic(database_path, "head")
    assert after.returncode == 0, after.stderr.decode("utf-8", errors="replace")[-2000:]
    upgraded = create_engine(database_url)
    try:
        present = set(inspect(upgraded).get_table_names())
        assert {"runtime_lineage_manifests", "runtime_lineage_nonce_uses",
            "runtime_lineage_private_receipts"}.issubset(present)
        with upgraded.connect() as conn:
            new_task = conn.execute(select(tasks).where(tasks.c.id == task_id)).mappings().one()
            new_events = [dict(row) for row in conn.execute(select(events).where(
                events.c.task_id == task_id).order_by(events.c.sequence)).mappings()]
        assert new_task["revision"] == 1 and new_task["lane_mode"] == "source_only"
        assert new_events == old_events
    finally:
        upgraded.dispose()
