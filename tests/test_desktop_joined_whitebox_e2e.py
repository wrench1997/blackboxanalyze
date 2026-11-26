"""Screenshot-free Electron route/CPG lane with live Chromium runtime tracing.

Run only with BBA_DESKTOP_E2E=1. Every task and SQLite file lives under pytest's
temporary directory. The target is a fixed-path loopback FastAPI fixture reached
through the task BrowserView Chromium session; all other origins remain blocked.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI
from sqlalchemy import create_engine

from app.audit_task_store import AuditTaskStore, metadata
from app.audit_tasks_api import get_audit_store, router
from app.joined_evidence_binding import trusted_key_store
from app.joined_route_dispatch import route_trace_trust_store
from app.runtime_route_dispatch_tracer import RuntimeRouteDispatchTracer
from tests.test_joined_route_dispatch import (
    FIXTURE_SOURCE,
    _public_key_map,
    _signed_build_deployment,
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_electron(desktop: Path, executable: Path | None, env: dict[str, str], phase: str,
                  evidence: Path, *, expected_target_page_loads: int = 0) -> dict:
    command = (
        [str(executable), "--smoke", "--smoke-joined-evidence-ui"]
        if executable
        else ["node", "node_modules/electron/cli.js", ".", "--smoke", "--smoke-joined-evidence-ui"]
    )
    result = subprocess.run(command, cwd=desktop, env=env, capture_output=True, text=True, timeout=150)
    output = evidence / f"joined-evidence-ui-{phase}.json"
    assert output.is_file(), result.stdout + "\n" + result.stderr
    report = _load_json(output)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr + "\n" + json.dumps(report)
    assert report["status"] == "passed", report
    assert report["screenshots_disabled"] is True
    assert report["target_page_loads"] == expected_target_page_loads
    assert report["screenshot_capture_api_calls"] == 0
    assert report["window_captured"] is False
    assert report["model_forwards"] == report["provider_calls"] == report["probe_actions"] == 0
    assert not list(evidence.glob("*.png"))
    return report


def _bind_allowed_loopback_fixture_socket() -> tuple[socket.socket, str]:
    # These are the task store's explicit local fixture ports. Keep the socket
    # bound while the API creates the task so another local test cannot race it.
    for port in (18762, 19791, 18761):
        candidate = socket.socket()
        try:
            candidate.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
            candidate.bind(("127.0.0.1", port))
            candidate.listen(128)
            return candidate, f"http://127.0.0.1:{port}"
        except OSError:
            candidate.close()
    pytest.skip("all non-conflicting approved loopback fixture ports are occupied")


def test_electron_three_lanes_joined_route_cpg_report_and_restart(tmp_path, monkeypatch):
    if os.environ.get("BBA_DESKTOP_E2E") != "1":
        pytest.skip("set BBA_DESKTOP_E2E=1 for the isolated Electron integration")

    repo = Path(__file__).resolve().parents[1]
    desktop = repo / "desktop"
    electron_cli = desktop / "node_modules" / "electron" / "cli.js"
    node = shutil.which("node")
    if not node:
        pytest.skip("Node runtime unavailable")
    if not electron_cli.is_file():
        pytest.skip("desktop Electron dependencies are not installed")
    monkeypatch.delenv("BBA_DESKTOP_EXECUTABLE", raising=False)
    monkeypatch.delenv("BBA_DESKTOP_STAGED_PACKAGE", raising=False)
    monkeypatch.delenv("BBA_ALLOW_DISPOSABLE_TESTCLIENT_OBSERVATIONS", raising=False)
    packaged_executable = os.environ.get("BBA_SMOKE_JOINED_EVIDENCE_EXECUTABLE")
    if packaged_executable:
        # The guard exists to stop the smoke from being pointed at an arbitrary executable, not
        # to pin one historical candidate.  Pinning a single build meant the smoke silently
        # stopped applying to every newer candidate: the version it named predated several
        # desktop changes, so "three lanes pass" could not be claimed for the current package.
        # Containment is kept by requiring the exact delivery layout under this repo's own
        # research tree.
        deliveries = (repo / "research" / "desktop_interactive_workbench_v1").resolve()
        executable = Path(packaged_executable).resolve()
        candidate = executable.parent.parent
        in_containment = (executable.name == "Blackbox Analyze.exe"
                          and executable.parent.name == "win-unpacked"
                          and candidate.parent == deliveries
                          and candidate.name.startswith("windows-delivery-"))
        if not in_containment or not executable.is_file():
            raise AssertionError(
                "joined evidence smoke accepts only windows-delivery-*/win-unpacked/"
                "Blackbox Analyze.exe under research/desktop_interactive_workbench_v1")
    else:
        executable = None

    build_key = __import__("cryptography.hazmat.primitives.asymmetric.ed25519", fromlist=["Ed25519PrivateKey"]).Ed25519PrivateKey.generate()
    runtime_key = __import__("cryptography.hazmat.primitives.asymmetric.ed25519", fromlist=["Ed25519PrivateKey"]).Ed25519PrivateKey.generate()
    runtime_correlation_key = __import__("cryptography.hazmat.primitives.asymmetric.ed25519", fromlist=["Ed25519PrivateKey"]).Ed25519PrivateKey.generate()
    monkeypatch.setenv("BBA_JOINED_ATTESTATION_TRUST_KEYS_JSON",
        json.dumps({"fixture-build-key": _public_key_map(build_key)}))
    monkeypatch.setenv("BBA_JOINED_RUNTIME_TRACE_TRUST_KEYS_JSON",
        json.dumps({"fixture-runtime-key": _public_key_map(runtime_key)}))
    assert trusted_key_store()["state"] == "current"
    assert route_trace_trust_store()["state"] == "current"

    db_path = tmp_path / "joined-whitebox.sqlite"
    engine = create_engine("sqlite:///" + str(db_path), connect_args={"check_same_thread": False})
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    target_socket, target_origin = _bind_allowed_loopback_fixture_socket()
    website_task = store.create(target_origin, lane_mode="website_only")
    joined_task = store.create(target_origin, lane_mode="joined")
    task_ids = {"website_only": website_task["id"], "joined": joined_task["id"]}

    api = FastAPI()
    api.include_router(router)
    api.dependency_overrides[get_audit_store] = lambda: store
    api_socket = socket.socket()
    api_socket.bind(("127.0.0.1", 0))
    api_port = api_socket.getsockname()[1]
    api_socket.listen(128)
    api_server = uvicorn.Server(uvicorn.Config(api, log_level="error", lifespan="off"))
    api_thread = threading.Thread(target=api_server.run, kwargs={"sockets": [api_socket]}, daemon=True)
    api_thread.start()
    target_server = None
    target_thread = None
    trace_adapter = None
    runtime_trace_receipts = []

    evidence = tmp_path / "electron-evidence"
    fixtures = evidence / "fixtures"
    evidence.mkdir()
    fixtures.mkdir()
    source_file = fixtures / "fixture_app.py"
    fixture_source = FIXTURE_SOURCE + "\n# BBA_SYNTHETIC_ROUTE_CPG_CANDIDATE_MARKER\n"
    source_file.write_text(fixture_source, encoding="utf-8")
    dependency_manifest = fixtures / "package.json"
    dependency_lock = fixtures / "package-lock.json"
    dependency_manifest.write_text(json.dumps({"name": "bba-local-fixture", "version": "1.0.0"}), encoding="utf-8")
    dependency_lock.write_text(json.dumps({"name": "bba-local-fixture", "version": "1.0.0",
        "lockfileVersion": 3, "packages": {"": {"name": "bba-local-fixture", "version": "1.0.0"}}}),
        encoding="utf-8")
    user_data = tmp_path / "electron-user-data"
    common_env = dict(
        os.environ,
        BBA_DESKTOP_E2E="1",
        BBA_TASK_API_ORIGIN=f"http://127.0.0.1:{api_port}",
        BBA_SMOKE_OFFLINE_BACKEND="0",
        BBA_SMOKE_NO_SCREENSHOTS="1",
        BBA_DESKTOP_TEST_USER_DATA_DIR=str(user_data),
        BBA_SMOKE_EVIDENCE_DIR=str(evidence),
        BBA_SMOKE_TASK_REPORT_EXPORT_FORMAT="md",
        BBA_SMOKE_JOINED_EVIDENCE_TASK_IDS=json.dumps(task_ids),
        BBA_SMOKE_JOINED_EVIDENCE_ROOT_DIR=str(fixtures),
        BBA_SMOKE_JOINED_EVIDENCE_SOURCE_FILE=str(source_file),
        BBA_SMOKE_JOINED_EVIDENCE_DEPENDENCY_FILES=json.dumps([str(dependency_manifest), str(dependency_lock)]),
    )

    try:
        for _ in range(200):
            if api_server.started:
                break
            if not api_thread.is_alive():
                raise AssertionError("isolated task API exited before startup")
            time.sleep(0.02)
        assert api_server.started, "isolated task API did not start"

        source_phase = _run_electron(desktop, executable, {
            **common_env, "BBA_SMOKE_JOINED_EVIDENCE_PHASE": "source",
        }, "source", evidence)
        task_ids = source_phase["task_ids"]
        source_task = store.get(task_ids["source_only"])
        assert source_task["lane_mode"] == "source_only" and source_task["target_origin"] is None
        assert source_phase["website_only"]["repository_source_button_disabled"] is True
        assert source_phase["source_only"]["route_candidate_association_count"] == 1
        assert source_phase["joined"]["route_candidate_association_count"] == 1
        assert source_phase["joined"]["dependency_state"] == "resolved_lockfile_inventory"
        assert source_phase["dependency_consent_count"] == 1

        joined_events = store._event_list_for_internal_projection(joined_task["id"])
        source_event = next(row for row in joined_events if row["type"] == "repository_source_analysis")
        source_payload = source_event["payload"]
        selection_sha256 = source_payload["binding"]["selection_sha256"]
        internal_inventory = source_payload["route_inventory"]
        source_report = store.report(joined_task["id"])
        candidate_route_ref = source_report["analysis_evidence"]["repository"][
            "route_candidate_associations"]["associations"][0]["route_ref"]
        assert source_report["verdict"]["status"] == "not_evaluated"
        assert source_report["analysis_evidence"]["repository"]["route_candidate_associations"][
            "runtime_reachability"] == "not_established"

        source_and_dependency = source_report["analysis_evidence"]
        dependency_evidence = source_and_dependency["dependencies"]
        root_binding_sha256 = source_and_dependency["repository"]["repository_root_binding"]["sha256"]
        assert dependency_evidence["repository_root_binding"]["sha256"] == root_binding_sha256
        build_attestation = _signed_build_deployment(build_key, task_id=joined_task["id"],
            selection_sha256=selection_sha256, target_origin=target_origin,
            dependency_selection_sha256=dependency_evidence["selection_sha256"],
            repository_root_binding_sha256=root_binding_sha256)
        build_file = evidence / "fixture-build-attestation.json"
        build_file.write_text(json.dumps(build_attestation, separators=(",", ":")), encoding="utf-8")
        deployment_phase = _run_electron(desktop, executable, {
            **common_env,
            "BBA_SMOKE_JOINED_EVIDENCE_PHASE": "deployment",
            "BBA_SMOKE_JOINED_EVIDENCE_TASK_IDS": json.dumps(task_ids),
            "BBA_SMOKE_JOINED_EVIDENCE_BUILD_FILE": str(build_file),
        }, "deployment", evidence)
        assert deployment_phase["deployment_state"] == "attested"
        assert deployment_phase["source_dependency_binding_state"] == "signed_pair_verified"
        assert deployment_phase["dependency_selection_sha256"] == dependency_evidence["selection_sha256"]
        assert deployment_phase["repository_root_binding_sha256"] == root_binding_sha256

        deployment_report = store.report(joined_task["id"])
        binding = deployment_report["analysis_evidence"]["joined_evidence_binding"]
        assert binding["attestation"]["state"] == "verified"
        assert binding["deployment"]["state"] == "attested"
        assert binding["attestation"]["schema"] == "bba-build-deployment-attestation-v2"
        assert binding["source_dependency_binding"]["state"] == "signed_pair_verified"
        assert binding["source_dependency_binding"]["cryptographic_root_proof"] is False

        spec = importlib.util.spec_from_file_location("fixture_app", source_file)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        from cryptography.hazmat.primitives.serialization import (
            Encoding, NoEncryption, PrivateFormat,
        )
        correlation_private_key_b64 = base64.b64encode(runtime_correlation_key.private_bytes(
            Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())).decode("ascii")
        trace_adapter = RuntimeRouteDispatchTracer(module.app,
            task_id=joined_task["id"], selection_sha256=selection_sha256,
            route_inventory=internal_inventory,
            deployment_attestation_sha256=binding["attestation"]["sha256"],
            deployment_instance_sha256=binding["deployment"]["instance_sha256"],
            target_origin=target_origin,
            runtime_source_paths={str(source_file.resolve()): "fixture_app.py"},
            runtime_private_key=runtime_key,
            runtime_signer_key_id="fixture-runtime-key",
            browser_correlation_public_key=runtime_correlation_key.public_key(),
            browser_correlation_signer_key_id="desktop-browser-test",
            receipt_sink=runtime_trace_receipts.append)
        target_server = uvicorn.Server(uvicorn.Config(trace_adapter, log_level="error", lifespan="off"))
        target_thread = threading.Thread(target=target_server.run,
            kwargs={"sockets": [target_socket]}, daemon=True)
        target_thread.start()
        for _ in range(200):
            if target_server.started:
                break
            if not target_thread.is_alive():
                raise AssertionError("instrumented loopback fixture exited before startup")
            time.sleep(0.02)
        assert target_server.started, "instrumented loopback fixture did not start"

        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
        correlation_public_key = runtime_correlation_key.public_key().public_bytes(
            Encoding.Raw, PublicFormat.Raw)
        correlation_public_key_sha256 = __import__("hashlib").sha256(correlation_public_key).hexdigest()
        chromium_phase = _run_electron(desktop, executable, {
            **common_env,
            "BBA_SMOKE_JOINED_EVIDENCE_PHASE": "chromium-dispatch",
            "BBA_SMOKE_JOINED_EVIDENCE_TASK_IDS": json.dumps(task_ids),
            "BBA_ENABLE_DISPOSABLE_RUNTIME_TRACE_CORRELATION": "1",
            "BBA_DISPOSABLE_BROWSER_CORRELATION_PRIVATE_KEY_B64": correlation_private_key_b64,
            "BBA_SMOKE_JOINED_EVIDENCE_CHROMIUM_CASES_JSON": json.dumps([
                {"role": "candidate_route", "path": "/records/37", "expected_status": 200},
                {"role": "reference_route", "path": "/controls/37", "expected_status": 200},
                {"role": "negative_route", "path": "/not-found", "expected_status": 404},
            ]),
        }, "chromium-dispatch", evidence, expected_target_page_loads=3)
        assert chromium_phase["observation_source"] == "desktop_chromium_user_session"
        assert chromium_phase["observation_count"] == 3
        assert chromium_phase["runtime_trace_correlation_headers"] >= 3
        assert [row["status"] for row in chromium_phase["observations"]] == [200, 200, 404]

        joined_events = store._event_list_for_internal_projection(joined_task["id"])
        observation_events = [row for row in joined_events if row["type"] == "browser_observation_batch"]
        # Binding a task loads the fixture page, so a page-load baseline batch is
        # expected before the dispatch batch. Accept that, but require exactly one
        # batch carrying the three dispatched navigations and no duplicated
        # observation ids anywhere.
        assert observation_events
        assert all(row["payload"]["source"] == "desktop_chromium_user_session"
                   for row in observation_events)
        dispatch_events = [row for row in observation_events
                           if {item["path"] for item in row["payload"]["observations"]}
                           == {"/records/37", "/controls/37", "/not-found"}]
        assert len(dispatch_events) == 1
        all_ids = [item["observation_id"] for row in observation_events
                   for item in row["payload"]["observations"]]
        assert len(all_ids) == len(set(all_ids))
        observation_events = dispatch_events
        observations = observation_events[0]["payload"]["observations"]
        assert len(observations) == 3
        observation_by_path = {row["path"]: row for row in observations}
        candidate_observation = observation_by_path["/records/37"]
        reference_observation = observation_by_path["/controls/37"]
        negative_observation = observation_by_path["/not-found"]
        assert [candidate_observation["status"], reference_observation["status"],
            negative_observation["status"]] == [200, 200, 404]

        receipts_by_observation = {row["observation_id"]: row for row in runtime_trace_receipts}
        assert len(runtime_trace_receipts) == 2
        assert candidate_observation["observation_id"] in receipts_by_observation
        assert reference_observation["observation_id"] in receipts_by_observation
        assert negative_observation["observation_id"] not in receipts_by_observation
        assert trace_adapter.diagnostics["receipts_signed"] == 2
        assert len(correlation_public_key) == 32

        candidate_receipt = receipts_by_observation[candidate_observation["observation_id"]]
        reference_receipt = receipts_by_observation[reference_observation["observation_id"]]
        candidate_file = evidence / "fixture-dispatch-candidate.json"
        reference_file = evidence / "fixture-dispatch-reference.json"
        candidate_file.write_text(json.dumps(candidate_receipt, separators=(",", ":")), encoding="utf-8")
        reference_file.write_text(json.dumps(reference_receipt, separators=(",", ":")), encoding="utf-8")
        trace_summary = {
            "schema": "bba-loopback-browser-runtime-trace-summary-v1",
            "target_class": "fixed_allowlisted_loopback_disposable_fixture",
            "browser_surface": "task_browserview_chromium",
            "observation_source": "desktop_chromium_user_session",
            "target_page_loads": 3,
            "observation_statuses": [200, 200, 404],
            "correlation_headers_forwarded": chromium_phase["runtime_trace_correlation_headers"],
            "browser_correlation_public_key_sha256": correlation_public_key_sha256,
            "runtime_receipts": {
                "candidate": hashlib.sha256(json.dumps(candidate_receipt, sort_keys=True,
                    separators=(",", ":")).encode("utf-8")).hexdigest(),
                "reference": hashlib.sha256(json.dumps(reference_receipt, sort_keys=True,
                    separators=(",", ":")).encode("utf-8")).hexdigest(),
            },
            "matched_negative_receipts": 0,
            "tracer_diagnostics": trace_adapter.diagnostics,
            "raw_bodies_recorded": False,
            "vulnerability_state": "not_evaluated",
        }
        (evidence / "runtime-trace-summary.json").write_text(
            json.dumps(trace_summary, sort_keys=True, indent=2), encoding="utf-8")
        target_server.should_exit = True
        target_thread.join(timeout=5)
        assert not target_thread.is_alive(), "instrumented loopback fixture did not stop"

        assert candidate_file.is_file() and reference_file.is_file()
        dispatch_phase = _run_electron(desktop, executable, {
            **common_env,
            "BBA_SMOKE_JOINED_EVIDENCE_PHASE": "dispatch",
            "BBA_SMOKE_JOINED_EVIDENCE_TASK_IDS": json.dumps(task_ids),
            "BBA_SMOKE_JOINED_EVIDENCE_ROUTE_FILES": json.dumps([str(candidate_file), str(reference_file)]),
            "BBA_SMOKE_TASK_REPORT_EXPORT": "1",
        }, "dispatch", evidence)
        assert dispatch_phase["fixture_roles"] == ["candidate_route", "reference_route"]
        assert dispatch_phase["matched_negative_receipts"] == 0
        assert dispatch_phase["route_candidate_association_count"] == 1

        final_report = store.report(joined_task["id"])
        dispatch = final_report["analysis_evidence"]["route_dispatch"]
        assert dispatch["state"] == "verified_for_disposable_fixture"
        assert dispatch["dispatch_count"] == 2
        assert {row["observation_id"] for row in dispatch["dispatches"]} == {
            candidate_observation["observation_id"], reference_observation["observation_id"]}
        assert negative_observation["observation_id"] not in {
            row["observation_id"] for row in dispatch["dispatches"]}
        assert {row["route_ref"] for row in dispatch["dispatches"]} == {
            candidate_receipt["route_ref"], reference_receipt["route_ref"]}
        assert final_report["verdict"]["status"] == "not_evaluated"
        assert store.action_list(joined_task["id"]) == []
        report_text = (evidence / "task-evidence-report.md").read_text(encoding="utf-8")
        assert "fixture_app.py" not in report_text
        assert str(fixtures) not in report_text
        assert root_binding_sha256 in report_text
        assert dependency_evidence["selection_sha256"] in report_text
        assert "BBA_SYNTHETIC_ROUTE_CPG_CANDIDATE_MARKER" not in report_text
        assert "任务 BrowserView Chromium" in report_text
        assert "漏洞状态仍为 not_evaluated" in report_text
        assert "selected_dependency_snapshot_to_signed_build" in report_text

        restore_phase = _run_electron(desktop, executable, {
            **common_env,
            "BBA_SMOKE_JOINED_EVIDENCE_PHASE": "restore",
            "BBA_SMOKE_JOINED_EVIDENCE_TASK_IDS": json.dumps(task_ids),
        }, "restore", evidence)
        assert restore_phase["route_candidate_association_count"] == 1
        assert restore_phase["fixture_dispatch_count"] == 2
        assert restore_phase["action_count"] == 0
        assert restore_phase["active_source_snapshot_loaded"] is False
        restored_report = store.report(joined_task["id"])
        assert restored_report["analysis_evidence"]["dependencies"]["selection_sha256"] == dependency_evidence["selection_sha256"]
        assert restored_report["analysis_evidence"]["joined_evidence_binding"]["attestation"]["state"] == "verified"
        assert restored_report["analysis_evidence"]["joined_evidence_binding"]["source_dependency_binding"][
            "state"] == "signed_pair_verified"
        assert store.get(joined_task["id"])["status"] == "created"
        assert store.action_list(joined_task["id"]) == []
        all_events = store._event_list_for_internal_projection(joined_task["id"])
        assert fixture_source not in json.dumps(all_events)
        assert "BBA_SYNTHETIC_ROUTE_CPG_CANDIDATE_MARKER" not in json.dumps(all_events)
        assert sum(row["type"] == "joined_route_dispatch_attestation" for row in all_events) == 2
    finally:
        if target_server is not None:
            target_server.should_exit = True
        if target_thread is not None:
            target_thread.join(timeout=5)
        target_socket.close()
        api_server.should_exit = True
        api_thread.join(timeout=5)
        api_socket.close()
        engine.dispose()
