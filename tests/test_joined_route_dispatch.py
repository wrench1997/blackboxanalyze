import base64
import asyncio
import importlib.util
import json
import time
import types
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.audit_task_store import AuditTaskStore, TaskError, metadata
from app.joined_evidence_binding import (ATTESTATION_SCHEMA, ATTESTATION_SCHEMA_V2, canonical_json,
    digest, project_joined_evidence_binding, trusted_key_store)
from app.joined_route_dispatch import ROUTE_DISPATCH_SCHEMA
from app.runtime_route_dispatch_tracer import CORRELATION_HEADER, RuntimeRouteDispatchTracer
from app.repository_route_analysis import (
    analyze_route_inventory,
    matched_runtime_handler,
    public_route_inventory,
    validate_route_inventory_receipt,
)
from app.repository_evidence_projection import (_digest as cpg_digest,
    project_fixture_dispatch_candidate_associations)
from app.repository_whitebox import validate_selection

TASK_AUTH_ID = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"
SELECTION_ID = "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"

FIXTURE_SOURCE = '''from fastapi import FastAPI, Request
from fastapi.routing import APIRoute

class FixtureDB:
    def execute(self, query, value):
        return {"role": "candidate", "record_id": value}

db = FixtureDB()

class DispatchTraceRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()
        async def traced(request):
            response = await handler(request)
            tracer = getattr(request.app.state, "dispatch_tracer", None)
            if tracer is not None:
                tracer(self, request, response)
            return response
        return traced

app = FastAPI()
app.router.route_class = DispatchTraceRoute

@app.get("/records/{user_input_id}")
async def candidate(user_input_id: str):
    return db.execute("SELECT", user_input_id)

@app.get("/controls/{record_id}")
async def reference(record_id: str):
    return {"role": "reference", "record_id": record_id}
'''


def _sha(value):
    import hashlib
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _public_key_map(private_key):
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    public = private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return base64.b64encode(public).decode("ascii")


def _signed_build_deployment(private_key, *, task_id, selection_sha256, target_origin,
                             dependency_selection_sha256=None, repository_root_binding_sha256=None):
    now = int(time.time())
    body = {
        "schema": ATTESTATION_SCHEMA_V2 if dependency_selection_sha256 is not None else ATTESTATION_SCHEMA,
        "attestation_id": str(uuid.uuid4()),
        "task_id": task_id,
        "source_selection_sha256": selection_sha256,
        "build_manifest_sha256": _sha("build-manifest-fixture"),
        "build_artifact_sha256": _sha("build-artifact-fixture"),
        "deployment_manifest_sha256": _sha("deployment-manifest-fixture"),
        "deployment_instance_sha256": _sha("deployment-instance-fixture"),
        "target_origin": target_origin,
        "issued_at": now - 2,
        "expires_at": now + 1200,
        "signer_key_id": "fixture-build-key",
    }
    if dependency_selection_sha256 is not None:
        body["dependency_selection_sha256"] = dependency_selection_sha256
        body["repository_root_binding_sha256"] = repository_root_binding_sha256
    return {**body, "signature": base64.b64encode(private_key.sign(canonical_json(body))).decode("ascii")}


def _signed_route_dispatch(private_key, *, task_id, selection_sha256, inventory,
        deployment_attestation_sha256, deployment_instance_sha256, target_origin,
        observation_id, route, method, status, issued_at=None, **overrides):
    now = int(time.time()) if issued_at is None else issued_at
    body = {
        "schema": ROUTE_DISPATCH_SCHEMA,
        "attestation_id": str(uuid.uuid4()),
        "task_id": task_id,
        "source_selection_sha256": selection_sha256,
        "route_manifest_sha256": inventory["route_manifest_sha256"],
        "deployment_attestation_sha256": deployment_attestation_sha256,
        "deployment_instance_sha256": deployment_instance_sha256,
        "target_origin": target_origin,
        "observation_id": observation_id,
        "route_ref": route["route_ref"],
        "handler_ref": route["handler_ref"],
        "method": method,
        "status": status,
        "dispatch_state": "handler_returned_response",
        "issued_at": now,
        "expires_at": now + 120,
        "signer_key_id": "fixture-runtime-key",
        **overrides,
    }
    return {**body, "signature": base64.b64encode(private_key.sign(canonical_json(body))).decode("ascii")}


def _observation(observation_id, path, status):
    return {"kind": "request", "method": "GET", "path": path,
        "query_keys": [], "resource_type": "fetch", "status": status,
        "observation_id": observation_id}


def _signed_browser_correlation(private_key, *, task_id, observation_id, origin,
        method, path, issued_at):
    body = {
        "schema": "bba-browser-runtime-correlation-v1",
        "task_id": task_id,
        "observation_id": observation_id,
        "origin": origin,
        "method": method,
        "path": path,
        "issued_at": issued_at,
        "signer_key_id": "desktop-test",
    }
    body_bytes = canonical_json(body)
    encode = lambda value: base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")
    return f"{encode(body_bytes)}.{encode(private_key.sign(body_bytes))}"


def test_route_inventory_is_bounded_source_bound_and_redacted():
    task_id = str(uuid.uuid4())
    files = [{"path": "fixture_app.py", "source": FIXTURE_SOURCE}]
    selection_id = str(uuid.uuid4())
    binding, selected = validate_selection(task_id, selection_id, files)
    inventory = analyze_route_inventory(task_id, binding, selected)
    assert validate_route_inventory_receipt(inventory, task_id=task_id,
        selection_sha256=binding["selection_sha256"])
    assert inventory["static_candidate_count"] == 2
    assert all(row["registration_state"] == "direct_fastapi_app_decorator"
        for row in inventory["routes"])
    public = public_route_inventory(inventory)
    assert "path_match_segments" not in json.dumps(public)
    assert "source_file_path" not in json.dumps(public)
    assert "/records/" not in json.dumps(public)
    assert "fixture_app.py" not in json.dumps(public)
    runtime_app = types.ModuleType("fixture_app")
    exec(compile(FIXTURE_SOURCE, "fixture_app.py", "exec"), runtime_app.__dict__)
    candidate_route_object = next(route for route in runtime_app.app.routes
        if getattr(route, "path", None) == "/records/{user_input_id}")
    first = matched_runtime_handler(inventory, "GET", "/records/37", "fixture_app.py",
        candidate_route_object.endpoint.__code__.co_firstlineno)
    assert first[1] is None
    assert first[0]["path_shape"] == "/literal/{path_param}"

    unicode_path = "源码/fixture_app.py"
    unicode_binding, unicode_selected = validate_selection(task_id, str(uuid.uuid4()),
        [{"path": unicode_path, "source": FIXTURE_SOURCE}])
    unicode_inventory = public_route_inventory(analyze_route_inventory(
        task_id, unicode_binding, unicode_selected))
    expected_cpg_file_ref = cpg_digest([task_id, unicode_binding["selection_sha256"],
        unicode_path, unicode_binding["files"][0]["sha256"]])
    assert {route["cpg_file_ref"] for route in unicode_inventory["routes"]} == {expected_cpg_file_ref}
    assert unicode_path not in json.dumps(unicode_inventory, ensure_ascii=False)


def test_route_inventory_keeps_dynamic_and_unmounted_router_candidates_incomplete():
    source = '''from fastapi import FastAPI, APIRouter
app = FastAPI()
router = APIRouter()
route_prefix = "/dynamic"
@app.get(route_prefix + "/records")
def dynamic_route():
    return {}
@router.post("/items/{item_id}")
def router_route(item_id: str):
    return {}
'''
    task_id = str(uuid.uuid4())
    binding, selected = validate_selection(task_id, str(uuid.uuid4()), [
        {"path": "module.py", "source": source}])
    inventory = analyze_route_inventory(task_id, binding, selected)
    assert validate_route_inventory_receipt(inventory, task_id=task_id,
        selection_sha256=binding["selection_sha256"])
    reasons = {row["reason"] for row in inventory["routes"]}
    assert reasons == {"dynamic_route_path", "router_mount_unresolved"}
    assert inventory["static_candidate_count"] == 0
    assert inventory["incomplete_candidate_count"] == 2


def test_joined_v2_attestation_binds_source_dependency_and_native_root_and_invalidates_changes(
        tmp_path, monkeypatch):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    db_path = tmp_path / "joined-v2-binding.sqlite"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    build_key = Ed25519PrivateKey.generate()
    monkeypatch.setenv("BBA_JOINED_ATTESTATION_TRUST_KEYS_JSON",
        json.dumps({"fixture-build-key": _public_key_map(build_key)}))
    target_origin = "http://127.0.0.1:18761"
    root_sha = _sha("selected-repository-root")
    task = store.create(target_origin, lane_mode="joined")
    store.record_repository_source(task["id"], str(uuid.uuid4()),
        [{"path": "fixture_app.py", "source": FIXTURE_SOURCE}],
        repository_root_binding_sha256=root_sha,
        source_authorization={"authorization_id": str(uuid.uuid4()), "confirmed": True,
            "confirmation_surface": "native_main_dialog"})
    dependency_files = [
        {"path": "package.json", "source": '{"name":"fixture","version":"1.0.0"}'},
        {"path": "package-lock.json", "source": json.dumps({"name": "fixture", "version": "1.0.0",
            "lockfileVersion": 3, "packages": {"": {"name": "fixture", "version": "1.0.0"}}})},
    ]
    dependency_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    store.record_repository_dependencies(task["id"], dependency_id, dependency_files,
        repository_root_binding_sha256=root_sha,
        source_authorization={"authorization_id": str(uuid.uuid4()), "confirmed": True,
            "confirmation_surface": "native_main_dialog"})
    report = store.report(task["id"])
    repository = report["analysis_evidence"]["repository"]
    dependency = report["analysis_evidence"]["dependencies"]
    assert repository["repository_root_binding"]["sha256"] == root_sha
    assert dependency["repository_root_binding"]["sha256"] == root_sha
    assert dependency["state"] == "resolved_lockfile_inventory"

    legacy = _signed_build_deployment(build_key, task_id=task["id"],
        selection_sha256=repository["selection_sha256"], target_origin=target_origin)
    with pytest.raises(TaskError, match="dependency_snapshot_attestation_required"):
        store.record_joined_build_deployment_attestation(task["id"], legacy)
    wrong_dependency = _signed_build_deployment(build_key, task_id=task["id"],
        selection_sha256=repository["selection_sha256"], target_origin=target_origin,
        dependency_selection_sha256=_sha("other-dependencies"),
        repository_root_binding_sha256=root_sha)
    with pytest.raises(TaskError, match="dependency_snapshot_mismatch"):
        store.record_joined_build_deployment_attestation(task["id"], wrong_dependency)
    wrong_root = _signed_build_deployment(build_key, task_id=task["id"],
        selection_sha256=repository["selection_sha256"], target_origin=target_origin,
        dependency_selection_sha256=dependency["selection_sha256"],
        repository_root_binding_sha256=_sha("other-root"))
    with pytest.raises(TaskError, match="repository_root_binding_mismatch"):
        store.record_joined_build_deployment_attestation(task["id"], wrong_root)

    attestation = _signed_build_deployment(build_key, task_id=task["id"],
        selection_sha256=repository["selection_sha256"], target_origin=target_origin,
        dependency_selection_sha256=dependency["selection_sha256"],
        repository_root_binding_sha256=root_sha)
    _, duplicate, verification = store.record_joined_build_deployment_attestation(task["id"], attestation)
    assert duplicate is False and verification["state"] == "verified"
    joined = store.report(task["id"])["analysis_evidence"]["joined_evidence_binding"]
    assert joined["source_dependency_binding"]["state"] == "signed_pair_verified"
    assert joined["source_dependency_binding"]["cryptographic_root_proof"] is False
    graph = store.browser_target_graph(task["id"])
    assert any(edge["relation"] == "SIGNED_BUILD_FROM_SELECTED_DEPENDENCY_SNAPSHOT"
        for edge in graph["edges"])

    store.record_repository_dependencies(task["id"], "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
        dependency_files, repository_root_binding_sha256=_sha("different-root"),
        source_authorization={"authorization_id": str(uuid.uuid4()), "confirmed": True,
            "confirmation_surface": "native_main_dialog"})
    mismatch = store.report(task["id"])["analysis_evidence"]["joined_evidence_binding"]
    assert mismatch["state"] == "not_established"
    assert mismatch["reason"] == "repository_root_binding_mismatch"
    assert mismatch["attestation"]["state"] == "incomplete"

    store.record_repository_dependencies(task["id"], "cccccccc-cccc-4ccc-8ccc-cccccccccccc",
        dependency_files, repository_root_binding_sha256=root_sha,
        source_authorization={"authorization_id": str(uuid.uuid4()), "confirmed": True,
            "confirmation_surface": "native_main_dialog"})
    changed = store.report(task["id"])["analysis_evidence"]["joined_evidence_binding"]
    assert changed["state"] == "not_established"
    assert changed["reason"] == "dependency_snapshot_mismatch"
    store.record_repository_source(task["id"], str(uuid.uuid4()),
        [{"path": "fixture_app.py", "source": FIXTURE_SOURCE + "\n# changed snapshot\n"}],
        repository_root_binding_sha256=root_sha,
        source_authorization={"authorization_id": str(uuid.uuid4()), "confirmed": True,
            "confirmation_surface": "native_main_dialog"})
    changed_source = store.report(task["id"])["analysis_evidence"]["joined_evidence_binding"]
    assert changed_source["state"] == "not_established"
    assert changed_source["reason"] == "source_snapshot_mismatch"
    engine.dispose()


def test_truncated_dependency_event_window_never_allows_legacy_v1_binding(monkeypatch):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.generate()
    task_id = str(uuid.uuid4())
    selection_sha = _sha("current-source-selection")
    target_origin = "http://127.0.0.1:18761"
    attestation = _signed_build_deployment(key, task_id=task_id,
        selection_sha256=selection_sha, target_origin=target_origin)
    repository = {"state": "static_candidates", "selection_sha256": selection_sha,
        "repository_root_binding": {"state": "native_explicit_directory_selection_asserted",
            "sha256": _sha("root"), "basis": "native_explicit_directory_selection", "cryptographic": False}}
    task = {"id": task_id, "revision": 1, "lane_mode": "joined", "target_origin": target_origin}
    events = [{"task_id": task_id, "sequence": 1,
        "type": "joined_build_deployment_attestation", "created_at": 1,
        "payload": attestation}]
    dependency_window = {"state": "unknown_window_truncated", "event_window_complete": False}
    binding = project_joined_evidence_binding(task, events, repository,
        dependency_evidence=dependency_window,
        key_store=trusted_key_store(json.dumps({"fixture-build-key": _public_key_map(key)})))
    assert binding["state"] == "not_established"
    assert binding["attestation"]["state"] == "incomplete"
    assert binding["source_dependency_binding"]["state"] == "incomplete"


def test_joined_fixture_dispatch_requires_signed_exact_handler_observation_and_survives_restart(
        tmp_path, monkeypatch):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    monkeypatch.setenv("BBA_ALLOW_DISPOSABLE_TESTCLIENT_OBSERVATIONS", "1")
    db_path = tmp_path / "fixture-task.sqlite"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    build_key = Ed25519PrivateKey.generate()
    runtime_key = Ed25519PrivateKey.generate()
    monkeypatch.setenv("BBA_JOINED_ATTESTATION_TRUST_KEYS_JSON",
        json.dumps({"fixture-build-key": _public_key_map(build_key)}))
    monkeypatch.setenv("BBA_JOINED_RUNTIME_TRACE_TRUST_KEYS_JSON",
        json.dumps({"fixture-runtime-key": _public_key_map(runtime_key)}))
    origin = "http://127.0.0.1:18761"

    task = store.create(origin, lane_mode="joined")
    source_task, source_result, duplicate = store.record_repository_source(
        task["id"], SELECTION_ID, [{"path": "fixture_app.py", "source": FIXTURE_SOURCE}],
        source_authorization={"authorization_id": TASK_AUTH_ID, "confirmed": True,
            "confirmation_surface": "native_main_dialog"})
    assert duplicate is False
    assert source_result["route_inventory"]["static_candidate_count"] == 2
    assert "path_match_segments" not in json.dumps(source_result)
    assert "/records/" not in json.dumps(source_result)

    private_build = _signed_build_deployment(build_key, task_id=task["id"],
        selection_sha256=source_result["binding"]["selection_sha256"], target_origin=origin)
    _, duplicate, build_verification = store.record_joined_build_deployment_attestation(
        task["id"], private_build)
    assert duplicate is False and build_verification["state"] == "verified"

    rows = store._event_list_for_internal_projection(task["id"])
    source_event = next(row for row in rows if row["type"] == "repository_source_analysis")
    inventory = source_event["payload"]["route_inventory"]
    joined = store.report(task["id"])["analysis_evidence"]["joined_evidence_binding"]
    deployment_sha = private_build["deployment_instance_sha256"]
    deployment_attestation_sha = joined["attestation"]["sha256"]

    module = types.ModuleType("fixture_app")
    exec(compile(FIXTURE_SOURCE, "fixture_app.py", "exec"), module.__dict__)
    receipts = []

    def actual_dispatch_tracer(route_object, request, response):
        observation_id = request.headers.get("x-bba-observation-id")
        source_path = "fixture_app.py"
        handler_line = route_object.endpoint.__code__.co_firstlineno
        route, error = matched_runtime_handler(inventory, request.method, request.url.path,
            source_path, handler_line)
        if error:
            raise AssertionError(error)
        receipt = _signed_route_dispatch(runtime_key, task_id=task["id"],
            selection_sha256=source_result["binding"]["selection_sha256"], inventory=inventory,
            deployment_attestation_sha256=deployment_attestation_sha,
            deployment_instance_sha256=deployment_sha, target_origin=origin,
            observation_id=observation_id, route=route, method=request.method,
            status=response.status_code)
        receipts.append(receipt)

    module.app.state.dispatch_tracer = actual_dispatch_tracer
    candidate_id, reference_id, negative_id = (str(uuid.uuid4()) for _ in range(3))
    with TestClient(module.app, base_url=origin) as client:
        candidate_response = client.get("/records/37", headers={"x-bba-observation-id": candidate_id})
        reference_response = client.get("/controls/37", headers={"x-bba-observation-id": reference_id})
        negative_response = client.get("/not-found", headers={"x-bba-observation-id": negative_id})
    assert candidate_response.status_code == reference_response.status_code == 200
    assert negative_response.status_code == 404
    assert len(receipts) == 2

    store.record_browser_observations(task["id"], str(uuid.uuid4()), [
        _observation(candidate_id, "/records/37", 200),
        _observation(reference_id, "/controls/37", 200),
        _observation(negative_id, "/not-found", 404),
    ], source="disposable_fixture_test_client")

    api = FastAPI()
    from app.audit_tasks_api import get_audit_store, router
    api.include_router(router)
    api.dependency_overrides[get_audit_store] = lambda: store
    api_client = TestClient(api)
    api_receipts = []
    monkeypatch.delenv("BBA_JOINED_RUNTIME_TRACE_TRUST_KEYS_JSON", raising=False)
    with pytest.raises(TaskError, match="joined_route_dispatch_trust_store_unconfigured"):
        store.record_joined_route_dispatch_attestation(task["id"], receipts[0])
    monkeypatch.setenv("BBA_JOINED_RUNTIME_TRACE_TRUST_KEYS_JSON",
        json.dumps({"fixture-runtime-key": _public_key_map(runtime_key)}))
    for receipt in receipts:
        response = api_client.post(
            f"/api/audit/tasks/{task['id']}/joined-route-dispatch-attestation",
            json={"attestation": receipt})
        assert response.status_code == 200
        api_receipts.append(response.json())
        assert response.json()["verification"]["state"] == "verified"
        assert receipt["signature"] not in response.text

    negative_receipt = _signed_route_dispatch(runtime_key, task_id=task["id"],
        selection_sha256=source_result["binding"]["selection_sha256"], inventory=inventory,
        deployment_attestation_sha256=deployment_attestation_sha,
        deployment_instance_sha256=deployment_sha, target_origin=origin,
        observation_id=negative_id, route=next(row for row in inventory["routes"]
            if row["route_ref"] == receipts[0]["route_ref"]), method="GET", status=404)
    with pytest.raises(TaskError, match="joined_route_dispatch_route_match_missing"):
        store.record_joined_route_dispatch_attestation(task["id"], negative_receipt)

    report = store.report(task["id"])
    route_proof = report["analysis_evidence"]["route_dispatch"]
    assert route_proof["state"] == "verified_for_disposable_fixture"
    assert report["analysis_evidence"]["fixture_dispatch_candidate_associations"]["state"] == \
        "observed_fixture_scope_matches"
    assert route_proof["dispatch_count"] == 2
    assert {row["status"] for row in route_proof["dispatches"]} == {200}
    assert {row["observation_source"] for row in route_proof["dispatches"]} == {
        "disposable_fixture_test_client"}
    assert report["verdict"]["status"] == "not_evaluated"
    scope_links = report["analysis_evidence"]["repository"]["route_candidate_associations"]
    assert scope_links["state"] == "observed_scope_matches"
    assert scope_links["association_count"] == 1
    assert scope_links["associations"][0]["route_ref"] == receipts[0]["route_ref"]
    assert scope_links["associations"][0]["site_roles"] == ["source_endpoint", "sink_endpoint"]
    graph = store.browser_target_graph(task["id"])
    assert graph["joined_evidence_binding"]["route_to_handler"] == "not_established"
    assert graph["route_dispatch_evidence"]["state"] == "verified_for_disposable_fixture"
    assert sum(edge["relation"] == "STATIC_DECORATOR_BINDS_HANDLER" for edge in graph["edges"]) == 2
    scope_edges = [edge for edge in graph["edges"]
        if edge["relation"] == "HANDLER_SCOPE_CONTAINS_CPG_ENDPOINT"]
    assert len(scope_edges) == 1
    assert scope_edges[0]["source"] == "repository-handler:" + receipts[0]["handler_ref"]
    assert scope_edges[0]["target"] == "repository-candidate:" + scope_links["associations"][0]["candidate_ref"]
    assert scope_edges[0]["runtime_reachability"] == "not_established"
    dispatch_nodes = [node for node in graph["nodes"] if node["type"] == "FixtureRouteDispatch"]
    assert len(dispatch_nodes) == 2
    fixture_scope = graph["fixture_dispatch_candidate_associations"]
    assert fixture_scope["state"] == "observed_fixture_scope_matches"
    assert fixture_scope["association_count"] == 1
    assert fixture_scope["path_execution"] == fixture_scope["value_flow"] == "not_established"
    assert fixture_scope["finding_authority"] is fixture_scope["execution_authority"] is False
    static_candidate_id = "repository-candidate:" + scope_links["associations"][0]["candidate_ref"]
    deployment_id = "deployment-instance:" + private_build["deployment_instance_sha256"]
    for dispatch in graph["route_dispatch_evidence"]["dispatches"]:
        dispatch_id = "fixture-route-dispatch:" + dispatch["attestation_sha256"]
        dispatch_edges = [edge for edge in graph["edges"] if edge["source"] == dispatch_id]
        assert {edge["target"] for edge in dispatch_edges} >= {
            "repository-route:" + dispatch["route_ref"],
            "repository-handler:" + dispatch["handler_ref"],
            deployment_id,
        }
        request_ref = digest([task["id"], "browser-observation-v1", dispatch["observation_id"]])
        request = next(node for node in graph["nodes"] if node["type"] == "Request" and
            request_ref in node.get("observation_refs", []))
        assert any(edge["target"] == request["id"] and edge["source"] == dispatch_id and
            edge["relation"] == "VERIFIED_FIXTURE_DISPATCH_BINDS_BROWSER_OBSERVATION"
            for edge in dispatch_edges)
        path_match_edges = [edge for edge in dispatch_edges
            if edge["relation"] == "FIXTURE_DISPATCH_MATCHES_STATIC_CPG_CANDIDATE_SCOPE"]
        if dispatch["route_ref"] == scope_links["associations"][0]["route_ref"]:
            assert len(path_match_edges) == 1
            assert path_match_edges[0]["target"] == static_candidate_id
            assert path_match_edges[0]["supporting_evidence_refs"]
            assert path_match_edges[0]["path_execution"] == "not_established"
            assert path_match_edges[0]["value_flow"] == "not_established"
            assert path_match_edges[0]["finding_authority"] is False
        else:
            assert path_match_edges == []
    assert not any(edge["relation"] == "REQUEST_TO_HANDLER" for edge in graph["edges"])
    assert not any(edge["relation"] in {"REQUEST_TO_SINK", "RUNTIME_VALUE_FLOW"}
        for edge in graph["edges"])

    repository_evidence = report["analysis_evidence"]["repository"]
    dispatch_evidence = report["analysis_evidence"]["route_dispatch"]
    assert dispatch_evidence["source_selection_sha256"] == repository_evidence["selection_sha256"]
    assert project_fixture_dispatch_candidate_associations(
        {**dispatch_evidence, "task_revision": dispatch_evidence["task_revision"] + 1},
        repository_evidence)["state"] == "incomplete"
    assert project_fixture_dispatch_candidate_associations(
        {**dispatch_evidence, "source_selection_sha256": "0" * 64},
        repository_evidence)["state"] == "incomplete"

    wrong_route_receipt = _signed_route_dispatch(runtime_key, task_id=task["id"],
        selection_sha256=source_result["binding"]["selection_sha256"], inventory=inventory,
        deployment_attestation_sha256=deployment_attestation_sha,
        deployment_instance_sha256=deployment_sha, target_origin=origin,
        observation_id=candidate_id, route=next(row for row in inventory["routes"]
            if row["route_ref"] == receipts[1]["route_ref"]), method="GET", status=200)
    with pytest.raises(TaskError, match="joined_route_dispatch_route_handler_binding_mismatch"):
        store.record_joined_route_dispatch_attestation(task["id"], wrong_route_receipt)

    forged = dict(receipts[0], signature=base64.b64encode(bytes(64)).decode("ascii"),
        attestation_id=str(uuid.uuid4()))
    with pytest.raises(TaskError, match="joined_route_dispatch_signature_invalid"):
        store.record_joined_route_dispatch_attestation(task["id"], forged)

    api_events = store.event_list(task["id"])
    public_json = json.dumps(api_events, ensure_ascii=False)
    for receipt in receipts:
        assert receipt["signature"] not in public_json
    assert "path_match_segments" not in public_json
    assert "source_file_path" not in public_json
    assert "/records/" not in json.dumps(source_result["route_inventory"], ensure_ascii=False)
    assert "/records/" not in json.dumps(report["analysis_evidence"]["route_dispatch"], ensure_ascii=False)

    from app.deepseek_task_chat import build_task_context
    context = build_task_context(store, store.get(task["id"]))
    context_json = json.dumps(context, ensure_ascii=False)
    for receipt in receipts:
        assert receipt["signature"] not in context_json
    assert context["route_dispatch_evidence"]["state"] == "verified_for_disposable_fixture"
    assert context["cross_surface_association"]["route_to_handler"] == "verified_for_disposable_fixture"
    assert context["cross_surface_association"]["route_to_static_candidate_scope"]["association_count"] == 1
    assert context["cross_surface_association"]["fixture_dispatch_to_static_path_scope"]["association_count"] == 1
    assert context["cross_surface_association"]["fixture_dispatch_to_static_path_scope"]["value_flow"] == "not_established"
    assert context["cross_surface_association"]["business_contract_coordinate_overlap"]["state"] == \
        "no_business_contract_candidates"
    assert context["repository_evidence"]["route_candidate_associations"]["runtime_reachability"] == "not_established"

    task_revision = store.get(task["id"])["revision"]
    engine.dispose()
    recovered_engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    recovered_store = AuditTaskStore(recovered_engine)
    recovered = recovered_store.report(task["id"])
    assert recovered_store.get(task["id"])["revision"] == task_revision
    assert recovered["analysis_evidence"]["route_dispatch"]["state"] == "verified_for_disposable_fixture"
    assert recovered["analysis_evidence"]["route_dispatch"]["dispatch_count"] == 2
    assert recovered["verdict"]["status"] == "not_evaluated"
    recovered_graph = recovered_store.browser_target_graph(task["id"])
    assert recovered_graph["repository_evidence"]["route_candidate_associations"]["association_count"] == 1
    assert sum(node["type"] == "FixtureRouteDispatch" for node in recovered_graph["nodes"]) == 2
    recovered_engine.dispose()


def test_route_dispatch_lane_boundaries_keep_website_only_unlinked(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'lane-boundaries.sqlite'}")
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    source_task = store.create(lane_mode="source_only")
    website_task = store.create("http://127.0.0.1:18761", lane_mode="website_only")
    observation = _observation(str(uuid.uuid4()), "/records/37", 200)
    with pytest.raises(TaskError, match="website_lane_required"):
        store.record_browser_observations(source_task["id"], str(uuid.uuid4()), [observation])
    _, source_result, duplicate = store.record_repository_source(source_task["id"], SELECTION_ID,
        [{"path": "fixture_app.py", "source": FIXTURE_SOURCE}],
        source_authorization={"authorization_id": TASK_AUTH_ID, "confirmed": True,
            "confirmation_surface": "native_main_dialog"})
    assert duplicate is False and source_result["route_inventory"]["static_candidate_count"] == 2
    source_report = store.report(source_task["id"])
    assert source_report["analysis_evidence"]["repository"]["route_candidate_associations"]["association_count"] == 1
    source_graph = store.browser_target_graph(source_task["id"])
    assert "RepositoryCandidate" in {node["type"] for node in source_graph["nodes"]}
    assert "Request" not in {node["type"] for node in source_graph["nodes"]}
    with pytest.raises(TaskError, match="repository_source_requires_source_or_joined_lane"):
        store.record_repository_source(website_task["id"], SELECTION_ID,
            [{"path": "fixture_app.py", "source": FIXTURE_SOURCE}],
            source_authorization={"authorization_id": TASK_AUTH_ID, "confirmed": True,
                "confirmation_surface": "native_main_dialog"})
    store.record_browser_observations(website_task["id"], str(uuid.uuid4()), [observation])
    report = store.report(website_task["id"])
    assert "repository" not in report["analysis_evidence"]
    assert report["analysis_evidence"]["joined_evidence_binding"]["state"] == "website_only_no_source"
    engine.dispose()


def test_runtime_dispatch_tracer_requires_signed_single_use_browser_correlation(tmp_path):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    task_id = str(uuid.uuid4())
    selection_id = str(uuid.uuid4())
    source_file = tmp_path / "fixture_app.py"
    source_file.write_text(FIXTURE_SOURCE, encoding="utf-8")
    source_text = source_file.read_bytes().decode("utf-8")
    binding, selected = validate_selection(task_id, selection_id,
        [{"path": "fixture_app.py", "source": source_text}])
    inventory = analyze_route_inventory(task_id, binding, selected)
    spec = importlib.util.spec_from_file_location("runtime_fixture_app", source_file)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    route = next(row for row in module.app.routes
        if getattr(row, "path", None) == "/records/{user_input_id}")

    browser_key = Ed25519PrivateKey.generate()
    runtime_key = Ed25519PrivateKey.generate()
    now = 1_800_000_000
    origin = "http://127.0.0.1:18762"
    receipts = []

    async def target(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"fixture"})

    tracer = RuntimeRouteDispatchTracer(target, task_id=task_id,
        selection_sha256=binding["selection_sha256"], route_inventory=inventory,
        deployment_attestation_sha256=_sha("deployment-attestation"),
        deployment_instance_sha256=_sha("deployment-instance"), target_origin=origin,
        runtime_source_paths={str(source_file.resolve()): "fixture_app.py"},
        runtime_private_key=runtime_key, runtime_signer_key_id="runtime-test",
        browser_correlation_public_key=browser_key.public_key(),
        browser_correlation_signer_key_id="desktop-test", receipt_sink=receipts.append,
        clock=lambda: now)

    async def dispatch(path, token):
        scope = {
            "type": "http", "method": "GET", "path": path, "scheme": "http",
            "headers": [(b"host", b"127.0.0.1:18762"),
                (CORRELATION_HEADER, token.encode("ascii"))],
            "server": ("127.0.0.1", 18762), "client": ("127.0.0.1", 45000),
            "route": route,
        }
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}
        async def send(_message):
            return None
        await tracer(scope, receive, send)

    observation_id = str(uuid.uuid4())
    token = _signed_browser_correlation(browser_key, task_id=task_id,
        observation_id=observation_id, origin=origin, method="GET",
        path="/records/37", issued_at=now)
    asyncio.run(dispatch("/records/37", token))
    assert len(receipts) == 1
    assert receipts[0]["observation_id"] == observation_id
    expected_route, expected_error = matched_runtime_handler(inventory, "GET", "/records/37",
        "fixture_app.py", route.endpoint.__code__.co_firstlineno)
    assert expected_error is None
    assert receipts[0]["route_ref"] == expected_route["route_ref"]
    receipt_body = {key: value for key, value in receipts[0].items() if key != "signature"}
    runtime_key.public_key().verify(base64.b64decode(receipts[0]["signature"]),
        canonical_json(receipt_body))
    assert "fixture" not in json.dumps(receipts[0])

    asyncio.run(dispatch("/records/37", token))
    mismatched_token = _signed_browser_correlation(browser_key, task_id=task_id,
        observation_id=str(uuid.uuid4()), origin=origin, method="GET",
        path="/records/38", issued_at=now)
    asyncio.run(dispatch("/records/37", mismatched_token))
    assert len(receipts) == 1
    assert tracer.diagnostics["correlation_replay"] == 1
    assert tracer.diagnostics["correlation_binding_mismatch"] == 1
    assert tracer.diagnostics["receipts_signed"] == 1
