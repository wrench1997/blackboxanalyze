import json
import uuid

import pytest
from sqlalchemy import create_engine

from app.audit_task_store import AuditTaskStore, TaskConflict, TaskError, metadata
from app.dependency_snapshot import (
    analyze_selection, project_dependency_context, project_dependency_evidence,
    validate_selection,
)


TASK = "12345678-1234-4234-8234-123456789abc"
SELECTION = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
AUTHORIZATION = {
    "authorization_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
    "confirmed": True,
    "confirmation_surface": "native_main_dialog",
}


def files_for(package="uplot", version="1.6.30", *, manifest_spec="^1.6.30", lock_version=3,
              include_lock=True, root_spec=None):
    manifest = {"name": "local-analysis-fixture", "dependencies": {package: manifest_spec}}
    files = [{"path": "package.json", "source": json.dumps(manifest, separators=(",", ":"))}]
    if include_lock:
        if root_spec is None:
            root_spec = manifest_spec
        lock = {"name": "local-analysis-fixture", "lockfileVersion": lock_version}
        if lock_version in (2, 3):
            lock["packages"] = {
                "": {"dependencies": {package: root_spec}},
                f"node_modules/{package}": {"version": version},
            }
        else:
            lock["dependencies"] = {package: {"version": version}}
        files.append({"path": "package-lock.json", "source": json.dumps(lock, separators=(",", ":"))})
    return files


def make_store(tmp_path):
    engine = create_engine("sqlite:///" + (tmp_path / "tasks.sqlite").as_posix())
    metadata.create_all(engine)
    return engine, AuditTaskStore(engine)


def test_exact_vulnerable_pair_is_evaluator_metadata_only_and_source_traceable():
    result = analyze_selection(TASK, SELECTION, files_for())
    assert result["status"] == "dependency_inventory_analysis"
    assert result["analysis_state"] == "resolved_lockfile_inventory"
    assert result["counts"]["resolved_package_count"] == 1
    assert result["counts"]["match_count"] == 1
    match = result["matches"][0]
    assert match["package"] == "uplot" and match["observed_version"] == "1.6.30"
    assert match["cve_id"] == "CVE-2024-21489"
    assert match["classification"] == "known_local_vulnerable_pair_version_match"
    assert match["source_records"] and all(len(row["sha256"]) == 64 for row in match["source_records"])
    assert len(result["catalog_binding"]["catalog_sha256"]) == 64
    assert result["reachable"] == "not_established"
    assert result["runtime_effect"] == "not_evaluated"
    assert result["finding_authority"] is False
    assert result["execution_authority"] is False
    assert result["vulnerability_claim_allowed"] is False
    assert result["network_calls"] == result["package_code_executions"] == 0


@pytest.mark.parametrize(("version", "expected", "match_count"), [
    ("1.6.31", "known_local_fixed_pair_reference_match", 0),
    ("1.6.99", "known_local_package_version_not_in_pair", 0),
])
def test_fixed_and_unlisted_versions_are_negative_controls(version, expected, match_count):
    result = analyze_selection(TASK, SELECTION, files_for(version=version))
    assert result["matches"][0]["classification"] == expected
    assert result["counts"]["match_count"] == match_count
    assert result["reachable"] == "not_established"
    assert result["vulnerability_claim_allowed"] is False


def test_package_outside_local_catalog_is_unmatched_not_declared_safe():
    result = analyze_selection(TASK, SELECTION, files_for(package="unlisted-package", version="9.9.9",
        manifest_spec="^9.9.0"))
    assert result["counts"]["allowlisted_package_count"] == 0
    assert result["counts"]["match_count"] == 0
    assert result["matches"] == []
    assert result["coverage"] == "local_exact_pair_catalog_only"
    assert result["vulnerability_claim_allowed"] is False


def test_catalog_source_root_unbound_version_is_reported_as_unevaluated():
    result = analyze_selection(TASK, SELECTION, files_for(package="ghtml", version="1.7.2",
        manifest_spec="^1.7.2"))
    assert result["counts"]["match_count"] == 0
    assert result["counts"]["root_unbound_pair_count"] == 1
    assert result["matches"][0]["classification"] == "known_local_pair_version_match_source_root_unbound"
    assert result["matches"][0]["evidence_status"] == "oracle_verified_local_adapter_root_unbound"


def test_manifest_only_ranges_and_direct_manifest_lock_mismatch_are_unresolved():
    without_lock = analyze_selection(TASK, SELECTION, files_for(include_lock=False))
    assert without_lock["status"] == "incomplete"
    assert without_lock["analysis_state"] == "manifest_only_unresolved"
    assert without_lock["matches"] == []
    mismatch = analyze_selection(TASK, SELECTION, files_for(root_spec="^1.6.31"))
    assert mismatch["matches"][0]["classification"] == "direct_manifest_lock_mismatch"
    assert mismatch["counts"]["match_count"] == 0


def test_v1_direct_range_and_unresolved_lock_entries_remain_partial():
    v1 = analyze_selection(TASK, SELECTION, files_for(lock_version=1))
    assert v1["matches"][0]["classification"] == "direct_manifest_lock_unverified"
    assert v1["counts"]["match_count"] == 0
    partial_files = files_for()
    lock = json.loads(partial_files[1]["source"])
    lock["packages"]["node_modules/local-workspace"] = {"link": True}
    partial_files[1]["source"] = json.dumps(lock, separators=(",", ":"))
    partial = analyze_selection(TASK, SELECTION, partial_files)
    assert partial["analysis_state"] == "partial_lockfile_inventory"
    assert partial["coverage"] == "partial_local_exact_pair_catalog_only"
    assert partial["counts"]["unresolved_package_count"] == 1
    assert partial["counts"]["match_count"] == 1


def test_selection_selector_and_manifest_contract_reject_out_of_scope_or_ambiguous_inputs():
    with pytest.raises(ValueError, match="dependency_manifest_required"):
        validate_selection(TASK, SELECTION, [{"path": "package-lock.json", "source": "{}"}])
    with pytest.raises(ValueError, match="invalid_dependency_file_path"):
        validate_selection(TASK, SELECTION, [{"path": "../package.json", "source": "{}"}])
    with pytest.raises(ValueError, match="invalid_dependency_selection_size"):
        validate_selection(TASK, SELECTION, [
            {"path": "package.json", "source": "{}"},
            {"path": "package-lock.json", "source": "{}"},
            {"path": "npm-shrinkwrap.json", "source": "{}"},
        ])
    files = files_for()
    binding, _ = validate_selection(TASK, SELECTION, files)
    changed = [dict(row) for row in files]
    changed[0] = {**changed[0], "source": changed[0]["source"] + " "}
    changed_binding, _ = validate_selection(TASK, SELECTION, changed)
    assert binding["selection_sha256"] != changed_binding["selection_sha256"]


def test_store_binds_selection_authorization_refuses_tampering_and_website_lane(tmp_path):
    engine, store = make_store(tmp_path)
    try:
        task = store.create(lane_mode="source_only")
        original = files_for()
        manifest = json.loads(original[0]["source"])
        manifest["name"] = "PRIVATE_MANIFEST_BODY"
        original[0]["source"] = json.dumps(manifest, separators=(",", ":"))
        _, result, duplicate = store.record_repository_dependencies(task["id"], SELECTION, original,
            source_authorization=AUTHORIZATION)
        assert duplicate is False
        assert result["binding"]["task_id"] == task["id"]
        _, same, duplicate = store.record_repository_dependencies(task["id"], SELECTION, original,
            source_authorization=AUTHORIZATION)
        assert duplicate is True and same["binding"] == result["binding"]
        changed = files_for()
        changed[0] = {**changed[0], "source": changed[0]["source"] + " "}
        with pytest.raises(TaskConflict, match="repository_dependency_selection_payload_conflict"):
            store.record_repository_dependencies(task["id"], SELECTION, changed,
                source_authorization=AUTHORIZATION)
        assert store.report(task["id"])["analysis_evidence"]["dependencies"]["state"] == \
            "resolved_lockfile_inventory"
        events = store.event_list(task["id"])
        assert sum(row["type"] == "repository_dependency_analysis" for row in events) == 1
        assert "PRIVATE_MANIFEST_BODY" not in json.dumps(events)
        website = store.create("http://127.0.0.1:19793/", lane_mode="website_only")
        with pytest.raises(TaskError, match="repository_dependency_requires_source_or_joined_lane"):
            store.record_repository_dependencies(website["id"], str(uuid.uuid4()), files_for(),
                source_authorization=AUTHORIZATION)
        joined = store.create("http://127.0.0.1:19793/", lane_mode="joined")
        _, joined_result, joined_duplicate = store.record_repository_dependencies(
            joined["id"], "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee", files_for(),
            source_authorization={**AUTHORIZATION,
                "authorization_id": "ffffffff-ffff-4fff-8fff-ffffffffffff"})
        assert joined_duplicate is False
        assert joined_result["binding"]["task_id"] == joined["id"]
    finally:
        engine.dispose()


def test_dependency_api_requires_exact_authorized_selection_contract(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.audit_tasks_api import get_audit_store, router

    engine, store = make_store(tmp_path)
    task = store.create(lane_mode="source_only")
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store
    body = {"selection_id": SELECTION, "source_authorization": AUTHORIZATION, "files": files_for()}
    try:
        with TestClient(app) as client:
            response = client.post(f"/api/audit/tasks/{task['id']}/repository-dependency-analysis", json=body)
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["analysis"]["binding"]["task_id"] == task["id"]
            assert result["analysis"]["counts"]["match_count"] == 1
            tampered = {**body, "unexpected_raw_field": "must-reject"}
            assert client.post(f"/api/audit/tasks/{task['id']}/repository-dependency-analysis",
                json=tampered).status_code == 422
    finally:
        app.dependency_overrides.pop(get_audit_store, None)
        engine.dispose()


def test_catalog_change_marks_existing_receipt_stale(tmp_path):
    engine, store = make_store(tmp_path)
    try:
        task = store.create(lane_mode="source_only")
        store.record_repository_dependencies(task["id"], SELECTION, files_for(),
            source_authorization=AUTHORIZATION)
        rows = store.event_list(task["id"])
        from app.dependency_snapshot import CATALOG_PATH
        changed_catalog = tmp_path / "changed-catalog.json"
        catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        catalog["description"] += " catalog-version-change"
        changed_catalog.write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
        projected = project_dependency_evidence(store.get(task["id"]), rows, catalog_path=changed_catalog)
        assert projected["state"] == "stale_contract"
        assert projected["reason"] == "catalog_binding_changed"
        assert "matches" not in projected
    finally:
        engine.dispose()


def test_tampered_catalog_match_receipt_fails_closed(tmp_path):
    engine, store = make_store(tmp_path)
    try:
        task = store.create(lane_mode="source_only")
        store.record_repository_dependencies(task["id"], SELECTION, files_for(),
            source_authorization=AUTHORIZATION)
        rows = json.loads(json.dumps(store.event_list(task["id"])))
        row = next(item for item in rows if item["type"] == "repository_dependency_analysis")
        row["payload"]["matches"][0]["observed_version"] = "1.6.31"
        projected = project_dependency_evidence(store.get(task["id"]), rows)
        assert projected["state"] == "incomplete"
        assert projected["reason"] == "invalid_dependency_receipt"
        assert "matches" not in projected
    finally:
        engine.dispose()


def test_report_projection_preserves_catalog_root_unbound_gap(tmp_path):
    engine, store = make_store(tmp_path)
    try:
        task = store.create(lane_mode="source_only")
        store.record_repository_dependencies(task["id"], SELECTION,
            files_for(package="ghtml", version="1.7.2", manifest_spec="^1.7.2"),
            source_authorization=AUTHORIZATION)
        evidence = store.report(task["id"])["analysis_evidence"]["dependencies"]
        assert evidence["state"] == "resolved_lockfile_inventory"
        assert evidence["counts"]["match_count"] == 0
        assert evidence["counts"]["root_unbound_pair_count"] == 1
        assert evidence["matches"][0]["classification"] == \
            "known_local_pair_version_match_source_root_unbound"
    finally:
        engine.dispose()


def test_new_incomplete_selection_supersedes_previous_match_without_reuse(tmp_path):
    engine, store = make_store(tmp_path)
    try:
        task = store.create(lane_mode="source_only")
        store.record_repository_dependencies(task["id"], SELECTION, files_for(),
            source_authorization=AUTHORIZATION)
        assert store.report(task["id"])["analysis_evidence"]["dependencies"]["counts"]["match_count"] == 1
        incomplete_id = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
        store.record_repository_dependencies(task["id"], incomplete_id, files_for(include_lock=False),
            source_authorization={**AUTHORIZATION,
                "authorization_id": "dddddddd-dddd-4ddd-8ddd-dddddddddddd"})
        projected = store.report(task["id"])["analysis_evidence"]["dependencies"]
        assert projected["state"] == "incomplete"
        assert projected["reason"] == "lockfile_not_selected"
        assert "matches" not in projected
    finally:
        engine.dispose()


def test_deepseek_gets_minimal_dependency_projection_without_answer_metadata(tmp_path):
    engine, store = make_store(tmp_path)
    try:
        task = store.create(lane_mode="source_only")
        store.record_repository_dependencies(task["id"], SELECTION, files_for(),
            source_authorization=AUTHORIZATION)
        rows = store.event_list(task["id"])
        context = project_dependency_context(store.get(task["id"]), rows)
        serialized = json.dumps(context, ensure_ascii=False, sort_keys=True)
        assert context["state"] == "snapshot_bound"
        assert context["reachability"] == "not_established"
        for forbidden in ("uplot", "CVE-2024-21489", "1.6.30", "vulnerable_pair", "matches"):
            assert forbidden not in serialized
        from app.deepseek_task_chat import (
            _request_payload, build_task_context, dependency_context_instruction,
        )
        full_context = build_task_context(store, store.get(task["id"]))
        full_serialized = json.dumps(full_context, ensure_ascii=False, sort_keys=True)
        assert "dependency_inventory" in full_context
        for forbidden in ("uplot", "CVE-2024-21489", "1.6.30", "known_local_vulnerable_pair_version_match"):
            assert forbidden not in full_serialized
        assert "包名、版本、CVE/advisory 标签或匹配清单" in dependency_context_instruction(full_context)
        assert "不绑定源码选择根目录、构建产物、部署证明或浏览器请求" in dependency_context_instruction(full_context)
        payload, _digest = _request_payload(full_context, [{"role": "user", "content": "请继续分析"}])
        serialized_request = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        for forbidden in ("uplot", "CVE-2024-21489", "1.6.30", "known_local_vulnerable_pair_version_match"):
            assert forbidden not in serialized_request
    finally:
        engine.dispose()


def test_partial_dependency_context_preserves_ask_state_without_match_details(tmp_path):
    engine, store = make_store(tmp_path)
    try:
        task = store.create(lane_mode="source_only")
        partial_files = files_for()
        lock = json.loads(partial_files[1]["source"])
        lock["packages"]["node_modules/local-workspace"] = {"link": True}
        partial_files[1]["source"] = json.dumps(lock, separators=(",", ":"))
        store.record_repository_dependencies(task["id"], SELECTION, partial_files,
            source_authorization=AUTHORIZATION)
        context = project_dependency_context(store.get(task["id"]), store.event_list(task["id"]))
        serialized = json.dumps(context, ensure_ascii=False)
        assert context["state"] == "snapshot_partial"
        assert "local-workspace" not in serialized
        assert "uplot" not in serialized and "CVE-2024-21489" not in serialized
    finally:
        engine.dispose()
