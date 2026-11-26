"""Runtime JS -> projection -> bridge regression; no browser/model claim."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import threading
import pytest
from app.agent_bridge import DomainAIToolDispatcher

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("forms,insecure", [(False, False), (True, False), (False, True)])
def test_real_extension_JS_runtime_with_HTTP_bridge(forms, insecure):
    from app.local_server import ThreadedHTTPServer, LocalAIToolHandler
    server = ThreadedHTTPServer(("127.0.0.1", 0), LocalAIToolHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        proc = subprocess.run(["node", str(ROOT / "scripts/v600_extension_flow_harness.js")],
            input=json.dumps({"bridge_url": f"http://127.0.0.1:{server.server_port}", "synthetic_forms": forms,
                             "insecure_context": insecure}),
            text=True, encoding="utf-8", capture_output=True, timeout=30, cwd=ROOT)
        data = json.loads(proc.stdout)
        assert proc.returncode == 0, data
        assert data["passed_count"] == data["check_count"]
        assert data["mode"] == "node_vm_not_browser"
        assert data["backend_results"][0]["checkpoint_status"] == "not_loaded"
    finally:
        server.shutdown(); server.server_close(); thread.join(5)


@pytest.mark.parametrize("name,role", [("note", "ROLE_FREE_TEXT"), ("nonce", "ROLE_SECURITY_TOKEN"),
    ("order_id", "ROLE_OBJECT_IDENTITY"), ("next_url", "ROLE_TARGET_URL")])
def test_parameter_roles_survive_projected_names_without_substring_collision(name, role):
    result = DomainAIToolDispatcher.execute_tool("autonomous_custom_model_inspect", {
        "target_url": "observed_page", "captured_traffic": [{"url": "/observed/traffic_1",
            "method": "POST", "parameter_names": [name], "header_names": [], "status": None}]})["data"]
    assert role in result["parameter_role_matrix"].values()
    assert result["abstracted_routes"][0]["response_status_class"] == "not_observed"
    assert result["verified_findings"] == []


def test_page_claims_do_not_become_library_identity_or_findings():
    data = DomainAIToolDispatcher.execute_tool("autonomous_custom_model_inspect", {
        "target_url": "observed_page", "page_surface": {"script_count": 2,
          "library_identity": "injected_answer", "script_semantics": "injected_answer",
          "external_script_count": {}, "inline_script_count": -2}})["data"]
    surface = data["page_surface_projection"]
    assert surface["library_identity"] == surface["script_semantics"] == "not_observed"
    assert surface["external_script_count"] == surface["inline_script_count"] == 0
    assert {a["ask_type"] for a in data["ask_queries"]} == {"ASK_LIBRARY_IDENTITY", "ASK_SCRIPT_SEMANTICS"}
    assert "injected_answer" not in json.dumps(data)


def test_response_failure_history_survives_backend_route_deduplication():
    data = DomainAIToolDispatcher.execute_tool("autonomous_custom_model_inspect", {
        "target_url": "observed_page", "captured_traffic": [
            {"method": "GET", "url": "/observed/traffic_1", "status": code}
            for code in (200, 403)]})["data"]
    assert data["abstracted_routes_count"] == 1
    route = data["abstracted_routes"][0]
    assert route["response_status_classes"] == ["2xx", "4xx"]
    assert route["response_status_class"] == "4xx"


def test_projection_module_injected_before_both_world_scripts_and_panel():
    manifest = json.loads((ROOT / "extension/manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["content_scripts"]:
        assert entry["js"][0] == "observation.js"
    html = (ROOT / "extension/sidepanel.html").read_text(encoding="utf-8")
    assert html.index('src="observation.js"') < html.index('src="sidepanel.js"')


def test_capability_gate_never_promotes_VM_or_tampered_report():
    from scripts.run_v600_full_flow import complete_requirements, report_hash_valid, sha
    report = {"engineering_gate_passed": True, "end_to_end_capability_gate_passed": True,
        "browser_mode": "node_vm_not_browser"}
    report["report_sha256"] = sha(report)
    assert report_hash_valid(report)
    assert not complete_requirements(report)
    report["browser_mode"] = "actual_browser"
    assert not report_hash_valid(report)
