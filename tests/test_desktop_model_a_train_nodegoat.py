import hashlib
import json
from pathlib import Path

import pytest

from app.desktop_model_a_nodegoat_bridge import NODE_BRIDGE, NodeGoatStdioBridge, safe_target_path
from scripts import collect_desktop_model_a_train_nodegoat_v2 as collector
from scripts import collect_desktop_model_a_train_pygoat_v1 as common


def test_nodegoat_bridge_is_loopback_get_only_and_path_bounded():
    assert safe_target_path("/") == "/"
    assert safe_target_path("/tutorial") == "/tutorial"
    assert safe_target_path("/static/js/app.js") == "/static/js/app.js"
    for path in ("//example.com/", "/?next=/", "/reset", "/%2e%2e/admin", "/a\\b", "/a#fragment"):
        assert safe_target_path(path) is None
    assert "hostname:'127.0.0.1'" in NODE_BRIDGE
    assert "port:4000" in NODE_BRIDGE
    assert "method:'GET'" in NODE_BRIDGE
    assert "Host:x.host" in NODE_BRIDGE
    assert "https.request" not in NODE_BRIDGE


def test_nodegoat_bridge_requires_task_owned_container_and_loopback_port(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("invalid constructor input must fail before docker")
    monkeypatch.setattr("app.desktop_model_a_nodegoat_bridge.subprocess.Popen", unexpected)
    with pytest.raises(ValueError, match="container_identity"):
        NodeGoatStdioBridge("unrelated-container", "127.0.0.1:19876")
    with pytest.raises(ValueError, match="relay_host"):
        NodeGoatStdioBridge("bba-model-a-train-nodegoat-run", "0.0.0.0:19876")
    with pytest.raises(ValueError, match="relay_host"):
        NodeGoatStdioBridge("bba-model-a-train-nodegoat-run", "127.0.0.1:99999")


def test_nodegoat_target_start_contract_is_network_none_mountless_and_tmpfs_only(monkeypatch):
    name = "bba-model-a-train-nodegoat-test"
    container_id = "b" * 64
    observed = {}
    inspect = [{"Id": container_id, "Config": {"Image": collector.IMAGE, "Volumes": None},
        "HostConfig": {"NetworkMode": "none", "Tmpfs": {"/data/db": "rw", "/run": "rw", "/tmp": "rw"},
            "RestartPolicy": {"Name": "no"}, "AutoRemove": True, "CapDrop": ["ALL"],
            "SecurityOpt": ["no-new-privileges"]},
        "NetworkSettings": {"Ports": {"4000/tcp": None}}, "Mounts": [], "State": {"Running": True}}]

    monkeypatch.setattr(collector, "_container_exists", lambda _: False)
    def fake_docker(*args, **kwargs):
        if args[0] == "run":
            observed["run"] = args
            return container_id
        if args[:2] == ("inspect", name):
            return json.dumps(inspect)
        raise AssertionError(args)
    monkeypatch.setattr(collector, "_docker", fake_docker)
    attestation = collector._start_target(name)
    command = observed["run"]
    assert "--network" in command and command[command.index("--network") + 1] == "none"
    assert "--cap-drop" in command and command[command.index("--cap-drop") + 1] == "ALL"
    assert "--pull=never" in command
    assert attestation["container_id_sha256"] == hashlib.sha256(container_id.encode()).hexdigest()
    assert attestation["tmpfs_paths"] == ["/data/db", "/run", "/tmp"]
    assert attestation["bind_or_volume_mount_count"] == 0
    assert attestation["published_port_count"] == 0
    assert attestation["auto_remove"] is True


def test_shared_relay_retains_pygoat_port_default_and_accepts_nodegoat_port():
    legacy = common._LoopbackRelay()
    nodegoat = common._LoopbackRelay(app_port=4000)
    try:
        assert legacy.app_port == 8000
        assert nodegoat.app_port == 4000
    finally:
        legacy.server_close()
        nodegoat.server_close()
    with pytest.raises(ValueError, match="invalid_target_app_port"):
        common._LoopbackRelay(app_port=0)


def test_dom_capture_depth_is_linear_not_ancestor_walk_per_element():
    source = (Path(__file__).resolve().parents[1] / "desktop" / "dom-capture.js").read_text(encoding="utf-8")
    assert "depthByElement" in source
    assert "depthByElement.get(parent)" in source
    assert "for(let p=e.parentElement;p;p=p.parentElement)" not in source


def test_source_analysis_diagnostics_are_bounded_and_deidentified():
    diagnostics = collector._source_analysis_diagnostics({
        "coverage": "partial", "omitted_script_count": 1,
        "scripts": [
            {"path": "/private.js", "source_sha256": "secret", "parse_status": "parsed",
             "ast_node_count": 17,
             "cpg": {"status": "projected"}},
            {"path": "/other.js", "source_sha256": "also-secret", "parse_status": "analysis_worker_failed",
             "cpg": {"status": "unavailable", "reason": "analysis_worker_failed"}},
        ]})
    assert diagnostics["coverage"] == "partial"
    assert diagnostics["schema"] == "bba-source-analysis-diagnostics-v2"
    assert diagnostics["parsed_ast_node_count"] == 17
    assert diagnostics["parse_status_counts"] == {"analysis_worker_failed": 1, "parsed": 1}
    assert diagnostics["cpg_status_counts"] == {"projected": 1, "unavailable": 1}
    assert diagnostics["cpg_unavailable_reason_counts"] == {"analysis_worker_failed": 1}
    assert "/private.js" not in json.dumps(diagnostics) and "secret" not in json.dumps(diagnostics)


def test_independent_audit_rejects_erased_partial_ast_facts_and_complete_claim():
    from scripts.audit_desktop_model_a_train_nodegoat_v2 import _source_ast_contract_errors
    diagnostics = {"schema": "bba-source-analysis-diagnostics-v2", "coverage": "partial",
        "parsed_ast_node_count": 17, "parse_status_counts": {"parsed": 1}}
    record = {"observations": {"javascript_surface": {
        "ast_node_count": 17, "syntax_shape": "partial_parsed_ast"}}}
    assert _source_ast_contract_errors(record, diagnostics) == []
    record["observations"]["javascript_surface"]["ast_node_count"] = "not_observed"
    assert "parsed_ast_facts_not_preserved" in _source_ast_contract_errors(record, diagnostics)
    record["observations"]["javascript_surface"]["syntax_shape"] = "parsed_ast"
    assert "source_syntax_coverage_not_preserved" in _source_ast_contract_errors(record, diagnostics)

