from __future__ import annotations

import asyncio
import importlib.util
import json
import threading
from pathlib import Path

import pytest
from http.server import ThreadingHTTPServer

from app.lab_active_probe import run_active_lab_scan
from app.codex_vuln_lab_adapter import CodexVulnLabAdapter


ROOT = Path(__file__).resolve().parents[1]
LAB_APP = ROOT / "codex-vuln-lab" / "app.py"


def _load_lab_module():
    spec = importlib.util.spec_from_file_location("codex_vuln_lab_app", LAB_APP)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _string_leaves(value):
    """Return only string leaves so short payloads are not confused with numbers."""
    if isinstance(value, dict):
        for child in value.values():
            yield from _string_leaves(child)
    elif isinstance(value, list):
        for child in value:
            yield from _string_leaves(child)
    elif isinstance(value, str):
        yield value


@pytest.fixture()
def live_lab():
    module = _load_lab_module()
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.LabHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def _run(coro):
    return asyncio.run(coro)


def test_real_loopback_adapter_replays_full_lab_taxonomy(live_lab):
    families = [
        "reflected_xss",
        "dom_xss_surface",
        "stored_xss",
        "sql_injection",
        "ssrf_internal",
        "xxe_local_entity",
        "path_traversal",
        "csrf_state_change",
        "open_redirect",
        "authorization_object",
        "logic_replay",
        "parameter_tampering",
        "workflow_state_machine",
    ]
    report = _run(
        run_active_lab_scan(
            live_lab + "/",
            operator_confirmed=True,
            allow_stateful=True,
            adapter_name="codex-vuln-lab-v2",
            model_mode="pg380_reasoner",
            families=families,
            max_routes=96,
            max_probes=128,
        )
    )
    assert report["typed_oracle"]["available"] is True
    assert report["reset"]["fresh_reset_proof_available"] is True
    assert report["counts"]["sent"] > 0
    assert report["counts"]["confirmed_positive"] >= 9
    assert report["counts"]["abstain"] == 0
    assert report["safety"]["external_network"] is False
    assert report["safety"]["raw_response_body_stored"] is False
    assert report["model"]["enabled"] is True
    assert report["model"]["backend"] == "pg380_abstract_reasoner"
    assert report["model"]["decision_count"] >= report["counts"]["sent"]
    assert report["model"]["model_action_changed_after_failure"] is True
    assert report["model"]["model_materially_changed_scheduler"] is True
    assert report["model"]["reprioritized_pending_plan_count"] > 0
    assert report["model"]["payload_binding_count"] > 0
    assert report["model"]["model_context_includes_wire_payload"] is False
    assert report["model"]["model_context_includes_raw_response"] is False
    assert report["promotion"] == {"training": False, "memory": False, "payload_catalog": False, "vulnerability_claim": False}
    positives = [item for item in report["probes"] if item.get("decision") == "confirmed_positive"]
    assert {item["family"] for item in positives} >= {
        "sql_injection",
        "ssrf_internal",
        "xxe_local_entity",
        "path_traversal",
        "open_redirect",
        "authorization_object",
        "logic_replay",
    }
    assert not {item["family"] for item in positives} & {
        "csrf_state_change", "parameter_tampering", "workflow_state_machine"}
    xss_rows = [item for item in report["probes"] if item.get("family") in {
        "reflected_xss", "stored_xss", "dom_xss_surface"} and item.get("status") == "sent"]
    assert xss_rows
    assert all(item["decision"] != "confirmed_positive" for item in xss_rows)
    assert all(item["typed_oracle"]["positive_authority"] is False for item in xss_rows)
    assert all(item["typed_oracle"]["status"] == "insufficient_browser_execution_evidence"
        for item in xss_rows)
    assert all(item["typed_oracle"]["required_evidence"] == "same_task_browser_execution_receipt"
        for item in xss_rows)
    dom_rows = [item for item in xss_rows if item.get("family") == "dom_xss_surface"]
    evaluator_rows = [
        item["responses"].get("verification", {}).get("dom_evaluator")
        for item in dom_rows
        if isinstance(item.get("responses"), dict)
    ]
    assert evaluator_rows
    assert all("DOM_MARKER_PROPAGATED" in row["json"]["tokens"] for row in evaluator_rows if row)
    assert all(row["json"]["booleans"].get("script_executed") is False
        for row in evaluator_rows if row)
    for item in positives:
        assert item["typed_oracle"]["positive_authority"] is True
        assert item["typed_oracle"]["matched_negative_clean"] is True
        if item["family"] == "authorization_object":
            assert item["typed_oracle"]["matched_reference_authorized"] is True
        else:
            assert item["typed_oracle"]["matched_reference_clean"] is True
        assert item["typed_oracle"]["fresh_reset"] is True
        assert len(item["evidence_sha256"]) == 64
        assert item.get("raw_response_body_stored") is False
        assert item["model_decision"]["selected_by_model"] is True
        assert item["model_decision"]["safe_to_send"] is False
        assert item["model_decision"]["wire_binding"] == "reviewed_target_adapter_template"
        assert "model_input_projection" in item["model_decision"]
        if item.get("payload_manifest", {}).get("value"):
            generated = item["model_payload_generation"]
            assert generated["status"] == "generated"
            assert generated["value"] == item["payload_manifest"]["value"]
            assert generated["raw_payload_in_model_context"] is False
            model_strings = {
                leaf.casefold()
                for leaf in _string_leaves(item["model_decision"]["model_input_projection"])
            }
            assert generated["value"].casefold() not in model_strings
    # The operator payload remains available to the handoff, while response
    # bodies stay out of the serialized report.
    assert any(item.get("payload_manifest", {}).get("kind") == "marker_markup"
        for item in report["probes"] if item.get("status") == "sent")
    encoded = json.dumps(report, ensure_ascii=False).casefold()
    assert '"response_body":' not in encoded
    assert '"raw_response_body":' not in encoded
    assert '"url":' not in json.dumps(
        [item["model_decision"]["model_input_projection"] for item in report["probes"] if item.get("model_decision")],
        ensure_ascii=False,
    ).casefold()


def test_adapter_requires_loopback_target(live_lab, monkeypatch):
    monkeypatch.setenv("SIFT_AUTHORIZED_DOCKER_TARGETS", "http://172.17.0.2:8080")
    with pytest.raises(ValueError, match="loopback"):
        _run(
            run_active_lab_scan(
                "http://172.17.0.2:8080/",
                operator_confirmed=True,
                adapter_name="codex-vuln-lab-v2",
            )
        )


def test_typed_sql_oracle_requires_clean_reference_and_matched_negative():
    adapter = CodexVulnLabAdapter()
    candidate = {
        'status_class': '2xx',
        'json': {'tokens': [], 'numbers': {'rows': 2}, 'booleans': {}},
    }
    reference = {
        'status_class': '2xx',
        'json': {'tokens': [], 'numbers': {'rows': 1}, 'booleans': {}},
    }
    negative = {
        'status_class': '2xx',
        'json': {'tokens': [], 'numbers': {'rows': 0}, 'booleans': {}},
    }
    reset = {'clean': True}
    positive = adapter.evaluate_standard(
        {'family': 'sql_injection'}, observation={'candidate_signal': True},
        candidate=candidate, reference=reference, replay=candidate, negative=negative,
        verifications={}, reset=reset, marker='sift-lab-0000000000')
    assert positive['decision'] == 'confirmed_positive'
    assert positive['typed_oracle']['matched_reference_clean'] is True
    assert positive['typed_oracle']['matched_negative_clean'] is True
    assert positive['typed_oracle']['replay_stable'] is True
    assert positive['typed_oracle']['row_counts']=={
        'candidate':2,'reference':1,'replay':2,'negative':0}

    contaminated_reference = adapter.evaluate_standard(
        {'family': 'sql_injection'}, observation={'candidate_signal': True},
        candidate=candidate, reference=candidate, replay=candidate, negative=negative,
        verifications={}, reset=reset, marker='sift-lab-0000000000')
    assert contaminated_reference['decision'] == 'clean_observation'
    assert contaminated_reference['typed_oracle']['positive_authority'] is False
    assert contaminated_reference['typed_oracle']['matched_reference_clean'] is False

    unstable_replay = adapter.evaluate_standard(
        {'family': 'sql_injection'}, observation={'candidate_signal': True},
        candidate=candidate, reference=reference,
        replay={**reference}, negative=negative,
        verifications={}, reset=reset, marker='sift-lab-0000000000')
    assert unstable_replay['decision'] == 'candidate'
    assert unstable_replay['typed_oracle']['positive_authority'] is False
    assert unstable_replay['typed_oracle']['replay_stable'] is False


def test_sql_parser_error_is_incomplete_candidate_not_clean_negative():
    adapter = CodexVulnLabAdapter()
    error = {'status_class': '4xx', 'json': {
        'tokens': [], 'numbers': {}, 'booleans': {},
    }}
    reference = {'status_class': '2xx', 'json': {
        'tokens': [], 'numbers': {'rows': 1}, 'booleans': {},
    }}
    negative = {'status_class': '2xx', 'json': {
        'tokens': [], 'numbers': {'rows': 0}, 'booleans': {},
    }}

    result = adapter.evaluate_standard(
        {'family': 'sql_injection'}, observation={'candidate_signal': True},
        candidate=error, reference=reference, replay=error, negative=negative,
        verifications={}, reset={'clean': True}, marker='sift-lab-0000000000')

    assert result['decision'] == 'candidate'
    assert result['typed_oracle']['status'] == 'incomplete_response_observation'
    assert result['typed_oracle']['observation_complete'] is False
    assert result['typed_oracle']['candidate_signal'] is False
    assert result['typed_oracle']['positive'] is False
    assert result['typed_oracle']['positive_authority'] is False
    assert result['typed_oracle']['row_counts'] == {
        'candidate': None, 'reference': 1, 'replay': None, 'negative': 0,
    }


def test_operator_reviewed_custom_payload_is_sent_and_typed(live_lab):
    report = _run(
        run_active_lab_scan(
            live_lab + "/",
            operator_confirmed=True,
            adapter_name="codex-vuln-lab-v2",
            model_mode="pg380_reasoner",
            families=["reflected_xss"],
            custom_payloads=[
                {
                    "payload_id": "reviewed-sql-test",
                    "family": "sql_injection",
                    "path": "/vuln/sql",
                    "method": "GET",
                    "field": "id",
                    "value": "1 OR 1=1",
                    "operator_reviewed": True,
                }
            ],
            max_routes=64,
            max_probes=1,
        )
    )
    custom = [item for item in report["probes"] if item.get("custom_payload")]
    assert len(custom) == 1
    item = custom[0]
    assert item["status"] == "sent"
    assert item["decision"] == "confirmed_positive"
    assert item["typed_oracle"]["positive_authority"] is True
    assert item["model_payload_generation"]["value"] == "1 OR 1=1"
    assert item["model_payload_generation"]["raw_payload_in_model_context"] is False
    assert len(item["evidence_sha256"]) == 64


def test_custom_payload_requires_review_and_target_adapter(live_lab):
    with pytest.raises(ValueError, match="operator_reviewed"):
        _run(
            run_active_lab_scan(
                live_lab + "/",
                operator_confirmed=True,
                adapter_name="codex-vuln-lab-v2",
                families=[],
                custom_payloads=[
                    {
                        "payload_id": "unreviewed",
                        "family": "sql_injection",
                        "path": "/vuln/sql",
                        "method": "GET",
                        "field": "id",
                        "value": "1 OR 1=1",
                        "operator_reviewed": False,
                    }
                ],
            )
        )


def test_custom_reflected_and_stored_xss_payloads_use_their_marker(live_lab):
    reflected = '<span data-sift-marker="reviewed-reflected">reviewed-reflected</span>'
    stored = '<span data-sift-marker="reviewed-stored">reviewed-stored</span>'
    dom = '<span data-sift-marker="reviewed-dom">reviewed-dom</span>'
    report = _run(
        run_active_lab_scan(
            live_lab + "/",
            operator_confirmed=True,
            allow_stateful=True,
            adapter_name="codex-vuln-lab-v2",
            model_mode="pg380_reasoner",
            families=[],
            custom_payloads=[
                {
                    "payload_id": "reviewed-reflected-xss",
                    "family": "reflected_xss",
                    "path": "/vuln/xss",
                    "method": "GET",
                    "field": "q",
                    "value": reflected,
                    "operator_reviewed": True,
                },
                {
                    "payload_id": "reviewed-stored-xss",
                    "family": "stored_xss",
                    "path": "/vuln/stored-xss",
                    "method": "POST",
                    "field": "message",
                    "value": stored,
                    "operator_reviewed": True,
                },
                {
                    "payload_id": "reviewed-dom-xss",
                    "family": "dom_xss_surface",
                    "path": "/vuln/dom",
                    "method": "GET",
                    "field": "source",
                    "value": dom,
                    "operator_reviewed": True,
                },
            ],
            max_routes=64,
            max_probes=16,
        )
    )
    custom = {
        probe["payload_manifest"]["payload_id"]: probe
        for probe in report["probes"]
        if probe.get("custom_payload")
    }
    assert set(custom) == {"reviewed-reflected-xss", "reviewed-stored-xss", "reviewed-dom-xss"}
    assert all(item["decision"] == "candidate" for item in custom.values())
    assert all(item["typed_oracle"]["positive_authority"] is False for item in custom.values())
    assert all(item["typed_oracle"]["status"] == "insufficient_browser_execution_evidence"
        for item in custom.values())
    dom_projection = custom["reviewed-dom-xss"]["model_decision"]["model_input_projection"]
    assert dom_projection["surface_context"] == "html_dom"
    assert {"document", "dataset", "urlsearchparams"}.issubset(
        set(dom_projection["javascript_surface"]["api_kinds"])
    )
    assert dom_projection["javascript_surface"]["decoder_chain"][:2] == ["query_parse", "field_extract"]
    assert dom_projection["javascript_surface"]["source_to_sink_shape"] == "location_search_to_dom_property_sink"
    assert dom not in {leaf for leaf in _string_leaves(dom_projection)}
    with pytest.raises(ValueError, match="target-specific adapter"):
        _run(
            run_active_lab_scan(
                live_lab + "/",
                operator_confirmed=True,
                adapter_name="generic",
                families=[],
                custom_payloads=[
                    {
                        "payload_id": "generic-blocked",
                        "family": "sql_injection",
                        "path": "/vuln/sql",
                        "method": "GET",
                        "field": "id",
                        "value": "1 OR 1=1",
                        "operator_reviewed": True,
                    }
                ],
            )
        )
