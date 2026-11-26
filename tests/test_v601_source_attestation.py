from __future__ import annotations

import base64
import hashlib
import json
import threading
import urllib.request
from pathlib import Path

from app.agent_bridge import DomainAIToolDispatcher, _source_candidate_runtime_binding
from app.v601_browser_model import tokenize
from app.local_server import LocalAIToolHandler, ThreadedHTTPServer, _browser_inspection_request_context
from app.v601_script_projection import ATTESTED_APPLICATION_SCRIPT_SEMANTICS, project_scripts


CATALOG_SHA256 = "0925e8ad7bd971391a8b1e98be8e87a6971919eb5b60c196485941c3c1df089a"
EXTENSION_ID = "a" * 32
SCRIPT_URL = "http://127.0.0.1:8080/vendor/jquery-3.4.1.min.js"
SRI = "sha256-" + base64.b64encode(bytes.fromhex(CATALOG_SHA256)).decode("ascii")


def source_row(**overrides):
    binding = hashlib.sha256(json.dumps([SCRIPT_URL, SRI], separators=(",", ":")).encode()).hexdigest()
    row = {
        "kind": "external",
        "source_sha256": CATALOG_SHA256,
        "source_authentication": "runtime_sri_verified_candidate",
        "runtime_load_trusted": True,
        "runtime_load_matches_current_source": True,
        "runtime_load_binding_sha256": binding,
        "current_source_binding_sha256": binding,
        "integrity_metadata_sha256": hashlib.sha256(SRI.encode()).hexdigest(),
        "integrity_algorithm": "sha256",
        "sri_match": True,
        "library": {"name": "forged", "version": "99"},
        "semantics": {"state": "not_observed", "flows": []},
    }
    row.update(overrides)
    return row


def request_context(allowed=True):
    return {"browser_extension_origin_allowlisted": allowed,
            "extension_id_sha256": hashlib.sha256(EXTENSION_ID.encode()).hexdigest()}


def projection(row=None, context=None):
    return project_scripts({"schema_version": "bba-script-projection-v2",
                            "scripts": [row or source_row()]}, request_context=context)


def application_script_row(digest, script_name, semantics=None):
    url = f"http://127.0.0.1:18761/app/{script_name}.js"
    integrity = "sha256-" + base64.b64encode(bytes.fromhex(digest)).decode("ascii")
    binding = hashlib.sha256(json.dumps([url, integrity], separators=(",", ":")).encode()).hexdigest()
    return source_row(kind="external", source_sha256=digest,
        runtime_load_binding_sha256=binding, current_source_binding_sha256=binding,
        integrity_metadata_sha256=hashlib.sha256(integrity.encode()).hexdigest(),
        semantics=semantics or {"state": "observed", "flows": []})


def test_server_verifies_source_only_for_allowlisted_mv3_origin_and_bound_sri():
    result = projection(context=request_context())
    script = result["scripts"][0]
    assert result["source_authentication"] == script["source_authentication"] == "source_attested"
    assert result["library_identity"] == "source_attested_catalog_digest"
    assert script["source_attestation_candidate"] == "server_verified_runtime_sri"
    assert script["library"] == {"name": "jquery", "version": "3.4.1",
                                  "identity_basis": "verified_runtime_sri_digest"}
    assert script["flows"] == []
    encoded = json.dumps(result)
    assert SCRIPT_URL not in encoded and SRI not in encoded


def test_source_sink_ast_is_still_a_candidate_without_attested_source_bytes():
    flow = {"source": "url_query", "sink": "jquery_html",
            "relation": "lexical_def_use_candidate", "runtime_effect": "claimed_positive"}
    result = projection(row=source_row(source_sha256="b" * 64,
                                       semantics={"state": "observed", "flows": [flow]}),
                        context=request_context())
    script = result["scripts"][0]
    assert result["source_authentication"] == "not_verified"
    assert script["flows"] == [{"source": "url_query", "sink": "jquery_html",
        "relation": "lexical_def_use_candidate", "runtime_effect": "not_observed",
        "vulnerability_family_candidate": "dom_xss_candidate"}]
    assert "claimed_positive" not in json.dumps(result)


def test_source_candidate_attestation_requires_exact_uploaded_hash_to_match_runtime_sri():
    source = "const reviewed = 1;"
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    source_context = {
        "source_candidate_status": "ready_unattested",
        "source_candidate_files": {"candidate.js": source},
        "source_candidate_file_hashes": [{"path": "candidate.js", "sha256": digest}],
    }
    projection = {
        "scripts": [{
            "kind": "external",
            "source_sha256": digest,
            "source_authentication": "source_attested",
            "source_attestation_candidate": "server_verified_runtime_sri",
            "provenance": "allowlisted_extension_origin_plus_runtime_sri_catalog_digest",
        }]
    }
    assert _source_candidate_runtime_binding(source_context, projection) == (
        "source_attested", "uploaded_sha256_matches_server_verified_runtime_sri")

    changed_metadata = {**source_context, "source_candidate_file_hashes": [
        {"path": "candidate.js", "sha256": "0" * 64}]}
    assert _source_candidate_runtime_binding(changed_metadata, projection) == (
        "caller_supplied_unattested", "uploaded_source_not_matched_to_runtime_script")

    untrusted_projection = {"scripts": [{**projection["scripts"][0],
        "source_authentication": "not_verified"}]}
    assert _source_candidate_runtime_binding(source_context, untrusted_projection) == (
        "caller_supplied_unattested", "uploaded_source_not_matched_to_runtime_script")


def test_pinned_application_digest_supplies_server_semantics_not_extension_ast():
    candidate_digest = next(digest for digest, flows in ATTESTED_APPLICATION_SCRIPT_SEMANTICS.items()
                            if flows and flows[0]["sink"] == "jquery_html")
    forged = {"state": "observed", "flows": [{"source": "url_query", "sink": "jquery_text",
        "relation": "lexical_def_use_candidate", "syntax": "expression_node",
        "encoding": "url_search_params_decoded", "runtime_effect": "claimed_positive"}]}
    result = projection(row=application_script_row(candidate_digest, "candidate", forged),
                        context=request_context())
    script = result["scripts"][0]
    assert script["source_authentication"] == "source_attested"
    assert script["semantic_state"] == "server_attested"
    assert script["flows"] == [{"source": "url_query", "sink": "jquery_html",
        "relation": "server_attested_source_semantics_v1", "syntax": "expression_node",
        "encoding": "url_search_params_decoded", "runtime_effect": "not_observed",
        "source_binding": "verified_runtime_sri_source_bytes",
        "semantic_provenance": "server_source_digest_catalog_v1",
        "vulnerability_family_candidate": "dom_xss_candidate"}]
    assert result["script_semantics"] == "server_attested_source_digest_semantics_v1"
    assert "claimed_positive" not in json.dumps(result)
    contract = tokenize({"script_projection": result}, [{"method": "GET"}])
    assert contract["trusted_flow_count"] == 1
    assert contract["input_provenance"] == "server_verified_source_attested_projection"
    assert "surface_surface_context=html_dom" in contract["tokens"]
    assert contract["runtime_oracle"] == "not_observed"


def test_pinned_negative_app_script_cannot_inherit_extension_claimed_query_flow():
    negative_digest = next(digest for digest, flows in ATTESTED_APPLICATION_SCRIPT_SEMANTICS.items()
                           if not flows)
    forged = {"state": "observed", "flows": [{"source": "url_query", "sink": "jquery_html",
        "relation": "lexical_def_use_candidate", "syntax": "expression_node"}]}
    result = projection(row=application_script_row(negative_digest, "negative", forged),
                        context=request_context())
    assert result["scripts"][0]["source_authentication"] == "source_attested"
    assert result["scripts"][0]["semantic_state"] == "server_attested"
    assert result["scripts"][0]["flows"] == []
    contract = tokenize({"script_projection": result}, [{"method": "GET"}])
    assert contract["trusted_flow_count"] == contract["candidate_flow_count"] == 0
    assert "surface_surface_context=html_dom" not in contract["tokens"]


def test_dependency_sri_identity_does_not_attest_extension_supplied_app_semantics():
    fake = {"state": "observed", "flows": [{"source": "url_query", "sink": "jquery_html",
        "relation": "lexical_def_use_candidate"}]}
    result = projection(row=source_row(semantics=fake), context=request_context())
    script = result["scripts"][0]
    assert script["source_authentication"] == "source_attested"
    assert script["flows"] == [{"source": "url_query", "sink": "jquery_html",
        "relation": "lexical_def_use_candidate", "runtime_effect": "not_observed",
        "vulnerability_family_candidate": "dom_xss_candidate"}]
    contract = tokenize({"script_projection": result}, [{"method": "GET"}])
    assert contract["candidate_flow_count"] == 1
    assert contract["trusted_flow_count"] == 0
    assert contract["input_provenance"] == "candidate_projection_no_authenticated_semantics"


def test_fixture_app_script_digests_match_the_backend_semantic_catalog():
    root = Path(__file__).resolve().parents[1]
    fixture = root / "research/v601_closure/chrome_e2e_fixture/app"
    by_sink = {flows[0]["sink"]: digest for digest, flows in ATTESTED_APPLICATION_SCRIPT_SEMANTICS.items()
               if flows}
    expected = {"candidate.js": "jquery_html", "reference.js": "jquery_text"}
    for filename, sink in expected.items():
        digest = hashlib.sha256((fixture / filename).read_bytes()).hexdigest()
        assert by_sink[sink] == digest
    negative_digest = hashlib.sha256((fixture / "negative.js").read_bytes()).hexdigest()
    assert ATTESTED_APPLICATION_SCRIPT_SEMANTICS[negative_digest] == ()


def test_source_attestation_fails_closed_without_server_context_or_with_claim_mismatch():
    assert projection()["source_authentication"] == "not_verified"
    assert projection(context=request_context(False))["source_authentication"] == "not_verified"
    assert projection(context={"browser_extension_origin_allowlisted": True,
                               "extension_id_sha256": "bad"})["source_authentication"] == "not_verified"
    assert projection(row=source_row(current_source_binding_sha256="f" * 64),
                      context=request_context())["source_authentication"] == "not_verified"
    assert projection(row=source_row(integrity_metadata_sha256="e" * 64),
                      context=request_context())["source_authentication"] == "not_verified"
    assert projection(row=source_row(source_sha256="b" * 64),
                      context=request_context())["source_authentication"] == "not_verified"


def test_model_arguments_cannot_self_assert_extension_request_context():
    args = {"target_url": "observed_page", "page_surface": {
        "script_count": 1,
        "script_projection": {"schema_version": "bba-script-projection-v2",
                              "scripts": [source_row()]},
        "request_context": request_context(),
    }}
    result = DomainAIToolDispatcher.execute_tool("autonomous_custom_model_inspect", args)["data"]
    assert result["page_surface_projection"]["script_projection"]["source_authentication"] == "not_verified"
    result = DomainAIToolDispatcher.execute_tool("autonomous_custom_model_inspect", args,
                                                  request_context=request_context())["data"]
    assert result["page_surface_projection"]["script_projection"]["source_authentication"] == "source_attested"


def test_attested_dependency_without_typed_oracle_keeps_model_belief_uncertain():
    contract = tokenize({"script_projection": {"schema_version": "bba-bridge-script-projection-v2",
        "source_authentication": "source_attested", "runtime_oracle": "not_observed", "scripts": []}},
        [{"method": "GET"}])
    assert "surface_belief_state=uncertain" in contract["tokens"]
    assert contract["source_authentication"] == "source_attested"
    assert contract["runtime_oracle"] == "not_observed"


def test_origin_context_requires_exact_configured_chrome_extension_id(monkeypatch):
    monkeypatch.delenv("V601_ALLOWED_EXTENSION_IDS", raising=False)
    assert not _browser_inspection_request_context(f"chrome-extension://{EXTENSION_ID}")[
        "browser_extension_origin_allowlisted"]
    monkeypatch.setenv("V601_ALLOWED_EXTENSION_IDS", EXTENSION_ID)
    context = _browser_inspection_request_context(f"chrome-extension://{EXTENSION_ID}")
    assert context["browser_extension_origin_allowlisted"] is True
    assert context["extension_id_sha256"] == hashlib.sha256(EXTENSION_ID.encode()).hexdigest()
    for origin in (f"chrome-extension://{EXTENSION_ID}.evil", f"chrome-extension://{EXTENSION_ID}/path",
                   "http://127.0.0.1:8861", "chrome-extension://UPPERCASE"):
        assert not _browser_inspection_request_context(origin)["browser_extension_origin_allowlisted"]


def test_custom_model_http_route_passes_origin_context_separately(monkeypatch):
    monkeypatch.setenv("V601_ALLOWED_EXTENSION_IDS", EXTENSION_ID)
    server = ThreadedHTTPServer(("127.0.0.1", 0), LocalAIToolHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        payload = {"target_url": "observed_page", "page_surface": {"script_count": 1,
            "script_projection": {"schema_version": "bba-script-projection-v2", "scripts": [source_row()]}}}
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}/custom_model/inspect",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Origin": f"chrome-extension://{EXTENSION_ID}"},
            method="POST")
        with urllib.request.urlopen(request, timeout=10) as response:
            body = json.loads(response.read())
        assert body["data"]["page_surface_projection"]["script_projection"][
            "source_authentication"] == "source_attested"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def test_local_source_candidate_context_requires_opt_in_allowlisted_extension_and_loopback(monkeypatch):
    monkeypatch.setenv("V601_ALLOWED_EXTENSION_IDS", EXTENSION_ID)
    source = "const privateSourceMarker = 'not-for-report';"
    local_context = {
        "source_candidate_opt_in": True,
        "target_origin": "http://127.0.0.1:18761",
        "source_files": [{"path": "pasted-source.js", "content": source}],
    }

    accepted = _browser_inspection_request_context(
        f"chrome-extension://{EXTENSION_ID}", local_context)
    assert accepted["source_candidate_status"] == "ready_unattested"
    assert accepted["source_candidate_version"] == "v32"  # legacy callers remain compatible
    assert accepted["source_candidate_target_scope"] == "loopback"
    assert accepted["source_candidate_binding_state"] == "caller_supplied_unattested"
    assert accepted["source_candidate_files"] == {"pasted-source.js": source}
    assert accepted["source_candidate_file_hashes"][0]["sha256"] == hashlib.sha256(
        source.encode("utf-8")).hexdigest()

    blocked_origin = _browser_inspection_request_context("http://127.0.0.1:8861", local_context)
    assert blocked_origin["source_candidate_status"] == "blocked_extension_origin"
    assert "source_candidate_files" not in blocked_origin

    external_target = dict(local_context, target_origin="https://example.invalid")
    blocked_target = _browser_inspection_request_context(
        f"chrome-extension://{EXTENSION_ID}", external_target)
    assert blocked_target["source_candidate_status"] == "blocked_target_scope"
    assert "source_candidate_files" not in blocked_target

    no_opt_in = _browser_inspection_request_context(
        f"chrome-extension://{EXTENSION_ID}", dict(local_context, source_candidate_opt_in=False))
    assert no_opt_in["source_candidate_status"] == "not_requested"
    assert "source_candidate_files" not in no_opt_in

    oversized = dict(local_context, source_files=[{
        "path": "pasted-source.js", "content": "x" * (1_048_576 + 1)}])
    rejected_size = _browser_inspection_request_context(
        f"chrome-extension://{EXTENSION_ID}", oversized)
    assert rejected_size["source_candidate_status"] == "invalid_source_bundle"
    assert "source_candidate_files" not in rejected_size

    v33_context = dict(local_context, source_candidate_version="v33")
    accepted_v33 = _browser_inspection_request_context(
        f"chrome-extension://{EXTENSION_ID}", v33_context)
    assert accepted_v33["source_candidate_status"] == "ready_unattested"
    assert accepted_v33["source_candidate_version"] == "v33"
    unsupported = _browser_inspection_request_context(
        f"chrome-extension://{EXTENSION_ID}", dict(local_context, source_candidate_version="v999"))
    assert unsupported["source_candidate_status"] == "unsupported_candidate_version"
    assert "source_candidate_files" not in unsupported
    malformed_version = _browser_inspection_request_context(
        f"chrome-extension://{EXTENSION_ID}", dict(local_context, source_candidate_version=["v33"]))
    assert malformed_version["source_candidate_status"] == "unsupported_candidate_version"


def test_execute_tool_keeps_source_bundle_separate_and_candidate_fail_closed(monkeypatch):
    from app import v32_source_candidate_runtime

    monkeypatch.setenv("V601_ALLOWED_EXTENSION_IDS", EXTENSION_ID)
    # Exercise the authentic fail-closed runtime path without creating a model
    # receipt or performing any forward while the candidate is unavailable.
    monkeypatch.setattr(
        v32_source_candidate_runtime,
        "validated_binding",
        lambda: (None, "candidate_checkpoint_or_training_receipt_missing"),
    )
    source = "const privateSourceMarker = 'never-return-this'; document.body.textContent = privateSourceMarker;"
    payload = {
        "tool_name": "autonomous_custom_model_inspect",
        "arguments": {
            "target_url": "observed_page",
            "captured_traffic": [],
            "dom_forms": [],
            # Tool/model arguments cannot self-assert the private local channel.
            "source_candidate_opt_in": True,
            "source_candidate_files": {"forged.js": "forged-source-must-not-be-used"},
        },
        "local_context": {
            "source_candidate_opt_in": True,
            "target_origin": "http://127.0.0.1:18761",
            "source_files": [{"path": "pasted-source.js", "content": source}],
        },
    }
    server = ThreadedHTTPServer(("127.0.0.1", 0), LocalAIToolHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}/execute_tool",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Origin": f"chrome-extension://{EXTENSION_ID}"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            body = json.loads(response.read())
        result = body["data"]
        candidate = result["source_candidate_model"]
        serialized = json.dumps(body, ensure_ascii=False)
        assert candidate["status"] == "not_evaluated"
        assert candidate["reason"] == "candidate_checkpoint_or_training_receipt_missing"
        assert candidate["model_invoked"] is False and candidate["forward_count"] == 0
        assert candidate["finding_status"] == "not_evaluated"
        assert candidate["source_binding_state"] == "caller_supplied_unattested"
        assert candidate["source_raw_returned"] is False
        assert candidate["actionable"] is False and candidate["execution_granted"] is False
        assert candidate["network_access"] is False and candidate["target_code_executed"] is False
        assert candidate["source_file_hashes"][0]["path"] == "pasted-source.js"
        assert candidate["source_file_hashes"][0]["sha256"] == hashlib.sha256(source.encode()).hexdigest()
        assert source not in serialized and "forged-source-must-not-be-used" not in serialized
        assert result["verified_findings"] == [] and result["network_actions"] == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def test_v33_candidate_dispatch_binds_shared_observation_but_not_identical_inputs(monkeypatch):
    from app import v33_source_candidate_runtime

    monkeypatch.setenv("V601_ALLOWED_EXTENSION_IDS", EXTENSION_ID)
    calls = []

    def candidate_forward(files, *, observation_envelope_sha256=None, source_binding_state=None):
        calls.append((dict(files), observation_envelope_sha256, source_binding_state))
        return {
            "schema": "bba-v33-source-candidate-adapter-v1",
            "status": "passed_candidate_forward",
            "reason": "candidate_only",
            "model_id": "v33-active-value-selection-candidate",
            "architecture": "entry_binding_call_aligned_value_readout_v33",
            "model_invoked": True,
            "forward_count": 1,
            "device": "cpu",
            "checkpoint_sha256": "d" * 64,
            "training_receipt_sha256": "e" * 64,
            "training_run_receipt_sha256": "f" * 64,
            "binding_sha256": "a" * 64,
            "input_sha256": "b" * 64,
            "source_files": [{"path": "pasted-source.js", "bytes": 10,
                              "sha256": hashlib.sha256(source.encode()).hexdigest()}],
            "finding_status": "candidate_only",
            "candidate_score": 0.75,
            "oracle_confirmation_required": True,
            "source_binding_state": source_binding_state,
            "observation_envelope_sha256": observation_envelope_sha256,
            "actionable": False,
            "execution_granted": False,
            "target_code_executed": False,
            "network_access": False,
            "source_raw_returned": False,
            "parent_observed_worker_exit_status": 0,
            "parent_observed_training_receipt_sha256": "e" * 64,
            "parent_observed_training_run_receipt_sha256": "f" * 64,
            "parent_observed_binding_plan_file_sha256": "c" * 64,
        }

    monkeypatch.setattr(v33_source_candidate_runtime, "infer_candidate", candidate_forward)
    source = "const privateSourceMarker = 'never-return-this';"
    payload = {
        "tool_name": "autonomous_custom_model_inspect",
        "arguments": {
            "target_url": "observed_page",
            "captured_traffic": [{"method": "GET", "url": "http://127.0.0.1:18761/candidate?secret=value",
                                  "response_status": 200}],
            "dom_forms": [],
            "page_surface": {"script_count": 1, "inline_script_count": 0,
                             "external_script_count": 1,
                             "script_projection": {"schema_version": "bba-script-projection-v2",
                                                   "scripts": []}},
            "candidate_checkpoint": "pg384-browser-v1",
        },
        "local_context": {
            "source_candidate_opt_in": True,
            "source_candidate_version": "v33",
            "target_origin": "http://127.0.0.1:18761",
            "source_files": [{"path": "pasted-source.js", "content": source}],
        },
    }
    server = ThreadedHTTPServer(("127.0.0.1", 0), LocalAIToolHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}/execute_tool",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": f"chrome-extension://{EXTENSION_ID}"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            body = json.loads(response.read())
        result = body["data"]
        candidate = result["source_candidate_model"]
        binding = result["model_input_binding"]
        assert len(calls) == 1 and calls[0][0] == {"pasted-source.js": source}
        assert calls[0][1] == binding["observation_envelope_sha256"]
        assert calls[0][2] == "caller_supplied_unattested"
        assert candidate["candidate_version"] == "v33"
        assert candidate["finding_status"] == "not_evaluated"
        assert candidate["candidate_finding_status"] == "candidate_only"
        assert candidate["observation_envelope_sha256"] == binding["observation_envelope_sha256"]
        assert binding["same_model_input_claimed"] is False
        assert binding["model_inputs_are_distinct_encodings"] is True
        assert binding["source_binding_state"] == "caller_supplied_unattested"
        assert result["verified_findings"] == [] and result["network_actions"] == 0
        serialized = json.dumps(body, ensure_ascii=False)
        assert source not in serialized and "secret=value" not in serialized
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
