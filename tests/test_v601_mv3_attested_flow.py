"""Regression contracts for the real-Chrome v6.01 native side-panel runner."""
from __future__ import annotations

import importlib.util
import hashlib
import io
import json
import copy
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "scripts/run_v601_mv3_attested_flow.py"
SPEC = importlib.util.spec_from_file_location("v601_mv3_runner", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def test_summary_sse_requires_real_nonempty_provider_completion_without_saving_text():
    raw = (
        'data: {"id":"chatcmpl-test-1","model":"DeepSeek-V4-Flash-0731","choices":[{"delta":{"content":"abstract "}}]}\n\n'
        'data: {"id":"chatcmpl-test-1","model":"DeepSeek-V4-Flash-0731","choices":[{"delta":{"content":"summary"},"finish_reason":"stop"}]}\n\n'
        'data: [DONE]\n\n'
    )
    result = RUNNER.summarize_sse_completion(raw)
    assert result["provider_model"] == "DeepSeek-V4-Flash-0731"
    assert result["provider_response_id"] == "chatcmpl-test-1"
    assert result["finish_reason"] == "stop"
    assert result["nonempty_content"] is True
    assert result["content_fragments"] == 2
    assert result["done_marker"] is True
    assert result["stream_valid"] is True
    assert result["raw_reply_saved"] is False
    assert "abstract summary" not in json.dumps(result)


def test_deepseek_receipt_binds_exact_request_response_and_upstream_status_without_text():
    request_body = b'{"model":"DeepSeek-V4-Flash-0731","messages":[],"stream":true}'
    provider_body = (
        b'data: {"id":"chatcmpl-test-2","model":"DeepSeek-V4-Flash-0731",'
        b'"choices":[{"delta":{"content":"private summary"}}]}\n\n'
        b'data: {"id":"chatcmpl-test-2","model":"DeepSeek-V4-Flash-0731",'
        b'"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        b'data: [DONE]\n\n'
    )
    receipt = {
        "schema_version": "bba-provider-stream-receipt-v1",
        "upstream_http_status": 200,
        "upstream_endpoint_sha256": "a" * 64,
        "request_body_sha256": hashlib.sha256(request_body).hexdigest(),
        "response_body_sha256": hashlib.sha256(provider_body).hexdigest(),
        "response_byte_count": len(provider_body),
        "provider_response_id": "chatcmpl-test-2",
        "provider_response_id_count": 1,
        "provider_model": "DeepSeek-V4-Flash-0731",
        "provider_model_count": 1,
        "finish_reason": "stop",
        "finish_reason_count": 1,
        "raw_request_saved": False,
        "raw_response_saved": False,
    }
    raw = (provider_body + RUNNER.PROVIDER_RECEIPT_MARKER +
           json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode() + b"\n\n")
    result = RUNNER.summarize_sse_completion(raw, client_request_body=request_body)
    evidence = result["provider_receipt"]
    assert result["stream_valid"] is True
    assert evidence["receipt_complete"] is True
    assert evidence["request_hash_match"] is True
    assert evidence["response_hash_match"] is True
    assert evidence["upstream_http_status"] == 200
    assert evidence["provider_response_id"] == "chatcmpl-test-2"
    assert "private summary" not in json.dumps(result)
    assert evidence["raw_request_saved"] is False
    assert evidence["raw_response_saved"] is False


def test_deepseek_receipt_rejects_request_or_response_hash_mismatch():
    request_body = b'{"model":"DeepSeek-V4-Flash-0731","messages":[],"stream":true}'
    provider_body = (b'data: {"id":"chatcmpl-test-3","model":"DeepSeek-V4-Flash-0731",'
                     b'"choices":[{"delta":{"content":"x"},"finish_reason":"stop"}]}\n\n'
                     b'data: [DONE]\n\n')
    receipt = {
        "schema_version": "bba-provider-stream-receipt-v1", "upstream_http_status": 200,
        "upstream_endpoint_sha256": "b" * 64,
        "request_body_sha256": hashlib.sha256(request_body).hexdigest(),
        "response_body_sha256": hashlib.sha256(provider_body).hexdigest(),
        "response_byte_count": len(provider_body),
        "provider_response_id": "chatcmpl-test-3", "provider_response_id_count": 1,
        "provider_model": "DeepSeek-V4-Flash-0731", "provider_model_count": 1,
        "finish_reason": "stop", "finish_reason_count": 1,
        "raw_request_saved": False, "raw_response_saved": False,
    }
    raw = (provider_body + RUNNER.PROVIDER_RECEIPT_MARKER +
           json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode() + b"\n\n")
    wrong_request = RUNNER.summarize_sse_completion(raw, client_request_body=request_body + b" ")
    assert wrong_request["provider_receipt"]["receipt_complete"] is False
    wrong_response = raw.replace(b'"content":"x"', b'"content":"y"')
    mismatch = RUNNER.summarize_sse_completion(wrong_response, client_request_body=request_body)
    assert mismatch["provider_receipt"]["response_hash_match"] is False
    assert mismatch["provider_receipt"]["receipt_complete"] is False


def test_stream_proxy_emits_metadata_only_receipt_for_the_exact_upstream_bytes(monkeypatch):
    import urllib.request
    from app.local_server import LocalAIToolHandler

    request_body = b'{"model":"DeepSeek-V4-Flash-0731","messages":[],"stream":true}'
    provider_body = (b'data: {"id":"upstream-id","model":"DeepSeek-V4-Flash-0731",'
                     b'"choices":[{"delta":{"content":"private upstream text"}}]}\n\n'
                     b'data: {"id":"upstream-id","model":"DeepSeek-V4-Flash-0731",'
                     b'"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                     b'data: [DONE]\n\n')

    class FakeResponse:
        status = 200

        def __enter__(self):
            self.lines = iter(provider_body.splitlines(keepends=True))
            return self

        def __exit__(self, *_args):
            return False

        def readline(self):
            return next(self.lines, b"")

    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["body"] = request.data
        seen["authorization"] = request.get_header("Authorization")
        seen["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setenv("LLM_BASE_URL", "https://provider.invalid/v1")
    monkeypatch.setenv("LLM_API_KEY", "must-not-appear-in-receipt")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    sink = io.BytesIO()
    handler = SimpleNamespace(
        wfile=sink, send_response=lambda _status: None, send_header=lambda *_args: None,
        end_headers=lambda: None, _set_cors_headers=lambda: None,
    )
    LocalAIToolHandler._handle_stream_chat(handler, request_body, "")
    output = sink.getvalue()
    assert seen["body"] == request_body
    assert seen["authorization"] == "Bearer must-not-appear-in-receipt"
    assert output.startswith(provider_body)
    assert RUNNER.PROVIDER_RECEIPT_MARKER in output
    encoded = output.split(RUNNER.PROVIDER_RECEIPT_MARKER, 1)[1].split(b"\n", 1)[0]
    receipt = json.loads(encoded)
    assert receipt["upstream_http_status"] == 200
    assert receipt["request_body_sha256"] == hashlib.sha256(request_body).hexdigest()
    assert receipt["response_body_sha256"] == hashlib.sha256(provider_body).hexdigest()
    assert receipt["response_byte_count"] == len(provider_body)
    assert receipt["provider_response_id"] == "upstream-id"
    assert receipt["provider_model"] == "DeepSeek-V4-Flash-0731"
    assert receipt["finish_reason"] == "stop"
    assert receipt["raw_request_saved"] is False and receipt["raw_response_saved"] is False
    assert "private upstream text" not in json.dumps(receipt)
    assert "must-not-appear-in-receipt" not in json.dumps(receipt)


def test_stream_proxy_records_safe_failure_metadata_without_relaying_upstream_error_body(monkeypatch):
    import urllib.error
    import urllib.request
    from app.local_server import LocalAIToolHandler

    request_body = b'{"model":"DeepSeek-V4-Flash-0731","messages":[],"stream":true}'
    private_error = b'{"error":"private provider detail and secret-marker"}'
    seen = []

    def fake_urlopen(request, timeout):
        seen.append(request.full_url)
        raise urllib.error.HTTPError(
            request.full_url, 401, "Unauthorized", {}, io.BytesIO(private_error))

    monkeypatch.setenv("LLM_BASE_URL", "https://provider.invalid/v1")
    monkeypatch.setenv("LLM_API_KEY", "private-api-key-marker")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    sink = io.BytesIO()
    handler = SimpleNamespace(
        wfile=sink, send_response=lambda _status: None, send_header=lambda *_args: None,
        end_headers=lambda: None, _set_cors_headers=lambda: None,
    )
    LocalAIToolHandler._handle_stream_chat(handler, request_body, "")
    output = sink.getvalue()
    assert seen == ["https://provider.invalid/v1/chat/completions"]
    assert private_error not in output
    assert b"private-api-key-marker" not in output
    assert b"private timeout detail" not in output
    assert all(endpoint.encode() not in output for endpoint in seen)
    marker = RUNNER.PROVIDER_FAILURE_RECEIPT_MARKER
    assert output.count(marker) == 1
    receipt_raw = output.split(marker, 1)[1].split(b"\n", 1)[0]
    receipt = json.loads(receipt_raw)
    assert receipt["schema_version"] == "bba-provider-stream-failure-receipt-v1"
    assert receipt["request_body_sha256"] == hashlib.sha256(request_body).hexdigest()
    assert receipt["attempt_count"] == 1
    assert [row["failure_category"] for row in receipt["attempts"]] == ["http_error"]
    assert receipt["attempts"][0]["upstream_http_status"] == 401
    summary = RUNNER.summarize_sse_completion(output, client_request_body=request_body)
    evidence = summary["provider_receipt"]
    assert summary["error_event_count"] == 1 and summary["done_marker"] is True
    assert summary["stream_valid"] is False
    assert evidence["receipt_kind"] == "failure"
    assert evidence["failure_receipt_complete"] is True
    assert evidence["receipt_complete"] is False
    assert evidence["failure_category"] == "http_error"
    serialized = json.dumps(summary)
    assert "private provider detail" not in serialized
    assert "secret-marker" not in serialized
    assert "private-api-key-marker" not in serialized


def test_nonstream_proxy_uses_only_configured_endpoint_and_redacts_failure(monkeypatch):
    import urllib.error
    import urllib.request
    from app.local_server import _proxy_llm_chat_completions

    private_error = b'{"error":"private provider response"}'
    request_body = b'{"model":"DeepSeek-V4-Flash-0731","messages":[]}'
    seen = []

    def fake_urlopen(request, timeout):
        seen.append(request.full_url)
        raise urllib.error.HTTPError(
            request.full_url, 401, "Unauthorized", {}, io.BytesIO(private_error))

    monkeypatch.setenv("LLM_BASE_URL", "https://provider.invalid/v1")
    monkeypatch.setenv("LLM_API_KEY", "private-api-key-marker")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    status, body = _proxy_llm_chat_completions(request_body)
    assert status == 502
    assert seen == ["https://provider.invalid/v1/chat/completions"]
    assert body["error"]["failure_category"] == "http_error"
    assert body["error"]["upstream_http_status"] == 401
    serialized = json.dumps(body)
    assert "private provider response" not in serialized
    assert "private-api-key-marker" not in serialized
    assert "provider.invalid" not in serialized


def test_summary_sse_error_event_is_not_misreported_as_success():
    raw = 'data: {"error":{"message":"upstream unavailable"}}\n\ndata: [DONE]\n\n'
    result = RUNNER.summarize_sse_completion(raw)
    assert result["error_event_count"] == 1
    assert result["done_marker"] is True
    assert result["stream_valid"] is False
    assert "upstream unavailable" not in json.dumps(result)


def test_empty_summary_stream_is_not_success_even_when_done_marker_exists():
    result = RUNNER.summarize_sse_completion("data: [DONE]\n\n")
    assert result["done_marker"] is True
    assert result["nonempty_content"] is False
    assert result["stream_valid"] is False


def test_native_sidepanel_context_rejects_a_normal_extension_tab():
    assert RUNNER.is_native_sidepanel_context({
        "side_panel_context_count": 1,
        "tabs_get_current_is_null": True,
    })
    assert not RUNNER.is_native_sidepanel_context({
        "side_panel_context_count": 1,
        "tabs_get_current_is_null": False,
    })
    assert not RUNNER.is_native_sidepanel_context({
        "side_panel_context_count": 0,
        "tabs_get_current_is_null": True,
    })


def test_runner_does_not_substitute_extension_tab_and_cleans_up_chrome():
    source = RUNNER_PATH.read_text(encoding="utf-8")
    import sys
    assert str(RUNNER.ROOT) in sys.path
    assert "native_side_panel_context_not_found" in source
    assert "chrome.runtime.getContexts({contextTypes:['SIDE_PANEL']})" in source
    assert "context.new_page()" not in source
    assert "chrome_process.terminate()" in source
    assert "V601_E2E_USE_DEPLOYED_BRIDGE" in source
    assert "V601_E2E_EXTENSION" in source
    assert "V601_E2E_START_LOCAL_BRIDGE" in source
    assert "live_8861_bridge_runtime" in source
    assert "summary_redaction_before_screenshot_failed" in source
    assert source.index("summary_redaction_before_screenshot_failed") < source.index('"Page.captureScreenshot"')


def test_opt_in_v32_candidate_forward_gate_binds_source_checkpoint_and_safe_state():
    source_sha = "a" * 64
    training_sha = "b" * 64
    binding_sha = "c" * 64
    receipt = {
        "schema": "bba-v32-source-candidate-forward-receipt-v1",
        "status": "passed_candidate_forward",
        "model_id": "v32-return-read-source-candidate",
        "architecture": "entry_binding_value_conditioned_readout_v32",
        "model_invoked": True,
        "forward_count": 1,
        "device": "cpu",
        "checkpoint_sha256": "d" * 64,
        "training_receipt_sha256": training_sha,
        "binding_plan_sha256": binding_sha,
        "input_sha256": "e" * 64,
        "source_files": [{"path": "pasted-source.js", "bytes": 10, "sha256": source_sha}],
        "finding_status": "not_evaluated",
        "candidate_finding_status": "candidate_only",
        "oracle_confirmation_required": True,
        "source_binding_state": "caller_supplied_unattested",
        "observation_envelope_sha256": "f" * 64,
        "actionable": False,
        "execution_granted": False,
        "target_code_executed": False,
        "network_access": False,
        "source_raw_returned": False,
        "parent_observed_worker_exit_status": 0,
        "parent_observed_training_receipt_sha256": training_sha,
        "parent_observed_binding_plan_sha256": binding_sha,
    }
    expected = {"status": "passed", "checkpoint_sha256": "d" * 64,
                "training_receipt_sha256": training_sha, "binding_plan_sha256": binding_sha}

    assert RUNNER.source_candidate_forward_is_complete(receipt, expected, source_sha,
                                                       expected_envelope_sha256="f" * 64)
    assert not RUNNER.source_candidate_forward_is_complete(receipt, expected, "0" * 64,
                                                           expected_envelope_sha256="f" * 64)
    unsafe = {**receipt, "network_access": True}
    assert not RUNNER.source_candidate_forward_is_complete(unsafe, expected, source_sha,
                                                           expected_envelope_sha256="f" * 64)


def test_opt_in_v33_candidate_forward_gate_binds_envelope_and_native_receipts():
    source_sha = "a" * 64
    training_sha = "b" * 64
    run_sha = "c" * 64
    binding_sha = "d" * 64
    binding_file_sha = "e" * 64
    envelope_sha = "f" * 64
    receipt = {
        "schema": "bba-v33-source-candidate-forward-receipt-v1",
        "status": "passed_candidate_forward",
        "model_id": "v33-active-value-selection-candidate",
        "architecture": "entry_binding_call_aligned_value_readout_v33",
        "model_invoked": True,
        "forward_count": 1,
        "device": "cpu",
        "checkpoint_sha256": "1" * 64,
        "training_receipt_sha256": training_sha,
        "training_run_receipt_sha256": run_sha,
        "binding_sha256": binding_sha,
        "input_sha256": "2" * 64,
        "observation_envelope_sha256": envelope_sha,
        "source_binding_state": "caller_supplied_unattested",
        "source_files": [{"path": "pasted-source.js", "bytes": 10, "sha256": source_sha}],
        "finding_status": "not_evaluated",
        "candidate_finding_status": "candidate_only",
        "oracle_confirmation_required": True,
        "actionable": False,
        "execution_granted": False,
        "target_code_executed": False,
        "network_access": False,
        "source_raw_returned": False,
        "parent_observed_worker_exit_status": 0,
        "parent_observed_training_receipt_sha256": training_sha,
        "parent_observed_training_run_receipt_sha256": run_sha,
        "parent_observed_binding_plan_file_sha256": binding_file_sha,
    }
    expected = {"status": "passed", "checkpoint_sha256": "1" * 64,
                "training_receipt_sha256": training_sha, "training_run_receipt_sha256": run_sha,
                "binding_plan_sha256": binding_sha, "binding_plan_file_sha256": binding_file_sha}
    assert RUNNER.source_candidate_forward_is_complete(
        receipt, expected, source_sha, "v33", envelope_sha)
    attested = {**receipt, "source_binding_state": "source_attested"}
    assert RUNNER.source_candidate_forward_is_complete(
        attested, expected, source_sha, "v33", envelope_sha, "source_attested")
    assert not RUNNER.source_candidate_forward_is_complete(
        attested, expected, source_sha, "v33", envelope_sha)
    assert not RUNNER.source_candidate_forward_is_complete(
        receipt, expected, source_sha, "v32", envelope_sha)
    assert not RUNNER.source_candidate_forward_is_complete(
        {**receipt, "observation_envelope_sha256": "0" * 64}, expected, source_sha, "v33", envelope_sha)


def test_tool_summary_keeps_candidate_receipt_metadata_without_raw_source():
    private_source = "const privateSourceMarker = 'never-return-this';"
    value = {"data": {"source_candidate_model": {
        "schema": "bba-v33-source-candidate-forward-receipt-v1",
        "status": "passed_candidate_forward",
        "model_id": "v33-active-value-selection-candidate",
        "candidate_version": "v33",
        "model_invoked": True,
        "forward_count": 1,
        "candidate_score": 0.75,
        "finding_status": "not_evaluated",
        "candidate_finding_status": "candidate_only",
        "source_binding_state": "caller_supplied_unattested",
        "observation_envelope_sha256": "b" * 64,
        "training_run_receipt_sha256": "c" * 64,
        "parent_observed_training_run_receipt_sha256": "c" * 64,
        "parent_observed_binding_plan_file_sha256": "d" * 64,
        "source_files": [{"path": "pasted-source.js", "bytes": len(private_source),
                          "sha256": "a" * 64}],
        "raw_source": private_source,
    }, "model_input_binding": {
        "schema": "bba-model-observation-binding-v1",
        "observation_envelope_sha256": "b" * 64,
        "same_model_input_claimed": False,
        "model_inputs_are_distinct_encodings": True,
        "browser_model_id": "pg384_seed_38101",
        "browser_model_input_sha256": "e" * 64,
        "source_candidate_model_id": "v33-active-value-selection-candidate",
        "source_candidate_input_sha256": "f" * 64,
        "source_binding_state": "caller_supplied_unattested",
    }}}

    summary = RUNNER.summarize_tool_result(value)
    serialized = json.dumps(summary)
    assert summary["source_candidate_model"]["forward_count"] == 1
    assert summary["source_candidate_model"]["finding_status"] == "not_evaluated"
    assert summary["source_candidate_model"]["candidate_finding_status"] == "candidate_only"
    assert summary["source_candidate_model"]["source_files"][0]["sha256"] == "a" * 64
    assert summary["source_candidate_model"]["candidate_version"] == "v33"
    assert summary["source_candidate_model"]["observation_envelope_sha256"] == "b" * 64
    assert summary["model_input_binding"]["same_model_input_claimed"] is False
    assert summary["model_input_binding"]["source_candidate_input_sha256"] == "f" * 64
    assert private_source not in serialized
    assert '"raw_source":' not in serialized


def test_local_e2e_pass_cannot_claim_overall_goal_completion():
    gates = {f"gate_{index}": True for index in range(6)}
    status = RUNNER.local_site_to_report_status(
        gates, {"forward_receipt_complete": True}, {"receipt_complete": True})
    assert status["local_site_to_report_complete"] is True
    assert status["full_goal_complete"] is False
    assert status["overall_goal_complete"] is False


def _source_audit_receipt():
    rows = []
    expected = {
        "candidate": ("jquery_html", "712e1b9fe890c44a3b58a0d02f91d8f7f66f1ee1d140cb046f08674ed0529bc6"),
        "reference": ("jquery_text", "9eb61e346fb601109b7f3f26a2f7a26d756406d11dff0194c987614e1c0ecdff"),
        "negative": (None, "721e858a6905b1eae8a5be94c9ce2e87e8f5bf125554162c1a200af8ca652ad6"),
    }
    for name, (sink, digest) in expected.items():
        rows.append({
            "case": name,
            "response_status": 200,
            "inline_script_count": 0,
            "dependency": {
                "name": "jquery", "version": "3.4.1",
                "sha256": "0925e8ad7bd971391a8b1e98be8e87a6971919eb5b60c196485941c3c1df089a",
                "sri_match": True,
            },
            "application_script": {
                "sha256": digest, "pinned_digest_match": True, "sri_match": True,
            },
            "csp": {
                "script_src_same_origin_only": True, "unsafe_inline_absent": True,
                "unsafe_eval_absent": True, "wildcard_absent": True,
            },
            "source_sink_flows": [] if sink is None else [{
                "source": "url_query", "sink": sink, "runtime_effect": "not_observed",
            }],
            "runtime_effect": "not_observed",
        })
    return {
        "schema_version": "v601-chrome-fixture-source-audit-v3",
        "target_origin": "http://127.0.0.1:18762",
        "loopback_only": True,
        "cases": rows,
        "all_checks_passed": True,
        "raw_source_recorded": False,
        "raw_dependency_recorded": False,
        "runtime_effect_claimed": False,
    }


def test_source_audit_gate_requires_current_pinned_dependency_and_semantics_contract():
    receipt = _source_audit_receipt()
    assert RUNNER.source_audit_is_complete(receipt)

    stale_schema = copy.deepcopy(receipt)
    stale_schema["schema_version"] = "v601-chrome-fixture-source-audit-v2"
    assert not RUNNER.source_audit_is_complete(stale_schema)

    forged_sink = copy.deepcopy(receipt)
    forged_sink["cases"][0]["source_sink_flows"][0]["sink"] = "jquery_text"
    assert not RUNNER.source_audit_is_complete(forged_sink)

    negative_false_positive = copy.deepcopy(receipt)
    negative_false_positive["cases"][2]["source_sink_flows"] = [{
        "source": "url_query", "sink": "jquery_html", "runtime_effect": "not_observed",
    }]
    assert not RUNNER.source_audit_is_complete(negative_false_positive)

    unsafe_policy = copy.deepcopy(receipt)
    unsafe_policy["cases"][0]["csp"]["unsafe_inline_absent"] = False
    assert not RUNNER.source_audit_is_complete(unsafe_policy)


def test_tool_result_summary_preserves_checkpoint_identity_for_versioned_adapter_gate():
    expected = "8fa769c3dbc91c1a803733ac56e038847e29f5477655c7e6d5077cb7ab879b4d"
    summary = RUNNER.summarize_tool_result({
        "data": {
            "browser_model": {
                "checkpoint_status": "loaded_cpu",
                "checkpoint_sha256": expected,
                "context_sha256": "b" * 64,
                "forward_passes": 1,
                "adapter": {"schema_version": "bba-pg384-browser-adapter-v3"},
            },
            "model_descriptor": {
                "checkpoint_name": "pg384_seed_38101",
                "architecture": "causal_moe_rule_ir",
                "parameter_status": "FROZEN_CPU",
            },
            "page_surface_projection": {
                "script_projection": {
                    "schema_version": "bba-bridge-script-projection-v2",
                    "source_authentication": "source_attested",
                    "scripts": [],
                },
            },
        },
    })
    assert summary["checkpoint_status"] == "loaded_cpu"
    assert summary["checkpoint_sha256"] == expected
    assert summary["adapter_schema"] == "bba-pg384-browser-adapter-v3"
    assert summary["checkpoint_name"] == "pg384_seed_38101"
    assert summary["model_architecture"] == "causal_moe_rule_ir"
    assert summary["input_context_sha256"] == "b" * 64
    assert summary["forward_receipt_complete"] is True

