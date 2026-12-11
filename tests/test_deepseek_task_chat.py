import io
import json
import urllib.error
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from app.audit_task_store import AuditTaskStore, metadata
from app.audit_tasks_api import get_audit_store
from app.deepseek_task_chat import (
    ENDPOINT, MODEL_ID, SYSTEM_PROMPT, _latest_static_flow_context, build_task_context,
)
from app.main import app


class ProviderResponse:
    status = 200

    def __init__(self, payload):
        self.raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, limit):
        return self.raw[:limit]


@pytest.fixture
def store():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    metadata.create_all(engine)
    yield AuditTaskStore(engine)
    engine.dispose()


@pytest.fixture
def client(store):
    app.dependency_overrides[get_audit_store] = lambda: store
    try:
        with TestClient(app) as value:
            yield value
    finally:
        app.dependency_overrides.pop(get_audit_store, None)


def request_body(task_id, turn_id=None, messages=None):
    return {
        "turn_id": turn_id or str(uuid.uuid4()),
        "messages": messages or [{"role": "user", "content": "请先说明当前分析缺什么证据。"}],
    }


def provider_payload(*, model=MODEL_ID, message=None):
    return {
        "id": "chatcmpl-local-test-1",
        "model": model,
        "choices": [{"finish_reason": "stop", "message": message or {
            "role": "assistant", "content": "目前只是页面结构观察，尚缺实际请求与响应证据。"}}],
    }


def stub_provider(monkeypatch, response=None, error=None, calls=None):
    calls = calls if calls is not None else []

    class FakeOpener:
        def open(self, request, timeout):
            calls.append((request, timeout))
            assert request.full_url == ENDPOINT
            if error:
                raise error
            return ProviderResponse(response or provider_payload())

    monkeypatch.setattr("app.deepseek_task_chat.urllib.request.build_opener", lambda *_: FakeOpener())
    return calls


def test_task_chat_calls_pinned_deepseek_and_persists_only_bound_digest_receipt(client, store, monkeypatch):
    task = store.create("http://127.0.0.1:18761/candidate?secret=query-value")
    capture = {
        "capture_id": str(uuid.uuid4()), "origin": task["target_origin"], "page_path": "/candidate",
        "dom": {"element_count": 3, "form_count": 1, "control_count": 2, "link_count": 0,
                "script_element_count": 1, "inline_event_handler_count": 0},
        "navigation": {
            "link_count": 0, "path_segment_count": 1, "path_segment_shape": ["alpha"],
            "query_key_count": 0, "query_key_shape": [], "form_action_shape": "path_like",
            "navigation_event": "page_load", "links": [],
            "form_inventory": [{
                "form_id": "form_1", "method_class": "post", "action_relation": "same_origin",
                "enctype_class": "urlencoded", "control_count": 2, "required_count": 1,
                "submit_count": 1,
                "control_type_counts": {kind: int(kind in {"text", "submit"}) for kind in (
                    "text", "password", "email", "search", "url_input", "tel", "number", "hidden",
                    "checkbox", "radio", "file", "submit", "image", "reset", "button",
                    "select_one", "select_multiple", "textarea", "other")},
                "submitter_override_counts": {"formaction": 0, "formmethod": 0, "formenctype": 0},
            }],
            "form_inventory_omitted_count": 0,
        },
        "scripts": [{"path": "/app.js", "source": (
            'node.innerHTML=location.hash;\nObject.setPrototypeOf(node,JSON.parse(location.search));'
            '/*DO_NOT_SEND_SOURCE*/')}],
        "omitted_script_count": 0,
    }
    store.record_browser_observations(task["id"], str(uuid.uuid4()), [{
        "kind": "request", "method": "GET", "path": "/api/private/orders/12345678901234567890",
        "query_keys": ["q", "access_token"], "resource_type": "xhr", "status": 200,
        "response_shape": {
            "schema": "bba-http-response-shape-v1", "state": "observed",
            "content_type_class": "json", "declared_length_bucket": "1024-4095",
            "redirect_count": 1, "redirect_statuses": [302],
        },
    }])
    store.record_browser_source(task["id"], capture)
    with store.engine.begin() as conn:
        current = store._task(conn, task["id"])
        store._event(conn, current, "browser_action_batch", {
            "source": "desktop_chromium_isolated_world_dom_events",
            "classification": "client_action_observation_not_vulnerability_evidence",
            "records": [{
                "action_id": str(uuid.uuid4()), "event_type": "input", "is_trusted": True,
                "target_tag": "input", "semantic_role": "textbox", "control_type": "text",
                "control_state": "nonempty", "form_method": "post", "form_control_count": 2,
                "form_required_count": 1, "same_origin_form": "yes", "input_kind": "insert",
                "observed_at_ms": 1234, "page_capture_id": capture["capture_id"],
                # Unexpected raw-like fields must not survive the model projection.
                "label": "PRIVATE_FIELD_LABEL", "value": "PRIVATE_FIELD_VALUE",
            }],
        })
        current = store._task(conn, task["id"])
        store._event(conn, current, "browser_candidate_completed", {
            "capture_id": capture["capture_id"],
            "model_id": "bba-B-return-member-v34.2-v1.3",
            "forward_count": 1,
            "scripts": [{"status": "forwarded", "selected_value_pairs": 0}],
            "model_a_forward_count": 0,
            "model_a_preflight": {"readiness": "blocked_input_vocabulary_and_untrained_rows"},
        })
    calls = stub_provider(monkeypatch)
    prompt = "CURRENT_USER_SECRET_PROMPT"
    body = request_body(task["id"], messages=[{"role": "user", "content": prompt}])

    response = client.post(f"/api/audit/tasks/{task['id']}/deepseek-chat", json=body)

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["task_bound"] is True and result["execution"] is False
    assert result["content"] == "目前只是页面结构观察，尚缺实际请求与响应证据。"
    receipt = result["receipt"]
    assert receipt["model"] == MODEL_ID and receipt["provider"] == "loopback_8861"
    assert receipt["tools_offered"] is False and receipt["tool_calls_received"] is False
    assert receipt["execution_authority"] is False and receipt["finding_authority"] is False
    sent = json.loads(calls[0][0].data)
    assert sent["model"] == MODEL_ID and "tools" not in sent
    assert sent["messages"][1]["content"] == prompt
    context = build_task_context(store, store.get(task["id"]))
    observation = context["latest_client_page_observation"]
    abstract_tokens = context["latest_source_projection"]["abstract_tokens"]
    action_history = context["browser_action_history"]
    assert observation["state"] == "client_observation_only"
    assert observation["script_count"] == 1 and observation["dom_counts"]["element_count"] == 3
    assert observation["form_topology"]["state"] == "observed"
    assert observation["form_topology"]["forms"][0]["method_class"] == "post"
    assert observation["form_topology"]["forms"][0]["control_type_counts"]["submit"] == 1
    assert observation["static_surface_counts"] == {"dom_markup_write": 1}
    assert observation["vulnerability_verdict"] == "not_evaluated"
    static_flow = observation["static_dataflow_candidates"]
    assert static_flow["state"] == "candidate_paths_observed"
    assert static_flow["candidate_paths_included"] == 2
    assert static_flow["candidate_paths_omitted"] == 0
    assert static_flow["execution_authority"] is False
    assert static_flow["finding_authority"] is False
    assert static_flow["classification"] == "static_source_to_sink_candidates_not_vulnerability_evidence"
    flow = static_flow["candidates"][0]
    assert flow["script_path_shape"] == "/app.js"
    assert flow["source_category"] == "url_location"
    assert flow["sink_category"] == "dom_markup_write"
    assert flow["sanitization"] == flow["control_flow"] == "not_evaluated"
    prototype_flow = static_flow["candidates"][1]
    assert prototype_flow["source_category"] == "url_location"
    assert prototype_flow["sink_category"] == "prototype_set_operation"
    assert prototype_flow["analysis_scope"].endswith("explicit_prototype_sinks")
    assert "browser_http_history_field_observation_scope=same_task_unbound" in abstract_tokens
    assert "browser_http_history_field_method=get" in abstract_tokens
    assert "browser_http_history_field_content_type_class=json" in abstract_tokens
    assert "browser_http_history_field_window_truncated=false" in abstract_tokens
    assert context["browser_http_observations"]["history_projection"]["window_truncated"] is False
    assert action_history["state"] == "observed"
    assert action_history["action_count"] == action_history["included_count"] == 1
    assert action_history["events"][0]["event_type"] == "input"
    assert action_history["events"][0]["page_binding"] == "current_source_capture"
    assert "browser_action_history_field_event_type=input" in abstract_tokens
    assert "browser_action_history_field_input_kind=insert" in abstract_tokens
    assert "browser_action_history_field_page_binding=current_source_capture" in abstract_tokens
    assert "access_token" not in json.dumps(abstract_tokens)
    assert context["candidate_model_status"] == {
        "completed_candidate_receipts": 1,
        "current_capture_candidate_receipts": 1,
        "unbound_or_prior_candidate_receipts": 0,
        "candidate_capture_binding": "matched_latest_page_capture",
        "model_b_state": "uncalibrated_candidate_forward",
        "model_b_forward_count": 1,
        "scripts_forwarded": 1,
        "scripts_rejected": 0,
        "selected_value_pairs": 0,
        "model_a_preflight": "blocked_input_vocabulary_and_untrained_rows",
        "model_a_forward_count": 0,
        "accuracy_evaluated": False,
        "vulnerability_verdict": "not_evaluated",
    }
    assert "DO_NOT_SEND_SOURCE" not in json.dumps(context)
    assert "PRIVATE_FIELD_LABEL" not in json.dumps(context)
    assert "PRIVATE_FIELD_VALUE" not in json.dumps(context)
    sent_context = sent["messages"][0]["content"]
    assert "browser_action_history" in sent_context
    assert "browser_action_history_field_event_type=input" in sent_context
    assert '"static_dataflow_candidates"' in sent_context
    assert "static_source_to_sink_candidates_not_vulnerability_evidence" in sent_context
    assert '"sink_category":"prototype_set_operation"' in sent_context
    assert "Object.setPrototypeOf" not in sent_context
    assert "DO_NOT_SEND_SOURCE" not in sent_context
    assert "不要把重复页面源码分析列为下一步" in sent_context
    assert "不要建议检查不存在的 HTTP 历史" in sent_context
    assert "不要让用户提取或粘贴源码" in sent_context
    assert "PRIVATE_FIELD_LABEL" not in sent_context
    assert "PRIVATE_FIELD_VALUE" not in sent_context
    serialized_events = json.dumps(store.event_list(task["id"], limit=100), ensure_ascii=False)
    for secret in (prompt, result["content"], "DO_NOT_SEND_SOURCE", "query-value"):
        assert secret not in serialized_events
    serialized_request = calls[0][0].data.decode("utf-8")
    for private_source in ("DO_NOT_SEND_SOURCE", "/candidate", "query-value"):
        assert private_source not in serialized_request
    report = store.report(task["id"])
    assert report["deepseek_chat_receipts"] == [receipt]
    assert report["model_receipts"] == [] and report["verdict"]["status"] == "not_evaluated"


@pytest.mark.parametrize(("scripts", "expected_state"), [
    ([], "no_scripts"),
    ([{"path": "/app.js", "source": "node.textContent=location.hash;"}], "no_local_path_observed"),
])
def test_task_context_keeps_no_scripts_distinct_from_no_static_path(store, scripts, expected_state):
    task = store.create("http://127.0.0.1:18761/candidate")
    capture = {
        "capture_id": str(uuid.uuid4()), "origin": task["target_origin"], "page_path": "/candidate",
        "dom": {"element_count": 1, "form_count": 0, "control_count": 0, "link_count": 0,
                "script_element_count": len(scripts), "inline_event_handler_count": 0},
        "scripts": scripts,
        "omitted_script_count": 0,
    }
    store.record_browser_source(task["id"], capture)

    flow = build_task_context(store, store.get(task["id"]))[
        "latest_client_page_observation"]["static_dataflow_candidates"]

    assert flow["state"] == expected_state
    assert flow["candidate_paths_included"] == 0
    assert flow["candidates"] == []
    assert flow["finding_authority"] is False


def test_candidate_model_receipts_do_not_cross_page_capture_boundaries(store):
    task = store.create("http://127.0.0.1:18761/candidate")
    earlier_capture_id = str(uuid.uuid4())
    current_capture_id = str(uuid.uuid4())

    def record_capture(capture_id, page_path):
        store.record_browser_source(task["id"], {
            "capture_id": capture_id,
            "origin": task["target_origin"],
            "page_path": page_path,
            "dom": {"element_count": 1, "form_count": 0, "control_count": 0,
                    "link_count": 0, "script_element_count": 0,
                    "inline_event_handler_count": 0},
            "scripts": [],
            "omitted_script_count": 0,
        })

    record_capture(earlier_capture_id, "/earlier")
    with store.engine.begin() as conn:
        current = store._task(conn, task["id"])
        store._event(conn, current, "browser_candidate_completed", {
            "capture_id": earlier_capture_id,
            "forward_count": 4,
            "scripts": [{"status": "forwarded", "selected_value_pairs": 2}],
            "model_a_forward_count": 0,
            "model_a_preflight": {"readiness": "blocked"},
        })
    record_capture(current_capture_id, "/current")

    context = build_task_context(store, store.get(task["id"]))
    candidate = context["candidate_model_status"]

    assert context["latest_client_page_observation"]["capture_id"] == current_capture_id
    assert candidate["model_b_state"] == "not_run"
    assert candidate["model_b_forward_count"] == 0
    assert candidate["scripts_forwarded"] == 0
    assert candidate["candidate_capture_binding"] == "no_receipt_for_latest_page_capture"
    assert candidate["current_capture_candidate_receipts"] == 0
    assert candidate["unbound_or_prior_candidate_receipts"] == 1


def test_delayed_candidate_failure_for_old_capture_does_not_override_current_receipt(store):
    task = store.create("http://127.0.0.1:18761/candidate")
    earlier_capture_id = str(uuid.uuid4())
    current_capture_id = str(uuid.uuid4())

    def record_capture(capture_id, page_path):
        store.record_browser_source(task["id"], {
            "capture_id": capture_id,
            "origin": task["target_origin"],
            "page_path": page_path,
            "dom": {"element_count": 1, "form_count": 0, "control_count": 0,
                    "link_count": 0, "script_element_count": 0,
                    "inline_event_handler_count": 0},
            "scripts": [],
            "omitted_script_count": 0,
        })

    record_capture(earlier_capture_id, "/earlier")
    with store.engine.begin() as conn:
        current = store._task(conn, task["id"])
        store._event(conn, current, "browser_candidate_completed", {
            "capture_id": earlier_capture_id,
            "forward_count": 2,
            "scripts": [{"status": "forwarded", "selected_value_pairs": 1}],
            "model_a_forward_count": 0,
            "model_a_preflight": {"readiness": "blocked"},
        })
    record_capture(current_capture_id, "/current")
    with store.engine.begin() as conn:
        current = store._task(conn, task["id"])
        store._event(conn, current, "browser_candidate_completed", {
            "capture_id": current_capture_id,
            "forward_count": 7,
            "scripts": [{"status": "forwarded", "selected_value_pairs": 3}],
            "model_a_forward_count": 0,
            "model_a_preflight": {"readiness": "blocked"},
        })
        current = store._task(conn, task["id"])
        store._event(conn, current, "browser_candidate_failed", {
            "capture_id": earlier_capture_id,
            "reason": "candidate_worker_timeout",
        })

    candidate = build_task_context(store, store.get(task["id"]))["candidate_model_status"]

    assert candidate["model_b_state"] == "uncalibrated_candidate_forward"
    assert candidate["model_b_forward_count"] == 7
    assert candidate["selected_value_pairs"] == 3
    assert candidate["candidate_capture_binding"] == "matched_latest_page_capture"
    assert candidate["current_capture_candidate_receipts"] == 1
    assert candidate["unbound_or_prior_candidate_receipts"] == 1
    assert "latest_failure_class" not in candidate


def test_completed_candidate_receipt_with_zero_forwards_is_not_reported_as_a_forward(store):
    task = store.create("http://127.0.0.1:18761/candidate")
    capture_id = str(uuid.uuid4())
    store.record_browser_source(task["id"], {
        "capture_id": capture_id,
        "origin": task["target_origin"],
        "page_path": "/candidate",
        "dom": {"element_count": 1, "form_count": 0, "control_count": 0,
                "link_count": 0, "script_element_count": 1,
                "inline_event_handler_count": 0},
        "scripts": [{"path": "/app.js", "source": "const value = 1;"}],
        "omitted_script_count": 0,
    })
    with store.engine.begin() as conn:
        current = store._task(conn, task["id"])
        store._event(conn, current, "browser_candidate_completed", {
            "capture_id": capture_id,
            "forward_count": 0,
            "scripts": [{"status": "input_rejected", "selected_value_pairs": 0}],
            "model_a_forward_count": 0,
            "model_a_preflight": {"readiness": "blocked_input_vocabulary_and_untrained_rows"},
        })

    candidate = build_task_context(store, store.get(task["id"]))["candidate_model_status"]

    assert candidate["candidate_capture_binding"] == "matched_latest_page_capture"
    assert candidate["model_b_state"] == "input_rejected"
    assert candidate["model_b_forward_count"] == 0
    assert candidate["scripts_forwarded"] == 0
    assert candidate["scripts_rejected"] == 1


def test_static_flow_context_caps_candidates_and_excludes_source_digest(monkeypatch):
    source_hash = "a" * 64
    rows = [{
        "script_path_shape": "/assets/app.js", "source_sha256": source_hash,
        "source_category": "url_location", "sink_category": "dom_markup_write",
        "source_line": index + 1, "source_column": 2, "sink_line": index + 1,
        "sink_column": 12, "relation": "reaching_definition", "reaching_definition_hops": 1,
        "sanitization": "not_evaluated", "control_flow": "not_evaluated",
    } for index in range(18)]
    capture_id = str(uuid.uuid4())
    monkeypatch.setattr("app.browser_source_analysis.project_source_analysis", lambda _rows: {
        "captures": [{
            "capture_id": capture_id, "script_count": 1,
            "source_sink_flow_status_counts": {"candidate_paths_observed": 1},
            "source_sink_flow_paths": rows, "source_sink_flow_paths_omitted_count": 0,
            "scripts": [{"path_shape": "/assets/app.js", "source_sha256": source_hash,
                         "source_sink_flow_scope": "same_script_same_function_reaching_definitions"}],
        }],
    })

    context = _latest_static_flow_context([], capture_id)

    assert context["state"] == "partial"
    assert context["candidate_paths_included"] == 16
    assert context["candidate_paths_omitted"] == 2
    assert all("source_sha256" not in row for row in context["candidates"])
    assert source_hash not in json.dumps(context)


def test_static_flow_context_allows_only_the_explicit_v3_prototype_sink(monkeypatch):
    source_hash = "b" * 64
    capture_id = str(uuid.uuid4())
    path = {
        "script_path_shape": "/assets/app.js", "source_sha256": source_hash,
        "source_category": "url_location", "sink_category": "prototype_set_operation",
        "source_line": 2, "source_column": 3, "sink_line": 4, "sink_column": 1,
        "relation": "expression_dependency", "reaching_definition_hops": 0,
        "sanitization": "not_evaluated", "control_flow": "not_evaluated",
    }
    rejected = {**path, "sink_category": "unreviewed_sink"}
    monkeypatch.setattr("app.browser_source_analysis.project_source_analysis", lambda _rows: {
        "captures": [{
            "capture_id": capture_id, "script_count": 1,
            "source_sink_flow_status_counts": {"candidate_paths_observed": 1},
            "source_sink_flow_paths": [path, rejected],
            "source_sink_flow_paths_omitted_count": 0,
            "scripts": [{"path_shape": "/assets/app.js", "source_sha256": source_hash,
                         "source_sink_flow_scope": (
                             "same_script_cpg_reaching_definitions_with_resolved_call_parameters_and_explicit_prototype_sinks")}],
        }],
    })

    context = _latest_static_flow_context([], capture_id)

    assert context["candidate_paths_included"] == 1
    assert context["candidates"][0]["sink_category"] == "prototype_set_operation"
    assert context["execution_authority"] is False and context["finding_authority"] is False
    assert source_hash not in json.dumps(context)
    assert "unreviewed_sink" not in json.dumps(context)


def test_terminal_partial_task_allows_only_text_summary_chat(client, store, monkeypatch):
    task = store.create("http://127.0.0.1:18761/")
    store.control(task["id"], "start")
    with store.engine.begin() as conn:
        current = store._task(conn, task["id"])
        store._event(conn, current, "task_transition", {"to": "partial"}, status="partial")
    calls = stub_provider(monkeypatch, response=provider_payload(message={
        "role": "assistant", "content": "受控预检已完成；独立 oracle 尚未运行，当前不能确认漏洞。"}))

    response = client.post(f"/api/audit/tasks/{task['id']}/deepseek-chat", json=request_body(task["id"]))

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["task"]["status"] == "partial"
    assert result["execution"] is False and result["receipt"]["tools_offered"] is False
    assert result["receipt"]["tool_calls_received"] is False
    assert len(calls) == 1 and "tools" not in json.loads(calls[0][0].data)
    assert store.report(task["id"])["verdict"]["status"] == "not_evaluated"


@pytest.mark.parametrize(("event_type", "payload", "expected_status"), [
    ("deepseek_agent_tool_completed", {
        "tool_name": "run_authorized_preflight",
        "classification": "authorized_local_preflight_not_vulnerability_evidence",
        "action_count": 1,
        "task_status": "partial",
        # A real completion may carry a private evaluator result. The text-only
        # chat deliberately must not receive or restate it.
        "independent_oracle_status": "confirmed_positive",
        "execution_authority": False,
        "finding_authority": False,
        "capture_id": "PRIVATE_CAPTURE_ID",
        "probe_payload": "PRIVATE_PROBE_PAYLOAD",
        "response_body": "PRIVATE_RESPONSE_BODY",
    }, "completed"),
    ("deepseek_agent_tool_failed", {
        "tool_name": "run_authorized_preflight",
        "failure_class": "preflight_failed",
        "capture_id": "PRIVATE_CAPTURE_ID",
        "probe_payload": "PRIVATE_PROBE_PAYLOAD",
    }, "failed"),
])
def test_task_chat_projects_prior_preflight_receipts_without_revealing_probe_data(
        client, store, monkeypatch, event_type, payload, expected_status):
    task = store.create("http://127.0.0.1:18761/candidate")
    payload = {"task_id": task["id"], "turn_id": str(uuid.uuid4()), **payload}
    with store.engine.begin() as conn:
        current = store._task(conn, task["id"])
        store._event(conn, current, event_type, payload, status="partial")

    context = build_task_context(store, store.get(task["id"]))

    outcome = context["agent_tool_history"][-1]
    assert outcome["tool"] == "run_authorized_preflight"
    assert outcome["status"] == expected_status
    assert outcome["execution_authority"] is False
    assert outcome["finding_authority"] is False
    if expected_status == "completed":
        assert outcome["classification"] == "authorized_local_preflight_not_vulnerability_evidence"
        assert outcome["action_count"] == 1
        assert "task_status" not in outcome
        assert "independent_oracle_status" not in outcome
        assert "confirmed_positive" not in json.dumps(context)
    else:
        assert outcome["classification"] == "authorized_local_preflight_failed"
        assert outcome["failure_class"] == "preflight_failed"
    assert "PRIVATE_CAPTURE_ID" not in json.dumps(context)
    assert "PRIVATE_PROBE_PAYLOAD" not in json.dumps(context)
    assert "PRIVATE_RESPONSE_BODY" not in json.dumps(context)
    assert "先前记录" in SYSTEM_PROMPT and "本地预检回执" in SYSTEM_PROMPT
    assert "不要把“当前聊天无工具权限”误说成任务此前从未执行预检" in SYSTEM_PROMPT
    assert "这不表示没有运行" in SYSTEM_PROMPT
    assert "不要推测其是否运行、通过或失败" in SYSTEM_PROMPT
    assert "不要建议在同一任务开启下一计划轮或继续派发" in SYSTEM_PROMPT
    assert "用户可见回复不得照抄这些 JSON 字段名或内部枚举" in SYSTEM_PROMPT
    assert "无当前捕获回执、状态为 input_rejected/failed/not_run 或前向次数为 0 时，不得说成已前向" in SYSTEM_PROMPT

    calls = stub_provider(monkeypatch)
    response = client.post(f"/api/audit/tasks/{task['id']}/deepseek-chat",
        json=request_body(task["id"]))
    assert response.status_code == 200, response.text
    sent_context = json.loads(calls[0][0].data)["messages"][0]["content"]
    assert '"tool":"run_authorized_preflight"' in sent_context
    expected_context_status = '"status":"completed"' if expected_status == "completed" else \
        '"status":"failed"'
    assert expected_context_status in sent_context
    assert "confirmed_positive" not in sent_context
    assert "PRIVATE_CAPTURE_ID" not in sent_context
    assert "PRIVATE_PROBE_PAYLOAD" not in sent_context
    assert "PRIVATE_RESPONSE_BODY" not in sent_context


def test_task_chat_has_no_provider_fallback_and_reused_turn_is_not_forwarded_again(client, store, monkeypatch):
    task = store.create("http://127.0.0.1:18761/")
    calls = stub_provider(monkeypatch, error=urllib.error.URLError("sensitive upstream detail"))
    body = request_body(task["id"])
    url = f"/api/audit/tasks/{task['id']}/deepseek-chat"

    failed = client.post(url, json=body)
    assert failed.status_code == 503
    assert failed.json()["detail"] == "deepseek_unavailable"
    assert len(calls) == 1
    events = store.event_list(task["id"], limit=100)
    assert [row["type"] for row in events][-2:] == ["deepseek_chat_requested", "deepseek_chat_failed"]
    assert "sensitive upstream detail" not in json.dumps(events)
    failure = store.report(task["id"])["deepseek_chat_failures"][-1]
    assert failure["failure_metadata"] == {
        "failure_category": "url_error", "bridge_http_status": None,
        "upstream_http_status": None,
    }

    duplicate = client.post(url, json=body)
    assert duplicate.status_code == 409
    assert len(calls) == 1


def test_task_chat_persists_safe_proxy_status_without_error_body(client, store, monkeypatch):
    task = store.create("http://127.0.0.1:18761/")
    error_body = {
        "error": {
            "type": "upstream_error",
            "message": "PRIVATE_PROVIDER_DETAIL",
            "failure_category": "http_error",
            "upstream_http_status": 429,
            "prompt": "PRIVATE_PROMPT",
        }
    }
    error = urllib.error.HTTPError(
        ENDPOINT, 502, "Bad Gateway", {},
        io.BytesIO(json.dumps(error_body).encode("utf-8")),
    )
    stub_provider(monkeypatch, error=error)

    failed = client.post(f"/api/audit/tasks/{task['id']}/deepseek-chat",
                         json=request_body(task["id"]))

    assert failed.status_code == 502
    assert failed.json()["detail"] == "deepseek_http_error"
    failure = store.report(task["id"])["deepseek_chat_failures"][-1]
    assert failure["failure_metadata"] == {
        "failure_category": "http_error", "bridge_http_status": 502,
        "upstream_http_status": 429,
    }
    serialized = json.dumps(store.event_list(task["id"], limit=100))
    assert "PRIVATE_PROVIDER_DETAIL" not in serialized
    assert "PRIVATE_PROMPT" not in serialized


def test_task_chat_rejects_wrong_model_tools_and_nonlocal_tasks(client, store, monkeypatch):
    task = store.create("http://127.0.0.1:18761/")
    stub_provider(monkeypatch, response=provider_payload(model="other-model"))
    wrong_model = client.post(f"/api/audit/tasks/{task['id']}/deepseek-chat", json=request_body(task["id"]))
    assert wrong_model.status_code == 502
    assert store.report(task["id"])["deepseek_chat_failures"][-1]["error_class"] == "deepseek_model_identity_mismatch"

    tool_task = store.create("http://127.0.0.1:18762/")
    stub_provider(monkeypatch, response=provider_payload(message={
        "role": "assistant", "content": "", "tool_calls": [{"id": "must-not-run"}]}))
    tool_response = client.post(f"/api/audit/tasks/{tool_task['id']}/deepseek-chat",
                               json=request_body(tool_task["id"]))
    assert tool_response.status_code == 502
    assert tool_response.json()["detail"] == "deepseek_tool_output_rejected"
    assert store.action_list(tool_task["id"]) == []
    assert store.report(tool_task["id"])["model_receipts"] == []
    assert store.report(tool_task["id"])["deepseek_chat_failures"][-1]["error_class"] == "deepseek_tool_output_rejected"

    other = store.create("https://example.com/")
    prior_events = len(store.event_list(other["id"], limit=100))
    denied = client.post(f"/api/audit/tasks/{other['id']}/deepseek-chat", json=request_body(other["id"]))
    assert denied.status_code == 400
    assert denied.json()["detail"] == "deepseek_chat_requires_authorized_loopback_task"
    assert len(store.event_list(other["id"], limit=100)) == prior_events


@pytest.mark.parametrize("messages", [
    [{"role": "system", "content": "no"}],
    [{"role": "user", "content": "first"}, {"role": "user", "content": "second"}],
    [{"role": "user", "content": "first"}, {"role": "assistant", "content": "answer"}],
])
def test_task_chat_rejects_untrusted_roles_and_incomplete_turns(client, store, messages):
    task = store.create("http://127.0.0.1:18761/")
    response = client.post(f"/api/audit/tasks/{task['id']}/deepseek-chat",
                           json=request_body(task["id"], messages=messages))
    assert response.status_code == 422
    assert store.get(task["id"])["revision"] == 1


def test_normal_deepseek_chat_sees_the_sanitized_manual_replay_difference(client, store, monkeypatch):
    task = store.create('http://127.0.0.1:19793/search')
    baseline_id = str(uuid.uuid4())

    def observation(observation_id, mode, *, baseline=None, comparison=None):
        return {
            'kind': 'request', 'method': 'GET', 'path': '/search',
            'query_keys': ['q', 'view'], 'resource_type': 'http_replay', 'status': 200,
            'observation_id': observation_id,
            'manual_replay_comparison': {
                'schema': 'bba-manual-http-replay-comparison-v1', 'mode': mode,
                'baseline_observation_id': baseline or observation_id,
                'body_capture_state': 'complete', 'comparison': comparison,
                'classification': 'client_observation_not_vulnerability_evidence',
            },
        }

    store.record_browser_observations(task['id'], str(uuid.uuid4()), [
        observation(baseline_id, 'baseline'),
    ])
    variant_id = str(uuid.uuid4())
    store.record_browser_observations(task['id'], str(uuid.uuid4()), [
        observation(variant_id, 'query_variant', baseline=baseline_id, comparison={
            'status': 'unchanged', 'content_type': 'changed',
            'body_length': 'unchanged', 'body': 'changed',
        }),
    ])
    calls = stub_provider(monkeypatch)

    response = client.post(f"/api/audit/tasks/{task['id']}/deepseek-chat", json=request_body(
        task['id'], messages=[{'role': 'user', 'content': '刚才的重放对照说明了什么？'}]))

    assert response.status_code == 200, response.text
    system = json.loads(calls[0][0].data)['messages'][0]['content']
    assert 'matched_prior_baseline' in system
    assert '"content_type":"changed"' in system
    assert '只有 baseline_link_state=matched_prior_baseline' in SYSTEM_PROMPT
    assert '差异仍是客户端观察，不证明漏洞或业务效果' in SYSTEM_PROMPT
    assert '不要要求用户粘贴请求/响应正文' in SYSTEM_PROMPT
    assert baseline_id not in system and variant_id not in system
    assert 'not_evaluated' in system
    assert store.action_list(task['id']) == []


def test_normal_deepseek_chat_sees_only_linked_read_only_post_form_difference(client, store, monkeypatch):
    task = store.create('http://127.0.0.1:19793/search')
    baseline_id = str(uuid.uuid4())
    shape = {
        'schema': 'bba-http-request-shape-v2', 'state': 'observed',
        'media_type_class': 'urlencoded', 'body_shape': 'urlencoded_pairs',
        'item_count_bucket': '2-3', 'body_length_bucket': '0-255',
        'encoding_chain': 'form_urlencoded', 'charset_class': 'utf8',
        'parameter_projection_state': 'observed', 'parameters_truncated': False,
        'parameters': [
            {'placement': 'body', 'role': 'query_text_hint', 'name_shape': 'alpha',
             'value_type': 'alpha', 'presence': 'present', 'order': 1},
            {'placement': 'body', 'role': 'form_field', 'name_shape': 'alpha',
             'value_type': 'alpha', 'presence': 'present', 'order': 2},
        ],
    }

    def observation(observation_id, mode, *, baseline=None, comparison=None, value_type='alpha'):
        request_shape = {**shape, 'parameters': [shape['parameters'][0],
            {**shape['parameters'][1], 'value_type': value_type}]}
        return {
            'kind': 'request', 'method': 'POST', 'path': '/search',
            'query_keys': [], 'resource_type': 'http_replay', 'status': 200,
            'observation_id': observation_id, 'request_shape': request_shape,
            'manual_replay_comparison': {
                'schema': 'bba-manual-http-replay-comparison-v2', 'mode': mode,
                'baseline_observation_id': baseline or observation_id,
                'body_capture_state': 'complete', 'comparison': comparison,
                'classification': 'client_observation_not_vulnerability_evidence',
                'method': 'POST', 'read_only_confirmed': True,
            },
        }

    store.record_browser_observations(task['id'], str(uuid.uuid4()), [
        observation(baseline_id, 'baseline'),
    ])
    variant_id = str(uuid.uuid4())
    store.record_browser_observations(task['id'], str(uuid.uuid4()), [
        observation(variant_id, 'form_variant', baseline=baseline_id, value_type='word_mixed', comparison={
            'status': 'unchanged', 'content_type': 'unchanged',
            'body_length': 'changed', 'body': 'changed',
        }),
    ])
    calls = stub_provider(monkeypatch)
    response = client.post(f"/api/audit/tasks/{task['id']}/deepseek-chat", json=request_body(
        task['id'], messages=[{'role': 'user', 'content': '只读表单对照有什么含义？'}]))
    assert response.status_code == 200, response.text
    system = json.loads(calls[0][0].data)['messages'][0]['content']
    assert '显式确认只读的 POST 表单差异类别' in system
    assert 'matched_prior_baseline' in system
    assert 'read_only_confirmed' in system
    assert '差异仍是客户端观察，不证明漏洞或业务效果' in system
    assert baseline_id not in system and variant_id not in system
    assert 'POST_BODY_SECRET' not in system
    assert store.action_list(task['id']) == []


def test_replanning_context_contains_only_bounded_actual_tool_outcomes_and_latest_model_failure(store):
    task = store.create('http://127.0.0.1:19793')
    capture_id = str(uuid.uuid4())
    store.record_browser_source(task['id'], {
        'capture_id': capture_id,
        'origin': task['target_origin'],
        'page_path': '/',
        'dom': {'element_count': 1, 'form_count': 0, 'control_count': 0,
            'link_count': 0, 'script_element_count': 0, 'inline_event_handler_count': 0},
        'scripts': [],
        'omitted_script_count': 0,
    })
    with store.engine.begin() as conn:
        current = store._task(conn, task['id'])
        store._event(conn, current, 'deepseek_agent_tool_failed', {
            'tool_name': 'analyze_current_page', 'failure_class': 'source_analysis_failed',
            'raw_error': 'PRIVATE_ERROR_DO_NOT_SEND'})
        current = store._task(conn, task['id'])
        store._event(conn, current, 'browser_candidate_failed', {
            'capture_id': capture_id, 'reason': 'source_capacity_exceeded',
            'raw_source': 'PRIVATE_SOURCE_DO_NOT_SEND'})
        current = store._task(conn, task['id'])
        store._event(conn, current, 'deepseek_agent_tool_completed', {
            'tool_name': 'inspect_http_history', 'unexpected_answer': 'PRIVATE_ANSWER_DO_NOT_SEND'})
    context = build_task_context(store, store.get(task['id']))
    assert context['agent_tool_history'] == [
        {'tool': 'analyze_current_page', 'status': 'failed', 'failure_class': 'source_analysis_failed'},
        {'tool': 'inspect_http_history', 'status': 'completed'}]
    assert context['candidate_model_status']['model_b_state'] == 'input_rejected'
    assert context['candidate_model_status']['latest_failure_class'] == 'source_capacity_exceeded'
    assert context['candidate_model_status']['model_b_forward_count'] == 0
    assert 'PRIVATE_' not in json.dumps(context)


def test_task_chat_projects_plan_contract_failure_and_same_turn_tool_state(client, store, monkeypatch):
    task = store.create('http://127.0.0.1:19793')
    prior_turn = str(uuid.uuid4())
    failed_turn = str(uuid.uuid4())
    with store.engine.begin() as conn:
        current = store._task(conn, task['id'])
        store._event(conn, current, 'deepseek_agent_tool_completed', {
            'turn_id': prior_turn, 'tool_name': 'analyze_current_page',
            'capture_id': 'PRIVATE_PRIOR_CAPTURE',
        })
        current = store._task(conn, task['id'])
        store._event(conn, current, 'deepseek_agent_plan_failed', {
            'turn_id': failed_turn, 'error_class': 'deepseek_plan_contract_rejected',
            'raw_response': 'PRIVATE_INVALID_PLAN',
        })

    context = build_task_context(store, store.get(task['id']))
    assert context['agent_tool_history'] == [
        {'tool': 'analyze_current_page', 'status': 'completed'}]
    assert context['latest_agent_plan_failure'] == {
        'state': 'observed',
        'error_class': 'deepseek_plan_contract_rejected',
        'tool_execution_state': 'none_recorded_for_failed_turn',
        'tool_outcomes': [],
    }
    assert 'PRIVATE_' not in json.dumps(context)

    calls = stub_provider(monkeypatch)
    response = client.post(f"/api/audit/tasks/{task['id']}/deepseek-chat",
                           json=request_body(task['id']))
    assert response.status_code == 200, response.text
    sent_context = json.loads(calls[0][0].data)['messages'][0]['content']
    assert 'latest_agent_plan_failure' in sent_context
    assert 'none_recorded_for_failed_turn' in sent_context
    assert '"status":"completed","tool":"analyze_current_page"' in sent_context
    assert '不代表整次 Agent 操作都没有工具执行' in SYSTEM_PROMPT
    assert '没有执行新工具' in SYSTEM_PROMPT
    assert '不推测模型原始输出哪里格式错误' in SYSTEM_PROMPT
    assert 'PRIVATE_INVALID_PLAN' not in sent_context


