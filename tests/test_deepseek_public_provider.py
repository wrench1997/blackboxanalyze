"""Public-gateway DeepSeek provider contract.

Covers the three defects observed against the unfinished direct provider path:

* the urllib opener inherited system/environment proxies, so a request could
  leave through a proxy instead of the fixed configured gateway;
* a missing credential raised after the durable ``requested`` event, leaving an
  ambiguous "sent but no terminal state" turn;
* the task store rejected every receipt whose provider was not the loopback
  bridge, so a successful public response had no terminal state either.

Everything here uses an in-memory SQLite store and a fake opener; no network
call is made and no credential is real.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.pool import StaticPool

from app.audit_task_store import AuditTaskStore, events, metadata
from app.deepseek_provider_binding import (
    PUBLIC_GATEWAY_ENDPOINT, ProviderConfigurationError, build_direct_opener,
    provider_binding,
)
from app.deepseek_task_chat import DeepSeekChatError, MODEL_ID, complete_for_task
from app.deepseek_task_planner import DeepSeekPlanError, plan_for_task

FAKE_KEY = "gv_live_" + "A" * 24


@pytest.fixture
def store():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    metadata.create_all(engine)
    yield AuditTaskStore(engine)
    engine.dispose()


@pytest.fixture
def public_provider(monkeypatch):
    monkeypatch.setenv("BBA_DEEPSEEK_PROVIDER", "public_gateway")
    monkeypatch.setenv("BBA_DEEPSEEK_API_KEY", FAKE_KEY)
    return provider_binding()


def _chat_payload(content="公开网关返回的任务级摘要。"):
    return {
        "id": "chatcmpl-public-test-1",
        "model": MODEL_ID,
        "choices": [{"finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
    }


def _plan_payload():
    plan = {"decision": "answer", "tool": None,
            "message": "当前任务只有页面结构观察，尚缺实际请求与响应证据。"}
    return {
        "id": "chatcmpl-public-plan-1",
        "model": MODEL_ID,
        "choices": [{"finish_reason": "stop",
                     "message": {"role": "assistant",
                                 "content": json.dumps(plan, ensure_ascii=False)}}],
    }


class _Response:
    status = 200

    def __init__(self, payload):
        self.raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, limit):
        return self.raw[:limit]


class _FakeOpener:
    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error
        self.requests = []

    def open(self, request, timeout):
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return _Response(self.payload)


def _event_types(store, task_id):
    with store.engine.begin() as conn:
        return [kind for kind in conn.execute(
            select(events.c.type).where(events.c.task_id == task_id)
            .order_by(events.c.sequence)).scalars()]


def _chat_messages():
    return [{"role": "user", "content": "当前分析还缺什么证据？"}]


def test_public_binding_is_fixed_and_never_exposes_the_key(public_provider):
    assert public_provider.provider == "public_gateway"
    assert public_provider.endpoint == PUBLIC_GATEWAY_ENDPOINT
    assert public_provider.headers()["Authorization"] == "Bearer " + FAKE_KEY
    assert FAKE_KEY not in repr(public_provider)
    assert FAKE_KEY not in str(public_provider)


def test_public_binding_rejects_malformed_or_missing_credentials(monkeypatch):
    monkeypatch.setenv("BBA_DEEPSEEK_PROVIDER", "public_gateway")
    for value in ("", "not-a-key", "gv_live_short", "Bearer gv_live_" + "A" * 24):
        monkeypatch.setenv("BBA_DEEPSEEK_API_KEY", value)
        with pytest.raises(ProviderConfigurationError) as error:
            provider_binding()
        assert str(error.value) == "deepseek_provider_credential_unavailable"
        assert value == "" or value not in str(error.value)
    monkeypatch.setenv("BBA_DEEPSEEK_PROVIDER", "unexpected")
    with pytest.raises(ProviderConfigurationError) as error:
        provider_binding()
    assert str(error.value) == "deepseek_provider_configuration_invalid"


def test_direct_opener_never_consults_system_or_environment_proxies(monkeypatch):
    """A direct provider request must not be routed through a proxy.

    ``build_opener`` skips its default ``ProxyHandler`` when an explicit
    instance is supplied; an empty proxy map installs no ``*_open`` hook, so the
    opener never asks ``getproxies`` for a route. Making ``getproxies`` raise
    proves that at both build and request time.
    """
    import http.server
    import threading

    calls = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - stdlib naming
            body = b"direct-ok"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def _forbidden():
            calls.append(True)
            raise AssertionError("direct opener consulted proxy configuration")

        monkeypatch.setattr(urllib.request, "getproxies", _forbidden)
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")
        opener = build_direct_opener()
        with opener.open(
                "http://127.0.0.1:%d/direct" % server.server_address[1], timeout=10) as response:
            assert response.status == 200
            assert response.read() == b"direct-ok"
        assert calls == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    redirects = [handler for handler in build_direct_opener().handlers
                 if isinstance(handler, urllib.request.HTTPRedirectHandler)]
    assert redirects, "redirect refusal must stay installed"
    assert redirects[0].redirect_request(
        None, None, 302, "Found", {}, "http://127.0.0.1:1/elsewhere") is None


def test_missing_public_credential_fails_before_any_request_event(store, monkeypatch):
    monkeypatch.setenv("BBA_DEEPSEEK_PROVIDER", "public_gateway")
    monkeypatch.delenv("BBA_DEEPSEEK_API_KEY", raising=False)
    task = store.create("http://127.0.0.1:18761/candidate")
    opener = _FakeOpener(payload=_chat_payload())
    with pytest.raises(DeepSeekChatError) as error:
        complete_for_task(store, task["id"], str(uuid.uuid4()), _chat_messages(),
                          opener=opener.open)
    assert error.value.code == "deepseek_provider_credential_unavailable"
    assert opener.requests == [], "a misconfigured provider must not be contacted"
    kinds = _event_types(store, task["id"])
    assert "deepseek_chat_requested" not in kinds
    assert "deepseek_chat_failed" not in kinds


def test_public_chat_receipt_is_accepted_with_provider_identity(
        store, public_provider):
    task = store.create("http://127.0.0.1:18761/candidate")
    opener = _FakeOpener(payload=_chat_payload())
    result = complete_for_task(store, task["id"], str(uuid.uuid4()), _chat_messages(),
                               opener=opener.open)
    request = opener.requests[0]
    assert request.full_url == PUBLIC_GATEWAY_ENDPOINT
    assert request.get_header("Authorization") == "Bearer " + FAKE_KEY
    assert result["receipt"]["provider"] == "public_gateway"
    assert result["receipt"]["model"] == MODEL_ID
    assert result["receipt"]["execution_authority"] is False
    assert result["receipt"]["finding_authority"] is False
    kinds = _event_types(store, task["id"])
    assert kinds.count("deepseek_chat_requested") == 1
    assert kinds.count("deepseek_chat_completed") == 1
    assert "deepseek_chat_failed" not in kinds
    report = store.report(task["id"])
    assert report["verdict"]["status"] == "not_evaluated"


def test_public_plan_receipt_is_accepted_with_provider_identity(
        store, public_provider):
    task = store.create("http://127.0.0.1:18761/candidate")
    opener = _FakeOpener(payload=_plan_payload())
    result = plan_for_task(store, task["id"], str(uuid.uuid4()), _chat_messages(),
                           opener=opener.open)
    request = opener.requests[0]
    assert request.full_url == PUBLIC_GATEWAY_ENDPOINT
    assert request.get_header("Authorization") == "Bearer " + FAKE_KEY
    receipt = result["receipt"]
    assert receipt["provider"] == "public_gateway"
    assert receipt["decision"] in {"answer", "ask", "call_tool"}
    assert receipt["execution_authority"] is False
    assert receipt["finding_authority"] is False
    kinds = _event_types(store, task["id"])
    assert kinds.count("deepseek_agent_plan_completed") == 1
    assert "deepseek_agent_plan_failed" not in kinds


def test_public_provider_http_error_leaves_a_terminal_failure(
        store, public_provider):
    task = store.create("http://127.0.0.1:18761/candidate")
    opener = _FakeOpener(error=urllib.error.HTTPError(
        PUBLIC_GATEWAY_ENDPOINT, 401, "Unauthorized", {}, None))
    with pytest.raises(DeepSeekChatError) as error:
        complete_for_task(store, task["id"], str(uuid.uuid4()), _chat_messages(),
                          opener=opener.open)
    assert error.value.code == "deepseek_http_error"
    kinds = _event_types(store, task["id"])
    assert kinds.count("deepseek_chat_requested") == 1
    assert kinds.count("deepseek_chat_failed") == 1
    assert "deepseek_chat_completed" not in kinds


def test_public_planner_rejects_a_non_matching_model_identity(
        store, public_provider):
    task = store.create("http://127.0.0.1:18761/candidate")
    payload = _plan_payload()
    payload["model"] = "Some-Other-Model"
    opener = _FakeOpener(payload=payload)
    with pytest.raises(DeepSeekPlanError) as error:
        plan_for_task(store, task["id"], str(uuid.uuid4()), _chat_messages(),
                      opener=opener.open)
    assert error.value.code == "deepseek_model_identity_mismatch"
    kinds = _event_types(store, task["id"])
    assert kinds.count("deepseek_agent_plan_failed") == 1
    assert "deepseek_agent_plan_completed" not in kinds
