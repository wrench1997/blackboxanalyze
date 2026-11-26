"""Tests for the v6.00 observation-only browser audit projection.

Validates:
1. Captured traffic/DOM metadata is reduced to abstract parameter-role hypotheses.
2. Unobserved security state emits ASK without claiming a vulnerability.
3. Raw values are not returned, no checkpoint/oracle is falsely claimed, and no experience is written.
4. HTTP API integration via /v1/custom_model/inspect.
"""

from __future__ import annotations

import json
import threading
import urllib.request
import urllib.error
import pytest

from app.agent_bridge import DomainAIToolDispatcher
from app.experience_bank import get_experience_bank


# ── Test Suite 1: Tool Execution & Semantic Role Typing ────────────────────────

class TestAutonomousCustomModelInspectTool:
    """Tests the core autonomous_custom_model_inspect tool logic."""

    def test_parameter_role_typing_and_abstraction(self):
        mock_packets = [
            {
                "method": "POST",
                "url": "http://127.0.0.1:8080/api/order/view?order_id=1001",
                "requestBody": "user_id=alice&redirect_to=/home",
                "status": 200,
                "responseBody": '{"order": 1001, "owner": "alice"}',
            },
            {
                "method": "POST",
                "url": "http://127.0.0.1:8080/api/comment/add",
                "requestBody": "content=hello%20world&author=bob",
                "status": 200,
                "responseBody": '{"status": "saved"}',
            },
        ]
        mock_forms = [
            {
                "action": "http://127.0.0.1:8080/api/profile/update",
                "method": "POST",
                "fields": [
                    {"name": "uid", "type": "text", "value": "1001"},
                    {"name": "bio", "type": "textarea", "value": "my bio"},
                    {"name": "avatar_url", "type": "text", "value": "http://test.local/img.png"},
                ],
            }
        ]

        res = DomainAIToolDispatcher.execute_tool("autonomous_custom_model_inspect", {
            "target_url": "http://127.0.0.1:8080/",
            "captured_traffic": mock_packets,
            "dom_forms": mock_forms,
        })

        assert res["status"] == "success"
        data = res["data"]
        assert data["status"] == "diagnostic_only"
        assert "model_descriptor" in data
        assert data["abstracted_routes_count"] >= 2

        roles = data["parameter_role_matrix"]
        # Verify semantic roles were correctly inferred
        assert any("ROLE_OBJECT_IDENTITY" in r for r in roles.values())
        assert any("ROLE_TARGET_URL" in r for r in roles.values())
        assert any("ROLE_FREE_TEXT" in r for r in roles.values())

    def test_ask_protocol_marks_security_token_state_unobserved(self):
        # A packet lacking visible token fields is incomplete evidence, not proof of absence.
        mock_packets = [
            {
                "method": "POST",
                "url": "http://127.0.0.1:8080/api/settings/change_email",
                "requestBody": "new_email=admin%40evil.com",
                "status": 200,
            }
        ]
        res = DomainAIToolDispatcher.execute_tool("autonomous_custom_model_inspect", {
            "target_url": "http://127.0.0.1:8080/",
            "captured_traffic": mock_packets,
            "dom_forms": [],
        })

        data = res["data"]
        asks = data["ask_queries"]
        assert len(asks) >= 1
        assert any(a["ask_type"] == "ASK_SECURITY_TOKEN" for a in asks)
        ask = next(a for a in asks if a["ask_type"] == "ASK_SECURITY_TOKEN")
        assert ask["method"] == "POST"
        assert ask["observation_state"] == "not_observed"
        assert "不表示令牌缺失或存在漏洞" in ask["prompt"]

    def test_candidate_only_projection_does_not_claim_findings_or_write_experience(self):
        bank = get_experience_bank()
        initial_count = len(bank._memory_trajectories)

        mock_packets = [
            {
                "method": "GET",
                "url": "http://127.0.0.1:8080/user?id=secret-id-1001",
                "status": 200,
                "responseBody": "response-secret-must-not-return",
            },
            {
                "method": "POST",
                "url": "http://127.0.0.1:8080/feedback",
                "requestBody": "message=request-secret-must-not-return",
                "status": 200,
                "responseBody": "response-secret-must-not-return",
            },
        ]

        res = DomainAIToolDispatcher.execute_tool("autonomous_custom_model_inspect", {
            "target_url": "http://127.0.0.1:8080/",
            "captured_traffic": mock_packets,
            "dom_forms": [],
        })

        data = res["data"]
        serialized = json.dumps(data, ensure_ascii=False)
        assert data["status"] == "diagnostic_only"
        assert data["result_class"] == "candidate_abstraction"
        assert data["finding_status"] == "not_evaluated"
        assert data["verified_findings"] == []
        assert data["total_verified_findings"] == 0
        assert data["model_descriptor"]["checkpoint_status"] == "not_loaded"
        assert data["model_descriptor"]["parameter_status"] == "NOT_LOADED"
        assert data["experience_bank_updated"] is False
        assert data["network_actions"] == 0
        assert data["persistent_writes"] == 0
        assert data["raw_observation_values_returned"] is False
        assert "secret-id-1001" not in serialized
        assert "request-secret-must-not-return" not in serialized
        assert "response-secret-must-not-return" not in serialized
        assert "http://127.0.0.1:8080" not in serialized
        assert len(bank._memory_trajectories) == initial_count


# ── Test Suite 2: HTTP Endpoint /v1/custom_model/inspect ───────────────────────

class TestCustomModelInspectHTTPEndpoint:
    """Verifies that local_server exposes /v1/custom_model/inspect correctly."""

    @pytest.fixture(scope="class", autouse=True)
    def start_test_server(self):
        from app.local_server import ThreadedHTTPServer, LocalAIToolHandler
        server = ThreadedHTTPServer(("127.0.0.1", 0), LocalAIToolHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        self.__class__._base = f"http://127.0.0.1:{port}"
        yield
        server.shutdown()

    def test_post_custom_model_inspect_returns_200(self):
        url = f"{self._base}/v1/custom_model/inspect"
        body = json.dumps({
            "target_url": "http://127.0.0.1:8080/",
            "captured_traffic": [
                {
                    "method": "POST",
                    "url": "http://127.0.0.1:8080/api/view_order?order_id=55",
                    "requestBody": "user=victim",
                    "status": 200,
                }
            ],
            "dom_forms": [],
        }).encode()

        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 200
            data = json.loads(r.read().decode())

        assert data["status"] == "success"
        assert "data" in data
        assert data["data"]["status"] == "diagnostic_only"
        assert "parameter_role_matrix" in data["data"]
        assert data["data"]["model_descriptor"]["parameter_status"] == "NOT_LOADED"
        assert data["data"]["verified_findings"] == []


def test_browser_page_action_is_read_only_and_form_values_are_projected_as_presence():
    from pathlib import Path

    content_js = (Path(__file__).resolve().parents[1] / "extension" / "content.js").read_text(encoding="utf-8")
    action = content_js.split("async function runAutonomousExploration()", 1)[1].split(
        "// ── 4. Message Dispatcher", 1
    )[0]
    form_projection = content_js.split("function extractComprehensiveForms()", 1)[1].split(
        "chrome.runtime.onMessage.addListener", 1
    )[0]
    sidepanel_js = (Path(__file__).resolve().parents[1] / "extension" / "sidepanel.js").read_text(encoding="utf-8")
    prompt = sidepanel_js.split("const prompt = `【只读页面候选诊断完成】", 1)[1].split(
        "await executeDualBrainTurn(prompt);", 1
    )[0]

    assert 'status: "passive_only"' in action
    assert "simulateRealClick(" not in action
    assert "getSemanticCanaryValue" not in action
    assert "dispatchEvent(" not in action
    assert "value_present: Boolean(el.value)" in form_projection
    assert "value: el.value" not in form_projection
    assert "csrf_tokens_found" not in form_projection
    assert "tab.url" not in prompt
    assert "Triple-Oracle" not in prompt
