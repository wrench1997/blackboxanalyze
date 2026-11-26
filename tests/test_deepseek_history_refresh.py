"""The Agent can inspect new same-task HTTP observations without replaying old ones."""
import json
import uuid

from app.deepseek_task_chat import build_task_context
from tests.test_deepseek_task_planner import (
    client, store, request_body, stub_provider, plan_provider_payload,
)


def test_plan_and_inspection_receipts_track_exact_changing_history(client, store, monkeypatch):
    task = store.create("http://127.0.0.1:18761/")
    store.record_browser_observations(task["id"], str(uuid.uuid4()), [{
        "kind": "request", "method": "GET", "path": "/first",
        "query_keys": [], "resource_type": "xhr", "status": 200,
    }])
    plan = {"decision": "call_tool", "tool": "inspect_http_history", "message": "读取当前请求历史。"}
    calls = stub_provider(monkeypatch, plan_provider_payload(plan))

    def plan_and_inspect():
        response = client.post(f"/api/audit/tasks/{task['id']}/deepseek-plan", json=request_body())
        assert response.status_code == 200, response.text
        planned = response.json()
        prompt = json.loads(calls[-1][0].data)["messages"][0]["content"]
        assert planned["http_history_projection_sha256"] not in prompt
        saved = client.post(f"/api/audit/tasks/{task['id']}/deepseek-tool-result", json={
            "turn_id": planned["receipt"]["turn_id"], "status": "completed",
            "tool_name": "inspect_http_history",
        })
        assert saved.status_code == 200, saved.text
        receipt = saved.json()["receipt"]
        assert planned["http_history_projection_sha256"] == receipt["history_projection_sha256"]
        return receipt

    first = plan_and_inspect()
    store.record_browser_observations(task["id"], str(uuid.uuid4()), [{
        "kind": "request", "method": "POST", "path": "/second",
        "query_keys": [], "resource_type": "xhr", "status": 201,
    }])
    stale = build_task_context(store, store.get(task["id"]), require_http_history_inspection=True)
    assert stale["browser_http_observations"]["history_projection"]["details_state"] == "available_after_inspection"
    second = plan_and_inspect()
    assert second["history_projection_sha256"] != first["history_projection_sha256"]
    refreshed = build_task_context(store, store.get(task["id"]), require_http_history_inspection=True)
    history = refreshed["browser_http_observations"]["history_projection"]
    assert history["details_disclosed"] is True
    assert len(history["recent_observations"]) == 2
    assert store.action_list(task["id"]) == []
    assert store.report(task["id"])["verdict"]["status"] == "not_evaluated"
