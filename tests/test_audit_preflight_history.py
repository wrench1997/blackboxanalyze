import copy
import time
import uuid

import pytest

from app.audit_preflight_history import (
    collect_preflight_http_history,
    verify_preflight_http_history,
)
from app.audit_runtime_contract import _signature


def _fixture_state():
    task_id = str(uuid.uuid4())
    capture_id = str(uuid.uuid4())
    main_observation_id = str(uuid.uuid4())
    source_sha = "a" * 64
    task = {
        "id": task_id,
        "revision": 4,
        "status": "preflight",
        "target_origin": "http://127.0.0.1:19793",
    }
    capture_body = {
        "kind": "web_baseline_observation",
        "task_id": task_id,
        "revision": 4,
        "origin": task["target_origin"],
        "session_id": "fixture-session",
        "source_sha256": source_sha,
        "capture_surface": "electron_visible_browserview",
        "visible_capture_id": capture_id,
        "expires_at": time.time() + 240,
    }
    capture = {"input": {}, "receipt": {
        "body": capture_body,
        "signature": _signature(capture_body),
    }}
    observations = [
        {
            "observation_id": main_observation_id,
            "method": "GET",
            "path": "/",
            "query_keys": [],
            "resource_type": "mainFrame",
            "status": 200,
            "page_capture_id": capture_id,
        },
        {
            "observation_id": str(uuid.uuid4()),
            "method": "GET",
            "path": "/api/users/123",
            "query_keys": ["account", "token"],
            "resource_type": "xhr",
            "status": 200,
        },
    ]
    events = [
        {"task_id": task_id, "sequence": 1, "type": "task_created", "payload": {}},
        {"task_id": task_id, "sequence": 2, "type": "browser_source_analysis",
         "payload": {"capture_id": capture_id}},
        {"task_id": task_id, "sequence": 3, "type": "browser_observation_batch",
         "payload": {"observations": observations}},
        {"task_id": task_id, "sequence": 4, "type": "browser_response_page_binding_batch",
         "payload": {"bindings": [{"observation_id": main_observation_id,
             "response_page_capture_id": capture_id}]}},
    ]

    class Store:
        def get(self, requested_task_id):
            assert requested_task_id == task_id
            return dict(task)

        def event_list(self, requested_task_id, after=0, limit=100):
            assert requested_task_id == task_id
            return [row for row in events if row["sequence"] > after][:limit]

    return Store(), task, capture


def test_preflight_history_is_signed_page_bound_and_raw_free_for_planner():
    store, _task, capture = _fixture_state()
    evidence = collect_preflight_http_history(store, capture)

    model_history, body = verify_preflight_http_history(evidence, capture)
    assert body["observation_count"] == 2
    assert body["capture_id"] == capture["receipt"]["body"]["visible_capture_id"]
    assert model_history["events"][0]["page_binding"] == "current_source_capture"
    assert model_history["events"][0]["response_page_binding"] == "current_source_capture"
    assert model_history["events"][1]["page_binding"] == "same_task_unbound"
    assert model_history["events"][1]["query_key_shapes"] == ["alpha"]
    assert model_history["events"][1]["omitted_query_key_count"] == 1
    serialized = str(model_history)
    assert "/api/users/123" not in serialized
    assert "account" not in serialized and "token" not in serialized
    assert "response_body" not in serialized and "request_body" not in serialized


def test_preflight_history_rejects_tampering_and_revision_drift():
    store, task, capture = _fixture_state()
    evidence = collect_preflight_http_history(store, capture)
    tampered = copy.deepcopy(evidence)
    tampered["projection"]["recent_observations"][0]["status"] = 500
    with pytest.raises(ValueError, match="projection_mismatch"):
        verify_preflight_http_history(tampered, capture)

    task["revision"] += 1
    with pytest.raises(ValueError, match="revision_changed"):
        collect_preflight_http_history(store, capture)
