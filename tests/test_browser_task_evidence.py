from __future__ import annotations

import json
import uuid

import pytest

from app.browser_task_evidence import (
    project_task_browser_evidence_snapshot,
    validate_browser_task_evidence_snapshot,
)
from app.http_history_projection import RESPONSE_SHAPE_SCHEMA


def _fixture():
    task_id = str(uuid.uuid4())
    capture_id = str(uuid.uuid4())
    observation_id = str(uuid.uuid4())
    action_id = str(uuid.uuid4())
    event_rows = [
        {"task_id": task_id, "sequence": 1, "type": "task_created", "payload": {}},
        {"task_id": task_id, "sequence": 2, "type": "browser_source_analysis",
         "payload": {"capture_id": capture_id}},
        {"task_id": task_id, "sequence": 3, "type": "browser_observation_batch",
         "payload": {"observations": [{
             "observation_id": observation_id, "method": "GET", "path": "/login",
             "query_keys": [], "resource_type": "document", "status": 200,
             "page_capture_id": capture_id,
             "response_shape": {"schema": RESPONSE_SHAPE_SCHEMA, "state": "observed",
                 "content_type_class": "html", "declared_length_bucket": "256-1023",
                 "redirect_count": 0, "redirect_statuses": []},
         }]}},
        {"task_id": task_id, "sequence": 4, "type": "browser_action_batch",
         "payload": {"source": "desktop_chromium_isolated_world_dom_events",
             "classification": "client_action_observation_not_vulnerability_evidence",
             "records": [{
                 "action_id": action_id, "event_type": "input", "is_trusted": True,
                 "target_tag": "input", "semantic_role": "textbox", "control_type": "text",
                 "control_state": "nonempty", "form_method": "post", "form_control_count": 1,
                 "form_required_count": 1, "same_origin_form": "yes", "input_kind": "insert",
                 "observed_at_ms": 1234, "page_capture_id": capture_id,
             }]}},
    ]

    class Store:
        calls = 0

        def event_list(self, requested_task_id, after, limit):
            self.calls += 1
            assert requested_task_id == task_id
            assert after == 0 and limit == 500
            return event_rows

    return Store(), {"id": task_id, "revision": 4}, capture_id, event_rows


def test_one_revision_snapshot_projects_http_and_actions_from_one_event_read():
    store, task, capture_id, _ = _fixture()
    snapshot = project_task_browser_evidence_snapshot(store, task,
        current_source_capture_id=capture_id)

    assert store.calls == 1
    assert snapshot["event_window"] == {
        "after_exclusive": 0, "through_inclusive": 4,
        "event_count": 4, "window_truncated": False,
    }
    assert snapshot["browser_http_history_projection"]["recent_observations"][0]["page_capture_id"] == capture_id
    assert snapshot["browser_action_history_projection"]["events"][0]["page_binding"] == "current_source_capture"
    validated = validate_browser_task_evidence_snapshot(snapshot,
        current_source_capture_id=capture_id)
    serialized = json.dumps(validated)
    assert capture_id in serialized  # transfer scope only; adapters remove it before model input
    assert "action_id" not in serialized and "observed_at_ms" not in serialized
    assert "value" not in serialized and "name" not in serialized


def test_snapshot_refuses_mixed_capture_and_revision_windows():
    store, task, capture_id, rows = _fixture()
    snapshot = project_task_browser_evidence_snapshot(store, task,
        current_source_capture_id=capture_id)
    with pytest.raises(ValueError, match="invalid_browser_evidence_scope"):
        validate_browser_task_evidence_snapshot(snapshot,
            current_source_capture_id=str(uuid.uuid4()))

    stale = dict(snapshot)
    stale["event_window"] = dict(snapshot["event_window"], through_inclusive=3)
    with pytest.raises(ValueError, match="invalid_browser_evidence_event_window"):
        validate_browser_task_evidence_snapshot(stale,
            current_source_capture_id=capture_id)

    class IncompleteStore:
        def event_list(self, *_args):
            return rows[:-1]

    with pytest.raises(ValueError, match="incomplete_browser_evidence_event_window"):
        project_task_browser_evidence_snapshot(IncompleteStore(), task,
            current_source_capture_id=capture_id)

    wrong_capture_rows = list(rows)
    wrong_capture_rows[1] = dict(wrong_capture_rows[1], payload={"capture_id": str(uuid.uuid4())})

    class WrongCaptureStore:
        def event_list(self, *_args):
            return wrong_capture_rows

    with pytest.raises(ValueError, match="browser_evidence_capture_not_in_task"):
        project_task_browser_evidence_snapshot(WrongCaptureStore(), task,
            current_source_capture_id=capture_id)
