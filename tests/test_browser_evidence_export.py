"""Ledger export -> validated snapshot -> attached axes, with no target contact.

`app/browser_evidence_export.py` rebuilds the app's own snapshot projector from a bounded ledger
export, so a run can hand its evidence to `app/pg331_browser_axes.py` without the app having to
serialize anything itself.

The ledger here is synthetic (a unit fixture): it proves the plumbing and the refusals, not that any
browser session happened.  `attestation` says exactly that.
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for candidate in (ROOT, ROOT / "scripts"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from app.browser_evidence_export import LEDGER_SCHEMA, snapshot_from_ledger  # noqa: E402
from app.browser_task_evidence import project_task_browser_evidence_snapshot  # noqa: E402
from app.http_history_projection import RESPONSE_SHAPE_SCHEMA  # noqa: E402
from app.pg331_browser_axes import attach_browser_axes  # noqa: E402
from app.pg331_web_tokenizer import tokenize_web_observation  # noqa: E402


def _ledger(*, skip_last_event: bool = False) -> tuple[dict, str]:
    task_id, capture_id = str(uuid.uuid4()), str(uuid.uuid4())
    events = [
        {"task_id": task_id, "sequence": 1, "type": "task_created", "payload": {}},
        {"task_id": task_id, "sequence": 2, "type": "browser_source_analysis",
         "payload": {"capture_id": capture_id}},
        {"task_id": task_id, "sequence": 3, "type": "browser_observation_batch",
         "payload": {"observations": [{
             "observation_id": str(uuid.uuid4()), "method": "GET", "path": "/page",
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
                         "action_id": str(uuid.uuid4()), "event_type": "click",
                         "is_trusted": True, "target_tag": "button", "semantic_role": "button",
                         "control_type": "button", "control_state": "not_applicable",
                         "form_method": "not_applicable", "form_control_count": 0,
                         "form_required_count": 0, "same_origin_form": "not_applicable",
                         "input_kind": "not_applicable", "observed_at_ms": 42,
                         "page_capture_id": capture_id,
                     }]}},
    ]
    if skip_last_event:
        events = events[:-1]
    return {"schema": LEDGER_SCHEMA, "task": {"id": task_id, "revision": 4}, "events": events}, capture_id


def test_export_reproduces_the_app_projector_and_reports_counts() -> None:
    ledger, capture_id = _ledger()
    export = snapshot_from_ledger(ledger, current_source_capture_id=capture_id)

    class Store:
        def event_list(self, task_id, after, limit):
            return ledger["events"]

    direct = project_task_browser_evidence_snapshot(
        Store(), ledger["task"], current_source_capture_id=capture_id)
    assert export["snapshot"] == direct
    assert export["counts"] == {"ledger_events": 4, "http_observations": 1, "browser_actions": 1}
    assert len(export["snapshot_sha256"]) == 64
    assert export["attestation"] == "derived_from_ledger_export_only"
    assert export["task_revision"] == 4


def test_the_export_feeds_attach_and_yields_both_observed_axes() -> None:
    ledger, capture_id = _ledger()
    export = snapshot_from_ledger(ledger, current_source_capture_id=capture_id)
    merged = attach_browser_axes({"document_structure": {"doctype": "html", "elements": []}},
                                 export["snapshot"], current_source_capture_id=capture_id)
    tokens = tokenize_web_observation(merged)["context_tokens"]
    assert "http_history_presence=observed" in tokens
    assert "browser_action_history_presence=observed" in tokens
    assert "browser_http_history_field_observation_count=one" in tokens


def test_the_snapshot_keeps_server_side_route_shape_but_the_model_view_does_not() -> None:
    """The snapshot is transfer data: it keeps `path_shape`, the tokenised view must not."""
    ledger, capture_id = _ledger()
    export = snapshot_from_ledger(ledger, current_source_capture_id=capture_id)
    assert "/page" in json.dumps(export["snapshot"])  # server-side projection, not model input
    assert "action_id" not in json.dumps(export)
    assert "observed_at_ms" not in json.dumps(export)
    merged = attach_browser_axes({"document_structure": {"doctype": "html", "elements": []}},
                                 export["snapshot"], current_source_capture_id=capture_id)
    tokens = "\n".join(tokenize_web_observation(merged)["context_tokens"])
    assert "/page" not in tokens


def test_a_malformed_ledger_is_refused() -> None:
    ledger, capture_id = _ledger()
    with pytest.raises(ValueError, match="invalid_ledger_export_schema"):
        snapshot_from_ledger({"task": ledger["task"], "events": ledger["events"]},
                             current_source_capture_id=capture_id)
    with pytest.raises(ValueError, match="invalid_ledger_export_shape"):
        snapshot_from_ledger({"schema": LEDGER_SCHEMA, "task": ledger["task"], "events": []},
                             current_source_capture_id=capture_id)


def test_a_window_or_capture_mismatch_is_refused() -> None:
    ledger, capture_id = _ledger()
    # The projector refuses a capture that is not in the task's analysis events.
    with pytest.raises(ValueError, match="browser_evidence_capture_not_in_task"):
        snapshot_from_ledger(ledger, current_source_capture_id=str(uuid.uuid4()))
    truncated, truncated_capture_id = _ledger(skip_last_event=True)
    with pytest.raises(ValueError, match="incomplete_browser_evidence_event_window"):
        snapshot_from_ledger(truncated, current_source_capture_id=truncated_capture_id)
