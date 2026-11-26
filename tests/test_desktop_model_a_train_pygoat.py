import json
import uuid

from app.browser_source_analysis import analyze_capture
from app.chunked_page_input import build_chunked_page_plan
from scripts import collect_desktop_model_a_train_pygoat_v1 as collector
from scripts.audit_desktop_model_a_train_pygoat_v1 import (
    SCHEMA_V1,
    SCHEMA_V2,
    SCHEMA_V3,
    _collection_provenance_mismatches,
    _oov_counts,
)


def _record():
    capture = {
        "capture_id": str(uuid.uuid4()),
        "origin": "http://127.0.0.1:19000",
        "page_path": "/",
        "dom": {"element_count": 8, "form_count": 1, "control_count": 2,
                "link_count": 3, "script_element_count": 1, "inline_event_handler_count": 0},
        "document_structure": {
            "doctype": "html", "html_lang": "present", "title_shape": "alpha",
            "head_count": 1, "meta_count": 2, "style_count": 0, "script_count": 1,
            "section_count": 0, "section_order": [], "repeated_element_count": 4,
            "elements": [{"tag": "div", "depth": 1, "sibling_count": 2,
                "role": "not_observed", "aria_role": "not_observed", "id_shape": "empty",
                "class_shape": "word_mixed", "text_shape": "alpha", "text_length": 8,
                "attribute_presence": ["class"]} for _ in range(8)]},
        "navigation": {"link_count": 3, "path_segment_count": 0, "path_segment_shape": [],
            "query_key_count": 0, "query_key_shape": [], "form_action_shape": "path_like",
            "navigation_event": "page_load", "links": [
                {"method": "GET", "target_shape": "path_like", "same_origin": True,
                 "query_present": False, "fragment_present": False, "path_segment_count": 1,
                 "path_segment_shape": ["alpha"], "query_key_count": 0, "query_key_shape": []}
                for _ in range(3)]},
        "scripts": [{"path": "/inline.js", "source": "function render(value){document.body.textContent=value;}"}],
        "omitted_script_count": 0,
    }
    analysis = analyze_capture(capture, capture["origin"])
    record = collector._training_record(capture=capture, analysis=analysis,
        task={"config": {"max_actions": 12}}, status=200,
        headers={"content-type": "text/html; charset=utf-8"}, body_length=1200)
    return capture, record


def test_target_relay_paths_are_loopback_relative_get_shapes_only():
    assert collector._safe_relative_path("/") == "/"
    assert collector._safe_relative_path("/login/") == "/login/"
    assert collector._safe_relative_path("/static/js/app.js") == "/static/js/app.js"
    assert collector._is_safe_asset_path("/static/js/app.js")
    assert collector._safe_page_link("#/catalog/items", "http://127.0.0.1:19000/", "http://127.0.0.1:19000") == "/#/catalog/items"
    for path in ("//example.com/", "https://example.com/", "/?next=/", "/%2e%2e/admin",
                 "/accounts/delete/", "/reset/", "/a\\b", "/a#fragment"):
        assert collector._safe_relative_path(path) is None
    assert not collector._is_safe_asset_path("/static/app.js.map")


def test_pygoat_training_input_uses_observed_http_and_keeps_unknown_axes_askable():
    capture, record = _record()
    target = collector.policy_targets(record)
    assert record["core_axes"]["method"]["value"] == "get"
    assert record["core_axes"]["parameter_role"]["state"] == "not_observed"
    assert record["core_axes"]["response_shape_observed"]["value"] == "document_markup"
    assert set(record["core_missing_axes"]) == {"belief_state", "encoding_observed", "filter_class", "filter_state", "parameter_role"}
    assert target["next_action"] == "ask"
    assert target["safe_to_send"] == "false"
    assert target["ask_reason"] == "missing_belief_state"
    rendered = json.dumps({"record": record, "target": target})
    assert "document.body.textContent" not in rendered
    assert "response_body" not in record["observations"]["response_transport"]
    assert "https://" not in rendered
    assert record["pg331_loss_report"]["raw_fields_omitted"] == []


def test_pygoat_training_input_has_lossless_chunk_plan_for_successor_model():
    _, record = _record()
    plan = build_chunked_page_plan(record, max_segment_tokens=collector.CHUNKED_SEGMENT_CAPACITY,
        max_segments=collector.CHUNKED_MAX_SEGMENTS)
    assert plan.lossless is True
    assert plan.context_tokens == tuple(record["context_tokens"])
    assert plan.max_segment_tokens <= collector.CHUNKED_SEGMENT_CAPACITY
    assert len(plan.segments) <= collector.CHUNKED_MAX_SEGMENTS


def test_fresh_train_policy_target_is_not_a_vulnerability_verdict():
    _, record = _record()
    target = collector.policy_targets(record)
    assert target["question"] == "ask_observation"
    assert target["next_action"] == "ask"
    assert "confirmed_positive" not in target
    assert "vulnerability_family" not in target


def test_collection_policy_aborts_stay_outside_target_failure_observation():
    _, record = _record()
    failure = record["observations"]["failure_feedback"]
    assert failure["failure_class"] == "not_observed"
    assert failure["failure_stage"] == "not_observed"
    assert failure["next_action"] == "not_observed"
    assert "failure_failure_class=blocked" not in record["context_tokens"]

    diagnostic = collector._collector_policy_diagnostics(
        {"blocked_method_or_origin": 2, "blocked_route": 1},
        {"blocked_method_or_origin": 5, "blocked_route": 4},
    )
    assert diagnostic == {
        "schema": "bba-browser-collection-policy-diagnostics-v1",
        "measurement_window": "navigation_through_source_capture",
        "blocked_method_or_origin_count": 3,
        "blocked_unapproved_route_count": 3,
        "model_input_included": False,
    }


def test_v2_audit_distinguishes_oov_types_from_occurrences():
    assert _oov_counts({"unknown_token_count": 1321,
        "unknown_token_types": ["aria_role=not_observed", "link_path_segment_shape=alpha"]}) == (1321, 2)


def test_audit_rejects_policy_aborts_as_target_failure_and_accepts_separate_metadata():
    record = {"observations": {"failure_feedback": {"failure_class": "blocked"}}}
    assert _collection_provenance_mismatches(SCHEMA_V1, {}, record) == [
        "collector_policy_block_mislabeled_as_target_failure"]

    feedback = {name: "not_observed" for name in (
        "failure_class", "failure_stage", "error_shape", "parse_error_class",
        "encoding_error_class", "redirect_error_class", "blocked_reason_class",
        "environment_failure_class", "previous_action", "next_action",
        "repair_delta_axis", "repair_outcome")}
    feedback["timeout_ms"] = None
    record["observations"]["failure_feedback"] = feedback
    diagnostics = {
        "schema": "bba-browser-collection-policy-diagnostics-v1",
        "measurement_window": "navigation_through_source_capture",
        "blocked_method_or_origin_count": 3,
        "blocked_unapproved_route_count": 1,
        "model_input_included": False,
    }
    assert _collection_provenance_mismatches(SCHEMA_V2,
        {"collector_policy_diagnostics": diagnostics}, record) == []
    assert _collection_provenance_mismatches(SCHEMA_V3,
        {"collector_policy_diagnostics": diagnostics}, record) == []
