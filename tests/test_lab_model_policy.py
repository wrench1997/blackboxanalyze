from __future__ import annotations

import json

from app.lab_model_policy import ModelGuidedProbePolicy


def _plan(variant: str, payload_ref: str) -> dict:
    return {
        "probe_id": f"reflected_xss:{variant}:GET:/vuln/xss:q",
        "method": "GET",
        "path": "/vuln/xss",
        "field_name": "q",
        "variant": variant,
        "payload_ref": payload_ref,
        "route_response_projection": {
            "status_class": "2xx",
            "content_type": "text/html",
            "location_present": False,
        },
    }


def test_model_receives_only_abstract_javascript_surface_projection():
    plan = _plan("dom_marker", "xss.dom_source_marker")
    plan["field_name"] = "source"
    plan["route_response_projection"] = {
        "status_class": "2xx",
        "content_type": "text/html",
        "javascript_surface": {
            "status": "observed",
            "script_count": 1,
            "api_kinds": ["urlsearchparams", "dataset", "queryselector"],
            "keyword_kinds": ["const"],
            "source_sha256": "a" * 64,
            "raw_retained": False,
            "execution_performed": False,
        },
    }
    decision = ModelGuidedProbePolicy("pg380_reasoner").decide(plan)
    assert decision is not None
    observation = decision["model_input_projection"]
    assert observation["surface_context"] == "html_dom"
    assert observation["javascript_surface"]["api_kinds"] == ["dataset", "queryselector", "urlsearchparams"]
    assert "raw_retained" not in observation["javascript_surface"]
    assert "source_sha256" not in json.dumps(observation, ensure_ascii=False)


def test_model_preserves_ordered_js_chain_and_classifies_attribute_surface():
    plan = _plan("attribute_marker", "xss.attribute_marker")
    plan["field_name"] = "next"
    plan["route_response_projection"] = {
        "status_class": "2xx",
        "content_type": "text/html",
        "javascript_surface": {
            "status": "observed",
            "script_count": 1,
            "inline_script_count": 1,
            "external_script_count": 0,
            "api_kinds": ["location", "setattribute", "urlsearchparams"],
            "source_kind": "location_search",
            "parser_kind": "url_search_params",
            "normalization_chain": ["url_search_parse", "trim"],
            "filter_shape": "allowlist_or_membership",
            "guard_shape": "conditional",
            "control_flow_shape": "branch",
            "event_shape": "none_observed",
            "ast_shape": "binding_node+call_chain",
            "source_to_sink_shape": "location_search_to_attribute_sink",
            "sink_context": "attribute_sink",
            "decoder_chain": ["query_parse", "field_extract", "trim"],
            "filter_stage": "after_normalize",
            "guard_precedence": "allowlist_before_sink",
            "external_or_dynamic_loader": False,
            "persistent_state": False,
            "dynamic_code": False,
        },
    }
    decision = ModelGuidedProbePolicy("pg380_reasoner").decide(plan)
    assert decision is not None
    observation = decision["model_input_projection"]
    assert observation["surface_context"] == "html_attribute"
    assert observation["javascript_surface"]["decoder_chain"] == ["query_parse", "field_extract", "trim"]
    assert observation["javascript_surface"]["source_to_sink_shape"] == "location_search_to_attribute_sink"
    assert observation["javascript_surface"]["guard_precedence"] == "allowlist_before_sink"


def test_model_asks_for_unobserved_or_unsafe_runtime_context():
    for surface in (
        {
            "status": "partial_external_script",
            "script_count": 1,
            "external_script_count": 1,
            "api_kinds": ["document", "innerhtml"],
        },
        {
            "status": "observed",
            "script_count": 1,
            "api_kinds": ["eval", "document"],
            "sink_context": "dynamic_code_sink",
            "dynamic_code": True,
        },
        {
            "status": "observed",
            "script_count": 1,
            "api_kinds": ["localstorage", "document"],
            "sink_context": "text_sink",
            "persistent_state": True,
        },
    ):
        plan = _plan("unsafe_context", "xss.context_bound")
        plan["route_response_projection"] = {
            "status_class": "2xx",
            "content_type": "text/html",
            "javascript_surface": surface,
        }
        decision = ModelGuidedProbePolicy("pg380_reasoner").decide(plan)
        assert decision is not None
        assert decision["model_input_projection"]["surface_context"] == "unknown"
        assert decision["next_action"] == "ask"
        assert decision["selected_by_model"] is False


def test_model_policy_selects_abstract_action_and_changes_after_shape_failure():
    policy = ModelGuidedProbePolicy("pg380_reasoner")
    first = _plan("html_marker", "xss.inert_html_marker")
    repair = _plan("encoded_marker", "xss.double_encoded_marker")

    initial = policy.decide(first)
    assert initial is not None
    assert initial["backend"] == "pg380_abstract_reasoner"
    assert initial["next_action"] == "select_probe_variant"
    assert initial["safe_to_send"] is False

    result = {
        "responses": {
            "control": {"status_class": "2xx", "content_type": "text/html", "location_present": False, "marker_reflected": False},
            "candidate": {"status_class": "2xx", "content_type": "text/html", "location_present": False, "marker_reflected": False},
        }
    }
    after = policy.observe(first, result)
    assert after is not None
    assert after["next_action"] == "repair"
    assert after["is_repair_transition"] is True
    assert after["action_changed_from_previous"] is True

    reordered = policy.prioritize_after_feedback([repair], first, after)
    assert reordered == [repair]
    summary = policy.summary()
    assert summary["model_action_changed_after_failure"] is True
    assert summary["model_materially_changed_scheduler"] is True

    model_input = json.dumps(initial["model_input_projection"], ensure_ascii=False).casefold()
    for forbidden in ("http://", "https://", "payload", "response_body", "evaluator_answer", "<script"):
        assert forbidden not in model_input


def test_model_off_is_a_real_no_model_path():
    policy = ModelGuidedProbePolicy("off")
    assert policy.decide(_plan("html_marker", "xss.inert_html_marker")) is None
    assert policy.summary()["enabled"] is False
