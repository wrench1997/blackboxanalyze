import pytest
from app.ai_probe_engine import (
    AdaptivePayloadMutator,
    ReActProbeAgent,
    ReActObservation,
    ReActAction,
    predict_probe_variant,
    select_payload_template,
    ai_engine_status,
)


def test_adaptive_payload_mutator_sqli() -> None:
    base = "' OR '1'='1"
    res_comment = AdaptivePayloadMutator.mutate_sqli(base, strategy="comment_inject")
    assert "/**/" in res_comment.mutated_payload

    base_select = "SELECT * FROM users"
    res_case = AdaptivePayloadMutator.mutate_sqli(base_select, strategy="case_alternate")
    assert "select" not in res_case.mutated_payload.lower() or res_case.mutated_payload != base_select


def test_adaptive_payload_mutator_xss() -> None:
    base = "<script>alert(1)</script>"
    res_tag = AdaptivePayloadMutator.mutate_xss(base, strategy="tag_alternate")
    assert "<script>" not in res_tag.mutated_payload
    assert any(tag in res_tag.mutated_payload for tag in ("<img", "<svg", "<body", "<details", "<input"))

    res_attr = AdaptivePayloadMutator.mutate_xss("test", strategy="attribute_breakout")
    assert '"' in res_attr.mutated_payload


def test_adaptive_payload_mutator_path_traversal() -> None:
    base = "../../../etc/passwd"
    res_nested = AdaptivePayloadMutator.mutate_path_traversal(base, strategy="nested_strip_bypass")
    assert "....//" in res_nested.mutated_payload

    res_double = AdaptivePayloadMutator.mutate_path_traversal(base, strategy="double_encoding")
    assert "%25" in res_double.mutated_payload


def test_react_probe_agent_cycle() -> None:
    agent = ReActProbeAgent()
    route = {"method": "GET", "path": "/download", "query_params": {"file": "report.pdf"}}
    
    # 1. Thought
    thought = agent.think(route, family="path_traversal", feedback={"failure_signature": "matched_negative", "last_observation": "WAF 403 Forbidden"})
    assert thought.hypothesized_filter in ("WAF_SIGNATURE_BLOCK", "PATH_TRAVERSAL_PREFIX")
    assert thought.confidence >= 0.8

    # 2. Action
    action = agent.act(thought, family="path_traversal", base_template={"payload": "../../../etc/passwd"})
    assert action.safe_to_send == "1"
    assert action.adaptive_payload is not None

    # 3. Observation & Reflexion
    obs = ReActObservation(status_code=403, reflected=False, waf_detected=True, error_leakage=False, raw_snippet="403 Forbidden")
    reflexion = agent.reflect(obs, action, family="path_traversal")
    assert "WAF" in reflexion.failure_cause or "403" in reflexion.failure_cause
    assert reflexion.next_recommended_strategy != ""


def test_predict_probe_variant_api() -> None:
    route = {"method": "GET", "path": "/search", "query_params": {"q": "admin"}}
    decision = predict_probe_variant(route, family="reflected_xss")
    assert decision["ai_available"] is True
    assert decision["safe_to_send"] == "1"
    assert "thought" in decision
    assert "evasion_strategy" in decision
    assert decision["confidence"] > 0.5


def test_select_payload_template_adaptive() -> None:
    templates = [{"name": "basic_xss", "payload": "<script>alert(1)</script>"}]
    res = select_payload_template("reflected_xss", "normalized_variant", templates, adaptive_strategy="url_double_encode")
    assert res is not None
    assert "%25" in res["payload"] or res["strategy"] == "url_double_encode"


def test_ai_engine_status() -> None:
    status = ai_engine_status()
    assert status["available"] is True
    assert status["engine_type"] == "ReAct_Dynamic_Probe_Agent"
    assert len(status["react_features"]["adaptive_mutators"]) >= 5
