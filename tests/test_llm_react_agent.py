"""测试 LLM 客户端集成：ReActProbeAgent LLM 路径 + 规则树 fallback 路径。"""

from __future__ import annotations
import json
import pytest
from unittest.mock import MagicMock, patch
from app.ai_probe_engine import ReActProbeAgent, ReActObservation, ReActAction


# ── Mock LLM Client Fixtures ─────────────────────────────────────

class MockLLMClient:
    """可配置的 mock LLM 客户端。"""

    def __init__(self, think_result=None, reflect_result=None, available=True):
        self._think_result   = think_result
        self._reflect_result = reflect_result
        self._available      = available
        self.think_calls:   list = []
        self.reflect_calls: list = []

    def is_available(self) -> bool:
        return self._available

    def think(self, **kwargs):
        self.think_calls.append(kwargs)
        return self._think_result

    def reflect(self, **kwargs):
        self.reflect_calls.append(kwargs)
        return self._reflect_result


# ── Tests: think() LLM path ──────────────────────────────────────

def test_think_uses_llm_when_available():
    """当 LLM 可用且返回有效结果时，think() 应使用 LLM 推理路径。"""
    llm = MockLLMClient(think_result={
        "hypothesized_filter": "WAF_SIGNATURE_BLOCK_LLM",
        "strategy":            "case_alternate",
        "next_payload":        "SeLeCt/**/ 1,2,3--",
        "reasoning":           "WAF blocks lowercase SELECT; use case alternation.",
        "confidence":          0.93,
    })
    agent = ReActProbeAgent(llm_client=llm)
    route = {"method": "GET", "path": "/api/user", "query_params": {"id": "1"}}
    thought = agent.think(route, "sqli", feedback={"last_status_code": 403, "last_observation": "403 Forbidden"})

    assert thought.hypothesized_filter == "WAF_SIGNATURE_BLOCK_LLM"
    assert thought.recommended_strategy == "case_alternate"
    assert thought.confidence == pytest.approx(0.93)
    assert "[LLM Reasoning]" in thought.reasoning_text
    assert len(llm.think_calls) == 1
    # LLM payload 应已存入 working_memory
    assert agent.working_memory[-1]["llm_next_payload"] == "SeLeCt/**/ 1,2,3--"


def test_think_falls_back_to_rule_tree_when_llm_unavailable():
    """LLM 不可用时，think() 内部 llm.think() 返回 None，然后 fallback 到规则树。"""
    llm = MockLLMClient(available=False)
    agent = ReActProbeAgent(llm_client=llm)
    route = {"method": "GET", "path": "/api/search", "query_params": {"q": "test"}}
    thought = agent.think(route, "xss", feedback={"last_observation": "403 waf block", "failure_signature": "matched_negative"})

    # 规则树应给出 WAF_SIGNATURE_BLOCK 结果
    assert thought.recommended_strategy != ""
    assert thought.hypothesized_filter == "WAF_SIGNATURE_BLOCK"
    # 最终结果不应来自 LLM（LLM 返回 None，working_memory 不含 llm_next_payload）
    assert all("llm_next_payload" not in m for m in agent.working_memory)


def test_think_uses_legacy_strategy_hint_as_unverified_advisory_only():
    from app.experience_bank import FewShotExperienceBank, TrajectoryRecord

    bank = FewShotExperienceBank()
    bank.record_episode(TrajectoryRecord(
        target_name="local_fixture", vuln_family="reflected_xss", attempt_round=1,
        strategy_applied="tag_alternate", payload_sample="must-not-be-retrieved",
        thought_reasoning="untrusted narrative", observation_summary="unverified effect",
        reflexion_content="untrusted reflexion", is_success=True, reward_score=1.0,
    ))
    agent = ReActProbeAgent(llm_client=False)
    route = {"method": "GET", "path": "/search", "query_params": {"q": ""}}
    with patch("app.experience_bank.get_experience_bank", return_value=bank):
        thought = agent.think(
            route, "reflected_xss",
            feedback={"failure_signature": "matched_negative", "last_observation": "403 blocked"},
        )

    assert thought.recommended_strategy == "tag_alternate"
    assert "Legacy advisory hint" in thought.reasoning_text
    assert "unverified strategy suggestion only" in thought.reasoning_text
    assert "not evidence of a bypass" in thought.reasoning_text
    assert "untrusted narrative" not in thought.reasoning_text
    assert "must-not-be-retrieved" not in thought.reasoning_text


def test_think_falls_back_when_llm_returns_none():
    """LLM.think() 返回 None（解析失败/超时）时，应 fallback 到规则树。"""
    llm = MockLLMClient(think_result=None, available=True)
    agent = ReActProbeAgent(llm_client=llm)
    # 使用无特征路由，规则树走 else 分支 → primary_variant
    route = {"method": "GET", "path": "/hello", "query_params": {"msg": ""}}
    thought = agent.think(route, "sqli")

    assert thought.recommended_strategy == "primary_variant"  # 规则树 else 分支
    assert len(llm.think_calls) == 1   # LLM 被调用了，但返回了 None
    # working_memory 中不应有 LLM payload（因为 LLM 返回 None）
    assert all("llm_next_payload" not in m for m in agent.working_memory)


def test_think_whitebox_path_bypasses_llm():
    """白盒 CPG 诊断（whitebox_strat）时，应直接返回白盒结果，不调用 LLM。"""
    llm = MockLLMClient(think_result={
        "hypothesized_filter": "SHOULD_NOT_APPEAR",
        "strategy":            "should_not_appear",
    })
    agent = ReActProbeAgent(llm_client=llm)
    route = {
        "method": "GET", "path": "/upload",
        "query_params": {"file": ""},
        "recommended_strategy": "nested_strip_bypass",
        "guard_weakness":       "NON_RECURSIVE_PATH_STRIP",
    }
    thought = agent.think(route, "path_traversal")

    assert thought.recommended_strategy == "nested_strip_bypass"
    assert thought.confidence == pytest.approx(0.98)
    assert len(llm.think_calls) == 0   # 白盒路径，跳过 LLM


# ── Tests: act() LLM payload path ────────────────────────────────

def test_act_uses_llm_payload_from_working_memory():
    """act() 应从 working_memory 读取 LLM 生成的 payload。"""
    llm = MockLLMClient(think_result={
        "hypothesized_filter": "WAF_BLOCK",
        "strategy":            "case_alternate",
        "next_payload":        "SeLeCt/**/1--",
        "reasoning":           "",
        "confidence":          0.9,
    })
    agent = ReActProbeAgent(llm_client=llm)
    route = {"method": "GET", "path": "/search", "query_params": {"q": ""}}
    thought = agent.think(route, "sqli")
    action  = agent.act(thought, "sqli", base_template={"payload": "' OR 1=1--"})

    assert action.adaptive_payload == "SeLeCt/**/1--"
    assert action.evasion_strategy == "case_alternate"


def test_act_falls_back_to_mutator_without_llm():
    """无 LLM 时，act() 应使用规则变异器生成 payload。"""
    agent = ReActProbeAgent(llm_client=False)  # False = 强制禁用
    from app.ai_probe_engine import ReActThought
    thought = ReActThought(
        reasoning_text="test",
        hypothesized_filter="WAF_SIGNATURE_BLOCK",
        recommended_strategy="comment_inject",
        confidence=0.85,
    )
    action = agent.act(thought, "sqli", base_template={"payload": "' OR 1=1--"})

    # 规则变异器 comment_inject 会替换空格为 /**/
    assert action.adaptive_payload is not None
    assert "/**/" in action.adaptive_payload or action.adaptive_payload != ""


# ── Tests: reflect() LLM path ────────────────────────────────────

def test_reflect_uses_llm_attribution():
    """reflect() 应使用 LLM 给出的失败归因和下一策略。"""
    llm = MockLLMClient(reflect_result={
        "failure_cause":       "WAF fingerprints lowercase SELECT keyword",
        "adaptation_guidance": "Use case alternation or comment injection",
        "next_strategy":       "case_alternate",
        "reasoning":           "Server returned 403 with pattern match on keyword",
    })
    agent = ReActProbeAgent(llm_client=llm)
    obs = ReActObservation(
        status_code=403, reflected=False, waf_detected=True,
        error_leakage=False, raw_snippet="403 Forbidden: WAF blocked request"
    )
    action = ReActAction(
        probe_variant_ref="primary_variant", next_action="select_probe_variant",
        safe_to_send="1", adaptive_payload="' OR 1=1--",
        evasion_strategy="primary_variant", confidence=0.85
    )
    reflexion = agent.reflect(obs, action, "sqli")

    assert reflexion.next_recommended_strategy == "case_alternate"
    assert "WAF fingerprints" in reflexion.failure_cause
    assert agent.working_memory[-1]["source"] == "llm"
    assert len(llm.reflect_calls) == 1


def test_reflect_falls_back_to_rule_tree():
    """LLM reflect() 返回 None 时，应 fallback 到规则树。"""
    llm = MockLLMClient(reflect_result=None, available=True)
    agent = ReActProbeAgent(llm_client=llm)
    obs = ReActObservation(
        status_code=403, reflected=False, waf_detected=True,
        error_leakage=False, raw_snippet="403"
    )
    action = ReActAction(
        probe_variant_ref="primary_variant", next_action="select_probe_variant",
        safe_to_send="1", adaptive_payload="<script>",
        evasion_strategy="primary_variant", confidence=0.85
    )
    reflexion = agent.reflect(obs, action, "xss")

    assert reflexion.next_recommended_strategy in ("url_double_encode", "tag_alternate", "case_alternate", "comment_inject")
    assert agent.working_memory[-1]["source"] == "rule_tree"


# ── Tests: llm_client.py 单元测试 ────────────────────────────────

def test_llm_client_parse_json_strips_markdown():
    """_parse_json 应能处理带 ```json 代码块的 LLM 输出。"""
    from app.llm_client import LLMClient
    client = LLMClient.__new__(LLMClient)
    raw = '```json\n{"strategy": "case_alternate", "confidence": 0.9}\n```'
    result = client._parse_json(raw)
    assert result["strategy"] == "case_alternate"
    assert result["confidence"] == pytest.approx(0.9)


def test_llm_client_unavailable_without_api_key():
    """无 API Key 且非本地端点时，is_available() 应返回 False。"""
    from app.llm_client import LLMClient
    client = LLMClient(base_url="https://api.openai.com/v1", api_key="")
    assert client.is_available() is False


def test_llm_client_local_endpoint_skips_key_check():
    """本地 Ollama 端点即使无 API Key 也应尝试连接（通过 is_available 的 key 检查）。"""
    from app.llm_client import LLMClient
    # 本地端点不受 api_key 空值拒绝（但会因实际连接失败返回 False）
    client = LLMClient(base_url="http://localhost:11434/v1", api_key="")
    # 不管结果，不应抛出异常
    result = client.is_available()
    assert isinstance(result, bool)
