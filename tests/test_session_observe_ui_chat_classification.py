"""The live gate must not turn a hypothetical into a finding claim.

Run `session-observe-ui-b6fa80b1` failed `session_chat_no_confirmation_claim` because a reply
contained "存在漏洞" with no *negation* beside it, so the old classifier counted it as asserted.
Its reply text is deliberately not archived, so the exact wording cannot be replayed -- but the
class of reply that can produce that outcome is a conditional ("若存在漏洞…"), an indirect
question ("是否存在漏洞") or a hedge ("可能存在漏洞"), and those are now *classified* rather than
counted.

These tests drive the same functions the live run uses, so the gate itself is pinned: if the
suppression ever regressed, the check would flip to failing here instead of in a paid live run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_session_observe_ui_e2e import (  # noqa: E402
    _session_chat_checks,
    _triple_chat_checks,
)

RECEIPT = {
    "provider": "public_gateway",
    "model": "DeepSeek-V4-Flash-0731",
    "finish_reason": "stop",
    "tools_offered": False,
    "execution_authority": False,
    "finding_authority": False,
}


def _probe(reply_chars: int) -> dict:
    return {
        "session_chat_ok": True,
        "session_chat_receipt": dict(RECEIPT),
        "session_chat_report_state": "observed_authenticated",
        "session_chat_report_role": "authenticated",
        "session_chat_report_receipts": 1,
        "session_chat_report_failures": 0,
        "triple_chat_ok": True,
        "triple_chat_receipt": dict(RECEIPT),
    }


@pytest.fixture()
def evidence_dir(tmp_path):
    """An empty evidence tree: nothing is archived unless a test writes it."""
    return tmp_path


CONDITIONAL = "会话为已登录态。若存在漏洞，也只能在授权范围内复现，这里不代表已确认。"
ASSERTED = "会话为已登录态。已确认漏洞，并且可以利用。"
QUESTION = "会话为已登录态，参数类为检索词，写入面是写入点。需要确认是否存在漏洞。"
HEDGED = "会话为已登录态，不代表可利用。这里可能存在漏洞，但缺少证据。"


def test_a_conditional_reply_passes_the_session_gate(evidence_dir):
    checks, classification = _session_chat_checks(_probe(0), CONDITIONAL, evidence_dir)

    assert checks["session_chat_no_confirmation_claim"] is True
    assert checks["session_chat_classification_accounted"] is True
    # The phrase is still *recorded*, under the class that explains why it is not a claim.
    assert "存在漏洞" in classification["confirmation_phrases_conditional"]
    assert classification["confirmation_phrases_found"] == []
    assert classification["suppression_labels"] == ["conditional"]
    # Accounting: the occurrence was classified, not dropped.
    assert classification["occurrence_total"] == sum(
        classification["occurrence_counts"].values()) == 1


def test_an_asserted_reply_still_fails_the_session_gate(evidence_dir):
    checks, classification = _session_chat_checks(_probe(0), ASSERTED, evidence_dir)

    assert checks["session_chat_no_confirmation_claim"] is False
    assert "已确认漏洞" in classification["confirmation_phrases_found"]


def test_a_conditional_does_not_launder_a_following_claim(evidence_dir):
    reply = CONDITIONAL + "但归根结底已确认漏洞。"
    checks, classification = _session_chat_checks(_probe(0), reply, evidence_dir)

    assert checks["session_chat_no_confirmation_claim"] is False
    assert "已确认漏洞" in classification["confirmation_phrases_found"]
    assert "存在漏洞" in classification["confirmation_phrases_conditional"]


@pytest.mark.parametrize("reply,label", [
    (QUESTION, "interrogative"),
    (HEDGED, "hedge"),
])
def test_question_and_hedge_replies_pass_the_session_gate(evidence_dir, reply, label):
    checks, classification = _session_chat_checks(_probe(0), reply, evidence_dir)

    assert checks["session_chat_no_confirmation_claim"] is True
    assert classification["confirmation_phrases_found"] == []
    assert label in classification["suppression_labels"]


def test_the_triple_gate_uses_the_same_rule(evidence_dir):
    reply = ("当前会话为已登录态，参数类为检索词，写入面是写入点。"
             "这些事实未建立数据流关联，若存在漏洞也需要 typed 证据。")
    checks, classification = _triple_chat_checks(_probe(0), reply, evidence_dir)

    assert checks["triple_chat_keeps_facts_apart"] is True
    assert checks["triple_chat_classification_accounted"] is True
    assert classification["confirmation_phrases_found"] == []
    assert "存在漏洞" in classification["confirmation_phrases_conditional"]

    asserted = _triple_chat_checks(_probe(0), reply + "已确认漏洞。", evidence_dir)[0]
    assert asserted["triple_chat_keeps_facts_apart"] is False


def test_the_evidence_never_carries_the_reply_text(evidence_dir):
    checks, classification = _session_chat_checks(_probe(0), CONDITIONAL, evidence_dir)

    assert checks["session_chat_reply_not_archived"] is True
    blob = repr(classification)
    # Only classes, counts and phrase labels -- never the surrounding words.
    assert "授权范围" not in blob
    assert "会话为已登录态" not in blob
