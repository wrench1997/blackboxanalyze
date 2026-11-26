import json
from pathlib import Path

from scripts.audit_v35_pwnshop_dom_xss_candidate import audit_candidate_report
from scripts.smoke_pwnshop_local_provider_v35 import _patched_chat_widget


def test_candidate_only_browser_witness_passes_without_accuracy_claim():
    result = audit_candidate_report()

    assert result["status"] == "passed_candidate_typed_effect_only"
    assert result["candidate_typed_effect"] is True
    assert result["matched_reference"] is False
    assert result["matched_hard_negative"] is False
    assert result["accuracy_evaluated"] is False
    assert result["model_forwards"] == 0
    assert result["promotion_allowed"] is False


def test_candidate_audit_rejects_accuracy_overclaim(tmp_path):
    source = Path(__file__).resolve().parents[1] / "research/website_hybrid_plan_execution_v1/independent_targets_v35/pwnshop_dom_xss_candidate_only_v1.json"
    report = json.loads(source.read_text(encoding="utf-8"))
    report["accuracy_evaluated"] = True
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    result = audit_candidate_report(path)

    assert result["status"] == "blocked_candidate_evidence_contract"
    assert "scope_flag_invalid:accuracy_evaluated" in result["errors"]


def test_fixed_twin_changes_only_the_bot_reply_render_sink():
    source = Path(__file__).resolve().parents[1] / "research/website_hybrid_plan_execution_v1/independent_targets_v35/evaluator_sources/pwnshop/src/views/chat-widget.ejs"
    original = source.read_text(encoding="utf-8")
    patched = _patched_chat_widget()

    assert original.count("'+text+'</div>") == 1
    assert "'+esc(text)+'</div>" in patched
    assert patched.replace("'+esc(text)+'</div>", "'+text+'</div>", 1) == original
