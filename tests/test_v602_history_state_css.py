from __future__ import annotations

import hashlib
from pathlib import Path

from app.v601_script_projection import project_scripts
from scripts.audit_v602_history_state_css import audit_payload
from scripts.run_v602_history_state_css import APP_SOURCES, LANE, _static_analysis


ROOT = Path(__file__).resolve().parents[1]


def test_history_state_css_candidate_is_distinct_from_reference_and_negative():
    results, _ = _static_analysis()
    candidate = results["candidate"]
    assert candidate["state"] == "observed"
    assert candidate["flows"] == [{
        "source": "history_state",
        "sink": "dom_style_css_text",
        "relation": "lexical_def_use_candidate",
        "syntax": "expression_node",
        "runtime_effect": "not_observed",
        "vulnerability_family_candidate": "dom_css_injection_candidate",
    }]
    assert results["reference"]["flows"] == []
    assert results["negative"]["flows"] == []
    assert LANE == {
        "name": "history_state",
        "source": "history_state",
        "sink": "dom_style_css_text",
        "family": "dom_css_injection_candidate",
        "typed_candidate": "style_property_set",
        "typed_reference": "history_state_display_only",
    }


def test_shadowed_history_is_not_treated_as_a_global_source():
    results, _ = _static_analysis({
        "shadowed": "function f(history){const css=history.state.css;document.querySelector('#target').style.cssText=css;}"
    })
    assert results["shadowed"]["flows"] == []


def test_projection_keeps_candidate_untrusted_and_runtime_unobserved():
    results, _ = _static_analysis()
    source = APP_SOURCES["candidate"]
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    projected = project_scripts({
        "schema_version": "bba-script-projection-v2",
        "scripts": [{"kind": "external", "source_sha256": digest,
                     "semantics": results["candidate"]}],
    })
    assert projected["source_authentication"] == "not_verified"
    assert projected["runtime_oracle"] == "not_observed"
    assert projected["scripts"][0]["flows"][0]["vulnerability_family_candidate"] == "dom_css_injection_candidate"
    assert projected["scripts"][0]["flows"][0]["runtime_effect"] == "not_observed"
    assert projected["raw_source_returned"] is False


def test_static_fixtures_are_source_bound_and_not_mixed():
    fixture_dir = ROOT / "fixtures" / "v602_source_family"
    for role in ("candidate", "reference", "negative"):
        assert (fixture_dir / f"{role}.js").is_file()
    inventory = {role: hashlib.sha256((fixture_dir / f"{role}.js").read_bytes()).hexdigest()
                 for role in ("candidate", "reference", "negative")}
    assert len(set(inventory.values())) == 3


def test_independent_auditor_blocks_incomplete_report():
    result = audit_payload({
        "schema_version": "v602-history-state-css-oracle-v1",
        "status": "diagnostic_incomplete",
        "complete": False,
        "finding_status": "not_evaluated",
        "cases": [],
    }, check_current_artifacts=False)
    assert result["status"] == "blocked"
    assert "run_not_complete" in result["issues"]
    assert "case_matrix_incomplete" in result["issues"]
    assert result["vulnerability_claim_allowed"] is False
