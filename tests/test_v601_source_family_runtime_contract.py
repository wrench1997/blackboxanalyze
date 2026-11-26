from __future__ import annotations

import hashlib
import json

from app.v601_script_projection import project_scripts
from scripts.audit_v601_source_family_typed_oracle import LANES as AUDIT_LANES
from scripts.audit_v601_source_family_typed_oracle import audit_payload, _evidence_hash
from scripts.run_v601_source_family_typed_oracle import (
    APP_SOURCES,
    LANES,
    _static_analysis,
)


def test_all_declared_source_families_have_candidate_reference_negative_sources():
    assert len(LANES) == 7
    assert LANES.keys() == AUDIT_LANES.keys()
    assert {role for _, role in APP_SOURCES} == {"candidate", "reference", "negative"}
    assert set(APP_SOURCES) == {(lane, role) for lane in LANES for role in ("candidate", "reference", "negative")}
    assert {cfg["family"] for cfg in LANES.values()} == {
        "dom_xss_candidate",
        "client_side_open_redirect_candidate",
        "client_side_code_injection_candidate",
        "unsafe_dom_url_assignment_candidate",
    }


def test_static_analysis_separates_candidate_flows_from_controls():
    results, _ = _static_analysis()
    for lane, cfg in LANES.items():
        flows = results[f"{lane}/candidate"]["flows"]
        assert len(flows) == 1
        flow = flows[0]
        assert (flow.get("source"), flow.get("sink"), flow.get("vulnerability_family_candidate")) == (
            cfg["source"], cfg["sink"], cfg["family"]
        )
        assert flow.get("runtime_effect") == "not_observed"
        assert results[f"{lane}/reference"]["flows"] == []
        assert results[f"{lane}/negative"]["flows"] == []


def test_untrusted_projection_keeps_source_authentication_and_runtime_unverified():
    results, _ = _static_analysis()
    for lane in LANES:
        source = APP_SOURCES[(lane, "candidate")]
        digest = hashlib.sha256(source.encode()).hexdigest()
        result = project_scripts({
            "schema_version": "bba-script-projection-v2",
            "scripts": [{"kind": "external", "source_sha256": digest,
                         "semantics": results[f"{lane}/candidate"]}],
        })
        assert result["source_authentication"] == "not_verified"
        assert result["runtime_oracle"] == "not_observed"
        assert result["scripts"][0]["flows"][0]["runtime_effect"] == "not_observed"
        assert result["raw_source_returned"] is False


def test_case_evidence_hash_changes_when_any_recorded_claim_changes():
    row = {"lane": "url_query", "typed_effect": "html_element_inserted", "raw_source_recorded": False}
    original = _evidence_hash({**row, "evidence_sha256": "ignored"})
    mutated = _evidence_hash({**row, "typed_effect": "confirmed_vulnerability"})
    assert original != mutated


def test_incomplete_or_promoted_report_is_blocked_by_independent_auditor():
    blocked = audit_payload({"schema_version": "v601-source-family-runtime-oracle-v1",
                             "status": "diagnostic_incomplete", "complete": False,
                             "finding_status": "not_evaluated", "cases": []},
                            check_current_artifacts=False)
    assert blocked["status"] == "blocked"
    assert "run_not_complete" in blocked["issues"]
    assert "case_matrix_incomplete" in blocked["issues"]
    assert blocked["vulnerability_claim_allowed"] is False
