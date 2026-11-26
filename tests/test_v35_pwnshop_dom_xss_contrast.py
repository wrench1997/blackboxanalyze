import json
from pathlib import Path

from scripts.audit_v35_pwnshop_dom_xss_contrast import REPORTS, audit_contrast


def test_pwnshop_dom_xss_candidate_reference_and_repaired_negative_are_distinct():
    result = audit_contrast()

    assert result["status"] == "passed_candidate_reference_hard_negative_contrast_only"
    assert result["candidate_typed_dom_effect"] is True
    assert result["neutral_reference_clean"] is True
    assert result["same_route_repaired_negative_clean"] is True
    assert result["independent_fresh_containers"] is True
    assert result["accuracy_evaluated"] is False
    assert result["vulnerability_claim_allowed"] is False


def test_contrast_audit_rejects_reusing_candidate_container_identity(tmp_path):
    paths = {}
    candidate = json.loads(REPORTS["candidate"].read_text(encoding="utf-8"))
    reference = json.loads(REPORTS["reference"].read_text(encoding="utf-8"))
    negative = json.loads(REPORTS["hard_negative"].read_text(encoding="utf-8"))
    reference["containers"][0]["id"] = candidate["containers"][0]["id"]
    for role, row in (("candidate", candidate), ("reference", reference), ("hard_negative", negative)):
        path = tmp_path / f"{role}.json"
        path.write_text(json.dumps(row), encoding="utf-8")
        paths[role] = path

    result = audit_contrast(paths)

    assert result["status"] == "blocked_contrast_contract"
    assert "fresh_container_identity_not_independent" in result["errors"]
