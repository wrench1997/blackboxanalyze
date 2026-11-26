"""Contract tests for the PG-590 NodeGoat surface inventory.

These tests pin three separate things:

1. the inventory is well formed and its probe-confirmed rows are backed by a
   recorded probe stage file (no evidence-free confirmations);
2. the probe-confirmed sink set is *not* silently widened into the collector's
   `OBSERVED_SINK_REFS` -- a confirmed sink with no lane stays on a named
   backlog;
3. stateful / sanitized / egress-blocked surfaces can never be reported as
   observed, and nothing in the inventory carries finding or accuracy authority.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app import nodegoat_surface_inventory as inv
from app.pg590_candidate_probe import OBSERVED_SINK_REFS, SINK_CAPABILITY

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "research" / "pg590_page2_probe_v1" / "stage.json"
RUNNER = ROOT / "scripts" / "run_desktop_nodegoat_profile_url_train.py"


def _stage() -> dict:
    return json.loads(STAGE.read_text(encoding="utf-8"))


def test_inventory_validates_and_counts_are_exact():
    audit = inv.validate()
    assert audit["valid"] is True, audit["problems"]
    assert audit["problems"] == []
    assert audit["schema"] == inv.SCHEMA
    # 2 profile-confirmed + 7 profile siblings + 2 login + 6 signup
    # + 2 allocations + 1 layout text + 1 memos + 1 research = 22
    assert audit["surface_count"] == 22
    # profile anchor, profile input, login userName, signup userName,
    # signup email, allocations form action
    assert audit["confirmed_surface_count"] == 6


def test_every_sink_ref_is_a_declared_capability():
    for row in inv.surfaces():
        assert row["sink_ref"] in SINK_CAPABILITY, row["surface_id"]
    # the two graded sinks keep their grades; the new one stays ungraded on
    # purpose so it cannot be used as a training sink before a lane exists
    assert SINK_CAPABILITY["dom_anchor_href"] == "executable_url"
    assert SINK_CAPABILITY["dom_input_value"] == "non_navigating_attribute"
    assert SINK_CAPABILITY["dom_form_action"] == "declared_not_observed"


def test_confirmed_sink_refs_and_named_backlog():
    assert inv.confirmed_sink_refs() == [
        "dom_anchor_href", "dom_form_action", "dom_input_value"]
    # probe-confirmed but no collector lane -> must stay on the backlog
    assert inv.promotion_backlog() == ["dom_form_action"]


def test_probe_did_not_silently_promote_the_collector_contract():
    """The whole point of the backlog: evidence must not widen the contract."""
    assert OBSERVED_SINK_REFS == ("dom_anchor_href", "dom_input_value")
    assert inv.collector_supported_sink_refs() == ["dom_anchor_href", "dom_input_value"]
    assert "dom_form_action" not in inv.collector_supported_sink_refs()
    # a candidate probe must still reject the unlaned sink
    from app.pg590_candidate_probe import build_candidate_probe

    with pytest.raises(ValueError):
        build_candidate_probe(shape="javascript_uri", parameter_order_bucket="1",
                              sink_context_ref="dom_form_action")


def test_stateful_sanitized_and_egress_surfaces_are_not_observed():
    for row in inv.surfaces():
        if row["writes_state"]:
            assert row["runtime_status"] != "runtime_confirmed", row["surface_id"]
    assert inv.get("memos_marked_output")["runtime_status"] == "sanitized_by_library"
    assert inv.get("research_response_body")["runtime_status"] == "blocked_by_network_none"
    assert inv.get("layout_user_dropdown_text")["writes_state"] is True
    assert inv.stateful_sink_refs() == ["dom_text_node"]


def test_validate_rejects_overclaiming_mutations(monkeypatch):
    original = [dict(row) for row in inv.SURFACES]

    def problems_after(mutate):
        rows = [dict(row) for row in original]
        mutate(rows)
        monkeypatch.setattr(inv, "SURFACES", tuple(rows))
        return inv.validate()

    def _no_evidence(rows):
        for row in rows:
            if row["surface_id"] == "login_input_user_name":
                row["evidence"] = None

    assert any("confirmed_without_evidence" in p
               for p in problems_after(_no_evidence)["problems"])

    def _stateful_confirmed(rows):
        for row in rows:
            if row["surface_id"] == "memos_marked_output":
                # keep writes_state=True: a stateful lane must never be reported
                # as a fresh-container observation
                row["runtime_status"] = "runtime_confirmed"
                row["evidence"] = "research/pg590_page2_probe_v1/stage.json"

    assert any("confirmed_but_stateful" in p or "stateful_lane_must_not_be_confirmed" in p
               for p in problems_after(_stateful_confirmed)["problems"])

    def _unknown_sink(rows):
        rows[0]["sink_ref"] = "dom_imaginary"

    assert any("sink_ref_not_declared" in p
               for p in problems_after(_unknown_sink)["problems"])

    def _authority(rows):
        rows[0]["vulnerability_confirmed"] = True

    assert any("authority_flag_not_closed" in p
               for p in problems_after(_authority)["problems"])

    def _duplicate(rows):
        rows[1]["surface_id"] = rows[0]["surface_id"]

    assert any("duplicate_surface_id" in p
               for p in problems_after(_duplicate)["problems"])


def test_summary_is_bounded_and_carries_no_paths_or_authority():
    summary = inv.summary()
    assert summary["valid"] is True
    assert summary["source_basis"] == "pinned_image_source_read"
    for flag in ("accuracy_evaluated", "finding_authority", "execution_granted",
                 "promotion_allowed"):
        assert summary[flag] is False
    blob = json.dumps(summary)
    assert "views/" not in blob and ".py" not in blob
    assert "research/" not in blob


def test_inventory_agrees_with_the_recorded_probe_stage():
    stage = _stage()
    assert stage["status"] == "passed_page2_surface_probe"
    inv.assert_consistent(stage)  # raises on any disagreement


def test_mismatch_between_probe_and_inventory_is_rejected():
    stage = _stage()
    broken = json.loads(json.dumps(stage))
    broken["probe"]["post_login_bad_user"]["injected_attribute_present"] = False
    with pytest.raises(ValueError, match="inventory_confirms_surface_probe_did_not"):
        inv.assert_consistent(broken)

    broken2 = json.loads(json.dumps(stage))
    broken2["probe"]["post_signup_firstname_error"]["email_injected_attribute_present"] = False
    with pytest.raises(ValueError):
        inv.assert_consistent(broken2)


def test_image_pin_matches_the_collector_constant():
    # IMAGE/IMAGE_DIGEST are re-exported into the runner from the source-collection
    # module; read the defining module so a pin drift is caught at the origin.
    defining = ROOT / "scripts" / "collect_desktop_model_a_train_nodegoat_v2.py"
    source = defining.read_text(encoding="utf-8")
    ref = re.search(r'^IMAGE\s*=\s*"([^"]+)"', source, re.MULTILINE)
    assert ref, "source-collection module must declare IMAGE with the pinned digest"
    assert inv.IMAGE == ref.group(1)
    # the collector derives the bare hex digest from the ref; mirror that exactly
    assert inv.IMAGE_DIGEST == inv.IMAGE.rsplit("@sha256:", 1)[1]
    assert 'IMAGE_DIGEST = IMAGE.rsplit("@sha256:", 1)[1]' in source
    # and the collector really does re-export the same names
    runner_source = RUNNER.read_text(encoding="utf-8")
    assert "IMAGE, IMAGE_DIGEST" in runner_source


def test_source_assertions_point_at_real_files():
    for row in inv.SOURCE_ASSERTIONS:
        assert re.fullmatch(r"[a-z0-9_./]+\.js", row["file"]), row
        assert isinstance(row["line"], int) and row["line"] > 0
        assert row["text"] and row["why"]


def test_get_raises_for_unknown_surface():
    with pytest.raises(KeyError):
        inv.get("does_not_exist")
