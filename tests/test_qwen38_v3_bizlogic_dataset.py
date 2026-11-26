"""Validation tests for the Qwen3.8 PG588 v3 business-logic SFT dataset."""
from __future__ import annotations

import json
from pathlib import Path

from app.logic_invariants import INVARIANTS
from scripts.build_qwen38_pg588_v3_bizlogic_dataset import OUT_DIR, build_dataset

VALID_INVARIANTS = {inv.code for inv in INVARIANTS}
REQUIRED_ANSWER_KEYS = {"verdict", "vuln_class", "severity", "missing_guard", "sink", "verify_plan"}


def test_v3_dataset_builds_cleanly_with_zero_group_overlap():
    manifest = build_dataset(include_v2_npm=True, max_v2_rows=120)
    assert manifest["schema"] == "qwen38-pg588-bizlogic-v3"
    assert manifest["zero_group_overlap"] is True
    assert manifest["curated_bizlogic_pairs"] >= 16

    groups_by_split: dict[str, set[str]] = {}
    all_langs: set[str] = set()
    all_classes: set[str] = set()

    for split_file in ("pg588_v3_train.jsonl", "pg588_v3_val.jsonl", "pg588_v3_blind.jsonl"):
        path = OUT_DIR / split_file
        assert path.is_file(), f"Missing {path}"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) > 0
        groups = set()
        for row in rows:
            msgs = row["messages"]
            assert len(msgs) == 3
            assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
            ans = json.loads(msgs[2]["content"])
            assert REQUIRED_ANSWER_KEYS.issubset(ans.keys())
            assert ans["verdict"] in ("vulnerable", "clean")
            if ans["verdict"] == "vulnerable" and row["meta"]["source"] == "bizlogic_v3_curated":
                assert ans["missing_guard"]
                assert ans["sink"]
                vp = ans["verify_plan"]
                assert isinstance(vp, dict)
                assert vp["expected_invariant"] in VALID_INVARIANTS
                assert len(vp["steps"]) >= 2
            if ans["verdict"] == "clean":
                assert ans["verify_plan"] is None
            groups.add(row["meta"]["group_id"])
            all_langs.add(row["meta"]["language"])
            if ans["vuln_class"] != "none":
                all_classes.add(ans["vuln_class"])
        groups_by_split[split_file] = groups

    assert not (groups_by_split["pg588_v3_train.jsonl"] & groups_by_split["pg588_v3_val.jsonl"])
    assert not (groups_by_split["pg588_v3_train.jsonl"] & groups_by_split["pg588_v3_blind.jsonl"])
    assert not (groups_by_split["pg588_v3_val.jsonl"] & groups_by_split["pg588_v3_blind.jsonl"])
    assert {"javascript", "python", "java", "go"}.issubset(all_langs)
    assert {
        "idor_bola",
        "race_toctou",
        "workflow_bypass",
        "mass_assignment_client_trust",
        "price_coupon_arithmetic",
        "replay_authz_guard",
    }.issubset(all_classes)
