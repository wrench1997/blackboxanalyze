from __future__ import annotations

import json
from pathlib import Path

from research.website_hybrid_plan_execution_v1.whole_goal_value_selected_v34_2.training_contract_v1_3 import (
    STAGE,
    collect_verified_training_rows,
)


def test_v1_3_contract_uses_one_train_only_script_execution_effect():
    rows, counts, artifact_hashes, input_hashes = collect_verified_training_rows()

    assert counts["total_rows"] == 56
    assert counts["total_positive_rows"] == 14
    assert counts["total_negative_rows"] == 42
    assert counts["total_contextual_rows"] == 49
    assert counts["total_no_context_rows"] == 7
    assert {row["oracle_effect"] for row in rows} == {"bounded_dom_script_execution"}
    assert len(input_hashes) == 56
    assert "execution_train_oracle_report" in artifact_hashes
    assert "new_train_oracle_archive" not in artifact_hashes
    assert all(row["dataset"] in {"new_TRAIN", "retention_TRAIN"} for row in rows)


def test_v1_3_frozen_protocol_does_not_bind_mixed_split_archive():
    protocol = json.loads((STAGE / "protocol_v1_3.json").read_text(encoding="utf-8"))

    assert protocol["target_effect"] == "bounded_dom_script_execution"
    assert protocol["general_vulnerability_claim"] is False
    assert protocol["TEST_rows"] == 0
    assert protocol["EVAL_rows_read"] == 0
    assert len(protocol["training_rows"]) == 56
    assert all(row["dataset"] in {"new_TRAIN", "retention_TRAIN"} for row in protocol["training_rows"])
    assert all("value_selection_train_v26" not in source["path"] for source in protocol["source_files"])
