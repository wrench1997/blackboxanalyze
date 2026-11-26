from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
EVAL = (
    ROOT
    / "research"
    / "website_hybrid_plan_execution_v1"
    / "overall_goal"
    / "independent_eval_v4"
)


def test_v4_1_protocol_only_uses_nested_frozen_file_inventory_without_scoring():
    protocol = json.loads((EVAL / "protocol_v4_1.json").read_text(encoding="utf-8"))
    parent = json.loads((EVAL / "protocol_v4.json").read_text(encoding="utf-8"))
    assert protocol["parent_protocol_sha256"] == parent["protocol_sha256"]
    assert protocol["threshold"] == parent["threshold"] == 0.5
    assert protocol["threshold_mutable"] is False
    assert protocol["case_count"] == parent["case_count"] == 48
    assert protocol["matched_pair_count"] == parent["matched_pair_count"] == 24
    assert protocol["parent_files_sha256"]["bind_score_models_v4.py"] == protocol[
        "superseded_parent_binding_script"
    ]["frozen_sha256"]

    run = subprocess.run(
        [sys.executable, str(EVAL / "evaluate_v4_1.py"), "--verify-protocol-only"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "BBA_GOAL_EVAL4_SCORE_V41": ""},
    )
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result["status"] == "passed"
    assert result["oracle_truth_parsed"] is False
    assert result["models_loaded"] is False
    assert result["model_forwards"] == 0
    assert result["optimizer_steps"] == 0
    assert result["writes_performed"] is False


def test_v4_1_score_outputs_are_still_unconsumed():
    for name in (
        "score_binding_v4_1.json",
        "consumed_EVAL_v4_1.json",
        "score_progress_v4_1.json",
        "first_EVAL_report_v4_1.json",
    ):
        assert not (EVAL / name).exists()
