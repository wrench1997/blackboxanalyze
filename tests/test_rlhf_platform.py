"""Automated tests for the BlackBoxAnalyze DPO & RLHF Annotation Platform."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import rlhf_platform


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    test_db = tmp_path / "rlhf_test.db"
    monkeypatch.setattr(rlhf_platform, "DEFAULT_DB_PATH", test_db)
    rlhf_platform.init_db(test_db)
    return TestClient(rlhf_platform.create_standalone_app())


def test_meta_and_frontend_routes(client: TestClient) -> None:
    resp = client.get("/api/rlhf/meta")
    assert resp.status_code == 200
    data = resp.json()
    assert set(data["task_types"].keys()) == {
        "audit_reasoning",
        "patch_synthesis",
        "payload_mutation",
        "agent_trajectory",
    }
    inv_ids = {item["id"] for item in data["invariants"]}
    assert "SEC-LOGIC-003" in inv_ids
    assert "SEC-FRAMEWORK-001" in inv_ids
    assert "SEC-FRAMEWORK-005" in inv_ids
    assert len(data["reward_dimensions"]) == 4

    html_resp = client.get("/rlhf")
    assert html_resp.status_code == 200
    assert "BlackBoxAnalyze" in html_resp.text

    js_resp = client.get("/rlhf/assets/app.js")
    assert js_resp.status_code == 200


def test_seed_import_and_filtering(client: TestClient) -> None:
    imp = client.post("/api/rlhf/import/project-seeds?include_research=false")
    assert imp.status_code == 200
    assert imp.json()["inserted"] == 4

    # Re-importing should skip duplicates
    imp2 = client.post("/api/rlhf/import/project-seeds?include_research=false")
    assert imp2.status_code == 200
    assert imp2.json()["inserted"] == 0
    assert imp2.json()["skipped"] == 4

    # Filter by task_type
    patch_tasks = client.get("/api/rlhf/tasks?task_type=patch_synthesis").json()
    assert patch_tasks["total"] == 1
    assert patch_tasks["tasks"][0]["rule_id"] == "SEC-FRAMEWORK-001"


def test_full_dpo_rlhf_annotation_and_export_flow(client: TestClient) -> None:
    create_resp = client.post(
        "/api/rlhf/tasks",
        json={
            "task_id": "test-toctou-1",
            "task_type": "audit_reasoning",
            "title": "Test GORM TOCTOU",
            "rule_id": "SEC-FRAMEWORK-005",
            "language": "go",
            "prompt": "Audit this Go handler",
            "context_code": "db.Where(...).First(&acc)",
            "response_a": "Missing FOR UPDATE lock (SEC-FRAMEWORK-005).",
            "response_b": "Looks completely safe.",
            "model_a": "PG417-AAR",
            "model_b": "Baseline-LLM",
        },
    )
    assert create_resp.status_code == 200

    ann_resp = client.post(
        "/api/rlhf/tasks/test-toctou-1/annotate",
        json={
            "annotator": "qa-auditor",
            "mode": "dpo_rlhf",
            "preference": "A_BETTER",
            "margin": 3,
            "reward_a": 4.75,
            "reward_b": 1.25,
            "dimensions": {
                "A": {"factual_grounding": 5, "security_accuracy": 5, "completeness": 4, "safety_compliance": 5},
                "B": {"factual_grounding": 1, "security_accuracy": 1, "completeness": 1, "safety_compliance": 2},
            },
            "verified_rule_id": "SEC-FRAMEWORK-005",
            "critique": "A accurately cites SEC-FRAMEWORK-005.",
            "hallucination_flag": False,
        },
    )
    assert ann_resp.status_code == 200
    ann_data = ann_resp.json()
    assert ann_data["status"] == "annotated"
    assert len(ann_data["record_sha256"]) == 64

    # Export DPO
    dpo = client.get("/api/rlhf/export?format=dpo").json()
    assert dpo["count"] == 1
    assert dpo["preview"][0]["chosen"] == "Missing FOR UPDATE lock (SEC-FRAMEWORK-005)."
    assert dpo["preview"][0]["rejected"] == "Looks completely safe."
    assert dpo["preview"][0]["margin"] == 3

    # Export RLHF Reward (produces 2 rows: A and B)
    rlhf = client.get("/api/rlhf/export?format=rlhf_reward").json()
    assert rlhf["count"] == 2
    rewards = {r["side"]: r["reward"] for r in rlhf["preview"]}
    assert rewards == {"A": 4.75, "B": 1.25}

    # Export SFT download
    sft_dl = client.get("/api/rlhf/export?format=sft&download=1")
    assert sft_dl.status_code == 200
    assert "X-Dataset-SHA256" in sft_dl.headers
    sft_row = json.loads(sft_dl.text.strip())
    assert sft_row["messages"][0]["role"] == "system"
    assert sft_row["messages"][-1]["content"] == "Missing FOR UPDATE lock (SEC-FRAMEWORK-005)."

    # Stats check
    stats = client.get("/api/rlhf/stats").json()
    assert stats["annotated_tasks"] == 1
    assert stats["model_leaderboard"]["PG417-AAR"]["wins"] == 1
    assert stats["model_leaderboard"]["Baseline-LLM"]["losses"] == 1


def test_jsonl_import(client: TestClient) -> None:
    jsonl = "\n".join([
        json.dumps({"prompt": "P1", "response_a": "A1", "response_b": "B1", "rule_id": "SEC-LOGIC-001"}),
        json.dumps({"prompt": "P2", "chosen": "C2", "rejected": "R2", "task_type": "payload_mutation"}),
    ])
    resp = client.post("/api/rlhf/import/jsonl", json={"content": jsonl})
    assert resp.status_code == 200
    assert resp.json()["inserted"] == 2


def test_main_app_mount() -> None:
    pytest.importorskip("tree_sitter_javascript")
    from app.main import app as main_app

    main_client = TestClient(main_app)
    assert main_client.get("/api/rlhf/meta").status_code == 200
    assert main_client.get("/rlhf").status_code == 200


def test_posttrain_verifier_qa_iaa_dedup_and_parquet(client: TestClient) -> None:
    # 1. Create a patch_synthesis task with valid vs broken Python AST + explicit split & messages
    client.post(
        "/api/rlhf/tasks",
        json={
            "task_id": "pt-patch-1",
            "task_type": "patch_synthesis",
            "title": "Python AST Verifier & Multi-turn Test",
            "rule_id": "SEC-LOGIC-005",
            "language": "python",
            "split": "train",
            "messages": [
                {"role": "user", "content": "Inspect withdraw(amount)"},
                {"role": "assistant", "content": "Calling ucpg_check..."},
            ],
            "prompt": "Fix negative amount bypass",
            "response_a": "```python\ndef withdraw(amount):\n    if amount <= 0:\n        raise ValueError('must > 0')\n```",
            "response_b": "```python\ndef withdraw(amount:\n    pass\n```",
            "model_a": "Neural-MCTS",
            "model_b": "Broken-LLM",
        },
    )

    # Verify RLVR endpoint
    ver = client.post("/api/rlhf/tasks/pt-patch-1/verify")
    assert ver.status_code == 200
    vdata = ver.json()
    assert vdata["A"]["passed"] is True
    assert vdata["B"]["passed"] is False

    # 2. Submit two annotations from different annotators with disagreement (tests IAA + dedup)
    client.post(
        "/api/rlhf/tasks/pt-patch-1/annotate",
        json={"annotator": "alice", "preference": "B_BETTER", "margin": 1, "reward_a": 2.0, "reward_b": 4.0},
    )
    client.post(
        "/api/rlhf/tasks/pt-patch-1/annotate",
        json={"annotator": "bob", "preference": "A_BETTER", "margin": 3, "reward_a": 5.0, "reward_b": 1.0},
    )

    # IAA should report 1 disagreement
    iaa = client.get("/api/rlhf/iaa").json()
    assert iaa["multi_annotated_tasks"] == 1
    assert len(iaa["disagreements"]) == 1

    # Export DPO should deduplicate to latest annotation (bob -> A_BETTER, margin=3)
    dpo = client.get("/api/rlhf/export?format=dpo&split=train&min_margin=2").json()
    assert dpo["count"] == 1
    assert dpo["preview"][0]["preference"] == "A_BETTER"
    assert dpo["qa"]["total_pairs"] == 1

    # LLaMA-Factory DPO format + dataset_info
    lf = client.get("/api/rlhf/export?format=llamafactory_dpo").json()
    assert lf["count"] == 1
    assert "blackboxanalyze_llamafactory_dpo" in lf["llamafactory_dataset_info"]
    assert lf["preview"][0]["chosen_msg"]["from"] == "gpt"

    # Multi-turn SFT export includes system prompt + base messages + assistant
    sft = client.get("/api/rlhf/export?format=sft").json()
    assert len(sft["preview"][0]["messages"]) == 4

    # Parquet export starts with PAR1 magic bytes
    pq_resp = client.get("/api/rlhf/export?format=dpo&file_format=parquet&download=1")
    assert pq_resp.status_code == 200
    assert pq_resp.content[:4] == b"PAR1"

    # QA endpoint
    qa = client.get("/api/rlhf/qa").json()
    assert qa["split_counts"]["train"] == 1

    # Dataset snapshot versioning
    snap = client.post(
        "/api/rlhf/snapshots",
        json={"name": "v1.0-dpo-test", "format": "dpo", "split": "train", "min_margin": 2},
    )
    assert snap.status_code == 200
    assert snap.json()["record_count"] == 1
    snaps = client.get("/api/rlhf/snapshots").json()
    assert len(snaps["snapshots"]) == 1
    assert snaps["snapshots"][0]["name"] == "v1.0-dpo-test"

    # Qwen3-8B distillation SFT export with <think> & bundle export
    q3_sft = client.get("/api/rlhf/export?format=qwen3_distill_sft").json()
    assert q3_sft["count"] == 1

    bundle = client.post(
        "/api/rlhf/distill/export-bundle",
        json={"bundle_name": "pytest_qwen3_distill", "min_margin": 1, "include_think": True},
    )
    assert bundle.status_code == 200
    bdata = bundle.json()
    assert bdata["manifest"]["counts"]["train_sft"] == 1
    out_dir = Path(bdata["output_dir"])
    assert (out_dir / "qwen3_8_27b_lora_sft.yaml").exists()
    assert (out_dir / "qwen3_8_27b_lora_dpo.yaml").exists()
    assert (out_dir / "dataset_info.json").exists()


def test_sft_quality_gate_blocks_hallucination_low_reward_and_broken_ast(client: TestClient) -> None:
    # 1. Hallucinated output without gold_override -> blocked from SFT
    client.post(
        "/api/rlhf/tasks",
        json={
            "task_id": "gate-hallu",
            "task_type": "audit_reasoning",
            "title": "Hallucination Gate",
            "rule_id": "SEC-LOGIC-003",
            "prompt": "Check",
            "response_a": "Fabricated line 999.",
            "response_b": "Safe.",
        },
    )
    client.post(
        "/api/rlhf/tasks/gate-hallu/annotate",
        json={"preference": "A_BETTER", "reward_a": 4.5, "reward_b": 2.0, "hallucination_flag": True},
    )

    # 2. Low reward (< 3.5) -> blocked from SFT
    client.post(
        "/api/rlhf/tasks",
        json={
            "task_id": "gate-low",
            "task_type": "audit_reasoning",
            "title": "Low Reward Gate",
            "rule_id": "SEC-LOGIC-003",
            "prompt": "Check",
            "response_a": "Weak answer that barely passes.",
            "response_b": "Bad.",
        },
    )
    client.post(
        "/api/rlhf/tasks/gate-low/annotate",
        json={"preference": "A_BETTER", "reward_a": 2.5, "reward_b": 1.0},
    )

    # 3. Broken Python AST chosen -> blocked by RLVR verifier gate
    client.post(
        "/api/rlhf/tasks",
        json={
            "task_id": "gate-ast",
            "task_type": "patch_synthesis",
            "title": "Broken AST Gate",
            "rule_id": "SEC-LOGIC-005",
            "language": "python",
            "prompt": "Fix",
            "response_a": "```python\ndef broken(:\n    pass\n```",
            "response_b": "Bad.",
        },
    )
    client.post(
        "/api/rlhf/tasks/gate-ast/annotate",
        json={"preference": "A_BETTER", "reward_a": 4.8, "reward_b": 1.0},
    )

    sft_res = client.get("/api/rlhf/export?format=qwen3_distill_sft").json()
    assert sft_res["count"] == 0
    stats = sft_res["sft_gate_stats"]
    assert stats["filtered_hallucination"] == 1
    assert stats["filtered_low_reward"] == 1
    assert stats["filtered_verifier_failed"] == 1


def test_project_skill_execution_and_trajectory_attachment(client: TestClient) -> None:
    tools_resp = client.get("/api/rlhf/tools")
    assert tools_resp.status_code == 200
    names = {s["name"] for s in tools_resp.json()["skills"]}
    assert "deep_cpg_symbolic_audit" in names
    assert "mcts_ast_remediate" in names

    client.post(
        "/api/rlhf/tasks",
        json={
            "task_id": "skill-task-1",
            "task_type": "agent_trajectory",
            "title": "Skill Execution Trajectory Test",
            "rule_id": "SEC-FRAMEWORK-005",
            "language": "go",
            "prompt": "Audit GORM handler",
            "context_code": "db.Where(...).First(&acc)",
            "response_a": "Missing FOR UPDATE lock (SEC-FRAMEWORK-005).",
            "response_b": "Safe.",
        },
    )

    exec_resp = client.post(
        "/api/rlhf/tools/execute",
        json={"task_id": "skill-task-1", "tool_name": "deep_cpg_symbolic_audit", "attach_to_trajectory": True},
    )
    assert exec_resp.status_code == 200
    assert exec_resp.json()["ok"] is True

    detail = client.get("/api/rlhf/tasks/skill-task-1").json()
    msgs = detail["task"]["messages"]
    assert len(msgs) == 3  # user -> assistant(tool_call) -> tool(observation)
    assert "deep_cpg_symbolic_audit" in msgs[1]["content"]
