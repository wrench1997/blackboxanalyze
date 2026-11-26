import json
from pathlib import Path

from app.research_ops import (
    FRONTEND_VISIBILITY_RULE_ID,
    build_research_ledger_projection,
    evaluate_frontend_visibility_contract,
)


def valid_contract():
    return {
        "contract_version": "ui-research-v1",
        "display_route": "/ops",
        "ledger_api": "/api/research/ledger",
        "projection": {"backend": "backend.project", "frontend": "frontend.render"},
        "stage_ids": ["source", "ast", "cfg", "dfg", "cpg", "memory", "decision"],
        "metric_keys": ["completed_runs", "expected_runs", "evidence_sha256", "status"],
        "progress_fields": ["completed_runs", "expected_runs"],
        "status_mapping": ["running", "recorded", "passed", "blocked", "blocked_frontend_visibility"],
        "architecture_graph": True,
        "evidence_hash": True,
        "refresh_seconds": 5,
        "privacy": {
            "raw_source": False,
            "raw_response": False,
            "raw_payload": False,
            "evaluator_answer": False,
            "credentials": False,
            "external_target": False,
        },
    }


def test_new_experiment_frontend_contract_passes():
    result = evaluate_frontend_visibility_contract(
        {"experiment_id": "PG-570-SPA", "frontend_contract_required": True, "frontend_contract": valid_contract()}
    )
    assert result["rule_id"] == FRONTEND_VISIBILITY_RULE_ID
    assert result["status"] == "passed"
    assert result["missing_fields"] == []
    assert result["violations"] == []


def test_missing_frontend_contract_is_hard_block_for_new_experiment():
    result = evaluate_frontend_visibility_contract(
        {"experiment_id": "PG-570-SPA", "frontend_contract_required": True}
    )
    assert result["status"] == "blocked_frontend_visibility"
    assert "frontend_contract" in result["missing_fields"]


def test_new_pg_experiment_is_blocked_even_without_opt_in_flag():
    result = evaluate_frontend_visibility_contract({"experiment_id": "PG-571-NEXT"})
    assert result["required"] is True
    assert result["status"] == "blocked_frontend_visibility"
    assert "frontend_contract" in result["missing_fields"]


def test_frontend_contract_rejects_raw_material_and_wrong_route():
    contract = valid_contract()
    contract["display_route"] = "/wrong"
    contract["privacy"]["raw_source"] = True
    result = evaluate_frontend_visibility_contract({"frontend_contract": contract})
    assert result["status"] == "blocked_frontend_visibility"
    assert "display_route" in result["violations"]
    assert "privacy.raw_source" in result["violations"]


def test_ledger_exposes_frontend_gate_and_architecture_node():
    ledger = build_research_ledger_projection()
    visibility = ledger["frontend_visibility"]
    assert visibility["rule_id"] == FRONTEND_VISIBILITY_RULE_ID
    assert visibility["required_for_new_experiments"] is True
    assert visibility["display_route"] == "/ops"
    assert visibility["ledger_api"] == "/api/research/ledger"
    node_ids = {node["id"] for node in ledger["architecture"]["nodes"]}
    assert "frontend-visibility" in node_ids


def test_latest_pg576_projection_exposes_representation_and_pending_model_nodes():
    ledger = build_research_ledger_projection()
    if ledger["latest"].get("experiment_id") != "PG-576-FCA":
        return
    nodes = ledger["architecture"]["nodes"]
    node_ids = {node["id"] for node in nodes}
    assert {"pg576-fact-completion", "pg576-fact-quality", "pg576-model-pending"} <= node_ids
    pending = next(node for node in nodes if node["id"] == "pg576-model-pending")
    assert pending["status"] == "blocked"


def test_policy_file_declares_same_frontend_gate():
    policy = json.loads(Path("research/improvement_rules.json").read_text(encoding="utf-8"))
    rule = policy["frontend_experiment_visibility_policy"]
    assert rule["rule_id"] == FRONTEND_VISIBILITY_RULE_ID
    assert rule["required_contract"]["display_route"] == "/ops"
    assert rule["required_contract"]["ledger_api"] == "/api/research/ledger"
    assert rule["enforcement"]["automatic_enforcement"]["minimum_pg_experiment_number"] == 570
    assert rule["enforcement"]["missing_or_invalid_contract_status"] == "blocked_frontend_visibility"
