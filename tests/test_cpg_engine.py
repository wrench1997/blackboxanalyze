"""Unit & Integration tests for Code Property Graph (CPG) & Live Security Verifier."""

from __future__ import annotations

from pathlib import Path
import pytest

from app.cpg_engine.ast_dataflow import ASTCPGBuilder, NodeType
from app.cpg_engine.cpg_auditor import CPGAuditor
from app.cpg_engine.logic_rules import LogicRuleMatcher, VulnerabilitySeverity
from app.cpg_engine.taint_engine import CPGTaintEngine, TaintStatus
from app.live_security_verifier import LiveSecurityVerifier


def test_cpg_builder_ast_nodes():
    code = """
def process_order(user_id, amount):
    if amount < 0:
        raise ValueError("Invalid amount")
    account = db.fetch_account(user_id)
    account.balance += amount
    db.save_account(account)
    return account.balance
"""
    builder = ASTCPGBuilder(code)
    graph = builder.build()

    assert len(graph.nodes) >= 5
    assert graph.entry_node_id is not None
    assert "process_order" in graph.function_nodes
    assert len(graph.guard_nodes) >= 1
    assert len(graph.sink_nodes) >= 1


def test_taint_engine_propagation():
    code = """
def update_role(raw_input):
    clean_val = re.sub(r"admin", "", raw_input)
    return db.assign_role(clean_val)
"""
    builder = ASTCPGBuilder(code)
    graph = builder.build()
    taint_engine = CPGTaintEngine(graph)
    paths = taint_engine.run_analysis()

    assert len(paths) >= 1
    vuln_paths = [p for p in paths if p.is_vulnerable]
    assert len(vuln_paths) >= 1
    assert any("naive" in f.lower() or "tainted" in f.lower() for f in vuln_paths[0].flaw_reasons)


def test_logic_rules_decoding_desync():
    code = """
def handle_request(raw_param):
    if "admin" in raw_param:
        raise SecurityError("Blocked")
    decoded = urllib.parse.unquote(raw_param)
    return db.execute_operation(decoded)
"""
    auditor = CPGAuditor()
    report = auditor.audit_code(code, target_name="decoding_desync_test")

    assert report.is_vulnerable is True
    assert report.findings_count >= 1
    rule_ids = [f["rule_id"] for f in report.findings]
    assert "SEC-LOGIC-001" in rule_ids


def test_logic_rules_clean_whitelist_not_flagged():
    code = """
def handle_request(raw_param):
    decoded = urllib.parse.unquote(raw_param)
    if not re.fullmatch(r"^[a-zA-Z0-9_-]+$", decoded):
        raise ValueError("Invalid decoded parameter format")
    return db.execute_operation(decoded)
"""
    auditor = CPGAuditor()
    report = auditor.audit_code(code, target_name="clean_whitelist_test")

    # Clean code should not have SEC-LOGIC-001 finding
    rule_ids = [f["rule_id"] for f in report.findings]
    assert "SEC-LOGIC-001" not in rule_ids


def test_live_security_verifier_execution():
    verifier = LiveSecurityVerifier(port=8098)
    report = verifier.run_full_evaluation()

    assert report["schema_version"] == "live-security-audit-v1"
    assert report["blackbox_live_http_verification"]["total_probes"] >= 5
    assert report["blackbox_live_http_verification"]["verified_vulnerabilities"] >= 4
    assert report["whitebox_cpg_code_audit"]["total_findings"] >= 1
