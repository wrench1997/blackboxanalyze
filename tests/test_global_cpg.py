import pytest
from pathlib import Path
from app.cpg_engine.ast_dataflow import ASTCPGBuilder, NodeType
from app.cpg_engine.global_cpg import ProjectCPGBuilder, GlobalCPGTaintEngine, GlobalLogicAuditor
from app.pg417_pipeline import BlackBoxSecurityAnalyzer


def test_ast_cpg_builder_full_syntax() -> None:
    code = """
import os
from services.wallet import WalletService

class AccountController:
    def __init__(self, service: WalletService):
        self.service = service

    async def handle_withdraw(self, req_id: str, amount: float):
        try:
            with db.transaction(isolation='SERIALIZABLE'):
                for i in range(1):
                    res = await self.service.withdraw(req_id, amount)
                    return res
        except Exception as e:
            return None
"""
    builder = ASTCPGBuilder(code, file_path="controllers/account.py")
    graph = builder.build()

    node_types = set(n.node_type for n in graph.nodes.values())
    assert NodeType.IMPORT_STMT in node_types
    assert NodeType.CLASS_DEF in node_types
    assert NodeType.FUNCTION_DEF in node_types
    assert NodeType.TRY_CONTEXT in node_types
    assert NodeType.LOCK_CONTEXT in node_types
    assert NodeType.LOOP_STMT in node_types
    assert len(graph.lock_nodes) == 1
    assert "WalletService" in graph.import_map


def test_project_cpg_builder_inter_procedural_call_edges() -> None:
    files = {
        "controllers/wallet_api.py": """
from services.wallet_service import WalletService

def handle_withdraw_request(user_input_id, amount):
    service = WalletService()
    return service.process_withdrawal(user_input_id, amount)
""",
        "services/wallet_service.py": """
from repos.account_repo import AccountRepo

class WalletService:
    def process_withdrawal(self, acc_id, amount):
        repo = AccountRepo()
        bal = repo.get_balance(acc_id)
        if bal < amount:
            raise ValueError("Insufficient")
        return repo.deduct_balance(acc_id, amount)
""",
        "repos/account_repo.py": """
class AccountRepo:
    def get_balance(self, acc_id):
        return db.query("SELECT balance FROM accounts WHERE id = ?", acc_id)

    def deduct_balance(self, acc_id, amount):
        return db.execute("UPDATE accounts SET balance = balance - ? WHERE id = ?", amount, acc_id)
""",
    }

    builder = ProjectCPGBuilder()
    global_graph = builder.build_from_files(files)

    assert len(global_graph.file_subgraphs) == 3
    assert len(global_graph.global_nodes) >= 15
    assert len(global_graph.call_edges) >= 2

    # Check taint analysis across 3 layers
    taint_engine = GlobalCPGTaintEngine(global_graph)
    taint_paths = taint_engine.run_global_analysis()
    assert len(taint_paths) >= 1

    # Check logic auditor (detects TOCTOU without transaction lock across files)
    auditor = GlobalLogicAuditor(global_graph)
    traces = auditor.audit_all_rules()
    assert any(t.rule_id == "SEC-LOGIC-003" for t in traces)


def test_project_cpg_clean_with_transaction_lock() -> None:
    files = {
        "controllers/wallet_api.py": """
def handle_transfer(req_id, amount):
    with db.transaction(isolation='SERIALIZABLE'):
        bal = db.get_balance(req_id)
        if bal < amount:
            raise ValueError("Insufficient")
        db.deduct(req_id, amount)
        return True
"""
    }
    builder = ProjectCPGBuilder()
    global_graph = builder.build_from_files(files)
    auditor = GlobalLogicAuditor(global_graph)
    traces = auditor.audit_all_rules()
    # Lock is present, so SEC-LOGIC-003 should not be triggered
    assert not any(t.rule_id == "SEC-LOGIC-003" for t in traces)


def test_pipeline_audit_multi_files() -> None:
    files = {
        "api/avatar.py": """
def get_user_avatar(file_path):
    resolved = os.path.realpath(file_path)
    if not resolved.startswith("/var/www/uploads/"):
        raise PermissionError("Access denied")
    return open(resolved, "rb").read()
"""
    }
    analyzer = BlackBoxSecurityAnalyzer()
    res = analyzer.audit_multi_files(files)
    assert res.total_files_analyzed == 1
    assert res.is_vulnerable is False
    assert res.vulnerabilities_found_count == 0
