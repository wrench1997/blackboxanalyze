import pytest
from app.cpg_engine.universal_cpg import (
    SupportedLanguage,
    UniversalCPGBuilder,
    UniversalLogicAuditor,
    detect_language,
)
from app.cpg_engine.ast_dataflow import NodeType
from app.pg417_pipeline import BlackBoxSecurityAnalyzer


def test_language_detection() -> None:
    assert detect_language("handler.go") == SupportedLanguage.GO
    assert detect_language("AccountService.java") == SupportedLanguage.JAVA
    assert detect_language("server.ts") == SupportedLanguage.TYPESCRIPT
    assert detect_language("app.py") == SupportedLanguage.PYTHON


def test_universal_cpg_go_parsing_and_toctou_audit() -> None:
    # Go vulnerable code: balance check and deduction without tx/mutex
    go_code = """
package main

import (
    "database/sql"
    "errors"
)

func WithdrawBalance(db *sql.DB, accID string, amount float64) error {
    var bal float64
    err := db.QueryRow("SELECT balance FROM accounts WHERE id = ?", accID).Scan(&bal)
    if err != nil {
        return err
    }
    if bal < amount {
        return errors.New("insufficient")
    }
    _, err = db.Exec("UPDATE accounts SET balance = balance - ? WHERE id = ?", amount, accID)
    return err
}
"""
    builder = UniversalCPGBuilder(go_code, file_path="wallet.go", language=SupportedLanguage.GO)
    graph = builder.build()

    assert len(graph.nodes) >= 5
    assert any(n.node_type == NodeType.FUNCTION_DEF for n in graph.nodes.values())
    assert any(n.node_type == NodeType.GUARD_COND for n in graph.nodes.values())

    findings = UniversalLogicAuditor.audit(graph)
    assert any(f.rule_id == "SEC-LOGIC-003" for f in findings)


def test_universal_cpg_java_parsing_and_audit() -> None:
    # Java vulnerable code: path traversal prefix check without toRealPath()
    java_code = """
package com.example.service;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;

public class FileService {
    public byte[] serveUserFile(String userInputPath) throws IOException {
        if (!userInputPath.startsWith("/var/data/uploads/")) {
            throw new SecurityException("Invalid path");
        }
        File f = new File(userInputPath);
        FileInputStream fis = new FileInputStream(f);
        return fis.readAllBytes();
    }
}
"""
    builder = UniversalCPGBuilder(java_code, file_path="FileService.java", language=SupportedLanguage.JAVA)
    graph = builder.build()

    assert len(graph.nodes) >= 5
    assert any(n.node_type == NodeType.FUNCTION_DEF for n in graph.nodes.values())

    findings = UniversalLogicAuditor.audit(graph)
    assert any(f.rule_id == "SEC-LOGIC-002" for f in findings)


def test_universal_cpg_typescript_parsing_and_audit() -> None:
    # TypeScript code: URL decode after replace desync
    ts_code = """
import { Request, Response } from 'express';

export function handleInput(req: Request, res: Response) {
    let raw = req.query.text as string;
    let filtered = raw.replace(/<script>/gi, "");
    let decoded = decodeURIComponent(filtered);
    res.send(decoded);
}
"""
    builder = UniversalCPGBuilder(ts_code, file_path="router.ts", language=SupportedLanguage.TYPESCRIPT)
    graph = builder.build()

    assert len(graph.nodes) >= 3
    findings = UniversalLogicAuditor.audit(graph)
    assert any(f.rule_id == "SEC-LOGIC-001" for f in findings)


def test_mixed_multilanguage_project_audit() -> None:
    # Mixed microservice repo: Go backend + Java payment + Python AI
    files = {
        "services/auth.go": """
package auth

func VerifyToken(token string) bool {
    return token == "secret"
}
""",
        "services/payment.java": """
package payment;

public class PaymentService {
    public void process(String id, double amount) {
        db.deduct(id, amount);
    }
}
""",
        "services/report.py": """
import os

def read_report(doc_path: str):
    resolved = os.path.realpath(doc_path)
    if not resolved.startswith("/var/reports/"):
        raise ValueError("Invalid")
    return open(resolved, "r").read()
""",
    }

    analyzer = BlackBoxSecurityAnalyzer()
    res = analyzer.audit_multi_files(files)
    assert res.total_files_analyzed == 3
    assert res.total_nodes_compiled >= 6


def test_clean_code_no_false_positives() -> None:
    # 1. Clean TypeScript: Decode FIRST, then Sanitize -> SEC-LOGIC-001 must NOT trigger
    clean_ts = """
import { Request, Response } from 'express';

export function handleInputClean(req: Request, res: Response) {
    let raw = req.query.text as string;
    let decoded = decodeURIComponent(raw);
    let sanitized = decoded.replace(/<script>/gi, "");
    res.send(sanitized);
}
"""
    g_ts = UniversalCPGBuilder(clean_ts, "clean.ts", SupportedLanguage.TYPESCRIPT).build()
    findings_ts = UniversalLogicAuditor.audit(g_ts)
    assert not any(f.rule_id == "SEC-LOGIC-001" for f in findings_ts)

    # 2. Clean Go: Balance deduction inside tx.Begin() -> SEC-LOGIC-003 must NOT trigger
    clean_go = """
package main

import "database/sql"

func WithdrawSafe(db *sql.DB, accID string, amount float64) error {
    tx, err := db.Begin()
    if err != nil {
        return err
    }
    var bal float64
    if bal < amount {
        tx.Rollback()
        return nil
    }
    _, err = tx.Exec("UPDATE accounts SET balance = balance - ?", amount)
    return tx.Commit()
}
"""
    g_go = UniversalCPGBuilder(clean_go, "wallet_safe.go", SupportedLanguage.GO).build()
    findings_go = UniversalLogicAuditor.audit(g_go)
    assert not any(f.rule_id == "SEC-LOGIC-003" for f in findings_go)

    # 3. Clean Java: Path traversal with toRealPath() -> SEC-LOGIC-002 must NOT trigger
    clean_java = """
package com.example;

import java.io.File;
import java.io.FileInputStream;
import java.nio.file.Paths;

public class SafeFileService {
    public byte[] readFile(String userPath) throws Exception {
        String canonical = Paths.get(userPath).toRealPath().toString();
        if (!canonical.startsWith("/var/data/uploads/")) {
            throw new SecurityException("Forbidden");
        }
        File f = new File(canonical);
        return new FileInputStream(f).readAllBytes();
    }
}
"""
    g_java = UniversalCPGBuilder(clean_java, "SafeFile.java", SupportedLanguage.JAVA).build()
    findings_java = UniversalLogicAuditor.audit(g_java)
    assert not any(f.rule_id == "SEC-LOGIC-002" for f in findings_java)


def test_comment_noise_isolation_and_dfg_chain() -> None:
    # Code contains comment mentioning "tx.begin" or "@Transactional", but code itself has NO lock
    code_with_comment = """
package main

import "database/sql"

// TODO: tx.begin is needed here!
// Note: with db.transaction or mu.lock should be added in next release
func UnsafeWithdrawWithLockComment(db *sql.DB, accID string, amount float64) error {
    var bal float64
    if bal < amount {
        return nil
    }
    _, err := db.Exec("UPDATE accounts SET balance = balance - ?", amount)
    return err
}
"""
    g = UniversalCPGBuilder(code_with_comment, "wallet_comment.go", SupportedLanguage.GO).build()
    findings = UniversalLogicAuditor.audit(g)
    # The comment mentioning "tx.begin" MUST NOT fool the auditor — it must still report SEC-LOGIC-003!
    assert any(f.rule_id == "SEC-LOGIC-003" for f in findings)

    # Verify DFG Def-Use edges: 'bal' defined at line 9 is used at line 10
    guard_node = next(n for n in g.nodes.values() if n.node_type == NodeType.GUARD_COND)
    def_nodes = [nid for nid, n in g.nodes.items() if "bal" in n.var_defs]
    if def_nodes:
        assert any(d in guard_node.dfg_sources for d in def_nodes)


