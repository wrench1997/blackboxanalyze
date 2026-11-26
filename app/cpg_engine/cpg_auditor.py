"""Unified Code Property Graph (CPG) Vulnerability Auditor.

Orchestrates AST parsing, Control/Data Flow Graph generation, Taint Tracking,
and Logic Rule Verification to produce researcher-grade security audit reports.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.cpg_engine.ast_dataflow import ASTCPGBuilder, CPGGraph
from app.cpg_engine.logic_rules import LogicRuleMatcher, VulnerabilityFinding, VulnerabilitySeverity
from app.cpg_engine.taint_engine import CPGTaintEngine, TaintPath


@dataclass
class CodeAuditReport:
    target_name: str
    total_lines: int
    ast_nodes_count: int
    is_vulnerable: bool
    findings_count: int
    findings: List[Dict[str, Any]]
    taint_paths_count: int
    taint_paths_summary: List[Dict[str, Any]]
    remediation_summary: List[str]


class CPGAuditor:
    """Unified Whitebox Code Property Graph & Logic Vulnerability Auditor."""

    def __init__(self) -> None:
        pass

    def audit_code(self, source_code: str, target_name: str = "target_code") -> CodeAuditReport:
        # Step 1: Build CPG Graph (AST + CFG + DFG)
        builder = ASTCPGBuilder(source_code)
        graph = builder.build()

        # Step 2: Run Taint Analysis
        taint_engine = CPGTaintEngine(graph)
        taint_paths = taint_engine.run_analysis()

        # Step 3: Run Logic Rule Matcher
        rule_matcher = LogicRuleMatcher(graph)
        findings = rule_matcher.evaluate_all_rules()

        # Step 4: Compile Findings & Remediation
        formatted_findings = []
        for f in findings:
            formatted_findings.append({
                "rule_id": f.rule_id,
                "rule_name": f.rule_name,
                "severity": f.severity.value,
                "line_number": f.line_number,
                "vulnerable_statement": f.vulnerable_statement,
                "root_cause_explanation": f.root_cause_explanation,
                "attack_vector_example": f.attack_vector_example,
                "suggested_patch_diff": f.suggested_patch_diff,
            })

        formatted_taint = []
        for tp in taint_paths:
            if tp.is_vulnerable:
                formatted_taint.append({
                    "source_line": tp.source_node.line_num,
                    "source_code": tp.source_node.raw_code,
                    "sink_line": tp.sink_node.line_num,
                    "sink_code": tp.sink_node.raw_code,
                    "flaws": tp.flaw_reasons,
                })

        remediations = [f.suggested_patch_diff for f in findings]

        is_vuln = len(findings) > 0 or any(tp.is_vulnerable for tp in taint_paths)

        return CodeAuditReport(
            target_name=target_name,
            total_lines=len(source_code.splitlines()),
            ast_nodes_count=len(graph.nodes),
            is_vulnerable=is_vuln,
            findings_count=len(formatted_findings),
            findings=formatted_findings,
            taint_paths_count=len(formatted_taint),
            taint_paths_summary=formatted_taint,
            remediation_summary=remediations,
        )

    def audit_file(self, file_path: Path) -> CodeAuditReport:
        code = file_path.read_text(encoding="utf-8")
        return self.audit_code(code, target_name=file_path.name)
