"""Framework-Level Transaction & Concurrency Semantic Analyzers for Spring Boot & Gin/GORM.

Provides deep structural and AST-level detection for:
1. Spring Boot:
   - SEC-FRAMEWORK-001: @Transactional Self-Invocation Proxy Bypass (同类自调用代理失效)
   - SEC-FRAMEWORK-002: @Transactional Missing Pessimistic Lock in TOCTOU (缺少行级锁)
2. Gin & GORM (Go):
   - SEC-FRAMEWORK-004: GORM Transaction Global Handle Leak (事务内误用全局 db 句柄)
   - SEC-FRAMEWORK-005: GORM Missing Row Locking Clause (缺少 clause.Locking 排他锁)
   - SEC-FRAMEWORK-006: Gin Handler Concurrent State Mutation without Mutex (Gin 路由缺乏并发隔离)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType
from app.cpg_engine.logic_rules import VulnerabilityFinding, VulnerabilitySeverity


def _extract_balanced_block(text: str, start_pos: int) -> str:
    """Extracts a balanced curly-brace block starting from start_pos."""
    brace_count = 0
    started = False
    for idx in range(start_pos, len(text)):
        ch = text[idx]
        if ch == '{':
            brace_count += 1
            started = True
        elif ch == '}':
            brace_count -= 1
            if started and brace_count == 0:
                return text[start_pos:idx + 1]
    return text[start_pos:]


# ── Spring Boot Semantic Analyzer ─────────────────────────────────────────────

class SpringSemanticAnalyzer:
    """Performs deep semantic AST & CPG analysis on Java Spring Boot code."""

    @classmethod
    def audit_spring_semantics(cls, graph: CPGGraph) -> List[VulnerabilityFinding]:
        findings: List[VulnerabilityFinding] = []
        raw_code = graph.raw_source_code
        nodes = list(graph.nodes.values())

        is_spring = any(
            ann in raw_code
            for ann in ("@Transactional", "@Service", "@Controller", "@RestController", "@Repository", "@Autowired", "org.springframework")
        )
        if not is_spring:
            return findings

        # ── 1. SEC-FRAMEWORK-001: @Transactional Self-Invocation Proxy Bypass
        # Extract method definitions with exact line numbers and scope blocks
        method_tx_map: Dict[str, bool] = {}
        method_lines: Dict[str, int] = {}
        method_bodies: Dict[str, str] = {}

        lines = raw_code.split("\n")
        has_tx_above = False

        for idx, line in enumerate(lines, start=1):
            line_str = line.strip()
            if line_str.startswith("@Transactional"):
                has_tx_above = True
            elif ("public " in line_str or "protected " in line_str or "private " in line_str) and "(" in line_str and ")" in line_str and not line_str.endswith(";"):
                match = re.search(r"(?:public|protected|private)\s+(?:[\w<>\[\]]+)\s+(\w+)\s*\(", line_str)
                if match:
                    m_name = match.group(1)
                    method_tx_map[m_name] = has_tx_above
                    method_lines[m_name] = idx
                    # Calculate character offset for balanced body extraction
                    char_offset = sum(len(l) + 1 for l in lines[:idx - 1])
                    method_bodies[m_name] = _extract_balanced_block(raw_code, char_offset)
                    has_tx_above = False
            elif line_str and not line_str.startswith("@") and not line_str.startswith("//"):
                has_tx_above = False

        for caller_method, caller_has_tx in method_tx_map.items():
            if not caller_has_tx:
                caller_body = method_bodies.get(caller_method, "")
                for callee_method, callee_has_tx in method_tx_map.items():
                    if callee_has_tx and caller_method != callee_method:
                        call_pattern = rf"(?:this\.)?{re.escape(callee_method)}\s*\("
                        # Scope-isolated check: search ONLY within caller method body
                        if re.search(call_pattern, caller_body):
                            findings.append(
                                VulnerabilityFinding(
                                    rule_id="SEC-FRAMEWORK-001",
                                    rule_name="Spring @Transactional Self-Invocation Proxy Bypass",
                                    severity=VulnerabilitySeverity.HIGH,
                                    line_number=method_lines.get(caller_method, 1),
                                    vulnerable_statement=f"this.{callee_method}() in {caller_method}()",
                                    root_cause_explanation=(
                                        f"Method '{caller_method}' invokes '@Transactional' method '{callee_method}' internally via 'this': "
                                        "Spring AOP dynamic proxies only intercept calls made through the injected bean proxy, "
                                        "bypassing transaction demarcation for internal calls."
                                    ),
                                    attack_vector_example=f"{caller_method}() -> this.{callee_method}() [Transaction bypassed]",
                                    suggested_patch_diff="Inject self-proxy bean (@Autowired private SelfService self;) or extract method into a separate Service.",
                                )
                            )
                            break

        # ── 2. SEC-FRAMEWORK-002: @Transactional Missing Pessimistic Lock in High-Concurrency TOCTOU
        has_tx = "@Transactional" in raw_code
        has_financial_or_inventory = bool(re.search(r"(balance|stock|quota|amount|fund|credit|wallet|inventory|acc)", raw_code, re.IGNORECASE))
        has_condition_check = any(n.node_type == NodeType.GUARD_COND for n in nodes) or "if (" in raw_code or "if(" in raw_code
        has_mutation_call = any(
            any(w in n.raw_code.lower() for w in ("save", "update", "deduct", "withdraw", "setbalance", "setstock", "-=", "- amount"))
            for n in nodes
        ) or bool(re.search(r"\.(?:save|update|deduct|withdraw|setBalance|setStock)\b", raw_code))

        has_pessimistic_lock = any(
            w in raw_code.lower()
            for w in ("@lock", "pessimistic_write", "for update", "findbyidforupdate", "pessimistic_read", "lockmodetype")
        )

        if has_tx and has_financial_or_inventory and has_condition_check and has_mutation_call and not has_pessimistic_lock:
            findings.append(
                VulnerabilityFinding(
                    rule_id="SEC-FRAMEWORK-002",
                    rule_name="Spring @Transactional Missing Pessimistic Write Lock (TOCTOU)",
                    severity=VulnerabilitySeverity.CRITICAL,
                    line_number=1,
                    vulnerable_statement="@Transactional",
                    root_cause_explanation=(
                        "Method is marked @Transactional but performs Read-Check-Modify on shared financial/inventory state "
                        "without Pessimistic Locking (@Lock(LockModeType.PESSIMISTIC_WRITE) or 'FOR UPDATE'): "
                        "Default READ_COMMITTED isolation allows concurrent transactions to race and cause double-spend / oversell."
                    ),
                    attack_vector_example="Concurrent HTTP requests simultaneously read uncommitted balance before either commits.",
                    suggested_patch_diff="Use repository.findByIdForUpdate(id) with @Lock(LockModeType.PESSIMISTIC_WRITE) or SELECT ... FOR UPDATE.",
                )
            )

        # ── 3. SEC-FRAMEWORK-003: Non-Public Method @Transactional Pitfall
        has_tx_flag = False
        for idx, line in enumerate(lines, start=1):
            line_str = line.strip()
            if line_str.startswith("@Transactional"):
                has_tx_flag = True
            elif ("private " in line_str or "protected " in line_str) and "(" in line_str and ")" in line_str and not line_str.endswith(";"):
                if has_tx_flag:
                    match = re.search(r"(?:protected|private)\s+(?:[\w<>\[\]]+)\s+(\w+)\s*\(", line_str)
                    m_name = match.group(1) if match else "method"
                    findings.append(
                        VulnerabilityFinding(
                            rule_id="SEC-FRAMEWORK-003",
                            rule_name="Spring @Transactional on Non-Public Method",
                            severity=VulnerabilitySeverity.HIGH,
                            line_number=idx,
                            vulnerable_statement=line_str,
                            root_cause_explanation=(
                                f"Non-public method '{m_name}' is annotated with @Transactional: "
                                "Spring AOP CGLIB/JDK dynamic proxies ignore @Transactional annotations on private/protected methods, "
                                "rendering transaction demarcation completely ineffective."
                            ),
                            attack_vector_example=f"private {m_name}() [Transaction not started on invocation]",
                            suggested_patch_diff=f"Change method visibility to 'public {m_name}()' or configure AspectJ compile-time weaving.",
                        )
                    )
                has_tx_flag = False
            elif line_str and not line_str.startswith("@") and not line_str.startswith("//"):
                has_tx_flag = False

        return findings


# ── Gin & GORM (Go) Semantic Analyzer ─────────────────────────────────────────

class GinGormSemanticAnalyzer:
    """Performs deep semantic AST & CPG analysis on Go Gin & GORM code."""

    @classmethod
    def audit_gin_gorm_semantics(cls, graph: CPGGraph) -> List[VulnerabilityFinding]:
        findings: List[VulnerabilityFinding] = []
        raw_code = graph.raw_source_code
        nodes = list(graph.nodes.values())

        is_gorm = "gorm" in raw_code or "*gorm.DB" in raw_code or "db.Transaction" in raw_code or "db.Where" in raw_code
        is_gin = "gin" in raw_code or "c.JSON" in raw_code or "c.PostForm" in raw_code or "c.ShouldBindJSON" in raw_code or "c.Query" in raw_code

        if not (is_gorm or is_gin):
            return findings

        # ── 1. SEC-FRAMEWORK-004: GORM Transaction Global Handle Leak
        tx_closure_match = re.search(r"db\.Transaction\s*\(\s*func\s*\(\s*(\w+)\s+\*gorm\.DB\s*\)", raw_code)
        if tx_closure_match:
            tx_var_name = tx_closure_match.group(1)  # e.g. "tx"
            closure_start = tx_closure_match.end()
            # Scope-isolated closure text using balanced brace matching
            closure_text = _extract_balanced_block(raw_code, closure_start)
            leaked_db_calls = re.findall(r"\b(db\.(?:Create|Save|Update|Updates|Delete|Exec|First|Where|Find))\b", closure_text)
            if leaked_db_calls:
                # Find line number of the closure
                lines_before = raw_code[:tx_closure_match.start()].count("\n") + 1
                findings.append(
                    VulnerabilityFinding(
                        rule_id="SEC-FRAMEWORK-004",
                        rule_name="GORM Transaction Global DB Handle Leak",
                        severity=VulnerabilitySeverity.HIGH,
                        line_number=lines_before,
                        vulnerable_statement=leaked_db_calls[0],
                        root_cause_explanation=(
                            f"Inside GORM db.Transaction(func({tx_var_name} *gorm.DB)...), operations were executed on the global 'db' handle "
                            f"instead of the transactional context '{tx_var_name}': operations escape the transaction boundary and cannot be rolled back."
                        ),
                        attack_vector_example=f"db.Transaction(func(tx *gorm.DB) {{ db.Save(&order) }}) -> Save escapes tx isolation",
                        suggested_patch_diff=f"Replace all global 'db.' calls inside transaction callback with '{tx_var_name}.'",
                    )
                )

        # ── 2. SEC-FRAMEWORK-005: GORM Missing Row Locking Clause in TOCTOU
        has_gorm_query = bool(re.search(r"(?:db|tx)\.(?:First|Where|Find|Take)\b", raw_code))
        has_gorm_update = bool(re.search(r"(?:db|tx)\.(?:Save|Update|Updates|Exec)\b|Balance\s*[-+]=", raw_code))
        has_gorm_lock = "clause.Locking" in raw_code or "Strength: \"UPDATE\"" in raw_code or "Strength: 'UPDATE'" in raw_code or "FOR UPDATE" in raw_code

        if (has_gorm_query and has_gorm_update) and not has_gorm_lock:
            has_financial_entity = bool(re.search(r"(balance|wallet|amount|account|stock|coupon|fund|price)", raw_code, re.IGNORECASE))
            if has_financial_entity:
                findings.append(
                    VulnerabilityFinding(
                        rule_id="SEC-FRAMEWORK-005",
                        rule_name="GORM Read-Modify-Write Missing Row Locking Clause",
                        severity=VulnerabilitySeverity.CRITICAL,
                        line_number=1,
                        vulnerable_statement="db.Where(...).First(&account)",
                        root_cause_explanation=(
                            "GORM queries account/balance record and modifies it without using row-level exclusive lock: "
                            "db.Clauses(clause.Locking{Strength: \"UPDATE\"}). Concurrent transactions will read identical initial state and double-spend."
                        ),
                        attack_vector_example="tx.First(&acc) followed by tx.Save(&acc) without clause.Locking{Strength: 'UPDATE'}",
                        suggested_patch_diff="Add: tx.Clauses(clause.Locking{Strength: \"UPDATE\"}).Where(\"id = ?\", id).First(&acc)",
                    )
                )

        # ── 3. SEC-FRAMEWORK-006: Gin Handler State Mutation without Concurrency Lock
        has_in_memory_mutation = bool(re.search(r"\w+\s*[-+]=(?!=)|count\+\+|stock--|used\s*=\s*true", raw_code))
        has_go_sync = any(w in raw_code for w in ("sync.Mutex", "mu.Lock", "sync.RWMutex", "atomic.", "db.Transaction", "tx.Begin"))

        if is_gin and has_in_memory_mutation and not has_go_sync:
            findings.append(
                VulnerabilityFinding(
                    rule_id="SEC-FRAMEWORK-006",
                    rule_name="Gin Handler In-Memory State Race Condition",
                    severity=VulnerabilitySeverity.HIGH,
                    line_number=1,
                    vulnerable_statement="Gin Handler State Mutation",
                    root_cause_explanation=(
                        "Gin handles requests concurrently across multiple goroutines. In-memory state mutation "
                        "without sync.Mutex or atomic operations will suffer data race and state inconsistency."
                    ),
                    attack_vector_example="Multiple concurrent Gin goroutines concurrently mutating in-memory balance/counter",
                    suggested_patch_diff="Protect in-memory mutations with var mu sync.Mutex; mu.Lock(); defer mu.Unlock().",
                )
            )

        return findings
