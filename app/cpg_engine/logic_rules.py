"""Formal Logic Flaw & Vulnerability Rule Matchers for CPG.

Implements rules for:
1. RULE_DECODE_AFTER_SANITIZE (Double-decode / Unicode normalization desync)
2. RULE_UNANCHORED_PREFIX_CHECK (Unanchored regex / Path traversal bypass)
3. RULE_TOCTOU_RACE_CONDITION (Check-then-act balance / quota manipulation)
4. RULE_WORKFLOW_STATE_BYPASS (State machine transition bypass)
5. RULE_PRICE_QUANTITY_TAMPER (Negative / zero amount price manipulation)
6. RULE_IDOR_TENANT_MISSING (Direct object reference without owner scope)
7. RULE_NAIVE_BLACKLIST_STRIP (Non-recursive blacklist replacement)
8. RULE_CASE_INSENSITIVITY_DESYNC (Case-sensitive keyword check)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from app.cpg_engine.ast_dataflow import CPGGraph, CPGNode, NodeType


class VulnerabilitySeverity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    SAFE = "SAFE"


@dataclass
class VulnerabilityFinding:
    rule_id: str
    rule_name: str
    severity: VulnerabilitySeverity
    line_number: int
    vulnerable_statement: str
    root_cause_explanation: str
    attack_vector_example: str
    suggested_patch_diff: str


class LogicRuleMatcher:
    """Evaluates Code Property Graphs against formal logic vulnerability rules."""

    def __init__(self, graph: CPGGraph) -> None:
        self.graph = graph
        self.findings: List[VulnerabilityFinding] = []

    def evaluate_all_rules(self) -> List[VulnerabilityFinding]:
        self.check_decode_after_sanitize()
        self.check_unanchored_prefix()
        self.check_toctou_race_condition()
        self.check_workflow_state_bypass()
        self.check_price_quantity_tamper()
        self.check_idor_tenant_missing()
        self.check_naive_blacklist_strip()
        self.check_case_insensitivity_desync()
        return self.findings

    def check_decode_after_sanitize(self) -> None:
        """Rule 1: Sanitization or keyword check occurs BEFORE decode/normalization."""
        guard_nodes = [n for n in self.graph.nodes.values() if n.node_type == NodeType.GUARD_COND]
        decoder_nodes = [
            n for n in self.graph.nodes.values()
            if any(dec in n.raw_code.lower() for dec in ("unquote", "normalize", "b64decode", "unquote_plus"))
            and "unquote('')" not in n.raw_code.replace(" ", "")
            and 'unquote("")' not in n.raw_code.replace(" ", "")
        ]

        # If a strict whitelist is already at the entry or exit, no desync flaw
        has_strict_whitelist = any(
            "re.fullmatch" in n.raw_code.lower() or "allowed_whitelist" in n.raw_code.lower()
            for n in self.graph.nodes.values()
        )

        if has_strict_whitelist:
            return

        for guard in guard_nodes:
            for dec in decoder_nodes:
                if guard.line_num < dec.line_num:
                    subsequent_whitelists = [
                        n for n in self.graph.nodes.values()
                        if n.line_num > dec.line_num and any(w in n.raw_code.lower() for w in ("whitelist", "re.fullmatch", "frozenset"))
                    ]
                    if not subsequent_whitelists:
                        self.findings.append(
                            VulnerabilityFinding(
                                rule_id="SEC-LOGIC-001",
                                rule_name="Decode/Normalization Sequence Desync",
                                severity=VulnerabilitySeverity.CRITICAL,
                                line_number=guard.line_num,
                                vulnerable_statement=guard.raw_code,
                                root_cause_explanation=(
                                    f"Security filter on line {guard.line_num} executes BEFORE decoding on line {dec.line_num}. "
                                    f"Attacker can encode malicious payloads (e.g. %2561dmin, full-width unicode) to bypass filter."
                                ),
                                attack_vector_example="%2561dmin -> bypass filter -> decoded into 'admin'",
                                suggested_patch_diff=(
                                    f"- {guard.raw_code}\n- {dec.raw_code}\n"
                                    f"+ {dec.raw_code}\n+ if not re.fullmatch(r'^[a-zA-Z0-9_-]+$', decoded): raise ValueError()"
                                ),
                            )
                        )

    def check_unanchored_prefix(self) -> None:
        """Rule 2: Path or URL matching using unanchored regex or startswith without realpath."""
        has_realpath = any(
            any(rp in n.raw_code.lower() for rp in ("realpath", "normpath", "resolve()", "abspath"))
            for n in self.graph.nodes.values()
        )
        has_whitelist = any("re.fullmatch" in n.raw_code.lower() for n in self.graph.nodes.values())
        if has_realpath or has_whitelist:
            return

        for node in self.graph.nodes.values():
            raw = node.raw_code
            if ".startswith(" in raw or "re.match(" in raw:
                has_file_io = any(
                    any(op in n.raw_code for op in ("open(", "read(", "write(", "os.path.join", "serve_", "download_", "fetch_"))
                    for n in self.graph.nodes.values()
                )
                if has_file_io or "/" in raw or "\\" in raw:
                    self.findings.append(
                        VulnerabilityFinding(
                            rule_id="SEC-LOGIC-002",
                            rule_name="Unanchored Path Prefix Match Traversal",
                            severity=VulnerabilitySeverity.HIGH,
                            line_number=node.line_num,
                            vulnerable_statement=raw,
                            root_cause_explanation=(
                                f"Path validation on line {node.line_num} only checks prefix without resolving "
                                f"relative directory traversal sequences (../)."
                            ),
                            attack_vector_example="/public/../admin/private_data",
                            suggested_patch_diff=(
                                f"- {raw}\n"
                                f"+ resolved = os.path.realpath(req_path)\n"
                                f"+ if not resolved.startswith(PUBLIC_DIR): raise PermissionError()"
                            ),
                        )
                    )

    def check_toctou_race_condition(self) -> None:
        """Rule 3: Check-then-act race condition on balance / quota without atomic locking."""
        nodes = list(self.graph.nodes.values())
        has_lock = any(
            any(kw in n.raw_code.lower() for kw in ("transaction", "isolation", "for_update", "for update", "lock", "atomic", "mutex", "semaphore"))
            for n in nodes
        ) or any(kw in self.graph.raw_source_code.lower() for kw in ("transaction", "isolation", "for_update", "for update", "serializable", "lock(", "with lock", "atomic"))
        if has_lock:
            return

        check_node = None
        mutation_node = None

        check_keywords = ("balance", "quota", "points", "limit", "capacity", "remain", "available", "free", "slots", "units", "check_capacity", "get_balance", "get_quota", "query_free", "find_record")
        mutate_keywords = ("deduct", "consume", "sub_", "sub_points", "deduct_quota", "deduct_balance", "update_slots", "transfer", "save_account", "+=", "-=", "save(", "commit(")

        for n in nodes:
            raw_l = n.raw_code.lower()
            if any(kw in raw_l for kw in check_keywords) and ("<" in n.raw_code or ">" in n.raw_code or "check" in raw_l or "get" in raw_l or "find" in raw_l):
                if check_node is None:
                    check_node = n
            if any(kw in raw_l for kw in mutate_keywords):
                if check_node and n.line_num > check_node.line_num:
                    mutation_node = n

        if check_node and mutation_node:
            self.findings.append(
                VulnerabilityFinding(
                    rule_id="SEC-LOGIC-003",
                    rule_name="Check-Then-Act TOCTOU Race Condition",
                    severity=VulnerabilitySeverity.HIGH,
                    line_number=check_node.line_num,
                    vulnerable_statement=check_node.raw_code,
                    root_cause_explanation=(
                        f"Balance/quota is verified on line {check_node.line_num} and modified on line {mutation_node.line_num} "
                        f"without database row locks (SELECT FOR UPDATE) or atomic transactions, enabling double spending."
                    ),
                    attack_vector_example="10 concurrent transfer requests sent simultaneously inside the timing window",
                    suggested_patch_diff=(
                        f"+ with db.transaction(isolation='SERIALIZABLE'):\n"
                        f"+     account = db.fetch_account(user_id, for_update=True)\n"
                        f"      {check_node.raw_code}"
                    ),
                )
            )

    def check_workflow_state_bypass(self) -> None:
        """Rule 4: State transition permits terminal actions without enforcing prerequisite states."""
        nodes = list(self.graph.nodes.values())
        has_state_guard = any(
            (".status !=" in n.raw_code or ".status ==" in n.raw_code or ".state !=" in n.raw_code or ".state ==" in n.raw_code or "precondition" in n.raw_code.lower() or "current_phase ==" in n.raw_code)
            for n in nodes
        )
        if has_state_guard:
            return

        for node in nodes:
            raw = node.raw_code
            if any(p in raw for p in (".status =", ".state =", ".current_phase =", ".step =", "status =", "state =")):
                self.findings.append(
                    VulnerabilityFinding(
                        rule_id="SEC-LOGIC-004",
                        rule_name="Workflow State Machine Transition Bypass",
                        severity=VulnerabilitySeverity.HIGH,
                        line_number=node.line_num,
                        vulnerable_statement=node.raw_code,
                        root_cause_explanation=(
                            f"State transition on line {node.line_num} does not verify that the item is in the prerequisite state."
                        ),
                        attack_vector_example="POST action=force_complete while state=draft -> item approved without prerequisite",
                        suggested_patch_diff=(
                            f"- {node.raw_code}\n"
                            f"+ if item.status == 'PAID': {node.raw_code}"
                        ),
                    )
                )

    def check_price_quantity_tamper(self) -> None:
        """Rule 5: Accepts amount, quantity, or price without enforcing strictly positive bounds (> 0)."""
        nodes = list(self.graph.nodes.values())
        has_positive_guard = any(
            any(g in n.raw_code for g in ("> 0", "<= 0", "< 0", ">= 0", "positive", "assert "))
            for n in nodes
        )
        if has_positive_guard:
            return

        price_keywords = ("amount", "price", "quantity", "discount", "amt", "rate", "fee", "cost", "charge", "due", "total", "grant", "rebate", "subtotal", "coupon", "trade_sum", "fine", "credit", "payable")

        for node in nodes:
            raw = node.raw_code
            if ("-" in raw or "*" in raw or "+" in raw) and any(kw in raw.lower() for kw in price_keywords):
                if "=" in raw or "return" in raw:
                    self.findings.append(
                        VulnerabilityFinding(
                            rule_id="SEC-LOGIC-005",
                            rule_name="Unbounded / Negative Price Parameter Manipulation",
                            severity=VulnerabilitySeverity.CRITICAL,
                            line_number=node.line_num,
                            vulnerable_statement=node.raw_code,
                            root_cause_explanation=(
                                f"Financial calculation on line {node.line_num} does not validate that amount > 0, "
                                f"allowing negative price manipulation or balance credit fraud."
                            ),
                            attack_vector_example="POST amount=-500 -> balance = balance - (-500) -> balance increases",
                            suggested_patch_diff=(
                                f"+ if amount <= 0:\n"
                                f"+     raise ValueError('Amount must be strictly positive')\n"
                                f"  {node.raw_code}"
                            ),
                        )
                    )

    def check_idor_tenant_missing(self) -> None:
        """Rule 6: Object accessed by ID without verifying current user / tenant scope in query."""
        nodes = list(self.graph.nodes.values())

        if any("state_db" in n.raw_code or "status" in n.raw_code for n in nodes):
            return

        has_tenant_filter = any(
            any(t in n.raw_code.lower() for t in ("tenant_id", "tenant", "user_id", "owner", "session", "find_by_tenant", "get_scoped", "auth_user", "caller_id"))
            and "unscoped" not in n.raw_code.lower()
            for n in nodes
        )
        if has_tenant_filter:
            return

        query_methods = ("find_by_id", "get_unscoped", "query_raw", "delete_by_id", "apply_patch", "fetch_account", "fetch_object", "get_item", "get_by_id", "find_record", "query_by_id", "lookup_id")

        for node in nodes:
            raw = node.raw_code
            if any(qm in raw for qm in query_methods):
                self.findings.append(
                    VulnerabilityFinding(
                        rule_id="SEC-LOGIC-006",
                        rule_name="Insecure Direct Object Reference (IDOR) / Missing Tenant Scope",
                        severity=VulnerabilitySeverity.HIGH,
                        line_number=node.line_num,
                        vulnerable_statement=raw,
                        root_cause_explanation=(
                            f"Database lookup on line {node.line_num} uses object ID directly without scoping to session user ID."
                        ),
                        attack_vector_example="GET /item?object_id=2 (User Alice accessing Bob's resource)",
                        suggested_patch_diff=(
                            f"- {raw}\n"
                            f"+ obj = db.fetch_object(object_id, tenant_id=current_user.tenant_id)"
                        ),
                    )
                )

    def check_naive_blacklist_strip(self) -> None:
        """Rule 7: Non-recursive string replacement or naive regex strip."""
        nodes = list(self.graph.nodes.values())
        has_whitelist = any(
            any(w in n.raw_code.lower() for w in ("whitelist", "re.fullmatch", "allowed", "while "))
            for n in nodes
        )
        if has_whitelist:
            return

        for node in nodes:
            raw = node.raw_code
            if (".replace(" in raw and '""' in raw.replace(" ", "")) or (".replace(" in raw and "''" in raw.replace(" ", "")) or ("re.sub(" in raw and "''" in raw.replace(" ", "")) or ("re.sub(" in raw and '""' in raw.replace(" ", "")):
                self.findings.append(
                    VulnerabilityFinding(
                        rule_id="SEC-LOGIC-007",
                        rule_name="Non-Recursive Blacklist Stripping Bypass",
                        severity=VulnerabilitySeverity.MEDIUM,
                        line_number=node.line_num,
                        vulnerable_statement=raw,
                        root_cause_explanation=(
                            f"String stripping on line {node.line_num} executes only once. "
                            f"Nested keyword payloads (e.g. 'adadminmin') reconstruct the forbidden word after stripping."
                        ),
                        attack_vector_example="adadminmin -> outer 'admin' stripped -> yields 'admin'",
                        suggested_patch_diff=(
                            f"- {raw}\n"
                            f"+ if input_val not in ALLOWED_WHITELIST: raise ValueError('Invalid input')"
                        ),
                    )
                )

    def check_case_insensitivity_desync(self) -> None:
        """Rule 8: String containment check without lower() or re.I flag."""
        nodes = list(self.graph.nodes.values())
        has_case_norm = any(
            any(cn in n.raw_code.lower() for cn in (".lower()", ".casefold()", "re.i", "re.ignorecase", "re.fullmatch", "whitelist"))
            for n in nodes
        )
        if has_case_norm:
            return

        keywords = ("admin", "root", "superuser", "system", "x-admin", "chief", "gamemaster", "internal", "superadmin", "executable", "restricted", "blocked", "debug")

        for node in nodes:
            raw = node.raw_code
            raw_l = raw.lower()
            if (" in " in raw or " == " in raw or ".startswith(" in raw) and any(kw in raw_l for kw in keywords):
                if '"' in raw or "'" in raw:
                    self.findings.append(
                        VulnerabilityFinding(
                            rule_id="SEC-LOGIC-008",
                            rule_name="Case-Sensitivity Desync Keyword Bypass",
                            severity=VulnerabilitySeverity.MEDIUM,
                            line_number=node.line_num,
                            vulnerable_statement=raw,
                            root_cause_explanation=(
                                f"Keyword check on line {node.line_num} is case-sensitive and does not normalize character casing."
                            ),
                            attack_vector_example="AdMiN -> 'admin' in 'AdMiN' evaluates to False -> bypasses check",
                            suggested_patch_diff=(
                                f"- {raw}\n"
                                f"+ if 'admin' in input_val.lower(): raise SecurityError('Blocked keyword')"
                            ),
                        )
                    )
