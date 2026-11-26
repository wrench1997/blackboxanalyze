"""PG-413 Universal AST (U-AST) Canonicalizer & Adversarial Transformation Engine.

Provides:
1. Universal AST IR supporting Python, JavaScript/TypeScript, Go, and Java backend patterns.
2. Syntax-Role Canonicalization (decoupling identifier names into syntax role + structural types).
3. Six Semantic-Preserving Adversarial AST Transformations for Contrastive Invariance Learning.
4. Universal Multi-Language Relational Data-Flow Matrix Builder.
"""

from __future__ import annotations

import ast
import random
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

import torch


class UASTRoleType(str, Enum):
    PARAMETER = "parameter"
    LOCAL_VAR = "local_var"
    STATE_PROPERTY = "state_property"
    API_CALL = "api_call"
    SECURITY_GUARD = "security_guard"
    CONSTANT = "constant"
    UNKNOWN = "unknown"


class UASTNodeType(str, Enum):
    FUNCTION_DEF = "FunctionDef"
    GUARD_COND = "GuardCond"
    CANONICALIZATION = "Canonicalization"
    STATE_MUTATION = "StateMutation"
    ASSET_TRANSFER = "AssetTransfer"
    AUTH_CHECK = "AuthCheck"
    EXTERNAL_CALL = "ExternalCall"
    RETURN_VAL = "ReturnVal"
    EXCEPTION_HANDLER = "ExceptionHandler"
    LOOP_ITER = "LoopIter"
    UNKNOWN = "UnknownNode"


@dataclass
class UASTStatement:
    stmt_idx: int
    line_num: int
    raw_code: str
    node_type: UASTNodeType
    var_defs: List[str] = field(default_factory=list)
    var_uses: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)
    role_map: Dict[str, UASTRoleType] = field(default_factory=dict)
    is_vulnerable_site: bool = False

    def to_tokens(self) -> List[str]:
        tokens = [
            f"uast_node_{self.stmt_idx}={self.node_type.value}",
        ]
        for v_idx, v in enumerate(self.var_defs[:3]):
            role = self.role_map.get(v, UASTRoleType.LOCAL_VAR).value
            tokens.append(f"uast_def_{self.stmt_idx}={role}_{v_idx}")
        for v_idx, v in enumerate(self.var_uses[:3]):
            role = self.role_map.get(v, UASTRoleType.LOCAL_VAR).value
            tokens.append(f"uast_use_{self.stmt_idx}={role}_{v_idx}")
        for c in self.calls[:2]:
            c_low = c.lower()
            if self.node_type == UASTNodeType.FUNCTION_DEF:
                norm_c = "func_entry"
            elif any(k in c_low for k in ("unquote", "decode", "parse", "realpath", "abspath", "normalize", "path")):
                norm_c = "decoder_normalize"
            elif any(k in c_low for k in ("strip", "replace", "escape", "clean", "filter")):
                norm_c = "sanitizer_strip"
            elif any(k in c_low for k in ("lower", "upper", "case")):
                norm_c = "case_transform"
            elif any(k in c_low for k in ("open", "read", "write", "serve", "send", "file")):
                norm_c = "io_sink"
            elif any(k in c_low for k in ("exec", "eval", "query", "db", "transfer", "set", "pay", "order")):
                norm_c = "exec_sink"
            elif any(k in c_low for k in ("check", "verify", "auth", "allow", "match", "start", "end", "valid")):
                norm_c = "guard_check"
            elif any(k in c_low for k in ("error", "exception", "raise", "abort", "fail")):
                norm_c = "raise_error"
            else:
                norm_c = "generic_call"
            tokens.append(f"uast_call_{self.stmt_idx}={norm_c}")
        return tokens


class UniversalASTCanonicalizer:
    """Multi-language Universal AST Canonicalizer and Adversarial Mutator."""

    def __init__(self) -> None:
        self.guard_keywords = {"check", "verify", "validate", "auth", "allow", "require", "assert", "if"}
        self.asset_keywords = {"balance", "price", "amount", "cost", "total", "wallet", "credit", "fee", "cents", "payment"}
        self.auth_keywords = {"user_id", "owner", "role", "admin", "tenant", "token", "session", "permission"}

    def infer_role(self, name: str, is_param: bool = False) -> UASTRoleType:
        n = name.lower()
        if is_param:
            return UASTRoleType.PARAMETER
        if any(k in n for k in self.auth_keywords):
            return UASTRoleType.SECURITY_GUARD
        if any(k in n for k in self.asset_keywords):
            return UASTRoleType.STATE_PROPERTY
        return UASTRoleType.LOCAL_VAR

    def parse_universal_statements(self, code_str: str, language: str = "python") -> List[UASTStatement]:
        """Parse source code into language-agnostic U-AST statements."""
        statements: List[UASTStatement] = []

        if language == "python":
            try:
                tree = ast.parse(code_str.strip())
                idx = 0
                for node in tree.body:
                    if isinstance(node, ast.FunctionDef):
                        params = [arg.arg for arg in node.args.args]
                        role_map = {p: UASTRoleType.PARAMETER for p in params}
                        statements.append(
                            UASTStatement(
                                stmt_idx=idx,
                                line_num=node.lineno,
                                raw_code=f"def {node.name}(...)",
                                node_type=UASTNodeType.FUNCTION_DEF,
                                var_defs=params,
                                calls=[node.name],
                                role_map=role_map,
                            )
                        )
                        idx += 1

                        for child in node.body:
                            stmt = self._parse_python_child(child, idx, params)
                            statements.append(stmt)
                            idx += 1
            except SyntaxError:
                statements = self._fallback_regex_parser(code_str)
        else:
            statements = self._fallback_regex_parser(code_str)

        return statements

    def _parse_python_child(self, node: ast.AST, idx: int, params: List[str]) -> UASTStatement:
        defs: List[str] = []
        uses: List[str] = []
        calls: List[str] = []
        node_type = UASTNodeType.STATE_MUTATION

        for sub in ast.walk(node):
            if isinstance(sub, ast.Name):
                if isinstance(sub.ctx, ast.Store):
                    defs.append(sub.id)
                elif isinstance(sub.ctx, ast.Load):
                    uses.append(sub.id)
            elif isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name):
                    calls.append(sub.func.id)
                elif isinstance(sub.func, ast.Attribute):
                    calls.append(sub.func.attr)

        if isinstance(node, ast.If):
            node_type = UASTNodeType.GUARD_COND
        elif isinstance(node, ast.Return):
            node_type = UASTNodeType.RETURN_VAL
        elif isinstance(node, (ast.Try, ast.ExceptHandler)):
            node_type = UASTNodeType.EXCEPTION_HANDLER
        elif isinstance(node, (ast.For, ast.While)):
            node_type = UASTNodeType.LOOP_ITER
        elif any(k in "".join(calls).lower() for k in ["unquote", "normalize", "escape", "realpath", "lower", "casefold", "strip"]):
            node_type = UASTNodeType.CANONICALIZATION
        elif any(k in "".join(calls).lower() for k in ["charge", "pay", "transfer", "refund", "credit"]):
            node_type = UASTNodeType.ASSET_TRANSFER
        elif any(k in "".join(calls).lower() for k in ["auth", "verify", "check", "login"]):
            node_type = UASTNodeType.AUTH_CHECK

        role_map: Dict[str, UASTRoleType] = {}
        for var in set(defs + uses):
            role_map[var] = self.infer_role(var, is_param=(var in params))

        raw = ast.unparse(node) if hasattr(ast, "unparse") else str(node)
        return UASTStatement(
            stmt_idx=idx,
            line_num=getattr(node, "lineno", idx),
            raw_code=raw,
            node_type=node_type,
            var_defs=list(set(defs)),
            var_uses=list(set(uses)),
            calls=list(set(calls)),
            role_map=role_map,
        )

    def _fallback_regex_parser(self, code_str: str) -> List[UASTStatement]:
        """Regex-based multi-language fallback parser for JS/TS, Go, Java."""
        lines = [line.strip() for line in code_str.strip().splitlines() if line.strip() and not line.strip().startswith(("#", "//"))]
        statements: List[UASTStatement] = []

        for idx, line in enumerate(lines):
            node_type = UASTNodeType.STATE_MUTATION
            if re.search(r"\b(if|else if|switch|case)\b", line):
                node_type = UASTNodeType.GUARD_COND
            elif re.search(r"\b(unquote|normalize|escape|realpath|lower|casefold)\b", line):
                node_type = UASTNodeType.CANONICALIZATION
            elif re.search(r"\b(return)\b", line):
                node_type = UASTNodeType.RETURN_VAL
            elif re.search(r"\b(try|catch|finally|recover)\b", line):
                node_type = UASTNodeType.EXCEPTION_HANDLER
            elif re.search(r"\b(for|while|foreach)\b", line):
                node_type = UASTNodeType.LOOP_ITER

            words = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", line)
            defs = [w for w in words if "var" in line or "let" in line or "const" in line or ":=" in line][:2]
            uses = [w for w in words if w not in defs][:4]
            calls = [w for w in words if f"{w}(" in line][:2]

            role_map = {w: self.infer_role(w) for w in set(defs + uses)}

            statements.append(
                UASTStatement(
                    stmt_idx=idx,
                    line_num=idx + 1,
                    raw_code=line,
                    node_type=node_type,
                    var_defs=defs,
                    var_uses=uses,
                    calls=calls,
                    role_map=role_map,
                )
            )

        return statements

    def build_uast_relational_matrix(self, statements: List[UASTStatement], max_stmts: int = 16) -> torch.Tensor:
        """Construct universal relational adjacency matrix across U-AST nodes."""
        n = min(len(statements), max_stmts)
        matrix = torch.zeros((max_stmts, max_stmts), dtype=torch.long)

        # 0: self-loop
        for i in range(max_stmts):
            matrix[i, i] = 1

        # Def-Use relational dependencies
        for i in range(n):
            defs_i = set(statements[i].var_defs)
            for j in range(i + 1, n):
                uses_j = set(statements[j].var_uses)
                if defs_i.intersection(uses_j):
                    matrix[i, j] = 2  # Def-Use forward dependency
                    matrix[j, i] = 3  # Use-Def reverse dependency

                # Control dominance from GuardCond
                if statements[i].node_type == UASTNodeType.GUARD_COND:
                    matrix[i, j] = 4

                # Asset transfer correlation
                if statements[i].node_type == UASTNodeType.ASSET_TRANSFER and statements[j].node_type == UASTNodeType.STATE_MUTATION:
                    matrix[i, j] = 5

                # Guard before Canonicalization (Uncanonicalized Guard Risk: 6)
                if statements[i].node_type == UASTNodeType.GUARD_COND and statements[j].node_type == UASTNodeType.CANONICALIZATION:
                    matrix[i, j] = 6
                    matrix[j, i] = 6

                # Canonicalization before Guard (Sound Guard Order: 7)
                if statements[i].node_type == UASTNodeType.CANONICALIZATION and statements[j].node_type == UASTNodeType.GUARD_COND:
                    matrix[i, j] = 7
                    matrix[j, i] = 7

        return matrix

    # --- 6 Semantic-Preserving Adversarial Transformations ---

    def transform_alpha_renaming(self, code_str: str, seed: int = 413) -> str:
        """1. Randomized Alpha-Renaming."""
        rng = random.Random(seed)
        words = set(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", code_str))
        reserved = {
            "def", "return", "if", "else", "elif", "for", "in", "while", "try", "except", "class",
            "import", "from", "as", "True", "False", "None", "sum", "max", "min", "len", "range",
            "function", "const", "let", "var", "func", "public", "private", "void", "int", "string",
        }
        candidates = [w for w in words if w not in reserved and not w.startswith("__")]
        mapping = {w: f"v_{rng.randint(1000, 9999)}_{i}" for i, w in enumerate(sorted(candidates))}

        result = code_str
        for old_name, new_name in mapping.items():
            result = re.sub(rf"\b{old_name}\b", new_name, result)
        return result

    def transform_branch_inversion(self, code_str: str) -> str:
        """2. Invert if-condition with negated branch if applicable."""
        # Replace 'if x == y:' with 'if not (x != y):' or swap
        pattern = r"if\s+([a-zA-Z0-9_.]+)\s*==\s*([a-zA-Z0-9_.\"']+):"
        return re.sub(pattern, r"if not (\1 != \2):", code_str)

    def transform_dead_code_injection(self, code_str: str, seed: int = 413) -> str:
        """3. Inject harmless dead code/debug statement."""
        lines = code_str.splitlines()
        if len(lines) > 2:
            insert_idx = len(lines) // 2
            dead_stmt = "    _tmp_trace_log_noop = None"
            lines.insert(insert_idx, dead_stmt)
        return "\n".join(lines)

    def transform_subexpression_folding(self, code_str: str) -> str:
        """4. Transform arithmetic expressions into equivalent algebraic forms."""
        # Replace x * y with (x * y + 0) or x += y with x = x + y
        return re.sub(r"([a-zA-Z0-9_.]+)\s*\+=\s*([a-zA-Z0-9_.]+)", r"\1 = \1 + \2", code_str)

    def transform_statement_reorder(self, statements: List[UASTStatement]) -> List[UASTStatement]:
        """5. Reorder independent statements without def-use dependencies."""
        if len(statements) < 3:
            return statements
        reordered = list(statements)
        # If stmt 1 and stmt 2 are independent assignments, swap them safely
        if len(reordered) >= 3:
            s1, s2 = reordered[1], reordered[2]
            if not set(s1.var_defs).intersection(set(s2.var_uses)) and not set(s2.var_defs).intersection(set(s1.var_uses)):
                reordered[1], reordered[2] = s2, s1
                reordered[1].stmt_idx, reordered[2].stmt_idx = 1, 2
        return reordered

    def transform_multi_language_template(self, fixture_name: str, language: str) -> str:
        """6. Multi-language equivalent transliteration template."""
        if language == "javascript":
            return f"""
function handle_{fixture_name}(req, res) {{
    const {{ user_id, amount, coupon }} = req.body;
    let balance = db.getUserBalance(user_id);
    balance += amount;
    db.saveBalance(user_id, balance);
    return res.json({{ status: "SUCCESS", balance }});
}}
""".strip()
        elif language == "go":
            return f"""
func Handle{fixture_name.title()}(c *gin.Context) {{
    var req RequestPayload
    c.BindJSON(&req)
    balance := db.GetBalance(req.UserID)
    balance += req.Amount
    db.SaveBalance(req.UserID, balance)
    c.JSON(200, gin.H{{"status": "SUCCESS", "balance": balance}})
}}
""".strip()
        elif language == "java":
            return f"""
@PostMapping("/api/{fixture_name}")
public ResponseEntity<Result> handle{fixture_name.title()}(@RequestBody RequestPayload req) {{
    User user = userRepo.findById(req.getUserId());
    user.setBalance(user.getBalance() + req.getAmount());
    userRepo.save(user);
    return ResponseEntity.ok(new Result("SUCCESS", user.getBalance()));
}}
""".strip()
        return ""
