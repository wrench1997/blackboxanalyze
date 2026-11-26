"""PG-417 Adversarial Semantic AST Mutation Engine (Red Side).

Provides 6 semantic-preserving code mutations to evaluate the adversarial
robustness and evasion-resistance of CPG neural reasoners:
1. OpaquePredicateMutation: Injects always-true/always-false conditional blocks.
2. ControlFlowFlattening: Wraps sequential statements in a state dispatch switch.
3. MultilayerEncodingDesync: Injects multiple layers of encoding/decoding operations.
4. DeadCodeInjection: Inserts side-effect-free local computations and dummy guards.
5. VariableScopeScrambling: Scrambles local variable names with synthetic identifiers.
6. CompoundAdversarialMutation: Combines multiple mutation strategies.
"""

from __future__ import annotations

import ast
import random
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class MutationType(str, Enum):
    OPAQUE_PREDICATE = "opaque_predicate"
    CONTROL_FLOW_FLATTENING = "control_flow_flattening"
    MULTILAYER_ENCODING = "multilayer_encoding"
    DEAD_CODE_INJECTION = "dead_code_injection"
    VARIABLE_SCRAMBLING = "variable_scrambling"
    GUARD_INVERSION_DUMMY = "guard_inversion_dummy"
    TAINT_WRAPPER_INDIRECTION = "taint_wrapper_indirection"
    TRY_EXCEPT_OBFUSCATION = "try_except_obfuscation"
    COMPOUND_MUTATION = "compound_mutation"



@dataclass
class MutationResult:
    original_code: str
    mutated_code: str
    mutation_types_applied: List[MutationType]
    is_vulnerable_preserved: bool
    expected_rule_preserved: str
    mutation_metadata: Dict[str, Any] = field(default_factory=dict)


class AdversarialASTMutator:
    """Performs semantic-preserving AST and code transformations for adversarial robustness evaluation."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = random.Random(seed)

    def mutate_opaque_predicate(self, code_str: str) -> str:
        """Injects mathematically tautological (always true / always false) branches."""
        lines = code_str.split("\n")
        if len(lines) < 2:
            return code_str

        insert_idx = 1
        indent = "    "
        var_a = f"opq_{self.rng.randint(100, 999)}"
        var_b = f"opq_{self.rng.randint(100, 999)}"

        tautology_block = [
            f"{indent}{var_a} = {self.rng.randint(10, 50)}",
            f"{indent}{var_b} = {var_a} * {var_a} + 1",
            f"{indent}if {var_b} <= 0:",
            f"{indent}    # Unreachable dead branch",
            f"{indent}    return None",
        ]
        new_lines = lines[:insert_idx] + tautology_block + lines[insert_idx:]
        return "\n".join(new_lines)

    def mutate_dead_code_injection(self, code_str: str) -> str:
        """Inserts side-effect-free dummy variable calculations and shadow checks."""
        lines = code_str.split("\n")
        if len(lines) < 2:
            return code_str

        insert_idx = 1
        indent = "    "
        dummy_var = f"shadow_metric_{self.rng.randint(100, 999)}"
        dead_blocks = [
            f"{indent}{dummy_var} = sum([x for x in range({self.rng.randint(3, 8)})])",
            f"{indent}if {dummy_var} == 99999:",
            f"{indent}    raise RuntimeError('Dead branch execution')",
        ]
        new_lines = lines[:insert_idx] + dead_blocks + lines[insert_idx:]
        return "\n".join(new_lines)

    def mutate_variable_scrambling(self, code_str: str) -> str:
        """Scrambles non-API variable names while preserving syntactic flow."""
        candidates = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", code_str)
        import keyword
        reserved = set(keyword.kwlist) | {
            "sum", "range", "len", "min", "max", "str", "int", "float", "list", "dict", "set", "tuple",
            "Exception", "ValueError", "PermissionError", "RuntimeError", "SecurityError", "StateError",
            "urllib", "parse", "unquote", "os", "path", "realpath", "startswith", "replace",
            "db", "time", "sleep", "re", "fullmatch", "open", "read", "write", "close", "get", "post", "query"
        }
        var_map = {}
        for c in set(candidates):
            if c not in reserved and not c.startswith("__") and len(c) > 2:
                var_map[c] = f"sym_{self.rng.randint(1000, 9999)}"

        mutated = code_str
        for orig, sub in var_map.items():
            mutated = re.sub(rf"\b{orig}\b", sub, mutated)
        return mutated

    def mutate_control_flow_flattening(self, code_str: str) -> str:
        """Wraps sequential logic in a state-machine dispatch block."""
        try:
            tree = ast.parse(code_str)
            if not tree.body or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
                return code_str

            func = tree.body[0]
            if len(func.body) <= 1:
                return code_str

            # Unparse individual statements in function body
            stmts_code = [ast.unparse(stmt) for stmt in func.body]
            header = f"def {func.name}({', '.join(a.arg for a in func.args.args)}):"
            indent = "    "

            flattened = [header]
            state_var = f"flow_state_{self.rng.randint(10, 99)}"
            flattened.append(f"{indent}{state_var} = 0")
            flattened.append(f"{indent}while {state_var} < {len(stmts_code)}:")

            for step_idx, stmt_src in enumerate(stmts_code):
                flattened.append(f"{indent}    if {state_var} == {step_idx}:")
                for s_line in stmt_src.split("\n"):
                    flattened.append(f"{indent}        {s_line}")
                flattened.append(f"{indent}        {state_var} += 1")

            return "\n".join(flattened)
        except Exception:
            return code_str

    def mutate_multilayer_encoding(self, code_str: str) -> str:
        """Injects redundant multi-layer decoding / string transforms."""
        lines = code_str.split("\n")
        insert_idx = 1
        indent = "    "
        tmp_var = f"enc_buf_{self.rng.randint(100, 999)}"
        enc_block = [
            f"{indent}{tmp_var} = str(urllib.parse.unquote(str(urllib.parse.unquote(''))))",
        ]
        new_lines = lines[:insert_idx] + enc_block + lines[insert_idx:]
        return "\n".join(new_lines)

    def mutate_guard_inversion_dummy(self, code_str: str) -> str:
        """Injects an inverted tautological guard that tests false without altering execution."""
        lines = code_str.split("\n")
        if len(lines) < 2:
            return code_str

        insert_idx = 1
        indent = "    "
        chk_var = f"guard_flag_{self.rng.randint(100, 999)}"
        guard_block = [
            f"{indent}{chk_var} = bool(len('{self.rng.randint(1000, 9999)}') > 0)",
            f"{indent}if not {chk_var}:",
            f"{indent}    raise ValueError('Guard check failure')",
        ]
        new_lines = lines[:insert_idx] + guard_block + lines[insert_idx:]
        return "\n".join(new_lines)

    def mutate_taint_wrapper_indirection(self, code_str: str) -> str:
        """Wraps local access in dictionary / tuple container unpack indirection."""
        lines = code_str.split("\n")
        if len(lines) < 2:
            return code_str

        insert_idx = 1
        indent = "    "
        wrap_var = f"ctx_envelope_{self.rng.randint(100, 999)}"
        wrap_block = [
            f"{indent}{wrap_var} = {{'session_id': {self.rng.randint(10000, 99999)}, 'active': True}}",
            f"{indent}if not {wrap_var}.get('active', False):",
            f"{indent}    return None",
        ]
        new_lines = lines[:insert_idx] + wrap_block + lines[insert_idx:]
        return "\n".join(new_lines)

    def mutate_try_except_obfuscation(self, code_str: str) -> str:
        """Wraps the function body or inner statements inside a try-except structure."""
        try:
            tree = ast.parse(code_str)
            if not tree.body or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
                return code_str

            func = tree.body[0]
            if len(func.body) < 1:
                return code_str

            stmts_code = [ast.unparse(stmt) for stmt in func.body]
            header = f"def {func.name}({', '.join(a.arg for a in func.args.args)}):"
            indent = "    "

            lines = [header, f"{indent}try:"]
            for stmt_src in stmts_code:
                for s_line in stmt_src.split("\n"):
                    lines.append(f"{indent}    {s_line}")
            lines.append(f"{indent}except KeyError as _ex:")
            lines.append(f"{indent}    return None")

            return "\n".join(lines)
        except Exception:
            return code_str

    def mutate(
        self,
        code_str: str,
        mutation_types: Optional[List[MutationType]] = None,
        expected_rule: str = "SEC-SAFE",
        is_vulnerable: bool = False,
    ) -> MutationResult:
        """Applies specified or randomized compound adversarial mutations."""
        if mutation_types is None:
            choices = [
                MutationType.OPAQUE_PREDICATE,
                MutationType.DEAD_CODE_INJECTION,
                MutationType.VARIABLE_SCRAMBLING,
                MutationType.MULTILAYER_ENCODING,
                MutationType.CONTROL_FLOW_FLATTENING,
                MutationType.GUARD_INVERSION_DUMMY,
                MutationType.TAINT_WRAPPER_INDIRECTION,
                MutationType.TRY_EXCEPT_OBFUSCATION,
            ]
            selected = self.rng.sample(choices, k=self.rng.randint(1, 3))
        else:
            selected = mutation_types

        curr_code = code_str
        applied = []

        for m in selected:
            prev = curr_code
            if m == MutationType.OPAQUE_PREDICATE:
                curr_code = self.mutate_opaque_predicate(curr_code)
            elif m == MutationType.DEAD_CODE_INJECTION:
                curr_code = self.mutate_dead_code_injection(curr_code)
            elif m == MutationType.VARIABLE_SCRAMBLING:
                curr_code = self.mutate_variable_scrambling(curr_code)
            elif m == MutationType.CONTROL_FLOW_FLATTENING:
                curr_code = self.mutate_control_flow_flattening(curr_code)
            elif m == MutationType.MULTILAYER_ENCODING:
                curr_code = self.mutate_multilayer_encoding(curr_code)
            elif m == MutationType.GUARD_INVERSION_DUMMY:
                curr_code = self.mutate_guard_inversion_dummy(curr_code)
            elif m == MutationType.TAINT_WRAPPER_INDIRECTION:
                curr_code = self.mutate_taint_wrapper_indirection(curr_code)
            elif m == MutationType.TRY_EXCEPT_OBFUSCATION:
                curr_code = self.mutate_try_except_obfuscation(curr_code)

            try:
                ast.parse(curr_code)
                applied.append(m)
            except Exception:
                curr_code = prev

        return MutationResult(
            original_code=code_str,
            mutated_code=curr_code,
            mutation_types_applied=applied,
            is_vulnerable_preserved=is_vulnerable,
            expected_rule_preserved=expected_rule,
            mutation_metadata={"length_before": len(code_str), "length_after": len(curr_code)},
        )

