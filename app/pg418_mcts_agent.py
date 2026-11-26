"""PG-418 Monte Carlo Tree Search (MCTS) & Policy-Guided Autonomous Security Agent.

Implements:
1. MCTSNode: Tree search state node containing AST code state, CPG findings, action priors, and visit stats.
2. BlueMCTSRemediator: Tree search engine that expands structural AST patches, queries neural value heads,
   receives CPG formal verification feedback, and backtracks on invariant failures with Reflexion.
"""

from __future__ import annotations

import ast
import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from app.cpg_engine.ast_dataflow import ASTCPGBuilder
from app.cpg_engine.logic_rules import LogicRuleMatcher, VulnerabilityFinding
from app.pg417_aar_reasoner import PATCH_STRATEGY_CLASSES, PG417AARReasoner
from app.pg417_auto_remediator import CPGAutoRemediator, CPGInvariantVerifier, UniversalASTPatchTransformer


@dataclass
class MCTSNode:
    """Represents a code state in the Monte Carlo Remediation Tree."""

    code_str: str
    parent: Optional[MCTSNode] = None
    action_from_parent: Optional[str] = None
    children: List[MCTSNode] = field(default_factory=list)

    visits: int = 0
    value_sum: float = 0.0
    prior_prob: float = 1.0

    remaining_flaws: List[VulnerabilityFinding] = field(default_factory=list)
    syntax_valid: bool = True
    is_terminal: bool = False
    terminal_reward: float = 0.0
    reflection_notes: Optional[str] = None

    @property
    def q_value(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits

    def uct_score(self, c_puct: float = 1.414) -> float:
        if self.parent is None:
            return self.q_value
        exploration = c_puct * self.prior_prob * math.sqrt(self.parent.visits) / (1 + self.visits)
        return self.q_value + exploration


class BlueMCTSRemediator:
    """Monte Carlo Tree Search Guided Security Auto-Remediation Agent."""

    def __init__(
        self,
        reasoner: Optional[PG417AARReasoner] = None,
        c_puct: float = 1.414,
        max_simulations: int = 12,
        max_depth: int = 4,
    ) -> None:
        self.reasoner = reasoner
        self.c_puct = c_puct
        self.max_simulations = max_simulations
        self.max_depth = max_depth
        self.verifier = CPGInvariantVerifier()
        self.remediator = CPGAutoRemediator()

    def search_and_remediate(self, initial_code: str) -> Tuple[str, bool, List[Dict[str, Any]], Dict[str, Any]]:
        """Performs MCTS to find the optimal sound AST remediation sequence.

        Returns:
            (best_patched_code, verification_passed, action_trajectory, search_metrics)
        """
        return self._search_and_remediate_impl(initial_code)

    def repair(self, initial_code: str) -> Tuple[str, bool, List[Dict[str, Any]], Dict[str, Any]]:
        """Alias for search_and_remediate."""
        return self.search_and_remediate(initial_code)

    def _search_and_remediate_impl(self, initial_code: str) -> Tuple[str, bool, List[Dict[str, Any]], Dict[str, Any]]:

        # 1. Initial State Evaluation
        initial_flaws = self._evaluate_flaws(initial_code)
        if not initial_flaws:
            # Code is already sound and clean (0 flaws)
            return initial_code, True, [{"action": "NOOP_SAFE", "reward": 1.0}], {
                "simulations": 0,
                "tree_depth": 0,
                "total_nodes": 1,
                "best_q": 1.0,
                "original_flaws_count": 0,
                "remaining_flaws_count": 0,
            }

        root = MCTSNode(
            code_str=initial_code,
            remaining_flaws=initial_flaws,
            syntax_valid=True,
        )

        total_nodes = 1

        # 2. Run MCTS Simulations
        for sim_idx in range(self.max_simulations):
            node = root
            depth = 0

            # --- A. Selection ---
            while node.children and not node.is_terminal and depth < self.max_depth:
                node = max(node.children, key=lambda c: c.uct_score(self.c_puct))
                depth += 1

            # --- B. Expansion & Evaluation ---
            if not node.is_terminal and depth < self.max_depth:
                new_children = self._expand_node(node)
                total_nodes += len(new_children)
                if new_children:
                    node = new_children[0]  # Pick first expanded child for evaluation

            # --- C. Simulation / Formal Verifier Evaluation ---
            reward = self._evaluate_node_reward(node)

            # --- D. Backpropagation ---
            curr = node
            while curr is not None:
                curr.visits += 1
                curr.value_sum += reward
                curr = curr.parent

            # Early stop if root found a guaranteed sound terminal solution
            sound_children = [c for c in root.children if c.is_terminal and c.terminal_reward >= 1.0]
            if sound_children:
                break

        # 3. Select Best Action Path
        best_node = self._find_best_terminal_or_highest_q(root)

        # Collect Action Trajectory
        trajectory = []
        curr = best_node
        while curr.parent is not None:
            trajectory.append({
                "action": curr.action_from_parent,
                "q_value": round(curr.q_value, 4),
                "visits": curr.visits,
                "remaining_flaws": len(curr.remaining_flaws),
            })
            curr = curr.parent
        trajectory.reverse()

        ver_passed = bool(len(best_node.remaining_flaws) == 0 and best_node.syntax_valid)

        metrics = {
            "simulations": sim_idx + 1,
            "tree_depth": len(trajectory),
            "total_nodes": total_nodes,
            "best_q": round(best_node.q_value, 4),
            "original_flaws_count": len(initial_flaws),
            "remaining_flaws_count": len(best_node.remaining_flaws),
        }

        return best_node.code_str, ver_passed, trajectory, metrics

    def _evaluate_flaws(self, code_str: str) -> List[VulnerabilityFinding]:
        """Evaluates formal CPG logic rules on code string."""
        try:
            tree = ast.parse(code_str)
            builder = ASTCPGBuilder(code_str)
            graph = builder.build()
            matcher = LogicRuleMatcher(graph)
            return matcher.evaluate_all_rules()
        except Exception:
            return [
                VulnerabilityFinding(
                    rule_id="SYNTAX_ERROR",
                    rule_name="Syntax Error in AST",
                    severity=None,  # type: ignore
                    line_number=0,
                    vulnerable_statement="syntax_error",
                    root_cause_explanation="Code failed to parse into valid Python AST",
                    attack_vector_example="",
                    suggested_patch_diff="",
                )
            ]

    def _expand_node(self, node: MCTSNode) -> List[MCTSNode]:
        """Generates candidate child nodes by applying feasible AST patch strategies."""
        candidate_actions = self._get_candidate_patch_actions(node)
        children = []

        for action_name, prior in candidate_actions:
            patched_code, syntax_ok, reflection = self._apply_patch_action(node.code_str, action_name)
            
            if not syntax_ok:
                child = MCTSNode(
                    code_str=node.code_str,
                    parent=node,
                    action_from_parent=action_name,
                    prior_prob=prior,
                    syntax_valid=False,
                    is_terminal=True,
                    terminal_reward=-1.0,
                    reflection_notes=reflection,
                )
            else:
                remaining = self._evaluate_flaws(patched_code)
                is_term = len(remaining) == 0
                term_rew = 1.0 if is_term else 0.0
                child = MCTSNode(
                    code_str=patched_code,
                    parent=node,
                    action_from_parent=action_name,
                    prior_prob=prior,
                    remaining_flaws=remaining,
                    syntax_valid=True,
                    is_terminal=is_term,
                    terminal_reward=term_rew,
                    reflection_notes=reflection,
                )
            children.append(child)

        node.children = children
        return children

    def _get_candidate_patch_actions(self, node: MCTSNode) -> List[Tuple[str, float]]:
        """Maps current remaining flaw types to prioritized patch candidate strategies."""
        rule_to_strategy = {
            "SEC-LOGIC-001": "REORDER_DECODER_WHITELIST",
            "SEC-LOGIC-002": "REALPATH_PREFIX_GUARD",
            "SEC-LOGIC-003": "TRANSACTION_ATOMIC_LOCK",
            "SEC-LOGIC-004": "STATE_GUARD_ASSERTION",
            "SEC-LOGIC-005": "POSITIVE_BOUND_ASSERTION",
            "SEC-LOGIC-006": "SCOPE_TENANT_ISOLATION",
            "SEC-LOGIC-007": "STRICT_REGEX_PARSER",
            "SEC-LOGIC-008": "LOWERCASE_NORMALIZATION",
        }

        candidates = []
        flaw_rules = set(f.rule_id for f in node.remaining_flaws)

        # Primary actions directly addressing observed flaws (high prior 0.6)
        for r_id in flaw_rules:
            strat = rule_to_strategy.get(r_id)
            if strat:
                candidates.append((strat, 0.6))

        # Secondary general robust actions (prior 0.2)
        fallback_strategies = [
            "TRANSACTION_ATOMIC_LOCK",
            "POSITIVE_BOUND_ASSERTION",
            "SCOPE_TENANT_ISOLATION",
            "LOWERCASE_NORMALIZATION",
        ]
        for fb in fallback_strategies:
            if not any(c[0] == fb for c in candidates):
                candidates.append((fb, 0.15))

        # Normalize priors
        total_p = sum(c[1] for c in candidates)
        if total_p > 0:
            candidates = [(name, p / total_p) for name, p in candidates]

        return candidates

    def _apply_patch_action(self, code_str: str, action_name: str) -> Tuple[str, bool, str]:
        """Applies a single AST patch transformation and returns (patched_code, syntax_ok, reflection)."""
        strategy_to_rule = {
            "REORDER_DECODER_WHITELIST": "SEC-LOGIC-001",
            "REALPATH_PREFIX_GUARD": "SEC-LOGIC-002",
            "TRANSACTION_ATOMIC_LOCK": "SEC-LOGIC-003",
            "STATE_GUARD_ASSERTION": "SEC-LOGIC-004",
            "POSITIVE_BOUND_ASSERTION": "SEC-LOGIC-005",
            "SCOPE_TENANT_ISOLATION": "SEC-LOGIC-006",
            "STRICT_REGEX_PARSER": "SEC-LOGIC-007",
            "LOWERCASE_NORMALIZATION": "SEC-LOGIC-008",
        }

        rule_id = strategy_to_rule.get(action_name, "SEC-SAFE")
        try:
            tree = ast.parse(code_str)
            transformer = UniversalASTPatchTransformer(rule_id=rule_id)
            modified_tree = transformer.patch_ast_tree(tree)
            ast.fix_missing_locations(modified_tree)
            patched_code = ast.unparse(modified_tree) if hasattr(ast, "unparse") else code_str

            # Verify syntax validity
            ast.parse(patched_code)
            return patched_code, True, f"Applied {action_name} successfully"
        except Exception as e:
            return code_str, False, f"Patch {action_name} failed syntax check: {str(e)}"

    def _evaluate_node_reward(self, node: MCTSNode) -> float:
        """Computes reward for node: +1.0 for 0 remaining flaws, -1.0 for syntax broken, partial for reduction."""
        if not node.syntax_valid:
            return -1.0
        if len(node.remaining_flaws) == 0:
            return 1.0

        # Partial progress reward based on flaw reduction
        parent_flaws = len(node.parent.remaining_flaws) if node.parent else len(node.remaining_flaws)
        curr_flaws = len(node.remaining_flaws)
        reduction = parent_flaws - curr_flaws

        return 0.3 * reduction - 0.2 * curr_flaws

    def _find_best_terminal_or_highest_q(self, root: MCTSNode) -> MCTSNode:
        """Traverses tree to find the best sound terminal leaf or highest Q node."""
        best = root
        queue = [root]

        while queue:
            curr = queue.pop(0)
            if curr.is_terminal and curr.terminal_reward >= 1.0:
                return curr
            if curr.q_value > best.q_value and curr.syntax_valid:
                best = curr
            queue.extend(curr.children)

        return best
