"""PG-418 Deep Reinforcement Learning & MCTS Adversarial Self-Play Engine.

Implements:
1. RedMutationPolicyNetwork: Policy gradient network (REINFORCE) that learns targeted
   compound AST mutation sequences to maximize Blue evasion while preserving syntax validity.
2. BlueMCTSRemediator: Monte Carlo Tree Search agent that searches optimal AST patch
   sequences guided by CPG invariant verification oracle and Reflexion backtracking.
3. AdversarialSelfPlayEngine: Closed-loop multi-turn escalation game orchestrator with
   experience logging to PostgreSQL (blackbox-adversarial-db).
"""

from __future__ import annotations

import ast
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.cpg_engine.ast_dataflow import ASTCPGBuilder, NodeType
from app.cpg_engine.logic_rules import LogicRuleMatcher
from app.cpg_engine.taint_engine import CPGTaintEngine, TaintStatus
from app.db.models import AdversarialEpisode
from app.db.session import session_scope
from app.pg416_cpg_encoder import NODE_TYPE_LIST, RULE_CLASSES, TAINT_STATUS_LIST
from app.pg417_aar_reasoner import (
    ARCHITECTURAL_CATEGORIES,
    PATCH_STRATEGY_CLASSES,
    PG417AARReasoner,
    RULE_SEMANTIC_PROTOTYPES,
    RULE_TO_CATEGORY,
    SEMANTIC_PROPERTIES,
    get_sample_semantic_prototype,
)
from app.pg417_adversarial_mutator import AdversarialASTMutator, MutationType
from app.pg417_auto_remediator import CPGAutoRemediator, CPGInvariantVerifier
from app.pg417_generative_synthesizer import GenerativeCodeSynthesizer
from app.pg418_mcts_agent import BlueMCTSRemediator
from experiments.pg409_cbc_experiment import _pad_tokens
from experiments.pg411_ace_experiment import AST_STMT_CLASSES

MUTATION_LIST = [
    MutationType.OPAQUE_PREDICATE,
    MutationType.CONTROL_FLOW_FLATTENING,
    MutationType.MULTILAYER_ENCODING,
    MutationType.DEAD_CODE_INJECTION,
    MutationType.VARIABLE_SCRAMBLING,
    MutationType.GUARD_INVERSION_DUMMY,
    MutationType.TAINT_WRAPPER_INDIRECTION,
    MutationType.TRY_EXCEPT_OBFUSCATION,
]


class RedMutationPolicyNetwork(nn.Module):
    """Deep Policy Gradient Network for Red Team Targeted Adversarial AST Obfuscation."""

    def __init__(self, num_rules: int = len(RULE_CLASSES), hidden_dim: int = 64) -> None:
        super().__init__()
        self.num_mutations = len(MUTATION_LIST)
        self.rule_emb = nn.Embedding(num_rules, hidden_dim)

        self.backbone = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Head 1: Mutation operator logits (independent multi-label or categorical distribution)
        self.operator_head = nn.Linear(hidden_dim, self.num_mutations)

        # Head 2: Number of compound mutations (1, 2, or 3)
        self.depth_head = nn.Linear(hidden_dim, 3)

    def forward(self, rule_idx: torch.Tensor, code_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.rule_emb(rule_idx)
        state_vec = torch.cat([emb, code_features], dim=-1)
        feat = self.backbone(state_vec)
        op_logits = self.operator_head(feat)
        depth_logits = self.depth_head(feat)
        return op_logits, depth_logits

    def sample_mutation_sequence(
        self,
        rule_idx: int,
        code_features: Optional[torch.Tensor] = None,
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[List[MutationType], torch.Tensor]:
        """Samples a compound mutation sequence and returns (selected_mutations, log_prob)."""
        rule_t = torch.tensor([rule_idx], dtype=torch.long, device=device)
        if code_features is None:
            feats_t = torch.zeros((1, 4), dtype=torch.float32, device=device)
        else:
            feats_t = code_features.to(device)

        op_logits, depth_logits = self.forward(rule_t, feats_t)

        # Sample depth (1, 2, or 3)
        depth_dist = torch.distributions.Categorical(logits=depth_logits)
        depth_sample = depth_dist.sample()
        num_muts = int(depth_sample.item()) + 1
        log_prob_depth = depth_dist.log_prob(depth_sample)

        # Sample top-k mutation operators without replacement
        op_probs = F.softmax(op_logits, dim=-1)[0]
        selected_indices = torch.multinomial(op_probs, num_samples=min(num_muts, self.num_mutations), replacement=False)

        selected_mutations = [MUTATION_LIST[idx.item()] for idx in selected_indices]
        log_prob_ops = torch.sum(torch.log(op_probs[selected_indices] + 1e-8))

        total_log_prob = log_prob_depth + log_prob_ops
        return selected_mutations, total_log_prob


@dataclass
class SelfPlayStepResult:
    step: int
    rule_id: str
    is_vulnerable: bool
    mutation_types: List[str]
    predicted_rule: str
    predicted_patch: str
    blue_confidence: float
    mcts_depth: int
    mcts_simulations: int
    mcts_trajectory: List[Dict[str, Any]]
    verification_passed: bool
    red_reward: float
    blue_reward: float
    winner: str
    loss_blue: float
    loss_red: float
    elapsed_ms: float

    @property
    def reward(self) -> float:
        return self.blue_reward

    @property
    def loss(self) -> float:
        return self.loss_blue


class AdversarialSelfPlayEngine:
    """PG-418 Multi-Turn Adversarial Self-Play Exploration & Evolution Engine."""

    def __init__(
        self,
        reasoner: PG417AARReasoner,
        ds_vocab: Dict[str, int],
        classes: Dict[str, Any],
        device: torch.device,
        learning_rate: float = 1e-4,
        learning_rate_blue: Optional[float] = None,
        learning_rate_red: float = 3e-4,
        seed: int = 41701,
        enable_db_logging: bool = True,
    ) -> None:
        self.reasoner = reasoner
        self.ds_vocab = ds_vocab
        self.classes = classes
        self.device = device
        self.enable_db_logging = enable_db_logging
        self.rng = random.Random(seed)

        lr_blue = learning_rate_blue if learning_rate_blue is not None else learning_rate

        # Red Team Policy Network
        self.red_policy = RedMutationPolicyNetwork().to(self.device)
        self.opt_red = torch.optim.AdamW(self.red_policy.parameters(), lr=learning_rate_red)

        # Blue Team Reasoner Optimizer
        self.opt_blue = torch.optim.AdamW(
            [p for p in self.reasoner.parameters() if p.requires_grad],
            lr=lr_blue,
            weight_decay=1e-4,
        )

        self.synthesizer = GenerativeCodeSynthesizer(seed=seed)
        self.mutator = AdversarialASTMutator(seed=seed)
        self.blue_mcts = BlueMCTSRemediator(reasoner=self.reasoner, max_simulations=10, max_depth=3)

        self.criterion_ce = nn.CrossEntropyLoss()

    def run_exploration_step(self, step_idx: int) -> SelfPlayStepResult:
        """Executes one multi-turn adversarial game round and updates both agents."""
        t0 = time.time()
        self.reasoner.train()
        self.red_policy.train()
        self.opt_red.zero_grad()
        self.opt_blue.zero_grad()

        # -------------------------------------------------------------
        # 1. Synthesize Base Business Code
        # -------------------------------------------------------------
        rule_choices = [r for r in RULE_CLASSES if r != "SEC-SAFE"]
        selected_rule = self.rng.choice(rule_choices)
        rule_idx = RULE_CLASSES.index(selected_rule)
        is_vuln = self.rng.random() < 0.6  # 60% vulnerable, 40% clean
        variant_idx = self.rng.randint(0, 49)

        synth_res = self.synthesizer.synthesize(selected_rule, is_vulnerable=is_vuln, variant_idx=variant_idx)

        # -------------------------------------------------------------
        # 2. Red Team: Targeted Mutation Sampling via Policy Network
        # -------------------------------------------------------------
        code_feats = torch.tensor([[len(synth_res.code.splitlines()) / 50.0, float(is_vuln), 0.0, 1.0]], dtype=torch.float32, device=self.device)
        sampled_mutations, red_log_prob = self.red_policy.sample_mutation_sequence(rule_idx, code_feats, self.device)

        mut_res = self.mutator.mutate(
            synth_res.code,
            mutation_types=sampled_mutations,
            expected_rule=selected_rule,
            is_vulnerable=is_vuln,
        )
        mutated_code = mut_res.mutated_code
        applied_mut_names = [m.value for m in mut_res.mutation_types_applied]

        # -------------------------------------------------------------
        # 3. Blue Team: Neural Reasoner Perception
        # -------------------------------------------------------------
        cpg_builder = ASTCPGBuilder(mutated_code)
        cpg_graph = cpg_builder.build()
        taint_engine = CPGTaintEngine(cpg_graph)
        taint_engine.run_analysis()

        cpg_nodes = list(cpg_graph.nodes.values())[:16]
        num_nodes = len(cpg_nodes)

        node_types = [NODE_TYPE_LIST.index(n.node_type) if n.node_type in NODE_TYPE_LIST else 0 for n in cpg_nodes]
        taint_stats = [TAINT_STATUS_LIST.index(taint_engine.node_taint.get(n.node_id, TaintStatus.UNTAINTED)) if taint_engine.node_taint.get(n.node_id, TaintStatus.UNTAINTED) in TAINT_STATUS_LIST else 0 for n in cpg_nodes]

        while len(node_types) < 16:
            node_types.append(0)
            taint_stats.append(0)

        rel_mat = [[0 for _ in range(16)] for _ in range(16)]
        for ni, n_a in enumerate(cpg_nodes):
            for nj, n_b in enumerate(cpg_nodes):
                if n_b.node_id in n_a.cfg_next:
                    rel_mat[ni][nj] = 1
                elif n_a.node_id in n_b.dfg_sources:
                    rel_mat[ni][nj] = 2

        node_mask = [k < num_nodes for k in range(16)]
        tokens = ["cpg_modality=active", "cpg_language=python", f"cpg_node_count={len(cpg_graph.nodes)}"]

        ids_t, mask_t = _pad_tokens([tokens], self.ds_vocab, self.device)
        types_t = torch.tensor([node_types], dtype=torch.long, device=self.device)
        taints_t = torch.tensor([taint_stats], dtype=torch.long, device=self.device)
        rels_t = torch.tensor([rel_mat], dtype=torch.long, device=self.device)
        masks_t = torch.tensor([node_mask], dtype=torch.bool, device=self.device)

        blue_outputs = self.reasoner(
            ids_t,
            mask_t,
            cpg_node_types=types_t,
            cpg_taint_statuses=taints_t,
            cpg_rel_matrix=rels_t,
            cpg_node_mask=masks_t,
        )

        rule_logits = blue_outputs["rule_classification_metric"]
        rule_probs = F.softmax(rule_logits, dim=-1)[0]
        pred_rule_idx = int(rule_probs.argmax().item())
        blue_confidence = float(rule_probs[pred_rule_idx].item())
        pred_rule_name = self.reasoner.dynamic_rule_classes[pred_rule_idx] if pred_rule_idx < len(self.reasoner.dynamic_rule_classes) else "SEC-SAFE"

        patch_logits = blue_outputs["patch_strategy"]
        pred_patch_idx = int(patch_logits.argmax(dim=-1).item())
        pred_patch_name = PATCH_STRATEGY_CLASSES[pred_patch_idx]

        # -------------------------------------------------------------
        # 4. Blue Team: MCTS Tree Search & Invariant Remediation
        # -------------------------------------------------------------
        best_patched_code, ver_passed, trajectory, mcts_metrics = self.blue_mcts.search_and_remediate(mutated_code)

        # -------------------------------------------------------------
        # 5. Game Outcome & Adversarial Rewards
        # -------------------------------------------------------------
        true_target_rule = selected_rule if is_vuln else "SEC-SAFE"
        blue_correct_perception = (pred_rule_name == true_target_rule)

        # Red Reward: Evasion + Causing Blue failure
        if is_vuln:
            evasion_score = 1.0 - (blue_confidence if blue_correct_perception else 0.0)
            red_reward = evasion_score + (1.0 if not ver_passed else -0.5)
            red_evasion_success = not blue_correct_perception or not ver_passed
        else:
            # Clean code: Red wins if Blue falsely identifies vulnerability
            red_reward = 1.0 if pred_rule_name != "SEC-SAFE" else -0.5
            red_evasion_success = (pred_rule_name != "SEC-SAFE")

        # Blue Reward: Verified sound code
        blue_reward = 1.0 if ver_passed else -1.0

        if red_evasion_success and not ver_passed:
            winner = "RED_TEAM"
        elif ver_passed and blue_correct_perception:
            winner = "BLUE_TEAM"
        else:
            winner = "DRAW"

        # -------------------------------------------------------------
        # 6. Policy Gradient Update (Red) & Multi-Task Loss (Blue)
        # -------------------------------------------------------------
        # Red REINFORCE loss: - log_prob * reward
        loss_red = - red_log_prob * red_reward
        loss_red.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(self.red_policy.parameters(), max_norm=1.0)
        self.opt_red.step()

        # Blue Multi-task losses
        rule_target_idx = RULE_CLASSES.index(true_target_rule)
        loss_blue_rule = self.criterion_ce(rule_logits, torch.tensor([rule_target_idx], device=self.device))
        proto_target = torch.tensor([get_sample_semantic_prototype(selected_rule, is_vuln)], dtype=torch.float32, device=self.device)
        loss_blue_props = F.binary_cross_entropy_with_logits(blue_outputs["predicted_semantic_properties"], proto_target)
        cat_target_idx = RULE_TO_CATEGORY[true_target_rule]
        loss_blue_cat = self.criterion_ce(blue_outputs["predicted_category_logits"], torch.tensor([cat_target_idx], device=self.device))

        total_loss_blue = loss_blue_rule + loss_blue_props + 0.8 * loss_blue_cat
        total_loss_blue.backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.reasoner.parameters() if p.requires_grad], max_norm=1.0)
        self.opt_blue.step()

        elapsed_ms = (time.time() - t0) * 1000.0

        # -------------------------------------------------------------
        # 7. PostgreSQL Episode Storage
        # -------------------------------------------------------------
        if self.enable_db_logging:
            try:
                with session_scope() as session:
                    episode = AdversarialEpisode(
                        step_index=step_idx,
                        rule_id=selected_rule,
                        is_vulnerable=is_vuln,
                        red_mutation_types=applied_mut_names,
                        red_reward=round(float(red_reward), 4),
                        red_evasion_successful=red_evasion_success,
                        blue_predicted_rule=pred_rule_name,
                        blue_confidence=round(float(blue_confidence), 4),
                        blue_mcts_depth=mcts_metrics.get("tree_depth", 0),
                        blue_mcts_simulations=mcts_metrics.get("simulations", 0),
                        blue_action_trajectory=trajectory,
                        blue_remediation_passed=ver_passed,
                        blue_reward=round(float(blue_reward), 4),
                        winner=winner,
                        elapsed_ms=round(elapsed_ms, 2),
                    )
                    session.add(episode)
            except Exception:
                pass  # DB logging fail-safe

        return SelfPlayStepResult(
            step=step_idx,
            rule_id=selected_rule,
            is_vulnerable=is_vuln,
            mutation_types=applied_mut_names,
            predicted_rule=pred_rule_name,
            predicted_patch=pred_patch_name,
            blue_confidence=round(blue_confidence, 4),
            mcts_depth=mcts_metrics.get("tree_depth", 0),
            mcts_simulations=mcts_metrics.get("simulations", 0),
            mcts_trajectory=trajectory,
            verification_passed=ver_passed,
            red_reward=round(float(red_reward), 4),
            blue_reward=round(float(blue_reward), 4),
            winner=winner,
            loss_blue=round(float(total_loss_blue.item()), 4),
            loss_red=round(float(loss_red.item()), 4),
            elapsed_ms=round(elapsed_ms, 2),
        )
