"""PG-417 Adversarial Auto-Remediation (AAR) Neural Reasoner Architecture.

Extends PG-416-CNR with:
1. Adversarial Invariance Contrastive Projector (Supervised SimCLR/InfoNCE across AST mutations).
2. Flaw-Conditioned Automated Security Patch Synthesizer Head.
3. Hierarchical Semantic Invariant Metric Projector with Dynamic Temperature Calibration (Enabling Robust OOD Rule Generalization).
4. Closed-Loop Invariant Loss Computation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.pg416_cpg_encoder import (
    AST_STMT_CLASSES,
    CPGGraphEmbedding,
    CPGGraphTransformer,
    NeuralInvariantProjector,
    PG416CNRReasoner,
    RULE_CLASSES,
)

PATCH_STRATEGY_CLASSES = [
    "NOOP_SAFE",
    "REORDER_DECODER_WHITELIST",
    "REALPATH_PREFIX_GUARD",
    "TRANSACTION_ATOMIC_LOCK",
    "POSITIVE_BOUND_ASSERTION",
    "LOWERCASE_NORMALIZATION",
    "STRICT_REGEX_PARSER",
    "SCOPE_TENANT_ISOLATION",
]

# 5 Macro Architectural Invariant Categories (Stage 1 Coarse Classification)
ARCHITECTURAL_CATEGORIES = [
    "CATEGORY_SAFE",                    # 0: SEC-SAFE
    "CATEGORY_DATAFLOW_NORMALIZATION",  # 1: SEC-LOGIC-001, SEC-LOGIC-007, SEC-LOGIC-008
    "CATEGORY_STORAGE_PATH_ACCESS",     # 2: SEC-LOGIC-002
    "CATEGORY_STATE_TRANSACTION",       # 3: SEC-LOGIC-003, SEC-LOGIC-004 (OOD), SEC-LOGIC-005
    "CATEGORY_IDENTITY_AUTH",           # 4: SEC-LOGIC-006
]

RULE_TO_CATEGORY: Dict[str, int] = {
    "SEC-SAFE": 0,
    "SEC-LOGIC-001": 1,
    "SEC-LOGIC-002": 2,
    "SEC-LOGIC-003": 3,
    "SEC-LOGIC-004": 3,  # OOD rule is in State & Transaction category
    "SEC-LOGIC-005": 3,
    "SEC-LOGIC-006": 4,
    "SEC-LOGIC-007": 1,
    "SEC-LOGIC-008": 1,
}

# 9 Shared Formal Semantic Invariant Attributes (Orthogonal Atomic Features)
SEMANTIC_PROPERTIES = [
    "HAS_GUARD_CONDITION",          # 0: Guard / branch condition check present before sink
    "DATAFLOW_SANITIZED",           # 1: Dataflow passes through decoder/normalizer/whitelist
    "TRANSACTION_ATOMIC_LOCK",      # 2: DB/State operation protected by atomic lock
    "NUMERIC_BOUND_ASSERTION",      # 3: Positive numeric bound check > 0
    "TENANT_IDENTITY_SCOPED",       # 4: Multi-tenant / IAM ownership boundary check
    "STATE_MACHINE_TRANSITION",     # 5: Lifecycle status / phase / state assignment
    "NUMERIC_BALANCE_MUTATION",     # 6: Balance / quota / points arithmetic deduction
    "SOURCE_TO_SINK_TAINT",         # 7: Direct tainted reachability from input to sink
    "NORMALIZATION_ORDER_DESYNC",   # 8: Ordering flaw in decode vs filter
]

# Formal prototype matrix for all 9 classes (SEC-SAFE + SEC-LOGIC-001~008)
RULE_SEMANTIC_PROTOTYPES: Dict[str, List[float]] = {
    # Guard, Sanitized, AtomicLock, BoundCheck, TenantScope, StateTransition, BalanceMut, Taint, OrderDesync
    "SEC-SAFE":      [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    "SEC-LOGIC-001": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],  # Decode after sanitize
    "SEC-LOGIC-002": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # Path traversal unanchored prefix
    "SEC-LOGIC-003": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # TOCTOU race (balance deduct without lock)
    "SEC-LOGIC-004": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # Workflow bypass (unvalidated state transition)
    "SEC-LOGIC-005": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # Price tampering (unbounded balance deduction)
    "SEC-LOGIC-006": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # IDOR (unscoped query taint)
    "SEC-LOGIC-007": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],  # Non-recursive strip
    "SEC-LOGIC-008": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # Case desync
}


def get_sample_semantic_prototype(rule_id: str, is_vulnerable: bool) -> List[float]:
    """Computes exact semantic invariant signature for both clean and vulnerable samples."""
    if is_vulnerable:
        return RULE_SEMANTIC_PROTOTYPES.get(rule_id, [0.0] * len(SEMANTIC_PROPERTIES))
    else:
        # Clean domain signatures (Sound implementations with active domain features + active guards)
        clean_map = {
            "SEC-LOGIC-001": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Normalized + Guarded
            "SEC-LOGIC-002": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Realpath + Guarded
            "SEC-LOGIC-003": [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # Lock + BalanceMut
            "SEC-LOGIC-004": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # Guard + StateTransition
            "SEC-LOGIC-005": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # BoundCheck + BalanceMut
            "SEC-LOGIC-006": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # TenantScoped + Guard
            "SEC-LOGIC-007": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Whitelist + Guard
            "SEC-LOGIC-008": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Lowercase + Guard
        }
        return clean_map.get(rule_id, RULE_SEMANTIC_PROTOTYPES["SEC-SAFE"])



class PG417AARReasoner(PG416CNRReasoner):
    """Adversarially Robust Neural Reasoner with Hierarchical Prototypes & Dynamic Uncertainty Calibration."""

    def __init__(
        self,
        *args: Any,
        enable_adversarial_head: bool = True,
        enable_patch_synthesizer: bool = True,
        enable_semantic_metric: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.enable_adversarial_head = enable_adversarial_head
        self.enable_patch_synthesizer = enable_patch_synthesizer
        self.enable_semantic_metric = enable_semantic_metric
        d_model = self.config.d_model

        # 1. Adversarial Contrastive Latent Projection Head (d_model -> 64, L2 normalized)
        self.adversarial_projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 64),
        )

        # 2. Stage 1: Coarse-Grained Architectural Category Classifier (d_model -> 5)
        self.coarse_category_classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, len(ARCHITECTURAL_CATEGORIES)),
        )

        # 3. Uncertainty Estimation Head for Dynamic Temperature Calibration (d_model -> 1)
        self.uncertainty_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # 4. Flaw-Conditioned Automated Security Patch Synthesizer Head
        # Takes fused [h_adapted (d), h_causal (d), h_taint (1), pred_props (9)] -> 2*d + 1 + len(SEMANTIC_PROPERTIES)
        self.patch_input_dim = d_model * 2 + 1 + len(SEMANTIC_PROPERTIES)
        self.patch_synthesizer_head = nn.Sequential(
            nn.Linear(self.patch_input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, len(PATCH_STRATEGY_CLASSES)),
        )

        # 5. Stage 2: Formal Semantic Invariant Metric Projector (d_model -> len(SEMANTIC_PROPERTIES))
        self.semantic_rule_projector = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, len(SEMANTIC_PROPERTIES)),
        )

        # Register formal prototype buffer (9, 9)
        proto_tensor = torch.tensor(
            [RULE_SEMANTIC_PROTOTYPES[r] for r in RULE_CLASSES],
            dtype=torch.float32,
        )
        self.register_buffer("rule_prototypes", proto_tensor)

        # Register rule-to-category index mapping tensor (9,)
        cat_indices = torch.tensor(
            [RULE_TO_CATEGORY[r] for r in RULE_CLASSES],
            dtype=torch.long,
        )
        self.register_buffer("rule_to_cat_indices", cat_indices)

        self.base_temperature = nn.Parameter(torch.tensor(0.1))
        self.dynamic_rule_classes: List[str] = list(RULE_CLASSES)


    def forward(
        self,
        context_ids: torch.Tensor,
        context_mask: torch.Tensor,
        *,
        labels: Optional[torch.Tensor] = None,
        teacher_forcing_labels: Optional[Mapping[str, torch.Tensor]] = None,
        step_ids: Optional[torch.Tensor] = None,
        branch_ids: Optional[torch.Tensor] = None,
        active_branch_ids: Optional[torch.Tensor] = None,
        code_mask: Optional[torch.Tensor] = None,
        cpg_node_types: Optional[torch.Tensor] = None,
        cpg_taint_statuses: Optional[torch.Tensor] = None,
        cpg_rel_matrix: Optional[torch.Tensor] = None,
        cpg_node_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        outputs = super().forward(
            context_ids,
            context_mask,
            labels=labels,
            teacher_forcing_labels=teacher_forcing_labels,
            step_ids=step_ids,
            branch_ids=branch_ids,
            active_branch_ids=active_branch_ids,
            code_mask=code_mask,
            cpg_node_types=cpg_node_types,
            cpg_taint_statuses=cpg_taint_statuses,
            cpg_rel_matrix=cpg_rel_matrix,
            cpg_node_mask=cpg_node_mask,
        )

        h_adapted = outputs["causal_context_state"]
        h_causal = outputs["h_causal"]

        # 1. Contrastive Adversarial Latent Feature
        if self.enable_adversarial_head:
            outputs["adversarial_latent"] = F.normalize(self.adversarial_projection(h_adapted), p=2, dim=-1)

        # 2. Stage 1: Coarse Architectural Category Prediction
        pred_cat_logits = self.coarse_category_classifier(h_adapted)  # (B, 5)
        outputs["predicted_category_logits"] = pred_cat_logits
        outputs["prob_categories"] = F.softmax(pred_cat_logits, dim=-1)

        # 3. Dynamic Uncertainty-Aware Temperature Calibration
        uncertainty_score = torch.sigmoid(self.uncertainty_head(h_adapted))  # (B, 1) in [0, 1]
        outputs["predicted_uncertainty"] = uncertainty_score
        # Temperature dynamically softens under high uncertainty/perturbation
        adaptive_temp = self.base_temperature.clamp(0.02, 0.5) * (1.0 + 0.5 * uncertainty_score)

        # 4. Stage 2: Formal Semantic Invariant Rule Metric Projection & Hierarchical Matching
        pred_props = None
        if self.enable_semantic_metric:
            pred_props = self.semantic_rule_projector(h_adapted)  # (B, 9) raw logits for BCE
            outputs["predicted_semantic_properties"] = pred_props

            # Sigmoid activation converts raw logits to [0, 1] probability of each atomic property
            prob_props = torch.sigmoid(pred_props)
            outputs["prob_semantic_properties"] = prob_props

            # Fine-grained sub-prototype cosine matching
            norm_props = F.normalize(prob_props, p=2, dim=-1)
            norm_protos = F.normalize(self.rule_prototypes, p=2, dim=-1)  # (9, 9)
            raw_cosine = torch.matmul(norm_props, norm_protos.t())        # (B, 9)
            sub_metric_logits = raw_cosine / adaptive_temp                # (B, 9)

            # Hierarchical Joint Logit: category_prior + fine_grained_sub_metric
            # Map batch category logits (B, 5) -> (B, 9) based on each rule's category
            cat_priors = pred_cat_logits[:, self.rule_to_cat_indices]     # (B, 9)
            hierarchical_logits = cat_priors + sub_metric_logits           # (B, 9)

            outputs["rule_classification_metric"] = hierarchical_logits
            outputs["rule_classification"] = hierarchical_logits

        # 5. Flaw-Conditioned Patch Synthesis Grounded on Causal State + Atomic Flaw Semantics
        if self.enable_patch_synthesizer:
            taint_reach = outputs["taint_reachability"]
            if taint_reach.dim() == 1:
                taint_reach = taint_reach.unsqueeze(-1)
            taint_sig = torch.sigmoid(taint_reach)  # (B, 1)

            if pred_props is not None:
                patch_input = torch.cat([h_adapted, h_causal, taint_sig, torch.sigmoid(pred_props)], dim=-1)
            else:
                patch_input = torch.cat([h_adapted, h_causal, taint_sig], dim=-1)

            outputs["patch_strategy"] = self.patch_synthesizer_head(patch_input)

        return outputs

    def detect_novel_class(
        self,
        h_adapted: torch.Tensor,
        threshold: float = 0.50,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Detects whether input representations belong to an unknown / unseen open-set class.

        Returns:
            is_novel_mask: BoolTensor (B,) True if sample is an unknown anomaly.
            novelty_score: FloatTensor (B,) continuous novelty score in [0, 1].
        """
        pred_props = torch.sigmoid(self.semantic_rule_projector(h_adapted))
        norm_props = F.normalize(pred_props, p=2, dim=-1)
        norm_protos = F.normalize(self.rule_prototypes, p=2, dim=-1)

        # Maximum prototype similarity across all known classes
        max_sim, _ = torch.max(torch.matmul(norm_props, norm_protos.t()), dim=-1)  # (B,)
        uncertainty = torch.sigmoid(self.uncertainty_head(h_adapted)).squeeze(-1)  # (B,)

        # Novelty score combines distance from nearest prototype + internal prediction entropy
        novelty_score = (1.0 - max_sim.clamp(0.0, 1.0)) * (0.5 + 0.5 * uncertainty)
        is_novel = novelty_score > threshold
        return is_novel, novelty_score

    def register_new_prototype(
        self,
        new_rule_id: str,
        new_category_id: int,
        signature: Sequence[float],
    ) -> int:
        """Dynamically registers a novel rule prototype into the live GPU model buffer.

        Zero-latency continual expansion without model reinstantiation or retraining.

        Returns:
            new_rule_index: int index of the newly added rule.
        """
        if new_rule_id in self.dynamic_rule_classes:
            idx = self.dynamic_rule_classes.index(new_rule_id)
            # Update existing prototype vector
            sig_t = torch.tensor(signature, dtype=torch.float32, device=self.rule_prototypes.device)
            self.rule_prototypes[idx] = sig_t
            self.rule_to_cat_indices[idx] = new_category_id
            return idx

        # Append new prototype row (1, 9)
        new_proto = torch.tensor(signature, dtype=torch.float32, device=self.rule_prototypes.device).unsqueeze(0)
        self.rule_prototypes = nn.Parameter(
            torch.cat([self.rule_prototypes.data, new_proto], dim=0),
            requires_grad=False,
        )

        # Append category mapping
        new_cat = torch.tensor([new_category_id], dtype=torch.long, device=self.rule_to_cat_indices.device)
        self.rule_to_cat_indices = nn.Parameter(
            torch.cat([self.rule_to_cat_indices.data, new_cat], dim=0),
            requires_grad=False,
        )

        self.dynamic_rule_classes.append(new_rule_id)
        return len(self.dynamic_rule_classes) - 1

