"""PG-400 Hierarchical Causal Bundle Reasoner & Residual Architecture.

This model extends PG-395 with a 3-level hierarchical causal DAG:
  Level 1 (Meta-Action): decision_mode, next_action
  Level 2 (Guard & Strategy): safe_to_send, repair_action, ask_reason
  Level 3 (Variant & Goals): probe_variant_ref, observation_goal, belief_update, value_bucket

It is mathematically guaranteed to eliminate action-bundle conflicts when paired
with the CanonicalBundleProjector.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from app.pg394_long_horizon import ALL_SLOT_ORDER, SLOT_ORDER
from app.pg394_lh_memory_contrast import CONTRADICTION_STATE_ORDER, MEMORY_STATE_ORDER
from app.pg394_lh_v9_branch_consistency import DECISION_MODE_ORDER
from app.pg395_causal_conditioned import CAUSAL_PREFIXES, CausalConditionedReasoner
from app.pg400_bundle_projector import (
    ASK_LIKE_ACTIONS,
    BundleConsensusProjector,
    CanonicalBundleDictionary,
    WIRE_SEND_ACTIONS,
)

MODEL_ARCHITECTURE = "pg400_hierarchical_causal_bundle_reasoner"


class HierarchicalBundleReasoner(CausalConditionedReasoner):
    """Hierarchical Causal Bundle Reasoner with multi-level DAG conditioning."""

    def __init__(
        self,
        *args: Any,
        vocabulary: Mapping[str, int],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, vocabulary=vocabulary, **kwargs)
        d_model = int(self.state_projection[-1].normalized_shape[0])
        slot_classes = kwargs["slot_classes"]

        # Level 1 embeddings (next_action)
        num_next_actions = len(slot_classes.get("next_action", {}))
        self.next_action_emb = nn.Linear(num_next_actions, d_model // 2)

        # Level 2 DAG Adapter: conditioned on [h_causal, next_action_emb]
        self.level2_adapter = nn.Sequential(
            nn.Linear(d_model + d_model // 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )

        # Level 2 outputs
        self.level2_heads = nn.ModuleDict({
            "safe_to_send": nn.Linear(d_model, len(slot_classes.get("safe_to_send", {}))),
            "repair_action": nn.Linear(d_model, len(slot_classes.get("repair_action", {}))),
            "ask_reason": nn.Linear(d_model, len(slot_classes.get("ask_reason", {}))),
        })

        # Level 2 embeddings for Level 3 conditioning (safe_to_send, repair_action)
        num_safe = len(slot_classes.get("safe_to_send", {}))
        num_repair = len(slot_classes.get("repair_action", {}))
        self.level2_state_emb = nn.Linear(num_safe + num_repair, d_model // 2)

        # Level 3 DAG Adapter: conditioned on [h_level2, level2_state_emb]
        self.level3_adapter = nn.Sequential(
            nn.Linear(d_model + d_model // 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )

        # Level 3 outputs
        self.level3_heads = nn.ModuleDict({
            "probe_variant_ref": nn.Linear(d_model, len(slot_classes.get("probe_variant_ref", {}))),
            "observation_goal": nn.Linear(d_model, len(slot_classes.get("observation_goal", {}))),
            "belief_update": nn.Linear(d_model, len(slot_classes.get("belief_update", {}))),
            "value_bucket": nn.Linear(d_model, len(slot_classes.get("value_bucket", {}))),
        })

        # Zero-initialize the residual adapters
        for head in self.level2_heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        for head in self.level3_heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.zeros_(self.level2_adapter[-1].weight)
        nn.init.zeros_(self.level2_adapter[-1].bias)
        nn.init.zeros_(self.level3_adapter[-1].weight)
        nn.init.zeros_(self.level3_adapter[-1].bias)

        # Optional bundle projector
        self.projector: BundleConsensusProjector | None = None

    def set_projector(self, projector: BundleConsensusProjector) -> None:
        self.projector = projector

    def forward(
        self,
        context_ids: torch.Tensor,
        context_mask: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
        teacher_forcing_labels: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Forward pass with 3-level hierarchical causal DAG conditioning."""
        # 1. Base causal conditioning
        outputs = super().forward(context_ids, context_mask, labels=labels)
        h_causal = outputs["causal_context_state"]  # (B, d_model)

        # 2. Level 1: Meta Decision (next_action logits already in outputs["next_action"])
        next_action_logits = outputs["next_action"]  # (B, C_action)

        if teacher_forcing_labels is not None and "next_action" in teacher_forcing_labels:
            # Training with teacher forcing
            num_classes = next_action_logits.shape[-1]
            next_action_probs = F.one_hot(teacher_forcing_labels["next_action"], num_classes).float()
        else:
            # Inference / soft conditioning
            next_action_probs = F.softmax(next_action_logits, dim=-1)

        next_action_feat = self.next_action_emb(next_action_probs)
        h_level2 = h_causal + self.level2_adapter(torch.cat((h_causal, next_action_feat), dim=-1))

        # 3. Level 2: Guard & Strategy
        for slot in ("safe_to_send", "repair_action", "ask_reason"):
            outputs[slot] = outputs[slot] + self.level2_heads[slot](h_level2)

        safe_logits = outputs["safe_to_send"]
        repair_logits = outputs["repair_action"]

        if teacher_forcing_labels is not None and "safe_to_send" in teacher_forcing_labels and "repair_action" in teacher_forcing_labels:
            safe_probs = F.one_hot(teacher_forcing_labels["safe_to_send"], safe_logits.shape[-1]).float()
            repair_probs = F.one_hot(teacher_forcing_labels["repair_action"], repair_logits.shape[-1]).float()
        else:
            safe_probs = F.softmax(safe_logits, dim=-1)
            repair_probs = F.softmax(repair_logits, dim=-1)

        level2_feat = self.level2_state_emb(torch.cat((safe_probs, repair_probs), dim=-1))
        h_level3 = h_level2 + self.level3_adapter(torch.cat((h_level2, level2_feat), dim=-1))

        # 4. Level 3: Variant & Goals
        for slot in ("probe_variant_ref", "observation_goal", "belief_update", "value_bucket"):
            outputs[slot] = outputs[slot] + self.level3_heads[slot](h_level3)

        outputs["h_level1"] = h_causal
        outputs["h_level2"] = h_level2
        outputs["h_level3"] = h_level3

        return outputs

    def predict_consistent(
        self,
        context_ids: torch.Tensor,
        context_mask: torch.Tensor,
        *,
        context_sufficiency: Sequence[str] | None = None,
        context_tokens: Sequence[Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Inference with Bundle Consensus Projector ensuring 0% action-bundle conflicts."""
        outputs = self.forward(context_ids, context_mask)
        slot_logits = {slot: outputs[slot] for slot in ALL_SLOT_ORDER}
        bundle_logits = outputs.get("action_bundle")

        if self.projector is not None:
            projection = self.projector(
                slot_logits,
                bundle_logits,
                context_sufficiency=context_sufficiency,
                context_tokens=context_tokens,
            )
            outputs["projected_slots"] = projection["projected_slots"]
            outputs["projected_bundle_index"] = projection["bundle_index"]
            outputs["projected_bundle_scores"] = projection["bundle_scores"]

        return outputs


def trainable_only_pg400(model: HierarchicalBundleReasoner) -> None:
    """Freeze PG-394 backbone and expose causal + hierarchical adapters."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    modules = (
        model.causal_adapter,
        model.causal_action_adapters,
        model.causal_bundle_adapter,
        model.causal_decision_adapter,
        model.causal_memory_adapter,
        model.causal_contradiction_adapter,
        model.next_action_emb,
        model.level2_adapter,
        model.level2_heads,
        model.level2_state_emb,
        model.level3_adapter,
        model.level3_heads,
    )
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)


def energy_consistency_loss(
    slot_logits: Mapping[str, torch.Tensor],
    target_bundle_indices: torch.Tensor,
    dictionary: CanonicalBundleDictionary,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Joint canonical bundle cross-entropy consistency loss."""
    first = next(iter(slot_logits.values()))
    device = first.device
    batch_size = first.shape[0]

    slot_log_probs: list[torch.Tensor] = []
    for i, slot in enumerate(ALL_SLOT_ORDER):
        log_p = F.log_softmax(slot_logits[slot].float(), dim=-1)
        indices = dictionary.slot_indices_tensor[:, i].to(device)
        gathered = torch.gather(log_p, 1, indices.unsqueeze(0).expand(batch_size, -1))
        slot_log_probs.append(gathered)

    joint_scores = torch.stack(slot_log_probs, dim=0).mean(dim=0)  # (B, K)
    loss = F.cross_entropy(joint_scores / temperature, target_bundle_indices)
    return loss


__all__ = [
    "HierarchicalBundleReasoner",
    "MODEL_ARCHITECTURE",
    "energy_consistency_loss",
    "trainable_only_pg400",
]
