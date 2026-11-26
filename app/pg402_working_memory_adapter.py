"""PG-402-WMCG: Working Memory and Causal Generalization Reasoner.

This module implements the minimal, order-sensitive residual memory adapter (MinimalOrderedMemoryAdapter)
and reasoner (PG402WMCGReasoner) extending PG-400/401 with causal working memory.

Constraints:
  - Backbone transformer encoder, hierarchical heads, and output slot heads are FROZEN.
  - PG-401 Selective Projector is FROZEN.
  - Zero new classification heads or rule heads.
  - Only existing causal memory/contradiction/action adapters and the minimal ordered memory adapter
    are trainable according to the active ablation.

No network, Docker, real target, browser runtime, HTTP wire, or holdout fitting.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from app.pg295_causal_moe import CausalMoEConfig
from app.pg394_long_horizon import ALL_SLOT_ORDER
from app.pg400_hierarchical_bundle import HierarchicalBundleReasoner
from app.pg401_selective_projector import SelectiveProjector

MODEL_ARCHITECTURE_PG402 = "pg402_working_memory_causal_reasoner"


class MinimalOrderedMemoryAdapter(nn.Module):
    """Minimal, order-sensitive residual working memory adapter.

    Takes ordered history observation hidden states and injects a residual representation
    into the causal context state (d_model=128) without adding any decision heads.
    """

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.d_model = d_model
        self.history_gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=1,
            batch_first=True,
        )
        self.combiner = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )
        # Zero-initialize the final projection to ensure exact baseline identity at init
        nn.init.zeros_(self.combiner[-1].weight)
        nn.init.zeros_(self.combiner[-1].bias)

    def forward(
        self,
        h_causal: torch.Tensor,
        history_embeddings: torch.Tensor,
        history_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            h_causal: (B, d_model) base causal context state from transformer
            history_embeddings: (B, L_hist, d_model) token embeddings of ordered history
            history_mask: optional (B, L_hist) binary mask

        Returns:
            (B, d_model) enhanced causal context state
        """
        batch_size = h_causal.shape[0]
        device = h_causal.device

        if history_embeddings.shape[1] == 0:
            return h_causal

        # Process ordered history through GRU
        gru_out, h_n = self.history_gru(history_embeddings)
        h_mem = h_n.squeeze(0)  # (B, d_model)

        # Compute residual update
        fused = torch.cat([h_causal, h_mem], dim=-1)  # (B, 2 * d_model)
        residual = self.combiner(fused)  # (B, d_model)

        return h_causal + residual


class PG402WMCGReasoner(HierarchicalBundleReasoner):
    """Hierarchical Causal Reasoner augmented with Minimal Ordered Working Memory."""

    def __init__(
        self,
        *args: Any,
        vocabulary: Mapping[str, int],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, vocabulary=vocabulary, **kwargs)
        d_model = int(self.state_projection[-1].normalized_shape[0])
        self.minimal_ordered_memory = MinimalOrderedMemoryAdapter(d_model=d_model)
        self.aux_memory_combiner = nn.Linear(
            self.causal_memory_adapter.out_features + self.causal_contradiction_adapter.out_features,
            d_model,
        )
        nn.init.zeros_(self.aux_memory_combiner.weight)
        nn.init.zeros_(self.aux_memory_combiner.bias)
        self.register_buffer(
            "history_obs_ids_tensor",
            torch.tensor(self.history_observation_ids or [], dtype=torch.long),
        )
        self.selective_projector: SelectiveProjector | None = None

    def set_selective_projector(self, projector: SelectiveProjector) -> None:
        self.selective_projector = projector

    def forward(
        self,
        context_ids: torch.Tensor,
        context_mask: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
        teacher_forcing_labels: Mapping[str, torch.Tensor] | None = None,
        use_ordered_memory: bool = True,
        shuffled_history: bool = False,
    ) -> dict[str, Any]:
        """Forward pass with ordered working memory residual injection."""
        batch_size = context_ids.shape[0]
        device = context_ids.device

        # 1. Forward base hierarchical reasoner
        outputs = super().forward(
            context_ids,
            context_mask,
            labels=labels,
            teacher_forcing_labels=teacher_forcing_labels,
        )

        h_causal = outputs["causal_context_state"]  # (B, d_model)

        # Connect existing causal memory & contradiction adapters into representation
        mem_logits = self.causal_memory_adapter(h_causal)
        contra_logits = self.causal_contradiction_adapter(h_causal)
        h_aux_mem = self.aux_memory_combiner(torch.cat([mem_logits, contra_logits], dim=-1))
        h_causal = h_causal + h_aux_mem

        # 2. Extract ordered history observation token embeddings from backbone encoder
        if use_ordered_memory and self.history_observation_ids:
            h_seq, _ = self.backbone.forward_hidden(context_ids, valid_mask=context_mask)  # (B, L, d_model)

            if self.history_obs_ids_tensor.device != device:
                self.history_obs_ids_tensor = self.history_obs_ids_tensor.to(device)
            hist_mask = torch.isin(context_ids, self.history_obs_ids_tensor)  # (B, L)

            hist_counts = hist_mask.sum(dim=1)
            max_hist_len = int(hist_counts.max().item())

            if max_hist_len > 0:
                hist_tensor = torch.zeros(batch_size, max_hist_len, h_causal.shape[-1], device=device)
                for b in range(batch_size):
                    b_pos = hist_mask[b].nonzero(as_tuple=False).flatten()
                    if shuffled_history and len(b_pos) > 1:
                        b_pos = b_pos.flip(0)
                    if len(b_pos) > 0:
                        hist_tensor[b, : len(b_pos)] = h_seq[b, b_pos]

                h_causal = self.minimal_ordered_memory(h_causal, hist_tensor)

        h_delta = h_causal - outputs["causal_context_state"]

        # Inject residual back into causal outputs and DAG states
        outputs["causal_context_state"] = h_causal
        outputs["h_level1"] = outputs["h_level1"] + h_delta
        outputs["h_level2"] = outputs["h_level2"] + h_delta
        outputs["h_level3"] = outputs["h_level3"] + h_delta

        # Update slot heads with memory residual
        for slot in ALL_SLOT_ORDER:
            if slot == "next_action":
                outputs[slot] = outputs[slot] + self.slot_heads[slot](h_delta)
            elif slot in ("safe_to_send", "repair_action", "ask_reason"):
                outputs[slot] = outputs[slot] + self.level2_heads[slot](h_delta)
            else:
                outputs[slot] = outputs[slot] + self.level3_heads[slot](h_delta)

        return outputs

    def predict_with_spr(
        self,
        context_ids: torch.Tensor,
        context_mask: torch.Tensor,
        ablation_id: str = "A3_minimum_edit_selective_projection",
        *,
        context_sufficiency: Sequence[str] | None = None,
        context_tokens: Sequence[Sequence[str]] | None = None,
        shuffled_history: bool = False,
    ) -> dict[str, Any]:
        """Predict and project output through frozen PG-401 Selective Projector."""
        outputs = self.forward(
            context_ids,
            context_mask,
            use_ordered_memory=True,
            shuffled_history=shuffled_history,
        )
        slot_logits = {slot: outputs[slot] for slot in ALL_SLOT_ORDER}

        if self.selective_projector is not None:
            reverse_classes = {
                slot: {int(idx): str(val) for val, idx in self.selective_projector.dictionary.classes[slot].items()}
                for slot in ALL_SLOT_ORDER
            }
            raw_predictions = []
            for b_idx in range(context_ids.shape[0]):
                raw_predictions.append({
                    slot: reverse_classes[slot][int(outputs[slot][b_idx].argmax().item())]
                    for slot in ALL_SLOT_ORDER
                })

            proj_res = self.selective_projector.project_ablation(
                ablation_id,
                slot_logits,
                raw_predictions,
                context_sufficiency=context_sufficiency,
                context_tokens=context_tokens,
            )
            outputs["projected_slots"] = proj_res["predictions"]
            outputs["energy_margins"] = proj_res["energy_margins"]
            outputs["projection_applied"] = proj_res["projection_applied"]

        return outputs


def configure_pg402_trainable_parameters(
    model: PG402WMCGReasoner,
    ablation: str,
) -> list[nn.Parameter]:
    """Configure requires_grad strictly based on the active ablation."""
    for p in model.parameters():
        p.requires_grad_(False)

    trainable_params: list[nn.Parameter] = []

    if ablation == "A0_frozen_pg401":
        # All frozen
        return trainable_params

    elif ablation == "A1_existing_memory_only":
        # Only existing memory & contradiction adapters
        for module in (model.causal_memory_adapter, model.causal_contradiction_adapter, model.aux_memory_combiner):
            for p in module.parameters():
                p.requires_grad_(True)
                trainable_params.append(p)

    elif ablation == "A2_causal_action_only":
        # Only causal action adapters
        for module in model.causal_action_adapters.values():
            for p in module.parameters():
                p.requires_grad_(True)
                trainable_params.append(p)

    elif ablation == "A3_minimal_ordered_memory":
        # Existing memory + contradiction + minimal ordered memory adapter
        for module in (
            model.causal_memory_adapter,
            model.causal_contradiction_adapter,
            model.aux_memory_combiner,
            model.minimal_ordered_memory,
        ):
            for p in module.parameters():
                p.requires_grad_(True)
                trainable_params.append(p)

    else:
        raise ValueError(f"Unknown ablation: {ablation}")

    return trainable_params


__all__ = [
    "MODEL_ARCHITECTURE_PG402",
    "MinimalOrderedMemoryAdapter",
    "PG402WMCGReasoner",
    "configure_pg402_trainable_parameters",
]
