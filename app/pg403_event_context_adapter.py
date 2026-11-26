"""PG-403-CXI: Context Identifiability & Event History Adapter.

Implements packed/masked history memory adapter ensuring:
- Invariance to variable padding lengths (diff <= 1e-6)
- Batch composition invariance (invariance = 1.0)
- Zero gradient contribution from padding positions
- Frozen PG-400 backbone/DAG heads and PG-401 selective projector
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.pg295_causal_moe import CausalMoEConfig
from app.pg394_long_horizon import ALL_SLOT_ORDER
from app.pg401_selective_projector import SelectiveProjector
from app.pg402_working_memory_adapter import PG402WMCGReasoner

MODEL_ARCHITECTURE_PG403 = "pg403-cxi-context-identifiability-v1"


class MaskedOrderedMemoryAdapter(nn.Module):
    """Order-sensitive history memory adapter with exact padding/mask invariance."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.d_model = d_model
        self.history_gru = nn.GRU(d_model, d_model, batch_first=True)
        self.combiner = nn.Linear(d_model * 2, d_model)
        # Residual identity init at t=0
        nn.init.zeros_(self.combiner.weight)
        nn.init.zeros_(self.combiner.bias)

    def forward(
        self,
        h_causal: torch.Tensor,
        h_history: torch.Tensor,
        history_mask: torch.Tensor | None = None,
        *,
        use_legacy_padding: bool = False,
    ) -> torch.Tensor:
        """Forward pass with history memory residual injection.

        Args:
            h_causal: Base causal representation tensor (B, d_model).
            h_history: History token representations (B, T, d_model).
            history_mask: Boolean/float mask indicating valid tokens (B, T).
            use_legacy_padding: If True, uses unmasked last-step indexing (reproducing PG-402).
        """
        batch_size, seq_len, d_model = h_history.shape
        if seq_len == 0:
            return h_causal

        if use_legacy_padding:
            gru_out, _ = self.history_gru(h_history)
            h_hist_last = gru_out[:, -1, :]
            combined = self.combiner(torch.cat([h_causal, h_hist_last], dim=-1))
            return h_causal + combined

        # Proper packed / masked extraction
        if history_mask is None:
            history_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=h_history.device)
        else:
            history_mask = history_mask.bool()

        lengths = history_mask.sum(dim=1).long()  # (B,)

        if lengths.max() == 0:
            return h_causal

        # Zero out padding token embeddings before GRU to prevent state bleed
        masked_h_history = h_history * history_mask.unsqueeze(-1).to(h_history.dtype)

        gru_out, _ = self.history_gru(masked_h_history)  # (B, T, d_model)

        # Extract hidden state at exact valid length for each sample
        h_hist_last = torch.zeros(batch_size, d_model, device=h_history.device, dtype=h_history.dtype)
        valid_indices = (lengths > 0).nonzero(as_tuple=False).flatten()

        for b_idx in valid_indices:
            last_pos = lengths[b_idx] - 1
            h_hist_last[b_idx] = gru_out[b_idx, last_pos]

        combined = self.combiner(torch.cat([h_causal, h_hist_last], dim=-1))
        return h_causal + combined


class PG403CXIReasoner(PG402WMCGReasoner):
    """PG-403 context-identifiability reasoner with masked history adapter."""

    def __init__(
        self,
        *args: Any,
        vocabulary: Mapping[str, int],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, vocabulary=vocabulary, **kwargs)
        d_model = int(self.state_projection[-1].normalized_shape[0])
        self.masked_ordered_memory = MaskedOrderedMemoryAdapter(d_model=d_model)

    def forward(
        self,
        context_ids: torch.Tensor,
        context_mask: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
        teacher_forcing_labels: Mapping[str, torch.Tensor] | None = None,
        use_ordered_memory: bool = True,
        use_legacy_padding: bool = False,
        shuffled_history: bool = False,
    ) -> dict[str, Any]:
        batch_size = context_ids.shape[0]
        device = context_ids.device

        # 1. Base forward pass from InvariantRuleReasoner / HierarchicalBundleReasoner
        outputs = super(PG402WMCGReasoner, self).forward(
            context_ids,
            context_mask,
            labels=labels,
            teacher_forcing_labels=teacher_forcing_labels,
        )

        h_causal = outputs["causal_context_state"]

        # Connect causal memory & contradiction adapters
        mem_logits = self.causal_memory_adapter(h_causal)
        contra_logits = self.causal_contradiction_adapter(h_causal)
        h_aux_mem = self.aux_memory_combiner(torch.cat([mem_logits, contra_logits], dim=-1))
        h_causal = h_causal + h_aux_mem

        # 2. Extract ordered history observation tokens with mask
        if use_ordered_memory and self.history_observation_ids:
            h_seq, _ = self.backbone.forward_hidden(context_ids, valid_mask=context_mask)

            if self.history_obs_ids_tensor.device != device:
                self.history_obs_ids_tensor = self.history_obs_ids_tensor.to(device)
            hist_mask = torch.isin(context_ids, self.history_obs_ids_tensor)  # (B, L)

            hist_counts = hist_mask.sum(dim=1)
            max_hist_len = int(hist_counts.max().item())

            if max_hist_len > 0:
                hist_tensor = torch.zeros(batch_size, max_hist_len, h_causal.shape[-1], device=device)
                hist_valid_mask = torch.zeros(batch_size, max_hist_len, dtype=torch.bool, device=device)

                for b in range(batch_size):
                    b_pos = hist_mask[b].nonzero(as_tuple=False).flatten()
                    if shuffled_history and len(b_pos) > 1:
                        b_pos = b_pos.flip(0)
                    if len(b_pos) > 0:
                        hist_tensor[b, : len(b_pos)] = h_seq[b, b_pos]
                        hist_valid_mask[b, : len(b_pos)] = True

                h_causal = self.masked_ordered_memory(
                    h_causal,
                    hist_tensor,
                    hist_valid_mask,
                    use_legacy_padding=use_legacy_padding,
                )

        h_delta = h_causal - outputs["causal_context_state"]

        outputs["causal_context_state"] = h_causal
        outputs["h_level1"] = outputs["h_level1"] + h_delta
        outputs["h_level2"] = outputs["h_level2"] + h_delta
        outputs["h_level3"] = outputs["h_level3"] + h_delta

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
        *,
        ablation_id: str = "A3_minimum_edit_selective_projection",
        context_sufficiency: Sequence[str] | None = None,
        context_tokens: Sequence[Sequence[str]] | None = None,
        use_legacy_padding: bool = False,
        shuffled_history: bool = False,
    ) -> dict[str, Any]:
        outputs = self.forward(
            context_ids,
            context_mask,
            use_ordered_memory=True,
            use_legacy_padding=use_legacy_padding,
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
            return {
                **outputs,
                "projected_slots": proj_res["predictions"],
                "energy_margins": proj_res["energy_margins"],
                "raw_predictions": raw_predictions,
            }

        return outputs
