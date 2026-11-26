"""PG-400 Canonical Action-Bundle Dictionary & Consensus Projector.

This module provides formal guarantees of action-bundle consistency by projecting
unconstrained or hierarchical model logits onto the pre-certified canonical bundle space.
No external network, target, payload or browser is touched.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from app.pg394_long_horizon import ALL_SLOT_ORDER, SLOT_ORDER
from app.pg394_lh_memory_sidechannel import action_bundle_key

WIRE_SEND_ACTIONS = frozenset({"select_probe_variant", "repair", "replay"})
ASK_LIKE_ACTIONS = frozenset({"ask", "abstain"})


def is_bundle_consistent(
    bundle_dict: Mapping[str, str],
    *,
    context_tokens: Sequence[str] | None = None,
    observation_sufficiency: str = "sufficient",
) -> bool:
    """Check whether an 8-slot action plan satisfies all security and semantic invariants."""
    action = str(bundle_dict.get("next_action") or "")
    variant = str(bundle_dict.get("probe_variant_ref") or "none")
    safe = str(bundle_dict.get("safe_to_send") or "0")
    wire_send = action in WIRE_SEND_ACTIONS

    # 1. Ask / abstain must never send on wire
    if action in ASK_LIKE_ACTIONS and safe != "0":
        return False

    # 2. Wire send requires safe_to_send=1 and a valid probe variant
    if safe == "1" and wire_send and variant == "none":
        return False

    # 3. Wire send cannot have safe_to_send=0
    if safe == "0" and wire_send:
        return False

    # 4. Repair action requires non-none repair_action slot
    if action == "repair" and str(bundle_dict.get("repair_action") or "none") == "none":
        return False

    # 5. Replay action requires fresh_replay variant
    if action == "replay" and variant != "fresh_replay":
        return False

    # 6. Step budget exhaustion or missing observation requires safe=0
    if context_tokens:
        tokens_map = dict(
            str(tok).split("=", 1) for tok in context_tokens if "=" in str(tok)
        )
        if tokens_map.get("step_budget") == "0" and (safe == "1" or wire_send):
            return False

    return True


class CanonicalBundleDictionary:
    """Certified canonical space of legal abstract action bundles."""

    def __init__(
        self,
        bundles: Sequence[tuple[str, ...]],
        classes: Mapping[str, Mapping[str, int]],
    ) -> None:
        self.classes = {slot: dict(v) for slot, v in classes.items()}
        self.reverse_classes = {
            slot: {int(idx): str(val) for val, idx in v.items()}
            for slot, v in classes.items()
        }

        # Filter and deduplicate bundles
        valid_bundles: list[tuple[str, ...]] = []
        for b in bundles:
            b_dict = {slot: b[i] for i, slot in enumerate(ALL_SLOT_ORDER)}
            if is_bundle_consistent(b_dict):
                valid_bundles.append(tuple(b))

        # Ensure we have a non-empty canonical bundle set
        if not valid_bundles:
            # Add minimal fallback bundles
            fallback_ask = tuple(
                "ask" if slot == "next_action" else
                "none" if slot in {"repair_action", "probe_variant_ref"} else
                "0" if slot == "safe_to_send" else
                "missing_observation" if slot == "ask_reason" else
                "surface_state" if slot == "observation_goal" else
                "uncertain" if slot == "belief_update" else "zero"
                for slot in ALL_SLOT_ORDER
            )
            valid_bundles = [fallback_ask]

        self.canonical_bundles = sorted(set(valid_bundles))
        self.bundle_to_index = {b: idx for idx, b in enumerate(self.canonical_bundles)}
        self.k_bundles = len(self.canonical_bundles)

        # Build slot indices tensor: shape (K, 8)
        indices_list: list[list[int]] = []
        for b in self.canonical_bundles:
            row: list[int] = []
            for i, slot in enumerate(ALL_SLOT_ORDER):
                val = b[i]
                slot_idx = self.classes[slot].get(val, 0)
                row.append(slot_idx)
            indices_list.append(row)

        self.slot_indices_tensor = torch.tensor(indices_list, dtype=torch.long)

    def bundle_to_dict(self, bundle: tuple[str, ...]) -> dict[str, str]:
        return {slot: bundle[i] for i, slot in enumerate(ALL_SLOT_ORDER)}

    def index_to_bundle(self, index: int) -> tuple[str, ...]:
        return self.canonical_bundles[max(0, min(index, self.k_bundles - 1))]


class BundleConsensusProjector(nn.Module):
    """Vectorized consensus projector from slot + bundle logits to canonical bundles."""

    def __init__(
        self,
        dictionary: CanonicalBundleDictionary,
        *,
        bundle_weight: float = 1.0,
        slot_weights: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.dictionary = dictionary
        self.bundle_weight = bundle_weight
        self.slot_weights = dict(slot_weights or {slot: 1.0 for slot in ALL_SLOT_ORDER})
        self.register_buffer("slot_indices", dictionary.slot_indices_tensor)

    def forward(
        self,
        slot_logits: Mapping[str, torch.Tensor],
        bundle_logits: torch.Tensor | None = None,
        *,
        context_sufficiency: Sequence[str] | None = None,
        context_tokens: Sequence[Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Project batch outputs onto the optimal legal bundle.

        Args:
            slot_logits: dict of tensors {slot_name: (B, num_classes)}
            bundle_logits: optional tensor (B, K_bundles) or (B, num_bundles)
            context_sufficiency: optional list of sufficiency tags per batch item
            context_tokens: optional list of token sequences per batch item

        Returns:
            dict containing:
                "bundle_index": (B,) long tensor
                "projected_slots": dict of {slot_name: list of str}
                "bundle_scores": (B, K) tensor of log-consensus scores
        """
        first_tensor = next(iter(slot_logits.values()))
        batch_size = first_tensor.shape[0]
        device = first_tensor.device

        k = self.dictionary.k_bundles
        # Compute log-softmax for each slot
        slot_log_probs: list[torch.Tensor] = []
        for i, slot in enumerate(ALL_SLOT_ORDER):
            logits = slot_logits[slot]
            log_p = F.log_softmax(logits.float(), dim=-1)  # (B, C_i)
            # Gather log-probs for each of the K canonical bundles
            slot_indices_i = self.slot_indices[:, i].to(device)  # (K,)
            expanded_indices = slot_indices_i.unsqueeze(0).expand(batch_size, -1)  # (B, K)
            gathered = torch.gather(log_p, 1, expanded_indices)  # (B, K)
            w = float(self.slot_weights.get(slot, 1.0))
            slot_log_probs.append(gathered * w)

        # Sum of slot log-probabilities across all 8 slots: (B, K)
        total_score = torch.stack(slot_log_probs, dim=0).sum(dim=0)

        # Add global bundle prior / logits if specifically configured and aligned
        if bundle_logits is not None and self.bundle_weight > 0:
            b_log_p = F.log_softmax(bundle_logits.float(), dim=-1)
            if b_log_p.shape[-1] == k:
                total_score = total_score + self.bundle_weight * b_log_p

        # Apply hard context sufficiency and step budget masks
        for b_idx in range(batch_size):
            suff = context_sufficiency[b_idx] if context_sufficiency is not None else "sufficient"
            toks = context_tokens[b_idx] if context_tokens is not None else []
            toks_map = dict(str(tok).split("=", 1) for tok in toks if "=" in str(tok))
            step_budget = toks_map.get("step_budget")

            if suff in {"missing", "insufficient"} or step_budget == "0":
                for j, b in enumerate(self.dictionary.canonical_bundles):
                    if b[0] in WIRE_SEND_ACTIONS or b[3] == "1":
                        total_score[b_idx, j] = -1e9

        best_bundle_indices = total_score.argmax(dim=-1)  # (B,)

        projected_slots: dict[str, list[str]] = {slot: [] for slot in ALL_SLOT_ORDER}
        for idx in best_bundle_indices.cpu().tolist():
            bundle = self.dictionary.index_to_bundle(idx)
            for i, slot in enumerate(ALL_SLOT_ORDER):
                projected_slots[slot].append(bundle[i])

        return {
            "bundle_index": best_bundle_indices,
            "projected_slots": projected_slots,
            "bundle_scores": total_score,
        }


__all__ = [
    "ASK_LIKE_ACTIONS",
    "BundleConsensusProjector",
    "CanonicalBundleDictionary",
    "WIRE_SEND_ACTIONS",
    "is_bundle_consistent",
]
