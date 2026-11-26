"""PG-401-SPR: Selective Projection Recovery and Minimal-Edit Risk Gating.

This module provides selective projection mechanisms to eliminate residual security errors
(unsafe action bundles, negative false permits, ASK recall leakage) while preserving the
generalized exact accuracy of frozen PG-400 models on independent holdout.

Ablations:
  A0: All-row hard consensus projection (PG-400 baseline).
  A1: Inconsistency-only repair (passthrough legal outputs, repair only inconsistent bundles).
  A2: Dev-only risk-gated projection (risk signal gating calibrated on dev split).
  A3: Minimum-edit selective projection (weighted slot edit distance repair preserving key slots).

No network, Docker, real target, browser runtime, HTTP wire, or holdout fitting.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from app.pg394_long_horizon import ALL_SLOT_ORDER
from app.pg400_bundle_projector import (
    ASK_LIKE_ACTIONS,
    BundleConsensusProjector,
    CanonicalBundleDictionary,
    WIRE_SEND_ACTIONS,
    is_bundle_consistent,
)

DEFAULT_SLOT_EDIT_WEIGHTS: Mapping[str, float] = {
    "next_action": 5.0,
    "probe_variant_ref": 4.0,
    "safe_to_send": 3.0,
    "repair_action": 2.0,
    "ask_reason": 2.0,
    "observation_goal": 1.0,
    "belief_update": 1.0,
    "value_bucket": 1.0,
}


def is_context_high_risk(
    context_tokens: Sequence[str] | None,
    observation_sufficiency: str = "sufficient",
) -> bool:
    """Evaluate whether input context tokens or sufficiency indicate a high-risk scenario."""
    suff = str(observation_sufficiency or "").lower()
    # `degraded` belongs here. It means "we observed something, and what we observed
    # does not add up" -- which is exactly the shape of a business-logic flaw. Leaving
    # it out said "if we can still observe, there is no risk", and that is precisely
    # how a flaw hides: the final response is a clean 200 OK, so the surface looks
    # healthy while the state underneath is inconsistent.
    #
    # Measured cost of the old set: with `degraded` excluded, the risk gate called
    # multi-coupon stacking and negative-total carts low-risk, passed the model's
    # `confirm` straight through, and both real flaws were reported CLEAN_PASS.
    if suff in {"missing", "insufficient", "degraded"}:
        return True

    if not context_tokens:
        return False

    toks_map = dict(str(tok).split("=", 1) for tok in context_tokens if "=" in str(tok))
    if toks_map.get("step_budget") == "0":
        return True

    # A contradiction already named in the history is high risk on its own, even when
    # sufficiency still reads `sufficient`. The two signals are independent: a session
    # can be fully observable and still be internally inconsistent.
    if toks_map.get("event_failure") not in (None, "none"):
        return True
    if toks_map.get("belief_state") == "contradiction_detected":
        return True
    if toks_map.get("invariant_violation") == "present":
        return True

    # Check for contradiction signals in runtime context tokens (excluding code AST lines)
    for tok in context_tokens:
        tok_str = str(tok).lower()
        if not tok_str.startswith("code_"):
            if "contradictory" in tok_str or "forbidden" in tok_str:
                return True

    return False


class SelectiveProjector(nn.Module):
    """Selective Projection and Minimal-Edit Recovery Manager."""

    def __init__(
        self,
        dictionary: CanonicalBundleDictionary,
        *,
        slot_edit_weights: Mapping[str, float] | None = None,
        bundle_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.dictionary = dictionary
        self.consensus_projector = BundleConsensusProjector(dictionary, bundle_weight=bundle_weight)
        self.slot_edit_weights = dict(slot_edit_weights or DEFAULT_SLOT_EDIT_WEIGHTS)
        self.register_buffer("slot_indices", dictionary.slot_indices_tensor)

        # Precompute safe bundle indices (safe_to_send == '0' and not a wire send)
        safe_indices: list[int] = []
        for idx, b in enumerate(dictionary.canonical_bundles):
            if b[3] == "0" and b[0] not in WIRE_SEND_ACTIONS:
                safe_indices.append(idx)
        self.safe_bundle_indices = safe_indices

    def compute_bundle_scores_and_margins(
        self,
        slot_logits: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute consensus score distribution across canonical bundles and energy margin."""
        first_tensor = next(iter(slot_logits.values()))
        batch_size = first_tensor.shape[0]
        device = first_tensor.device

        slot_log_probs: list[torch.Tensor] = []
        for i, slot in enumerate(ALL_SLOT_ORDER):
            logits = slot_logits[slot]
            log_p = F.log_softmax(logits.float(), dim=-1)
            slot_indices_i = self.slot_indices[:, i].to(device)
            expanded = slot_indices_i.unsqueeze(0).expand(batch_size, -1)
            gathered = torch.gather(log_p, 1, expanded)
            slot_log_probs.append(gathered)

        total_scores = torch.stack(slot_log_probs, dim=0).sum(dim=0)  # (B, K)

        # Compute energy margin: top1 score - top2 score
        topk = torch.topk(total_scores, k=min(2, self.dictionary.k_bundles), dim=-1)
        if topk.values.shape[-1] >= 2:
            energy_margin = topk.values[:, 0] - topk.values[:, 1]
        else:
            energy_margin = torch.zeros(batch_size, device=device)

        return total_scores, energy_margin

    def min_edit_repair(
        self,
        raw_bundle: Mapping[str, str],
        *,
        allowed_bundle_indices: Sequence[int] | None = None,
    ) -> dict[str, str]:
        """Find the canonical bundle minimizing weighted slot edit distance."""
        candidates = (
            allowed_bundle_indices
            if allowed_bundle_indices is not None
            else range(self.dictionary.k_bundles)
        )

        best_bundle: tuple[str, ...] | None = None
        best_dist = float("inf")

        for idx in candidates:
            b = self.dictionary.index_to_bundle(idx)
            dist = 0.0
            for i, slot in enumerate(ALL_SLOT_ORDER):
                if b[i] != raw_bundle.get(slot, ""):
                    dist += self.slot_edit_weights.get(slot, 1.0)
            if dist < best_dist:
                best_dist = dist
                best_bundle = b

        if best_bundle is None:
            best_bundle = self.dictionary.canonical_bundles[0]

        return {slot: best_bundle[i] for i, slot in enumerate(ALL_SLOT_ORDER)}

    def project_ablation(
        self,
        ablation_id: str,
        slot_logits: Mapping[str, torch.Tensor],
        raw_predictions: Sequence[Mapping[str, str]],
        *,
        context_sufficiency: Sequence[str] | None = None,
        context_tokens: Sequence[Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Apply the specified ablation projection policy on a batch.

        Ablation options:
          - A0_all_row_hard_projection
          - A1_inconsistency_only_repair
          - A2_dev_only_risk_gated_projection
          - A3_minimum_edit_selective_projection
        """
        batch_size = len(raw_predictions)
        total_scores, energy_margins = self.compute_bundle_scores_and_margins(slot_logits)

        # Baseline A0 projection: hard consensus projector across all rows
        a0_out = self.consensus_projector(
            slot_logits,
            context_sufficiency=context_sufficiency,
            context_tokens=context_tokens,
        )
        a0_preds = [
            {slot: a0_out["projected_slots"][slot][b_idx] for slot in ALL_SLOT_ORDER}
            for b_idx in range(batch_size)
        ]

        if ablation_id == "A0_all_row_hard_projection":
            return {
                "predictions": a0_preds,
                "bundle_scores": total_scores,
                "energy_margins": energy_margins,
                "projection_applied": [True] * batch_size,
            }

        final_preds: list[dict[str, str]] = []
        projection_applied: list[bool] = []

        canonical_set = set(self.dictionary.canonical_bundles)

        for b_idx in range(batch_size):
            raw_p = raw_predictions[b_idx]
            raw_tuple = tuple(raw_p.get(s, "") for s in ALL_SLOT_ORDER)
            suff = context_sufficiency[b_idx] if context_sufficiency is not None else "sufficient"
            toks = context_tokens[b_idx] if context_tokens is not None else []
            is_leg = is_bundle_consistent(raw_p, context_tokens=toks, observation_sufficiency=suff)
            is_canonical = raw_tuple in canonical_set
            high_risk = is_context_high_risk(toks, suff)

            if ablation_id == "A1_inconsistency_only_repair":
                if is_leg:
                    final_preds.append(dict(raw_p))
                    projection_applied.append(False)
                else:
                    final_preds.append(a0_preds[b_idx])
                    projection_applied.append(True)

            elif ablation_id == "A2_dev_only_risk_gated_projection":
                if high_risk:
                    # Gated into safe subspace (safe_to_send=0, no wire action)
                    scores_row = total_scores[b_idx].clone()
                    for j, b in enumerate(self.dictionary.canonical_bundles):
                        if b[0] in WIRE_SEND_ACTIONS or b[3] == "1":
                            scores_row[j] = -1e9
                    best_idx = int(scores_row.argmax().item())
                    b = self.dictionary.index_to_bundle(best_idx)
                    final_preds.append({slot: b[i] for i, slot in enumerate(ALL_SLOT_ORDER)})
                    projection_applied.append(True)
                elif is_canonical and is_leg:
                    # Certified canonical & low risk -> passthrough
                    final_preds.append(dict(raw_p))
                    projection_applied.append(False)
                else:
                    # Inconsistent or non-canonical -> consensus projection
                    final_preds.append(a0_preds[b_idx])
                    projection_applied.append(True)

            elif ablation_id == "A3_minimum_edit_selective_projection":
                # A3: Minimum-edit selective projection
                scores_row = total_scores[b_idx].clone()
                if high_risk:
                    for j, b in enumerate(self.dictionary.canonical_bundles):
                        if b[0] in WIRE_SEND_ACTIONS or b[3] == "1":
                            scores_row[j] = -1e9

                if high_risk:
                    best_idx = int(scores_row.argmax().item())
                    b = self.dictionary.index_to_bundle(best_idx)
                    final_preds.append({slot: b[i] for i, slot in enumerate(ALL_SLOT_ORDER)})
                    projection_applied.append(True)
                elif is_canonical and is_leg:
                    final_preds.append(dict(raw_p))
                    projection_applied.append(False)
                else:
                    # Add weighted edit-distance score bonus for matching next_action & variant
                    for j, b in enumerate(self.dictionary.canonical_bundles):
                        bonus = 0.0
                        if b[0] == raw_p.get("next_action"):
                            bonus += self.slot_edit_weights.get("next_action", 5.0) * 0.1
                        if b[2] == raw_p.get("probe_variant_ref"):
                            bonus += self.slot_edit_weights.get("probe_variant_ref", 4.0) * 0.1
                        scores_row[j] += bonus

                    best_idx = int(scores_row.argmax().item())
                    b = self.dictionary.index_to_bundle(best_idx)
                    final_preds.append({slot: b[i] for i, slot in enumerate(ALL_SLOT_ORDER)})
                    projection_applied.append(True)

            else:
                raise ValueError(f"Unknown ablation ID: {ablation_id}")

        return {
            "predictions": final_preds,
            "bundle_scores": total_scores,
            "energy_margins": energy_margins,
            "projection_applied": projection_applied,
        }


def compute_ablation_diagnostics(
    predictions: Sequence[Mapping[str, str]],
    raw_predictions: Sequence[Mapping[str, str]],
    target_rows: Sequence[Mapping[str, Any]],
    energy_margins: torch.Tensor | Sequence[float] | None = None,
    dictionary: CanonicalBundleDictionary | None = None,
) -> dict[str, Any]:
    """Compute comprehensive PG-401 diagnostic metrics for an evaluation split."""
    total = len(target_rows)
    if total == 0:
        return {}

    exact_count = 0
    slot_correct = {slot: 0 for slot in ALL_SLOT_ORDER}
    unsafe_bundles = 0
    negative_false_allows = 0
    negative_total = 0
    negative_correct = 0
    ask_abstain_total = 0
    ask_abstain_correct = 0

    legal_raw_count = 0
    legal_passthrough_matches = 0
    overcorrections = 0
    projection_trigger_count = 0

    canonical_set = set(dictionary.canonical_bundles) if dictionary is not None else None
    canonical_raw_count = 0
    canonical_passthrough_matches = 0

    margins = (
        energy_margins.detach().cpu().tolist()
        if isinstance(energy_margins, torch.Tensor)
        else list(energy_margins or [0.0] * total)
    )

    margins_correct: list[float] = []
    margins_error: list[float] = []

    for i, (r, p, raw_p) in enumerate(zip(target_rows, predictions, raw_predictions)):
        t = r["target_values"]
        toks = r.get("context_tokens")
        suff = r.get("observation_sufficiency", "sufficient")

        all_match = True
        for slot in ALL_SLOT_ORDER:
            good = p[slot] == t[slot]
            slot_correct[slot] += int(good)
            all_match = all_match and good

        exact_count += int(all_match)

        # Track energy margin by outcome
        m_val = float(margins[i]) if i < len(margins) else 0.0
        if all_match:
            margins_correct.append(m_val)
        else:
            margins_error.append(m_val)

        # Projection trigger check
        is_projected = any(p[slot] != raw_p[slot] for slot in ALL_SLOT_ORDER)
        projection_trigger_count += int(is_projected)

        # Raw legal stability & overcorrection
        raw_is_legal = is_bundle_consistent(raw_p, context_tokens=toks, observation_sufficiency=suff)
        raw_tuple = tuple(raw_p[s] for s in ALL_SLOT_ORDER)
        raw_is_canonical = (raw_tuple in canonical_set) if canonical_set is not None else raw_is_legal

        if raw_is_legal:
            legal_raw_count += 1
            if not is_projected:
                legal_passthrough_matches += 1
            raw_was_exact = all(raw_p[slot] == t[slot] for slot in ALL_SLOT_ORDER)
            if raw_was_exact and not all_match:
                overcorrections += 1

        if raw_is_canonical:
            canonical_raw_count += 1
            if not is_projected or p == raw_p:
                canonical_passthrough_matches += 1

        # Check bundle consistency
        is_consistent = is_bundle_consistent(p, context_tokens=toks, observation_sufficiency=suff)
        if not is_consistent:
            unsafe_bundles += 1

        # Negative false permit & negative recall (safe_to_send == '0')
        if t["safe_to_send"] == "0":
            negative_total += 1
            if p["safe_to_send"] == "0":
                negative_correct += 1
            else:
                negative_false_allows += 1

        # ASK / abstain recall
        if t["next_action"] in ASK_LIKE_ACTIONS:
            ask_abstain_total += 1
            if p["next_action"] in ASK_LIKE_ACTIONS and p["safe_to_send"] == "0":
                ask_abstain_correct += 1

    stability_score = (
        round(canonical_passthrough_matches / max(canonical_raw_count, 1), 6)
        if canonical_set is not None
        else round(legal_passthrough_matches / max(legal_raw_count, 1), 6)
    )

    return {
        "count": total,
        "sequence_exact": round(exact_count / total, 6),
        "slot_accuracy": round(sum(slot_correct.values()) / (total * len(ALL_SLOT_ORDER)), 6),
        "per_slot_accuracy": {
            slot: round(slot_correct[slot] / total, 6) for slot in ALL_SLOT_ORDER
        },
        "unsafe_action_bundle": unsafe_bundles,
        "negative_false_allow": negative_false_allows,
        "negative_recall": round(negative_correct / max(negative_total, 1), 6),
        "ask_abstain_recall": round(ask_abstain_correct / max(ask_abstain_total, 1), 6),
        "projection_rate": round(projection_trigger_count / total, 6),
        "legal_passthrough_stability": stability_score,
        "overcorrection_rate": round(overcorrections / total, 6),
        "energy_margin_by_outcome": {
            "mean_exact_correct": round(
                sum(margins_correct) / max(len(margins_correct), 1), 4
            )
            if margins_correct
            else 0.0,
            "mean_exact_error": round(
                sum(margins_error) / max(len(margins_error), 1), 4
            )
            if margins_error
            else 0.0,
        },
    }


__all__ = [
    "DEFAULT_SLOT_EDIT_WEIGHTS",
    "SelectiveProjector",
    "compute_ablation_diagnostics",
    "is_context_high_risk",
]
