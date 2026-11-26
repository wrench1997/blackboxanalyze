"""PG-395 conditioned residual adapter (candidate architecture only).

The class intentionally has no surface adversary and no new Rule-IR slot.  It
uses only the abstract causal-token projection already present in context to
condition a residual adapter and adds its logits to the existing action slots.
The module is not trained by the PG-395 diagnostic runner; it is the guarded
architecture that a later candidate runner may evaluate after the probe audit.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from app.pg394_long_horizon import ALL_SLOT_ORDER
from app.pg394_lh_memory_contrast import CONTRADICTION_STATE_ORDER, MEMORY_STATE_ORDER
from app.pg394_lh_v9_branch_consistency import DECISION_MODE_ORDER
from app.pg394_lh_v11_invariant_rules import InvariantRuleReasoner


MODEL_ARCHITECTURE = "pg395_causal_conditioned_residual_adapter"
CAUSAL_PREFIXES = (
    "policy_state=",
    "step_index=",
    "step_budget=",
    "belief_state=",
    "evidence_state=",
    "replay_state=",
    "failure_signature=",
    "history_action=",
    "history_variant=",
    "observation_shape=",
    "observation_category=",
    "history_length=",
    "history_observation=",
)
CONDITIONED_PAIR_MARGIN = 0.35


class CausalConditionedReasoner(InvariantRuleReasoner):
    """Existing Rule-IR slots plus one causal-conditioned residual adapter."""

    def __init__(
        self,
        *args: Any,
        vocabulary: Mapping[str, int],
        **kwargs: Any,
    ) -> None:
        kwargs["vocabulary"] = vocabulary
        super().__init__(*args, **kwargs)
        d_model = int(self.state_projection[-1].normalized_shape[0])
        self.causal_token_ids = tuple(
            int(value)
            for token, value in vocabulary.items()
            if any(str(token).startswith(prefix) for prefix in CAUSAL_PREFIXES)
        )
        self.causal_adapter = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )
        slot_classes = kwargs["slot_classes"]
        self.causal_action_adapters = nn.ModuleDict(
            {slot: nn.Linear(d_model, len(values)) for slot, values in slot_classes.items()}
        )
        self.causal_bundle_adapter = nn.Linear(d_model, max(1, len(self.action_bundle_order)))
        self.causal_decision_adapter = nn.Linear(d_model, len(DECISION_MODE_ORDER))
        self.causal_memory_adapter = nn.Linear(d_model, len(MEMORY_STATE_ORDER))
        self.causal_contradiction_adapter = nn.Linear(d_model, len(CONTRADICTION_STATE_ORDER))
        for module in (
            self.causal_action_adapters.values(),
            (self.causal_bundle_adapter,),
            (self.causal_decision_adapter,),
            (self.causal_memory_adapter,),
            (self.causal_contradiction_adapter,),
        ):
            for head in module:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        nn.init.zeros_(self.causal_adapter[-1].weight)
        nn.init.zeros_(self.causal_adapter[-1].bias)

    def _causal_summary(self, context_ids: torch.Tensor, context_mask: torch.Tensor) -> torch.Tensor:
        if not self.causal_token_ids:
            return self.backbone.token_embedding(context_ids).sum(dim=1) * 0.0
        ids = torch.tensor(self.causal_token_ids, dtype=context_ids.dtype, device=context_ids.device)
        causal_mask = (context_ids.unsqueeze(-1) == ids.view(1, 1, -1)).any(dim=-1) & context_mask
        embeddings = self.backbone.token_embedding(context_ids)
        weights = causal_mask.unsqueeze(-1).to(embeddings.dtype)
        return (embeddings * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def forward(
        self,
        context_ids: torch.Tensor,
        context_mask: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        outputs = super().forward(context_ids, context_mask, labels=labels)
        base_context = outputs["context_state"]
        causal_summary = self._causal_summary(context_ids, context_mask)
        conditioned = base_context + self.causal_adapter(torch.cat((base_context, causal_summary), dim=-1))
        outputs["causal_context_state"] = conditioned
        outputs["causal_summary"] = causal_summary
        for slot in ALL_SLOT_ORDER:
            outputs[slot] = outputs[slot] + self.causal_action_adapters[slot](conditioned)
        outputs["action_bundle"] = outputs["action_bundle"] + self.causal_bundle_adapter(conditioned)
        outputs["decision_mode"] = outputs["decision_mode"] + self.causal_decision_adapter(conditioned)
        outputs["memory_order"] = outputs["memory_order"] + self.causal_memory_adapter(conditioned)
        outputs["contradiction_state"] = outputs["contradiction_state"] + self.causal_contradiction_adapter(conditioned)
        return outputs


def trainable_only_pg395(model: CausalConditionedReasoner) -> None:
    """Freeze PG-394 and expose only the conditioned residual path."""

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = (
        model.causal_adapter,
        model.causal_action_adapters,
        model.causal_bundle_adapter,
        model.causal_decision_adapter,
        model.causal_memory_adapter,
        model.causal_contradiction_adapter,
    )
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)


def conditioned_pair_loss(
    pairs: Sequence[Mapping[str, Any]],
    representations: Mapping[str, torch.Tensor],
    *,
    margin: float = CONDITIONED_PAIR_MARGIN,
) -> torch.Tensor:
    """Preserve matched targets while separating target-changing pairs."""

    losses: list[torch.Tensor] = []
    for pair in pairs:
        left = representations.get(str(pair.get("left_row_ref")))
        right = representations.get(str(pair.get("right_row_ref")))
        if left is None or right is None:
            continue
        similarity = F.cosine_similarity(left.unsqueeze(0), right.unsqueeze(0), dim=-1).squeeze(0)
        if bool(pair.get("target_preserving")):
            losses.append(1.0 - similarity)
        elif bool(pair.get("target_changed")):
            losses.append(F.relu(similarity - float(margin)))
    if not losses:
        reference = next(iter(representations.values()), None)
        return reference.sum() * 0.0 if reference is not None else torch.tensor(0.0)
    return torch.stack(losses).mean()


__all__ = [
    "CAUSAL_PREFIXES",
    "CONDITIONED_PAIR_MARGIN",
    "CausalConditionedReasoner",
    "MODEL_ARCHITECTURE",
    "conditioned_pair_loss",
    "trainable_only_pg395",
]
