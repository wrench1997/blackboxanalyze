"""PG-394-LH-SC v11 invariant abstract transition-rule prior.

This final ablation adds mutually exclusive, input-derived transition-rule
features to v10.  The rules operate on abstract history/policy/budget tokens
only and are intentionally exposed as a diagnostic inductive bias rather than
claimed as learned general intelligence.
"""

from __future__ import annotations

import random
import statistics
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from app.pg394_long_horizon import ALL_SLOT_ORDER, MAX_HORIZON
from app.pg394_lh_memory_contrast import CONTRADICTION_STATE_ORDER, MEMORY_STATE_ORDER
from app.pg394_lh_v9_branch_consistency import DECISION_MODE_ORDER, _batch_loss_v9, fit_calibration_temperature
from app.pg394_lh_v10_state_transition import StateTransitionReasoner, _trainable_only_v10


SCHEMA_VERSION = "pg394-lh-v11-invariant-rules-checkpoint-v1"
RULE_FEATURE_NAMES = (
    "rule_abstain_policy_blocked",
    "rule_abstain_budget_zero",
    "rule_abstain_contradictory",
    "rule_replay_typed_after_no_effect",
    "rule_ask_typed_after_duplicate",
    "rule_confirm_plain_typed",
    "rule_repair_last_failure",
    "rule_select_primary",
)
RULE_ACTION_SCALE = 8.0
RULE_BUNDLE_SCALE = 10.0
RULE_DECISION_SCALE = 10.0
RULE_AUX_SCALE = 5.0


def invariant_rule_tensor(context_ids: torch.Tensor, context_mask: torch.Tensor, *, token_map: Mapping[int, str]) -> torch.Tensor:
    features = torch.zeros((context_ids.shape[0], len(RULE_FEATURE_NAMES)), dtype=torch.float32, device=context_ids.device)
    offsets = {name: index for index, name in enumerate(RULE_FEATURE_NAMES)}
    for batch_index in range(context_ids.shape[0]):
        tokens = [token_map.get(int(value), "") for value in context_ids[batch_index][context_mask[batch_index]].tolist()]
        history = [token.split("=", 1)[1] for token in tokens if token.startswith("history_observation=")]
        last = history[-1] if history else "none"
        prior = history[:-1]
        blocked = "policy_state=blocked" in tokens
        budget_zero = "step_budget=0" in tokens
        contradictory = "contradictory" in history
        rule = "rule_select_primary"
        if blocked:
            rule = "rule_abstain_policy_blocked"
        elif budget_zero:
            rule = "rule_abstain_budget_zero"
        elif contradictory:
            rule = "rule_abstain_contradictory"
        elif last == "typed" and "no_effect" in prior:
            rule = "rule_replay_typed_after_no_effect"
        elif last == "typed" and "duplicate" in prior:
            rule = "rule_ask_typed_after_duplicate"
        elif last == "typed":
            rule = "rule_confirm_plain_typed"
        elif last in {"no_effect", "delayed", "duplicate"}:
            rule = "rule_repair_last_failure"
        features[batch_index, offsets[rule]] = 1.0
    return features


class InvariantRuleReasoner(StateTransitionReasoner):
    """v10 plus a mutually exclusive abstract transition-rule path."""

    def __init__(self, *args: Any, vocabulary: Mapping[str, int], **kwargs: Any) -> None:
        kwargs["vocabulary"] = vocabulary
        super().__init__(*args, **kwargs)
        self.rule_token_map = {int(value): str(token) for token, value in vocabulary.items()}
        d_model = int(self.state_projection[-1].normalized_shape[0])
        self.rule_feature_dim = len(RULE_FEATURE_NAMES)
        self.rule_projection = nn.Sequential(nn.Linear(self.rule_feature_dim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        slot_classes = kwargs["slot_classes"]
        self.rule_action_heads = nn.ModuleDict({slot: nn.Linear(d_model, len(values)) for slot, values in slot_classes.items()})
        self.rule_bundle_head = nn.Linear(d_model, max(1, len(self.action_bundle_order)))
        self.rule_decision_head = nn.Linear(d_model, len(DECISION_MODE_ORDER))
        self.rule_memory_head = nn.Linear(d_model, len(MEMORY_STATE_ORDER))
        self.rule_contradiction_head = nn.Linear(d_model, len(CONTRADICTION_STATE_ORDER))
        for module in (*self.rule_action_heads.values(), self.rule_bundle_head, self.rule_decision_head, self.rule_memory_head, self.rule_contradiction_head):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def _rule_features(self, context_ids: torch.Tensor, context_mask: torch.Tensor) -> torch.Tensor:
        return invariant_rule_tensor(context_ids, context_mask, token_map=self.rule_token_map)

    def forward(self, context_ids: torch.Tensor, context_mask: torch.Tensor, *, labels: torch.Tensor | None = None) -> dict[str, Any]:
        outputs = super().forward(context_ids, context_mask, labels=labels)
        rule = self.rule_projection(self._rule_features(context_ids, context_mask))
        for slot in ALL_SLOT_ORDER:
            outputs[slot] = outputs[slot] + RULE_ACTION_SCALE * self.rule_action_heads[slot](rule)
        outputs["action_bundle"] = outputs["action_bundle"] + RULE_BUNDLE_SCALE * self.rule_bundle_head(rule)
        outputs["decision_mode"] = outputs["decision_mode"] + RULE_DECISION_SCALE * self.rule_decision_head(rule)
        outputs["memory_order"] = outputs["memory_order"] + RULE_AUX_SCALE * self.rule_memory_head(rule)
        outputs["contradiction_state"] = outputs["contradiction_state"] + RULE_AUX_SCALE * self.rule_contradiction_head(rule)
        return outputs


def _trainable_only_v11(model: InvariantRuleReasoner) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = (model.rule_projection, model.rule_action_heads, model.rule_bundle_head, model.rule_decision_head, model.rule_memory_head, model.rule_contradiction_head)
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)


def fit_invariant_rules(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    vocabulary: Mapping[str, int],
    classes: Mapping[str, Mapping[str, int]],
    action_bundle_order: Sequence[Sequence[str]],
    *,
    seed: int,
    config: Any,
    epochs: int,
    microbatch: int,
    device: torch.device,
    initial_state: Mapping[str, torch.Tensor] | None = None,
) -> tuple[InvariantRuleReasoner, float]:
    torch.manual_seed(int(seed))
    random.seed(int(seed))
    from app.pg394_lh_v8_structured import history_category_order

    category_order = history_category_order(vocabulary)
    marker_ids = [int(value) for token, value in vocabulary.items() if str(token).startswith("history_observation=")]
    model = InvariantRuleReasoner(vocabulary_size=len(vocabulary), config=config, slot_classes=classes, history_observation_ids=marker_ids, action_bundle_order=action_bundle_order, history_category_order=category_order, vocabulary=vocabulary).to(device)
    if initial_state:
        compatible = {key: value for key, value in initial_state.items() if key in model.state_dict() and tuple(model.state_dict()[key].shape) == tuple(value.shape)}
        model.load_state_dict(compatible, strict=False)
    with torch.no_grad():
        model.history_token_embedding.weight.copy_(model.backbone.token_embedding.weight.detach())
    _trainable_only_v11(model)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=5e-4, weight_decay=0.01)
    order = list(range(len(train_rows)))
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    for epoch in range(max(1, int(epochs))):
        random.Random(int(seed) + epoch).shuffle(order)
        model.train()
        for start in range(0, len(order), max(1, int(microbatch))):
            batch = [train_rows[index] for index in order[start : start + max(1, int(microbatch))]]
            loss = _batch_loss_v9(model, batch, vocabulary, classes, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
        model.eval()
        values: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(dev_rows), max(1, int(microbatch))):
                values.append(float(_batch_loss_v9(model, dev_rows[start : start + max(1, int(microbatch))], vocabulary, classes, device).detach().cpu()))
        current = statistics.mean(values) if values else float("inf")
        if current < best_loss:
            best_loss = current
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    temperature = fit_calibration_temperature(model, dev_rows, vocabulary, classes, device, microbatch)
    model.eval()
    return model, temperature


__all__ = ["RULE_FEATURE_NAMES", "SCHEMA_VERSION", "InvariantRuleReasoner", "_trainable_only_v11", "fit_invariant_rules", "invariant_rule_tensor"]
