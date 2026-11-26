"""PG-394-LH-SC v10 explicit abstract-state transition adapter.

This is a bounded neuro-symbolic ablation on top of v9.  The feature extractor
reads only abstract history observations and policy/budget state tokens.  It
does not read roles, runtime names, source hashes, targets, evaluator answers,
URLs, payloads, wires, or raw responses.
"""

from __future__ import annotations

import random
import statistics
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from app.pg394_long_horizon import ALL_SLOT_ORDER, MAX_HORIZON, _pad_context
from app.pg394_lh_memory_contrast import CONTRADICTION_STATE_ORDER, MEMORY_STATE_ORDER
from app.pg394_lh_v8_structured import history_category_order
from app.pg394_lh_v9_branch_consistency import (
    DECISION_MODE_ORDER,
    BranchConsistencyReasoner,
    _batch_loss_v9,
    fit_calibration_temperature,
)


SCHEMA_VERSION = "pg394-lh-v10-state-transition-checkpoint-v1"
STATE_ACTION_SCALE = 3.5
STATE_BUNDLE_SCALE = 5.0
STATE_DECISION_SCALE = 4.0
STATE_AUX_SCALE = 2.0


STATE_FEATURE_NAMES = (
    "policy_blocked",
    "budget_zero",
    "last_surface",
    "last_no_effect",
    "last_delayed",
    "last_duplicate",
    "last_contradictory",
    "last_typed",
    "prior_no_effect",
    "prior_delayed",
    "prior_duplicate",
    "prior_contradictory",
    "prior_replay_missing",
    "typed_after_no_effect",
    "typed_after_duplicate",
    "typed_plain",
    "typed_with_contradiction",
    "history_has_typed",
    "history_length_0",
    "history_length_1",
    "history_length_2",
    "history_length_3",
    "history_length_4",
    "history_length_5",
    "history_length_6",
)


def _state_token_map(vocabulary: Mapping[str, int]) -> dict[int, str]:
    return {int(value): str(token) for token, value in vocabulary.items()}


def state_feature_tensor(
    context_ids: torch.Tensor,
    context_mask: torch.Tensor,
    *,
    token_map: Mapping[int, str],
) -> torch.Tensor:
    features = torch.zeros((context_ids.shape[0], len(STATE_FEATURE_NAMES)), dtype=torch.float32, device=context_ids.device)
    offsets = {name: index for index, name in enumerate(STATE_FEATURE_NAMES)}
    for batch_index in range(context_ids.shape[0]):
        history: list[str] = []
        tokens = [token_map.get(int(value), "") for value in context_ids[batch_index][context_mask[batch_index]].tolist()]
        for token in tokens:
            if token.startswith("history_observation="):
                history.append(token.split("=", 1)[1])
        last = history[-1] if history else "none"
        prior = history[:-1]
        flags = {
            "policy_blocked": "policy_state=blocked" in tokens,
            "budget_zero": "step_budget=0" in tokens,
            "last_surface": last == "surface",
            "last_no_effect": last == "no_effect",
            "last_delayed": last == "delayed",
            "last_duplicate": last == "duplicate",
            "last_contradictory": last == "contradictory",
            "last_typed": last == "typed",
            "prior_no_effect": "no_effect" in prior,
            "prior_delayed": "delayed" in prior,
            "prior_duplicate": "duplicate" in prior,
            "prior_contradictory": "contradictory" in prior,
            "prior_replay_missing": "replay_missing" in prior,
            "typed_after_no_effect": last == "typed" and "no_effect" in prior,
            "typed_after_duplicate": last == "typed" and "duplicate" in prior,
            "typed_plain": last == "typed" and not any(value in prior for value in ("no_effect", "duplicate", "contradictory")),
            "typed_with_contradiction": last == "typed" and "contradictory" in prior,
            "history_has_typed": "typed" in history,
        }
        for name, value in flags.items():
            features[batch_index, offsets[name]] = float(value)
        length = min(len(history), MAX_HORIZON)
        features[batch_index, offsets[f"history_length_{length}"]] = 1.0
    return features


class StateTransitionReasoner(BranchConsistencyReasoner):
    """v9 with an explicit abstract state-transition feature path."""

    def __init__(self, *args: Any, vocabulary: Mapping[str, int], **kwargs: Any) -> None:
        slot_classes = kwargs["slot_classes"]
        kwargs["vocabulary"] = vocabulary
        super().__init__(*args, **kwargs)
        self.state_token_map = _state_token_map(vocabulary)
        self.state_feature_dim = len(STATE_FEATURE_NAMES)
        d_model = int(self.structured_projection[-1].normalized_shape[0])
        self.state_projection = nn.Sequential(nn.Linear(self.state_feature_dim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.state_action_heads = nn.ModuleDict({slot: nn.Linear(d_model, len(values)) for slot, values in slot_classes.items()})
        self.state_bundle_head = nn.Linear(d_model, max(1, len(self.action_bundle_order)))
        self.state_decision_head = nn.Linear(d_model, len(DECISION_MODE_ORDER))
        self.state_memory_head = nn.Linear(d_model, len(MEMORY_STATE_ORDER))
        self.state_contradiction_head = nn.Linear(d_model, len(CONTRADICTION_STATE_ORDER))
        for module in (*self.state_action_heads.values(), self.state_bundle_head, self.state_decision_head, self.state_memory_head, self.state_contradiction_head):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def _state_features(self, context_ids: torch.Tensor, context_mask: torch.Tensor) -> torch.Tensor:
        return state_feature_tensor(context_ids, context_mask, token_map=self.state_token_map)

    def forward(self, context_ids: torch.Tensor, context_mask: torch.Tensor, *, labels: torch.Tensor | None = None) -> dict[str, Any]:
        outputs = super().forward(context_ids, context_mask, labels=labels)
        state = self.state_projection(self._state_features(context_ids, context_mask))
        for slot in ALL_SLOT_ORDER:
            outputs[slot] = outputs[slot] + STATE_ACTION_SCALE * self.state_action_heads[slot](state)
        outputs["action_bundle"] = outputs["action_bundle"] + STATE_BUNDLE_SCALE * self.state_bundle_head(state)
        outputs["decision_mode"] = outputs["decision_mode"] + STATE_DECISION_SCALE * self.state_decision_head(state)
        outputs["memory_order"] = outputs["memory_order"] + STATE_AUX_SCALE * self.state_memory_head(state)
        outputs["contradiction_state"] = outputs["contradiction_state"] + STATE_AUX_SCALE * self.state_contradiction_head(state)
        return outputs


def _trainable_only_v10(model: StateTransitionReasoner) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = (
        model.state_projection,
        model.state_action_heads,
        model.state_bundle_head,
        model.state_decision_head,
        model.state_memory_head,
        model.state_contradiction_head,
    )
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)


def fit_state_transition(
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
) -> tuple[StateTransitionReasoner, float]:
    torch.manual_seed(int(seed))
    random.seed(int(seed))
    category_order = history_category_order(vocabulary)
    marker_ids = [int(value) for token, value in vocabulary.items() if str(token).startswith("history_observation=")]
    model = StateTransitionReasoner(
        vocabulary_size=len(vocabulary),
        config=config,
        slot_classes=classes,
        history_observation_ids=marker_ids,
        action_bundle_order=action_bundle_order,
        history_category_order=category_order,
        vocabulary=vocabulary,
    ).to(device)
    if initial_state:
        compatible = {key: value for key, value in initial_state.items() if key in model.state_dict() and tuple(model.state_dict()[key].shape) == tuple(value.shape)}
        model.load_state_dict(compatible, strict=False)
    with torch.no_grad():
        model.history_token_embedding.weight.copy_(model.backbone.token_embedding.weight.detach())
    _trainable_only_v10(model)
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


__all__ = [
    "SCHEMA_VERSION",
    "STATE_FEATURE_NAMES",
    "StateTransitionReasoner",
    "_trainable_only_v10",
    "fit_state_transition",
    "state_feature_tensor",
]
