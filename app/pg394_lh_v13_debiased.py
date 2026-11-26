"""PG-394-LH-SC v13 representation debiasing and calibration candidate.

This module deliberately adds no transition-rule head.  It keeps the v11
candidate frozen and trains only:

* a generic residual representation adapter;
* surface-axis adversaries connected through gradient reversal;
* generic output adapters for the existing Rule-IR slots;
* post-hoc per-slot/decision/bundle temperature buffers.

All labels and surface groups are evaluator/training-side metadata.  Model
context remains abstract and contains no URL, payload, raw response, role,
route, or evaluator answer.
"""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from app.pg394_long_horizon import ALL_SLOT_ORDER, MAX_CONTEXT_LENGTH, _labels, _pad_context
from app.pg394_lh_memory_contrast import CONTRADICTION_STATE_ORDER, MEMORY_STATE_ORDER
from app.pg394_lh_v9_branch_consistency import (
    ACTION_BUNDLE_WEIGHT,
    DECISION_MODE_ORDER,
    TEACHER_KEEP_WEIGHT,
    V9_CONTRAST_WEIGHT,
    V9_DECISION_WEIGHT,
    V9_PAIR_MARGIN_WEIGHT,
    _batch_loss_v9,
    _weighted_mean,
    action_bundle_key,
    decision_mode_for_row,
)
from app.pg394_lh_v8_structured import history_category_order
from app.pg394_lh_v11_invariant_rules import InvariantRuleReasoner


SCHEMA_VERSION = "pg394-lh-v13-debiased-calibrated-checkpoint-v1"
MODEL_ARCHITECTURE = "pg394_lh_v13_debiased_calibrated"
SURFACE_AXIS_NAMES = ("source_kind", "transport", "surface_hint", "surface_shape")
SURFACE_AXIS_PREFIXES = {
    "source_kind": "source_kind=",
    "transport": "transport=",
    "surface_hint": "surface_hint=",
    "surface_shape": "surface_shape=",
}
DEBIAS_ACTION_SCALE = 2.0
DEBIAS_BUNDLE_SCALE = 2.0
DEBIAS_DECISION_SCALE = 2.0
DEBIAS_AUX_SCALE = 1.0
SURFACE_GRL_LAMBDA = 0.20
SURFACE_ADV_WEIGHT = 0.20
SURFACE_PAIR_WEIGHT = 0.25


class _GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, value: torch.Tensor, coefficient: float) -> torch.Tensor:
        ctx.coefficient = float(coefficient)
        return value.view_as(value)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.coefficient * gradient, None


def gradient_reverse(value: torch.Tensor, coefficient: float = SURFACE_GRL_LAMBDA) -> torch.Tensor:
    return _GradientReverse.apply(value, float(coefficient))


def surface_axis_values(vocabulary: Mapping[str, int]) -> dict[str, tuple[str, ...]]:
    return {
        axis: tuple(
            sorted(
                str(token)[len(prefix) :]
                for token in vocabulary
                if str(token).startswith(prefix)
            )
        )
        for axis, prefix in SURFACE_AXIS_PREFIXES.items()
    }


def _surface_value(row: Mapping[str, Any], axis: str) -> str:
    prefix = SURFACE_AXIS_PREFIXES[axis]
    for token in row.get("context_tokens", []):
        value = str(token)
        if value.startswith(prefix):
            return value[len(prefix) :]
    return ""


def surface_label_tensor(
    rows: Sequence[Mapping[str, Any]],
    axis: str,
    values: Sequence[str],
    device: torch.device,
) -> torch.Tensor:
    index = {str(value): position for position, value in enumerate(values)}
    labels: list[int] = []
    for row in rows:
        value = _surface_value(row, axis)
        if value not in index:
            raise ValueError(f"unknown_surface_value:{axis}:{value}")
        labels.append(index[value])
    return torch.tensor(labels, dtype=torch.long, device=device)


def _pair_consistency_loss(
    rows: Sequence[Mapping[str, Any]],
    representation: torch.Tensor,
) -> torch.Tensor:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        pair_id = str(row.get("surface_invariance_pair_id") or "")
        if pair_id:
            groups[pair_id].append(index)
    losses: list[torch.Tensor] = []
    for indices in groups.values():
        if len(indices) != 2:
            continue
        left, right = indices
        left_value = F.normalize(representation[left], dim=-1)
        right_value = F.normalize(representation[right], dim=-1)
        losses.append(F.mse_loss(left_value, right_value))
    if losses:
        return torch.stack(losses).mean()
    return representation.sum() * 0.0


class DebiasedCalibratedReasoner(InvariantRuleReasoner):
    """Frozen v11 rule candidate plus generic representation debias adapter."""

    def __init__(
        self,
        *args: Any,
        vocabulary: Mapping[str, int],
        surface_axis_values_map: Mapping[str, Sequence[str]] | None = None,
        representation_adapter_enabled: bool = True,
        surface_adversary_enabled: bool = True,
        **kwargs: Any,
    ) -> None:
        kwargs["vocabulary"] = vocabulary
        super().__init__(*args, **kwargs)
        d_model = int(self.state_projection[-1].normalized_shape[0])
        slot_classes = kwargs["slot_classes"]
        self.surface_axis_values_map = {
            axis: tuple(str(value) for value in (surface_axis_values_map or {}).get(axis, ()))
            for axis in SURFACE_AXIS_NAMES
        }
        self.representation_adapter_enabled = bool(representation_adapter_enabled)
        self.surface_adversary_enabled = bool(surface_adversary_enabled)
        self.debias_adapter = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )
        self.surface_adversaries = nn.ModuleDict(
            {
                axis: nn.Linear(d_model, max(1, len(self.surface_axis_values_map[axis])))
                for axis in SURFACE_AXIS_NAMES
            }
        )
        self.debias_action_heads = nn.ModuleDict(
            {slot: nn.Linear(d_model, len(values)) for slot, values in slot_classes.items()}
        )
        self.debias_bundle_head = nn.Linear(d_model, max(1, len(self.action_bundle_order)))
        self.debias_decision_head = nn.Linear(d_model, len(DECISION_MODE_ORDER))
        self.debias_memory_head = nn.Linear(d_model, len(MEMORY_STATE_ORDER))
        self.debias_contradiction_head = nn.Linear(d_model, len(CONTRADICTION_STATE_ORDER))
        for module in (
            self.debias_action_heads.values(),
            (self.debias_bundle_head,),
            (self.debias_decision_head,),
            (self.debias_memory_head,),
            (self.debias_contradiction_head,),
            self.surface_adversaries.values(),
        ):
            for head in module:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        nn.init.zeros_(self.debias_adapter[-1].weight)
        nn.init.zeros_(self.debias_adapter[-1].bias)
        self.register_buffer(
            "slot_calibration_temperature",
            torch.ones(len(ALL_SLOT_ORDER), dtype=torch.float32),
        )
        self.register_buffer("decision_calibration_temperature", torch.ones(1, dtype=torch.float32))
        self.register_buffer("bundle_calibration_temperature", torch.ones(1, dtype=torch.float32))

    def forward(
        self,
        context_ids: torch.Tensor,
        context_mask: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        outputs = super().forward(context_ids, context_mask, labels=labels)
        base_context = outputs["context_state"]
        debiased = (
            base_context + self.debias_adapter(base_context)
            if self.representation_adapter_enabled
            else base_context
        )
        outputs["debiased_context_state"] = debiased
        for slot in ALL_SLOT_ORDER:
            outputs[slot] = outputs[slot] + DEBIAS_ACTION_SCALE * self.debias_action_heads[slot](debiased)
        outputs["action_bundle"] = outputs["action_bundle"] + DEBIAS_BUNDLE_SCALE * self.debias_bundle_head(debiased)
        outputs["decision_mode"] = outputs["decision_mode"] + DEBIAS_DECISION_SCALE * self.debias_decision_head(debiased)
        outputs["memory_order"] = outputs["memory_order"] + DEBIAS_AUX_SCALE * self.debias_memory_head(debiased)
        outputs["contradiction_state"] = outputs["contradiction_state"] + DEBIAS_AUX_SCALE * self.debias_contradiction_head(debiased)
        for axis in SURFACE_AXIS_NAMES:
            if self.surface_adversary_enabled:
                adversarial = gradient_reverse(debiased)
                outputs[f"surface_axis_{axis}"] = self.surface_adversaries[axis](adversarial)
            else:
                outputs[f"surface_axis_{axis}"] = debiased.new_zeros(
                    (debiased.shape[0], max(1, len(self.surface_axis_values_map[axis])))
                )
        return outputs


def _trainable_only_v13(
    model: DebiasedCalibratedReasoner,
    *,
    train_representation_adapter: bool = True,
    train_surface_adversary: bool = True,
) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = [
        model.debias_action_heads,
        model.debias_bundle_head,
        model.debias_decision_head,
        model.debias_memory_head,
        model.debias_contradiction_head,
    ]
    if train_representation_adapter:
        modules.append(model.debias_adapter)
    if train_surface_adversary:
        modules.append(model.surface_adversaries)
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)


def _surface_loss(
    model: DebiasedCalibratedReasoner,
    rows: Sequence[Mapping[str, Any]],
    output: Mapping[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    values: list[torch.Tensor] = []
    for axis in SURFACE_AXIS_NAMES:
        labels = surface_label_tensor(rows, axis, model.surface_axis_values_map[axis], device)
        values.append(F.cross_entropy(output[f"surface_axis_{axis}"], labels))
    return torch.stack(values).mean() if values else output["balance"] * 0.0


def _batch_loss_v13(
    model: DebiasedCalibratedReasoner,
    batch: Sequence[Mapping[str, Any]],
    vocabulary: Mapping[str, int],
    classes: Mapping[str, Mapping[str, int]],
    device: torch.device,
    *,
    surface_adv_weight: float = SURFACE_ADV_WEIGHT,
    pair_weight: float = SURFACE_PAIR_WEIGHT,
) -> torch.Tensor:
    ids, mask = _pad_context(batch, vocabulary, device)
    labels = _labels(batch, classes, device)
    output = model(ids, mask, labels=labels)
    contrast_weights = torch.tensor(
        [V9_CONTRAST_WEIGHT if bool(row.get("contrast_row")) else 1.0 for row in batch],
        dtype=torch.float32,
        device=device,
    )
    teacher_weights = torch.tensor(
        [0.0 if bool(row.get("contrast_row")) else TEACHER_KEEP_WEIGHT for row in batch],
        dtype=torch.float32,
        device=device,
    )
    action_loss = torch.stack(
        [F.cross_entropy(output[slot], labels[:, index], reduction="none") for index, slot in enumerate(ALL_SLOT_ORDER)],
        dim=1,
    ).mean(dim=1)
    decision_index = {value: index for index, value in enumerate(DECISION_MODE_ORDER)}
    decision_labels = torch.tensor(
        [decision_index[decision_mode_for_row(row)] for row in batch],
        dtype=torch.long,
        device=device,
    )
    decision_loss = F.cross_entropy(output["decision_mode"], decision_labels, reduction="none")
    decision_weights = torch.tensor(
        [3.0 if decision_mode_for_row(row) in {"ask", "abstain"} else 1.0 for row in batch],
        dtype=torch.float32,
        device=device,
    )
    known_indices = [
        index
        for index, row in enumerate(batch)
        if action_bundle_key(row["target_values"]) in model.action_bundle_index
    ]
    if known_indices:
        known = torch.tensor(known_indices, dtype=torch.long, device=device)
        bundle_labels = torch.tensor(
            [model.action_bundle_index[action_bundle_key(batch[index]["target_values"])] for index in known_indices],
            dtype=torch.long,
            device=device,
        )
        bundle_loss = F.cross_entropy(output["action_bundle"][known], bundle_labels, reduction="none")
        weighted_bundle = _weighted_mean(bundle_loss, contrast_weights[known])
    else:
        weighted_bundle = output["action_bundle"].sum() * 0.0
    pair_groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(batch):
        pair_id = str(row.get("contrast_pair_id") or "")
        if pair_id:
            pair_groups[pair_id].append(index)
    pair_losses: list[torch.Tensor] = []
    for indices in pair_groups.values():
        if len(indices) != 2:
            continue
        left, right = indices
        left_key = action_bundle_key(batch[left]["target_values"])
        right_key = action_bundle_key(batch[right]["target_values"])
        if left_key not in model.action_bundle_index or right_key not in model.action_bundle_index or left_key == right_key:
            continue
        left_label = model.action_bundle_index[left_key]
        right_label = model.action_bundle_index[right_key]
        margin = F.relu(
            1.0
            - (output["action_bundle"][left][left_label] - output["action_bundle"][left][right_label])
            - (output["action_bundle"][right][right_label] - output["action_bundle"][right][left_label])
        )
        pair_losses.append(margin)
    pair_action_loss = torch.stack(pair_losses).mean() if pair_losses else output["action_bundle"].sum() * 0.0
    teacher_terms = []
    for slot in ALL_SLOT_ORDER:
        teacher_terms.append(
            F.kl_div(
                F.log_softmax(output[slot], dim=-1),
                F.softmax(output["base_logits"][slot], dim=-1),
                reduction="none",
            ).sum(dim=-1)
        )
    teacher = torch.stack(teacher_terms, dim=1).mean(dim=1)
    action_loss = (
        _weighted_mean(action_loss, contrast_weights)
        + V9_DECISION_WEIGHT * _weighted_mean(decision_loss, decision_weights * contrast_weights)
        + ACTION_BUNDLE_WEIGHT * weighted_bundle
        + V9_PAIR_MARGIN_WEIGHT * pair_action_loss
        + 0.75 * _weighted_mean(teacher, teacher_weights)
        + 0.001 * output["balance"]
    )
    adversarial_loss = (
        _surface_loss(model, batch, output, device)
        if float(surface_adv_weight) > 0.0 and model.surface_adversary_enabled
        else output["balance"] * 0.0
    )
    pair_loss = (
        _pair_consistency_loss(batch, output["debiased_context_state"])
        if float(pair_weight) > 0.0
        else output["balance"] * 0.0
    )
    return action_loss + float(surface_adv_weight) * adversarial_loss + float(pair_weight) * pair_loss


def _fit_temperature(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    steps: int = 120,
) -> float:
    if logits.numel() == 0:
        return 1.0
    log_temperature = torch.zeros(1, dtype=torch.float32, device=logits.device, requires_grad=True)
    optimizer = torch.optim.Adam([log_temperature], lr=0.05)
    for _ in range(max(1, int(steps))):
        temperature = log_temperature.exp().clamp(0.5, 8.0)
        loss = F.cross_entropy(logits / temperature, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return float(log_temperature.exp().clamp(0.5, 8.0).detach().cpu().item())


def fit_v13_calibration(
    model: DebiasedCalibratedReasoner,
    rows: Sequence[Mapping[str, Any]],
    vocabulary: Mapping[str, int],
    classes: Mapping[str, Mapping[str, int]],
    device: torch.device,
    microbatch: int,
) -> dict[str, Any]:
    logits_by_slot: dict[str, list[torch.Tensor]] = {slot: [] for slot in ALL_SLOT_ORDER}
    targets_by_slot: dict[str, list[torch.Tensor]] = {slot: [] for slot in ALL_SLOT_ORDER}
    decision_logits: list[torch.Tensor] = []
    decision_targets: list[torch.Tensor] = []
    bundle_logits: list[torch.Tensor] = []
    bundle_targets: list[torch.Tensor] = []
    decision_index = {value: index for index, value in enumerate(DECISION_MODE_ORDER)}
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), max(1, int(microbatch))):
            batch = rows[start : start + max(1, int(microbatch))]
            ids, mask = _pad_context(batch, vocabulary, device)
            output = model(ids, mask)
            for slot in ALL_SLOT_ORDER:
                logits_by_slot[slot].append(output[slot].detach())
                targets_by_slot[slot].append(
                    torch.tensor(
                        [int(classes[slot][str(row["target_values"][slot])]) for row in batch],
                        dtype=torch.long,
                        device=device,
                    )
                )
            decision_logits.append(output["decision_mode"].detach())
            decision_targets.append(
                torch.tensor(
                    [decision_index[decision_mode_for_row(row)] for row in batch],
                    dtype=torch.long,
                    device=device,
                )
            )
            known = [
                index
                for index, row in enumerate(batch)
                if tuple(str(row["target_values"][slot]) for slot in ALL_SLOT_ORDER) in model.action_bundle_index
            ]
            if known:
                bundle_logits.append(output["action_bundle"][known].detach())
                bundle_targets.append(
                    torch.tensor(
                        [
                            model.action_bundle_index[
                                tuple(str(batch[index]["target_values"][slot]) for slot in ALL_SLOT_ORDER)
                            ]
                            for index in known
                        ],
                        dtype=torch.long,
                        device=device,
                    )
                )
    slot_temperatures: list[float] = []
    for slot in ALL_SLOT_ORDER:
        slot_temperatures.append(
            _fit_temperature(torch.cat(logits_by_slot[slot]), torch.cat(targets_by_slot[slot]))
        )
    decision_temperature = _fit_temperature(torch.cat(decision_logits), torch.cat(decision_targets))
    bundle_temperature = (
        _fit_temperature(torch.cat(bundle_logits), torch.cat(bundle_targets))
        if bundle_logits
        else 1.0
    )
    model.slot_calibration_temperature.copy_(
        torch.tensor(slot_temperatures, dtype=torch.float32, device=device)
    )
    model.decision_calibration_temperature.fill_(decision_temperature)
    model.bundle_calibration_temperature.fill_(bundle_temperature)
    model.calibration_temperature.fill_(
        float(slot_temperatures[ALL_SLOT_ORDER.index("next_action")])
    )
    return {
        "slot_temperatures": [round(value, 6) for value in slot_temperatures],
        "decision_temperature": round(decision_temperature, 6),
        "bundle_temperature": round(bundle_temperature, 6),
    }


def fit_debiased_calibrated(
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
    surface_adv_weight: float = SURFACE_ADV_WEIGHT,
    pair_weight: float = SURFACE_PAIR_WEIGHT,
    representation_adapter_enabled: bool = True,
    surface_adversary_enabled: bool = True,
    train_representation_adapter: bool = True,
    train_surface_adversary: bool = True,
) -> tuple[DebiasedCalibratedReasoner, dict[str, Any]]:
    torch.manual_seed(int(seed))
    random.seed(int(seed))
    marker_ids = [
        int(value)
        for token, value in vocabulary.items()
        if str(token).startswith("history_observation=")
    ]
    model = DebiasedCalibratedReasoner(
        vocabulary_size=len(vocabulary),
        config=config,
        slot_classes=classes,
        history_observation_ids=marker_ids,
        action_bundle_order=action_bundle_order,
        history_category_order=history_category_order(vocabulary),
        vocabulary=vocabulary,
        surface_axis_values_map=surface_axis_values(vocabulary),
        representation_adapter_enabled=representation_adapter_enabled,
        surface_adversary_enabled=surface_adversary_enabled,
    ).to(device)
    if initial_state:
        compatible = {
            key: value
            for key, value in initial_state.items()
            if key in model.state_dict()
            and tuple(model.state_dict()[key].shape) == tuple(value.shape)
        }
        model.load_state_dict(compatible, strict=False)
    _trainable_only_v13(
        model,
        train_representation_adapter=train_representation_adapter,
        train_surface_adversary=train_surface_adversary,
    )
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
            loss = _batch_loss_v13(
                model,
                batch,
                vocabulary,
                classes,
                device,
                surface_adv_weight=surface_adv_weight,
                pair_weight=pair_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
        model.eval()
        values: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(dev_rows), max(1, int(microbatch))):
                values.append(
                    float(
                        _batch_loss_v13(
                            model,
                            dev_rows[start : start + max(1, int(microbatch))],
                            vocabulary,
                            classes,
                            device,
                            surface_adv_weight=surface_adv_weight,
                            pair_weight=pair_weight,
                        ).detach().cpu()
                    )
                )
        current = statistics.mean(values) if values else float("inf")
        if current < best_loss:
            best_loss = current
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    calibration = fit_v13_calibration(model, dev_rows, vocabulary, classes, device, microbatch)
    model.eval()
    return model, calibration


__all__ = [
    "DEBIAS_ACTION_SCALE",
    "MODEL_ARCHITECTURE",
    "SCHEMA_VERSION",
    "SURFACE_AXIS_NAMES",
    "SURFACE_AXIS_PREFIXES",
    "DebiasedCalibratedReasoner",
    "_trainable_only_v13",
    "fit_debiased_calibrated",
    "fit_v13_calibration",
    "gradient_reverse",
    "surface_axis_values",
    "surface_label_tensor",
]
