"""PG-394-LH-SC v8 structured working-memory candidate.

The v8 adapter keeps the frozen v6 decoder and adds a compact, explicit
history feature channel.  Features are computed only from abstract
``history_observation=...`` tokens:

* ordered categorical positions;
* presence, bounded counts, first and last observation;
* bounded adjacent transitions;
* contradiction/failure relative-order flags and history length.

No role, runtime name, source hash, target value, evaluator answer, URL,
payload, wire, browser, or raw response can enter this feature channel.
"""

from __future__ import annotations

import random
import statistics
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from app.pg394_long_horizon import ALL_SLOT_ORDER, MAX_CONTEXT_LENGTH, MAX_HORIZON, _labels, _pad_context
from app.pg394_lh_memory_contrast import CONTRADICTION_STATE_ORDER, MEMORY_STATE_ORDER
from app.pg394_lh_memory_sidechannel import (
    ACTION_BUNDLE_WEIGHT,
    CONTRAST_ROW_WEIGHT,
    TEACHER_KEEP_WEIGHT,
    MemorySideChannelReasoner,
    _trainable_only,
    action_bundle_key,
)


SCHEMA_VERSION = "pg394-lh-v8-structured-checkpoint-v1"
STRUCTURED_ACTION_SCALE = 2.5
STRUCTURED_BUNDLE_SCALE = 3.0
STRUCTURED_AUX_SCALE = 1.5


def history_category_order(vocabulary: Mapping[str, int]) -> tuple[str, ...]:
    return tuple(
        sorted(
            str(token).split("=", 1)[1]
            for token in vocabulary
            if str(token).startswith("history_observation=")
        )
    )


def structured_feature_names(category_order: Sequence[str]) -> tuple[str, ...]:
    categories = tuple(str(value) for value in category_order)
    names: list[str] = []
    for position in range(MAX_HORIZON):
        names.extend(f"ordered_{position}={category}" for category in categories)
    names.extend(f"presence={category}" for category in categories)
    names.extend(f"count={category}" for category in categories)
    names.extend(f"first={category}" for category in categories)
    names.extend(f"last={category}" for category in categories)
    for position in range(MAX_HORIZON - 1):
        names.extend(f"transition_{position}={left}>{right}" for left in categories for right in categories)
    names.extend(
        (
            "relation=has_contradictory",
            "relation=has_typed",
            "relation=contradictory_before_typed",
            "relation=contradictory_after_typed",
            "relation=failure_before_typed",
            "relation=duplicate_before_typed",
            "relation=delayed_before_typed",
            "relation=no_effect_before_typed",
            "relation=replay_missing_before_typed",
            "relation=typed_after_failure",
        )
    )
    names.extend(f"length={length}" for length in range(MAX_HORIZON + 1))
    return tuple(names)


def _history_token_map(vocabulary: Mapping[str, int], category_order: Sequence[str]) -> dict[int, int]:
    category_ids = {str(category): index for index, category in enumerate(category_order)}
    return {
        int(token_id): category_ids[str(token).split("=", 1)[1]]
        for token, token_id in vocabulary.items()
        if str(token).startswith("history_observation=") and str(token).split("=", 1)[1] in category_ids
    }


def structured_feature_tensor(
    context_ids: torch.Tensor,
    context_mask: torch.Tensor,
    *,
    history_token_map: Mapping[int, int],
    category_count: int,
) -> torch.Tensor:
    """Create bounded order-aware features without reading evaluator labels."""

    feature_count = len(structured_feature_names(tuple(str(index) for index in range(category_count))))
    # The name helper above is only used for its stable layout count; the
    # actual category values are represented by indices in this tensor.
    features = torch.zeros((context_ids.shape[0], feature_count), dtype=torch.float32, device=context_ids.device)
    ordered_width = MAX_HORIZON * category_count
    presence_offset = ordered_width
    count_offset = presence_offset + category_count
    first_offset = count_offset + category_count
    last_offset = first_offset + category_count
    transition_offset = last_offset + category_count
    relation_offset = transition_offset + (MAX_HORIZON - 1) * category_count * category_count
    length_offset = relation_offset + 10

    for batch_index in range(context_ids.shape[0]):
        categories: list[int] = []
        for position in context_mask[batch_index].nonzero(as_tuple=False).flatten().tolist():
            category = history_token_map.get(int(context_ids[batch_index, position].item()))
            if category is not None and len(categories) < MAX_HORIZON:
                categories.append(int(category))
        for position, category in enumerate(categories):
            features[batch_index, position * category_count + category] = 1.0
            features[batch_index, presence_offset + category] = 1.0
            features[batch_index, count_offset + category] += 1.0 / MAX_HORIZON
            if position == 0:
                features[batch_index, first_offset + category] = 1.0
            if position == len(categories) - 1:
                features[batch_index, last_offset + category] = 1.0
            if position > 0:
                left = categories[position - 1]
                transition_index = (position - 1) * category_count * category_count + left * category_count + category
                features[batch_index, transition_offset + transition_index] = 1.0

        category_name = {index: str(index) for index in range(category_count)}
        # Relation flags are defined over category indices, so the caller's
        # category order is encoded into the index map before this function.
        # Sentinel indices are attached by the module wrapper below.
        _ = category_name
        features[batch_index, length_offset + min(len(categories), MAX_HORIZON)] = 1.0
    return features


def _relation_feature_tensor(
    context_ids: torch.Tensor,
    context_mask: torch.Tensor,
    *,
    history_token_map: Mapping[int, int],
    category_names: Sequence[str],
) -> torch.Tensor:
    category_count = len(category_names)
    base = structured_feature_tensor(
        context_ids,
        context_mask,
        history_token_map=history_token_map,
        category_count=category_count,
    )
    relation_offset = MAX_HORIZON * category_count + 4 * category_count + (MAX_HORIZON - 1) * category_count * category_count
    relation_index = {name: index for index, name in enumerate(category_names)}
    typed = relation_index.get("typed", -1)
    contradictory = relation_index.get("contradictory", -1)
    failures = {relation_index[name] for name in ("no_effect", "delayed", "duplicate", "replay_missing") if name in relation_index}
    for batch_index in range(context_ids.shape[0]):
        categories: list[int] = []
        for position in context_mask[batch_index].nonzero(as_tuple=False).flatten().tolist():
            category = history_token_map.get(int(context_ids[batch_index, position].item()))
            if category is not None and len(categories) < MAX_HORIZON:
                categories.append(int(category))
        typed_prefix = categories[: categories.index(typed)] if typed in categories else []
        relations = [
            int(contradictory in categories),
            int(typed in categories),
            int(contradictory in categories and typed in categories and categories.index(contradictory) < categories.index(typed)),
            int(contradictory in categories and typed in categories and categories.index(contradictory) > categories.index(typed)),
            int(any(value in failures for value in typed_prefix)),
            int("duplicate" in relation_index and relation_index["duplicate"] in typed_prefix),
            int("delayed" in relation_index and relation_index["delayed"] in typed_prefix),
            int("no_effect" in relation_index and relation_index["no_effect"] in typed_prefix),
            int("replay_missing" in relation_index and relation_index["replay_missing"] in typed_prefix),
            int(typed in categories and any(value in failures for value in typed_prefix)),
        ]
        base[batch_index, relation_offset : relation_offset + len(relations)] = torch.tensor(relations, dtype=base.dtype, device=base.device)
    return base


class StructuredMemorySideChannelReasoner(MemorySideChannelReasoner):
    """v6 sidechannel with an explicit compositional history feature path."""

    def __init__(
        self,
        *,
        vocabulary_size: int,
        config: Any,
        slot_classes: Mapping[str, Mapping[str, int]],
        history_observation_ids: Sequence[int],
        action_bundle_order: Sequence[Sequence[str]],
        history_category_order: Sequence[str],
        vocabulary: Mapping[str, int],
    ) -> None:
        super().__init__(
            vocabulary_size=vocabulary_size,
            config=config,
            slot_classes=slot_classes,
            history_observation_ids=history_observation_ids,
            action_bundle_order=action_bundle_order,
        )
        self.history_category_order = tuple(str(value) for value in history_category_order)
        self.history_token_map = _history_token_map(vocabulary, self.history_category_order)
        feature_dim = len(structured_feature_names(self.history_category_order))
        self.structured_feature_dim = feature_dim
        self.structured_projection = nn.Sequential(
            nn.Linear(feature_dim, config.d_model),
            nn.GELU(),
            nn.LayerNorm(config.d_model),
        )
        self.structured_action_heads = nn.ModuleDict({slot: nn.Linear(config.d_model, len(values)) for slot, values in slot_classes.items()})
        self.structured_bundle_head = nn.Linear(config.d_model, max(1, len(action_bundle_order)))
        self.structured_memory_head = nn.Linear(config.d_model, len(MEMORY_STATE_ORDER))
        self.structured_contradiction_head = nn.Linear(config.d_model, len(CONTRADICTION_STATE_ORDER))
        for module in (*self.structured_action_heads.values(), self.structured_bundle_head, self.structured_memory_head, self.structured_contradiction_head):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def _structured_features(self, context_ids: torch.Tensor, context_mask: torch.Tensor) -> torch.Tensor:
        return _relation_feature_tensor(
            context_ids,
            context_mask,
            history_token_map=self.history_token_map,
            category_names=self.history_category_order,
        )

    def forward(self, context_ids: torch.Tensor, context_mask: torch.Tensor, *, labels: torch.Tensor | None = None) -> dict[str, Any]:
        base = super().forward(context_ids, context_mask, labels=labels)
        structured = self.structured_projection(self._structured_features(context_ids, context_mask))
        outputs = dict(base)
        for slot in ALL_SLOT_ORDER:
            outputs[slot] = base[slot] + STRUCTURED_ACTION_SCALE * self.structured_action_heads[slot](structured)
        outputs["action_bundle"] = base["action_bundle"] + STRUCTURED_BUNDLE_SCALE * self.structured_bundle_head(structured)
        outputs["memory_order"] = base["memory_order"] + STRUCTURED_AUX_SCALE * self.structured_memory_head(structured)
        outputs["contradiction_state"] = base["contradiction_state"] + STRUCTURED_AUX_SCALE * self.structured_contradiction_head(structured)
        return outputs


def _trainable_only_v8(model: StructuredMemorySideChannelReasoner) -> None:
    # Keep every v6 side-channel parameter frozen.  This is a true structural
    # ablation: only the explicit feature projection and its zero-initialized
    # heads may learn.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in (model.structured_projection, model.structured_action_heads, model.structured_bundle_head, model.structured_memory_head, model.structured_contradiction_head):
        for parameter in module.parameters():
            parameter.requires_grad_(True)


def _batch_loss_v8(
    model: StructuredMemorySideChannelReasoner,
    batch: Sequence[Mapping[str, Any]],
    vocabulary: Mapping[str, int],
    classes: Mapping[str, Mapping[str, int]],
    device: torch.device,
) -> torch.Tensor:
    """Sidechannel loss that ignores bundle labels absent from frozen v6."""

    ids, mask = _pad_context(batch, vocabulary, device)
    labels = _labels(batch, classes, device)
    memory_labels = torch.tensor([int(row["memory_labels"]["memory_state_id"]) for row in batch], dtype=torch.long, device=device)
    contradiction_labels = torch.tensor([int(row["memory_labels"]["contradiction_state_id"]) for row in batch], dtype=torch.long, device=device)
    contrast_weights = torch.tensor(
        [CONTRAST_ROW_WEIGHT if bool(row.get("contrast_row")) else 1.0 for row in batch],
        dtype=torch.float32,
        device=device,
    )
    teacher_weights = torch.tensor(
        [0.0 if bool(row.get("contrast_row")) else TEACHER_KEEP_WEIGHT for row in batch],
        dtype=torch.float32,
        device=device,
    )
    output = model(ids, mask, labels=labels)
    action_loss = torch.stack(
        [F.cross_entropy(output[slot], labels[:, index], reduction="none") for index, slot in enumerate(ALL_SLOT_ORDER)],
        dim=1,
    ).mean(dim=1)
    memory_loss = F.cross_entropy(output["memory_order"], memory_labels, reduction="none")
    contradiction_loss = F.cross_entropy(output["contradiction_state"], contradiction_labels, reduction="none")
    known_indices = [index for index, row in enumerate(batch) if action_bundle_key(row["target_values"]) in model.action_bundle_index]
    if known_indices:
        known = torch.tensor(known_indices, dtype=torch.long, device=device)
        bundle_labels = torch.tensor(
            [model.action_bundle_index[action_bundle_key(batch[index]["target_values"])] for index in known_indices],
            dtype=torch.long,
            device=device,
        )
        bundle_loss = F.cross_entropy(output["action_bundle"][known], bundle_labels, reduction="none")
        bundle_weights = contrast_weights[known]
        weighted_bundle = (bundle_loss * bundle_weights).sum() / bundle_weights.sum().clamp_min(1.0)
    else:
        weighted_bundle = output["action_bundle"].sum() * 0.0
    teacher_loss = []
    for slot in ALL_SLOT_ORDER:
        teacher_loss.append(
            F.kl_div(
                F.log_softmax(output[slot], dim=-1),
                F.softmax(output["base_logits"][slot], dim=-1),
                reduction="none",
            ).sum(dim=-1)
        )
    teacher = torch.stack(teacher_loss, dim=1).mean(dim=1)
    weighted_action = (action_loss * contrast_weights).sum() / contrast_weights.sum().clamp_min(1.0)
    weighted_teacher = (teacher * teacher_weights).sum() / teacher_weights.sum().clamp_min(1.0)
    weighted_memory = (memory_loss * contrast_weights).sum() / contrast_weights.sum().clamp_min(1.0)
    weighted_contradiction = (contradiction_loss * contrast_weights).sum() / contrast_weights.sum().clamp_min(1.0)
    return (
        weighted_action
        + 0.75 * (weighted_memory + weighted_contradiction)
        + ACTION_BUNDLE_WEIGHT * weighted_bundle
        + 2.0 * weighted_teacher
        + 0.001 * output["balance"]
    )


def fit_structured_memory_sidechannel(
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
) -> StructuredMemorySideChannelReasoner:
    torch.manual_seed(int(seed))
    random.seed(int(seed))
    category_order = history_category_order(vocabulary)
    marker_ids = [int(value) for token, value in vocabulary.items() if str(token).startswith("history_observation=")]
    model = StructuredMemorySideChannelReasoner(
        vocabulary_size=len(vocabulary),
        config=config,
        slot_classes=classes,
        history_observation_ids=marker_ids,
        action_bundle_order=action_bundle_order,
        history_category_order=category_order,
        vocabulary=vocabulary,
    ).to(device)
    if initial_state:
        compatible = {
            key: value
            for key, value in initial_state.items()
            if key in model.state_dict() and tuple(model.state_dict()[key].shape) == tuple(value.shape)
        }
        model.load_state_dict(compatible, strict=False)
    with torch.no_grad():
        model.history_token_embedding.weight.copy_(model.backbone.token_embedding.weight.detach())
    _trainable_only_v8(model)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=6e-4, weight_decay=0.01)
    order = list(range(len(train_rows)))
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    for epoch in range(max(1, int(epochs))):
        random.Random(int(seed) + epoch).shuffle(order)
        model.train()
        for start in range(0, len(order), max(1, int(microbatch))):
            batch = [train_rows[index] for index in order[start : start + max(1, int(microbatch))]]
            loss = _batch_loss_v8(model, batch, vocabulary, classes, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([parameter for parameter in model.parameters() if parameter.requires_grad], 1.0)
            optimizer.step()
        model.eval()
        values: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(dev_rows), max(1, int(microbatch))):
                values.append(float(_batch_loss_v8(model, dev_rows[start : start + max(1, int(microbatch))], vocabulary, classes, device).detach().cpu()))
        current = statistics.mean(values) if values else float("inf")
        if current < best_loss:
            best_loss = current
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


__all__ = [
    "SCHEMA_VERSION",
    "STRUCTURED_ACTION_SCALE",
    "STRUCTURED_BUNDLE_SCALE",
    "STRUCTURED_AUX_SCALE",
    "StructuredMemorySideChannelReasoner",
    "fit_structured_memory_sidechannel",
    "history_category_order",
    "structured_feature_names",
    "structured_feature_tensor",
]
