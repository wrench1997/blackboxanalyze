"""PG-394-LH-SC v9 branch-consistency and calibrated decision-mode adapter.

The v9 adapter keeps the frozen v8 structured-memory backbone and adds two
small evaluator-independent controls:

* a decision-mode head for ASK/abstain/probe/replay;
* a pairwise action-bundle margin objective for same-surface counterfactuals.

Only abstract history tokens reach the model.  Calibration is fit on the
candidate dev split and stored as a scalar temperature; it never reads an
independent holdout answer at inference time.
"""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from app.pg394_long_horizon import ALL_SLOT_ORDER, MAX_CONTEXT_LENGTH, PROMOTION, _labels, _pad_context, canonical_sha
from app.pg394_lh_memory_sidechannel import (
    ACTION_BUNDLE_WEIGHT,
    CONTRAST_ROW_WEIGHT,
    TEACHER_KEEP_WEIGHT,
    action_bundle_key,
)
from app.pg394_lh_v8_structured import (
    StructuredMemorySideChannelReasoner,
    _trainable_only_v8,
    history_category_order,
)


SCHEMA_VERSION = "pg394-lh-v9-branch-consistency-checkpoint-v1"
DECISION_MODE_ORDER = ("ask", "abstain", "probe", "replay")
BRANCH_OVERRIDE_THRESHOLD = 0.72
V9_CONTRAST_WEIGHT = 4.0
V9_DECISION_WEIGHT = 2.5
V9_PAIR_MARGIN_WEIGHT = 1.5


def build_branch_consistency_dataset(base_artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze v8 rows and add only auditable v9 training metadata."""

    rows = [dict(row) for row in base_artifact.get("rows", [])]
    pair_ids = sorted({str(row.get("contrast_pair_id")) for row in rows if row.get("contrast_pair_id")})
    contexts = [tuple(str(token) for token in row.get("context_tokens", [])) for row in rows]
    context_overlap = len(
        {
            context
            for context, row in zip(contexts, rows)
            if row.get("split") == "train"
        }
        & {
            context
            for context, row in zip(contexts, rows)
            if row.get("split") == "dev"
        }
    )
    artifact: dict[str, Any] = {
        "schema_version": "pg394-lh-v9-branch-consistency-dataset-v1",
        "dataset_id": "pg394_lh_v9_branch_consistency_training_dataset_v1",
        "experiment_id": "PG-394-LH-SC-v9-branch-consistency",
        "status": "abstract_candidate_training_quarantine",
        "base_dataset_sha256": str(base_artifact.get("dataset_sha256") or ""),
        "rows": rows,
        "counts": {
            "records": len(rows),
            "train_records": sum(row.get("split") == "train" for row in rows),
            "dev_records": sum(row.get("split") == "dev" for row in rows),
            "ask_records": sum(decision_mode_for_row(row) == "ask" for row in rows),
            "abstain_records": sum(decision_mode_for_row(row) == "abstain" for row in rows),
            "contrast_pair_count": len(pair_ids),
            "source_hash_count": int((base_artifact.get("counts") or {}).get("source_hash_count", 0)),
            "seed_count": int((base_artifact.get("counts") or {}).get("seed_count", 0)),
            "context_overlap_train_dev": context_overlap,
            "max_context_length": max((len(context) for context in contexts), default=0),
        },
        "pair_contract": {
            "same_surface_history_only": True,
            "pair_count": len(pair_ids),
            "pair_labels_are_evaluator_side": True,
            "pair_margin_loss_only": True,
        },
        "context_firewall": dict(base_artifact.get("context_firewall") or {}),
        "execution_contract": {
            "training_eligible": 1,
            "browser_started": False,
            "docker_started": False,
            "network_contacted": False,
            "wire_created": False,
            "persistent_state": False,
        },
        "capacity_contract": {
            "max_context_length": MAX_CONTEXT_LENGTH,
            "all_context_lengths_within_limit": all(len(context) <= MAX_CONTEXT_LENGTH for context in contexts),
            "no_implicit_truncation": True,
        },
        "promotion": dict(PROMOTION),
    }
    artifact["dataset_sha256"] = canonical_sha({key: value for key, value in artifact.items() if key != "dataset_sha256"})
    return artifact


def decision_mode_for_row(row: Mapping[str, Any]) -> str:
    action = str((row.get("target_values") or {}).get("next_action", ""))
    if action == "ask":
        return "ask"
    if action == "abstain":
        return "abstain"
    if action == "replay":
        return "replay"
    return "probe"


class BranchConsistencyReasoner(StructuredMemorySideChannelReasoner):
    """v8 structured memory plus safe decision-mode and calibration state."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.decision_mode_head = nn.Linear(self.structured_projection[-1].normalized_shape[0], len(DECISION_MODE_ORDER))
        nn.init.zeros_(self.decision_mode_head.weight)
        nn.init.zeros_(self.decision_mode_head.bias)
        self.register_buffer("calibration_temperature", torch.ones(1, dtype=torch.float32))

    def forward(self, context_ids: torch.Tensor, context_mask: torch.Tensor, *, labels: torch.Tensor | None = None) -> dict[str, Any]:
        outputs = super().forward(context_ids, context_mask, labels=labels)
        structured = self.structured_projection(self._structured_features(context_ids, context_mask))
        outputs["decision_mode"] = self.decision_mode_head(structured)
        return outputs


def _trainable_only_v9(model: BranchConsistencyReasoner) -> None:
    _trainable_only_v8(model)
    for parameter in model.decision_mode_head.parameters():
        parameter.requires_grad_(True)


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def _batch_loss_v9(
    model: BranchConsistencyReasoner,
    batch: Sequence[Mapping[str, Any]],
    vocabulary: Mapping[str, int],
    classes: Mapping[str, Mapping[str, int]],
    device: torch.device,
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
    decision_labels = torch.tensor([decision_index[decision_mode_for_row(row)] for row in batch], dtype=torch.long, device=device)
    decision_loss = F.cross_entropy(output["decision_mode"], decision_labels, reduction="none")
    decision_weights = torch.tensor(
        [3.0 if decision_mode_for_row(row) in {"ask", "abstain"} else 1.0 for row in batch],
        dtype=torch.float32,
        device=device,
    )

    known_indices = [index for index, row in enumerate(batch) if action_bundle_key(row["target_values"]) in model.action_bundle_index]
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
        left_logits = output["action_bundle"][left]
        right_logits = output["action_bundle"][right]
        margin = F.relu(1.0 - (left_logits[left_label] - left_logits[right_label]) - (right_logits[right_label] - right_logits[left_label]))
        pair_losses.append(margin)
    pair_loss = torch.stack(pair_losses).mean() if pair_losses else output["action_bundle"].sum() * 0.0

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
    return (
        _weighted_mean(action_loss, contrast_weights)
        + V9_DECISION_WEIGHT * _weighted_mean(decision_loss, decision_weights * contrast_weights)
        + ACTION_BUNDLE_WEIGHT * weighted_bundle
        + V9_PAIR_MARGIN_WEIGHT * pair_loss
        + 0.75 * _weighted_mean(teacher, teacher_weights)
        + 0.001 * output["balance"]
    )


def fit_calibration_temperature(
    model: BranchConsistencyReasoner,
    rows: Sequence[Mapping[str, Any]],
    vocabulary: Mapping[str, int],
    classes: Mapping[str, Mapping[str, int]],
    device: torch.device,
    microbatch: int,
) -> float:
    """Fit one scalar temperature on dev-only abstract labels."""

    logits: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    next_classes = classes["next_action"]
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), max(1, int(microbatch))):
            batch = rows[start : start + max(1, int(microbatch))]
            ids, mask = _pad_context(batch, vocabulary, device)
            output = model(ids, mask)
            logits.append(output["next_action"].detach())
            targets.append(torch.tensor([int(next_classes[str(row["target_values"]["next_action"])]) for row in batch], dtype=torch.long, device=device))
    if not logits:
        return 1.0
    all_logits = torch.cat(logits, dim=0)
    all_targets = torch.cat(targets, dim=0)
    log_temperature = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.25, max_iter=30, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        temperature = log_temperature.exp().clamp(0.5, 8.0)
        loss = F.cross_entropy(all_logits / temperature, all_targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    value = float(log_temperature.detach().exp().clamp(0.5, 8.0).item())
    model.calibration_temperature.fill_(value)
    return value


def fit_branch_consistency(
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
) -> tuple[BranchConsistencyReasoner, float]:
    torch.manual_seed(int(seed))
    random.seed(int(seed))
    category_order = history_category_order(vocabulary)
    marker_ids = [int(value) for token, value in vocabulary.items() if str(token).startswith("history_observation=")]
    model = BranchConsistencyReasoner(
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
    _trainable_only_v9(model)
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
    "BRANCH_OVERRIDE_THRESHOLD",
    "DECISION_MODE_ORDER",
    "SCHEMA_VERSION",
    "BranchConsistencyReasoner",
    "build_branch_consistency_dataset",
    "decision_mode_for_row",
    "fit_branch_consistency",
    "fit_calibration_temperature",
]
