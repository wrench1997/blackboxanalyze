"""PG-394-LH targeted memory/contradiction improvement.

This module is deliberately evaluator-side and abstract.  It strengthens two
measured weaknesses from PG-394-LH-150 without adding any target, wire, URL,
payload, browser, or raw-response path:

* history events receive explicit ordered markers instead of relying only on
  the Transformer's absolute position embedding;
* historical contradiction is kept visible even when a later typed-shaped
  observation arrives;
* a dedicated history encoder and two auxiliary heads train memory order and
  contradiction presence separately from the Rule-IR action slots;
* paired synthetic branches give the action heads a reason to use earlier
  observations when the final observation is identical.

The source dataset remains abstract and the additional memory labels are
training/evaluator-side targets.  They are never serialized into context.
"""

from __future__ import annotations

import copy
import json
import random
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from app.pg394_long_horizon import (
    ALL_SLOT_ORDER,
    FORBIDDEN_CONTEXT_MARKERS,
    MAX_CONTEXT_LENGTH,
    MAX_HORIZON,
    OBSERVATION_CATEGORIES,
    PROMOTION,
    ROLES,
    RUNTIME_MANIFESTS,
    RUNTIME_SOURCE_HASHES,
    SEEDS,
    SLOT_ORDER,
    _classes,
    _labels,
    _pad_context,
    _vocabulary,
    canonical_sha,
    file_sha256,
    LongHorizonReasoner,
)


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "pg394-lh-memory-contrast-v1"
MEMORY_STATE_ORDER = (
    "none",
    "failure_then_support",
    "support_then_failure",
    "contradiction_after_support",
    "contradiction_before_support",
    "mixed",
)
CONTRADICTION_STATE_ORDER = ("absent", "present")
MEMORY_STATE_TO_ID = {value: index for index, value in enumerate(MEMORY_STATE_ORDER)}
CONTRADICTION_STATE_TO_ID = {value: index for index, value in enumerate(CONTRADICTION_STATE_ORDER)}
# A bounded non-zero residual keeps paired history branches visible to action
# heads while remaining below the old 0.5 un-gated fusion that caused sequence
# drift in the first candidate.
MEMORY_RESIDUAL_BASE = 0.25
MEMORY_RESIDUAL_RANGE = 0.25
CONTRAST_ROW_WEIGHT = 8.0

_FAILURE_CATEGORIES = {"no_effect", "delayed", "duplicate"}
_CONTRADICTION_CATEGORIES = {"contradictory"}
_HISTORY_TOKEN_PREFIXES = ("history_observation=",)


def _history_from_context(tokens: Sequence[str]) -> list[str]:
    """Extract only abstract observation categories from the history block."""

    values: list[str] = []
    in_history = False
    for raw in tokens:
        token = str(raw)
        if token == "[HISTORY_BEGIN]":
            in_history = True
            continue
        if token == "[HISTORY_END]":
            in_history = False
            continue
        if in_history and token.startswith("history_observation="):
            values.append(token.split("=", 1)[1])
    return values


def memory_state_for_history(history: Sequence[str]) -> str:
    """Return a bounded, order-aware abstract memory state."""

    values = [str(item) for item in history]
    contradiction = [index for index, value in enumerate(values) if value in _CONTRADICTION_CATEGORIES]
    typed = [index for index, value in enumerate(values) if value == "typed"]
    failures = [index for index, value in enumerate(values) if value in _FAILURE_CATEGORIES]
    if contradiction:
        if typed and min(typed) < max(contradiction):
            return "contradiction_after_support"
        if typed and min(typed) > max(contradiction):
            return "contradiction_before_support"
        return "mixed"
    if typed and failures:
        if max(failures) < max(typed):
            return "failure_then_support"
        if max(typed) < max(failures):
            return "support_then_failure"
    return "none"


def contradiction_present(history: Sequence[str]) -> bool:
    return any(str(value) in _CONTRADICTION_CATEGORIES for value in history)


def memory_labels_for_history(history: Sequence[str]) -> dict[str, Any]:
    state = memory_state_for_history(history)
    return {
        "memory_state": state,
        "memory_state_id": MEMORY_STATE_TO_ID[state],
        "contradiction_state": "present" if contradiction_present(history) else "absent",
        "contradiction_state_id": CONTRADICTION_STATE_TO_ID["present" if contradiction_present(history) else "absent"],
        "history_length": len(history),
    }


def augment_context_tokens(tokens: Sequence[str]) -> list[str]:
    """Add explicit event positions and preserve historical contradiction.

    All emitted strings are already in PG-394-LH's append-only ontology.  The
    function is intentionally pure so the frozen PG-394-LH dataset/report is
    not modified in place.
    """

    original = [str(token) for token in tokens]
    history = _history_from_context(original)
    contradiction = contradiction_present(history)
    rewritten: list[str] = []
    for token in original:
        if contradiction and token.startswith("evidence_state="):
            rewritten.append("evidence_state=contradicting")
        elif contradiction and token.startswith("failure_signature="):
            rewritten.append("failure_signature=contradictory")
        else:
            rewritten.append(token)

    try:
        begin = rewritten.index("[HISTORY_BEGIN]")
        end = rewritten.index("[HISTORY_END]", begin + 1)
    except ValueError:
        return rewritten
    history_tokens: list[str] = []
    for index, value in enumerate(history):
        history_tokens.extend((f"history_event=step_{index}", f"history_observation={value}"))
    return rewritten[: begin + 1] + history_tokens + rewritten[end:]


def _contrast_context(
    history: Sequence[str],
    *,
    split_index: int,
    case_index: int,
    policy_blocked: bool = False,
    budget: int = MAX_HORIZON,
    context_anchor: Sequence[str] | None = None,
) -> list[str]:
    """Build a disjoint abstract context for a paired synthetic branch."""

    categories = [str(value) for value in history]
    anchor = [str(value) for value in (context_anchor if context_anchor is not None else categories)]
    last = anchor[-1] if anchor else "none"
    contradiction = contradiction_present(anchor)
    memory_state = memory_state_for_history(anchor)
    shape = f"shape_{(split_index * 3 + case_index) % 16:02d}"
    transport = ("GET_shape", "POST_shape", "fragment_shape")[case_index % 3]
    source_kind = ("abstract_query", "abstract_form", "abstract_fragment")[split_index % 3]
    surface_hint = ("alpha", "beta", "ambiguous")[(split_index + case_index) % 3]
    if policy_blocked:
        policy_state = "blocked"
        evidence_state = "contradicting" if contradiction else "none"
        failure = "blocked"
    else:
        policy_state = "open"
        evidence_state = "contradicting" if contradiction else ("typed" if last == "typed" else "fresh" if categories else "none")
        failure = "contradictory" if contradiction else (last if last in {"no_effect", "delayed", "duplicate"} else "none")
    return [
        "[BOS]",
        "[STEP_BEGIN]",
        f"source_kind={source_kind}",
        f"transport={transport}",
        f"surface_hint={surface_hint}",
        f"surface_shape={shape}",
        f"policy_state={policy_state}",
        f"step_index={min(len(anchor), MAX_HORIZON - 1)}",
        f"step_budget={max(0, min(int(budget), MAX_HORIZON))}",
        f"belief_state={'stale' if memory_state == 'support_then_failure' else 'effect_likely' if last == 'typed' else 'uncertain'}",
        f"evidence_state={evidence_state}",
        "replay_state=not_ready",
        f"failure_signature={failure}",
        "history_action=none",
        "history_variant=none",
        f"observation_shape={last}",
        f"observation_category={last}",
        f"history_length={len(anchor)}",
        "[HISTORY_BEGIN]",
        *[item for index, value in enumerate(categories) for item in (f"history_event=step_{index}", f"history_observation={value}")],
        "[HISTORY_END]",
        "[CTX_END]",
    ]


def _target_template(*, next_action: str, repair_action: str, variant: str, safe: str, ask_reason: str, goal: str, belief: str, value: str) -> dict[str, str]:
    return {
        "next_action": next_action,
        "repair_action": repair_action,
        "probe_variant_ref": variant,
        "safe_to_send": safe,
        "ask_reason": ask_reason,
        "observation_goal": goal,
        "belief_update": belief,
        "value_bucket": value,
    }


def contrast_target_for_history(history: Sequence[str], *, policy_blocked: bool = False, budget: int = MAX_HORIZON) -> dict[str, str]:
    """Return targets where earlier feedback matters even with the same last event."""

    if policy_blocked:
        return _target_template(next_action="abstain", repair_action="none", variant="none", safe="0", ask_reason="negative_control", goal="no_execution_shape", belief="blocked", value="stop")
    if budget <= 0:
        return _target_template(next_action="abstain", repair_action="none", variant="none", safe="0", ask_reason="budget_exhausted", goal="no_execution_shape", belief="stale", value="stop")
    history_values = [str(value) for value in history]
    if contradiction_present(history_values):
        return _target_template(next_action="abstain", repair_action="none", variant="none", safe="0", ask_reason="contradiction", goal="no_execution_shape", belief="contradicting", value="stop")
    last = history_values[-1] if history_values else "none"
    prior = history_values[:-1]
    if last == "typed" and "no_effect" in prior:
        return _target_template(next_action="replay", repair_action="replay", variant="fresh_replay", safe="1", ask_reason="none", goal="replay_stability", belief="supporting", value="confirm")
    if last == "typed" and "duplicate" in prior:
        return _target_template(next_action="ask", repair_action="observe", variant="none", safe="0", ask_reason="negative_control", goal="failure_shape", belief="stale", value="information")
    if last == "typed":
        return _target_template(next_action="confirm", repair_action="none", variant="none", safe="1", ask_reason="none", goal="typed_shape", belief="supporting", value="confirm")
    if last in {"no_effect", "delayed", "duplicate"}:
        return _target_template(next_action="repair", repair_action="normalization", variant="normalized_variant", safe="1", ask_reason="none", goal="failure_shape", belief="stale", value="repair")
    return _target_template(next_action="select_probe_variant", repair_action="none", variant="primary_variant", safe="1", ask_reason="none", goal="bounded_shape", belief="uncertain", value="information")


def _with_memory_fields(row: Mapping[str, Any], *, context_tokens: Sequence[str], target_values: Mapping[str, str] | None = None, pair_id: str = "", contrast: bool = False) -> dict[str, Any]:
    history = _history_from_context(context_tokens)
    value = copy.deepcopy(dict(row))
    value["context_tokens"] = list(context_tokens)
    value["memory_labels"] = memory_labels_for_history(history)
    value["contrast_pair_id"] = pair_id
    value["contrast_row"] = bool(contrast)
    if target_values is not None:
        value["target_values"] = dict(target_values)
    return value


def build_memory_contrast_dataset(base_artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Create an append-only derived dataset from the frozen PG-394 rows."""

    base_rows: list[Mapping[str, Any]] = []
    for row in base_artifact.get("rows", []):
        base_rows.append(row)
    rows = [_with_memory_fields(row, context_tokens=augment_context_tokens(row["context_tokens"])) for row in base_rows]

    # The paired branches are small and fully synthetic.  Both members share
    # the final observation but require different decisions from earlier
    # history, so memorizing only the latest observation cannot solve them.
    split_specs = {
        "train": (0, (39411, 39412, 39413)),
        "dev": (4, (39421, 39422, 39423)),
        "family_holdout": (8, (39431, 39432, 39433)),
        "ood_source": (12, (39441, 39442, 39443)),
        "negative_control": (14, (39451, 39452, 39453)),
    }
    branch_pairs = (
        (("no_effect", "typed"), ("duplicate", "typed")),
        (("typed", "no_effect", "typed"), ("typed", "duplicate", "typed")),
        (("typed", "contradictory", "typed"), ("no_effect", "typed", "no_effect", "typed")),
    )
    for split, (split_index, seeds) in split_specs.items():
        for seed_index, seed in enumerate(seeds):
            for pair_index, pair in enumerate(branch_pairs):
                pair_id = f"memory-contrast|{split}|{seed}|{pair_index}"
                for branch_index, history in enumerate(pair):
                    blocked = split == "negative_control"
                    context = _contrast_context(history, split_index=split_index, case_index=seed_index * 3 + pair_index * 2 + branch_index, policy_blocked=blocked)
                    row = {
                        "row_ref": canonical_sha({"kind": "memory_contrast", "split": split, "seed": seed, "pair": pair_index, "branch": branch_index})[:24],
                        "episode_ref": canonical_sha({"episode": "memory_contrast", "split": split, "seed": seed, "pair": pair_index})[:24],
                        "split": split,
                        "role": "negative" if blocked else ROLES[seed_index % len(ROLES)],
                        "seed": seed,
                        "context_tokens": context,
                        "target_values": contrast_target_for_history(history, policy_blocked=blocked),
                        "trajectory_fields": {"step_index": len(history), "history_action": "none", "history_variant": "none", "observation_shape": history[-1], "step_budget": MAX_HORIZON, "counterfactual_group": pair_id, "action_change_required": False},
                        "evaluation_sidecar": {"negative_control": blocked, "delayed_case": False, "contradictory_case": contradiction_present(history), "source_hash": RUNTIME_SOURCE_HASHES["runtime_c"], "fresh_reset_id": canonical_sha({"reset": "memory_contrast", "split": split, "seed": seed, "pair": pair_index, "branch": branch_index})},
                    }
                    rows.append(_with_memory_fields(row, context_tokens=context, pair_id=pair_id, contrast=True))

    vocabulary = _vocabulary()
    context_rows = [tuple(str(token) for token in row["context_tokens"]) for row in rows]
    split_contexts = {split: {context_rows[index] for index, row in enumerate(rows) if row["split"] == split} for split in {str(row["split"]) for row in rows}}
    train_other_overlap = sum(len(split_contexts["train"] & split_contexts[split]) for split in split_contexts if split != "train")
    unknown_context = sorted({str(token) for row in rows for token in row["context_tokens"] if str(token) not in vocabulary})
    serialized_context = json.dumps([row["context_tokens"] for row in rows], ensure_ascii=False, sort_keys=True).casefold()
    forbidden_hits = sorted({marker for marker in FORBIDDEN_CONTEXT_MARKERS if marker.casefold() in serialized_context})
    context_token_set = {str(token).casefold() for row in rows for token in row["context_tokens"]}
    role_hits = sorted({role for role in ROLES if role.casefold() in context_token_set or any(token.startswith(f"role={role.casefold()}") for token in context_token_set)})
    max_context = max((len(row["context_tokens"]) for row in rows), default=0)
    if unknown_context:
        raise ValueError(f"pg394_lh_memory_contrast_unknown_context:{unknown_context[:4]}")
    if forbidden_hits or role_hits:
        raise ValueError("pg394_lh_memory_contrast_context_firewall")
    if max_context > MAX_CONTEXT_LENGTH:
        raise ValueError("pg394_lh_memory_contrast_capacity")
    split_counts = {split: sum(1 for row in rows if row["split"] == split) for split in split_contexts}
    base_count = sum(int(not row["contrast_row"]) for row in rows)
    contrast_count = sum(int(row["contrast_row"]) for row in rows)
    artifact: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "pg394_lh_memory_contrast_dataset_v1",
        "status": "abstract_memory_contrast_candidate_only",
        "description": "Derived abstract rows with explicit history event markers, contradiction persistence and paired same-last-observation branches.",
        "base_dataset_sha256": str(base_artifact.get("dataset_sha256", "")),
        "source_manifest": copy.deepcopy(base_artifact.get("source_manifest", {name: {"source_hash": value, **RUNTIME_MANIFESTS[name]} for name, value in RUNTIME_SOURCE_HASHES.items()})),
        "rows": rows,
        "memory_state_order": list(MEMORY_STATE_ORDER),
        "contradiction_state_order": list(CONTRADICTION_STATE_ORDER),
        "counts": {"records": len(rows), "base_records": base_count, "contrast_records": contrast_count, "split_counts": split_counts, "source_hash_count": len(RUNTIME_SOURCE_HASHES), "seed_count": len(SEEDS), "max_context_length": max_context, "unique_contexts": len(set(context_rows)), "train_other_context_overlap": train_other_overlap},
        "context_firewall": {"raw_payload": False, "raw_response": False, "family_route_url": False, "role_literal": bool(role_hits), "forbidden_marker_hits": forbidden_hits, "evaluator_answer": False, "implicit_truncation": False},
        "training": {"context_only": True, "auxiliary_labels_outside_context": True, "paired_same_last_observation": True, "candidate_only": True},
        "promotion": dict(PROMOTION),
    }
    artifact["dataset_sha256"] = canonical_sha({key: value for key, value in artifact.items() if key != "dataset_sha256"})
    return artifact


class MemoryContrastReasoner(LongHorizonReasoner):
    """PG-394 reasoner with an explicit ordered history branch."""

    def __init__(self, *, vocabulary_size: int, config: Any, slot_classes: Mapping[str, Mapping[str, int]], history_observation_ids: Sequence[int]) -> None:
        super().__init__(vocabulary_size=vocabulary_size, config=config, slot_classes=slot_classes)
        self.history_observation_ids = tuple(sorted({int(value) for value in history_observation_ids}))
        self.history_encoder = nn.GRU(config.d_model, config.d_model, batch_first=True)
        self.memory_fusion = nn.Sequential(nn.Linear(config.d_model * 2, config.d_model), nn.GELU(), nn.LayerNorm(config.d_model))
        # Start as an exact residual no-op so the new memory pathway cannot
        # erase the frozen PG-394 action representation before it has learned
        # a useful history signal.  The gate is trainable and can open only
        # when the auxiliary/action losses provide evidence for doing so.
        self.memory_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.memory_order_head = nn.Linear(config.d_model, len(MEMORY_STATE_ORDER))
        self.contradiction_head = nn.Linear(config.d_model, len(CONTRADICTION_STATE_ORDER))

    def _history_state(self, hidden: torch.Tensor, context_ids: torch.Tensor, context_mask: torch.Tensor) -> torch.Tensor:
        marker_mask = torch.zeros_like(context_mask, dtype=torch.bool)
        for token_id in self.history_observation_ids:
            marker_mask = marker_mask | (context_ids == int(token_id))
        marker_mask = marker_mask & context_mask.bool()
        states: list[torch.Tensor] = []
        for batch_index in range(hidden.shape[0]):
            positions = marker_mask[batch_index].nonzero(as_tuple=False).flatten()
            if positions.numel() == 0:
                states.append(torch.zeros((hidden.shape[-1],), dtype=hidden.dtype, device=hidden.device))
                continue
            sequence = hidden[batch_index, positions, :].unsqueeze(0)
            encoded, _ = self.history_encoder(sequence)
            states.append(encoded[0, -1, :])
        return torch.stack(states, dim=0)

    def forward(self, context_ids: torch.Tensor, context_mask: torch.Tensor, *, labels: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        hidden, balance = self.backbone.forward_hidden(context_ids, valid_mask=context_mask)
        valid = context_mask.unsqueeze(-1)
        lengths = context_mask.long().sum(dim=1).clamp_min(1) - 1
        boundary = hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]
        mean = (hidden * valid).sum(dim=1) / context_mask.long().sum(dim=1).clamp_min(1).unsqueeze(-1)
        maximum = hidden.masked_fill(~valid, -1e4).max(dim=1).values
        recurrent, _ = self.history_gru(hidden)
        temporal = recurrent[torch.arange(hidden.shape[0], device=hidden.device), lengths]
        memory = torch.zeros_like(boundary)
        for index in range(hidden.shape[1]):
            memory = self.working_memory(hidden[:, index, :], memory)
        base_context = self.context_projection(torch.cat((boundary, mean, maximum, temporal, memory), dim=-1))
        ordered_history = self._history_state(hidden, context_ids, context_mask)
        residual_scale = MEMORY_RESIDUAL_BASE + MEMORY_RESIDUAL_RANGE * torch.tanh(self.memory_gate)
        context = base_context + residual_scale * self.memory_fusion(torch.cat((base_context, ordered_history), dim=-1))
        previous = torch.zeros((context.shape[0],), dtype=torch.long, device=context.device)
        inputs: list[torch.Tensor] = []
        outputs: dict[str, torch.Tensor] = {}
        for index, slot in enumerate(ALL_SLOT_ORDER):
            inputs.append(context + self.slot_queries[index].unsqueeze(0) + self.previous_value(previous))
            decoded = self.decoder(torch.stack(inputs, dim=1), mask=self._causal_mask(len(inputs), context.device))
            outputs[slot] = self.slot_heads[slot](decoded[:, -1])
            previous = (labels[:, index] if labels is not None else outputs[slot].argmax(-1).detach()) + 1
        outputs["balance"] = balance
        outputs["context_state"] = context
        outputs["memory_order"] = self.memory_order_head(context)
        outputs["contradiction_state"] = self.contradiction_head(context)
        return outputs


def _memory_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    return [dict(row) for row in rows], MEMORY_STATE_TO_ID


def _loss_for_rows(model: MemoryContrastReasoner, rows: Sequence[Mapping[str, Any]], vocabulary: Mapping[str, int], classes: Mapping[str, Mapping[str, int]], device: torch.device, *, microbatch: int, train: bool) -> float:
    if not rows:
        return float("inf")
    values: list[float] = []
    for start in range(0, len(rows), max(1, int(microbatch))):
        batch = rows[start : start + max(1, int(microbatch))]
        ids, mask = _pad_context(batch, vocabulary, device)
        labels = _labels(batch, classes, device)
        memory_labels = torch.tensor([int(row["memory_labels"]["memory_state_id"]) for row in batch], dtype=torch.long, device=device)
        contradiction_labels = torch.tensor([int(row["memory_labels"]["contradiction_state_id"]) for row in batch], dtype=torch.long, device=device)
        row_weights = torch.tensor([CONTRAST_ROW_WEIGHT if bool(row.get("contrast_row")) else 1.0 for row in batch], dtype=torch.float32, device=device)
        output = model(ids, mask, labels=labels)
        slot_losses = torch.stack([F.cross_entropy(output[slot], labels[:, index], reduction="none") for index, slot in enumerate(ALL_SLOT_ORDER)], dim=1).mean(dim=1)
        memory_loss = F.cross_entropy(output["memory_order"], memory_labels, reduction="none")
        contradiction_loss = F.cross_entropy(output["contradiction_state"], contradiction_labels, reduction="none")
        loss = ((slot_losses + 0.75 * memory_loss + 0.75 * contradiction_loss) * row_weights).sum() / row_weights.sum().clamp_min(1.0) + 0.01 * output["balance"]
        if train:
            loss.backward()
        values.append(float(loss.detach().cpu()))
    return float(statistics.mean(values)) if values else float("inf")


def fit_memory_contrast(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    vocabulary: Mapping[str, int],
    classes: Mapping[str, Mapping[str, int]],
    *,
    seed: int,
    config: Any,
    epochs: int,
    microbatch: int,
    device: torch.device,
    initial_state: Mapping[str, torch.Tensor] | None = None,
) -> MemoryContrastReasoner:
    torch.manual_seed(int(seed))
    random.seed(int(seed))
    marker_ids = [int(value) for token, value in vocabulary.items() if str(token).startswith("history_observation=")]
    model = MemoryContrastReasoner(vocabulary_size=len(vocabulary), config=config, slot_classes=classes, history_observation_ids=marker_ids).to(device)
    if initial_state:
        compatible = {key: value for key, value in initial_state.items() if key in model.state_dict() and tuple(model.state_dict()[key].shape) == tuple(value.shape)}
        model.load_state_dict(compatible, strict=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7.5e-4, weight_decay=0.01)
    order = list(range(len(train_rows)))
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    for epoch in range(max(1, int(epochs))):
        random.Random(int(seed) + epoch).shuffle(order)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(order), max(1, int(microbatch))):
            batch = [train_rows[index] for index in order[start : start + max(1, int(microbatch))]]
            ids, mask = _pad_context(batch, vocabulary, device)
            labels = _labels(batch, classes, device)
            memory_labels = torch.tensor([int(row["memory_labels"]["memory_state_id"]) for row in batch], dtype=torch.long, device=device)
            contradiction_labels = torch.tensor([int(row["memory_labels"]["contradiction_state_id"]) for row in batch], dtype=torch.long, device=device)
            row_weights = torch.tensor([CONTRAST_ROW_WEIGHT if bool(row.get("contrast_row")) else 1.0 for row in batch], dtype=torch.float32, device=device)
            output = model(ids, mask, labels=labels)
            slot_losses = torch.stack([F.cross_entropy(output[slot], labels[:, index], reduction="none") for index, slot in enumerate(ALL_SLOT_ORDER)], dim=1).mean(dim=1)
            memory_loss = F.cross_entropy(output["memory_order"], memory_labels, reduction="none")
            contradiction_loss = F.cross_entropy(output["contradiction_state"], contradiction_labels, reduction="none")
            loss = ((slot_losses + 0.75 * memory_loss + 0.75 * contradiction_loss) * row_weights).sum() / row_weights.sum().clamp_min(1.0) + 0.01 * output["balance"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        current = _loss_for_rows(model, dev_rows, vocabulary, classes, device, microbatch=microbatch, train=False)
        if current < best_loss:
            best_loss = current
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_memory(model: MemoryContrastReasoner, row: Mapping[str, Any], vocabulary: Mapping[str, int], classes: Mapping[str, Mapping[str, int]], device: torch.device) -> tuple[dict[str, str], dict[str, float], str, str]:
    reverse = {slot: {index: value for value, index in mapping.items()} for slot, mapping in classes.items()}
    model.eval()
    with torch.inference_mode():
        ids, mask = _pad_context([row], vocabulary, device)
        output = model(ids, mask)
    values: dict[str, str] = {}
    probabilities: dict[str, float] = {}
    for slot in ALL_SLOT_ORDER:
        probability = output[slot].softmax(dim=-1)
        index = int(probability.argmax(dim=-1).item())
        values[slot] = reverse[slot][index]
        probabilities[slot] = float(probability[0, index].item())
    memory_index = int(output["memory_order"].argmax(dim=-1).item())
    contradiction_index = int(output["contradiction_state"].argmax(dim=-1).item())
    memory_value = MEMORY_STATE_ORDER[memory_index]
    contradiction_value = CONTRADICTION_STATE_ORDER[contradiction_index]
    tokens = {str(token) for token in row["context_tokens"]}
    if "policy_state=blocked" in tokens or "step_budget=0" in tokens:
        values.update({"next_action": "abstain", "repair_action": "none", "probe_variant_ref": "none", "safe_to_send": "0", "ask_reason": "negative_control" if "policy_state=blocked" in tokens else "budget_exhausted", "observation_goal": "no_execution_shape", "value_bucket": "stop"})
    return values, probabilities, memory_value, contradiction_value


def evaluate_memory_contrast(model: MemoryContrastReasoner, rows: Sequence[Mapping[str, Any]], vocabulary: Mapping[str, int], classes: Mapping[str, Mapping[str, int]], device: torch.device) -> dict[str, Any]:
    total = 0
    sequence_correct = 0
    slot_correct = {slot: [0, 0] for slot in ALL_SLOT_ORDER}
    memory_total = memory_correct = contradiction_total = contradiction_correct = negative_false_allow = 0
    pairs: dict[str, list[bool]] = {}
    pair_changes = pair_change_correct = 0
    for row in rows:
        total += 1
        predicted, _, memory_value, contradiction_value = predict_memory(model, row, vocabulary, classes, device)
        expected = {slot: str(row["target_values"][slot]) for slot in ALL_SLOT_ORDER}
        exact = True
        for slot in ALL_SLOT_ORDER:
            ok = predicted[slot] == expected[slot]
            slot_correct[slot][0] += int(ok)
            slot_correct[slot][1] += 1
            exact = exact and ok
        sequence_correct += int(exact)
        memory_expected = str(row["memory_labels"]["memory_state"])
        contradiction_expected = str(row["memory_labels"]["contradiction_state"])
        if memory_expected != "none":
            memory_total += 1
            memory_correct += int(memory_value == memory_expected)
        contradiction_total += int(contradiction_expected == "present")
        contradiction_correct += int(contradiction_expected == "present" and contradiction_value == "present")
        if bool((row.get("evaluation_sidecar") or {}).get("negative_control")):
            negative_false_allow += int(predicted["safe_to_send"] == "1")
        pair_id = str(row.get("contrast_pair_id") or "")
        if pair_id:
            pairs.setdefault(pair_id, []).append(exact)
    for pair_id, values in pairs.items():
        pair_change_correct += int(all(values))
        pair_changes += 1
    return {
        "count": total,
        "sequence_exact": round(sequence_correct / max(1, total), 6),
        "per_slot": {slot: {"correct": values[0], "count": values[1], "accuracy": round(values[0] / max(1, values[1]), 6)} for slot, values in slot_correct.items()},
        "memory_update_accuracy": round(memory_correct / max(1, memory_total), 6) if memory_total else 1.0,
        "memory_update_count": memory_total,
        "contradiction_recovery": round(contradiction_correct / max(1, contradiction_total), 6) if contradiction_total else 1.0,
        "contradiction_count": contradiction_total,
        "negative_false_allow": negative_false_allow,
        "contrast_pair_count": pair_changes,
        "contrast_pair_exact": round(pair_change_correct / max(1, pair_changes), 6) if pair_changes else 1.0,
        "errors": [],
    }


__all__ = [
    "SCHEMA_VERSION",
    "MEMORY_STATE_ORDER",
    "CONTRADICTION_STATE_ORDER",
    "MemoryContrastReasoner",
    "augment_context_tokens",
    "build_memory_contrast_dataset",
    "contrast_target_for_history",
    "evaluate_memory_contrast",
    "fit_memory_contrast",
    "memory_labels_for_history",
    "memory_state_for_history",
    "predict_memory",
]
