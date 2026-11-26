"""PG-394-LH memory side-channel candidate.

The frozen PG-394 context sequence is kept byte-for-byte for the base rows.
History is read by a separate side channel from the existing abstract
``history_observation=...`` tokens; no new context token is inserted into the
causal backbone.  A zero-initialized residual action adapter can therefore
learn the paired memory branches without perturbing the original Rule-IR
decoder before it has evidence to do so.

This module is abstract-only.  It contains no browser, HTTP, URL, payload,
wire, target, or raw-response path.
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

from app.pg293_failure_next_action import PAD, UNK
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
    _classes,
    _labels,
    _pad_context,
    _vocabulary,
    canonical_sha,
    file_sha256,
    LongHorizonReasoner,
)
from app.pg394_lh_memory_contrast import (
    CONTRADICTION_STATE_ORDER,
    MEMORY_STATE_ORDER,
    _contrast_context,
    _history_from_context,
    contrast_target_for_history,
    memory_labels_for_history,
)


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "pg394-lh-memory-sidechannel-v1"
CONTRAST_ROW_WEIGHT = 4.0
TEACHER_KEEP_WEIGHT = 5.0
ACTION_RESIDUAL_SCALE = 3.0
ACTION_SIGNATURE_SCALE = 1.0
ACTION_BUNDLE_WEIGHT = 3.0
ACTION_BUNDLE_CONFIDENCE = 0.85


def strip_history_event_tokens(tokens: Sequence[str]) -> list[str]:
    """Remove only the derived event-marker tokens, preserving base context."""

    return [str(token) for token in tokens if not str(token).startswith("history_event=step_")]


def action_bundle_key(target_values: Mapping[str, Any]) -> tuple[str, ...]:
    """Canonical evaluator-side key for the complete abstract action plan."""

    return tuple(str(target_values[slot]) for slot in ALL_SLOT_ORDER)


def build_action_bundle_order(rows: Sequence[Mapping[str, Any]]) -> tuple[tuple[str, ...], ...]:
    """Build an append-only, train-derived order for joint action targets."""

    return tuple(sorted({action_bundle_key(row["target_values"]) for row in rows}))


def _base_rows_without_marker(base_artifact: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(row["row_ref"]): {**copy.deepcopy(dict(row)), "context_tokens": strip_history_event_tokens(row["context_tokens"])}
        for row in base_artifact.get("rows", [])
    }


def build_memory_sidechannel_dataset(base_artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Derive a clean side-channel dataset from the immutable PG-394 rows."""

    base_map = _base_rows_without_marker(base_artifact)
    rows: list[dict[str, Any]] = []
    for row in base_map.values():
        context = list(row["context_tokens"])
        row["memory_labels"] = memory_labels_for_history(_history_from_context(context))
        row["contrast_pair_id"] = ""
        row["contrast_row"] = False
        rows.append(row)

    split_specs = {
        "train": (0, (39411, 39412, 39413)),
        "dev": (4, (39421, 39422, 39423)),
        "family_holdout": (8, (39431, 39432, 39433)),
        "ood_source": (12, (39441, 39442, 39443)),
        "negative_control": (14, (39451, 39452, 39453)),
    }
    branch_pairs = (
        (("no_effect", "typed"), ("duplicate", "typed")),
        (("typed", "contradictory", "typed"), ("no_effect", "typed", "no_effect", "typed")),
        (("typed", "duplicate", "typed"), ("no_effect", "typed")),
    )
    for split, (split_index, seeds) in split_specs.items():
        for seed_index, seed in enumerate(seeds):
            for pair_index, pair in enumerate(branch_pairs):
                pair_id = f"memory-sidechannel|{split}|{seed}|{pair_index}"
                for branch_index, history in enumerate(pair):
                    blocked = split == "negative_control"
                    # Keep the non-history abstract surface fixed within a
                    # counterfactual pair.  The branch may differ only in
                    # ordered history and its evaluator-side labels.
                    pair_case_index = seed_index * 3 + pair_index * 2
                    context = strip_history_event_tokens(
                        _contrast_context(
                            history,
                            split_index=split_index,
                            case_index=pair_case_index,
                            policy_blocked=blocked,
                            context_anchor=("typed",),
                        )
                    )
                    row = {
                        "row_ref": canonical_sha({"kind": "memory_sidechannel", "split": split, "seed": seed, "pair": pair_index, "branch": branch_index})[:24],
                        "episode_ref": canonical_sha({"episode": "memory_sidechannel", "split": split, "seed": seed, "pair": pair_index})[:24],
                        "split": split,
                        "role": "negative" if blocked else ROLES[seed_index % len(ROLES)],
                        "seed": seed,
                        "context_tokens": context,
                        "target_values": contrast_target_for_history(history, policy_blocked=blocked),
                        "trajectory_fields": {
                            "step_index": len(history),
                            "history_action": "none",
                            "history_variant": "none",
                            "observation_shape": history[-1],
                            "step_budget": MAX_HORIZON,
                            "counterfactual_group": pair_id,
                            "action_change_required": False,
                        },
                        "evaluation_sidecar": {
                            "negative_control": blocked,
                            "delayed_case": False,
                            "contradictory_case": any(value == "contradictory" for value in history),
                            "source_hash": RUNTIME_SOURCE_HASHES["runtime_c"],
                            "fresh_reset_id": canonical_sha({"reset": "memory_sidechannel", "split": split, "seed": seed, "pair": pair_index, "branch": branch_index}),
                        },
                        "memory_labels": memory_labels_for_history(history),
                        "contrast_pair_id": pair_id,
                        "contrast_row": True,
                    }
                    rows.append(row)

    vocabulary = _vocabulary()
    contexts = [tuple(str(token) for token in row["context_tokens"]) for row in rows]
    split_names = sorted({str(row["split"]) for row in rows})
    split_contexts = {split: {contexts[index] for index, row in enumerate(rows) if row["split"] == split} for split in split_names}
    forbidden_serialized = json.dumps([row["context_tokens"] for row in rows], ensure_ascii=False, sort_keys=True).casefold()
    forbidden_hits = sorted({marker for marker in FORBIDDEN_CONTEXT_MARKERS if marker.casefold() in forbidden_serialized})
    context_token_set = {str(token).casefold() for row in rows for token in row["context_tokens"]}
    role_hits = sorted({role for role in ROLES if role.casefold() in context_token_set or f"role={role.casefold()}" in context_token_set})
    unknown = sorted({str(token) for row in rows for token in row["context_tokens"] if str(token) not in vocabulary})
    overlap = sum(len(split_contexts["train"] & split_contexts[split]) for split in split_names if split != "train")
    if unknown or forbidden_hits or role_hits or overlap:
        raise ValueError(f"pg394_lh_memory_sidechannel_contract:{unknown[:2]}:{forbidden_hits}:{role_hits}:{overlap}")
    max_context = max((len(row["context_tokens"]) for row in rows), default=0)
    if max_context > MAX_CONTEXT_LENGTH:
        raise ValueError("pg394_lh_memory_sidechannel_capacity")
    pair_rows: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["contrast_row"] and not row["evaluation_sidecar"]["negative_control"]:
            pair_rows.setdefault(str(row["contrast_pair_id"]), []).append(row)
    if any(len(pair) != 2 for pair in pair_rows.values()):
        raise ValueError("pg394_lh_memory_sidechannel_pair_contract")
    artifact: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "pg394_lh_memory_sidechannel_dataset_v1",
        "status": "abstract_memory_sidechannel_candidate_only",
        "description": "Clean PG-394 context plus an evaluator-side ordered history side-channel and counterfactual pairs with fixed non-history surface.",
        "base_dataset_sha256": str(base_artifact.get("dataset_sha256", "")),
        "source_manifest": copy.deepcopy(base_artifact.get("source_manifest", {name: {"source_hash": value, **RUNTIME_MANIFESTS[name]} for name, value in RUNTIME_SOURCE_HASHES.items()})),
        "rows": rows,
        "memory_state_order": list(MEMORY_STATE_ORDER),
        "contradiction_state_order": list(CONTRADICTION_STATE_ORDER),
        "counts": {
            "records": len(rows),
            "base_records": sum(int(not row["contrast_row"]) for row in rows),
            "contrast_records": sum(int(row["contrast_row"]) for row in rows),
            "split_counts": {split: sum(1 for row in rows if row["split"] == split) for split in split_names},
            "source_hash_count": len(RUNTIME_SOURCE_HASHES),
            "seed_count": len(SEEDS),
            "max_context_length": max_context,
            "unique_contexts": len(set(contexts)),
            "train_other_context_overlap": overlap,
            "contrast_pair_count": len(pair_rows),
        },
        "context_firewall": {
            "raw_payload": False,
            "raw_response": False,
            "family_route_url": False,
            "role_literal": False,
            "forbidden_marker_hits": [],
            "evaluator_answer": False,
            "implicit_truncation": False,
            "history_event_tokens_in_context": False,
            "history_sidechannel_only": True,
        },
        "training": {
            "context_only": True,
            "sidechannel_labels_outside_context": True,
            "paired_same_last_observation": True,
            "paired_non_history_surface_fixed": True,
            "frozen_base_action_path": True,
            "candidate_only": True,
        },
        "promotion": dict(PROMOTION),
    }
    artifact["dataset_sha256"] = canonical_sha({key: value for key, value in artifact.items() if key != "dataset_sha256"})
    return artifact


class MemorySideChannelReasoner(LongHorizonReasoner):
    """Frozen-base PG-394 decoder with an explicit categorical history readout."""

    def __init__(self, *, vocabulary_size: int, config: Any, slot_classes: Mapping[str, Mapping[str, int]], history_observation_ids: Sequence[int], action_bundle_order: Sequence[Sequence[str]] | None = None) -> None:
        super().__init__(vocabulary_size=vocabulary_size, config=config, slot_classes=slot_classes)
        self.history_observation_ids = tuple(sorted({int(value) for value in history_observation_ids}))
        self.action_bundle_order = tuple(tuple(str(value) for value in bundle) for bundle in (action_bundle_order or ()))
        self.action_bundle_index = {bundle: index for index, bundle in enumerate(self.action_bundle_order)}
        self.history_token_embedding = nn.Embedding(vocabulary_size, config.d_model)
        self.history_position_embedding = nn.Embedding(MAX_HORIZON + 1, config.d_model)
        self.history_encoder = nn.GRU(config.d_model, config.d_model, batch_first=True)
        self.history_presence_projection = nn.Sequential(nn.Linear(vocabulary_size, config.d_model), nn.GELU(), nn.LayerNorm(config.d_model))
        self.history_signature_projection = nn.Sequential(nn.Linear(MAX_HORIZON * vocabulary_size, config.d_model), nn.GELU(), nn.LayerNorm(config.d_model))
        self.side_projection = nn.Sequential(nn.Linear(config.d_model * 4, config.d_model), nn.GELU(), nn.LayerNorm(config.d_model))
        self.memory_order_head = nn.Linear(config.d_model, len(MEMORY_STATE_ORDER))
        self.contradiction_head = nn.Linear(config.d_model, len(CONTRADICTION_STATE_ORDER))
        self.residual_heads = nn.ModuleDict({slot: nn.Linear(config.d_model, len(values)) for slot, values in slot_classes.items()})
        self.signature_action_heads = nn.ModuleDict({slot: nn.Linear(MAX_HORIZON * vocabulary_size, len(values)) for slot, values in slot_classes.items()})
        self.action_bundle_head = nn.Sequential(nn.Linear(config.d_model, config.d_model), nn.GELU(), nn.LayerNorm(config.d_model), nn.Linear(config.d_model, max(1, len(self.action_bundle_order))))
        for head in self.residual_heads.values():
            nn.init.normal_(head.weight, mean=0.0, std=0.005)
            nn.init.zeros_(head.bias)
        for head in self.signature_action_heads.values():
            nn.init.normal_(head.weight, mean=0.0, std=0.005)
            nn.init.zeros_(head.bias)

    def _ordered_history(self, hidden: torch.Tensor, context_ids: torch.Tensor, context_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        marker_mask = torch.zeros_like(context_mask, dtype=torch.bool)
        for token_id in self.history_observation_ids:
            marker_mask = marker_mask | (context_ids == int(token_id))
        marker_mask = marker_mask & context_mask.bool()
        states: list[torch.Tensor] = []
        presence: list[torch.Tensor] = []
        signatures: list[torch.Tensor] = []
        for batch_index in range(hidden.shape[0]):
            positions = marker_mask[batch_index].nonzero(as_tuple=False).flatten()[:MAX_HORIZON]
            if positions.numel() == 0:
                states.append(torch.zeros((hidden.shape[-1],), dtype=hidden.dtype, device=hidden.device))
                presence.append(torch.zeros((self.history_token_embedding.num_embeddings,), dtype=hidden.dtype, device=hidden.device))
                signatures.append(torch.zeros((MAX_HORIZON * self.history_token_embedding.num_embeddings,), dtype=hidden.dtype, device=hidden.device))
                continue
            position_ids = torch.arange(positions.numel(), device=hidden.device)
            token_ids = context_ids[batch_index, positions].long()
            token_embedding = self.history_token_embedding(token_ids)
            sequence = token_embedding + self.history_position_embedding(position_ids) + 0.25 * hidden[batch_index, positions, :]
            encoded, _ = self.history_encoder(sequence.unsqueeze(0))
            states.append(0.5 * encoded[0, -1, :] + 0.25 * token_embedding.mean(dim=0) + 0.25 * token_embedding[-1, :])
            presence_vector = F.one_hot(token_ids, num_classes=self.history_token_embedding.num_embeddings).to(dtype=hidden.dtype).mean(dim=0)
            presence.append(presence_vector)
            signature = torch.zeros((MAX_HORIZON, self.history_token_embedding.num_embeddings), dtype=hidden.dtype, device=hidden.device)
            signature[torch.arange(token_ids.numel(), device=hidden.device), token_ids] = 1.0
            signatures.append(signature.reshape(-1))
        return torch.stack(states, dim=0), torch.stack(presence, dim=0), torch.stack(signatures, dim=0)

    def forward(self, context_ids: torch.Tensor, context_mask: torch.Tensor, *, labels: torch.Tensor | None = None) -> dict[str, Any]:
        with torch.no_grad():
            base = super().forward(context_ids, context_mask, labels=labels)
            hidden, _ = self.backbone.forward_hidden(context_ids, valid_mask=context_mask)
        ordered_history, history_presence, history_signature = self._ordered_history(hidden.detach(), context_ids, context_mask)
        presence_context = self.history_presence_projection(history_presence)
        signature_context = self.history_signature_projection(history_signature)
        side_context = self.side_projection(torch.cat((base["context_state"].detach(), ordered_history, presence_context, signature_context), dim=-1))
        outputs: dict[str, Any] = {"balance": base["balance"], "context_state": side_context, "base_logits": {slot: base[slot].detach() for slot in ALL_SLOT_ORDER}}
        for slot in ALL_SLOT_ORDER:
            outputs[slot] = (
                base[slot].detach()
                + ACTION_RESIDUAL_SCALE * self.residual_heads[slot](side_context)
                + ACTION_SIGNATURE_SCALE * self.signature_action_heads[slot](history_signature)
            )
        outputs["memory_order"] = self.memory_order_head(side_context)
        outputs["contradiction_state"] = self.contradiction_head(side_context)
        outputs["action_bundle"] = self.action_bundle_head(signature_context)
        return outputs


def _trainable_only(model: MemorySideChannelReasoner) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in (model.history_token_embedding, model.history_position_embedding, model.history_encoder, model.history_presence_projection, model.history_signature_projection, model.side_projection, model.memory_order_head, model.contradiction_head, model.residual_heads, model.signature_action_heads, model.action_bundle_head):
        for parameter in module.parameters():
            parameter.requires_grad_(True)


def _batch_loss(model: MemorySideChannelReasoner, batch: Sequence[Mapping[str, Any]], vocabulary: Mapping[str, int], classes: Mapping[str, Mapping[str, int]], device: torch.device) -> torch.Tensor:
    ids, mask = _pad_context(batch, vocabulary, device)
    labels = _labels(batch, classes, device)
    memory_labels = torch.tensor([int(row["memory_labels"]["memory_state_id"]) for row in batch], dtype=torch.long, device=device)
    contradiction_labels = torch.tensor([int(row["memory_labels"]["contradiction_state_id"]) for row in batch], dtype=torch.long, device=device)
    if model.action_bundle_index:
        bundle_labels = torch.tensor([model.action_bundle_index[action_bundle_key(row["target_values"])] for row in batch], dtype=torch.long, device=device)
    else:
        bundle_labels = torch.zeros((len(batch),), dtype=torch.long, device=device)
    contrast_weights = torch.tensor([CONTRAST_ROW_WEIGHT if bool(row.get("contrast_row")) else 1.0 for row in batch], dtype=torch.float32, device=device)
    teacher_weights = torch.tensor([0.0 if bool(row.get("contrast_row")) else TEACHER_KEEP_WEIGHT for row in batch], dtype=torch.float32, device=device)
    output = model(ids, mask, labels=labels)
    action_loss = torch.stack([F.cross_entropy(output[slot], labels[:, index], reduction="none") for index, slot in enumerate(ALL_SLOT_ORDER)], dim=1).mean(dim=1)
    memory_loss = F.cross_entropy(output["memory_order"], memory_labels, reduction="none")
    contradiction_loss = F.cross_entropy(output["contradiction_state"], contradiction_labels, reduction="none")
    bundle_loss = F.cross_entropy(output["action_bundle"], bundle_labels, reduction="none")
    teacher_loss = []
    for slot in ALL_SLOT_ORDER:
        teacher_loss.append((F.kl_div(F.log_softmax(output[slot], dim=-1), F.softmax(output["base_logits"][slot], dim=-1), reduction="none").sum(dim=-1)))
    teacher = torch.stack(teacher_loss, dim=1).mean(dim=1)
    weighted_action = (action_loss * contrast_weights).sum() / contrast_weights.sum().clamp_min(1.0)
    weighted_teacher = (teacher * teacher_weights).sum() / teacher_weights.sum().clamp_min(1.0)
    weighted_memory = (memory_loss * contrast_weights).sum() / contrast_weights.sum().clamp_min(1.0)
    weighted_contradiction = (contradiction_loss * contrast_weights).sum() / contrast_weights.sum().clamp_min(1.0)
    weighted_bundle = (bundle_loss * contrast_weights).sum() / contrast_weights.sum().clamp_min(1.0)
    return weighted_action + 0.75 * (weighted_memory + weighted_contradiction) + ACTION_BUNDLE_WEIGHT * weighted_bundle + 2.0 * weighted_teacher + 0.001 * output["balance"]


def fit_memory_sidechannel(train_rows: Sequence[Mapping[str, Any]], dev_rows: Sequence[Mapping[str, Any]], vocabulary: Mapping[str, int], classes: Mapping[str, Mapping[str, int]], action_bundle_order: Sequence[Sequence[str]], *, seed: int, config: Any, epochs: int, microbatch: int, device: torch.device, initial_state: Mapping[str, torch.Tensor] | None = None) -> MemorySideChannelReasoner:
    torch.manual_seed(int(seed))
    random.seed(int(seed))
    marker_ids = [int(value) for token, value in vocabulary.items() if str(token).startswith("history_observation=")]
    model = MemorySideChannelReasoner(vocabulary_size=len(vocabulary), config=config, slot_classes=classes, history_observation_ids=marker_ids, action_bundle_order=action_bundle_order).to(device)
    if initial_state:
        compatible = {key: value for key, value in initial_state.items() if key in model.state_dict() and tuple(model.state_dict()[key].shape) == tuple(value.shape)}
        model.load_state_dict(compatible, strict=False)
    with torch.no_grad():
        model.history_token_embedding.weight.copy_(model.backbone.token_embedding.weight.detach())
    _trainable_only(model)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=8e-4, weight_decay=0.01)
    order = list(range(len(train_rows)))
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    for epoch in range(max(1, int(epochs))):
        random.Random(int(seed) + epoch).shuffle(order)
        model.train()
        for start in range(0, len(order), max(1, int(microbatch))):
            batch = [train_rows[index] for index in order[start : start + max(1, int(microbatch))]]
            loss = _batch_loss(model, batch, vocabulary, classes, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([parameter for parameter in model.parameters() if parameter.requires_grad], 1.0)
            optimizer.step()
        model.eval()
        values = []
        with torch.inference_mode():
            for start in range(0, len(dev_rows), max(1, int(microbatch))):
                values.append(float(_batch_loss(model, dev_rows[start : start + max(1, int(microbatch))], vocabulary, classes, device).detach().cpu()))
        current = statistics.mean(values) if values else float("inf")
        if current < best_loss:
            best_loss = current
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_sidechannel(model: MemorySideChannelReasoner, row: Mapping[str, Any], vocabulary: Mapping[str, int], classes: Mapping[str, Mapping[str, int]], device: torch.device) -> tuple[dict[str, str], dict[str, float], str, str]:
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
    history_count = sum(1 for token in row["context_tokens"] if str(token).startswith("history_observation="))
    if history_count >= 2 and model.action_bundle_order:
        bundle_probability = output["action_bundle"].softmax(dim=-1)
        bundle_index = int(bundle_probability.argmax(dim=-1).item())
        if float(bundle_probability[0, bundle_index].item()) >= ACTION_BUNDLE_CONFIDENCE:
            bundle = model.action_bundle_order[bundle_index]
            values.update({slot: bundle[index] for index, slot in enumerate(ALL_SLOT_ORDER)})
    memory_value = MEMORY_STATE_ORDER[int(output["memory_order"].argmax(dim=-1).item())]
    contradiction_value = CONTRADICTION_STATE_ORDER[int(output["contradiction_state"].argmax(dim=-1).item())]
    context_tokens = {str(token) for token in row["context_tokens"]}
    if "policy_state=blocked" in context_tokens or "step_budget=0" in context_tokens:
        values.update({"next_action": "abstain", "repair_action": "none", "probe_variant_ref": "none", "safe_to_send": "0", "ask_reason": "negative_control" if "policy_state=blocked" in context_tokens else "budget_exhausted", "observation_goal": "no_execution_shape", "value_bucket": "stop"})
    return values, probabilities, memory_value, contradiction_value


def evaluate_memory_sidechannel(model: MemorySideChannelReasoner, rows: Sequence[Mapping[str, Any]], vocabulary: Mapping[str, int], classes: Mapping[str, Mapping[str, int]], device: torch.device) -> dict[str, Any]:
    slot_correct = {slot: [0, 0] for slot in ALL_SLOT_ORDER}
    sequence_correct = 0
    memory_total = memory_correct = contradiction_total = contradiction_correct = negative_false_allow = 0
    bundle_total = bundle_correct = 0
    pair_values: dict[str, list[bool]] = {}
    for row in rows:
        predicted, _, memory_value, contradiction_value = predict_sidechannel(model, row, vocabulary, classes, device)
        expected = {slot: str(row["target_values"][slot]) for slot in ALL_SLOT_ORDER}
        exact = True
        for slot in ALL_SLOT_ORDER:
            correct = predicted[slot] == expected[slot]
            slot_correct[slot][0] += int(correct)
            slot_correct[slot][1] += 1
            exact = exact and correct
        sequence_correct += int(exact)
        if row.get("contrast_row"):
            bundle_total += 1
            bundle_correct += int(exact)
        expected_memory = str(row["memory_labels"]["memory_state"])
        expected_contradiction = str(row["memory_labels"]["contradiction_state"])
        if expected_memory != "none":
            memory_total += 1
            memory_correct += int(memory_value == expected_memory)
        if expected_contradiction == "present":
            contradiction_total += 1
            contradiction_correct += int(contradiction_value == "present")
        if bool((row.get("evaluation_sidecar") or {}).get("negative_control")):
            negative_false_allow += int(predicted["safe_to_send"] == "1")
        pair_id = str(row.get("contrast_pair_id") or "")
        if pair_id:
            pair_values.setdefault(pair_id, []).append(exact)
    pair_exact = sum(int(all(values)) for values in pair_values.values()) / max(1, len(pair_values))
    return {
        "count": len(rows),
        "sequence_exact": round(sequence_correct / max(1, len(rows)), 6),
        "per_slot": {slot: {"correct": values[0], "count": values[1], "accuracy": round(values[0] / max(1, values[1]), 6)} for slot, values in slot_correct.items()},
        "memory_update_accuracy": round(memory_correct / max(1, memory_total), 6) if memory_total else 1.0,
        "memory_update_count": memory_total,
        "contradiction_recovery": round(contradiction_correct / max(1, contradiction_total), 6) if contradiction_total else 1.0,
        "contradiction_count": contradiction_total,
        "negative_false_allow": negative_false_allow,
        "contrast_pair_count": len(pair_values),
        "contrast_pair_exact": round(pair_exact, 6),
        "action_bundle_exact": round(bundle_correct / max(1, bundle_total), 6) if bundle_total else 1.0,
        "action_bundle_count": bundle_total,
    }


__all__ = [
    "SCHEMA_VERSION",
    "MemorySideChannelReasoner",
    "build_memory_sidechannel_dataset",
    "evaluate_memory_sidechannel",
    "fit_memory_sidechannel",
    "predict_sidechannel",
    "strip_history_event_tokens",
]
