"""PG-394-LH-SC v7 compositional training-only abstract data.

The generator supplies bounded combinations of abstract observation
categories to a candidate trainer.  It intentionally excludes every exact
history sequence reserved by the v6 independent holdout, so the next replay
still measures composition rather than memorization.  No target, role,
source label, URL, payload, wire, browser, or raw response is put into model
context.
"""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

from app.pg394_long_horizon import ALL_SLOT_ORDER, FORBIDDEN_CONTEXT_MARKERS, MAX_CONTEXT_LENGTH, MAX_HORIZON, PROMOTION, _vocabulary, canonical_sha
from app.pg394_lh_memory_contrast import contrast_target_for_history, memory_labels_for_history
from app.pg394_lh_v6_generalization import (
    HOLDOUT_RUNTIME_MANIFESTS,
    HOLDOUT_SEEDS,
    PAIR_HISTORY_TEMPLATES,
    SINGLE_HISTORIES,
)


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "pg394-lh-v7-compositional-training-v1"
EXPERIMENT_ID = "PG-394-LH-SC-v7-compositional-candidate"
TRAIN_RUNTIME_MANIFESTS: dict[str, dict[str, Any]] = {
    "runtime_g": {
        "algorithm_version": "g:composition_grid:v7",
        "emission_order": ["surface_revealed", "no_delta", "typed_shape"],
        "source_kind": "independent_synthetic_runtime_g",
    },
    "runtime_h": {
        "algorithm_version": "h:history_fold:v7",
        "emission_order": ["duplicate_evidence", "typed_shape", "contradictory"],
        "source_kind": "independent_synthetic_runtime_h",
    },
    "runtime_i": {
        "algorithm_version": "i:delayed_replay_grid:v7",
        "emission_order": ["quiet_gap", "no_new_observation", "typed_shape"],
        "source_kind": "independent_synthetic_runtime_i",
    },
}
TRAIN_SOURCE_HASHES = {name: canonical_sha(manifest) for name, manifest in TRAIN_RUNTIME_MANIFESTS.items()}
OBSERVATION_CATEGORIES = (
    "surface",
    "no_effect",
    "delayed",
    "duplicate",
    "contradictory",
    "typed",
    "replay_missing",
    "none",
)
TRAIN_SEEDS = (39471, 39472, 39473)
TRAIN_ROLES = ("candidate",)


def reserved_history_sequences() -> set[tuple[str, ...]]:
    values = {
        tuple(str(item) for item in history)
        for pair in PAIR_HISTORY_TEMPLATES
        for history in pair
    }
    values.update(tuple(str(item) for item in history) for history in SINGLE_HISTORIES)
    return values


def _history_pool() -> list[tuple[str, ...]]:
    reserved = reserved_history_sequences()
    values: list[tuple[str, ...]] = []
    values.extend((item,) for item in OBSERVATION_CATEGORIES if (item,) not in reserved)
    values.extend(
        history
        for history in itertools.product(OBSERVATION_CATEGORIES, repeat=2)
        if history not in reserved
    )
    longer = [
        history
        for length in (3, 4, 5)
        for history in itertools.product(OBSERVATION_CATEGORIES, repeat=length)
        if history not in reserved
    ]
    # Stable sampling keeps the data bounded while presenting many prefixes,
    # suffixes, reversals, contradictions, and delayed/duplicate branches.
    random.Random(39470).shuffle(longer)
    values.extend(longer[:112])
    if len(values) < 180:
        raise ValueError("pg394_v7_compositional_pool_too_small")
    return values[:180]


def _context_tokens(history: Sequence[str], *, runtime_index: int, seed_index: int, case_index: int) -> list[str]:
    values = [str(item) for item in history]
    last = values[-1] if values else "none"
    source_kind = ("abstract_query", "abstract_form", "abstract_fragment")[(runtime_index + seed_index) % 3]
    transport = ("GET_shape", "POST_shape", "fragment_shape")[(runtime_index + case_index) % 3]
    surface_hint = ("alpha", "beta", "ambiguous")[(seed_index + case_index) % 3]
    shape = f"shape_{(runtime_index * 5 + seed_index * 3 + case_index) % 16:02d}"
    evidence = "typed" if last == "typed" else "fresh" if values else "none"
    failure = last if last in {"no_effect", "delayed", "duplicate", "contradictory"} else "none"
    belief = "effect_likely" if last == "typed" else "uncertain"
    return [
        "[BOS]",
        "[STEP_BEGIN]",
        f"source_kind={source_kind}",
        f"transport={transport}",
        f"surface_hint={surface_hint}",
        f"surface_shape={shape}",
        "policy_state=open",
        "step_index=1",
        f"step_budget={MAX_HORIZON}",
        f"belief_state={belief}",
        f"evidence_state={evidence}",
        "replay_state=not_ready",
        f"failure_signature={failure}",
        "history_action=none",
        "history_variant=none",
        f"observation_shape={last}",
        f"observation_category={last}",
        f"history_length={min(len(values), MAX_HORIZON)}",
        "[HISTORY_BEGIN]",
        *(f"history_observation={value}" for value in values),
        "[HISTORY_END]",
        "[CTX_END]",
    ]


def _row(history: Sequence[str], *, runtime_name: str, runtime_index: int, seed: int, seed_index: int, case_index: int, split: str) -> dict[str, Any]:
    values = tuple(str(item) for item in history)
    context = _context_tokens(values, runtime_index=runtime_index, seed_index=seed_index, case_index=case_index)
    target = contrast_target_for_history(values)
    reset_id = canonical_sha({"experiment": EXPERIMENT_ID, "runtime": runtime_name, "seed": seed, "case": case_index, "history": values})
    episode_ref = canonical_sha({"reset": reset_id, "split": split})[:24]
    row = {
        "row_ref": canonical_sha({"episode": episode_ref, "context": context})[:24],
        "episode_ref": episode_ref,
        "split": split,
        "role": "candidate",
        "seed": seed,
        "context_tokens": context,
        "target_values": {slot: str(target[slot]) for slot in ALL_SLOT_ORDER},
        "trajectory_fields": {
            "step_index": 1,
            "history_action": "none",
            "history_variant": "none",
            "observation_shape": values[-1] if values else "none",
            "step_budget": MAX_HORIZON,
            "counterfactual_group": "",
            "action_change_required": False,
        },
        "evaluation_sidecar": {
            "runtime_name": runtime_name,
            "source_hash": TRAIN_SOURCE_HASHES[runtime_name],
            "fresh_reset_id": reset_id,
            "fresh_reset": True,
            "evidence_hash": canonical_sha({"projection": "abstract_history_v1", "history": values}),
            "negative_control": False,
            "delayed_case": "delayed" in values,
            "contradictory_case": "contradictory" in values,
        },
        "memory_labels": memory_labels_for_history(values),
        # A compositional row is up-weighted by the side-channel trainer; it
        # is not a paired evaluator row and is never used as live evidence.
        "contrast_pair_id": "",
        "contrast_row": True,
        "source_text_stored": False,
        "raw_value_stored": False,
        "raw_wire_stored": False,
        "raw_response_stored": False,
        "oracle_answer_in_context": False,
        "hidden_state_in_context": False,
        "training_eligible": 1,
        "candidate_training_status": "research_candidate_quarantine",
        "promotion": dict(PROMOTION),
    }
    row["row_sha256"] = canonical_sha(row)
    return row


def build_compositional_dataset(base_sidechannel: Mapping[str, Any]) -> dict[str, Any]:
    pool = _history_pool()
    reserved = reserved_history_sequences()
    if any(history in reserved for history in pool):
        raise ValueError("pg394_v7_reserved_history_leak")
    split_index = max(1, int(len(pool) * 0.78))
    rows: list[dict[str, Any]] = []
    for index, history in enumerate(pool):
        split = "train" if index < split_index else "dev"
        for runtime_index, runtime_name in enumerate(TRAIN_RUNTIME_MANIFESTS):
            for seed_index, seed in enumerate(TRAIN_SEEDS):
                rows.append(
                    _row(
                        history,
                        runtime_name=runtime_name,
                        runtime_index=runtime_index,
                        seed=seed,
                        seed_index=seed_index,
                        case_index=index,
                        split=split,
                    )
                )
    base_train = [row for row in base_sidechannel.get("rows", []) if row.get("split") == "train"]
    base_dev = [row for row in base_sidechannel.get("rows", []) if row.get("split") == "dev"]
    contexts = [tuple(str(token) for token in row["context_tokens"]) for row in rows]
    vocabulary = set(_vocabulary())
    unknown = sorted({token for context in contexts for token in context if token not in vocabulary})
    serialized = json.dumps(contexts, ensure_ascii=False, sort_keys=True).casefold()
    forbidden = sorted({marker for marker in FORBIDDEN_CONTEXT_MARKERS if marker.casefold() in serialized})
    artifact: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "pg394_lh_v7_compositional_training_dataset_v1",
        "experiment_id": EXPERIMENT_ID,
        "status": "abstract_candidate_training_quarantine",
        "base_sidechannel_dataset_sha256": str(base_sidechannel.get("dataset_sha256", "")),
        "holdout_reserved_history_count": len(reserved),
        "source_manifest": {name: {"source_hash": TRAIN_SOURCE_HASHES[name], **manifest} for name, manifest in TRAIN_RUNTIME_MANIFESTS.items()},
        "rows": [*base_train, *base_dev, *rows],
        "counts": {
            "base_train_records": len(base_train),
            "base_dev_records": len(base_dev),
            "augmentation_records": len(rows),
            "augmentation_train_records": sum(row["split"] == "train" for row in rows),
            "augmentation_dev_records": sum(row["split"] == "dev" for row in rows),
            "history_sequence_count": len(pool),
            "reserved_holdout_history_count": len(reserved),
            "source_hash_count": len(TRAIN_SOURCE_HASHES),
            "seed_count": len(TRAIN_SEEDS),
            "max_context_length": max((len(context) for context in contexts), default=0),
        },
        "contract": {
            "unknown_context_count": len(unknown),
            "unknown_context_tokens": unknown,
            "forbidden_marker_hits": forbidden,
            "reserved_holdout_history_overlap": 0,
            "all_context_lengths_within_limit": all(len(context) <= MAX_CONTEXT_LENGTH for context in contexts),
            "no_implicit_truncation": True,
        },
        "context_firewall": {
            "raw_payload": False,
            "raw_response": False,
            "family_route_url": False,
            "role_literal": False,
            "evaluator_answer": False,
            "hidden_state": False,
            "history_event_tokens": False,
        },
        "execution_contract": {
            "browser_started": False,
            "docker_started": False,
            "network_contacted": False,
            "wire_created": False,
            "persistent_state": False,
        },
        "promotion": dict(PROMOTION),
    }
    artifact["dataset_sha256"] = canonical_sha({key: value for key, value in artifact.items() if key != "dataset_sha256"})
    return artifact


__all__ = [
    "EXPERIMENT_ID",
    "ROOT",
    "SCHEMA_VERSION",
    "TRAIN_RUNTIME_MANIFESTS",
    "TRAIN_SEEDS",
    "TRAIN_SOURCE_HASHES",
    "build_compositional_dataset",
    "reserved_history_sequences",
]
