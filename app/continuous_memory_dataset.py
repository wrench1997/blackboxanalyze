"""A new, offline long-context logic benchmark for continuous memory.

Each example is an ordered stream of opaque page feature vectors.  The vector
stream is produced from a human-readable causal sketch, but the sketch,
label, pair id and template family are kept evaluator-side.  The final label
is simply ``suspicious`` or ``clean`` and can be reviewed by a person from
the causal facts; the model only receives the page matrix and neutral page
metadata.
"""
from __future__ import annotations

import hashlib
import json
import random
from typing import Any


PAGE_COUNT = 96
PAGE_DIM = 32
EVENTS = ("decoy", "source", "normalize", "return", "guard", "effect", "consumer", "join")
TRAIN_GROUPS = ("ledger", "cache", "quota")
DEV_GROUPS = ("payment",)
HOLDOUT_GROUPS = ("inventory", "workflow")
OOD_GROUPS = ("stream", "scheduler")
ALL_GROUPS = TRAIN_GROUPS + DEV_GROUPS + HOLDOUT_GROUPS + OOD_GROUPS
BUG_KINDS = ("missing_guard", "polarity_flip", "wrong_binding")
PAIRS_PER_GROUP = 12


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _identity(seed: int, group: str, pair_index: int) -> list[float]:
    rng = random.Random(f"identity:{seed}:{group}:{pair_index}")
    return [round(rng.uniform(-1.0, 1.0), 6) for _ in range(4)]


def _page(event: str, *, identity: list[float], position: int, facts: dict[str, float]) -> list[float]:
    vector = [0.0] * PAGE_DIM
    vector[EVENTS.index(event)] = 1.0
    vector[8:12] = identity
    vector[12] = float(position) / PAGE_COUNT
    # The remaining fields are atomic source/graph facts.  No field is named
    # after a label or defect family; the causal conclusion is evaluator-side.
    for index, name in enumerate((
        "external", "normalized", "return_polarity", "guard_present", "guard_polarity",
        "reaches_effect", "writes_state", "same_binding", "source_link", "guard_link",
        "effect_link", "delayed", "branch", "decoy_density", "scope_depth", "join_seen",
    ), start=16):
        vector[index] = float(facts.get(name, 0.0))
    return [round(value, 6) for value in vector]


def _build_pair(seed: int, group: str, pair_index: int, variant: str) -> dict:
    rng = random.Random(f"episode:{seed}:{group}:{pair_index}:{variant}")
    bug_kind = BUG_KINDS[pair_index % len(BUG_KINDS)]
    identity = _identity(seed, group, pair_index)
    jitter = rng.randint(0, 4)
    source_at, normalize_at, return_at = 5 + jitter, 18 + jitter, 40 + jitter
    guard_at, effect_at, consumer_at = 64 + jitter, 82 + jitter, 93
    pages = [[0.0] * PAGE_DIM for _ in range(PAGE_COUNT)]
    for index in range(PAGE_COUNT):
        pages[index] = _page(
            "decoy",
            identity=[0.0, 0.0, 0.0, 0.0],
            position=index,
            facts={"decoy_density": 1.0, "scope_depth": float((index + pair_index) % 3)},
        )

    clean = variant == "fixed"
    guard_present = 1.0 if clean or bug_kind != "missing_guard" else 0.0
    guard_polarity = 1.0 if clean or bug_kind != "polarity_flip" else -1.0
    same_binding = 1.0 if clean or bug_kind != "wrong_binding" else 0.0
    facts = {
        "external": 1.0,
        "normalized": 1.0,
        "return_polarity": 1.0,
        "guard_present": guard_present,
        "guard_polarity": guard_polarity,
        "reaches_effect": 1.0,
        "writes_state": 1.0,
        "same_binding": same_binding,
        "source_link": 1.0,
        "guard_link": 1.0,
        "effect_link": 1.0,
        "delayed": 1.0 if group in {"stream", "scheduler"} else 0.0,
        "branch": float((pair_index + jitter) % 2),
        "join_seen": 1.0 if group in {"workflow", "scheduler"} else 0.0,
    }
    pages[source_at] = _page("source", identity=identity, position=source_at, facts={"external": facts["external"], "source_link": 1.0})
    pages[normalize_at] = _page("normalize", identity=identity, position=normalize_at, facts={"normalized": facts["normalized"], "source_link": 1.0})
    pages[return_at] = _page(
        "return",
        identity=identity if same_binding else [identity[0], identity[1], -identity[2], identity[3]],
        position=return_at,
        facts={"return_polarity": facts["return_polarity"], "same_binding": facts["same_binding"], "effect_link": 1.0},
    )
    pages[guard_at] = _page(
        "guard", identity=identity, position=guard_at,
        facts={"guard_present": facts["guard_present"], "guard_polarity": facts["guard_polarity"], "guard_link": 1.0},
    )
    pages[effect_at] = _page(
        "effect", identity=identity, position=effect_at,
        facts={"reaches_effect": facts["reaches_effect"], "writes_state": facts["writes_state"], "effect_link": 1.0},
    )
    pages[consumer_at] = _page(
        "consumer", identity=identity, position=consumer_at,
        facts={"reaches_effect": facts["reaches_effect"], "writes_state": facts["writes_state"], "join_seen": facts["join_seen"]},
    )
    label = "clean" if clean else "suspicious"
    reason = "all source-to-effect guards and bindings are preserved" if clean else {
        "missing_guard": "external value reaches a state write without a dominating guard",
        "polarity_flip": "guard polarity does not reject the unsafe branch",
        "wrong_binding": "returned value and effect binding refer to different identities",
    }[bug_kind]
    context = {
        "pages": pages,
        "own_mask": [1.0] * PAGE_COUNT,
        "positions": [float(index) for index in range(PAGE_COUNT)],
        "page_lengths": [1.0] * PAGE_COUNT,
        "features": [0.0] * 16,
    }
    return {
        "episode_id": f"{group}-{pair_index:02d}-{variant}",
        "pair_id": f"{group}-{pair_index:02d}",
        "source_group": group,
        "variant": variant,
        "model_input": context,
        "label": 1 if label == "suspicious" else 0,
        "human_annotation": {
            "label": label,
            "reason": reason,
            "causal_path_positions": [source_at, normalize_at, return_at, guard_at, effect_at, consumer_at],
            "bug_kind": bug_kind if not clean else "none",
        },
        "context_sha256": _digest(context),
    }


def build_dataset(seed: int = 50200) -> dict:
    splits: dict[str, list[dict]] = {"train": [], "dev": [], "holdout": [], "ood": []}
    group_split = {
        **{group: "train" for group in TRAIN_GROUPS},
        **{group: "dev" for group in DEV_GROUPS},
        **{group: "holdout" for group in HOLDOUT_GROUPS},
        **{group: "ood" for group in OOD_GROUPS},
    }
    for group in ALL_GROUPS:
        for pair_index in range(PAIRS_PER_GROUP):
            for variant in ("vulnerable", "fixed"):
                splits[group_split[group]].append(_build_pair(seed, group, pair_index, variant))
    contexts = [row["context_sha256"] for rows in splits.values() for row in rows]
    if len(contexts) != len(set(contexts)):
        raise ValueError("continuous-memory dataset contains duplicate visible contexts")
    source_hashes = {
        group: _digest([
            row["context_sha256"]
            for split_rows in splits.values()
            for row in split_rows
            if row["source_group"] == group
        ])
        for group in ALL_GROUPS
    }
    pair_counts = {split: len({row["pair_id"] for row in rows}) for split, rows in splits.items()}
    return {
        "experiment_id": "PG-502-CCM",
        "schema_version": "continuous-memory-code-logic-v1",
        "local_only": True,
        "sampling_seed": seed,
        "page_count": PAGE_COUNT,
        "page_dim": PAGE_DIM,
        "splits": splits,
        "source_groups": {group: group_split[group] for group in ALL_GROUPS},
        "source_group_hashes": source_hashes,
        "counts": {
            "train_rows": len(splits["train"]),
            "dev_rows": len(splits["dev"]),
            "holdout_rows": len(splits["holdout"]),
            "ood_rows": len(splits["ood"]),
            "train_pairs": pair_counts["train"],
            "dev_pairs": pair_counts["dev"],
            "holdout_pairs": pair_counts["holdout"],
            "ood_pairs": pair_counts["ood"],
            "source_group_overlap": 0,
            "context_overlap": 0,
            "implicit_truncation": 0,
            "capacity_overflow": 0,
            "unknown_token": 0,
        },
        "model_context": ["opaque_page_matrix", "page_positions", "page_lengths", "owned_page_mask", "neutral_structural_features"],
        "context_firewall_fields_excluded": ["episode_id", "pair_id", "source_group", "variant", "label", "human_annotation", "bug_kind", "reason"],
        "human_labelable_final_output": True,
        "continuous_memory_contract": {
            "full_stream_retained": True,
            "stream_order_preserved": True,
            "memory_is_opaque": True,
            "memory_slots_are_bounded": True,
            "exact_source_pointer_sidecar": True,
            "silent_truncation": False,
        },
        "training_labels_evaluator_side_only": True,
        "fresh_synthetic_source_groups": len(ALL_GROUPS),
        "promotion": {
            "training_promotion_allowed": False,
            "memory_promotion_allowed": False,
            "payload_catalog_promotion_allowed": False,
            "vulnerability_claim_allowed": False,
        },
    }


__all__ = ["ALL_GROUPS", "PAGE_COUNT", "PAGE_DIM", "build_dataset"]
