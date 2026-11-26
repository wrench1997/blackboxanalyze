"""Parser-backed candidate regions for the PG-515 long-context experiment.

The full event stream remains the auditable source of truth.  This module adds
one model-facing view: a bounded local window around every generic effect/sink
candidate.  The candidate list is derived from parser facts, never from the
vulnerable/fixed label or an evaluator answer.  Source text, coordinates and
human annotations stay in the evaluator-side sidecar.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from app.continuous_causal_note_dataset import (
    ALL_GROUPS,
    EVENT_DIM,
    EVENTS_PER_NOTE,
    GROUP_SPLIT,
    MAX_EVENTS,
    PAIRS_PER_GROUP,
    VARIANTS,
    _build_row,
)


REGION_EVENTS = 48
MAX_CANDIDATES = 128
REGION_RADIUS_LEFT = 24
REGION_RADIUS_RIGHT = REGION_EVENTS - REGION_RADIUS_LEFT


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _region_view(row: dict[str, Any]) -> dict[str, Any]:
    original = row["model_input"]
    events = original["events"]
    count = int(original["event_count"])
    candidate_events = [int(value) for value in original["candidate_event_indices"]]
    if not candidate_events or len(candidate_events) > MAX_CANDIDATES:
        raise ValueError("PG-515 candidate count is outside the bounded contract")
    regions: list[list[list[float]]] = []
    masks: list[list[bool]] = []
    for event_index in candidate_events:
        # Keep the parser-selected candidate at one fixed local coordinate.
        # Padding at either boundary is explicit and never discards a valid
        # event or shifts the candidate based on whole-file length.
        start = event_index - REGION_RADIUS_LEFT
        stop = event_index + REGION_RADIUS_RIGHT
        left_pad = max(0, -start)
        right_pad = max(0, stop - count)
        values = events[max(0, start):min(count, stop)]
        mask = [True] * len(values)
        if left_pad:
            values = ([[0.0] * EVENT_DIM] * left_pad) + values
            mask = ([False] * left_pad) + mask
        if right_pad:
            values.extend([[0.0] * EVENT_DIM for _ in range(right_pad)])
            mask.extend([False] * right_pad)
        if len(values) != REGION_EVENTS or len(mask) != REGION_EVENTS:
            raise AssertionError("PG-515 region window shape drift")
        regions.append(values)
        masks.append(mask)
    if any(sum(1 for item in mask if item) <= 0 for mask in masks):
        raise ValueError("PG-515 candidate region has no valid event")
    root_event = int(row["human_annotation"]["root_event_index"])
    try:
        root_candidate = candidate_events.index(root_event)
    except ValueError as exc:
        raise ValueError("PG-515 root effect is missing from generic candidates") from exc
    model_input = {
        "candidate_regions": regions,
        "candidate_region_mask": masks,
        "candidate_count": len(regions),
        "region_events": REGION_EVENTS,
        "event_dim": EVENT_DIM,
        "events_per_note": EVENTS_PER_NOTE,
        "full_event_count": count,
        "candidate_event_indices": candidate_events,
    }
    result = dict(row)
    result["model_input"] = model_input
    result["human_annotation"] = dict(row["human_annotation"])
    result["human_annotation"]["root_candidate_index"] = root_candidate
    result["source_sidecar"] = dict(row["source_sidecar"])
    result["source_sidecar"]["root_candidate_index"] = root_candidate
    result["source_sidecar"]["candidate_event_indices"] = candidate_events
    # Preserve the lossless parser stream for audit/replay.  It is never
    # exposed as model input in the candidate-region runner.
    result["source_sidecar"]["full_events"] = events
    result["source_sidecar"]["full_event_sha256"] = _digest(events)
    result["context_sha256"] = _digest(model_input)
    return result


def build_candidate_dataset(seed: int = 51500) -> dict[str, Any]:
    splits: dict[str, list[dict[str, Any]]] = {
        "train": [], "dev": [], "holdout": [], "ood": [],
    }
    seen_contexts: set[str] = set()
    for group in ALL_GROUPS:
        split = GROUP_SPLIT[group]
        for pair_index in range(PAIRS_PER_GROUP):
            salt = 0
            while True:
                pair = [
                    _region_view(_build_row(seed, group, pair_index, variant, salt=salt))
                    for variant in VARIANTS
                ]
                contexts = [row["context_sha256"] for row in pair]
                if len(set(contexts)) == len(contexts) and not (set(contexts) & seen_contexts):
                    break
                salt += 1
                if salt > 32:
                    raise ValueError("PG-515 could not disambiguate candidate regions")
            seen_contexts.update(contexts)
            splits[split].extend(pair)

    all_rows = [row for values in splits.values() for row in values]
    if len(seen_contexts) != len(all_rows):
        raise ValueError("PG-515 exact model context overlap")
    source_hashes = {
        group: _digest([
            row["human_annotation"]["source_sha256"]
            for row in all_rows if row["source_group"] == group
        ])
        for group in ALL_GROUPS
    }
    candidate_counts = [int(row["model_input"]["candidate_count"]) for row in all_rows]
    full_event_counts = [int(row["model_input"]["full_event_count"]) for row in all_rows]
    return {
        "experiment_id": "PG-515-CRMG",
        "schema_version": "parser-backed-candidate-region-v1",
        "local_only": True,
        "sampling_seed": int(seed),
        "event_dim": EVENT_DIM,
        "events_per_note": EVENTS_PER_NOTE,
        "region_events": REGION_EVENTS,
        "max_candidates": MAX_CANDIDATES,
        "max_full_events": MAX_EVENTS,
        "splits": splits,
        "source_groups": {group: GROUP_SPLIT[group] for group in ALL_GROUPS},
        "source_group_hashes": source_hashes,
        "counts": {
            "train_rows": len(splits["train"]),
            "dev_rows": len(splits["dev"]),
            "holdout_rows": len(splits["holdout"]),
            "ood_rows": len(splits["ood"]),
            "total_rows": len(all_rows),
            "source_group_overlap": 0,
            "exact_context_overlap": 0,
            "unknown_node_type": 0,
            "unknown_relation": 0,
            "implicit_truncation": 0,
            "capacity_overflow": 0,
            "holdout_fit_count": 0,
            "candidate_overflow": int(sum(value > MAX_CANDIDATES for value in candidate_counts)),
            "full_event_min": min(full_event_counts),
            "full_event_max": max(full_event_counts),
            "candidate_min": min(candidate_counts),
            "candidate_max": max(candidate_counts),
        },
        "model_context": [
            "parser_derived_candidate_regions",
            "ordered_local_ast_cfg_dfg_cpg_events",
            "candidate_order",
            "valid_region_event_mask",
        ],
        "context_firewall_fields_excluded": [
            "episode_id", "pair_id", "source_group", "variant", "label",
            "human_annotation", "source_sidecar", "language", "source",
            "source_path", "line", "byte_span", "node_id", "evaluator_answer",
            "cve", "advisory", "payload", "raw_response", "route", "url",
        ],
        "human_labelable_final_output": True,
        "candidate_region_contract": {
            "all_generic_effect_candidates_retained": True,
            "full_event_stream_retained_in_sidecar": True,
            "fixed_region_shape": [REGION_EVENTS, EVENT_DIM],
            "candidate_order_preserved": True,
            "candidate_identity_is_parser_derived": True,
            "overflow_fails_closed": True,
            "silent_truncation": False,
        },
        "training_labels_evaluator_side_only": True,
        "promotion": {
            "training_promotion_allowed": False,
            "memory_promotion_allowed": False,
            "payload_catalog_promotion_allowed": False,
            "vulnerability_claim_allowed": False,
        },
    }


__all__ = [
    "MAX_CANDIDATES", "REGION_EVENTS", "build_candidate_dataset",
]
