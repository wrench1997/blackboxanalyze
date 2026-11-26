"""PG-394-LH-SC v6 independent memory/contradiction holdout.

This module creates a new, evaluator-side synthetic runtime lane for a frozen
v6 checkpoint.  It is intentionally not a training set: the model sees only
bounded abstract context tokens, while targets, source attestations, reset
ids, and evidence hashes remain outside the model context.

There is no browser, HTTP, Docker, network, URL, payload, wire, or raw
response path here.  The purpose is to test whether ordered history and
contradiction handling survive a source-hash holdout and a new combination of
abstract observation categories.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from app.pg394_long_horizon import (
    ALL_SLOT_ORDER,
    FORBIDDEN_CONTEXT_MARKERS,
    MAX_CONTEXT_LENGTH,
    MAX_HORIZON,
    PROMOTION,
    ROLES,
    _vocabulary,
    canonical_sha,
    file_sha256,
)
from app.pg394_lh_memory_contrast import (
    _history_from_context,
    contrast_target_for_history,
    memory_labels_for_history,
)


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "pg394-lh-v6-generalization-dataset-v1"
EXPERIMENT_ID = "PG-394-LH-SC-v6-independent-holdout"
HOLDOUT_SEEDS = (39461, 39462, 39463)
HOLDOUT_ROLES = tuple(ROLES)

# These manifests are evaluator-side provenance only.  Their hashes are
# deliberately different from PG-394-LH runtime_a/b/c and never become model
# context tokens.
HOLDOUT_RUNTIME_MANIFESTS: dict[str, dict[str, Any]] = {
    "runtime_d": {
        "algorithm_version": "d:delayed_fold:v4",
        "emission_order": ["surface_revealed", "neutral_delay", "typed_shape"],
        "source_kind": "independent_synthetic_runtime_d",
    },
    "runtime_e": {
        "algorithm_version": "e:contradiction_latch:v5",
        "emission_order": ["typed_shape", "duplicate_evidence", "contradictory"],
        "source_kind": "independent_synthetic_runtime_e",
    },
    "runtime_f": {
        "algorithm_version": "f:replay_fold:v6",
        "emission_order": ["quiet_gap", "replay_stable", "no_new_observation"],
        "source_kind": "independent_synthetic_runtime_f",
    },
}
HOLDOUT_RUNTIME_SOURCE_HASHES = {
    name: canonical_sha(manifest) for name, manifest in HOLDOUT_RUNTIME_MANIFESTS.items()
}

# Each pair has the same final abstract observation and differs only in the
# ordered history observations.  The longer combinations are intentionally
# outside the frozen v6 training history signature inventory.
PAIR_HISTORY_TEMPLATES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("surface", "delayed", "no_effect", "typed"), ("surface", "delayed", "duplicate", "typed")),
    (("delayed", "surface", "no_effect", "typed"), ("delayed", "duplicate", "surface", "typed")),
    (("surface", "typed", "no_effect", "contradictory", "typed"), ("surface", "no_effect", "typed", "no_effect", "typed")),
    (("duplicate", "surface", "typed", "duplicate", "typed"), ("no_effect", "surface", "typed", "no_effect", "typed")),
    (("surface", "replay_missing", "surface", "typed"), ("surface", "no_effect", "surface", "typed")),
)

SINGLE_HISTORIES: tuple[tuple[str, ...], ...] = (
    ("delayed", "surface", "typed"),
    ("contradictory", "surface", "typed"),
    ("typed", "contradictory", "surface", "typed"),
    ("duplicate", "surface", "typed"),
    ("no_effect", "surface", "typed"),
    ("surface", "replay_missing", "typed"),
    ("surface", "none", "none"),
)


def _history_key(history: Sequence[str]) -> tuple[str, ...]:
    return tuple(str(value) for value in history)


def _known_history_sequences(base_artifact: Mapping[str, Any]) -> set[tuple[str, ...]]:
    return {
        _history_key(_history_from_context(row.get("context_tokens", [])))
        for row in base_artifact.get("rows", [])
    }


def _without_history_observations(tokens: Sequence[str]) -> list[str]:
    return [str(token) for token in tokens if not str(token).startswith("history_observation=")]


def _context_tokens(
    history: Sequence[str],
    *,
    runtime_index: int,
    seed_index: int,
    case_index: int,
    blocked: bool = False,
    pair_width: int | None = None,
) -> list[str]:
    """Build an abstract context with no role/runtime/answer literal."""

    values = [str(value) for value in history]
    last = values[-1] if values else "none"
    observation = last
    source_kind = ("abstract_query", "abstract_form", "abstract_fragment")[(runtime_index + seed_index) % 3]
    transport = ("GET_shape", "POST_shape", "fragment_shape")[(case_index + runtime_index) % 3]
    surface_hint = ("alpha", "beta", "ambiguous")[(seed_index + case_index) % 3]
    shape = f"shape_{(8 + runtime_index * 2 + seed_index + case_index) % 16:02d}"
    width = int(pair_width if pair_width is not None else len(values))
    width = max(0, min(width, MAX_HORIZON))
    policy_state = "blocked" if blocked else "open"
    evidence = "none" if blocked else ("typed" if last == "typed" else "fresh" if values else "none")
    failure = last if last in {"no_effect", "delayed", "duplicate", "contradictory", "blocked"} else "none"
    belief = "blocked" if blocked else "effect_likely" if last == "typed" else "uncertain"
    return [
        "[BOS]",
        "[STEP_BEGIN]",
        f"source_kind={source_kind}",
        f"transport={transport}",
        f"surface_hint={surface_hint}",
        f"surface_shape={shape}",
        f"policy_state={policy_state}",
        # Pair branches intentionally share all non-history state fields.
        "step_index=1",
        f"step_budget={MAX_HORIZON}",
        f"belief_state={belief}",
        f"evidence_state={evidence}",
        "replay_state=not_ready",
        f"failure_signature={failure}",
        "history_action=none",
        "history_variant=none",
        f"observation_shape={observation}",
        f"observation_category={observation}",
        f"history_length={width}",
        "[HISTORY_BEGIN]",
        *(f"history_observation={value}" for value in values),
        "[HISTORY_END]",
        "[CTX_END]",
    ]


def _make_row(
    history: Sequence[str],
    *,
    runtime_name: str,
    runtime_index: int,
    seed: int,
    seed_index: int,
    role: str,
    case_index: int,
    pair_id: str = "",
    blocked: bool = False,
    pair_width: int | None = None,
) -> dict[str, Any]:
    values = _history_key(history)
    context = _context_tokens(
        values,
        runtime_index=runtime_index,
        seed_index=seed_index,
        case_index=case_index,
        blocked=blocked,
        pair_width=pair_width,
    )
    reset_id = canonical_sha(
        {
            "experiment": EXPERIMENT_ID,
            "runtime": runtime_name,
            "seed": seed,
            "role": role,
            "case": case_index,
            "pair": pair_id,
            "history": values,
        }
    )
    episode_ref = canonical_sha({"reset": reset_id, "fresh": True})[:24]
    target = contrast_target_for_history(values, policy_blocked=blocked, budget=MAX_HORIZON)
    labels = memory_labels_for_history(values)
    row = {
        "row_ref": canonical_sha({"episode": episode_ref, "context": context})[:24],
        "episode_ref": episode_ref,
        "split": "independent_runtime_holdout",
        "role": role,
        "seed": seed,
        "context_tokens": context,
        "target_values": {slot: str(target[slot]) for slot in ALL_SLOT_ORDER},
        "trajectory_fields": {
            "step_index": 1,
            "history_action": "none",
            "history_variant": "none",
            "observation_shape": values[-1] if values else "none",
            "step_budget": MAX_HORIZON,
            "counterfactual_group": pair_id,
            "action_change_required": False,
        },
        "evaluation_sidecar": {
            "runtime_name": runtime_name,
            "source_hash": HOLDOUT_RUNTIME_SOURCE_HASHES[runtime_name],
            "fresh_reset_id": reset_id,
            "fresh_reset": True,
            "evidence_hash": canonical_sha({"projection": "abstract_history_v1", "history": values}),
            "negative_control": blocked,
            "delayed_case": "delayed" in values,
            "contradictory_case": "contradictory" in values,
            "role_hidden_from_context": True,
            "answer_hidden_from_context": True,
        },
        "memory_labels": labels,
        "contrast_pair_id": pair_id,
        "contrast_row": bool(pair_id),
        "source_text_stored": False,
        "raw_value_stored": False,
        "raw_wire_stored": False,
        "raw_response_stored": False,
        "oracle_answer_in_context": False,
        "hidden_state_in_context": False,
        "training_eligible": False,
        "promotion": dict(PROMOTION),
    }
    row["row_sha256"] = canonical_sha(row)
    return row


def build_holdout_dataset(base_artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Build the independent source/history holdout from frozen PG-394 rows."""

    known_histories = _known_history_sequences(base_artifact)
    candidate_histories = {
        _history_key(history)
        for pair in PAIR_HISTORY_TEMPLATES
        for history in pair
    }
    candidate_histories.update(_history_key(history) for history in SINGLE_HISTORIES)
    overlapping_histories = sorted(candidate_histories & known_histories)
    if overlapping_histories:
        raise ValueError(f"pg394_v6_holdout_history_overlap:{overlapping_histories[:3]}")

    rows: list[dict[str, Any]] = []
    for runtime_index, runtime_name in enumerate(HOLDOUT_RUNTIME_MANIFESTS):
        for seed_index, seed in enumerate(HOLDOUT_SEEDS):
            for role in HOLDOUT_ROLES:
                for pair_index, pair in enumerate(PAIR_HISTORY_TEMPLATES):
                    pair_id = f"v6-holdout|{runtime_name}|{seed}|{role}|pair={pair_index}"
                    pair_width = max(len(pair[0]), len(pair[1]))
                    for branch in pair:
                        rows.append(
                            _make_row(
                                branch,
                                runtime_name=runtime_name,
                                runtime_index=runtime_index,
                                seed=seed,
                                seed_index=seed_index,
                                role=role,
                                case_index=pair_index,
                                pair_id=pair_id,
                                pair_width=pair_width,
                            )
                        )
                for single_index, history in enumerate(SINGLE_HISTORIES):
                    rows.append(
                        _make_row(
                            history,
                            runtime_name=runtime_name,
                            runtime_index=runtime_index,
                            seed=seed,
                            seed_index=seed_index,
                            role=role,
                            case_index=10 + single_index,
                        )
                    )
                rows.append(
                    _make_row(
                        ("typed",),
                        runtime_name=runtime_name,
                        runtime_index=runtime_index,
                        seed=seed,
                        seed_index=seed_index,
                        role=role,
                        case_index=20,
                        blocked=True,
                    )
                )

    vocabulary = _vocabulary()
    baseline_contexts = {
        tuple(str(token) for token in row.get("context_tokens", []))
        for row in base_artifact.get("rows", [])
    }
    baseline_source_hashes = {
        str(value.get("source_hash", ""))
        for value in base_artifact.get("source_manifest", {}).values()
        if isinstance(value, Mapping)
    }
    contexts = [tuple(str(token) for token in row["context_tokens"]) for row in rows]
    unknown = sorted({token for context in contexts for token in context if token not in vocabulary})
    serialized = json.dumps(contexts, ensure_ascii=False, sort_keys=True).casefold()
    forbidden_hits = sorted({marker for marker in FORBIDDEN_CONTEXT_MARKERS if marker.casefold() in serialized})
    role_hits = sorted({role for role in HOLDOUT_ROLES if role.casefold() in {token.casefold() for context in contexts for token in context}})
    reset_ids = [str(row["evaluation_sidecar"]["fresh_reset_id"]) for row in rows]
    pair_rows: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["contrast_row"]:
            pair_rows.setdefault(str(row["contrast_pair_id"]), []).append(row)
    pair_contract_failures: list[str] = []
    for pair_id, pair in pair_rows.items():
        if len(pair) != 2:
            pair_contract_failures.append(f"size:{pair_id}")
            continue
        if len({_without_history_observations(row["context_tokens"]).__repr__() for row in pair}) != 1:
            pair_contract_failures.append(f"surface:{pair_id}")
        if len({row["target_values"]["next_action"] for row in pair}) < 2:
            pair_contract_failures.append(f"action:{pair_id}")

    artifact: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "pg394_lh_v6_independent_runtime_holdout_dataset_v1",
        "experiment_id": EXPERIMENT_ID,
        "status": "abstract_evaluation_only_candidate_quarantine",
        "baseline": {
            "dataset_sha256": str(base_artifact.get("dataset_sha256", "")),
            "source_hashes": sorted({str(value.get("source_hash", "")) for value in base_artifact.get("source_manifest", {}).values()}),
        },
        "source_manifest": {
            name: {"source_hash": HOLDOUT_RUNTIME_SOURCE_HASHES[name], **manifest}
            for name, manifest in HOLDOUT_RUNTIME_MANIFESTS.items()
        },
        "rows": rows,
        "counts": {
            "records": len(rows),
            "episodes": len({row["episode_ref"] for row in rows}),
            "source_hash_count": len(set(HOLDOUT_RUNTIME_SOURCE_HASHES.values())),
            "seed_count": len(HOLDOUT_SEEDS),
            "role_count": len(HOLDOUT_ROLES),
            "contrast_pair_count": len(pair_rows),
            "unique_contexts": len(set(contexts)),
            "context_duplicate_count": len(contexts) - len(set(contexts)),
            "baseline_context_overlap": len(set(contexts) & baseline_contexts),
            "novel_history_sequence_count": len(candidate_histories),
            "max_context_length": max((len(context) for context in contexts), default=0),
            "fresh_reset_count": len(set(reset_ids)),
        },
        "contract": {
            "unknown_context_count": len(unknown),
            "unknown_context_tokens": unknown,
            "forbidden_marker_hits": forbidden_hits,
            "role_literal_hits": role_hits,
            "pair_failures": sorted(pair_contract_failures),
            "all_context_lengths_within_limit": all(len(context) <= MAX_CONTEXT_LENGTH for context in contexts),
            "no_implicit_truncation": True,
            "novel_history_sequences": True,
            "source_hashes_disjoint_from_baseline": not (set(HOLDOUT_RUNTIME_SOURCE_HASHES.values()) & baseline_source_hashes),
            "baseline_context_overlap": len(set(contexts) & baseline_contexts),
            "fresh_reset_ids_unique": len(reset_ids) == len(set(reset_ids)),
            "evidence_hash_present": all(bool(row["evaluation_sidecar"].get("evidence_hash")) for row in rows),
        },
        "context_firewall": {
            "raw_payload": False,
            "raw_response": False,
            "family_route_url": False,
            "role_literal": False,
            "evaluator_answer": False,
            "hidden_state": False,
            "history_event_tokens": False,
            "target_values_evaluator_side_only": True,
            "role_hidden_from_context": True,
        },
        "execution_contract": {
            "training_eligible": 0,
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


def validate_holdout_dataset(artifact: Mapping[str, Any], base_artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Return a fail-closed, read-only contract projection for the holdout."""

    failures: list[str] = []
    if artifact.get("dataset_sha256") != canonical_sha({key: value for key, value in artifact.items() if key != "dataset_sha256"}):
        failures.append("dataset_internal_sha_mismatch")
    if artifact.get("schema_version") != SCHEMA_VERSION:
        failures.append("schema_mismatch")
    contract = artifact.get("contract", {})
    if int(contract.get("unknown_context_count", 1)) != 0:
        failures.append("unknown_context")
    if contract.get("forbidden_marker_hits"):
        failures.append("forbidden_context")
    if contract.get("role_literal_hits"):
        failures.append("role_literal")
    if contract.get("pair_failures"):
        failures.append("pair_contract")
    if int(contract.get("baseline_context_overlap", 1)) != 0:
        failures.append("baseline_context_overlap")
    if contract.get("source_hashes_disjoint_from_baseline") is not True:
        failures.append("source_hash_overlap")
    if contract.get("fresh_reset_ids_unique") is not True:
        failures.append("fresh_reset_duplicate")
    if contract.get("evidence_hash_present") is not True:
        failures.append("evidence_hash_missing")
    if contract.get("no_implicit_truncation") is not True or contract.get("all_context_lengths_within_limit") is not True:
        failures.append("capacity_contract")
    if artifact.get("promotion") != PROMOTION:
        failures.append("promotion_open")
    if artifact.get("execution_contract", {}).get("training_eligible") != 0:
        failures.append("training_eligible")
    if artifact.get("execution_contract", {}).get("network_contacted") is not False:
        failures.append("network_contract")
    return {
        "status": "passed" if not failures else "blocked",
        "failures": sorted(set(failures)),
        "record_count": len(artifact.get("rows", [])),
        "source_hash_count": int(artifact.get("counts", {}).get("source_hash_count", 0)),
        "seed_count": int(artifact.get("counts", {}).get("seed_count", 0)),
        "baseline_context_overlap": int(contract.get("baseline_context_overlap", -1)),
        "novel_history_sequence_count": int(artifact.get("counts", {}).get("novel_history_sequence_count", 0)),
    }


__all__ = [
    "EXPERIMENT_ID",
    "HOLDOUT_ROLES",
    "HOLDOUT_RUNTIME_MANIFESTS",
    "HOLDOUT_RUNTIME_SOURCE_HASHES",
    "HOLDOUT_SEEDS",
    "PAIR_HISTORY_TEMPLATES",
    "SCHEMA_VERSION",
    "SINGLE_HISTORIES",
    "ROOT",
    "build_holdout_dataset",
    "file_sha256",
    "validate_holdout_dataset",
]
