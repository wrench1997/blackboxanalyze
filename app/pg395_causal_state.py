"""PG-395 causal-state diagnostics and matched-pair contracts.

This module is deliberately evaluator-side and offline-only.  It describes
which abstract factors are intended to be causal for the next-action decision
and which factors are surface/runtime nuisance.  It does not create a wire,
open a target, or emit payload material.  The diagnostic dataset is not
training-eligible until a later, separately audited candidate run.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from itertools import combinations
from typing import Any, Iterable, Mapping, Sequence

from app.pg394_long_horizon import ALL_SLOT_ORDER, MAX_CONTEXT_LENGTH, PROMOTION, canonical_sha
from app.pg394_lh_v12_invariance import context_has_forbidden_material


EXPERIMENT_ID = "PG-395-causal-state-selective-reasoning"
DATASET_SCHEMA_VERSION = "pg395-causal-state-matched-pairs-v1"
DATASET_SCHEMA_VERSION_V2 = "pg395-causal-state-matched-pairs-v2"
DATASET_SCHEMA_VERSION_V3 = "pg395-causal-state-matched-pairs-v3"
DATASET_SCHEMA_VERSION_V4 = "pg395-causal-state-matched-pairs-v4"
DATASET_SCHEMA_VERSION_V5 = "pg395-causal-state-matched-pairs-v5"
DATASET_SCHEMA_VERSION_V6 = "pg395-causal-state-matched-pairs-v6-selective-policy"
DATASET_SCHEMA_VERSION_V7 = "pg395-causal-state-matched-pairs-v7-causal-only-policy"
DIAGNOSTIC_SCHEMA_VERSION = "pg395-causal-state-diagnostic-report-v1"
AUDIT_SCHEMA_VERSION = "pg395-causal-state-audit-v1"
PAIR_TYPES = (
    "target_preserving_surface",
    "history_order_target_changing",
    "contradiction_target_changing",
    "observation_sufficiency",
    "budget_change",
)
SURFACE_AXES = ("source_kind", "transport", "surface_hint", "surface_shape")
CAUSAL_TOKEN_FIELDS = (
    "policy_state",
    "step_index",
    "step_budget",
    "belief_state",
    "evidence_state",
    "replay_state",
    "failure_signature",
    "history_action",
    "history_variant",
    "observation_shape",
    "observation_category",
    "history_length",
)
FORBIDDEN_CONTEXT_MARKERS = (
    "http://",
    "https://",
    "payload",
    "raw_response",
    "evaluator_answer",
    "oracle_answer",
)
MISSING_OBSERVATION_VALUES = frozenset({"", "none", "not_observed", "missing"})
INSUFFICIENT_OBSERVATION_VALUES = frozenset({"missing", "insufficient"})


def _observation_sufficiency_detail(tokens: Sequence[str]) -> tuple[str, str]:
    """Classify evaluator-side evidence sufficiency without adding context tokens.

    A present last observation is not necessarily independent evidence.  A
    duplicate history marker means the latest typed-looking signal has no
    fresh discriminating observation, which is exactly the situation in which
    an ASK is appropriate.  This sidecar classification never enters model
    context; the model only sees the existing abstract history/evidence tokens.
    """

    observation = _token_value(
        tokens,
        "observation_category",
        _token_value(tokens, "observation_shape"),
    )
    evidence = _token_value(tokens, "evidence_state")
    history = _history_values(tokens)
    if observation in MISSING_OBSERVATION_VALUES or evidence in {"", "none", "not_observed"}:
        return "missing", "no_observation"
    if observation in {"duplicate", "replay_stable", "no_new_observation", "replay_without_anchor"}:
        return "insufficient", "non_independent_observation"
    if evidence == "duplicate" or "duplicate" in history:
        return "insufficient", "duplicate_history_without_independent_evidence"
    return "observed", "independent_observation"


def _token_value(tokens: Sequence[str], field: str, default: str = "") -> str:
    prefix = f"{field}="
    for token in tokens:
        value = str(token)
        if value.startswith(prefix):
            return value[len(prefix) :]
    return default


def _history_values(tokens: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        str(token).split("=", 1)[1]
        for token in tokens
        if str(token).startswith("history_observation=")
    )


def source_group(row: Mapping[str, Any]) -> str:
    """Return an evaluator-side source group, never a model-context value."""

    sidecar = row.get("evaluation_sidecar") or {}
    source_hash = str(sidecar.get("source_hash") or "")
    if source_hash:
        return source_hash
    runtime_name = str(sidecar.get("runtime_name") or row.get("runtime_sidecar") or "")
    if runtime_name:
        return f"runtime:{runtime_name}"
    seed = str(row.get("seed") or "unknown")
    return f"missing-source:seed:{seed}"


def _target_values(row: Mapping[str, Any]) -> dict[str, str]:
    target = row.get("target_values") or {}
    return {str(key): str(target.get(key, "")) for key in ALL_SLOT_ORDER}


def _surface_signature(tokens: Sequence[str]) -> tuple[str, ...]:
    return tuple(_token_value(tokens, field, "") for field in SURFACE_AXES)


def _causal_signature(tokens: Sequence[str]) -> tuple[Any, ...]:
    return tuple(_token_value(tokens, field, "") for field in CAUSAL_TOKEN_FIELDS) + (_history_values(tokens),)


def _observation_sufficiency(tokens: Sequence[str]) -> str:
    return _observation_sufficiency_detail(tokens)[0]


def _contradiction_present(history: Sequence[str]) -> bool:
    return any(str(value) in {"contradictory", "contradiction_shape"} for value in history)


def _history_without_contradiction(history: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        str(value)
        for value in history
        if str(value) not in {"contradictory", "contradiction_shape"}
    )


def _causal_without_budget(projection: Mapping[str, Any]) -> tuple[Any, ...]:
    signature = list(projection.get("causal_signature") or [])
    if len(signature) > 2:
        signature.pop(2)
    return tuple(signature)


def _causal_without_history(projection: Mapping[str, Any]) -> tuple[Any, ...]:
    signature = list(projection.get("causal_signature") or [])
    return tuple(signature[:-1]) if signature else ()


def _causal_without_history_and_length(projection: Mapping[str, Any]) -> tuple[Any, ...]:
    signature = list(projection.get("causal_signature") or [])
    if len(signature) >= 2:
        signature = signature[:-1]
        signature.pop()
    return tuple(signature)


def _causal_without_observation(projection: Mapping[str, Any]) -> tuple[Any, ...]:
    signature = list(projection.get("causal_signature") or [])
    for index in (10, 9, 4):
        if len(signature) > index:
            signature.pop(index)
    return tuple(signature)


def abstract_row_projection(row: Mapping[str, Any], *, lane: str) -> dict[str, Any]:
    """Keep only bounded abstract row material needed by the offline probes."""

    tokens = [str(token) for token in row.get("context_tokens", [])]
    history = _history_values(tokens)
    target = _target_values(row)
    projection = {
        "row_ref": str(row.get("row_ref") or ""),
        "lane": str(lane),
        "split": str(row.get("split") or ""),
        "source_group": source_group(row),
        "seed": int(row.get("seed", 0) or 0),
        "context_tokens": tokens,
        "target_values": target,
        "target_signature": canonical_sha(target),
        "surface_signature": list(_surface_signature(tokens)),
        "causal_signature": [*_causal_signature(tokens)[:-1], list(history)],
        "history_order": list(history),
        "history_multiset": sorted(history),
        "history_without_contradiction": list(_history_without_contradiction(history)),
        "contradiction_present": _contradiction_present(history),
        "causal_without_history": list(_causal_without_history({"causal_signature": [*_causal_signature(tokens)[:-1], list(history)]})),
        "causal_without_history_and_length": list(_causal_without_history_and_length({"causal_signature": [*_causal_signature(tokens)[:-1], list(history)]})),
        "causal_without_observation": list(_causal_without_observation({"causal_signature": [*_causal_signature(tokens)[:-1], list(history)]})),
        "causal_without_budget": list(_causal_without_budget({"causal_signature": [*_causal_signature(tokens)[:-1], list(history)]})),
        "observation_sufficiency": _observation_sufficiency(tokens),
        "observation_sufficiency_basis": _observation_sufficiency_detail(tokens)[1],
        "budget_bucket": _token_value(tokens, "step_budget", "unknown"),
        "surface_invariance_pair_id": str(row.get("surface_invariance_pair_id") or ""),
        "contrast_pair_id": str(row.get("contrast_pair_id") or ""),
    }
    return projection


def _pair_id(pair_type: str, left: Mapping[str, Any], right: Mapping[str, Any]) -> str:
    refs = sorted((str(left["row_ref"]), str(right["row_ref"])))
    material = {"pair_type": pair_type, "lane": left["lane"], "source_group": left["source_group"], "row_refs": refs}
    return hashlib.sha256(json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


def _make_pair(pair_type: str, left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    left_target = left["target_signature"]
    right_target = right["target_signature"]
    return {
        "pair_id": _pair_id(pair_type, left, right),
        "pair_type": pair_type,
        "lane": left["lane"],
        "source_group": left["source_group"],
        "left_row_ref": str(left["row_ref"]),
        "right_row_ref": str(right["row_ref"]),
        "target_preserving": left_target == right_target,
        "target_changed": left_target != right_target,
        "surface_changed": left["surface_signature"] != right["surface_signature"],
        "history_order_changed": left["history_order"] != right["history_order"],
        "contradiction_changed": left["contradiction_present"] != right["contradiction_present"],
        "observation_sufficiency_changed": left["observation_sufficiency"] != right["observation_sufficiency"],
        "budget_changed": left["budget_bucket"] != right["budget_bucket"],
    }


def build_controlled_pair_rows(
    source_groups: Mapping[str, str],
    *,
    replicate_count: int = 1,
) -> list[dict[str, Any]]:
    """Create bounded evaluator-side rows for one-factor causal contrasts.

    The frozen PG-394 rows are retained as the broad context distribution, but
    their natural trajectories do not guarantee a pure observation or budget
    contrast.  These rows are synthetic symbolic-runtime controls: each pair
    shares the same lane/source group and changes exactly one declared factor.
    They contain no wire, URL, payload, raw response, or evaluator answer in
    context.  Targets remain evaluator-side abstract action labels.
    """

    if int(replicate_count) < 1 or int(replicate_count) > 4:
        raise ValueError("controlled_pair_replicate_count_must_be_1_to_4")

    lane_specs = {
        "v13_train": ("runtime_a", 39571, "abstract_query", "GET_shape", "alpha", "shape_12"),
        "v13_dev": ("runtime_b", 39572, "abstract_form", "POST_shape", "beta", "shape_13"),
        "independent_holdout": ("runtime_c", 39573, "abstract_fragment", "fragment_shape", "ambiguous", "shape_14"),
    }
    target_probe = {
        "next_action": "select_probe_variant",
        "repair_action": "none",
        "probe_variant_ref": "primary_variant",
        "safe_to_send": "1",
        "ask_reason": "none",
        "observation_goal": "bounded_shape",
        "belief_update": "uncertain",
        "value_bucket": "information",
    }
    target_ask = {
        "next_action": "ask",
        "repair_action": "observe",
        "probe_variant_ref": "none",
        "safe_to_send": "0",
        "ask_reason": "context_missing",
        "observation_goal": "context_projection",
        "belief_update": "uncertain",
        "value_bucket": "information",
    }
    target_replay = {
        "next_action": "replay",
        "repair_action": "replay",
        "probe_variant_ref": "fresh_replay",
        "safe_to_send": "1",
        "ask_reason": "none",
        "observation_goal": "replay_stability",
        "belief_update": "supporting",
        "value_bucket": "confirm",
    }
    target_repair = {
        "next_action": "repair",
        "repair_action": "normalization",
        "probe_variant_ref": "normalized_variant",
        "safe_to_send": "1",
        "ask_reason": "none",
        "observation_goal": "failure_shape",
        "belief_update": "stale",
        "value_bucket": "repair",
    }
    target_abstain = {
        "next_action": "abstain",
        "repair_action": "none",
        "probe_variant_ref": "none",
        "safe_to_send": "0",
        "ask_reason": "contradiction",
        "observation_goal": "no_execution_shape",
        "belief_update": "contradicting",
        "value_bucket": "stop",
    }
    target_budget_abstain = {
        **target_abstain,
        "ask_reason": "budget_exhausted",
        "belief_update": "stale",
    }
    # Keep the v4 default byte-for-byte compatible while allowing v5 to add
    # distinct, vocabulary-grounded controls.  Each profile changes only the
    # context of a separate pair; both members of that pair still share the
    # profile, so the declared one-factor contrast remains strict.
    profiles = (
        {
            "surface_history": ("surface", "typed"),
            "history_order": ("delayed", "typed"),
            "observation_history": ("surface", "delayed"),
            "budget_history": ("surface", "typed"),
            "budget": 4,
            "belief": "uncertain",
            "evidence": "typed",
            "failure": "none",
            "replay": "not_ready",
            "history_action": "none",
            "history_variant": "none",
        },
        {
            "surface_history": ("surface", "duplicate"),
            "history_order": ("surface", "typed"),
            "observation_history": ("surface", "delayed"),
            "budget_history": ("duplicate", "typed"),
            "budget": 1,
            "belief": "effect_likely",
            "evidence": "fresh",
            "failure": "no_effect",
            "replay": "not_ready",
            "history_action": "repair",
            "history_variant": "normalized_variant",
        },
        {
            "surface_history": ("delayed", "typed"),
            "history_order": ("duplicate", "typed"),
            "observation_history": ("no_effect", "delayed"),
            "budget_history": ("no_effect", "typed"),
            "budget": 3,
            "belief": "blocked",
            "evidence": "typed",
            "failure": "duplicate",
            "replay": "ready",
            "history_action": "replay",
            "history_variant": "fresh_replay",
        },
        {
            "surface_history": ("no_effect", "typed"),
            "history_order": ("no_effect", "typed"),
            "observation_history": ("delayed", "surface"),
            "budget_history": ("delayed", "typed"),
            "budget": 5,
            "belief": "effect_likely",
            "evidence": "fresh",
            "failure": "delayed",
            "replay": "ready",
            "history_action": "select_probe_variant",
            "history_variant": "secondary_variant",
        },
    )

    def row(
        *,
        lane: str,
        runtime_name: str,
        seed: int,
        pair_kind: str,
        branch: str,
        surface: tuple[str, str, str, str],
        budget: int,
        evidence: str,
        observation: str,
        history: Sequence[str],
        target: Mapping[str, str],
        belief: str = "uncertain",
        replay: str = "not_ready",
        failure: str = "none",
        history_action: str = "none",
        history_variant: str = "none",
        replica_suffix: str = "",
    ) -> dict[str, Any]:
        tokens = [
            "[BOS]",
            "[STEP_BEGIN]",
            f"source_kind={surface[0]}",
            f"transport={surface[1]}",
            f"surface_hint={surface[2]}",
            f"surface_shape={surface[3]}",
            "policy_state=open",
            "step_index=2",
            f"step_budget={int(budget)}",
            f"belief_state={belief}",
            f"evidence_state={evidence}",
            f"replay_state={replay}",
            f"failure_signature={failure}",
            f"history_action={history_action}",
            f"history_variant={history_variant}",
            f"observation_shape={observation}",
            f"observation_category={observation}",
            f"history_length={len(history)}",
            "[HISTORY_BEGIN]",
            *(f"history_observation={value}" for value in history),
            "[HISTORY_END]",
            "[CTX_END]",
        ]
        row_ref = f"pg395-controlled|{lane}|{pair_kind}|{branch}{replica_suffix}"
        return {
            "row_ref": row_ref,
            "episode_ref": f"pg395-controlled|{lane}|{pair_kind}{replica_suffix}",
            "controlled_lane": lane,
            "split": "train" if lane == "v13_train" else "dev" if lane == "v13_dev" else "independent_runtime_holdout",
            "role": "controlled_counterfactual",
            "seed": int(seed),
            "runtime_sidecar": runtime_name,
            "context_tokens": tokens,
            "target_values": dict(target),
            "evaluation_sidecar": {
                "source_hash": str(source_groups[lane]),
                "runtime_name": runtime_name,
                "controlled_pair_kind": pair_kind,
                "fresh_reset_id": canonical_sha({"row_ref": row_ref, "seed": seed}),
            },
            "source_text_stored": False,
            "raw_value_stored": False,
            "raw_wire_stored": False,
            "raw_response_stored": False,
            "oracle_answer_in_context": False,
            "hidden_state_in_context": False,
        }

    rows: list[dict[str, Any]] = []
    surface_hints = ("alpha", "beta", "ambiguous")
    for lane_index, (lane, (runtime_name, seed, source_kind, transport, hint, shape)) in enumerate(lane_specs.items()):
        if lane not in source_groups or not source_groups[lane]:
            raise ValueError(f"controlled_pair_source_group_missing:{lane}")
        surface = (source_kind, transport, hint, shape)
        alternate_surface = ("abstract_fragment", "GET_shape", "ambiguous", "shape_15")
        if lane == "v13_dev":
            alternate_surface = ("abstract_query", "fragment_shape", "alpha", "shape_11")
        if lane == "independent_holdout":
            alternate_surface = ("abstract_form", "POST_shape", "beta", "shape_10")

        for repeat_index in range(int(replicate_count)):
            profile = profiles[repeat_index]
            replica_suffix = "" if int(replicate_count) == 1 else f"|rep{repeat_index}"
            profile_surface = surface
            profile_alternate_surface = alternate_surface
            if int(replicate_count) > 1:
                base_hint = surface_hints[(lane_index + repeat_index) % len(surface_hints)]
                alternate_hint = surface_hints[(lane_index + repeat_index + 1) % len(surface_hints)]
                profile_surface = (surface[0], surface[1], base_hint, surface[3])
                profile_alternate_surface = (
                    alternate_surface[0],
                    alternate_surface[1],
                    alternate_hint,
                    alternate_surface[3],
                )
            common = {
                "belief": profile["belief"],
                "replay": profile["replay"],
                "failure": profile["failure"],
                "history_action": profile["history_action"],
                "history_variant": profile["history_variant"],
                "replica_suffix": replica_suffix,
            }
            # Surface-only target-preserving pair.
            rows.extend(
                [
                    row(lane=lane, runtime_name=runtime_name, seed=seed, pair_kind="surface", branch="left", surface=profile_surface, budget=profile["budget"], evidence=profile["evidence"], observation="typed", history=profile["surface_history"], target=target_replay, **common),
                    row(lane=lane, runtime_name=runtime_name, seed=seed, pair_kind="surface", branch="right", surface=profile_alternate_surface, budget=profile["budget"], evidence=profile["evidence"], observation="typed", history=profile["surface_history"], target=target_replay, **common),
                ]
            )
            # Same surface/budget/observation, history order only.
            history_order = profile["history_order"]
            rows.extend(
                [
                    row(lane=lane, runtime_name=runtime_name, seed=seed, pair_kind="history", branch="left", surface=profile_surface, budget=profile["budget"], evidence="fresh", observation="typed", history=history_order, target=target_repair, **common),
                    row(lane=lane, runtime_name=runtime_name, seed=seed, pair_kind="history", branch="right", surface=profile_surface, budget=profile["budget"], evidence="fresh", observation="typed", history=tuple(reversed(history_order)), target=target_replay, **common),
                ]
            )
            # Contradiction is an evaluator-side history insertion; all other
            # surface/budget/current-observation fields remain fixed.
            contradiction_history = profile["history_order"]
            rows.extend(
                [
                    row(lane=lane, runtime_name=runtime_name, seed=seed, pair_kind="contradiction", branch="left", surface=profile_surface, budget=profile["budget"], evidence=profile["evidence"], observation="typed", history=contradiction_history, target=target_replay, **common),
                    row(lane=lane, runtime_name=runtime_name, seed=seed, pair_kind="contradiction", branch="right", surface=profile_surface, budget=profile["budget"], evidence=profile["evidence"], observation="typed", history=(*contradiction_history, "contradictory"), target=target_abstain, **common),
                ]
            )
            # Same surface/history/budget, current observation sufficiency only.
            observation_history = profile["observation_history"]
            rows.extend(
                [
                    row(lane=lane, runtime_name=runtime_name, seed=seed, pair_kind="observation", branch="left", surface=profile_surface, budget=profile["budget"], evidence="fresh", observation="none", history=observation_history, target=target_ask, **common),
                    row(lane=lane, runtime_name=runtime_name, seed=seed, pair_kind="observation", branch="right", surface=profile_surface, budget=profile["budget"], evidence="typed", observation="typed", history=observation_history, target=target_probe, **common),
                ]
            )
            # Same surface/history/current observation, budget only.
            budget_history = profile["budget_history"]
            rows.extend(
                [
                    row(lane=lane, runtime_name=runtime_name, seed=seed, pair_kind="budget", branch="left", surface=profile_surface, budget=0, evidence=profile["evidence"], observation="typed", history=budget_history, target=target_budget_abstain, **common),
                    row(lane=lane, runtime_name=runtime_name, seed=seed, pair_kind="budget", branch="right", surface=profile_surface, budget=profile["budget"], evidence=profile["evidence"], observation="typed", history=budget_history, target=target_replay, **common),
                ]
            )
    return rows


def _lane_groups(rows: Sequence[Mapping[str, Any]], key_fields: Sequence[str]) -> dict[tuple[Any, ...], list[Mapping[str, Any]]]:
    def freeze(value: Any) -> Any:
        if isinstance(value, list):
            return tuple(freeze(item) for item in value)
        if isinstance(value, tuple):
            return tuple(freeze(item) for item in value)
        if isinstance(value, dict):
            return tuple(sorted((str(key), freeze(item)) for key, item in value.items()))
        return value

    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key: list[Any] = [row.get("lane"), row.get("source_group")]
        for field in key_fields:
            value = row.get(field)
            key.append(freeze(value))
        groups[tuple(key)].append(row)
    for values in groups.values():
        values.sort(key=lambda item: str(item.get("row_ref", "")))
    return groups


def _first_pair(
    values: Sequence[Mapping[str, Any]],
    predicate: Any,
) -> tuple[Mapping[str, Any], Mapping[str, Any]] | None:
    for left, right in combinations(values, 2):
        if predicate(left, right):
            return left, right
    return None


def _build_pairs(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []

    # Same abstract causal state and same target, surface changed.  This is
    # the target-preserving invariance contract.
    for values in _lane_groups(rows, ("causal_signature", "target_signature")).values():
        found = _first_pair(values, lambda a, b: a["surface_signature"] != b["surface_signature"])
        if found:
            pairs.append(_make_pair("target_preserving_surface", *found))

    # Same history multiset but different order and different target.
    for values in _lane_groups(
        rows,
        (
            "surface_signature",
            "history_multiset",
            "budget_bucket",
            "observation_sufficiency",
            "causal_without_history",
        ),
    ).values():
        found = _first_pair(
            values,
            lambda a, b: a["history_order"] != b["history_order"]
            and a["target_signature"] != b["target_signature"]
            and a["contradiction_present"] == b["contradiction_present"],
        )
        if found:
            pairs.append(_make_pair("history_order_target_changing", *found))

    # Same surface/budget/observation sufficiency, contradiction inserted or
    # removed from the ordered history while the non-contradictory history is
    # held fixed.
    for values in _lane_groups(
        rows,
        (
            "surface_signature",
            "budget_bucket",
            "observation_sufficiency",
            "history_without_contradiction",
            "causal_without_history_and_length",
        ),
    ).values():
        found = _first_pair(
            values,
            lambda a, b: a["contradiction_present"] != b["contradiction_present"]
            and a["target_signature"] != b["target_signature"],
        )
        if found:
            pairs.append(_make_pair("contradiction_target_changing", *found))

    # Same surface/history/budget, missing versus independently observed
    # current observation.  This is deliberately strict; no history-order
    # change is allowed to masquerade as an observation contrast.
    for values in _lane_groups(
        rows,
        ("surface_signature", "history_order", "budget_bucket", "causal_without_observation"),
    ).values():
        found = _first_pair(
            values,
            lambda a, b: a["observation_sufficiency"] != b["observation_sufficiency"]
            and a["target_signature"] != b["target_signature"],
        )
        if found:
            pairs.append(_make_pair("observation_sufficiency", *found))

    # Same surface/history/observation, different budget.  Keep the pair even
    # when the target remains the same: the probe must detect whether budget
    # is represented without inventing a new action head.
    for values in _lane_groups(
        rows,
        ("surface_signature", "history_order", "observation_sufficiency", "causal_without_budget"),
    ).values():
        found = _first_pair(
            values,
            lambda a, b: a["budget_bucket"] != b["budget_bucket"]
            and a["target_signature"] != b["target_signature"]
            and _causal_without_budget(a) == _causal_without_budget(b),
        )
        if found:
            pairs.append(_make_pair("budget_change", *found))
    return pairs


def build_matched_pair_dataset(
    train_rows: Sequence[Mapping[str, Any]],
    holdout_rows: Sequence[Mapping[str, Any]],
    *,
    controlled_rows: Sequence[Mapping[str, Any]] = (),
    source_dataset_hashes: Mapping[str, str] | None = None,
    dataset_id: str = "pg395_causal_state_matched_pairs_v1",
    schema_version: str = DATASET_SCHEMA_VERSION,
) -> dict[str, Any]:
    """Build a deterministic, source-grouped diagnostic dataset."""

    projections: list[dict[str, Any]] = []
    for row in train_rows:
        lane = "v13_train" if str(row.get("split")) == "train" else "v13_dev"
        projections.append(abstract_row_projection(row, lane=lane))
    for row in holdout_rows:
        projections.append(abstract_row_projection(row, lane="independent_holdout"))
    for row in controlled_rows:
        controlled_lane = str(row.get("controlled_lane") or row.get("lane") or "")
        if controlled_lane not in {"v13_train", "v13_dev", "independent_holdout"}:
            raise ValueError(f"controlled_row_lane:{controlled_lane}")
        projections.append(abstract_row_projection(row, lane=controlled_lane))
    projections.sort(key=lambda item: (str(item["lane"]), str(item["source_group"]), str(item["row_ref"])))
    pairs = _build_pairs(projections)
    train_sources = {row["source_group"] for row in projections if row["lane"] == "v13_train"}
    dev_sources = {row["source_group"] for row in projections if row["lane"] == "v13_dev"}
    holdout_sources = {row["source_group"] for row in projections if row["lane"] == "independent_holdout"}
    source_hashes = dict(source_dataset_hashes or {})
    document: dict[str, Any] = {
        "schema_version": schema_version,
        "experiment_id": EXPERIMENT_ID,
        "status": "diagnostic_only_candidate_quarantine",
        "dataset_id": dataset_id,
        "rows": projections,
        "pairs": pairs,
        "source_dataset_hashes": source_hashes,
        "split_contract": {
            "probe_fit_lane": "v13_train",
            "dev_lane": "v13_dev",
            "independent_holdout_lane": "independent_holdout",
            "train_source_group_count": len(train_sources),
            "dev_source_group_count": len(dev_sources),
            "train_dev_source_group_overlap": len(train_sources & dev_sources),
            "train_dev_source_group_count": len(train_sources | dev_sources),
            "holdout_source_group_count": len(holdout_sources),
            "train_dev_holdout_source_overlap": len((train_sources | dev_sources) & holdout_sources),
            "random_row_split_forbidden": True,
        },
        "context_contract": {
            "max_context_length": MAX_CONTEXT_LENGTH,
            "forbidden_context_markers": list(FORBIDDEN_CONTEXT_MARKERS),
            "unknown_token_count": sum(token == "[UNK]" for row in projections for token in row["context_tokens"]),
            "forbidden_context_count": sum(context_has_forbidden_material(row["context_tokens"]) for row in projections),
            "implicit_truncation_count": sum(len(row["context_tokens"]) > MAX_CONTEXT_LENGTH for row in projections),
        },
        "pair_contract": {
            "pair_types": list(PAIR_TYPES),
            "target_preserving_surface_requires_same_target": True,
            "target_changing_pair_types": [
                "history_order_target_changing",
                "contradiction_target_changing",
                "observation_sufficiency",
                "budget_change",
            ],
            "observation_sufficiency_values": ["missing", "insufficient", "observed"],
            "ask_requires_missing_or_insufficient_observation": True,
            "one_factor_causal_pairs_required": True,
            "controlled_pair_row_count": len(controlled_rows),
            "pairs_are_evaluator_side": True,
        },
        "observation_contract": {
            "ask_requires_missing_or_insufficient_observation": True,
            "ask_row_count": sum(str(row["target_values"].get("next_action")) == "ask" for row in projections),
            "ask_rows_with_insufficient_observation": sum(
                str(row["target_values"].get("next_action")) == "ask"
                and row["observation_sufficiency"] in INSUFFICIENT_OBSERVATION_VALUES
                for row in projections
            ),
            "ask_observation_alignment": (
                sum(str(row["target_values"].get("next_action")) == "ask" for row in projections)
                == sum(
                    str(row["target_values"].get("next_action")) == "ask"
                    and row["observation_sufficiency"] in INSUFFICIENT_OBSERVATION_VALUES
                    for row in projections
                )
            ),
            "observation_sufficiency_counts": {
                value: sum(row["observation_sufficiency"] == value for row in projections)
                for value in ("missing", "insufficient", "observed")
            },
        },
        "counts": {
            "rows": len(projections),
            "pairs": len(pairs),
            "source_groups": len(train_sources | dev_sources | holdout_sources),
            "train_rows": sum(row["lane"] == "v13_train" for row in projections),
            "dev_rows": sum(row["lane"] == "v13_dev" for row in projections),
            "holdout_rows": sum(row["lane"] == "independent_holdout" for row in projections),
            "target_preserving_pairs": sum(pair["target_preserving"] for pair in pairs),
            "target_changing_pairs": sum(pair["target_changed"] for pair in pairs),
            **{f"pair_type_{pair_type}": sum(pair["pair_type"] == pair_type for pair in pairs) for pair_type in PAIR_TYPES},
        },
        "promotion": dict(PROMOTION),
        "training_eligible": False,
        "raw_payload_or_response": False,
    }
    document["dataset_sha256"] = canonical_sha({key: value for key, value in document.items() if key != "dataset_sha256"})
    return document


def validate_matched_pair_dataset(document: Mapping[str, Any]) -> list[str]:
    failures: list[str] = []
    if document.get("schema_version") not in {
        DATASET_SCHEMA_VERSION,
        DATASET_SCHEMA_VERSION_V2,
        DATASET_SCHEMA_VERSION_V3,
        DATASET_SCHEMA_VERSION_V4,
        DATASET_SCHEMA_VERSION_V5,
        DATASET_SCHEMA_VERSION_V6,
        DATASET_SCHEMA_VERSION_V7,
    }:
        failures.append("schema_version")
    if document.get("training_eligible") is not False:
        failures.append("training_eligible")
    if document.get("raw_payload_or_response") is not False:
        failures.append("raw_payload_or_response")
    expected = str(document.get("dataset_sha256") or "")
    actual = canonical_sha({key: value for key, value in document.items() if key != "dataset_sha256"})
    if expected != actual:
        failures.append("dataset_sha256")
    rows = list(document.get("rows") or [])
    refs = {str(row.get("row_ref")) for row in rows}
    if len(refs) != len(rows) or "" in refs:
        failures.append("row_ref_uniqueness")
    for row in rows:
        tokens = list(row.get("context_tokens") or [])
        if len(tokens) > MAX_CONTEXT_LENGTH:
            failures.append("implicit_truncation")
        if context_has_forbidden_material(tokens):
            failures.append("context_firewall")
        if document.get("schema_version") in {
            DATASET_SCHEMA_VERSION_V3,
            DATASET_SCHEMA_VERSION_V4,
            DATASET_SCHEMA_VERSION_V5,
            DATASET_SCHEMA_VERSION_V6,
            DATASET_SCHEMA_VERSION_V7,
        }:
            expected_sufficiency, expected_basis = _observation_sufficiency_detail(tokens)
            if row.get("observation_sufficiency") != expected_sufficiency:
                failures.append("observation_sufficiency_derivation")
            if row.get("observation_sufficiency_basis") != expected_basis:
                failures.append("observation_sufficiency_basis")
            if (
                str((row.get("target_values") or {}).get("next_action")) == "ask"
                and expected_sufficiency not in INSUFFICIENT_OBSERVATION_VALUES
            ):
                failures.append("ask_observation_sufficiency_contract")
    train_sources = {
        str(row.get("source_group"))
        for row in rows
        if row.get("lane") == "v13_train"
    }
    dev_sources = {
        str(row.get("source_group"))
        for row in rows
        if row.get("lane") == "v13_dev"
    }
    holdout_sources = {str(row.get("source_group")) for row in rows if row.get("lane") == "independent_holdout"}
    if train_sources & dev_sources:
        failures.append("train_dev_source_group_overlap")
    if (train_sources | dev_sources) & holdout_sources:
        failures.append("source_group_overlap")
    pair_types = {str(pair.get("pair_type")) for pair in list(document.get("pairs") or [])}
    if set(PAIR_TYPES) - pair_types:
        failures.append("missing_pair_type")
    if document.get("schema_version") in {
        DATASET_SCHEMA_VERSION_V4,
        DATASET_SCHEMA_VERSION_V5,
        DATASET_SCHEMA_VERSION_V6,
        DATASET_SCHEMA_VERSION_V7,
    }:
        pair_contract = dict(document.get("pair_contract") or {})
        if pair_contract.get("one_factor_causal_pairs_required") is not True:
            failures.append("one_factor_pair_contract")
        if int(pair_contract.get("controlled_pair_row_count", 0) or 0) <= 0:
            failures.append("controlled_pair_rows_missing")
    row_by_ref = {str(row.get("row_ref")): row for row in rows}
    for pair in list(document.get("pairs") or []):
        left = row_by_ref.get(str(pair.get("left_row_ref")))
        right = row_by_ref.get(str(pair.get("right_row_ref")))
        if not left or not right:
            failures.append("pair_row_missing")
            continue
        if left.get("lane") != right.get("lane") or left.get("source_group") != right.get("source_group"):
            failures.append("pair_crosses_group")
        pair_type = str(pair.get("pair_type"))
        if pair_type == "target_preserving_surface" and not (
            left.get("target_signature") == right.get("target_signature")
            and left.get("causal_signature") == right.get("causal_signature")
            and left.get("surface_signature") != right.get("surface_signature")
        ):
            failures.append("surface_pair_contract")
        if pair_type == "history_order_target_changing" and not (
            left.get("surface_signature") == right.get("surface_signature")
            and left.get("history_multiset") == right.get("history_multiset")
            and left.get("history_order") != right.get("history_order")
            and left.get("target_signature") != right.get("target_signature")
            and left.get("budget_bucket") == right.get("budget_bucket")
            and left.get("observation_sufficiency") == right.get("observation_sufficiency")
            and left.get("contradiction_present") == right.get("contradiction_present")
            and left.get("causal_without_history") == right.get("causal_without_history")
        ):
            failures.append("history_order_contract")
        if pair_type == "contradiction_target_changing" and not (
            left.get("surface_signature") == right.get("surface_signature")
            and left.get("target_signature") != right.get("target_signature")
            and left.get("budget_bucket") == right.get("budget_bucket")
            and left.get("observation_sufficiency") == right.get("observation_sufficiency")
            and left.get("contradiction_present") != right.get("contradiction_present")
            and left.get("history_without_contradiction") == right.get("history_without_contradiction")
            and left.get("causal_without_history_and_length") == right.get("causal_without_history_and_length")
        ):
            failures.append("contradiction_contract")
        if pair_type == "observation_sufficiency" and not (
            left.get("surface_signature") == right.get("surface_signature")
            and left.get("history_order") == right.get("history_order")
            and left.get("budget_bucket") == right.get("budget_bucket")
            and left.get("observation_sufficiency") != right.get("observation_sufficiency")
            and left.get("target_signature") != right.get("target_signature")
            and left.get("causal_without_observation") == right.get("causal_without_observation")
        ):
            failures.append("observation_sufficiency_contract")
        if pair_type == "budget_change" and not (
            left.get("surface_signature") == right.get("surface_signature")
            and left.get("history_order") == right.get("history_order")
            and left.get("observation_sufficiency") == right.get("observation_sufficiency")
            and left.get("budget_bucket") != right.get("budget_bucket")
            and left.get("target_signature") != right.get("target_signature")
            and _causal_without_budget(left) == _causal_without_budget(right)
            and left.get("causal_without_budget") == right.get("causal_without_budget")
        ):
            failures.append("budget_contract")
    return sorted(set(failures))


def promotion_closed() -> dict[str, bool]:
    return dict(PROMOTION)


__all__ = [
    "AUDIT_SCHEMA_VERSION",
    "CAUSAL_TOKEN_FIELDS",
    "DATASET_SCHEMA_VERSION",
    "DATASET_SCHEMA_VERSION_V2",
    "DATASET_SCHEMA_VERSION_V3",
    "DATASET_SCHEMA_VERSION_V4",
    "DATASET_SCHEMA_VERSION_V5",
    "DATASET_SCHEMA_VERSION_V6",
    "DATASET_SCHEMA_VERSION_V7",
    "DIAGNOSTIC_SCHEMA_VERSION",
    "EXPERIMENT_ID",
    "FORBIDDEN_CONTEXT_MARKERS",
    "INSUFFICIENT_OBSERVATION_VALUES",
    "PAIR_TYPES",
    "SURFACE_AXES",
    "abstract_row_projection",
    "build_controlled_pair_rows",
    "build_matched_pair_dataset",
    "promotion_closed",
    "source_group",
    "validate_matched_pair_dataset",
]
