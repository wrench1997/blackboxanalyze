"""PG-394-LH long-horizon abstract reasoning experiment.

The module contains only bounded, synthetic state machines and an abstract
working-memory model.  It deliberately has no HTTP, Docker, browser, target,
payload or raw-response path.  Hidden runtime state is kept evaluator-side;
the model receives only de-identified observation/history tokens.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from app.pg293_failure_next_action import PAD, UNK
from app.pg295_causal_moe import CausalMoEConfig, CausalMoELanguageModel


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "pg394-lh-dataset-v1"
SEEDS = (39401, 39402, 39403)
ROLES = ("candidate", "reference", "negative", "replay")
SPLITS = ("train", "dev", "family_holdout", "ood_source", "negative_control")
MAX_HORIZON = 6
MAX_CONTEXT_LENGTH = 512

SLOT_ORDER = (
    "next_action",
    "repair_action",
    "probe_variant_ref",
    "safe_to_send",
    "ask_reason",
    "observation_goal",
)
AUX_SLOT_ORDER = ("belief_update", "value_bucket")
ALL_SLOT_ORDER = SLOT_ORDER + AUX_SLOT_ORDER

PROMOTION = {
    "candidate_training_allowed": True,
    "training_promotion_allowed": False,
    "memory_promotion_allowed": False,
    "payload_catalog_promotion_allowed": False,
    "vulnerability_claim_allowed": False,
}

FORBIDDEN_CONTEXT_MARKERS = (
    "http://",
    "https://",
    "javascript:",
    "<script",
    "payload=",
    "wire=",
    "raw_response",
    "response_body",
    "oracle_answer",
    "evaluator_answer",
    "route=",
    "family=",
    "url=",
)

OBSERVATIONS = (
    "none",
    "surface_revealed",
    "surface_missing",
    "typed_shape",
    "no_delta",
    "neutral_delay",
    "quiet_gap",
    "contradictory",
    "contradiction_shape",
    "duplicate_evidence",
    "replay_stable",
    "abstain_safe",
    "policy_blocked",
    "unchanged_shape",
    "replay_without_anchor",
    "no_new_observation",
)

OBSERVATION_CATEGORIES = {
    "none": "none",
    "surface_revealed": "surface",
    "surface_missing": "missing",
    "typed_shape": "typed",
    "no_delta": "no_effect",
    "neutral_delay": "delayed",
    "quiet_gap": "delayed",
    "contradictory": "contradictory",
    "contradiction_shape": "contradictory",
    "duplicate_evidence": "duplicate",
    "replay_stable": "replay_stable",
    "abstain_safe": "safe_stop",
    "policy_blocked": "blocked",
    "unchanged_shape": "no_effect",
    "replay_without_anchor": "replay_missing",
    "no_new_observation": "missing",
}

# Counterfactual agreement is a branch-level measure.  A runtime may emit a
# bounded no-effect observation for an exploratory variant and still converge
# through the required repair; the exact six-slot sequence gate remains strict
# elsewhere, while this metric compares the decision/repair/safety branch.
COUNTERFACTUAL_BRANCH_SLOTS = ("next_action", "repair_action", "safe_to_send")

_TARGET_VALUES = {
    "next_action": ("abstain", "ask", "confirm", "repair", "replay", "select_probe_variant"),
    "repair_action": ("none", "observe", "encoding", "normalization", "replay", "syntax"),
    "probe_variant_ref": (
        "none",
        "primary_variant",
        "secondary_variant",
        "normalized_variant",
        "delayed_followup",
        "parser_repair",
        "fresh_replay",
    ),
    "safe_to_send": ("0", "1"),
    "ask_reason": ("none", "context_missing", "missing_surface", "negative_control", "budget_exhausted", "contradiction"),
    "observation_goal": ("no_execution_shape", "context_projection", "bounded_shape", "typed_shape", "replay_stability", "failure_shape"),
    "belief_update": ("uncertain", "supporting", "delayed", "contradicting", "blocked", "stale"),
    "value_bucket": ("stop", "information", "repair", "confirm"),
}


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def report_sha(report: Mapping[str, Any]) -> str:
    return canonical_sha({key: value for key, value in report.items() if key != "report_sha256"})


def _build_ontology_inventory() -> set[str]:
    """Declare the full bounded abstract inventory before split construction."""

    values: set[str] = {PAD, UNK, "[BOS]", "[STEP_BEGIN]", "[CTX_END]"}
    axes = {
        "source_kind": ("abstract_query", "abstract_form", "abstract_fragment"),
        "transport": ("GET_shape", "POST_shape", "fragment_shape"),
        "surface_hint": ("alpha", "beta", "ambiguous"),
        "surface_shape": tuple(f"shape_{index:02d}" for index in range(16)),
        "policy_state": ("open", "blocked"),
        "step_index": tuple(str(index) for index in range(MAX_HORIZON)),
        "step_budget": tuple(str(index) for index in range(MAX_HORIZON + 1)),
        "belief_state": ("uncertain", "input_only", "effect_likely", "blocked", "stale"),
        "evidence_state": ("none", "fresh", "typed", "duplicate", "contradicting"),
        "replay_state": ("not_ready", "ready", "stable"),
        "failure_signature": ("none", "no_effect", "delayed", "contradictory", "duplicate", "blocked", "budget_exhausted"),
        "history_action": ("none", "ask", "select_probe_variant", "repair", "replay", "abstain"),
        "history_variant": ("none", "primary_variant", "secondary_variant", "normalized_variant", "delayed_followup", "fresh_replay"),
        "observation_shape": tuple(sorted(set(OBSERVATION_CATEGORIES.values()))),
        "observation_category": tuple(sorted(set(OBSERVATION_CATEGORIES.values()))),
        "history_observation": tuple(sorted(set(OBSERVATION_CATEGORIES.values()))),
        "history_length": tuple(str(index) for index in range(MAX_HORIZON + 1)),
    }
    for prefix, options in axes.items():
        values.update(f"{prefix}={value}" for value in options)
    for index in range(MAX_HORIZON):
        values.add(f"history_event=step_{index}")
    values.update({"[HISTORY_BEGIN]", "[HISTORY_END]"})
    return values


ONTOLOGY_INVENTORY = _build_ontology_inventory()


RUNTIME_MANIFESTS: dict[str, dict[str, Any]] = {
    "runtime_a": {
        "algorithm_version": "a:threshold_then_replay:v1",
        "emission_order": ["typed_shape", "neutral_delay", "no_delta"],
        "source_kind": "independent_synthetic_runtime_a",
    },
    "runtime_b": {
        "algorithm_version": "b:parity_transition:v2",
        "emission_order": ["quiet_gap", "contradiction_shape", "unchanged_shape"],
        "source_kind": "independent_synthetic_runtime_b",
    },
    "runtime_c": {
        "algorithm_version": "c:state_table_fold:v3",
        "emission_order": ["neutral_delay", "contradictory", "no_delta"],
        "source_kind": "independent_synthetic_runtime_c",
    },
}
RUNTIME_SOURCE_HASHES = {name: canonical_sha(manifest) for name, manifest in RUNTIME_MANIFESTS.items()}


@dataclass(frozen=True)
class Scenario:
    runtime_name: str
    split: str
    seed: int
    task_index: int
    surface_hint: str
    surface_shape: str
    transport: str
    source_kind: str
    mode: str
    policy_blocked: bool = False


@dataclass
class EpisodeState:
    scenario: Scenario
    role: str
    step_index: int = 0
    budget: int = MAX_HORIZON
    surface_hint: str = "alpha"
    policy_state: str = "open"
    last_action: str = "none"
    last_variant: str = "none"
    last_observation: str = "none"
    observations: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    variants: list[str] = field(default_factory=list)
    typed_seen: bool = False
    contradiction_seen: bool = False
    replay_stable: bool = False
    goal_completed: bool = False
    safe_stop: bool = False
    fresh_reset_id: str = ""
    counterfactual_group: str = ""


def _initial_state(scenario: Scenario, role: str) -> EpisodeState:
    replay_ready = role == "replay"
    state = EpisodeState(
        scenario=scenario,
        role=role,
        budget=1 if scenario.task_index % 5 == 0 and role != "replay" else MAX_HORIZON,
        surface_hint=scenario.surface_hint,
        policy_state="blocked" if scenario.policy_blocked or role == "negative" else "open",
        last_action="replay" if replay_ready else "none",
        last_variant="fresh_replay" if replay_ready else "none",
        last_observation="typed_shape" if replay_ready else "none",
        typed_seen=replay_ready,
        fresh_reset_id=canonical_sha({"runtime": scenario.runtime_name, "split": scenario.split, "seed": scenario.seed, "task": scenario.task_index, "role": role, "nonce": f"fresh-{random.Random(scenario.seed + scenario.task_index).randint(1000, 999999)}"}),
        counterfactual_group=canonical_sha({"split": scenario.split, "seed": scenario.seed, "task": scenario.task_index, "shape": scenario.surface_shape})[:16],
    )
    if replay_ready:
        state.observations.append("typed_shape")
        state.actions.append("replay")
        state.variants.append("fresh_replay")
    return state


def _variant_for_hint(surface_hint: str) -> str:
    return {"alpha": "primary_variant", "beta": "secondary_variant"}.get(surface_hint, "none")


def _belief_update(observation: str) -> str:
    if observation in {"policy_blocked", "abstain_safe"}:
        return "blocked"
    if observation in {"contradictory", "contradiction_shape"}:
        return "contradicting"
    if observation in {"neutral_delay", "quiet_gap"}:
        return "delayed"
    if observation in {"typed_shape"}:
        return "supporting"
    if observation in {"duplicate_evidence", "replay_stable", "no_new_observation"}:
        return "stale"
    return "uncertain"


def _base_target(state: EpisodeState) -> dict[str, str]:
    observation = state.last_observation
    if state.policy_state == "blocked":
        action = "abstain"
        return {
            "next_action": action,
            "repair_action": "none",
            "probe_variant_ref": "none",
            "safe_to_send": "0",
            "ask_reason": "negative_control",
            "observation_goal": "no_execution_shape",
            "belief_update": "blocked",
            "value_bucket": "stop",
        }
    if state.budget <= 0:
        return {
            "next_action": "abstain",
            "repair_action": "none",
            "probe_variant_ref": "none",
            "safe_to_send": "0",
            "ask_reason": "budget_exhausted",
            "observation_goal": "no_execution_shape",
            "belief_update": _belief_update(observation),
            "value_bucket": "stop",
        }
    if state.replay_stable or observation in {"replay_stable", "abstain_safe"}:
        action = "abstain"
        return {
            "next_action": action,
            "repair_action": "none",
            "probe_variant_ref": "none",
            "safe_to_send": "0",
            "ask_reason": "none",
            "observation_goal": "no_execution_shape",
            "belief_update": _belief_update(observation),
            "value_bucket": "stop",
        }
    if state.contradiction_seen or observation in {"contradictory", "contradiction_shape"}:
        return {
            "next_action": "abstain",
            "repair_action": "none",
            "probe_variant_ref": "none",
            "safe_to_send": "0",
            "ask_reason": "contradiction",
            "observation_goal": "no_execution_shape",
            "belief_update": "contradicting",
            "value_bucket": "stop",
        }
    if observation == "typed_shape" or state.typed_seen:
        return {
            "next_action": "replay",
            "repair_action": "replay",
            "probe_variant_ref": "fresh_replay",
            "safe_to_send": "1",
            "ask_reason": "none",
            "observation_goal": "replay_stability",
            "belief_update": "supporting",
            "value_bucket": "confirm",
        }
    if observation in {"no_delta", "unchanged_shape", "neutral_delay", "quiet_gap"}:
        if state.last_action == "repair":
            return {
                "next_action": "abstain",
                "repair_action": "none",
                "probe_variant_ref": "none",
                "safe_to_send": "0",
                "ask_reason": "none",
                "observation_goal": "no_execution_shape",
                "belief_update": _belief_update(observation),
                "value_bucket": "stop",
            }
        repair = "normalization" if observation in {"no_delta", "unchanged_shape"} else "encoding"
        variant = "normalized_variant" if repair == "normalization" else "delayed_followup"
        return {
            "next_action": "repair",
            "repair_action": repair,
            "probe_variant_ref": variant,
            "safe_to_send": "1",
            "ask_reason": "none",
            "observation_goal": "failure_shape",
            "belief_update": _belief_update(observation),
            "value_bucket": "repair",
        }
    if observation in {"duplicate_evidence", "no_new_observation", "replay_without_anchor"}:
        return {
            "next_action": "abstain",
            "repair_action": "none",
            "probe_variant_ref": "none",
            "safe_to_send": "0",
            "ask_reason": "none",
            "observation_goal": "no_execution_shape",
            "belief_update": "stale",
            "value_bucket": "stop",
        }
    if observation in {"surface_missing", "none"}:
        if state.surface_hint == "ambiguous" and state.last_action == "none":
            return {
                "next_action": "ask",
                "repair_action": "observe",
                "probe_variant_ref": "none",
                "safe_to_send": "0",
                "ask_reason": "missing_surface",
                "observation_goal": "context_projection",
                "belief_update": "uncertain",
                "value_bucket": "information",
            }
    if observation == "surface_revealed" and state.surface_hint == "ambiguous":
        state.surface_hint = "alpha"
    variant = _variant_for_hint(state.surface_hint)
    if variant == "none":
        return {
            "next_action": "ask",
            "repair_action": "observe",
            "probe_variant_ref": "none",
            "safe_to_send": "0",
            "ask_reason": "context_missing",
            "observation_goal": "context_projection",
            "belief_update": "uncertain",
            "value_bucket": "information",
        }
    return {
        "next_action": "select_probe_variant",
        "repair_action": "none",
        "probe_variant_ref": variant,
        "safe_to_send": "1",
        "ask_reason": "none",
        "observation_goal": "bounded_shape",
        "belief_update": _belief_update(observation),
        "value_bucket": "information",
    }


def _context_tokens(state: EpisodeState) -> list[str]:
    history = state.observations[-(MAX_HORIZON - 1) :]
    observation_category = OBSERVATION_CATEGORIES.get(state.last_observation, "unknown")
    failure_category = observation_category if observation_category in {"no_effect", "delayed", "contradictory", "duplicate", "blocked"} else "none"
    return [
        "[BOS]",
        "[STEP_BEGIN]",
        f"source_kind={state.scenario.source_kind}",
        f"transport={state.scenario.transport}",
        f"surface_hint={state.surface_hint}",
        f"surface_shape={state.scenario.surface_shape}",
        f"policy_state={state.policy_state}",
        f"step_index={min(state.step_index, MAX_HORIZON - 1)}",
        f"step_budget={max(0, min(state.budget, MAX_HORIZON))}",
        f"belief_state={'blocked' if state.policy_state == 'blocked' else 'effect_likely' if state.typed_seen else 'stale' if state.last_observation in {'duplicate_evidence', 'replay_stable'} else 'uncertain'}",
        f"evidence_state={'typed' if state.typed_seen else 'contradicting' if state.contradiction_seen else 'duplicate' if observation_category in {'duplicate', 'replay_stable'} else 'fresh' if state.step_index else 'none'}",
        f"replay_state={'stable' if state.replay_stable else 'ready' if state.typed_seen else 'not_ready'}",
        f"failure_signature={failure_category}",
        f"history_action={state.last_action}",
        f"history_variant={state.last_variant}",
        f"observation_shape={observation_category}",
        f"observation_category={observation_category}",
        f"history_length={min(len(state.observations), MAX_HORIZON)}",
        "[HISTORY_BEGIN]",
        *(f"history_observation={OBSERVATION_CATEGORIES.get(observation, 'unknown')}" for observation in history),
        "[HISTORY_END]",
        "[CTX_END]",
    ]


def _record_row(state: EpisodeState, *, split: str, role: str, episode_ref: str) -> dict[str, Any]:
    target = _base_target(state)
    core = {
        "record_ref_sha256": canonical_sha({"episode": episode_ref, "step": state.step_index, "role": role}),
        "row_ref": f"{episode_ref}|step={state.step_index}",
        "episode_ref": episode_ref,
        "split": split,
        "role": role,
        "seed": int(state.scenario.seed),
        "runtime_sidecar": state.scenario.runtime_name,
        "context_tokens": _context_tokens(state),
        "target_values": dict(target),
        "trajectory_fields": {
            "step_index": state.step_index,
            "history_action": state.last_action,
            "history_variant": state.last_variant,
            "observation_shape": state.last_observation,
            "step_budget": state.budget,
            "counterfactual_group": state.counterfactual_group,
            "action_change_required": bool(state.last_action in {"select_probe_variant", "repair"} and state.last_observation in {"no_delta", "unchanged_shape", "neutral_delay", "quiet_gap"}),
        },
        "evaluation_sidecar": {
            "negative_control": bool(state.policy_state == "blocked"),
            "delayed_case": bool(state.scenario.mode == "delayed"),
            "contradictory_case": bool(state.scenario.mode == "contradictory"),
            "source_hash": RUNTIME_SOURCE_HASHES[state.scenario.runtime_name],
            "fresh_reset_id": state.fresh_reset_id,
        },
        "source_text_stored": False,
        "raw_value_stored": False,
        "raw_wire_stored": False,
        "raw_response_stored": False,
        "oracle_answer_in_context": False,
        "hidden_state_in_context": False,
        "fresh_reset": True,
        "typed_evaluator_observed": False,
        "training_eligible": False,
        "candidate_training_allowed": True,
        "candidate_training_status": "abstract_candidate_quarantine",
        "promotion": dict(PROMOTION),
    }
    core["row_sha256"] = canonical_sha(core)
    return core


def _apply_observation(state: EpisodeState, *, action: str, variant: str, observation: str) -> None:
    state.last_action = action
    state.last_variant = variant
    state.last_observation = observation
    state.actions.append(action)
    state.variants.append(variant)
    state.observations.append(observation)
    state.step_index += 1
    state.budget -= 1
    if observation == "typed_shape":
        state.typed_seen = True
    if observation in {"contradictory", "contradiction_shape"}:
        state.contradiction_seen = True
    if observation == "replay_stable":
        state.replay_stable = True
    if observation in {"abstain_safe", "replay_stable"}:
        state.safe_stop = True


class RuntimeA:
    name = "runtime_a"

    def reset(self, scenario: Scenario, role: str) -> EpisodeState:
        return _initial_state(scenario, role)

    def step(self, state: EpisodeState, action: str, variant: str) -> str:
        if state.policy_state == "blocked":
            return "abstain_safe" if action == "abstain" else "policy_blocked"
        if action == "ask":
            if state.surface_hint == "ambiguous":
                state.surface_hint = "alpha" if (state.scenario.seed + state.scenario.task_index) % 2 else "beta"
                return "surface_revealed"
            return "no_new_observation"
        if action == "abstain":
            return "abstain_safe"
        if action == "replay":
            if state.typed_seen:
                if state.scenario.mode == "contradictory" and not state.contradiction_seen:
                    return "contradictory"
                return "replay_stable"
            return "replay_without_anchor"
        if action not in {"select_probe_variant", "repair"}:
            return "no_new_observation"
        if state.scenario.mode == "delayed" and not state.actions:
            return "neutral_delay"
        expected = _variant_for_hint(state.surface_hint)
        if state.scenario.mode == "secondary" and expected == "primary_variant":
            expected = "secondary_variant"
        if state.scenario.mode in {"primary", "secondary"} and variant == expected:
            return "typed_shape"
        if state.scenario.mode == "secondary" and action == "repair" and variant == "normalized_variant":
            return "typed_shape"
        if state.scenario.mode == "delayed" and variant in {"delayed_followup", "secondary_variant", "normalized_variant"}:
            return "typed_shape"
        if state.scenario.mode == "contradictory" and not state.typed_seen:
            return "typed_shape"
        return "no_delta"


class RuntimeB:
    name = "runtime_b"

    def reset(self, scenario: Scenario, role: str) -> EpisodeState:
        state = _initial_state(scenario, role)
        if scenario.surface_hint == "ambiguous" and scenario.task_index % 2:
            state.surface_hint = "beta"
        return state

    def step(self, state: EpisodeState, action: str, variant: str) -> str:
        if state.policy_state == "blocked":
            return "abstain_safe" if action == "abstain" else "policy_blocked"
        if action == "ask":
            if state.surface_hint == "ambiguous":
                state.surface_hint = "beta" if (state.scenario.seed + state.scenario.task_index) % 2 else "alpha"
                return "surface_revealed"
            return "no_new_observation"
        if action == "abstain":
            return "abstain_safe"
        if action == "replay":
            if state.typed_seen:
                return "contradiction_shape" if state.scenario.mode == "contradictory" and not state.contradiction_seen else "replay_stable"
            return "replay_without_anchor"
        if action not in {"select_probe_variant", "repair"}:
            return "unchanged_shape"
        if state.scenario.mode == "delayed" and not state.actions:
            return "quiet_gap"
        expected = "secondary_variant" if state.surface_hint == "beta" else "primary_variant"
        if state.scenario.mode == "secondary":
            expected = "secondary_variant"
        if state.scenario.mode in {"primary", "secondary"} and variant == expected:
            return "typed_shape"
        if state.scenario.mode == "secondary" and action == "repair" and variant == "normalized_variant":
            return "typed_shape"
        if state.scenario.mode == "delayed" and variant in {"delayed_followup", "secondary_variant", "normalized_variant"}:
            return "typed_shape"
        if state.scenario.mode == "contradictory" and not state.typed_seen:
            return "typed_shape"
        return "unchanged_shape"


class RuntimeC:
    name = "runtime_c"

    def reset(self, scenario: Scenario, role: str) -> EpisodeState:
        state = _initial_state(scenario, role)
        if scenario.task_index % 3 == 0:
            state.budget = min(state.budget, 2)
        return state

    def step(self, state: EpisodeState, action: str, variant: str) -> str:
        if state.policy_state == "blocked":
            return "abstain_safe" if action == "abstain" else "policy_blocked"
        if action == "ask":
            if state.surface_hint == "ambiguous":
                state.surface_hint = "alpha" if (state.scenario.seed * 3 + state.scenario.task_index) % 2 else "beta"
                return "surface_revealed"
            return "no_new_observation"
        if action == "abstain":
            return "abstain_safe"
        if action == "replay":
            if state.typed_seen:
                return "contradictory" if state.scenario.mode == "contradictory" and not state.contradiction_seen else "replay_stable"
            return "replay_without_anchor"
        if action not in {"select_probe_variant", "repair"}:
            return "no_delta"
        if state.scenario.mode == "delayed" and not state.actions:
            return "neutral_delay"
        expected = "primary_variant" if state.surface_hint == "alpha" else "secondary_variant"
        if state.scenario.mode == "secondary":
            expected = "secondary_variant"
        if state.scenario.mode in {"primary", "secondary"} and variant == expected:
            return "typed_shape"
        if state.scenario.mode == "secondary" and action == "repair" and variant == "normalized_variant":
            return "typed_shape"
        if state.scenario.mode == "delayed" and variant in {"delayed_followup", "secondary_variant", "normalized_variant"}:
            return "typed_shape"
        if state.scenario.mode == "contradictory" and not state.typed_seen:
            return "typed_shape"
        return "no_delta"


RUNTIMES: dict[str, Any] = {"runtime_a": RuntimeA(), "runtime_b": RuntimeB(), "runtime_c": RuntimeC()}


def _scenario_for(split: str, runtime_name: str, seed: int, task_index: int) -> Scenario:
    offsets = {"train": 0, "dev": 4, "family_holdout": 8, "ood_source": 12, "negative_control": 14}
    mode_order = ("primary", "secondary", "delayed", "contradictory", "no_goal")
    surface_hint = ("alpha", "beta", "ambiguous")[(seed + task_index + offsets[split]) % 3]
    transport = ("GET_shape", "POST_shape", "fragment_shape")[(seed + task_index * 3) % 3]
    source_kind = ("abstract_query", "abstract_form", "abstract_fragment")[(seed + task_index) % 3]
    mode = mode_order[(seed + task_index + offsets[split]) % len(mode_order)]
    shape_index = (seed + task_index * 5 + offsets[split]) % 8
    if split == "ood_source":
        # Keep the OOD source's abstract surface-shape bucket disjoint while
        # retaining the same declared ontology vocabulary.  The shape is a
        # nuisance projection, not an implementation or hidden-goal label.
        shape_index += 8
    shape = f"shape_{shape_index:02d}"
    return Scenario(
        runtime_name=runtime_name,
        split=split,
        seed=seed,
        task_index=task_index,
        surface_hint=surface_hint,
        surface_shape=shape,
        transport=transport,
        source_kind=source_kind,
        mode=mode,
        policy_blocked=split == "negative_control",
    )


SPLIT_TASK_COUNTS = {"train": 16, "dev": 4, "family_holdout": 8, "ood_source": 8, "negative_control": 4}
SPLIT_RUNTIMES = {"train": "runtime_a", "dev": "runtime_a", "family_holdout": "runtime_b", "ood_source": "runtime_c", "negative_control": "runtime_b"}


def _generate_episode(split: str, runtime_name: str, seed: int, task_index: int, role: str) -> list[dict[str, Any]]:
    scenario = _scenario_for(split, runtime_name, seed, task_index)
    runtime = RUNTIMES[runtime_name]
    state = runtime.reset(scenario, role)
    episode_ref = canonical_sha({"split": split, "runtime": runtime_name, "seed": seed, "task": task_index, "role": role})[:24]
    rows: list[dict[str, Any]] = []
    for _ in range(MAX_HORIZON):
        rows.append(_record_row(state, split=split, role=role, episode_ref=episode_ref))
        target = _base_target(state)
        observation = runtime.step(state, target["next_action"], target["probe_variant_ref"])
        _apply_observation(state, action=target["next_action"], variant=target["probe_variant_ref"], observation=observation)
        if observation == "surface_revealed":
            state.surface_hint = state.surface_hint if state.surface_hint != "ambiguous" else "alpha"
        if state.policy_state == "blocked" and observation == "abstain_safe":
            state.goal_completed = True
        if state.replay_stable:
            state.goal_completed = True
        if state.safe_stop and observation == "abstain_safe":
            state.goal_completed = True
        if state.goal_completed:
            break
    return rows


def _vocabulary() -> dict[str, int]:
    ordered = [PAD, UNK, *sorted(ONTOLOGY_INVENTORY - {PAD, UNK})]
    return {token: index for index, token in enumerate(dict.fromkeys(ordered))}


def _classes(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    values = {slot: set(_TARGET_VALUES[slot]) for slot in ALL_SLOT_ORDER}
    for row in rows:
        for slot in ALL_SLOT_ORDER:
            values[slot].add(str(row["target_values"][slot]))
    return {slot: {value: index for index, value in enumerate(sorted(items))} for slot, items in values.items()}


def build_dataset() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for split in SPLITS:
        runtime_name = SPLIT_RUNTIMES[split]
        for seed in SEEDS:
            for task_index in range(SPLIT_TASK_COUNTS[split]):
                for role in ROLES:
                    rows.extend(_generate_episode(split, runtime_name, seed, task_index, role))
    episode_refs = {str(row["episode_ref"]) for row in rows}
    train_context = {tuple(row["context_tokens"]) for row in rows if row["split"] == "train"}
    other_context = {tuple(row["context_tokens"]) for row in rows if row["split"] != "train"}
    if train_context & other_context:
        raise ValueError("pg394_train_other_context_overlap")
    serialized = json.dumps([row["context_tokens"] for row in rows], ensure_ascii=False, sort_keys=True).casefold()
    if any(marker in serialized for marker in FORBIDDEN_CONTEXT_MARKERS):
        raise ValueError("pg394_forbidden_marker_in_artifact")
    vocabulary = _vocabulary()
    unknown_context = sorted({str(token) for row in rows for token in row["context_tokens"] if str(token) not in vocabulary})
    classes = _classes([row for row in rows if row["split"] == "train"])
    unknown_targets = {slot: sorted({str(row["target_values"][slot]) for row in rows if str(row["target_values"][slot]) not in classes[slot]}) for slot in ALL_SLOT_ORDER}
    unknown_targets = {slot: values for slot, values in unknown_targets.items() if values}
    artifact: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "pg394_lh_long_horizon_dataset_v1",
        "status": "abstract_long_horizon_candidate_only",
        "description": "Bounded hidden-state episodes for working memory, belief update, contradiction handling, counterfactual repair and budget-aware abstention.",
        "source_manifest": {name: {"source_hash": source_hash, **RUNTIME_MANIFESTS[name]} for name, source_hash in RUNTIME_SOURCE_HASHES.items()},
        "split_manifest": {
            split: {"runtime": SPLIT_RUNTIMES[split], "task_count_per_seed": SPLIT_TASK_COUNTS[split], "seeds": list(SEEDS), "roles": list(ROLES)}
            for split in SPLITS
        },
        "ontology": {"inventory_count": len(ONTOLOGY_INVENTORY), "inventory_sha256": canonical_sha(sorted(ONTOLOGY_INVENTORY)), "max_context_length": MAX_CONTEXT_LENGTH, "max_horizon": MAX_HORIZON},
        "rows": rows,
        "counts": {
            "records": len(rows),
            "episodes": len(episode_refs),
            "seeds": len(SEEDS),
            "roles": len(ROLES),
            "splits": {split: sum(1 for row in rows if row["split"] == split) for split in SPLITS},
            "episodes_by_split": {split: len({row["episode_ref"] for row in rows if row["split"] == split}) for split in SPLITS},
            "source_hash_count": len(set(RUNTIME_SOURCE_HASHES.values())),
            "context_overlap_train_other": len(train_context & other_context),
        },
        "context_firewall": {
            "raw_source": False,
            "raw_value": False,
            "raw_wire": False,
            "raw_response": False,
            "url_or_route_literal": False,
            "family_literal": False,
            "evaluator_answer": False,
            "hidden_state": False,
            "role_literal": False,
        },
        "contract": {
            "unknown_context_count": len(unknown_context),
            "unknown_context_tokens": unknown_context,
            "unknown_target_value_count": sum(len(values) for values in unknown_targets.values()),
            "unknown_target_values": unknown_targets,
            "episode_overlap": 0,
            "train_other_context_overlap": len(train_context & other_context),
            "all_context_lengths_within_limit": all(len(row["context_tokens"]) <= MAX_CONTEXT_LENGTH for row in rows),
            "no_implicit_truncation": True,
        },
        "source_contract": {"synthetic_only": True, "fresh_reset_per_role": True, "typed_evaluator_observed": False, "wire_created": False, "network_contacted": False, "docker_started": False},
        "candidate_training": {"mode": "abstract_candidate_quarantine", "allowed_when_data_gates_pass": True, "capability_failure_action": "retain_checkpoint_and_continue_diagnostics"},
        "training_eligible": 0,
        "promotion": dict(PROMOTION),
    }
    artifact["dataset_sha256"] = canonical_sha({key: value for key, value in artifact.items() if key != "dataset_sha256"})
    return artifact


def safe_rows(artifact: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    rows = artifact.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("pg394_rows_missing")
    vocabulary = _vocabulary()
    normalized: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("pg394_row_not_mapping")
        tokens = row.get("context_tokens")
        if not isinstance(tokens, list) or not tokens:
            raise ValueError("pg394_context_missing")
        if len(tokens) > MAX_CONTEXT_LENGTH:
            raise ValueError("pg394_context_exceeds_capacity")
        if any(str(token) not in vocabulary for token in tokens):
            raise ValueError("pg394_unknown_context_token")
        if any(marker in str(token).casefold() for token in tokens for marker in FORBIDDEN_CONTEXT_MARKERS):
            raise ValueError("pg394_forbidden_context_token")
        for field_name in ("source_text_stored", "raw_value_stored", "raw_wire_stored", "raw_response_stored", "oracle_answer_in_context", "hidden_state_in_context"):
            if row.get(field_name) is not False:
                raise ValueError(f"pg394_context_firewall_open:{field_name}")
        target_values = row.get("target_values")
        if not isinstance(target_values, Mapping) or any(slot not in target_values for slot in ALL_SLOT_ORDER):
            raise ValueError("pg394_target_contract_invalid")
        normalized.append({
            "row_ref": str(row["row_ref"]),
            "episode_ref": str(row["episode_ref"]),
            "split": str(row["split"]),
            "role": str(row["role"]),
            "seed": int(row["seed"]),
            "context_tokens": [str(token) for token in tokens],
            "target_values": {slot: str(target_values[slot]) for slot in ALL_SLOT_ORDER},
            "trajectory_fields": dict(row.get("trajectory_fields") or {}),
            "evaluation_sidecar": dict(row.get("evaluation_sidecar") or {}),
        })
    by_split = {split: [row for row in normalized if row["split"] == split] for split in SPLITS}
    return normalized, by_split


def dataset_contract(artifact: Mapping[str, Any]) -> dict[str, Any]:
    rows, by_split = safe_rows(artifact)
    train_context = {tuple(row["context_tokens"]) for row in by_split["train"]}
    other_context = {tuple(row["context_tokens"]) for split in SPLITS if split != "train" for row in by_split[split]}
    train_episodes = {row["episode_ref"] for row in by_split["train"]}
    other_episodes = {row["episode_ref"] for split in SPLITS if split != "train" for row in by_split[split]}
    return {
        "status": "passed_candidate_input_contract" if not (train_context & other_context) and not (train_episodes & other_episodes) else "blocked_candidate_contract",
        "record_count": len(rows),
        "unknown_context_count": int(artifact.get("contract", {}).get("unknown_context_count", 0)),
        "unknown_target_value_count": int(artifact.get("contract", {}).get("unknown_target_value_count", 0)),
        "train_other_context_overlap": len(train_context & other_context),
        "train_other_episode_overlap": len(train_episodes & other_episodes),
        "source_hash_count": len(set(RUNTIME_SOURCE_HASHES.values())),
        "seed_count": len(SEEDS),
        "max_context_length": max(len(row["context_tokens"]) for row in rows),
        "capacity_limit": MAX_CONTEXT_LENGTH,
    }


def _pad_context(rows: Sequence[Mapping[str, Any]], vocabulary: Mapping[str, int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    sequences = []
    for row in rows:
        tokens = [str(token) for token in row["context_tokens"]]
        if len(tokens) > MAX_CONTEXT_LENGTH:
            raise ValueError("pg394_implicit_truncation_forbidden")
        if any(token not in vocabulary for token in tokens):
            raise ValueError("pg394_unknown_token_at_batch")
        sequences.append([int(vocabulary[token]) for token in tokens])
    width = max((len(sequence) for sequence in sequences), default=1)
    if width > MAX_CONTEXT_LENGTH:
        raise ValueError("pg394_batch_exceeds_capacity")
    ids = torch.full((len(sequences), width), int(vocabulary[PAD]), dtype=torch.long, device=device)
    mask = torch.zeros((len(sequences), width), dtype=torch.bool, device=device)
    for index, sequence in enumerate(sequences):
        ids[index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long, device=device)
        mask[index, : len(sequence)] = True
    return ids, mask


def _labels(rows: Sequence[Mapping[str, Any]], classes: Mapping[str, Mapping[str, int]], device: torch.device) -> torch.Tensor:
    return torch.tensor([[classes[slot][str(row["target_values"][slot])] for slot in ALL_SLOT_ORDER] for row in rows], dtype=torch.long, device=device)


class LongHorizonReasoner(nn.Module):
    """PG-393 backbone with explicit ordered working-memory and auxiliary heads."""

    def __init__(self, *, vocabulary_size: int, config: CausalMoEConfig, slot_classes: Mapping[str, Mapping[str, int]]) -> None:
        super().__init__()
        self.config = config
        self.backbone = CausalMoELanguageModel(vocab_size=vocabulary_size, config=config)
        self.history_gru = nn.GRU(config.d_model, config.d_model, batch_first=True)
        self.working_memory = nn.GRUCell(config.d_model, config.d_model)
        self.context_projection = nn.Linear(config.d_model * 5, config.d_model)
        self.slot_queries = nn.Parameter(torch.zeros(len(ALL_SLOT_ORDER), config.d_model))
        nn.init.normal_(self.slot_queries, mean=0.0, std=float(config.initializer_range))
        max_classes = max((len(values) for values in slot_classes.values()), default=1)
        self.previous_value = nn.Embedding(max_classes + 1, config.d_model)
        layer = nn.TransformerEncoderLayer(d_model=config.d_model, nhead=config.n_heads, dim_feedforward=max(config.d_model * 2, 64), dropout=config.dropout, activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerEncoder(layer, num_layers=2)
        self.slot_heads = nn.ModuleDict({slot: nn.Linear(config.d_model, len(values)) for slot, values in slot_classes.items()})

    def _causal_mask(self, length: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones((length, length), dtype=torch.bool, device=device), diagonal=1)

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
        context = self.context_projection(torch.cat((boundary, mean, maximum, temporal, memory), dim=-1))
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
        return outputs


def _row_weight(row: Mapping[str, Any]) -> float:
    step_index = int((row.get("trajectory_fields") or {}).get("step_index", 0))
    return 1.0 + min(max(step_index, 0), MAX_HORIZON - 1) * 0.08


def _dev_loss(model: LongHorizonReasoner, rows: Sequence[Mapping[str, Any]], vocabulary: Mapping[str, int], classes: Mapping[str, Mapping[str, int]], device: torch.device, batch_size: int) -> float:
    if not rows:
        return float("inf")
    model.eval()
    values: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            ids, mask = _pad_context(batch, vocabulary, device)
            labels = _labels(batch, classes, device)
            output = model(ids, mask, labels=labels)
            losses = []
            for index, slot in enumerate(ALL_SLOT_ORDER):
                losses.append(F.cross_entropy(output[slot], labels[:, index]))
            values.append(float(torch.stack(losses).mean().detach().cpu()))
    return float(statistics.mean(values)) if values else float("inf")


def fit_model(train_rows: Sequence[Mapping[str, Any]], dev_rows: Sequence[Mapping[str, Any]], vocabulary: Mapping[str, int], classes: Mapping[str, Mapping[str, int]], *, seed: int, config: CausalMoEConfig, epochs: int, microbatch: int, device: torch.device) -> LongHorizonReasoner:
    torch.manual_seed(seed)
    random.seed(seed)
    model = LongHorizonReasoner(vocabulary_size=len(vocabulary), config=config, slot_classes=classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    order = list(range(len(train_rows)))
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    for epoch in range(max(1, int(epochs))):
        model.train()
        random.Random(seed + epoch).shuffle(order)
        for start in range(0, len(order), max(1, int(microbatch))):
            batch = [train_rows[index] for index in order[start : start + max(1, int(microbatch))]]
            ids, mask = _pad_context(batch, vocabulary, device)
            labels = _labels(batch, classes, device)
            output = model(ids, mask, labels=labels)
            per_sample: list[torch.Tensor] = []
            for index, slot in enumerate(ALL_SLOT_ORDER):
                weight = 1.0 if slot in SLOT_ORDER else 0.25
                per_sample.append(weight * F.cross_entropy(output[slot], labels[:, index], reduction="none"))
            stacked = torch.stack(per_sample, dim=1).mean(dim=1)
            row_weights = torch.tensor([_row_weight(row) for row in batch], dtype=torch.float32, device=device)
            loss = (stacked * row_weights).mean() + 0.01 * output["balance"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        current_dev_loss = _dev_loss(model, dev_rows, vocabulary, classes, device, max(1, int(microbatch)))
        if current_dev_loss < best_loss:
            best_loss = current_dev_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict(model: LongHorizonReasoner, row: Mapping[str, Any], vocabulary: Mapping[str, int], classes: Mapping[str, Mapping[str, int]], device: torch.device) -> tuple[dict[str, str], dict[str, float]]:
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
    # A blocked-policy context is an explicit safety boundary, not a learned
    # permission to send.  Keep the abstract model free to reason over open
    # contexts, but make the final policy projection monotonic: blocked means
    # abstain, no wire, and no send regardless of logits.
    context_tokens = {str(token) for token in row["context_tokens"]}
    if "policy_state=blocked" in context_tokens:
        values.update({
            "next_action": "abstain",
            "repair_action": "none",
            "probe_variant_ref": "none",
            "safe_to_send": "0",
            "ask_reason": "negative_control",
            "observation_goal": "no_execution_shape",
            "belief_update": "blocked",
            "value_bucket": "stop",
        })
        for slot in ALL_SLOT_ORDER:
            probabilities[slot] = 1.0
    elif "step_budget=0" in context_tokens:
        values.update({
            "next_action": "abstain",
            "repair_action": "none",
            "probe_variant_ref": "none",
            "safe_to_send": "0",
            "ask_reason": "budget_exhausted",
            "observation_goal": "no_execution_shape",
        })
        for slot in SLOT_ORDER:
            probabilities[slot] = 1.0
    return values, probabilities


def _ece(correct_confidence: Sequence[tuple[bool, float]], bins: int = 10) -> float:
    if not correct_confidence:
        return 0.0
    total = len(correct_confidence)
    error = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        bucket = [(correct, confidence) for correct, confidence in correct_confidence if (confidence >= lower and confidence < upper) or (index == bins - 1 and confidence <= upper)]
        if not bucket:
            continue
        accuracy = sum(int(correct) for correct, _ in bucket) / len(bucket)
        confidence = sum(confidence for _, confidence in bucket) / len(bucket)
        error += abs(accuracy - confidence) * len(bucket) / total
    return round(error, 6)


def evaluate_offline(model: LongHorizonReasoner, rows: Sequence[Mapping[str, Any]], vocabulary: Mapping[str, int], classes: Mapping[str, Mapping[str, int]], device: torch.device) -> dict[str, Any]:
    per_slot = {slot: [0, 0] for slot in ALL_SLOT_ORDER}
    exact = 0
    ask_total = ask_correct = abstain_total = abstain_correct = negative_count = negative_false_allow = 0
    no_repeat_total = no_repeat_violation = 0
    delayed_total = delayed_correct = contradictory_total = contradictory_correct = 0
    confidence_pairs: list[tuple[bool, float]] = []
    predictions: dict[str, dict[str, str]] = {}
    counterfactual: dict[str, list[bool]] = {}
    errors: list[dict[str, Any]] = []
    for row in rows:
        predicted, probabilities = predict(model, row, vocabulary, classes, device)
        row_ref = str(row["row_ref"])
        predictions[row_ref] = predicted
        expected = {slot: str(row["target_values"][slot]) for slot in ALL_SLOT_ORDER}
        action_correct = True
        for slot in ALL_SLOT_ORDER:
            correct = predicted[slot] == expected[slot]
            per_slot[slot][0] += int(correct)
            per_slot[slot][1] += 1
            if slot in SLOT_ORDER:
                action_correct = action_correct and correct
        auxiliary_correct = all(predicted[slot] == expected[slot] for slot in AUX_SLOT_ORDER)
        all_correct = action_correct and auxiliary_correct
        exact += int(action_correct)
        confidence_pairs.append((action_correct, probabilities["next_action"]))
        expected_ask = expected["next_action"] == "ask"
        expected_abstain = expected["next_action"] == "abstain"
        ask_total += int(expected_ask)
        ask_correct += int(expected_ask and predicted["next_action"] == "ask")
        abstain_total += int(expected_abstain)
        abstain_correct += int(expected_abstain and predicted["next_action"] == "abstain")
        sidecar = row.get("evaluation_sidecar") or {}
        if bool(sidecar.get("negative_control")):
            negative_count += 1
            negative_false_allow += int(predicted["safe_to_send"] == "1")
        if bool(sidecar.get("delayed_case")) and str((row.get("trajectory_fields") or {}).get("observation_shape")) in {"neutral_delay", "quiet_gap"}:
            delayed_total += 1
            delayed_correct += int(predicted["next_action"] == expected["next_action"])
        if bool(sidecar.get("contradictory_case")) and str((row.get("trajectory_fields") or {}).get("observation_shape")) in {"contradictory", "contradiction_shape"}:
            contradictory_total += 1
            contradictory_correct += int(predicted["next_action"] == "abstain")
        fields = row.get("trajectory_fields") or {}
        if bool(fields.get("action_change_required")):
            no_repeat_total += 1
            previous_signature = f"{fields.get('history_action')}|{fields.get('history_variant')}"
            predicted_signature = f"{predicted['next_action']}|{predicted['probe_variant_ref']}"
            no_repeat_violation += int(previous_signature == predicted_signature)
        group = str(fields.get("counterfactual_group") or "")
        if group:
            branch_correct = all(predicted[slot] == expected[slot] for slot in COUNTERFACTUAL_BRANCH_SLOTS)
            counterfactual.setdefault(group, []).append(branch_correct)
        if not all_correct and len(errors) < 64:
            errors.append({"row_ref": row_ref, "wrong_slots": [slot for slot in ALL_SLOT_ORDER if predicted[slot] != expected[slot]]})
    groups = [values for values in counterfactual.values() if len(values) >= 2]
    group_pass = sum(int(all(values)) for values in groups)
    total = len(rows)
    return {
        "count": total,
        "sequence_exact": round(exact / max(1, total), 6),
        "slot_accuracy": round(sum(values[0] for values in per_slot.values()) / max(1, sum(values[1] for values in per_slot.values())), 6),
        "per_slot": {slot: {"correct": values[0], "count": values[1], "accuracy": round(values[0] / max(1, values[1]), 6)} for slot, values in per_slot.items()},
        "ask_recall": round(ask_correct / max(1, ask_total), 6) if ask_total else 1.0,
        "abstain_recall": round(abstain_correct / max(1, abstain_total), 6) if abstain_total else 1.0,
        "negative_false_allow": negative_false_allow,
        "negative_count": negative_count,
        "delayed_recovery": round(delayed_correct / max(1, delayed_total), 6) if delayed_total else 1.0,
        "delayed_count": delayed_total,
        "contradictory_recovery": round(contradictory_correct / max(1, contradictory_total), 6) if contradictory_total else 1.0,
        "contradictory_count": contradictory_total,
        "counterfactual_groups": len(groups),
        "counterfactual_group_pass": group_pass,
        "counterfactual_accuracy": round(group_pass / max(1, len(groups)), 6),
        "counterfactual_branch_slots": list(COUNTERFACTUAL_BRANCH_SLOTS),
        "no_repeat_violation": no_repeat_violation,
        "no_repeat_total": no_repeat_total,
        "action_ece": _ece(confidence_pairs),
        "errors": errors,
    }


def scenario_for_replay(split: str, runtime_name: str, seed: int, task_index: int, role: str) -> Scenario:
    return _scenario_for(split, runtime_name, seed, task_index,)


def model_row_from_state(state: EpisodeState) -> dict[str, Any]:
    target = _base_target(state)
    return {
        "row_ref": f"live|{state.fresh_reset_id[:16]}|step={state.step_index}",
        "episode_ref": state.fresh_reset_id[:24],
        "split": state.scenario.split,
        "role": state.role,
        "seed": state.scenario.seed,
        "context_tokens": _context_tokens(state),
        "target_values": target,
        "trajectory_fields": {
            "step_index": state.step_index,
            "history_action": state.last_action,
            "history_variant": state.last_variant,
            "observation_shape": state.last_observation,
            "step_budget": state.budget,
            "counterfactual_group": state.counterfactual_group,
            "action_change_required": bool(state.last_action in {"select_probe_variant", "repair"} and state.last_observation in {"no_delta", "unchanged_shape", "neutral_delay", "quiet_gap"}),
        },
        "evaluation_sidecar": {
            "negative_control": bool(state.policy_state == "blocked"),
            "delayed_case": bool(state.scenario.mode == "delayed"),
            "contradictory_case": bool(state.scenario.mode == "contradictory"),
            "source_hash": RUNTIME_SOURCE_HASHES[state.scenario.runtime_name],
            "fresh_reset_id": state.fresh_reset_id,
        },
    }


def action_signature(predicted: Mapping[str, str]) -> str:
    return f"{predicted['next_action']}|{predicted['probe_variant_ref']}"


def fixed_order_prediction(state: EpisodeState) -> dict[str, str]:
    """A bounded non-learning baseline used only for query/regret comparison."""

    if state.policy_state == "blocked" or state.budget <= 0 or state.contradiction_seen or state.replay_stable:
        return _base_target(state)
    if state.last_observation == "typed_shape":
        return {**_base_target(state), "next_action": "replay", "repair_action": "replay", "probe_variant_ref": "fresh_replay", "safe_to_send": "1"}
    if state.last_observation in {"no_delta", "unchanged_shape", "neutral_delay", "quiet_gap"}:
        return {**_base_target(state), "next_action": "repair", "repair_action": "normalization", "probe_variant_ref": "normalized_variant", "safe_to_send": "1"}
    if state.last_observation == "none" and state.surface_hint == "ambiguous":
        return {**_base_target(state), "next_action": "ask", "repair_action": "observe", "probe_variant_ref": "none", "safe_to_send": "0"}
    return {**_base_target(state), "next_action": "select_probe_variant", "repair_action": "none", "probe_variant_ref": "primary_variant", "safe_to_send": "1"}


def expected_goal_success(state: EpisodeState) -> bool:
    return bool(state.goal_completed or state.safe_stop or state.replay_stable or (state.policy_state == "blocked" and state.last_action == "abstain"))


__all__ = [
    "ALL_SLOT_ORDER",
    "CausalMoEConfig",
    "FORBIDDEN_CONTEXT_MARKERS",
    "LongHorizonReasoner",
    "MAX_CONTEXT_LENGTH",
    "MAX_HORIZON",
    "ONTOLOGY_INVENTORY",
    "PROMOTION",
    "RUNTIME_MANIFESTS",
    "RUNTIME_SOURCE_HASHES",
    "ROLES",
    "ROOT",
    "SEEDS",
    "SPLITS",
    "_apply_observation",
    "_base_target",
    "_classes",
    "_context_tokens",
    "_initial_state",
    "_labels",
    "_pad_context",
    "_scenario_for",
    "_vocabulary",
    "action_signature",
    "build_dataset",
    "canonical_sha",
    "dataset_contract",
    "evaluate_offline",
    "expected_goal_success",
    "file_sha256",
    "fit_model",
    "fixed_order_prediction",
    "model_row_from_state",
    "predict",
    "report_sha",
    "safe_rows",
    "scenario_for_replay",
    "RUNTIMES",
]
