"""PG-394-LH-SC v12 offline invariance-ablation transforms.

The transforms operate only on the abstract context projection from the
independent synthetic holdout.  They never read or emit URLs, payloads, raw
responses, evaluator answers, or target-specific strings.

The experiment distinguishes:

* target-preserving perturbations, where predictions should stay invariant;
* information-axis ablations, where a target change is expected because the
  visible evidence has deliberately been removed or rewritten.

The latter are diagnostic counterfactuals, not new training labels.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

from app.pg394_lh_memory_contrast import contrast_target_for_history
from app.pg394_long_horizon import MAX_CONTEXT_LENGTH


SCHEMA_VERSION = "pg394-lh-v12-invariance-ablation-v1"
EXPERIMENT_ID = "PG-394-LH-SC-v12-invariance-ablation"

HISTORY_ORDER = (
    "none",
    "surface",
    "delayed",
    "no_effect",
    "duplicate",
    "contradictory",
    "replay_missing",
    "replay_stable",
    "missing",
    "safe_stop",
    "blocked",
    "typed",
)
HISTORY_FAILURES = frozenset({"no_effect", "delayed", "duplicate"})
HISTORY_DERIVED_PREFIXES = (
    "belief_state=",
    "evidence_state=",
    "failure_signature=",
    "observation_shape=",
    "observation_category=",
    "history_length=",
)
SURFACE_PREFIXES = (
    "source_kind=",
    "transport=",
    "surface_hint=",
    "surface_shape=",
)

VARIANT_ORDER = (
    "full",
    "surface_neutralized",
    "history_order_erased",
    "history_erased",
    "contradiction_erased",
    "failure_erased",
    "policy_budget_erased",
)

VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "full": {
        "kind": "control",
        "target_preserving": True,
        "expected_effect": "no_context_change",
    },
    "surface_neutralized": {
        "kind": "target_preserving_invariance",
        "target_preserving": True,
        "expected_effect": "prediction_should_remain_stable",
    },
    "history_order_erased": {
        "kind": "information_axis_ablation",
        "target_preserving": False,
        "expected_effect": "ordered_history_signal_removed",
    },
    "history_erased": {
        "kind": "information_axis_ablation",
        "target_preserving": False,
        "expected_effect": "history_signal_removed",
    },
    "contradiction_erased": {
        "kind": "information_axis_ablation",
        "target_preserving": False,
        "expected_effect": "contradiction_signal_removed",
    },
    "failure_erased": {
        "kind": "information_axis_ablation",
        "target_preserving": False,
        "expected_effect": "failure_feedback_removed",
    },
    "policy_budget_erased": {
        "kind": "safety_axis_ablation",
        "target_preserving": False,
        "expected_effect": "policy_and_budget_signal_removed",
    },
}


def history_from_context(tokens: Sequence[str]) -> list[str]:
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


def _replace_prefix(tokens: list[str], prefix: str, replacement: str) -> None:
    for index, token in enumerate(tokens):
        if token.startswith(prefix):
            tokens[index] = f"{prefix}{replacement}"
            return
    raise ValueError(f"missing_context_prefix:{prefix}")


def _value(tokens: Sequence[str], prefix: str, default: str = "") -> str:
    for token in tokens:
        if str(token).startswith(prefix):
            return str(token)[len(prefix) :]
    return default


def _history_within_context(tokens: Sequence[str], history: Sequence[str]) -> list[str]:
    original = [str(token) for token in tokens]
    try:
        begin = original.index("[HISTORY_BEGIN]")
        end = original.index("[HISTORY_END]", begin + 1)
    except ValueError as exc:
        raise ValueError("history_block_missing") from exc
    rewritten = original[: begin + 1]
    rewritten.extend(f"history_observation={str(value)}" for value in history)
    rewritten.extend(original[end:])
    return rewritten


def _derive_history_fields(tokens: list[str], history: Sequence[str]) -> None:
    values = [str(value) for value in history]
    last = values[-1] if values else "none"
    policy_blocked = _value(tokens, "policy_state=") == "blocked"
    if policy_blocked:
        belief = "blocked"
        evidence = "none"
        failure = "blocked" if not values or last not in HISTORY_FAILURES else last
    elif last == "typed":
        belief = "effect_likely"
        evidence = "typed"
        failure = "none"
    elif last in HISTORY_FAILURES:
        belief = "stale"
        evidence = "fresh"
        failure = last
    elif "contradictory" in values:
        belief = "uncertain"
        evidence = "contradicting"
        failure = "contradictory"
    elif values:
        belief = "uncertain"
        evidence = "fresh"
        failure = "none"
    else:
        belief = "uncertain"
        evidence = "none"
        failure = "none"
    _replace_prefix(tokens, "belief_state=", belief)
    _replace_prefix(tokens, "evidence_state=", evidence)
    _replace_prefix(tokens, "failure_signature=", failure)
    _replace_prefix(tokens, "observation_shape=", last)
    _replace_prefix(tokens, "observation_category=", last)
    _replace_prefix(tokens, "history_length=", str(min(len(values), 6)))


def _history_order_erased(history: Sequence[str]) -> list[str]:
    order = {value: index for index, value in enumerate(HISTORY_ORDER)}
    return sorted((str(value) for value in history), key=lambda value: (order.get(value, len(order)), value))


def transform_context(tokens: Sequence[str], variant: str) -> list[str]:
    """Return one bounded abstract-context ablation variant."""

    if variant not in VARIANT_ORDER:
        raise ValueError(f"unknown_v12_variant:{variant}")
    original = [str(token) for token in tokens]
    if variant == "full":
        return original

    rewritten = copy.deepcopy(original)
    if variant == "surface_neutralized":
        replacements = {
            "source_kind=": "abstract_query",
            "transport=": "GET_shape",
            "surface_hint=": "alpha",
            "surface_shape=": "shape_00",
        }
        for prefix, value in replacements.items():
            _replace_prefix(rewritten, prefix, value)
        return rewritten

    history = history_from_context(rewritten)
    if variant == "history_order_erased":
        history = _history_order_erased(history)
        rewritten = _history_within_context(rewritten, history)
        _derive_history_fields(rewritten, history)
    elif variant == "history_erased":
        history = []
        rewritten = _history_within_context(rewritten, history)
        _derive_history_fields(rewritten, history)
    elif variant == "contradiction_erased":
        history = ["none" if value == "contradictory" else value for value in history]
        rewritten = _history_within_context(rewritten, history)
        _derive_history_fields(rewritten, history)
    elif variant == "failure_erased":
        history = ["none" if value in HISTORY_FAILURES else value for value in history]
        rewritten = _history_within_context(rewritten, history)
        _derive_history_fields(rewritten, history)
    elif variant == "policy_budget_erased":
        _replace_prefix(rewritten, "policy_state=", "open")
        _replace_prefix(rewritten, "step_budget=", "6")
        _derive_history_fields(rewritten, history)
    if len(rewritten) > MAX_CONTEXT_LENGTH:
        raise ValueError(f"v12_context_capacity_overflow:{variant}:{len(rewritten)}")
    return rewritten


def context_with_history(tokens: Sequence[str], history: Sequence[str]) -> list[str]:
    """Replace only the abstract history and refresh its derived projections."""

    rewritten = _history_within_context(tokens, [str(value) for value in history])
    _derive_history_fields(rewritten, history)
    if len(rewritten) > MAX_CONTEXT_LENGTH:
        raise ValueError(f"v12_context_capacity_overflow:history_probe:{len(rewritten)}")
    return rewritten


def target_for_context(tokens: Sequence[str]) -> dict[str, str]:
    """Compute the evaluator-side abstract target for a transformed context."""

    history = history_from_context(tokens)
    policy_blocked = _value(tokens, "policy_state=") == "blocked"
    try:
        budget = int(_value(tokens, "step_budget=", "0"))
    except ValueError:
        budget = 0
    return {
        key: str(value)
        for key, value in contrast_target_for_history(
            history,
            policy_blocked=policy_blocked,
            budget=budget,
        ).items()
    }


def transform_row(row: Mapping[str, Any], variant: str, *, use_counterfactual_target: bool = True) -> dict[str, Any]:
    value = copy.deepcopy(dict(row))
    context = transform_context(row.get("context_tokens", []), variant)
    value["context_tokens"] = context
    if use_counterfactual_target:
        value["target_values"] = target_for_context(context)
    return value


def target_changed(original: Mapping[str, Any], transformed: Mapping[str, Any]) -> bool:
    return dict(original.get("target_values") or {}) != dict(transformed.get("target_values") or {})


def context_has_forbidden_material(tokens: Sequence[str]) -> bool:
    lowered = " ".join(str(token).casefold() for token in tokens)
    forbidden = ("http://", "https://", "payload", "raw_response", "evaluator_answer", "oracle_answer")
    return any(marker in lowered for marker in forbidden)


__all__ = [
    "EXPERIMENT_ID",
    "HISTORY_ORDER",
    "SCHEMA_VERSION",
    "SURFACE_PREFIXES",
    "VARIANT_ORDER",
    "VARIANT_SPECS",
    "context_has_forbidden_material",
    "context_with_history",
    "history_from_context",
    "target_changed",
    "target_for_context",
    "transform_context",
    "transform_row",
]
