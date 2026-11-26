"""Behavior-only supervision contract for PG-584.

The previous PG-584 annotation contract coupled a verified vulnerable/fixed
behavior to a causal AST/CPG root.  That made a useful behavior receipt
unusable whenever root necessity/sufficiency had not been independently
intervened on.  This module deliberately separates the two masks:

* behavior supervision requires a fresh, two-sided, stable observation;
* root supervision is optional and is never synthesized from a changed line;
* model projection contains only an anonymous effect/verdict target.

This module validates receipts.  It never executes a package and never turns
an advisory, package name, CVE, or source diff into a label.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

from app.behavior_witness_schema import canonical_sha256, forbidden_paths


SCHEMA = "pg584-code-behavior-label-v3"
ANONYMOUS_CONTRACT = "anonymous_logic_behavior_v3"
ALLOWED_STATUS = {"behavior_labeled", "unknown"}
ALLOWED_VERDICTS = {"differential_violation", "unknown"}
ALLOWED_EFFECTS = {
    "state_mutation",
    "path_escape",
    "redirect",
    "prototype_write",
    "resource_exhaustion",
    "output_neutralization",
    "command_boundary",
    "request_confinement",
    "deserialization_boundary",
    "upload_boundary",
    "authenticity_binding",
    "input_validation",
    "other",
    "unknown",
}
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _digest(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX64.fullmatch(value))


def _side_errors(side: Any, role: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(side, Mapping):
        return [f"{role}_side_missing"]
    expected_bucket = "contract_violated" if role == "vulnerable" else "contract_satisfied"
    if side.get("outcome_bucket") != expected_bucket:
        errors.append(f"{role}_outcome_bucket_invalid")
    for key in ("input_digest", "environment_digest", "source_tree_sha256", "evidence_sha256"):
        if not _digest(side.get(key)):
            errors.append(f"{role}_{key}_missing_or_invalid")
    loaded = side.get("loaded_source_hashes")
    if not isinstance(loaded, Mapping) or not loaded:
        errors.append(f"{role}_loaded_source_hashes_missing")
    elif any(not isinstance(path, str) or not path or not _digest(value)
             for path, value in loaded.items()):
        errors.append(f"{role}_loaded_source_hashes_invalid")
    if side.get("replay_stable") is not True:
        errors.append(f"{role}_replay_not_stable")
    if not isinstance(side.get("replay_count"), int) or int(side["replay_count"]) < 3:
        errors.append(f"{role}_replay_count_below_three")
    if side.get("normal_functionality_verified") is not True:
        errors.append(f"{role}_normal_functionality_missing")
    if not isinstance(side.get("observed_effect_bucket"), str) or not side["observed_effect_bucket"]:
        errors.append(f"{role}_effect_observation_missing")
    return errors


def validate_behavior_observation(row: Mapping[str, Any], *, expected_pair_id: str | None = None) -> list[str]:
    """Return deterministic errors for a behavior-only annotation.

    ``unknown`` rows are valid queue entries.  A trainable row needs two
    independently bound sides and a replay contract, but it does *not* need a
    root region.  Any root fields accidentally placed in ``model_target`` are
    rejected so the separation remains auditable.
    """

    errors: list[str] = []
    if not isinstance(row, Mapping):
        return ["annotation_not_object"]
    errors.extend(forbidden_paths(row.get("model_target", {}), "model_target"))
    if row.get("schema") != SCHEMA:
        errors.append("annotation_schema_mismatch")
    pair_id = row.get("pair_id")
    if not isinstance(pair_id, str) or not pair_id:
        errors.append("pair_id_missing")
    elif expected_pair_id is not None and pair_id != expected_pair_id:
        errors.append("pair_id_mismatch")
    if row.get("contract") != ANONYMOUS_CONTRACT:
        errors.append("anonymous_contract_required")
    status = row.get("label_status")
    if status not in ALLOWED_STATUS:
        errors.append("invalid_label_status")
    if row.get("training_eligible") is not (status == "behavior_labeled"):
        errors.append("training_eligibility_mismatch")
    verdict = row.get("pair_verdict")
    if verdict not in ALLOWED_VERDICTS:
        errors.append("invalid_pair_verdict")

    if status == "unknown":
        if verdict != "unknown":
            errors.append("unknown_verdict_required")
        reasons = row.get("reasons")
        if not isinstance(reasons, list) or not reasons or not all(isinstance(item, str) and item for item in reasons):
            errors.append("unknown_reason_required")
        return sorted(set(errors))

    if verdict != "differential_violation":
        errors.append("behavior_pair_must_prove_differential_violation")
    if row.get("effect") not in ALLOWED_EFFECTS - {"unknown"}:
        errors.append("concrete_effect_required")
    if row.get("evidence_tier") != "runtime_two_sided":
        errors.append("runtime_two_sided_evidence_required")

    sides = row.get("sides")
    if not isinstance(sides, Mapping):
        errors.append("paired_sides_missing")
        sides = {}
    errors.extend(_side_errors(sides.get("vulnerable"), "vulnerable"))
    errors.extend(_side_errors(sides.get("fixed"), "fixed"))
    vulnerable = sides.get("vulnerable") if isinstance(sides.get("vulnerable"), Mapping) else {}
    fixed = sides.get("fixed") if isinstance(sides.get("fixed"), Mapping) else {}
    if vulnerable.get("input_digest") != fixed.get("input_digest"):
        errors.append("paired_input_digest_mismatch")
    if vulnerable.get("environment_digest") != fixed.get("environment_digest"):
        errors.append("paired_environment_digest_mismatch")

    evidence = row.get("behavior_evidence")
    if not isinstance(evidence, Mapping):
        errors.append("behavior_evidence_missing")
        evidence = {}
    for key in ("harness_sha256", "container_image_sha256"):
        if not _digest(evidence.get(key)):
            errors.append(f"{key}_missing_or_invalid")
    for key in ("source_hashes_bound", "normal_control_passed", "boundary_differential_passed",
                "no_network", "no_wire", "no_payload"):
        if evidence.get(key) is not True:
            errors.append(f"{key}_required")
    monitors = evidence.get("independent_monitors")
    if not isinstance(monitors, list) or not monitors or not all(isinstance(item, str) and item for item in monitors):
        errors.append("independent_monitor_contract_missing")

    target = row.get("model_target")
    if not isinstance(target, Mapping):
        errors.append("model_target_missing")
    else:
        if set(target) - {"verdict", "effect"}:
            errors.append("model_target_must_be_behavior_only")
        if target.get("verdict") != verdict:
            errors.append("model_target_verdict_mismatch")
        if target.get("effect") != row.get("effect"):
            errors.append("model_target_effect_mismatch")
    if row.get("root_supervision_available") is not False:
        errors.append("root_supervision_must_be_explicitly_absent_or_separate")
    return sorted(set(errors))


def behavior_annotation_is_trainable(row: Mapping[str, Any]) -> bool:
    return bool(row.get("training_eligible") is True and not validate_behavior_observation(row))


def behavior_model_projection(row: Mapping[str, Any]) -> dict[str, Any]:
    """Return only the anonymous behavior target for a future learner."""

    if not behavior_annotation_is_trainable(row):
        raise ValueError("complete_behavior_observation_required")
    target = row["model_target"]
    return {
        "schema": "anonymous-logic-behavior-target-v3",
        "verdict": target["verdict"],
        "effect": target["effect"],
        "root_supervision": False,
    }


__all__ = [
    "ALLOWED_EFFECTS",
    "ANONYMOUS_CONTRACT",
    "SCHEMA",
    "behavior_annotation_is_trainable",
    "behavior_model_projection",
    "canonical_sha256",
    "validate_behavior_observation",
]
