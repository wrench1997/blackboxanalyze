"""Strict code-level behavior witness schema for PG-584.

The learner must not receive a CVE, package name, advisory classification or
changed-line label.  A gold annotation is therefore a paired, source-bound
behavior witness with an anonymous contract verdict and an AST/CPG causal
region.  This module only validates the audit-side contract; it never runs
package code and never manufactures a label from pair metadata.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping


SCHEMA = "pg584-code-behavior-label-v2"
ANONYMOUS_CONTRACT = "anonymous_logic_behavior_v2"
ALLOWED_STATUS = {"behavior_labeled", "unknown"}
ALLOWED_VERDICTS = {"differential_violation", "no_violation_observed", "unknown"}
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
ALLOWED_EVIDENCE_TIERS = {"runtime_two_sided", "abstract_two_sided"}
ALLOWED_NODE_ROLES = {"input", "normalization", "guard", "branch", "sink", "effect", "path_context"}
HEX64 = re.compile(r"^[0-9a-f]{64}$")

# These names are forbidden in the model-facing target.  Pair identifiers are
# allowed only in the audit-side row so that a reviewer can join evidence;
# ``model_projection`` below intentionally omits them.
FORBIDDEN_KEYS = frozenset(
    {
        "raw_source", "raw_response", "raw_response_body", "raw_payload",
        "payload", "payload_text", "request_body", "response_body",
        "credentials", "credential", "password", "cookie", "authorization",
        "access_token", "cve_id", "package", "package_name", "changed_line",
        "changed_lines", "removed_lines", "advisory", "description",
    }
)


def canonical_sha256(value: Any) -> str:
    """Return the stable digest used for bounded evidence receipts."""

    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def forbidden_paths(value: Any, path: str = "") -> list[str]:
    """Find forbidden field names without inspecting source values."""

    found: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = str(key)
            current = f"{path}.{name}" if path else name
            if name.casefold() in FORBIDDEN_KEYS:
                found.append(current)
            found.extend(forbidden_paths(child, current))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(forbidden_paths(child, f"{path}[{index}]"))
    return found


def _digest(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX64.fullmatch(value))


def _side_errors(side: Any, role: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(side, Mapping):
        return [f"{role}_side_missing"]
    if side.get("outcome_bucket") not in {"contract_violated", "contract_satisfied"}:
        errors.append(f"{role}_outcome_bucket_missing")
    for key in ("input_digest", "environment_digest", "evidence_sha256"):
        if not _digest(side.get(key)):
            errors.append(f"{role}_{key}_missing_or_invalid")
    source_hashes = side.get("source_hashes")
    if not isinstance(source_hashes, Mapping) or not source_hashes:
        errors.append(f"{role}_source_hashes_missing")
    elif any(not isinstance(name, str) or not name or not _digest(digest)
             for name, digest in source_hashes.items()):
        errors.append(f"{role}_source_hashes_invalid")
    if side.get("replay_stable") is not True:
        errors.append(f"{role}_replay_not_stable")
    if not isinstance(side.get("replay_count"), int) or int(side["replay_count"]) < 3:
        errors.append(f"{role}_replay_count_below_three")
    channels = side.get("channels")
    if not isinstance(channels, list) or not channels or not all(isinstance(item, str) and item for item in channels):
        errors.append(f"{role}_evidence_channels_missing")
    return errors


def validate_annotation(row: Mapping[str, Any], *, expected_pair_id: str | None = None) -> list[str]:
    """Validate one v2 annotation and return deterministic failure reasons.

    ``unknown`` rows are valid queue entries, but never training eligible.
    ``behavior_labeled`` requires a complete two-sided witness and a causal
    AST/CPG region.  No function in this module infers either result from a
    CVE, package, role name or source diff.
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
    status = row.get("label_status")
    if status not in ALLOWED_STATUS:
        errors.append("invalid_label_status")
    if row.get("contract") != ANONYMOUS_CONTRACT:
        errors.append("anonymous_contract_required")
    if row.get("training_eligible") is not (status == "behavior_labeled"):
        errors.append("training_eligibility_mismatch")
    verdict = row.get("pair_verdict")
    if verdict not in ALLOWED_VERDICTS:
        errors.append("invalid_pair_verdict")

    if status == "unknown":
        reasons = row.get("reasons")
        if not isinstance(reasons, list) or not reasons or not all(isinstance(item, str) and item for item in reasons):
            errors.append("unknown_reason_required")
        if verdict != "unknown":
            errors.append("unknown_verdict_required")
        return sorted(set(errors))

    if verdict != "differential_violation":
        errors.append("behavior_pair_must_prove_differential_violation")
    if row.get("effect") not in ALLOWED_EFFECTS - {"unknown"}:
        errors.append("concrete_effect_required")
    if row.get("evidence_tier") not in ALLOWED_EVIDENCE_TIERS:
        errors.append("two_sided_evidence_tier_required")

    sides = row.get("sides")
    if not isinstance(sides, Mapping):
        errors.append("paired_sides_missing")
        sides = {}
    errors.extend(_side_errors(sides.get("vulnerable"), "vulnerable"))
    errors.extend(_side_errors(sides.get("fixed"), "fixed"))
    vulnerable = sides.get("vulnerable") if isinstance(sides.get("vulnerable"), Mapping) else {}
    fixed = sides.get("fixed") if isinstance(sides.get("fixed"), Mapping) else {}
    if vulnerable.get("outcome_bucket") != "contract_violated":
        errors.append("vulnerable_contract_violation_not_observed")
    if fixed.get("outcome_bucket") != "contract_satisfied":
        errors.append("fixed_contract_satisfaction_not_observed")
    if vulnerable.get("input_digest") != fixed.get("input_digest"):
        errors.append("paired_input_digest_mismatch")
    if vulnerable.get("environment_digest") != fixed.get("environment_digest"):
        errors.append("paired_environment_digest_mismatch")

    root = row.get("root_region")
    if not isinstance(root, Mapping):
        errors.append("causal_root_region_missing")
        root = {}
    if root.get("span_origin") != "ast_cpg_trace":
        errors.append("causal_root_must_be_ast_cpg_trace")
    for role in ("vulnerable", "fixed"):
        region = root.get(role)
        if not isinstance(region, Mapping) or not isinstance(region.get("node_ids"), list) or not region["node_ids"]:
            errors.append(f"{role}_causal_node_ids_missing")
        elif any(not isinstance(node_id, int) or node_id < 0 for node_id in region["node_ids"]):
            errors.append(f"{role}_causal_node_ids_invalid")
    path = root.get("causal_path")
    if not isinstance(path, list) or len(path) < 2:
        errors.append("causal_path_too_short")
    else:
        for index, step in enumerate(path):
            if not isinstance(step, Mapping):
                errors.append(f"causal_path_step_{index}_invalid")
                continue
            if not isinstance(step.get("node_id"), int) or int(step["node_id"]) < 0:
                errors.append(f"causal_path_step_{index}_node_invalid")
            if step.get("role") not in ALLOWED_NODE_ROLES:
                errors.append(f"causal_path_step_{index}_role_invalid")
            if index and not isinstance(step.get("relation"), str):
                errors.append(f"causal_path_step_{index}_relation_missing")

    counterfactual = row.get("counterfactual")
    if not isinstance(counterfactual, Mapping):
        errors.append("counterfactual_witness_missing")
    else:
        if counterfactual.get("root_necessary") is not True:
            errors.append("causal_root_necessity_not_proved")
        if counterfactual.get("root_sufficient") is not True:
            errors.append("causal_root_sufficiency_not_proved")
        if not isinstance(counterfactual.get("method"), str) or not counterfactual["method"]:
            errors.append("counterfactual_method_missing")

    model_target = row.get("model_target")
    if not isinstance(model_target, Mapping):
        errors.append("model_target_missing")
    else:
        if model_target.get("verdict") != verdict:
            errors.append("model_target_verdict_mismatch")
        if model_target.get("effect") != row.get("effect"):
            errors.append("model_target_effect_mismatch")
        masks = model_target.get("root_node_mask")
        if not isinstance(masks, Mapping) or not all(isinstance(masks.get(role), list) and masks.get(role) for role in ("vulnerable", "fixed")):
            errors.append("model_root_mask_missing")
        elif any(any(not isinstance(item, int) or item < 0 for item in masks[role]) for role in ("vulnerable", "fixed")):
            errors.append("model_root_mask_invalid")
    return sorted(set(errors))


def annotation_is_trainable(row: Mapping[str, Any]) -> bool:
    """Return true only for a fully validated v2 annotation."""

    return bool(row.get("training_eligible") is True and not validate_annotation(row))


def model_projection(row: Mapping[str, Any]) -> dict[str, Any]:
    """Expose only anonymous targets to a future learner."""

    if not annotation_is_trainable(row):
        raise ValueError("complete_behavior_annotation_required")
    target = row["model_target"]
    return {
        "schema": "anonymous-logic-target-v2",
        "verdict": target["verdict"],
        "effect": target["effect"],
        "root_node_mask": {
            "vulnerable": list(target["root_node_mask"]["vulnerable"]),
            "fixed": list(target["root_node_mask"]["fixed"]),
        },
        "path_relation_sequence": list(target.get("path_relation_sequence", [])),
    }


__all__ = [
    "ALLOWED_EFFECTS",
    "ANONYMOUS_CONTRACT",
    "SCHEMA",
    "annotation_is_trainable",
    "canonical_sha256",
    "forbidden_paths",
    "model_projection",
    "validate_annotation",
]
