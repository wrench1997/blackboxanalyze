"""Independent typed effect oracle for the disposable NodeGoat TRAIN cohort."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from typing import Any


ORACLE_SCHEMA = "bba-nodegoat-browser-effect-oracle-v1"
ROLE_EXPECTATIONS = {
    "candidate": {"patch_kind": "none", "effect_expected": True},
    "reference": {"patch_kind": "none", "effect_expected": True},
    "negative_escape": {"patch_kind": "escape_rendered_text", "effect_expected": False},
    "negative_constant": {"patch_kind": "constant_server_value", "effect_expected": False},
}


def _valid_digest(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _canonical_digest(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _source_contract_valid(row: dict[str, Any], expected: dict[str, Any]) -> bool:
    attestation = row.get("source_attestation") or {}
    hashes = attestation.get("source_file_sha256")
    if (not isinstance(hashes, dict) or set(hashes) != {"route", "view"}
            or any(not _valid_digest(value) for value in hashes.values())
            or attestation.get("relevant_source_sha256") != _canonical_digest(hashes)
            or type(row.get("patch_replacements")) is not int
            or row.get("patch_replacements") != (0 if expected["patch_kind"] == "none" else 1)):
        return False
    return True


def _evaluate_row(row: dict[str, Any]) -> dict[str, Any]:
    role = row.get("evaluation_role")
    expected = ROLE_EXPECTATIONS.get(role)
    attestation = row.get("source_attestation") or {}
    observation = row.get("runtime_observation") or {}
    memo_post = row.get("memo_post_receipt") or {}
    if expected is None:
        return {"sample_id": row.get("sample_id"), "status": "incomplete", "reason": "role_not_allowlisted"}
    if (attestation.get("image_digest") != row.get("pinned_image_digest")
            or attestation.get("network_mode") != "none"
            or attestation.get("external_network_contacted") is not False
            or attestation.get("published_port_count") != 0
            or attestation.get("bind_or_volume_mount_count") != 0
            or attestation.get("fresh_container") is not True
            or attestation.get("fresh_browser_profile") is not True
            or attestation.get("auto_remove") is not False
            or not _valid_digest(attestation.get("container_id_sha256"))
            or not _valid_digest(attestation.get("browser_session_sha256"))
            or attestation.get("patch_kind") != expected["patch_kind"]
            or not _source_contract_valid(row, expected)):
        return {"sample_id": row.get("sample_id"), "status": "incomplete", "reason": "isolation_or_source_attestation_invalid"}
    if (memo_post.get("method") != "POST"
            or memo_post.get("route_class") != "same_origin_form_action"
            or memo_post.get("content_type_class") != "form_urlencoded"
            or type(memo_post.get("field_count")) is not int
            or memo_post.get("field_count") not in {1, 2}
            or type(memo_post.get("request_body_length")) is not int
            or not 0 < memo_post.get("request_body_length", 0) <= 4096
            or type(memo_post.get("body_length")) is not int
            or not 0 <= memo_post.get("body_length", -1) <= 2 * 1024 * 1024
            or type(memo_post.get("status")) is not int
            or not 200 <= memo_post.get("status", 0) < 400
            or memo_post.get("body_persisted") is not False
            or type(row.get("memo_post_count")) is not int
            or row.get("memo_post_count") != 1):
        return {"sample_id": row.get("sample_id"), "status": "incomplete", "reason": "post_observation_missing_or_unbounded"}
    if (observation.get("baseline_marker_present") is not False
            or observation.get("navigation_completed") is not True
            or observation.get("unapproved_browser_action_count") != 0
            or observation.get("external_request_succeeded") is not False
            or type(observation.get("marker_execution_observed")) is not bool
            or type(observation.get("probe_script_present")) is not bool
            or type(observation.get("probe_text_visible")) is not bool
            or type(observation.get("memo_panel_count")) is not int
            or observation.get("memo_panel_count", 0) < 1):
        return {"sample_id": row.get("sample_id"), "status": "incomplete", "reason": "browser_effect_observation_invalid"}
    if observation["probe_script_present"] is not expected["effect_expected"]:
        return {"sample_id": row.get("sample_id"), "status": "effect_mismatch", "reason": "rendered_script_surface_did_not_match_control"}
    if observation["marker_execution_observed"] is not expected["effect_expected"]:
        return {"sample_id": row.get("sample_id"), "status": "effect_mismatch", "reason": "typed_effect_did_not_match_preregistered_lane"}
    return {"sample_id": row.get("sample_id"),
        "status": "confirmed_positive" if expected["effect_expected"] else "matched_negative",
        "effect_type": "same_origin_browser_script_execution",
        "fresh_reset": True,
        "confirmation_authority": "independent_playwright_runtime_oracle",
        "model_detection_claim": False}


def evaluate_suite(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive typed results from runtime facts, not row-assigned label fields."""
    if not isinstance(rows, list) or not rows:
        return {"schema": ORACLE_SCHEMA, "status": "incomplete", "reason": "empty_suite", "rows": []}
    evaluated = [_evaluate_row(row) for row in rows]
    by_seed: dict[str, dict[str, str]] = defaultdict(dict)
    source_hashes: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    role_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    containers: list[str] = []
    sessions: list[str] = []
    sample_ids: list[str] = []
    for row, result in zip(rows, evaluated):
        seed = str(row.get("seed"))
        role = str(row.get("evaluation_role"))
        if role not in by_seed[seed]:
            by_seed[seed][role] = result["status"]
        else:
            by_seed[seed][role] = "duplicate_role"
        role_counts[seed][role] += 1
        source_hashes[seed][role] = dict((row.get("source_attestation") or {}).get("source_file_sha256") or {})
        containers.append(str((row.get("source_attestation") or {}).get("container_id_sha256", "")))
        sessions.append(str((row.get("source_attestation") or {}).get("browser_session_sha256", "")))
        sample_ids.append(str(row.get("sample_id", "")))
    expected_roles = set(ROLE_EXPECTATIONS)
    seed_gates = {}
    for seed, role_results in by_seed.items():
        positive_ok = role_results.get("candidate") == "confirmed_positive" and role_results.get("reference") == "confirmed_positive"
        negative_ok = role_results.get("negative_escape") == "matched_negative" and role_results.get("negative_constant") == "matched_negative"
        vulnerable = source_hashes[seed].get("candidate")
        escaped = source_hashes[seed].get("negative_escape")
        constant = source_hashes[seed].get("negative_constant")
        same_vulnerable_source = (vulnerable is not None
            and source_hashes[seed].get("reference") == vulnerable
            and isinstance(escaped, dict) and isinstance(constant, dict)
            and escaped.get("route") == vulnerable.get("route")
            and escaped.get("view") != vulnerable.get("view")
            and constant.get("view") == vulnerable.get("view")
            and constant.get("route") != vulnerable.get("route"))
        complete = (Counter(role_counts[seed]) == Counter({role: 1 for role in expected_roles})
            and set(role_results) == expected_roles)
        seed_gates[seed] = {"positive_reference_pass": positive_ok,
            "hard_negatives_pass": negative_ok, "same_vulnerable_source": same_vulnerable_source,
            "roles_complete": complete,
            "passed": bool(positive_ok and negative_ok and same_vulnerable_source and complete)}
    all_passed = bool(seed_gates) and all(gate["passed"] for gate in seed_gates.values())
    fresh_unique = (len(containers) == len(set(containers))
        and len(sessions) == len(set(sessions))
        and len(sample_ids) == len(set(sample_ids))
        and all(_valid_digest(value) for value in containers + sessions)
        and all(sample_id and sample_id != "None" for sample_id in sample_ids))
    status = "passed_train_effect_gate" if all_passed and fresh_unique and all(row["status"] in {"confirmed_positive", "matched_negative"} for row in evaluated) else "blocked"
    return {"schema": ORACLE_SCHEMA, "status": status,
        "counts": {"rows": len(evaluated),
            "confirmed_positive": sum(row["status"] == "confirmed_positive" for row in evaluated),
            "matched_negative": sum(row["status"] == "matched_negative" for row in evaluated),
            "incomplete_or_mismatch": sum(row["status"] not in {"confirmed_positive", "matched_negative"} for row in evaluated),
            "fresh_unique_targets": fresh_unique},
        "seed_gates": seed_gates, "rows": evaluated,
        "promotion": {"model_training_started": False, "optimizer_steps": 0,
            "eval_accessed": False, "v35_accessed": False,
            "vulnerability_claim_allowed": False}}
