"""Independent oracle contract for a disposable object-scoped prototype lane.

This evaluator consumes only trusted task-bound browser receipts. It does not
dispatch probes, parse model output, or establish a production vulnerability.
The typed effect is deliberately narrower than global ``Object.prototype``
pollution: it requires mutation of the fixture's one local target object's
prototype while the global prototype remains unchanged.
"""
from __future__ import annotations

import ipaddress
import re
import uuid
from typing import Any
from urllib.parse import urlsplit

from .audit_runtime_contract import _signature, digest, verify_signed


PROTOTYPE_EFFECT_SUITE_SCHEMA = "prototype_object_effect_suite_v1"
PROTOTYPE_MATCHED_PROFILE = "prototype_matched_suite_v1"
LANE_COUNTS = {"candidate": 2, "reference": 2, "negative": 2, "ASK": 1}
_LANES = tuple(LANE_COUNTS)
_OBSERVATION_KEYS = frozenset({
    "execution_surface", "browser_context_ref", "page_origin", "page_path",
    "page_ready", "browser_view_generation", "browser_view_visible",
    "source_response_status", "source_response_redirected",
    "browser_source_sha256", "baseline", "form_present", "input_present",
    "mode_selector_present", "form_mode", "submitted", "dialog_count",
    "expected_dialog_matches", "result_text_is_canary", "prototype_baseline",
    "prototype_effect", "blocked_requests", "fresh_browser_context",
    "probe_nonce_sha256",
})
_OPTIONAL_OBSERVATION_KEYS = frozenset({"plan_receipt_sha256"})
# A global prototype change is a real effect for a candidate lane.  It used to be rejected
# outright because every supported lane mutated only the target object; keeping it as its own
# state means the old rule ("an untouched lane reports global_prototype_unchanged is True")
# stays exactly as strict as before.
_GLOBAL_POLLUTION_STATE = "global_prototype_observed"

_EFFECT_KEYS = frozenset({
    "state", "object_prototype_changed", "canary_inherited",
    "canary_own_property", "global_prototype_unchanged",
})
_ATTESTATION_KEYS = frozenset({
    "session_id", "container_id", "image_id", "network", "readonly_root",
    "mounts", "page_sha256", "target_implementation_sha256", "source_sha256",
    "domain_state", "reset_strategy", "fixture_profile",
})
_IDENTITY_HASH_KEYS = ("target_implementation_sha256", "page_sha256", "source_sha256")
_ROLE_TO_LANE = {
    "prototype_submit_candidate": "candidate",
    "prototype_submit_reference": "reference",
    "prototype_submit_hard_negative": "negative",
    "observe_only": "ASK",
}
_ROLE_VARIANTS = {
    "prototype_submit_candidate": "prototype-object-candidate-v1",
    "prototype_submit_reference": "prototype-object-reference-v1",
    "prototype_submit_hard_negative": "prototype-object-repaired-negative-v1",
    "observe_only": "observation-only",
}
_DOCKER_ID = re.compile(r"^sha256:[0-9a-f]{64}$")
_CONTAINER_ID = re.compile(r"^[0-9a-f]{64}$")
_SESSION_ID = re.compile(r"^[0-9a-f]{32}$")


def _sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64 and
        all(char in "0123456789abcdef" for char in value))


def _is_uuid(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return str(uuid.UUID(value)) == value.lower()
    except (ValueError, AttributeError, TypeError):
        return False


def _is_docker_id(value: Any) -> bool:
    return isinstance(value, str) and _DOCKER_ID.fullmatch(value) is not None


def _is_container_id(value: Any) -> bool:
    return isinstance(value, str) and _CONTAINER_ID.fullmatch(value) is not None


def _is_effect(value: Any, *, positive: bool | None) -> bool:
    if not isinstance(value, dict) or set(value) != _EFFECT_KEYS:
        return False
    if positive is None:
        return (value == {
            "state": "not_observed", "object_prototype_changed": None,
            "canary_inherited": None, "canary_own_property": None,
            "global_prototype_unchanged": None,
        })
    if value.get("state") == _GLOBAL_POLLUTION_STATE:
        # Additive: only a candidate/reference lane may claim this, and it must show the
        # canary arriving through the prototype chain rather than as an own property.
        return (positive is True and
            value.get("global_prototype_unchanged") is False and
            value.get("object_prototype_changed") is False and
            value.get("canary_inherited") is True and
            value.get("canary_own_property") is False)
    if value.get("state") != "observed" or type(value.get("global_prototype_unchanged")) is not bool:
        return False
    if value["global_prototype_unchanged"] is not True:
        return False
    expected = positive
    return (value.get("object_prototype_changed") is expected and
        value.get("canary_inherited") is expected and
        value.get("canary_own_property") is False)


def _is_loopback_http(origin: Any) -> bool:
    if not isinstance(origin, str) or len(origin) > 256:
        return False
    try:
        parsed = urlsplit(origin)
        host = parsed.hostname or ""
        loopback = host.casefold() == "localhost" or ipaddress.ip_address(host).is_loopback
        return (parsed.scheme == "http" and loopback and parsed.port is not None and parsed.port > 0 and
            not parsed.username and not parsed.password and not parsed.path and
            not parsed.query and not parsed.fragment)
    except (ValueError, TypeError):
        return False


def _trusted_rows(rows: Any, lane: str, *, expected: int | None = None
        ) -> list[dict[str, Any]] | None:
    # `expected` lets a caller grade a smaller, explicitly-reviewed shape (the single-observation
    # range uses one row).  Every other check below is unchanged, so nothing about trust is relaxed.
    if not isinstance(rows, list) or len(rows) != (LANE_COUNTS[lane] if expected is None else expected):
        return None
    result = []
    for receipt in rows:
        if not verify_signed(receipt, "adapter_execution"):
            return None
        body = receipt.get("body")
        if not isinstance(body, dict) or set(body) != {
                "kind", "task_id", "action_id", "spec_sha256", "preflight_sha256",
                "session_id", "target_attestation", "observation"}:
            return None
        attestation = body.get("target_attestation")
        observation = body.get("observation")
        observation_keys=(set(observation) if isinstance(observation,dict) else set())
        if (body.get("kind") != "adapter_execution" or
                not _is_uuid(body.get("task_id")) or not _is_uuid(body.get("action_id")) or
                not _sha256(body.get("spec_sha256")) or not _sha256(body.get("preflight_sha256")) or
                not isinstance(attestation, dict) or set(attestation) != _ATTESTATION_KEYS or
                not isinstance(observation, dict) or frozenset(observation_keys) not in {
                    _OBSERVATION_KEYS,_OBSERVATION_KEYS|_OPTIONAL_OBSERVATION_KEYS} or
                ("plan_receipt_sha256" in observation and
                    not _sha256(observation.get("plan_receipt_sha256")))):
            return None
        result.append(body)
    return result


def _task_action_lanes(store: Any, task_id: str):
    """Derive lanes from the persisted task/action/event ledger, never caller labels."""
    task = store.get(task_id)
    if not isinstance(task, dict):
        return None
    config = task.get("config")
    if (not isinstance(config, dict) or
            task.get("status") not in {"discovering", "analyzing", "validating"} or
            not _is_loopback_http(task.get("target_origin")) or
            config.get("execution_purpose") != "disposable_evaluator_only" or
            config.get("network_execution_enabled") is not True or
            config.get("model_authorized_probe") is not False):
        return None
    actions = store.action_list(task_id)
    if not isinstance(actions, list) or len(actions) != sum(LANE_COUNTS.values()):
        return None
    action_by_id = {row.get("id"): row for row in actions if isinstance(row, dict)}
    if len(action_by_id) != len(actions) or None in action_by_id:
        return None
    lanes = {lane: [] for lane in _LANES}
    plan_bound_actions = []
    for action in actions:
        spec = action.get("spec")
        role = spec.get("role_ref") if isinstance(spec, dict) else None
        lane = _ROLE_TO_LANE.get(role)
        expected_keys = {"adapter_ref", "target_origin", "role_ref", "input_hash", "effect_class"}
        has_plan_binding=isinstance(spec,dict) and "plan_receipt_sha256" in spec
        if (lane is None or action.get("task_id") != task_id or
                action.get("status") != "observed" or not isinstance(spec, dict) or
                frozenset(spec) not in {frozenset(expected_keys),
                    frozenset(expected_keys | {"plan_receipt_sha256"})} or
                spec.get("adapter_ref") != "local-prototype-canary-v1" or
                spec.get("target_origin") != task.get("target_origin") or
                spec.get("input_hash") != digest({"variant": _ROLE_VARIANTS[role]}) or
                spec.get("effect_class") != "readonly" or
                action.get("spec_sha256") != digest(spec)):
            return None
        if has_plan_binding:
            if (role != "prototype_submit_candidate" or
                    not _sha256(spec.get("plan_receipt_sha256"))):
                return None
            plan_bound_actions.append((action.get("id"), spec["plan_receipt_sha256"]))
        lanes[lane].append(action)
    if any(len(lanes[lane]) != LANE_COUNTS[lane] for lane in _LANES):
        return None

    receipts_by_id = {}
    events = store.event_list(task_id, limit=500)
    if not isinstance(events, list):
        return None
    observed_action_order = []
    for event in events:
        if not isinstance(event, dict) or event.get("type") != "action_observed":
            continue
        payload = event.get("payload")
        action_id = payload.get("action_id") if isinstance(payload, dict) else None
        if action_id not in action_by_id or action_id in receipts_by_id:
            return None
        signed = payload.get("signed_receipt")
        body = payload.get("receipt")
        action = action_by_id[action_id]
        attestation = body.get("target_attestation") if isinstance(body, dict) else None
        observation = body.get("observation") if isinstance(body, dict) else None
        if (not verify_signed(signed, "adapter_execution") or
                not isinstance(body, dict) or signed.get("body") != body or
                payload.get("evidence_sha256") != digest(body) or
                body.get("task_id") != task_id or body.get("action_id") != action_id or
                body.get("spec_sha256") != action.get("spec_sha256") or
                not isinstance(attestation, dict) or not isinstance(observation, dict) or
                body.get("session_id") != attestation.get("session_id") or
                observation.get("plan_receipt_sha256") !=
                    action.get("spec",{}).get("plan_receipt_sha256")):
            return None
        receipts_by_id[action_id] = signed
        observed_action_order.append(action_id)
    if set(receipts_by_id) != set(action_by_id):
        return None
    expected_roles = [
        "prototype_submit_candidate", "prototype_submit_hard_negative",
        "prototype_submit_candidate", "prototype_submit_reference",
        "prototype_submit_reference", "prototype_submit_hard_negative", "observe_only",
    ]
    if [action_by_id[action_id]["spec"]["role_ref"] for action_id in observed_action_order] != expected_roles:
        return None
    abstract_events=[event for event in events if event.get("type")=="abstract_plan"]
    if abstract_events:
        # The first BrowserView candidate is selected by the persisted abstract
        # plan. Preserve that binding in the oracle without treating it as a
        # finding or an execution grant.
        if len(abstract_events)!=1 or len(plan_bound_actions)!=1:
            return None
        first_action_id=observed_action_order[0]
        bound_action_id,plan_sha256=plan_bound_actions[0]
        if bound_action_id!=first_action_id:
            return None
        from .audit_task_store import _abstract_receipt_event_body
        from .audit_strategy_registry import PROTOTYPE_OBJECT_EFFECT,validate_strategy_ref_binding
        payload=abstract_events[0].get("payload")
        plan_body=_abstract_receipt_event_body(payload)
        signed_plan={"body":plan_body,"signature":payload.get("_receipt_signature")
            if isinstance(payload,dict) else None}
        plan=plan_body.get("plan") if isinstance(plan_body,dict) else None
        strategies=[dict(PROTOTYPE_OBJECT_EFFECT)]
        persisted_binding=config.get("abstract_plan_binding")
        if (not isinstance(payload,dict) or
                payload.get("_receipt_signature_scope")!="process_local_ingest_only" or
                payload.get("_receipt_body_sha256")!=digest(plan_body) or
                not verify_signed(signed_plan,"abstract_planner") or
                plan_body.get("task_id")!=task_id or plan_body.get("execution_authorized") is not False or
                plan_body.get("plan_sha256")!=digest(plan) or
                not isinstance(plan,dict) or plan.get("action") not in {"ASSEMBLE","REPAIR"} or
                plan.get("rule_ir")!=dict(PROTOTYPE_OBJECT_EFFECT) or
                plan_body.get("available_strategies")!=strategies or
                plan_body.get("available_strategies_sha256")!=digest(strategies) or
                not isinstance(persisted_binding,dict) or
                persisted_binding.get("revision")!=plan_body.get("revision",0)+1 or
                persisted_binding.get("model_receipt_hashes")!=plan_body.get("model_receipt_hashes") or
                plan_sha256!=digest(plan_body) or
                not validate_strategy_ref_binding(plan_body)):
            return None
    elif plan_bound_actions:
        return None
    return task, {lane: [receipts_by_id[action["id"]] for action in lanes[lane]]
        for lane in _LANES}


def _lane_effects(rows: list[dict[str, Any]], lane: str, task_origin: str) -> bool:
    for body in rows:
        observation = body["observation"]
        submitted = lane != "ASK"
        if (observation.get("execution_surface") != "electron_visible_browserview" or
                not isinstance(observation.get("browser_context_ref"), str) or
                observation.get("page_origin") != task_origin or
                observation.get("page_path") != "/" or observation.get("page_ready") is not True or
                type(observation.get("browser_view_generation")) is not int or
                observation.get("browser_view_generation") < 1 or
                observation.get("browser_view_visible") is not True or
                type(observation.get("source_response_status")) is not int or
                observation.get("source_response_status") != 200 or
                observation.get("source_response_redirected") is not False or
                observation.get("submitted") is not submitted or
                observation.get("dialog_count") != 0 or
                observation.get("expected_dialog_matches") != 0 or
                observation.get("result_text_is_canary") is not False or
                observation.get("form_mode") != ("unsafe" if lane in {"candidate", "reference"} else
                    "safe" if lane == "negative" else "not_observed") or
                observation.get("fresh_browser_context") is not True or
                observation.get("blocked_requests") != 0 or
                observation.get("form_present") is not True or
                observation.get("input_present") is not True or
                observation.get("mode_selector_present") is not True or
                not _sha256(observation.get("browser_source_sha256")) or
                not _sha256(observation.get("probe_nonce_sha256"))):
            return False
        baseline = observation.get("baseline")
        if (not isinstance(baseline, dict) or set(baseline) != {"result_empty", "dialogs"} or
                baseline.get("result_empty") is not True or
                type(baseline.get("dialogs")) is not int or baseline["dialogs"] != 0 or
                type(observation.get("blocked_requests")) is not int):
            return False
        if not _is_effect(observation.get("prototype_baseline"), positive=False):
            return False
        expected = True if lane in {"candidate", "reference"} else False if lane == "negative" else None
        if not _is_effect(observation.get("prototype_effect"), positive=expected):
            return False
    return True


def evaluate_prototype_matched_suite(store: Any, task_id: str) -> dict[str, Any]:
    """Grade persisted prototype receipts bound to the actual local task ledger."""
    bound = _task_action_lanes(store, task_id)
    if bound is None:
        return {"status": "incomplete", "effect_gate": "blocked",
            "reason": "task_or_persisted_action_binding_invalid",
            "model_detection_claim": False}
    task, raw_lanes = bound
    lanes = {lane: _trusted_rows(raw_lanes[lane], lane) for lane in _LANES}
    if any(rows is None for rows in lanes.values()):
        return {"status": "incomplete", "effect_gate": "blocked",
            "reason": "untrusted_or_incomplete_role_receipts",
            "model_detection_claim": False}

    all_rows = [body for lane in _LANES for body in lanes[lane]]
    task_ids = [body.get("task_id") for body in all_rows]
    action_ids = [body.get("action_id") for body in all_rows]
    session_ids = [body.get("session_id") for body in all_rows]
    attestations = [body["target_attestation"] for body in all_rows]
    observations = [body["observation"] for body in all_rows]
    containers = [att.get("container_id") for att in attestations]
    image_ids = [att.get("image_id") for att in attestations]
    nonces = [obs.get("probe_nonce_sha256") for obs in observations]
    immutable_identities = [tuple(att.get(key) for key in _IDENTITY_HASH_KEYS)
        for att in attestations]

    fresh = (all(value == task_id for value in task_ids) and
        len(set(task_ids)) == 1 and
        all(isinstance(value, str) and value for value in action_ids) and
        len(set(action_ids)) == len(action_ids) and
        all(isinstance(value, str) and _SESSION_ID.fullmatch(value) is not None for value in session_ids) and
        len(set(session_ids)) == len(session_ids) and
        all(_is_container_id(value) for value in containers) and
        len(set(containers)) == len(containers) and
        all(_is_docker_id(value) for value in image_ids) and len(set(image_ids)) == 1 and
        all(_sha256(value) for value in nonces) and len(set(nonces)) == len(nonces) and
        all(all(_sha256(att.get(key)) for key in _IDENTITY_HASH_KEYS) for att in attestations) and
        len(set(immutable_identities)) == 1 and
        all(att.get("fixture_profile") == PROTOTYPE_MATCHED_PROFILE and
            att.get("network") == "none" and att.get("readonly_root") is True and
            att.get("mounts") == [] and
            att.get("domain_state") == "fresh_stateless_process" and
            att.get("reset_strategy") == "new_container_and_browser_context_per_role" and
            _is_docker_id(att.get("image_id")) and
            att.get("session_id") == session_id and
            obs.get("browser_source_sha256") == att.get("source_sha256")
            for att, obs, session_id in zip(attestations, observations, session_ids)))
    browser_contexts = [obs.get("browser_context_ref") for obs in observations]
    browser_generations = [obs.get("browser_view_generation") for obs in observations]
    visible_contexts_valid = (
        all(isinstance(value, str) and _is_uuid(value) for value in browser_contexts) and
        all(type(value) is int and value >= 1 for value in browser_generations) and
        len(set(browser_contexts)) == len(browser_contexts) and
        len(set(browser_generations)) == len(browser_generations))
    lane_valid = (visible_contexts_valid and
        all(_lane_effects(lanes[lane], lane, task["target_origin"]) for lane in _LANES))
    if not fresh or not lane_valid:
        return {"status": "incomplete", "effect_gate": "blocked",
            "reason": "fresh_reset_or_typed_effect_contract_failed",
            "fresh_reset": bool(fresh), "model_detection_claim": False}

    evidence = {lane: [digest(body) for body in lanes[lane]] for lane in _LANES}
    case_action_ids = {lane: [body["action_id"] for body in lanes[lane]] for lane in _LANES}
    body = {
        "kind": "oracle_verdict",
        "oracle_suite_schema": PROTOTYPE_EFFECT_SUITE_SCHEMA,
        "task_ids": [task_id],
        "status": "confirmed_positive",
        "effect_gate": "passed",
        "case_statuses": {
            "candidate": "confirmed_positive",
            "reference": "confirmed_positive",
            "negative": "matched_negative",
            "ASK": "not_evaluated",
        },
        "case_evidence_sha256": evidence,
        "case_action_ids": case_action_ids,
        "evidence_sha256": [value for lane in _LANES for value in evidence[lane]],
        "effect_type": "prototype_mutation_object_scoped",
        "fresh_reset": True,
        "matched_negative_violation_count": 0,
        "fixture_profile": PROTOTYPE_MATCHED_PROFILE,
        "effect_scope": "fixture_target_object_prototype_only",
        "global_object_prototype_changed": False,
        "confirmation_authority": "independent_browser_oracle",
        "purpose": "disposable_evaluator_only",
        "model_detection_claim": False,
        "accuracy_evaluated": False,
    }
    return {**body, "verification_receipt": {"body": body, "signature": _signature(body)}}


def evaluate_single_observation(store: Any, task_id: str) -> dict[str, Any]:
    """Grade exactly one persisted observation, for ranges that run a single candidate.

    This is deliberately narrower than the matched suite and can never confirm a vulnerability:

    * it requires the task to be a disposable-evaluator task on a loopback target;
    * it requires exactly one persisted action, already `observed`;
    * it re-validates that receipt with the same `_trusted_rows` rules the suite uses (signature,
      key sets, attestation shape) instead of trusting anything the caller passes;
    * it requires the typed effect to be a *global* prototype pollution (`_is_effect(..., True)`);
    * it emits `status: candidate` with **no** `oracle_suite_schema`, so `record_oracle_result` maps
      it to `candidate` / `matched_control_suite_required` and no confirmation can be derived.
    """
    def incomplete(reason: str) -> dict[str, Any]:
        return {"status": "incomplete", "effect_gate": "blocked", "reason": reason,
            "model_detection_claim": False}

    task = store.get(task_id)
    if not isinstance(task, dict):
        return incomplete("task_or_persisted_action_binding_invalid")
    config = task.get("config")
    if (not isinstance(config, dict) or
            config.get("execution_purpose") != "disposable_evaluator_only" or
            config.get("network_execution_enabled") is not True or
            config.get("model_authorized_probe") is not False or
            not _is_loopback_http(task.get("target_origin"))):
        return incomplete("task_scope_invalid")
    actions = store.action_list(task_id)
    if not isinstance(actions, list) or len(actions) != 1:
        return incomplete("single_observation_required")
    action = actions[0]
    if not isinstance(action, dict) or action.get("status") != "observed":
        return incomplete("observed_action_required")
    action_id = action.get("id")

    observed = []
    for event in store.event_list(task_id, limit=400):
        if not isinstance(event, dict) or event.get("type") != "action_observed":
            continue
        payload = event.get("payload")
        if isinstance(payload, dict) and payload.get("action_id") == action_id:
            observed.append(payload)
    if len(observed) != 1:
        return incomplete("single_observed_receipt_required")
    # The ledger keeps the receipt body and the signed envelope separately; trust is decided on the
    # envelope, exactly like the matched suite does.
    receipt = observed[0].get("signed_receipt") or observed[0].get("receipt")
    rows = _trusted_rows([receipt], "candidate", expected=1)
    if rows is None:
        return incomplete("untrusted_observation_receipt")
    body = rows[0]
    attestation = body["target_attestation"]
    observation = body["observation"]
    if (body.get("task_id") != task_id or
            attestation.get("fixture_profile") not in {PROTOTYPE_MATCHED_PROFILE, "cve_range_lodash_v1"} or
            attestation.get("network") != "none" or attestation.get("readonly_root") is not True or
            attestation.get("mounts") != [] or
            attestation.get("domain_state") != "fresh_stateless_process" or
            observation.get("execution_surface") != "electron_visible_browserview" or
            type(observation.get("browser_view_generation")) is not int or
            observation.get("browser_view_generation") < 1 or
            observation.get("browser_view_visible") is not True or
            observation.get("browser_source_sha256") != attestation.get("source_sha256")):
        return incomplete("range_attestation_or_surface_invalid")
    if not _is_effect(observation.get("prototype_effect"), positive=True):
        return incomplete("typed_global_prototype_effect_required")

    evidence = [digest(body)]
    verdict = {
        "kind": "oracle_verdict",
        "task_ids": [task_id],
        "status": "candidate",
        "effect_gate": "candidate_only",
        "case_statuses": {"candidate": "observed"},
        "case_evidence_sha256": {"candidate": evidence},
        "case_action_ids": {"candidate": [action_id]},
        "evidence_sha256": evidence,
        "effect_type": "prototype_mutation_global_object_prototype",
        "fresh_reset": True,
        "fixture_profile": attestation.get("fixture_profile"),
        "effect_scope": "shared_object_prototype_reachable_from_page",
        "confirmation_authority": "independent_browser_oracle",
        "purpose": "disposable_evaluator_only",
        "model_detection_claim": False,
        "accuracy_evaluated": False,
        "matched_control_suite_required": True,
    }
    return {**verdict, "verification_receipt": {"body": verdict, "signature": _signature(verdict)}}


__all__ = ["PROTOTYPE_EFFECT_SUITE_SCHEMA", "PROTOTYPE_MATCHED_PROFILE",
    "evaluate_single_observation",
    "LANE_COUNTS", "evaluate_prototype_matched_suite"]
