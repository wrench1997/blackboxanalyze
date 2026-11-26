from copy import deepcopy
import hashlib
import time
import uuid

from app.audit_prototype_effect_oracle import evaluate_prototype_matched_suite
from app.audit_runtime_contract import _signature, digest, verify_signed
from app.audit_strategy_registry import PROTOTYPE_OBJECT_EFFECT, strategy_refs_for


ORIGIN = "http://127.0.0.1:18761"
ROLE_VARIANTS = {
    "prototype_submit_candidate": "prototype-object-candidate-v1",
    "prototype_submit_reference": "prototype-object-reference-v1",
    "prototype_submit_hard_negative": "prototype-object-repaired-negative-v1",
    "observe_only": "observation-only",
}


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _effect(*, positive):
    return {
        "state": "observed",
        "object_prototype_changed": positive,
        "canary_inherited": positive,
        "canary_own_property": False,
        "global_prototype_unchanged": True,
    }


def _not_observed():
    return {
        "state": "not_observed",
        "object_prototype_changed": None,
        "canary_inherited": None,
        "canary_own_property": None,
        "global_prototype_unchanged": None,
    }


class PersistedTaskStore:
    def __init__(self, task, actions, events):
        self.task = task
        self.actions = actions
        self.events = events

    def get(self, task_id):
        assert task_id == self.task["id"]
        return self.task

    def action_list(self, task_id):
        assert task_id == self.task["id"]
        return self.actions

    def event_list(self, task_id, *, limit=500):
        assert task_id == self.task["id"]
        assert limit == 500
        return self.events


def _suite(*, negative_violation=False, ask_submitted=False, duplicate_container=False,
           source_mismatch=False, raw_observation=False, wrong_role=False,
           malformed_generation=False, unsupported_plan_hash=False,
           invalid_preflight_hash=False, image_mismatch=False):
    task_id = str(uuid.uuid4())
    source = _sha("prototype-fixture-script")
    actions, events = [], []
    flat = [
        "prototype_submit_candidate", "prototype_submit_hard_negative",
        "prototype_submit_candidate", "prototype_submit_reference",
        "prototype_submit_reference", "prototype_submit_hard_negative", "observe_only",
    ]
    for index, role in enumerate(flat, 1):
        is_ask = role == "observe_only"
        submitted = not is_ask or ask_submitted
        positive = role in {"prototype_submit_candidate", "prototype_submit_reference"} or (
            role == "prototype_submit_hard_negative" and negative_violation)
        observation = {
            "execution_surface": "electron_visible_browserview",
            "browser_context_ref": str(uuid.uuid4()),
            "page_origin": ORIGIN,
            "page_path": "/",
            "page_ready": True,
            "browser_view_generation": [index] if malformed_generation and index == 1 else index,
            "browser_view_visible": True,
            "source_response_status": 200,
            "source_response_redirected": False,
            "browser_source_sha256": source,
            "baseline": {"result_empty": True, "dialogs": 0},
            "form_present": True,
            "input_present": True,
            "mode_selector_present": True,
            "form_mode": "not_observed" if is_ask else
                "safe" if role == "prototype_submit_hard_negative" else "unsafe",
            "submitted": submitted,
            "dialog_count": 0,
            "expected_dialog_matches": 0,
            "result_text_is_canary": False,
            "prototype_baseline": _effect(positive=False),
            "prototype_effect": _effect(positive=positive) if submitted else _not_observed(),
            "blocked_requests": 0,
            "fresh_browser_context": True,
            "probe_nonce_sha256": _sha(f"nonce-{index}"),
        }
        action_id = str(uuid.uuid4())
        spec = {
            "adapter_ref": "local-prototype-canary-v1",
            "target_origin": ORIGIN,
            "role_ref": role,
            "input_hash": digest({"variant": ROLE_VARIANTS[role]}),
            "effect_class": "readonly",
        }
        if raw_observation and index == 1:
            observation["payload"] = "must-not-be-persisted"
        if unsupported_plan_hash and index == 1:
            observation["plan_receipt_sha256"] = _sha("not-a-plan-receipt")
        if wrong_role and index == 1:
            spec["role_ref"] = "prototype_submit_reference"
            spec["input_hash"] = digest({"variant": ROLE_VARIANTS[spec["role_ref"]]})

        source_for_target = _sha("different-script") if source_mismatch and index == 1 else source
        attestation = {
            "session_id": f"{index:032x}",
            "container_id": f"{1 if duplicate_container else index:064x}",
            "image_id": "sha256:" + ("c" if image_mismatch and index == 1 else "a") * 64,
            "network": "none",
            "readonly_root": True,
            "mounts": [],
            "page_sha256": _sha("page"),
            "target_implementation_sha256": _sha("implementation"),
            "source_sha256": source_for_target,
            "domain_state": "fresh_stateless_process",
            "reset_strategy": "new_container_and_browser_context_per_role",
            "fixture_profile": "prototype_matched_suite_v1",
        }
        body = {
            "kind": "adapter_execution",
            "task_id": task_id,
            "action_id": action_id,
            "spec_sha256": digest(spec),
            "preflight_sha256": "invalid" if invalid_preflight_hash and index == 1 else _sha(f"preflight-{index}"),
            "session_id": attestation["session_id"],
            "target_attestation": attestation,
            "observation": observation,
        }
        signed = {"body": body, "signature": _signature(body)}
        actions.append({
            "id": action_id,
            "task_id": task_id,
            "spec": spec,
            "spec_sha256": digest(spec),
            "status": "observed",
        })
        events.append({"type": "action_observed", "payload": {
            "action_id": action_id,
            "evidence_sha256": digest(body),
            "receipt": body,
            "signed_receipt": signed,
        }})

    if duplicate_container:
        for index, event in enumerate(events):
            if index == 1:
                body = event["payload"]["receipt"]
                body["target_attestation"]["container_id"] = events[0]["payload"]["receipt"]["target_attestation"]["container_id"]
                signed = {"body": body, "signature": _signature(body)}
                event["payload"]["signed_receipt"] = signed
                event["payload"]["evidence_sha256"] = digest(body)

    store = PersistedTaskStore({
        "id": task_id,
        "target_origin": ORIGIN,
        "status": "validating",
        "config": {
            "execution_purpose": "disposable_evaluator_only",
            "network_execution_enabled": True,
            "model_authorized_probe": False,
        },
    }, actions, events)
    return store


def _bind_initial_candidate_plan(store, *, wrong_plan_hash=False):
    strategies=[dict(PROTOTYPE_OBJECT_EFFECT)]
    input_sha=_sha('abstract-input')
    capture_sha=_sha('visible-capture')
    refs=strategy_refs_for(store.task['id'],3,input_sha,strategies,capture_sha,
        'prototype_matched_suite_v1')
    plan={'action':'ASSEMBLE','ask_fields':[],'hypothesis_refs':['property_merge_flow'],
        'rule_ir':dict(PROTOTYPE_OBJECT_EFFECT)}
    body={'kind':'abstract_planner','task_id':store.task['id'],'revision':3,
        'expires_at':time.time()+120,'input_sha256':input_sha,'capture_receipt_sha256':capture_sha,
        'fixture_profile':'prototype_matched_suite_v1','missing_axes':[],
        'model_receipt_hashes':[_sha('model-a'),_sha('model-b')],
        'plan':plan,'plan_sha256':digest(plan),'execution_authorized':False,
        'available_strategies':strategies,'available_strategies_sha256':digest(strategies),
        'available_strategy_refs':refs,'available_strategy_refs_sha256':digest(refs),
        'selected_strategy_ref':refs[0]}
    signed={'body':body,'signature':_signature(body)}
    event_payload={**body,'_receipt_signature':signed['signature'],
        '_receipt_signature_scope':'process_local_ingest_only',
        '_receipt_body_sha256':digest(body)}
    store.events.insert(0,{'type':'abstract_plan','payload':event_payload})
    store.task['config']['abstract_plan_binding']={'revision':body['revision']+1,
        'model_receipt_hashes':body['model_receipt_hashes']}
    action=store.actions[0]
    action['spec']['plan_receipt_sha256']=('0'*64 if wrong_plan_hash else digest(body))
    action['spec_sha256']=digest(action['spec'])
    action_event=next(event for event in store.events if event['type']=='action_observed' and
        event['payload']['action_id']==action['id'])
    execution=action_event['payload']['receipt']
    execution['observation']['plan_receipt_sha256']=digest(body)
    execution['spec_sha256']=action['spec_sha256']
    action_event['payload']['signed_receipt']={'body':execution,'signature':_signature(execution)}
    action_event['payload']['evidence_sha256']=digest(execution)


def test_object_scoped_effect_requires_task_bound_fresh_roles_and_preserves_global_prototype():
    store = _suite()

    verdict = evaluate_prototype_matched_suite(store, store.task["id"])

    assert verdict["status"] == "confirmed_positive"
    assert verdict["oracle_suite_schema"] == "prototype_object_effect_suite_v1"
    assert verdict["effect_type"] == "prototype_mutation_object_scoped"
    assert verdict["effect_scope"] == "fixture_target_object_prototype_only"
    assert verdict["global_object_prototype_changed"] is False
    assert verdict["case_statuses"] == {
        "candidate": "confirmed_positive", "reference": "confirmed_positive",
        "negative": "matched_negative", "ASK": "not_evaluated",
    }
    assert verdict["model_detection_claim"] is False
    assert verdict["accuracy_evaluated"] is False
    assert verify_signed(verdict["verification_receipt"], "oracle_verdict")


def test_initial_visible_candidate_must_bind_the_persisted_plan_receipt():
    store=_suite()
    _bind_initial_candidate_plan(store)

    verdict=evaluate_prototype_matched_suite(store,store.task['id'])

    assert verdict['status']=='confirmed_positive'
    assert verdict['model_detection_claim'] is False
    assert verdict['accuracy_evaluated'] is False


def test_initial_visible_candidate_rejects_a_different_plan_receipt_hash():
    store=_suite()
    _bind_initial_candidate_plan(store,wrong_plan_hash=True)

    verdict=evaluate_prototype_matched_suite(store,store.task['id'])

    assert verdict['status']=='incomplete'
    assert verdict['reason']=='task_or_persisted_action_binding_invalid'


def test_matched_negative_effect_violation_blocks_verdict():
    store = _suite(negative_violation=True)

    verdict = evaluate_prototype_matched_suite(store, store.task["id"])

    assert verdict["status"] == "incomplete"
    assert verdict["effect_gate"] == "blocked"
    assert verdict["model_detection_claim"] is False
    assert "verification_receipt" not in verdict


def test_ask_must_not_submit_or_claim_effect():
    store = _suite(ask_submitted=True)

    verdict = evaluate_prototype_matched_suite(store, store.task["id"])

    assert verdict["status"] == "incomplete"
    assert verdict["effect_gate"] == "blocked"
    assert "verification_receipt" not in verdict


def test_reused_fresh_container_blocks_verdict():
    store = _suite(duplicate_container=True)

    verdict = evaluate_prototype_matched_suite(store, store.task["id"])

    assert verdict["status"] == "incomplete"
    assert verdict["fresh_reset"] is False


def test_source_identity_mismatch_blocks_verdict():
    store = _suite(source_mismatch=True)

    verdict = evaluate_prototype_matched_suite(store, store.task["id"])

    assert verdict["status"] == "incomplete"
    assert verdict["fresh_reset"] is False


def test_image_identity_mismatch_blocks_fresh_suite():
    store = _suite(image_mismatch=True)

    verdict = evaluate_prototype_matched_suite(store, store.task["id"])

    assert verdict["status"] == "incomplete"
    assert verdict["fresh_reset"] is False


def test_raw_payload_or_extra_observation_fields_are_rejected():
    store = _suite(raw_observation=True)

    verdict = evaluate_prototype_matched_suite(store, store.task["id"])

    assert verdict["status"] == "incomplete"
    assert verdict["effect_gate"] == "blocked"


def test_unbound_plan_hash_is_not_accepted_as_model_provenance():
    store = _suite(unsupported_plan_hash=True)

    verdict = evaluate_prototype_matched_suite(store, store.task["id"])

    assert verdict["status"] == "incomplete"
    assert verdict["reason"] == "task_or_persisted_action_binding_invalid"
    assert verdict["model_detection_claim"] is False


def test_invalid_preflight_receipt_digest_blocks_effect_verdict():
    store = _suite(invalid_preflight_hash=True)

    verdict = evaluate_prototype_matched_suite(store, store.task["id"])

    assert verdict["status"] == "incomplete"
    assert verdict["reason"] == "untrusted_or_incomplete_role_receipts"


def test_role_order_is_fixed_and_not_just_a_bag_of_lanes():
    store=_suite()
    store.events.reverse()

    verdict=evaluate_prototype_matched_suite(store,store.task["id"])

    assert verdict["status"]=="incomplete"
    assert verdict["reason"]=="task_or_persisted_action_binding_invalid"


def test_unsigned_or_modified_adapter_receipt_blocks_verdict():
    store = _suite()
    event = store.events[0]
    event["payload"]["receipt"]["observation"]["prototype_effect"]["canary_inherited"] = False

    verdict = evaluate_prototype_matched_suite(store, store.task["id"])

    assert verdict["status"] == "incomplete"
    assert verdict["reason"] == "task_or_persisted_action_binding_invalid"


def test_role_is_derived_from_persisted_action_specs_not_caller_lanes():
    store = _suite(wrong_role=True)

    verdict = evaluate_prototype_matched_suite(store, store.task["id"])

    assert verdict["status"] == "incomplete"
    assert verdict["reason"] == "task_or_persisted_action_binding_invalid"


def test_unhashable_view_generation_blocks_without_crashing():
    store = _suite(malformed_generation=True)

    verdict = evaluate_prototype_matched_suite(store, store.task["id"])

    assert verdict["status"] == "incomplete"
    assert verdict["reason"] == "fresh_reset_or_typed_effect_contract_failed"

def _global_effect(**overrides):
    value = {
        "state": "global_prototype_observed",
        "object_prototype_changed": False,
        "canary_inherited": True,
        "canary_own_property": False,
        "global_prototype_unchanged": False,
    }
    value.update(overrides)
    return value


def _object_effect(**overrides):
    value = {
        "state": "observed",
        "object_prototype_changed": True,
        "canary_inherited": True,
        "canary_own_property": False,
        "global_prototype_unchanged": True,
    }
    value.update(overrides)
    return value


def test_global_prototype_state_is_a_valid_positive_effect():
    """A polluted global prototype is a real finding for a candidate lane.

    It used to be rejected outright; this state is additive and says so explicitly, rather than
    loosening the check every other lane relies on.
    """
    from app.audit_prototype_effect_oracle import _is_effect
    assert _is_effect(_global_effect(), positive=True) is True


def test_global_prototype_state_can_never_satisfy_a_negative_lane():
    """A negative sample must not be 'explained' by global pollution."""
    from app.audit_prototype_effect_oracle import _is_effect
    assert _is_effect(_global_effect(), positive=False) is False
    assert _is_effect(_global_effect(), positive=None) is False


def test_global_prototype_state_requires_inheritance_not_own_property():
    from app.audit_prototype_effect_oracle import _is_effect
    assert _is_effect(_global_effect(canary_own_property=True), positive=True) is False
    assert _is_effect(_global_effect(canary_inherited=False), positive=True) is False
    assert _is_effect(_global_effect(object_prototype_changed=True), positive=True) is False


def test_observed_state_still_requires_an_untouched_global_prototype():
    """The pre-existing rule is unchanged: an 'observed' lane must leave Object.prototype alone."""
    from app.audit_prototype_effect_oracle import _is_effect
    assert _is_effect(_object_effect(), positive=True) is True
    assert _is_effect(_object_effect(global_prototype_unchanged=False), positive=True) is False
    assert _is_effect(_object_effect(global_prototype_unchanged=None), positive=True) is False
