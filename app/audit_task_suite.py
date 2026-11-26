"""Task-bound evaluator for the fixed, loopback-only matched DOM suite.

This evaluates already persisted adapter receipts. It never sends browser
actions, accepts caller-supplied lane labels, or treats model output as a
finding. The browser adapter remains the only component that can dispatch.
"""
import ipaddress
from urllib.parse import urlsplit

from .audit_task_store import TaskConflict, TaskError
from .audit_runtime_contract import digest, verify_signed
from .audit_independent_oracle import matched_suite
from .audit_fixture_profiles import (DOM_MATCHED_SUITE_ROLE_SEQUENCE,
    is_dom_matched_suite_profile, is_dom_post_profile, is_prototype_matched_suite_profile,
    valid_dom_post_http_exchange)

_ROLE_TO_LANE = {
    'dom_submit_candidate': 'candidate',
    'dom_submit_reference': 'reference',
    'dom_submit_hard_negative': 'negative',
    'observe_only': 'ASK',
}
_COUNTS = {'candidate': 2, 'reference': 2, 'negative': 2, 'ASK': 1}
MATCHED_SUITE_ROLE_SEQUENCE = DOM_MATCHED_SUITE_ROLE_SEQUENCE
_INPUT_HASHES = {
    'dom_submit_candidate': digest({'variant': 'inert-alert-canary-v1'}),
    'dom_submit_reference': digest({'variant': 'inert-alert-canary-v1'}),
    'dom_submit_hard_negative': digest({'variant': 'matched-safe-path-v1'}),
    'observe_only': digest({'variant': 'observation-only'}),
}


def _is_loopback_http(origin):
    try:
        parsed = urlsplit(origin)
        host = parsed.hostname or ''
        return (parsed.scheme == 'http' and not parsed.username and not parsed.password and
            (host.lower() == 'localhost' or ipaddress.ip_address(host).is_loopback))
    except ValueError:
        return False


def evaluate_local_matched_suite(store, task_id):
    """Derive lanes from persisted reviewed adapter specs, then independently grade effects."""
    task = store.get(task_id)
    actions=store.action_list(task_id)
    first_spec=actions[0].get('spec',{}) if actions else {}
    if (isinstance(first_spec,dict) and
            first_spec.get('adapter_ref')=='local-prototype-canary-v1'):
        return evaluate_local_prototype_suite(store,task_id)
    if task['status'] not in {'discovering', 'analyzing', 'validating'}:
        raise TaskConflict('matched_suite_requires_active_task')
    if (not _is_loopback_http(task['target_origin']) or
        task['config'].get('execution_purpose') != 'disposable_evaluator_only' or
        task['config'].get('network_execution_enabled') is not True or
        task['config'].get('model_authorized_probe') is not False):
        raise TaskError('matched_suite_local_evaluator_scope_required')

    actions = store.action_list(task_id)
    if len(actions) != sum(_COUNTS.values()):
        raise TaskConflict('matched_suite_action_coverage_incomplete')
    by_id = {row['id']: row for row in actions}
    if len(by_id) != len(actions):
        raise TaskError('matched_suite_action_identity_invalid')
    lanes = {name: [] for name in _COUNTS}
    role_counts = {name: 0 for name in _COUNTS}
    for action in actions:
        spec = action.get('spec') or {}
        role = spec.get('role_ref')
        lane = _ROLE_TO_LANE.get(role)
        if (lane is None or spec.get('adapter_ref') != 'local-dom-canary-v1' or
            spec.get('target_origin') != task['target_origin'] or
            spec.get('effect_class') != 'readonly' or spec.get('input_hash') != _INPUT_HASHES[role]):
            raise TaskError('matched_suite_unreviewed_action')
        role_counts[lane] += 1
        if action.get('status') != 'observed':
            raise TaskConflict('matched_suite_action_not_observed')

    events = store.event_list(task_id, limit=500)
    observations = {}
    profiles = set()
    for event in events:
        if event['type'] != 'action_observed':
            continue
        payload = event.get('payload') or {}
        action_id = payload.get('action_id')
        if action_id not in by_id or action_id in observations:
            raise TaskError('matched_suite_observation_binding_invalid')
        action = by_id[action_id]
        body = payload.get('receipt')
        receipt = payload.get('signed_receipt')
        profile=body.get('target_attestation',{}).get('fixture_profile')
        if (not is_dom_matched_suite_profile(profile) or
            not verify_signed(receipt, 'adapter_execution') or receipt.get('body') != body or
            payload.get('evidence_sha256') != digest(body) or
            body.get('task_id') != task_id or body.get('action_id') != action_id or
            body.get('spec_sha256') != action['spec_sha256']):
            raise TaskError('matched_suite_execution_receipt_invalid')
        profiles.add(profile)
        if (is_dom_post_profile(profile) and not valid_dom_post_http_exchange(
                body.get('observation',{}).get('http_exchange'),
                submitted=action['spec']['role_ref']!='observe_only')):
            raise TaskError('matched_suite_http_exchange_invalid')
        observations[action_id] = receipt
        lanes[_ROLE_TO_LANE[action['spec']['role_ref']]].append(receipt)

    if set(observations) != set(by_id) or role_counts != _COUNTS or len(profiles)!=1:
        raise TaskConflict('matched_suite_action_coverage_incomplete')
    verdict = matched_suite(lanes['candidate'], lanes['reference'], lanes['negative'], lanes['ASK'])
    if verdict.get('effect_gate') != 'passed' or 'verification_receipt' not in verdict:
        return {'status': 'blocked', 'task_id': task_id, 'effect_gate': verdict.get('effect_gate', 'blocked'),
            'lane_statuses': {name: verdict.get(name, {}).get('status', 'incomplete') for name in _COUNTS},
            'model_detection_claim': False, 'task_status': task['status']}

    task = store.transition(task_id, 'reporting', expected_revision=task['revision'])
    try:
        store.record_oracle_result(task_id, verdict)
    except Exception:
        current = store.get(task_id)
        if current['status'] == 'reporting':
            store.transition(task_id, 'partial', expected_revision=current['revision'])
        raise
    current = store.get(task_id)
    store.transition(task_id, 'completed', expected_revision=current['revision'])
    return {'status': 'completed_evaluation_only', 'task_id': task_id,
        'suite': verdict, 'report': store.report(task_id), 'model_detection_claim': False}


def evaluate_local_prototype_suite(store, task_id):
    """Persist the independent object-scoped prototype effect without a vuln claim."""
    task=store.get(task_id)
    if task.get('status') not in {'discovering','analyzing','validating'}:
        raise TaskConflict('matched_suite_requires_active_task')
    actions=store.action_list(task_id)
    first_spec=actions[0].get('spec',{}) if actions else {}
    if (not isinstance(first_spec,dict) or
            first_spec.get('adapter_ref')!='local-prototype-canary-v1' or
            task.get('config',{}).get('execution_purpose')!='disposable_evaluator_only' or
            task.get('config',{}).get('network_execution_enabled') is not True or
            task.get('config',{}).get('model_authorized_probe') is not False):
        raise TaskError('prototype_suite_local_evaluator_scope_required')
    from .audit_prototype_effect_oracle import evaluate_prototype_matched_suite
    verdict=evaluate_prototype_matched_suite(store,task_id)
    if verdict.get('effect_gate')!='passed' or 'verification_receipt' not in verdict:
        return {'status':'blocked','task_id':task_id,'effect_gate':verdict.get('effect_gate','blocked'),
            'reason':verdict.get('reason','typed_effect_contract_failed'),
            'model_detection_claim':False,'task_status':task['status']}
    task=store.transition(task_id,'reporting',expected_revision=task['revision'])
    try:
        store.record_oracle_result(task_id,verdict)
    except Exception:
        current=store.get(task_id)
        if current['status']=='reporting':
            store.transition(task_id,'partial',expected_revision=current['revision'])
        raise
    current=store.get(task_id)
    store.transition(task_id,'completed',expected_revision=current['revision'])
    return {'status':'completed_evaluation_only','task_id':task_id,'suite':verdict,
        'report':store.report(task_id),'model_detection_claim':False,
        'finding_status':'not_evaluated','accuracy_evaluated':False}
