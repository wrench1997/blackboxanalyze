"""New source targets require live capture, actual pair and persisted plan context."""
import time
from .audit_runtime_contract import digest,verify_signed,validate_baseline_pair,_signature
from .audit_source_target_admission import admit_source_target
from .audit_abstract_planner import build_context,validate_plan
from .audit_web_observation import verify_baseline
from .audit_strategy_registry import (is_registered_strategy_list,strategies_for_source_admission,
    validate_strategy_ref_binding)

def issue_source_preflight(task,target,receipts,*,store=None,capture=None,plan=None):
    admitted=admit_source_target(target)
    if task['status']!='preflight' or task['target_origin']!=target.origin:raise ValueError('preflight_scope_mismatch')
    if len(receipts)!=2 or {r.get('body',{}).get('slot') for r in receipts}!={'A','B'}:
        raise ValueError('two_model_receipts_required')
    for r in receipts:
        if not verify_signed(r,'model_forward') or r['body'].get('forward_count')!=1:
            raise ValueError('untrusted_model_receipt')
        if r['body'].get('source_sha256')!=target.script_sha256:raise ValueError('source_receipt_mismatch')
        if 'baseline_task_id' not in r['body']:raise ValueError('source_target_baseline_required')
        if r['body']['baseline_task_id']!=task['id'] or r['body'].get('baseline_session_id')!=target.session_id:
            raise ValueError('source_baseline_scope_mismatch')
        if r['body'].get('trusted_preflight_eligible') is False:raise ValueError('diagnostic_pair_not_execution_eligible')
    if store is None or capture is None or plan is None:raise ValueError('source_preflight_context_required')
    from .audit_task_store import AuditTaskStore, _abstract_receipt_event_body
    if type(store) is not AuditTaskStore or store.get(task['id'])!=task:raise ValueError('source_preflight_persisted_task_required')
    if not verify_baseline(capture,target.script,task['id']):raise ValueError('source_baseline_invalid')
    if capture['receipt']['body'].get('origin')!=target.origin or capture['receipt']['body'].get('session_id')!=target.session_id:
        raise ValueError('source_capture_scope_mismatch')
    context=build_context(task,capture,receipts)
    if context['missing_axes']:raise ValueError('execution_observation_missing')
    if not verify_signed(plan,'abstract_planner'):raise ValueError('untrusted_execution_plan')
    b=plan['body']
    if (b.get('task_id')!=task['id'] or b.get('revision')!=task['revision']-1 or b.get('expires_at',0)<=time.time()
        or b.get('input_sha256')!=context['input_sha256'] or b.get('missing_axes')!=context['missing_axes']
        or b.get('plan_sha256')!=digest(b.get('plan')) or b.get('execution_authorized') is not False):
        raise ValueError('source_execution_plan_binding_mismatch')
    validate_plan(b['plan'],context['missing_axes'])
    if not validate_strategy_ref_binding(b):raise ValueError('source_plan_strategy_ref_binding')
    wanted={'transport_ref':'dom_form' if admitted['intended_transport']=='dom_get' else 'http_post',
            'parameter_ref':'dom_input' if admitted['intended_transport']=='dom_get' else 'request_field',
            'variant_ref':'readonly_dom_dialog','setup_ref':'fresh_local','observation_ref':'typed_effect'}
    if b['plan']['action'] not in {'ASSEMBLE','REPAIR'} or b['plan']['rule_ir']!=wanted:
        raise ValueError('source_plan_transport_not_supported')
    if 'available_strategies' in b or 'available_strategies_sha256' in b:
        available=strategies_for_source_admission(admitted)
        if (not is_registered_strategy_list(b.get('available_strategies')) or
                b.get('available_strategies')!=available or
                b.get('available_strategies_sha256')!=digest(available) or wanted not in available):
            raise ValueError('source_plan_strategy_binding')
    events=store.event_list(task['id'])
    plans=[_abstract_receipt_event_body(e['payload']) for e in events if e['type']=='abstract_plan']
    pairs=[e['payload']['receipts'] for e in events if e['type']=='model_forward_receipts']
    hashes=[digest(r['body']) for r in receipts]
    if not plans or plans[-1]!=b or not pairs or pairs[-1]!=[r['body'] for r in receipts] or b.get('model_receipt_hashes')!=hashes:
        raise ValueError('source_plan_ledger_binding_mismatch')
    validate_baseline_pair(receipts,task,recorded=True)
    body=dict(kind='local_preflight',task_id=task['id'],revision=task['revision'],origin=target.origin,
              session_id=target.session_id,source_sha256=target.script_sha256,target_attestation=target.attestation,
              model_receipt_hashes=hashes,expires_at=min(time.time()+300,capture['receipt']['body']['expires_at'],b['expires_at']),
              purpose='disposable_evaluator_only',model_authorized_probe=False,source_target_admission=admitted)
    return {'body':body,'signature':_signature(body)}
