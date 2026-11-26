"""Effect verdicts depend on signed browser observations, never model scores."""
import re
from .audit_runtime_contract import verify_signed,digest,_signature
from .audit_fixture_profiles import (is_dom_matched_suite_profile, is_dom_post_profile,
    valid_dom_post_http_exchange)

def _verdict(payload,bodies):
    body=dict(kind='oracle_verdict',task_ids=[b.get('task_id') for b in bodies],**payload)
    return dict(payload,verification_receipt={'body':body,'signature':_signature(body)})

def evaluate(replays):
    if not replays or any(not verify_signed(r,'adapter_execution') for r in replays):
        return {'status':'incomplete','reason':'untrusted_or_missing_observation'}
    bodies=[r['body'] for r in replays]
    observed=[r['observation'] for r in bodies]
    required={'baseline','submitted','dialog_count','expected_dialog_matches','result_text_is_canary',
        'blocked_requests','browser_source_sha256','fresh_browser_context','probe_nonce_sha256'}
    if any(not required<=set(o) for o in observed):return {'status':'incomplete','reason':'missing_observation'}
    submitted=[o['submitted'] for o in observed]
    if any(type(value) is not bool for value in submitted):
        return {'status':'incomplete','reason':'invalid_submission_observation'}
    if any(value is False for value in submitted):
        if any(value is True for value in submitted):
            return {'status':'incomplete','reason':'mixed_ask_probe_execution'}
        return _verdict({'status':'not_evaluated','effective_action':'ask','reason':'no_probe_sent',
            'evidence_sha256':[digest(r) for r in bodies]},bodies)
    fresh=(len(bodies)>=2 and len({r['session_id'] for r in bodies})==len(bodies)
        and len({r['target_attestation']['source_sha256'] for r in bodies})==1
        and len({r['target_attestation']['container_id'] for r in bodies})==len(bodies)
        and len({o['probe_nonce_sha256'] for o in observed})==len(bodies)
        and all(o['fresh_browser_context'] and o['baseline']['result_empty'] and
            o['baseline']['dialogs']==0 and o['blocked_requests']==0 and
            r['target_attestation']['network']=='none' and r['target_attestation']['readonly_root'] and
            r['target_attestation']['mounts']==[] and
            o['browser_source_sha256']==r['target_attestation']['source_sha256']
            for r,o in zip(bodies,observed)))
    if not fresh:return {'status':'incomplete','reason':'fresh_replay_missing'}
    positive=all(o['dialog_count']==1 and o['expected_dialog_matches']==1 for o in observed)
    negative=all(o['dialog_count']==0 and o['result_text_is_canary'] for o in observed)
    return _verdict({'status':'confirmed_positive' if positive else 'matched_negative' if negative else 'incomplete',
        'effect_type':'dom_script_execution','fresh_reset':True,
        'confirmation_authority':'independent_browser_oracle',
        'evidence_sha256':[digest(r) for r in bodies],
        'purpose':'disposable_evaluator_only','model_detection_claim':False},bodies)

def matched_suite(candidate,reference,negative,ask):
    lanes={'candidate':candidate,'reference':reference,'negative':negative,'ASK':ask}
    results={k:evaluate(v) for k,v in lanes.items()}
    passed=(results['candidate']['status']=='confirmed_positive' and
        results['reference']['status']=='confirmed_positive' and
        results['negative']['status']=='matched_negative' and results['ASK']['status']=='not_evaluated')
    all_runs=candidate+reference+negative+ask
    trusted=[r['body'] for r in all_runs if verify_signed(r,'adapter_execution')]
    observations=[b.get('observation',{}) for b in trusted]
    attestations=[b.get('target_attestation',{}) for b in trusted]
    sessions=[b.get('session_id') for b in trusted]
    containers=[a.get('container_id') for a in attestations]
    nonces=[o.get('probe_nonce_sha256') for o in observations]
    sources=[a.get('source_sha256') for a in attestations]
    # Direct legacy evaluator callers predate the explicit profile field; the
    # task-bound executor now requires it before receipts reach this oracle.
    profiles=[a.get('fixture_profile','dom_matched_suite_v1') for a in attestations]
    profile_uniform=(len(profiles)==len(all_runs) and len(set(profiles))==1 and
        is_dom_matched_suite_profile(profiles[0]))
    fixture_profile=profiles[0] if profile_uniform else None
    if is_dom_post_profile(fixture_profile):
        http_transport_gate=all(valid_dom_post_http_exchange(
            r['body'].get('observation',{}).get('http_exchange'),submitted=True)
            for lane in (candidate,reference,negative) for r in lane)
        http_transport_gate=http_transport_gate and all(valid_dom_post_http_exchange(
            r['body'].get('observation',{}).get('http_exchange'),submitted=False) for r in ask)
    else:
        http_transport_gate=profile_uniform
    target_identities=[tuple(a.get(key) for key in
        ('image_id','target_implementation_sha256','page_sha256','source_sha256')) for a in attestations]
    visible=[o for o in observations if o.get('execution_surface')=='electron_visible_browserview']
    visible_context_refs=[o.get('browser_context_ref') for o in visible]
    visible_generations=[o.get('browser_view_generation') for o in visible]
    visible_contexts_fresh=(not visible or (len(visible)==len(all_runs) and
        all(isinstance(value,str) and re.fullmatch(
            r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}',value, re.I)
            for value in visible_context_refs) and
        len(set(visible_context_refs))==len(visible_context_refs) and
        all(type(value) is int and value>0 for value in visible_generations) and
        len(set(visible_generations))==len(visible_generations)))
    evidence={lane:[digest(r['body']) for r in rows if verify_signed(r,'adapter_execution')]
        for lane,rows in lanes.items()}
    action_ids={lane:[r['body'].get('action_id') for r in rows if verify_signed(r,'adapter_execution')]
        for lane,rows in lanes.items()}
    fresh_reset=(len(trusted)==len(all_runs) and bool(trusted) and
        all(isinstance(value,str) and value for values in (sessions,containers,nonces,sources) for value in values) and
        len(set(sessions))==len(sessions) and len(set(containers))==len(containers) and
        len(set(nonces))==len(nonces) and len(set(sources))==1 and
        all(all(isinstance(value,str) and value for value in identity) for identity in target_identities) and
        len(set(target_identities))==1 and
        all(a.get('network')=='none' and a.get('readonly_root') is True and a.get('mounts')==[]
            for a in attestations) and
        all(o.get('fresh_browser_context') is True and o.get('blocked_requests')==0 and
            o.get('browser_source_sha256')==a.get('source_sha256') and
            o.get('baseline',{}).get('result_empty') is True and o.get('baseline',{}).get('dialogs')==0
            for o,a in zip(observations,attestations)) and visible_contexts_fresh)
    task_ids={b.get('task_id') for b in trusted}
    all_action_ids=[value for values in action_ids.values() for value in values]
    task_reportable=(fresh_reset and len(task_ids)==1 and None not in task_ids and
        all(isinstance(value,str) and value for value in all_action_ids) and
        len(set(all_action_ids))==len(all_action_ids) and
        all(len(evidence[lane])>=2 for lane in ('candidate','reference','negative')) and
        len(evidence['ASK'])>=1)
    lane_effects={results[lane].get('effect_type') for lane in ('candidate','reference','negative')}
    same_effect=len(lane_effects)==1 and None not in lane_effects
    passed=passed and fresh_reset and same_effect and profile_uniform and http_transport_gate
    # Caller-assigned lane labels cannot fabricate an effect: all verdicts above
    # are computed independently before applying the preregistered comparison.
    # A task-level receipt is issued only when every lane belongs to one durable
    # task and every action can be bound to that task's observed-action ledger.
    results['effect_gate']='passed' if passed else 'blocked'
    results['fixture_profile']=fixture_profile
    results['http_transport_gate']='passed' if http_transport_gate and is_dom_post_profile(
        fixture_profile) else 'not_required' if http_transport_gate else 'blocked'
    results['model_autonomous_gate']='blocked'
    results['task_report_gate']='ready' if passed and task_reportable else 'blocked_same_task_evidence_required'
    if passed and task_reportable:
        case_statuses={lane:results[lane]['status'] for lane in lanes}
        case_evidence={lane:evidence[lane] for lane in lanes}
        body=dict(kind='oracle_verdict',oracle_suite_schema='matched_control_suite_v1',
            task_ids=list(task_ids),status='confirmed_positive',effect_gate='passed',
            case_statuses=case_statuses,case_evidence_sha256=case_evidence,
            case_action_ids=action_ids,evidence_sha256=[item for lane in lanes for item in evidence[lane]],
            effect_type=next(iter(lane_effects)),fresh_reset=True,matched_negative_violation_count=0,
            fixture_profile=fixture_profile,
            http_transport_gate=results['http_transport_gate'],
            confirmation_authority='independent_browser_oracle',
            purpose='disposable_evaluator_only',model_detection_claim=False)
        results['verification_receipt']={'body':body,'signature':_signature(body)}
    return results
