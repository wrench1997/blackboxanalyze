"""Server-issued, short-lived local-evaluation grants; no client boolean gates."""
import hashlib
import hmac
import json
import queue
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path
from .audit_fixture_profiles import (is_browser_matched_suite_profile,
    is_dom_matched_suite_profile, matched_suite_role_sequence)

ROOT=Path(__file__).resolve().parents[1]
_KEY=secrets.token_bytes(32)

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def _signature(body):
    return hmac.new(_KEY,digest(body).encode(),hashlib.sha256).hexdigest()

def verify_signed(receipt, kind):
    if not isinstance(receipt,dict) or set(receipt)!={'body','signature'}: return False
    body=receipt['body']
    return (isinstance(body,dict) and body.get('kind')==kind and
        isinstance(receipt['signature'],str) and hmac.compare_digest(receipt['signature'],_signature(body)))

class ModelWorker:
    """Real process forward receipts; child crashes/timeouts fail closed."""
    def __init__(self,log_path,*,profile='legacy_v1'):
        if profile=='legacy_v1':
            from .audit_model_worker import PINS
            self.pins=dict(PINS);self.implementation=None;module='app.audit_model_worker'
        else:
            from .audit_candidate_registry import PROFILES,CODE_FILES
            from .audit_model_worker import file_sha
            if profile not in PROFILES:raise ValueError('unknown_model_profile')
            self.pins=dict(PROFILES[profile]);self.implementation={p:file_sha(ROOT/p) for p in CODE_FILES}
            module='app.audit_candidate_model_worker'
        self.profile=profile
        self._forward_lock=threading.Lock()
        self.log=Path(log_path).open('w',encoding='utf-8')
        self.process=subprocess.Popen([sys.executable,'-u','-m',module]+([] if profile=='legacy_v1' else [profile]),
            cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        self.messages=queue.Queue()
        def reader():
            for line in self.process.stdout:self.messages.put(line)
            self.messages.put(None)
        threading.Thread(target=reader,daemon=True).start()
    def forward(self,script, surface=None, *, baseline_capture=None):
        with self._forward_lock:
            return self._forward_impl(script,surface,baseline_capture=baseline_capture)
    def _forward_impl(self,script,surface=None,*,baseline_capture=None):
        if self.profile!='legacy_v1' and baseline_capture is None:
            raise ValueError('candidate_requires_verified_baseline')
        nonce=secrets.token_hex(16)
        request={'nonce':nonce,'script':script,'surface':surface or {},'routes':[{'method':'GET'}]}
        if baseline_capture is not None:
            from .audit_web_observation import verify_baseline
            if not verify_baseline(baseline_capture,script):raise ValueError('untrusted_web_baseline')
            request['successor_tokens']=baseline_capture['input']['context_tokens']
            if self.profile!='legacy_v1':request['successor_record']=baseline_capture['input']
        self.process.stdin.write(json.dumps(request)+'\n');self.process.stdin.flush()
        try: line=self.messages.get(timeout=180)
        except queue.Empty: raise RuntimeError('model_forward_timeout') from None
        if line is None:raise RuntimeError('model_worker_exited')
        result=json.loads(line)
        if result.get('status')!='passed':raise RuntimeError(result.get('error_code','model_forward_failed'))
        from .audit_model_worker import PINS
        receipts=result['receipts']
        if len(receipts)!=2 or {r['slot'] for r in receipts}!={'A','B'}:raise ValueError('two_model_receipts_required')
        source_sha=hashlib.sha256(script.encode()).hexdigest()
        signed=[]
        for r in receipts:
            if (r['request_nonce']!=nonce or r['source_sha256']!=source_sha or r['forward_count']!=1
                or r['checkpoint_sha256']!=self.pins[r['slot']][2] or r['device']!='cpu'
                or r['output_sha256']!=digest(r['output'])):raise ValueError('forward_receipt_mismatch')
            if self.profile!='legacy_v1':
                if r.get('model_profile')!=self.profile or r.get('model_id')!=self.pins[r['slot']][0] or r.get('implementation_sha256')!=self.implementation:
                    raise ValueError('candidate_identity_or_code_mismatch')
                if r['slot']=='A' and r['input_sha256']!=baseline_capture['input']['input_sha256']:
                    raise ValueError('candidate_whole_input_binding_mismatch')
            body=dict(kind='model_forward',**r)
            if baseline_capture is not None:
                capture=baseline_capture['receipt']['body']
                body.update(baseline_task_id=capture['task_id'],baseline_session_id=capture['session_id'],
                    baseline_revision=capture['revision'],baseline_expires_at=capture['expires_at'],
                    baseline_receipt_sha256=digest(capture),
                    successor_input_sha256=baseline_capture['input']['input_sha256'])
                if capture.get('capture_surface')=='electron_visible_browserview':
                    body.update(baseline_capture_surface=capture['capture_surface'],
                        baseline_capture_id=capture['visible_capture_id'],
                        baseline_response_observation_id=capture['response_observation_id'])
                if r['slot']=='A' and r['successor_compatibility']['input_sha256']!=body['successor_input_sha256']:
                    raise ValueError('successor_compatibility_hash_mismatch')
            signed.append({'body':body,'signature':_signature(body)})
        return signed
    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=10)
        self.process.stdout.close();self.log.close()

def issue_preflight(task, target, receipts, *, identity_only=False):
    # Target object is issued by our supervisor, not JSON supplied by a website.
    from .audit_local_fixture import LocalFixture
    if type(identity_only) is not bool:raise ValueError('invalid_target_verification_mode')
    if type(target) is not LocalFixture:raise ValueError('untrusted_target_session')
    verifier=target.verify_identity if identity_only else target.verify
    if not verifier():raise ValueError('untrusted_target_session')
    if task['status']!='preflight' or task['target_origin']!=target.origin:raise ValueError('preflight_scope_mismatch')
    if len(receipts)!=2 or {r.get('body',{}).get('slot') for r in receipts}!={'A','B'}:
        raise ValueError('two_model_receipts_required')
    for r in receipts:
        if not verify_signed(r,'model_forward') or r['body']['forward_count']!=1:
            raise ValueError('untrusted_model_receipt')
        if r['body']['source_sha256']!=target.script_sha256:raise ValueError('source_receipt_mismatch')
        if 'baseline_task_id' in r['body'] and (r['body']['baseline_task_id']!=task['id'] or
            r['body']['baseline_session_id']!=target.session_id):raise ValueError('baseline_scope_mismatch')
    validate_baseline_pair(receipts,task,recorded=True)
    expires_at=min([time.time()+300]+[r['body']['baseline_expires_at'] for r in receipts
        if 'baseline_expires_at' in r['body']])
    body=dict(kind='local_preflight',task_id=task['id'],revision=task['revision'],origin=target.origin,
        session_id=target.session_id,source_sha256=target.script_sha256,target_attestation=target.attestation,
        model_receipt_hashes=[digest(r['body']) for r in receipts],expires_at=expires_at,
        purpose='disposable_evaluator_only',model_authorized_probe=False)
    return {'body':body,'signature':_signature(body)}

def issue_feedback_preflight(task, target, previous_grant, feedback_plan, previous_execution,
                             parent_plan=None):
    """Issue a one-action successor grant for a fresh same-identity fixture session."""
    from .audit_local_fixture import LocalFixture
    if type(target) is not LocalFixture or not target.verify_identity():
        raise ValueError('untrusted_successor_target')
    if not verify_execution_grant(previous_grant,task):
        raise ValueError('previous_preflight_not_current')
    if (not verify_signed(feedback_plan,'abstract_feedback_plan') or
            not verify_signed(previous_execution,'adapter_execution')):
        raise ValueError('untrusted_feedback_lineage')
    old=previous_grant['body'];execution=previous_execution['body'];feedback=feedback_plan['body']
    old_target=old.get('target_attestation');new_target=target.attestation
    from .audit_strategy_registry import active_sql_profile_for_strategy
    parent_body=parent_plan.get('body') if isinstance(parent_plan,dict) else None
    parent_profile=(active_sql_profile_for_strategy(parent_body.get('plan',{}).get('rule_ir'))
        if isinstance(parent_body,dict) else None)
    sql_profile=old_target.get('fixture_profile') if isinstance(old_target,dict) else None
    sql_lane=sql_profile in {'active_probe_sql_get_v1','active_probe_sql_post_v1'}
    if sql_lane:
        from .audit_strategy_registry import active_sql_strategies_for_profile
        from .audit_fixture_profiles import (is_active_probe_sql_get_profile,
            is_active_probe_sql_post_profile)
        profile_check=(is_active_probe_sql_get_profile if sql_profile=='active_probe_sql_get_v1'
            else is_active_probe_sql_post_profile)
        parent_ir=parent_body.get('plan',{}).get('rule_ir') if isinstance(parent_body,dict) else None
        expected_menu=[item for item in active_sql_strategies_for_profile(sql_profile)
            if item!=parent_ir]
        expected_method='GET' if sql_profile=='active_probe_sql_get_v1' else 'POST'
        observation=execution.get('observation')
        parent_sql_valid=(verify_signed(parent_plan,'abstract_planner') and
            parent_profile==sql_profile and parent_body.get('fixture_profile')==sql_profile and
            digest(parent_body)==feedback.get('parent_plan_sha256') and
            parent_ir in active_sql_strategies_for_profile(sql_profile))
        if (not profile_check(sql_profile) or not parent_sql_valid or
                not isinstance(expected_menu,list) or len(expected_menu)!=1 or
                feedback.get('available_strategies')!=expected_menu or
                feedback.get('available_strategies_sha256')!=digest(expected_menu) or
                feedback.get('plan',{}).get('rule_ir')!=expected_menu[0] or
                feedback.get('strategy_changed') is not True or
                feedback.get('action_changed')!=(feedback.get('plan',{}).get('action')!=
                    parent_body.get('plan',{}).get('action')) or
                not isinstance(observation,dict) or
                observation.get('plan_receipt_sha256')!=digest(parent_body) or
                observation.get('method')!=expected_method or
                observation.get('raw_request_persisted') is not False or
                observation.get('raw_response_persisted') is not False):
            raise ValueError('feedback_sql_preflight_plan_scope_mismatch')
    else:
        expected_dom_feedback={
            'transport_ref':'dom_form','parameter_ref':'dom_input',
            'variant_ref':'bounded_property_effect','setup_ref':'fresh_local',
            'observation_ref':'typed_effect'}
        if (feedback.get('plan',{}).get('rule_ir')!=expected_dom_feedback or
                feedback.get('strategy_changed') is not True or
                feedback.get('execution_authorized') is not False or
                feedback.get('new_model_forwards')!=0):
            raise ValueError('feedback_preflight_plan_scope_mismatch')
    identity_fields=('image_id','target_implementation_sha256','page_sha256','source_sha256','fixture_profile')
    if sql_lane:
        # A SQL feedback peer must preserve the reset semantics as well as the
        # implementation identity; both values are part of the active summary.
        identity_fields+=('domain_state','reset_strategy')
    if (task['status'] not in {'discovering','analyzing','validating'} or
            task['target_origin']!=target.origin or old.get('origin')!=target.origin or
            old.get('purpose')!='disposable_evaluator_only' or
            old.get('model_authorized_probe') is not False or
            execution.get('task_id')!=task['id'] or
            execution.get('preflight_sha256')!=digest(old) or
            execution.get('session_id')!=old.get('session_id') or
            execution.get('target_attestation')!=old_target or
            feedback.get('task_id')!=task['id'] or
            feedback.get('action_id')!=execution.get('action_id') or
            feedback.get('execution_sha256')!=digest(execution) or
            feedback.get('plan',{}).get('action') not in {'ASSEMBLE','REPAIR'} or
            feedback.get('execution_authorized') is not False or
            feedback.get('new_model_forwards')!=0 or
            not isinstance(old_target,dict) or not isinstance(new_target,dict) or
            any(not isinstance(old_target.get(field),str) or not old_target[field] or
                new_target.get(field)!=old_target[field] for field in identity_fields) or
            old.get('session_id')==target.session_id or
            old_target.get('container_id')==new_target.get('container_id') or
            (not is_dom_matched_suite_profile(new_target.get('fixture_profile')) and
             not sql_lane) or
            (sql_lane and new_target.get('fixture_profile')!=sql_profile) or
            new_target.get('session_id')!=target.session_id or
            new_target.get('network')!='none' or new_target.get('readonly_root') is not True or
            new_target.get('mounts')!=[] or
            old.get('model_receipt_hashes') is None):
        raise ValueError('feedback_preflight_scope_mismatch')
    expires_at=min(time.time()+300,old.get('expires_at',0),feedback.get('expires_at',0))
    if expires_at<=time.time():raise ValueError('feedback_preflight_expired')
    body=dict(kind='local_preflight',task_id=task['id'],revision=task['revision'],
        origin=target.origin,session_id=target.session_id,source_sha256=target.script_sha256,
        target_attestation=target.attestation,model_receipt_hashes=old['model_receipt_hashes'],
        expires_at=expires_at,purpose='disposable_evaluator_only',model_authorized_probe=False,
        successor_action_index=2,parent_preflight_sha256=digest(old),
        successor_action_id=execution['action_id'],successor_execution_sha256=digest(execution),
        successor_feedback_plan_sha256=digest(feedback),
        successor_parent_plan_sha256=feedback.get('parent_plan_sha256'))
    return {'body':body,'signature':_signature(body)}

def issue_matched_suite_step(task, previous_grant, previous_execution, role_ref, action_index):
    """Authorize the next fixed same-task evaluator role after an observed replay."""
    attestation=(previous_grant.get('body',{}).get('target_attestation')
        if isinstance(previous_grant,dict) else None)
    profile=attestation.get('fixture_profile') if isinstance(attestation,dict) else None
    try: roles=matched_suite_role_sequence(profile)
    except ValueError: raise ValueError('matched_suite_step_scope_invalid') from None
    lineage=task.get('config',{}).get('preflight_lineage',{})
    parent_index=lineage.get('action_index',1)
    if (not isinstance(role_ref,str) or type(action_index) is not int or
            not 2<=action_index<=len(roles) or role_ref!=roles[action_index-1] or
            not verify_execution_grant(previous_grant,task) or
            not verify_signed(previous_execution,'adapter_execution')):
        raise ValueError('matched_suite_step_scope_invalid')
    previous=previous_grant['body'];execution=previous_execution['body']
    if (task['status'] not in {'discovering','analyzing','validating'} or
            type(parent_index) is not int or parent_index!=action_index-1 or
            execution.get('task_id')!=task['id'] or
            execution.get('preflight_sha256')!=digest(previous) or
            execution.get('session_id')!=previous.get('session_id') or
            execution.get('target_attestation')!=previous.get('target_attestation')):
        raise ValueError('matched_suite_step_lineage_mismatch')
    body=dict(kind='matched_suite_step',task_id=task['id'],action_index=action_index,
        role_ref=role_ref,parent_preflight_sha256=digest(previous),
        parent_execution_sha256=digest(execution),expires_at=min(time.time()+180,
            previous.get('expires_at',0)))
    if body['expires_at']<=time.time():raise ValueError('matched_suite_step_expired')
    return {'body':body,'signature':_signature(body)}

def issue_matched_suite_preflight(task,target,previous_grant,step_authorization,previous_execution):
    """Bind one fixed evaluator role to a new same-identity disposable target."""
    from .audit_local_fixture import LocalFixture
    if type(target) is not LocalFixture or not target.verify_identity():
        raise ValueError('untrusted_successor_target')
    if (not verify_execution_grant(previous_grant,task) or
            not verify_signed(step_authorization,'matched_suite_step') or
            not verify_signed(previous_execution,'adapter_execution')):
        raise ValueError('matched_suite_preflight_lineage_untrusted')
    previous=previous_grant['body'];step=step_authorization['body'];execution=previous_execution['body']
    old_target=previous.get('target_attestation');new_target=target.attestation
    identity_fields=('image_id','target_implementation_sha256','page_sha256','source_sha256','fixture_profile')
    lineage=task.get('config',{}).get('preflight_lineage',{})
    parent_index=lineage.get('action_index',1)
    if (task['status'] not in {'discovering','analyzing','validating'} or
            task['target_origin']!=target.origin or previous.get('origin')!=target.origin or
            type(parent_index) is not int or step.get('task_id')!=task['id'] or
            step.get('action_index')!=parent_index+1 or
            step.get('parent_preflight_sha256')!=digest(previous) or
            step.get('parent_execution_sha256')!=digest(execution) or
            execution.get('preflight_sha256')!=digest(previous) or
            execution.get('session_id')!=previous.get('session_id') or
            execution.get('target_attestation')!=old_target or
            previous.get('purpose')!='disposable_evaluator_only' or
            previous.get('model_authorized_probe') is not False or
            not isinstance(old_target,dict) or not isinstance(new_target,dict) or
            any(not isinstance(old_target.get(field),str) or not old_target[field] or
                new_target.get(field)!=old_target[field] for field in identity_fields) or
            previous.get('session_id')==target.session_id or
            old_target.get('container_id')==new_target.get('container_id') or
              not is_browser_matched_suite_profile(new_target.get('fixture_profile')) or
              new_target.get('fixture_profile')!=old_target.get('fixture_profile') or
            new_target.get('session_id')!=target.session_id or
            new_target.get('network')!='none' or new_target.get('readonly_root') is not True or
            new_target.get('mounts')!=[]):
        raise ValueError('matched_suite_preflight_scope_mismatch')
    expires_at=min(time.time()+180,previous.get('expires_at',0),step.get('expires_at',0))
    if expires_at<=time.time():raise ValueError('matched_suite_preflight_expired')
    body=dict(kind='local_preflight',task_id=task['id'],revision=task['revision'],
        origin=target.origin,session_id=target.session_id,source_sha256=target.script_sha256,
        target_attestation=target.attestation,model_receipt_hashes=previous['model_receipt_hashes'],
        expires_at=expires_at,purpose='disposable_evaluator_only',model_authorized_probe=False,
        successor_action_index=step['action_index'],parent_preflight_sha256=digest(previous),
        successor_action_id=execution['action_id'],successor_execution_sha256=digest(execution),
        successor_step_authorization_sha256=digest(step),successor_role_ref=step['role_ref'])
    return {'body':body,'signature':_signature(body)}

def validate_baseline_pair(receipts,task,*,recorded=False):
    """Bind capture to exactly one ledger event; never reuse after task changes."""
    bodies=[r['body'] for r in receipts]
    profiles=[b.get('model_profile','legacy_v1') for b in bodies]
    if len(set(profiles))!=1:raise ValueError('model_profile_pair_mismatch')
    if profiles[0]!='legacy_v1':
        from .audit_candidate_registry import PROFILES
        if profiles[0] not in PROFILES or {b.get('slot') for b in bodies}!={'A','B'}:
            raise ValueError('unknown_model_profile')
        PINS=PROFILES[profiles[0]]
        if any(b.get('checkpoint_sha256')!=PINS[b['slot']][2] or b.get('model_id')!=PINS[b['slot']][0] for b in bodies):
            raise ValueError('candidate_pair_identity_mismatch')
        if any('baseline_task_id' not in b for b in bodies):raise ValueError('candidate_baseline_required')
    bound=['baseline_task_id' in b for b in bodies]
    if not any(bound):return  # Legacy evaluator-only path; not model autonomy.
    if not all(bound):raise ValueError('baseline_pair_required')
    fields=('baseline_task_id','baseline_session_id','baseline_revision','baseline_expires_at',
        'baseline_receipt_sha256','successor_input_sha256','source_sha256')
    if any(any(f not in b for f in fields) for b in bodies):raise ValueError('baseline_pair_incomplete')
    if any(bodies[0][f]!=bodies[1][f] for f in fields):raise ValueError('baseline_pair_mismatch')
    b=bodies[0]
    offset=int(recorded)
    binding=task.get('config',{}).get('abstract_plan_binding',{})
    if (recorded and binding.get('revision')==task['revision'] and
        binding.get('model_receipt_hashes')==[digest(row) for row in bodies]):
        offset+=1  # Exactly one current, persisted advisory plan event, not arbitrary state changes.
    if (task['status']!='preflight' or b['baseline_task_id']!=task['id'] or
        type(b['baseline_revision']) is not int or
        b['baseline_revision']!=task['revision']-offset):
        raise ValueError('baseline_revision_mismatch')
    expiry=b['baseline_expires_at']
    if not isinstance(expiry,(int,float)) or not time.time()<expiry<=time.time()+301:
        raise ValueError('baseline_expired')

def verify_preflight(grant,task):
    if not verify_signed(grant,'local_preflight'):return False
    b=grant['body']
    return (b.get('task_id')==task['id'] and b.get('revision')==task['revision'] and
        b.get('origin')==task['target_origin'] and b.get('expires_at',0)>time.time() and
        b.get('purpose')=='disposable_evaluator_only' and _session_matches(b))

def _session_matches(body):
    from .audit_local_fixture import session_live
    return session_live(body.get('session_id'),body.get('origin'),body.get('source_sha256'))

def verify_execution_grant(grant,task):
    if not verify_signed(grant,'local_preflight'):return False
    b=grant['body']
    return (b.get('task_id')==task['id'] and b.get('origin')==task['target_origin'] and
        b.get('expires_at',0)>time.time() and b.get('purpose')=='disposable_evaluator_only' and
        digest(b)==task['config'].get('preflight_sha256') and _session_matches(b))

def seal_execution(body):
    body=dict(kind='adapter_execution',**body)
    return {'body':body,'signature':_signature(body)}
