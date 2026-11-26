"""Background local-fixture preflight with an optional, strictly bounded adapter lane."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from urllib.parse import urlsplit
from .audit_task_store import RUNNING,TaskConflict,TaskError
from .audit_local_fixture import LocalFixture,_LIVE
from .audit_fixture_profiles import (is_browser_matched_suite_profile,
    is_dom_post_profile, is_prototype_matched_suite_profile,
    matched_suite_role_sequence)
from .audit_runtime_contract import ModelWorker,digest,issue_feedback_preflight
from .audit_abstract_planner import AbstractPlanner,PlannerError
from .audit_web_observation import collect_baseline
from .audit_local_adapter import PlanBoundBrowserAdapter

def _failure_detail(error):
    """Bounded, leak-safe description of a worker failure.

    Only the exception class name is always recorded.  The message is kept only when it is a
    bare snake_case identifier (the way this codebase raises TaskError/PlannerError codes);
    anything else is dropped so a ledger row can never carry model output or page data.
    """
    detail={'type':type(error).__name__}
    try:text=str(error)
    except Exception:return detail
    if (text and len(text)<=64 and text.isascii() and text[0].islower() and
            (text.replace('_','').isalnum())):
        detail['code']=text
    return detail


class PreflightWorkerService:
    def __init__(self,store,log_dir,*,model_factory=ModelWorker,planner_factory=AbstractPlanner,
                 adapter_factory=PlanBoundBrowserAdapter,dispatch_local_fixture_probes=False,
                 browser_execution_broker=None,browser_http_execution_broker=None,
                 fixture_factory=LocalFixture,run_matched_oracle_suite=False):
        if type(dispatch_local_fixture_probes) is not bool:raise ValueError('invalid_local_dispatch_setting')
        if type(run_matched_oracle_suite) is not bool:raise ValueError('invalid_matched_suite_setting')
        if run_matched_oracle_suite and (not dispatch_local_fixture_probes or browser_execution_broker is None):
            raise ValueError('matched_suite_requires_visible_local_dispatch')
        self.store=store;self.log_dir=Path(log_dir);self.log_dir.mkdir(parents=True,exist_ok=True)
        self.model_factory=model_factory;self.planner_factory=planner_factory
        self.adapter_factory=adapter_factory;self.dispatch_local_fixture_probes=dispatch_local_fixture_probes
        self.browser_execution_broker=browser_execution_broker
        self.browser_http_execution_broker=browser_http_execution_broker
        self.fixture_factory=fixture_factory;self._owned_fixture_targets=[]
        self.run_matched_oracle_suite=run_matched_oracle_suite
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='audit-preflight')
        self.jobs={};self.revisions={};self.lock=threading.Lock()
    @staticmethod
    def _feedback_failure_class(error):
        if isinstance(error,TaskConflict):return 'task_state_changed'
        if isinstance(error,PlannerError):
            code=str(error)
            if code=='feedback_task_not_active':return 'task_state_changed'
            if (code in {'planner_connection_failure','planner_timeout','planner_transport_or_json_failure',
                    'planner_http_status'}
                    or code in {'deepseek_unavailable','deepseek_http_error'}
                    or code.startswith(('planner_http_status_','deepseek_http_status_'))):
                return 'provider_unavailable'
            if code in {'planner_response_capacity','planner_response_contract','deepseek_response_invalid',
                    'deepseek_response_too_large','strategy_ref_not_in_menu','unexpected_strategy_ref',
                    'strategy_ref_required'}:
                return 'provider_response_invalid'
            if code in {'deepseek_model_identity_mismatch'}:return 'provider_identity_mismatch'
            if code in {'repair_strategy_unchanged','failed_strategy_repeated',
                    'feedback_strategy_repeated','feedback_strategy_not_source_bound'}:
                return 'feedback_strategy_unavailable'
            return 'feedback_context_invalid'
        if isinstance(error,TaskError):return 'feedback_store_rejected'
        return 'internal_failure'

    @staticmethod
    def _feedback_failure_code(error):
        """Retain a bounded identifier code without serializing free-form errors."""
        import re
        code=str(error)
        if (re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,79}',code) and
                isinstance(error,(PlannerError,TaskError,TaskConflict,ValueError))):
            return code
        if (re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,79}',code) and
                code.startswith(('active_probe_','browser_http_','sql_feedback_','preflight_','task_'))):
            return code
        return type(error).__name__

    def _finish_partial(self,task_id):
        task=self.store.get(task_id)
        if task['status'] in {'discovering','analyzing','validating'}:
            task=self.store.transition(task_id,'reporting',expected_revision=task['revision'])
        if task['status']=='reporting':
            task=self.store.transition(task_id,'partial',expected_revision=task['revision'])
        return task

    def validate_target(self,task_id):
        task=self.store.get(task_id)
        target=next((t for t in list(_LIVE.values()) if t.origin==task['target_origin']),None)
        if type(target) is not LocalFixture:raise TaskError('target_session_not_registered')
        verifier=target.verify_identity if self.dispatch_local_fixture_probes else target.verify
        if not verifier():raise TaskError('target_session_not_registered')
        if self.dispatch_local_fixture_probes and target.matched_suite is not True:
            raise TaskError('matched_suite_fixture_required')
        return target
    def validate_visible_capture(self,task_id,capture,*,expected_status='created'):
        target=self.validate_target(task_id)
        from .audit_web_observation import validate_visible_capture
        try:validate_visible_capture(capture,target,self.store,task_id,expected_status=expected_status)
        except (TypeError,ValueError) as error:raise TaskError(str(error)) from None
        return True

    def _record_single_observation_verdict(self,task_id,target):
        """Ask the independent oracle to grade the one persisted observation, if it can."""
        from .audit_fixture_profiles import is_cve_range_profile
        from .audit_prototype_effect_oracle import evaluate_single_observation
        try:
            if not is_cve_range_profile(getattr(target,'fixture_profile',None)):
                return None
            verdict=evaluate_single_observation(self.store,task_id)
            if not isinstance(verdict,dict) or verdict.get('status')!='candidate':
                return None
            self.store.record_oracle_result(task_id,verdict)
            return verdict
        except Exception:
            # Grading is advisory here: never let it change the worker's outcome.
            return None

    def _fresh_matched_peer(self,target):
        profile=target.attestation.get('fixture_profile') if type(target) is LocalFixture else None
        from .audit_fixture_profiles import (is_active_probe_sql_get_profile,
            is_active_probe_sql_post_profile)
        sql_get=is_active_probe_sql_get_profile(profile)
        sql_post=is_active_probe_sql_post_profile(profile)
        if (type(target) is not LocalFixture or target.matched_suite is not True or
                not (is_browser_matched_suite_profile(profile) or sql_get or sql_post)):
            raise TaskError('matched_suite_fixture_required')
        relay_port=urlsplit(target.origin).port
        if relay_port is None:raise TaskError('matched_suite_relay_identity_missing')
        target.suspend_relay()
        from .audit_fixture_profiles import is_cve_range_profile
        successor=(self.fixture_factory(cve_range=True,relay_port=relay_port)
            if is_cve_range_profile(profile) else
            self.fixture_factory(prototype_suite=True,relay_port=relay_port)
            if is_prototype_matched_suite_profile(profile) else
            self.fixture_factory(post_dom_suite=True,relay_port=relay_port)
            if is_dom_post_profile(profile) else
            self.fixture_factory(active_probe_sql_get=True,relay_port=relay_port)
            if sql_get else
            self.fixture_factory(active_probe_sql_post=True,relay_port=relay_port)
            if sql_post else
            self.fixture_factory(matched_suite=True,relay_port=relay_port))
        same_identity=(successor.origin==target.origin and
            all(successor.attestation.get(key)==target.attestation.get(key) for key in
                ('image_id','target_implementation_sha256','page_sha256','source_sha256','fixture_profile')))
        if not same_identity:
            successor.close()
            raise TaskError('matched_suite_fresh_target_identity_mismatch')
        return successor

    def _run_matched_oracle_suite(self,task_id,target,grant,last_execution,*,feedback_action):
        from .audit_runtime_contract import issue_matched_suite_step,issue_matched_suite_preflight
        from .audit_task_suite import MATCHED_SUITE_ROLE_SEQUENCE,evaluate_local_matched_suite
        role_sequence=matched_suite_role_sequence(target.attestation.get('fixture_profile'))
        actions=self.store.action_list(task_id)
        action_by_id={row['id']:row for row in actions}
        observed_roles=[action_by_id[event['payload'].get('action_id')]['spec'].get('role_ref')
            for event in self.store.event_list(task_id,limit=200)
            if event['type']=='action_observed' and event['payload'].get('action_id') in action_by_id]
        if len(actions)!=1 or observed_roles!=[role_sequence[0]]:
            raise TaskError('matched_suite_requires_observed_model_candidate')
        completed=[]
        for action_index in range(len(actions)+1,len(role_sequence)+1):
            role_ref=role_sequence[action_index-1]
            task=self.store.get(task_id)
            step=issue_matched_suite_step(task,grant,last_execution,role_ref,action_index)
            previous_target=target;successor=None
            try:
                successor=self._fresh_matched_peer(previous_target)
                next_grant=issue_matched_suite_preflight(task,successor,grant,step,last_execution)
                self.store.rebind_matched_suite_preflight(
                    task_id,grant,next_grant,step,last_execution)
                self._owned_fixture_targets.append(successor)
                target=successor
                previous_target.close()
                last_execution=self.browser_execution_broker.execute_matched_suite_role(
                    self.store,task_id,role_ref,action_index,target,next_grant)
            except Exception:
                if successor is not None and successor not in self._owned_fixture_targets:
                    try:successor.close()
                    except Exception:pass
                raise
            grant=next_grant
            completed.append({'action_index':action_index,'role_ref':role_ref,
                'execution_sha256':digest(last_execution['body']),
                'container_id':last_execution['body']['target_attestation']['container_id']})
        verdict=evaluate_local_matched_suite(self.store,task_id)
        passed=verdict.get('status')=='completed_evaluation_only'
        if not passed:
            task=self.store.get(task_id)
            if task['status'] in RUNNING:self._finish_partial(task_id)
        suite=verdict.get('suite',{})
        verification_body=(suite.get('verification_receipt',{}).get('body',{})
            if isinstance(suite,dict) and isinstance(suite.get('verification_receipt'),dict) else {})
        oracle_status=verification_body.get('status') if isinstance(verification_body,dict) else None
        if oracle_status not in {'confirmed_positive','matched_negative','not_evaluated'}:
            oracle_status=suite.get('status','blocked') if isinstance(suite,dict) else 'blocked'
        return {'status':'matched_suite_completed_evaluation_only' if passed else
                'matched_suite_blocked_evaluation_only',
            'task_status':self.store.get(task_id)['status'],'actions':len(role_sequence),
            'followup_dispatches':0,'evaluator_role_dispatches':len(completed),
            'feedback_action':feedback_action,'feedback_action_dispatched':False,
            'independent_oracle_status':oracle_status,
            'oracle_effect_gate':suite.get('effect_gate','blocked') if isinstance(suite,dict) else 'blocked',
            'oracle_block_reason':suite.get('reason') if isinstance(suite,dict) else None,
            'matched_suite_steps':completed,'model_detection_claim':False,
            'finding_status':'not_evaluated','accuracy_evaluated':False}

    def submit(self,task_id,*,visible_capture=None):
        target=self.validate_target(task_id)
        if self.dispatch_local_fixture_probes:
            if visible_capture is None:raise TaskError('visible_browser_capture_required')
            if (self.browser_execution_broker is None and
                    self.browser_http_execution_broker is None):
                raise TaskError('visible_browser_execution_broker_required')
            self.validate_visible_capture(task_id,visible_capture,expected_status='preflight')
        task=self.store.get(task_id)
        with self.lock:
            old=self.jobs.get(task_id)
            if old is not None and not old.done() and (task['config'].get('preflight_worker') or
                self.revisions[task_id]==task['revision']):return old
            future=self.executor.submit(self._run,task_id,target,visible_capture)
            self.jobs[task_id]=future;self.revisions[task_id]=task['revision'];return future
    def _run(self,task_id,target,visible_capture=None):
        token=None;worker=None;browser=None;playwright=None
        lease_stop=threading.Event();lease_thread=None
        try:
            token=self.store.claim_preflight(task_id)
            def keep_worker_lease():
                while not lease_stop.wait(20):
                    try:self.store.renew_preflight_worker(task_id,token)
                    except TaskConflict:return
                    except Exception:
                        # A transient storage error gets another chance; if the
                        # lease truly expires, the task store still prevents replay.
                        continue
            lease_thread=threading.Thread(target=keep_worker_lease,
                name='audit-preflight-lease-'+task_id[:8],daemon=True)
            lease_thread.start()
            claimed=self.store.check_preflight_worker(task_id,token)
            worker=self.model_factory(self.log_dir/(task_id+'-'+str(claimed['revision'])+'.log'))
            self.store.check_preflight_worker(task_id,token)
            if visible_capture is not None:
                from .audit_web_observation import collect_visible_baseline
                from .audit_preflight_history import collect_preflight_http_history
                observer_profile='closed_frontend_source_v1' if target.matched_suite else 'legacy_v1'
                capture=collect_visible_baseline(visible_capture,target,self.store,task_id,
                    observer_profile=observer_profile)
                if capture['receipt']['body'].get('capture_surface')=='electron_visible_browserview':
                    http_history=collect_preflight_http_history(self.store,capture)
                    # A signed planner sidecar leaves Model A/B input tokens unchanged.
                    capture['planner_http_history']=http_history
                script=next(row['source'] for row in visible_capture['scripts'] if row['path']=='/app.js')
                browser=None
            else:
                if self.dispatch_local_fixture_probes:
                    raise TaskError('visible_browser_capture_required')
                from playwright.sync_api import sync_playwright
                playwright=sync_playwright().start()
                browser=playwright.chromium.launch(channel='chrome',headless=True)
                observer_profile='closed_frontend_source_v1' if target.matched_suite else 'legacy_v1'
                capture=collect_baseline(browser,target,self.store,task_id,observer_profile=observer_profile)
                script=target.fetch('/app.js')['body']
            try:
                self.store.check_preflight_worker(task_id,token)
                receipts=worker.forward(script,baseline_capture=capture)
                self.store.record_runtime_evidence(task_id,'model_forward_receipts',
                    {'receipts':receipts},worker_token=token)
                task=self.store.check_preflight_worker(task_id,token)
                planner=self.planner_factory()
                receipt=planner.plan(task,capture,receipts)
                task=self.store.record_abstract_plan(task_id,receipt,worker_token=token)
                plan=receipt['body']['plan']
                if plan['action']=='ASK':
                    return {'status':'waiting_input','task_status':task['status'],'actions':0,
                        'finding_status':'not_evaluated'}
                if plan['action']=='ABSTAIN':
                    if task['status']=='preflight':
                        task=self.store.transition(task_id,'waiting_input',expected_revision=task['revision'])
                    return {'status':'abstained','task_status':task['status'],'actions':0,
                        'finding_status':'not_evaluated'}
                if not self.dispatch_local_fixture_probes:
                    if task['status']=='preflight':
                        task=self.store.transition(task_id,'waiting_input',expected_revision=task['revision'])
                    return {'status':'adapter_dispatch_disabled','task_status':task['status'],'actions':0,
                        'finding_status':'not_evaluated'}
                try:
                    adapter=self.adapter_factory(browser)
                    adapter.validate_intent(self.store,task_id,receipt,receipts,
                        target=target,capture=capture,source_script=script)
                except (TaskError,ValueError):
                    task=self.store.get(task_id)
                    if task['status']=='preflight':
                        task=self.store.transition(task_id,'waiting_input',expected_revision=task['revision'])
                    return {'status':'plan_not_supported','task_status':task['status'],'actions':0,
                        'finding_status':'not_evaluated'}
                from .audit_strategy_registry import (ACTIVE_SQL_GET_RESPONSE_SHAPE,
                    ACTIVE_SQL_POST_RESPONSE_SHAPE,
                    active_sql_profile_for_strategy,
                    DOM_FORM_DIALOG,DOM_FORM_SAFE_CONTROL,PROTOTYPE_OBJECT_EFFECT,
                    SOURCE_POST_DIALOG)
                grant=None
                selected=receipt['body']['plan']['rule_ir']
                if active_sql_profile_for_strategy(selected) is not None:
                    if self.browser_http_execution_broker is None:
                        task=self.store.get(task_id)
                        if task['status']=='preflight':
                            task=self.store.transition(task_id,'waiting_input',expected_revision=task['revision'])
                        return {'status':'http_adapter_unavailable','task_status':task['status'],'actions':0,
                            'finding_status':'not_evaluated'}
                    first=adapter.execute_active_probe_plan(self.store,task_id,receipt,receipts,
                        target,capture,script,self.browser_http_execution_broker,
                        operator_confirmed=True,worker_token=token,defer_completion=True)
                    execution=first['candidate_execution'];grant=first['grant']
                    self.store.record_sql_feedback_candidate(task_id,grant,receipt,execution)
                    try:
                        feedback=planner.plan_feedback(self.store,task_id,capture,receipts,receipt,execution)
                        task=self.store.record_feedback_plan(task_id,feedback)
                    except Exception as error:
                        failure_class=self._feedback_failure_class(error)
                        try:
                            self.store.record_feedback_plan_failure(task_id,receipt,execution,failure_class)
                        except (TaskConflict,TaskError):
                            task=self.store.get(task_id)
                            return {'status':'feedback_replan_interrupted','task_status':task['status'],
                                'actions':first['actions'],'followup_dispatches':0,
                                'feedback_failure_class':failure_class,
                                'finding_status':'not_evaluated','accuracy_evaluated':False}
                        task=self._finish_partial(task_id)
                        return {'status':'feedback_replan_failed','task_status':task['status'],
                            'actions':first['actions'],'followup_dispatches':0,
                            'feedback_failure_class':failure_class,
                            'evidence_sha256':digest(execution['body']),
                            'finding_status':'not_evaluated','accuracy_evaluated':False}
                    feedback_action=feedback['body']['plan']['action']
                    if feedback_action=='ASK':
                        task=self.store.get(task_id)
                        return {'status':'waiting_input_after_feedback','task_status':task['status'],
                            'actions':first['actions'],'followup_dispatches':0,
                            'feedback_action':feedback_action,'feedback_action_dispatched':False,
                            'finding_status':'not_evaluated','accuracy_evaluated':False}
                    if feedback_action=='ABSTAIN':
                        self._record_single_observation_verdict(task_id,target)
                        task=self._finish_partial(task_id)
                        return {'status':'probe_observed_abstained','task_status':task['status'],
                            'actions':first['actions'],'followup_dispatches':0,
                            'feedback_action':feedback_action,'feedback_action_dispatched':False,
                            'finding_status':'not_evaluated','accuracy_evaluated':False}
                    from .audit_strategy_registry import active_sql_profile_for_strategy
                    if (feedback_action not in {'ASSEMBLE','REPAIR'} or
                            active_sql_profile_for_strategy(feedback['body']['plan'].get('rule_ir'))!=
                                target.attestation.get('fixture_profile') or
                            feedback['body'].get('strategy_changed') is not True):
                        task=self._finish_partial(task_id)
                        return {'status':'feedback_plan_not_executable','task_status':task['status'],
                            'actions':first['actions'],'followup_dispatches':0,
                            'feedback_action':feedback_action,'feedback_action_dispatched':False,
                            'finding_status':'not_evaluated','accuracy_evaluated':False}
                    successor=None;previous_target=target
                    existing_action_ids={row['id'] for row in self.store.action_list(task_id)}
                    try:
                        successor=self._fresh_matched_peer(previous_target)
                        next_grant=issue_feedback_preflight(self.store.get(task_id),successor,
                            grant,feedback,execution,parent_plan=receipt)
                        self.store.rebind_sql_feedback_preflight(task_id,grant,next_grant,
                            feedback,execution)
                        self._owned_fixture_targets.append(successor)
                        target=successor
                        previous_target.close()
                        followup=adapter.execute_active_probe_plan(self.store,task_id,feedback,receipts,
                            target,capture,script,self.browser_http_execution_broker,
                            operator_confirmed=True,worker_token=token,
                            preflight_grant=next_grant,parent_plan=receipt,parent_execution=execution)
                    except Exception as error:
                        if successor is not None and successor not in self._owned_fixture_targets:
                            try:successor.close()
                            except Exception:pass
                        task=self.store.get(task_id);actions=self.store.action_list(task_id)
                        if task['status'] in RUNNING:task=self._finish_partial(task_id)
                        observed=sum(row['status']=='observed' for row in actions)
                        unresolved=sum(row['status'] in {'dispatched','unknown_outcome'} for row in actions)
                        return {'status':'execution_outcome_unknown' if unresolved else 'feedback_followup_rejected',
                            'task_status':task['status'],'actions':observed,
                            'followup_dispatches':sum(row['status']!='proposed' for row in actions
                                if row['id'] not in existing_action_ids),
                            'unresolved_actions':unresolved,
                            'feedback_failure_class':self._feedback_failure_class(error),
                            'feedback_failure_code':self._feedback_failure_code(error),
                            'feedback_action':feedback_action,'feedback_action_dispatched':
                                any(row['status']!='proposed' for row in actions
                                    if row['id'] not in existing_action_ids),
                            'finding_status':'not_evaluated','accuracy_evaluated':False}
                    task=self.store.get(task_id)
                    if task['status'] in RUNNING:task=self._finish_partial(task_id)
                    return {'status':'active_probe_feedback_followup_observed',
                        'task_status':task['status'],'actions':first['actions']+followup['actions'],
                        'followup_dispatches':1,'feedback_action':feedback_action,
                        'feedback_action_dispatched':True,
                        'first_summary_evidence_sha256':first['summary_receipt']['body']['scanner_evidence_sha256'],
                        'followup_summary_evidence_sha256':followup['scanner_evidence_sha256'],
                        'finding_status':'not_evaluated','accuracy_evaluated':False,
                        'model_detection_claim':False}
                elif selected in (DOM_FORM_DIALOG,PROTOTYPE_OBJECT_EFFECT):
                    if self.browser_execution_broker is None:
                        task=self.store.get(task_id)
                        if task['status']=='preflight':
                            task=self.store.transition(task_id,'waiting_input',expected_revision=task['revision'])
                        return {'status':'plan_not_supported','task_status':task['status'],'actions':0,
                            'finding_status':'not_evaluated'}
                    execution,grant=self.browser_execution_broker.execute_plan(
                        self.store,task_id,receipt,receipts,target,return_grant=True,
                        capture=capture,source_script=script)
                elif selected==SOURCE_POST_DIALOG:
                    if self.browser_http_execution_broker is None:
                        task=self.store.get(task_id)
                        if task['status']=='preflight':
                            task=self.store.transition(task_id,'waiting_input',expected_revision=task['revision'])
                        return {'status':'http_adapter_unavailable','task_status':task['status'],'actions':0,
                            'finding_status':'not_evaluated'}
                    execution,grant=adapter.execute_http_plan(self.store,task_id,receipt,receipts,target,
                        capture,script,self.browser_http_execution_broker,return_grant=True)
                else:
                    raise TaskError('source_bound_adapter_missing')
                try:
                    feedback=planner.plan_feedback(self.store,task_id,capture,receipts,receipt,execution)
                    task=self.store.record_feedback_plan(task_id,feedback)
                except Exception as error:
                    failure_class=self._feedback_failure_class(error)
                    try:
                        self.store.record_feedback_plan_failure(task_id,receipt,execution,failure_class)
                    except (TaskConflict,TaskError):
                        task=self.store.get(task_id)
                        return {'status':'feedback_replan_interrupted','task_status':task['status'],
                            'actions':1,'followup_dispatches':0,'feedback_failure_class':failure_class,
                            'finding_status':'not_evaluated','accuracy_evaluated':False}
                    task=self._finish_partial(task_id)
                    return {'status':'feedback_replan_failed','task_status':task['status'],
                        'actions':1,'followup_dispatches':0,'feedback_failure_class':failure_class,
                        'evidence_sha256':digest(execution['body']),
                        'finding_status':'not_evaluated','accuracy_evaluated':False}
                action=feedback['body']['plan']['action']
                if self.run_matched_oracle_suite:
                    try:
                        # The independent fixed-role suite is not authorized by
                        # the model's feedback plan. It starts from the observed
                        # candidate and owns its remaining allowlisted roles.
                        return self._run_matched_oracle_suite(task_id,target,grant,execution,
                            feedback_action=action)
                    except Exception as error:
                        task=self.store.get(task_id)
                        if task['status'] in RUNNING:task=self._finish_partial(task_id)
                        actions=self.store.action_list(task_id)
                        return {'status':'matched_suite_failed_evaluation_only',
                            'task_status':task['status'],'actions':sum(
                                row['status']=='observed' for row in actions),
                            'followup_dispatches':0,'evaluator_role_dispatches':0,
                            'feedback_action':action,'feedback_action_dispatched':False,
                            'failure_class':self._feedback_failure_class(error),
                            'finding_status':'not_evaluated','accuracy_evaluated':False}
                if action=='ABSTAIN':
                    # A range that runs a single observation can still have it graded independently.
                    # The verdict is `candidate` with no suite schema: it can correlate a location but
                    # can never confirm a vulnerability.
                    self._record_single_observation_verdict(task_id,target)
                    task=self._finish_partial(task_id)
                    status='probe_observed_abstained'
                elif action=='ASK':
                    status='waiting_input_after_feedback'
                elif (action in {'ASSEMBLE','REPAIR'} and
                      feedback['body']['plan'].get('rule_ir')==DOM_FORM_SAFE_CONTROL and
                      self.browser_execution_broker is not None and grant is not None):
                    followup=None;successor=None;previous_target=target
                    try:
                        # Reuse the already-bound loopback origin, but never the
                        # candidate container: stop its relay, start a clean peer,
                        # rotate the grant, then retire the old container.
                        successor=self._fresh_matched_peer(target)
                        next_grant=issue_feedback_preflight(self.store.get(task_id),successor,
                            grant,feedback,execution)
                        self.store.rebind_feedback_preflight(task_id,grant,next_grant,feedback,execution)
                        self._owned_fixture_targets.append(successor)
                        target=successor
                        previous_target.close()
                        followup=self.browser_execution_broker.execute_feedback_plan(
                            self.store,task_id,feedback,receipts,target,capture,script,
                            receipt,execution,next_grant)
                    except Exception as error:
                        if successor is not None and successor not in self._owned_fixture_targets:
                            try:successor.close()
                            except Exception:pass
                        task=self.store.get(task_id);actions=self.store.action_list(task_id)
                        if task['status'] in RUNNING:task=self._finish_partial(task_id)
                        observed=sum(row['status']=='observed' for row in actions)
                        unresolved=sum(row['status'] in {'dispatched','unknown_outcome'} for row in actions)
                        followup_rows=actions[1:]
                        dispatched=sum(row['status']!='proposed' for row in followup_rows)
                        return {'status':'execution_outcome_unknown' if unresolved else 'feedback_followup_rejected',
                            'task_status':task['status'],'actions':observed,
                            'followup_dispatches':dispatched,'unresolved_actions':unresolved,
                            'feedback_failure_class':self._feedback_failure_class(error),
                            'feedback_failure_code':self._feedback_failure_code(error),
                            'feedback_action':action,'feedback_action_dispatched':bool(dispatched),
                            'finding_status':'not_evaluated',
                            'accuracy_evaluated':False}
                    task=self.store.get(task_id)
                    if task['status'] in RUNNING:task=self._finish_partial(task_id)
                    return {'status':'feedback_followup_observed','task_status':task['status'],
                        'actions':2,'followup_dispatches':1,'feedback_action':action,
                        'feedback_action_dispatched':True,
                        'evidence_sha256':digest(execution['body']),
                        'followup_evidence_sha256':digest(followup['body']),
                        'finding_status':'not_evaluated','accuracy_evaluated':False}
                else:
                    # Only a distinct, source-bound adapter can be followed;
                    # unsupported repair plans remain advisory evidence.
                    task=self._finish_partial(task_id)
                    status='feedback_plan_not_executable'
                return {'status':status,'task_status':task['status'],
                    'actions':1,'followup_dispatches':0,'feedback_action':action,
                    'evidence_sha256':digest(execution['body']),
                    'finding_status':'not_evaluated','accuracy_evaluated':False}
            finally:
                # The outer finally also covers failures during baseline setup.
                if browser is not None:
                    try:browser.close()
                    except Exception:pass
                    browser=None
                if playwright is not None:
                    try:playwright.stop()
                    except Exception:pass
                    playwright=None
        except TaskConflict:
            try:
                task=self.store.get(task_id);actions=self.store.action_list(task_id)
            except Exception:
                task=None;actions=[]
            unresolved=sum(row['status'] in {'dispatched','unknown_outcome'} for row in actions)
            observed=sum(row['status']=='observed' for row in actions)
            if task is not None and task['status'] in RUNNING:
                try:task=self._finish_partial(task_id)
                except TaskConflict:task=self.store.get(task_id)
            return {'status':'execution_outcome_unknown' if unresolved else 'interrupted',
                'task_status':task['status'] if task else 'unknown','actions':observed,
                'unresolved_actions':unresolved,'finding_status':'not_evaluated'}
        except Exception as error:
            if token:
                try:self.store.fail_preflight_worker(task_id,token,
                    failure=_failure_detail(error))
                except TaskConflict:pass
            try:
                task=self.store.get(task_id);actions=self.store.action_list(task_id)
            except Exception:
                task=None;actions=[]
            unresolved=sum(row['status'] in {'dispatched','unknown_outcome'} for row in actions)
            observed=sum(row['status']=='observed' for row in actions)
            if (task is not None and task['status'] in RUNNING and
                    (unresolved or observed)):
                try:task=self._finish_partial(task_id)
                except TaskConflict:task=self.store.get(task_id)
            if (task is not None and not unresolved and not observed and
                    task['status'] in {'preflight','discovering','analyzing','validating'}):
                try:task=self.store.transition(task_id,'failed',expected_revision=task['revision'])
                except TaskConflict:task=self.store.get(task_id)
            return {'status':'execution_outcome_unknown' if unresolved else 'failed',
                'task_status':task['status'] if task else 'unknown','actions':observed,
                'unresolved_actions':unresolved,
                'failure_class':(self._feedback_failure_class(error)
                    if isinstance(error,(PlannerError,TaskError,TaskConflict)) else type(error).__name__),
                'finding_status':'not_evaluated'}
        finally:
            lease_stop.set()
            if lease_thread is not None:lease_thread.join(timeout=5)
            if token:
                try:self.store.release_preflight_worker(task_id,token)
                except (TaskConflict,TaskError):pass
                except Exception:
                    # Leave a failed release to expire naturally; never turn a
                    # completed/unknown action into a replay opportunity.
                    pass
            if browser is not None:
                try:browser.close()
                except Exception:pass
            if playwright is not None:
                try:playwright.stop()
                except Exception:pass
            if worker:worker.close()
    def close(self):
        self.executor.shutdown(wait=True,cancel_futures=True)
        for target in self._owned_fixture_targets:
            try:target.close()
            except Exception:pass
        self._owned_fixture_targets.clear()
