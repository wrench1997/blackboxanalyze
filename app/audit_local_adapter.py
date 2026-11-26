"""Fixed DOM-submit canary adapter. Raw wire never comes from model output."""
import hashlib
import secrets
from .audit_runtime_contract import digest,verify_execution_grant,seal_execution
from .audit_fixture_profiles import is_dom_matched_suite_profile

class LocalBrowserAdapter:
    def __init__(self,browser):self.browser=browser
    def specification(self,target,*,ask=False,control=None):
        if ask:
            if control not in (None,'ask'):raise ValueError('adapter_control_mismatch')
            role='observe_only';variant='observation-only'
        elif control in (None,'candidate'):
            role='dom_submit' if control is None else 'dom_submit_candidate'
            variant='inert-alert-canary-v1'
        elif control=='reference':
            role='dom_submit_reference';variant='inert-alert-canary-v1'
        elif control=='negative':
            role='dom_submit_hard_negative';variant='matched-safe-path-v1'
        else:raise ValueError('unknown_adapter_control')
        if control in {'reference','negative'} and not getattr(target,'matched_suite',False):
            raise ValueError('matched_suite_fixture_required')
        return dict(adapter_ref='local-dom-canary-v1',target_origin=target.origin,
            role_ref=role,
            input_hash=digest({'variant':variant}),
            effect_class='readonly')
    def execute(self,store,task_id,action,grant,target):
        task=store.get(task_id)
        role=action['spec'].get('role_ref')
        controls={'dom_submit':None,'dom_submit_candidate':'candidate',
            'dom_submit_reference':'reference','dom_submit_hard_negative':'negative',
            # The prototype fixture speaks its own reviewed role names but the same three controls.
            'prototype_submit_candidate':'candidate','prototype_submit_reference':'reference',
            'prototype_submit_hard_negative':'negative',
            'observe_only':'ask'}
        if role not in controls:raise ValueError('adapter_scope_or_spec_mismatch')
        ask=role=='observe_only';control=controls[role]
        # The prototype profile's reviewed spec (adapter_ref/effect_class) comes from its own
        # specification-only adapter, so `execute` must compare against that source -- otherwise a
        # perfectly valid prototype action is rejected as `adapter_scope_or_spec_mismatch`.
        spec_source=self.specification
        if getattr(target,'fixture_profile',None)=='prototype_matched_suite_v1':
            spec_source=PrototypeEffectBrowserAdapter().specification
        if (not verify_execution_grant(grant,task) or target.session_id!=grant['body']['session_id']
            or action['spec']!=spec_source(target,ask=ask,control=control)):
            raise ValueError('adapter_scope_or_spec_mismatch')
        store.dispatch_local(task_id,action['id'],grant)
        nonce='bba-'+secrets.token_hex(12)
        # Harmless evaluator-owned callback, no external address or data access.
        canary='<img src="/missing" onerror="alert(\''+nonce+'\')">'
        context=self.browser.new_context(service_workers='block')
        dialogs=[];blocked=[]
        # The reviewed `dom_post_matched_suite_v1` fixture POSTs to its own `/echo` route
        # (`DOM_POST_BROWSER_REQUESTS`), so that one route must stay reachable for that profile --
        # otherwise this adapter's own filter aborts the POST, `blocked_requests` becomes 1 and the
        # receipt can never carry the `http_exchange` the profile contract demands.  Every other URL
        # outside the reviewed set is still hashed and aborted.
        allowed_urls={target.origin+'/',target.origin+'/app.js',target.origin+'/missing'}
        if getattr(target,'fixture_profile',None)=='dom_post_matched_suite_v1':
            allowed_urls.add(target.origin+'/echo')
        try:
            context.route('**/*',lambda route:route.continue_() if route.request.url in
                allowed_urls
                else (blocked.append(hashlib.sha256(route.request.url.encode()).hexdigest()),route.abort())[-1])
            page=context.new_page()
            def dialog_handler(dialog):dialogs.append(dialog.message);dialog.dismiss()
            page.on('dialog',dialog_handler)
            page.goto(target.origin+'/',wait_until='networkidle',timeout=30000)
            if page.locator('#result').text_content()!='' or dialogs:raise ValueError('fresh_browser_baseline_dirty')
            baseline={'result_empty':True,'dialogs':0,'source_sha256':target.script_sha256}
            script=page.locator('script').get_attribute('src')
            if script!='/app.js':raise ValueError('script_surface_changed')
            # Observe the exact HTTP bytes the browser received, not a fixture label.
            response=context.request.get(target.origin+'/app.js')
            actual_sha=hashlib.sha256(response.body()).hexdigest()
            if response.status!=200 or actual_sha!=target.script_sha256:raise ValueError('browser_source_hash_mismatch')
            # `#sink-mode` exists in both reviewed pages, but with *different option sets*: the dom
            # suites use `unsafe`/`safe`, the prototype page uses `candidate`/`reference`/`safe`.
            # Selecting `unsafe` on the prototype page is what timed out earlier -- it is a wrong
            # option value, not a missing control.
            if getattr(target,'fixture_profile',None) in {'dom_matched_suite_v1','dom_post_matched_suite_v1'}:
                expected_mode='safe' if control=='negative' else 'unsafe'
                page.locator('#sink-mode').select_option(expected_mode)
                if page.locator('#sink-mode').input_value()!=expected_mode:
                    raise ValueError('matched_suite_control_selection_failed')
            elif getattr(target,'fixture_profile',None)=='prototype_matched_suite_v1':
                prototype_mode={'candidate':'candidate','reference':'reference'}.get(control,'safe')
                page.locator('#sink-mode').select_option(prototype_mode)
                if page.locator('#sink-mode').input_value()!=prototype_mode:
                    raise ValueError('matched_suite_control_selection_failed')
            # `dom_post_matched_suite_v1` requires every receipt to carry a hash/shape receipt for the
            # one allowlisted POST (`valid_dom_post_http_exchange`).  Record it from the browser's own
            # response -- never synthesise it -- and record the explicit `not_observed` shape when the
            # lane is an observe-only ASK probe, which the same contract mandates.
            exchange_not_observed={'state':'not_observed','method':None,'route':None,'status_code':None,
                'redirected':None,'content_type':None,'request_bytes':None,'response_bytes':None,
                'request_sha256':None,'response_sha256':None,
                'raw_request_persisted':False,'raw_response_persisted':False}
            dom_post=getattr(target,'fixture_profile',None)=='dom_post_matched_suite_v1'
            exchange=dict(exchange_not_observed)
            def _dom_post_exchange(response):
                request_body=response.request.post_data_buffer or b''
                response_body=response.body()
                return {'state':'observed','method':'POST','route':'/echo',
                    'status_code':response.status,'redirected':False,
                    'content_type':(response.headers.get('content-type') or '').split(';')[0].strip().lower(),
                    'request_bytes':len(request_body),'response_bytes':len(response_body),
                    'request_sha256':hashlib.sha256(request_body).hexdigest(),
                    'response_sha256':hashlib.sha256(response_body).hexdigest(),
                    'raw_request_persisted':False,'raw_response_persisted':False}
            if not ask:
                def submit():
                    page.locator('#value').fill(canary);page.locator('button').click()
                if dom_post:
                    try:
                        with page.expect_response(lambda r: r.url==target.origin+'/echo' and
                                r.request.method=='POST',timeout=5000) as captured:
                            submit()
                        exchange=_dom_post_exchange(captured.value)
                    except Exception:
                        # A miss must be reported as `not_observed`, not raised: the oracle decides.
                        exchange=dict(exchange_not_observed)
                else:
                    submit()
                # Wait for the *effect* instead of a fixed sleep.  The unsafe arm alerts from the
                # canary's `onerror` (i.e. after `/missing` fails to load) and the safe arm writes the
                # canary into `#result`; both are asynchronous.  A flat 500 ms was measured to be too
                # short on a loaded machine: one candidate replay recorded `dialog_count=0` while the
                # identical next replay recorded 1, which made the lane `incomplete` and blocked the
                # whole suite.  This still only *observes*; a genuine no-effect still ends as 0.
                deadline_ms=0
                while deadline_ms<5000 and not dialogs and page.locator('#result').text_content()!=canary:
                    page.wait_for_timeout(50);deadline_ms+=50
            observation={'baseline':baseline,'submitted':not ask,'dialog_count':len(dialogs),
                'expected_dialog_matches':sum(x==nonce for x in dialogs),
                'result_text_is_canary':page.locator('#result').text_content()==canary,
                'blocked_requests':len(blocked),'browser_source_sha256':actual_sha,
                'http_exchange':exchange,
                'transport_method':'GET','interaction':'none' if ask else 'DOM_form_submit',
                'fresh_browser_context':True,'probe_nonce_sha256':hashlib.sha256(nonce.encode()).hexdigest()}
            receipt=seal_execution(dict(task_id=task_id,action_id=action['id'],spec_sha256=action['spec_sha256'],
                preflight_sha256=digest(grant['body']),session_id=target.session_id,
                target_attestation=target.attestation,observation=observation))
            store.record_local_result(task_id,action['id'],receipt)
            return receipt
        finally:context.close()


class PrototypeEffectBrowserAdapter:
    """Specification-only adapter for the fixed disposable prototype fixture."""
    _ROLES = {
        'candidate': ('prototype_submit_candidate', 'prototype-object-candidate-v1'),
        'reference': ('prototype_submit_reference', 'prototype-object-reference-v1'),
        'negative': ('prototype_submit_hard_negative', 'prototype-object-repaired-negative-v1'),
        'ask': ('observe_only', 'observation-only'),
    }

    def specification(self, target, *, ask=False, control=None):
        from .audit_fixture_profiles import is_prototype_matched_suite_profile
        if (type(ask) is not bool or
                not is_prototype_matched_suite_profile(getattr(target, 'fixture_profile', None)) or
                not is_prototype_matched_suite_profile(
                    getattr(target, 'attestation', {}).get('fixture_profile'))):
            raise ValueError('prototype_fixture_required')
        if ask:
            if control not in (None, 'ask'):
                raise ValueError('adapter_control_mismatch')
            selected='ask'
        else:
            selected=control or 'candidate'
            if selected not in {'candidate', 'reference', 'negative'}:
                raise ValueError('unknown_adapter_control')
        role, variant=self._ROLES[selected]
        return {'adapter_ref':'local-prototype-canary-v1',
            'target_origin':target.origin,'role_ref':role,
            'input_hash':digest({'variant':variant}),'effect_class':'readonly'}

class PlanBoundBrowserAdapter(LocalBrowserAdapter):
    """Bind actual persisted DeepSeek intent to reviewed local DOM/HTTP adapters.

    No action fallback, effect label, model-score threshold, or arbitrary wire.
    The evaluator preflight still owns target permission independently of intent.
    """
    def validate_intent(self,store,task_id,plan,receipts,*,target=None,capture=None,source_script=None):
        import time
        from .audit_runtime_contract import verify_signed,validate_baseline_pair
        from .audit_abstract_planner import validate_plan
        from .audit_strategy_registry import (ACTIVE_SQL_GET_RESPONSE_SHAPE,
            ACTIVE_SQL_POST_RESPONSE_SHAPE,
            active_sql_strategies_for_profile,active_sql_profile_for_strategy,active_sql_probe_variant,
            DOM_FORM_DIALOG,PROTOTYPE_OBJECT_EFFECT,SOURCE_POST_DIALOG,
            is_registered_strategy_list,strategies_for_baseline,validate_strategy_ref_binding)
        task=store.get(task_id)
        if not verify_signed(plan,'abstract_planner'):raise ValueError('untrusted_execution_plan')
        b=plan['body']
        if (task['status']!='preflight' or b.get('task_id')!=task_id or
            b.get('revision')!=task['revision']-1 or b.get('expires_at',0)<=time.time()):
            raise ValueError('stale_execution_plan')
        if b.get('plan_sha256')!=digest(b.get('plan')) or b.get('execution_authorized') is not False:
            raise ValueError('execution_plan_integrity')
        if b.get('missing_axes'):raise ValueError('execution_observation_missing')
        strategies=b.get('available_strategies')
        if (not is_registered_strategy_list(strategies) or
                b.get('available_strategies_sha256')!=digest(strategies) or
                b['plan']['rule_ir'] not in strategies):
            raise ValueError('execution_strategy_not_source_bound')
        if not validate_strategy_ref_binding(b):
            raise ValueError('execution_strategy_ref_unbound')
        validate_plan(b['plan'],b['missing_axes'])
        if b['plan']['action'] not in {'ASSEMBLE','REPAIR'}:
            raise ValueError('plan_not_executable')
        selected_sql_profile=active_sql_profile_for_strategy(b['plan']['rule_ir'])
        if selected_sql_profile is not None:
            from .audit_fixture_profiles import (is_active_probe_sql_get_profile,
                is_active_probe_sql_post_profile)
            from .audit_web_observation import verify_baseline
            import hashlib
            active_get=selected_sql_profile=='active_probe_sql_get_v1'
            active_post=selected_sql_profile=='active_probe_sql_post_v1'
            expected_profile=('active_probe_sql_get_v1' if active_get else
                'active_probe_sql_post_v1')
            expected_profile_check=(is_active_probe_sql_get_profile if active_get else
                is_active_probe_sql_post_profile)
            expected_target_flag='active_probe_sql_get' if active_get else 'active_probe_sql_post'
            baseline_strategies=(strategies_for_baseline(capture)
                if isinstance(capture,dict) else [])
            legacy_broad=(b['plan']['rule_ir'] in (ACTIVE_SQL_GET_RESPONSE_SHAPE,
                ACTIVE_SQL_POST_RESPONSE_SHAPE) and
                b.get('available_strategies')==[b['plan']['rule_ir']])
            current_variant=(b['plan']['rule_ir'] in baseline_strategies and
                b.get('available_strategies')==baseline_strategies)
            if (target is None or capture is None or source_script is None or
                    not expected_profile_check(getattr(target,'fixture_profile',None)) or
                    not expected_profile_check(target.attestation.get('fixture_profile')) or
                    getattr(target,expected_target_flag,False) is not True or
                    not target.verify_identity() or
                    not verify_signed(capture.get('receipt'),'web_baseline_observation') or
                    not verify_baseline(capture,source_script,task_id) or
                    capture['receipt']['body'].get('fixture_profile')!=expected_profile or
                    capture['receipt']['body'].get('source_sha256')!=target.script_sha256 or
                    hashlib.sha256(source_script.encode()).hexdigest()!=target.script_sha256 or
                    not (legacy_broad or current_variant) or
                    (not legacy_broad and
                     b.get('available_strategies')!=active_sql_strategies_for_profile(expected_profile))):
                raise ValueError('active_sql_get_capture_or_target_unbound')
        elif b['plan']['rule_ir']==PROTOTYPE_OBJECT_EFFECT:
            from .audit_fixture_profiles import is_prototype_matched_suite_profile
            from .audit_web_observation import verify_baseline
            import hashlib
            # Bind to the target's *own* reviewed profile name instead of hardcoding the prototype
            # one.  A range that serves a real library is a prototype-style fixture with a different
            # name; every other check below (signed capture, script-hash binding, attestation,
            # strategy binding) stays exactly as strict as before.
            profile=(getattr(target,'fixture_profile',None) or 'prototype_matched_suite_v1')
            baseline_strategies=(strategies_for_baseline(capture)
                if isinstance(capture,dict) else [])
            if (target is None or capture is None or source_script is None or
                    not (getattr(target,'prototype_suite',False) is True or
                         getattr(target,'cve_range',False) is True) or
                    not is_prototype_matched_suite_profile(getattr(target,'fixture_profile',None)) or
                    not is_prototype_matched_suite_profile(target.attestation.get('fixture_profile')) or
                    target.attestation.get('network')!='none' or
                    target.attestation.get('readonly_root') is not True or
                    target.attestation.get('mounts')!=[] or
                    not target.verify_identity() or
                    not verify_signed(capture.get('receipt'),'web_baseline_observation') or
                    not verify_baseline(capture,source_script,task_id) or
                    capture['receipt']['body'].get('fixture_profile')!=profile or
                    capture['receipt']['body'].get('source_sha256')!=target.script_sha256 or
                    hashlib.sha256(source_script.encode()).hexdigest()!=target.script_sha256 or
                    baseline_strategies!=[dict(PROTOTYPE_OBJECT_EFFECT)] or
                    b.get('available_strategies')!=baseline_strategies):
                raise ValueError('prototype_capture_or_target_unbound')
        elif b['plan']['rule_ir']==SOURCE_POST_DIALOG:
            from .audit_web_observation import verify_baseline
            import hashlib
            if (target is None or capture is None or source_script is None or
                    getattr(target,'fixture_profile',None)!='http_post_matched_suite_v1' or
                    target.attestation.get('fixture_profile')!='http_post_matched_suite_v1' or
                    not target.verify_identity() or
                    not verify_signed(capture.get('receipt'),'web_baseline_observation') or
                    not verify_baseline(capture,source_script,task_id) or
                    capture['receipt']['body'].get('fixture_profile')!='http_post_matched_suite_v1' or
                    capture['receipt']['body'].get('source_sha256')!=target.script_sha256 or
                    hashlib.sha256(source_script.encode()).hexdigest()!=target.script_sha256 or
                    strategies_for_baseline(capture)!=[SOURCE_POST_DIALOG]):
                raise ValueError('source_post_capture_or_target_unbound')
        elif b['plan']['rule_ir']!=DOM_FORM_DIALOG:
            raise ValueError('plan_not_supported_by_registered_adapter')
        if len(receipts)!=2 or any(not verify_signed(r,'model_forward') for r in receipts):
            raise ValueError('untrusted_execution_model_pair')
        validate_baseline_pair(receipts,task,recorded=True)
        from .audit_task_store import _abstract_receipt_event_body
        rows=store.event_list(task_id)
        plans=[_abstract_receipt_event_body(r['payload']) for r in rows if r['type']=='abstract_plan']
        models=[r['payload']['receipts'] for r in rows if r['type']=='model_forward_receipts']
        if (not plans or plans[-1]!=b or not models or models[-1]!=[r['body'] for r in receipts]
            or b.get('model_receipt_hashes')!=[digest(r['body']) for r in receipts]):
            raise ValueError('execution_plan_ledger_binding')
        return task

    def validate_feedback_intent(self,store,task_id,feedback_plan,receipts,*,target,capture,
                                 source_script,parent_plan,execution):
        """Authorize only the registered DOM matched-safe control after a real observation."""
        import hashlib,time
        from .audit_runtime_contract import verify_signed
        from .audit_abstract_planner import build_feedback_context,validate_plan
        from .audit_strategy_registry import (DOM_FORM_DIALOG,DOM_FORM_SAFE_CONTROL,
            validate_strategy_ref_binding)
        from .audit_web_observation import verify_baseline
        from .audit_task_store import RUNNING,_abstract_receipt_event_body
        if (not verify_signed(feedback_plan,'abstract_feedback_plan') or
                not verify_signed(parent_plan,'abstract_planner') or
                not verify_signed(execution,'adapter_execution')):
            raise ValueError('untrusted_feedback_execution_plan')
        task=store.get(task_id);body=feedback_plan['body'];parent=parent_plan['body']
        prior_target=execution['body'].get('target_attestation',{})
        current_target=target.attestation if target is not None else {}
        immutable_target_fields=('image_id','target_implementation_sha256','page_sha256',
            'source_sha256','fixture_profile')
        if (task['status'] not in RUNNING or body.get('task_id')!=task_id or
                body.get('expires_at',0)<=time.time() or
                body.get('execution_authorized') is not False or
                body.get('finding_status')!='not_evaluated' or
                body.get('new_model_forwards')!=0 or
                not is_dom_matched_suite_profile(getattr(target,'fixture_profile',None)) or
                not is_dom_matched_suite_profile(target.attestation.get('fixture_profile')) or
                target.verify_identity() is not True or
                not verify_signed(capture.get('receipt'),'web_baseline_observation') or
                not verify_baseline(capture,source_script,task_id) or
                not is_dom_matched_suite_profile(capture['receipt']['body'].get('fixture_profile')) or
                capture['receipt']['body'].get('source_sha256')!=target.script_sha256 or
                hashlib.sha256(source_script.encode()).hexdigest()!=target.script_sha256 or
                parent.get('task_id')!=task_id or parent.get('plan',{}).get('rule_ir')!=DOM_FORM_DIALOG or
                execution['body'].get('session_id')==target.session_id or
                prior_target.get('container_id')==current_target.get('container_id') or
                any(not isinstance(prior_target.get(field),str) or not prior_target[field] or
                    current_target.get(field)!=prior_target[field] for field in immutable_target_fields) or
                current_target.get('session_id')!=target.session_id or
                current_target.get('network')!='none' or current_target.get('readonly_root') is not True or
                current_target.get('mounts')!=[] or
                len(store.action_list(task_id))!=1):
            raise ValueError('feedback_execution_scope_mismatch')
        context,_,binding=build_feedback_context(store,task_id,capture,receipts,parent_plan,execution)
        strategies=context['available_strategies']
        if (strategies!=[DOM_FORM_SAFE_CONTROL] or
                body.get('parent_plan_sha256')!=binding['parent_plan_sha256'] or
                body.get('execution_sha256')!=binding['execution_sha256'] or
                body.get('action_id')!=binding['action_id'] or
                body.get('feedback_sha256')!=binding['feedback_sha256'] or
                body.get('input_sha256')!=context['input_sha256'] or
                body.get('model_receipt_hashes')!=[digest(r['body']) for r in receipts] or
                body.get('available_strategies')!=strategies or
                body.get('available_strategies_sha256')!=digest(strategies) or
                not validate_strategy_ref_binding(body) or
                body.get('plan_sha256')!=digest(body.get('plan'))):
            raise ValueError('feedback_execution_binding_mismatch')
        validate_plan(body['plan'],body.get('missing_axes'))
        if (body['plan']['action'] not in {'ASSEMBLE','REPAIR'} or
                body['plan']['rule_ir']!=DOM_FORM_SAFE_CONTROL or
                body.get('strategy_changed') is not True):
            raise ValueError('feedback_strategy_not_executable')
        from .audit_task_store import _abstract_receipt_event_body
        saved=[_abstract_receipt_event_body(row['payload']) for row in store.event_list(task_id)
            if row['type']=='abstract_feedback_plan']
        if not saved or saved[-1]!=body:
            raise ValueError('feedback_execution_plan_not_committed')
        return task

    def validate_sql_feedback_intent(self,store,task_id,feedback_plan,receipts,*,target,
                                     capture,source_script,parent_plan,execution,grant):
        """Require a committed SQL feedback plan and its freshly rebound target."""
        import hashlib,time
        from .audit_runtime_contract import (verify_signed,verify_execution_grant,digest)
        from .audit_abstract_planner import build_feedback_context,validate_plan
        from .audit_strategy_registry import (active_sql_profile_for_strategy,
            is_registered_strategy_list,validate_strategy_ref_binding)
        from .audit_fixture_profiles import (is_active_probe_sql_get_profile,
            is_active_probe_sql_post_profile)
        from .audit_web_observation import verify_baseline
        from .audit_task_store import (RUNNING,_abstract_receipt_event_body,
            _sql_feedback_setup_receipts_valid)

        if (not verify_signed(feedback_plan,'abstract_feedback_plan') or
                not verify_signed(parent_plan,'abstract_planner') or
                not verify_signed(execution,'adapter_execution') or
                not verify_signed(grant,'local_preflight')):
            raise ValueError('untrusted_sql_feedback_lineage')
        task=store.get(task_id);body=feedback_plan['body'];parent=parent_plan['body']
        current_target=getattr(target,'attestation',None)
        execution_body=execution['body'];grant_body=grant['body']
        original_target=execution_body.get('target_attestation')
        profile=active_sql_profile_for_strategy(parent.get('plan',{}).get('rule_ir'))
        profile_check=(is_active_probe_sql_get_profile if profile=='active_probe_sql_get_v1'
            else is_active_probe_sql_post_profile if profile=='active_probe_sql_post_v1' else None)
        identity_fields=('image_id','target_implementation_sha256','page_sha256',
            'source_sha256','fixture_profile')
        if (profile_check is None or task['status'] not in RUNNING or
                not isinstance(current_target,dict) or not isinstance(original_target,dict) or
                not profile_check(current_target.get('fixture_profile')) or
                not profile_check(getattr(target,'fixture_profile',None)) or
                target.verify_identity() is not True or
                not verify_execution_grant(grant,task) or
                task['config'].get('preflight_sha256')!=digest(grant_body) or
                task['target_origin']!=getattr(target,'origin',None) or
                grant_body.get('target_attestation')!=current_target or
                grant_body.get('session_id')!=getattr(target,'session_id',None) or
                grant_body.get('successor_feedback_plan_sha256')!=digest(body) or
                grant_body.get('successor_parent_plan_sha256')!=digest(parent) or
                grant_body.get('successor_execution_sha256')!=digest(execution_body) or
                grant_body.get('successor_action_id')!=execution_body.get('action_id') or
                grant_body.get('parent_preflight_sha256')!=execution_body.get('preflight_sha256') or
                execution_body.get('task_id')!=task_id or
                execution_body.get('session_id')==getattr(target,'session_id',None) or
                execution_body.get('observation',{}).get('target_origin')!=getattr(target,'origin',None) or
                any(not isinstance(original_target.get(field),str) or not original_target[field] or
                    current_target.get(field)!=original_target[field] for field in identity_fields) or
                original_target.get('container_id')==current_target.get('container_id') or
                current_target.get('network')!='none' or current_target.get('readonly_root') is not True or
                current_target.get('mounts')!=[] or
                body.get('task_id')!=task_id or body.get('expires_at',0)<=time.time() or
                body.get('execution_authorized') is not False or body.get('finding_status')!='not_evaluated' or
                body.get('new_model_forwards')!=0 or body.get('strategy_changed') is not True or
                body.get('parent_plan_sha256')!=digest(parent) or
                body.get('execution_sha256')!=digest(execution_body) or
                body.get('action_id')!=execution_body.get('action_id') or
                not verify_signed(capture.get('receipt'),'web_baseline_observation') or
                not verify_baseline(capture,source_script,task_id) or
                capture['receipt']['body'].get('fixture_profile')!=profile or
                capture['receipt']['body'].get('source_sha256')!=current_target.get('source_sha256') or
                hashlib.sha256(source_script.encode()).hexdigest()!=current_target.get('source_sha256')):
            raise ValueError('sql_feedback_execution_scope_mismatch')

        context,_,binding=build_feedback_context(store,task_id,capture,receipts,
            parent_plan,execution)
        strategies=context['available_strategies']
        if (not is_registered_strategy_list(strategies) or len(strategies)!=1 or
                active_sql_profile_for_strategy(body.get('plan',{}).get('rule_ir'))!=profile or
                body.get('parent_plan_sha256')!=binding['parent_plan_sha256'] or
                body.get('execution_sha256')!=binding['execution_sha256'] or
                body.get('action_id')!=binding['action_id'] or
                body.get('feedback_sha256')!=binding['feedback_sha256'] or
                body.get('input_sha256')!=context['input_sha256'] or
                body.get('model_receipt_hashes')!=[digest(row['body']) for row in receipts] or
                body.get('available_strategies')!=strategies or
                body.get('available_strategies_sha256')!=digest(strategies) or
                not validate_strategy_ref_binding(body) or
                body.get('plan_sha256')!=digest(body.get('plan'))):
            raise ValueError('sql_feedback_execution_binding_mismatch')
        validate_plan(body['plan'],body.get('missing_axes'))
        if (body['plan']['action'] not in {'ASSEMBLE','REPAIR'} or
                body['plan']['rule_ir'] not in strategies or
                body['plan']['rule_ir']==parent.get('plan',{}).get('rule_ir') or
                body.get('strategy_changed') is not True):
            raise ValueError('sql_feedback_strategy_not_executable')

        rows=store.event_list(task_id,limit=500)
        plans=[_abstract_receipt_event_body(row['payload']) for row in rows
            if row['type']=='abstract_plan']
        feedback_rows=[_abstract_receipt_event_body(row['payload']) for row in rows
            if row['type']=='abstract_feedback_plan']
        rebound=[row['payload'] for row in rows if row['type']=='sql_feedback_preflight_rebound']
        action_rows=store.action_list(task_id)
        action_events=[row['payload'] for row in rows if row['type']=='action_observed']
        summaries=[row['payload'] for row in rows if row['type']=='active_probe_summary']
        candidate_action=next((action for action in action_rows
            if action['id']==execution_body.get('action_id')),None)
        committed=next((row['payload'] for row in rows if row['type']=='action_observed' and
            row['payload'].get('action_id')==execution_body.get('action_id')),None)
        if (not action_rows or any(action['status']!='observed' for action in action_rows) or
                candidate_action is None or candidate_action['spec'].get('plan_receipt_sha256')!=digest(parent) or
                len(summaries)!=1 or not _sql_feedback_setup_receipts_valid(task_id,
                    task['target_origin'],parent,execution_body.get('preflight_sha256'),
                    execution_body.get('session_id'),original_target,action_rows,action_events,
                    summaries[0].get('action_ids')) or
                not plans or plans[0]!=parent or not feedback_rows or feedback_rows[-1]!=body or
                not isinstance(committed,dict) or committed.get('receipt')!=execution_body or
                committed.get('signed_receipt')!=execution or
                not rebound or rebound[-1].get('feedback_plan_sha256')!=digest(body) or
                rebound[-1].get('successor_preflight_sha256')!=digest(grant_body)):
            raise ValueError('sql_feedback_execution_plan_not_committed')
        return task

    def execute_plan(self,store,task_id,plan,receipts,target):
        from .audit_runtime_contract import issue_preflight
        task=self.validate_intent(store,task_id,plan,receipts)
        grant=issue_preflight(task,target,receipts,identity_only=True)
        store.transition(task_id,'discovering',expected_revision=task['revision'],preflight_receipt=grant)
        # A retry uses the same key; dispatch_local atomically rejects already
        # dispatched/observed actions instead of issuing a second browser send.
        # A planner-approved first send is the candidate lane.  The old default
        # role ``dom_submit`` is not a member of the matched-suite contract.
        action=store.propose_action(task_id,'plan:'+digest(plan['body']['plan']),
            self.specification(target,control='candidate'))
        return self.execute(store,task_id,action,grant,target)

    def execute_http_plan(self,store,task_id,plan,receipts,target,capture,source_script,broker,*,return_grant=False):
        from .audit_browser_http_transport import BrowserHttpRequest,request_identity
        from .audit_runtime_contract import issue_preflight
        if type(return_grant) is not bool:raise ValueError('http_execution_grant_return_setting_invalid')
        task=self.validate_intent(store,task_id,plan,receipts,target=target,capture=capture,
            source_script=source_script)
        grant=issue_preflight(task,target,receipts,identity_only=True)
        store.transition(task_id,'discovering',expected_revision=task['revision'],preflight_receipt=grant)
        headers={'accept':'application/json','content-type':'application/json'}
        body=b'{"value":"bba-visible-http-contract-v1"}'
        url=target.origin+'/echo'
        identity=request_identity(task_id,target.origin,'POST',url,headers,body)
        request=BrowserHttpRequest(task_id=task_id,target_origin=target.origin,
            preflight_sha256=digest(grant['body']),method='POST',url=url,headers=headers,
            body=body,identity=identity)
        response,execution=broker.execute_request(store,task_id,grant,target,request,allow_post=True,
            plan_receipt=plan,return_execution_receipt=True)
        # The raw response stays transient inside the HTTP broker. Replanning
        # receives only the committed typed/hash receipt.
        del response
        return (execution,grant) if return_grant else execution

    def execute_active_probe_plan(self,store,task_id,plan,receipts,target,capture,
                                  source_script,broker,*,operator_confirmed,worker_token=None,
                                  defer_completion=False,preflight_grant=None,
                                  parent_plan=None,parent_execution=None):
        """Run one reviewed SQL response-shape lane under the live task plan."""
        import asyncio
        from .audit_runtime_contract import issue_preflight,digest
        from .audit_strategy_registry import active_sql_probe_variant
        from .audit_active_probe_task import _planning_receipt_kind
        if operator_confirmed is not True:
            raise ValueError('active_probe_operator_confirmation_required')
        if type(defer_completion) is not bool:
            raise ValueError('active_probe_deferred_completion_setting_invalid')
        if broker is None:
            raise ValueError('active_probe_http_broker_unavailable')
        plan_kind=_planning_receipt_kind(plan)
        if plan_kind=='abstract_planner':
            if preflight_grant is not None or parent_plan is not None or parent_execution is not None:
                raise ValueError('unexpected_active_probe_successor_lineage')
            task=self.validate_intent(store,task_id,plan,receipts,target=target,
                capture=capture,source_script=source_script)
            reserve=20 if defer_completion else 10
            if (task['config']['max_actions']-len(store.action_list(task_id))<reserve):
                raise ValueError('active_probe_action_budget_insufficient')
            grant=issue_preflight(task,target,receipts,identity_only=True)
            store.transition(task_id,'discovering',expected_revision=task['revision'],
                preflight_receipt=grant)
        elif plan_kind=='abstract_feedback_plan':
            if (not isinstance(preflight_grant,dict) or parent_plan is None or
                    parent_execution is None or defer_completion):
                raise ValueError('active_probe_successor_lineage_required')
            self.validate_sql_feedback_intent(store,task_id,plan,receipts,target=target,
                capture=capture,source_script=source_script,parent_plan=parent_plan,
                execution=parent_execution,grant=preflight_grant)
            task=store.get(task_id)
            if task['config']['max_actions']-len(store.action_list(task_id))<10:
                raise ValueError('active_probe_followup_action_budget_insufficient')
            grant=preflight_grant
        else:
            raise ValueError('active_probe_plan_receipt_required')
        from .audit_active_probe_task import (run_task_bound_sql_active_probe,
            summarize_task_bound_sql_probe)
        report=asyncio.run(run_task_bound_sql_active_probe(
            store=store,broker=broker,task_id=task_id,grant=grant,target=target,
            operator_confirmed=True,plan_receipt=plan,
            strategy_variant=active_sql_probe_variant(plan['body']['plan']['rule_ir'])))
        summary=summarize_task_bound_sql_probe(report,task_id=task_id,grant=grant,
            target=target,plan_receipt=plan)
        store.record_active_probe_summary(task_id,summary,worker_token=worker_token)
        if defer_completion:
            if plan_kind!='abstract_planner':
                raise ValueError('active_probe_feedback_cannot_defer_completion')
            from .audit_active_probe_task import sql_candidate_feedback_execution
            candidate=sql_candidate_feedback_execution(report,store=store,task_id=task_id,
                grant=grant,target=target,plan_receipt=plan)
            return {'status':'active_probe_first_pass_observed',
                'task_status':store.get(task_id)['status'],'actions':len(summary['body']['action_ids']),
                'summary_receipt':summary,'grant':grant,'candidate_execution':candidate,
                'finding_status':'not_evaluated','accuracy_evaluated':False}
        task=store.get(task_id)
        if task['status'] in {'discovering','analyzing','validating'}:
            task=store.transition(task_id,'reporting',expected_revision=task['revision'])
        if task['status']=='reporting':
            task=store.transition(task_id,'completed',expected_revision=task['revision'])
        body=summary['body']
        return {'status':'active_probe_completed_evaluation_only',
            'task_status':task['status'],'actions':len(body['action_ids']),
            'evaluation_status':body['evaluation_status'],
            'finding_status':'not_evaluated','accuracy_evaluated':False,
            'model_detection_claim':False,'scanner_evidence_sha256':body['scanner_evidence_sha256']}
