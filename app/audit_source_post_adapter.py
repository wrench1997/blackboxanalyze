"""Plan/capture/pair-bound UI transport; model never supplies raw wire or URL."""
import hashlib,secrets
from .audit_runtime_contract import digest,verify_execution_grant,seal_execution
from .audit_source_preflight import issue_source_preflight
from .audit_source_target_admission import admit_source_target

class SourceBoundBrowserAdapter:
    def __init__(self,browser):self.browser=browser
    def specification(self,target):
        a=admit_source_target(target)
        return dict(adapter_ref='source-bound-get-post-v1',target_origin=target.origin,role_ref='source_form_submit',
                    input_hash=digest({'variant':'inert-alert-canary-v1','source_sha256':a['source_sha256'],'transport':a['intended_transport']}),effect_class='readonly')
    def execute_plan(self,store,task_id,capture,plan,receipts,target):
        task=store.get(task_id)
        grant=issue_source_preflight(task,target,receipts,store=store,capture=capture,plan=plan)
        store.transition(task_id,'discovering',expected_revision=task['revision'],preflight_receipt=grant)
        action=store.propose_action(task_id,'source-plan:'+digest(plan['body']),self.specification(target))
        return self.execute(store,task_id,action,grant,target)
    def execute(self,store,task_id,action,grant,target):
        task=store.get(task_id);admit_source_target(target)
        if (not verify_execution_grant(grant,task) or grant['body']['session_id']!=target.session_id
            or action['spec']!=self.specification(target)):
            raise ValueError('source_adapter_scope_or_spec_mismatch')
        # Atomic persisted action guard runs before any browser/send work.
        store.dispatch_local(task_id,action['id'],grant)
        nonce='bba-'+secrets.token_hex(12);canary='<img src="/missing" onerror="alert(\''+nonce+'\')">'
        context=self.browser.new_context(service_workers='block');dialogs=[];blocked=[];errors=[];wire=[]
        before=len(target.transport_events)
        try:
            allowed={target.origin+p for p in ['/','/app.js','/missing','/echo']}
            context.route('**/*',lambda route:route.continue_() if route.request.url in allowed else (blocked.append(True),route.abort())[-1])
            page=context.new_page()
            def dialog(d):dialogs.append(d.message);d.dismiss()
            page.on('dialog',dialog);page.on('pageerror',lambda _:errors.append(True))
            page.goto(target.origin+'/',wait_until='networkidle')
            if dialogs or page.locator('#result').text_content()!='':raise ValueError('source_adapter_dirty_baseline')
            script=context.request.get(target.origin+'/app.js');source_sha=hashlib.sha256(script.body()).hexdigest()
            if script.status!=200 or source_sha!=target.script_sha256:raise ValueError('source_adapter_source_changed')
            page.locator('#value').fill(canary)
            if target.intended_transport=='dom_get':page.locator('button').click()
            else:
                with page.expect_response(lambda r:r.url==target.origin+'/echo' and r.request.method=='POST') as awaited:page.locator('button').click()
                reply=awaited.value;q=reply.request;body=q.post_data_buffer or b'';raw=reply.body()
                wire.append(dict(method=q.method,route='/echo',content_type=q.headers.get('content-type',''),request_body_sha256=hashlib.sha256(body).hexdigest(),request_bytes=len(body),response_body_sha256=hashlib.sha256(raw).hexdigest(),response_bytes=len(raw),status=reply.status))
            page.wait_for_timeout(600);text=page.locator('#result').text_content()
            obs=dict(baseline={'result_empty':True,'dialogs':0,'source_sha256':source_sha},submitted=True,dialog_count=len(dialogs),expected_dialog_matches=sum(x==nonce for x in dialogs),
                     result_text_is_canary=text==canary,result_text_is_boolean_false=text=='false',result_text_is_neutral_constant=text=='bba-neutral',result_child_count=page.locator('#result > *').count(),
                     page_error_count=len(errors),blocked_requests=len(blocked),browser_source_sha256=source_sha,fresh_browser_context=True,probe_nonce_sha256=hashlib.sha256(nonce.encode()).hexdigest(),
                     browser_transport=wire,server_transport=target.transport_events[before:])
            receipt=seal_execution(dict(task_id=task_id,action_id=action['id'],spec_sha256=action['spec_sha256'],preflight_sha256=digest(grant['body']),session_id=target.session_id,
                                       target_attestation=target.attestation,observation=obs,executor='source_bound_browser_adapter',task_dispatch=True))
            store.record_local_result(task_id,action['id'],receipt);return receipt
        finally:context.close()
