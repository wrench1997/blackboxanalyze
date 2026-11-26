import time
import pytest
from sqlalchemy import create_engine
from app.audit_task_store import AuditTaskStore,metadata,TaskConflict,TaskError
from app.audit_preflight_worker import PreflightWorkerService
from app.audit_abstract_planner import PlannerError

@pytest.fixture
def store(tmp_path):
    e=create_engine('sqlite:///'+str(tmp_path/'worker.sqlite'));metadata.create_all(e)
    yield AuditTaskStore(e)
    e.dispose()

def running(store):return store.control(store.create('http://127.0.0.1:18761')['id'],'start')['id']

def test_single_owner_and_no_public_token(store):
    task=running(store);token=store.claim_preflight(task)
    assert token not in str(store.get(task)) and token not in str(store.event_list(task))
    assert store.check_preflight_worker(task,token)['status']=='preflight'
    with pytest.raises(TaskConflict):store.claim_preflight(task)
    with pytest.raises(TaskConflict):store.check_preflight_worker(task,'foreign')

@pytest.mark.parametrize('error,expected',[
    (TaskConflict('stale_feedback_plan'),'task_state_changed'),
    (PlannerError('planner_timeout'),'provider_unavailable'),
    (PlannerError('planner_response_contract'),'provider_response_invalid'),
    (PlannerError('deepseek_unavailable'),'provider_unavailable'),
    (PlannerError('deepseek_response_invalid'),'provider_response_invalid'),
    (PlannerError('deepseek_model_identity_mismatch'),'provider_identity_mismatch'),
    (PlannerError('strategy_ref_not_in_menu'),'provider_response_invalid'),
    (PlannerError('feedback_strategy_repeated'),'feedback_strategy_unavailable'),
    (PlannerError('feedback_task_not_active'),'task_state_changed'),
    (TaskError('feedback_plan_evidence_binding'),'feedback_store_rejected'),
    (RuntimeError('private exception text'),'internal_failure'),
])
def test_feedback_failure_projection_is_allowlisted(error,expected):
    assert PreflightWorkerService._feedback_failure_class(error)==expected

@pytest.mark.parametrize('error,expected',[
    (RuntimeError('browser_http_task_not_running'),'browser_http_task_not_running'),
    (RuntimeError('private exception text'),'RuntimeError'),
    (RuntimeError('private_exception_with_payload_abc'),'RuntimeError'),
])
def test_feedback_failure_code_retains_only_bounded_identifiers(error,expected):
    assert PreflightWorkerService._feedback_failure_code(error)==expected

def test_pause_resume_revokes_old_owner(store):
    task=running(store);old=store.claim_preflight(task)
    store.control(task,'pause');store.control(task,'resume')
    new=store.claim_preflight(task);assert old!=new
    with pytest.raises(TaskConflict):store.check_preflight_worker(task,old)
    with pytest.raises(TaskConflict):store.fail_preflight_worker(task,old)
    assert store.check_preflight_worker(task,new)

def test_expiry_recovery_does_not_dispatch(store):
    task=running(store);old=store.claim_preflight(task)
    assert store.recover_preflight_worker(task,now=time.time()+301)
    assert not store.recover_preflight_worker(task,now=time.time()+301)
    new=store.claim_preflight(task)
    with pytest.raises(TaskConflict):store.check_preflight_worker(task,old)
    assert store.action_list(task)==[] and store.get(task)['status']=='preflight'

def test_terminal_failure_releases_owner(store):
    task=running(store);token=store.claim_preflight(task);store.fail_preflight_worker(task,token)
    assert store.get(task)['status']=='failed' and 'preflight_worker' not in store.get(task)['config']
    with pytest.raises(TaskConflict):store.claim_preflight(task)


def test_prototype_matched_suite_fresh_peer_keeps_the_same_disposable_profile(monkeypatch):
    from types import SimpleNamespace
    from app.audit_local_fixture import LocalFixture
    origin='http://127.0.0.1:19793'
    identity={'image_id':'sha256:'+'a'*64,
        'target_implementation_sha256':'b'*64,'page_sha256':'c'*64,
        'source_sha256':'d'*64,'fixture_profile':'prototype_matched_suite_v1'}
    target=LocalFixture.__new__(LocalFixture)
    target.origin=origin;target.matched_suite=True;target.fixture_profile='prototype_matched_suite_v1'
    target.attestation={**identity,'session_id':'1'*32,'container_id':'1'*64,
        'network':'none','readonly_root':True,'mounts':[]}
    suspended=[]
    target.suspend_relay=lambda:suspended.append(True)
    successor=SimpleNamespace(origin=origin,attestation={**identity,
        'session_id':'2'*32,'container_id':'2'*64,'network':'none',
        'readonly_root':True,'mounts':[]})
    calls=[]
    worker=PreflightWorkerService.__new__(PreflightWorkerService)
    worker.fixture_factory=lambda **kwargs:(calls.append(kwargs),successor)[1]

    peer=worker._fresh_matched_peer(target)

    assert peer is successor
    assert suspended==[True]
    assert calls==[{'prototype_suite':True,'relay_port':19793}]

def test_deepseek_unavailable_fails_closed_before_any_adapter_dispatch(store,tmp_path,monkeypatch):
    from types import SimpleNamespace
    task_id=running(store)
    target=SimpleNamespace(origin='http://127.0.0.1:18761',matched_suite=False)
    visible_capture={'scripts':[{'path':'/app.js','source':'function page() {}'}]}
    baseline={'input':{'input_sha256':'a'*64},'receipt':{'body':{'task_id':task_id}}}
    monkeypatch.setattr('app.audit_web_observation.collect_visible_baseline',
        lambda *args,**kwargs:baseline)

    class TestWorker:
        def forward(self,script,*,baseline_capture):
            from app.audit_runtime_contract import _signature
            assert script=='function page() {}' and baseline_capture is baseline
            receipts=[]
            for slot in ('A','B'):
                body={'kind':'model_forward','slot':slot,'forward_count':1,
                    'input_completeness':'unit_test','checkpoint_sha256':slot.lower()*64}
                receipts.append({'body':body,'signature':_signature(body)})
            return receipts
        def close(self):pass

    class UnavailableDeepSeek:
        def plan(self,*_args,**_kwargs):raise PlannerError('deepseek_unavailable')

    service=PreflightWorkerService(store,tmp_path/'logs',
        model_factory=lambda _path:TestWorker(),planner_factory=UnavailableDeepSeek)
    service.validate_visible_capture=lambda *_args,**_kwargs:True
    try:
        result=service._run(task_id,target,visible_capture)
        assert result['status']=='failed'
        assert result['task_status']=='failed'
        assert result['actions']==0 and result['unresolved_actions']==0
        assert result['failure_class']=='provider_unavailable'
        assert store.action_list(task_id)==[]
        assert not any(row['type']=='abstract_plan' for row in store.event_list(task_id))
    finally:service.close()

@pytest.mark.parametrize(('fixture_profile','active_flag','strategy_name'),[
    ('active_probe_sql_get_v1','active_probe_sql_get','get_boolean'),
    ('active_probe_sql_post_v1','active_probe_sql_post','post_quote'),
])
def test_active_sql_plan_is_dispatched_only_to_task_bound_active_adapter(
        store,tmp_path,monkeypatch,fixture_profile,active_flag,strategy_name):
    """Exercise worker routing with synthetic model receipts and a controlled fixture baseline."""
    import hashlib
    import time
    from types import SimpleNamespace
    from app.audit_runtime_contract import _signature,digest
    from app.audit_strategy_registry import (ACTIVE_SQL_GET_BOOLEAN_SHAPE,
        ACTIVE_SQL_GET_QUOTE_BOUNDARY,ACTIVE_SQL_POST_BOOLEAN_SHAPE,
        ACTIVE_SQL_POST_QUOTE_BOUNDARY,active_sql_strategies_for_profile)
    from app.audit_local_adapter import PlanBoundBrowserAdapter
    from app.audit_fixture_profiles import (ACTIVE_PROBE_SQL_GET_PROFILE,
        ACTIVE_PROBE_SQL_POST_PROFILE)

    menu=active_sql_strategies_for_profile(fixture_profile)
    strategy={'get_boolean':ACTIVE_SQL_GET_BOOLEAN_SHAPE,
        'get_quote':ACTIVE_SQL_GET_QUOTE_BOUNDARY,
        'post_boolean':ACTIVE_SQL_POST_BOOLEAN_SHAPE,
        'post_quote':ACTIVE_SQL_POST_QUOTE_BOUNDARY}[strategy_name]

    origin='http://127.0.0.1:18761'
    source='fixture_source_for_worker_route();'
    source_sha256=hashlib.sha256(source.encode()).hexdigest()
    target=SimpleNamespace(origin=origin,script=source,script_sha256=source_sha256,
        matched_suite=True,active_probe_sql_get=active_flag=='active_probe_sql_get',
        active_probe_sql_post=active_flag=='active_probe_sql_post',
        fixture_profile=fixture_profile,
        session_id='synthetic-worker-route-session',
        attestation={'fixture_profile':fixture_profile,'source_sha256':source_sha256},
        verify_identity=lambda:True)
    task=store.control(store.create(origin)['id'],'start')
    input_sha256='a'*64
    capture_body={'kind':'web_baseline_observation','task_id':task['id'],
        'source_sha256':source_sha256,'fixture_profile':fixture_profile}
    baseline={'input':{'input_sha256':input_sha256},
        'receipt':{'body':capture_body,'signature':_signature(capture_body)}}
    visible_capture={'scripts':[{'path':'/app.js','source':source}]}
    worker_steps=[]
    monkeypatch.setattr('app.audit_web_observation.collect_visible_baseline',
        lambda *args,**kwargs:(worker_steps.append('baseline'),baseline)[1])
    monkeypatch.setattr('app.audit_web_observation.verify_baseline',
        lambda *_args,**_kwargs:True)
    monkeypatch.setattr('app.audit_strategy_registry.strategies_for_baseline',
        lambda _capture:[dict(item) for item in menu])

    class TestWorker:
        def forward(self,script,*,baseline_capture):
            worker_steps.append('forward')
            assert script==source and baseline_capture is baseline
            receipts=[]
            for slot in ('A','B'):
                body={'kind':'model_forward','slot':slot,'forward_count':1,
                    'source_sha256':target.script_sha256,
                    'successor_input_sha256':input_sha256}
                receipts.append({'body':body,'signature':_signature(body)})
            return receipts
        def close(self):pass

    class TestPlanner:
        def plan(self,current_task,capture,receipts):
            worker_steps.append('planner')
            plan={'action':'ASSEMBLE','ask_fields':[],
                'hypothesis_refs':['request_response_shape_flow'],
                'rule_ir':dict(strategy)}
            body={'kind':'abstract_planner','task_id':current_task['id'],
                'revision':current_task['revision'],'input_sha256':input_sha256,
                'request_sha256':'b'*64,'missing_axes':[],
                'nonblocking_unknown_axes':[],
                'model_receipt_hashes':[digest(row['body']) for row in receipts],
                'plan':plan,'plan_sha256':digest(plan),
                'configured_model':'worker-route-test','provider_reported_model':'worker-route-test',
                'http_completion_received':True,
                'fixture_profile':fixture_profile,
                'available_strategies':[dict(item) for item in menu],
                'available_strategies_sha256':digest(menu),
                'expires_at':time.time()+240,'execution_authorized':False,
                'finding_status':'not_evaluated'}
            return {'body':body,'signature':_signature(body)}
        def plan_feedback(self,*args,**kwargs):
            worker_steps.append('feedback')
            from app.audit_abstract_planner import PlannerError
            raise PlannerError('planner_connection_failure')

    adapter_calls=[]
    class TestAdapter(PlanBoundBrowserAdapter):
        def validate_intent(self,store_arg,task_id,plan,receipts,**kwargs):
            try:
                result=super().validate_intent(store_arg,task_id,plan,receipts,**kwargs)
            except Exception as error:
                adapter_calls.append(('validate_error',type(error).__name__,str(error)))
                raise
            adapter_calls.append(('validate',task_id,plan['body']['plan']['rule_ir'],kwargs))
            return result
        def execute_active_probe_plan(self,*args,**kwargs):
            adapter_calls.append(('execute',args,kwargs))
            grant_body={'kind':'local_preflight','task_id':task['id']}
            grant={'body':grant_body,'signature':_signature(grant_body)}
            execution_body={'kind':'adapter_execution','task_id':task['id'],
                'action_id':'synthetic-candidate','observation':{}}
            return {'status':'active_probe_first_pass_observed','task_status':'discovering',
                'actions':0,'grant':grant,
                'candidate_execution':{'body':execution_body,'signature':_signature(execution_body)},
                'summary_receipt':{'body':{'scanner_evidence_sha256':'c'*64}},
                'finding_status':'not_evaluated','accuracy_evaluated':False}

    broker=object()
    service=PreflightWorkerService(store,tmp_path/'logs',model_factory=lambda _path:TestWorker(),
        planner_factory=TestPlanner,adapter_factory=lambda browser_arg:TestAdapter(browser_arg),
        dispatch_local_fixture_probes=True,browser_http_execution_broker=broker)
    monkeypatch.setattr(store,'record_sql_feedback_candidate',lambda *_args,**_kwargs:True)
    monkeypatch.setattr(store,'record_feedback_plan_failure',lambda *_args,**_kwargs:True)
    try:
        result=service._run(task['id'],target,visible_capture)
        assert result['status']=='feedback_replan_failed', (result,worker_steps,adapter_calls)
        assert result['actions']==0 and result['followup_dispatches']==0
        assert result['finding_status']=='not_evaluated' and result['accuracy_evaluated'] is False
        assert worker_steps==['baseline','forward','planner','feedback']
        assert [call[0] for call in adapter_calls]==['validate','execute']
        validate_call,execute_call=adapter_calls
        assert validate_call[1:3]==(task['id'],strategy)
        assert execute_call[1][0] is store
        assert execute_call[1][1]==task['id']
        assert execute_call[1][4] is target
        assert execute_call[1][5] is baseline
        assert execute_call[1][6]==source
        assert execute_call[1][7] is broker
        assert execute_call[2]['operator_confirmed'] is True
        assert execute_call[2]['defer_completion'] is True
        assert isinstance(execute_call[2]['worker_token'],str)
        assert store.get(task['id'])['status']=='preflight'
        assert store.action_list(task['id'])==[]
        assert not any(row['type']=='active_probe_summary' for row in store.event_list(task['id']))
    finally:
        service.close()

def test_unreconciled_action_blocks_worker(store):
    from app.audit_task_store import actions
    task=running(store)
    a=store.propose_action(task,'a',{'adapter_ref':'local','target_origin':'http://127.0.0.1:18761',
        'role_ref':'observe','input_hash':'a'*64,'effect_class':'readonly'})
    with store.engine.begin() as c:c.execute(actions.update().where(actions.c.id==a['id']).values(status='unknown_outcome'))
    with pytest.raises(TaskConflict,match='unreconciled'):store.claim_preflight(task)

def test_unregistered_start_preserves_state(store,tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.audit_tasks_api import router,get_audit_store
    service=PreflightWorkerService(store,tmp_path/'logs')
    app=FastAPI();app.include_router(router)
    app.dependency_overrides[get_audit_store]=lambda:store
    app.state.audit_preflight_service=service
    task=store.create('http://127.0.0.1:18761')
    try:
        with TestClient(app) as client:
            response=client.post('/api/audit/tasks/'+task['id']+'/start',json={})
        assert response.status_code==400
        assert response.json()['detail']=='target_session_not_registered'
        assert store.get(task['id'])==task and not service.jobs
    finally:service.close()

def test_dispatch_mode_requires_the_pinned_matched_fixture(store,tmp_path,monkeypatch):
    from app.audit_local_fixture import LocalFixture,_LIVE
    fixture=object.__new__(LocalFixture)
    fixture.session_id='test-session'
    fixture.origin='http://127.0.0.1:18762'
    fixture.matched_suite=False
    fixture.verify=lambda:True
    fixture.verify_identity=lambda:True
    monkeypatch.setitem(_LIVE,fixture.session_id,fixture)
    task=store.create(fixture.origin)
    service=PreflightWorkerService(store,tmp_path/'logs',dispatch_local_fixture_probes=True)
    try:
        with pytest.raises(TaskError,match='matched_suite_fixture_required'):
            service.validate_target(task['id'])
        assert store.get(task['id'])==task
        assert not service.jobs
    finally:service.close()

def test_local_automation_requires_temp_sqlite_and_is_opt_in(store,tmp_path,monkeypatch):
    from types import SimpleNamespace
    from sqlalchemy.engine import make_url
    from app.audit_tasks_api import get_preflight_service
    request=SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))
    monkeypatch.delenv('BBA_LOCAL_MATCHED_FIXTURE_AUTOMATION',raising=False)
    assert get_preflight_service(request,store) is None
    monkeypatch.setenv('BBA_LOCAL_MATCHED_FIXTURE_AUTOMATION','1')
    wrong_store=SimpleNamespace(engine=SimpleNamespace(url=make_url('postgresql://localhost/test')))
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as error:
        get_preflight_service(request,wrong_store)
    assert error.value.detail=='local_fixture_automation_requires_temp_sqlite'
    isolated=get_preflight_service(request,store)
    assert isolated.dispatch_local_fixture_probes is True
    assert isolated.store.engine is store.engine
    isolated.close()

def test_opt_in_start_route_attaches_local_worker_without_mutating_unregistered_task(store,tmp_path,monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.audit_tasks_api import router,get_audit_store
    app=FastAPI();app.include_router(router)
    app.dependency_overrides[get_audit_store]=lambda:store
    monkeypatch.setenv('BBA_LOCAL_MATCHED_FIXTURE_AUTOMATION','1')
    task=store.create('http://127.0.0.1:18761')
    try:
        with TestClient(app) as client:
            response=client.post('/api/audit/tasks/'+task['id']+'/start',json={})
        assert response.status_code==400
        assert response.json()['detail']=='target_session_not_registered'
        assert store.get(task['id'])==task
        service=app.state.audit_preflight_service
        assert service.dispatch_local_fixture_probes is True and not service.jobs
    finally:
        service=getattr(app.state,'audit_preflight_service',None)
        if service:service.close()
        app.dependency_overrides.clear()

def test_dispatch_start_requires_visible_capture_before_mutating_task(store,tmp_path):
    from types import SimpleNamespace
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.audit_tasks_api import router,get_audit_store
    app=FastAPI();app.include_router(router)
    app.dependency_overrides[get_audit_store]=lambda:store
    calls=[]
    service=SimpleNamespace(store=store,browser_execution_broker=object(),dispatch_local_fixture_probes=True)
    service.validate_target=lambda task_id:calls.append(('target',task_id))
    service.validate_visible_capture=lambda *args,**kwargs:calls.append(('capture',args,kwargs))
    service.submit=lambda *args,**kwargs:calls.append(('submit',args,kwargs))
    app.state.audit_preflight_service=service
    task=store.create('http://127.0.0.1:18761')
    try:
        with TestClient(app) as client:
            response=client.post('/api/audit/tasks/'+task['id']+'/start',json={})
        assert response.status_code==409
        assert response.json()['detail']=='visible_browser_capture_required'
        assert store.get(task['id'])==task and calls==[('target',task['id'])]
    finally:app.dependency_overrides.clear()

def test_dispatch_start_persists_only_typed_visible_capture_for_worker(store,tmp_path):
    import uuid
    from types import SimpleNamespace
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.audit_tasks_api import router,get_audit_store
    app=FastAPI();app.include_router(router)
    app.dependency_overrides[get_audit_store]=lambda:store
    calls=[]
    service=SimpleNamespace(store=store,browser_execution_broker=object(),dispatch_local_fixture_probes=True)
    service.validate_target=lambda task_id:calls.append(('target',task_id))
    service.validate_visible_capture=lambda task_id,capture,**kwargs:calls.append(
        ('validate',task_id,capture['capture_id'],kwargs['expected_status']))
    service.submit=lambda task_id,**kwargs:calls.append(
        ('submit',task_id,kwargs['visible_capture']['capture_id'],store.get(task_id)['status']))
    app.state.audit_preflight_service=service
    task=store.create('http://127.0.0.1:18761')
    capture={'capture_id':str(uuid.uuid4()),'origin':task['target_origin'],'page_path':'/',
        'dom':{'script_element_count':1},'document_structure':{},'navigation':{},
        'script_dom_binding':{},'scripts':[{'path':'/app.js','source':'fixture();'}],
        'omitted_script_count':0}
    try:
        with TestClient(app) as client:
            response=client.post('/api/audit/tasks/'+task['id']+'/start',json={
                'expected_revision':task['revision'],'visible_capture':capture})
        assert response.status_code==200,response.text
        assert response.json()['status']=='preflight'
        assert calls==[('target',task['id']),('validate',task['id'],capture['capture_id'],'created'),
            ('submit',task['id'],capture['capture_id'],'preflight')]
        assert store.get(task['id'])['status']=='preflight'
        assert not any(row['type']=='browser_source_analysis' for row in store.event_list(task['id']))
    finally:app.dependency_overrides.clear()
