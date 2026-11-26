import base64
import hashlib
import json
import threading
import time

import pytest
from sqlalchemy import create_engine

from app.audit_abstract_planner import PlannerError, build_feedback_context
from app.audit_browser_http_execution import VisibleBrowserHttpExecutionBroker
from app.audit_local_adapter import PlanBoundBrowserAdapter
from app.audit_local_fixture import HTTP_POST_SUITE_SCRIPT, LocalFixture, _LIVE
from app.audit_runtime_contract import _signature, digest
from app.audit_source_absence import measured_axes
from app.audit_strategy_registry import SOURCE_POST_DIALOG, strategies_for_baseline
from app.audit_task_store import AuditTaskStore, metadata
from app.audit_web_observation import encode_successor
from app.audit_policy_supervision import AXES
from app.pg331_web_tokenizer import _ontology


def sign(body):
    return {'body': body, 'signature': _signature(body)}


@pytest.fixture
def post_intent(tmp_path, monkeypatch):
    engine=create_engine('sqlite:///'+str(tmp_path/'plan-bound-post.sqlite'))
    metadata.create_all(engine)
    store=AuditTaskStore(engine)
    target=object.__new__(LocalFixture)
    target.origin='http://127.0.0.1:19793'
    target.session_id='plan-bound-post-session'
    target.script=HTTP_POST_SUITE_SCRIPT
    target.script_sha256=hashlib.sha256(target.script.encode()).hexdigest()
    target.matched_suite=True
    target.http_post_suite=True
    target.fixture_profile='http_post_matched_suite_v1'
    target.attestation={'session_id':target.session_id,'container_id':'unit-container',
        'image_id':'unit-image','network':'none','readonly_root':True,'mounts':[],
        'source_sha256':target.script_sha256,'fixture_profile':target.fixture_profile,
        'target_implementation_sha256':'a'*64}
    target.verify=lambda:True
    target.verify_identity=lambda:True
    monkeypatch.setitem(_LIVE,target.session_id,target)
    monkeypatch.setattr('app.audit_local_fixture.session_live',
        lambda session,origin,source: (session,origin,source)==
            (target.session_id,target.origin,target.script_sha256))

    task=store.control(store.create(target.origin)['id'],'start')
    events=store.event_list(task['id'])
    measured,proof=measured_axes(target.script,events,task['revision'])
    inventory=_ontology()['adapter_token_inventory']
    core={}
    for axis in AXES:
        if axis=='step_budget':value='40'
        elif axis=='parameter_role':value='named_field'
        elif axis=='surface_shape_observed':value='form_document'
        else:
            value=next(item for item in inventory[f'runtime_{axis}_value']
                if item not in {'unknown','not_observed'})
        core[axis]={'state':'observed','value':value,'provenance':'visible_fixture_measurement'}
    core.update(measured)
    observations={'navigation':{'form_count':1},'response_transport':{'body_shape':'document_markup'}}
    record=encode_successor(observations,core)
    expires=time.time()+240
    path_sha=hashlib.sha256(b'/echo').hexdigest()
    capture_body={'kind':'web_baseline_observation','task_id':task['id'],'revision':task['revision'],
        'origin':target.origin,'session_id':target.session_id,'source_sha256':target.script_sha256,
        'input_sha256':record['input_sha256'],'observation_sha256':digest(record['observations']),
        'core_axes_sha256':digest(record['core_axes']),'issued_at':time.time(),'expires_at':expires,
        'observer_profile':'closed_frontend_source_v1','fixture_profile':target.fixture_profile,
        'axis_measurement':proof,
        'source_admission':{'schema':'bba-source-post-admission-v1',
            'intended_transport':'http_post_json','source_sha256':target.script_sha256,
            'path_sha256':path_sha,'declaration_count':1,
            'runtime_fetch_proved':False,'model_send_permission':False}}
    capture={'input':record,'receipt':sign(capture_body)}
    receipts=[]
    for slot in ('A','B'):
        body={'kind':'model_forward','slot':slot,'forward_count':1,
            'input_completeness':'complete','checkpoint_sha256':slot.lower()*64,
            'source_sha256':target.script_sha256,'baseline_task_id':task['id'],
            'baseline_session_id':target.session_id,'baseline_revision':task['revision'],
            'baseline_expires_at':expires,'baseline_receipt_sha256':digest(capture_body),
            'successor_input_sha256':record['input_sha256']}
        receipts.append(sign(body))
    store.record_runtime_evidence(task['id'],'model_forward_receipts',{'receipts':receipts})
    task=store.get(task['id'])
    plan={'action':'ASSEMBLE','ask_fields':[],'hypothesis_refs':['request_response_shape_flow'],
        'rule_ir':dict(SOURCE_POST_DIALOG)}
    available=strategies_for_baseline(capture)
    plan_body={'kind':'abstract_planner','task_id':task['id'],'revision':task['revision'],
        'input_sha256':record['input_sha256'],'missing_axes':[],
        'nonblocking_unknown_axes':[],'model_receipt_hashes':[digest(row['body']) for row in receipts],
        'plan':plan,'plan_sha256':digest(plan),'execution_authorized':False,
        'available_strategies':available,'available_strategies_sha256':digest(available),
        'expires_at':expires}
    parent=sign(plan_body)
    store.record_abstract_plan(task['id'],parent)
    yield store,target,capture,receipts,parent,task['id']
    _LIVE.pop(target.session_id,None)
    engine.dispose()


def test_post_plan_runs_only_via_same_task_http_broker_and_replans_from_safe_receipt(
        post_intent, monkeypatch):
    store,target,capture,receipts,parent,task_id=post_intent
    adapter=PlanBoundBrowserAdapter(None)
    assert adapter.validate_intent(store,task_id,parent,receipts,target=target,
        capture=capture,source_script=target.script)['status']=='preflight'
    broker=VisibleBrowserHttpExecutionBroker(timeout_seconds=5)
    result={}

    def run():
        try:
            result['receipt']=adapter.execute_http_plan(store,task_id,parent,receipts,target,
                capture,target.script,broker)
        except BaseException as error:
            result['error']=error

    thread=threading.Thread(target=run,daemon=True)
    thread.start()
    deadline=time.monotonic()+5
    dispatch=None
    while time.monotonic()<deadline and dispatch is None:
        dispatch=next((row['payload'] for row in reversed(store.event_list(task_id))
            if row['type']=='action_dispatched' and
            row['payload'].get('executor')=='electron_visible_browser_http'),None)
        if dispatch is None:time.sleep(.01)
    assert dispatch is not None,result.get('error')
    action_id=dispatch['action_id'];command_id=dispatch['command_id']
    command=broker.claim(task_id,action_id,command_id,store)
    assert command['method']=='POST' and command['url']==target.origin+'/echo'
    assert command['plan_receipt_sha256']==digest(parent['body'])
    assert base64.b64decode(command['body_b64'])==b'{"value":"bba-visible-http-contract-v1"}'
    body=b'{"value":"bba-visible-http-contract-v1"}'
    broker.complete(task_id,action_id,{'command_id':command_id,
        'command_token':command['command_token'],'status':'completed','response':{
            'status_code':200,'final_url':command['url'],'redirected':False,
            'headers':{'content-type':'application/json'},'body_b64':base64.b64encode(body).decode(),
            'body_sha256':hashlib.sha256(body).hexdigest(),
            'request_sha256':command['request_identity']['request_sha256']}},store)
    thread.join(5)
    assert not thread.is_alive() and 'error' not in result,result.get('error')
    execution=result['receipt']
    assert execution['body']['observation']['plan_receipt_sha256']==digest(parent['body'])
    assert execution['body']['observation']['raw_request_persisted'] is False
    assert execution['body']['observation']['raw_response_persisted'] is False
    feedback,_,_=build_feedback_context(store,task_id,capture,receipts,parent,execution)
    assert feedback['feedback']['history_action']=='http_post_submit'
    assert feedback['feedback']['effect_observation']=='http_response_received'
    assert 'bba-visible-http-contract-v1' not in json.dumps(feedback)
    assert store.get(task_id)['status']=='discovering'
    assert store.report(task_id)['verdict']['status']=='not_evaluated'
    forged_body=dict(execution['body'],observation=dict(
        execution['body']['observation'],plan_receipt_sha256='0'*64))
    with pytest.raises(PlannerError,match='feedback_plan_receipt_binding'):
        build_feedback_context(store,task_id,capture,receipts,parent,sign(forged_body))


def test_post_plan_rejects_missing_capture_or_unbound_route(post_intent):
    store,target,capture,receipts,parent,task_id=post_intent
    adapter=PlanBoundBrowserAdapter(None)
    with pytest.raises(ValueError,match='source_post_capture'):
        adapter.validate_intent(store,task_id,parent,receipts,target=target,
            capture=capture,source_script='fetch("/other",{method:"POST"});')
    wrong=sign(dict(parent['body'],available_strategies=[dict(SOURCE_POST_DIALOG,
        transport_ref='http_delete')]))
    with pytest.raises(ValueError):
        adapter.validate_intent(store,task_id,wrong,receipts,target=target,
            capture=capture,source_script=target.script)
