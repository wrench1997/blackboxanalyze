"""Unit contract tests use constructed observations; live evidence is separate."""
import copy,time
import pytest
from sqlalchemy import create_engine
from app.audit_task_store import AuditTaskStore,metadata,actions,canonical_hash,TaskConflict,TaskError
from app.audit_runtime_contract import (issue_preflight,verify_preflight,verify_execution_grant,
    issue_feedback_preflight,issue_matched_suite_step,issue_matched_suite_preflight,
    seal_execution,_signature,digest)
from app.audit_local_fixture import LocalFixture
from app.audit_local_adapter import LocalBrowserAdapter
from app.audit_local_adapter import PrototypeEffectBrowserAdapter
from app.audit_independent_oracle import evaluate,matched_suite

@pytest.fixture
def runtime(tmp_path,monkeypatch):
    engine=create_engine('sqlite:///'+str(tmp_path/'runtime.sqlite'));metadata.create_all(engine)
    store=AuditTaskStore(engine)
    target=LocalFixture.__new__(LocalFixture)
    target.origin='http://127.0.0.1:18761';target.session_id='unit-session'
    target.script_sha256='a'*64;target.attestation={'source_sha256':'a'*64,'network':'none'}
    monkeypatch.setattr(target,'verify',lambda:True)
    monkeypatch.setattr('app.audit_local_fixture.session_live',lambda sid,o,sha:
        (sid,o,sha)==(target.session_id,target.origin,target.script_sha256))
    task=store.control(store.create(target.origin)['id'],'start')
    receipts=[]
    for slot in ['A','B']:
        body={'kind':'model_forward','slot':slot,'forward_count':1,'source_sha256':'a'*64}
        receipts.append({'body':body,'signature':_signature(body)})
    grant=issue_preflight(task,target,receipts)
    yield store,target,task,receipts,grant
    engine.dispose()

def activate(runtime):
    store,target,task,receipts,grant=runtime
    store.transition(task['id'],'discovering',preflight_receipt=grant)
    spec=LocalBrowserAdapter(None).specification(target)
    action=store.propose_action(task['id'],'key',spec)
    return store,target,task,grant,action

def test_json_preflight_boolean_is_rejected(runtime):
    store,_,task,_,_=runtime
    with pytest.raises(TaskConflict,match='untrusted_preflight'):
        store.transition(task['id'],'discovering',preflight_receipt={'models_ready':True})
    assert store.get(task['id'])['status']=='preflight'

@pytest.mark.parametrize('field,value',[('task_id','other'),('origin','http://other'),('revision',99),('expires_at',0)])
def test_grant_binding_and_expiration(runtime,field,value):
    _,_,task,_,grant=runtime
    grant['body'][field]=value
    # Even a server-signed receipt must match task scope and freshness.
    grant['signature']=_signature(grant['body'])
    assert not verify_preflight(grant,task)

def test_mutated_unsigned_grant_rejected(runtime):
    _,_,task,_,grant=runtime;grant['body']['origin']='http://other'
    assert not verify_preflight(grant,task)

def test_missing_or_foreign_model_receipt(runtime):
    _,target,task,receipts,_=runtime
    with pytest.raises(ValueError,match='two_model'):issue_preflight(task,target,receipts[:1])
    receipts[0]['signature']='forged'
    with pytest.raises(ValueError,match='untrusted_model'):issue_preflight(task,target,receipts)

def test_dead_session_cannot_execute(runtime,monkeypatch):
    store,target,task,grant,action=activate(runtime)
    monkeypatch.setattr('app.audit_local_fixture.session_live',lambda *_:False)
    with pytest.raises(TaskConflict,match='execution_preflight'):
        store.dispatch_local(task['id'],action['id'],grant)
    assert store.action_list(task['id'])[0]['status']=='proposed'

def test_dispatch_is_at_most_once_and_pause_blocks(runtime):
    store,target,task,grant,action=activate(runtime)
    store.control(task['id'],'pause')
    with pytest.raises(TaskConflict):store.dispatch_local(task['id'],action['id'],grant)
    store.control(task['id'],'resume')
    # Resume requires a new revision-bound preflight, never old execution grant.
    with pytest.raises(TaskConflict):store.dispatch_local(task['id'],action['id'],grant)

def test_repeated_dispatch_and_unknown_outcome(runtime):
    store,target,task,grant,action=activate(runtime)
    store.dispatch_local(task['id'],action['id'],grant)
    with pytest.raises(TaskConflict,match='already_dispatched'):
        store.dispatch_local(task['id'],action['id'],grant)
    recovered=store.recover_expired(task['id'],now=time.time()+100)
    assert recovered[0]['status']=='unknown_outcome'
    with pytest.raises(TaskConflict):store.dispatch_local(task['id'],action['id'],grant)

def test_result_cannot_bind_wrong_action(runtime):
    store,target,task,grant,action=activate(runtime)
    store.dispatch_local(task['id'],action['id'],grant)
    receipt=seal_execution({'task_id':task['id'],'action_id':'other','spec_sha256':action['spec_sha256'],
        'preflight_sha256':digest(grant['body'])})
    with pytest.raises(TaskError,match='binding_mismatch'):
        store.record_local_result(task['id'],action['id'],receipt)

def observed(session='s1',container='c1',nonce='n1',positive=True,submitted=True,
             task_id=None,action_id=None,spec_sha256=None):
    body={'session_id':session,'target_attestation':{'container_id':container,
        'image_id':'image-a','target_implementation_sha256':'b'*64,'page_sha256':'c'*64,
        'source_sha256':'a'*64,'network':'none','readonly_root':True,'mounts':[]},
        'observation':{'baseline':{'result_empty':True,'dialogs':0},'submitted':submitted,
            'dialog_count':1 if positive else 0,'expected_dialog_matches':1 if positive else 0,
            'result_text_is_canary':not positive,'blocked_requests':0,
            'browser_source_sha256':'a'*64,'fresh_browser_context':True,'probe_nonce_sha256':nonce}}
    if task_id is not None:body['task_id']=task_id
    if action_id is not None:body['action_id']=action_id
    if spec_sha256 is not None:body['spec_sha256']=spec_sha256
    return seal_execution(body)

def test_oracle_requires_fresh_and_signed_observations():
    first=observed();second=observed('s2','c2','n2')
    assert evaluate([first])['status']=='incomplete'
    assert evaluate([first,first])['status']=='incomplete'
    assert evaluate([first,second])['status']=='confirmed_positive'
    second['body']['observation']['expected_dialog_matches']=0
    assert evaluate([first,second])['status']=='incomplete'

def test_oracle_negative_and_ask_ignore_model_scores():
    negatives=[observed('s1','c1','n1',False),observed('s2','c2','n2',False)]
    assert evaluate(negatives)['status']=='matched_negative'
    assert evaluate([observed(submitted=False)])['status']=='not_evaluated'
    assert evaluate([observed(submitted=False),observed('s2','c2','n2')])['reason']=='mixed_ask_probe_execution'

def test_matched_suite_requires_fresh_matched_controls_and_same_task():
    task_id='task-suite'
    candidate=[observed('s1','c1','n1',task_id=task_id,action_id='a1'),
               observed('s2','c2','n2',task_id=task_id,action_id='a2')]
    reference=[observed('s3','c3','n3',task_id=task_id,action_id='a3'),
               observed('s4','c4','n4',task_id=task_id,action_id='a4')]
    negative=[observed('s5','c5','n5',False,task_id=task_id,action_id='a5'),
              observed('s6','c6','n6',False,task_id=task_id,action_id='a6')]
    ask=[observed('s7','c7','n7',submitted=False,task_id=task_id,action_id='a7')]
    result=matched_suite(candidate,reference,negative,ask)
    assert result['effect_gate']=='passed'
    assert result['task_report_gate']=='ready'
    assert result['verification_receipt']['body']['oracle_suite_schema']=='matched_control_suite_v1'
    assert result['verification_receipt']['body']['case_statuses']=={
        'candidate':'confirmed_positive','reference':'confirmed_positive',
        'negative':'matched_negative','ASK':'not_evaluated'}
    bad_negative=copy.deepcopy(negative)
    bad_negative[0]=observed('s5','c5','n5',True,task_id=task_id,action_id='a5')
    blocked=matched_suite(candidate,reference,bad_negative,ask)
    assert blocked['effect_gate']=='blocked'
    assert 'verification_receipt' not in blocked

    # A suite assembled from separate tasks is valid evaluation evidence, but it
    # cannot be attached as one task's finding report.
    reference[0]=observed('s3','c3','n3',task_id='other-task',action_id='other-a3')
    result=matched_suite(candidate,reference,negative,ask)
    assert result['effect_gate']=='passed'
    assert result['task_report_gate']=='blocked_same_task_evidence_required'
    assert 'verification_receipt' not in result

    # A reused fresh target across lanes blocks the suite even if every local
    # lane oracle independently observes the expected effect.
    candidate[0]['body']['target_attestation']['container_id']='c3'
    candidate[0]['signature']=_signature(candidate[0]['body'])
    assert matched_suite(candidate,reference,negative,ask)['effect_gate']=='blocked'

def test_raw_model_verdict_does_not_confirm():
    assert evaluate([{'model_score':1.0,'confirmed':True}])['status']=='incomplete'

def test_adapter_rejects_foreign_spec_before_browser_or_dispatch(runtime):
    store,target,task,grant,action=activate(runtime)
    action['spec']['adapter_ref']='arbitrary_network'
    with pytest.raises(ValueError,match='scope_or_spec'):
        LocalBrowserAdapter(None).execute(store,task['id'],action,grant,target)
    assert store.action_list(task['id'])[0]['status']=='proposed'

def test_forged_model_and_oracle_events_rejected(runtime):
    store,target,task,receipts,grant=runtime
    with pytest.raises(TaskError,match='untrusted_model'):
        store.record_runtime_evidence(task['id'],'model_forward_receipts',{'receipts':[{'score':1}]})
    with pytest.raises(TaskError,match='independent_oracle'):
        store.record_oracle_result(task['id'],{'status':'confirmed_positive','model_score':1})
    with pytest.raises(TaskError,match='invalid_runtime_event'):
        store.record_runtime_evidence(task['id'],'oracle_report',{'status':'confirmed_positive'})
    assert store.report(task['id'])['verdict']['status']=='not_evaluated'

def test_verified_oracle_is_persisted_and_reported(runtime):
    store,target,task,grant,action=activate(runtime)
    store.dispatch_local(task['id'],action['id'],grant)
    first=observed()
    first['body'].update(task_id=task['id'],action_id=action['id'],spec_sha256=action['spec_sha256'],
        preflight_sha256=digest(grant['body']))
    first['signature']=_signature(first['body'])
    store.record_local_result(task['id'],action['id'],first)
    verdict=evaluate([first,observed('s2','c2','n2')])
    store.record_oracle_result(task['id'],verdict)
    report=store.report(task['id'])
    assert report['verdict']['status']=='candidate'
    assert report['verdict']['reason']=='matched_control_suite_required'
    assert report['verdict']['effect_observation']=='confirmed_positive'
    assert report['oracle_observations'][0]['status']=='confirmed_positive'
    other=store.create(target.origin)
    with pytest.raises(TaskError,match='oracle_task_mismatch'):
        store.record_oracle_result(other['id'],verdict)

def test_matched_suite_receipt_is_required_for_report_confirmation(runtime):
    store,target,task,_,grant=runtime
    task=store.transition(task['id'],'discovering',preflight_receipt=grant)
    store.transition(task['id'],'analyzing');store.transition(task['id'],'validating')
    lanes={'candidate':[],'reference':[],'negative':[],'ASK':[]}
    action_specs={}
    n=0
    for lane,count,positive,submitted in [
        ('candidate',2,True,True),('reference',2,True,True),
        ('negative',2,False,True),('ASK',1,False,False)]:
        for _ in range(count):
            n+=1;action_id=f'action-{n}';spec={'adapter_ref':'fixture-adapter',
                'target_origin':target.origin,'role_ref':lane,'input_hash':f'{n:064x}',
                'effect_class':'readonly'}
            spec_sha=canonical_hash(spec)
            action_specs[action_id]=(spec,spec_sha)
            lanes[lane].append(observed(f's{n}',f'c{n}',f'n{n}',positive,submitted,
                task['id'],action_id,spec_sha))
    suite=matched_suite(lanes['candidate'],lanes['reference'],lanes['negative'],lanes['ASK'])
    assert suite['task_report_gate']=='ready'
    with store.engine.begin() as conn:
        current=store._task(conn,task['id'])
        for lane in ('candidate','reference','negative','ASK'):
            for receipt in lanes[lane]:
                body=receipt['body'];action_id=body['action_id'];spec,spec_sha=action_specs[action_id]
                conn.execute(actions.insert().values(id=action_id,task_id=task['id'],
                    idempotency_key='suite:'+action_id,spec=spec,spec_sha256=spec_sha,
                    status='observed',worker=None,lease_until=None))
                store._event(conn,current,'action_observed',{'action_id':action_id,
                    'evidence_sha256':digest(body),'receipt':body})
    stored=store.record_oracle_result(task['id'],suite)
    assert stored['finding_authority'] is True
    assert store.report(task['id'])['verdict']['status']=='confirmed_positive'

    tampered=dict(suite)
    tampered['verification_receipt']={'body':dict(suite['verification_receipt']['body']),
        'signature':suite['verification_receipt']['signature']}
    tampered['verification_receipt']['body']['case_statuses']['negative']='confirmed_positive'
    tampered['verification_receipt']['signature']=_signature(tampered['verification_receipt']['body'])
    with pytest.raises(TaskError,match='suite_contract_invalid'):
        store.record_oracle_result(task['id'],tampered)

def test_report_api_reads_persisted_receipts_only(runtime):
    from app.main import app
    from app.audit_tasks_api import get_audit_store
    from fastapi.testclient import TestClient
    store,target,task,receipts,grant=runtime
    store.record_runtime_evidence(task['id'],'model_forward_receipts',{'receipts':receipts})
    app.dependency_overrides[get_audit_store]=lambda:store
    try:
        with TestClient(app) as client:
            response=client.get('/api/audit/tasks/'+task['id']+'/report')
            assert response.status_code==200
            assert len(response.json()['model_receipts'])==2
            assert response.json()['verdict']['status']=='not_evaluated'
    finally:app.dependency_overrides.pop(get_audit_store,None)

def bind_baseline(runtime):
    store,target,task,receipts,_=runtime
    for receipt in receipts:
        receipt['body'].update(baseline_task_id=task['id'],baseline_session_id=target.session_id,
            baseline_revision=task['revision'],baseline_expires_at=time.time()+250,
            baseline_receipt_sha256='c'*64,successor_input_sha256='d'*64)
    # Both forwards must refer to precisely the same capture, including its lifetime.
    receipts[1]['body']['baseline_expires_at']=receipts[0]['body']['baseline_expires_at']
    for r in receipts:r['signature']=_signature(r['body'])
    return store,target,task,receipts

def test_capture_requires_one_persisted_revision_then_grant(runtime):
    store,target,task,receipts=bind_baseline(runtime)
    with pytest.raises(ValueError,match='revision'):issue_preflight(task,target,receipts)
    store.record_runtime_evidence(task['id'],'model_forward_receipts',{'receipts':receipts})
    recorded=store.get(task['id']);assert recorded['revision']==task['revision']+1
    assert verify_preflight(issue_preflight(recorded,target,receipts),recorded)
    with pytest.raises(TaskError,match='revision'):
        store.record_runtime_evidence(task['id'],'model_forward_receipts',{'receipts':receipts})
    store.control(task['id'],'pause');store.control(task['id'],'resume')
    with pytest.raises(ValueError,match='revision'):issue_preflight(store.get(task['id']),target,receipts)

def test_feedback_preflight_rebinds_only_a_fresh_same_identity_fixture(runtime,monkeypatch):
    import time
    store,target,task,receipts,_=runtime
    target.session_id='candidate-session'
    target.matched_suite=True
    target.attestation={'session_id':target.session_id,'container_id':'candidate-container',
        'image_id':'node-image','target_implementation_sha256':'b'*64,'page_sha256':'c'*64,
        'source_sha256':'a'*64,'fixture_profile':'dom_matched_suite_v1',
        'network':'none','readonly_root':True,'mounts':[]}
    monkeypatch.setattr(target,'verify_identity',lambda:True)
    live_sessions={target.session_id}
    monkeypatch.setattr('app.audit_local_fixture.session_live',lambda sid,origin,sha:
        sid in live_sessions and origin==target.origin and sha=='a'*64)
    previous_grant=issue_preflight(task,target,receipts,identity_only=True)
    task=store.transition(task['id'],'discovering',preflight_receipt=previous_grant)
    action=store.propose_action(task['id'],'fresh-candidate',
        LocalBrowserAdapter(None).specification(target,control='candidate'))
    store.dispatch_local(task['id'],action['id'],previous_grant)
    execution=seal_execution({'task_id':task['id'],'action_id':action['id'],
        'spec_sha256':action['spec_sha256'],'preflight_sha256':digest(previous_grant['body']),
        'session_id':target.session_id,'target_attestation':target.attestation,
        'observation':{'submitted':True,'dialog_count':1}})
    store.record_local_result(task['id'],action['id'],execution)
    from app.audit_strategy_registry import DOM_FORM_DIALOG,DOM_FORM_SAFE_CONTROL
    parent_body={'kind':'abstract_planner','task_id':task['id'],'plan':{
        'action':'ASSEMBLE','rule_ir':DOM_FORM_DIALOG}}
    with store.engine.begin() as conn:
        current=store._task(conn,task['id'])
        store._event(conn,current,'abstract_plan',parent_body)
    feedback_body={'kind':'abstract_feedback_plan','task_id':task['id'],
        'action_id':action['id'],'parent_plan_sha256':digest(parent_body),
        'execution_sha256':digest(execution['body']),'expires_at':time.time()+240,
        'plan':{'action':'ASSEMBLE','rule_ir':DOM_FORM_SAFE_CONTROL},
        'execution_authorized':False,'new_model_forwards':0,'action_changed':False,
        'strategy_changed':True}
    feedback={'body':feedback_body,'signature':_signature(feedback_body)}
    with store.engine.begin() as conn:
        current=store._task(conn,task['id'])
        store._event(conn,current,'abstract_feedback_plan',feedback_body)

    # A fresh session needs a new target; issuance cannot bless the old container.
    with pytest.raises(ValueError,match='feedback_preflight_scope_mismatch'):
        issue_feedback_preflight(store.get(task['id']),target,previous_grant,feedback,execution)

    successor=LocalFixture.__new__(LocalFixture)
    successor.origin=target.origin;successor.session_id='safe-control-session'
    successor.matched_suite=True
    successor.script_sha256=target.script_sha256
    successor.attestation={**target.attestation,'session_id':successor.session_id,
        'container_id':'safe-control-container'}
    monkeypatch.setattr(successor,'verify_identity',lambda:True)
    live_sessions.add(successor.session_id)
    next_grant=issue_feedback_preflight(store.get(task['id']),successor,
        previous_grant,feedback,execution)
    rebound=store.rebind_feedback_preflight(task['id'],previous_grant,next_grant,feedback,execution)
    assert rebound['config']['preflight_sha256']==digest(next_grant['body'])
    assert rebound['config']['preflight_lineage']['action_index']==2
    assert any(row['type']=='feedback_preflight_rebound' for row in store.event_list(task['id']))
    followup=store.propose_action(task['id'],'fresh-safe-control',
        LocalBrowserAdapter(None).specification(successor,control='negative'))
    with pytest.raises(TaskConflict,match='execution_preflight'):
        store.dispatch_local(task['id'],followup['id'],previous_grant)
    store.dispatch_local(task['id'],followup['id'],next_grant)
    followup_execution=seal_execution({'task_id':task['id'],'action_id':followup['id'],
        'spec_sha256':followup['spec_sha256'],'preflight_sha256':digest(next_grant['body']),
        'session_id':successor.session_id,'target_attestation':successor.attestation,
        'observation':{'submitted':True,'dialog_count':0}})
    store.record_local_result(task['id'],followup['id'],followup_execution)

    authorization=issue_matched_suite_step(store.get(task['id']),next_grant,
        followup_execution,'dom_submit_candidate',3)
    third=LocalFixture.__new__(LocalFixture)
    third.origin=target.origin;third.session_id='candidate-replay-session'
    third.script_sha256=target.script_sha256;third.matched_suite=True
    third.attestation={**successor.attestation,'session_id':third.session_id,
        'container_id':'candidate-replay-container'}
    monkeypatch.setattr(third,'verify_identity',lambda:True)
    live_sessions.add(third.session_id)
    third_grant=issue_matched_suite_preflight(store.get(task['id']),third,
        next_grant,authorization,followup_execution)
    rebound_again=store.rebind_matched_suite_preflight(task['id'],next_grant,
        third_grant,authorization,followup_execution)
    assert rebound_again['config']['preflight_lineage']['role_ref']=='dom_submit_candidate'
    assert rebound_again['config']['preflight_lineage']['action_index']==3
    suite_candidate=store.propose_action(task['id'],'fresh-suite-candidate',
        LocalBrowserAdapter(None).specification(third,control='candidate'))
    with pytest.raises(TaskConflict,match='execution_preflight'):
        store.dispatch_local(task['id'],suite_candidate['id'],next_grant)
    store.dispatch_local(task['id'],suite_candidate['id'],third_grant)

def test_matched_suite_can_start_independently_after_model_candidate(runtime,monkeypatch):
    store,target,task,receipts,_=runtime
    target.matched_suite=True
    target.session_id='initial-candidate-session'
    target.attestation={'session_id':target.session_id,'container_id':'initial-candidate-container',
        'image_id':'node-image','target_implementation_sha256':'b'*64,'page_sha256':'c'*64,
        'source_sha256':'a'*64,'fixture_profile':'dom_matched_suite_v1',
        'network':'none','readonly_root':True,'mounts':[]}
    monkeypatch.setattr(target,'verify_identity',lambda:True)
    live_sessions={target.session_id}
    monkeypatch.setattr('app.audit_local_fixture.session_live',lambda sid,origin,sha:
        sid in live_sessions and origin==target.origin and sha=='a'*64)
    grant=issue_preflight(task,target,receipts,identity_only=True)
    store.transition(task['id'],'discovering',preflight_receipt=grant)
    action=store.propose_action(task['id'],'suite-initial-candidate',
        LocalBrowserAdapter(None).specification(target,control='candidate'))
    store.dispatch_local(task['id'],action['id'],grant)
    execution=seal_execution({'task_id':task['id'],'action_id':action['id'],
        'spec_sha256':action['spec_sha256'],'preflight_sha256':digest(grant['body']),
        'session_id':target.session_id,'target_attestation':target.attestation,
        'observation':{'submitted':True,'dialog_count':1}})
    store.record_local_result(task['id'],action['id'],execution)

    from app.audit_strategy_registry import DOM_FORM_DIALOG
    parent={'kind':'abstract_planner','task_id':task['id'],
        'plan':{'action':'ASSEMBLE','rule_ir':DOM_FORM_DIALOG}}
    feedback={'kind':'abstract_feedback_plan','task_id':task['id'],
        'plan':{'action':'ASSEMBLE','rule_ir':DOM_FORM_DIALOG},'execution_authorized':False}
    with store.engine.begin() as conn:
        current=store._task(conn,task['id'])
        store._event(conn,current,'abstract_plan',parent)
        store._event(conn,current,'abstract_feedback_plan',feedback)

    step=issue_matched_suite_step(store.get(task['id']),grant,execution,
        'dom_submit_hard_negative',2)
    successor=LocalFixture.__new__(LocalFixture)
    successor.origin=target.origin;successor.session_id='suite-negative-session'
    successor.script_sha256=target.script_sha256;successor.matched_suite=True
    successor.attestation={**target.attestation,'session_id':successor.session_id,
        'container_id':'suite-negative-container'}
    monkeypatch.setattr(successor,'verify_identity',lambda:True)
    live_sessions.add(successor.session_id)
    next_grant=issue_matched_suite_preflight(store.get(task['id']),successor,
        grant,step,execution)
    rebound=store.rebind_matched_suite_preflight(task['id'],grant,next_grant,step,execution)
    assert rebound['config']['preflight_lineage']['action_index']==2
    assert rebound['config']['preflight_lineage']['role_ref']=='dom_submit_hard_negative'
    negative=store.propose_action(task['id'],'suite-independent-negative',
        LocalBrowserAdapter(None).specification(successor,control='negative'))
    store.dispatch_local(task['id'],negative['id'],next_grant)

def test_prototype_matched_suite_rebind_preserves_profile_and_fixed_role_order(runtime,monkeypatch):
    store,target,task,receipts,_=runtime
    profile='prototype_matched_suite_v1'
    target.matched_suite=True;target.fixture_profile=profile
    target.session_id='prototype-initial-session'
    target.attestation={'session_id':target.session_id,'container_id':'prototype-initial-container',
        'image_id':'node-image','target_implementation_sha256':'b'*64,'page_sha256':'c'*64,
        'source_sha256':target.script_sha256,'fixture_profile':profile,
        'network':'none','readonly_root':True,'mounts':[]}
    monkeypatch.setattr(target,'verify_identity',lambda:True)
    live_sessions={target.session_id}
    monkeypatch.setattr('app.audit_local_fixture.session_live',lambda sid,origin,sha:
        sid in live_sessions and origin==target.origin and sha==target.script_sha256)
    grant=issue_preflight(task,target,receipts,identity_only=True)
    store.transition(task['id'],'discovering',preflight_receipt=grant)
    adapter=PrototypeEffectBrowserAdapter()
    candidate=store.propose_action(task['id'],'prototype-suite-candidate',
        adapter.specification(target,control='candidate'))
    store.dispatch_local(task['id'],candidate['id'],grant)
    execution=seal_execution({'task_id':task['id'],'action_id':candidate['id'],
        'spec_sha256':candidate['spec_sha256'],'preflight_sha256':digest(grant['body']),
        'session_id':target.session_id,'target_attestation':target.attestation,
        'observation':{'submitted':True,'dialog_count':0}})
    store.record_local_result(task['id'],candidate['id'],execution)

    with store.engine.begin() as conn:
        current=store._task(conn,task['id'])
        store._event(conn,current,'abstract_plan',{'kind':'abstract_planner',
            'task_id':task['id'],'plan':{'action':'ASSEMBLE'}})
        store._event(conn,current,'abstract_feedback_plan',{'kind':'abstract_feedback_plan',
            'task_id':task['id'],'plan':{'action':'REPAIR'},'execution_authorized':False})

    current=store.get(task['id'])
    with pytest.raises(ValueError,match='matched_suite_step_scope_invalid'):
        issue_matched_suite_step(current,grant,execution,
            'prototype_submit_reference',2)
    step=issue_matched_suite_step(current,grant,execution,
        'prototype_submit_hard_negative',2)
    successor=LocalFixture.__new__(LocalFixture)
    successor.origin=target.origin;successor.session_id='prototype-negative-session'
    successor.script_sha256=target.script_sha256;successor.matched_suite=True
    successor.fixture_profile=profile
    successor.attestation={**target.attestation,'session_id':successor.session_id,
        'container_id':'prototype-negative-container'}
    monkeypatch.setattr(successor,'verify_identity',lambda:True)
    live_sessions.add(successor.session_id)
    next_grant=issue_matched_suite_preflight(current,successor,grant,step,execution)
    rebound=store.rebind_matched_suite_preflight(task['id'],grant,next_grant,step,execution)
    assert rebound['config']['preflight_lineage']['action_index']==2
    assert rebound['config']['preflight_lineage']['role_ref']=='prototype_submit_hard_negative'
    negative=store.propose_action(task['id'],'prototype-suite-negative',
        adapter.specification(successor,control='negative'))
    store.dispatch_local(task['id'],negative['id'],next_grant)

@pytest.mark.parametrize('field,value,error',[('baseline_revision',99,'revision'),
    ('baseline_task_id','another-task','revision'),('baseline_expires_at',0,'expired'),
    ('baseline_expires_at',float('inf'),'expired')])
def test_stale_captures_cannot_enter_ledger(runtime,field,value,error):
    store,target,task,receipts=bind_baseline(runtime)
    for r in receipts:r['body'][field]=value;r['signature']=_signature(r['body'])
    with pytest.raises(TaskError,match=error):
        store.record_runtime_evidence(task['id'],'model_forward_receipts',{'receipts':receipts})
    assert store.get(task['id'])['revision']==task['revision']

@pytest.mark.parametrize('field',['baseline_session_id','baseline_receipt_sha256','successor_input_sha256'])
def test_two_forwards_cannot_mix_captures(runtime,field):
    store,_,task,receipts=bind_baseline(runtime)
    receipts[1]['body'][field]='different';receipts[1]['signature']=_signature(receipts[1]['body'])
    with pytest.raises(TaskError,match='pair_mismatch'):
        store.record_runtime_evidence(task['id'],'model_forward_receipts',{'receipts':receipts})
