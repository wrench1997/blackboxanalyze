import time,pytest
from sqlalchemy import create_engine
from app.audit_task_store import AuditTaskStore,metadata,TaskConflict
from app.audit_runtime_contract import seal_execution,issue_preflight,digest,_signature
from app.audit_local_fixture import LocalFixture
from app.audit_local_adapter import LocalBrowserAdapter

@pytest.fixture
def runtime(tmp_path,monkeypatch):
 e=create_engine('sqlite:///'+str(tmp_path/'recovery.sqlite'));metadata.create_all(e);s=AuditTaskStore(e)
 target=LocalFixture.__new__(LocalFixture);target.origin='http://127.0.0.1:18761';target.session_id='recovery-session';target.script_sha256='a'*64
 target.attestation={'source_sha256':'a'*64,'network':'none','readonly_root':True,'mounts':[],'container_id':'c1'}
 monkeypatch.setattr(target,'verify',lambda:True)
 monkeypatch.setattr('app.audit_local_fixture.session_live',lambda sid,o,sha:(sid,o,sha)==(target.session_id,target.origin,target.script_sha256))
 task=s.control(s.create(target.origin)['id'],'start')
 receipts=[]
 for slot in ('A','B'):
  body={'kind':'model_forward','slot':slot,'forward_count':1,'source_sha256':'a'*64}
  receipts.append({'body':body,'signature':_signature(body)})
 grant=issue_preflight(task,target,receipts);yield s,target,task,grant
 e.dispose()

def dispatched(runtime):
 s,target,t,g=runtime;s.transition(t['id'],'discovering',preflight_receipt=g)
 action=s.propose_action(t['id'],'recover-once',LocalBrowserAdapter(None).specification(target))
 s.dispatch_local(t['id'],action['id'],g);return action

def test_observed_action_reconciles_partial_without_replay(runtime):
 s,target,t,g=runtime;a=dispatched(runtime)
 receipt=seal_execution({'task_id':t['id'],'action_id':a['id'],'spec_sha256':a['spec_sha256'],'preflight_sha256':digest(g['body']),
  'session_id':target.session_id,'target_attestation':target.attestation,'observation':{'submitted':True}})
 s.record_local_result(t['id'],a['id'],receipt)
 r=s.reconcile_interrupted_task(t['id'])
 assert r['status']=='partial' and not r['automatic_redispatch'] and r['actions'][0]['status']=='observed'
 assert s.action_list(t['id'])[0]['status']=='observed'
 assert s.report(t['id'])['verdict']['status']=='not_evaluated'
 with pytest.raises(TaskConflict,match='not_interrupted'):s.reconcile_interrupted_task(t['id'])

def test_expired_dispatched_action_becomes_unknown_not_retried(runtime):
 s,target,t,g=runtime;dispatched(runtime)
 r=s.reconcile_interrupted_task(t['id'],now=time.time()+200)
 assert r['status']=='partial' and r['actions'][0]['status']=='unknown_outcome'
 assert s.action_list(t['id'])[0]['status']=='unknown_outcome' and not r['automatic_redispatch']

@pytest.mark.parametrize('interrupted_status',['discovering','analyzing','validating','reporting'])
def test_recovery_records_valid_transition_path_from_every_active_status(runtime,interrupted_status):
 s,target,t,g=runtime;dispatched(runtime)
 if interrupted_status in {'analyzing','validating','reporting'}:
  s.transition(t['id'],'analyzing')
 if interrupted_status in {'validating','reporting'}:
  s.transition(t['id'],'validating')
 if interrupted_status=='reporting':s.transition(t['id'],'reporting')

 result=s.reconcile_interrupted_task(t['id'],now=time.time()+200)
 assert result['status']=='partial' and result['verdict']=='not_evaluated'
 assert result['actions'][0]['status']=='unknown_outcome' and result['automatic_redispatch'] is False
 events=s.event_list(t['id'])
 recovery=next(row for row in events if row['type']=='task_reconciled_after_interruption')
 transitions=[row['payload'] for row in events if row['type']=='task_transition' and row['sequence']>recovery['sequence']]
 expected=([{'from':interrupted_status,'to':'reporting','reason':'interrupted_evidence_requires_review'}]
  if interrupted_status!='reporting' else [])
 expected.append({'from':'reporting','to':'partial','reason':'interrupted_evidence_requires_review'})
 assert transitions==expected

def test_active_dispatch_lease_is_not_reconciled_early(runtime):
 s,target,t,g=runtime;dispatched(runtime)
 with pytest.raises(TaskConflict,match='active_dispatch_lease'):
  s.reconcile_interrupted_task(t['id'],now=time.time())
 assert s.get(t['id'])['status']=='discovering' and s.action_list(t['id'])[0]['status']=='dispatched'

def test_active_undispatched_lease_is_preserved(runtime):
 from sqlalchemy import update
 from app.audit_task_store import actions
 s,target,t,g=runtime;a=dispatched(runtime)
 with s.engine.begin() as c:c.execute(update(actions).where(actions.c.id==a['id']).values(status='leased',lease_until=time.time()+200))
 with pytest.raises(TaskConflict,match='active_dispatch_lease'):s.reconcile_interrupted_task(t['id'])
 assert s.action_list(t['id'])[0]['status']=='leased'

def test_active_preflight_worker_lease_is_not_reconciled_early(runtime):
 s,target,t,g=runtime
 task=s.control(s.create(target.origin)['id'],'start')
 s.claim_preflight(task['id'])
 claimed=s.get(task['id'])
 with pytest.raises(TaskConflict,match='active_preflight_worker_lease'):
  s.reconcile_interrupted_task(task['id'],expected_revision=claimed['revision'])
 unchanged=s.get(task['id'])
 assert unchanged['status']=='preflight'
 assert unchanged['config']['preflight_worker']['expires_at']==claimed['config']['preflight_worker']['expires_at']

def test_expired_preflight_worker_fails_closed_without_reclaim_or_dispatch(runtime):
 s,target,t,g=runtime
 task=s.control(s.create(target.origin)['id'],'start')
 s.claim_preflight(task['id'])
 claimed=s.get(task['id'])
 expiry=claimed['config']['preflight_worker']['expires_at']
 result=s.reconcile_interrupted_task(task['id'],now=expiry+1,
  expected_revision=claimed['revision'])
 recovered=s.get(task['id'])
 assert result['status']=='failed' and result['automatic_redispatch'] is False
 assert recovered['status']=='failed' and 'preflight_worker' not in recovered['config']
 assert s.action_list(task['id'])==[]
 assert [row['type'] for row in s.event_list(task['id'])][-3:]==[
  'preflight_worker_expired','task_reconciled_after_interruption','task_transition']
 assert s.report(task['id'])['verdict']['status']=='not_evaluated'

def test_unclaimed_preflight_gets_handoff_grace_then_terminal_failure(runtime):
 s,target,t,g=runtime
 task=s.control(s.create(target.origin)['id'],'start')
 started=next(row for row in s.event_list(task['id']) if row['type']=='task_control')
 with pytest.raises(TaskConflict,match='preflight_worker_start_pending'):
  s.reconcile_interrupted_task(task['id'],now=started['created_at']+1,
   expected_revision=task['revision'])
 result=s.reconcile_interrupted_task(task['id'],now=started['created_at']+4,
  expected_revision=task['revision'])
 assert result['status']=='failed' and result['automatic_redispatch'] is False
 assert s.get(task['id'])['status']=='failed' and not s.action_list(task['id'])

@pytest.mark.parametrize('now',[float('nan'),float('inf'),True,'later'])
def test_invalid_recovery_time_cannot_release_action(runtime,now):
 from app.audit_task_store import TaskError
 s,target,t,g=runtime;dispatched(runtime)
 with pytest.raises(TaskError,match='invalid_reconciliation_time'):s.reconcile_interrupted_task(t['id'],now=now)
 assert s.action_list(t['id'])[0]['status']=='dispatched'
