import time,copy,pytest
from sqlalchemy import create_engine
from app.audit_task_store import AuditTaskStore,metadata,TaskError,TaskConflict
from app.audit_runtime_contract import _signature

def signed(body):return {'body':body,'signature':_signature(body)}
@pytest.fixture
def store(tmp_path):
 e=create_engine('sqlite:///'+str(tmp_path/'db.sqlite'));metadata.create_all(e);yield AuditTaskStore(e);e.dispose()
def receipt(task):
 now=time.time();capture={'kind':'web_baseline_observation','task_id':task['id'],'revision':task['revision'],'origin':task['target_origin'],
   'source_sha256':'a'*64,'session_id':'test','input_sha256':'b'*64,'issued_at':now,'expires_at':now+300}
 b={'kind':'isolated_candidate_forward_observation','task_id':task['id'],'revision':task['revision'],'source_sha256':'a'*64,'session_id':'test',
    'slot':'B','trusted_preflight_eligible':False,'forward_count':1,'input_sha256':'c'*64}
 body={'kind':'candidate_diagnostic_batch','task_id':task['id'],'revision':task['revision'],'capture_receipt':signed(capture),
   'candidate_receipts':[signed(b)],'compatibility':{'input_sha256':'b'*64,'forward_allowed':False},'trusted_preflight_eligible':False}
 return signed(body)
def started(s):return s.control(s.create('http://127.0.0.1:18761')['id'],'start')
def test_candidate_diagnostics_persist_but_never_authorize(store):
 t=started(store);store.record_candidate_diagnostic(t['id'],receipt(t))
 assert store.get(t['id'])['revision']==3
 assert store.event_list(t['id'])[-1]['type']=='candidate_diagnostic'
 r=store.report(t['id']);assert r['model_receipts']==[] and r['verdict']['status']=='not_evaluated' and not r['model_authorized_probe']
 assert not store.action_list(t['id'])
def test_replay_stale_capture_rejected(store):
 t=started(store);r=receipt(t);store.record_candidate_diagnostic(t['id'],r)
 with pytest.raises(TaskConflict):store.record_candidate_diagnostic(t['id'],r)
@pytest.mark.parametrize('field,value',[('trusted_preflight_eligible',True),('forward_count',0),('source_sha256','d'*64)])
def test_resigned_inner_bad_bindings_rejected(store,field,value):
 t=started(store);r=receipt(t);b=r['body'];inner=b['candidate_receipts'][0]['body'];inner[field]=value
 b['candidate_receipts']=[signed(inner)]
 with pytest.raises(TaskError):store.record_candidate_diagnostic(t['id'],signed(b))
def test_paused_task_rejects_telemetry(store):
 t=started(store);r=receipt(t);store.control(t['id'],'pause')
 with pytest.raises(TaskConflict):store.record_candidate_diagnostic(t['id'],r)
def test_expired_capture_rejected(store):
 t=started(store);r=receipt(t);b=r['body'];cap=b['capture_receipt']['body'];cap['issued_at']-=400;cap['expires_at']-=400;b['capture_receipt']=signed(cap)
 with pytest.raises(TaskError):store.record_candidate_diagnostic(t['id'],signed(b))
