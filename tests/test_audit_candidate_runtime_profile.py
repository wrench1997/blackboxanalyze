import time,threading,pytest
from app.audit_runtime_contract import ModelWorker,validate_baseline_pair
from app.audit_candidate_registry import PROFILE,PINS,UNCERTAINTY_PROFILE,PROFILES

def test_collector_profile_explicit_pinned_schema_and_default_preserved():
 from app.audit_candidate_registry import COLLECTOR_PROFILE,SCHEMAS
 assert PROFILE=='axis_grammar_pilot_v1'
 assert PROFILES[COLLECTOR_PROFILE]['B']==PINS['B']
 assert PROFILES[COLLECTOR_PROFILE]['A'][2]=='343447493065ac65bfad17f72e85fa266e1cace4e164f25691cb2f58b8320c8d'
 assert SCHEMAS[COLLECTOR_PROFILE]=='bba-A-collector-coordinates-v1'

def test_collector_v2_has_independent_identity_and_preserves_parent():
 from app.audit_candidate_registry import COLLECTOR_PROFILE,COLLECTOR_V2_PROFILE,SCHEMAS
 assert PROFILES[COLLECTOR_PROFILE]['A'][2]=='343447493065ac65bfad17f72e85fa266e1cace4e164f25691cb2f58b8320c8d'
 assert PROFILES[COLLECTOR_V2_PROFILE]['A'][2]=='c3b444587fa2175bcdcb4dec78a228453e030a849f7e55d9ee178385c305af1c'
 assert PROFILES[COLLECTOR_V2_PROFILE]['B']==PINS['B']
 assert SCHEMAS[COLLECTOR_V2_PROFILE]=='bba-A-collector-coordinates-v2'

def task():return {'id':'task','status':'preflight','revision':2,'config':{}}
def rows():
 common={'baseline_task_id':'task','baseline_session_id':'session','baseline_revision':2,'baseline_expires_at':time.time()+200,
   'baseline_receipt_sha256':'c'*64,'successor_input_sha256':'a'*64,'source_sha256':'b'*64}
 return [{'body':dict(common,slot=s,model_profile=PROFILE,model_id=PINS[s][0],checkpoint_sha256=PINS[s][2])} for s in ('A','B')]
def test_profile_bound_pair_is_versioned_and_default_legacy_still_accepted():
 validate_baseline_pair(rows(),task())
 validate_baseline_pair([{'body':{}},{'body':{}}],task())

def test_uncertainty_profile_has_distinct_pinned_A_and_shared_B_identity():
 assert UNCERTAINTY_PROFILE!=PROFILE
 assert PROFILES[UNCERTAINTY_PROFILE]['A'][2]!=PINS['A'][2]
 assert PROFILES[UNCERTAINTY_PROFILE]['B']==PINS['B']
 rows2=[{'body':dict(x['body'],model_profile=UNCERTAINTY_PROFILE,
   model_id=PROFILES[UNCERTAINTY_PROFILE][x['body']['slot']][0],
   checkpoint_sha256=PROFILES[UNCERTAINTY_PROFILE][x['body']['slot']][2])} for x in rows()]
 validate_baseline_pair(rows2,task())
def test_mixed_profile_cannot_form_pair():
 r=rows();r[1]['body'].pop('model_profile')
 with pytest.raises(ValueError,match='profile_pair'):validate_baseline_pair(r,task())
def test_wrong_checkpoint_cannot_use_candidate_profile():
 r=rows();r[0]['body']['checkpoint_sha256']='d'*64
 with pytest.raises(ValueError,match='identity'):validate_baseline_pair(r,task())
def test_candidates_require_bound_capture_not_legacy_unbound_path():
 r=rows()
 for x in r:
  for k in list(x['body']):
   if k.startswith('baseline_'):x['body'].pop(k)
 with pytest.raises(ValueError,match='baseline_required'):validate_baseline_pair(r,task())
def test_candidate_parent_rejects_no_capture_before_child_io():
 worker=ModelWorker.__new__(ModelWorker);worker.profile=PROFILE;worker._forward_lock=threading.Lock()
 with pytest.raises(ValueError,match='verified_baseline'):worker.forward('irrelevant')
def test_unknown_profile_rejected_before_process_or_log(tmp_path):
 with pytest.raises(ValueError,match='unknown_model_profile'):ModelWorker(tmp_path/'log',profile='bad')
 assert not (tmp_path/'log').exists()
