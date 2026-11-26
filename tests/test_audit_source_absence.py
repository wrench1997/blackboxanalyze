import copy,hashlib,time
import pytest
from app.audit_source_absence import measured_axes,source_absence
from app.audit_repair_sources import protocol,case_source
from app.audit_web_observation import encode_successor,verify_baseline
from app.audit_runtime_contract import digest,_signature
def example():
 axes=['method','surface_context','surface_family','parameter_role','encoding_observed','filter_state','filter_class','surface_syntax_observed','surface_shape_observed','response_shape_observed','history_action','belief_state','step_budget']
 return {'document_structure':{'elements':[]},'request_transport':{'method':'GET'}},{a:{'state':'not_observed','value':'not_observed','provenance':'no_measurement'} for a in axes}

def ledger():return [{'sequence':1,'type':'task_created'},{'sequence':2,'type':'task_control'}]

def test_reviewed_source_inventory_not_default_or_WAF_proof():
 for c in protocol()['cases']:
  core,proof=measured_axes(case_source(c['case_ref']),ledger(),2)
  assert len(core)==4 and all(v['state']=='observed' for v in core.values())
  assert proof['counts']['call_nodes']>0 and proof['counts']['named_nodes']>0
  assert not proof['WAF_absence_inferred'] and not proof['identity_for_all_inputs_proved']
  assert not proof['numeric_calibrated_prior_inferred']
  assert 'source_sha256' not in str(core)

def test_pinned_matched_suite_frontend_has_only_measured_source_absence_axes():
 from app.audit_local_fixture import MATCHED_SUITE_SCRIPT
 core,proof=measured_axes(MATCHED_SUITE_SCRIPT,ledger(),2)
 assert proof['status']=='measured_closed_source_absence'
 assert proof['scope']=='frontend_script_only'
 assert proof['counts']['encoding_calls']==0 and proof['counts']['filter_transform_calls']==0
 assert set(core)=={'encoding_observed','filter_class','filter_state','belief_state'}
 assert all(value['state']=='observed' for value in core.values())
 assert proof['WAF_absence_inferred'] is False
 assert proof['identity_for_all_inputs_proved'] is False

def test_reviewed_local_post_contract_frontend_only_measures_source_absence():
 from app.audit_local_fixture import HTTP_POST_SUITE_SCRIPT
 core,proof=measured_axes(HTTP_POST_SUITE_SCRIPT,ledger(),2)
 assert proof['status']=='measured_closed_source_absence'
 assert proof['counts']['encoding_calls']==0 and proof['counts']['filter_transform_calls']==0
 assert set(core)=={'encoding_observed','filter_class','filter_state','belief_state'}
 assert core['encoding_observed']['value']=='json_utf8'
 assert core['filter_class']['value']=='none_in_closed_frontend_source'
 assert proof['WAF_absence_inferred'] is False

def test_reviewed_dom_post_frontend_measures_json_transport_and_no_filter_calls():
 from app.audit_local_fixture import POST_DOM_SUITE_SCRIPT
 core,proof=measured_axes(POST_DOM_SUITE_SCRIPT,ledger(),2)
 assert proof['status']=='measured_closed_source_absence'
 assert proof['request_encoding_projection']=={
  'declaration_count':1,'method':'post','target_shape':'path_like',
  'path_sha256':hashlib.sha256(b'/echo').hexdigest(),
  'content_type_class':'json','body_encoding':'json_utf8',
  'runtime_fetch_proved':False,'model_send_permission':False}
 assert core['encoding_observed']=={
  'state':'observed','value':'json_utf8','provenance':'closed_script_fetch_json_declaration'}
 assert core['filter_class']['value']=='none_in_closed_frontend_source'
 assert core['filter_state']['value']=='no_frontend_filter_declared'
 assert proof['WAF_absence_inferred'] is False

@pytest.mark.parametrize('script',['sink(value);','value=encodeURIComponent(value);','function f(x){return x;}'])
def test_unknown_source_keeps_missing(script):
 core,proof=measured_axes(script,ledger(),2)
 assert core=={} and proof['status']=='unknown_source'

def test_incomplete_ledger_cannot_invent_belief():
 with pytest.raises(ValueError,match='snapshot_incomplete'):measured_axes(case_source('bound_class_v2:markup'),ledger(),3)
 events=ledger()+[{'sequence':3,'type':'abstract_plan'}]
 core,proof=measured_axes(case_source('bound_class_v2:markup'),events,3)
 assert 'belief_state' not in core and not proof['ledger_snapshot']['no_belief_updates']

def test_new_signed_receipt_binds_provenance_and_scope():
 script=case_source('bound_class_v2:markup');obs,core=example();measured,proof=measured_axes(script,ledger(),2);core.update(measured)
 record=encode_successor(obs,core)
 body={'kind':'web_baseline_observation','task_id':'t1','source_sha256':hashlib.sha256(script.encode()).hexdigest(),
  'input_sha256':record['input_sha256'],'observation_sha256':digest(obs),'core_axes_sha256':digest(core),
  'issued_at':time.time(),'expires_at':time.time()+300,'observer_profile':'closed_frontend_source_v1','axis_measurement':proof}
 capture={'input':record,'receipt':{'body':body,'signature':_signature(body)}}
 assert verify_baseline(capture,script,'t1')
 forged=copy.deepcopy(capture);forged['input']['core_axes']['filter_class']['provenance']='invented'
 assert not verify_baseline(forged,script,'t1')
 forged=copy.deepcopy(capture);forged['receipt']['body']['axis_measurement']['WAF_absence_inferred']=True
 assert not verify_baseline(forged,script,'t1')

def test_catalog_changes_do_not_expand_reviewed_allowlist(monkeypatch):
 from app import audit_repair_sources
 split,original=audit_repair_sources.GROUPS['bound_class_v2']
 monkeypatch.setitem(audit_repair_sources.GROUPS,'bound_class_v2',(split,original+'\nunknownEncoder();'))
 assert source_absence(audit_repair_sources.case_source('bound_class_v2:markup'))['status']=='unknown_source'
