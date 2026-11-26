import time,copy,hashlib
import pytest
from sqlalchemy import create_engine
from app.audit_task_store import AuditTaskStore,metadata
from app.audit_runtime_contract import digest,_signature
from app.audit_local_adapter import PlanBoundBrowserAdapter
from app.audit_web_observation import encode_successor
from app.audit_strategy_registry import PROTOTYPE_OBJECT_EFFECT, strategy_refs_for

def sign(b):return {'body':b,'signature':_signature(b)}

@pytest.fixture
def intent(tmp_path):
 e=create_engine('sqlite:///'+str(tmp_path/'plans.sqlite'));metadata.create_all(e);s=AuditTaskStore(e)
 t=s.control(s.create('http://127.0.0.1:18761')['id'],'start')
 common={'baseline_task_id':t['id'],'baseline_session_id':'session','baseline_revision':t['revision'],
  'baseline_expires_at':time.time()+200,'baseline_receipt_sha256':'a'*64,'successor_input_sha256':'b'*64,'source_sha256':'c'*64}
 receipts=[sign(dict(common,kind='model_forward',slot=slot,forward_count=1)) for slot in ('A','B')]
 s.record_runtime_evidence(t['id'],'model_forward_receipts',{'receipts':receipts});t=s.get(t['id'])
 ir={'transport_ref':'dom_form','parameter_ref':'dom_input','variant_ref':'readonly_dom_dialog','setup_ref':'fresh_local','observation_ref':'typed_effect'}
 plan={'action':'ASSEMBLE','ask_fields':[],'hypothesis_refs':['dom_markup_flow'],'rule_ir':ir}
 b={'kind':'abstract_planner','task_id':t['id'],'revision':t['revision'],'expires_at':time.time()+100,
    'missing_axes':[],'plan':plan,'plan_sha256':digest(plan),'execution_authorized':False,
    'model_receipt_hashes':[digest(x['body']) for x in receipts],'input_sha256':'b'*64,
    'available_strategies':[ir],'available_strategies_sha256':digest([ir])}
 p=sign(b);s.record_abstract_plan(t['id'],p)
 yield s,t['id'],p,receipts
 e.dispose()

def test_only_current_persisted_plan_can_select_adapter(intent):
 s,t,p,r=intent;assert PlanBoundBrowserAdapter(None).validate_intent(s,t,p,r)['status']=='preflight'

@pytest.mark.parametrize('mode',['pause','resume','cancel','extra_action'])
def test_state_change_invalidates_before_browser_or_preflight(intent,mode):
 s,t,p,r=intent
 if mode=='resume':s.control(t,'pause');s.control(t,'resume')
 elif mode=='extra_action':s.propose_action(t,'foreign',{'adapter_ref':'a','target_origin':s.get(t)['target_origin'],'role_ref':'dom_submit','input_hash':'a'*64,'effect_class':'readonly'})
 else:s.control(t,mode)
 with pytest.raises(ValueError,match='stale'):PlanBoundBrowserAdapter(None).validate_intent(s,t,p,r)

@pytest.mark.parametrize('mode',['signature','missing','unsupported','unpersisted','pair'])
def test_invalid_execution_intent_cannot_select_probe(intent,mode):
 s,t,p,r=intent;p=copy.deepcopy(p);r=copy.deepcopy(r)
 if mode=='signature':p['signature']='0'*64
 if mode=='missing':p['body']['missing_axes']=['filter_class']
 if mode=='unsupported':p['body']['plan']['rule_ir']['transport_ref']='http_get'
 if mode=='unpersisted':p['body']['plan']['hypothesis_refs']=[]
 if mode=='pair':r[0]['signature']='0'*64
 if mode!='signature':
  p['body']['plan_sha256']=digest(p['body']['plan']);p=sign(p['body'])
 with pytest.raises(ValueError):PlanBoundBrowserAdapter(None).validate_intent(s,t,p,r)

def test_no_fallback_for_ask_or_abstain(intent):
 s,t,p,r=intent
 for action in ('ASK','ABSTAIN'):
  q=copy.deepcopy(p);q['body']['plan']={'action':action,'ask_fields':[],'hypothesis_refs':[],'rule_ir':None}
  q['body']['plan_sha256']=digest(q['body']['plan']);q=sign(q['body'])
  with pytest.raises(ValueError):PlanBoundBrowserAdapter(None).validate_intent(s,t,q,r)

def test_prototype_plan_requires_the_same_signed_source_and_disposable_profile(tmp_path,monkeypatch):
 e=create_engine('sqlite:///'+str(tmp_path/'prototype-plan.sqlite'));metadata.create_all(e)
 s=AuditTaskStore(e)
 task=s.control(s.create('http://127.0.0.1:19793')['id'],'start')
 source='(()=>{/* fixed isolated canary */})()'
 source_sha=hashlib.sha256(source.encode()).hexdigest()
 target=type('Target',(),{})()
 target.origin='http://127.0.0.1:19793';target.session_id='prototype-session'
 target.script=source;target.script_sha256=source_sha;target.prototype_suite=True
 target.fixture_profile='prototype_matched_suite_v1'
 target.attestation={'session_id':target.session_id,'source_sha256':source_sha,
  'fixture_profile':target.fixture_profile,'network':'none','readonly_root':True,'mounts':[]}
 target.verify_identity=lambda:True
 core={
  'method':('get','browser_http_response_request'),
  'surface_context':('html_document','browser_content_type_and_dom'),
  'surface_family':('document_markup','browser_dom_structure'),
  'parameter_role':('dom_input','browser_dom_controls'),
  'encoding_observed':('none','unit_test_contract'),
  'filter_state':('no_frontend_filter_declared','unit_test_contract'),
  'filter_class':('none_in_closed_frontend_source','unit_test_contract'),
  'surface_syntax_observed':('parsed_ast','unit_test_contract'),
  'surface_shape_observed':('form_document','browser_dom'),
  'response_shape_observed':('document_markup','browser_http_metadata'),
  'history_action':('none','persistent_action_ledger'),
  'belief_state':('ledger_no_belief_updates','unit_test_contract'),
  'step_budget':('4','persistent_task_budget'),
 }
 core={name:{'state':'observed','value':value,'provenance':provenance}
  for name,(value,provenance) in core.items()}
 observation={'navigation':{'link_count':0}}
 record=encode_successor(observation,core);expires=time.time()+240
 body={'kind':'web_baseline_observation','task_id':task['id'],'revision':task['revision'],
  'origin':target.origin,'session_id':target.session_id,'source_sha256':source_sha,
  'input_sha256':record['input_sha256'],'observation_sha256':digest(observation),
  'core_axes_sha256':digest(core),'issued_at':time.time(),'expires_at':expires,
  'observer_profile':'closed_frontend_source_v1','fixture_profile':target.fixture_profile}
 capture={'input':record,'receipt':sign(body)}
 receipts=[]
 for slot in ('A','B'):
  model={'kind':'model_forward','slot':slot,'forward_count':1,'input_completeness':'complete',
   'checkpoint_sha256':slot.lower()*64,'source_sha256':source_sha,
   'baseline_task_id':task['id'],'baseline_session_id':target.session_id,
   'baseline_revision':task['revision'],'baseline_expires_at':expires,
   'baseline_receipt_sha256':digest(body),'successor_input_sha256':record['input_sha256']}
  receipts.append(sign(model))
 s.record_runtime_evidence(task['id'],'model_forward_receipts',{'receipts':receipts})
 task=s.get(task['id'])
 plan={'action':'ASSEMBLE','ask_fields':[],'hypothesis_refs':['property_merge_flow'],
  'rule_ir':dict(PROTOTYPE_OBJECT_EFFECT)}
 strategies=[dict(PROTOTYPE_OBJECT_EFFECT)]
 refs=strategy_refs_for(task['id'],task['revision'],record['input_sha256'],strategies,
  digest(body),target.fixture_profile)
 planner_body={'kind':'abstract_planner','task_id':task['id'],'revision':task['revision'],
  'expires_at':expires,'missing_axes':[],'plan':plan,'plan_sha256':digest(plan),
  'execution_authorized':False,'model_receipt_hashes':[digest(row['body']) for row in receipts],
  'input_sha256':record['input_sha256'],'available_strategies':strategies,
  'available_strategies_sha256':digest(strategies),'capture_receipt_sha256':digest(body),
  'fixture_profile':target.fixture_profile,'available_strategy_refs':refs,
  'available_strategy_refs_sha256':digest(refs),'selected_strategy_ref':refs[0]}
 parent=sign(planner_body);s.record_abstract_plan(task['id'],parent)
 monkeypatch.setattr('app.audit_web_observation.verify_baseline',
  lambda received,script_text,task_id: received==capture and script_text==source and task_id==task['id'])
 adapter=PlanBoundBrowserAdapter(None)
 assert adapter.validate_intent(s,task['id'],parent,receipts,target=target,capture=capture,
  source_script=source)['status']=='preflight'
 target.fixture_profile='dom_matched_suite_v1'
 with pytest.raises(ValueError,match='prototype_capture_or_target_unbound'):
  adapter.validate_intent(s,task['id'],parent,receipts,target=target,capture=capture,
   source_script=source)
 e.dispose()
