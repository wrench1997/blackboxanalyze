import time,json,copy,pytest,hashlib,threading
from sqlalchemy import create_engine
from app.audit_task_store import AuditTaskStore,metadata,TaskConflict,TaskError
from app.audit_abstract_planner import AbstractPlanner,build_feedback_context,PlannerError
from app.audit_runtime_contract import (digest,_signature,issue_preflight,issue_feedback_preflight,
 seal_execution,verify_signed)
from app.audit_web_observation import encode_successor
from app.audit_policy_supervision import AXES
from app.audit_local_fixture import LocalFixture
from app.audit_local_adapter import LocalBrowserAdapter
from app.pg331_web_tokenizer import _ontology

IR={'transport_ref':'dom_form','parameter_ref':'dom_input','variant_ref':'readonly_dom_dialog','setup_ref':'fresh_local','observation_ref':'typed_effect'}
def sign(body):return {'body':body,'signature':_signature(body)}

@pytest.fixture
def bound(tmp_path,monkeypatch):
 e=create_engine('sqlite:///'+str(tmp_path/'feedback.sqlite'));metadata.create_all(e);s=AuditTaskStore(e)
 source_script='function render(value) { document.querySelector(\'#result\').textContent = value; }'
 source_sha256=hashlib.sha256(source_script.encode()).hexdigest()
 target=LocalFixture.__new__(LocalFixture);target.origin='http://127.0.0.1:18761';target.session_id='unit';target.script_sha256=source_sha256;target.fixture_profile='dom_matched_suite_v1';target.matched_suite=True;target.attestation={'session_id':'unit','container_id':'unit-container','image_id':'unit-image','target_implementation_sha256':'a'*64,'page_sha256':'b'*64,'source_sha256':source_sha256,'network':'none','fixture_profile':'dom_matched_suite_v1','readonly_root':True,'mounts':[]}
 monkeypatch.setattr(target,'verify',lambda:True)
 monkeypatch.setattr(target,'verify_identity',lambda:True)
 live_sessions={(target.session_id,target.origin,target.script_sha256)}
 monkeypatch.setattr('app.audit_local_fixture.session_live',lambda *args:args in live_sessions)
 target._test_live_sessions=live_sessions
 t=s.control(s.create(target.origin)['id'],'start')
 allowed=_ontology()['adapter_token_inventory'];core={}
 for axis in AXES:
  if axis=='step_budget':value='40'
  elif axis=='parameter_role':value='dom_input'
  else:value=next(v for v in allowed[f'runtime_{axis}_value'] if v not in {'unknown','not_observed'})
  core[axis]={'state':'observed','value':value,'provenance':'unit_measurement'}
 record=encode_successor({'navigation':{'form_count':1}},core)
 b={'kind':'web_baseline_observation','task_id':t['id'],'revision':t['revision'],'session_id':target.session_id,'source_sha256':source_sha256,
  'input_sha256':record['input_sha256'],'observation_sha256':digest(record['observations']),'expires_at':time.time()+250,
  'observer_profile':'closed_frontend_source_v1','fixture_profile':'dom_matched_suite_v1'}
 capture={'input':record,'receipt':sign(b)}
 receipts=[sign({'kind':'model_forward','slot':slot,'forward_count':1,'input_completeness':'unit','checkpoint_sha256':slot.lower()*64,
  'source_sha256':source_sha256,'baseline_task_id':t['id'],'baseline_session_id':target.session_id,'baseline_revision':t['revision'],
  'baseline_expires_at':b['expires_at'],'baseline_receipt_sha256':digest(b),'successor_input_sha256':record['input_sha256']}) for slot in ('A','B')]
 s.record_runtime_evidence(t['id'],'model_forward_receipts',{'receipts':receipts});t=s.get(t['id'])
 from app.audit_strategy_registry import strategies_for_baseline
 available=strategies_for_baseline(capture)
 plan={'action':'ASSEMBLE','ask_fields':[],'hypothesis_refs':['dom_markup_flow'],'rule_ir':dict(IR)}
 parent=sign({'kind':'abstract_planner','task_id':t['id'],'revision':t['revision'],'expires_at':b['expires_at'],'input_sha256':record['input_sha256'],
  'missing_axes':[],'model_receipt_hashes':[digest(r['body']) for r in receipts],'plan':plan,'plan_sha256':digest(plan),'execution_authorized':False,
  'available_strategies':available,'available_strategies_sha256':digest(available)})
 s.record_abstract_plan(t['id'],parent);grant=issue_preflight(s.get(t['id']),target,receipts);s.transition(t['id'],'discovering',preflight_receipt=grant)
 action=s.propose_action(t['id'],'probe',LocalBrowserAdapter(None).specification(target,control='candidate'));s.dispatch_local(t['id'],action['id'],grant)
 execution=seal_execution({'task_id':t['id'],'action_id':action['id'],'spec_sha256':action['spec_sha256'],'preflight_sha256':digest(grant['body']),
  'session_id':target.session_id,'target_attestation':target.attestation,
  'observation':{'submitted':True,'dialog_count':0,'expected_dialog_matches':0,'result_text_is_canary':True,
  'blocked_requests':0,'fresh_browser_context':True,'raw_payload':'DO_NOT_EXPOSE'}})
 s.record_local_result(t['id'],action['id'],execution)
 s._test_target=target;s._test_source_script=source_script;s._test_grant=grant
 yield s,t['id'],capture,receipts,parent,execution
 e.dispose()

def planner(answer,effect='dialog_not_observed'):
 p=AbstractPlanner()
 class Response:
  def __init__(self,model_answer):self.model_answer=model_answer
  status=200
  def __enter__(self):return self
  def __exit__(self,*args):pass
  def read(self,*args):return json.dumps({'id':'resp-feedback-unit','model':'DeepSeek-V4-Flash-0731',
   'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':json.dumps(self.model_answer)}}]}).encode()
 class Transport:
  def open(self,request,**kwargs):
   payload=json.loads(request.data);assert 'DO_NOT_EXPOSE' not in str(payload)
   context=json.loads(payload['messages'][1]['content']);assert context['feedback']['effect_observation']==effect
   rule_ir=answer.get('rule_ir')
   selected=next((row['strategy_ref'] for row in context['available_strategy_menu']
    if row['rule_ir']==rule_ir),None)
   if rule_ir is not None and selected is None:selected='strategy_not_in_menu'
   model_answer={'action':answer['action'],'ask_fields':answer['ask_fields'],
    'hypothesis_refs':answer['hypothesis_refs'],'strategy_ref':selected}
   return Response(model_answer)
 p.opener=Transport();return p

def test_actual_committed_observation_projected_without_raw_or_oracle(bound):
 context,t,binding=build_feedback_context(*bound)
 assert 'DO_NOT_EXPOSE' not in str(context) and 'oracle_verdict' not in str(context)
 from app.audit_strategy_registry import DOM_FORM_SAFE_CONTROL
 assert context['new_model_forwards']==0 and context['available_strategies']==[DOM_FORM_SAFE_CONTROL]
 assert binding['execution_sha256']==digest(bound[-1]['body'])

def test_feedback_menu_excludes_parent_but_keeps_distinct_source_bound_strategy(bound,monkeypatch):
 from app.audit_strategy_registry import SOURCE_POST_DIALOG
 monkeypatch.setattr('app.audit_abstract_planner.strategies_for_feedback',
  lambda _capture,_parent:[dict(SOURCE_POST_DIALOG)])
 context,_,_=build_feedback_context(*bound)
 assert context['available_strategies']==[SOURCE_POST_DIALOG]
 assert context['available_strategies_sha256']==digest([SOURCE_POST_DIALOG])

def test_feedback_abstain_persisted_no_dispatch_or_finding(bound):
 s,tid,capture,receipts,parent,execution=bound
 p=planner({'action':'ABSTAIN','ask_fields':[],'hypothesis_refs':['failure_feedback'],'rule_ir':None})
 receipt=p.plan_feedback(*bound);s.record_feedback_plan(tid,receipt)
 assert receipt['body']['action_changed'] and receipt['body']['new_model_forwards']==0
 report=s.report(tid)
 assert len(s.action_list(tid))==1 and report['verdict']['status']=='not_evaluated'
 assert len(report['abstract_plan_receipts'])==1 and len(report['abstract_feedback_plan_receipts'])==1
 assert report['abstract_feedback_plan_receipts'][0]['plan']['action']=='ABSTAIN'
 assert report['abstract_plan_receipt_envelopes'][0]['receipt']==parent
 feedback_envelope=report['abstract_feedback_plan_receipt_envelopes'][0]
 assert feedback_envelope['receipt']==receipt
 assert feedback_envelope['verified_at_ingest'] is True
 assert feedback_envelope['signature_verification_scope']=='process_local_ingest_only'
 assert verify_signed(feedback_envelope['receipt'],'abstract_feedback_plan')
 with pytest.raises(TaskConflict):s.record_feedback_plan(tid,receipt)

def test_feedback_failure_is_durably_bound_and_redacted(bound):
 s,tid,capture,receipts,parent,execution=bound
 s.record_feedback_plan_failure(tid,parent,execution,'provider_unavailable')
 report=s.report(tid)
 failure=report['abstract_feedback_plan_failures'][0]
 assert failure['failure_class']=='provider_unavailable'
 assert failure['action_id']==execution['body']['action_id']
 assert failure['execution_sha256']==digest(execution['body'])
 assert 'DO_NOT_EXPOSE' not in json.dumps(report)
 assert report['verdict']['status']=='not_evaluated'
 assert len(s.action_list(tid))==1

def test_feedback_failure_rejects_unbound_action_or_unallowlisted_class(bound):
 s,tid,capture,receipts,parent,execution=bound
 with pytest.raises(TaskError,match='invalid_feedback_failure_class'):
  s.record_feedback_plan_failure(tid,parent,execution,'raw provider failure text')
 foreign=copy.deepcopy(execution);foreign['body']['action_id']='foreign';foreign=sign(foreign['body'])
 with pytest.raises(TaskError,match='feedback_failure_evidence_binding'):
  s.record_feedback_plan_failure(tid,parent,foreign,'provider_unavailable')
 assert not s.report(tid)['abstract_feedback_plan_failures']

@pytest.mark.parametrize('mode',['signature','foreign_action','foreign_task','parent_expired'])
def test_untrusted_or_uncommitted_feedback_rejected(bound,mode):
 args=list(bound);args[-1]=copy.deepcopy(args[-1]);args[-2]=copy.deepcopy(args[-2])
 if mode=='signature':args[-1]['signature']='0'*64
 elif mode=='foreign_action':args[-1]['body']['action_id']='foreign';args[-1]=sign(args[-1]['body'])
 elif mode=='foreign_task':args[-1]['body']['task_id']='foreign';args[-1]=sign(args[-1]['body'])
 else:args[-2]['body']['expires_at']=0;args[-2]=sign(args[-2]['body'])
 with pytest.raises(PlannerError):build_feedback_context(*args)

def test_pause_invalidates_feedback_response_before_commit(bound):
 s,tid,*_=bound;p=planner({'action':'ABSTAIN','ask_fields':[],'hypothesis_refs':[],'rule_ir':None})
 receipt=p.plan_feedback(*bound);s.control(tid,'pause')
 with pytest.raises(TaskConflict):s.record_feedback_plan(tid,receipt)

def test_feedback_hash_must_match_committed_observation(bound):
 s,tid,*_=bound;p=planner({'action':'ABSTAIN','ask_fields':[],'hypothesis_refs':[],'rule_ir':None})
 receipt=p.plan_feedback(*bound);receipt['body']['feedback_sha256']='0'*64;receipt=sign(receipt['body'])
 with pytest.raises(TaskError,match='projection_binding'):s.record_feedback_plan(tid,receipt)

def test_committed_feedback_plan_dispatches_only_the_bound_safe_control(bound,monkeypatch):
 from app.audit_browser_execution import VisibleBrowserExecutionBroker
 from app.audit_local_adapter import PlanBoundBrowserAdapter
 from app.audit_runtime_contract import digest
 from app.audit_strategy_registry import DOM_FORM_SAFE_CONTROL
 s,tid,capture,receipts,parent,execution=bound
 monkeypatch.setattr('app.audit_web_observation.verify_baseline',lambda *_args:True)
 p=planner({'action':'REPAIR','ask_fields':[],'hypothesis_refs':['failure_feedback'],
  'rule_ir':dict(DOM_FORM_SAFE_CONTROL)})
 feedback=p.plan_feedback(s,tid,capture,receipts,parent,execution)
 s.record_feedback_plan(tid,feedback)
 previous=s._test_target
 successor=LocalFixture.__new__(LocalFixture);successor.origin=previous.origin
 successor.session_id='unit-successor';successor.script_sha256=previous.script_sha256
 successor.fixture_profile=previous.fixture_profile;successor.matched_suite=True
 successor.attestation={**previous.attestation,'session_id':successor.session_id,
  'container_id':'unit-successor-container'}
 monkeypatch.setattr(successor,'verify',lambda:True)
 monkeypatch.setattr(successor,'verify_identity',lambda:True)
 previous._test_live_sessions.add((successor.session_id,successor.origin,successor.script_sha256))
 next_grant=issue_feedback_preflight(s.get(tid),successor,s._test_grant,feedback,execution)
 s.rebind_feedback_preflight(tid,s._test_grant,next_grant,feedback,execution)
 PlanBoundBrowserAdapter(None).validate_feedback_intent(s,tid,feedback,receipts,
  target=successor,capture=capture,source_script=s._test_source_script,
  parent_plan=parent,execution=execution)

 broker=VisibleBrowserExecutionBroker(timeout_seconds=5)
 result={}
 def dispatch():
  try:result['execution']=broker.execute_feedback_plan(s,tid,feedback,receipts,
   successor,capture,s._test_source_script,parent,execution,next_grant)
  except BaseException as error:result['error']=error
 thread=threading.Thread(target=dispatch,daemon=True);thread.start()
 deadline=time.monotonic()+3
 command=None
 while time.monotonic()<deadline:
  with broker._lock:
   pending=next(iter(broker._pending.values()),None)
   if pending is not None:
    matching=next((a for a in s.action_list(tid)
     if a['id']==pending.command['action_id'] and a['status']=='dispatched'),None)
    if matching is not None:command=dict(pending.command)
  if command:break
  time.sleep(.01)
 assert command is not None,'feedback_browser_command_not_registered'
 action=next(row for row in s.action_list(tid) if row['id']==command['action_id'])
 claimed=broker.claim(tid,action['id'],command['command_id'],s)
 observation={'execution_surface':'electron_visible_browserview',
  'browser_context_ref':claimed['browser_context_ref'],'page_origin':successor.origin,
  'page_path':'/','page_ready':True,'browser_view_generation':1,'browser_view_visible':True,
  'source_response_status':200,'source_response_redirected':False,
  'browser_source_sha256':successor.script_sha256,
  'baseline':{'result_empty':True,'dialogs':0},'form_present':True,'input_present':True,
  'mode_selector_present':True,'form_mode':'safe','submitted':True,'dialog_count':0,
  'expected_dialog_matches':0,'result_text_is_canary':True,'blocked_requests':0,
  'fresh_browser_context':True,
  'probe_nonce_sha256':hashlib.sha256(claimed['nonce'].encode()).hexdigest(),
  'plan_receipt_sha256':digest(feedback['body'])}
 ack=broker.complete(tid,action['id'],{'command_id':claimed['command_id'],
  'command_token':claimed['command_token'],'status':'completed','observation':observation},s)
 assert ack['status']=='completed'
 thread.join(5)
 assert not thread.is_alive() and 'error' not in result
 report=s.report(tid)
 assert len(s.action_list(tid))==2 and all(row['status']=='observed' for row in s.action_list(tid))
 assert result['execution']['body']['observation']['plan_receipt_sha256']==digest(feedback['body'])
 event=next(row['payload'] for row in s.event_list(tid)
  if row['type']=='action_observed' and row['payload']['action_id']==action['id'])
 assert event['plan_receipt_sha256']==digest(feedback['body'])
 assert report['verdict']['status']=='not_evaluated'

def test_live_model_capture_requires_committed_signed_evidence(bound):
 from app.audit_abstract_planner import build_model_feedback_capture
 from app.audit_runtime_contract import verify_signed
 capture=build_model_feedback_capture(*bound)
 assert verify_signed(capture['receipt'],'model_feedback_observation')
 assert capture['receipt']['body']['input_sha256']==digest(capture['input']['context_tokens'])
 assert capture['receipt']['body']['surface_timing']=='baseline_surface_plus_committed_post_probe_feedback'
 assert not capture['receipt']['body']['numeric_calibrated_prior_inferred']

@pytest.mark.parametrize('action,ir,error',[
 ('REPAIR',IR,'strategy_ref_not_in_menu'),
 ('ASSEMBLE',IR,'strategy_ref_not_in_menu'),
 ('REPAIR',dict(IR,transport_ref='http_get',parameter_ref='request_field',variant_ref='bounded_response_shape'),'strategy_ref_not_in_menu')])
def test_no_blind_repeat_or_invented_http_binding(bound,action,ir,error):
 p=planner({'action':action,'ask_fields':[],'hypothesis_refs':['failure_feedback'],'rule_ir':ir})
 with pytest.raises(PlannerError,match=error):p.plan_feedback(*bound)

def test_unexpected_effect_does_not_authorize_repeating_the_same_assembly():
 p=planner({'action':'ASSEMBLE','ask_fields':[],'hypothesis_refs':['failure_feedback'],'rule_ir':IR},
  effect='unexpected_dialog_observed')
 context={'task_id':'task-test','revision':2,'input_sha256':'a'*64,
  'capture_receipt_sha256':'c'*64,'fixture_profile':'dom_matched_suite_v1','missing_axes':[],
  'feedback':{'parent_rule_ir':IR,
  'effect_observation':'unexpected_dialog_observed'},'available_strategies':[IR]}
 with pytest.raises(PlannerError,match='feedback_strategy_repeated'):
  p._complete(context)
