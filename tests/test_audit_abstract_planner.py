import copy,json,time,hashlib
import pytest
from sqlalchemy import create_engine
from app.audit_abstract_planner import validate_plan,build_context,AbstractPlanner,PlannerError
from app.audit_task_store import AuditTaskStore,metadata,TaskError,TaskConflict
from app.audit_web_observation import encode_successor
from app.audit_runtime_contract import digest,_signature,verify_signed

def ask():return {'action':'ASK','ask_fields':['filter_class'],'hypothesis_refs':['missing_observation'],'rule_ir':None}
def model_ask():return {'action':'ASK','ask_fields':['filter_class'],
    'hypothesis_refs':['missing_observation'],'strategy_ref':None}

@pytest.mark.parametrize('patch',[{'action':'SEND'},{'action':{}},{'ask_fields':['url']},
    {'ask_fields':[]},{'hypothesis_refs':['confirmed_positive']},{'rule_ir':{'payload':'secret'}},
    {'extra':'ignored'}])
def test_invalid_plan_rejected(patch):
    p=ask();p.update(patch)
    with pytest.raises(PlannerError):validate_plan(p,['filter_class'])

def test_incomplete_never_assembles_or_repairs():
    for action in ['ASSEMBLE','REPAIR']:
        p=ask();p.update(action=action,ask_fields=[])
        with pytest.raises(PlannerError,match='missing_observation'):validate_plan(p,['filter_class'])

def test_object_scoped_prototype_rule_ir_is_registered_and_still_needs_complete_context():
    from app.audit_strategy_registry import PROTOTYPE_OBJECT_EFFECT
    plan={'action':'ASSEMBLE','ask_fields':[],'hypothesis_refs':['property_merge_flow'],
        'rule_ir':dict(PROTOTYPE_OBJECT_EFFECT)}
    assert validate_plan(plan,[]) is plan
    with pytest.raises(PlannerError,match='missing_observation'):
        validate_plan(plan,['filter_state'])

@pytest.fixture
def bound(tmp_path):
    e=create_engine('sqlite:///'+str(tmp_path/'planner.sqlite'));metadata.create_all(e);s=AuditTaskStore(e)
    t=s.control(s.create('http://127.0.0.1:18761')['id'],'start')
    names=['method','surface_context','surface_family','parameter_role','encoding_observed','filter_state','filter_class',
        'surface_syntax_observed','surface_shape_observed','response_shape_observed','history_action','belief_state','step_budget']
    core={n:{'state':'not_observed','value':'not_observed','provenance':'no_measurement'} for n in names}
    record=encode_successor({},core)
    b={'kind':'web_baseline_observation','task_id':t['id'],'revision':t['revision'],'session_id':'s1',
        'source_sha256':'a'*64,'input_sha256':record['input_sha256'],'observation_sha256':digest({}),
        'expires_at':time.time()+250}
    capture={'input':record,'receipt':{'body':b,'signature':_signature(b)}}
    receipts=[]
    for slot in ['A','B']:
        body={'kind':'model_forward','slot':slot,'forward_count':1,'source_sha256':'a'*64,
            'input_completeness':'partial','checkpoint_sha256':slot.lower()*64,
            'baseline_task_id':t['id'],'baseline_session_id':'s1','baseline_revision':t['revision'],
            'baseline_expires_at':b['expires_at'],'baseline_receipt_sha256':digest(b),'successor_input_sha256':record['input_sha256']}
        receipts.append({'body':body,'signature':_signature(body)})
    s.record_runtime_evidence(t['id'],'model_forward_receipts',{'receipts':receipts});t=s.get(t['id'])
    yield s,t,capture,receipts
    e.dispose()

def test_context_has_no_origin_source_or_oracle(bound):
    s,t,c,r=bound;value=build_context(t,c,r)
    assert t['target_origin'] not in json.dumps(value)
    assert set(value)=={'schema','task_id','revision','capture_receipt_sha256','fixture_profile',
        'context_tokens','input_sha256','missing_axes',
        'nonblocking_unknown_axes','available_strategies','available_strategies_sha256','models'}
    tampered=copy.deepcopy(c);tampered['input']['training_eligible']=True
    with pytest.raises(PlannerError):build_context(t,tampered,r)

def test_planner_receives_separately_bound_http_history_without_changing_model_tokens(bound):
    import uuid
    from app.audit_preflight_history import verify_preflight_http_history
    s,t,c,receipts=bound
    capture=copy.deepcopy(c)
    capture_id=str(uuid.uuid4())
    baseline=dict(capture['receipt']['body'],capture_surface='electron_visible_browserview',
        visible_capture_id=capture_id,origin=t['target_origin'])
    capture['receipt']={'body':baseline,'signature':_signature(baseline)}
    projection={'state':'observed','observation_count':1,'included_count':1,
        'truncated':False,'recent_observations':[{'method':'GET','path_shape':'/',
            'query_keys':[],'query_key_count':0,'sensitive_or_omitted_query_key_count':0,
            'resource_type':'mainFrame','status':200,'page_capture_id':capture_id,
            'response_page_capture_id':capture_id}]}
    from app.browser_source_successor import normalize_task_http_history_for_model
    model_projection=normalize_task_http_history_for_model(projection,current_capture_id=capture_id)
    history_body={'kind':'preflight_http_history_observation',
        'schema':'bba-preflight-http-history-v1','task_id':t['id'],
        'task_revision':baseline['revision'],'session_id':baseline['session_id'],
        'source_sha256':baseline['source_sha256'],'capture_id':capture_id,
        'baseline_receipt_sha256':digest(baseline),'projection_sha256':digest(projection),
        'model_projection_sha256':digest(model_projection),'observation_count':1,
        'included_count':1,'truncated':False,'window_truncated':False,
        'issued_at':time.time(),'expires_at':min(baseline['expires_at'],time.time()+200)}
    capture['planner_http_history']={'projection':projection,
        'receipt':{'body':history_body,'signature':_signature(history_body)}}
    for row in receipts:
        row['body']['baseline_receipt_sha256']=digest(baseline)
        row['signature']=_signature(row['body'])

    context=build_context(t,capture,receipts)
    assert context['schema']=='bba-abstract-plan-input-v2'
    assert context['context_tokens']==c['input']['context_tokens']
    assert context['browser_http_history']['recent_observations'][0]['response_page_capture_id']==capture_id
    assert context['http_history_capture_id']==capture_id
    assert context['http_history_receipt_sha256']==digest(history_body)
    assert context['http_history_model_projection_sha256']==history_body['model_projection_sha256']
    assert context['http_history_observation_count']==1

    tampered=copy.deepcopy(capture)
    tampered['planner_http_history']['projection']['recent_observations'][0]['status']=404
    with pytest.raises(PlannerError,match='preflight_http_history_invalid'):
        build_context(t,tampered,receipts)

def test_uncalibrated_belief_is_explicit_but_not_a_blocking_observation(bound):
    from app.audit_strategy_registry import DOM_FORM_DIALOG
    s,t,c,receipts=bound
    core=copy.deepcopy(c['input']['core_axes'])
    observed_values={
        'method':'get','surface_context':'html_document','surface_family':'document_markup',
        'parameter_role':'dom_input','encoding_observed':'no_frontend_encoding_call',
        'filter_state':'no_frontend_filter_declared','filter_class':'none_in_closed_frontend_source',
        'surface_syntax_observed':'parsed_ast','surface_shape_observed':'form_document',
        'response_shape_observed':'document_markup','history_action':'none','step_budget':'4',
    }
    for name,value in observed_values.items():
        core[name]={'state':'observed','value':value,'provenance':'visible_page_evidence'}
    core['belief_state']={'state':'unknown','value':'unknown','provenance':'no_calibrated_prior'}
    record=encode_successor(c['input']['observations'],core)
    body=dict(c['receipt']['body'],observer_profile='closed_frontend_source_v1',
        input_sha256=record['input_sha256'],
        observation_sha256=digest(record['observations']),core_axes_sha256=digest(core))
    rebound_capture={'input':record,'receipt':{'body':body,'signature':_signature(body)}}
    rebound_receipts=[]
    for receipt in receipts:
        row=copy.deepcopy(receipt)
        row['body']['baseline_receipt_sha256']=digest(body)
        row['body']['successor_input_sha256']=record['input_sha256']
        row['signature']=_signature(row['body'])
        rebound_receipts.append(row)

    context=build_context(t,rebound_capture,rebound_receipts)
    assert record['core_missing_axes']==['belief_state']
    assert context['missing_axes']==[]
    assert context['nonblocking_unknown_axes']==['belief_state']
    assert context['available_strategies']==[DOM_FORM_DIALOG]

def test_active_sql_get_lane_keeps_unobserved_filter_axes_visible_but_nonblocking(bound):
    from app.audit_strategy_registry import active_sql_strategies_for_profile
    s,t,c,receipts=bound
    core=copy.deepcopy(c['input']['core_axes'])
    observed_values={
        'method':'get','surface_context':'html_document','surface_family':'document_markup',
        'parameter_role':'dom_input','surface_syntax_observed':'parsed_ast',
        'surface_shape_observed':'form_document','response_shape_observed':'document_markup',
        'history_action':'none','step_budget':'4',
    }
    for name,value in observed_values.items():
        core[name]={'state':'observed','value':value,'provenance':'visible_page_evidence'}
    core['belief_state']={'state':'unknown','value':'unknown','provenance':'no_calibrated_prior'}
    observations={'request_transport':{'method':'GET'}}
    record=encode_successor(observations,core)
    body=dict(c['receipt']['body'],observer_profile='closed_frontend_source_v1',
        fixture_profile='active_probe_sql_get_v1',input_sha256=record['input_sha256'],
        observation_sha256=digest(observations),core_axes_sha256=digest(core))
    rebound_capture={'input':record,'receipt':{'body':body,'signature':_signature(body)}}
    rebound_receipts=[]
    for receipt in receipts:
        row=copy.deepcopy(receipt)
        row['body']['baseline_receipt_sha256']=digest(body)
        row['body']['successor_input_sha256']=record['input_sha256']
        row['signature']=_signature(row['body'])
        rebound_receipts.append(row)

    context=build_context(t,rebound_capture,rebound_receipts)
    assert record['core_missing_axes']==[
        'belief_state','encoding_observed','filter_class','filter_state']
    assert context['missing_axes']==[]
    assert context['nonblocking_unknown_axes']==[
        'belief_state','encoding_observed','filter_class','filter_state']
    assert context['available_strategies']==active_sql_strategies_for_profile('active_probe_sql_get_v1')
    assert 'runtime_filter_class_state=not_observed' in context['context_tokens']
    assert 'runtime_filter_class_value=not_observed' in context['context_tokens']

    # The same unresolved axes still block a generic DOM plan; this exception
    # is bound to the isolated SQL GET adapter, not the page's apparent shape.
    generic_body=dict(body,fixture_profile='dom_matched_suite_v1')
    generic_capture={'input':record,'receipt':{'body':generic_body,
        'signature':_signature(generic_body)}}
    generic_receipts=[]
    for receipt in rebound_receipts:
        row=copy.deepcopy(receipt)
        row['body']['baseline_receipt_sha256']=digest(generic_body)
        row['signature']=_signature(row['body'])
        generic_receipts.append(row)
    generic=build_context(t,generic_capture,generic_receipts)
    assert generic['missing_axes']==[
        'encoding_observed','filter_class','filter_state']
    assert generic['nonblocking_unknown_axes']==['belief_state']


def test_active_sql_post_lane_uses_observed_form_method_and_scopes_nonblocking_axes(bound):
    from app.audit_strategy_registry import active_sql_strategies_for_profile
    s,t,c,receipts=bound
    core=copy.deepcopy(c['input']['core_axes'])
    observed_values={
        'method':('post','browser_dom_form_method'),
        'surface_context':('html_document','browser_content_type_and_dom'),
        'surface_family':('document_markup','browser_dom_structure'),
        'parameter_role':('dom_input','browser_dom_controls'),
        'surface_syntax_observed':('parsed_ast','hash_matched_visible_script_parser'),
        'surface_shape_observed':('form_document','browser_dom'),
        'response_shape_observed':('document_markup','browser_http_metadata'),
        'history_action':('none','persistent_action_ledger'),
        'step_budget':('4','persistent_task_budget'),
    }
    for name,(value,provenance) in observed_values.items():
        core[name]={'state':'observed','value':value,'provenance':provenance}
    core['belief_state']={'state':'unknown','value':'unknown','provenance':'no_calibrated_prior'}
    observations={'request_transport':{'method':'GET','query_count':0},
        'navigation':{'form_inventory':[{'method_class':'post','action_relation':'same_origin',
            'enctype_class':'urlencoded','control_count':2,'submit_count':1,
            'submitter_override_counts':{'formaction':0,'formmethod':0,'formenctype':0}}]}}
    record=encode_successor(observations,core)
    body=dict(c['receipt']['body'],observer_profile='closed_frontend_source_v1',
        fixture_profile='active_probe_sql_post_v1',source_sha256='b'*64,
        input_sha256=record['input_sha256'],observation_sha256=digest(observations),
        core_axes_sha256=digest(core))
    rebound_capture={'input':record,'receipt':{'body':body,'signature':_signature(body)}}
    rebound_receipts=[]
    for receipt in receipts:
        row=copy.deepcopy(receipt)
        row['body']['baseline_receipt_sha256']=digest(body)
        row['body']['successor_input_sha256']=record['input_sha256']
        row['signature']=_signature(row['body'])
        rebound_receipts.append(row)
    context=build_context(t,rebound_capture,rebound_receipts)
    assert context['available_strategies']==active_sql_strategies_for_profile('active_probe_sql_post_v1')
    assert context['missing_axes']==[]
    assert set(context['nonblocking_unknown_axes'])=={
        'belief_state','encoding_observed','filter_class','filter_state'}
    assert 'runtime_method_value=post' in context['context_tokens']


def test_prototype_lane_keeps_unobserved_filter_axes_visible_but_nonblocking_only_for_fixed_menu(bound):
    from app.audit_strategy_registry import PROTOTYPE_OBJECT_EFFECT
    s,t,c,receipts=bound
    core=copy.deepcopy(c['input']['core_axes'])
    observed_values={
        'method':'get','surface_context':'html_document','surface_family':'document_markup',
        'parameter_role':'dom_input','surface_syntax_observed':'parsed_ast',
        'surface_shape_observed':'form_document','response_shape_observed':'document_markup',
        'history_action':'none','step_budget':'4',
    }
    for name,value in observed_values.items():
        core[name]={'state':'observed','value':value,'provenance':'visible_page_evidence'}
    core['belief_state']={'state':'unknown','value':'unknown','provenance':'no_calibrated_prior'}
    record=encode_successor(c['input']['observations'],core)
    body=dict(c['receipt']['body'],observer_profile='closed_frontend_source_v1',
        fixture_profile='prototype_matched_suite_v1',source_sha256='p'*64,
        input_sha256=record['input_sha256'],observation_sha256=digest(record['observations']),
        core_axes_sha256=digest(core))
    rebound_capture={'input':record,'receipt':{'body':body,'signature':_signature(body)}}
    rebound_receipts=[]
    for receipt in receipts:
        row=copy.deepcopy(receipt)
        row['body']['baseline_receipt_sha256']=digest(body)
        row['body']['successor_input_sha256']=record['input_sha256']
        row['signature']=_signature(row['body'])
        rebound_receipts.append(row)

    context=build_context(t,rebound_capture,rebound_receipts)
    assert context['available_strategies']==[PROTOTYPE_OBJECT_EFFECT]
    assert context['missing_axes']==[]
    assert set(context['nonblocking_unknown_axes'])=={
        'belief_state','encoding_observed','filter_class','filter_state'}
    assert 'runtime_filter_class_state=not_observed' in context['context_tokens']

    # The same page shape does not make those unknowns non-blocking for a
    # generic DOM lane. The exception is bound to the prototype adapter menu.
    generic_body=dict(body,fixture_profile='dom_matched_suite_v1')
    generic_capture={'input':record,'receipt':{'body':generic_body,
        'signature':_signature(generic_body)}}
    generic_receipts=[]
    for receipt in rebound_receipts:
        row=copy.deepcopy(receipt)
        row['body']['baseline_receipt_sha256']=digest(generic_body)
        row['signature']=_signature(row['body'])
        generic_receipts.append(row)
    generic=build_context(t,generic_capture,generic_receipts)
    assert generic['available_strategies']!=[PROTOTYPE_OBJECT_EFFECT]
    assert generic['missing_axes']==['encoding_observed','filter_class','filter_state']
    assert generic['nonblocking_unknown_axes']==['belief_state']

def test_initial_planner_rejects_strategy_outside_registered_menu():
    from app.audit_strategy_registry import DOM_FORM_DIALOG
    answer={'action':'ASSEMBLE','ask_fields':[],'hypothesis_refs':['property_merge_flow'],
        'strategy_ref':'strategy_not_in_menu'}
    class Response:
        status=200
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def read(self,*_):
            return json.dumps({'id':'resp-abstract-test','model':'DeepSeek-V4-Flash-0731',
                'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':json.dumps(answer)}}]}).encode()
    class Transport:
        def open(self,request,**_):
            payload=json.loads(request.data)
            assert request.full_url=='http://127.0.0.1:8861/v1/chat/completions'
            assert request.get_header('Authorization') is None
            assert payload['model']=='DeepSeek-V4-Flash-0731'
            assert payload['response_format']['json_schema']['strict'] is True
            context=json.loads(payload['messages'][1]['content'])
            assert context['available_strategy_menu'][0]['rule_ir']==DOM_FORM_DIALOG
            return Response()
    planner=AbstractPlanner();planner.opener=Transport()
    context={'schema':'bba-abstract-plan-input-v1','task_id':'task-test','revision':1,
        'capture_receipt_sha256':'c'*64,'fixture_profile':'dom_matched_suite_v1','context_tokens':[],
        'input_sha256':'a'*64,'missing_axes':[],'available_strategies':[DOM_FORM_DIALOG],
        'available_strategies_sha256':digest([DOM_FORM_DIALOG]),'models':[]}
    with pytest.raises(PlannerError,match='strategy_ref_not_in_menu'):
        planner._complete(context)

def test_real_request_parser_and_persistent_ask_using_stub_transport(bound):
    s,t,c,receipts=bound
    class Response:
        status=200
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def read(self,*_):return json.dumps({'id':'resp-abstract-ask','model':'DeepSeek-V4-Flash-0731',
            'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':json.dumps(model_ask())}}]}).encode()
    class Transport:
        def open(self,request,**_):
            payload=json.loads(request.data);assert '127.0.0.1' not in payload['messages'][1]['content']
            return Response()
    planner=AbstractPlanner();planner.opener=Transport()
    receipt=planner.plan(t,c,receipts)
    result=s.record_abstract_plan(t['id'],receipt)
    assert result['status']=='waiting_input' and s.action_list(t['id'])==[]
    report=s.report(t['id'])
    assert report['verdict']['status']=='not_evaluated'
    persisted=report['abstract_plan_receipt_envelopes'][0]
    assert persisted['receipt']==receipt
    assert persisted['verified_at_ingest'] is True
    assert persisted['signature_verification_scope']=='process_local_ingest_only'
    assert verify_signed(persisted['receipt'],'abstract_planner')
    assert persisted['receipt']['body']['provider']=='loopback_8861'
    assert persisted['receipt']['body']['configured_model']=='DeepSeek-V4-Flash-0731'
    assert persisted['receipt']['body']['provider_reported_model']=='DeepSeek-V4-Flash-0731'
    assert persisted['receipt']['body']['response_id']=='resp-abstract-ask'
    assert persisted['receipt']['body']['finish_reason']=='stop'
    assert len(persisted['receipt']['body']['model_output_sha256'])==64
    assert persisted['receipt']['body']['selected_strategy_ref'] is None
    assert persisted['receipt']['body']['available_strategy_refs']==[]
    assert persisted['receipt']['body']['available_strategy_refs_sha256']==digest([])
    plan_event=next(row for row in s.event_list(t['id']) if row['type']=='abstract_plan')
    assert plan_event['payload']['_receipt_signature']==receipt['signature']
    assert {k:v for k,v in plan_event['payload'].items()
            if not k.startswith('_receipt_')}==receipt['body']
    with pytest.raises(TaskConflict):s.record_abstract_plan(t['id'],receipt)


def test_active_strategy_planner_rejects_wrong_reported_model(bound):
    from app.audit_abstract_planner import AbstractPlanner,PlannerError
    s,t,c,receipts=bound
    class Response:
        status=200
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def read(self,*_):return json.dumps({'id':'resp-wrong-model','model':'generic-local-model',
            'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':json.dumps(ask())}}]}).encode()
    class Transport:
        def open(self,request,**_):return Response()
    planner=AbstractPlanner();planner.opener=Transport()
    with pytest.raises(PlannerError,match='deepseek_model_identity_mismatch'):
        planner.plan(t,c,receipts)


def test_strategy_reference_is_resolved_only_from_the_current_server_menu():
    from app.audit_strategy_registry import DOM_FORM_DIALOG,strategy_menu_for
    menu=strategy_menu_for('task-test',3,'a'*64,[DOM_FORM_DIALOG],'c'*64,'dom_matched_suite_v1')
    answer={'action':'ASSEMBLE','ask_fields':[],
        'hypothesis_refs':['dom_markup_flow'],'strategy_ref':menu[0]['strategy_ref']}
    class Response:
        status=200
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def read(self,*_):return json.dumps({'id':'resp-strategy-ref','model':'DeepSeek-V4-Flash-0731',
            'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':json.dumps(answer)}}]}).encode()
    class Transport:
        def open(self,request,**_):
            body=json.loads(request.data)
            assert body['response_format']['json_schema']['schema']['properties']['strategy_ref']['anyOf'][1]['enum']==[
                menu[0]['strategy_ref']]
            return Response()
    context={'schema':'bba-abstract-plan-input-v1','task_id':'task-test','revision':3,
        'capture_receipt_sha256':'c'*64,'fixture_profile':'dom_matched_suite_v1',
        'context_tokens':[],'input_sha256':'a'*64,'missing_axes':[],
        'available_strategies':[DOM_FORM_DIALOG],
        'available_strategies_sha256':digest([DOM_FORM_DIALOG]),'models':[]}
    planner=AbstractPlanner();planner.opener=Transport()
    plan,*_,selected_ref=planner._complete(context)
    assert plan['rule_ir']==DOM_FORM_DIALOG
    assert selected_ref==menu[0]['strategy_ref']


def test_strategy_reference_binding_rejects_task_revision_or_selection_replay():
    from app.audit_strategy_registry import (DOM_FORM_DIALOG,strategy_refs_for,
        validate_strategy_ref_binding)
    assert validate_strategy_ref_binding({'capture_receipt_sha256':'c'*64,
        'fixture_profile':'dom_matched_suite_v1'})
    assert not validate_strategy_ref_binding({'available_strategy_refs':[]})
    task_id='task-bound';revision=4;input_sha='b'*64;strategies=[DOM_FORM_DIALOG]
    capture_sha='c'*64;fixture_profile='dom_matched_suite_v1'
    refs=strategy_refs_for(task_id,revision,input_sha,strategies,capture_sha,fixture_profile)
    body={'task_id':task_id,'revision':revision,'input_sha256':input_sha,
        'capture_receipt_sha256':capture_sha,'fixture_profile':fixture_profile,
        'available_strategies':strategies,'available_strategy_refs':refs,
        'available_strategy_refs_sha256':digest(refs),'selected_strategy_ref':refs[0],
        'plan':{'rule_ir':DOM_FORM_DIALOG}}
    assert validate_strategy_ref_binding(body)
    assert not validate_strategy_ref_binding({**body,'revision':revision+1})
    assert not validate_strategy_ref_binding({**body,'capture_receipt_sha256':'d'*64})
    assert not validate_strategy_ref_binding({**body,'fixture_profile':'active_probe_sql_get_v1'})
    assert not validate_strategy_ref_binding({**body,'selected_strategy_ref':'strategy_replayed'})


def test_task_store_rejects_tampered_strategy_reference_receipt(bound):
    s,t,c,receipts=bound
    plan={'action':'ABSTAIN','ask_fields':[],'hypothesis_refs':[],'rule_ir':None}
    context=build_context(t,c,receipts)
    refs=['strategy_forged_reference']
    body={'kind':'abstract_planner','task_id':t['id'],'revision':t['revision'],
        'expires_at':time.time()+60,'input_sha256':context['input_sha256'],
        'missing_axes':context['missing_axes'],
        'nonblocking_unknown_axes':context['nonblocking_unknown_axes'],
        'model_receipt_hashes':[digest(row['body']) for row in receipts],
        'capture_receipt_sha256':context['capture_receipt_sha256'],
        'fixture_profile':context['fixture_profile'],
        'plan':plan,'plan_sha256':digest(plan),'execution_authorized':False,
        'available_strategies':context['available_strategies'],
        'available_strategies_sha256':digest(context['available_strategies']),
        'available_strategy_refs':refs,'available_strategy_refs_sha256':digest(refs),
        'selected_strategy_ref':None}
    with pytest.raises(TaskError,match='planner_strategy_ref_binding_mismatch'):
        s.record_abstract_plan(t['id'],{'body':body,'signature':_signature(body)})

def test_pause_invalidates_planner_response(bound):
    s,t,c,r=bound;s.control(t['id'],'pause')
    with pytest.raises(ValueError):build_context(s.get(t['id']),c,r)

def test_advisory_event_preserves_binding_but_pause_still_invalidates(bound):
    from app.audit_runtime_contract import validate_baseline_pair
    s,t,c,r=bound
    plan={'action':'ABSTAIN','ask_fields':[],'hypothesis_refs':[],'rule_ir':None}
    body={'kind':'abstract_planner','task_id':t['id'],'revision':t['revision'],
        'expires_at':time.time()+60,'model_receipt_hashes':[digest(x['body']) for x in r],
        'input_sha256':c['input']['input_sha256'],'missing_axes':c['input']['core_missing_axes'],
        'plan':plan,'plan_sha256':digest(plan),'execution_authorized':False,
        'available_strategies':build_context(t,c,r)['available_strategies'],
        'available_strategies_sha256':build_context(t,c,r)['available_strategies_sha256']}
    updated=s.record_abstract_plan(t['id'],{'body':body,'signature':_signature(body)})
    validate_baseline_pair(r,updated,recorded=True)
    s.control(t['id'],'pause');s.control(t['id'],'resume')
    with pytest.raises(ValueError,match='revision'):validate_baseline_pair(r,s.get(t['id']),recorded=True)

def test_active_worker_lease_survives_plan_commit_until_worker_exit(bound):
    s,t,c,receipts=bound
    token=s.claim_preflight(t['id'])
    t=s.get(t['id'])
    plan={'action':'ABSTAIN','ask_fields':[],'hypothesis_refs':[],'rule_ir':None}
    available=[]
    body={'kind':'abstract_planner','task_id':t['id'],'revision':t['revision'],
        'expires_at':time.time()+60,'model_receipt_hashes':[digest(x['body']) for x in receipts],
        'input_sha256':c['input']['input_sha256'],'missing_axes':c['input']['core_missing_axes'],
        'plan':plan,'plan_sha256':digest(plan),'execution_authorized':False,
        'available_strategies':available,
        'available_strategies_sha256':digest(available)}
    updated=s.record_abstract_plan(t['id'],{'body':body,'signature':_signature(body)},
        worker_token=token)
    assert updated['status']=='preflight'
    assert updated['config']['preflight_worker']['token_hash']
    before_expiry=updated['config']['preflight_worker']['expires_at']
    assert s.renew_preflight_worker(t['id'],token,ttl=300)>before_expiry
    with pytest.raises(TaskConflict,match='active_preflight_worker_lease'):
        s.reconcile_interrupted_task(t['id'],expected_revision=updated['revision'])

    assert s.release_preflight_worker(t['id'],token) is True
    current=s.get(t['id'])
    assert 'preflight_worker' not in current['config']
    recovered=s.reconcile_interrupted_task(t['id'],expected_revision=current['revision'],
        now=time.time()+5)
    assert recovered['status']=='failed' and recovered['automatic_redispatch'] is False
