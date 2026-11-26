import copy
import pytest
from app.audit_web_observation import encode_successor,javascript_projection,verify_baseline
from app.audit_runtime_contract import digest,_signature

def example():
    axes=['method','surface_context','surface_family','parameter_role','encoding_observed',
        'filter_state','filter_class','surface_syntax_observed','surface_shape_observed',
        'response_shape_observed','history_action','belief_state','step_budget']
    core={a:{'state':'not_observed','value':'not_observed','provenance':'no_measurement'} for a in axes}
    core['method']={'state':'observed','value':'get','provenance':'browser_http'}
    core['step_budget']={'state':'observed','value':'40','provenance':'task_database'}
    obs={'document_structure':{'elements':[]},'request_transport':{'method':'GET'}}
    return obs,core

def test_missing_and_zero_not_conflated():
    obs,core=example();first=encode_successor(obs,core)
    core['step_budget']['value']='0';second=encode_successor(obs,core)
    assert first['input_sha256']!=second['input_sha256']
    assert 'filter_state' in first['core_missing_axes']
    assert 'runtime_filter_state_state=not_observed' in first['context_tokens']
    assert not first['training_eligible'] and not first['promotion_allowed']

def test_missing_axis_rejected_and_no_silent_truncation():
    obs,core=example();core.pop('filter_state')
    with pytest.raises(ValueError,match='inventory_mismatch'):encode_successor(obs,core)
    obs,core=example();obs['document_structure']['elements']=[{'tag':'div'}]*40
    record=encode_successor(obs,core)
    assert len(record['context_tokens'])>128
    assert record['required_window']==len(record['context_tokens'])+64
    assert record['recommended_candidate_window']>=record['required_window']

@pytest.mark.parametrize('key',['raw_payload','oracle_answer','response_body','family_label'])
def test_raw_and_answer_keys_rejected(key):
    obs,core=example();obs['request_transport'][key]='SECRET'
    with pytest.raises(ValueError,match='raw_or_evaluator'):encode_successor(obs,core)

def test_no_value_can_smuggle_raw_markup():
    obs,core=example();core['surface_context']={'state':'observed','value':'<script>alert(1)</script>','provenance':'bad'}
    with pytest.raises(ValueError,match='abstract_value'):encode_successor(obs,core)

@pytest.mark.parametrize('axis,value', [('method','get_admin'),('surface_context','text_html'),
    ('parameter_role','unreviewed_role'),('response_shape_observed','unexpected_shape')])
def test_runtime_core_values_must_belong_to_the_declared_axis_domain(axis,value):
    obs,core=example();core[axis]={'state':'observed','value':value,'provenance':'test_source'}
    with pytest.raises(ValueError,match='runtime_value_outside_declared_inventory'):
        encode_successor(obs,core)

def test_runtime_core_state_must_match_missing_value_and_budget_range():
    obs,core=example()
    core['method']={'state':'not_observed','value':'get','provenance':'test_source'}
    with pytest.raises(ValueError,match='runtime_state_value_mismatch'):
        encode_successor(obs,core)
    obs,core=example();core['step_budget']={'state':'observed','value':'501','provenance':'task_database'}
    with pytest.raises(ValueError,match='runtime_value_outside_declared_inventory'):
        encode_successor(obs,core)

def test_parser_keeps_member_categories_not_names_or_answers():
    projection=javascript_projection('function verySecretUserName(x){document.body.innerHTML=x;}')
    assert projection['sink_category']=='dom_markup_member'
    assert 'verySecretUserName' not in str(projection)
    assert 'confirmed_positive' not in str(projection)
    assert javascript_projection('document.body.textContent="hi";')['sink_category']=='dom_text_member'

def test_partial_parameter_role_is_distinct_but_still_missing():
    obs,core=example()
    core['parameter_role']={'state':'unknown','value':'partial','provenance':'partial_request_projection'}
    record=encode_successor(obs,core)
    assert 'runtime_parameter_role_value=partial' in record['context_tokens']
    assert 'runtime_parameter_role_state=unknown' in record['context_tokens']
    assert 'parameter_role' in record['core_missing_axes']
    assert not record['training_eligible'] and not record['promotion_allowed']
    core['parameter_role']['value']='unknown'
    assert encode_successor(obs,core)['input_sha256'] != record['input_sha256']

@pytest.mark.parametrize('state', ['observed','not_observed'])
def test_partial_parameter_role_cannot_be_certified_or_unobserved(state):
    obs,core=example()
    core['parameter_role']={'state':state,'value':'partial','provenance':'partial_request_projection'}
    with pytest.raises(ValueError,match='runtime_state_value_mismatch'):
        encode_successor(obs,core)

def test_partial_pair_does_not_relax_other_unknown_value_constraints():
    obs,core=example()
    core['method']={'state':'unknown','value':'get','provenance':'test_source'}
    with pytest.raises(ValueError,match='runtime_state_value_mismatch'):
        encode_successor(obs,core)

def test_parser_errors_not_silently_dropped():
    with pytest.raises(ValueError,match='parse_error'):javascript_projection('function {')

def test_listener_count_is_measured_not_presence_default():
    assert javascript_projection('a.addEventListener("x",f);b.addEventListener("y",g);')['event_handler_count']==2
    assert javascript_projection('var f=a.addEventListener;')['event_handler_count']==0

def test_signed_capture_binds_core_context_source_and_task():
    import hashlib,time
    obs,core=example();record=encode_successor(obs,core)
    body={'kind':'web_baseline_observation','task_id':'t1','source_sha256':hashlib.sha256(b'source').hexdigest(),
        'input_sha256':record['input_sha256'],'observation_sha256':digest(obs),
        'issued_at':time.time(),'expires_at':time.time()+300}
    capture={'input':record,'receipt':{'body':body,'signature':_signature(body)}}
    assert verify_baseline(capture,'source','t1')
    assert not verify_baseline(capture,'other','t1')
    assert not verify_baseline(capture,'source','t2')
    tampered=copy.deepcopy(capture);tampered['input']['core_axes']['filter_class']['state']='observed'
    assert not verify_baseline(tampered,'source','t1')
    for change in ({'expires_at':0},{'issued_at':time.time()+50},{'expires_at':float('inf')},
        {'issued_at':'invalid'}):
        stale=copy.deepcopy(capture);stale['receipt']['body'].update(change)
        stale['receipt']['signature']=_signature(stale['receipt']['body'])
        assert not verify_baseline(stale,'source','t1')
    malformed=copy.deepcopy(capture);malformed.pop('input')
    assert not verify_baseline(malformed,'source','t1')
    for field,value in [('training_eligible',True),('required_window',1),('promotion_allowed',True)]:
        forged=copy.deepcopy(capture);forged['input'][field]=value
        assert not verify_baseline(forged,'source','t1')
