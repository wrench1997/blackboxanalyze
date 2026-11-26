import copy
import pytest
from app.audit_runtime_contract import seal_execution
from app.audit_transport_effect_oracle import evaluate
from app.audit_property_holdout_fixture import PropertyHeldoutFixture

def replays(transport='http_post_json'):
    out=[]
    for index in range(2):
        event=dict(method='POST',route='/echo',content_type='application/json',request_body_sha256=str(index)*64,
                   request_bytes=10,response_body_sha256='f'*64,response_bytes=10,status=200)
        observation=dict(baseline={'result_empty':True,'dialogs':0},submitted=True,dialog_count=1,expected_dialog_matches=1,
                         result_text_is_canary=False,result_text_is_boolean_false=False,result_text_is_neutral_constant=False,
                         result_child_count=1,page_error_count=0,blocked_requests=0,browser_source_sha256='a'*64,
                         fresh_browser_context=True,probe_nonce_sha256=str(index)*64,
                         browser_transport=[event] if transport!='dom_get' else [],server_transport=[copy.deepcopy(event)] if transport!='dom_get' else [])
        out.append(seal_execution(dict(task_id='test-only',session_id=str(index),target_attestation={'container_id':str(index),
            'source_sha256':'a'*64,'network':'none','readonly_root':True,'mounts':[],'intended_transport':transport},observation=observation)))
    return out

def test_actual_post_matching_contract_and_native_no_post():
    assert evaluate(replays())['status']=='confirmed_positive'
    assert evaluate(replays('dom_get'))['transport']=='dom_get'

@pytest.mark.parametrize('mutation',['missing_wire','server_hash','unexpected_native_post','extra_request','wrong_content_type','same_reset','missing_negative_lane'])
def test_transport_or_freshness_gap_is_incomplete(mutation):
    rows=replays('dom_get' if mutation=='unexpected_native_post' else 'http_post_json')
    b=copy.deepcopy(rows[0]['body']);o=b['observation']
    if mutation=='missing_wire':o.pop('browser_transport')
    elif mutation=='server_hash':o['server_transport'][0]['request_body_sha256']='d'*64
    elif mutation=='unexpected_native_post':o['browser_transport']=[{}]
    elif mutation=='extra_request':o['browser_transport'].append(copy.deepcopy(o['browser_transport'][0]))
    elif mutation=='wrong_content_type':
        o['browser_transport'][0]['content_type']='text/plain';o['server_transport'][0]['content_type']='text/plain'
    elif mutation=='same_reset':b['session_id']=rows[1]['body']['session_id']
    else:o.update(dialog_count=0,expected_dialog_matches=0,result_child_count=0)
    rows[0]=seal_execution({k:v for k,v in b.items() if k!='kind'})
    assert evaluate(rows)['status']=='incomplete'

def test_signature_and_missing_observations_never_become_negative():
    rows=replays();rows[0]['signature']='invalid'
    assert evaluate(rows)['status']=='incomplete'

def test_invalid_source_and_missing_eval_flag_reject_before_Docker(monkeypatch):
    calls=[]
    monkeypatch.setattr('app.audit_property_holdout_fixture.docker',lambda *args:calls.append(args))
    monkeypatch.delenv('BBA_PROPERTY_HELDOUT_ORACLE_EVAL',raising=False)
    with pytest.raises(ValueError,match='unknown_property'):PropertyHeldoutFixture(case_ref='unknown:candidate')
    with pytest.raises(ValueError,match='explicit_property'):PropertyHeldoutFixture(case_ref='post_json_store_v16:candidate')
    assert calls==[]
