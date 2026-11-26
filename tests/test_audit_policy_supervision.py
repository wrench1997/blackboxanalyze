import json
from pathlib import Path
from copy import deepcopy
import pytest
from app.audit_policy_supervision import AXES,policy_targets,model_rows,load_frozen_train
from app.audit_runtime_contract import digest
ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'research/website_hybrid_a_policy_supervision_v1/policy_train.json'

def dataset():return json.loads(PATH.read_text())
def rehash(d):d['artifact_sha256']=digest({k:v for k,v in d.items() if k!='artifact_sha256'});return d

def current_contract_dataset():
    from app.audit_policy_supervision import DECLARED,SCHEMA,make_rows
    from app.audit_web_observation import encode_successor
    legacy=dataset()['rows'][0]['input']
    record=encode_successor(legacy['observations'],legacy['core_axes'])
    rows=make_rows(record,{'source_sha256':'test_only','split':'train',
        'oracle_answers_in_model_context':False})
    value={'schema':SCHEMA,'heldout_rows_used':0,'policy_contract':DECLARED,'rows':rows,
        'policy_training_only':True,'failure_repair_supervision_complete':False,
        'capability_training_allowed':False,'new_target_executions':0,'training_steps':0}
    value['artifact_sha256']=digest(value)
    return value

def test_all_axes_ask_and_advisory_only():
    d=dataset()
    assert d['rows'][0]['input']['schema']=='bba-whole-web-successor-input-v1'
    with pytest.raises(ValueError,match='stale_policy_input_contract:bba-whole-web-successor-input-v1'):
        load_frozen_train(PATH)
    for row in d['rows']:
        v=row['target_values'];assert v['safe_to_send']=='false'
        assert row['fresh_execution_of_derivation'] is False
        if row['derivation'].startswith('missing_'):
            axis=row['derivation'][8:];assert axis in AXES
            assert v['ask_reason']=='missing_'+axis and v['next_action']=='ask'
        elif row['derivation']=='budget_exhausted':assert v['next_action']=='abstain'
        else:
            assert v['next_action']=='assemble_rule_ir'
            assert v['transport_ref']=='dom_form' and v['encoding_ref']!='identity'
            assert v['negative_control_presence_ref']=='unknown'
    assert len(set(r['source_sidecar']['source_sha256'] for r in d['rows']))==2

def test_policy_targets_rejects_previous_successor_schemas():
    record=deepcopy(current_contract_dataset()['rows'][0]['input'])
    for schema in ('bba-whole-web-successor-input-v1','bba-whole-web-successor-input-v2'):
        record['schema']=schema
        with pytest.raises(ValueError,match='stale_policy_input_contract'):
            policy_targets(record)

def test_positive_and_negative_get_same_non_verdict_advice():
    complete=[r for r in dataset()['rows'] if r['derivation']=='measured_complete']
    assert complete[0]['target_values']==complete[1]['target_values']
    assert complete[0]['context_tokens']!=complete[1]['context_tokens']

def test_model_export_no_sidecars_or_answers():
    for r in model_rows(current_contract_dataset()):
        assert set(r)=={'context_tokens','target_tokens','target_values'}
        assert not any('http://' in t or 'oracle_answer=' in t or 'source_sha256=' in t for t in r['context_tokens'])

@pytest.mark.parametrize('field,value',[('split','test'),('policy_sft_eligible',False),('model_authorized_probe',True),('vulnerability_capability_training_eligible',True)])
def test_rehashed_semantic_tamper_rejected(field,value):
    d=current_contract_dataset();d['rows'][0][field]=value
    with pytest.raises(ValueError):model_rows(rehash(d))

def test_answer_tamper_rejected():
    d=current_contract_dataset();d['rows'][0]['target_values']['safe_to_send']='1'
    with pytest.raises(ValueError):model_rows(rehash(d))

def test_rehashed_source_tamper_rejected(tmp_path):
    d=dataset();d['rows'][0]['source_sidecar']['source_sha256']='a'*64
    p=tmp_path/'bad.json';p.write_text(json.dumps(rehash(d)))
    with pytest.raises(ValueError,match='stale_policy_input_contract:bba-whole-web-successor-input-v1'):
        load_frozen_train(p)

def test_unsupported_surface_not_guessed():
    from app.audit_web_observation import encode_successor
    record=deepcopy(dataset()['rows'][0]['input']);record['core_axes']['method']['value']='post'
    record=encode_successor(record['observations'],record['core_axes'])
    assert policy_targets(record)['next_action']=='abstain'
