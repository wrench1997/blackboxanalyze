import pytest
from app.audit_abstract_planner import model_advice,PlannerError
from app.audit_policy_supervision import DECLARED

def body():
    return {'slot':'A','model_profile':'axis_grammar_pilot_v1','output':{'advisory_slots':{k:v[0] for k,v in DECLARED.items()}}}

def test_abstract_prediction_whitelist_drops_noncontract_material():
    b=body();b['output']['raw_source']='secret';b['output']['advisory_slots']['payload_shape']='secret'
    advice=model_advice(b)
    assert len(advice['abstract_slots'])==9
    assert 'secret' not in str(advice)
    assert advice['execution_authority'] is False

@pytest.mark.parametrize('value',[[],{},True,None,'unregistered'])
def test_invalid_slot_value_rejected(value):
    b=body();b['output']['advisory_slots']['question']=value
    with pytest.raises(PlannerError,match='invalid_model_advice'):model_advice(b)

@pytest.mark.parametrize('score',[float('nan'),float('inf'),-1,2,True,'1'])
def test_invalid_structural_score_rejected(score):
    with pytest.raises(PlannerError,match='invalid_model_score'):model_advice({'slot':'B','output':{'score':score}})

def test_structural_score_has_no_probability_or_finding_authority():
    assert model_advice({'slot':'B','output':{'score':.9,'oracle':'confirmed'}})=={'structural_score':.9,'calibrated_probability':False,'finding_authority':False}

def test_legacy_and_missing_outputs_not_fabricated():
    b=body();b.pop('model_profile');assert model_advice(b) is None
    assert model_advice({'slot':'A'}) is None
