import pytest
import torch
from app.audit_successor_checkpoint import expand_slot_state

def fixture():
    classes={'transport_ref':{'get_query':0,'post_form':1},'field_role_ref':{'other':0,'field':1}}
    state={'previous_value_embedding.weight':torch.arange(12.).reshape(3,4),'untouched':torch.ones(2)}
    for head in ('slot_heads','slot_aux_heads'):
        for slot in classes:
            state[f'{head}.{slot}.weight']=torch.arange(8.).reshape(2,4)
            state[f'{head}.{slot}.bias']=torch.arange(2.)
    return state,classes

def test_append_only_rows_and_reproducible_init():
    state,classes=fixture();extra={'transport_ref':['dom_form'],'field_role_ref':['dom_input']}
    result,new=expand_slot_state(state,classes,extra,seed=2,initializer_range=.02)
    repeat,_=expand_slot_state(state,classes,extra,seed=2,initializer_range=.02)
    assert new['transport_ref']['dom_form']==2 and new['field_role_ref']['dom_input']==2
    assert result['previous_value_embedding.weight'].shape==(4,4)
    assert result['untouched'] is state['untouched']
    for key,value in state.items():
        assert torch.equal(result[key][:len(value)],value)
        assert torch.equal(result[key],repeat[key])
    assert len(classes['transport_ref'])==2

@pytest.mark.parametrize('extra',[{'bad':['dom_form']},{'transport_ref':['post_form']},{'transport_ref':['x','x']},{'transport_ref':'x'}])
def test_bad_additions_rejected(extra):
    state,classes=fixture()
    with pytest.raises(ValueError):expand_slot_state(state,classes,extra,seed=2,initializer_range=.02)

def test_corrupt_old_coordinate_rejected():
    state,classes=fixture();classes['transport_ref']['post_form']=3
    with pytest.raises(ValueError):expand_slot_state(state,classes,{},seed=2,initializer_range=.02)

def test_head_shape_rejected():
    state,classes=fixture();state['slot_aux_heads.transport_ref.bias']=torch.zeros(3)
    with pytest.raises(ValueError):expand_slot_state(state,classes,{},seed=2,initializer_range=.02)
