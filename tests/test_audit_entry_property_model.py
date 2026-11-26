import copy
import pytest
import torch
from app.audit_entry_property_overlay import build_entry_graph
from app.audit_entry_occurrence_model import model_projection
from app.audit_entry_property_model import EntryPropertyRelationsLogicModel,validate_property_graph,RELATIONS

def graph(source='const port={get first(){return 1;},get second(){return 2;}};function read(){return port.first;}read();'):
    return model_projection(build_entry_graph({'input.js':source}))

def small():
    torch.manual_seed(31943);torch.set_num_threads(2)
    return EntryPropertyRelationsLogicModel(d_model=32,n_heads=4,n_encoder_layers=1,dropout=0,window=128,microbatch=64).eval()

def test_selector_has_real_neural_difference_and_alpha_rename_invariant():
    m=small();a=graph();b=graph('const port={get first(){return 1;},get second(){return 2;}};function read(){return port.second;}read();')
    c=graph('const owner={get alpha(){return 1;},get beta(){return 2;}};function read(){return owner.alpha;}read();')
    z=torch.zeros((len(a.texts),m.d_model))
    with torch.inference_mode():av=m.property_encode(a,z);bv=m.property_encode(b,z);cv=m.property_encode(c,z)
    assert (av-bv).abs().max()>0
    assert torch.equal(av,cv)

def test_actual_root_forward_and_branch_hook():
    m=small();counts={'root':0,'new_relation_steps':0};g=graph()
    m.register_forward_hook(lambda *_:counts.__setitem__('root',counts['root']+1))
    m.property_norm.register_forward_hook(lambda *_:counts.__setitem__('new_relation_steps',counts['new_relation_steps']+1))
    with torch.inference_mode():out=m(g)
    assert counts=={'root':1,'new_relation_steps':4}
    assert out['input_profile']=='source_scope_entry_v7' and not out['property_branch_trained']
    assert torch.isfinite(out['logic_logit'])

@pytest.mark.parametrize('mutation', ['missing_overlay','missing_axis','missing_properties','fake_identity','fake_runtime','bad_symbol','bad_edge','missing_constructor','extra_answer'])
def test_corrupted_inputs_rejected_before_encoder(mutation):
    m=small();g=graph('class Holder{constructor(value){this.item=value;}}const x={field:1};new Holder(x);')
    s=g.projection_stats;o=s['property_value_constructor_overlay']
    if mutation=='missing_overlay':s.pop('property_value_constructor_overlay')
    elif mutation=='missing_axis':s.pop('property_value_constructor_axis_encoded')
    elif mutation=='missing_properties':o['properties']=[];o['symbol_count']=0
    elif mutation=='fake_identity':o['property_equality_is_receiver_identity']=True
    elif mutation=='fake_runtime':o['runtime_execution_proved']=True
    elif mutation=='bad_symbol':o['properties'][0]['symbol_slot']=999999
    elif mutation=='bad_edge':o['edges'].append([999999,0,0,-1])
    elif mutation=='missing_constructor':o['constructors']=[]
    else:o['gold_answer']='positive'
    calls=[0];m.encoder.register_forward_hook(lambda *_:calls.__setitem__(0,calls[0]+1))
    with pytest.raises(ValueError):m(g)
    assert calls[0]==0

def test_all_used_relation_ablations_change_learned_vectors_no_optimizer():
    m=small();g=graph('const port={first:1};class Holder{constructor(value){this.item=value;}}const instance=new Holder(port);function make(){return ()=>instance.item.first;}const read=make();read();')
    z=torch.zeros((len(g.texts),m.d_model));o=validate_property_graph(g)
    used={RELATIONS[e[2]] for e in o['edges']}
    assert used==set(RELATIONS)
    with torch.inference_mode():
        before=m.property_encode(g,z)
        for relation in RELATIONS:
            after=m.property_encode(g,z,remove_relation=relation)
            assert (before-after).abs().max()>0,relation

def test_no_oracle_or_family_argument_and_old_version_rejected():
    m=small();g=graph()
    for kwargs in [{'is_vulnerable':True},{'family_id':1},{'diff_mask':[]}]:
        with pytest.raises(ValueError,match='no_oracle'):m(g,**kwargs)
    g.projection_stats['entry_profile']='source_scope_entry_v6'
    with pytest.raises(ValueError,match='version_mismatch'):m(g)
