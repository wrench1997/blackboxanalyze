import copy
import pytest
import torch
from app.audit_entry_graph_v6 import build_entry_graph
from app.audit_entry_occurrence_model import EntryOccurrenceRelationsLogicModel,model_projection,validate_overlay,AST_TYPES
from app.audit_entry_structured_model import EntryStructuredAxesLogicModel


def fixture():
    torch.set_num_threads(2);torch.manual_seed(31943)
    cfg=dict(d_model=16,n_encoder_layers=1,n_heads=2,window=64,microbatch=32,dropout=0)
    model=EntryOccurrenceRelationsLogicModel(**cfg).eval()
    raw=build_entry_graph({'a.js':'function receive(data){return data.value;}const field=make();receive(field);'})
    return model,model_projection(raw),raw,cfg


def test_audit_separation_full_ast_and_graph_unchanged():
    model,g,raw,_=fixture();before=copy.deepcopy(raw.__dict__)
    assert 'source_binding_spans_audit' not in g.projection_stats
    assert g.texts==raw.texts and g.edges==raw.edges and raw.__dict__==before
    validate_overlay(g)
    assert all(r['ast_type'] in AST_TYPES for r in g.projection_stats['source_binding_overlay']['nodes'])
    with pytest.raises(ValueError,match='audit_data'):model(raw)


def test_neural_relations_sensitivity_and_gradients():
    model,g,_,_=fixture();fused=torch.randn(len(g.texts),16)
    baseline=model.occurrence_encode(g,fused)
    removed=model.occurrence_encode(g,fused,remove_relations=True)
    assert baseline.shape==fused.shape and torch.isfinite(baseline).all()
    assert not torch.equal(baseline,removed)
    baseline.square().mean().backward()
    for prefix in ['occurrence_ast.','occurrence_member.','occurrence_owner.','occurrence_relations.','occurrence_slot.']:
        assert sum(float(p.grad.abs().sum()) for n,p in model.named_parameters() if n.startswith(prefix) and p.grad is not None)>0


def test_full_root_and_old_checkpoint_state_inherited_exact():
    model,g,_,cfg=fixture();old=EntryStructuredAxesLogicModel(**cfg).eval()
    missing,unexpected=model.load_state_dict(old.state_dict(),strict=False)
    assert missing and not unexpected and all(k.startswith(('occurrence_','binding_residual.')) for k in missing)
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in old.state_dict().items())
    with torch.inference_mode():result=model(g)
    assert result['input_profile']=='source_scope_entry_v6' and not result['fixed_member_risk_rules']
    assert result['binding_relation_steps']==4 and torch.isfinite(result['logic_logit'])
    with pytest.raises(ValueError,match='no_oracle_argument'):model(g,is_vulnerable=True)


@pytest.mark.parametrize('damage',['missing_axis','dangling_edge','missing_call','unknown_type','runtime_proof'])
def test_no_missing_or_unknown_value_fallback(damage):
    model,g,_,_=fixture()
    if damage=='missing_axis':g.projection_stats['source_occurrence_binding_axis_encoded']=False
    elif damage=='dangling_edge':g.projection_stats['source_binding_overlay']['edges'].append([0,999999,0,-1])
    elif damage=='missing_call':g.projection_stats['source_binding_overlay']['calls'].pop()
    elif damage=='unknown_type':g.projection_stats['source_binding_overlay']['nodes'][0]['ast_type']='made_up_ast'
    else:g.projection_stats['source_binding_overlay']['runtime_execution_proved']=True
    with pytest.raises(ValueError):model(g)
