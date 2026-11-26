import copy
import pytest
import torch
from app.audit_entry_graph_v5 import build_entry_graph
from app.audit_entry_structured_model import EntryStructuredAxesLogicModel, AXES, coordinates
from app.audit_member_coordinates import MEMBERS


def fixture():
    torch.set_num_threads(2)
    torch.manual_seed(31942)
    model=EntryStructuredAxesLogicModel(d_model=16,n_encoder_layers=1,n_heads=2,window=64,microbatch=32,dropout=0).eval()
    graph=build_entry_graph({'a.js':'const field=make();const alias=field;consume(alias.value,alias.checked);'})
    return model,graph


def test_complete_ontology_order_gradients_and_no_graph_mutation():
    model,graph=fixture();before=copy.deepcopy(graph.__dict__)
    fused=torch.randn(len(graph.texts),16)
    vector=model.structured_encode(graph,fused)
    assert vector.shape==fused.shape and torch.isfinite(vector).all()
    assert set(AXES['public_member'][2:])==set(MEMBERS)
    assert before==graph.__dict__
    vector.square().mean().backward()
    for prefix in ['axis_embeddings.','axis_gru.','axis_anchor.']:
        assert sum(float(p.grad.abs().sum()) for n,p in model.named_parameters() if n.startswith(prefix) and p.grad is not None)>0


def test_ablation_and_order_are_observable_not_risk_rules():
    model,graph=fixture();fused=torch.randn(len(graph.texts),16)
    baseline=model.structured_encode(graph,fused)
    assert not torch.equal(baseline,model.structured_encode(graph,fused,ablate_axis='public_member'))
    # Swap two public observations inside a node, preserving positions/ledger ABI.
    changed=copy.deepcopy(graph)
    groups={}
    for row in changed.projection_stats['member_coordinate_audit']:
        groups.setdefault(row['node_id'],[]).append(row)
    pair=next(v[:2] for v in groups.values() if len(v)>=2)
    for key in ['public_member','member_role']:
        pair[0][key],pair[1][key]=pair[1][key],pair[0][key]
    assert not torch.equal(baseline,model.structured_encode(changed,fused))


@pytest.mark.parametrize('axis',['member_coordinate_axis_encoded','receiver_binding_axis_encoded'])
def test_missing_axes_fail_closed(axis):
    model,graph=fixture();graph.projection_stats[axis]=False
    with pytest.raises(ValueError,match='missing_observation'):coordinates(graph)


def test_unproved_identity_unknown_and_full_root():
    model,graph=fixture()
    with torch.inference_mode():
        out=model(graph)
    assert out['input_profile']=='source_scope_entry_v5' and not out['fixed_member_risk_rules']
    assert out['structured_axis_nodes']==len(graph.texts) and torch.isfinite(out['logic_logit'])
    bad=copy.deepcopy(graph);bad.projection_stats['receiver_binding_audit'][0]['receiver_identity']='dom_proved'
    with pytest.raises(ValueError,match='unproved_identity'):coordinates(bad)
    bad=copy.deepcopy(graph);bad.projection_stats['member_coordinate_audit'][0]['public_member']='private_unknown_spelling'
    with pytest.raises(ValueError,match='invalid_public_member'):coordinates(bad)
    with pytest.raises(ValueError,match='no_oracle_argument'):model(graph,is_vulnerable=True)
