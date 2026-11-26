import torch
import pytest
from app.audit_entry_coverage_model import EntryCoverageLogicModel,COVERAGE_MASS
from app.audit_entry_trainable_model import EntryTrainableEncoderModel
from app.audit_entry_graph_v2 import build_entry_graph


def make(cls):
    torch.manual_seed(7)
    m=cls(d_model=16,n_encoder_layers=1,n_heads=2,window=8,microbatch=2,dropout=0).eval()
    m.initialize_branch_from_parent()
    return m


def test_coverage_changes_no_parameter_initialization_or_dimensions():
    old=make(EntryTrainableEncoderModel);new=make(EntryCoverageLogicModel)
    assert old.state_dict().keys()==new.state_dict().keys()
    assert all(torch.equal(v,new.state_dict()[k]) for k,v in old.state_dict().items())


def test_every_original_node_has_label_independent_floor_even_when_attention_saturates():
    m=make(EntryCoverageLogicModel)
    with torch.no_grad():m.entry_attention.weight.mul_(1e6)
    g=build_entry_graph({'a.js':'function f(x){return x;} let y=f(1);'})
    out=m(g);weights=out['attention_weights'];n=g.projection_stats['original_node_count']
    assert len(weights)==n and torch.isfinite(weights).all()
    assert torch.allclose(weights.sum(),torch.tensor(1.))
    assert weights.min()>=COVERAGE_MASS/n-1e-7
    assert weights.max()<=1-COVERAGE_MASS+COVERAGE_MASS/n+1e-7
    assert not out['entry_scope_filter_applied']


def test_truth_override_rejected_and_training_metadata_explicit():
    m=make(EntryCoverageLogicModel);g=build_entry_graph({'a.js':'let x=1;'})
    m.readout_training_steps=300;out=m(g)
    assert out['entry_readout_trained'] and out['attention_coverage_mass']==.2
    assert out['residual_architecture']=='entry_attention_coverage_v5'
    with pytest.raises(ValueError,match='no_oracle'):m(g,is_vulnerable=True)
