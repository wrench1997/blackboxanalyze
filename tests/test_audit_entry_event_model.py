import pytest
import torch
from app.audit_entry_meanmax_model import EntryMeanMaxLogicModel
from app.audit_entry_event_model import EntryEventCoordinatesLogicModel
from app.audit_entry_graph_v2 import build_entry_graph as old_graph
from app.audit_entry_graph_v3 import build_entry_graph


def model(cls):
    torch.manual_seed(7)
    return cls(d_model=16,n_encoder_layers=1,n_heads=2,window=64,microbatch=32,dropout=0).eval()


def test_same_parameters_and_initial_values():
    old=model(EntryMeanMaxLogicModel);new=model(EntryEventCoordinatesLogicModel)
    assert set(old.state_dict())==set(new.state_dict())
    assert all(torch.equal(v,new.state_dict()[k]) for k,v in old.state_dict().items())


def test_new_profile_only_and_no_oracle_arguments():
    m=model(EntryEventCoordinatesLogicModel)
    g=build_entry_graph({'a.js':'function receive(e){} form.addEventListener("submit",receive);'})
    n=len(g.texts);features=torch.randn(n,16,requires_grad=True)
    out=m.covered_pool_readout(features,None,None,torch.tensor(0.),g)
    out['logic_logit'].backward()
    assert features.grad.abs().sum()>0
    with pytest.raises(ValueError,match='no_oracle'):
        m.covered_pool_readout(features,None,None,torch.tensor(0.),g,is_vulnerable=True)
    g.projection_stats['event_registration_axis_encoded']=False
    with pytest.raises(ValueError,match='version_mismatch'):
        m.covered_pool_readout(features,None,None,torch.tensor(0.),g)
    g=old_graph({'a.js':'let x=1;'})
    with pytest.raises(ValueError,match='version_mismatch'):
        m.covered_pool_readout(torch.randn(len(g.texts),16),None,None,torch.tensor(0.),g)
