import torch
import pytest
from app.audit_entry_residual_model import EntryResidualLogicModel
from app.audit_entry_graph_v2 import build_entry_graph


def model():
    torch.manual_seed(7)
    return EntryResidualLogicModel(d_model=16,n_encoder_layers=1,n_heads=2,window=8,microbatch=2,dropout=0).eval()


def test_every_window_tail_changes_early_neural_features():
    m=model()
    with torch.no_grad():
        a=m.early_encode([b'abcdefghabcdefghA']);b=m.early_encode([b'abcdefghabcdefghB'])
    assert not torch.equal(a,b)
    assert a.shape==(1,16)


def test_cached_readout_matches_actual_root_and_metadata():
    m=model();g=build_entry_graph({'a.js':'let x=1;'})
    with torch.no_grad():
        expected=m.pool_from_features(*m.frozen_features(g),g)
        actual=m(g)
    assert torch.allclose(expected['logic_logit'],actual['logic_logit'])
    assert not actual['entry_readout_trained']
    m.readout_training_steps=300
    assert m(g)['entry_readout_trained'] and m(g)['readout_training_steps']==300


def test_residual_has_gradients_and_no_truth_or_family_override():
    m=model();g=build_entry_graph({'a.js':'const selected=choices[key]; selected(value);'})
    m(g)['logic_logit'].backward()
    assert all(p.grad is not None and p.grad.abs().sum()>0 for p in m.early_residual.parameters())
    with pytest.raises(ValueError,match='no_oracle'):m(g,is_vulnerable=True)
    with pytest.raises(ValueError,match='no_family'):m(g,family_id=1)
