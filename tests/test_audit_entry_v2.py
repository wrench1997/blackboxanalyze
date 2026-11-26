import pytest
import torch
from app.audit_entry_graph import build_entry_graph as build_v1
from app.audit_entry_graph_v2 import build_entry_graph, PROFILE
from app.audit_entry_model import EntryConditionedLogicModel


def test_v2_preserves_graph_and_adds_unknown_without_safe_claim():
    files = {'a.js': 'const selected=choices[key]; selected(value);'}
    old = build_v1(files); new = build_entry_graph(files)
    n = old.projection_stats['original_node_count']
    assert old.texts[:n] == new.texts[:n]
    assert old.edges == new.edges and old.scopes == new.scopes
    assert old.pointers == new.pointers
    assert all(b'dynamic_binding=unresolved_observed' in t for t in new.texts[n:])
    assert all(b'call_resolution=not_proved' in t for t in new.texts[n:])
    assert new.projection_stats['augmented_node_text_byte_count'] == sum(map(len,new.texts))


def test_absence_does_not_assert_resolved_and_v1_stays_frozen():
    files={'a.js': 'function f(x){return x;} f(value);'}
    new=build_entry_graph(files); old=build_v1(files)
    assert old.projection_stats['entry_profile']=='source_scope_entry_v1'
    assert new.projection_stats['entry_profile']==PROFILE
    assert not new.projection_stats['entry_resolution_proved']
    assert any(b'dynamic_binding=unresolved_not_observed' in t for t in new.texts)


def model():
    torch.manual_seed(7)
    return EntryConditionedLogicModel(d_model=16,n_encoder_layers=1,n_heads=2,
                                     window=64,microbatch=64,dropout=0).eval()


def test_learned_readout_uses_all_nodes_and_contract_gradients():
    g=build_entry_graph({'a.js':'function f(x){document.body.innerHTML=x;} document.body.textContent=value;'})
    m=model(); fused=torch.randn(len(g.texts),16,requires_grad=True)
    out=m.pool_readout(fused,torch.zeros(len(fused)),None,torch.tensor(-3.),g)
    assert out['entry_original_nodes_read']==g.projection_stats['original_node_count']
    assert len(out['attention_weights'])==out['entry_original_nodes_read']
    assert (out['attention_weights']>0).all()
    out['logic_logit'].backward()
    assert all(p.grad is not None and p.grad.abs().sum()>0 for p in m.entry_condition.parameters())
    assert fused.grad[g.projection_stats['original_node_count']:].abs().sum()>0
    assert not out['entry_scope_filter_applied']


def test_rejects_oracle_flag_and_old_inputs():
    m=model();g=build_entry_graph({'a.js':'let x=1;'})
    args=(torch.randn(len(g.texts),16),None,None,torch.tensor(0.),g)
    with pytest.raises(ValueError,match='no_oracle'):m.pool_readout(*args,is_vulnerable=True)
    with pytest.raises(ValueError,match='no_oracle'):m.pool_readout(*args,diff_mask=torch.ones(len(g.texts)))
    g.projection_stats['entry_profile']='source_scope_entry_v1'
    with pytest.raises(ValueError,match='version_mismatch'):m.pool_readout(*args)


def test_actual_root_forward_untrained_architecture_smoke():
    m=model();g=build_entry_graph({'a.js':'const selected=choices[key]; selected(value);'})
    out=m(g)
    assert torch.isfinite(out['logic_logit'])
    assert not out['entry_readout_trained']
