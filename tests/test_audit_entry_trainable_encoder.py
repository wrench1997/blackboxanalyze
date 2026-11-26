import torch
from app.audit_entry_trainable_model import EntryTrainableEncoderModel,TRAINABLE_PREFIXES
from app.audit_entry_residual_model import EntryResidualLogicModel
from app.audit_entry_graph_v2 import build_entry_graph


def model():
    torch.manual_seed(7)
    m=EntryTrainableEncoderModel(d_model=16,n_encoder_layers=1,n_heads=2,window=8,microbatch=2,dropout=0).eval()
    m.initialize_branch_from_parent()
    return m


def test_parent_initialization_is_exact_but_not_shared_storage():
    m=model()
    for old,new in zip(m.encoder.layers[0].parameters(),m.entry_encoder.parameters()):
        assert torch.equal(old,new) and old.data_ptr()!=new.data_ptr()
    with torch.no_grad():
        a=m.early_encode([b'abcdefghi'])
        b=EntryResidualLogicModel.early_encode(m,[b'abcdefghi'])
    assert torch.equal(a,b)


def test_trainable_copy_receives_gradient_without_mutating_parent():
    m=model();before={k:v.clone() for k,v in m.encoder.state_dict().items()}
    for name,p in m.named_parameters():p.requires_grad_(name.startswith(TRAINABLE_PREFIXES))
    g=build_entry_graph({'a.js':'let x=1;'})
    out=m(g);out['logic_logit'].backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.entry_encoder.parameters())
    assert all(p.grad is None for p in m.encoder.parameters())
    optimizer=torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=.001);optimizer.step()
    assert all(torch.equal(v,m.encoder.state_dict()[k]) for k,v in before.items())
    assert out['residual_architecture']=='entry_trainable_first_layer_v4'
