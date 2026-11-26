import math
import torch
from torch import nn
from app.audit_entry_meanmax_model import EntryMeanMaxLogicModel
from app.audit_entry_coverage_model import EntryCoverageLogicModel


def make(cls):
    torch.manual_seed(7)
    m=cls(d_model=16,n_encoder_layers=1,n_heads=2,window=8,microbatch=2,dropout=0).eval()
    m.initialize_branch_from_parent()
    return m


def test_pooling_has_no_extra_parameters_or_changed_initialization():
    old=make(EntryCoverageLogicModel);new=make(EntryMeanMaxLogicModel)
    assert old.state_dict().keys()==new.state_dict().keys()
    assert all(torch.equal(v,new.state_dict()[k]) for k,v in old.state_dict().items())


def test_masked_mean_max_matches_all_valid_tokens_and_ignores_padding():
    class IdentityWithPoisonPadding(nn.Module):
        def forward(self,x,src_key_padding_mask):
            return x.masked_fill(src_key_padding_mask[...,None],1e6)
    m=make(EntryMeanMaxLogicModel);m.entry_encoder=IdentityWithPoisonPadding()
    text=b'abcdefghA'
    with torch.no_grad():
        actual=m.early_encode([text,b'ab'])[0]
        vectors=[]
        for part in (text[:8],text[8:]):
            emb=m.embedding(torch.tensor(list(part))+1)
            pos=torch.arange(len(part))[:,None]
            frequency=torch.exp(torch.arange(0,16,2)*(-math.log(10000.)/16))
            pe=torch.zeros_like(emb);pe[:,0::2]=torch.sin(pos*frequency);pe[:,1::2]=torch.cos(pos*frequency)
            vectors.append(emb+pe)
        all_tokens=torch.cat(vectors)
        expected=.5*(all_tokens.mean(0)+all_tokens.max(0).values)
    assert torch.allclose(actual,expected,atol=1e-6)
    assert actual.abs().max()<100


def test_short_tail_changes_real_neural_pool_and_gets_gradient():
    m=make(EntryMeanMaxLogicModel)
    a=m.early_encode([b'abcdefghA']);b=m.early_encode([b'abcdefghB'])
    assert not torch.equal(a,b)
    a.square().sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.entry_encoder.parameters())
