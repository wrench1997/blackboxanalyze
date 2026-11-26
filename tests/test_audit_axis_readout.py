import pytest,torch
from app.audit_axis_readout import AxisReadout,axis_positions,readout_features
from app.audit_policy_supervision import AXES

def fixture():
 tokens=[t for a in AXES for t in (f'runtime_{a}_state=observed',f'runtime_{a}_value=unknown')]
 vocab={t:i for i,t in enumerate(tokens)}
 ids=torch.tensor([list(range(26))]);mask=torch.ones_like(ids,dtype=torch.bool)
 return vocab,ids,mask

def test_positions_bind_all_26_coordinates_without_labels():
 v,i,m=fixture();p=axis_positions(i,m,v,AXES)
 assert torch.equal(p,torch.arange(26).reshape(1,26))

@pytest.mark.parametrize('mutation',['duplicate','absent','padding','duplicate_axis'])
def test_bad_binding_rejected(mutation):
 v,i,m=fixture();axes=AXES
 if mutation=='duplicate':i=torch.cat((i,i[:,:1]),1);m=torch.ones_like(i,dtype=torch.bool)
 elif mutation=='absent':i=i[:,:-1];m=m[:,:-1]
 elif mutation=='padding':m[:,-1]=False
 else:axes=(*AXES[:-1],AXES[0])
 with pytest.raises(ValueError):axis_positions(i,m,v,axes)

def test_features_same_width_and_masked_padding_invariant():
 v,i,m=fixture();p=axis_positions(i,m,v,AXES)
 h=torch.randn(1,26,4);axis=readout_features(h,m,p,mode='axis');last=readout_features(h,m,p,mode='boundary')
 assert axis.shape==last.shape==(1,104)
 hp=torch.cat((h,torch.randn(1,3,4)),1);mp=torch.cat((m,torch.zeros(1,3,dtype=torch.bool)),1)
 assert torch.equal(axis,readout_features(hp,mp,p,mode='axis'))
 assert torch.equal(last,readout_features(hp,mp,p,mode='boundary'))
 # Coordinate content perturbation changes only the axis representation.
 changed=h.clone();changed[:,0]+=1
 assert not torch.equal(axis,readout_features(changed,m,p,mode='axis'))
 assert torch.equal(last,readout_features(changed,m,p,mode='boundary'))

def test_head_returns_logits_not_handcrafted_decisions():
 probe=AxisReadout(4,{'question':{'none':0,'ask_observation':1}})
 out=probe(torch.zeros(2,104));assert out['question'].shape==(2,2)
 out['question'].sum().backward();assert probe.heads['question'].bias.grad is not None
