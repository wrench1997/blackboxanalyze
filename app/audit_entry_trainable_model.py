"""Isolated trainable copy of the parent first encoder layer; no parent mutation."""
import copy,math
import torch
from .audit_entry_residual_model import EntryResidualLogicModel

ARCHITECTURE='entry_trainable_first_layer_v4'
TRAINABLE_PREFIXES=('entry_condition.','entry_attention.','entry_hazard.','early_residual.','entry_encoder.')


class EntryTrainableEncoderModel(EntryResidualLogicModel):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.entry_encoder=copy.deepcopy(self.encoder.layers[0])

    def initialize_branch_from_parent(self):
        self.entry_encoder.load_state_dict(self.encoder.layers[0].state_dict(),strict=True)
        assert all(torch.equal(v,self.entry_encoder.state_dict()[k]) for k,v in self.encoder.layers[0].state_dict().items())

    def pool_from_features(self,*args,**kwargs):
        out=super().pool_from_features(*args,**kwargs)
        out['residual_architecture']=ARCHITECTURE
        return out

    def early_encode(self,texts):
        device=self.embedding.weight.device; width=self.config['window']
        if not texts or any(not t for t in texts):raise ValueError('empty_early_encoder_input')
        windows=[];owners=[]
        for owner,text in enumerate(texts):
            for start in range(0,len(text),width):
                windows.append(text[start:start+width]);owners.append(owner)
        vectors=[];sizes=[]
        for offset in range(0,len(windows),self.config['microbatch']):
            parts=windows[offset:offset+self.config['microbatch']];length=max(map(len,parts))
            ids=torch.zeros((len(parts),length),dtype=torch.long,device=device)
            for i,part in enumerate(parts):ids[i,:len(part)]=torch.tensor(list(part),device=device)+1
            valid=ids.ne(0);emb=self.embedding(ids)
            positions=torch.arange(length,device=device)[:,None]
            frequency=torch.exp(torch.arange(0,self.d_model,2,device=device)*(-math.log(10000.)/self.d_model))
            pe=torch.zeros_like(emb[0]);pe[:,0::2]=torch.sin(positions*frequency);pe[:,1::2]=torch.cos(positions*frequency)
            encoded=self.entry_encoder(emb+pe,src_key_padding_mask=~valid)
            vectors.extend(((encoded*valid[...,None]).sum(1)/valid.sum(1)[:,None]).unbind())
            sizes.extend(map(len,parts))
        # Weighted aggregation accounts for every byte, including a short tail.
        groups=[[] for _ in texts]
        for owner,vector,size in zip(owners,vectors,sizes):groups[owner].append((vector,size))
        return torch.stack([sum(v*n for v,n in group)/sum(n for _,n in group) for group in groups])

