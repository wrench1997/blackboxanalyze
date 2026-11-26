"""Versioned learned early-encoder residual; original model is never edited.

All bytes/windows and all original graph nodes remain visible. The residual
uses neural first-layer evidence, not manually chosen sink/guard tokens.
"""
import math
import torch
from torch import nn
from .audit_entry_model import EntryConditionedLogicModel

ARCHITECTURE='entry_first_layer_residual_v3'
TRAINABLE_PREFIXES=('entry_condition.','entry_attention.','entry_hazard.','early_residual.')


class EntryResidualLogicModel(EntryConditionedLogicModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        d=self.d_model
        self.early_residual=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.LayerNorm(d))
        self.readout_training_steps=0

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
            encoded=self.encoder.layers[0](emb+pe,src_key_padding_mask=~valid)
            vectors.extend(((encoded*valid[...,None]).sum(1)/valid.sum(1)[:,None]).unbind())
            sizes.extend(map(len,parts))
        # Weighted aggregation accounts for every byte, including a short tail.
        groups=[[] for _ in texts]
        for owner,vector,size in zip(owners,vectors,sizes):groups[owner].append((vector,size))
        return torch.stack([sum(v*n for v,n in group)/sum(n for _,n in group) for group in groups])

    def frozen_features(self,graph):
        return (*super().compute_representation(graph),self.early_encode(graph.texts))

    def pool_from_features(self,fused,node_logits,alpha,global_logit,early,graph,
                           diff_mask=None,is_vulnerable=False):
        if early.shape!=fused.shape:raise ValueError('early_residual_shape_mismatch')
        conditioned=fused+self.early_residual(early)
        out=super().pool_readout(conditioned,node_logits,alpha,global_logit,graph,
                                 diff_mask=diff_mask,is_vulnerable=is_vulnerable)
        out.update(entry_readout_trained=self.readout_training_steps>0,
                   readout_training_steps=self.readout_training_steps,
                   residual_architecture=ARCHITECTURE)
        return out

    def forward(self,graph,*,diff_mask=None,family_id=0,is_vulnerable=False):
        if family_id!=0:raise ValueError('entry_residual_no_family_answer')
        return self.pool_from_features(*self.frozen_features(graph),graph,
                                       diff_mask=diff_mask,is_vulnerable=is_vulnerable)
