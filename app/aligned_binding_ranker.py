"""Existing root/call outputs over source-aligned nodes and typed messages."""
import math
import torch
from torch import nn
from app.pretrained_logic_ranker import PretrainedLogicRanker
from app.aligned_source_graph import NODE_TYPES,RELATIONS


def sinusoidal(values,d_model):
    frequencies=torch.exp(torch.arange(0,d_model,2,device=values.device,dtype=values.dtype)*(-math.log(10000.)/d_model))
    phase=values[:,None]*frequencies[None,:]
    return torch.stack((phase.sin(),phase.cos()),dim=-1).reshape(len(values),d_model)


class AlignedBindingRanker(PretrainedLogicRanker):
    def __init__(self,*,binding_edges=True):
        super().__init__(pool_mode='owned_query',d_model=128)
        self.node_type=nn.Embedding(len(NODE_TYPES),self.d_model)
        self.relation_type=nn.Embedding(len(RELATIONS),self.d_model)
        self.message=nn.Linear(self.d_model,self.d_model)
        self.update=nn.GRUCell(self.d_model,self.d_model)
        self.node_norm=nn.LayerNorm(self.d_model)
        self.binding_edges=binding_edges

    def forward_nodes(self,encoded,node_types,own,positions,edges,features):
        if encoded.ndim!=2 or len(encoded)!=len(node_types) or not bool(own.gt(0).any()):
            raise ValueError('invalid source-aligned node input')
        hidden=self.code_projection(encoded)+self.node_type(node_types)
        hidden=self.node_norm(hidden+sinusoidal(positions,self.d_model))
        if edges.ndim!=2 or edges.shape[1]!=4: raise ValueError('edge schema')
        active=edges if self.binding_edges else edges[edges[:,2]<2]
        if not len(active): raise ValueError('no AST topology')
        src,dst,kind,slot=active.T
        if src.min()<0 or dst.min()<0 or src.max()>=len(hidden) or dst.max()>=len(hidden):
            raise ValueError('edge endpoint outside candidate')
        edge_hidden=self.relation_type(kind)+sinusoidal((slot+1).float(),self.d_model)
        degree=torch.bincount(dst,minlength=len(hidden)).clamp(min=1).float()[:,None]
        for _ in range(3):
            values=torch.tanh(self.message(hidden[src]+edge_hidden))
            aggregate=torch.zeros_like(hidden).index_add(0,dst,values)/degree
            hidden=self.update(aggregate,hidden)
        query=(hidden*own[:,None]).sum(0)/own.sum()
        score=(self.page_key(hidden)*self.page_query(query)[None,:]).sum(-1)/math.sqrt(self.d_model)
        text=(hidden*score.softmax(0)[:,None]).sum(0,keepdim=True)
        return self._heads(self.fuse_hidden(text,self.encode_structure(features.reshape(1,-1))))
