"""Source graph -> sequential notes -> fixed bank -> candidate decisions.

The bottleneck decoder has no graph-hidden-state input. This is bounded
source-analysis memory, not execution-time online analysis or diffusion/RL.
"""
import math
import torch
from torch import nn
from app.endpoint_graph_encoder import EndpointGraphEncoder


class GraphNoteBottleneck(nn.Module):
    def __init__(self, input_dim=132,d_model=128,slots=8,relations=12,mode='memory'):
        super().__init__()
        if mode not in {'memory','direct'}: raise ValueError('Unknown mode')
        if d_model%4 or not 1<=slots<=32: raise ValueError('Dimension contract')
        self.mode,self.d_model,self.slots=mode,d_model,slots
        self.graph=EndpointGraphEncoder(input_dim=input_dim,d_model=d_model,relation_count=relations)
        self.query=nn.Linear(input_dim,d_model)
        self.initial_bank=nn.Parameter(torch.randn(slots,d_model)*.02)
        self.write_key=nn.Linear(d_model,d_model)
        self.write_query=nn.Linear(d_model,d_model)
        self.cell=nn.GRUCell(d_model,d_model)
        self.read=nn.MultiheadAttention(d_model,4,dropout=0.,batch_first=True)
        self.direct=nn.Linear(2*d_model,d_model)
        self.candidate_score=nn.Sequential(nn.Linear(2*d_model,d_model),nn.GELU(),nn.Linear(d_model,1))

    def encode_bank(self,features,edges,relations,note_order):
        hidden=self.graph(features,edges,relations)
        if note_order.dtype!=torch.long or note_order.shape!=(len(hidden),): raise ValueError('Note order shape')
        expected=torch.arange(len(hidden),device=hidden.device)
        if not torch.equal(note_order.sort().values,expected): raise ValueError('Note order must be a full permutation')
        bank=self.initial_bank
        for index in note_order:
            note=hidden[index]
            weight=torch.softmax((self.write_key(bank)*self.write_query(note)).sum(-1)/math.sqrt(self.d_model),dim=0)
            updated=self.cell(note.expand(self.slots,-1),bank)
            bank=bank+weight[:,None]*(updated-bank)
        return bank

    def decode(self,features,candidates,bank):
        if bank.shape!=(self.slots,self.d_model) or not torch.isfinite(bank).all(): raise ValueError('Bank contract')
        if candidates.dtype!=torch.long or candidates.ndim!=1 or candidates.numel()==0:
            raise ValueError('Candidate index contract')
        if candidates.min()<0 or candidates.max()>=len(features): raise ValueError('Candidate out of bounds')
        query=self.query(features[candidates])
        evidence,_=self.read(query[None],bank[None],bank[None],need_weights=False)
        logits=self.candidate_score(torch.cat((query,evidence[0]),dim=-1)).squeeze(-1)
        return {'candidate_logits':logits,'root_cause_logit':logits.max()}

    def forward(self,features,edges,relations,candidates,note_order,*,bank_override=None):
        if self.mode=='direct':
            if bank_override is not None: raise ValueError('Direct baseline has no memory override')
            hidden=self.graph(features,edges,relations)
            query=self.query(features[candidates])
            evidence=self.direct(torch.cat((hidden[candidates],hidden.mean(0).expand(len(candidates),-1)),dim=-1))
            logits=self.candidate_score(torch.cat((query,evidence),dim=-1)).squeeze(-1)
            return {'candidate_logits':logits,'root_cause_logit':logits.max()}
        bank=self.encode_bank(features,edges,relations,note_order) if bank_override is None else bank_override
        output=self.decode(features,candidates,bank)
        return {**output,'memory_bank':bank}
