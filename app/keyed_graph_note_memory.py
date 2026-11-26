"""Persistent slot addresses, separate from stored content (PG537 R2)."""
import math
import torch
from app.graph_note_bottleneck import GraphNoteBottleneck


class KeyedGraphNoteMemory(GraphNoteBottleneck):
    def __init__(self,*,keyed_write=True,keyed_read=True,**kwargs):
        super().__init__(**kwargs)
        if self.mode!='memory': raise ValueError('Keyed variant requires memory mode')
        if self.slots>self.d_model: raise ValueError('Orthogonal slot capacity')
        self.keyed_write,self.keyed_read=keyed_write,keyed_read
        self.register_buffer('slot_addresses',torch.eye(self.slots,self.d_model)*math.sqrt(self.d_model))

    def encode_bank(self,features,edges,relations,note_order):
        hidden=self.graph(features,edges,relations)
        if note_order.dtype!=torch.long or note_order.shape!=(len(hidden),): raise ValueError('Note order shape')
        if not torch.equal(note_order.sort().values,torch.arange(len(hidden),device=hidden.device)):
            raise ValueError('Note order must be a full permutation')
        bank=self.initial_bank
        for index in note_order:
            note=hidden[index]
            key=self.write_key(bank)+(self.slot_addresses if self.keyed_write else 0.)
            weight=torch.softmax((key*self.write_query(note)).sum(-1)/math.sqrt(self.d_model),dim=0)
            updated=self.cell(note.expand(self.slots,-1),bank)
            bank=bank+weight[:,None]*(updated-bank)
        # Slot addresses NEVER count as content, preventing cosmetic diversity.
        return bank

    def decode(self,features,candidates,bank):
        if not self.keyed_read: return super().decode(features,candidates,bank)
        if bank.shape!=(self.slots,self.d_model) or not torch.isfinite(bank).all(): raise ValueError('Bank contract')
        if candidates.dtype!=torch.long or candidates.ndim!=1 or candidates.numel()==0:
            raise ValueError('Candidate index contract')
        if candidates.min()<0 or candidates.max()>=len(features): raise ValueError('Candidate out of bounds')
        query=self.query(features[candidates])
        evidence,_=self.read(query[None],(bank+self.slot_addresses)[None],bank[None],need_weights=False)
        logits=self.candidate_score(torch.cat((query,evidence[0]),dim=-1)).squeeze(-1)
        return {'candidate_logits':logits,'root_cause_logit':logits.max()}
