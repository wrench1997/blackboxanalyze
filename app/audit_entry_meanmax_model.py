"""Same-capacity neural source mean+masked max; original graph/weights retained."""
import math
import torch
from .audit_entry_coverage_model import EntryCoverageLogicModel,TRAINABLE_PREFIXES,COVERAGE_MASS
ARCHITECTURE='entry_token_meanmax_v6'


class EntryMeanMaxLogicModel(EntryCoverageLogicModel):
    def pool_from_features(self,*args,**kwargs):
        out=super().pool_from_features(*args,**kwargs)
        out.update(residual_architecture=ARCHITECTURE,early_pooling='half_mean_half_masked_max')
        return out

    def early_encode(self,texts):
        device=self.embedding.weight.device; width=self.config['window']
        if not texts or any(not t for t in texts):raise ValueError('empty_early_encoder_input')
        windows=[];owners=[]
        for owner,text in enumerate(texts):
            for start in range(0,len(text),width):
                windows.append(text[start:start+width]);owners.append(owner)
        vectors=[];maxima=[];sizes=[]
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
            maxima.extend(encoded.masked_fill(~valid[...,None],float("-inf")).max(1).values.unbind())
            sizes.extend(map(len,parts))
        # Weighted aggregation accounts for every byte, including a short tail.
        groups=[[] for _ in texts]
        for owner,vector,maximum,size in zip(owners,vectors,maxima,sizes):groups[owner].append((vector,maximum,size))
        return torch.stack([ .5*(sum(v*n for v,_,n in group)/sum(n for _,_,n in group)+torch.stack([maximum for _,maximum,_ in group]).max(0).values) for group in groups])

