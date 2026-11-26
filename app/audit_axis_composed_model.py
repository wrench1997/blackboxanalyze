"""Quarantined neural axis-aware 13-slot successor; never dispatches probes."""
import torch
from app.audit_axis_readout import AxisReadout,axis_positions,readout_features
from app.audit_policy_supervision import AXES
from scripts.run_pg375_composed_rule_ir_candidate import ComposedRuleIRModel,SLOTS

EARLY_SLOTS=('question','ask_reason','next_action')
ARCHITECTURE='AxisAwareComposedModel-v1'

class AxisAwareComposedModel(ComposedRuleIRModel):
    def __init__(self,*,vocabulary,**kwargs):
        super().__init__(vocab_size=len(vocabulary),**kwargs)
        self.vocabulary=dict(vocabulary)
        self.axis_early_heads=AxisReadout(self.config.d_model,{s:self.slot_classes[s] for s in EARLY_SLOTS})

    def _axis_greedy(self,boundary,early):
        batch=boundary.shape[0]
        previous=[torch.zeros(batch,dtype=torch.long,device=boundary.device) for _ in range(len(SLOTS)+1)]
        logits={};hidden_steps=[]
        for index,slot in enumerate(SLOTS):
            sequence=torch.stack([boundary+self.slot_queries[i].unsqueeze(0)+self.previous_value_embedding(previous[i])
                                  for i in range(index+1)],dim=1)
            hidden=self.composition_decoder(sequence,mask=self._causal_mask(sequence.shape[1],sequence.device))
            current=hidden[:,-1]
            value=early[slot] if slot in early else self.slot_heads[slot](current)
            logits[slot]=value;hidden_steps.append(current)
            previous[index+1]=value.argmax(dim=-1).detach()+1
        return logits,torch.stack(hidden_steps,dim=1)

    def forward(self,context_ids,context_mask,*,lm_ids=None,lm_mask=None,
                teacher_slot_labels=None,decode_composition=True,return_axis_features=False):
        positions=axis_positions(context_ids,context_mask,self.vocabulary,AXES)
        hidden,balance=self.backbone.forward_hidden(context_ids,valid_mask=context_mask)
        indexes=torch.arange(context_ids.shape[1],device=context_ids.device).unsqueeze(0).expand_as(context_mask)
        last=indexes.masked_fill(~context_mask.bool(),-1).max(dim=1).values
        boundary=hidden[torch.arange(hidden.shape[0],device=hidden.device),last]
        features=readout_features(hidden,context_mask,positions,mode='axis')
        early=self.axis_early_heads(features)
        if teacher_slot_labels is not None:
            composition,slot_hidden=self._composition_teacher(boundary,teacher_slot_labels)
            composition.update(early)
        elif decode_composition:
            composition,slot_hidden=self._axis_greedy(boundary,early)
        else:
            composition={};slot_hidden=boundary.unsqueeze(1).expand(-1,len(SLOTS),-1)
        head_input=torch.cat((boundary,slot_hidden.mean(dim=1)),dim=-1)
        output={'composition':composition,'slot_aux':{s:self.slot_aux_heads[s](boundary) for s in SLOTS},
                'ask':self.ask_head(head_input),'repair':self.repair_head(head_input),'negative':self.negative_head(head_input),'balance':balance}
        if lm_ids is not None:
            lm_hidden,lm_balance=self.backbone.forward_hidden(lm_ids,valid_mask=lm_mask)
            output['lm']=self.backbone.lm_head(lm_hidden);output['balance']=balance+lm_balance
        if return_axis_features:output['axis_features']=features
        return output
