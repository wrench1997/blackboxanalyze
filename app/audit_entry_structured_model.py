"""Learn every declared member/receiver axis, not fixed member-to-risk rules.

All original byte/window/graph evidence remains. Ordered source observations
condition original nodes through learned embeddings/GRU and source-anchor context.
"""
import re
import torch
from torch import nn
from .audit_entry_receiver_model import EntryReceiverCoordinatesLogicModel
from .audit_member_coordinates import MEMBERS,INVENTORY

ARCHITECTURE='entry_structured_axes_v9'
AXES={
 'public_member':('empty','unknown',*sorted(MEMBERS)),
 'member_role':('empty','unknown',*sorted(INVENTORY)),
 'access_style':('empty','dot','computed','computed_literal'),
 'operation':('empty','read','write','read_write','delete','call'),
 'receiver_shape':('empty','missing','identifier','member_expression','subscript_expression','call_expression','this','super','new_expression','object','parenthesized_expression','other'),
 'optional_access':('empty','not_observed','observed'),
 'receiver_binding':('empty','expression_unknown','unbound_identifier','local_const_candidate','slot_observed','mutation_observed','alias_limit','alias_cycle','non_unique_binding','before_initialization','parameter','pattern_unknown','declaration_unknown','function','mutable_unknown','catch_unknown','loop_unknown'),
 'receiver_origin':('empty','unknown','parameter','call_expression','member_expression','subscript_expression','object','new_expression','string','number','true','false','arrow_function','function_expression','other'),
 'receiver_alias_depth':('empty','unknown','zero','one','two','few','many'),
}
TRAINABLE_PREFIXES=('axis_embeddings.','axis_gru.','axis_anchor.','axis_residual.','entry_condition.','entry_attention.','entry_hazard.')


def coordinates(graph):
    stats=graph.projection_stats;n=stats['original_node_count']
    if not stats.get('member_coordinate_axis_encoded') or not stats.get('receiver_binding_axis_encoded'):
        raise ValueError('structured_axis_missing_observation')
    members=stats.get('member_coordinate_audit');receivers=stats.get('receiver_binding_audit')
    if not isinstance(members,list) or not isinstance(receivers,list):raise ValueError('structured_axis_missing_ledger')
    if len(members)!=stats['member_observation_count'] or len(members)!=len(receivers):raise ValueError('structured_axis_ledger_count_mismatch')
    mapping={}
    for r in receivers:
        key=(r['node_id'],r['member_ordinal'])
        if key in mapping:raise ValueError('structured_axis_duplicate_receiver')
        mapping[key]=r
    grouped=[[] for _ in graph.texts]
    for m in members:
        key=(m['node_id'],m['member_ordinal']);r=mapping.pop(key,None)
        if r is None or type(key[0]) is not int or not 0<=key[0]<n or key[1]!=len(grouped[key[0]]):
            raise ValueError('structured_axis_unbound_or_unordered_member')
        if m['receiver_identity']!='not_proved' or m['source_effect']!='not_proved' or r['receiver_identity']!='not_proved' or r['runtime_effect']!='not_proved':
            raise ValueError('structured_axis_unproved_identity_required')
        depth=r['receiver_alias_depth']
        if depth=='unknown':bucket='unknown'
        elif isinstance(depth,str) and depth.isdecimal():
            d=int(depth);bucket='zero' if d==0 else 'one' if d==1 else 'two' if d==2 else 'few' if d<=5 else 'many'
        else:raise ValueError('structured_axis_invalid_depth')
        row=dict(m,**{k:r[k] for k in ['receiver_binding','receiver_origin']},receiver_alias_depth=bucket)
        ids={}
        for axis,values in AXES.items():
            value=row[axis]
            if value not in values or value=='empty':raise ValueError('structured_axis_invalid_'+axis)
            ids[axis]=values.index(value)
        anchor=r['receiver_anchor_node']
        if anchor=='not_observed':index=None
        elif isinstance(anchor,str) and re.fullmatch(r'node_[0-9]+',anchor):
            index=int(anchor[5:])
            if not 0<=index<n:raise ValueError('structured_axis_invalid_anchor')
        else:raise ValueError('structured_axis_invalid_anchor')
        grouped[key[0]].append((ids,index))
    if mapping:raise ValueError('structured_axis_unbound_receiver')
    return grouped


class EntryStructuredAxesLogicModel(EntryReceiverCoordinatesLogicModel):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        d=self.d_model
        self.axis_embeddings=nn.ModuleDict({k:nn.Embedding(len(v),16) for k,v in AXES.items()})
        self.axis_anchor=nn.Linear(d,16)
        self.axis_gru=nn.GRU(32,d,batch_first=True)
        self.axis_residual=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.LayerNorm(d))

    def forward(self,graph,*,diff_mask=None,family_id=0,is_vulnerable=False):
        # Reject truth-conditioned calls before any tensor caching/forward work.
        if diff_mask is not None or is_vulnerable:
            raise ValueError('entry_candidate_single_graph_no_oracle_argument')
        return super().forward(graph,family_id=family_id)

    def structured_encode(self,graph,fused,*,ablate_axis=None):
        if ablate_axis is not None and ablate_axis not in AXES:raise ValueError('unknown_axis_ablation')
        grouped=coordinates(graph);device=fused.device;flat=[];anchors=[];lengths=[]
        for records in grouped:
            lengths.append(len(records) or 1)
            for ids,anchor in records or [({k:0 for k in AXES},None)]:
                flat.append([0 if axis==ablate_axis else ids[axis] for axis in AXES])
                anchors.append(anchor)
        indices=torch.tensor(flat,device=device)
        value=sum(self.axis_embeddings[axis](indices[:,i]) for i,axis in enumerate(AXES))
        anchor_indices=torch.tensor([a if a is not None else 0 for a in anchors],device=device)
        observed=torch.tensor([a is not None for a in anchors],device=device)[:,None]
        context=self.axis_anchor(fused[anchor_indices])*observed
        tokens=torch.cat((value,context),dim=-1)
        # Packing batches nodes without changing any within-node observation order.
        packed=nn.utils.rnn.pack_sequence(list(tokens.split(lengths)),enforce_sorted=False)
        _,hidden=self.axis_gru(packed)
        return hidden[0]

    def pool_from_features(self,fused,node_logits,alpha,global_logit,early,graph,diff_mask=None,is_vulnerable=False):
        if diff_mask is not None or is_vulnerable:raise ValueError('entry_candidate_single_graph_no_oracle_argument')
        if early.shape!=fused.shape:raise ValueError('early_residual_shape_mismatch')
        axes=self.structured_encode(graph,fused)
        combined=fused+self.early_residual(early)+self.axis_residual(axes)
        out=self.covered_pool_readout(combined,node_logits,alpha,global_logit,graph)
        out.update(input_profile='source_scope_entry_v5',residual_architecture=ARCHITECTURE,
          structured_axis_nodes=len(axes),structured_member_observations=graph.projection_stats['member_observation_count'],
          fixed_member_risk_rules=False,readout_training_steps=self.readout_training_steps,
          entry_readout_trained=self.readout_training_steps>0,original_byte_evidence_preserved=True)
        return out
