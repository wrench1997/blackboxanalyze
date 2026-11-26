"""Isolated learned complete-AST/binding residual; no fixed source/sink rules."""
import copy
import torch
from torch import nn
from .logic_region_projection import GRAMMAR
from .audit_entry_structured_model import EntryStructuredAxesLogicModel
from .audit_entry_binding_overlay import RELATIONS
from .audit_entry_graph_v6 import PROFILE
from .audit_entry_receiver_model import COVERAGE_MASS

ARCHITECTURE='entry_source_occurrence_relations_v10'
AST_TYPES=tuple(dict.fromkeys(GRAMMAR.node_kind_for_id(i) for i in range(GRAMMAR.node_kind_count)))
MEMBER_AXES=('public_member','member_role','access_style','operation','receiver_shape','optional_access')
CALL_STATES=('not_call','missing_callee','inline_candidate','dynamic_receiver_unknown','unbound_callee','mutable_or_ambiguous_callee','alias_cycle','local_function_candidate','callee_value_unknown','mutable_callee_unknown','before_initialization','argument_shape_unknown')
TRAINABLE_PREFIXES=('axis_embeddings.','axis_gru.','axis_anchor.','axis_residual.',
 'occurrence_','binding_residual.','entry_condition.','entry_attention.','entry_hazard.')


def model_projection(graph):
    """Separate source-offset audit records from learned model input."""
    projected=copy.copy(graph)
    projected.projection_stats=copy.deepcopy(graph.projection_stats)
    projected.projection_stats.pop('source_binding_spans_audit',None)
    projected.pointers=[{'ast_type':p['ast_type']} for p in graph.pointers]
    projected.source_hashes={}
    return projected


def validate_overlay(graph):
    s=graph.projection_stats
    if s.get('entry_profile')!=PROFILE or not s.get('source_occurrence_binding_axis_encoded'):
        raise ValueError('occurrence_input_version_mismatch')
    if 'source_binding_spans_audit' in s or graph.source_hashes or any(set(p)!={'ast_type'} for p in graph.pointers):
        raise ValueError('occurrence_audit_data_in_model_context')
    o=s.get('source_binding_overlay')
    if not isinstance(o,dict) or o.get('ontology')!='source_occurrence_binding_v1' or o.get('relations')!=list(RELATIONS):
        raise ValueError('occurrence_ontology_mismatch')
    if o.get('runtime_execution_proved') is not False or o.get('complete_call_resolution') is not False:
        raise ValueError('occurrence_runtime_proof_forbidden')
    rows=o.get('nodes');edges=o.get('edges');calls=o.get('calls');n=s['original_node_count']
    if not isinstance(rows,list) or not 1<=len(rows)<=16384 or not isinstance(edges,list) or not isinstance(calls,list):
        raise ValueError('occurrence_capacity_or_ledger_invalid')
    for i,row in enumerate(rows):
        allowed={'occurrence_id','ast_type','original_owner','binding_slot','binding_evidence','receiver_identity','runtime_execution','member_coordinate'}
        if set(row)-allowed or row['occurrence_id']!=i or row['ast_type'] not in AST_TYPES:
            raise ValueError('occurrence_node_invalid')
        owner=row['original_owner'];slot=row['binding_slot']
        if owner is not None and (type(owner)!=int or not 0<=owner<n):raise ValueError('occurrence_owner_invalid')
        if slot is not None and (type(slot)!=int or slot<0):raise ValueError('occurrence_binding_slot_invalid')
        if row['receiver_identity']!='not_proved' or row['runtime_execution']!='not_observed':raise ValueError('occurrence_identity_forbidden')
        if row['binding_evidence'] not in {'lexical_candidate','not_observed'}:raise ValueError('occurrence_binding_invalid')
        member=row.get('member_coordinate')
        if member is not None:
            from .audit_entry_structured_model import AXES
            if set(member)!=set(MEMBER_AXES)|{'receiver_identity','source_effect'}:raise ValueError('occurrence_member_invalid')
            if member['receiver_identity']!='not_proved' or member['source_effect']!='not_proved':raise ValueError('occurrence_member_identity_forbidden')
            if any(member[a] not in AXES[a][1:] for a in MEMBER_AXES):raise ValueError('occurrence_member_value_invalid')
    for edge in edges:
        if len(edge)!=4 or any(type(v)!=int for v in edge) or not (0<=edge[0]<len(rows) and 0<=edge[1]<len(rows) and 0<=edge[2]<len(RELATIONS) and edge[3]>=-1):
            raise ValueError('occurrence_edge_invalid')
    seen_calls=set()
    for call in calls:
        if set(call)!={'call_occurrence','target_occurrence','binding','runtime_execution','complete_resolution'}:raise ValueError('occurrence_call_invalid')
        if type(call['call_occurrence'])!=int or not 0<=call['call_occurrence']<len(rows):raise ValueError('occurrence_call_invalid')
        if call['call_occurrence'] in seen_calls or rows[call['call_occurrence']]['ast_type']!='call_expression' or call['binding'] not in CALL_STATES[1:]:raise ValueError('occurrence_call_invalid')
        seen_calls.add(call['call_occurrence'])
        target=call['target_occurrence']
        if target is not None and (type(target)!=int or not 0<=target<len(rows)):raise ValueError('occurrence_call_invalid')
        if call['runtime_execution']!='not_observed' or call['complete_resolution'] is not False:raise ValueError('occurrence_call_proof_forbidden')
    if seen_calls!={i for i,r in enumerate(rows) if r['ast_type']=='call_expression'}:raise ValueError('occurrence_missing_call_observation')
    return o


class EntryOccurrenceRelationsLogicModel(EntryStructuredAxesLogicModel):
    def __init__(self,**kwargs):
        super().__init__(**kwargs);d=self.d_model
        self.occurrence_ast=nn.Embedding(len(AST_TYPES),d)
        self.occurrence_member=nn.Linear(16,d)
        self.occurrence_owner=nn.Linear(d,d)
        self.occurrence_presence=nn.Embedding(2,d)
        self.occurrence_binding_presence=nn.Embedding(2,d)
        self.occurrence_call_state=nn.Embedding(len(CALL_STATES),d)
        self.occurrence_self=nn.Linear(d,d)
        self.occurrence_relations=nn.ModuleList(nn.Linear(d,d,bias=False) for _ in RELATIONS)
        self.occurrence_slot=nn.Embedding(18,d) # missing,0..15,overflow; never clip away an edge
        self.occurrence_norm=nn.LayerNorm(d)
        self.binding_residual=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.LayerNorm(d))

    def occurrence_encode(self,graph,fused,*,remove_relations=False):
        o=validate_overlay(graph);rows=o['nodes'];device=fused.device
        kinds=torch.tensor([AST_TYPES.index(r['ast_type']) for r in rows],device=device)
        owners=torch.tensor([r['original_owner'] if r['original_owner'] is not None else 0 for r in rows],device=device)
        present=torch.tensor([r['original_owner'] is not None for r in rows],device=device)
        from .audit_entry_structured_model import AXES
        values=sum(self.axis_embeddings[a](torch.tensor([AXES[a].index(r['member_coordinate'][a]) if r.get('member_coordinate') is not None else 0 for r in rows],device=device)) for a in MEMBER_AXES)
        bindings=torch.tensor([r['binding_evidence']=='lexical_candidate' for r in rows],device=device).long()
        call_states=[0 for r in rows]
        for call in o['calls']:call_states[call['call_occurrence']]=CALL_STATES.index(call['binding'])
        call_states=torch.tensor(call_states,device=device)
        h=self.occurrence_ast(kinds)+self.occurrence_member(values)+self.occurrence_owner(fused[owners])*present[:,None]+self.occurrence_presence(present.long())+self.occurrence_binding_presence(bindings)+self.occurrence_call_state(call_states)
        # Four learned relation steps; no taint mask, sink list or static signs.
        edges=o['edges'] if not remove_relations else []
        relation_batches=[]
        for relation in range(len(RELATIONS)):
            selected=[e for e in edges if e[2]==relation]
            if selected:
                source=torch.tensor([e[0] for e in selected],device=device);target=torch.tensor([e[1] for e in selected],device=device)
                slots=torch.tensor([0 if e[3]==-1 else e[3]+1 if e[3]<16 else 17 for e in selected],device=device)
                relation_batches.append((relation,source,target,slots))
        for _ in range(4):
            message=torch.zeros_like(h);degree=h.new_zeros((len(h),1))
            for relation,source,target,slots in relation_batches:
                message.index_add_(0,target,self.occurrence_relations[relation](h[source])+self.occurrence_slot(slots))
                degree.index_add_(0,target,h.new_ones((len(target),1)))
            h=self.occurrence_norm(h+torch.nn.functional.gelu(self.occurrence_self(h)+message/degree.clamp_min(1)))
        result=fused.new_zeros(fused.shape);count=fused.new_zeros((len(fused),1))
        indices=owners[present]
        result.index_add_(0,indices,h[present]);count.index_add_(0,indices,fused.new_ones((len(indices),1)))
        return result/count.clamp_min(1)

    def forward(self,graph,*,diff_mask=None,family_id=0,is_vulnerable=False):
        if diff_mask is not None or is_vulnerable:raise ValueError('occurrence_no_oracle_argument')
        validate_overlay(graph)
        return super().forward(graph,family_id=family_id)

    def pool_from_features(self,fused,node_logits,alpha,global_logit,early,graph,diff_mask=None,is_vulnerable=False):
        if diff_mask is not None or is_vulnerable:raise ValueError('occurrence_no_oracle_argument')
        validate_overlay(graph)
        combined=fused+self.early_residual(early)+self.axis_residual(self.structured_encode(graph,fused))+self.binding_residual(self.occurrence_encode(graph,fused))
        # The inherited numerical readout is unchanged. Its old ABI check is
        # adapted only after the actual v6 contract was validated, never as a
        # missing-field fallback or a claim that old checkpoints support v6.
        numerical_graph=copy.copy(graph);numerical_graph.projection_stats=dict(graph.projection_stats,entry_profile='source_scope_entry_v5')
        out=self.covered_pool_readout(combined,node_logits,alpha,global_logit,numerical_graph)
        out.update(input_profile=PROFILE,residual_architecture=ARCHITECTURE,source_occurrences=len(graph.projection_stats['source_binding_overlay']['nodes']),binding_relation_steps=4,
                   original_byte_evidence_preserved=True,fixed_member_risk_rules=False,readout_training_steps=self.readout_training_steps,entry_readout_trained=self.readout_training_steps>0)
        return out
