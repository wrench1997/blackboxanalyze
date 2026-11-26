"""Isolated learned v7 property relation residual; no static API risk mapping."""
import copy
import torch
from torch import nn
from .audit_entry_occurrence_model import EntryOccurrenceRelationsLogicModel, validate_overlay, AST_TYPES, TRAINABLE_PREFIXES as OLD_TRAINABLE
from .audit_entry_property_overlay import PROFILE, RELATIONS
from .audit_entry_binding_overlay import RELATIONS as OLD_RELATIONS

ARCHITECTURE='entry_anonymous_property_relations_v13'
TRAINABLE_PREFIXES=OLD_TRAINABLE+('property_',)
ROLES=('empty','selector_candidate','definition_candidate','shorthand_candidate','write_value_candidate')
STATES=('empty','local_value_candidate','unbound_callee','alias_cycle','mutable_or_ambiguous_callee',
        'before_initialization','callee_value_unknown','mutable_callee_unknown','candidate_depth_exceeded',
        'missing_callee','non_callable_return_unknown','argument_shape_unknown','ambiguous_return_unknown',
        'dynamic_callee_unknown','inherited_dispatch_unknown','local_class_constructor_candidate',
        'implicit_or_ambiguous_constructor_unknown','nonclass_constructor_unknown','non_callable_callee_unknown')

def legacy_view(graph):
    view=copy.copy(graph)
    view.projection_stats=dict(graph.projection_stats,entry_profile='source_scope_entry_v6')
    return view

def validate_property_graph(graph):
    s=graph.projection_stats
    if s.get('entry_profile')!=PROFILE or s.get('property_value_constructor_axis_encoded') is not True:
        raise ValueError('property_input_version_mismatch')
    if s.get('property_value_constructor_model_trained') is not False:
        raise ValueError('property_source_training_claim_forbidden')
    old=validate_overlay(legacy_view(graph))
    o=s.get('property_value_constructor_overlay')
    required={'ontology','relations','properties','constructors','calls','edges','symbol_count',
              'property_equality_is_receiver_identity','runtime_execution_proved','complete_call_resolution','trained'}
    if not isinstance(o,dict) or set(o)!=required or o['ontology']!='anonymous_property_value_constructor_v1' or o['relations']!=list(RELATIONS):
        raise ValueError('property_ontology_mismatch')
    if any(o[k] is not False for k in ['property_equality_is_receiver_identity','runtime_execution_proved','complete_call_resolution','trained']):
        raise ValueError('property_proof_claim_forbidden')
    n=len(old['nodes'])
    if any(not isinstance(o[k],list) for k in ['properties','constructors','calls','edges']):
        raise ValueError('property_ledger_missing')
    if type(o['symbol_count']) is not int or not 0<=o['symbol_count']<=len(o['properties'])<=n:
        raise ValueError('property_symbol_capacity_invalid')
    def index(i,nullable=False):
        return i is None and nullable or type(i) is int and 0<=i<n
    seen=set();slots=set()
    for p in o['properties']:
        if set(p)!={'occurrence','symbol_slot','key_state','role','owner_occurrence','value_occurrence','receiver_identity','runtime_execution'}:
            raise ValueError('property_record_invalid')
        if not index(p['occurrence']) or p['occurrence'] in seen or p['role'] not in ROLES[1:]:
            raise ValueError('property_record_invalid')
        seen.add(p['occurrence'])
        if not index(p['owner_occurrence'],True) or not index(p['value_occurrence'],True):
            raise ValueError('property_owner_invalid')
        if p['key_state']=='named_symbol_candidate':
            if type(p['symbol_slot']) is not int or not 0<=p['symbol_slot']<o['symbol_count']:
                raise ValueError('property_symbol_invalid')
            slots.add(p['symbol_slot'])
        elif p['key_state']!='dynamic_or_private_unknown' or p['symbol_slot'] is not None:
            raise ValueError('property_symbol_invalid')
        if p['receiver_identity']!='not_proved' or p['runtime_execution']!='not_observed':
            raise ValueError('property_identity_forbidden')
    if slots!=set(range(o['symbol_count'])):raise ValueError('property_symbol_ledger_incomplete')
    explicit={i for i,r in enumerate(old['nodes']) if r['ast_type'] in {'property_identifier','private_property_identifier','shorthand_property_identifier','computed_property_name'}}
    if not explicit<=seen:raise ValueError('property_observation_ledger_incomplete')
    for ledger,kind,candidate in [('constructors','new_expression','local_class_constructor_candidate'),('calls','call_expression','local_value_candidate')]:
        seen=set()
        for c in o[ledger]:
            if set(c)!={'occurrence','target_occurrence','state','runtime_execution','complete_resolution'}:
                raise ValueError('property_call_invalid')
            i=c['occurrence'];target=c['target_occurrence']
            if not index(i) or i in seen or old['nodes'][i]['ast_type']!=kind or c['state'] not in STATES[1:] or not index(target,True):
                raise ValueError('property_call_invalid')
            seen.add(i)
            if (target is not None)!=(c['state']==candidate):raise ValueError('property_call_candidate_mismatch')
            if target is not None and ledger=='constructors' and old['nodes'][target]['ast_type']!='method_definition':
                raise ValueError('property_constructor_target_invalid')
            if c['runtime_execution']!='not_observed' or c['complete_resolution'] is not False:
                raise ValueError('property_call_proof_forbidden')
        if seen!={i for i,r in enumerate(old['nodes']) if r['ast_type']==kind}:
            raise ValueError('property_call_ledger_incomplete')
    for edge in o['edges']:
        if len(edge)!=4 or any(type(v) is not int for v in edge) or not index(edge[0]) or not index(edge[1]) or not 0<=edge[2]<len(RELATIONS) or edge[3]<-1:
            raise ValueError('property_edge_invalid')
    if len({tuple(e) for e in o['edges']})!=len(o['edges']):raise ValueError('property_duplicate_edge')
    return o

class EntryPropertyRelationsLogicModel(EntryOccurrenceRelationsLogicModel):
    def __init__(self,**kwargs):
        super().__init__(**kwargs);d=self.d_model
        self.property_owner=nn.Linear(d,d)
        self.property_role=nn.Embedding(len(ROLES),d)
        self.property_key_state=nn.Embedding(3,d)
        self.property_call_state=nn.Embedding(len(STATES),d)
        self.property_old_relations=nn.ModuleList(nn.Linear(d,d,bias=False) for _ in OLD_RELATIONS)
        self.property_relations=nn.ModuleList(nn.Linear(d,d,bias=False) for _ in RELATIONS)
        self.property_position=nn.Embedding(18,d)
        self.property_self=nn.Linear(d,d)
        self.property_norm=nn.LayerNorm(d)
        self.property_residual=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.LayerNorm(d))

    def property_encode(self,graph,fused,*,remove_relation=None):
        o=validate_property_graph(graph);old=graph.projection_stats['source_binding_overlay']
        if remove_relation is not None and remove_relation not in RELATIONS:
            raise ValueError('property_ablation_unknown')
        rows=old['nodes'];device=fused.device
        owners=torch.tensor([r['original_owner'] if r['original_owner'] is not None else 0 for r in rows],device=device)
        present=torch.tensor([r['original_owner'] is not None for r in rows],device=device)
        roles=[0]*len(rows);keys=[0]*len(rows);calls=[0]*len(rows)
        for p in o['properties']:
            roles[p['occurrence']]=ROLES.index(p['role']);keys[p['occurrence']]=1 if p['key_state']=='named_symbol_candidate' else 2
        for c in o['calls']+o['constructors']:calls[c['occurrence']]=STATES.index(c['state'])
        kinds=torch.tensor([AST_TYPES.index(r['ast_type']) for r in rows],device=device)
        h=self.occurrence_ast(kinds)+self.property_owner(fused[owners])*present[:,None]
        h=h+self.property_role(torch.tensor(roles,device=device))+self.property_key_state(torch.tensor(keys,device=device))+self.property_call_state(torch.tensor(calls,device=device))
        batches=[]
        for edges,relations,modules in [(old['edges'],OLD_RELATIONS,self.property_old_relations),(o['edges'],RELATIONS,self.property_relations)]:
            for relation,name in enumerate(relations):
                if relations is RELATIONS and name==remove_relation:continue
                selected=[e for e in edges if e[2]==relation]
                if selected:
                    source=torch.tensor([e[0] for e in selected],device=device);target=torch.tensor([e[1] for e in selected],device=device)
                    position=torch.tensor([0 if e[3]==-1 else e[3]+1 if e[3]<16 else 17 for e in selected],device=device)
                    batches.append((modules[relation],source,target,position))
        for _ in range(4):
            message=torch.zeros_like(h);degree=h.new_zeros((len(h),1))
            for module,source,target,position in batches:
                message.index_add_(0,target,module(h[source])+self.property_position(position))
                degree.index_add_(0,target,h.new_ones((len(target),1)))
            h=self.property_norm(h+torch.nn.functional.gelu(self.property_self(h)+message/degree.clamp_min(1)))
        result=torch.zeros_like(fused);counts=fused.new_zeros((len(fused),1))
        result.index_add_(0,owners[present],h[present]);counts.index_add_(0,owners[present],h.new_ones((int(present.sum()),1)))
        return result/counts.clamp_min(1)

    def forward(self,graph,*,diff_mask=None,family_id=0,is_vulnerable=False):
        if diff_mask is not None or is_vulnerable or family_id!=0:raise ValueError('property_no_oracle_argument')
        validate_property_graph(graph)
        return self.pool_from_features(*self.frozen_features(graph),graph)

    def pool_from_features(self,fused,node_logits,alpha,global_logit,early,graph,diff_mask=None,is_vulnerable=False):
        if diff_mask is not None or is_vulnerable:raise ValueError('property_no_oracle_argument')
        validate_property_graph(graph)
        # The legacy numerical view is only used after strict v7 admission.
        # It is not an old checkpoint accepting v7 or a missing-field fallback.
        old=legacy_view(graph)
        combined=fused+self.early_residual(early)+self.axis_residual(self.structured_encode(old,fused))+self.binding_residual(self.occurrence_encode(old,fused))
        combined=combined+.1*self.property_residual(self.property_encode(graph,fused))
        numerical=copy.copy(graph);numerical.projection_stats=dict(graph.projection_stats,entry_profile='source_scope_entry_v5')
        out=self.covered_pool_readout(combined,node_logits,alpha,global_logit,numerical)
        out.update(input_profile=PROFILE,residual_architecture=ARCHITECTURE,
                   property_relation_steps=4,property_relations_consumed=len(RELATIONS),
                   fixed_member_risk_rules=False,property_branch_training_steps=getattr(self,'property_training_steps',0),
                   property_branch_trained=getattr(self,'property_training_steps',0)>0)
        return out
