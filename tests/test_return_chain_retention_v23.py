from pathlib import Path
import sys,importlib.util,torch,copy
R=Path(__file__).resolve().parents[1];P=R/'research/website_hybrid_plan_execution_v1';S=P/'return_chain_retention_v23';sys.path.insert(0,str(P/'relation_consumer_v21'));sys.path.insert(0,str(S))
from relations import build,legacy
from chain_audit import inspect
from app.audit_entry_occurrence_model import model_projection
from app.audit_entry_property_model import EntryPropertyRelationsLogicModel

def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
new=module('v23_copy',S/'model.py');old=module('v22_copy',S/'BASELINE_model.py')

def test_source_return_gap_not_truncation():
 source='class Fresh{read(){return this.value;}}const unit=new Fresh();unit.read();';g=build({'input.js':source});r=inspect({'input.js':source},g)
 assert len(r['method_returns'])==1 and not r['method_returns'][0]['direct_return_edge_present']
 assert r['method_returns'][0]['branch_shortest_path_hops']>r['method_returns'][0]['method_branch_steps']
 assert all(x['syntax_preserved'] for x in r['member_reads'])
def test_object_return_read_inventory_and_dynamic_unknown():
 s='function create(){return {entry:input};}const r=create().entry;';r=inspect({'input.js':s},build({'input.js':s}));assert len(r['object_return_member_reads'])==1
 assert not r['object_return_member_reads'][0]['runtime_identity_proved']
 s='function create(){return {[key]:input};}const r=create()[key];';assert not inspect({'input.js':s},build({'input.js':s}))['object_return_member_reads']
def test_zero_join_preserves_exact_parent_and_joined_path_unchanged():
 torch.set_num_threads(2);saved=torch.load(P/'relation_consumer_v21/full.pt',map_location='cpu',weights_only=True);cfg=dict(saved['config']);cfg.pop('version',None)
 n=new.MethodFieldModel(**cfg).eval();o=old.MethodFieldModel(**cfg).eval();n.load_state_dict(saved['state_dict'],strict=True);o.load_state_dict(saved['state_dict'],strict=True)
 parent=EntryPropertyRelationsLogicModel(**cfg).eval();parent.load_state_dict({k:v for k,v in saved['state_dict'].items() if not k.startswith('method_')},strict=True)
 s='class Fresh{constructor(seed){this.item=seed;}read(){return this.item.value;}}const fixed={value:"neutral"};const unit=new Fresh(fixed);unit.read();';g=model_projection(build({'input.js':s}));before=copy.deepcopy(g.projection_stats);hooks=[];h=n.method_norm.register_forward_hook(lambda *a:hooks.append(1))
 with torch.inference_mode():a=n(g);b=parent(legacy(g))
 h.remove();assert torch.equal(a['logic_logit'],b['logic_logit']);assert float(a['method_delta'])==0 and a['method_steps']==0 and not a['method_residual_applied'];assert not hooks;assert a['coverage_decision']['action']=='ASK' and not a['coverage_decision']['safe_negative'];assert g.projection_stats==before
 s='class Fresh{constructor(seed){this.item=seed;}put(x){this.item=x;}read(){return this.item.value;}}const fixed={value:"neutral"};const unit=new Fresh(fixed);unit.put(fixed);unit.read();';g=model_projection(build({'input.js':s}))
 with torch.inference_mode():a=n(g);b=o(g)
 assert torch.equal(a['logic_logit'],b['logic_logit']) and a['method_residual_applied'] and a['method_steps']==2
 assert all(torch.equal(v,n.state_dict()[k]) for k,v in saved['state_dict'].items())


def test_TRAIN_support_gate_keeps_three_formal_path_and_rejects_one_two():
 import json
 m=module('support_gated_copy',S/'model_support_gated.py')
 profile=json.loads((S/'support_profile.json').read_text())
 assert profile['TEST_rows_used']==0 and not profile['oracle_labels_used'] and set(profile['arities'])==set(m.TRAINED_JOIN_ARITIES)
 for arity in [1,2,3]:
  params=','.join('p'+str(i) for i in range(arity));args=','.join('fixed' for i in range(arity));src='class Fresh{constructor(x){this.item=x;}put('+params+'){this.item=p0;}read(){return this.item.value;}}const fixed={value:"neutral"};const unit=new Fresh(fixed);unit.put('+args+');unit.read();'
  overlay=build({'input.js':src}).projection_stats['method_field_overlay']
  assert m.residual_supported(overlay)==(arity==3)

def test_supported_three_formal_numerics_and_unsupported_parent_exact():
 torch.set_num_threads(2);saved=torch.load(P/'relation_consumer_v21/full.pt',map_location='cpu',weights_only=True);cfg=dict(saved['config']);cfg.pop('version',None)
 support=module('support_numeric',S/'model_support_gated.py');n=support.MethodFieldModel(**cfg).eval();o=old.MethodFieldModel(**cfg).eval();n.load_state_dict(saved['state_dict'],strict=True);o.load_state_dict(saved['state_dict'],strict=True)
 parent=EntryPropertyRelationsLogicModel(**cfg).eval();parent.load_state_dict({k:v for k,v in saved['state_dict'].items() if not k.startswith('method_')},strict=True)
 for arity in [1,3]:
  params=','.join('p'+str(i) for i in range(arity));args=','.join('fixed' for i in range(arity));src='class Fresh{constructor(x){this.item=x;}put('+params+'){this.item=p0;}read(){return this.item.value;}}const fixed={value:"neutral"};const unit=new Fresh(fixed);unit.put('+args+');unit.read();';g=model_projection(build({'input.js':src}))
  with torch.inference_mode():a=n(g);b=o(g) if arity==3 else parent(legacy(g))
  assert torch.equal(a['logic_logit'],b['logic_logit']) and a['method_residual_applied']==(arity==3)
