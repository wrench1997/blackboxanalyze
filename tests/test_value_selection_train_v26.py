from pathlib import Path
import sys,importlib.util,copy,torch,pytest
R=Path(__file__).resolve().parents[1];P=R/'research/website_hybrid_plan_execution_v1';S=P/'value_selection_train_v26';V=P/'relation_consumer_v21';sys.path.insert(0,str(V));sys.path.insert(0,str(S))
from new_relations import build,legacy,validate,KINDS
from relations import build as old_build
s=importlib.util.spec_from_file_location('v26_neural',S/'model.py');m24=importlib.util.module_from_spec(s);s.loader.exec_module(m24);ReturnReadModel=m24.ReturnReadModel
from app.audit_entry_occurrence_model import model_projection
SRC='class Fresh{constructor(seed){this.item=seed;}put(x){this.item=x;}read(){return {slot:this.item};}}const fixed={value:"neutral"};const unit=new Fresh(fixed);unit.put(fixed);function envelope(){return {payload:unit.read()};}const result=envelope().payload.slot;'
def test_original_graph_preserved():
 a=old_build({'input.js':SRC});b=legacy(build({'input.js':SRC}));assert a.texts==b.texts and a.edges==b.edges and a.projection_stats==b.projection_stats and a.pointers==b.pointers

def test_method_returns_and_object_reads_now_present():
 g=build({'input.js':SRC});o=validate(g);assert o['method_returns'];assert any(e[2]==KINDS.index('METHOD_RETURN_CALL_CANDIDATE') for e in o['edges']);assert any(r['value'] is not None for r in o['member_reads']);assert not o['complete_resolution']
@pytest.mark.parametrize('source',['function box(){return {[key]:value};}const x=box()[key];','const box={get slot(){return value;}};const x=box.slot;','let box={slot:value};const x=box.slot;','const box={slot:value};const other=box;const x=other.slot;'])
def test_ambiguous_reads_not_guessed(source):
 g=build({'input.js':source});o=validate(g);assert all(r['value'] is None for r in o['member_reads'])
def test_proof_and_coordinate_injection_rejected():
 g=build({'input.js':SRC});g.projection_stats['return_read_overlay']['runtime_identity_proved']=True
 with pytest.raises(ValueError):validate(g)
 g=build({'input.js':SRC});g.projection_stats['return_read_overlay']['edges'][0]=[999999,0,0]
 with pytest.raises(ValueError):validate(g)
def test_real_forward_zero_init_and_version_rejection():
 torch.set_num_threads(2);saved=torch.load(V/'full.pt',map_location='cpu',weights_only=True);cfg=dict(saved['config']);cfg.pop('version',None);m=ReturnReadModel(**cfg).eval();missing,extra=m.load_state_dict(saved['state_dict'],strict=False);assert not extra and all(k.startswith('chain_') for k in missing)
 assert all(torch.equal(v,m.state_dict()[k]) for k,v in saved['state_dict'].items())
 g=model_projection(build({'input.js':SRC}));hits=[];steps=[];h=m.register_forward_hook(lambda *a:hits.append(1));j=m.chain_norm.register_forward_hook(lambda *a:steps.append(1))
 with torch.inference_mode():out=m(g)
 h.remove();j.remove();assert len(hits)==1 and len(steps)==8 and float(out['chain_delta'])==0 and torch.equal(out['logic_logit'],out['parent_logit'])
 with pytest.raises(ValueError):m(model_projection(old_build({'input.js':SRC})))


def test_new_TRAIN_coverage_and_model_unchanged():
 import json,hashlib
 s=importlib.util.spec_from_file_location('v26_new_sources',S/'sources.py');src=importlib.util.module_from_spec(s);s.loader.exec_module(src)
 training=[x for x in src.GROUPS.values() if x[0]=='train']
 assert {x[2] for x in training}=={1,2,3,4}
 assert {x[3] for x in training}=={0,1,2}
 assert {x[1] for x in training}=={'dom_get','http_post_json','http_post_form'}
 assert {'hard_constant','wrong_receiver','overwritten','no_sink','dormant'}<=set(src.ROLES)
 assert (S/'model.py').read_bytes()==(P/'post_negative_learning_v25/model.py').read_bytes()
 p=json.loads((S/'protocol.json').read_text());train=[c for c in p['cases'] if c['split']=='train'];test=[c for c in p['cases'] if c['split']=='test']
 assert len(train)==32 and len(test)==16
 assert not {c['input_sha256'] for c in train}&{c['input_sha256'] for c in test}
 for c in p['cases']:assert hashlib.sha256(src.case_source(c['case_ref']).encode()).hexdigest()==c['source_sha256']
