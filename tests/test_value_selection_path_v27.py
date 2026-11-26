from pathlib import Path
import sys,importlib.util,copy,torch,pytest,hashlib,os,json
R=Path(__file__).resolve().parents[1];P=R/'research/website_hybrid_plan_execution_v1';S=P/'value_selection_path_v27';V=P/'relation_consumer_v21';sys.path.insert(0,str(V));sys.path.insert(0,str(S))
from new_relations import build,legacy,validate,KINDS
from relations import build as old_build
s=importlib.util.spec_from_file_location('v27_neural',S/'model.py');m24=importlib.util.module_from_spec(s);s.loader.exec_module(m24);ReturnReadModel=m24.ReturnReadModel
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



def test_verified_binding_before_write_and_prefix_routing():
 import json
 r=json.loads((S/'path_verification.json').read_text())
 assert r['parameter_inventory_and_weights_exact'] and r['new_data_rows']==0
 for c in r['records']:
  assert c['arms']['BASELINE']['actual_state_difference']==0
  assert c['arms']['MODIFIED']['actual_state_difference']>1e-6
  assert set(c['arms']['MODIFIED']['passes_before_write'])=={4}
  assert c['arms']['MODIFIED']['prefix_routing']['route_exact']
  assert c['no_new_relations_ablation_exact'] and c['source_graph_unchanged']

def test_backward_without_weight_update():
 import json
 r=json.loads((S/'gradient_verification.json').read_text())
 assert r['real_backward_completed'] and r['finite_gradients'] and r['weights_unchanged']
 assert r['optimizer_steps']==0 and not r['TEST_used']

def test_training_parent_snapshots_byte_identical_manifest(tmp_path):
 train=P/'whole_goal_value_conditioned_v33_train'
 spec=importlib.util.spec_from_file_location('v33_training_runner_test',train/'run_training.py')
 runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
 manifest=tmp_path/'training_input_manifest.json';original=b'{"fixture":"unchanged"}\n';manifest.write_bytes(original)
 before=hashlib.sha256(original).hexdigest()
 child=runner._run_child_preserving_manifest(tmp_path,[sys.executable,'-c','pass'],os.environ.copy(),tmp_path/'baseline.bin')
 observed=tmp_path/'training_input_manifest_observed.json'
 assert child['exit_code']==0
 assert hashlib.sha256(manifest.read_bytes()).hexdigest()==before
 assert observed.read_bytes()==original
 assert child['observed_manifest_sha256']==before

def test_exported_receipt_plan_hash_uses_canonical_semantic_value():
 train=P/'whole_goal_value_conditioned_v33_train'
 spec=importlib.util.spec_from_file_location('v33_receipt_export_test',train/'export_eval4_training_receipt.py')
 exporter=importlib.util.module_from_spec(spec);spec.loader.exec_module(exporter)
 plan=json.loads((train/'training_plan.json').read_text(encoding='utf-8'))
 assert exporter.canonical_sha({k:v for k,v in plan.items() if k!='plan_sha256'})==plan['plan_sha256']
 assert hashlib.sha256((train/'training_plan.json').read_bytes()).hexdigest()!=plan['plan_sha256']

def test_export_preflight_is_read_only_with_existing_outputs(capsys):
 train=P/'whole_goal_value_conditioned_v33_train'
 spec=importlib.util.spec_from_file_location('v33_receipt_export_preflight_test',train/'export_eval4_training_receipt.py')
 exporter=importlib.util.module_from_spec(spec);spec.loader.exec_module(exporter)
 plan=json.loads(exporter.PLAN.read_text(encoding='utf-8'))
 row=plan['models']['v32_train_candidate'];targets=[Path(row['checkpoint_path']),Path(row['training_receipt_path'])]
 before=[hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None for p in targets]
 assert exporter.main(['--preflight'])==0
 output=json.loads(capsys.readouterr().out)
 after=[hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None for p in targets]
 assert output['writes_performed'] is False
 assert before==after
