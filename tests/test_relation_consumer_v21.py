from pathlib import Path
import sys,copy
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research/website_hybrid_plan_execution_v1/relation_consumer_v21'))
from relations import build,legacy
from model import MethodFieldModel
from app.audit_entry_property_overlay import build_entry_graph
from app.audit_entry_property_model import EntryPropertyRelationsLogicModel,validate_property_graph
SRC='class Box{constructor(x){this.state=x;}put(unused,next){this.state=next;}read(){return this.state.value;}}const fixed={value:"neutral"};const a=new Box(fixed);a.put(fixed,fixed);a.read();'

def test_original_graph_preserved():
 old=build_entry_graph({'input.js':SRC});new=legacy(build({'input.js':SRC}))
 assert old.texts==new.texts and old.edges==new.edges and old.pointers==new.pointers
 assert old.projection_stats==new.projection_stats

def test_old_model_rejects_new_abi():
 import pytest
 with pytest.raises(ValueError):validate_property_graph(build({'input.js':SRC}))

def test_out_of_range_field_coordinate_rejected():
 import pytest
 g=build({'input.js':SRC});g.projection_stats['method_field_overlay']['call_field_writes'][0]['actual_occurrence']=999999
 with pytest.raises(ValueError):legacy(g)

def test_fake_runtime_identity_rejected():
 import pytest
 g=build({'input.js':SRC});g.projection_stats['method_field_overlay']['complete_runtime_resolution']=True
 with pytest.raises(ValueError):legacy(g)


def test_real_forward_ablation_hooks_and_parent_tensors():
 torch.set_num_threads(2)
 ckpt=Path(__file__).resolve().parents[1]/'research/website_hybrid_plan_execution_v1/input_provenance_v19/B_balanced_candidate/candidate.pt'
 saved=torch.load(ckpt,map_location='cpu',weights_only=True);cfg=dict(saved['config']);cfg.pop('version',None)
 torch.manual_seed(31945);model=MethodFieldModel(**cfg).eval();missing,extra=model.load_state_dict(saved['state_dict'],strict=False)
 assert not extra and all(x.startswith('method_') for x in missing)
 assert all(torch.equal(v,model.state_dict()[k]) for k,v in saved['state_dict'].items())
 from app.audit_entry_occurrence_model import model_projection
 g=model_projection(build({'input.js':SRC}));counts=[];hook=model.method_norm.register_forward_hook(lambda *args:counts.append(1))
 with torch.inference_mode():
  full=model(g,mode='full');ablated=model(g,mode='no_new_relations')
 hook.remove();assert len(counts)==4
 assert torch.isfinite(full['logic_logit']) and torch.isfinite(ablated['logic_logit'])
 assert not torch.equal(full['method_delta'],ablated['method_delta'])
 assert all(torch.equal(v,model.state_dict()[k]) for k,v in saved['state_dict'].items())
