from pathlib import Path
import sys,importlib.util,copy
import pytest
R=Path(__file__).resolve().parents[1];P=R/'research/website_hybrid_plan_execution_v1';sys.path.insert(0,str(P/'relation_consumer_v21'))
from relations import build
spec=importlib.util.spec_from_file_location('v22_guard',P/'coverage_guard_v22/model.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
KNOWN='class Box{constructor(x){this.slot=x;}put(x){this.slot=x;}read(){return this.slot.value;}}const fixed={value:"neutral"};const box=new Box(fixed);box.put(fixed);box.read();'
@pytest.mark.parametrize('src',[KNOWN.replace('const box','let box'),KNOWN.replace('box.put(fixed)','box.put(...[fixed])'),KNOWN.replace('box.read()','alias.read()'),KNOWN.replace('put(x){','get put(){')])
def test_unknown_is_ASK_never_safe_negative(src):
 d=mod.coverage_decision(build({'input.js':src}));assert d['action']=='ASK' and d['reasons'];assert not d['safe_negative'] and not d['safe_to_send']
def test_no_join_is_ASK():
 assert mod.coverage_decision(build({'input.js':'const x=1;'}))['action']=='ASK'
def test_supported_is_only_review_not_permission():
 d=mod.coverage_decision(build({'input.js':KNOWN}));assert d['action']=='candidate_review';assert not d['safe_negative'] and not d['safe_to_send'] and not d['runtime_identity_proved']
def test_invalid_runtime_attestation_is_rejected():
 g=build({'input.js':KNOWN});g.projection_stats['method_field_overlay']['complete_runtime_resolution']=True
 with pytest.raises(ValueError):mod.coverage_decision(g)
