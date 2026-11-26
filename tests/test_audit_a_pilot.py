"""Audit a real bounded GPU pilot, not a capability promotion test."""
from pathlib import Path
import hashlib,json,ast
import pytest
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'research/website_hybrid_a_pilot_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def test_exact_extracted_model_and_tied_weights():
 r=json.loads((D/'extraction_report.json').read_text())
 assert r['status']=='passed_exact_extraction' and r['actual_CPU_forwards']==2 and r['slot_and_lm_bitwise_equal']
 assert r['embedding_lm_parameter_tied']
 for file,names in [('app/pg295_causal_moe.py',{'CausalMoEConfig','MoEFeedForward','CausalMoEBlock','CausalMoELanguageModel'}),('scripts/run_pg375_composed_rule_ir_candidate.py',{'ComposedRuleIRModel'})]:
  original={n.name:ast.dump(n,include_attributes=False) for n in ast.parse((ROOT/file).read_text()).body if isinstance(n,ast.ClassDef) and n.name in names}
  copied={n.name:ast.dump(n,include_attributes=False) for n in ast.parse((D/'package/model.py').read_text()).body if isinstance(n,ast.ClassDef) and n.name in names}
  assert original==copied

def test_export_has_no_heldout_or_sidecars():
 d=json.loads((D/'package/pilot_train.json').read_text())
 assert d['train_rows']==30 and d['heldout_rows_exported']==0 and d['policy_only']
 assert d['capability_training_allowed'] is False
 for r in d['examples']:
  assert set(r)=={'context_tokens','target_tokens','target_values'}
  assert r['target_values']['safe_to_send']=='false'

def test_real_completed_gpu_training_and_receipts():
 r=json.loads((D/'pilot_report.json').read_text())
 assert r['status']=='completed_gpu0_policy_diagnostic'
 assert r['steps_completed']==r['steps_planned']==90 and r['actual_root_forwards']==210
 assert r['unique_training_rows']==30 and r['heldout_seen']==0
 assert r['CUDA_VISIBLE_DEVICES']=='0' and r['device']=='cuda:0'
 assert len(r['history'])==90 and all(h['grad_norm']>0 for h in r['history'])
 assert set(h['train_index'] for h in r['history'])==set(range(30))
 assert all(c['free_MiB']>=20000 and c['utilization']<=10 for c in r['GPU0_prechecks'])
 assert r['parent_unchanged'] and r['changed_tensors']>0 and r['promotion_allowed'] is False and r['runtime_selected'] is False
 assert r['candidate_sha256']==sha(D/'candidate.pt')
 assert r['train_script_sha256']==sha(D/'package/train.py') and r['model_source_sha256']==sha(D/'package/model.py')
 assert r['max_cuda_reserved_bytes']<=.18*80*1024**3
 assert r['holdout_entropy_gate']=='not_evaluated'

def test_recorded_forwards_are_not_promoted_findings():
 r=json.loads((D/'pilot_report.json').read_text())
 assert len(r['before']['rows'])==len(r['after']['rows'])==30
 assert r['capability_training_allowed'] is False and r['holdout_entropy_gate']=='not_evaluated'
 assert r['after']['ASK_denominator']==26
