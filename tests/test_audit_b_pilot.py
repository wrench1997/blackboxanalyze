import json,hashlib,math
from pathlib import Path
import torch
from app.audit_runtime_contract import digest
from app.audit_model_worker import PINS
ROOT=Path(__file__).resolve().parents[1];TX=ROOT/'research/website_hybrid_b_pilot_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def test_real_training_receipt_has_steps_gradients_gpu0_and_no_holdout():
 r=json.loads((TX/'pilot_report.json').read_text())
 assert r['report_sha256']==digest({k:v for k,v in r.items() if k!='report_sha256'})
 assert r['status']=='completed_gpu0_small_set_diagnostic'
 assert r['steps_completed']==60 and r['actual_root_forwards']==248
 assert r['CUDA_VISIBLE_DEVICES']=='0' and r['device']=='cuda:0'
 assert r['heldout_rows_seen']==0 and r['max_cuda_allocated_bytes']<1024**3
 assert len(r['history'])==60 and all(math.isfinite(h['BCE']) and math.isfinite(h['grad_norm_before_clip']) and h['grad_norm_before_clip']>0 for h in r['history'])
 assert r['after']['mean_BCE']<.1 and not r['promotion_allowed']

def test_original_checkpoint_preserved_and_candidate_strictly_compatible():
 assert sha(ROOT/PINS['B'][1])==PINS['B'][2]
 original=torch.load(ROOT/PINS['B'][1],map_location='cpu',weights_only=True,mmap=True)
 candidate=torch.load(TX/'candidate.pt',map_location='cpu',weights_only=True,mmap=True)
 report=json.loads((TX/'pilot_report.json').read_text())
 assert sha(TX/'candidate.pt')==report['candidate_sha256']
 assert candidate['config']==original['config'] and candidate['state_dict'].keys()==original['state_dict'].keys()
 assert all(candidate['state_dict'][k].shape==v.shape for k,v in original['state_dict'].items())
 assert sum(not torch.equal(candidate['state_dict'][k],v) for k,v in original['state_dict'].items())==report['parameters_changed']
 assert candidate['repair_metadata']['heldout_seen']==0 and candidate['repair_metadata']['candidate_only']

def test_one_shot_eval_keeps_threshold_and_reports_limited_scope():
 r=json.loads((TX/'heldout_report.json').read_text())
 assert r['report_sha256']==digest({k:v for k,v in r.items() if k!='report_sha256'})
 assert r['root_forward_counts']=={'original':10,'candidate':10}
 assert r['threshold']==.5 and not r['threshold_changed'] and r['optimizer_steps_during_eval']==0
 assert r['metrics']['new_test']['original']['FP']==1 and r['metrics']['new_test']['candidate']['FP']==0
 assert r['metrics']['consumed_G1_retention']['candidate']['FP']==0
 assert not r['promotion_allowed'] and not r['overall_model_fix_verified']
