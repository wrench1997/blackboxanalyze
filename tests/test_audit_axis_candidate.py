from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'research/website_hybrid_a_axis_candidate_v1'
def test_real_full_decoder_training_report_not_promoted():
 r=json.loads((D/'axis_candidate_report.json').read_text())
 assert r['actual_whole_LLM_root_forwards']==60 and r['readout_training_steps']==400 and r['backbone_training_steps']==0
 assert r['parent_tensors_unchanged'] and r['code_frozen_before_launch']
 assert r['after']['full_13_slot_exact']==30 and r['after']['ASK_correct']==r['after']['reason_correct']==26
 assert r['after']['false_ASK']==r['after']['unsafe_send_advice']==0
 assert r['heldout_seen']==0 and r['fresh_oracle_gate']==r['holdout_entropy_gate']=='not_evaluated'
 assert not r['promotion_allowed'] and not r['runtime_selected']
 for n,h in r['code_sha256'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h
 assert hashlib.sha256((D/'candidate.pt').read_bytes()).hexdigest()==r['candidate_sha256']
