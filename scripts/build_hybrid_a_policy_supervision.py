"""Frozen train-source observation -> policy-only SFT; never oracle verdict SFT."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.audit_policy_supervision import SCHEMA,DECLARED,make_rows,model_rows
from app.audit_runtime_contract import digest
from app.audit_web_observation import SUCCESSOR_INPUT_SCHEMA,encode_successor
from app.audit_repair_dataset import audit_dataset

def build_dataset():
    audit_dataset(ROOT/'research/website_hybrid_repair_data_v1')
    p=ROOT/'research/website_hybrid_a_axes_v1/final_replay/live_axes_report.json'
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    assert h=='03eefaaf6bca23a15961b3e479df2ae65211c39644adfcccd5119f217b962095'
    report=json.loads(p.read_text());assert report['temporary_targets_absent'] and report['fresh_targets']==2
    train=json.loads((ROOT/'research/website_hybrid_repair_data_v1/B_train.json').read_text())['rows']
    source={r['source_sha256']:r for r in train};rows=[]
    for run in report['runs']:
        capture=run['measured_capture'];body=capture['receipt']['body'];record=capture['input']
        if record.get('schema')!=SUCCESSOR_INPUT_SCHEMA:
            raise ValueError(f"stale_policy_input_contract:{record.get('schema','missing')}")
        if encode_successor(record['observations'],record['core_axes'])!=record:
            raise ValueError('noncanonical_policy_input')
        assert body['input_sha256']==digest(record['context_tokens']) and body['core_axes_sha256']==digest(record['core_axes'])
        r=source[body['source_sha256']];assert r['split']=='train'
        assert not record['core_missing_axes'] and body['observer_profile']=='closed_frontend_source_v1'
        assert body['requests_blocked']==body['page_errors']==0
        sidecar={'source_sha256':body['source_sha256'],'capture_body_sha256':digest(body),
            'capture_report_file_sha256':h,'split':'train','oracle_evidence_sha256':digest(r['oracle']),
            'oracle_answers_in_model_context':False,'offline_hash_attestation_not_current_HMAC':True,
            'scope':'reviewed_closed_frontend_only','measured_parent_fresh_session_id':body['session_id']}
        rows+=make_rows(record,sidecar)
    data={'schema':SCHEMA,'heldout_rows_used':0,'policy_contract':DECLARED,'rows':rows,
        'policy_training_only':True,'failure_repair_supervision_complete':False,
        'capability_training_allowed':False,'new_target_executions':0,'training_steps':0}
    data['artifact_sha256']=digest(data);assert len(model_rows(data))==30
    return data

def main():
    data=build_dataset()
    out=ROOT/'research/website_hybrid_a_policy_supervision_v1/policy_train.json'
    if out.exists():assert json.loads(out.read_text())==data
    else:out.write_text(json.dumps(data,indent=2),encoding='utf-8')
    reopened=json.loads(out.read_text());assert model_rows(reopened)==model_rows(data)
    print('A_POLICY_SFT_READY rows=30 measured_parents=2 ASK=26 assemble=2 budget_abstain=2 heldout=0 oracle_labels_in_context=0 new_executions=0 capability_training=false')
if __name__=='__main__':main()
