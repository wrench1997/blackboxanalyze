"""Closed-cohort evidence audit and train-only model B loader.
Offline hashes bind saved evidence, not cross-process HMAC authentication.
"""
from pathlib import Path
import json
from .audit_runtime_contract import digest
from .audit_repair_sources import protocol,case_source
from .anonymous_logic_projection import build_logic_graph
from .audit_model_worker import PINS

def _require(value,reason):
 if not value:raise ValueError(reason)

def _hashed(value,key):
 _require(value.get(key)==digest({k:v for k,v in value.items() if k!=key}),'artifact_hash_mismatch')

def audit_dataset(directory):
 directory=Path(directory)
 read=lambda n:json.loads((directory/n).read_text(encoding='utf-8'))
 p=read('source_protocol.json');_require(p==protocol(),'source_protocol_mismatch')
 r=read('collection_report.json');_hashed(r,'report_sha256')
 _require(r['status']=='completed_evaluation_only' and r['temporary_targets_absent'],'collection_incomplete')
 _require(r['protocol_sha256']==digest(p),'protocol_hash_mismatch')
 _require(r['counts']['fresh_targets']==28 and r['counts']['real_model_forwards']==56,'collection_denominator')
 _require(len(r['runs'])==28 and len(r['suites'])==4,'suite_denominator')
 all_sessions=set();all_containers=set();all_nonces=set();forward_counts={'A':set(),'B':set()}
 for group in p['groups']:
  rows=[x for x in r['runs'] if x['implementation_group']==group]
  suite=r['suites'][group];_require(suite['effect_gate']=='passed','oracle_effect_gate')
  for lane,count in [('candidate',2),('reference',2),('negative',2),('ASK',1)]:
   runs=[x for x in rows if x['lane']==lane];_require(len(runs)==count,'role_denominator')
   expected='matched_negative' if lane=='negative' else 'not_evaluated' if lane=='ASK' else 'confirmed_positive'
   _require(suite[lane]['status']==expected,'oracle_label_mismatch')
   bodies=[x['execution_receipt']['body'] for x in runs]
   _require(suite[lane]['evidence_sha256']==[digest(b) for b in bodies],'oracle_evidence_hash_mismatch')
   for run,b in zip(runs,bodies):
    expected_ref=group+(':text' if lane=='negative' else ':markup')
    _require(run['case_ref']==expected_ref and run['split']==p['groups'][group],'run_split_binding')
    a=b['target_attestation'];o=b['observation'];source=case_source(run['case_ref'])
    import hashlib
    source_hash=hashlib.sha256(source.encode()).hexdigest()
    _require(a['source_sha256']==source_hash==o['browser_source_sha256'],'source_hash_mismatch')
    _require(a['network']=='none' and a['readonly_root'] and a['mounts']==[],'isolation_attestation')
    _require(b['session_id'] not in all_sessions and a['container_id'] not in all_containers,'fresh_session_reuse')
    all_sessions.add(b['session_id']);all_containers.add(a['container_id'])
    _require(o['fresh_browser_context'] and o['baseline']['result_empty'] and o['baseline']['dialogs']==0 and o['blocked_requests']==0,'fresh_observation_missing')
    _require(o['transport_method']=='GET','transport_contract')
    _require(o['submitted']==(lane!='ASK'),'ASK_sent_probe')
    if lane=='negative':_require(o['dialog_count']==0 and o['result_text_is_canary'],'negative_effect_mismatch')
    elif lane!='ASK':_require(o['dialog_count']==1 and o['expected_dialog_matches']==1,'positive_effect_mismatch')
    _require(len(run['receipts'])==2 and all(x['forward_count']==1 for x in run['receipts']),'actual_forward_contract')
    _require({x['slot'] for x in run['receipts']}=={'A','B'},'dual_model_identity')
    # One request nonce is shared by the two forwards, never by another case.
    nonce=run['receipts'][0]['request_nonce']
    _require(nonce not in all_nonces and all(x['request_nonce']==nonce for x in run['receipts']),'forward_nonce_reuse')
    all_nonces.add(nonce)
    for receipt in run['receipts']:
     _require(receipt['checkpoint_sha256']==PINS[receipt['slot']][2] and receipt['source_sha256']==source_hash,'forward_checkpoint_or_source')
     forward_counts[receipt['slot']].add(receipt['cumulative_forward_count'])
 _require(all(counts==set(range(1,29)) for counts in forward_counts.values()),'cumulative_forward_denominator')
 datasets={}
 source_cases={x['case_ref']:x for x in p['cases']}
 for name in ['B_train.json','B_heldout.json']:
  data=read(name);_hashed(data,'artifact_sha256');_require(len(data['rows'])==data['row_count']==4,'dataset_denominator')
  ids=set()
  for row in data['rows']:
   c=source_cases[row['example_id']];_require(row['example_id'] not in ids,'duplicate_example');ids.add(row['example_id'])
   _require(row['split']==c['split'] and row['source_sha256']==c['source_sha256'],'split_or_source_mismatch')
   is_train=name=='B_train.json'
   _require((row['split']=='train')==is_train and row['B_training_eligible']==is_train,'heldout_training_leak')
   _require(not row['A_training_eligible'],'missing_A_axes_must_not_train')
   _require(row['syntax_profile']=='class_initializer_v1' and row['protocol_sha256']==digest(p),'profile_binding')
   _require(row['input_sha256']==digest(row['input']),'model_input_hash_mismatch')
   graph=build_logic_graph({'input.js':case_source(row['example_id'])},allow_unowned=True,syntax_profile='class_initializer_v1')
   _require(not graph.unmodeled_edges and not graph.guard_node_indices,'graph_contract')
   canonical={'texts':[t.decode('ascii') for t in graph.texts],'edges':[list(e) for e in graph.edges],'scopes':graph.scopes}
   _require(row['input']==canonical,'graph_input_mismatch')
   lane='candidate' if row['label']==1 else 'negative' if row['label']==0 else 'invalid'
   _require(lane!='invalid' and row['oracle']==r['suites'][row['implementation_group']][lane],'oracle_training_binding')
  datasets[name]=data
 _require(not set(x['source_sha256'] for x in datasets['B_train.json']['rows']) & set(x['source_sha256'] for x in datasets['B_heldout.json']['rows']),'source_split_overlap')
 return {'status':'passed_B_collection_only','fresh_targets':28,'actual_forwards':56,'B_train_rows':4,'B_heldout_rows':4,
  'A_train_rows':0,'training_started':False,'model_fix_verified':False,'offline_hash_audit_not_live_signature_auth':True}

def load_train(directory):
 audit_dataset(directory)
 data=json.loads((Path(directory)/'B_train.json').read_text(encoding='utf-8'))
 result=[]
 for row in data['rows']:
  graph=build_logic_graph({'input.js':case_source(row['example_id'])},allow_unowned=True,syntax_profile='class_initializer_v1')
  graph.pointers=[];graph.source_hashes={}
  result.append((graph,row['label']))
 return result
