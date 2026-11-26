import copy,json,shutil
from pathlib import Path
import pytest
from app.audit_repair_dataset import audit_dataset,load_train
from app.audit_runtime_contract import digest
ROOT=Path(__file__).resolve().parents[1]/'research/website_hybrid_repair_data_v1'
@pytest.fixture
def corpus(tmp_path):
 for name in ['source_protocol.json','collection_report.json','B_train.json','B_heldout.json']:
  shutil.copyfile(ROOT/name,tmp_path/name)
 return tmp_path

def change(corpus,name,mutator,key):
 p=corpus/name;v=json.loads(p.read_text());mutator(v)
 v[key]=digest({k:x for k,x in v.items() if k!=key})
 p.write_text(json.dumps(v),encoding='utf-8')

def test_live_dataset_gate_and_train_only_loading(corpus):
 r=audit_dataset(corpus)
 assert r['B_train_rows']==4 and r['B_heldout_rows']==4 and r['A_train_rows']==0
 examples=load_train(corpus)
 assert sorted(label for _,label in examples)==[0,0,1,1]
 assert all(not g.pointers and not g.source_hashes for g,_ in examples)

def test_rehashed_label_tampering_rejected(corpus):
 change(corpus,'B_train.json',lambda x:x['rows'][0].update(label=1-x['rows'][0]['label']),'artifact_sha256')
 with pytest.raises(ValueError,match='oracle_training_binding'):audit_dataset(corpus)

def test_rehashed_heldout_eligibility_rejected(corpus):
 change(corpus,'B_heldout.json',lambda x:x['rows'][0].update(B_training_eligible=True),'artifact_sha256')
 with pytest.raises(ValueError,match='heldout_training_leak'):audit_dataset(corpus)

def test_rehashed_input_tampering_rejected(corpus):
 def mutate(x):
  row=x['rows'][0];row['input']['texts'][0]+=' RAW_SOURCE';row['input_sha256']=digest(row['input'])
 change(corpus,'B_train.json',mutate,'artifact_sha256')
 with pytest.raises(ValueError,match='graph_input_mismatch'):audit_dataset(corpus)

def test_rehashed_missing_A_axes_eligibility_rejected(corpus):
 change(corpus,'B_train.json',lambda x:x['rows'][0].update(A_training_eligible=True),'artifact_sha256')
 with pytest.raises(ValueError,match='missing_A_axes'):audit_dataset(corpus)
