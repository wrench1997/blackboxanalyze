import copy,json,hashlib
from pathlib import Path
import pytest
from app.audit_successor_checkpoint import fit_train_vocabulary
from app.audit_runtime_contract import digest
ROOT=Path(__file__).resolve().parents[1];TX=ROOT/'research/website_hybrid_a_train_coordinates_v1'

def row(tokens=['runtime_method_value=get']):return {'split':'train','context_tokens':tokens,'input_sha256':digest(tokens),'vocabulary_fit_eligible':True}

def test_fit_uses_only_train_context_and_declaration_inventory():
 base={'[PAD]':0,'[UNK]':1,'legacy':2}
 vocabulary,contract=fit_train_vocabulary([row()],base)
 assert all(vocabulary[t]==i for t,i in base.items())
 assert contract['heldout_rows_used']==0 and not contract['policy_targets_fit']
 assert not contract['weight_training_eligibility_granted']
 from app.pg331_web_tokenizer import _ontology
 assert contract['declared_inventory_tokens']==3*sum(len(axis['fields']) for axis in _ontology()['axes'].values())
 for axis,definition in _ontology()['axes'].items():
  for field in definition['fields']:
   assert all(f'{axis}_field_{field}={state}' in vocabulary for state in ['abstract','not_observed','unknown'])
 assert 'runtime_method_value=get' in vocabulary

@pytest.mark.parametrize('split',['test','calibration','evaluation'])
def test_heldout_coordinate_rejected(split):
 r=row();r['split']=split
 with pytest.raises(ValueError,match='non_train'):fit_train_vocabulary([r],{'[PAD]':0})

def test_rehashed_raw_coordinate_and_duplicates_rejected():
 with pytest.raises(ValueError,match='raw_or_answer'):fit_train_vocabulary([row(['raw_payload=hidden'])],{'[PAD]':0})
 with pytest.raises(ValueError,match='duplicate'):fit_train_vocabulary([row(),row()],{'[PAD]':0})
 r=row();r['context_tokens']=['runtime_method_value=post']
 with pytest.raises(ValueError,match='hash_mismatch'):fit_train_vocabulary([r],{'[PAD]':0})
