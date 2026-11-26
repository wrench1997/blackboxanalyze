from pathlib import Path
import json,pytest
from app.audit_candidate_compatibility import compatibility
from app.audit_web_observation import encode_successor
ROOT=Path(__file__).resolve().parents[1]
def persisted_record(index=0):
 return json.loads((ROOT/'research/website_hybrid_a_policy_supervision_v1/policy_train.json').read_text())['rows'][index]['input']
def record(index=0):
 old=persisted_record(index)
 # The stored PG331 artifact predates the current append-only tokenizer
 # coordinates. Runtime compatibility tests use a freshly canonicalized view;
 # the untouched historical artifact must still be rejected below.
 return encode_successor(old['observations'],old['core_axes'])
def vocab(r):return {t:i for i,t in enumerate(dict.fromkeys(r['context_tokens']))}
def test_exact_fit_does_not_change_tokens_or_vocabulary():
 r=record();v=vocab(r);before=dict(v);tokens=list(r['context_tokens'])
 g=compatibility(r,v,1024)
 assert g['forward_allowed'] and g['unknown_token_count']==0
 assert v==before and r['context_tokens']==tokens and not g['unknown_replacement'] and not g['truncated']
def test_oov_blocks_before_forward_no_replacement():
 r=record();v=vocab(r);v.pop(next(iter(v)));v={t:i for i,t in enumerate(v)}
 g=compatibility(r,v,1024)
 assert not g['forward_allowed'] and 'out_of_vocabulary' in g['blocked_reasons']
 assert g['unknown_token_count']>0 and not g['vocabulary_fitted']
def test_output_reserve_is_not_silently_dropped():
 r=record();g=compatibility(r,vocab(r),len(r['context_tokens']))
 assert not g['forward_allowed'] and 'reserved_output_window_exceeded' in g['blocked_reasons']
def test_missing_axes_can_be_forwarded_for_neural_ASK_if_representable():
 r=record(1)
 g=compatibility(r,vocab(r),1024)
 assert g['forward_allowed'] and g['missing_core_axes']
def test_rehashed_noncanonical_tokens_rejected():
 r=record();r['context_tokens'].append('oracle_answer=positive')
 with pytest.raises(ValueError):compatibility(r,vocab(r),1024)

def test_stale_persisted_tokenizer_artifact_is_not_accepted_as_canonical():
 old=persisted_record()
 with pytest.raises(ValueError,match='stale_candidate_input_contract:bba-whole-web-successor-input-v1'):
  compatibility(old,vocab(old),1024)

def test_previous_v2_input_is_not_accepted_after_runtime_axis_contract_change():
 old=record();old['schema']='bba-whole-web-successor-input-v2'
 with pytest.raises(ValueError,match='stale_candidate_input_contract:bba-whole-web-successor-input-v2'):
  compatibility(old,vocab(old),4096)
