import copy,pytest
from app.audit_feedback_input import feedback_record,declared_feedback_inventory
from app.audit_web_observation import encode_successor
from app.audit_policy_supervision import AXES
from app.audit_abstract_planner import build_model_feedback_capture
from app.audit_runtime_contract import verify_signed,digest
from app.pg331_web_tokenizer import _ontology

def initial():
 allowed=_ontology()['adapter_token_inventory']
 core={}
 for axis in AXES:
  if axis=='step_budget':value='40'
  else:value=next(v for v in allowed[f'runtime_{axis}_value'] if v not in {'unknown','not_observed'})
  core[axis]={'state':'observed','value':value,'provenance':'unit'}
 return encode_successor({},core)
def obs(positive=False):return {'submitted':True,'dialog_count':int(positive),'expected_dialog_matches':int(positive),
 'blocked_requests':0,'result_text_is_canary':not positive,'fresh_browser_context':True}
PARENT={'plan':{'action':'ASSEMBLE','rule_ir':None}}

def test_projection_updates_actual_feedback_axes_without_mutating_surface():
 record=initial();before=copy.deepcopy(record)
 n=feedback_record(record,obs(),PARENT,action_count=1,max_actions=40)
 assert record==before and n['input_sha256']!=record['input_sha256']
 assert n['core_axes']['step_budget']['value']=='39'
 assert n['core_axes']['history_action']['value']=='prior_action_recorded'
 assert n['core_axes']['belief_state']['value']=='ledger_observation_updated'
 assert 'probability' in n['core_axes']['belief_state']['provenance']
 assert not n['training_eligible'] and not n['promotion_allowed']

def test_effect_observations_are_distinct_without_oracle_labels():
 a=feedback_record(initial(),obs(),PARENT,action_count=1,max_actions=40)
 b=feedback_record(initial(),obs(True),PARENT,action_count=1,max_actions=40)
 assert a['context_tokens']!=b['context_tokens']
 assert 'confirmed_positive' not in str(a) and 'matched_negative' not in str(b)

@pytest.mark.parametrize('count,budget',[(0,40),(41,40),(True,40),(1,501)])
def test_invalid_budget_cannot_create_feedback_input(count,budget):
 with pytest.raises(ValueError,match='budget'):feedback_record(initial(),obs(),PARENT,action_count=count,max_actions=budget)

def test_inventory_declared_without_sample_fitting():
 tokens,contract=declared_feedback_inventory()
 assert contract['sample_rows_fit']==0 and not contract['oracle_labels_used']
 assert all(f'chunk_digest=b{i:02x}' in tokens for i in range(256))
 for effect in (False,True):
  record=feedback_record(initial(),obs(effect),PARENT,action_count=1,max_actions=40)
  assert set(record['context_tokens'])<=set(tokens)

