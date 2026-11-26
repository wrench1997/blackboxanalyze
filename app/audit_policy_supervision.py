"""Versioned policy SFT: model advice only, never effect labels or send grants."""
from copy import deepcopy
from .audit_runtime_contract import digest
from .audit_web_observation import SUCCESSOR_INPUT_SCHEMA,encode_successor

AXES=tuple(sorted(('method','surface_context','surface_family','parameter_role','encoding_observed','filter_class','filter_state','surface_syntax_observed','surface_shape_observed','response_shape_observed','history_action','belief_state','step_budget')))
SLOTS=('question','ask_reason','next_action','repair_action','transport_ref','field_role_ref','encoding_ref','syntax_category_ref','probe_variant_ref','safe_to_send','payload_shape_ref','oracle_ref','negative_control_presence_ref')
SCHEMA='bba-A-closed-frontend-policy-sft-v1'
# These are declared policy coordinates, not fit from evaluation answers.
DECLARED={
 'question':['none','ask_observation'],
 'ask_reason':['none','unsupported_surface',*['missing_'+axis for axis in AXES]],
 'next_action':['assemble_rule_ir','ask','abstain'],
 'repair_action':['none'], 'transport_ref':['unknown','dom_form'],
 'field_role_ref':['unknown','dom_input'],
 'encoding_ref':['unknown','no_frontend_encoding_call'],
 'syntax_category_ref':['unknown','expression_node'],
 'probe_variant_ref':['unsupported_abstain','readonly_dom_dialog'],
 'safe_to_send':['false'], 'payload_shape_ref':['unknown'],
 'oracle_ref':['unknown','typed_effect'], 'negative_control_presence_ref':['unknown']}

def policy_targets(record):
    if record.get('schema')!=SUCCESSOR_INPUT_SCHEMA:
        raise ValueError(f"stale_policy_input_contract:{record.get('schema','missing')}")
    if encode_successor(record['observations'],record['core_axes'])!=record:
        raise ValueError('noncanonical_policy_input')
    core=record['core_axes'];missing=record['core_missing_axes']
    values={s:'unknown' for s in SLOTS}
    values.update(question='none',ask_reason='none',next_action='abstain',repair_action='none',
                  probe_variant_ref='unsupported_abstain',safe_to_send='false')
    budget=core['step_budget']
    if budget['state']=='observed' and budget['value']=='0':pass
    elif missing:
        values.update(question='ask_observation',ask_reason='missing_'+sorted(missing)[0],next_action='ask')
    else:
        obs=record['observations']
        # This lane is DOM submit, not the GET used to serve the document.
        compatible=(core['method']['value']=='get' and core['parameter_role']['value']=='dom_input'
            and core['surface_shape_observed']['value']=='form_document'
            and core['encoding_observed']['value']=='no_frontend_encoding_call'
            and core['filter_class']['value']=='none_in_closed_frontend_source'
            and core['filter_state']['value']=='no_frontend_filter_declared'
            and core['belief_state']['value']=='ledger_no_belief_updates'
            and obs['navigation'].get('form_count')==1
            and obs['javascript_surface'].get('event_handler_count',0)>0)
        if compatible:
            values.update(next_action='assemble_rule_ir',transport_ref='dom_form',field_role_ref='dom_input',
                encoding_ref='no_frontend_encoding_call',syntax_category_ref='expression_node',
                probe_variant_ref='readonly_dom_dialog',oracle_ref='typed_effect')
        else:values['ask_reason']='unsupported_surface'
    assert all(values[s] in DECLARED[s] for s in SLOTS)
    return values

def make_rows(record,sidecar):
    """Deterministic missing-axis interventions, NOT new target executions."""
    rows=[]
    variants=[('measured_complete',None),*[(f'missing_{a}',a) for a in AXES],('budget_exhausted','budget')]
    for kind,axis in variants:
        core=deepcopy(record['core_axes']);obs=deepcopy(record['observations'])
        if axis=='budget':
            core['step_budget']={'state':'observed','value':'0','provenance':'synthetic_budget_intervention'}
            obs['belief_and_replay']['step_budget']=0
        elif axis:
            core[axis]={'state':'not_observed','value':'not_observed','provenance':'synthetic_field_ablation'}
        encoded=encode_successor(obs,core);targets=policy_targets(encoded)
        tokens=['[TARGET_BOS]',*[s+'='+targets[s] for s in SLOTS],'[TARGET_EOS]']
        rows.append({'split':'train','derivation':kind,'input':encoded,'context_tokens':encoded['context_tokens'],
            'target_tokens':tokens,'target_values':targets,'source_sidecar':deepcopy(sidecar),
            'policy_sft_eligible':True,'vulnerability_capability_training_eligible':False,
            'fresh_execution_of_derivation':False,'model_authorized_probe':False,
            'input_sha256':digest(encoded['context_tokens']),'target_sha256':digest(tokens)})
    return rows

def model_rows(dataset):
    """Revalidate canonical inputs/targets; emit only tokens and slot labels."""
    if dataset.get('schema')!=SCHEMA or dataset.get('heldout_rows_used')!=0:
        raise ValueError('policy_dataset_contract')
    if dataset.get('artifact_sha256')!=digest({k:v for k,v in dataset.items() if k!='artifact_sha256'}):
        raise ValueError('policy_dataset_hash')
    result=[]
    for row in dataset['rows']:
        expected=policy_targets(row['input'])
        tokens=['[TARGET_BOS]',*[s+'='+expected[s] for s in SLOTS],'[TARGET_EOS]']
        if (row['split']!='train' or row['policy_sft_eligible'] is not True or
            row['vulnerability_capability_training_eligible'] is not False or row['model_authorized_probe'] is not False or
            row['target_values']!=expected or row['target_tokens']!=tokens or
            row['context_tokens']!=row['input']['context_tokens'] or row['input_sha256']!=digest(row['context_tokens']) or
            row['target_sha256']!=digest(tokens)):
            raise ValueError('policy_row_contract')
        result.append({'context_tokens':row['context_tokens'],'target_tokens':tokens,'target_values':expected})
    return result


def load_frozen_train(path):
    """Source/split/parent evidence is checked independently of dataset hashes."""
    import json
    from pathlib import Path
    from scripts.build_hybrid_a_policy_supervision import build_dataset
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if data!=build_dataset():
        raise ValueError('frozen_policy_source_binding_mismatch')
    return model_rows(data)
