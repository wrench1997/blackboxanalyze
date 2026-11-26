"""Canonical post-probe coordinates; observations, not oracle labels or gold."""
from copy import deepcopy
from .audit_web_observation import encode_successor
from .audit_abstract_planner import project_probe_feedback

EFFECTS=('matching_dialog_observed','dialog_not_observed','unexpected_dialog_observed')

def feedback_record(record,observation,parent,*,action_count,max_actions):
    if encode_successor(record['observations'],record['core_axes'])!=record:
        raise ValueError('noncanonical_feedback_parent')
    if (type(action_count) is not int or type(max_actions) is not int or
        not 1<=action_count<=max_actions<=500):raise ValueError('invalid_feedback_budget')
    feedback=project_probe_feedback(observation,parent)
    if not observation['submitted'] or not observation['fresh_browser_context']:
        raise ValueError('feedback_requires_submitted_fresh_observation')
    obs=deepcopy(record['observations']);core=deepcopy(record['core_axes'])
    obs['failure_feedback']={'failure_class':feedback['effect_observation'],
        'failure_stage':'dom_form_submit','previous_action':'dom_form_submit',
        'blocked_reason_class':feedback['transport_feedback']}
    obs['belief_and_replay']={'history_action':'prior_action_recorded','history_length':action_count,
        'step_budget':max_actions-action_count,'process_step':'failure' if feedback['effect_observation']=='dialog_not_observed' else 'replay',
        'observation_presence':'observed','observation_delta_axis':'effect_observation',
        'belief_delta_axis':'new_committed_observation','evidence_present':True}
    def measured(value,proof):return {'state':'observed','value':str(value),'provenance':proof}
    core['history_action']=measured('prior_action_recorded','committed_action_ledger')
    core['belief_state']=measured('ledger_observation_updated','committed_effect_observation_not_calibrated_probability')
    core['step_budget']=measured(max_actions-action_count,'committed_task_budget')
    return encode_successor(obs,core)

def declared_feedback_inventory():
    """Spec-driven supported process vocabulary, never sampled heldout fitting."""
    from .audit_policy_supervision import AXES
    # This is a grammar probe, not a synthetic claim that page facts were
    # measured. Keep every baseline axis explicitly unknown; feedback then
    # contributes only its newly committed observations.
    core={axis:{'state':'unknown','value':'unknown','provenance':'coordinate_declaration'} for axis in AXES}
    neutral=encode_successor({},core)
    parent={'plan':{'action':'ASSEMBLE','rule_ir':None}}
    tokens=set(neutral['context_tokens'])
    from .audit_collector_coordinates import declared_collector_inventory
    declared_tokens,_=declared_collector_inventory()
    tokens.update(declared_tokens)
    tokens.update(f'chunk_digest=b{i:02x}' for i in range(256))
    # The task API declares a bounded action budget1..500. All values, not just
    # today's measured budget39, are reserved before collecting feedback inputs.
    for count in range(1,501):
        for effect in EFFECTS:
            observation={'submitted':True,'dialog_count':0 if effect=='dialog_not_observed' else 1,
                'expected_dialog_matches':1 if effect=='matching_dialog_observed' else 0,
                'blocked_requests':0,'result_text_is_canary':effect=='dialog_not_observed',
                'fresh_browser_context':True}
            encoded=feedback_record(neutral,observation,parent,action_count=count,max_actions=500)
            tokens.update(encoded['context_tokens'])
            observation['blocked_requests']=1
            tokens.update(feedback_record(neutral,observation,parent,action_count=count,max_actions=500)['context_tokens'])
    return sorted(tokens),{'basis':'feedback projection contract; task max_actions1..500',
        'effects':list(EFFECTS),'sample_rows_fit':0,'oracle_labels_used':False,
        'numeric_calibrated_prior_inferred':False,'reserved_budget_range':[0,499]}
