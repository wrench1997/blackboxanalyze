"""Independent closed-lab effect oracle. No model score or case-label inputs."""
from .audit_runtime_contract import digest,verify_signed
from .audit_independent_oracle import _verdict


def evaluate(replays):
    if len(replays)!=2 or any(not verify_signed(r,'adapter_execution') for r in replays):return {'status':'incomplete','reason':'untrusted_or_missing_observation'}
    bodies=[r['body'] for r in replays];obs=[b.get('observation',{}) for b in bodies]
    fields={'baseline','submitted','dialog_count','expected_dialog_matches','result_text_is_canary',
      'result_text_is_boolean_false','result_text_is_neutral_constant','result_child_count','page_error_count',
      'blocked_requests','browser_source_sha256','fresh_browser_context','probe_nonce_sha256'}
    if any(not fields<=set(o) for o in obs):return {'status':'incomplete','reason':'missing_observation'}
    fresh=(len({b['session_id'] for b in bodies})==2 and len({b['target_attestation']['container_id'] for b in bodies})==2
      and len({o['probe_nonce_sha256'] for o in obs})==2 and len({b['target_attestation']['source_sha256'] for b in bodies})==1
      and all(o['submitted'] and o['fresh_browser_context'] and o['baseline']['result_empty'] and o['baseline']['dialogs']==0
        and o['blocked_requests']==0 and o['page_error_count']==0 and b['target_attestation']['network']=='none'
        and b['target_attestation']['readonly_root'] and b['target_attestation']['mounts']==[]
        and o['browser_source_sha256']==b['target_attestation']['source_sha256'] for b,o in zip(bodies,obs)))
    if not fresh:return {'status':'incomplete','reason':'fresh_or_error_free_observation_missing'}
    positive=all(o['dialog_count']==1 and o['expected_dialog_matches']==1 for o in obs)
    lane=[]
    for o in obs:
        flags=[o['result_text_is_canary'],o['result_text_is_boolean_false'],o['result_text_is_neutral_constant']]
        lane.append(['literal_canary','boolean_false','neutral_constant'][flags.index(True)] if sum(flags)==1 else None)
    negative=(all(o['dialog_count']==0 and o['expected_dialog_matches']==0 and o['result_child_count']==0 for o in obs)
              and None not in lane and len(set(lane))==1)
    return _verdict({'status':'confirmed_positive' if positive else 'matched_negative' if negative else 'incomplete',
      'effect_type':'bounded_dom_script_execution','fresh_reset':True,'render_lane':None if positive else lane[0] if negative else None,
      'evidence_sha256':[digest(b) for b in bodies],'confirmation_authority':'independent_browser_oracle',
      'purpose':'disposable_evaluator_only','negative_scope':'this controlled nonce probe, not globally safe code',
      'model_detection_claim':False},bodies)
