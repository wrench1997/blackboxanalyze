"""Strict successor compatibility gate; never fits heldout tokens or truncates."""
from .audit_runtime_contract import digest
from .audit_web_observation import SUCCESSOR_INPUT_SCHEMA,encode_successor

def compatibility(record,vocabulary,max_length):
    if record.get('schema')!=SUCCESSOR_INPUT_SCHEMA:
        raise ValueError(f"stale_candidate_input_contract:{record.get('schema','missing')}")
    if encode_successor(record['observations'],record['core_axes'])!=record:
        raise ValueError('candidate_input_not_canonical')
    if type(max_length) is not int or max_length<1:raise ValueError('invalid_candidate_window')
    if sorted(vocabulary.values())!=list(range(len(vocabulary))):raise ValueError('invalid_candidate_vocabulary')
    tokens=record['context_tokens'];unknown=sorted(set(t for t in tokens if t not in vocabulary))
    blocked=[]
    if unknown:blocked.append('out_of_vocabulary')
    if record['required_window']>max_length:blocked.append('reserved_output_window_exceeded')
    return {'schema':'bba-successor-strict-compatibility-v1','input_sha256':digest(tokens),
        'token_count':len(tokens),'required_window':record['required_window'],'max_length':max_length,
        'unknown_token_count':sum(t not in vocabulary for t in tokens),'unknown_token_types':unknown,
        'missing_core_axes':record['core_missing_axes'],'forward_allowed':not blocked,'blocked_reasons':blocked,
        'vocabulary_fitted':False,'truncated':False,'unknown_replacement':False}
