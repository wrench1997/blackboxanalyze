"""Isolated CPU-only white-box head worker (PG-588 anonymous logic pair).

R2 of docs/MODEL_STACK_REDESIGN_V1.md. The white-box head is a *separate*
process so a failure cannot corrupt or block the page-observation candidate
path, and so its receipt can be validated independently.

Reads one JSON request on stdin, writes one JSON result on stdout. Never
imports a dataset module, never touches the network, never persists source.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]

HEAD_ROLE = 'whitebox_logic_pair'
MODEL_ID = 'pg588-v5-single-graph'
CHECKPOINT = 'research/pg588_checkpoint_final.pt'
CHECKPOINT_SHA = '3c7137dd8eee9dd42fb602534f3be2c9f0eb445eb156185818dfdb770c17adb6'
SCHEMA = 'pg588-logic-pairs-v5-zero-oracle'
ARCHITECTURE_CLASS = 'LogicPairModelV5'

# Same bounds as the page-observation candidate path: a script that cannot be
# projected inside these limits is reported as rejected, never truncated.
MAX_SCRIPT_BYTES = 131072
MAX_BUNDLE_BYTES = 524288
MAX_SCRIPTS = 32

SAFE_FAILURES = frozenset({'source_capacity_exceeded', 'whitebox_projection_rejected',
    'whitebox_unrepresented_relation', 'whitebox_identity_mismatch',
    'whitebox_actual_forward_invalid'})


def _hash_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def _worker():
    request = json.loads(sys.stdin.read())
    scripts = request['scripts']
    if (not isinstance(scripts, list) or not scripts or len(scripts) > MAX_SCRIPTS or
            any(not isinstance(script.get('source'), str) for script in scripts)):
        raise ValueError('source_capacity_exceeded')
    if sum(len(script['source'].encode()) for script in scripts) > MAX_BUNDLE_BYTES:
        raise ValueError('source_capacity_exceeded')

    import torch
    from app.logic_pair_model import LogicPairModelV5
    from app.anonymous_logic_projection import build_logic_graph
    from app.audit_model_registry import role_of
    torch.set_num_threads(2)

    checkpoint_path = ROOT / CHECKPOINT
    if _file_hash(checkpoint_path) != CHECKPOINT_SHA:
        raise ValueError('whitebox_identity_mismatch')
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True, mmap=True)
    if saved.get('schema') != SCHEMA:
        raise ValueError('whitebox_identity_mismatch')
    config = dict(saved['config'])
    if config.pop('version') != 'v5':
        raise ValueError('whitebox_identity_mismatch')
    model = LogicPairModelV5(**config)
    model.load_state_dict(saved['state_dict'], strict=True)
    model.eval()

    counts = [0]
    hook = model.register_forward_hook(lambda *_: counts.__setitem__(0, counts[0] + 1))
    rows = []
    try:
        for script in scripts:
            raw = script['source'].encode()
            row = {'source_sha256': _hash_bytes(raw), 'forward_count': 0}
            if len(raw) > MAX_SCRIPT_BYTES:
                rows.append(dict(row, status='input_rejected', reason='source_capacity_exceeded'))
                continue
            try:
                graph = build_logic_graph({'observed.js': script['source']},
                    projection='span', allow_unowned=True)
            except ValueError:
                rows.append(dict(row, status='input_rejected', reason='whitebox_projection_rejected'))
                continue
            if graph.unmodeled_edges:
                rows.append(dict(row, status='input_rejected',
                    reason='whitebox_unrepresented_relation'))
                continue
            graph_input = {'texts': [text.hex() for text in graph.texts], 'edges': graph.edges,
                'scopes': graph.scopes, 'guards': graph.guard_node_indices}
            shape = {'nodes': len(graph.texts), 'edges': len(graph.edges),
                'guards': len(graph.guard_node_indices)}
            # Coordinates, identity and source bytes stay outside the model object.
            graph.pointers = []
            graph.source_hashes = {}
            before = counts[0]
            with torch.inference_mode():
                output = model(graph, is_vulnerable=False)
            logit = output['logic_logit']
            if counts[0] != before + 1 or logit.numel() != 1 or not torch.isfinite(logit).all():
                raise ValueError('whitebox_actual_forward_invalid')
            rows.append(dict(row, status='forwarded', forward_count=1,
                score=float(logit.sigmoid().item()), input_sha256=_hash(graph_input),
                input_shape=shape))
    finally:
        hook.remove()

    forwarded = sum(1 for row in rows if row['status'] == 'forwarded')
    coverage = 'complete' if forwarded == len(rows) else 'partial' if forwarded else 'none'
    implementation = ['app/logic_pair_model.py', 'app/anonymous_logic_projection.py',
        'app/audit_whitebox_head_worker.py']
    result = {'status': 'passed', 'nonce': request['nonce'], 'head_role': HEAD_ROLE,
        'model_id': MODEL_ID, 'checkpoint_sha256': CHECKPOINT_SHA, 'schema': SCHEMA,
        'architecture_class': ARCHITECTURE_CLASS,
        'implementation_sha256': {name: _file_hash(ROOT / name) for name in implementation},
        'input_contract': 'anonymous_cpg_logic_pair_v5', 'device': 'cpu',
        'training': False, 'promotion_allowed': False, 'accuracy_evaluated': False,
        'finding_authority': False, 'execution_granted': False,
        'score_interpretation': 'uncalibrated_candidate_not_finding',
        'cross_script_binding': 'not_evaluated',
        'forward_count': counts[0], 'coverage': coverage, 'scripts': rows,
        'optimizer_steps': 0}
    if role_of(MODEL_ID) != HEAD_ROLE:
        raise ValueError('whitebox_identity_mismatch')
    print(json.dumps(result))


if __name__ == '__main__':
    try:
        _worker()
    except Exception as error:  # no source text or arbitrary parser text in diagnostics
        result = {'status': 'failed', 'error_type': type(error).__name__}
        if isinstance(error, ValueError) and str(error) in SAFE_FAILURES:
            result['error_code'] = str(error)
        print(json.dumps(result))
        raise SystemExit(1)
