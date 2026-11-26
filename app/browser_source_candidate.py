"""Isolated inference of the frozen v34.2 v1.3 source candidate (Model B).

This is not a promotion switch. No threshold, probe, training or oracle is
implemented here. Source remains in stdin/memory; only bound receipts persist.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / 'research/website_hybrid_plan_execution_v1/whole_goal_value_selected_v34_2'
MODEL_ID = 'bba-B-return-member-v34.2-v1.3'
CHECKPOINT_SHA = '4560fa7ab5ecb926e536a862d94a72065884c1383ea284b3dd3e0d2ce379bdaa'
TRAINING_RECEIPT_SHA = '6fce202ccf571891595a5e9831176809704d12a9fb2c93f01371d6d8f18e7f63'
ARCHITECTURE = 'entry_binding_selected_return_member_path_v34_2'
MODEL_A_ID = 'bba-A-collector-coordinates-v2'
MODEL_A_CHECKPOINT_SHA = 'c3b444587fa2175bcdcb4dec78a228453e030a849f7e55d9ee178385c305af1c'
MODEL_B_MAX_SCRIPT_BYTES = 131072
MODEL_B_MAX_BUNDLE_BYTES = 524288
MODEL_B_WORKER_TIMEOUT_SECONDS = 120
SAFE_WORKER_FAILURES = frozenset({'source_capacity_exceeded'})


class CandidateError(RuntimeError):
    pass


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _source_hashes(scripts):
    return [_hash(s['source'].encode()) for s in scripts]


def forward_candidate(scripts, *, successor_record, timeout=MODEL_B_WORKER_TIMEOUT_SECONDS):
    """A fresh CPU process cannot reuse hidden model/session state."""
    nonce = secrets.token_hex(16)
    request = {'nonce': nonce, 'scripts': scripts, 'successor_record': successor_record}
    keep = {'PATH', 'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP', 'APPDATA', 'LOCALAPPDATA',
            'PROGRAMFILES', 'PROGRAMFILES(X86)'}
    env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(ROOT), PYTHONIOENCODING='utf-8',
               PYTHONDONTWRITEBYTECODE='1')
    try:
        completed = subprocess.run([sys.executable, '-m', 'app.browser_source_candidate'],
            cwd=ROOT, env=env, input=json.dumps(request), text=True, capture_output=True,
            timeout=timeout)
    except subprocess.TimeoutExpired:
        raise CandidateError('candidate_worker_timeout') from None
    except OSError:
        raise CandidateError('candidate_worker_failed') from None
    try:
        result = json.loads(completed.stdout)
    except (TypeError, ValueError):
        raise CandidateError('candidate_worker_protocol_error') from None
    if not isinstance(result, dict):
        raise CandidateError('candidate_worker_protocol_error')
    if result.get('status') == 'failed':
        error_code = result.get('error_code')
        if not isinstance(error_code, str) or error_code not in SAFE_WORKER_FAILURES:
            error_code = 'candidate_worker_failed'
        raise CandidateError(error_code)
    if completed.returncode != 0:
        raise CandidateError('candidate_worker_failed')
    rows = result.get('scripts', [])
    if (result.get('nonce') != nonce or result.get('model_id') != MODEL_ID or
            result.get('checkpoint_sha256') != CHECKPOINT_SHA or
            result.get('architecture') != ARCHITECTURE or result.get('device') != 'cpu' or
            result.get('training') is not False or result.get('promotion_allowed') is not False or
            not isinstance(rows, list) or len(rows) != len(scripts) or
            [r.get('source_sha256') for r in rows] != _source_hashes(scripts) or
            result.get('forward_count') != sum(r.get('forward_count', 0) for r in rows)):
        raise CandidateError('candidate_receipt_binding_mismatch')
    a_preflight = result.get('model_a_preflight')
    if (not isinstance(a_preflight, dict) or a_preflight.get('input_sha256') != successor_record.get('input_sha256')
            or a_preflight.get('forward_count') != 0 or a_preflight.get('model_id') != MODEL_A_ID
            or a_preflight.get('checkpoint_sha256') != MODEL_A_CHECKPOINT_SHA
            or a_preflight.get('accuracy_evaluated') is not False or a_preflight.get('promotion_allowed') is not False
            or type(a_preflight.get('unknown_token_count')) is not int):
        raise CandidateError('candidate_receipt_binding_mismatch')
    import math
    for row in rows:
        if row.get('status') == 'forwarded':
            if (row.get('forward_count') != 1 or type(row.get('score')) not in {int, float}
                    or not math.isfinite(row['score']) or not 0 <= row['score'] <= 1
                    or not isinstance(row.get('input_sha256'), str) or len(row['input_sha256']) != 64):
                raise CandidateError('candidate_forward_count_or_output_invalid')
        elif row.get('status') != 'input_rejected' or row.get('forward_count') != 0:
            raise CandidateError('candidate_script_status_invalid')
    return result


def run_for_task(store, task_id, capture):
    from .audit_runtime_contract import _signature
    from .browser_source_successor import build_successor
    from .browser_task_evidence import project_task_browser_evidence_snapshot
    task, analysis, _ = store.record_browser_source(task_id, capture)
    evidence = project_task_browser_evidence_snapshot(store, task,
        current_source_capture_id=analysis['capture_id'])
    http_history = evidence['browser_http_history_projection']
    browser_actions = evidence['browser_action_history_projection']
    model_input = build_successor(capture, analysis, task,
        action_count=len(store.action_list(task_id)), http_history=http_history,
        browser_actions=browser_actions,
        session_import=store.latest_session_import(task_id))
    cached = store.claim_browser_candidate(task_id, analysis['capture_id'], analysis['input_sha256'],
        model_input['record']['input_sha256'])
    if cached is not None:
        return {'task': store.get(task_id), 'analysis': analysis, 'model_receipt': cached, 'duplicate': True}
    try:
        output = forward_candidate(capture['scripts'], successor_record=model_input['record'])
        # R2: the white-box logic-pair head runs in its own process on the same
        # page capture. It never raises; a failure is recorded as unavailable so
        # the head cannot be silently omitted from the receipt.
        from .audit_whitebox_head import forward_whitebox_head
        whitebox_head = forward_whitebox_head(capture['scripts'])
        body = {'kind': 'browser_source_candidate_forward', 'task_id': task_id,
            'capture_id': analysis['capture_id'], 'source_input_sha256': analysis['input_sha256'],
            'issued_at': time.time(), **output, 'whitebox_head': whitebox_head}
        receipt = {'body': body, 'signature': _signature(body)}
        task = store.finish_browser_candidate(task_id, receipt)
        return {'task': task, 'analysis': analysis, 'model_receipt': body, 'duplicate': False}
    except CandidateError as error:
        store.fail_browser_candidate(task_id, analysis['capture_id'], str(error))
        raise


def _worker():
    # Only this subprocess imports Torch and research model modules.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    request = json.loads(sys.stdin.read())
    scripts = request['scripts']
    successor_record = request.get('successor_record')
    if not isinstance(successor_record, dict):
        raise ValueError('candidate_successor_input_missing')
    if (not isinstance(scripts, list) or not scripts or len(scripts) > 32 or
            sum(len(s['source'].encode()) for s in scripts) > MODEL_B_MAX_BUNDLE_BYTES or
            any(len(s['source'].encode()) > MODEL_B_MAX_SCRIPT_BYTES for s in scripts)):
        raise ValueError('source_capacity_exceeded')
    checkpoint_path = STAGE / 'candidate_v1_3.pt'
    receipt_path = STAGE / 'training_receipt_v1_3.json'
    if (_hash(checkpoint_path.read_bytes()) != CHECKPOINT_SHA or
            _hash(receipt_path.read_bytes()) != TRAINING_RECEIPT_SHA):
        raise ValueError('candidate_identity_mismatch')
    training = json.loads(receipt_path.read_text())
    if (training['TEST_rows'] != 0 or training['EVAL_rows_read'] != 0 or
            training['status'] != 'candidate_training_receipt_verified' or
            training['promotion_allowed'] is not False):
        raise ValueError('candidate_training_contract_mismatch')
    import torch
    from .audit_candidate_registry import PROFILES as A_PROFILES
    from .audit_candidate_compatibility import compatibility
    from research.website_hybrid_plan_execution_v1.whole_goal_value_selected_v34_2.model import ReturnReadModel, ARCHITECTURE as loaded_architecture
    from research.website_hybrid_plan_execution_v1.whole_goal_value_selected_v34_2.graph import build
    from .audit_entry_occurrence_model import model_projection
    from .audit_runtime_contract import digest
    if loaded_architecture != ARCHITECTURE:
        raise ValueError('candidate_architecture_mismatch')
    torch.set_num_threads(2)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if (checkpoint['architecture'] != ARCHITECTURE or checkpoint['trained'] is not True or
            checkpoint['TEST_rows_in_training'] != 0 or checkpoint['EVAL_rows_read'] != 0 or
            checkpoint['protocol_sha256'] != training['protocol_sha256']):
        raise ValueError('checkpoint_contract_mismatch')
    # Audit the Model A web input against its pinned vocabulary/capacity, but
    # do not forward it: the candidate records zero training steps for 11,898
    # newly introduced embedding rows and is quarantined from detector use.
    a_profile = 'axis_collector_pilot_v2'
    a_model_id, a_path, a_pin = A_PROFILES[a_profile]['A']
    a_path = ROOT / a_path
    if _file_hash(a_path) != a_pin:
        raise ValueError('model_a_candidate_identity_mismatch')
    a_checkpoint = torch.load(a_path, map_location='cpu', weights_only=True, mmap=True)
    if a_checkpoint.get('schema') != 'bba-A-collector-coordinates-v2':
        raise ValueError('model_a_candidate_schema_mismatch')
    a_gate = compatibility(successor_record, a_checkpoint['vocabulary'],
        a_checkpoint['config']['max_length'])
    collector = a_checkpoint.get('collector_coordinate_metadata', {})
    untrained_rows = int(collector.get('cumulative_new_embedding_rows', 0))
    history = a_checkpoint.get('collector_coordinate_history', [])
    new_row_steps = int(history[-1].get('new_rows_training_steps', 0)) if history else 0
    a_preflight = {'model_id': a_model_id, 'checkpoint_sha256': a_pin, 'profile': a_profile,
        'input_sha256': a_gate['input_sha256'], 'input_contract': successor_record['schema'],
        'token_count': a_gate['token_count'], 'required_window': a_gate['required_window'],
        'max_length': a_gate['max_length'], 'unknown_token_count': a_gate['unknown_token_count'],
        'missing_core_axes': a_gate['missing_core_axes'], 'forward_count': 0,
        'accuracy_evaluated': False, 'promotion_allowed': False,
        'readiness': 'blocked_input_vocabulary_and_untrained_rows' if a_gate['unknown_token_count'] and untrained_rows
            else 'blocked_input_vocabulary' if a_gate['unknown_token_count']
            else 'quarantined_untrained_collector_coordinates' if untrained_rows and new_row_steps == 0
            else 'preflight_only_no_forward',
        'untrained_embedding_rows': untrained_rows,
        'optimizer_steps_for_new_rows': new_row_steps,
        'compatibility': a_gate}
    config = dict(checkpoint['config']);config.pop('version', None)
    model = ReturnReadModel(**config).cpu().eval()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    if any(str(getattr(module, '__file__', '')).replace('\\','/').startswith(str(ROOT/'research').replace('\\','/')) and
           str(getattr(module, '__file__', '')).replace('\\','/').endswith('/sources.py') for module in tuple(sys.modules.values())):
        raise ValueError('dataset_module_import_forbidden')
    count = [0]
    hook = model.register_forward_hook(lambda *_: count.__setitem__(0, count[0] + 1))
    rows = [];started = time.perf_counter()
    try:
        for script in scripts:
            raw = script['source'].encode()
            row = {'source_sha256': _hash(raw), 'forward_count': 0}
            try:
                graph = model_projection(build({'observed.js': script['source']}))
            except ValueError:
                rows.append(dict(row, status='input_rejected', reason='candidate_projection_rejected'));continue
            model_input = {'texts': [t.hex() for t in graph.texts], 'edges': graph.edges,
                'scopes': graph.scopes, 'pointers': graph.pointers, 'stats': graph.projection_stats}
            before = count[0]
            with torch.inference_mode():
                output = model(graph)
            logit = output['logic_logit']
            if count[0] != before + 1 or logit.numel() != 1 or not torch.isfinite(logit).all():
                raise ValueError('actual_forward_invalid')
            rows.append(dict(row, status='forwarded', forward_count=1,
                input_sha256=digest(model_input), score=float(logit.sigmoid().item()),
                input_shape={'nodes': len(graph.texts), 'edges': len(graph.edges)},
                selected_value_contexts=int(output.get('value_selection_contexts', 0)),
                selected_value_pairs=int(output.get('value_selection_pairs', 0))))
    finally:
        hook.remove()
    entrypoints = [STAGE/'model.py', STAGE/'graph.py', STAGE/'value_paths.py',
        ROOT/'app/audit_entry_occurrence_model.py', ROOT/'app/browser_source_candidate.py']
    result = {'nonce': request['nonce'], 'model_id': MODEL_ID, 'architecture': ARCHITECTURE,
        'checkpoint_sha256': CHECKPOINT_SHA, 'training_receipt_sha256': TRAINING_RECEIPT_SHA,
        'implementation_scope': 'declared_entrypoints_not_entire_dependency_closure',
        'implementation_sha256': {str(p.relative_to(ROOT)).replace('\\','/'): _hash(p.read_bytes()) for p in entrypoints},
        'input_contract': 'source_return_read_selected_member_path_v34_2',
        'device': 'cpu', 'training': False, 'forward_count': count[0], 'scripts': rows,
        'elapsed_seconds': time.perf_counter()-started, 'score_interpretation': 'uncalibrated_candidate_not_finding',
        'cross_script_binding': 'not_evaluated', 'source_binding': 'client_observation_only',
        'accuracy_evaluated': False, 'promotion_allowed': False, 'execution_granted': False,
        'model_a_forward_count': 0, 'model_a_preflight': a_preflight}
    result['dataset_modules_loaded'] = 0
    result['optimizer_steps'] = 0
    print(json.dumps(result))


if __name__ == '__main__':
    try:
        _worker()
    except Exception as error:
        # No source snippets or arbitrary parser messages in process diagnostics.
        result = {'status': 'failed', 'error_type': type(error).__name__}
        if isinstance(error, ValueError) and str(error) in SAFE_WORKER_FAILURES:
            result['error_code'] = str(error)
        print(json.dumps(result))
        raise SystemExit(1)
