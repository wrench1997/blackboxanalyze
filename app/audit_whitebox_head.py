"""Run the isolated white-box head (PG-588 anonymous logic pair).

R2 of docs/MODEL_STACK_REDESIGN_V1.md. The white-box head is advisory only:
it can report that a loaded head forwarded a page script, never a finding, an
accuracy figure or an execution permission.

A white-box failure must never break the page-observation candidate path, so
this wrapper returns an explicit `status='unavailable'` record instead of
raising. Callers therefore cannot silently omit the head from the receipt.
"""
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEAD_ROLE = 'whitebox_logic_pair'
MODEL_ID = 'pg588-v5-single-graph'
CHECKPOINT_SHA = '3c7137dd8eee9dd42fb602534f3be2c9f0eb445eb156185818dfdb770c17adb6'
WHITEBOX_HEAD_TIMEOUT_SECONDS = 180

# Only these worker codes may reach a persisted receipt.
SAFE_HEAD_FAILURES = frozenset({'source_capacity_exceeded', 'whitebox_projection_rejected',
    'whitebox_unrepresented_relation', 'whitebox_identity_mismatch',
    'whitebox_actual_forward_invalid', 'whitebox_worker_timeout',
    'whitebox_worker_failed', 'whitebox_worker_protocol_error',
    'whitebox_receipt_binding_mismatch'})

_KEEP_ENV = {'PATH', 'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP', 'APPDATA', 'LOCALAPPDATA',
    'PROGRAMFILES', 'PROGRAMFILES(X86)'}


def _unavailable(reason):
    """Bounded, non-raising failure record: the head did not run."""
    if reason not in SAFE_HEAD_FAILURES:
        reason = 'whitebox_worker_failed'
    return {'status': 'unavailable', 'reason': reason, 'head_role': HEAD_ROLE,
        'model_id': MODEL_ID, 'checkpoint_sha256': CHECKPOINT_SHA, 'device': 'cpu',
        'training': False, 'promotion_allowed': False, 'accuracy_evaluated': False,
        'finding_authority': False, 'execution_granted': False,
        'score_interpretation': 'not_run', 'forward_count': 0, 'coverage': 'none',
        'scripts': [], 'cross_script_binding': 'not_evaluated', 'optimizer_steps': 0}


def _source_hashes(scripts):
    import hashlib
    return [hashlib.sha256(script['source'].encode()).hexdigest() for script in scripts]


def forward_whitebox_head(scripts, *, timeout=WHITEBOX_HEAD_TIMEOUT_SECONDS):
    """Forward each page script through the pinned white-box head, or report why not."""
    if not isinstance(scripts, list) or not scripts:
        return _unavailable('source_capacity_exceeded')
    nonce = secrets.token_hex(16)
    request = {'nonce': nonce, 'scripts': scripts}
    env = {key: value for key, value in os.environ.items() if key.upper() in _KEEP_ENV}
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(ROOT), PYTHONIOENCODING='utf-8',
        PYTHONDONTWRITEBYTECODE='1')
    try:
        completed = subprocess.run([sys.executable, '-m', 'app.audit_whitebox_head_worker'],
            cwd=ROOT, env=env, input=json.dumps(request), text=True, capture_output=True,
            timeout=timeout)
    except subprocess.TimeoutExpired:
        return _unavailable('whitebox_worker_timeout')
    except OSError:
        return _unavailable('whitebox_worker_failed')
    try:
        result = json.loads(completed.stdout)
    except (TypeError, ValueError):
        return _unavailable('whitebox_worker_protocol_error')
    if not isinstance(result, dict):
        return _unavailable('whitebox_worker_protocol_error')
    if result.get('status') == 'failed':
        code = result.get('error_code')
        return _unavailable(code if isinstance(code, str) else 'whitebox_worker_failed')
    if completed.returncode != 0:
        return _unavailable('whitebox_worker_failed')

    rows = result.get('scripts')
    if (result.get('nonce') != nonce or result.get('head_role') != HEAD_ROLE or
            result.get('model_id') != MODEL_ID or
            result.get('checkpoint_sha256') != CHECKPOINT_SHA or
            result.get('device') != 'cpu' or result.get('training') is not False or
            result.get('promotion_allowed') is not False or
            result.get('accuracy_evaluated') is not False or
            result.get('finding_authority') is not False or
            result.get('execution_granted') is not False or
            not isinstance(rows, list) or len(rows) != len(scripts) or
            [row.get('source_sha256') for row in rows] != _source_hashes(scripts) or
            result.get('forward_count') != sum(row.get('forward_count', 0) for row in rows)):
        return _unavailable('whitebox_receipt_binding_mismatch')

    import math
    for row in rows:
        if row.get('status') == 'forwarded':
            score = row.get('score')
            if (row.get('forward_count') != 1 or type(score) not in {int, float} or
                    not math.isfinite(score) or not 0 <= score <= 1 or
                    not isinstance(row.get('input_sha256'), str) or len(row['input_sha256']) != 64):
                return _unavailable('whitebox_receipt_binding_mismatch')
        elif row.get('status') != 'input_rejected' or row.get('forward_count') != 0:
            return _unavailable('whitebox_receipt_binding_mismatch')
    return result
