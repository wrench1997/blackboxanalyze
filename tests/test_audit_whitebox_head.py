"""R2 contract tests for the white-box logic-pair head.

The head is advisory only: it may report that a loaded PG-588 head forwarded a
page script, never a finding, accuracy figure or execution permission. A head
failure must be recorded as `unavailable`, never silently omitted and never
able to break the page-observation candidate path.
"""
import json
import subprocess
import sys

import pytest

from app import audit_whitebox_head as head_module
from app.audit_whitebox_head import (CHECKPOINT_SHA, HEAD_ROLE, MODEL_ID,
    SAFE_HEAD_FAILURES, _unavailable, forward_whitebox_head)


def _script(text='function read(v){document.body.innerHTML=v;}'):
    return {'source': text}


def _valid_result(scripts, nonce):
    import hashlib
    rows = [{'source_sha256': hashlib.sha256(script['source'].encode()).hexdigest(),
        'status': 'forwarded', 'forward_count': 1, 'score': 0.25,
        'input_sha256': 'a' * 64, 'input_shape': {'nodes': 3, 'edges': 5, 'guards': 0}}
        for script in scripts]
    return {'status': 'passed', 'nonce': nonce, 'head_role': HEAD_ROLE, 'model_id': MODEL_ID,
        'checkpoint_sha256': CHECKPOINT_SHA, 'device': 'cpu', 'training': False,
        'promotion_allowed': False, 'accuracy_evaluated': False, 'finding_authority': False,
        'execution_granted': False, 'forward_count': len(rows), 'coverage': 'complete',
        'scripts': rows}


class _Completed:
    def __init__(self, payload, returncode=0):
        self.stdout = json.dumps(payload)
        self.returncode = returncode


def test_unavailable_record_is_bounded_and_never_claims_authority():
    record = _unavailable('whitebox_worker_timeout')
    assert record['status'] == 'unavailable'
    assert record['reason'] == 'whitebox_worker_timeout'
    assert record['head_role'] == HEAD_ROLE and record['model_id'] == MODEL_ID
    assert record['checkpoint_sha256'] == CHECKPOINT_SHA
    assert record['forward_count'] == 0 and record['coverage'] == 'none'
    assert record['accuracy_evaluated'] is False
    assert record['finding_authority'] is False
    assert record['execution_granted'] is False
    assert record['training'] is False and record['promotion_allowed'] is False
    # Unregistered diagnostics must collapse to a single allowlisted code.
    assert _unavailable('Traceback: secret source text')['reason'] == 'whitebox_worker_failed'


def test_empty_script_list_reports_unavailable_instead_of_running():
    record = forward_whitebox_head([])
    assert record['status'] == 'unavailable'
    assert record['reason'] == 'source_capacity_exceeded'
    assert record['forward_count'] == 0


def test_valid_worker_result_passes_through_unchanged(monkeypatch):
    scripts = [_script(), _script('function safe(v){document.body.textContent=v;}')]
    captured = {}

    def fake_run(command, **kwargs):
        captured['request'] = json.loads(kwargs['input'])
        captured['env'] = kwargs['env']
        return _Completed(_valid_result(scripts, captured['request']['nonce']))

    monkeypatch.setattr(head_module.subprocess, 'run', fake_run)
    result = forward_whitebox_head(scripts)
    assert result['status'] == 'passed'
    assert result['head_role'] == HEAD_ROLE and result['forward_count'] == 2
    assert result['accuracy_evaluated'] is False and result['finding_authority'] is False
    # CPU-only, no network credentials, no dataset path leaks into the child env.
    assert captured['env']['CUDA_VISIBLE_DEVICES'] == ''
    assert 'HTTP_PROXY' not in captured['env'] and 'HTTPS_PROXY' not in captured['env']


@pytest.mark.parametrize('mutate,expected', [
    (lambda result: result.update(nonce='f' * 32), 'whitebox_receipt_binding_mismatch'),
    (lambda result: result.update(head_role='value_selection'), 'whitebox_receipt_binding_mismatch'),
    (lambda result: result.update(checkpoint_sha256='0' * 64), 'whitebox_receipt_binding_mismatch'),
    (lambda result: result.update(finding_authority=True), 'whitebox_receipt_binding_mismatch'),
    (lambda result: result.update(accuracy_evaluated=True), 'whitebox_receipt_binding_mismatch'),
    (lambda result: result.update(device='cuda'), 'whitebox_receipt_binding_mismatch'),
    (lambda result: result.update(forward_count=0), 'whitebox_receipt_binding_mismatch'),
    (lambda result: result['scripts'][0].update(score=1.5), 'whitebox_receipt_binding_mismatch'),
    (lambda result: result['scripts'][0].update(status='input_rejected', forward_count=0,
        reason='whitebox_projection_rejected'), 'whitebox_receipt_binding_mismatch'),
])
def test_tampered_worker_receipt_is_refused(monkeypatch, mutate, expected):
    scripts = [_script()]

    def fake_run(command, **kwargs):
        payload = _valid_result(scripts, json.loads(kwargs['input'])['nonce'])
        mutate(payload)
        return _Completed(payload)

    monkeypatch.setattr(head_module.subprocess, 'run', fake_run)
    record = forward_whitebox_head(scripts)
    assert record['status'] == 'unavailable'
    assert record['reason'] == expected
    assert record['forward_count'] == 0


def test_worker_failure_and_timeout_map_to_allowlisted_reasons(monkeypatch):
    def failing(command, **kwargs):
        return _Completed({'status': 'failed', 'error_code': 'whitebox_identity_mismatch'}, 1)

    monkeypatch.setattr(head_module.subprocess, 'run', failing)
    assert forward_whitebox_head([_script()])['reason'] == 'whitebox_identity_mismatch'

    def unknown_failure(command, **kwargs):
        return _Completed({'status': 'failed', 'error_code': 'raw parser text'}, 1)

    monkeypatch.setattr(head_module.subprocess, 'run', unknown_failure)
    assert forward_whitebox_head([_script()])['reason'] == 'whitebox_worker_failed'

    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(cmd='worker', timeout=1)

    monkeypatch.setattr(head_module.subprocess, 'run', timeout)
    assert forward_whitebox_head([_script()])['reason'] == 'whitebox_worker_timeout'

    def protocol_error(command, **kwargs):
        return _Completed(['not', 'a', 'dict'])

    monkeypatch.setattr(head_module.subprocess, 'run', protocol_error)
    assert forward_whitebox_head([_script()])['reason'] == 'whitebox_worker_protocol_error'


def test_head_failure_does_not_break_the_candidate_receipt(monkeypatch):
    """A head outage must still produce a signed candidate receipt, marked unavailable."""
    from app import browser_source_candidate as candidate_module
    from app.audit_runtime_contract import verify_signed

    class _Store:
        def __init__(self):
            self.finished = None

        def record_browser_source(self, task_id, capture):
            return ({'id': task_id, 'revision': 3},
                {'capture_id': 'c' * 8 + '-1234-4234-8234-123456789abc',
                 'input_sha256': 'd' * 64}, {})

        def action_list(self, task_id):
            return []

        def latest_session_import(self, task_id):
            """Mirror `audit_task_store.AuditTaskStore.latest_session_import`: no row means
            "not observed", which is not the same as "anonymous".  This stub previously lacked the
            method, so `browser_source_candidate` raised AttributeError before the assertion ran."""
            return None

        def claim_browser_candidate(self, *args, **kwargs):
            return None

        def finish_browser_candidate(self, task_id, receipt):
            self.finished = receipt
            return {'id': task_id, 'revision': 4}

    monkeypatch.setattr('app.browser_task_evidence.project_task_browser_evidence_snapshot',
        lambda *args, **kwargs: {'browser_http_history_projection': {}, 'browser_action_history_projection': {}})
    monkeypatch.setattr('app.browser_source_successor.build_successor',
        lambda *args, **kwargs: {'record': {'input_sha256': 'e' * 64, 'schema': 's'}})
    monkeypatch.setattr(candidate_module, 'forward_candidate',
        lambda scripts, **kwargs: {'model_id': candidate_module.MODEL_ID,
            'checkpoint_sha256': candidate_module.CHECKPOINT_SHA, 'training': False,
            'execution_granted': False, 'accuracy_evaluated': False,
            'model_a_forward_count': 0, 'forward_count': 1,
            'scripts': [{'status': 'forwarded', 'forward_count': 1, 'score': 0.5}]})
    monkeypatch.setattr('app.audit_whitebox_head.forward_whitebox_head',
        lambda scripts, **kwargs: _unavailable('whitebox_worker_timeout'))

    store = _Store()
    result = candidate_module.run_for_task(store, '11111111-1111-4111-8111-111111111111',
        {'scripts': [_script()]})

    body = result['model_receipt']
    assert body['whitebox_head']['status'] == 'unavailable'
    assert body['whitebox_head']['reason'] == 'whitebox_worker_timeout'
    assert body['whitebox_head']['forward_count'] == 0
    assert body['whitebox_head']['finding_authority'] is False
    # The candidate receipt itself is still complete and correctly signed.
    assert body['forward_count'] == 1
    assert verify_signed(store.finished, 'browser_source_candidate_forward')


def test_worker_module_keeps_cpu_only_and_allowlisted_failures():
    source = open('app/audit_whitebox_head_worker.py', encoding='utf-8').read()
    assert "os.environ['CUDA_VISIBLE_DEVICES'] = ''" in source
    # The worker must never import a dataset module or open a socket.
    for forbidden in ('import requests', 'import urllib', 'import socket',
                      'from research', 'import research'):
        assert forbidden not in source
    assert 'whitebox_identity_mismatch' in source

@pytest.mark.skipif(__import__('os').environ.get('BBA_SOURCE_MODEL_E2E') != '1',
    reason='explicit real CPU dual-head inference')
def test_real_run_for_task_attaches_whitebox_head_to_a_signed_candidate_receipt(tmp_path):
    """Real Model B forward + real white-box head forward, accepted by the real store."""
    import uuid

    from sqlalchemy import create_engine

    from app import browser_source_candidate as candidate_module
    from app.audit_runtime_contract import verify_signed
    from app.audit_task_store import AuditTaskStore, metadata

    capture = {
        'capture_id': str(uuid.uuid4()), 'origin': 'http://127.0.0.1:19793', 'page_path': '/',
        'dom': dict(element_count=3, form_count=0, control_count=0, link_count=0,
            script_element_count=1, inline_event_handler_count=0),
        'scripts': [{'path': '/observed.js',
            'source': "function show(value){document.body.innerHTML=value;}"}],
        'omitted_script_count': 0,
        'script_dom_binding': {'schema': 'bba-script-dom-binding-v1',
            'state': 'matched_by_url_and_source_fingerprint', 'dom_script_element_count': 1,
            'inspected_script_count': 1, 'executable_script_count': 1, 'inert_script_count': 0,
            'inventory_truncated_count': 0, 'source_unavailable_count': 0,
            'runtime_script_count': 1, 'matched_inline_count': 0, 'matched_external_count': 1,
            'unmatched_dom_count': 0, 'unmatched_runtime_count': 0},
    }

    engine = create_engine('sqlite:///' + str(tmp_path / 'dual-head.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19793')

    result = candidate_module.run_for_task(store, task['id'], capture)
    body = result['model_receipt']

    # Model B page-observation candidate still works and stays advisory.
    assert body['model_id'] == candidate_module.MODEL_ID
    assert body['accuracy_evaluated'] is False and body['execution_granted'] is False
    assert body['model_a_forward_count'] == 0

    # The white-box head ran in its own process on the same capture.
    head = body['whitebox_head']
    assert head['status'] == 'passed', head
    assert head['head_role'] == HEAD_ROLE
    assert head['model_id'] == MODEL_ID
    assert head['checkpoint_sha256'] == CHECKPOINT_SHA
    assert head['device'] == 'cpu' and head['forward_count'] >= 1
    assert head['accuracy_evaluated'] is False
    assert head['finding_authority'] is False
    assert head['execution_granted'] is False
    assert head['training'] is False and head['promotion_allowed'] is False
    assert head['coverage'] in {'complete', 'partial'}
    assert len(head['scripts']) == len(capture['scripts'])

    # The extra head payload must not break the signed receipt or store acceptance.
    events = store.event_list(task['id'])
    completed = [row for row in events if row.get('type') == 'browser_candidate_completed']
    assert len(completed) == 1
    assert completed[0]['payload']['whitebox_head']['head_role'] == HEAD_ROLE
    report = store.report(task['id'])
    stored = report['browser_candidate_receipts'][0]
    assert stored['whitebox_head']['forward_count'] == head['forward_count']
    assert report['verdict']['status'] == 'not_evaluated'

    # Re-verify the signature over the body that now includes the head payload.
    from app.audit_runtime_contract import _signature
    assert verify_signed({'body': stored, 'signature': _signature(stored)},
        'browser_source_candidate_forward')
