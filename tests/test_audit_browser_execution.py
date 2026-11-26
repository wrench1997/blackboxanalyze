import hashlib
import json
import re
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.audit_browser_execution import VisibleBrowserExecutionBroker
from app.audit_local_adapter import LocalBrowserAdapter, PrototypeEffectBrowserAdapter
from app.audit_local_fixture import LocalFixture, MATCHED_SUITE_SCRIPT
from app.audit_runtime_contract import _signature, digest, issue_preflight
from app.audit_task_store import AuditTaskStore, TaskConflict, TaskError, metadata
from app.audit_tasks_api import get_audit_store, router
from tests.desktop_e2e_support import resolve_packaged_executable


@pytest.fixture
def local_state(tmp_path, monkeypatch):
    engine = create_engine('sqlite:///' + str(tmp_path / 'visible-browser.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    target = LocalFixture.__new__(LocalFixture)
    target.origin = 'http://127.0.0.1:19793'
    target.session_id = 'visible-browser-session'
    target.script_sha256 = hashlib.sha256(MATCHED_SUITE_SCRIPT.encode()).hexdigest()
    target.matched_suite = True
    target.attestation = {
        'session_id': target.session_id, 'container_id': 'visible-browser-container',
        'image_id': 'node-test-image', 'network': 'none', 'readonly_root': True,
        'mounts': [], 'source_sha256': target.script_sha256,
        'fixture_profile': 'dom_matched_suite_v1',
    }
    monkeypatch.setattr(target, 'verify', lambda: True)
    monkeypatch.setattr(target, 'verify_identity', lambda: True)
    monkeypatch.setattr('app.audit_local_fixture.session_live', lambda *_: True)
    task = store.control(store.create(target.origin)['id'], 'start')
    receipts = []
    for slot in ('A', 'B'):
        body = {'kind': 'model_forward', 'slot': slot, 'forward_count': 1,
            'source_sha256': target.script_sha256}
        receipts.append({'body': body, 'signature': _signature(body)})
    grant = issue_preflight(task, target, receipts)
    task = store.transition(task['id'], 'discovering', preflight_receipt=grant)
    adapter = LocalBrowserAdapter(None)
    spec = adapter.specification(target, control='candidate')
    action = store.propose_action(task['id'], 'visible-test:' + str(uuid.uuid4()), spec)
    yield engine, store, target, task, grant, receipts, action
    engine.dispose()


def valid_observation(command, target):
    return {
        'execution_surface': 'electron_visible_browserview',
        'browser_context_ref': command['browser_context_ref'],
        'page_origin': target.origin, 'page_path': '/', 'page_ready': True,
        'browser_view_generation': 1, 'browser_view_visible': True,
        'source_response_status': 200, 'source_response_redirected': False,
        'browser_source_sha256': target.script_sha256,
        'baseline': {'result_empty': True, 'dialogs': 0},
        'form_present': True, 'input_present': True,
        'mode_selector_present': True, 'form_mode': 'unsafe', 'submitted': True,
        'dialog_count': 1, 'expected_dialog_matches': 1,
        'result_text_is_canary': False, 'blocked_requests': 0,
        'fresh_browser_context': True,
        'probe_nonce_sha256': hashlib.sha256(command['nonce'].encode()).hexdigest(),
    }


def dispatched(local_state, *, timeout_seconds=5):
    engine, store, target, task, grant, _receipts, action = local_state
    broker = VisibleBrowserExecutionBroker(timeout_seconds=timeout_seconds)
    command_id = broker.prepare(task, action, grant, target)
    store.dispatch_local(task['id'], action['id'], grant, command_id=command_id)
    command = broker.claim(task['id'], action['id'], command_id, store)
    return broker, command


def test_visible_browser_broker_claims_once_and_signs_only_bound_observation(local_state):
    _engine, store, target, task, _grant, _receipts, action = local_state
    broker, command = dispatched(local_state)
    with pytest.raises(TaskConflict, match='already_claimed'):
        broker.claim(task['id'], action['id'], command['command_id'], store)

    result = {'command_id': command['command_id'], 'command_token': command['command_token'],
        'status': 'completed', 'observation': valid_observation(command, target)}
    ack = broker.complete(task['id'], action['id'], result, store)
    assert ack['status'] == 'completed' and ack['duplicate'] is False
    assert broker.complete(task['id'], action['id'], result, store)['duplicate'] is True
    receipt = broker.wait(command['command_id'])
    assert store.action_list(task['id'])[0]['status'] == 'observed'
    event = next(row for row in store.event_list(task['id']) if row['type'] == 'action_dispatched')
    assert event['payload']['command_id'] == command['command_id']
    assert event['payload']['executor'] == 'electron_visible_browserview'
    assert receipt['body']['observation']['fresh_browser_context'] is True
    assert receipt['body']['observation']['browser_context_ref'] == command['browser_context_ref']
    assert receipt['body']['observation']['browser_view_visible'] is True
    assert 'command_token' not in receipt['body']
    assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'


def test_broker_rejects_untrusted_visibility_and_wrong_nonce_hash(local_state):
    _engine, store, target, task, _grant, _receipts, action = local_state
    broker, command = dispatched(local_state)
    bad = valid_observation(command, target)
    bad['browser_view_visible'] = False
    result = {'command_id': command['command_id'], 'command_token': command['command_token'],
        'status': 'completed', 'observation': bad}
    with pytest.raises(TaskError, match='scope_or_source'):
        broker.complete(task['id'], action['id'], result, store)
    bad['browser_view_visible'] = True
    bad['probe_nonce_sha256'] = '0' * 64
    with pytest.raises(TaskError, match='effect_contract'):
        broker.complete(task['id'], action['id'], result, store)
    bad['probe_nonce_sha256'] = hashlib.sha256(command['nonce'].encode()).hexdigest()
    bad['browser_context_ref'] = str(uuid.uuid4())
    with pytest.raises(TaskError, match='scope_or_source'):
        broker.complete(task['id'], action['id'], result, store)
    bad['browser_context_ref'] = command['browser_context_ref']
    bad['fresh_browser_context'] = False
    with pytest.raises(TaskError, match='scope_or_source'):
        broker.complete(task['id'], action['id'], result, store)
    assert store.action_list(task['id'])[0]['status'] == 'dispatched'


def test_post_dom_observation_requires_hash_only_task_bound_echo_exchange(local_state):
    _engine, _store, target, _task, _grant, _receipts, _action = local_state
    command={'fixture_profile':'dom_post_matched_suite_v1','role_ref':'dom_submit_candidate',
        'target_origin':target.origin,'expected_source_sha256':target.script_sha256,
        'browser_context_ref':str(uuid.uuid4()),'nonce':'bba-'+('a'*24)}
    observation=valid_observation(command,target)
    exchange={'state':'observed','method':'POST','route':'/echo','status_code':200,
        'redirected':False,'content_type':'application/json','request_bytes':24,'response_bytes':24,
        'request_sha256':'d'*64,'response_sha256':'e'*64,
        'raw_request_persisted':False,'raw_response_persisted':False}
    observation['http_exchange']=exchange
    VisibleBrowserExecutionBroker._validate_observation(command,observation)

    for mutation,reason in (
        (lambda value:value.pop('http_exchange'),'schema_mismatch'),
        (lambda value:value['http_exchange'].update(route='/other'),'http_exchange_invalid'),
        (lambda value:value['http_exchange'].update(raw_response_persisted=True),'http_exchange_invalid'),
        (lambda value:value['http_exchange'].update(request_sha256='D'*64),'http_exchange_invalid'),
    ):
        bad=json.loads(json.dumps(observation))
        mutation(bad)
        with pytest.raises(TaskError,match=reason):
            VisibleBrowserExecutionBroker._validate_observation(command,bad)

    ask_command={**command,'role_ref':'observe_only'}
    ask=valid_observation(ask_command,target)
    ask.update(submitted=False,form_mode='not_observed',dialog_count=0,expected_dialog_matches=0,
        http_exchange={'state':'not_observed','method':None,'route':None,'status_code':None,
            'redirected':None,'content_type':None,'request_bytes':None,'response_bytes':None,
            'request_sha256':None,'response_sha256':None,'raw_request_persisted':False,
            'raw_response_persisted':False})
    VisibleBrowserExecutionBroker._validate_observation(ask_command,ask)


def test_prototype_browser_observation_is_exact_typed_and_baseline_bound(local_state):
    _engine,_store,target,_task,_grant,_receipts,_action=local_state
    command={'fixture_profile':'prototype_matched_suite_v1',
        'role_ref':'prototype_submit_candidate','adapter_ref':'local-prototype-canary-v1',
        'target_origin':target.origin,'expected_source_sha256':target.script_sha256,
        'browser_context_ref':str(uuid.uuid4()),'nonce':'bba-'+('a'*24)}
    observation=valid_observation(command,target)
    observation.update(dialog_count=0,expected_dialog_matches=0,
        prototype_baseline={'state':'observed','object_prototype_changed':False,
            'canary_inherited':False,'canary_own_property':False,
            'global_prototype_unchanged':True},
        prototype_effect={'state':'observed','object_prototype_changed':True,
            'canary_inherited':True,'canary_own_property':False,
            'global_prototype_unchanged':True})
    VisibleBrowserExecutionBroker._validate_observation(command,observation)

    for mutation,reason in (
        (lambda value:value.pop('prototype_effect'),'schema_mismatch'),
        (lambda value:value['prototype_baseline'].update(canary_inherited=True),'prototype_effect_invalid'),
        (lambda value:value['prototype_effect'].update(canary_own_property=True),'prototype_effect_invalid'),
        (lambda value:value.update(unreviewed='raw'),'schema_mismatch'),
    ):
        bad=json.loads(json.dumps(observation))
        mutation(bad)
        with pytest.raises(TaskError,match=reason):
            VisibleBrowserExecutionBroker._validate_observation(command,bad)

    ask_command={**command,'role_ref':'observe_only'}
    ask=valid_observation(ask_command,target)
    ask.update(submitted=False,form_mode='not_observed',dialog_count=0,expected_dialog_matches=0,
        prototype_baseline=observation['prototype_baseline'],
        prototype_effect={'state':'not_observed','object_prototype_changed':None,
            'canary_inherited':None,'canary_own_property':None,'global_prototype_unchanged':None})
    VisibleBrowserExecutionBroker._validate_observation(ask_command,ask)


def test_claim_and_result_api_are_strict_and_return_no_raw_receipt(local_state, tmp_path):
    _engine, store, target, task, grant, _receipts, action = local_state
    broker = VisibleBrowserExecutionBroker(timeout_seconds=5)
    command_id = broker.prepare(task, action, grant, target)
    store.dispatch_local(task['id'], action['id'], grant, command_id=command_id)
    service = type('Service', (), {'store': store, 'browser_execution_broker': broker})()
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store
    app.state.audit_preflight_service = service
    try:
        with TestClient(app) as client:
            path = f"/api/audit/tasks/{task['id']}/browser-executions/{action['id']}"
            claimed = client.post(path + '/claim', json={'command_id': command_id})
            assert claimed.status_code == 200, claimed.text
            command = claimed.json()['command']
            receipt = {'command_id': command_id, 'command_token': command['command_token'],
                'status': 'completed', 'observation': valid_observation(command, target)}
            completed = client.post(path + '/result', json=receipt)
            assert completed.status_code == 200, completed.text
            assert completed.json() == {'accepted': True, 'status': 'completed', 'duplicate': False}
            extra = client.post(path + '/result', json={**receipt, 'debug': True})
            assert extra.status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_plan_receipt_hash_survives_visible_browser_action_and_observation(local_state):
    _engine,store,target,task,grant,_receipts,_first=local_state
    from app.audit_runtime_contract import _signature
    plan_body={'kind':'abstract_planner','plan':{'action':'ASSEMBLE'}}
    plan={'body':plan_body,'signature':_signature(plan_body)}
    spec=dict(LocalBrowserAdapter(None).specification(target,control='candidate'),
        plan_receipt_sha256=digest(plan_body))
    action=store.propose_action(task['id'],'plan-bound-browser-action',spec)
    broker=VisibleBrowserExecutionBroker(timeout_seconds=5)
    command_id=broker.prepare(task,action,grant,target,plan_receipt=plan)
    store.dispatch_local(task['id'],action['id'],grant,command_id=command_id)
    command=broker.claim(task['id'],action['id'],command_id,store)
    observation=valid_observation(command,target)
    observation['plan_receipt_sha256']=digest(plan_body)
    result={'command_id':command_id,'command_token':command['command_token'],
        'status':'completed','observation':observation}
    broker.complete(task['id'],action['id'],result,store)
    receipt=broker.wait(command_id)
    event=next(row['payload'] for row in store.event_list(task['id'])
        if row['type']=='action_observed' and row['payload']['action_id']==action['id'])
    assert receipt['body']['observation']['plan_receipt_sha256']==digest(plan_body)
    assert event['plan_receipt_sha256']==digest(plan_body)
    assert store.report(task['id'])['verdict']['status']=='not_evaluated'


def test_claimed_command_timeout_is_unknown_and_never_replayed(local_state):
    _engine, store, target, task, grant, _receipts, action = local_state
    broker, command = dispatched(local_state, timeout_seconds=1)
    with pytest.raises(TaskConflict, match='browser_execution_unknown_outcome'):
        broker._wait(command['command_id'], store)
    assert store.action_list(task['id'])[0]['status'] == 'unknown_outcome'
    stopped = [row for row in store.event_list(task['id'])
        if row['type'] == 'action_execution_stopped']
    assert stopped and stopped[-1]['payload']['outcome'] == 'unknown_outcome'
    store.control(task['id'], 'pause')
    store.control(task['id'], 'resume')
    with pytest.raises(TaskConflict, match='unreconciled'):
        store.claim_preflight(task['id'])


def test_visible_browser_execution_runs_in_real_electron_view_when_explicitly_enabled(tmp_path):
    """Live integration smoke for the visible Electron BrowserView, not model accuracy."""
    import os
    import shutil
    import socket
    import subprocess
    import threading
    import time
    from pathlib import Path
    from types import SimpleNamespace

    if os.environ.get('BBA_VISIBLE_BROWSER_E2E') != '1':
        pytest.skip('set BBA_VISIBLE_BROWSER_E2E=1 to run the isolated Docker + visible Electron smoke')
    if not shutil.which('node'):
        pytest.skip('Node runtime unavailable')

    import uvicorn
    from app.audit_browser_execution import VisibleBrowserExecutionBroker
    from app.audit_local_fixture import LocalFixture

    root = Path(__file__).resolve().parents[1]
    desktop = root / 'desktop'
    engine = create_engine('sqlite:///' + str(tmp_path / 'visible-browser-e2e.sqlite'),
        connect_args={'check_same_thread': False})
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    broker = VisibleBrowserExecutionBroker(timeout_seconds=30)
    api = FastAPI()
    api.include_router(router)
    api.dependency_overrides[get_audit_store] = lambda: store
    api.state.audit_preflight_service = SimpleNamespace(
        store=store, browser_execution_broker=broker)
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    sock.listen(32)
    api_origin = f'http://127.0.0.1:{sock.getsockname()[1]}'
    server = uvicorn.Server(uvicorn.Config(api, log_level='error', access_log=False, lifespan='off'))
    api_thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
    api_thread.start()
    target = None
    child = None
    stdout_handle = stderr_handle = None
    task = action = None
    command_id = None
    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(.05)
        assert server.started, 'temporary_loopback_api_unavailable'
        # Previously authorized disposable target: network-none, no mounts,
        # and only the fixed loopback relay/path allowlist.
        target = LocalFixture(matched_suite=True, relay_port=19791)
        task = store.create(target.origin)

        profile = tmp_path / 'electron-profile'
        profile.mkdir()
        configured_evidence = os.environ.get('BBA_SMOKE_EVIDENCE_DIR')
        evidence = Path(configured_evidence).resolve() if configured_evidence else tmp_path / 'visible-browser-evidence'
        if evidence.exists() and any(evidence.iterdir()):
            raise AssertionError('BBA_SMOKE_EVIDENCE_DIR must be empty for this isolated run')
        evidence.mkdir(parents=True, exist_ok=True)
        stdout_handle = (evidence / 'electron-stdout.txt').open('w', encoding='utf-8')
        stderr_handle = (evidence / 'electron-stderr.txt').open('w', encoding='utf-8')
        env = {key: value for key, value in os.environ.items() if not key.startswith('BBA_')}
        env.update({
            'BBA_DESKTOP_E2E': '1',
            'BBA_DESKTOP_TEST_USER_DATA_DIR': str(profile),
            'BBA_TASK_API_ORIGIN': api_origin,
            'BBA_SMOKE_EVIDENCE_DIR': str(evidence),
            'BBA_SMOKE_FOREGROUND_CAPTURE': '1',
            'BBA_SMOKE_VISIBLE_BROWSER_EXECUTION': '1',
            'BBA_SMOKE_VISIBLE_BROWSER_TASK_ID': task['id'],
            'BBA_SMOKE_EXPECTED_SOURCE_SHA256': target.script_sha256,
        })
        child = subprocess.Popen(['node', 'node_modules/electron/cli.js', '.', '--smoke'],
            cwd=desktop, env=env, stdout=stdout_handle, stderr=stderr_handle)

        ready_path = evidence / 'visible-browser-ready.json'
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline and child.poll() is None and not ready_path.is_file():
            time.sleep(.05)
        if child.poll() is not None:
            stderr_handle.flush()
            raise AssertionError('electron_exited_before_visible_browser_ready: ' +
                (evidence / 'electron-stderr.txt').read_text(encoding='utf-8', errors='replace')[-4000:])
        assert ready_path.is_file(), 'visible_browser_ready_timeout'
        ready = json.loads(ready_path.read_text(encoding='utf-8'))
        assert ready['browser_view_visible'] is True, 'browser_view_not_visible; probe_not_dispatched'

        # Test-only signed receipt shells satisfy task preflight. They are not
        # actual model forwards and are never used for model accuracy claims.
        current = store.get(task['id'])
        started = store.control(task['id'], 'start', expected_revision=current['revision'])
        receipts = []
        for slot in ('A', 'B'):
            body = {'kind': 'model_forward', 'slot': slot, 'forward_count': 1,
                'source_sha256': target.script_sha256}
            receipts.append({'body': body, 'signature': _signature(body)})
        grant = issue_preflight(started, target, receipts)
        active = store.transition(task['id'], 'discovering',
            expected_revision=started['revision'], preflight_receipt=grant)
        # A signed test-only plan receipt exercises the actual receipt-hash
        # transport through Electron; it is not a planner/model result.
        plan_body = {'kind': 'abstract_planner', 'task_id': task['id'],
            'synthetic_e2e_receipt': True}
        plan_receipt = {'body': plan_body, 'signature': _signature(plan_body)}
        plan_sha256 = digest(plan_body)
        action = store.propose_action(task['id'], 'visible-electron-smoke:' + str(uuid.uuid4()),
            dict(LocalBrowserAdapter(None).specification(target, control='candidate'),
                plan_receipt_sha256=plan_sha256))
        command_id = broker.prepare(active, action, grant, target, plan_receipt=plan_receipt)
        store.dispatch_local(task['id'], action['id'], grant, command_id=command_id)

        try:
            exit_code = child.wait(timeout=35)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=10)
            raise AssertionError('electron_visible_browser_smoke_timeout')
        report_path = evidence / 'visible-browser-execution-smoke.json'
        assert report_path.is_file(), 'visible_browser_smoke_report_missing: ' + \
            (evidence / 'electron-stderr.txt').read_text(encoding='utf-8', errors='replace')[-4000:]
        report = json.loads(report_path.read_text(encoding='utf-8'))
        assert exit_code == 0 and report.get('status') == 'passed', json.dumps(report, ensure_ascii=False)
        receipt = broker.wait(command_id)
        observation = receipt['body']['observation']
        assert store.action_list(task['id'])[0]['status'] == 'observed'
        assert observation['execution_surface'] == 'electron_visible_browserview'
        assert observation['browser_view_visible'] is True
        assert observation['browser_source_sha256'] == target.script_sha256
        assert observation['dialog_count'] == observation['expected_dialog_matches'] == 1
        assert observation['blocked_requests'] == 0
        assert observation['fresh_browser_context'] is True
        assert observation['plan_receipt_sha256'] == plan_sha256
        assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'
        (evidence / 'visible-browser-execution-e2e.json').write_text(json.dumps({
            'schema': 'bba-visible-electron-browser-execution-e2e-v1',
            'status': 'passed', 'task_id': task['id'], 'action_id': action['id'],
            'target_attestation': target.attestation,
            'synthetic_preflight_receipts': True, 'model_forwards': 0,
            'probe_actions': 1, 'action_status': 'observed',
            'execution_surface': observation['execution_surface'],
            'source_hash_match': observation['browser_source_sha256'] == target.script_sha256,
            'dialog_count': observation['dialog_count'],
            'expected_dialog_matches': observation['expected_dialog_matches'],
            'blocked_requests': observation['blocked_requests'],
            'fresh_browser_context': observation['fresh_browser_context'],
            'plan_receipt_sha256_roundtrip': observation['plan_receipt_sha256'] == plan_sha256,
            'verdict': 'not_evaluated', 'accuracy_evaluated': False,
            'screenshot': report.get('screenshot'),
        }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.wait(timeout=10)
        if command_id and task is not None:
            try:
                if store.action_list(task['id'])[0]['status'] == 'dispatched':
                    # Never replay or mask an ambiguous send; timeout persists
                    # the actual not-started/unknown disposition if needed.
                    broker._wait(command_id, store)
            except Exception:
                pass
        if stdout_handle is not None:
            stdout_handle.close()
        if stderr_handle is not None:
            stderr_handle.close()
        if target is not None:
            target.close()
        server.should_exit = True
        api_thread.join(5)
        sock.close()
        engine.dispose()
        api.dependency_overrides.clear()


def test_visible_browser_matched_suite_runs_in_real_electron_view_when_explicitly_enabled(tmp_path):
    """Seven same-task evaluator roles use fresh visible Chromium contexts and the typed oracle."""
    import os
    import shutil
    import socket
    import subprocess
    import threading
    import time
    import urllib.request
    from pathlib import Path
    from types import SimpleNamespace

    if os.environ.get('BBA_VISIBLE_BROWSER_SUITE_E2E') != '1':
        pytest.skip('set BBA_VISIBLE_BROWSER_SUITE_E2E=1 for the isolated seven-role Electron + oracle suite')
    if not shutil.which('node'):
        pytest.skip('Node runtime unavailable')

    import uvicorn

    root = Path(__file__).resolve().parents[1]
    desktop = root / 'desktop'
    packaged_executable = resolve_packaged_executable(root, desktop)
    electron_smoke_command = ([str(packaged_executable), '--smoke'] if packaged_executable else
        ['node', 'node_modules/electron/cli.js', '.', '--smoke'])
    engine = create_engine('sqlite:///' + str(tmp_path / 'visible-browser-suite.sqlite'),
        connect_args={'check_same_thread': False})
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    broker = VisibleBrowserExecutionBroker(timeout_seconds=90)
    api = FastAPI()
    api.include_router(router)
    api.dependency_overrides[get_audit_store] = lambda: store
    api.state.audit_preflight_service = SimpleNamespace(
        store=store, browser_execution_broker=broker)
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    sock.listen(32)
    api_origin = f'http://127.0.0.1:{sock.getsockname()[1]}'
    server = uvicorn.Server(uvicorn.Config(api, log_level='error', access_log=False, lifespan='off'))
    api_thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
    api_thread.start()
    target = None
    owned_container_names = []
    child = None
    stdout_handle = stderr_handle = None
    pending_command_id = pending_action_id = None
    task = None
    configured_evidence = os.environ.get('BBA_SMOKE_EVIDENCE_DIR')
    evidence = Path(configured_evidence).resolve() if configured_evidence else tmp_path / 'visible-browser-suite-evidence'
    suite_profile = os.environ.get('BBA_VISIBLE_BROWSER_SUITE_PROFILE', 'dom')
    if suite_profile not in {'dom', 'prototype'}:
        raise AssertionError('unsupported_visible_browser_suite_profile')
    prototype_suite = suite_profile == 'prototype'
    report = {
        'schema': 'bba-visible-electron-matched-suite-e2e-v1',
        'status': 'running', 'purpose': 'disposable_evaluator_only',
        'training': False, 'model_forwards': 0, 'synthetic_preflight_receipts': True,
        'accuracy_evaluated': False, 'model_detection_claim': False,
        'external_target_contacted': False, 'existing_postgres_touched': False,
        'user_chrome_profile_touched': False,
        'execution_surface': 'electron_visible_browserview',
        'fixture_profile': ('prototype_matched_suite_v1' if prototype_suite
            else 'dom_matched_suite_v1'),
        'expected_actions': 7,
        'lane_counts': {'candidate': 2, 'reference': 2, 'negative': 2, 'ASK': 1},
        'runs': [],
    }

    def request(route, body=None):
        data = json.dumps(body).encode('utf-8') if body is not None else None
        req = urllib.request.Request(api_origin + route, data=data,
            headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=30) as response:
            raw = response.read()
            return response.status, json.loads(raw) if raw else None

    def preflight_receipts(current_target):
        receipts = []
        for slot in ('A', 'B'):
            body = {'kind': 'model_forward', 'slot': slot, 'forward_count': 1,
                'source_sha256': current_target.script_sha256}
            receipts.append({'body': body, 'signature': _signature(body)})
        return receipts

    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(.05)
        assert server.started, 'temporary_loopback_api_unavailable'
        target = (LocalFixture(prototype_suite=True, relay_port=19791) if prototype_suite
            else LocalFixture(matched_suite=True, relay_port=19791))
        owned_container_names.append(target.name)
        task = store.create(target.origin)
        report['task_id'] = task['id']

        profile = tmp_path / 'electron-suite-profile'
        profile.mkdir()
        if evidence.exists() and any(evidence.iterdir()):
            raise AssertionError('BBA_SMOKE_EVIDENCE_DIR must be empty for this isolated run')
        evidence.mkdir(parents=True, exist_ok=True)
        stdout_handle = (evidence / 'electron-stdout.txt').open('w', encoding='utf-8')
        stderr_handle = (evidence / 'electron-stderr.txt').open('w', encoding='utf-8')
        env = {key: value for key, value in os.environ.items() if not key.startswith('BBA_')}
        env.update({
            'BBA_DESKTOP_E2E': '1',
            'BBA_DESKTOP_TEST_USER_DATA_DIR': str(profile),
            'BBA_TASK_API_ORIGIN': api_origin,
            'BBA_SMOKE_EVIDENCE_DIR': str(evidence),
            'BBA_SMOKE_FOREGROUND_CAPTURE': '1',
            'BBA_SMOKE_VISIBLE_BROWSER_EXECUTION': '1',
            'BBA_SMOKE_VISIBLE_BROWSER_MATCHED_SUITE_E2E': '1',
            'BBA_SMOKE_VISIBLE_BROWSER_ACTION_COUNT': '7',
            'BBA_SMOKE_VISIBLE_BROWSER_WAIT_FOR_ORACLE': '1',
            'BBA_SMOKE_VISIBLE_BROWSER_REPORT_EXPORT': '1',
            'BBA_SMOKE_TASK_REPORT_EXPORT': '1',
            'BBA_SMOKE_TASK_REPORT_EXPORT_FORMAT': 'html',
            'BBA_SMOKE_VISIBLE_BROWSER_WAIT_MS': '300000',
            'BBA_SMOKE_VISIBLE_BROWSER_TASK_ID': task['id'],
            'BBA_SMOKE_EXPECTED_SOURCE_SHA256': target.script_sha256,
        })
        child = subprocess.Popen(electron_smoke_command,
            cwd=desktop, env=env, stdout=stdout_handle, stderr=stderr_handle)

        ready_path = evidence / 'visible-browser-ready.json'
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline and child.poll() is None and not ready_path.is_file():
            time.sleep(.05)
        if child.poll() is not None:
            stderr_handle.flush()
            raise AssertionError('electron_exited_before_visible_browser_ready: ' +
                (evidence / 'electron-stderr.txt').read_text(encoding='utf-8', errors='replace')[-4000:])
        assert ready_path.is_file(), 'visible_browser_ready_timeout'
        ready = json.loads(ready_path.read_text(encoding='utf-8'))
        assert ready['browser_view_visible'] is True
        assert ready['target_origin'] == target.origin

        from app.audit_fixture_profiles import matched_suite_role_sequence
        role_sequence = matched_suite_role_sequence(target.attestation['fixture_profile'])
        role_to_lane = {
            'dom_submit_candidate': 'candidate',
            'dom_submit_reference': 'reference',
            'dom_submit_hard_negative': 'negative',
            'prototype_submit_candidate': 'candidate',
            'prototype_submit_reference': 'reference',
            'prototype_submit_hard_negative': 'negative',
            'observe_only': 'ASK',
        }
        replay_counts = {lane: 0 for lane in ('candidate', 'reference', 'negative', 'ASK')}
        adapter = PrototypeEffectBrowserAdapter() if prototype_suite else LocalBrowserAdapter(None)
        context_refs = set()
        generations = set()
        for role_ref in role_sequence:
            lane = role_to_lane[role_ref]
            replay_counts[lane] += 1
            replay = replay_counts[lane]
            if report['runs']:
                target.close()
                target = (LocalFixture(prototype_suite=True, relay_port=19791)
                    if prototype_suite else LocalFixture(matched_suite=True, relay_port=19791))
                owned_container_names.append(target.name)
                current = store.get(task['id'])
                paused = store.control(task['id'], 'pause', expected_revision=current['revision'])
                current = store.control(task['id'], 'resume', expected_revision=paused['revision'])
            else:
                current = store.control(task['id'], 'start',
                    expected_revision=store.get(task['id'])['revision'])
            receipts = preflight_receipts(target)
            grant = issue_preflight(current, target, receipts)
            current = store.transition(task['id'], 'discovering',
                expected_revision=current['revision'], preflight_receipt=grant)
            current = store.transition(task['id'], 'analyzing', expected_revision=current['revision'])
            current = store.transition(task['id'], 'validating', expected_revision=current['revision'])

            control = 'ask' if lane == 'ASK' else lane
            spec = adapter.specification(target, ask=lane == 'ASK', control=control)
            assert spec['role_ref'] == role_ref
            action = store.propose_action(task['id'],
                f'electron-visible-matched-suite:{lane}:{replay}', spec)
            command_id = broker.prepare(current, action, grant, target)
            pending_command_id, pending_action_id = command_id, action['id']
            store.dispatch_local(task['id'], action['id'], grant, command_id=command_id)
            receipt = broker.wait(command_id)
            pending_command_id = pending_action_id = None
            observation = receipt['body']['observation']
            assert observation['execution_surface'] == 'electron_visible_browserview'
            assert observation['browser_source_sha256'] == target.script_sha256
            assert observation['browser_view_visible'] is True
            assert observation['fresh_browser_context'] is True
            assert observation['blocked_requests'] == 0
            assert observation['submitted'] is (lane != 'ASK')
            assert observation['browser_context_ref'] not in context_refs
            assert observation['browser_view_generation'] not in generations
            context_refs.add(observation['browser_context_ref'])
            generations.add(observation['browser_view_generation'])
            report['runs'].append({
                'lane': lane, 'replay': replay, 'task_id': task['id'],
                'role_ref': role_ref,
                'action_id': action['id'], 'container_id': target.attestation['container_id'],
                'target_attestation': target.attestation,
                'execution_surface': observation['execution_surface'],
                'browser_context_ref': observation['browser_context_ref'],
                'browser_view_generation': observation['browser_view_generation'],
                'submitted': observation['submitted'],
                'dialog_count': observation['dialog_count'],
                'expected_dialog_matches': observation['expected_dialog_matches'],
                'result_text_is_canary': observation['result_text_is_canary'],
                'blocked_requests': observation['blocked_requests'],
                'fresh_browser_context': observation['fresh_browser_context'],
                'evidence_sha256': digest(receipt['body']),
            })

        code, evaluated = request(f"/api/audit/tasks/{task['id']}/evaluate-local-matched-suite", {})
        if code != 200 or evaluated.get('status') != 'completed_evaluation_only':
            raise AssertionError('independent_typed_oracle_suite_blocked: ' + json.dumps(evaluated))
        code, durable_report = request(f"/api/audit/tasks/{task['id']}/report")
        if code != 200 or durable_report['verdict']['status'] != 'confirmed_positive':
            raise AssertionError('durable_task_report_missing_typed_oracle_suite')
        assert evaluated['suite']['effect_gate'] == 'passed'
        if prototype_suite:
            assert evaluated['suite']['oracle_suite_schema'] == 'prototype_object_effect_suite_v1'
            assert evaluated['suite']['effect_type'] == 'prototype_mutation_object_scoped'
            assert evaluated['suite']['global_object_prototype_changed'] is False
        else:
            assert evaluated['suite']['task_report_gate'] == 'ready'
            assert evaluated['suite']['model_autonomous_gate'] == 'blocked'
        oracle_receipt = evaluated['suite']['verification_receipt']['body']
        assert oracle_receipt['matched_negative_violation_count'] == 0
        assert oracle_receipt['case_statuses'] == {
            'candidate': 'confirmed_positive', 'reference': 'confirmed_positive',
            'negative': 'matched_negative', 'ASK': 'not_evaluated'}
        assert len(durable_report['model_receipts']) == 0

        try:
            exit_code = child.wait(timeout=60)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=10)
            raise AssertionError('electron_visible_matched_suite_smoke_timeout')
        smoke_path = evidence / 'visible-browser-execution-smoke.json'
        assert smoke_path.is_file(), 'visible_browser_suite_smoke_report_missing'
        smoke_report = json.loads(smoke_path.read_text(encoding='utf-8'))
        assert exit_code == 0 and smoke_report.get('status') == 'passed', json.dumps(smoke_report, ensure_ascii=False)
        assert smoke_report['matched_suite_e2e'] is True
        assert smoke_report['action_count_expected'] == smoke_report['action_count_observed'] == 7
        assert smoke_report['automation_ui']['visibleExecutionCount'] == 7
        assert smoke_report['service_readiness']['task_api_status'] == 'ready'
        assert '任务 API 可达' in smoke_report['service_readiness']['label']
        assert smoke_report['final_verdict'] == durable_report['verdict']['status'] == 'confirmed_positive'
        assert smoke_report['final_report_ui']['findingReportVisible'] is True
        assert smoke_report['final_report_ui']['findingReportState'] == 'confirmed'
        assert smoke_report['final_report_ui']['findingReportInViewport'] is True
        finding_text = smoke_report['final_report_ui']['findingReportText']
        expected_effect_text = ('目标对象的原型修改效果已在隔离靶场中复现'
            if prototype_suite else 'DOM 脚本执行效果已在隔离靶场中复现')
        assert expected_effect_text in finding_text
        if prototype_suite:
            assert '全局 Object.prototype 未改变' in finding_text
        assert 'Oracle' not in finding_text and 'typed effect' not in finding_text
        assert '匹配阴性' in finding_text and '误报 0' in finding_text
        assert '生产漏洞：未确认' in finding_text and '模型准确率' in finding_text
        assert smoke_report['final_report_screenshot'] == 'visible-browser-final-report-window.png'
        assert (evidence / smoke_report['final_report_screenshot']).is_file()
        export_receipt = smoke_report['final_report_export']
        assert export_receipt['file'] == 'task-evidence-report.html'
        assert export_receipt['format'] == 'html' and export_receipt['bytes'] > 0
        assert all(export_receipt['security'].values())
        assert all(export_receipt['content'].values())
        exported_report = (evidence / export_receipt['file']).read_text(encoding='utf-8')
        assert "default-src 'none'" in exported_report
        assert not re.search(r'<(?:script|iframe|object|embed)\b', exported_report, re.I)
        expected_export_title = ('对象作用域原型修改效果' if prototype_suite else 'DOM 脚本执行效果')
        assert f'效果类型：{expected_export_title}' in exported_report
        assert '产品漏洞确认：否' in exported_report and '模型准确率' in exported_report
        if prototype_suite:
            assert ('全局 Object.prototype 未改变' in exported_report or
                '全局 Object.prototype 未变化' in exported_report)
        report.update(status='completed_evaluation_only', oracle_suite=evaluated['suite'],
            task_verdict=durable_report['verdict']['status'], task_report=durable_report,
            action_count_observed=len(report['runs']), unique_browser_contexts=len(context_refs),
            unique_browser_view_generations=len(generations),
            negative_violations=oracle_receipt['matched_negative_violation_count'],
            accuracy_evaluated=False, model_detection_claim=False,
            browser_smoke={'status': smoke_report['status'], 'screenshot': smoke_report.get('screenshot'),
                'visible_execution_count': smoke_report['automation_ui']['visibleExecutionCount'],
                'final_verdict': smoke_report['final_verdict'],
                'final_report_screenshot': smoke_report['final_report_screenshot']})
    except BaseException as error:
        report.update(status='incomplete_preserved_failure',
            failure_type=type(error).__name__,
            failure_code=str(error)[:240])
        raise
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.wait(timeout=10)
        if pending_command_id and task is not None:
            try:
                broker._wait(pending_command_id, store)
            except Exception:
                pass
        if stdout_handle is not None:
            stdout_handle.close()
        if stderr_handle is not None:
            stderr_handle.close()
        if target is not None:
            try:
                target.close()
            except Exception:
                report['fixture_cleanup'] = 'failed'
        server.should_exit = True
        api_thread.join(5)
        sock.close()
        report['temporary_api_stopped'] = not api_thread.is_alive()
        try:
            remaining_names = subprocess.run(['docker', 'ps', '-a', '--format', '{{.Names}}'],
                capture_output=True, text=True, timeout=10, check=True).stdout.splitlines()
            report['owned_fixture_containers_remaining'] = [name for name in owned_container_names
                if name in remaining_names]
        except Exception:
            report['owned_fixture_cleanup_state'] = 'unavailable'
        report['report_sha256'] = digest(report)
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / 'visible-browser-matched-suite-e2e.json').write_text(
            json.dumps(report, indent=2), encoding='utf-8')
        engine.dispose()
        api.dependency_overrides.clear()


def test_live_preflight_reaches_the_same_visible_chromium_when_explicitly_enabled(tmp_path):
    """Live integration: DeepSeek Agent -> task-bound preflight -> visible action and receipt-based UI summary."""
    import os
    import shutil
    import socket
    import subprocess
    import threading
    import time
    import urllib.error
    import urllib.request
    from pathlib import Path

    if os.environ.get('BBA_VISIBLE_BROWSER_LIVE_PREFLIGHT_E2E') != '1':
        pytest.skip('set BBA_VISIBLE_BROWSER_LIVE_PREFLIGHT_E2E=1 for live local-model/DeepSeek/visible-browser integration')
    if not shutil.which('node'):
        pytest.skip('Node runtime unavailable')

    live_profile=os.environ.get('BBA_VISIBLE_BROWSER_LIVE_PROFILE','dom_form')
    if live_profile not in {'dom_form','source_post','dom_post','prototype','active_sql_get','active_sql_post'}:
        raise AssertionError('unsupported_live_visible_profile')
    active_sql_get=live_profile=='active_sql_get'
    active_sql_post=live_profile=='active_sql_post'
    active_sql_fixture=active_sql_get or active_sql_post
    active_sql_method='GET' if active_sql_get else 'POST'
    active_sql_label=f'SQL {active_sql_method}'
    default_relay_port=19793 if active_sql_fixture or live_profile=='prototype' else 19791
    try:
        relay_port=int(os.environ.get('BBA_VISIBLE_BROWSER_LIVE_RELAY_PORT',str(default_relay_port)))
    except ValueError as error:
        raise AssertionError('invalid_live_fixture_relay_port') from error
    if relay_port not in {19791,19793}:
        raise AssertionError('live_fixture_relay_port_outside_loopback_allowlist')
    force_page_analysis=os.environ.get('BBA_VISIBLE_BROWSER_LIVE_FORCE_PAGE_ANALYSIS')=='1'
    agent_prompt=os.environ.get('BBA_VISIBLE_BROWSER_LIVE_AGENT_PROMPT')
    require_agent_analysis=os.environ.get('BBA_VISIBLE_BROWSER_LIVE_REQUIRE_AGENT_ANALYSIS')=='1'
    require_http_history=os.environ.get('BBA_VISIBLE_BROWSER_LIVE_REQUIRE_HTTP_HISTORY')=='1'
    if require_http_history:
        require_agent_analysis=True
    matched_suite_enabled=os.environ.get('BBA_VISIBLE_BROWSER_LIVE_MATCHED_SUITE_E2E')=='1'
    create_task_via_ui=os.environ.get('BBA_VISIBLE_BROWSER_LIVE_CREATE_TASK_VIA_UI')=='1'
    if agent_prompt is not None and (not agent_prompt.strip() or len(agent_prompt)>1200):
        raise AssertionError('invalid_live_agent_prompt')
    if force_page_analysis and agent_prompt is not None:
        raise AssertionError('forced_and_custom_live_agent_prompts_are_mutually_exclusive')
    if require_agent_analysis and (force_page_analysis or agent_prompt is None):
        raise AssertionError('unforced_agent_analysis_requires_custom_prompt')
    if matched_suite_enabled and live_profile not in {'dom_form','dom_post','prototype'}:
        raise AssertionError('live_matched_suite_requires_reviewed_browser_profile')
    if create_task_via_ui:
        dom_ui_task_profile=(matched_suite_enabled and live_profile in {'dom_form','dom_post','prototype'})
        active_sql_ui_task_profile=(active_sql_fixture and not matched_suite_enabled)
        if relay_port!=19793 or not (dom_ui_task_profile or active_sql_ui_task_profile):
            raise AssertionError('ui_task_creation_requires_reviewed_local_profile_on_19793')

    from app.audit_abstract_planner import AbstractPlanner
    from app.audit_browser_execution import VisibleBrowserExecutionBroker
    from app.audit_browser_http_execution import VisibleBrowserHttpExecutionBroker
    from app.audit_local_fixture import LocalFixture
    from app.audit_preflight_worker import PreflightWorkerService
    from app.llm_client import LLM_API_KEY, LLM_MODEL

    if not LLM_API_KEY or LLM_MODEL != 'DeepSeek-V4-Flash-0731':
        pytest.skip('live path requires the configured DeepSeek-V4-Flash-0731 provider')

    class LiveDeepSeekPlanner(AbstractPlanner):
        @staticmethod
        def _label(receipt):
            body = dict(receipt['body'])
            body['planner_source'] = 'real_deepseek'
            return {'body': body, 'signature': _signature(body)}

        def plan(self, task, capture, receipts):
            return self._label(super().plan(task, capture, receipts))

        def plan_feedback(self, store, task_id, capture, receipts, parent_plan, execution):
            return self._label(super().plan_feedback(
                store, task_id, capture, receipts, parent_plan, execution))

    root = Path(__file__).resolve().parents[1]
    desktop = root / 'desktop'
    engine = create_engine('sqlite:///' + str(tmp_path / 'live-visible-preflight.sqlite'),
        connect_args={'check_same_thread': False})
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    browser_profile=live_profile in {'dom_form','dom_post','prototype'}
    broker = VisibleBrowserExecutionBroker(timeout_seconds=30) if browser_profile else None
    http_broker = VisibleBrowserHttpExecutionBroker(timeout_seconds=30) if live_profile in {
        'source_post','active_sql_get','active_sql_post'} else None
    service = PreflightWorkerService(store, tmp_path / 'model-logs',
        planner_factory=LiveDeepSeekPlanner, dispatch_local_fixture_probes=True,
        browser_execution_broker=broker,browser_http_execution_broker=http_broker,
        run_matched_oracle_suite=matched_suite_enabled)
    api = FastAPI()
    api.include_router(router)
    api.dependency_overrides[get_audit_store] = lambda: store
    api.state.audit_preflight_service = service
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    sock.listen(32)
    api_origin = f'http://127.0.0.1:{sock.getsockname()[1]}'
    import uvicorn
    # This harness exposes only HTTP/SSE task routes, not WebSocket endpoints.
    # Keep its local API independent of optional websocket protocol packages.
    server = uvicorn.Server(uvicorn.Config(
        api, log_level='error', access_log=False, lifespan='off', ws='none'))
    api_thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
    api_thread.start()
    target = None
    target_container_id = None
    child = None
    stdout_handle = stderr_handle = None
    evidence = None
    task_id = None
    worker_result = None
    result = {
        'schema': 'bba-live-visible-preflight-e2e-v1', 'status': 'running',
        'purpose': 'authorized_disposable_fixture_engineering_only',
        'configured_deepseek_model': LLM_MODEL, 'deepseek_invoked': True,
        'model_profile': 'legacy_v1_cpu_engineering_only',
        'independent_oracle': 'not_run', 'verdict': 'not_evaluated',
        'accuracy_evaluated': False, 'training': False,'fixture_profile':live_profile,
        'matched_oracle_suite_enabled':matched_suite_enabled,
        'external_target_contacted': False, 'existing_postgres_touched': False,
        'user_chrome_profile_touched': False,
    }
    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(.05)
        assert server.started, 'temporary_loopback_api_unavailable'
        target = (LocalFixture(active_probe_sql_post=True,relay_port=relay_port) if active_sql_post else
            LocalFixture(active_probe_sql_get=True,relay_port=relay_port) if active_sql_get else
            LocalFixture(prototype_suite=True,relay_port=relay_port) if live_profile=='prototype' else
            LocalFixture(matched_suite=True,relay_port=relay_port) if live_profile=='dom_form' else
            LocalFixture(post_dom_suite=True,relay_port=relay_port) if live_profile=='dom_post' else
            LocalFixture(http_post_suite=True,relay_port=relay_port))
        target_container_id = target.container_id
        result['target_origin'] = target.origin
        result['target_attestation'] = target.attestation

        def post_json(path, body):
            request = urllib.request.Request(api_origin + path,
                data=json.dumps(body).encode('utf-8'),
                headers={'Content-Type': 'application/json'}, method='POST')
            try:
                with urllib.request.urlopen(request, timeout=15) as response:
                    return response.status, json.loads(response.read())
            except urllib.error.HTTPError as error:
                return error.code, json.loads(error.read())

        if create_task_via_ui:
            # The app must create this fresh task via its actual address-bar
            # button; no task ID is supplied to Electron in this mode.
            task_id = None
            result['task_creation_source'] = 'ui_create_button'
        else:
            status, created = post_json('/api/audit/tasks', {
                'target_url': target.origin, 'mode': 'website_frontend_only',
                'max_actions': 20 if active_sql_fixture else 10 if matched_suite_enabled else 4})
            assert status == 202, 'task_create_failed'
            task_id = created['id']
            result['task_id'] = task_id

        profile = tmp_path / 'electron-profile'
        profile.mkdir()
        configured_evidence = os.environ.get('BBA_VISIBLE_BROWSER_LIVE_EVIDENCE_DIR')
        evidence = (Path(configured_evidence).resolve() if configured_evidence
            else tmp_path / 'live-visible-browser-evidence')
        if evidence.exists() and any(evidence.iterdir()):
            raise AssertionError('BBA_VISIBLE_BROWSER_LIVE_EVIDENCE_DIR must be empty')
        evidence.mkdir(parents=True, exist_ok=True)
        stdout_handle = (evidence / 'electron-stdout.txt').open('w', encoding='utf-8')
        stderr_handle = (evidence / 'electron-stderr.txt').open('w', encoding='utf-8')
        # The target window needs no model credentials or proxy configuration.
        env = {key: value for key, value in os.environ.items()
            if not key.startswith('BBA_') and 'API_KEY' not in key.upper()
            and 'TOKEN' not in key.upper() and not key.lower().endswith('_proxy')}
        env.update({
            'BBA_DESKTOP_E2E': '1',
            'BBA_DESKTOP_TEST_USER_DATA_DIR': str(profile),
            'BBA_TASK_API_ORIGIN': api_origin,
            'BBA_SMOKE_EVIDENCE_DIR': str(evidence),
            'BBA_SMOKE_FOREGROUND_CAPTURE': '1',
            'BBA_SMOKE_NO_SCREENSHOTS': '1',
            'BBA_SMOKE_VISIBLE_BROWSER_EXECUTION': '1',
            'BBA_SMOKE_VISIBLE_BROWSER_FEEDBACK_E2E': '0' if active_sql_fixture else '1',
            'BBA_SMOKE_VISIBLE_BROWSER_ACTION_COUNT': '14' if active_sql_fixture else '7' if matched_suite_enabled else '2',
            'BBA_SMOKE_VISIBLE_BROWSER_MATCHED_SUITE_E2E': '1' if matched_suite_enabled else '0',
            'BBA_SMOKE_VISIBLE_BROWSER_CREATE_TASK_VIA_UI': '1' if create_task_via_ui else '0',
            'BBA_SMOKE_VISIBLE_BROWSER_TASK_TARGET_URL': target.origin + '/' if create_task_via_ui else '',
            'BBA_SMOKE_VISIBLE_PREFLIGHT': '0',
            'BBA_SMOKE_AGENT_PREFLIGHT_CHAT': '1',
            'BBA_SMOKE_VISIBLE_HTTP_EXECUTION': '1' if live_profile in {'source_post','active_sql_get','active_sql_post'} else '0',
            'BBA_SMOKE_VISIBLE_SQL_GET_E2E': '1' if active_sql_get else '0',
            'BBA_SMOKE_VISIBLE_SQL_POST_E2E': '1' if active_sql_post else '0',
            # A real feedback replan can take one full provider call and then
            # create a fresh Chromium peer; the matched suite adds six more
            # evaluator contexts. Keep the whole bounded lane within five
            # minutes; each browser action still has its own 30-second deadline.
            'BBA_SMOKE_VISIBLE_BROWSER_WAIT_MS': '300000',
            'BBA_SMOKE_VISIBLE_BROWSER_WAIT_FOR_ORACLE': '1' if matched_suite_enabled else '0',
            'BBA_SMOKE_VISIBLE_BROWSER_REPORT_EXPORT': '1' if matched_suite_enabled else '0',
            'BBA_SMOKE_TASK_REPORT_EXPORT': '1' if active_sql_fixture or matched_suite_enabled else '0',
            'BBA_SMOKE_TASK_REPORT_EXPORT_FORMAT': 'html' if matched_suite_enabled else 'md',
            'BBA_SMOKE_EXPECTED_SOURCE_SHA256': target.script_sha256,
            'NO_PROXY': 'localhost,127.0.0.1,::1',
        })
        if task_id is not None:
            env['BBA_SMOKE_VISIBLE_BROWSER_TASK_ID'] = task_id
        if force_page_analysis:
            env['BBA_SMOKE_AGENT_PREFLIGHT_CHAT_PROMPT']=(
                    '用户已明确授权：只对当前已登记的本机 network-none disposable fixture 执行一次 '
                    'run_authorized_preflight；不授权任何其他目标。请严格分两步：第一步只调用 '
                    'analyze_current_page 读取当前页；第二步在收到实际反馈后调用一次 '
                    'run_authorized_preflight。可在两步之间最多只读检查一次 HTTP 历史；不要再次询问授权、'
                    '不要导航或重复动作。预检候选不是生产漏洞确认。')
        elif agent_prompt is not None:
            env['BBA_SMOKE_AGENT_PREFLIGHT_CHAT_PROMPT']=agent_prompt
        packaged = resolve_packaged_executable(root, desktop)
        command = ([str(packaged), '--smoke'] if packaged else
            ['node', 'node_modules/electron/cli.js', '.', '--smoke'])
        child = subprocess.Popen(command, cwd=desktop, env=env,
            stdout=stdout_handle, stderr=stderr_handle)

        ready_path = evidence / 'visible-browser-ready.json'
        deadline = time.monotonic() + 90
        ready = None
        ready_read_error = None
        while time.monotonic() < deadline and child.poll() is None:
            if ready_path.is_file():
                try:
                    candidate = json.loads(ready_path.read_text(encoding='utf-8'))
                    if isinstance(candidate, dict):
                        ready = candidate
                        break
                    ready_read_error = 'ready_report_not_object'
                except (OSError, json.JSONDecodeError) as error:
                    # Node's fs.writeFile creates/truncates the path before its
                    # asynchronous write completes. Wait for a complete JSON
                    # document instead of misclassifying that short window.
                    ready_read_error = type(error).__name__
            time.sleep(.05)
        if ready is None:
            stderr_handle.flush()
            stderr_tail = (evidence / 'electron-stderr.txt').read_text(
                encoding='utf-8', errors='replace')[-4000:]
            failure = 'electron_exited_before_visible_browser_ready' if child.poll() is not None else \
                'visible_browser_ready_timeout_or_incomplete_json'
            raise AssertionError(f'{failure}: last_read={ready_read_error!r}; stderr={stderr_tail}')
        assert ready['browser_view_visible'] is True, 'browser_view_not_visible; task_not_started'
        if create_task_via_ui:
            task_id=ready.get('task_id')
            assert isinstance(task_id,str) and task_id, 'ui_created_task_id_missing_from_browser_ready'
            ui_created_task=store.get(task_id)
            assert ui_created_task['target_origin']==target.origin
            assert ui_created_task['status']=='created'
            result['task_id']=task_id
            result['task_creation_source']='ui_create_button'
            result['ui_task_creation']={'task_id':task_id,'target_origin':ui_created_task['target_origin'],
                'status':ui_created_task['status'],'max_actions':ui_created_task['config']['max_actions'],
                'browser_ready_task_id_matches':ready.get('task_id')==task_id}

        # The normal chat tool captures the visible BrowserView and submits
        # that exact source/response-bound capture through the trusted preflight.
        startup_deadline = time.monotonic() + 480
        preflight_dispatch_deadline = None
        while task_id not in service.jobs and child.poll() is None:
            current_events=store.event_list(task_id,limit=200)
            if any(row['type'] in {'deepseek_agent_plan_failed','deepseek_chat_failed'}
                    for row in current_events):
                break
            if preflight_dispatch_deadline is None and any(
                    row['type']=='deepseek_agent_plan_completed' and
                    row['payload'].get('tool_name')=='run_authorized_preflight' and
                    row['payload'].get('decision')=='call_tool' for row in current_events):
                # Once the authorized plan is durably recorded, only local
                # adapter preflight remains; bound that dispatch separately
                # instead of timing out while DeepSeek/Model B is still working.
                preflight_dispatch_deadline=time.monotonic()+60
            deadline=preflight_dispatch_deadline or startup_deadline
            if time.monotonic()>=deadline:
                break
            time.sleep(.05)
        if task_id not in service.jobs:
            current_events=store.event_list(task_id,limit=200)
            terminal=[{'type':row['type'],'failure_class':row['payload'].get('failure_class') or
                row['payload'].get('error_class'),'tool_name':row['payload'].get('tool_name')}
                for row in current_events if row['type'] in {'deepseek_agent_plan_failed',
                    'deepseek_agent_tool_failed','deepseek_chat_failed'}]
            raise AssertionError('agent_chat_did_not_start_authorized_preflight:'+json.dumps({
                'task_status':store.get(task_id)['status'],'terminal_events':terminal,
                'wait_phase':'local_adapter_dispatch' if preflight_dispatch_deadline else 'agent_plan_or_model_observation'},ensure_ascii=False))
        job = service.jobs[task_id]
        deadline = time.monotonic() + 320
        while time.monotonic() < deadline and not job.done() and child.poll() is None:
            time.sleep(.1)

        if job.done():
            worker_result = job.result()
        elif child.poll() is not None:
            # The smoke window can exit as soon as the durable browser receipt
            # exists; let the worker finish its feedback replan even when the
            # UI smoke itself reports a contract failure, then surface that
            # actual failure instead of mislabelling it as a timeout.
            try:
                worker_result = job.result(timeout=180)
            except Exception as error:
                smoke_path=evidence/'visible-browser-execution-smoke.json'
                smoke=(json.loads(smoke_path.read_text(encoding='utf-8'))
                    if smoke_path.is_file() else {'missing_smoke_report':True})
                raise AssertionError('visible_browser_worker_after_electron_exit_failed:'+
                    json.dumps({'error':type(error).__name__,'smoke':smoke},ensure_ascii=False)) from error
            smoke_path=evidence/'visible-browser-execution-smoke.json'
            smoke=(json.loads(smoke_path.read_text(encoding='utf-8'))
                if smoke_path.is_file() else {'missing_smoke_report':True})
            if child.returncode!=0 or smoke.get('status')!='passed':
                raise AssertionError('electron_visible_browser_smoke_failed:'+json.dumps({
                    'exit_code':child.returncode,'smoke':smoke},ensure_ascii=False))
        else:
            raise AssertionError('live_preflight_or_visible_browser_timed_out')
        if matched_suite_enabled and worker_result.get('status')!='matched_suite_completed_evaluation_only':
            if child.poll() is None:
                child.terminate();child.wait(timeout=10)
            raise AssertionError('matched_oracle_suite_worker_did_not_complete:'+json.dumps({
                'worker_result':worker_result,'task_status':store.get(task_id)['status'],
                'action_roles':[row['spec'].get('role_ref') for row in store.action_list(task_id)]},
                ensure_ascii=False))
        result['worker_status'] = worker_result.get('status')
        result['worker_failure_class'] = worker_result.get('failure_class')
        result['worker_independent_oracle_status']=worker_result.get('independent_oracle_status')
        result['worker_oracle_effect_gate']=worker_result.get('oracle_effect_gate')
        if matched_suite_enabled:
            assert result['worker_independent_oracle_status']=='confirmed_positive'
            assert result['worker_oracle_effect_gate']=='passed'
        actions = store.action_list(task_id)
        if not actions:
            report = store.report(task_id)
            plans = report.get('abstract_plan_receipts', [])
            latest_plan = plans[-1] if plans else {}
            result['plan_action'] = plans[-1].get('plan', {}).get('action') if plans else None
            result['plan_source'] = plans[-1].get('planner_source') if plans else None
            result['plan_ask_fields'] = latest_plan.get('plan', {}).get('ask_fields', [])
            result['plan_missing_axes'] = latest_plan.get('missing_axes', [])
            result['plan_nonblocking_unknown_axes'] = latest_plan.get('nonblocking_unknown_axes', [])
            result['available_strategy_count'] = len(latest_plan.get('available_strategies', []))
            result['task_status'] = store.get(task_id)['status']
            result['status'] = 'safe_stop_no_action' if worker_result.get('status') in {
                'waiting_input', 'abstained', 'plan_not_supported'} else 'failed_no_browser_action'
            if result['status'] != 'safe_stop_no_action':
                raise AssertionError('live_preflight_did_not_dispatch_visible_action')
            try:
                exit_code = child.wait(timeout=35)
            except subprocess.TimeoutExpired:
                child.terminate();child.wait(timeout=10)
                raise AssertionError('safe_stop_smoke_did_not_exit')
            smoke_path = evidence / 'visible-browser-execution-smoke.json'
            assert smoke_path.is_file(), 'safe_stop_smoke_report_missing'
            smoke = json.loads(smoke_path.read_text(encoding='utf-8'))
            assert exit_code == 0 and smoke.get('status') == 'safe_stop_no_action', json.dumps(smoke, ensure_ascii=False)
            assert smoke.get('visible_baseline', {}).get('capture_surface') == 'electron_visible_browserview'
            assert smoke.get('visible_baseline', {}).get('response_binding_state') == 'bound'
            model_events=[row for row in store.event_list(task_id,limit=200) if row['type']=='model_forward_receipts']
            assert len(model_events)==1
            receipts=model_events[0]['payload']['receipts']
            assert all(row.get('baseline_capture_surface')=='electron_visible_browserview' for row in receipts)
            assert {row.get('baseline_capture_id') for row in receipts}=={
                smoke['visible_baseline']['capture_id']}
            result.update({'visible_capture_surface':'electron_visible_browserview',
                'visible_capture_id':smoke['visible_baseline']['capture_id'],
                'response_binding_state':'bound','deepseek_plan_receipt':bool(plans and
                    plans[-1].get('planner_source')=='real_deepseek' and
                    plans[-1].get('http_completion_received') is True),
                'independent_oracle':'not_run','verdict':report['verdict']['status'],
                'accuracy_evaluated':False,'probe_actions':0})
            (evidence / 'visible-browser-preflight-e2e.json').write_text(json.dumps(result,
                ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            return

        try:
            exit_code = child.wait(timeout=540)
        except subprocess.TimeoutExpired:
            child.terminate()
            child.wait(timeout=10)
            raise AssertionError('electron_visible_browser_smoke_timeout')
        smoke_path = evidence / 'visible-browser-execution-smoke.json'
        assert smoke_path.is_file(), 'visible_browser_smoke_report_missing'
        smoke = json.loads(smoke_path.read_text(encoding='utf-8'))
        assert exit_code == 0 and smoke.get('status') == 'passed', json.dumps({
            'smoke': smoke, 'worker_result': worker_result,
        }, ensure_ascii=False)
        assert smoke.get('screenshot_capture_requested') is False
        assert smoke.get('screenshots_disabled') is True
        assert smoke.get('screenshot_capture_api_calls') == 0
        assert smoke.get('screenshot') is None
        assert smoke.get('final_report_screenshot') is None
        assert not list(evidence.rglob('*.png')), 'screenshot_artifact_created'
        assert smoke.get('agent_preflight_chat_submitted') is True
        assert smoke.get('agent_preflight_chat_ui', {}).get('userMessages') == 1
        assert smoke.get('agent_preflight_chat_ui', {}).get('assistantMessages', 0) >= 1
        assert smoke.get('agent_preflight_chat_ui', {}).get('preflightToolCards') == 1
        assert smoke.get('agent_preflight_chat_ui', {}).get('completedPreflightToolCards') == 1
        assert smoke.get('agent_preflight_chat_ui', {}).get('completedBottomCards', 0) >= 1
        if create_task_via_ui:
            assert smoke.get('task_creation_source')=='ui_create_button'
            assert smoke.get('task_id')==task_id
            assert ready.get('target_origin')==target.origin
        smoke_text=json.dumps(smoke,ensure_ascii=False)
        assert '固定动作' not in smoke_text, 'dynamic_agent_action_mislabelled_fixed'
        if matched_suite_enabled:
            automation_ui=smoke.get('automation_ui',{})
            assert automation_ui.get('actionCardCount')==7
            assert automation_ui.get('visibleExecutionCount')==7
            automation_detail=automation_ui.get('detail','')
            if live_profile=='prototype':
                assert '目标对象原型修改效果的正负对照已通过' in automation_detail
                assert '全局 Object.prototype 未改变' in automation_detail
            else:
                assert '独立浏览器验证已完成' in automation_detail
                assert '隔离靶场的正负对照已通过' in automation_detail
            export=smoke.get('final_report_export')
            assert export and export.get('file')=='task-evidence-report.html'
            assert export.get('format')=='html' and export.get('bytes',0)>0
            assert all(export.get('security',{}).values())
            assert all(export.get('content',{}).values())
            exported_report=(evidence/export['file']).read_text(encoding='utf-8')
            assert "default-src 'none'" in exported_report
            assert not re.search(r'<(?:script|iframe|object|embed)\b',exported_report,re.I)
            assert '产品漏洞确认：否' in exported_report and '模型准确率' in exported_report
            assert not any(value in exported_report for value in ('request_post-1','onerror="alert('))
        elif active_sql_fixture:
            automation_detail=smoke.get('automation_ui',{}).get('detail','')
            assert '同源 HTTP 请求已由当前 Chromium 会话执行并返回到分析器' in automation_detail
            assert '原始响应仅短暂用于本次分析，不写入任务报告' in automation_detail
            assert '漏洞判定仍待独立验证' in automation_detail
            assert '独立 oracle' not in automation_detail
        else:
            assert '同任务受控动作已由当前可见 Chromium 执行并回传' in smoke_text, \
                'task_bound_visible_action_receipt_not_rendered'
            automation_detail=smoke.get('automation_ui',{}).get('detail','')
            assert '尚未进行独立验证' in automation_detail, automation_detail
            assert '独立 oracle' not in automation_detail, automation_detail
        tool_intent = smoke.get('agent_preflight_chat_ui', {}).get('preflightToolIntent', '')
        assert '独立正负对照需单独启用' in tool_intent
        assert '不受模型决定' in tool_intent
        assert '结果不代表生产漏洞或模型准确率' in tool_intent
        assert '由独立 oracle 判定' not in tool_intent
        assert '反馈方案只有在改变动作并匹配登记的安全控制时才可追加一次' in tool_intent
        assistant_text = smoke.get('agent_preflight_chat_ui', {}).get('assistantFinalText', '')
        expected_oracle_status='confirmed_positive' if matched_suite_enabled else 'not_evaluated'
        assert smoke.get('agent_preflight_receipts', {}).get('independent_oracle_status') == \
            expected_oracle_status
        if matched_suite_enabled:
            assert '隔离靶场正负对照结果一致' in assistant_text, assistant_text
            assert '生产网站漏洞、真实业务影响与模型准确率未评估' in assistant_text, assistant_text
            assert '本机核验回执：' in assistant_text, assistant_text
            assert assistant_text.startswith('本机核验回执：'), assistant_text
            assert 'DeepSeek 补充说明（模型无独立验证权限；以本机核验回执为准）：' in assistant_text
            assert smoke.get('agent_preflight_chat_ui', {}).get('footerStatus') == \
                '任务已完成 · 结果见发现与报告'
        assert not any(label in assistant_text for label in (
            'oracle', 'not_evaluated', 'partial', 'completed', 'failed', 'cancelled',
            'confirmed_positive', 'matched_negative', 'ASSEMBLE', 'REPAIR'))
        assert '独立 独立验证器' not in assistant_text
        assert '我可只读查看' not in assistant_text
        assert '我可以只读查看' not in assistant_text
        assert '任务服务也未提供允许执行预检的授权' not in assistant_text, assistant_text
        assert '当前接口无运行 run_authorized_preflight 的工具权限' not in assistant_text, assistant_text
        summary_label=smoke.get('agent_preflight_chat_ui', {}).get('assistantFinalLabel','')
        assert summary_label.startswith('DeepSeek-V4-Flash-0731 · 补充说明 · 本机回执优先 · 已记入任务') or \
            summary_label.startswith('DeepSeek-V4-Flash-0731 · 补充说明（不可靠表述已移除） · 本机回执优先 · 已记入任务') or \
            summary_label=='本机执行回执 · DeepSeek总结不可用；执行记录见自动化面板'
        assert smoke.get('agent_preflight_receipts', {}).get('plan_tool') == 'run_authorized_preflight'
        assert smoke.get('agent_preflight_receipts', {}).get('plan_decision') == 'call_tool'
        assert smoke.get('agent_preflight_receipts', {}).get('tool_classification') == \
            'authorized_local_preflight_not_vulnerability_evidence'
        assert smoke.get('agent_preflight_receipts', {}).get('finding_authority') is False
        summary_source=smoke.get('agent_preflight_receipts', {}).get('summary_source')
        assert summary_source in {'task_bound_deepseek_chat','task_service_preflight_receipt'}
        if summary_source=='task_bound_deepseek_chat':
            assert smoke.get('agent_preflight_receipts', {}).get('chat_receipt_count') == 1
            chat_authority=smoke.get('agent_preflight_receipts', {}).get('deepseek_chat_receipt_authority')
            assert isinstance(chat_authority,dict)
            assert chat_authority.get('model')=='DeepSeek-V4-Flash-0731'
            assert chat_authority.get('tools_offered') is False
            assert chat_authority.get('execution_authority') is False
            assert chat_authority.get('finding_authority') is False
            assert isinstance(chat_authority.get('response_chars'),int) and chat_authority['response_chars']>0
            assert assistant_text.strip()
            assert '下一计划轮' not in assistant_text, assistant_text
            if '本机状态：' in assistant_text:
                assert '本轮授权检查已结束' in assistant_text, assistant_text
        else:
            assert smoke.get('agent_preflight_receipts', {}).get('chat_receipt_count') == 0
            assert '授权靶场检查已结束' in assistant_text, assistant_text
            assert assistant_text.count('独立验证') == 1, assistant_text
        if live_profile=='dom_post' and matched_suite_enabled:
            finding_text=smoke.get('final_report_ui',{}).get('findingReportText','')
            assert 'HTTP JSON 响应 → innerHTML/outerHTML' in finding_text, finding_text
            assert '服务端是否回显用户输入' in finding_text, finding_text
        elif live_profile=='dom_post':
            # A single interactive preflight has no independent oracle report.
            # It may show an unconfirmed static candidate, but must not surface
            # the matched-suite confirmed report from another evaluation path.
            assert smoke.get('final_verdict') in {None,'not_evaluated'}
            candidate_report=smoke.get('final_report_ui')
            if candidate_report is not None:
                assert candidate_report.get('findingReportState')!='confirmed'
        if not job.done():
            worker_result = job.result(timeout=180)
        else:
            worker_result = job.result()

        actions = store.action_list(task_id)
        report = store.report(task_id)
        events = store.event_list(task_id, limit=200)
        model_events = [row for row in events if row['type'] == 'model_forward_receipts']
        plans = report['abstract_plan_receipts']
        feedback = report['abstract_feedback_plan_receipts']
        agent_plan_events=[row['payload'] for row in events
            if row['type']=='deepseek_agent_plan_completed']
        planned_tools=[row.get('tool_name') for row in agent_plan_events]
        capture_reuse_evidence={
            'agent_plan_tool_sequence':planned_tools,
            'tool_sequence_forced':force_page_analysis,
            'agent_prompt_mode':('forced_sequence' if force_page_analysis else
                'custom_unforced' if agent_prompt is not None else 'default'),
        }
        if force_page_analysis or require_agent_analysis:
            if force_page_analysis:
                assert planned_tools and planned_tools[0]=='analyze_current_page' \
                    and planned_tools[-1]=='run_authorized_preflight' \
                    and all(name=='inspect_http_history' for name in planned_tools[1:-1]) \
                    and planned_tools[1:-1].count('inspect_http_history')<=1, \
                    'live_agent_did_not_reuse_analyzed_visible_capture_before_preflight'
            else:
                assert planned_tools.count('analyze_current_page')==1 \
                    and planned_tools.count('run_authorized_preflight')==1 \
                    and planned_tools.index('analyze_current_page') < \
                        planned_tools.index('run_authorized_preflight'), \
                    'unforced_live_agent_did_not_bind_page_model_before_preflight'
                history_positions=[i for i,name in enumerate(planned_tools)
                    if name=='inspect_http_history']
                assert len(history_positions)<=1 and all(
                    planned_tools.index('analyze_current_page')<index<
                    planned_tools.index('run_authorized_preflight') for index in history_positions), \
                    'unforced_live_agent_http_history_outside_current_page_plan'
                if require_http_history:
                    assert len(history_positions)==1, 'unforced_live_agent_http_history_not_observed'
            agent_tool_events=[row['payload'] for row in events
                if row['type']=='deepseek_agent_tool_completed']
            analyzed_capture=next((row.get('capture_id') for row in agent_tool_events
                if row.get('tool_name')=='analyze_current_page'),None)
            preflight_capture=next((row.get('capture_id') for row in agent_tool_events
                if row.get('tool_name')=='run_authorized_preflight'),None)
            assert analyzed_capture and preflight_capture==analyzed_capture, \
                'preflight_did_not_reuse_the_exact_analyzed_response_bound_capture'
            capture_reuse_evidence.update({
                'agent_plan_tool_sequence':[row.get('tool_name') for row in agent_plan_events],
                'preflight_reused_analyzed_capture':True,
                'preflight_capture_id':preflight_capture,
            })
            if require_agent_analysis:
                candidate_receipts=[row for row in report.get('browser_candidate_receipts',[])
                    if row.get('task_id')==task_id and row.get('capture_id')==analyzed_capture]
                assert len(candidate_receipts)==1, \
                    'current_page_model_candidate_receipt_missing_or_ambiguous'
                candidate_receipt=candidate_receipts[0]
                from app.browser_source_candidate import MODEL_ID as SOURCE_MODEL_B_ID, CHECKPOINT_SHA as SOURCE_MODEL_B_SHA
                assert candidate_receipt.get('model_id')==SOURCE_MODEL_B_ID \
                    and candidate_receipt.get('checkpoint_sha256')==SOURCE_MODEL_B_SHA \
                    and type(candidate_receipt.get('forward_count')) is int \
                    and candidate_receipt['forward_count']>0 \
                    and candidate_receipt.get('accuracy_evaluated') is False \
                    and candidate_receipt.get('execution_granted') is False \
                    and candidate_receipt.get('training') is False, \
                    'current_page_model_candidate_identity_or_authority_invalid'
                capture_reuse_evidence['page_model_candidate_binding']={
                    'capture_id':candidate_receipt['capture_id'],
                    'model_id':candidate_receipt['model_id'],
                    'checkpoint_sha256':candidate_receipt['checkpoint_sha256'],
                    'forward_count':candidate_receipt['forward_count'],
                    'model_a_forward_count':candidate_receipt.get('model_a_forward_count'),
                    'accuracy_evaluated':candidate_receipt['accuracy_evaluated'],
                    'execution_granted':candidate_receipt['execution_granted'],
                }
            if require_http_history:
                assert plans and plans[0].get('http_history_capture_id')==preflight_capture, \
                    'deepseek_preflight_missing_bound_http_history'
                for key in ('http_history_receipt_sha256','http_history_projection_sha256',
                        'http_history_model_projection_sha256'):
                    assert re.fullmatch(r'[0-9a-f]{64}',plans[0].get(key,'')), \
                        f'deepseek_preflight_http_history_{key}_missing'
                assert type(plans[0].get('http_history_observation_count')) is int \
                    and plans[0]['http_history_observation_count']>0, \
                    'deepseek_preflight_http_history_empty'
                if matched_suite_enabled:
                    assert feedback and feedback[0].get('http_history_capture_id')==preflight_capture
                    assert feedback[0].get('http_history_projection_sha256')== \
                        plans[0]['http_history_projection_sha256']
                capture_reuse_evidence['preflight_http_history_binding']={
                    'capture_id':plans[0]['http_history_capture_id'],
                    'receipt_sha256':plans[0]['http_history_receipt_sha256'],
                    'projection_sha256':plans[0]['http_history_projection_sha256'],
                    'model_projection_sha256':plans[0]['http_history_model_projection_sha256'],
                    'observation_count':plans[0]['http_history_observation_count'],
                    'feedback_reused_projection':bool(feedback and matched_suite_enabled),
                }
        agent_plans=[row for row in report['deepseek_agent_plan_receipts']
            if row.get('tool_name')=='run_authorized_preflight']
        agent_tools=[row for row in report['deepseek_agent_tool_receipts']
            if row.get('tool_name')=='run_authorized_preflight']
        assert len(agent_plans)==1 and agent_plans[0].get('decision')=='call_tool'
        assert len(agent_tools)==1 and agent_tools[0].get('classification')== \
            'authorized_local_preflight_not_vulnerability_evidence'
        assert agent_tools[0].get('execution_authority') is False
        assert agent_tools[0].get('finding_authority') is False
        assert agent_tools[0].get('independent_oracle_status')==(
            'confirmed_positive' if matched_suite_enabled else 'not_evaluated')
        if matched_suite_enabled:
            assert agent_tools[0].get('evaluator_role_dispatches')==6
            assert agent_tools[0].get('model_feedback_actions_observed')==0
        chat_receipts=report['deepseek_chat_receipts']
        if smoke.get('agent_preflight_receipts',{}).get('summary_source')=='task_bound_deepseek_chat':
            assert len(chat_receipts)==1
            chat_receipt=chat_receipts[0]
            assert chat_receipt.get('model')=='DeepSeek-V4-Flash-0731'
            assert chat_receipt.get('tools_offered') is False
            assert chat_receipt.get('tool_calls_received') is False
            assert chat_receipt.get('execution_authority') is False
            assert chat_receipt.get('finding_authority') is False
            assert isinstance(chat_receipt.get('response_chars'),int) and chat_receipt['response_chars']>0
        else:
            assert chat_receipts==[]
        observed_rows = [row for row in events if row['type'] == 'action_observed']
        action_by_id = {row['id']: row for row in actions}
        ordered_actions = [action_by_id[row['payload']['action_id']] for row in observed_rows
            if row['payload'].get('action_id') in action_by_id]
        action_target_attestations=[row['payload']['receipt'].get('target_attestation',{})
            for row in observed_rows]
        observed = observed_rows[0] if observed_rows else None
        observations = [row['payload']['receipt']['observation'] for row in observed_rows]
        observation = observations[0] if observations else None
        execution_receipt_body=observed['payload'].get('receipt',{}) if observed else {}
        model_receipts = model_events[0]['payload']['receipts'] if len(model_events) == 1 else []
        result.update({
            'status': 'validating', 'task_status': store.get(task_id)['status'],
            'model_forward_counts': {row['slot']: row['forward_count'] for row in model_receipts},
            'deepseek_plan_receipt': bool(plans and plans[0].get('planner_source') == 'real_deepseek'
                and plans[0].get('http_completion_received') is True),
            'deepseek_feedback_receipt': bool(feedback and feedback[0].get('planner_source') == 'real_deepseek'
                and feedback[0].get('http_completion_received') is True),
            'provider_reported_model': plans[0].get('provider_reported_model') if plans else None,
            'plan_action': plans[0].get('plan', {}).get('action') if plans else None,
            'plan_ask_fields': plans[0].get('plan', {}).get('ask_fields', []) if plans else [],
            'plan_missing_axes': plans[0].get('missing_axes', []) if plans else [],
            'plan_nonblocking_unknown_axes': plans[0].get('nonblocking_unknown_axes', []) if plans else [],
            'available_strategy_count': len(plans[0].get('available_strategies', [])) if plans else 0,
            'plan_rule_ir_sha256': digest(plans[0].get('plan', {}).get('rule_ir')) if plans else None,
            'plan_transport_ref': plans[0].get('plan', {}).get('rule_ir', {}).get('transport_ref') if plans else None,
            'plan_receipt_sha256': digest(plans[0]) if plans else None,
            'feedback_action': feedback[0].get('plan', {}).get('action') if feedback else None,
            'feedback_rule_ir': feedback[0].get('plan', {}).get('rule_ir') if feedback else None,
            'feedback_action_changed': feedback[0].get('action_changed') if feedback else None,
            'feedback_strategy_changed': feedback[0].get('strategy_changed') if feedback else None,
            'action_count': len(actions),
            # Mirrors the UI's validated same-origin HTTP execution count;
            # the active-probe summary separately counts scanner-role routes.
            'probe_actions': smoke.get('probe_actions'),
            'action_roles': [row['spec'].get('role_ref') for row in ordered_actions],
            'action_statuses': [row.get('status') for row in ordered_actions],
            'action_container_ids':[row.get('container_id') for row in action_target_attestations],
            'action_session_ids':[row.get('session_id') for row in action_target_attestations],
            'action_target_identity_keys':[[row.get(key) for key in (
                'image_id','target_implementation_sha256','page_sha256','source_sha256','fixture_profile')]
                for row in action_target_attestations],
            'action_status': ordered_actions[0]['status'] if ordered_actions else 'missing',
            'action_role': ordered_actions[0]['spec'].get('role_ref') if ordered_actions else None,
            'execution_surface': observation.get('execution_surface') if observation else None,
            'source_hash_match': bool(observation and (
                execution_receipt_body.get('target_attestation',{}).get('source_sha256') == target.script_sha256
                if live_profile in {'source_post','active_sql_get','active_sql_post'} else
                observation.get('browser_source_sha256') == target.script_sha256)),
            'page_origin_match': bool(observation and (
                observation.get('target_origin') == target.origin if live_profile in {'source_post','active_sql_get','active_sql_post'} else
                observation.get('page_origin') == target.origin)),
            'dialog_count': observation.get('dialog_count') if observation else None,
            'expected_dialog_matches': observation.get('expected_dialog_matches') if observation else None,
            'blocked_requests': observation.get('blocked_requests') if observation else None,
            'http_observation': ([(
                {key:row.get(key) for key in (
                'method','status_code','redirected','raw_request_persisted','raw_response_persisted',
                'path_sha256','request_sha256','response_body_sha256','request_bytes','response_bytes',
                'plan_receipt_sha256')} |
                {'response_content_type':(row.get('response_headers') or {}).get('content-type')})
                for row in observations] if observation and active_sql_fixture else
                {key:observation.get(key) for key in (
                'method','status_code','redirected','raw_request_persisted',
                'raw_response_persisted','plan_receipt_sha256')}
                if observation and live_profile=='source_post' else
                observation.get('http_exchange') if observation and live_profile=='dom_post' else None),
            'followup_dispatches': worker_result.get('followup_dispatches', 0),
            'evaluator_role_dispatches': worker_result.get('evaluator_role_dispatches',0),
            'feedback_action_dispatched': worker_result.get('feedback_action_dispatched',False),
            'worker_feedback_failure_class': worker_result.get('feedback_failure_class'),
            'worker_feedback_failure_code': worker_result.get('feedback_failure_code'),
            'task_service_evaluator_role_dispatches':agent_tools[0].get('evaluator_role_dispatches',0),
            'task_service_model_feedback_actions_observed':agent_tools[0].get(
                'model_feedback_actions_observed',0),
            'worker_feedback_action': worker_result.get('feedback_action'),
            'independent_oracle': ('matched_same_task_fresh_reset_oracle' if matched_suite_enabled else
                'not_run_single_replay_cannot_confirm'),
            'verdict': report['verdict']['status'], 'accuracy_evaluated': False,
            'agent_summary_source': smoke.get('agent_preflight_receipts',{}).get('summary_source'),
            'model_profile': 'legacy_v1_cpu_engineering_only',
            'capture_surface': 'electron_visible_browserview',
            'execution_surface_note': ('the model-selected candidate was executed by the visible task BrowserView; '
                'matched evaluator roles used separate fresh disposable Chromium contexts'
                if matched_suite_enabled else
                'candidate and any allowlisted feedback control were executed by the visible task BrowserView'),
            'screenshot': smoke.get('screenshot'),
            **capture_reuse_evidence,
        })
        assert len(ordered_actions)==len(actions), 'action_rows_not_bound_to_observation_order'
        assert result['model_forward_counts'] == {'A': 1, 'B': 1}, 'real_model_pair_forward_missing'
        assert result['deepseek_plan_receipt'], 'live_deepseek_plan_receipt_missing'
        if not active_sql_fixture:
            assert result['deepseek_feedback_receipt'], 'live_deepseek_feedback_receipt_missing'
        assert result['provider_reported_model'] == 'DeepSeek-V4-Flash-0731', 'unexpected_provider_model'
        assert result['plan_action'] in {'ASSEMBLE', 'REPAIR'}, 'live_plan_did_not_select_bounded_action'
        assert result['action_count'] == (7 if matched_suite_enabled else result['action_count'])
        assert result['action_count'] == 14 if active_sql_fixture else result['action_count'] in ({7} if matched_suite_enabled else {1, 2})
        assert result['action_status'] == 'observed'
        if live_profile in {'dom_form','dom_post'}:
            assert result['action_role'] == 'dom_submit_candidate'
            assert result['execution_surface'] == 'electron_visible_browserview'
            assert result['source_hash_match'] and result['page_origin_match']
            assert result['dialog_count'] == result['expected_dialog_matches'] == 1
            assert result['blocked_requests'] == 0
            if live_profile=='dom_post':
                exchange=result['http_observation']
                assert exchange['state']=='observed' and exchange['method']=='POST'
                assert exchange['route']=='/echo' and exchange['status_code']==200
                assert exchange['redirected'] is False and exchange['content_type']=='application/json'
                assert exchange['request_bytes']>0 and exchange['response_bytes']>0
                assert len(exchange['request_sha256'])==len(exchange['response_sha256'])==64
                assert exchange['raw_request_persisted'] is False
                assert exchange['raw_response_persisted'] is False
                serialized=json.dumps({'events':events,'report':report},ensure_ascii=False)
                assert 'request_post-1' not in serialized
                assert 'onerror="alert(' not in serialized
        elif live_profile=='prototype':
            assert result['action_role']=='prototype_submit_candidate'
            assert result['execution_surface']=='electron_visible_browserview'
            assert result['source_hash_match'] and result['page_origin_match']
            assert result['plan_transport_ref']=='dom_form'
            assert result['verdict']=='confirmed_positive' and result['accuracy_evaluated'] is False
            effect=observation['prototype_effect']
            assert effect=={'state':'observed','object_prototype_changed':True,
                'canary_inherited':True,'canary_own_property':False,
                'global_prototype_unchanged':True}
            assert observation['prototype_baseline']=={
                'state':'observed','object_prototype_changed':False,
                'canary_inherited':False,'canary_own_property':False,
                'global_prototype_unchanged':True}
            assert report['verdict'].get('oracle_suite_schema')=='prototype_object_effect_suite_v1'
            assert report['verdict'].get('effect_type')=='prototype_mutation_object_scoped'
            assert report['verdict'].get('effect_scope')=='fixture_target_object_prototype_only'
            assert report['verdict'].get('global_object_prototype_changed') is False
            assert report['verdict'].get('matched_negative_violation_count')==0
            assert report['verdict'].get('model_detection_claim') is False
            assert report['verdict'].get('accuracy_evaluated') is False
        elif active_sql_fixture:
            assert result['action_role'] is not None
            assert result['execution_surface']=='electron_visible_browserview_session_fetch'
            assert result['source_hash_match'] and result['page_origin_match']
            assert result['action_count']==len(actions)==14
            assert len(result['http_observation'])==14
            assert all(row['method'] in ({active_sql_method} if active_sql_get else {'GET','POST'}) and
                row['status_code'] in {200,400} and
                row['redirected'] is False and row['raw_request_persisted'] is False and
                row['raw_response_persisted'] is False for row in result['http_observation'])
            assert sum(row['method']==active_sql_method for row in result['http_observation'])>=2
            assert result['plan_transport_ref']==('http_get' if active_sql_get else 'http_post')
            assert result['plan_action'] in {'ASSEMBLE','REPAIR'}
            assert result['verdict']=='not_evaluated' and result['accuracy_evaluated'] is False
            assert worker_result.get('status')=='active_probe_feedback_followup_observed'
            assert store.get(task_id)['status']=='completed'
            summaries=report.get('active_probe_summaries',[])
            assert len(summaries)==2
            active_summary=summaries[-1]
            plans=report.get('abstract_plan_receipts',[])
            feedback=report.get('abstract_feedback_plan_receipts',[])
            assert len(plans)==len(feedback)==1
            plan_by_hash={digest(row):row for row in [plans[0],feedback[0]]}
            variants={row['plan']['rule_ir']['variant_ref'] for row in plan_by_hash.values()}
            assert variants=={'bounded_sql_boolean_shape','bounded_sql_quote_boundary'}
            summary_by_variant={
                plan_by_hash[row['plan_receipt_sha256']]['plan']['rule_ir']['variant_ref']:row
                for row in summaries}
            boolean_summary=summary_by_variant['bounded_sql_boolean_shape']
            quote_summary=summary_by_variant['bounded_sql_quote_boundary']
            fixture_profile=f'active_probe_sql_{active_sql_method.lower()}_v1'
            assert all(row['schema_version']=='bba-task-active-probe-summary-v2' and
                row['fixture_profile']==fixture_profile and row['finding_status']=='not_evaluated' and
                row['accuracy_evaluated'] is False and row['model_detection_claim'] is False and
                row['reset_verified'] is True and row['raw_requests_persisted'] is False and
                row['raw_responses_persisted'] is False and
                row['promotion']=={'training':False,'memory':False,'payload_catalog':False,
                    'vulnerability_claim':False} for row in summaries)
            assert boolean_summary['evaluation_status']=='evaluator_confirmed_positive'
            assert boolean_summary['counts']=={
                'routes':2,'planned':1,'sent':1,'blocked':0,'adapter_required':0,
                'candidate':0,'clean':0,'abstain':0,'confirmed_positive':1}
            typed=boolean_summary['typed_effect_evidence']
            assert typed['decision']=='confirmed_positive'
            assert all(typed['checks'][key] is True for key in (
                'candidate_exceeds_reference','replay_stable','matched_reference_clean',
                'matched_negative_clean','fresh_reset','task_browser_receipts_complete'))
            assert quote_summary['evaluation_status']=='candidate_only'
            assert quote_summary['counts']=={
                'routes':2,'planned':1,'sent':1,'blocked':0,'adapter_required':0,
                'candidate':1,'clean':0,'abstain':0,'confirmed_positive':0}
            assert quote_summary['typed_effect_evidence'] is None
            assert result['probe_actions']==len(active_summary['action_ids'])==5
            scanner_action_ids=set().union(*(set(row['action_ids']) for row in summaries))
            observed_action_ids={row['id'] for row in ordered_actions if row['status']=='observed'}
            assert len(scanner_action_ids)==10 and scanner_action_ids<=observed_action_ids
            assert len(observed_action_ids)==14
            assert smoke.get(f'active_sql_{active_sql_method.lower()}_capability_ui_pass') is True
            assert smoke.get(f'active_sql_{active_sql_method.lower()}_report_export',{}).get('passed') is True
            scanner_binding=smoke.get(f'active_sql_{active_sql_method.lower()}_scanner_action_binding',{})
            assert scanner_binding.get('all_observed') is True
            assert scanner_binding.get('count')==result['probe_actions']
            assert scanner_binding.get('fixture_method_count')>=active_summary['counts']['sent']
            quote_plan_hash=next(key for key,value in plan_by_hash.items()
                if value['plan']['rule_ir']['variant_ref']=='bounded_sql_quote_boundary')
            quote_error_path_hash=hashlib.sha256(b'/vuln/sql-search').hexdigest()
            quote_errors=[row for row in result['http_observation'] if row['status_code']==400]
            assert len(quote_errors)==2
            assert all(row['method']==active_sql_method and row['path_sha256']==quote_error_path_hash and
                row['plan_receipt_sha256']==quote_plan_hash and
                row['request_bytes']==(5 if active_sql_post else 0) and
                row['response_content_type']=='application/json' and 0<row['response_bytes']<=64 and
                row['raw_request_persisted'] is False and row['raw_response_persisted'] is False
                for row in quote_errors)
            assert all(row['status_code']==200 for row in result['http_observation'] if row not in quote_errors)
            exported=(evidence/'task-evidence-report.md').read_text(encoding='utf-8')
            assert f'## 有界黑盒探测 · 隔离 {active_sql_label} 夹具' in exported
            assert '### 第 1 轮' in exported and '### 第 2 轮' in exported
            assert '隔离夹具 typed 正向效果已确认' in exported
            assert '仅观察到候选差异，正负对照未确认' in exported
            assert '不是生产网站漏洞结论，模型检出准确率未评估' in exported
            serialized=json.dumps({'events':events,'report':report},ensure_ascii=False)
            assert '1 OR 1=1' not in serialized and '%27' not in serialized
        else:
            assert result['plan_action'] in {'ASSEMBLE','REPAIR'}
            assert result['action_role'] == 'http_post'
            assert result['plan_transport_ref']=='http_post'
            assert result['execution_surface']=='electron_visible_browserview_session_fetch'
            assert result['source_hash_match'] and result['page_origin_match']
            assert result['http_observation']['method']=='POST'
            assert result['http_observation']['status_code']==200
            assert result['http_observation']['redirected'] is False
            assert result['http_observation']['raw_request_persisted'] is False
            assert result['http_observation']['raw_response_persisted'] is False
            assert result['http_observation']['plan_receipt_sha256']==result['plan_receipt_sha256']
            serialized=json.dumps({'events':events,'report':report},ensure_ascii=False)
            assert 'bba-visible-http-contract-v1' not in serialized
        if result['action_count'] == 2:
            assert live_profile in {'dom_form','dom_post'}
            assert result['feedback_action'] in {'ASSEMBLE','REPAIR'}
            assert result['feedback_rule_ir'] == {
                'transport_ref':'dom_form','parameter_ref':'dom_input',
                'variant_ref':'bounded_property_effect','setup_ref':'fresh_local',
                'observation_ref':'typed_effect'}
            assert result['feedback_strategy_changed'] is True
            assert result['followup_dispatches'] == 1
            assert result['feedback_action_dispatched'] is True
            assert result['worker_feedback_failure_class'] is None
            assert result['worker_feedback_failure_code'] is None
            assert result['worker_feedback_action'] == result['feedback_action']
            assert result['action_roles'] == ['dom_submit_candidate','dom_submit_hard_negative']
            assert result['action_statuses'] == ['observed','observed']
            assert len(set(result['action_container_ids'])) == 2, 'feedback_reused_candidate_container'
            assert len(set(result['action_session_ids'])) == 2, 'feedback_reused_candidate_session'
            assert result['action_target_identity_keys'][0] == result['action_target_identity_keys'][1], \
                'feedback_fixture_identity_changed'
            second_observed = observed_rows[1] if len(observed_rows)>1 else None
            assert second_observed, 'feedback_safe_control_not_observed'
            assert second_observed['payload']['plan_receipt_sha256'] == digest(feedback[0])
            assert second_observed['payload']['receipt']['observation']['plan_receipt_sha256'] == digest(feedback[0])
            assert smoke.get('action_count_required') == 2
            assert smoke.get('feedback_safe_stop') is None
        if matched_suite_enabled:
            assert result['task_status']=='completed'
            assert result['worker_status']=='matched_suite_completed_evaluation_only'
            assert result['followup_dispatches']==0
            assert result['evaluator_role_dispatches']==6
            assert result['feedback_action_dispatched'] is False
            expected_matched_roles=(
                ['prototype_submit_candidate','prototype_submit_hard_negative',
                 'prototype_submit_candidate','prototype_submit_reference',
                 'prototype_submit_reference','prototype_submit_hard_negative','observe_only']
                if live_profile=='prototype' else
                ['dom_submit_candidate','dom_submit_hard_negative','dom_submit_candidate',
                 'dom_submit_reference','dom_submit_reference','dom_submit_hard_negative','observe_only'])
            assert result['action_roles']==expected_matched_roles
            assert len(set(result['action_container_ids']))==7
            assert len(set(result['action_session_ids']))==7
            assert len(set(tuple(row) for row in result['action_target_identity_keys']))==1
            assert result['verdict']=='confirmed_positive'
            assert result['accuracy_evaluated'] is False
            expected_suite_schema=('prototype_object_effect_suite_v1' if live_profile=='prototype'
                else 'matched_control_suite_v1')
            assert report['verdict'].get('oracle_suite_schema')==expected_suite_schema
            assert report['verdict'].get('model_detection_claim') is False
            assert report['verdict'].get('matched_negative_violation_count')==0
            assert smoke.get('final_verdict')=='confirmed_positive'
            assert smoke.get('final_report_ui',{}).get('findingReportInViewport') is True
            assert '正负对照由独立评估流程另行执行' in assistant_text
            automation_ui=smoke.get('automation_ui',{})
            assert automation_ui.get('oracleSummaryCount')==1
            assert automation_ui.get('actionCardCount')==7
            assert automation_ui.get('visibleExecutionCount')==7
            automation_detail=automation_ui.get('detail','')
            if live_profile=='prototype':
                assert '目标对象原型修改效果的正负对照已通过' in automation_detail
                assert '全局 Object.prototype 未改变' in automation_detail
            else:
                assert '独立浏览器验证已完成' in automation_detail
        elif result['action_count']==1:
            assert result['followup_dispatches'] == 0
            assert result['feedback_action_dispatched'] is False
            assert result['worker_feedback_action'] == result['feedback_action']
            expected_roles=['dom_submit_candidate'] if live_profile in {'dom_form','dom_post'} else ['http_post']
            assert result['action_roles'] == expected_roles
            assert smoke.get('action_count_required') == 1
            safe_stop=smoke.get('feedback_safe_stop',{})
            assert safe_stop.get('action') == result['feedback_action']
            if result['feedback_action'] in {'ASK','ABSTAIN'}:
                assert safe_stop.get('stop_reason')=='deepseek_feedback_safe_stop'
            else:
                assert result['feedback_action'] in {'ASSEMBLE','REPAIR'}
                assert result['feedback_strategy_changed'] is False
                assert safe_stop.get('stop_reason')=='deepseek_feedback_strategy_unchanged'
        if not matched_suite_enabled:
            assert result['verdict'] == 'not_evaluated' and result['accuracy_evaluated'] is False
        result['status'] = 'passed'
        (evidence / 'live-visible-preflight-e2e.json').write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    except Exception as error:
        result['status'] = 'failed'
        result['failure_class'] = type(error).__name__
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=10)
        if stdout_handle is not None:
            stdout_handle.close()
        if stderr_handle is not None:
            stderr_handle.close()
        owned_ids=[fixture.container_id for fixture in service._owned_fixture_targets
            if fixture.container_id]
        service.close()
        if target is not None:
            try:
                target.close()
                container_ids=list(dict.fromkeys(([target_container_id] if target_container_id else [])+
                    result.get('action_container_ids',[])+owned_ids))
                cleanup=[]
                result['fixture_container_ids']=container_ids
                if container_ids:
                    for container_id in container_ids:
                        if not container_id:continue
                        probe = subprocess.run(['docker', 'inspect', container_id],
                            capture_output=True, text=True, timeout=20)
                        cleanup.append(probe.returncode != 0 and 'no such object' in probe.stderr.lower())
                    result['fixture_container_cleanup'] = ('absent' if all(cleanup) else
                        'still_present_or_unverified')
                else:
                    result['fixture_container_cleanup'] = 'not_created'
            except Exception:
                result['fixture_container_cleanup'] = 'cleanup_failed'
            if result.get('status') == 'passed' and result['fixture_container_cleanup'] != 'absent':
                result['status'] = 'incomplete_cleanup_not_verified'
        server.should_exit = True
        api_thread.join(5)
        sock.close()
        engine.dispose()
        if evidence is not None:
            path = evidence / 'live-visible-preflight-e2e.json'
            if result.get('status') in {'running', 'validating'}:
                result['status'] = 'incomplete'
            path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        api.dependency_overrides.clear()
    if result.get('status') == 'incomplete_cleanup_not_verified':
        pytest.fail('live visible E2E target cleanup was not verified')
