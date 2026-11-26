import asyncio
import base64
import hashlib
import time
import uuid
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.audit_browser_http_execution import VisibleBrowserHttpExecutionBroker
from app.audit_browser_http_transport import (
    BrowserHttpRequest, request_identity, task_bound_browser_get_transport,
)
from app.audit_local_fixture import LocalFixture, MATCHED_SUITE_SCRIPT
from app.audit_runtime_contract import _signature, digest, issue_preflight
from app.audit_task_store import AuditTaskStore, TaskConflict, TaskError, metadata
from app.audit_tasks_api import get_audit_store, router


@pytest.mark.parametrize("key", [
    "refresh-token", "auth_token", "client-secret", "session_id",
    "X-Amz-Signature", "X-Amz-Security-Token", "apiKey", "t.o.k.e.n", "to%00ken",
])
def test_browser_http_request_identity_rejects_credential_query_aliases(key):
    with pytest.raises(ValueError, match="browser_http_sensitive_query_field"):
        request_identity(
            str(uuid.uuid4()), "http://127.0.0.1:19793", "GET",
            f"http://127.0.0.1:19793/?{key}=opaque", {"accept": "*/*"}, b"",
        )


@pytest.fixture
def http_state(tmp_path, monkeypatch):
    engine = create_engine('sqlite:///' + str(tmp_path / 'visible-browser-http.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    target = LocalFixture.__new__(LocalFixture)
    target.origin = 'http://127.0.0.1:19793'
    target.session_id = 'visible-browser-http-session'
    target.script_sha256 = hashlib.sha256(MATCHED_SUITE_SCRIPT.encode()).hexdigest()
    target.matched_suite = True
    target.attestation = {
        'session_id': target.session_id, 'container_id': 'visible-browser-http-container',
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
    yield engine, store, target, task, grant
    engine.dispose()


def make_request(task, target, grant, method='GET'):
    headers = {'accept': '*/*'}
    body = b''
    url = target.origin + '/app.js'
    if method == 'POST':
        headers['content-type'] = 'application/x-www-form-urlencoded'
        body = b'value=bounded'
        url = target.origin + '/candidate'
    identity = request_identity(task['id'], target.origin, method, url, headers, body)
    return BrowserHttpRequest(task_id=task['id'], target_origin=target.origin,
        preflight_sha256=digest(grant['body']), method=method, url=url,
        headers=headers, body=body, identity=identity)


def prepare_dispatched(http_state, request, *, allow_post=False, timeout_seconds=5, claim=True):
    _engine, store, target, task, grant = http_state
    spec = {
        'adapter_ref': 'task-bound-browser-http-v1',
        'target_origin': target.origin,
        'role_ref': 'http_' + request.method.lower(),
        'input_hash': request.identity['request_sha256'],
        'effect_class': 'stateful' if request.method == 'POST' else 'readonly',
    }
    action = store.propose_action(task['id'], 'http-test:' + str(uuid.uuid4()), spec)
    broker = VisibleBrowserHttpExecutionBroker(timeout_seconds=timeout_seconds)
    command_id = broker.prepare(task, action, grant, target, request, allow_post=allow_post)
    store.dispatch_local(task['id'], action['id'], grant, command_id=command_id,
        executor='electron_visible_browser_http')
    command = (broker.claim(task['id'], action['id'], command_id, store) if claim
        else broker._pending[command_id].command)
    return broker, action, command


def completed_result(command, target, body=b'fixture response'):
    identity = command['request_identity']
    return {
        'command_id': command['command_id'], 'command_token': command['command_token'],
        'status': 'completed',
        'response': {
            'status_code': 200, 'final_url': command['url'], 'redirected': False,
            'headers': {'content-type': 'text/plain', 'location': 'http://127.0.0.1:19793/next?token=opaque'},
            'body_b64': base64.b64encode(body).decode('ascii'),
            'body_sha256': hashlib.sha256(body).hexdigest(),
            'request_sha256': identity['request_sha256'],
        },
    }


def test_http_execution_records_only_bound_hashes_and_returns_response_in_memory(http_state):
    _engine, store, target, task, _grant = http_state
    request = make_request(task, target, _grant)
    broker, action, command = prepare_dispatched(http_state, request)
    result = completed_result(command, target)

    ack = broker.complete(task['id'], action['id'], result, store)
    response = broker._wait(command['command_id'], store)

    assert ack == {'status': 'completed', 'evidence_sha256': ack['evidence_sha256'], 'duplicate': False}
    assert response.body == b'fixture response'
    assert store.action_list(task['id'])[0]['status'] == 'observed'
    receipt = next(row['payload']['receipt'] for row in store.event_list(task['id'])
        if row['type'] == 'action_observed')
    observation = receipt['observation']
    assert observation['execution_surface'] == 'electron_visible_browserview_session_fetch'
    assert observation['request_sha256'] == request.identity['request_sha256']
    assert observation['response_body_sha256'] == hashlib.sha256(b'fixture response').hexdigest()
    assert observation['raw_request_persisted'] is False
    assert observation['raw_response_persisted'] is False
    assert 'location' not in observation['response_headers']
    events = store.event_list(task['id'])
    serialized = repr(events)
    assert request.url not in serialized
    assert 'fixture response' not in serialized
    assert 'token=opaque' not in serialized


def test_post_requires_explicit_authorization_before_command_or_dispatch(http_state):
    _engine, store, target, task, grant = http_state
    request = make_request(task, target, grant, method='POST')
    spec = {
        'adapter_ref': 'task-bound-browser-http-v1', 'target_origin': target.origin,
        'role_ref': 'http_post', 'input_hash': request.identity['request_sha256'],
        'effect_class': 'stateful',
    }
    action = store.propose_action(task['id'], 'http-post:' + str(uuid.uuid4()), spec)
    broker = VisibleBrowserHttpExecutionBroker()

    with pytest.raises(TaskError, match='post_not_authorized'):
        broker.prepare(task, action, grant, target, request)
    command_id = broker.prepare(task, action, grant, target, request, allow_post=True)
    assert command_id
    assert store.action_list(task['id'])[0]['status'] == 'proposed'


def test_active_probe_profile_allows_only_its_attested_sql_get_route(tmp_path, monkeypatch):
    engine = create_engine('sqlite:///' + str(tmp_path / 'active-probe-route.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    target = LocalFixture.__new__(LocalFixture)
    target.origin = 'http://127.0.0.1:19793'
    target.session_id = 'active-probe-session'
    target.script_sha256 = 'a' * 64
    target.matched_suite = True
    target.active_probe_sql_get = True
    target.attestation = {
        'session_id': target.session_id, 'container_id': 'active-probe-container',
        'image_id': 'node-test-image', 'network': 'none', 'readonly_root': True,
        'mounts': [], 'source_sha256': target.script_sha256,
        'fixture_profile': 'active_probe_sql_get_v1',
        'domain_state': 'fresh_stateless_process',
        'reset_strategy': 'stateless_read_only_reset_v1',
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

    def request(url, method='GET'):
        headers = {'accept': 'application/json'}
        if method == 'POST':
            headers['content-type'] = 'application/json'
        identity = request_identity(task['id'], target.origin, method, url, headers, b'')
        return BrowserHttpRequest(task_id=task['id'], target_origin=target.origin,
            preflight_sha256=digest(grant['body']), method=method, url=url,
            headers=headers, body=b'', identity=identity)

    broker = VisibleBrowserHttpExecutionBroker(max_requests=16)
    broker._validate_target(task, grant, target)
    allowed = request(target.origin + '/vuln/sql-search?q=1%20OR%201%3D1')
    broker._validate_request(task, grant, target, allowed, allow_post=False)
    for denied in (
        request(target.origin + '/vuln/sql-search?q=baseline&next=/'),
        request(target.origin + '/reset?extra=1'),
    ):
        with pytest.raises(TaskError, match='active_probe_fixture_request_not_allowlisted'):
            broker._validate_request(task, grant, target, denied, allow_post=False)
    with pytest.raises(TaskError, match='browser_http_post_not_authorized'):
        broker._validate_request(task, grant, target,
            request(target.origin + '/vuln/sql-search?q=baseline', 'POST'),
            allow_post=False)
    engine.dispose()


@pytest.mark.parametrize(('fixture_profile','legacy'),[
    ('active_probe_sql_get_v1',False),
    ('active_probe_sql_get_v1',True),
    ('active_probe_sql_post_v1',False),
    ('active_probe_sql_post_v1',True),
])
def test_active_sql_browser_receipt_accepts_exact_variant_menu_and_legacy_singleton(
        fixture_profile,legacy):
    from app.audit_strategy_registry import (ACTIVE_SQL_GET_RESPONSE_SHAPE,
        ACTIVE_SQL_POST_RESPONSE_SHAPE,active_sql_strategies_for_profile)

    task_id='33333333-3333-4333-8333-333333333333'
    broad=(ACTIVE_SQL_GET_RESPONSE_SHAPE if fixture_profile=='active_probe_sql_get_v1'
        else ACTIVE_SQL_POST_RESPONSE_SHAPE)
    if legacy:
        menu=[dict(broad)]
        selected=dict(broad)
    else:
        menu=active_sql_strategies_for_profile(fixture_profile)
        selected=menu[-1]
    plan={'action':'ASSEMBLE','ask_fields':[],
        'hypothesis_refs':['request_response_shape_flow'],'rule_ir':selected}
    model_bodies=[{'kind':'model_forward','slot':slot,'forward_count':1}
        for slot in ('A','B')]
    body={'kind':'abstract_planner','task_id':task_id,'revision':2,
        'expires_at':time.time()+120,'execution_authorized':False,
        'missing_axes':[],'plan':plan,'plan_sha256':digest(plan),
        'available_strategies':menu,'available_strategies_sha256':digest(menu),
        'model_receipt_hashes':[digest(row) for row in model_bodies]}
    receipt={'body':body,'signature':_signature(body)}
    task={'id':task_id,'revision':3}
    grant={'body':{'revision':3}}
    target=SimpleNamespace(attestation={'fixture_profile':fixture_profile})
    action={'spec':{'plan_receipt_sha256':digest(body)}}

    class Store:
        def event_list(self,_task_id):
            return [
                {'type':'abstract_plan','payload':body},
                {'type':'model_forward_receipts','payload':{'receipts':model_bodies}},
            ]

    assert VisibleBrowserHttpExecutionBroker._validate_plan_receipt(
        Store(),task,grant,target,action,receipt)==digest(body)


@pytest.mark.parametrize(('status', 'expected_outcome', 'expected_action_status'), [
    ('not_started', 'not_started', 'not_started'),
    ('outcome_unknown', 'unknown_outcome', 'unknown_outcome'),
])
def test_failure_receipt_commits_terminal_action_and_unblocks_waiter(
        http_state, status, expected_outcome, expected_action_status):
    _engine, store, target, task, grant = http_state
    request = make_request(task, target, grant)
    broker, action, command = prepare_dispatched(http_state, request)
    result = {'command_id': command['command_id'], 'command_token': command['command_token'],
        'status': status,
        'failure_class': 'browser_unavailable' if status == 'not_started' else 'browser_execution_unknown'}

    ack = broker.complete(task['id'], action['id'], result, store)

    assert ack == {'status': status, 'duplicate': False}
    with pytest.raises(TaskConflict, match='browser_http_execution_'):
        broker._wait(command['command_id'], store)
    assert store.action_list(task['id'])[0]['status'] == expected_action_status
    stopped = [row['payload'] for row in store.event_list(task['id'])
        if row['type'] == 'action_execution_stopped']
    assert stopped[-1]['outcome'] == expected_outcome


def test_browser_http_api_claim_and_result_are_strict_and_task_bound(http_state):
    _engine, store, target, task, grant = http_state
    request = make_request(task, target, grant)
    broker, action, command = prepare_dispatched(http_state, request, claim=False)
    service = type('Service', (), {
        'store': store, 'browser_execution_broker': None,
        'browser_http_execution_broker': broker,
    })()
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store
    app.state.audit_preflight_service = service
    path = f"/api/audit/tasks/{task['id']}/browser-http-executions/{action['id']}"
    try:
        with TestClient(app) as client:
            claim = client.post(path + '/claim', json={'command_id': command['command_id']})
            assert claim.status_code == 200, claim.text
            claimed = claim.json()['command']
            response = completed_result(claimed, target)
            result = client.post(path + '/result', json=response)
            assert result.status_code == 200, result.text
            assert result.json() == {'accepted': True, 'status': 'completed', 'duplicate': False}
            malformed = client.post(path + '/result', json={**response, 'diagnostic': 'raw'})
            assert malformed.status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_task_bound_get_transport_uses_visible_browser_broker_and_records_receipt(http_state):
    _engine, store, target, task, grant = http_state
    broker = VisibleBrowserHttpExecutionBroker(timeout_seconds=5, max_requests=8)
    transport = task_bound_browser_get_transport(store=store, broker=broker,
        task_id=task['id'], grant=grant, target=target, operator_confirmed=True,
        max_requests=4)

    async def run():
        async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
            request = asyncio.create_task(client.get(target.origin + '/app.js'))
            pending = None
            for _ in range(200):
                pending = next(iter(broker._pending.values()), None)
                if (pending is not None and any(row['id'] == pending.command['action_id'] and
                        row['status'] == 'dispatched' for row in store.action_list(task['id']))):
                    break
                if request.done():
                    await request
                await asyncio.sleep(0.005)
            assert pending is not None, 'task-bound executor did not dispatch a browser command'
            command = pending.command
            claimed = broker.claim(task['id'], command['action_id'], command['command_id'], store)
            ack = broker.complete(task['id'], command['action_id'],
                completed_result(claimed, target, body=b'visible browser response'), store)
            response = await request
            return response, ack

    response, ack = asyncio.run(run())
    assert response.status_code == 200
    assert response.content == b'visible browser response'
    assert ack['status'] == 'completed'
    actions = store.action_list(task['id'])
    assert len(actions) == 1 and actions[0]['status'] == 'observed'
    receipt = next(row['payload']['receipt'] for row in store.event_list(task['id'])
        if row['type'] == 'action_observed')
    observation = receipt['observation']
    assert observation['execution_surface'] == 'electron_visible_browserview_session_fetch'
    assert observation['method'] == 'GET'
    assert observation['raw_request_persisted'] is False
    assert observation['raw_response_persisted'] is False
    assert '/app.js' not in repr(receipt)
    assert 'visible browser response' not in repr(receipt)


def test_task_bound_get_transport_rejects_post_and_closes_without_dispatch(http_state):
    _engine, store, target, task, grant = http_state
    broker = VisibleBrowserHttpExecutionBroker(timeout_seconds=5, max_requests=8)
    transport = task_bound_browser_get_transport(store=store, broker=broker,
        task_id=task['id'], grant=grant, target=target, operator_confirmed=True,
        max_requests=4)

    async def run():
        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(httpx.UnsupportedProtocol, match='active_probe_get_only'):
                await client.post(target.origin + '/echo', content=b'{}',
                    headers={'content-type': 'application/json'})
            with pytest.raises(httpx.NetworkError, match='active_probe_browser_executor_closed'):
                await client.get(target.origin + '/app.js')

    asyncio.run(run())
    assert store.action_list(task['id']) == []
    assert broker._pending == {}


def test_task_bound_get_transport_stops_after_unknown_browser_outcome(http_state):
    _engine, store, target, task, grant = http_state
    broker = VisibleBrowserHttpExecutionBroker(timeout_seconds=5, max_requests=8)
    transport = task_bound_browser_get_transport(store=store, broker=broker,
        task_id=task['id'], grant=grant, target=target, operator_confirmed=True,
        max_requests=4)

    async def run():
        async with httpx.AsyncClient(transport=transport) as client:
            request = asyncio.create_task(client.get(target.origin + '/app.js'))
            pending = None
            for _ in range(200):
                pending = next(iter(broker._pending.values()), None)
                if (pending is not None and any(row['id'] == pending.command['action_id'] and
                        row['status'] == 'dispatched' for row in store.action_list(task['id']))):
                    break
                if request.done():
                    await request
                await asyncio.sleep(0.005)
            assert pending is not None
            command = pending.command
            broker.claim(task['id'], command['action_id'], command['command_id'], store)
            broker.complete(task['id'], command['action_id'], {
                'command_id': command['command_id'], 'command_token': command['command_token'],
                'status': 'outcome_unknown', 'failure_class': 'browser_execution_unknown',
            }, store)
            with pytest.raises(httpx.NetworkError, match='visible_browser_request_failed'):
                await request
            with pytest.raises(httpx.NetworkError, match='active_probe_browser_executor_closed'):
                await client.get(target.origin + '/app.js')

    asyncio.run(run())
    actions = store.action_list(task['id'])
    assert len(actions) == 1 and actions[0]['status'] == 'unknown_outcome'


def test_task_bound_get_transport_reaches_real_electron_webview_when_opted_in(tmp_path):
    """Opt-in local integration: Python broker -> Electron WebView -> task receipt."""
    import os
    import shutil
    import socket
    import subprocess
    import threading
    import time
    from pathlib import Path

    if os.environ.get('BBA_TASK_BOUND_GET_VISIBLE_CHROMIUM_E2E') != '1':
        pytest.skip('set BBA_TASK_BOUND_GET_VISIBLE_CHROMIUM_E2E=1 for loopback Electron E2E')
    if not shutil.which('node'):
        pytest.skip('Node runtime unavailable')

    from app.audit_runtime_contract import _signature
    from app.audit_tasks_api import get_audit_store, router

    root = Path(__file__).resolve().parents[1]
    desktop = root / 'desktop'
    if not (desktop / 'node_modules' / 'electron' / 'package.json').is_file():
        pytest.skip('desktop Electron dependency unavailable')

    engine = create_engine('sqlite:///' + str(tmp_path / 'visible-electron-get.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    target = None
    server = None
    server_thread = None
    electron_process = None
    api_thread = None
    api = FastAPI()
    api.include_router(router)
    api.dependency_overrides[get_audit_store] = lambda: store
    broker = VisibleBrowserHttpExecutionBroker(timeout_seconds=20, max_requests=8)
    api.state.audit_preflight_service = type('Service', (), {
        'store': store, 'browser_execution_broker': None,
        'browser_http_execution_broker': broker,
    })()
    try:
        # This exact disposable fixture is network-none/read-only and is the
        # only target accepted by TaskBoundBrowserGetExecutor.
        target = LocalFixture(matched_suite=True)
        task = store.create(target.origin)
        task = store.control(task['id'], 'start')
        receipts = []
        for slot in ('A', 'B'):
            body = {'kind': 'model_forward', 'slot': slot, 'forward_count': 1,
                'source_sha256': target.script_sha256}
            receipts.append({'body': body, 'signature': _signature(body)})
        grant = issue_preflight(task, target, receipts)
        task = store.transition(task['id'], 'discovering', preflight_receipt=grant)

        sock = socket.socket()
        sock.bind(('127.0.0.1', 0))
        sock.listen(32)
        api_origin = f'http://127.0.0.1:{sock.getsockname()[1]}'
        import uvicorn
        server = uvicorn.Server(uvicorn.Config(api, log_level='error', access_log=False,
            lifespan='off'))
        api_thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
        api_thread.start()
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.025)
        assert server.started, 'temporary_loopback_task_api_unavailable'

        report_path = tmp_path / 'electron-browser-http.json'
        profile_path = tmp_path / 'electron-user-data'
        preflight_sha = digest(grant['body'])
        electron_process = subprocess.Popen([
            shutil.which('node'), str(desktop / 'task-browser-http-broker-e2e.cjs'),
            str(report_path), str(profile_path), api_origin, task['id'], target.origin,
            preflight_sha,
        ], cwd=desktop, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, 'ELECTRON_NO_ATTACH_CONSOLE': '1'})

        stage_path = Path(str(report_path) + '.stage')
        browser_ready_deadline = time.monotonic() + 25
        browser_stage = None
        while time.monotonic() < browser_ready_deadline:
            if stage_path.is_file():
                try:
                    browser_stage = __import__('json').loads(stage_path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    browser_stage = None
                if browser_stage and browser_stage.get('stage') == 'failed':
                    stdout, stderr = electron_process.communicate(timeout=10)
                    raise AssertionError(f'electron_browser_setup_failed: {browser_stage}; {stdout}; {stderr}')
                if browser_stage and (browser_stage.get('stage') == 'browser_ready' or
                        browser_stage.get('browser_ready') is True):
                    break
            if electron_process.poll() is not None:
                stdout, stderr = electron_process.communicate(timeout=5)
                raise AssertionError(f'electron_exit_before_browser_ready: {stdout}; {stderr}')
            time.sleep(0.05)
        assert browser_stage and browser_stage.get('browser_ready') is True, \
            f'electron_browser_not_ready: {browser_stage}'

        transport = task_bound_browser_get_transport(store=store, broker=broker,
            task_id=task['id'], grant=grant, target=target, operator_confirmed=True,
            max_requests=4)

        async def request_through_task_browser():
            async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
                return await client.get(target.origin + '/app.js',
                    headers={'accept': 'application/javascript'})

        try:
            response = asyncio.run(request_through_task_browser())
        except Exception as error:
            if electron_process.poll() is None:
                electron_process.terminate()
            try:
                stdout, stderr = electron_process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                stdout, stderr = '', 'electron termination timed out'
            try:
                browser_stage = __import__('json').loads(stage_path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                browser_stage = None
            raise AssertionError(
                f'visible_browser_request_failed: stage={browser_stage}; stdout={stdout}; stderr={stderr}'
            ) from error
        stdout, stderr = electron_process.communicate(timeout=20)
        assert electron_process.returncode == 0, f'{stdout}\n{stderr}'
        electron_report = __import__('json').loads(report_path.read_text(encoding='utf-8'))
        assert electron_report['status'] == 'passed'
        assert electron_report['execution_surface'] == 'electron_visible_webview_session_fetch'
        assert electron_report['partition_session_matches_webview'] is True
        assert electron_report['task_receipt_committed'] is True
        assert electron_report['raw_response_persisted'] is False
        assert electron_report['visible_webview_capture']['captured'] is True
        assert electron_report['visible_webview_capture']['width'] > 0
        assert electron_report['visible_webview_capture']['height'] > 0
        assert Path(str(report_path) + '.webview.png').stat().st_size > 128
        assert response.status_code == 200
        assert response.content == MATCHED_SUITE_SCRIPT.encode()
        actions = store.action_list(task['id'])
        assert len(actions) == 1 and actions[0]['status'] == 'observed'
        observed = next(row['payload']['receipt'] for row in store.event_list(task['id'])
            if row['type'] == 'action_observed')
        assert observed['observation']['execution_surface'] == 'electron_visible_browserview_session_fetch'
        assert observed['observation']['raw_response_persisted'] is False
        assert target.origin + '/app.js' not in repr(store.event_list(task['id']))
        assert MATCHED_SUITE_SCRIPT not in repr(store.event_list(task['id']))
    finally:
        if electron_process is not None and electron_process.poll() is None:
            electron_process.terminate()
            try:
                electron_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                electron_process.kill()
                electron_process.wait(timeout=5)
        if server is not None:
            server.should_exit = True
        if api_thread is not None:
            api_thread.join(timeout=10)
        api.dependency_overrides.clear()
        if target is not None:
            target.close()
        engine.dispose()


@pytest.mark.parametrize('lane',['get','post'])
def test_task_bound_sql_active_probe_uses_real_electron_browser_and_joins_receipts(tmp_path,lane):
    """Opt-in local E2E: bounded SQL GET/POST roles through visible task Chromium."""
    import json
    import os
    import shutil
    import socket
    import subprocess
    import threading
    import time
    import httpx
    from pathlib import Path

    e2e_flag=('BBA_TASK_BOUND_ACTIVE_PROBE_VISIBLE_CHROMIUM_E2E' if lane=='get' else
        'BBA_TASK_BOUND_ACTIVE_SQL_POST_VISIBLE_CHROMIUM_E2E')
    if os.environ.get(e2e_flag) != '1':
        pytest.skip(f'set {e2e_flag}=1 for local Electron E2E')
    if not shutil.which('node'):
        pytest.skip('Node runtime unavailable')

    from app.audit_active_probe_task import (run_task_bound_sql_active_probe,
        summarize_task_bound_sql_probe)
    from app.audit_local_fixture import LocalFixture
    from app.audit_strategy_registry import (ACTIVE_SQL_GET_RESPONSE_SHAPE,
        ACTIVE_SQL_POST_RESPONSE_SHAPE)

    root = Path(__file__).resolve().parents[1]
    desktop = root / 'desktop'
    if not (desktop / 'node_modules' / 'electron' / 'package.json').is_file():
        pytest.skip('desktop Electron dependency unavailable')

    evidence_dir_value = os.environ.get(
        'BBA_TASK_BOUND_ACTIVE_PROBE_VISIBLE_CHROMIUM_EVIDENCE_DIR')
    evidence_dir = Path(evidence_dir_value).resolve() if evidence_dir_value else tmp_path
    if evidence_dir_value:
        try:
            evidence_dir.relative_to(root.resolve())
        except ValueError as exc:
            raise AssertionError('active_probe_evidence_directory_outside_workspace') from exc
        if evidence_dir.exists() and any(evidence_dir.iterdir()):
            raise AssertionError('active_probe_evidence_directory_must_be_empty')
        evidence_dir.mkdir(parents=True, exist_ok=True)

    engine = create_engine('sqlite:///' + str(tmp_path / 'active-probe-visible-browser.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    target = None
    server = None
    electron_process = None
    api_thread = None
    api = FastAPI()
    api.include_router(router)
    api.dependency_overrides[get_audit_store] = lambda: store
    broker = VisibleBrowserHttpExecutionBroker(timeout_seconds=20, max_requests=64)
    api.state.audit_preflight_service = type('Service', (), {
        'store': store, 'browser_execution_broker': None,
        'browser_http_execution_broker': broker,
    })()
    completion_path = tmp_path / 'active-probe-complete'
    try:
        target = LocalFixture(**({'active_probe_sql_get':True} if lane=='get' else
            {'active_probe_sql_post':True}))
        task = store.control(store.create(target.origin)['id'], 'start')
        receipts = []
        input_sha256 = 'd' * 64
        for slot in ('A', 'B'):
            body = {'kind': 'model_forward', 'slot': slot, 'forward_count': 1,
                'source_sha256': target.script_sha256,
                'successor_input_sha256': input_sha256}
            receipts.append({'body': body, 'signature': _signature(body)})
        store.record_runtime_evidence(task['id'], 'model_forward_receipts',
            {'receipts': receipts})
        task=store.get(task['id'])
        strategy=(ACTIVE_SQL_GET_RESPONSE_SHAPE if lane=='get' else
            ACTIVE_SQL_POST_RESPONSE_SHAPE)
        plan={'action':'ASSEMBLE','ask_fields':[],
            'hypothesis_refs':['request_response_shape_flow'],
            'rule_ir':dict(strategy)}
        plan_body={'kind':'abstract_planner','task_id':task['id'],'revision':task['revision'],
            'input_sha256':input_sha256,'request_sha256':'e'*64,'missing_axes':[],
            'nonblocking_unknown_axes':[],
            'model_receipt_hashes':[digest(row['body']) for row in receipts],
            'plan':plan,'plan_sha256':digest(plan),'configured_model':'test-planner',
            'provider_reported_model':'test-planner','http_completion_received':True,
            'available_strategies':[dict(strategy)],
            'available_strategies_sha256':digest([strategy]),
            'expires_at':time.time()+240,'execution_authorized':False,
            'finding_status':'not_evaluated'}
        plan_receipt={'body':plan_body,'signature':_signature(plan_body)}
        store.record_abstract_plan(task['id'],plan_receipt)
        task=store.get(task['id'])
        grant = issue_preflight(task, target, receipts)
        task = store.transition(task['id'], 'discovering', preflight_receipt=grant)

        sock = socket.socket()
        sock.bind(('127.0.0.1', 0))
        sock.listen(32)
        api_origin = f'http://127.0.0.1:{sock.getsockname()[1]}'
        import uvicorn
        # This task API exposes HTTP only; disabling Uvicorn's optional
        # websocket auto-detection avoids importing an unrelated ws backend.
        server = uvicorn.Server(uvicorn.Config(api, log_level='error',
            access_log=False, lifespan='off', ws='none'))
        api_thread = threading.Thread(target=server.run,
            kwargs={'sockets': [sock]}, daemon=True)
        api_thread.start()
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.025)
        assert server.started, 'temporary_loopback_task_api_unavailable'

        report_path = evidence_dir / 'active-probe-electron.json'
        profile_path = tmp_path / 'active-probe-electron-profile'
        stage_path = Path(str(report_path) + '.stage')
        electron_process = subprocess.Popen([
            shutil.which('node'), str(desktop / 'task-browser-http-broker-e2e.cjs'),
            str(report_path), str(profile_path), api_origin, task['id'], target.origin,
            digest(grant['body']), str(completion_path),
        ], cwd=desktop, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, 'ELECTRON_NO_ATTACH_CONSOLE': '1'})

        browser_ready_deadline = time.monotonic() + 30
        browser_stage = None
        while time.monotonic() < browser_ready_deadline:
            if stage_path.is_file():
                try:
                    browser_stage = json.loads(stage_path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    browser_stage = None
                if browser_stage and browser_stage.get('stage') == 'failed':
                    stdout, stderr = electron_process.communicate(timeout=10)
                    raise AssertionError(
                        f'electron_browser_setup_failed: {browser_stage}; {stdout}; {stderr}')
                if browser_stage and browser_stage.get('browser_ready') is True:
                    break
            if electron_process.poll() is not None:
                stdout, stderr = electron_process.communicate(timeout=5)
                raise AssertionError(f'electron_exit_before_browser_ready: {stdout}; {stderr}')
            time.sleep(0.05)
        assert browser_stage and browser_stage.get('browser_ready') is True, \
            f'electron_browser_not_ready: {browser_stage}'

        try:
            scan_report = asyncio.run(run_task_bound_sql_active_probe(
                store=store, broker=broker, task_id=task['id'], grant=grant,
                target=target, operator_confirmed=True,plan_receipt=plan_receipt))
        finally:
            completion_path.write_text('done', encoding='utf-8')

        stdout, stderr = electron_process.communicate(timeout=45)
        assert electron_process.returncode == 0, f'{stdout}\n{stderr}'
        electron_report = json.loads(report_path.read_text(encoding='utf-8'))
        assert electron_report['status'] == 'passed'
        assert electron_report['execution_surface'] == 'electron_visible_webview_session_fetch'
        assert electron_report['partition_session_matches_webview'] is True
        assert electron_report['action_count'] == scan_report['task_browser_execution']['transport_request_count']
        assert electron_report['task_receipt_committed'] is True
        assert electron_report['raw_request_persisted'] is False
        assert electron_report['raw_response_persisted'] is False
        assert scan_report['counts']['confirmed_positive'] == 1
        positives = [row for row in scan_report['probes']
            if row.get('decision') == 'confirmed_positive']
        assert len(positives) == 1
        assert positives[0]['task_browser_receipts']['complete'] is True
        assert positives[0]['typed_oracle']['matched_reference_clean'] is True
        assert positives[0]['typed_oracle']['matched_negative_clean'] is True
        assert positives[0]['typed_oracle']['fresh_reset'] is True
        assert positives[0]['typed_oracle']['positive_authority'] is True
        assert positives[0]['typed_oracle']['row_counts']=={
            'candidate':2,'reference':1,'replay':2,'negative':0}
        response_rows=positives[0]['responses']
        assert response_rows['candidate']['json']['numbers']['rows']==2
        assert response_rows['control']['json']['numbers']['rows']==1
        assert response_rows['replay']['json']['numbers']['rows']==2
        assert response_rows['negative']['json']['numbers']['rows']==0
        assert all('DIFFERENTIAL' not in response_rows[key]['json']['tokens']
            for key in ('control','candidate','replay','negative'))
        assert scan_report['promotion'] == {
            'training': False, 'memory': False, 'payload_catalog': False,
            'vulnerability_claim': False,
        }
        assert scan_report['task_browser_execution']['scope']==target.fixture_profile
        summary_receipt=summarize_task_bound_sql_probe(scan_report,task_id=task['id'],
            grant=grant,target=target,plan_receipt=plan_receipt)
        assert summary_receipt['body']['schema_version']=='bba-task-active-probe-summary-v2'
        typed_evidence=summary_receipt['body']['typed_effect_evidence']
        assert typed_evidence['row_counts']=={
            'candidate':2,'reference':1,'replay':2,'negative':0}
        assert all(typed_evidence['checks'].values())
        assert set(typed_evidence['role_receipts'])=={
            'reset','reference','candidate','replay','negative'}
        bad_receipt={'body':json.loads(json.dumps(summary_receipt['body']))}
        bad_receipt['body']['typed_effect_evidence']['row_counts']['candidate']=1
        bad_receipt['signature']=_signature(bad_receipt['body'])
        with pytest.raises(TaskError,match='active_probe_summary_typed_effect_invalid'):
            store.record_active_probe_summary(task['id'],bad_receipt)
        store.record_active_probe_summary(task['id'],summary_receipt)
        task=store.get(task['id'])
        task=store.transition(task['id'],'reporting',expected_revision=task['revision'])
        store.transition(task['id'],'completed',expected_revision=task['revision'])
        persisted=store.report(task['id'])['active_probe_summaries']
        assert len(persisted)==1
        assert persisted[0]['evaluation_status']=='evaluator_confirmed_positive'
        assert persisted[0]['fixture_profile']==target.attestation['fixture_profile']
        assert persisted[0]['finding_status']=='not_evaluated'
        assert persisted[0]['model_detection_claim'] is False
        assert persisted[0]['raw_requests_persisted'] is False
        assert persisted[0]['raw_responses_persisted'] is False
        assert persisted[0]['typed_effect_evidence']==typed_evidence
        observations = [
            row['payload']['signed_receipt']['body']
            for row in store.event_list(task['id'], limit=500)
            if row['type'] == 'action_observed'
        ]
        assert len(observations) == electron_report['action_count']
        assert all(row['observation']['execution_surface'] ==
            'electron_visible_browserview_session_fetch' for row in observations)
        assert all(row['observation']['raw_request_persisted'] is False and
            row['observation']['raw_response_persisted'] is False for row in observations)
        # Which parameter was probed must reach the report.  A POST lane's field names are
        # derived from the attested body, so this also proves that derivation ran on the
        # real browser path rather than only in a unit test.
        roles = store.report(task['id'])['parameter_roles']
        assert roles['state'] == 'observed', roles
        assert roles['role_counts'].get('query_term', 0) >= 1, roles
        assert ('form' in roles['placements']) if lane == 'post' else (
            'query' in roles['placements']), roles
        assert roles['raw_names_included'] is False
        assert roles['finding_authority'] is False
        assert roles['role_is_heuristic_not_semantic_proof'] is True
        assert '"q"' not in repr(roles), roles
        summary = {
            'schema_version': 'bba-task-bound-active-probe-e2e-summary-v2',
            'evaluation_scope': 'synthetic_local_fixture_transport_and_oracle_only',
            'lane': lane,
            'finding_claim': 'not_evaluated',
            'target_attestation': {
                key: target.attestation[key] for key in (
                    'fixture_profile', 'network', 'readonly_root', 'mounts',
                    'domain_state', 'reset_strategy')
            },
            'browser': {
                'execution_surface': electron_report['execution_surface'],
                'partition_session_matches_webview':
                    electron_report['partition_session_matches_webview'],
                'action_count': electron_report['action_count'],
                'all_actions_have_task_receipts': electron_report['task_receipt_committed'],
                'raw_request_persisted': electron_report['raw_request_persisted'],
                'raw_response_persisted': electron_report['raw_response_persisted'],
                'visible_capture': electron_report['visible_webview_capture'],
            },
            'counts': scan_report['counts'],
            'typed_effect_evidence': typed_evidence,
            'task_browser_execution': {
                key: scan_report['task_browser_execution'][key]
                for key in ('required_for_confirmation',
                    'confirmed_role_receipt_joins',
                    'task_browser_receipt_join_failures',
                    'transport_request_count', 'scope')
            },
            'probe_evidence': [{
                'family': row.get('family'),
                'decision': row.get('decision'),
                'oracle_status': row.get('typed_oracle', {}).get('status'),
                'reference_clean': row.get('typed_oracle', {}).get('matched_reference_clean'),
                'negative_clean': row.get('typed_oracle', {}).get('matched_negative_clean'),
                'fresh_reset': row.get('typed_oracle', {}).get('fresh_reset'),
                'positive_authority': row.get('typed_oracle', {}).get('positive_authority'),
                'row_counts': row.get('typed_oracle', {}).get('row_counts'),
                'replay_stable': row.get('typed_oracle', {}).get('replay_stable'),
                'task_browser_receipts': row.get('task_browser_receipts'),
            } for row in scan_report['probes']
                if row.get('status') == 'sent'],
            'promotion': scan_report['promotion'],
            'model_accuracy_evaluated': False,
            'trained_model_forward_used': False,
            'deepseek_call_used': False,
        }
        (evidence_dir / 'scan-summary.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    finally:
        completion_path.write_text('done', encoding='utf-8')
        if electron_process is not None and electron_process.poll() is None:
            electron_process.terminate()
            try:
                electron_process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                electron_process.kill()
                electron_process.communicate(timeout=5)
        if server is not None:
            server.should_exit = True
        if api_thread is not None:
            api_thread.join(timeout=10)
        if target is not None:
            target.close()
        engine.dispose()


@pytest.mark.parametrize('lane',['get','post'])
def test_active_sql_probe_runs_through_preflight_worker_and_real_electron_browser(tmp_path,lane):
    """Opt-in integration: visible source capture -> worker/adapter -> Chromium scanner.

    The default mode uses controlled Model/Planner receipts. Set
    BBA_TASK_BOUND_ACTIVE_PROBE_REAL_AI_E2E=1 together with the E2E opt-in to
    run the pinned CPU ModelWorker pair and real DeepSeek abstract planner.
    Both modes are fixture-only engineering evidence, not detector accuracy.
    """
    import json
    import os
    import shutil
    import socket
    import subprocess
    import threading
    import time
    from pathlib import Path

    if os.environ.get('BBA_TASK_BOUND_ACTIVE_PROBE_WORKER_VISIBLE_CHROMIUM_E2E') != '1':
        pytest.skip('set BBA_TASK_BOUND_ACTIVE_PROBE_WORKER_VISIBLE_CHROMIUM_E2E=1 for local Electron E2E')
    real_ai = os.environ.get('BBA_TASK_BOUND_ACTIVE_PROBE_REAL_AI_E2E') == '1'
    if real_ai and lane != 'get':
        pytest.skip('real AI worker E2E remains scoped to the established SQL GET lane')
    if not shutil.which('node'):
        pytest.skip('Node runtime unavailable')

    from app.audit_local_adapter import PlanBoundBrowserAdapter
    from app.audit_local_fixture import LocalFixture
    from app.audit_preflight_worker import PreflightWorkerService
    from app.audit_runtime_contract import digest, _signature
    from app.audit_abstract_planner import build_context, build_feedback_context
    from app.audit_strategy_registry import active_sql_strategies_for_profile, strategy_refs_for
    from app.audit_web_observation import verify_baseline
    if real_ai:
        from app.audit_abstract_planner import AbstractPlanner
        from app.llm_client import LLM_API_KEY, LLM_MODEL
        if not LLM_API_KEY or LLM_MODEL != 'DeepSeek-V4-Flash-0731':
            pytest.skip('real AI lane requires configured DeepSeek-V4-Flash-0731')

    root = Path(__file__).resolve().parents[1]
    desktop = root / 'desktop'
    if not (desktop / 'node_modules' / 'electron' / 'package.json').is_file():
        pytest.skip('desktop Electron dependency unavailable')

    configured_evidence_dir = os.environ.get('BBA_TASK_BOUND_ACTIVE_PROBE_EVIDENCE_DIR')
    evidence_dir = (Path(configured_evidence_dir).resolve() / lane
        if configured_evidence_dir else tmp_path)
    if configured_evidence_dir:
        allowed_evidence_roots = [root.resolve()]
        external_evidence_root = os.environ.get('BBA_TASK_BOUND_ACTIVE_PROBE_EVIDENCE_ROOT')
        if external_evidence_root:
            external_root = Path(external_evidence_root).resolve()
            if not external_root.is_dir():
                raise AssertionError('configured external E2E evidence root must exist')
            allowed_evidence_roots.append(external_root)
        if not any(evidence_dir.is_relative_to(allowed_root)
            for allowed_root in allowed_evidence_roots):
            raise AssertionError('BBA_TASK_BOUND_ACTIVE_PROBE_EVIDENCE_DIR must stay under an explicit evidence root')
        if evidence_dir.exists() and any(evidence_dir.iterdir()):
            raise AssertionError('BBA_TASK_BOUND_ACTIVE_PROBE_EVIDENCE_DIR lane child must be empty')
        evidence_dir.mkdir(parents=True, exist_ok=True)

    engine = create_engine('sqlite:///' + str(tmp_path / 'active-probe-worker-visible-browser.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    target = None
    server = None
    electron_process = None
    api_thread = None
    service = None
    api = FastAPI()
    api.include_router(router)
    api.dependency_overrides[get_audit_store] = lambda: store
    broker = VisibleBrowserHttpExecutionBroker(timeout_seconds=20, max_requests=64)

    class TestWorker:
        def __init__(self, fixture):
            self.fixture = fixture

        def forward(self, script, *, baseline_capture):
            assert script == self.fixture.script
            assert verify_baseline(baseline_capture, script)
            capture_body = baseline_capture['receipt']['body']
            receipts = []
            for slot in ('A', 'B'):
                body = {
                    'kind': 'model_forward', 'slot': slot, 'forward_count': 1,
                    'input_completeness': 'synthetic_e2e_receipt',
                    'checkpoint_sha256': slot.lower() * 64,
                    'source_sha256': self.fixture.script_sha256,
                    'baseline_task_id': capture_body['task_id'],
                    'baseline_session_id': capture_body['session_id'],
                    'baseline_revision': capture_body['revision'],
                    'baseline_expires_at': capture_body['expires_at'],
                    'baseline_receipt_sha256': digest(capture_body),
                    'successor_input_sha256': baseline_capture['input']['input_sha256'],
                }
                receipts.append({'body': body, 'signature': _signature(body)})
            return receipts

        def close(self):
            pass

    fixture_profile = ('active_probe_sql_get_v1' if lane == 'get' else
        'active_probe_sql_post_v1')
    strategies = active_sql_strategies_for_profile(fixture_profile)
    # Select a specific, source-bound strategy first; feedback must choose the
    # distinct sibling from the committed candidate receipt.
    strategy = dict(strategies[0])

    class TestPlanner:
        def plan(self, task, capture, receipts):
            context = build_context(task, capture, receipts)
            menu = context['available_strategies']
            refs = strategy_refs_for(task['id'], task['revision'],
                context['input_sha256'], menu, context['capture_receipt_sha256'],
                context['fixture_profile'])
            selected_ref = refs[menu.index(strategy)]
            plan = {
                'action': 'ASSEMBLE', 'ask_fields': [],
                'hypothesis_refs': ['request_response_shape_flow'],
                'rule_ir': dict(strategy),
            }
            body = {
                'kind': 'abstract_planner', 'task_id': task['id'],
                'revision': task['revision'],
                'input_sha256': context['input_sha256'],
                'request_sha256': 'e' * 64, 'missing_axes': [],
                'nonblocking_unknown_axes': context['nonblocking_unknown_axes'],
                'model_receipt_hashes': [digest(row['body']) for row in receipts],
                'plan': plan, 'plan_sha256': digest(plan),
                'configured_model': 'synthetic-worker-e2e-planner',
                'provider_reported_model': 'synthetic-worker-e2e-planner',
                'http_completion_received': True,
                'capture_receipt_sha256': context['capture_receipt_sha256'],
                'fixture_profile': context['fixture_profile'],
                'available_strategy_refs': refs,
                'available_strategy_refs_sha256': digest(refs),
                'selected_strategy_ref': selected_ref,
                'available_strategies': menu,
                'available_strategies_sha256': digest(menu),
                'expires_at': time.time() + 240, 'execution_authorized': False,
                'finding_status': 'not_evaluated',
            }
            return {'body': body, 'signature': _signature(body)}

        def plan_feedback(self, store, task_id, capture, receipts, parent_plan, execution):
            # The worker's feedback input is reconstructed from only a signed,
            # committed BrowserView receipt. Oracle labels and wire material are
            # never passed through this planner contract.
            observation = execution['body']['observation']
            assert observation.get('raw_request_persisted') is False
            assert observation.get('raw_response_persisted') is False
            assert 'raw_request' not in observation and 'raw_response' not in observation
            context, task_state, binding = build_feedback_context(
                store, task_id, capture, receipts, parent_plan, execution)
            feedback_strategies = context['available_strategies']
            assert len(feedback_strategies) == 1
            refs = strategy_refs_for(task_id, task_state['revision'],
                context['input_sha256'], feedback_strategies,
                context['capture_receipt_sha256'], context['fixture_profile'])
            plan = {
                'action': 'REPAIR', 'ask_fields': [],
                'hypothesis_refs': ['failure_feedback', 'request_response_shape_flow'],
                'rule_ir': dict(feedback_strategies[0]),
            }
            body = {
                'kind': 'abstract_feedback_plan', 'task_id': task_id,
                'revision': task_state['revision'],
                'input_sha256': context['input_sha256'],
                'request_sha256': 'f' * 64, 'missing_axes': context['missing_axes'],
                'nonblocking_unknown_axes': context['nonblocking_unknown_axes'],
                'model_receipt_hashes': [digest(row['body']) for row in receipts],
                'plan': plan, 'plan_sha256': digest(plan),
                'configured_model': 'synthetic-worker-e2e-planner',
                'provider_reported_model': 'synthetic-worker-e2e-planner',
                'http_completion_received': True,
                'capture_receipt_sha256': context['capture_receipt_sha256'],
                'fixture_profile': context['fixture_profile'],
                'available_strategy_refs': refs,
                'available_strategy_refs_sha256': digest(refs),
                'selected_strategy_ref': refs[0],
                'available_strategies': feedback_strategies,
                'available_strategies_sha256': digest(feedback_strategies),
                'expires_at': min(time.time() + 240,
                    capture['receipt']['body']['expires_at']),
                'execution_authorized': False, 'finding_status': 'not_evaluated',
                'new_model_forwards': 0,
                'action_changed': True, 'strategy_changed': True,
                **binding,
            }
            return {'body': body, 'signature': _signature(body)}

    if real_ai:
        class LiveDeepSeekPlanner(AbstractPlanner):
            def plan(self, task, capture, receipts):
                receipt = super().plan(task, capture, receipts)
                body = dict(receipt['body'])
                body['planner_source'] = 'real_deepseek'
                return {'body': body, 'signature': _signature(body)}

        worker_kwargs = {'planner_factory': LiveDeepSeekPlanner}
    else:
        worker_kwargs = {
            'model_factory': lambda _path: TestWorker(target),
            'planner_factory': TestPlanner,
        }

    try:
        target = LocalFixture(**({'active_probe_sql_get':True} if lane=='get' else
            {'active_probe_sql_post':True}), relay_port=19793)
        task = store.create(target.origin)
        service = PreflightWorkerService(
            store, tmp_path / 'worker-logs',
            **worker_kwargs,
            adapter_factory=PlanBoundBrowserAdapter,
            dispatch_local_fixture_probes=True,
            browser_http_execution_broker=broker,
        )
        api.state.audit_preflight_service = service

        sock = socket.socket()
        sock.bind(('127.0.0.1', 0))
        sock.listen(32)
        api_origin = f'http://127.0.0.1:{sock.getsockname()[1]}'
        import uvicorn
        server = uvicorn.Server(uvicorn.Config(api, log_level='error',
            access_log=False, lifespan='off'))
        api_thread = threading.Thread(target=server.run,
            kwargs={'sockets': [sock]}, daemon=True)
        api_thread.start()
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.025)
        assert server.started, 'temporary_loopback_task_api_unavailable'

        report_path = evidence_dir / 'active-probe-worker-electron.json'
        profile_path = tmp_path / 'active-probe-worker-electron-profile'
        stage_path = Path(str(report_path) + '.stage')
        completion_path = tmp_path / 'active-probe-worker-complete'
        electron_process = subprocess.Popen([
            shutil.which('node'), str(desktop / 'task-browser-http-broker-e2e.cjs'),
            str(report_path), str(profile_path), api_origin, task['id'], target.origin, '',
            str(completion_path), 'preflight-worker',
            ], cwd=desktop, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env={key: value for key, value in os.environ.items()
            if 'API_KEY' not in key.upper() and 'TOKEN' not in key.upper()
            and not key.lower().endswith('_proxy')}
            | {'ELECTRON_NO_ATTACH_CONSOLE': '1'})

        deadline = time.monotonic() + 45
        future = None
        latest_stage = None
        while time.monotonic() < deadline:
            if stage_path.is_file():
                try:
                    latest_stage = json.loads(stage_path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    latest_stage = None
                if latest_stage and latest_stage.get('stage') == 'failed':
                        raise AssertionError(f'electron_worker_browser_setup_failed:{latest_stage}')
            future = service.jobs.get(task['id'])
            if future is not None:
                break
            if electron_process.poll() is not None:
                    raise AssertionError(
                        f'electron_exited_before_worker_start:{electron_process.returncode}; {latest_stage}')
            time.sleep(0.05)
        assert future is not None, f'production_worker_not_started:{latest_stage}'
        worker_result = future.result(timeout=240 if real_ai else 100)
        report = store.report(task['id'])
        model_receipts = report['model_receipts']
        plan_receipts = report['abstract_plan_receipts']
        active_summaries = report['active_probe_summaries']
        receipt_summary = {
            'worker_status': worker_result.get('status'),
            'task_status': report['task_status'],
            'model_receipts': [{key: row.get(key) for key in (
                'slot', 'forward_count', 'model_profile', 'checkpoint_sha256',
                'input_completeness', 'baseline_capture_id') if key in row}
                for row in model_receipts],
            'abstract_plan_receipts': [{
                'planner_source': row.get('planner_source'),
                'provider_reported_model': row.get('provider_reported_model'),
                'http_completion_received': row.get('http_completion_received'),
                'action': row.get('plan', {}).get('action'),
                'rule_ir': row.get('plan', {}).get('rule_ir'),
                'missing_axes': row.get('missing_axes'),
                'available_strategy_count': len(row.get('available_strategies', [])),
            } for row in plan_receipts],
            'abstract_feedback_plan_receipts': [{
                'planner_source': row.get('planner_source'),
                'provider_reported_model': row.get('provider_reported_model'),
                'http_completion_received': row.get('http_completion_received'),
                'action': row.get('plan', {}).get('action'),
                'rule_ir': row.get('plan', {}).get('rule_ir'),
                'strategy_changed': row.get('strategy_changed'),
                'new_model_forwards': row.get('new_model_forwards'),
                'available_strategy_count': len(row.get('available_strategies', [])),
            } for row in report['abstract_feedback_plan_receipts']],
            'active_probe_summaries': [{key: row.get(key) for key in (
                'evaluation_status', 'finding_status', 'accuracy_evaluated',
                'model_detection_claim', 'scanner_evidence_sha256', 'counts',
                'typed_effect_evidence') if key in row}
                for row in active_summaries],
            'feedback_failure_class': worker_result.get('feedback_failure_class'),
            'feedback_failure_code': worker_result.get('feedback_failure_code'),
            'feedback_action': worker_result.get('feedback_action'),
            'feedback_action_dispatched': worker_result.get('feedback_action_dispatched'),
            'followup_dispatches': worker_result.get('followup_dispatches'),
            'fixture': {key: target.attestation.get(key) for key in (
                'image_id', 'network', 'readonly_root', 'mounts', 'fixture_profile',
                'reset_strategy', 'source_sha256')},
            'real_ai_lane': real_ai,
            'training': False,
        }
        (evidence_dir / 'worker-live-diagnostic.json').write_text(
            json.dumps(receipt_summary, ensure_ascii=False, indent=2), encoding='utf-8')
        assert worker_result['status'] == 'active_probe_feedback_followup_observed', worker_result
        completion_path.write_text('done', encoding='utf-8')
        stdout, stderr = electron_process.communicate(timeout=45)
        assert electron_process.returncode == 0, f'{stdout}\n{stderr}'

        electron_report = json.loads(report_path.read_text(encoding='utf-8'))
        assert electron_report['status'] == 'passed'
        assert electron_report['execution_surface'] == 'electron_visible_webview_session_fetch'
        assert electron_report['partition_session_matches_webview'] is True
        assert electron_report['task_receipt_committed'] is True
        assert electron_report['raw_request_persisted'] is False
        assert electron_report['raw_response_persisted'] is False
        assert electron_report['worker_setup']['source_coverage'] == 'parsed_main_frame_scripts'
        assert electron_report['worker_setup']['script_count'] == 1
        assert electron_report['worker_setup']['omitted_script_count'] == 0
        assert electron_report['worker_setup']['response_page_binding_recorded'] is True
        assert electron_report['worker_setup']['page_observation']['origin'] == target.origin
        assert electron_report['visible_webview_observation']['origin'] == target.origin
        assert not Path(str(report_path) + '.webview.png').exists()

        assert report['task_status'] == 'completed'
        assert report['verdict']['status'] == 'not_evaluated'
        assert len(report['active_probe_summaries']) == 2
        assert len(report['abstract_feedback_plan_receipts']) == 1
        feedback_receipt = report['abstract_feedback_plan_receipts'][0]
        assert feedback_receipt['plan']['action'] == 'REPAIR'
        assert feedback_receipt['strategy_changed'] is True
        assert feedback_receipt['new_model_forwards'] == 0
        summaries = report['active_probe_summaries']
        rebound_rows = report['sql_feedback_preflight_rebounds']
        assert len(rebound_rows) == 1
        assert rebound_rows[0]['task_id'] == task['id']
        assert rebound_rows[0]['first_summary_plan_sha256'] == summaries[0]['plan_receipt_sha256']
        assert rebound_rows[0]['parent_preflight_sha256'] == summaries[0]['preflight_sha256']
        assert rebound_rows[0]['successor_preflight_sha256'] == summaries[1]['preflight_sha256']
        assert rebound_rows[0]['feedback_plan_sha256'] == summaries[1]['plan_receipt_sha256']
        assert rebound_rows[0]['target_identity_sha256'] == summaries[1]['target_identity_sha256']
        for summary in summaries:
            assert summary['evaluation_status'] in {
                'evaluator_confirmed_positive', 'candidate_only', 'matched_negative'}
            assert summary['finding_status'] == 'not_evaluated'
            assert summary['accuracy_evaluated'] is False
            assert summary['model_detection_claim'] is False
            assert summary['raw_requests_persisted'] is False
            assert summary['raw_responses_persisted'] is False
            typed_evidence = summary.get('typed_effect_evidence')
            if typed_evidence is not None:
                assert typed_evidence['schema_version'] == 'bba-sql-row-count-evidence-v1'
                assert typed_evidence['oracle_name'] == 'codex_vuln_lab_sql_injection_v3'
                assert typed_evidence['decision'] == 'confirmed_positive'
                assert all(value is True for value in typed_evidence['checks'].values())
                role_receipts = typed_evidence['role_receipts']
                assert set(role_receipts) == {'reset', 'reference', 'candidate', 'replay', 'negative'}
                action_evidence = dict(zip(summary['action_ids'], summary['evidence_sha256']))
                assert all(ref['action_id'] in action_evidence and
                    action_evidence[ref['action_id']] == ref['evidence_sha256']
                    for ref in role_receipts.values())
        actions = store.action_list(task['id'])
        observed_ids = {row['id'] for row in actions if row['status'] == 'observed'}
        scanner_role_ids = set().union(*(set(summary['action_ids']) for summary in summaries))
        assert len(actions) == electron_report['action_count']
        assert len(observed_ids) == electron_report['action_count']
        scanner_action_count = sum(len(summary['action_ids']) for summary in summaries)
        assert len(scanner_role_ids) == worker_result['actions'] == scanner_action_count
        assert 10 <= scanner_action_count <= 20
        assert scanner_role_ids <= observed_ids
        event_types = [row['type'] for row in store.event_list(task['id'], limit=500)]
        assert 'browser_source_analysis' in event_types
        assert 'browser_observation_batch' in event_types
        assert 'browser_response_page_binding_batch' in event_types
        assert 'model_forward_receipts' in event_types
        assert 'abstract_plan' in event_types
        assert 'abstract_feedback_plan' in event_types
        assert 'sql_feedback_candidate_selected' in event_types
        assert 'sql_feedback_preflight_rebound' in event_types
        assert 'active_probe_summary' in event_types
        event_json = json.dumps(store.event_list(task['id'], limit=500), ensure_ascii=False)
        assert target.script not in event_json
        unjoined_ids = observed_ids - scanner_role_ids
        assert len(unjoined_ids) == 4
        observed_receipts = {
            event['payload']['action_id']: event['payload']['signed_receipt']['body']
            for event in store.event_list(task['id'], limit=500)
            if event['type'] == 'action_observed'
        }
        rebound = next(row['payload'] for row in store.event_list(task['id'], limit=500)
            if row['type'] == 'sql_feedback_preflight_rebound')
        setup_by_preflight = {}
        for action_id in unjoined_ids:
            action = next(row for row in actions if row['id'] == action_id)
            receipt = observed_receipts[action_id]
            setup_by_preflight.setdefault(receipt['preflight_sha256'], []).append(
                (action, receipt, receipt['observation']))
        assert set(setup_by_preflight) == {
            rebound['parent_preflight_sha256'], rebound['successor_preflight_sha256']}
        expected_setup_paths = {hashlib.sha256(b'/').hexdigest(),
            hashlib.sha256(b'/reset').hexdigest()}
        parent_plan_hash = digest(plan_receipts[0])
        feedback_plan_hash = digest(report['abstract_feedback_plan_receipts'][0])
        for expected_preflight, expected_plan in (
                (rebound['parent_preflight_sha256'], parent_plan_hash),
                (rebound['successor_preflight_sha256'], feedback_plan_hash)):
            rows = setup_by_preflight[expected_preflight]
            assert len(rows) == 2
            assert {row[2]['path_sha256'] for row in rows} == expected_setup_paths
            for action, receipt, observation in rows:
                assert receipt['task_id'] == task['id']
                assert receipt['preflight_sha256'] == expected_preflight
                assert action['spec']['plan_receipt_sha256'] == expected_plan
                assert observation['method'] == 'GET'
                assert observation['query_field_names'] == []
                assert observation['request_bytes'] == 0
                assert observation['raw_request_persisted'] is False
                assert observation['raw_response_persisted'] is False
                assert receipt['target_attestation']['fixture_profile'] == fixture_profile
                assert receipt['target_attestation']['network'] == 'none'
                assert receipt['target_attestation']['mounts'] == []
        parent_sessions = {row[1]['session_id'] for row in
            setup_by_preflight[rebound['parent_preflight_sha256']]}
        successor_sessions = {row[1]['session_id'] for row in
            setup_by_preflight[rebound['successor_preflight_sha256']]}
        assert len(parent_sessions) == len(successor_sessions) == 1
        assert parent_sessions.isdisjoint(successor_sessions)
        assert all(row['observation']['raw_request_persisted'] is False and
            row['observation']['raw_response_persisted'] is False
            for row in [
                event['payload']['signed_receipt']['body']
                for event in store.event_list(task['id'], limit=500)
                if event['type'] == 'action_observed'
            ])

        # Independently read the completed same-task record back through the
        # loopback Task API before the workbench reloads it through its own UI path.
        task_api_base = api_origin + '/api/audit/tasks/' + task['id']
        task_response = httpx.get(task_api_base, timeout=5, trust_env=False)
        report_response = httpx.get(task_api_base + '/report', timeout=5, trust_env=False)
        assert task_response.status_code == report_response.status_code == 200
        api_task = task_response.json()
        api_report = report_response.json()
        assert api_task['id'] == api_report['task_id'] == task['id']
        assert api_task['status'] == 'completed'
        assert len(api_report['active_probe_summaries']) == 2
        assert len(api_report['sql_feedback_preflight_rebounds']) == 1
        assert api_report['verdict']['status'] == 'not_evaluated'
        assert all(row['raw_requests_persisted'] is False and
            row['raw_responses_persisted'] is False for row in api_report['active_probe_summaries'])
        # Start a fresh, isolated workbench against this still-running loopback
        # Task API. The smoke opens the task through the normal task-list row and
        # task-inspect IPC path; it does not inject a JSON display fixture or
        # copy report fields into renderer state.
        ui_evidence_dir = evidence_dir / f'task-report-api-ui-{lane}'
        ui_evidence_dir.mkdir(parents=True, exist_ok=True)
        ui_user_data = tmp_path / f'electron-report-ui-{lane}'
        ui_env = {key: value for key, value in os.environ.items()
            if 'API_KEY' not in key.upper() and 'TOKEN' not in key.upper()
            and not key.lower().endswith('_proxy')}
        ui_env.update({
            'BBA_DESKTOP_E2E': '1',
            'BBA_TASK_API_ORIGIN': api_origin,
            'BBA_SMOKE_EXISTING_REPORT_TASK_ID': task['id'],
            'BBA_SMOKE_CAPABILITY_API_EXPECTED_STATUS': 'ready',
            'BBA_SMOKE_OFFLINE_BACKEND': '0',
            'BBA_DESKTOP_TEST_USER_DATA_DIR': str(ui_user_data),
            'BBA_SMOKE_EVIDENCE_DIR': str(ui_evidence_dir),
            'ELECTRON_NO_ATTACH_CONSOLE': '1',
        })
        from tests.desktop_e2e_support import resolve_packaged_executable
        staged_executable = resolve_packaged_executable(root, desktop)
        ui_command = ([str(staged_executable), '--smoke', '--smoke-capability-ui-task-report-dom']
            if staged_executable else
            [shutil.which('node'), 'node_modules/electron/cli.js', '.',
                '--smoke', '--smoke-capability-ui-task-report-dom'])
        ui_result = subprocess.run(ui_command, cwd=desktop, env=ui_env,
            capture_output=True, text=True, timeout=90)
        assert ui_result.returncode == 0, ui_result.stdout + '\n' + ui_result.stderr
        ui_report_path = ui_evidence_dir / 'task-capability-ui.json'
        ui_report = json.loads(ui_report_path.read_text(encoding='utf-8'))
        assert ui_report['status'] == 'passed', ui_report
        assert ui_report['synthetic_display_fixture'] is False
        assert ui_report['persisted_task_detail_loaded_from_api'] is True
        assert ui_report['persisted_task_detail_load_path'] == 'task_list_row_to_task_inspect'
        assert ui_report['persisted_task_id'] == task['id']
        assert ui_report['persisted_report_status'] == 'completed'
        assert ui_report['persisted_summary_count'] == 2
        assert ui_report['persisted_feedback_rebound_count'] == 1
        assert ui_report['persisted_event_count'] > 0
        assert ui_report['real_task_receipt_notice_visible'] is True
        assert ui_report['model_receipt_status_matches_contract'] is True
        assert ui_report['oracle_not_evaluated_visible'] is True
        assert ui_report['sql_feedback_rounds_visible'] is True
        assert ui_report['sql_feedback_row_counts_visible'] is True
        assert ui_report['sql_feedback_accuracy_remains_unassessed'] is True
        assert ui_report['task_api_status'] == 'ready'
        assert ui_report['no_model_forward_or_provider_call'] is True
        assert ui_report['no_probe_action'] is True
        assert ui_report['screenshot_capture_requested'] is False
        assert ui_report['screenshot_api_calls'] == 0
        assert not list(ui_evidence_dir.rglob('*.png'))

        if real_ai:
            assert len(model_receipts) == 2
            assert {row.get('slot') for row in model_receipts} == {'A', 'B'}
            assert all(row.get('forward_count') == 1 for row in model_receipts)
            plan_receipt = plan_receipts[-1]
            assert plan_receipt.get('planner_source') == 'real_deepseek'
            assert plan_receipt.get('provider_reported_model') == 'DeepSeek-V4-Flash-0731'
            assert plan_receipt.get('http_completion_received') is True
            assert plan_receipt.get('plan', {}).get('action') in {'ASSEMBLE', 'REPAIR'}
            assert plan_receipt.get('plan', {}).get('rule_ir') in strategies
            assert plan_receipt.get('execution_authorized') is False

        def evidence_reference(path):
            try:
                return path.relative_to(root).as_posix()
            except ValueError:
                return str(path)

        safe_summary = {
            'schema_version': 'bba-task-active-sql-worker-e2e-summary-v1',
            'lane': lane,
            'evaluation_scope': ('production_worker_and_visible_chromium_transport_with_real_pinned_model_forwards_and_deepseek'
                if real_ai else
                'production_worker_and_visible_chromium_transport_with_synthetic_model_and_planner'),
            'worker_result': {key: worker_result[key] for key in (
                'status', 'task_status', 'actions', 'evaluation_status',
                'finding_status', 'accuracy_evaluated', 'model_detection_claim')
                if key in worker_result},
            'electron': {
                'execution_surface': electron_report['execution_surface'],
                'action_count': electron_report['action_count'],
            'browser_page_observation': electron_report['worker_setup'],
                'task_receipts_committed': electron_report['task_receipt_committed'],
                'raw_request_persisted': electron_report['raw_request_persisted'],
                'raw_response_persisted': electron_report['raw_response_persisted'],
            },
            'counts': [summary['counts'] for summary in summaries],
            'typed_effect_evidence': [summary.get('typed_effect_evidence') for summary in summaries],
            'model_receipts': receipt_summary['model_receipts'],
            'synthetic_initial_plan': receipt_summary['abstract_plan_receipts'][-1] if plan_receipts else None,
            'synthetic_feedback_plan': receipt_summary['abstract_feedback_plan_receipts'][-1],
            'fixture': receipt_summary['fixture'],
            'model_accuracy_evaluated': False,
            'trained_model_forward_used': False,
            'pinned_model_forward_used': real_ai,
            'deepseek_call_used': real_ai,
            'promotion': [summary['promotion'] for summary in summaries],
            'same_task_api_ui_report': evidence_reference(ui_report_path),
            'same_task_api_ui_report_status': ui_report['status'],
            'same_task_ui_loaded_via_task_list_and_api': ui_report['persisted_task_detail_loaded_from_api'],
            'same_task_ui_executable': 'staged_windows_package' if staged_executable else 'workspace_electron_source',
            'packaged_ui_task_id': api_task['id'],
        }
        (evidence_dir / 'worker-e2e-summary.json').write_text(
            json.dumps(safe_summary, ensure_ascii=False, indent=2), encoding='utf-8')
    finally:
        completion_path.write_text('done', encoding='utf-8')
        if electron_process is not None and electron_process.poll() is None:
            electron_process.terminate()
            try:
                electron_process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                electron_process.kill()
                electron_process.communicate(timeout=5)
        if service is not None:
            service.close()
        if server is not None:
            server.should_exit = True
        if api_thread is not None:
            api_thread.join(timeout=10)
        api.dependency_overrides.clear()
        if target is not None:
            target.close()
        engine.dispose()
