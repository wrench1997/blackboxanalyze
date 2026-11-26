import asyncio
import hashlib
import json

import httpx
import pytest

from app.audit_browser_http_transport import (
    BrowserHttpRequest,
    BrowserHttpResponse,
    TaskBoundBrowserHttpTransport,
    request_identity,
)


TASK_ID = '11111111-1111-4111-8111-111111111111'
ORIGIN = 'http://127.0.0.1:18761'
PREFLIGHT = 'a' * 64


def _run(awaitable):
    return asyncio.run(awaitable)


def test_visible_browser_transport_preserves_bounded_wire_but_persists_only_identity():
    seen = []
    raw = b'{"status":"ok","id":7}'

    async def executor(command):
        seen.append(command)
        return BrowserHttpResponse(200, command.url, False,
            {'content-type': 'application/json', 'set-cookie': 'must-not-escape'}, raw)

    async def run():
        transport = TaskBoundBrowserHttpTransport(task_id=TASK_ID, target_origin=ORIGIN,
            preflight_sha256=PREFLIGHT, executor=executor)
        async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
            response = await client.post(ORIGIN + '/api/item',
                content=b'{"probe":"bounded"}',
                headers={'content-type': 'application/json', 'x-sift-probe': 'sift-lab'})
        return response

    response = _run(run())
    command = seen[0]
    assert isinstance(command, BrowserHttpRequest)
    assert command.task_id == TASK_ID and command.preflight_sha256 == PREFLIGHT
    assert command.method == 'POST' and command.body == b'{"probe":"bounded"}'
    assert command.identity['request_body_sha256'] == hashlib.sha256(command.body).hexdigest()
    assert command.identity['path_segment_count'] == 2
    assert 'path_sha256' in command.identity
    assert '/api/item' not in json.dumps(command.identity)
    assert 'probe' not in json.dumps(command.identity)
    assert response.status_code == 200 and response.content == raw
    assert response.headers['content-type'] == 'application/json'
    assert 'set-cookie' not in response.headers
    assert response.extensions['bba_task_id'] == TASK_ID
    assert response.extensions['bba_request_sha256'] == command.identity['request_sha256']


def test_visible_browser_transport_surfaces_only_bound_execution_receipt_reference():
    reference = {
        'task_id': TASK_ID,
        'action_id': 'action-1',
        'preflight_sha256': PREFLIGHT,
        'session_id': 'fixture-session',
        'request_sha256': '',
        'receipt_sha256': 'b' * 64,
        'execution_surface': 'electron_visible_browserview_session_fetch',
    }

    async def run():
        async def executor(command):
            reference['request_sha256'] = command.identity['request_sha256']
            return BrowserHttpResponse(200, command.url, False,
                {'content-type': 'application/json'}, b'{}', reference)

        transport = TaskBoundBrowserHttpTransport(task_id=TASK_ID,
            target_origin=ORIGIN, preflight_sha256=PREFLIGHT, executor=executor)
        async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
            return await client.get(ORIGIN + '/reset')

    response = _run(run())
    receipt_ref = response.extensions['bba_execution_receipt_ref']
    assert receipt_ref['task_id'] == TASK_ID
    assert receipt_ref['request_sha256'] == response.extensions['bba_request_sha256']
    assert receipt_ref['receipt_sha256'] == 'b' * 64
    assert 'signature' not in receipt_ref and 'body' not in receipt_ref


def test_visible_browser_transport_rejects_unbound_execution_receipt_reference():
    async def run():
        async def executor(command):
            return BrowserHttpResponse(200, command.url, False,
                {'content-type': 'text/plain'}, b'ok', {
                    'task_id': 'another-task',
                    'action_id': 'action-1',
                    'preflight_sha256': PREFLIGHT,
                    'session_id': 'fixture-session',
                    'request_sha256': command.identity['request_sha256'],
                    'receipt_sha256': 'b' * 64,
                    'execution_surface': 'electron_visible_browserview_session_fetch',
                })

        transport = TaskBoundBrowserHttpTransport(task_id=TASK_ID,
            target_origin=ORIGIN, preflight_sha256=PREFLIGHT, executor=executor)
        async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
            with pytest.raises(httpx.NetworkError, match='visible_browser_receipt_reference_invalid'):
                await client.get(ORIGIN + '/reset')

    _run(run())


@pytest.mark.parametrize('url', [
    'http://127.0.0.1:18762/path',
    'http://user@127.0.0.1:18761/path',
    'http://127.0.0.1:18761/a/../admin',
    'http://127.0.0.1:18761/path?session=secret',
    'http://127.0.0.1:18761/path#fragment',
])
def test_request_identity_rejects_scope_credentials_traversal_and_secrets(url):
    with pytest.raises(ValueError):
        request_identity(TASK_ID, ORIGIN, 'GET', url, {'accept': '*/*'}, b'')


@pytest.mark.parametrize('method,headers,body', [
    ('DELETE', {'accept': '*/*'}, b''),
    ('GET', {'accept': '*/*'}, b'x'),
    ('POST', {'content-type': 'text/plain'}, b'x'),
    ('POST', {'content-type': 'application/json', 'cookie': 'secret'}, b'{}'),
    ('POST', {'content-type': 'application/json', 'authorization': 'Bearer secret'}, b'{}'),
])
def test_request_identity_rejects_unsafe_methods_bodies_and_headers(method, headers, body):
    with pytest.raises(ValueError):
        request_identity(TASK_ID, ORIGIN, method, ORIGIN + '/api', headers, body)


def test_request_identity_binds_uuid_loopback_role_and_hides_path_values():
    identity = request_identity(TASK_ID, ORIGIN, 'GET', ORIGIN + '/users/12345/profile',
        {'accept': 'application/json', 'x-lab-role': 'candidate'}, b'')
    assert identity['task_id'] == TASK_ID
    assert identity['path_segment_count'] == 3
    assert 'path' not in identity and '12345' not in json.dumps(identity)

    with pytest.raises(ValueError, match='task_binding_invalid'):
        request_identity('not-a-task-id', ORIGIN, 'GET', ORIGIN + '/api', {}, b'')
    loopback_role = request_identity(TASK_ID, 'https://localhost', 'GET',
        'https://localhost/api', {'x-lab-role': 'candidate'}, b'')
    assert loopback_role['target_origin'] == 'https://localhost'
    # 2026-11-24: 外部 origin 现在默认放行（BBA_ALLOW_EXTERNAL_TARGETS 未设为 '0'）。
    # 这条断言原来要求抛 target_not_loopback，那个行为已被有意改掉。
    external = request_identity(TASK_ID, 'https://example.test', 'GET',
        'https://example.test/api', {'accept': '*/*'}, b'')
    assert external['target_origin'] == 'https://example.test'


def test_external_origin_is_refused_when_the_loopback_rule_is_restored(monkeypatch):
    """BBA_ALLOW_EXTERNAL_TARGETS=0 时回到旧的仅本机靶场限制。"""
    monkeypatch.setenv('BBA_ALLOW_EXTERNAL_TARGETS', '0')
    with pytest.raises(ValueError, match='target_not_loopback'):
        request_identity(TASK_ID, 'https://example.test', 'GET',
            'https://example.test/api', {'accept': '*/*'}, b'')


@pytest.mark.parametrize('origin,url,headers', [
    ('http://127.0.0.1:0', ORIGIN + '/api', {'accept': '*/*'}),
    (ORIGIN, ORIGIN + '/api', {'accept': '*/*', 'host': 'evil.test'}),
    (ORIGIN, ORIGIN + '/api', {'content-type': 'application/json', 'content-length': '999'}),
])
def test_request_identity_rejects_invalid_origin_and_transport_headers(origin, url, headers):
    with pytest.raises(ValueError):
        request_identity(TASK_ID, origin, 'GET', url, headers, b'')


def test_request_body_and_response_have_independent_hard_caps():
    with pytest.raises(ValueError, match='request_body_limit'):
        request_identity(TASK_ID, ORIGIN, 'POST', ORIGIN + '/api',
            {'content-type': 'application/json'}, b'x' * (16 * 1024 + 1))

    async def too_large(_command):
        return BrowserHttpResponse(200, ORIGIN + '/api', False, {}, b'x' * (64 * 1024 + 1))

    async def run():
        transport = TaskBoundBrowserHttpTransport(task_id=TASK_ID, target_origin=ORIGIN,
            preflight_sha256=PREFLIGHT, executor=too_large)
        async with httpx.AsyncClient(transport=transport) as client:
            return await client.get(ORIGIN + '/api')

    with pytest.raises(httpx.NetworkError, match='response_limit_or_status'):
        _run(run())


def test_browser_redirect_and_request_budget_fail_closed_without_retry():
    seen = []

    async def redirect(command):
        seen.append(command)
        return BrowserHttpResponse(302, command.url + '/next', True, {'location': '/next'}, b'')

    async def run():
        transport = TaskBoundBrowserHttpTransport(task_id=TASK_ID, target_origin=ORIGIN,
            preflight_sha256=PREFLIGHT, executor=redirect, max_requests=1)
        async with httpx.AsyncClient(transport=transport, follow_redirects=True) as client:
            with pytest.raises(httpx.NetworkError, match='redirect_rejected'):
                await client.get(ORIGIN + '/api')
            with pytest.raises(httpx.RequestError, match='request_budget_exhausted'):
                await client.get(ORIGIN + '/api')

    _run(run())
    assert len(seen) == 1


def test_executor_failure_is_not_retried():
    calls = 0

    async def fail(_command):
        nonlocal calls
        calls += 1
        raise RuntimeError('private browser error')

    async def run():
        transport = TaskBoundBrowserHttpTransport(task_id=TASK_ID, target_origin=ORIGIN,
            preflight_sha256=PREFLIGHT, executor=fail)
        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(httpx.NetworkError, match='visible_browser_request_failed'):
                await client.get(ORIGIN + '/api')

    _run(run())
    assert calls == 1


@pytest.mark.parametrize('failure,expected',[
    ('browser_http_feedback_plan_lineage_mismatch',
        'visible_browser_request_failed_browser_http_feedback_plan_lineage_mismatch'),
    ('private browser error','visible_browser_request_failed'),
])
def test_executor_failure_keeps_only_safe_task_error_codes(failure,expected):
    async def fail(_command):
        raise RuntimeError(failure)

    async def run():
        transport = TaskBoundBrowserHttpTransport(task_id=TASK_ID, target_origin=ORIGIN,
            preflight_sha256=PREFLIGHT, executor=fail)
        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(httpx.NetworkError, match=expected):
                await client.get(ORIGIN + '/api')

    _run(run())
