"""Task-bound HTTPX transport for requests executed by visible Chromium.

The active scanner already accepts an ``httpx.AsyncBaseTransport``.  This
adapter keeps that scanner's evaluator logic, but moves wire I/O behind a
task-scoped browser executor so it can share Chromium's same-origin session.
The executor is supplied by the trusted task/browser broker; this module never
opens a socket to the target itself.

Request bodies exist only for the duration of the executor call.  The request
identity contains hashes and shape metadata, not raw values.  Callers must
persist only the sanitized observation returned by the browser broker.
"""
from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import os
import re
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping
from urllib.parse import parse_qsl, urlsplit

import httpx

from app.sensitive_query import is_sensitive_query_name


MAX_REQUEST_BYTES = 16 * 1024
MAX_RESPONSE_BYTES = 64 * 1024
MAX_URL_LENGTH = 2048
MAX_REQUESTS = 256
DEFAULT_TIMEOUT_SECONDS = 12.0
ALLOWED_METHODS = frozenset({'GET', 'POST'})
ALLOWED_REQUEST_HEADERS = frozenset({'accept', 'content-type', 'x-sift-probe', 'x-lab-role'})
# HTTPX adds these transport-managed headers to every Request.  They are never
# forwarded to BrowserHttpRequest; Content-Length and Host are only validated.
TRANSPORT_MANAGED_HEADERS = frozenset({
    'accept-encoding', 'connection', 'content-length', 'host', 'user-agent',
})
ALLOWED_CONTENT_TYPES = frozenset({
    'application/json', 'application/x-www-form-urlencoded', 'application/xml',
})
SAFE_RESPONSE_HEADERS = frozenset({'content-type', 'content-length', 'location', 'cache-control'})
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_SAFE_DISPATCH_ERROR = re.compile(
    r'^(?:active_probe_|browser_http_|preflight_|sql_feedback_|task_|execution_|invalid_)[A-Za-z0-9_]{0,79}$')


def _canonical_origin(value: str) -> str:
    if not isinstance(value, str) or len(value) > MAX_URL_LENGTH or any(c.isspace() for c in value):
        raise ValueError('browser_http_target_invalid')
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        raise ValueError('browser_http_target_invalid') from None
    if (parsed.scheme not in {'http', 'https'} or not parsed.hostname or
            parsed.username or parsed.password or parsed.path not in {'', '/'} or
            parsed.query or parsed.fragment):
        raise ValueError('browser_http_target_invalid')
    host = parsed.hostname.casefold()
    if ':' in host:
        host = f'[{host}]'
    default_port = 80 if parsed.scheme == 'http' else 443
    return f'{parsed.scheme.casefold()}://{host}' + (
        f':{port}' if port is not None and port != default_port else '')


def _is_loopback_origin(origin: str) -> bool:
    parsed = urlsplit(origin)
    host = (parsed.hostname or '').casefold()
    if host == 'localhost' or host.endswith('.localhost'):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _allow_external_targets() -> bool:
    """外部域名是否允许作为任务目标。

    2026-11-24: 默认允许。设 BBA_ALLOW_EXTERNAL_TARGETS=0 恢复旧的仅本机靶场限制。
    与 desktop/policy.cjs 的 ALLOW_EXTERNAL_TARGETS 是同一个开关。
    """
    return os.environ.get('BBA_ALLOW_EXTERNAL_TARGETS') != '0'


def request_identity(task_id: str, target_origin: str, method: str, url: str,
                     headers: Mapping[str, str], body: bytes) -> dict[str, Any]:
    """Return the persisted-safe identity for one browser-mediated request."""
    canonical = _canonical_origin(target_origin)
    if not isinstance(task_id, str):
        raise ValueError('browser_http_task_binding_invalid')
    try:
        parsed_task_id = uuid.UUID(task_id)
    except (ValueError, AttributeError):
        raise ValueError('browser_http_task_binding_invalid') from None
    if str(parsed_task_id) != task_id.casefold():
        raise ValueError('browser_http_task_binding_invalid')
    if not isinstance(method, str) or method.upper() not in ALLOWED_METHODS:
        raise ValueError('browser_http_method_not_allowed')
    if not isinstance(url, str) or len(url) > MAX_URL_LENGTH or any(c.isspace() for c in url):
        raise ValueError('browser_http_url_invalid')
    try:
        parsed = urlsplit(url)
        request_origin = _canonical_origin(f'{parsed.scheme}://{parsed.netloc}/')
        port = parsed.port
    except ValueError:
        raise ValueError('browser_http_url_invalid') from None
    del port
    if (request_origin != canonical or parsed.username or parsed.password or parsed.fragment or
            not parsed.path.startswith('/') or '..' in parsed.path.split('/')):
        raise ValueError('browser_http_scope_mismatch')
    if not _is_loopback_origin(canonical) and not _allow_external_targets():
        raise ValueError('browser_http_target_not_loopback')
    if any(is_sensitive_query_name(key)
            for key, _value in parse_qsl(parsed.query, keep_blank_values=True)):
        raise ValueError('browser_http_sensitive_query_field')
    if not isinstance(body, bytes) or len(body) > MAX_REQUEST_BYTES:
        raise ValueError('browser_http_request_body_limit')
    normalized_headers: dict[str, str] = {}
    transport_managed: dict[str, str] = {}
    for key, value in headers.items():
        name = str(key).casefold()
        text = str(value)
        if not name or len(name) > 128 or len(text) > 512 or '\r' in text or '\n' in text:
            raise ValueError('browser_http_request_header_not_allowed')
        if name in TRANSPORT_MANAGED_HEADERS:
            transport_managed[name] = text
            continue
        if name not in ALLOWED_REQUEST_HEADERS or name in {'authorization', 'cookie'}:
            raise ValueError('browser_http_request_header_not_allowed')
        if name == 'x-lab-role' and not _is_loopback_origin(canonical):
            raise ValueError('browser_http_lab_role_requires_loopback')
        normalized_headers[name] = text
    if 'host' in transport_managed:
        try:
            host_origin = _canonical_origin(f"{urlsplit(canonical).scheme}://{transport_managed['host']}/")
        except ValueError:
            raise ValueError('browser_http_host_header_mismatch') from None
        if host_origin != canonical:
            raise ValueError('browser_http_host_header_mismatch')
    if 'content-length' in transport_managed:
        content_length = transport_managed['content-length']
        if not content_length.isdecimal() or int(content_length) != len(body):
            raise ValueError('browser_http_content_length_mismatch')
    content_type = normalized_headers.get('content-type', '').split(';', 1)[0].strip().casefold()
    if method.upper() == 'GET' and body:
        raise ValueError('browser_http_get_body_not_allowed')
    if method.upper() == 'POST' and content_type not in ALLOWED_CONTENT_TYPES:
        raise ValueError('browser_http_content_type_not_allowed')
    request_body_sha256 = hashlib.sha256(body).hexdigest()
    path = parsed.path or '/'
    shape = {
        'task_id': task_id,
        'target_origin': canonical,
        'method': method.upper(),
        'path_sha256': hashlib.sha256(path.encode('utf-8')).hexdigest(),
        'path_segment_count': len([part for part in path.split('/') if part]),
        'query_field_names': sorted({key[:64] for key, _value in
            parse_qsl(parsed.query, keep_blank_values=True)}),
        'content_type': content_type or None,
        'request_bytes': len(body),
        'request_body_sha256': request_body_sha256,
    }
    encoded = json.dumps(shape, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return {**shape, 'request_sha256': hashlib.sha256(encoded).hexdigest()}


@dataclass(frozen=True)
class BrowserHttpRequest:
    task_id: str
    target_origin: str
    preflight_sha256: str
    method: str
    url: str
    headers: Mapping[str, str]
    body: bytes
    identity: Mapping[str, Any]


@dataclass(frozen=True)
class BrowserHttpResponse:
    status_code: int
    final_url: str
    redirected: bool
    headers: Mapping[str, str]
    body: bytes
    execution_receipt_ref: Mapping[str, str] | None = None


BrowserExecutor = Callable[[BrowserHttpRequest], Awaitable[BrowserHttpResponse]]


class TaskBoundBrowserHttpTransport(httpx.AsyncBaseTransport):
    """Delegate bounded GET/POST requests to one trusted visible-browser broker.

    This transport cannot itself authorize an action.  Its executor must bind
    each request to the task's current signed preflight, visible BrowserView,
    origin, action budget, and durable action receipt.  A failed/unknown browser
    execution is surfaced as a transport error and is never retried here.
    """

    def __init__(self, *, task_id: str, target_origin: str,
                 preflight_sha256: str, executor: BrowserExecutor,
                 max_requests: int = MAX_REQUESTS,
                 timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS):
        try:
            parsed_task_id = uuid.UUID(task_id) if isinstance(task_id, str) else None
        except ValueError:
            raise ValueError('browser_http_transport_configuration_invalid') from None
        if (not isinstance(task_id, str) or not task_id or parsed_task_id is None or
                str(parsed_task_id) != task_id.casefold() or
                not isinstance(preflight_sha256, str) or not _SHA256.fullmatch(preflight_sha256) or
                not callable(executor) or type(max_requests) is not int or
                not 1 <= max_requests <= MAX_REQUESTS or
                isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or
                not 0.1 <= float(timeout_seconds) <= 60):
            raise ValueError('browser_http_transport_configuration_invalid')
        self.task_id = task_id
        self.target_origin = _canonical_origin(target_origin)
        if not _is_loopback_origin(self.target_origin) and not _allow_external_targets():
            raise ValueError('browser_http_target_not_loopback')
        self.preflight_sha256 = preflight_sha256
        self.executor = executor
        self.max_requests = max_requests
        self.timeout_seconds = float(timeout_seconds)
        self.request_count = 0
        # The Electron main process services one task-bound BrowserView command
        # at a time. Serialize clients that batch or fan out requests so the
        # browser broker does not turn ordinary concurrency into a false error.
        self._executor_lock = asyncio.Lock()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self.request_count >= self.max_requests:
            raise httpx.RequestError('browser_http_request_budget_exhausted', request=request)
        method = request.method.upper()
        body = await request.aread()
        try:
            identity = request_identity(self.task_id, self.target_origin, method,
                str(request.url), dict(request.headers), body)
        except ValueError as error:
            raise httpx.UnsupportedProtocol(str(error), request=request) from None
        self.request_count += 1
        browser_request = BrowserHttpRequest(
            task_id=self.task_id,
            target_origin=self.target_origin,
            preflight_sha256=self.preflight_sha256,
            method=method,
            url=str(request.url),
            headers={key.casefold(): value for key, value in request.headers.items()
                     if key.casefold() in ALLOWED_REQUEST_HEADERS},
            body=body,
            identity=identity,
        )
        try:
            async with self._executor_lock:
                response = await asyncio.wait_for(self.executor(browser_request), self.timeout_seconds)
        except asyncio.TimeoutError:
            raise httpx.ReadTimeout('visible_browser_request_timeout', request=request) from None
        except httpx.HTTPError:
            raise
        except Exception as error:
            # Preserve only a fixed, identifier-shaped task-contract code for
            # local diagnosis. Never propagate exception text that could carry
            # target content or request data through the scanner projection.
            code = str(error)
            reason = ('visible_browser_request_failed_' + code
                if _SAFE_DISPATCH_ERROR.fullmatch(code) else
                'visible_browser_request_failed')
            raise httpx.NetworkError(reason, request=request) from None
        if (not isinstance(response, BrowserHttpResponse) or
                not isinstance(response.final_url, str) or
                type(response.redirected) is not bool or
                not isinstance(response.headers, Mapping)):
            raise httpx.NetworkError('visible_browser_response_invalid', request=request)
        try:
            response_origin = _canonical_origin(f'{urlsplit(response.final_url).scheme}://{urlsplit(response.final_url).netloc}/')
        except ValueError:
            raise httpx.NetworkError('visible_browser_response_scope_invalid', request=request) from None
        if response_origin != self.target_origin or response.redirected or response.final_url != str(request.url):
            raise httpx.NetworkError('visible_browser_redirect_rejected', request=request)
        if (type(response.status_code) is not int or not 100 <= response.status_code <= 599 or
                not isinstance(response.body, bytes) or len(response.body) > MAX_RESPONSE_BYTES):
            raise httpx.NetworkError('visible_browser_response_limit_or_status', request=request)
        safe_headers: dict[str, str] = {}
        for key, value in response.headers.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise httpx.NetworkError('visible_browser_response_header_invalid', request=request)
            name = str(key).casefold()
            text = str(value)
            if len(name) > 128 or any(c.isspace() for c in name):
                raise httpx.NetworkError('visible_browser_response_header_invalid', request=request)
            if name in SAFE_RESPONSE_HEADERS and len(text) <= 1024 and '\r' not in text and '\n' not in text:
                safe_headers[name] = text
        safe_headers['content-length'] = str(len(response.body))
        extensions = {'bba_task_id': self.task_id,
            'bba_request_sha256': identity['request_sha256']}
        reference = response.execution_receipt_ref
        if reference is not None:
            expected_keys = {'task_id', 'action_id', 'preflight_sha256',
                'session_id', 'request_sha256', 'receipt_sha256', 'execution_surface'}
            if (not isinstance(reference, Mapping) or set(reference) != expected_keys or
                    reference.get('task_id') != self.task_id or
                    reference.get('request_sha256') != identity['request_sha256'] or
                    reference.get('execution_surface') != 'electron_visible_browserview_session_fetch' or
                    any(not isinstance(reference.get(key), str) or not reference.get(key)
                        for key in expected_keys)):
                raise httpx.NetworkError('visible_browser_receipt_reference_invalid', request=request)
            extensions['bba_execution_receipt_ref'] = dict(reference)
        return httpx.Response(response.status_code, headers=safe_headers,
            content=response.body, request=request, extensions=extensions)

    async def aclose(self) -> None:
        return None


class TaskBoundBrowserGetExecutor:
    """Compose an authorized task with the visible-browser HTTP broker.

    The default remains GET-only. A distinct opt-in flag permits POST only for
    the attested read-only SQL POST fixture, whose exact body/route/value is
    checked again by the broker. Active SQL profiles require a signed task plan
    and return a task-bound receipt for every scanner role.
    """

    def __init__(self, *, store: Any, broker: Any, task_id: str, grant: Mapping[str, Any],
                 target: Any, operator_confirmed: bool, max_requests: int = 64,
                 plan_receipt: Mapping[str, Any] | None = None,
                 allow_active_sql_post: bool = False):
        from .audit_browser_http_execution import VisibleBrowserHttpExecutionBroker
        from .audit_fixture_profiles import (is_active_probe_sql_get_profile,
            is_active_probe_sql_post_profile)
        from .audit_local_fixture import LocalFixture
        from .audit_runtime_contract import verify_execution_grant
        from .audit_task_store import RUNNING

        if operator_confirmed is not True:
            raise ValueError('active_probe_operator_confirmation_required')
        if (type(target) is not LocalFixture or target.matched_suite is not True or
                (target.attestation.get('fixture_profile') != 'dom_matched_suite_v1' and
                 not is_active_probe_sql_get_profile(target.attestation.get('fixture_profile')) and
                 not is_active_probe_sql_post_profile(target.attestation.get('fixture_profile')))):
            raise ValueError('active_probe_dom_matched_fixture_required')
        if type(broker) is not VisibleBrowserHttpExecutionBroker:
            raise ValueError('active_probe_visible_browser_broker_required')
        if (store is None or not callable(getattr(store, 'get', None)) or
                not isinstance(task_id, str) or not isinstance(grant, Mapping) or
                type(max_requests) is not int or not 1 <= max_requests <= min(MAX_REQUESTS, broker.max_requests)):
            raise ValueError('active_probe_task_binding_invalid')
        active_sql = is_active_probe_sql_get_profile(
            target.attestation.get('fixture_profile'))
        active_sql_post = is_active_probe_sql_post_profile(
            target.attestation.get('fixture_profile'))
        if (type(allow_active_sql_post) is not bool or
                (allow_active_sql_post and not active_sql_post) or
                (active_sql_post and not allow_active_sql_post)):
            raise ValueError('active_probe_post_executor_profile_mismatch')
        if (active_sql or active_sql_post) and not isinstance(plan_receipt, Mapping):
            raise ValueError('active_probe_plan_receipt_required')
        task = store.get(task_id)
        broker._validate_target(task, grant, target)
        if task.get('status') not in RUNNING or not verify_execution_grant(grant, task):
            raise ValueError('active_probe_execution_preflight_required')
        if broker.timeout_seconds >= 60:
            raise ValueError('active_probe_broker_timeout_must_leave_transport_margin')

        self.store = store
        self.broker = broker
        self.task_id = task_id
        self.grant = dict(grant)
        self.target = target
        self.plan_receipt = dict(plan_receipt) if isinstance(plan_receipt, Mapping) else None
        self.allow_active_sql_post = allow_active_sql_post
        self.max_requests = max_requests
        self.request_count = 0
        self._closed = False
        self._lock = asyncio.Lock()

    async def __call__(self, request: BrowserHttpRequest) -> BrowserHttpResponse:
        from .audit_runtime_contract import digest, verify_execution_grant
        from .audit_fixture_profiles import (is_active_probe_sql_get_profile,
            is_active_probe_sql_post_profile)
        from .audit_task_store import RUNNING

        async with self._lock:
            if self._closed:
                raise httpx.NetworkError('active_probe_browser_executor_closed')
            if (not isinstance(request, BrowserHttpRequest) or
                    (request.method != 'GET' and
                     not (self.allow_active_sql_post and request.method == 'POST'))):
                self._closed = True
                failure=('active_probe_method_not_allowed' if self.allow_active_sql_post else
                    'active_probe_get_only')
                raise httpx.UnsupportedProtocol(failure)
            if self.request_count >= self.max_requests:
                self._closed = True
                raise httpx.RequestError('active_probe_request_budget_exhausted')
            self.request_count += 1
            try:
                task = self.store.get(self.task_id)
                self.broker._validate_target(task, self.grant, self.target)
                if (task.get('status') not in RUNNING or
                        not verify_execution_grant(self.grant, task) or
                        request.task_id != self.task_id or
                        request.target_origin != self.target.origin or
                        request.preflight_sha256 != digest(self.grant['body'])):
                    raise ValueError('active_probe_task_binding_changed')
                # The broker's own wait is shorter than the transport deadline,
                # leaving time to commit a terminal receipt before HTTPX times out.
                needs_receipt = is_active_probe_sql_get_profile(
                    self.target.attestation.get('fixture_profile')) or is_active_probe_sql_post_profile(
                    self.target.attestation.get('fixture_profile'))
                result = await asyncio.wait_for(
                    asyncio.to_thread(self.broker.execute_request, self.store, self.task_id,
                        self.grant, self.target, request,
                        allow_post=self.allow_active_sql_post and request.method == 'POST',
                        plan_receipt=self.plan_receipt,
                        return_execution_receipt=needs_receipt),
                    timeout=self.broker.timeout_seconds + 1.0)
                if not needs_receipt:
                    return result
                response, receipt = result
                from .audit_runtime_contract import verify_signed
                body = receipt.get('body') if isinstance(receipt, Mapping) else None
                if (not verify_signed(receipt, 'adapter_execution') or
                        not isinstance(body, Mapping) or body.get('task_id') != self.task_id or
                        body.get('preflight_sha256') != digest(self.grant['body']) or
                        body.get('session_id') != self.target.session_id or
                        body.get('target_attestation') != self.target.attestation or
                        body.get('observation', {}).get('request_sha256') != request.identity['request_sha256']):
                    raise httpx.NetworkError('active_probe_execution_receipt_unbound')
                from dataclasses import replace
                reference = {
                    'task_id': self.task_id,
                    'action_id': str(body['action_id']),
                    'preflight_sha256': digest(self.grant['body']),
                    'session_id': self.target.session_id,
                    'request_sha256': request.identity['request_sha256'],
                    'receipt_sha256': digest(receipt),
                    'execution_surface': 'electron_visible_browserview_session_fetch',
                }
                return replace(response, execution_receipt_ref=reference)
            except BaseException:
                # Includes cancellation: never let a scanner continue issuing
                # requests after an uncertain dispatch or lost browser result.
                self._closed = True
                raise


def task_bound_browser_get_transport(*, store: Any, broker: Any, task_id: str,
        grant: Mapping[str, Any], target: Any, operator_confirmed: bool,
        max_requests: int = 64, plan_receipt: Mapping[str, Any] | None = None
        ) -> TaskBoundBrowserHttpTransport:
    """Build the reviewed GET-only transport for a supported disposable fixture."""
    from .audit_runtime_contract import digest

    executor = TaskBoundBrowserGetExecutor(store=store, broker=broker, task_id=task_id,
        grant=grant, target=target, operator_confirmed=operator_confirmed,
        max_requests=max_requests, plan_receipt=plan_receipt)
    return TaskBoundBrowserHttpTransport(task_id=task_id, target_origin=target.origin,
        preflight_sha256=digest(grant['body']),
        executor=executor, max_requests=max_requests,
        timeout_seconds=broker.timeout_seconds + 1.0)


def task_bound_browser_sql_post_transport(*, store: Any, broker: Any, task_id: str,
        grant: Mapping[str, Any], target: Any, operator_confirmed: bool,
        max_requests: int = 64, plan_receipt: Mapping[str, Any] | None = None
        ) -> TaskBoundBrowserHttpTransport:
    """Build the separate, exact POST-enabled disposable SQL fixture transport."""
    from .audit_fixture_profiles import is_active_probe_sql_post_profile
    from .audit_runtime_contract import digest

    if (not is_active_probe_sql_post_profile(
            getattr(target, 'attestation', {}).get('fixture_profile'))):
        raise ValueError('active_probe_sql_post_fixture_required')
    executor = TaskBoundBrowserGetExecutor(store=store, broker=broker,
        task_id=task_id, grant=grant, target=target,
        operator_confirmed=operator_confirmed, max_requests=max_requests,
        plan_receipt=plan_receipt, allow_active_sql_post=True)
    return TaskBoundBrowserHttpTransport(task_id=task_id,
        target_origin=target.origin, preflight_sha256=digest(grant['body']),
        executor=executor, max_requests=max_requests,
        timeout_seconds=broker.timeout_seconds + 1.0)


__all__ = [
    'ALLOWED_CONTENT_TYPES', 'ALLOWED_METHODS', 'BrowserHttpRequest',
    'BrowserHttpResponse', 'MAX_REQUEST_BYTES', 'MAX_REQUESTS',
    'MAX_RESPONSE_BYTES', 'TaskBoundBrowserGetExecutor',
    'TaskBoundBrowserHttpTransport', 'request_identity', 'task_bound_browser_get_transport',
    'task_bound_browser_sql_post_transport',
]
