"""Durable website task/action/event foundation; does not execute website actions."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import time
import uuid
import secrets
import re
import threading
import weakref
from functools import wraps
from urllib.parse import urlsplit

from sqlalchemy import (Column, Float, ForeignKey, Integer, JSON, MetaData,
                        String, Table, UniqueConstraint, select, update)
# `_ensure_workspace_column` catches this to decide whether the column already exists.
# It was referenced without being imported, so every task-store construction raised
# `NameError` and the desktop reported the task API as unreachable.
from sqlalchemy.exc import SQLAlchemyError
from .http_history_projection import (
    MAX_TASK_EVENT_WINDOW, http_history_projection_receipt_sha256,
    http_history_projection_sha256, manual_replay_route_identity,
    project_http_history, project_task_http_history,
    transport_error_class, validate_manual_replay_comparison, validate_request_shape,
    validate_response_shape,
)
from .audit_fixture_profiles import (is_browser_matched_suite_profile,
    is_dom_matched_suite_profile,
    matched_suite_role_sequence, is_prototype_matched_suite_profile)

DEEPSEEK_AGENT_TOOLS = frozenset({'analyze_current_page', 'inspect_http_history',
    'navigate_safe_link', 'query_source_candidates', 'run_authorized_preflight'})
DEEPSEEK_FAILURE_CATEGORIES = frozenset({
    'http_error', 'timeout', 'connection_error', 'network_error',
    'url_error', 'transport_error',
})
LOCAL_FIXTURE_PORTS = frozenset({18761, 18762, 19791, 19793})
DISPOSABLE_TESTCLIENT_OBSERVATION_SOURCE = 'disposable_fixture_test_client'


def _disposable_testclient_observations_enabled() -> bool:
    return os.environ.get('BBA_ALLOW_DISPOSABLE_TESTCLIENT_OBSERVATIONS') == '1'
TASK_LANE_MODES = frozenset({'source_only', 'website_only', 'joined'})


def task_lane_mode(task):
    """Return the explicit evidence lane, preserving pre-contract tasks as joined."""
    value = task.get('lane_mode') if isinstance(task, dict) else None
    if value is None:
        return 'joined'
    if value not in TASK_LANE_MODES:
        raise TaskError('invalid_task_lane_mode')
    return value


def require_website_lane(task):
    if task_lane_mode(task) == 'source_only':
        raise TaskError('website_lane_required')
    if not isinstance(task.get('target_origin'), str):
        raise TaskError('website_origin_required')
    return task


def _validated_deepseek_failure_metadata(value):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {
            'failure_category', 'bridge_http_status', 'upstream_http_status'}:
        raise TaskError('invalid_deepseek_failure_metadata')
    category = value.get('failure_category')
    if not isinstance(category, str) or category not in DEEPSEEK_FAILURE_CATEGORIES:
        raise TaskError('invalid_deepseek_failure_metadata')
    result = {'failure_category': category}
    for key in ('bridge_http_status', 'upstream_http_status'):
        status = value.get(key)
        if status is not None and (type(status) is not int or not 100 <= status <= 599):
            raise TaskError('invalid_deepseek_failure_metadata')
        result[key] = status
    return result

metadata = MetaData()
tasks = Table('audit_tasks', metadata,
    Column('id', String(36), primary_key=True),
    Column('target_origin', String(512), nullable=True),
    Column('lane_mode', String(32), nullable=False, server_default='joined'),
    Column('status', String(32), nullable=False),
    Column('revision', Integer, nullable=False),
    Column('config', JSON, nullable=False),
    Column('created_at', Float, nullable=False),
    # Which workspace folder this task belongs to. Nullable because every task created before
    # workspaces existed has none, and inventing one would claim a filing decision that was
    # never made.
    Column('workspace_id', String(64), nullable=True))
actions = Table('audit_actions', metadata,
    Column('id', String(36), primary_key=True),
    Column('task_id', String(36), ForeignKey('audit_tasks.id'), nullable=False),
    Column('idempotency_key', String(128), nullable=False),
    Column('spec', JSON, nullable=False),
    Column('spec_sha256', String(64), nullable=False),
    Column('status', String(32), nullable=False),
    Column('worker', String(128)), Column('lease_until', Float),
    UniqueConstraint('task_id', 'idempotency_key', name='uq_audit_action_idempotency'))
events = Table('audit_events', metadata,
    Column('task_id', String(36), ForeignKey('audit_tasks.id'), primary_key=True),
    Column('sequence', Integer, primary_key=True),
    Column('type', String(64), nullable=False),
    Column('payload', JSON, nullable=False), Column('created_at', Float, nullable=False))

TRANSITIONS = {
    'created': {'preflight', 'cancelled'},
    'preflight': {'discovering', 'waiting_input', 'paused', 'failed', 'cancelled'},
    'discovering': {'analyzing', 'reporting', 'waiting_input', 'paused', 'failed', 'cancelled'},
    'analyzing': {'validating', 'reporting', 'waiting_input', 'paused', 'failed', 'cancelled'},
    'validating': {'analyzing', 'reporting', 'waiting_input', 'paused', 'failed', 'cancelled'},
    'reporting': {'completed', 'partial', 'failed', 'cancelled'},
    'paused': {'preflight', 'cancelled'}, 'waiting_input': {'preflight', 'cancelled'},
    'completed': set(), 'partial': set(), 'failed': set(), 'cancelled': set(),
}
RUNNING = {'discovering', 'analyzing', 'validating'}
FEEDBACK_FAILURE_CLASSES = frozenset({
    'task_state_changed', 'provider_unavailable', 'provider_response_invalid',
    'provider_identity_mismatch',
    'feedback_strategy_unavailable', 'feedback_context_invalid',
    'feedback_store_rejected', 'internal_failure',
})

_ABSTRACT_RECEIPT_SIGNATURE_FIELD = '_receipt_signature'
_ABSTRACT_RECEIPT_SIGNATURE_SCOPE_FIELD = '_receipt_signature_scope'
_ABSTRACT_RECEIPT_BODY_SHA256_FIELD = '_receipt_body_sha256'
_ABSTRACT_RECEIPT_EVENT_METADATA = {
    _ABSTRACT_RECEIPT_SIGNATURE_FIELD,
    _ABSTRACT_RECEIPT_SIGNATURE_SCOPE_FIELD,
    _ABSTRACT_RECEIPT_BODY_SHA256_FIELD,
}


def _abstract_receipt_event_body(payload):
    """Return the signed body from an abstract-plan event, including legacy rows."""
    if not isinstance(payload, dict):
        return {}
    return {key: value for key, value in payload.items()
            if key not in _ABSTRACT_RECEIPT_EVENT_METADATA}


#: Task event kind for a recorded session import.  Only the abstract audit
#: projection is stored; the cookies themselves never leave the process that
#: installed them.
SESSION_IMPORT_EVENT = 'session_import_observed'

_SESSION_AUDIT_TOP_KEYS = frozenset({
    'schema', 'origin', 'mode', 'imported_cookie_count', 'auth',
    'raw_cookie_persisted', 'lane', 'source', 'session_secret_persisted',
    'claim_boundary',
})
_SESSION_AUDIT_AUTH_KEYS = frozenset({
    'schema', 'auth_state', 'session_role_class', 'auth_scope_class',
    'cookie_count_bucket', 'credential_class_present', 'secure_cookie_present',
    'http_only_cookie_present', 'classification_basis', 'note',
})
#: Keys that could carry a credential or a locator.  Refused at any depth, so a
#: future field cannot quietly reintroduce a cookie name, value or path.
_SESSION_AUDIT_FORBIDDEN_KEYS = frozenset({
    'cookies', 'cookie', 'cookie_jar', 'name', 'names', 'value', 'values',
    'path', 'domain', 'profile_path', 'secret', 'token', 'authorization',
})


def _assert_no_session_secret(value, *, depth: int = 0) -> None:
    if depth > 6:
        raise TaskError('session_audit_too_deep')
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).casefold() in _SESSION_AUDIT_FORBIDDEN_KEYS:
                raise TaskError(f'session_audit_carries_forbidden_key:{key}')
            _assert_no_session_secret(item, depth=depth + 1)
    elif isinstance(value, list):
        for item in value:
            _assert_no_session_secret(item, depth=depth + 1)


def validate_session_audit(audit) -> dict:
    """Validate the audit projection before it may be stored.

    This is the boundary that keeps "session secret" and "session evidence"
    apart: the record may describe the session abstractly, and must never carry
    a cookie name, value, domain or filesystem path.
    """
    if not isinstance(audit, dict):
        raise TaskError('invalid_session_audit')
    extra = set(audit) - _SESSION_AUDIT_TOP_KEYS
    if extra:
        raise TaskError(f'session_audit_unexpected_keys:{sorted(extra)[0]}')
    auth = audit.get('auth')
    if not isinstance(auth, dict):
        raise TaskError('session_audit_auth_missing')
    extra_auth = set(auth) - _SESSION_AUDIT_AUTH_KEYS
    if extra_auth:
        raise TaskError(f'session_audit_auth_unexpected_keys:{sorted(extra_auth)[0]}')
    if audit.get('schema') != 'bba-task-session-intake-v1.audit':
        raise TaskError('session_audit_schema_mismatch')
    if auth.get('schema') != 'bba-task-session-import-v1.auth-state':
        raise TaskError('session_audit_auth_schema_mismatch')
    if auth.get('auth_state') not in {'observed', 'not_observed'}:
        raise TaskError('session_audit_auth_state_invalid')
    if audit.get('mode') not in {'in_app_login', 'cookie_jar', 'browser_profile'}:
        raise TaskError('session_audit_mode_invalid')
    count = audit.get('imported_cookie_count')
    if type(count) is not int or count < 0:
        raise TaskError('session_audit_cookie_count_invalid')
    if audit.get('raw_cookie_persisted') is not False:
        raise TaskError('session_audit_raw_material_flag_invalid')
    _assert_no_session_secret(audit)
    return audit


#: The session states a report may show.  `not_observed` means no import was ever
#: recorded for the task; `observed_unauthenticated` means one was recorded and
#: found no cookie for the task origin.  Keeping them apart is the whole point:
#: "nobody looked" and "looked, nothing there" are different facts.
SESSION_REPORT_STATES = frozenset({'not_observed', 'observed_unauthenticated',
                                   'observed_authenticated'})

SESSION_CLAIM_BOUNDARY = (
    '会话判定来自 cookie 命名的启发式分类，不是权限证明；会话 cookie 也不是漏洞证据。'
    '登录态只改变浏览器能看到什么，不扩大可以做什么。')


def project_session_import(rows) -> dict:
    """Report-side view of the latest recorded session import.

    Reads only what ``record_session_import`` accepted, and re-derives nothing:
    the stored projection is the authority.  Cookies, names, values, domains and
    paths are not reachable from here because they were never stored.
    """
    latest = None
    for row in rows:
        # `rows` are SQLAlchemy RowMappings, not dicts, so the row itself is not
        # type-checked; only the payload is.
        if row['type'] == SESSION_IMPORT_EVENT and isinstance(row['payload'], dict):
            latest = row['payload']
    if latest is None:
        return {
            'state': 'not_observed',
            'mode': None,
            'imported_cookie_count': None,
            'session_role_class': None,
            'auth_scope_class': None,
            'cookie_count_bucket': None,
            'credential_class_present': None,
            'classification_basis': None,
            'model_context_effect': 'auth_axis_not_observed',
            'claim_boundary': SESSION_CLAIM_BOUNDARY,
        }
    auth = latest.get('auth') if isinstance(latest.get('auth'), dict) else {}
    observed = auth.get('auth_state') == 'observed'
    role = auth.get('session_role_class')
    return {
        'state': ('observed_authenticated'
                  if observed and role in {'authenticated', 'privileged'}
                  else 'observed_unauthenticated'),
        'mode': latest.get('mode'),
        'imported_cookie_count': latest.get('imported_cookie_count'),
        'session_role_class': role,
        'auth_scope_class': auth.get('auth_scope_class'),
        'cookie_count_bucket': auth.get('cookie_count_bucket'),
        'credential_class_present': auth.get('credential_class_present'),
        'classification_basis': auth.get('classification_basis'),
        'model_context_effect': ('auth_axis_observed' if observed
                                 else 'auth_axis_observed_no_session'),
        'claim_boundary': SESSION_CLAIM_BOUNDARY,
    }


def _sql_feedback_setup_receipts_valid(task_id, target_origin, parent_plan,
                                       parent_preflight_sha256, parent_session_id,
                                       old_attestation, action_rows, action_events,
                                       scanner_action_ids):
    """Validate the bounded BrowserView page-load/reset receipts outside scan roles."""
    from .audit_runtime_contract import digest, verify_signed
    if (not isinstance(scanner_action_ids, list) or not scanner_action_ids or
            any(not isinstance(value, str) or not value for value in scanner_action_ids)):
        return False
    action_by_id={row.get('id'):row for row in action_rows if isinstance(row,dict)}
    all_action_ids=set(action_by_id)
    scanner_ids=set(scanner_action_ids)
    setup_ids=all_action_ids-scanner_ids
    if not scanner_ids.issubset(all_action_ids) or len(setup_ids)!=2:
        return False
    event_by_id={row.get('action_id'):row for row in action_events
        if isinstance(row,dict) and isinstance(row.get('action_id'),str)}
    setup_paths={hashlib.sha256(b'/').hexdigest(),
        hashlib.sha256(b'/reset').hexdigest()}
    observed_paths=[]
    for action_id in setup_ids:
        action=action_by_id[action_id]
        event=event_by_id.get(action_id)
        envelope=event.get('signed_receipt') if isinstance(event,dict) else None
        body=envelope.get('body') if isinstance(envelope,dict) else None
        observation=body.get('observation') if isinstance(body,dict) else None
        spec=action.get('spec') if isinstance(action,dict) else None
        if (not verify_signed(envelope,'adapter_execution') or
                event.get('receipt')!=body or event.get('evidence_sha256')!=digest(body) or
                body.get('task_id')!=task_id or
                body.get('preflight_sha256')!=parent_preflight_sha256 or
                body.get('session_id')!=parent_session_id or
                body.get('target_attestation')!=old_attestation or
                action.get('status')!='observed' or not isinstance(spec,dict) or
                spec.get('adapter_ref')!='task-bound-browser-http-v1' or
                spec.get('role_ref')!='http_get' or spec.get('effect_class')!='readonly' or
                spec.get('target_origin')!=target_origin or
                not isinstance(observation,dict) or
                spec.get('input_hash')!=observation.get('request_sha256') or
                spec.get('plan_receipt_sha256')!=digest(parent_plan) or
                observation.get('execution_surface')!=
                    'electron_visible_browserview_session_fetch' or
                observation.get('method')!='GET' or
                observation.get('target_origin')!=target_origin or
                observation.get('path_sha256') not in setup_paths or
                observation.get('query_field_names')!=[] or
                observation.get('request_bytes')!=0 or
                observation.get('raw_request_persisted') is not False or
                observation.get('raw_response_persisted') is not False):
            return False
        observed_paths.append(observation['path_sha256'])
    return set(observed_paths)==setup_paths

def _active_probe_summary_allows_tool_completion(summary, *, task_id,
                                                  preflight_sha256, plan_sha256):
    """Accept only the bounded fixture receipt, never a product finding verdict."""
    legacy_expected = {'kind', 'schema_version', 'task_id', 'plan_receipt_sha256',
        'preflight_sha256', 'session_id', 'target_identity_sha256',
        'scanner_schema_version', 'scanner_evidence_sha256', 'counts',
        'evaluation_status', 'finding_status', 'accuracy_evaluated',
        'model_detection_claim', 'raw_requests_persisted',
        'raw_responses_persisted', 'reset_verified', 'action_ids',
        'evidence_sha256', 'promotion'}
    profiled_expected = legacy_expected | {'fixture_profile'}
    typed_profiled_expected = profiled_expected | {'typed_effect_evidence'}
    def is_sha256(value):
        return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None

    action_ids = summary.get('action_ids') if isinstance(summary, dict) else None
    evidence = summary.get('evidence_sha256') if isinstance(summary, dict) else None
    if (not isinstance(summary, dict) or set(summary) not in (
            legacy_expected,profiled_expected,typed_profiled_expected) or
            ('fixture_profile' in summary and summary['fixture_profile'] not in {
                'active_probe_sql_get_v1', 'active_probe_sql_post_v1'}) or
            not all(is_sha256(summary.get(key)) for key in (
                'plan_receipt_sha256', 'preflight_sha256', 'target_identity_sha256',
                'scanner_evidence_sha256')) or
            not isinstance(summary.get('session_id'), str) or not summary['session_id'] or
            not isinstance(action_ids, list) or not 1 <= len(action_ids) <= 200 or
            any(not isinstance(value, str) or not value for value in action_ids) or
            len(set(action_ids)) != len(action_ids) or not isinstance(evidence, list) or
            len(evidence) != len(action_ids) or any(not is_sha256(value) for value in evidence) or
            len(set(evidence)) != len(evidence)):
        return False
    counts = summary.get('counts')
    count_keys = {'routes', 'planned', 'sent', 'blocked', 'adapter_required',
        'candidate', 'clean', 'abstain', 'confirmed_positive'}
    if (summary.get('kind') != 'active_probe_summary' or
            summary.get('schema_version') not in {'bba-task-active-probe-summary-v1',
                'bba-task-active-probe-summary-v2'} or
            (summary.get('schema_version')=='bba-task-active-probe-summary-v2' and
                set(summary)!=typed_profiled_expected) or
            summary.get('task_id') != task_id or
            summary.get('scanner_schema_version') != 'sift-lab-active-scan-v1' or
            summary.get('preflight_sha256') != preflight_sha256 or
            summary.get('plan_receipt_sha256') != plan_sha256 or
            summary.get('finding_status') != 'not_evaluated' or
            summary.get('accuracy_evaluated') is not False or
            summary.get('model_detection_claim') is not False or
            summary.get('raw_requests_persisted') is not False or
            summary.get('raw_responses_persisted') is not False or
            summary.get('reset_verified') is not True or
            summary.get('evaluation_status') not in {
                'evaluator_confirmed_positive', 'matched_negative', 'candidate_only'} or
            summary.get('promotion') != {'training': False, 'memory': False,
                'payload_catalog': False, 'vulnerability_claim': False} or
            not isinstance(counts, dict) or set(counts) != count_keys or
            any(type(counts[key]) is not int or counts[key] < 0 for key in count_keys) or
            counts['routes'] > 8 or counts['planned'] > 8 or counts['sent'] > 8 or
            counts['confirmed_positive'] > counts['sent']):
        return False
    status = summary['evaluation_status']
    if status == 'evaluator_confirmed_positive':
        if counts['confirmed_positive']<1:return False
        typed=summary.get('typed_effect_evidence')
        if (summary.get('schema_version')=='bba-task-active-probe-summary-v2' and
                (not isinstance(typed,dict) or typed.get('schema_version')!='bba-sql-row-count-evidence-v1' or
                 typed.get('oracle_name')!='codex_vuln_lab_sql_injection_v3' or
                 typed.get('decision')!='confirmed_positive' or
                 not isinstance(typed.get('checks'),dict) or
                 any(typed['checks'].get(key) is not True for key in (
                    'candidate_exceeds_reference','replay_stable','matched_reference_clean',
                    'matched_negative_clean','fresh_reset','task_browser_receipts_complete')) or
                 not isinstance(typed.get('role_receipts'),dict) or
                 set(typed['role_receipts'])!={'reset','reference','candidate','replay','negative'})):
            return False
        return True
    if status == 'matched_negative':
        return (counts['confirmed_positive'] == 0 and counts['candidate'] == 0 and
            summary.get('typed_effect_evidence') is None)
    return (counts['confirmed_positive'] == 0 and counts['candidate'] >= 1 and
        summary.get('typed_effect_evidence') is None)


def _abstract_receipt_envelope(payload):
    """Project the ingest-verified wrapper without implying a durable signing key."""
    if not isinstance(payload, dict):
        return None
    signature = payload.get(_ABSTRACT_RECEIPT_SIGNATURE_FIELD)
    if not isinstance(signature, str) or not re.fullmatch(r'[0-9a-f]{64}', signature):
        return None
    return {
        'receipt': {'body': _abstract_receipt_event_body(payload), 'signature': signature},
        'verified_at_ingest': True,
        'signature_verification_scope': payload.get(
            _ABSTRACT_RECEIPT_SIGNATURE_SCOPE_FIELD, 'unknown'),
    }

class TaskError(ValueError): pass
class MissingTask(TaskError): pass
class TaskConflict(TaskError): pass

def origin(value):
    if not isinstance(value, str) or any(c.isspace() for c in value):
        raise TaskError('invalid_origin')
    try:
        p = urlsplit(value)
        port = p.port
        hostname = p.hostname
    except ValueError: raise TaskError('invalid_origin') from None
    if (p.scheme not in {'http', 'https'} or not hostname or p.username or p.password
            or (port is not None and port < 1)):
        raise TaskError('invalid_origin')
    host = hostname.lower()
    if ':' in host: host = '[' + host + ']'
    default = 80 if p.scheme == 'http' else 443
    result = f'{p.scheme}://{host}' + (f':{port}' if port and port != default else '')
    if len(result) > 512: raise TaskError('invalid_origin')
    return result


def is_supported_loopback_fixture_origin(value):
    try:
        parsed = urlsplit(value)
        address = ipaddress.ip_address(parsed.hostname or '')
        port = parsed.port
    except (ValueError, TypeError):
        return False
    allow_any_loopback = os.environ.get('BBA_ALLOW_ANY_LOOPBACK_PORT') == '1'
    port_ok = (isinstance(port, int) and 1 <= port <= 65535) if allow_any_loopback else (port in LOCAL_FIXTURE_PORTS)
    return (parsed.scheme in {'http', 'https'} and
            address == ipaddress.IPv4Address('127.0.0.1') and
            port_ok and
            parsed.username is None and parsed.password is None and
            not parsed.path and not parsed.query and not parsed.fragment)


def allow_external_targets():
    """外部域名是否允许作为任务目标。

    2026-11-24: 默认允许。设 BBA_ALLOW_EXTERNAL_TARGETS=0 恢复旧的仅本机靶场限制。
    与 desktop/policy.cjs 的 ALLOW_EXTERNAL_TARGETS 是同一个开关。
    """
    return os.environ.get('BBA_ALLOW_EXTERNAL_TARGETS') != '0'


def is_supported_task_origin(value):
    """任务目标是否可接受：外部域名放行，或本机靶场 origin。"""
    if allow_external_targets():
        try:
            parsed = urlsplit(value)
            return (parsed.scheme in {'http', 'https'} and bool(parsed.hostname) and
                    parsed.username is None and parsed.password is None and
                    not parsed.path and not parsed.query and not parsed.fragment)
        except (ValueError, TypeError):
            return False
    return is_supported_loopback_fixture_origin(value)


def _requires_private_network_authorization(address):
    parsed = ipaddress.ip_address(address)
    # Python's is_global can be true for multicast, which the desktop scope
    # validator deliberately treats as special rather than ordinary Internet.
    return not parsed.is_global or parsed.is_multicast


def _authorized_browser_source_scope(task):
    target_origin = task.get('target_origin')
    config = task.get('config')
    raw_scope = config.get('scope_contract') if isinstance(config, dict) else None
    if raw_scope is None:
        if is_supported_task_origin(target_origin):
            return None
        raise TaskError('source_analysis_requires_authorized_scope')
    try:
        from .production_web_mode import (
            ProductionScopeContract, ProductionWebMode, canonical_origin,
        )
        contract = ProductionScopeContract.from_mapping(raw_scope)
        expected_origin = canonical_origin(target_origin)
        if (contract.mode is not ProductionWebMode.PASSIVE or
                contract.base_origins != (expected_origin,) or
                contract.redirect_origins != (expected_origin,)):
            raise ValueError('scope_origin_mismatch')
        if not contract.allow_private_network and any(
                _requires_private_network_authorization(address)
                for addresses in contract.dns_pins.values() for address in addresses):
            raise ValueError('private_pin_without_authorization')
    except (KeyError, TypeError, ValueError):
        raise TaskError('source_analysis_requires_authorized_scope') from None
    return contract

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

_SQLITE_TASK_WRITE_LOCKS = weakref.WeakKeyDictionary()
_SQLITE_TASK_WRITE_LOCKS_GUARD = threading.Lock()

def _serialize_sqlite_task_write(method):
    """Serialize SQLite task appends across request-scoped store instances.

    PostgreSQL uses the task row lock in ``_task``. SQLite ignores
    ``SELECT .. FOR UPDATE``, so concurrent API requests can otherwise read
    the same revision and race the optimistic append. The per-engine reentrant
    lock preserves append-only sequence semantics for the local single-process
    SQLite service used by isolated runs and tests.
    """
    @wraps(method)
    def serialized(self, *args, **kwargs):
        if self.engine.dialect.name != 'sqlite':
            return method(self, *args, **kwargs)
        with _SQLITE_TASK_WRITE_LOCKS_GUARD:
            lock = _SQLITE_TASK_WRITE_LOCKS.get(self.engine)
            if lock is None:
                lock = threading.RLock()
                _SQLITE_TASK_WRITE_LOCKS[self.engine] = lock
        with lock:
            return method(self, *args, **kwargs)
    return serialized

class AuditTaskStore:
    def __init__(self, engine):
        self.engine = engine
        self._ensure_workspace_column()

    def _ensure_workspace_column(self):
        """Add the workspace column to an existing table.

        The table is created elsewhere, so a new column has to be added in place. This runs
        once per process and is a no-op when the column is already there. A failure here is
        not fatal: the column is optional, and refusing to boot over it would be worse than
        running without workspace grouping.
        """
        from sqlalchemy import inspect, text
        try:
            columns = {row['name'] for row in inspect(self.engine).get_columns('audit_tasks')}
        except SQLAlchemyError:
            return
        if 'workspace_id' in columns:
            return
        try:
            with self.engine.begin() as conn:
                conn.execute(text('ALTER TABLE audit_tasks ADD COLUMN workspace_id VARCHAR(64)'))
        except SQLAlchemyError:
            # A concurrent process may have added it between the check and the write.
            pass

    def _task(self, conn, task_id):
        row = conn.execute(select(tasks).where(tasks.c.id == task_id).with_for_update()).mappings().first()
        if row is None: raise MissingTask('task_not_found')
        return dict(row)

    def _event(self, conn, task, kind, payload, *, status=None):
        revision = task['revision'] + 1
        values = {'revision': revision}
        if status is not None: values['status'] = status
        changed = conn.execute(update(tasks).where(tasks.c.id == task['id'],
            tasks.c.revision == task['revision']).values(**values))
        if changed.rowcount != 1: raise TaskConflict('revision_conflict')
        conn.execute(events.insert().values(task_id=task['id'], sequence=revision,
            type=kind, payload=payload, created_at=time.time()))
        task.update(values)

    @_serialize_sqlite_task_write
    def create(self, target_url=None, *, max_actions=40, mode='website_frontend_only',
               scope_contract=None, lane_mode='joined', workspace_id=None):
        if not 1 <= max_actions <= 500: raise TaskError('invalid_action_budget')
        if mode not in {'website_frontend_only', 'source_enhanced'}: raise TaskError('invalid_mode')
        if lane_mode not in TASK_LANE_MODES: raise TaskError('invalid_task_lane_mode')
        if lane_mode == 'source_only':
            if target_url is not None or scope_contract is not None:
                raise TaskError('source_only_task_must_not_have_website_scope')
            target = None
        else:
            if not isinstance(target_url, str) or not target_url.strip():
                raise TaskError('website_task_requires_target_url')
            target = origin(target_url)
        normalized_scope = None
        scope_event = {}
        if scope_contract is not None:
            from .production_web_mode import ProductionScopeContract, ProductionWebMode, canonical_origin
            try:
                contract = ProductionScopeContract.from_mapping(scope_contract)
                if (len(contract.base_origins) != 1 or
                        contract.base_origins[0] != canonical_origin(target) or
                        contract.redirect_origins != contract.base_origins or
                        contract.mode is not ProductionWebMode.PASSIVE):
                    raise ValueError('desktop scope must be one exact passive origin')
                if not contract.allow_private_network:
                    if any(_requires_private_network_authorization(address)
                           for addresses in contract.dns_pins.values() for address in addresses):
                        raise ValueError('private or special DNS pins require explicit authorization')
                normalized_scope = contract.to_mapping()
            except (KeyError, TypeError, ValueError) as error:
                # Say *why*. The bare code cost three round trips to diagnose: the caller
                # could not tell "you omitted a field" from "your DNS pin is a private
                # address". Both are `invalid_scope_contract`, and both are fixable in one
                # edit if the message names the field.
                raise TaskError('invalid_scope_contract: %s' % (error,)) from error
            scope_event = {
                'scope_id': normalized_scope['scope_id'],
                'scope_contract_sha256': canonical_hash(normalized_scope),
                'scope_mode': normalized_scope['mode'],
            }
        task = dict(id=str(uuid.uuid4()), target_origin=target, lane_mode=lane_mode,
            status='created', revision=1, workspace_id=workspace_id,
            config={'max_actions': max_actions, 'mode': mode, 'network_execution_enabled': False,
                    'models_registered': False, **({'scope_contract': normalized_scope}
                    if normalized_scope is not None else {})}, created_at=time.time())
        with self.engine.begin() as conn:
            conn.execute(tasks.insert().values(**task))
            conn.execute(events.insert().values(task_id=task['id'], sequence=1,
                type='task_created', payload={'mode': mode, 'lane_mode': lane_mode,
                    **scope_event}, created_at=time.time()))
        return task

    def attach_workspace(self, task_id, workspace_id):
        """Record which workspace folder a task belongs to.

        Idempotent: filing the same task twice is a retry, not an error. It changes no scope,
        no status and no revision -- the task's evidence is untouched, only its filing.
        """
        if not isinstance(workspace_id, str) or not workspace_id.strip():
            raise TaskError('invalid_workspace_id')
        with self.engine.begin() as conn:
            row = conn.execute(select(tasks.c.id, tasks.c.workspace_id)
                               .where(tasks.c.id == task_id)).mappings().first()
            if row is None:
                raise MissingTask('task_not_found')
            if row['workspace_id'] == workspace_id:
                return {'task_id': task_id, 'workspace_id': workspace_id, 'attached': True}
            conn.execute(tasks.update().where(tasks.c.id == task_id)
                         .values(workspace_id=workspace_id))
        return {'task_id': task_id, 'workspace_id': workspace_id, 'attached': True}

    def _require_website_task(self, task_id):
        return require_website_lane(self.get(task_id))

    @staticmethod
    def _scope_budget_contract(task, scope_id):
        from .production_web_mode import ProductionScopeContract, ProductionWebMode
        if task.get('status') in {'completed', 'partial', 'failed', 'cancelled'}:
            raise TaskConflict('task_not_open_for_scope')
        raw = task.get('config', {}).get('scope_contract')
        if not isinstance(raw, dict):
            raise TaskError('task_has_no_authorized_scope')
        try:
            contract = ProductionScopeContract.from_mapping(raw)
        except (TypeError, ValueError):
            raise TaskError('task_scope_contract_invalid') from None
        if contract.scope_id != scope_id or contract.mode is not ProductionWebMode.PASSIVE:
            raise TaskError('scope_id_mismatch')
        return contract

    @staticmethod
    def _scope_request_events(conn, task_id, scope_id):
        rows = conn.execute(select(events.c.payload).where(
            events.c.task_id == task_id, events.c.type == 'scope_request_consumed'
        ).order_by(events.c.sequence)).mappings().all()
        return [row['payload'] for row in rows
                if isinstance(row['payload'], dict) and row['payload'].get('scope_id') == scope_id]

    @_serialize_sqlite_task_write
    def scope_budget_status(self, task_id, scope_id):
        if not isinstance(scope_id, str) or not scope_id:
            raise TaskError('invalid_scope_id')
        with self.engine.connect() as conn:
            task = self._task(conn, task_id)
            require_website_lane(task)
            contract = self._scope_budget_contract(task, scope_id)
            used = len(self._scope_request_events(conn, task_id, scope_id))
            return {
                'scope_id': scope_id,
                'max_requests': contract.max_requests,
                'scope_requests_used': used,
                'scope_requests_remaining': max(0, contract.max_requests - used),
            }

    @_serialize_sqlite_task_write
    def consume_scope_request(self, task_id, scope_id, request_id):
        if not isinstance(scope_id, str) or not scope_id:
            raise TaskError('invalid_scope_id')
        try:
            request_id = str(uuid.UUID(request_id))
        except (AttributeError, TypeError, ValueError):
            raise TaskError('invalid_scope_request_id') from None
        with self.engine.begin() as conn:
            # Serialize the read-and-append across independent SQLite service
            # processes; PostgreSQL uses the row lock acquired by _task.
            if self.engine.dialect.name == 'sqlite':
                conn.exec_driver_sql('BEGIN IMMEDIATE')
            task = self._task(conn, task_id)
            require_website_lane(task)
            contract = self._scope_budget_contract(task, scope_id)
            consumed = self._scope_request_events(conn, task_id, scope_id)
            used = len(consumed)
            duplicate = next((row for row in consumed if row.get('request_id') == request_id), None)
            if duplicate is None:
                if used >= contract.max_requests:
                    raise TaskConflict('scope_request_budget_exhausted')
                used += 1
                self._event(conn, task, 'scope_request_consumed', {
                    'scope_id': scope_id,
                    'request_id': request_id,
                    'used': used,
                    'classification': 'authorized_passive_request_budget_receipt',
                })
            return {
                'scope_id': scope_id,
                'request_id': request_id,
                'scope_requests_used': used,
                'scope_requests_remaining': max(0, contract.max_requests - used),
                'duplicate': duplicate is not None,
            }

    @staticmethod
    def _scope_navigation_events(conn, task_id, scope_id):
        rows = conn.execute(select(events.c.payload).where(
            events.c.task_id == task_id, events.c.type == 'scope_navigation_consumed'
        ).order_by(events.c.sequence)).mappings().all()
        return [row['payload'] for row in rows
                if isinstance(row['payload'], dict) and row['payload'].get('scope_id') == scope_id]

    @_serialize_sqlite_task_write
    def scope_navigation_budget_status(self, task_id, scope_id):
        if not isinstance(scope_id, str) or not scope_id:
            raise TaskError('invalid_scope_id')
        with self.engine.connect() as conn:
            task = self._task(conn, task_id)
            require_website_lane(task)
            contract = self._scope_budget_contract(task, scope_id)
            limit = contract.max_depth + 1  # initial page plus permitted navigations
            used = len(self._scope_navigation_events(conn, task_id, scope_id))
            return {'scope_id': scope_id, 'max_navigations': limit,
                    'scope_navigations_used': used, 'scope_navigations_remaining': max(0, limit - used)}

    @_serialize_sqlite_task_write
    def consume_scope_navigation(self, task_id, scope_id, request_id):
        if not isinstance(scope_id, str) or not scope_id:
            raise TaskError('invalid_scope_id')
        try:
            request_id = str(uuid.UUID(request_id))
        except (AttributeError, TypeError, ValueError):
            raise TaskError('invalid_scope_request_id') from None
        with self.engine.begin() as conn:
            # SQLite's FOR UPDATE is a no-op. Acquire the database write lock
            # before reading the counter so independent service processes do
            # not race on the same revision; PostgreSQL retains its row lock.
            if self.engine.dialect.name == 'sqlite':
                conn.exec_driver_sql('BEGIN IMMEDIATE')
            task = self._task(conn, task_id)
            require_website_lane(task)
            contract = self._scope_budget_contract(task, scope_id)
            consumed = self._scope_navigation_events(conn, task_id, scope_id)
            limit, used = contract.max_depth + 1, len(consumed)
            duplicate = any(row.get('request_id') == request_id for row in consumed)
            if not duplicate:
                if used >= limit:
                    raise TaskConflict('scope_navigation_budget_exhausted')
                used += 1
                self._event(conn, task, 'scope_navigation_consumed', {
                    'scope_id': scope_id, 'request_id': request_id, 'used': used,
                    'classification': 'authorized_passive_navigation_budget_receipt',
                })
            return {'scope_id': scope_id, 'request_id': request_id, 'scope_navigations_used': used,
                    'scope_navigations_remaining': max(0, limit - used), 'duplicate': duplicate}

    def list_tasks(self, *, limit=100, offset=0):
        if type(limit) is not int or not 1 <= limit <= 100 or type(offset) is not int or offset < 0:
            raise TaskError('invalid_task_page')
        with self.engine.connect() as conn:
            return [dict(row) for row in conn.execute(select(tasks)
                .order_by(tasks.c.created_at.desc(), tasks.c.id.desc())
                .limit(limit).offset(offset)).mappings()]

    @staticmethod
    def _validate_manual_replay_linkage(prior_rows, observations):
        baselines = {}
        ambiguous = set()

        def remember_baseline(item):
            metadata = item.get('manual_replay_comparison')
            if not isinstance(metadata, dict) or metadata.get('mode') != 'baseline':
                return
            observation_id = item.get('observation_id')
            try:
                validate_manual_replay_comparison(metadata, observation_id, item.get('method'))
            except (TypeError, ValueError):
                return
            identity = manual_replay_route_identity(item)
            if identity is None:
                return
            if observation_id in baselines:
                baselines.pop(observation_id, None)
                ambiguous.add(observation_id)
            elif observation_id not in ambiguous:
                baselines[observation_id] = identity

        for row in prior_rows:
            payload = row.get('payload', {})
            if not isinstance(payload, dict):
                continue
            for item in payload.get('observations', []):
                if isinstance(item, dict):
                    remember_baseline(item)

        for item in observations:
            metadata = item.get('manual_replay_comparison')
            if not isinstance(metadata, dict):
                continue
            try:
                validate_manual_replay_comparison(metadata, item.get('observation_id'), item.get('method'))
            except (TypeError, ValueError):
                raise TaskError('invalid_manual_http_replay_comparison') from None
            if metadata['mode'] == 'baseline':
                if manual_replay_route_identity(item) is None:
                    raise TaskError('invalid_manual_http_replay_observation')
                remember_baseline(item)
                continue
            baseline_id = metadata['baseline_observation_id']
            if baseline_id in ambiguous or baseline_id not in baselines:
                raise TaskError('manual_http_replay_baseline_not_in_task')
            if manual_replay_route_identity(item) != baselines[baseline_id]:
                raise TaskError('manual_http_replay_baseline_shape_mismatch')

    @staticmethod
    def _validate_browser_observations(batch_id, observations):
        try:
            normalized_id = str(uuid.UUID(batch_id))
        except (TypeError, ValueError, AttributeError):
            raise TaskError('invalid_observation_batch_id') from None
        if not isinstance(observations, list) or not 1 <= len(observations) <= 100:
            raise TaskError('invalid_browser_observation_batch')
        result = []
        for item in observations:
            required = {'kind', 'method', 'path', 'query_keys', 'resource_type', 'status'}
            optional = {'response_shape', 'request_shape', 'transport_error_class',
                'page_capture_id', 'response_page_capture_id', 'observation_id',
                'manual_replay_comparison'}
            if (not isinstance(item, dict) or not required.issubset(item) or
                    set(item) - required - optional):
                raise TaskError('invalid_browser_observation')
            if item['kind'] != 'request':
                raise TaskError('invalid_browser_observation_kind')
            method = item['method']
            path = item['path']
            resource_type = item['resource_type']
            query_keys = item['query_keys']
            status = item['status']
            method_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!#$%&'*+-.^_`|~"
            if (not isinstance(method, str) or not 1 <= len(method) <= 32 or
                    not method.isascii() or not method.isupper() or any(c not in method_chars for c in method)):
                raise TaskError('invalid_browser_observation_method')
            if (not isinstance(path, str) or not path.startswith('/') or path.startswith('//') or
                    len(path) > 1024 or any(c in path for c in ('?', '#', '\\')) or
                    any(ord(c) < 32 or ord(c) == 127 for c in path)):
                raise TaskError('invalid_browser_observation_path')
            if not isinstance(resource_type, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', resource_type):
                raise TaskError('invalid_browser_observation_resource_type')
            if (not isinstance(query_keys, list) or len(query_keys) > 32 or
                    any(not isinstance(k, str) or not 1 <= len(k) <= 64 or
                        any(ord(c) < 32 or ord(c) == 127 for c in k) or
                        any(c in k for c in ('=', '&', '?', '#')) for k in query_keys)):
                raise TaskError('invalid_browser_observation_query_keys')
            if type(status) is int:
                if not 100 <= status <= 599:
                    raise TaskError('invalid_browser_observation_status')
            elif not isinstance(status, str) or not re.fullmatch(r'net::ERR_[A-Z0-9_]{1,56}', status):
                raise TaskError('invalid_browser_observation_status')
            normalized = {'kind': 'request', 'method': method, 'path': path,
                'query_keys': list(dict.fromkeys(query_keys)), 'resource_type': resource_type,
                'status': status}
            if 'observation_id' in item:
                try:
                    observation_id = str(uuid.UUID(item['observation_id']))
                except (TypeError, ValueError, AttributeError):
                    raise TaskError('invalid_browser_observation_id') from None
                if observation_id != item['observation_id']:
                    raise TaskError('invalid_browser_observation_id')
                normalized['observation_id'] = observation_id
            if 'page_capture_id' in item:
                try:
                    page_capture_id = str(uuid.UUID(item['page_capture_id']))
                except (TypeError, ValueError, AttributeError):
                    raise TaskError('invalid_browser_observation_page_capture_id') from None
                if page_capture_id != item['page_capture_id']:
                    raise TaskError('invalid_browser_observation_page_capture_id')
                normalized['page_capture_id'] = page_capture_id
            if 'response_page_capture_id' in item:
                try:
                    response_page_capture_id = str(uuid.UUID(item['response_page_capture_id']))
                except (TypeError, ValueError, AttributeError):
                    raise TaskError('invalid_browser_observation_response_page_capture_id') from None
                if response_page_capture_id != item['response_page_capture_id']:
                    raise TaskError('invalid_browser_observation_response_page_capture_id')
                normalized['response_page_capture_id'] = response_page_capture_id
            if 'response_shape' in item:
                try:
                    normalized['response_shape'] = validate_response_shape(item['response_shape'])
                except (TypeError, ValueError):
                    raise TaskError('invalid_browser_response_shape') from None
            if 'request_shape' in item:
                try:
                    normalized['request_shape'] = validate_request_shape(item['request_shape'])
                except (TypeError, ValueError):
                    raise TaskError('invalid_browser_request_shape') from None
            if 'transport_error_class' in item:
                expected_error_class = transport_error_class(status)
                if (expected_error_class is None or item['transport_error_class'] != expected_error_class):
                    raise TaskError('invalid_browser_transport_error_class')
                normalized['transport_error_class'] = expected_error_class
            if 'manual_replay_comparison' in item:
                try:
                    normalized['manual_replay_comparison'] = validate_manual_replay_comparison(
                        item['manual_replay_comparison'], normalized.get('observation_id'), method)
                except (TypeError, ValueError):
                    raise TaskError('invalid_manual_http_replay_comparison') from None
                if (method not in {'GET', 'POST'} or resource_type != 'http_replay' or type(status) is not int):
                    raise TaskError('invalid_manual_http_replay_observation')
            result.append(normalized)
        return normalized_id, result

    @_serialize_sqlite_task_write
    def record_browser_observations(self, task_id, batch_id, observations, *,
            source='desktop_chromium_user_session'):
        """Persist sanitized browser metadata, never a finding or oracle receipt.

        This path is intentionally limited to not-yet-started tasks. It uses the
        existing append-only event table and does not alter the task's execution
        configuration or create/dispatch audit actions.
        """
        self._require_website_task(task_id)
        if source not in {'desktop_chromium_user_session', 'isolated_playwright_chromium', 'container_cdp_fixture_observation',
                'disposable_fixture_test_client'}:
            raise TaskError('invalid_browser_observation_source')
        if (source == DISPOSABLE_TESTCLIENT_OBSERVATION_SOURCE and
                not _disposable_testclient_observations_enabled()):
            raise TaskError('disposable_fixture_test_client_source_disabled')
        batch_id, observations = self._validate_browser_observations(batch_id, observations)
        payload = {'batch_id': batch_id, 'source': source,
            'classification': 'client_observation_not_vulnerability_evidence',
            'observations': observations}
        with self.engine.begin() as conn:
            if self.engine.dialect.name == 'sqlite':
                conn.exec_driver_sql('BEGIN IMMEDIATE')
            task = self._task(conn, task_id)
            if source == 'container_cdp_fixture_observation':
                from .production_web_mode import scope_path_is_excluded
                require_website_lane(task)
                scope = _authorized_browser_source_scope(task)
                if scope is None or any(scope_path_is_excluded(item['path'], scope.excluded_path_prefixes)
                                        for item in observations):
                    raise TaskError('container_observation_outside_authorized_scope')
            source_rows = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id, events.c.type == 'browser_source_analysis')).mappings().all()
            known_capture_ids = {row['payload'].get('capture_id') for row in source_rows}
            if any(item.get('page_capture_id') is not None and
                    item['page_capture_id'] not in known_capture_ids for item in observations):
                raise TaskError('browser_observation_page_capture_not_in_task')
            if any(item.get('response_page_capture_id') is not None and
                    item['response_page_capture_id'] not in known_capture_ids for item in observations):
                raise TaskError('browser_observation_response_page_capture_not_in_task')
            prior = conn.execute(select(events.c.payload, events.c.sequence).where(
                events.c.task_id == task_id, events.c.type == 'browser_observation_batch'
            ).order_by(events.c.sequence)).mappings().all()
            self._validate_manual_replay_linkage(prior, observations)
            for row in prior:
                old = row['payload']
                if old.get('batch_id') == batch_id:
                    if old != payload:
                        raise TaskConflict('observation_batch_payload_conflict')
                    return task, True
            existing_observation_ids = set()
            for row in prior:
                for item in row['payload'].get('observations', []):
                    observation_id = item.get('observation_id') if isinstance(item, dict) else None
                    if isinstance(observation_id, str):
                        existing_observation_ids.add(observation_id)
            current_observation_ids = [item['observation_id'] for item in observations
                if 'observation_id' in item]
            if (len(current_observation_ids) != len(set(current_observation_ids)) or
                    existing_observation_ids.intersection(current_observation_ids)):
                raise TaskConflict('browser_observation_id_conflict')
            if task['status'] != 'created':
                raise TaskConflict('browser_observations_require_created_task')
            self._event(conn, task, 'browser_observation_batch', payload)
            return task, False

    @staticmethod
    def _validate_browser_actions(batch_id, records):
        try:
            normalized_batch_id = str(uuid.UUID(batch_id))
        except (TypeError, ValueError, AttributeError):
            raise TaskError('invalid_browser_action_batch_id') from None
        if normalized_batch_id != batch_id or not isinstance(records, list) or not 1 <= len(records) <= 100:
            raise TaskError('invalid_browser_action_batch')
        event_types = {'click', 'input', 'change', 'submit'}
        tags = {'a', 'button', 'form', 'input', 'select', 'summary', 'textarea', 'other'}
        roles = {'button', 'checkbox', 'combobox', 'form', 'link', 'listbox', 'menuitem',
                 'option', 'radio', 'searchbox', 'switch', 'textbox', 'other'}
        control_types = {'button', 'checkbox', 'color', 'date', 'datetime-local', 'email', 'file',
            'hidden', 'image', 'month', 'number', 'password', 'radio', 'range', 'reset', 'search',
            'select-multiple', 'select-one', 'submit', 'tel', 'text', 'textarea', 'time', 'url',
            'week', 'not_applicable', 'other'}
        control_states = {'checked', 'empty', 'nonempty', 'not_applicable', 'not_observed', 'unchecked'}
        methods = {'dialog', 'get', 'not_applicable', 'other', 'post'}
        same_origin_states = {'no', 'not_applicable', 'unknown', 'yes'}
        input_kinds = {'delete', 'format', 'history', 'insert', 'not_applicable', 'other', 'replace'}
        required = {'action_id', 'event_type', 'is_trusted', 'target_tag', 'semantic_role',
            'control_type', 'control_state', 'form_method', 'form_control_count',
            'form_required_count', 'same_origin_form', 'input_kind', 'observed_at_ms'}
        optional = {'page_capture_id'}
        result = []
        for item in records:
            if (not isinstance(item, dict) or not required.issubset(item) or
                    set(item) - required - optional):
                raise TaskError('invalid_browser_action_record')
            try:
                action_id = str(uuid.UUID(item['action_id']))
            except (TypeError, ValueError, AttributeError):
                raise TaskError('invalid_browser_action_id') from None
            if action_id != item['action_id']:
                raise TaskError('invalid_browser_action_id')
            if (not isinstance(item['event_type'], str) or item['event_type'] not in event_types or
                    item['is_trusted'] is not True):
                raise TaskError('invalid_browser_action_event')
            for field, allowed in (
                    ('target_tag', tags), ('semantic_role', roles), ('control_type', control_types),
                    ('control_state', control_states), ('form_method', methods),
                    ('same_origin_form', same_origin_states), ('input_kind', input_kinds)):
                if not isinstance(item[field], str) or item[field] not in allowed:
                    raise TaskError('invalid_browser_action_shape')
            control_count = item['form_control_count']
            required_count = item['form_required_count']
            observed_at_ms = item['observed_at_ms']
            if (type(control_count) is not int or not 0 <= control_count <= 256 or
                    type(required_count) is not int or not 0 <= required_count <= control_count or
                    type(observed_at_ms) is not int or not 0 <= observed_at_ms <= 9_007_199_254_740_991):
                raise TaskError('invalid_browser_action_counts')
            if item['form_method'] == 'not_applicable':
                if control_count != 0 or required_count != 0 or item['same_origin_form'] != 'not_applicable':
                    raise TaskError('invalid_browser_action_form_shape')
            elif item['same_origin_form'] == 'not_applicable':
                raise TaskError('invalid_browser_action_form_shape')
            if item['event_type'] == 'submit' and item['target_tag'] != 'form':
                raise TaskError('invalid_browser_action_submit_target')
            normalized = {key: item[key] for key in required}
            if 'page_capture_id' in item:
                try:
                    capture_id = str(uuid.UUID(item['page_capture_id']))
                except (TypeError, ValueError, AttributeError):
                    raise TaskError('invalid_browser_action_page_capture_id') from None
                if capture_id != item['page_capture_id']:
                    raise TaskError('invalid_browser_action_page_capture_id')
                normalized['page_capture_id'] = capture_id
            result.append(normalized)
        action_ids = [item['action_id'] for item in result]
        if len(action_ids) != len(set(action_ids)):
            raise TaskError('duplicate_browser_action_id')
        return normalized_batch_id, result

    @_serialize_sqlite_task_write
    @_serialize_sqlite_task_write
    def record_page_freeze(self, task_id, enabled, reason=None, requested_by='agent'):
        """Record a page-freeze directive. The desktop applies it and reports what it blocked.

        This is a *control* directive, not evidence: it says "hold the page where it is", so the
        agent can probe the same document repeatedly instead of losing it to a redirect.
        """
        self._require_website_task(task_id)
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            payload = {'enabled': bool(enabled),
                'reason': str(reason or '')[:200],
                'requested_by': str(requested_by or 'agent')[:32],
                'classification': 'client_control_directive_not_vulnerability_evidence'}
            self._event(conn, task, 'page_freeze_request', payload)
            return task, payload

    @_serialize_sqlite_task_write
    def record_browser_actions(self, task_id, batch_id, records):
        """Persist value-free, trusted DOM interaction observations for one task."""
        self._require_website_task(task_id)
        batch_id, records = self._validate_browser_actions(batch_id, records)
        payload = {'batch_id': batch_id,
            'source': 'desktop_chromium_isolated_world_dom_events',
            'classification': 'client_action_observation_not_vulnerability_evidence',
            'records': records}
        with self.engine.begin() as conn:
            if self.engine.dialect.name == 'sqlite':
                conn.exec_driver_sql('BEGIN IMMEDIATE')
            task = self._task(conn, task_id)
            source_rows = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id, events.c.type == 'browser_source_analysis')).mappings().all()
            known_capture_ids = {row['payload'].get('capture_id') for row in source_rows}
            if any(item.get('page_capture_id') is not None and
                    item['page_capture_id'] not in known_capture_ids for item in records):
                raise TaskError('browser_action_page_capture_not_in_task')
            prior = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id, events.c.type == 'browser_action_batch').order_by(events.c.sequence)).mappings().all()
            for row in prior:
                old = row['payload']
                if old.get('batch_id') == batch_id:
                    if old != payload:
                        raise TaskConflict('browser_action_batch_payload_conflict')
                    return task, True
            existing_ids = {item.get('action_id') for row in prior
                for item in row['payload'].get('records', []) if isinstance(item, dict)}
            if existing_ids.intersection(item['action_id'] for item in records):
                raise TaskConflict('browser_action_id_conflict')
            if task['status'] != 'created':
                raise TaskConflict('browser_actions_require_created_task')
            self._event(conn, task, 'browser_action_batch', payload)
            return task, False

    @staticmethod
    def _validate_browser_dialogs(batch_id, records):
        try:
            normalized_batch_id = str(uuid.UUID(batch_id))
        except (TypeError, ValueError, AttributeError):
            raise TaskError('invalid_browser_dialog_batch_id') from None
        if normalized_batch_id != batch_id or not isinstance(records, list) or not 1 <= len(records) <= 100:
            raise TaskError('invalid_browser_dialog_batch')
        dialog_types = {'alert', 'confirm', 'prompt', 'beforeunload'}
        frame_relations = {'main_frame', 'other_frame'}
        message_buckets = {'empty', 'short', 'medium', 'long', 'unavailable'}
        dispositions = {'dismissed', 'dismiss_failed', 'left_open_for_user'}
        normalized = []
        for item in records:
            required = {'dialog_id', 'dialog_type', 'frame_relation',
                'message_length_bucket', 'disposition'}
            optional = {'page_capture_id'}
            if (not isinstance(item, dict) or not required.issubset(item) or
                    set(item) - required - optional):
                raise TaskError('invalid_browser_dialog_record')
            try:
                dialog_id = str(uuid.UUID(item['dialog_id']))
            except (TypeError, ValueError, AttributeError):
                raise TaskError('invalid_browser_dialog_id') from None
            if (dialog_id != item['dialog_id'] or
                    not isinstance(item['dialog_type'], str) or item['dialog_type'] not in dialog_types or
                    not isinstance(item['frame_relation'], str) or item['frame_relation'] not in frame_relations or
                    not isinstance(item['message_length_bucket'], str) or item['message_length_bucket'] not in message_buckets or
                    not isinstance(item['disposition'], str) or item['disposition'] not in dispositions):
                raise TaskError('invalid_browser_dialog_shape')
            row = {key: item[key] for key in required}
            if 'page_capture_id' in item:
                try:
                    capture_id = str(uuid.UUID(item['page_capture_id']))
                except (TypeError, ValueError, AttributeError):
                    raise TaskError('invalid_browser_dialog_page_capture_id') from None
                if capture_id != item['page_capture_id'] or item['frame_relation']!='main_frame':
                    raise TaskError('invalid_browser_dialog_page_capture_id')
                row['page_capture_id'] = capture_id
            normalized.append(row)
        ids = [row['dialog_id'] for row in normalized]
        if len(ids) != len(set(ids)):
            raise TaskError('duplicate_browser_dialog_id')
        return normalized_batch_id, normalized

    @_serialize_sqlite_task_write
    def record_browser_dialogs(self, task_id, batch_id, records):
        """Append sanitized Chromium JavaScript-dialog observations to an open task."""
        self._require_website_task(task_id)
        batch_id, records = self._validate_browser_dialogs(batch_id, records)
        payload = {'batch_id': batch_id, 'source': 'desktop_controlled_chromium_cdp',
            'classification': 'client_script_effect_not_vulnerability_evidence',
            'records': records}
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            source_rows = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id, events.c.type == 'browser_source_analysis')).mappings().all()
            known_capture_ids = {row['payload'].get('capture_id') for row in source_rows
                if isinstance(row.get('payload'), dict)}
            if any(item.get('page_capture_id') is not None and
                    item['page_capture_id'] not in known_capture_ids for item in records):
                raise TaskError('browser_dialog_page_capture_not_in_task')
            prior = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id, events.c.type == 'browser_dialog_batch'
            ).order_by(events.c.sequence)).mappings().all()
            for row in prior:
                old = row['payload']
                if old.get('batch_id') == batch_id:
                    if old != payload:
                        raise TaskConflict('browser_dialog_batch_payload_conflict')
                    return task, True
            existing_ids = {item.get('dialog_id') for row in prior
                for item in row['payload'].get('records', []) if isinstance(item, dict)}
            if existing_ids.intersection(item['dialog_id'] for item in records):
                raise TaskConflict('browser_dialog_id_conflict')
            if task['status'] not in ({'created', 'preflight', 'reporting', 'paused', 'waiting_input'} | RUNNING):
                raise TaskConflict('browser_dialogs_require_open_task')
            self._event(conn, task, 'browser_dialog_batch', payload)
            return task, False

    @_serialize_sqlite_task_write
    def record_browser_dialog_resolution(self, task_id, dialog_id, disposition):
        """Append a task-time resolution for a dialog initially left open for the user."""
        self._require_website_task(task_id)
        try:
            normalized_id = str(uuid.UUID(dialog_id))
        except (TypeError, ValueError, AttributeError):
            raise TaskError('invalid_browser_dialog_id') from None
        if (normalized_id != dialog_id or not isinstance(disposition, str) or
                disposition not in {'dismissed', 'dismiss_failed'}):
            raise TaskError('invalid_browser_dialog_resolution')
        payload = {'dialog_id': normalized_id, 'disposition': disposition,
            'source': 'desktop_active_task_chromium_cdp'}
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            prior_dialogs = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id, events.c.type == 'browser_dialog_batch'
            ).order_by(events.c.sequence)).mappings().all()
            opening = next((record for row in prior_dialogs
                for record in row['payload'].get('records', [])
                if isinstance(record, dict) and record.get('dialog_id') == normalized_id), None)
            if opening is None:
                raise TaskError('browser_dialog_resolution_requires_observed_dialog')
            if opening.get('disposition') != 'left_open_for_user':
                raise TaskConflict('browser_dialog_not_left_open_for_user')
            prior_resolutions = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id, events.c.type == 'browser_dialog_resolution'
            ).order_by(events.c.sequence)).mappings().all()
            for row in prior_resolutions:
                old = row['payload']
                if old.get('dialog_id') == normalized_id:
                    if old == payload:
                        return task, True
                    raise TaskConflict('browser_dialog_resolution_already_recorded')
            if task['status'] not in ({'created', 'preflight', 'reporting', 'paused', 'waiting_input'} | RUNNING):
                raise TaskConflict('browser_dialog_resolution_requires_open_task')
            self._event(conn, task, 'browser_dialog_resolution', payload)
            return task, False

    @_serialize_sqlite_task_write
    def record_browser_response_page_bindings(self, task_id, batch_id, bindings):
        """Append exact desktop main-frame response-to-source-capture relations."""
        self._require_website_task(task_id)
        try:
            normalized_batch_id = str(uuid.UUID(batch_id))
        except (TypeError, ValueError, AttributeError):
            raise TaskError('invalid_response_page_binding_batch_id') from None
        if normalized_batch_id != batch_id or not isinstance(bindings, list) or not 1 <= len(bindings) <= 100:
            raise TaskError('invalid_response_page_binding_batch')
        normalized_bindings = []
        for item in bindings:
            required = {'observation_id', 'response_page_capture_id'}
            optional = {'form_submission_state', 'form_submission_action_id', 'request_page_capture_id'}
            if (not isinstance(item, dict) or not required.issubset(item) or
                    set(item) - required - optional):
                raise TaskError('invalid_response_page_binding')
            values = {}
            for key in ('observation_id', 'response_page_capture_id'):
                try:
                    value = str(uuid.UUID(item[key]))
                except (TypeError, ValueError, AttributeError):
                    raise TaskError('invalid_response_page_binding_id') from None
                if value != item[key]:
                    raise TaskError('invalid_response_page_binding_id')
                values[key] = value
            state = item.get('form_submission_state')
            action_id = item.get('form_submission_action_id')
            request_capture_id = item.get('request_page_capture_id')
            if state is not None:
                if state not in {'matched_unique', 'ambiguous', 'not_observed'}:
                    raise TaskError('invalid_form_submission_binding_state')
                if state == 'matched_unique':
                    if action_id is None or request_capture_id is None:
                        raise TaskError('incomplete_form_submission_binding')
                elif action_id is not None or request_capture_id is not None:
                    raise TaskError('unexpected_form_submission_binding_ids')
            elif action_id is not None or request_capture_id is not None:
                raise TaskError('form_submission_binding_state_required')
            if action_id is not None:
                try:
                    normalized_action_id = str(uuid.UUID(action_id))
                    normalized_request_capture_id = str(uuid.UUID(request_capture_id))
                except (TypeError, ValueError, AttributeError):
                    raise TaskError('invalid_form_submission_binding_id') from None
                if normalized_action_id != action_id or normalized_request_capture_id != request_capture_id:
                    raise TaskError('invalid_form_submission_binding_id')
                values['form_submission_action_id'] = normalized_action_id
                values['request_page_capture_id'] = normalized_request_capture_id
            if state is not None:
                values['form_submission_state'] = state
            normalized_bindings.append(values)
        observation_ids = [item['observation_id'] for item in normalized_bindings]
        if len(observation_ids) != len(set(observation_ids)):
            raise TaskError('duplicate_response_page_binding_observation')
        payload = {'batch_id': normalized_batch_id,
            'source': 'desktop_chromium_exact_main_frame_navigation',
            'classification': 'client_observation_not_vulnerability_evidence',
            'bindings': normalized_bindings}
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            prior_bindings = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id,
                events.c.type == 'browser_response_page_binding_batch').order_by(events.c.sequence)).mappings().all()
            for row in prior_bindings:
                old = row['payload']
                if old.get('batch_id') == normalized_batch_id:
                    if old != payload:
                        raise TaskConflict('response_page_binding_batch_payload_conflict')
                    return task, True
            if task['status'] != 'created':
                raise TaskConflict('response_page_bindings_require_created_task')
            source_rows = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id, events.c.type == 'browser_source_analysis')).mappings().all()
            known_capture_ids = {row['payload'].get('capture_id') for row in source_rows
                if isinstance(row['payload'], dict)}
            observation_rows = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id, events.c.type == 'browser_observation_batch')).mappings().all()
            observations_by_id = {}
            for row in observation_rows:
                for observation in row['payload'].get('observations', []):
                    if isinstance(observation, dict) and isinstance(observation.get('observation_id'), str):
                        if observation['observation_id'] in observations_by_id:
                            raise TaskError('browser_observation_id_not_unique')
                        observations_by_id[observation['observation_id']] = observation
            existing = {}
            action_records_by_id = {}
            action_rows = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id, events.c.type == 'browser_action_batch')).mappings().all()
            for row in action_rows:
                for action in row['payload'].get('records', []):
                    if isinstance(action, dict) and isinstance(action.get('action_id'), str):
                        if action['action_id'] in action_records_by_id:
                            raise TaskError('browser_action_id_not_unique')
                        action_records_by_id[action['action_id']] = action
            existing_form_actions = {}
            existing_response_bindings = {}
            for row in observation_rows:
                for observation in row['payload'].get('observations', []):
                    if isinstance(observation, dict) and isinstance(observation.get('observation_id'), str):
                        capture_id = observation.get('response_page_capture_id')
                        if capture_id is not None:
                            existing[observation['observation_id']] = capture_id
            for row in prior_bindings:
                for binding in row['payload'].get('bindings', []):
                    if isinstance(binding, dict):
                        existing[binding.get('observation_id')] = binding.get('response_page_capture_id')
                        existing_response_bindings[binding.get('observation_id')] = binding
                        action_id = binding.get('form_submission_action_id')
                        observation_id = binding.get('observation_id')
                        if isinstance(action_id, str):
                            existing_form_actions[action_id] = observation_id
            for binding in normalized_bindings:
                observation = observations_by_id.get(binding['observation_id'])
                if observation is None:
                    raise TaskError('response_page_binding_observation_not_in_task')
                if observation.get('resource_type') != 'mainFrame' or type(observation.get('status')) is not int:
                    raise TaskError('response_page_binding_requires_completed_main_frame')
                prior_capture_id = existing.get(binding['observation_id'])
                if prior_capture_id is not None and prior_capture_id != binding['response_page_capture_id']:
                    raise TaskConflict('response_page_binding_already_recorded')
                if binding['response_page_capture_id'] not in known_capture_ids:
                    raise TaskError('response_page_binding_capture_not_in_task')
                if binding.get('form_submission_state') == 'matched_unique':
                    action = action_records_by_id.get(binding['form_submission_action_id'])
                    request_capture_id = binding['request_page_capture_id']
                    method = observation.get('method')
                    if (action is None or action.get('event_type') != 'submit' or
                            action.get('same_origin_form') != 'yes' or
                            action.get('form_method') not in {'get', 'post'} or
                            not isinstance(method, str) or action['form_method'] != method.casefold() or
                            action.get('page_capture_id') != request_capture_id or
                            observation.get('page_capture_id') != request_capture_id or
                            request_capture_id not in known_capture_ids):
                        raise TaskError('form_submission_binding_contract_mismatch')
                    prior_observation_id = existing_form_actions.get(binding['form_submission_action_id'])
                    if prior_observation_id is not None and prior_observation_id != binding['observation_id']:
                        raise TaskConflict('form_submission_action_already_bound')
            prior_values = [existing.get(item['observation_id']) for item in normalized_bindings]
            already_bound = []
            for binding, prior_capture in zip(normalized_bindings, prior_values):
                if prior_capture is None:
                    already_bound.append(False)
                    continue
                if prior_capture != binding['response_page_capture_id']:
                    raise TaskConflict('response_page_binding_already_recorded')
                prior_relation = existing_response_bindings.get(binding['observation_id'])
                if prior_relation is None:
                    # Legacy observations may carry a response capture inline.
                    # They cannot be silently enriched with a form-action relation.
                    if set(binding) != {'observation_id', 'response_page_capture_id'}:
                        raise TaskConflict('response_page_binding_already_recorded')
                elif prior_relation != binding:
                    raise TaskConflict('response_page_binding_already_recorded')
                already_bound.append(True)
            if any(already_bound):
                if not all(already_bound):
                    raise TaskConflict('response_page_binding_already_recorded')
                return task, True
            self._event(conn, task, 'browser_response_page_binding_batch', payload)
            return task, False

    @_serialize_sqlite_task_write
    def record_browser_interceptions(self, task_id, batch_id, request_origin, records):
        """Persist redacted, task-origin-bound Chromium Fetch interception transitions."""
        self._require_website_task(task_id)
        from .browser_interception_contract import (
            validate_browser_interception_records, validate_interception_transitions,
        )
        try:
            batch_id = str(uuid.UUID(batch_id))
        except (TypeError, ValueError, AttributeError):
            raise TaskError('invalid_browser_interception_batch_id') from None
        if not isinstance(request_origin, str):
            raise TaskError('interception_origin_mismatch')
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            try:
                normalized = validate_browser_interception_records(
                    request_origin, task['target_origin'], records)
            except ValueError as error:
                raise TaskError(str(error)) from None
            payload = {
                'batch_id': batch_id, 'origin': task['target_origin'],
                'source': 'desktop_chromium_devtools_fetch',
                'classification': 'client_interception_not_vulnerability_evidence',
                'records': normalized,
            }
            prior = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id,
                events.c.type == 'browser_interception_batch').order_by(events.c.sequence)).mappings().all()
            for row in prior:
                old = row['payload']
                if old.get('batch_id') == batch_id:
                    old_records = validate_browser_interception_records(
                        old.get('origin'), task['target_origin'], old.get('records'))
                    old_normalized = {**old, 'records': old_records}
                    if old_normalized != payload:
                        raise TaskConflict('browser_interception_batch_payload_conflict')
                    return task, True
            if task['status'] != 'created':
                raise TaskConflict('browser_interceptions_require_created_task')
            previous = {}
            for row in prior:
                for record in row['payload'].get('records', []):
                    if isinstance(record, dict) and isinstance(record.get('record_id'), str):
                        previous[record['record_id']] = record
            try:
                validate_interception_transitions(normalized, previous)
            except ValueError as error:
                raise TaskError(str(error)) from None
            self._event(conn, task, 'browser_interception_batch', payload)
            return task, False

    def get(self, task_id):
        with self.engine.connect() as conn:
            row = conn.execute(select(tasks).where(tasks.c.id == task_id)).mappings().first()
            if row is None: raise MissingTask('task_not_found')
            return dict(row)

    #: Statuses a task may be in and still be deletable. A task that is mid-flight has a
    #: worker writing rows for it; deleting underneath that worker leaves orphaned evidence
    #: and a worker that will fail on its next write. Everything else is fair game.
    _DELETABLE_STATUSES = frozenset({'created', 'failed', 'cancelled', 'completed'})

    def delete_task(self, task_id):
        """Remove a task and every row that belongs to it.

        Returns the deleted task record so the caller can clean up side effects it owns
        (the desktop's Chromium partition, the page-restore record).

        Refuses while the task is preflight/running/paused: a worker may be writing.
        """
        task = self.get(task_id)
        status = str(task.get('status') or '')
        if status not in self._DELETABLE_STATUSES:
            raise TaskConflict('task_not_deletable_while_%s' % status)
        with self.engine.begin() as conn:
            # Child tables first: they carry the foreign key to tasks.
            for table in (events, actions):
                try:
                    conn.execute(table.delete().where(table.c.task_id == task_id))
                except Exception:  # noqa: BLE001 - a missing child table is not fatal
                    pass
            conn.execute(tasks.delete().where(tasks.c.id == task_id))
        return task

    #: Lanes that carry a website origin and therefore a dns pin.
    _PINNED_LANES = frozenset({'website_only', 'joined'})

    def repin_task(self, task_id):
        """Re-resolve the task's origin and rewrite `scope_contract.dns_pins`.

        A pin is what stops the target moving mid-run, so a stale pin is a refusal to
        connect rather than a broken site -- the browser lands on the proxy's 502 and the
        user has no way to tell that from "the site is down". Re-creating the task fixes
        it but throws away its observations; this rewrites only the pin.

        Returns the new pin map so the caller can report what changed.

        Refuses when:
          * the task is not `created` -- a running task must not change target
          * the lane has no origin -- a source-only task has nothing to pin
          * the name does not resolve -- writing an empty pin would let the scope gate
            accept any address, which is worse than the stale pin it replaced
        """
        import socket
        from urllib.parse import urlsplit

        task = self.get(task_id)
        status = str(task.get('status') or '')
        if status != 'created':
            raise TaskConflict('task_not_repinnable_while_%s' % status)
        lane = str(task.get('lane_mode') or '')
        if lane not in self._PINNED_LANES:
            raise TaskConflict('task_lane_has_no_origin_%s' % (lane or 'unknown'))

        origin = str(task.get('target_origin') or '')
        host = (urlsplit(origin).hostname or '').lower()
        if not host:
            raise TaskConflict('task_origin_unparsable')

        try:
            infos = socket.getaddrinfo(host, None, socket.AF_INET)
        except OSError as error:
            raise TaskConflict('dns_resolution_failed_%s' % type(error).__name__) from None
        addresses = sorted({str(info[4][0]) for info in infos})
        if not addresses:
            raise TaskConflict('dns_resolution_empty')

        config = dict(task.get('config') or {})
        scope = dict(config.get('scope_contract') or {})
        if not scope:
            raise TaskConflict('task_has_no_scope_contract')
        previous = dict(scope.get('dns_pins') or {})
        # The pin map is keyed by the *canonical* origin, not by target_origin: the scope
        # validator compares `Object.keys(dns_pins).join(',')` against canonicalOrigin(),
        # which carries the explicit port (`https://www.kongfz.com:443`). Writing the bare
        # `https://www.kongfz.com` made every later bind fail with
        # `authorized_web_scope_dns_pins_invalid` -- a repin that broke the task it fixed.
        canonical = str(scope.get('base_origins', [origin])[0] or origin)
        scope['dns_pins'] = {canonical: addresses}
        config['scope_contract'] = scope

        with self.engine.begin() as conn:
            conn.execute(tasks.update().where(tasks.c.id == task_id).values(config=config))
        return {'task_id': task_id, 'origin': canonical,
                'previous_pins': previous, 'dns_pins': scope['dns_pins']}

    @_serialize_sqlite_task_write
    def record_browser_source(self, task_id, capture, *, _collector='desktop_dom_and_cdp_main_frame_scripts'):
        from .browser_source_analysis import analyze_capture
        from .production_web_mode import scope_path_is_excluded
        task = self.get(task_id)
        require_website_lane(task)
        scope_contract = _authorized_browser_source_scope(task)
        try:
            payload = analyze_capture(capture, task['target_origin'], collector=_collector)
        except ValueError as error:
            raise TaskError(str(error)) from None
        if scope_contract and scope_path_is_excluded(
                payload['page_path'], scope_contract.excluded_path_prefixes):
            raise TaskError('source_page_path_excluded_by_scope')
        if scope_contract:
            from .browser_source_analysis import is_browser_source_kind_path
            if any(not is_browser_source_kind_path(script['path'], script.get('source_kind')) and
                   scope_path_is_excluded(script['path'], scope_contract.excluded_path_prefixes)
                   for script in payload['scripts']):
                raise TaskError('source_script_path_excluded_by_scope')
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            # Source parsing runs outside the transaction. Recheck the exact
            # authorization context before accepting its result, without
            # rejecting unrelated task revisions such as budget reservations.
            try:
                require_website_lane(task)
                current_scope = _authorized_browser_source_scope(task)
            except TaskError:
                raise TaskConflict('browser_source_scope_changed') from None
            if task['target_origin'] != payload['origin'] or current_scope != scope_contract:
                raise TaskConflict('browser_source_scope_changed')
            prior = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id, events.c.type == 'browser_source_analysis')).scalars()
            for old in prior:
                if old['capture_id'] == payload['capture_id']:
                    if old['input_sha256'] != payload['input_sha256']:
                        raise TaskConflict('source_capture_payload_conflict')
                    return task, old, True
            if task['status'] != 'created':
                raise TaskConflict('browser_source_requires_created_task')
            self._event(conn, task, 'browser_source_analysis', payload)
            return task, payload, False

    def record_probe_evidence(self, task_id, track, half, observation):
        """Record one half of one finding track.

        The two tracks each need a white-box and a black-box half, and the black-box half is
        whatever actually ran: an isolated reproduction for the code-risk track, a driven page
        for the exploitability track. Storing it as an event keeps the ledger append-only, so a
        later run adds a reading instead of overwriting an earlier one.

        `observation` is stored as given. This method does not decide whether it counts -- the
        report projection does that, from the same rules the UI shows.
        """
        if track not in ('code_risk', 'site_exploitability'):
            raise TaskError('invalid_finding_track')
        if half not in ('white_box', 'black_box'):
            raise TaskError('invalid_track_half')
        if not isinstance(observation, dict) or not observation:
            raise TaskError('invalid_probe_observation')
        payload = {'track': track, 'half': half, 'observation': observation,
                   'classification': 'client_observation_not_vulnerability_evidence'}
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            require_website_lane(task)
            self._event(conn, task, 'finding_track_evidence', payload)
            return task, payload

    def _record_container_browser_source(self, task_id, capture):
        """Internal client observation seam; no container authenticity is implied.

        It is not exposed by the task API. A future host must establish its own
        task, scope and source provenance before invoking this method.
        """
        return self.record_browser_source(task_id, capture, _collector='container_cdp_dom_and_network_partial')

    @_serialize_sqlite_task_write
    def _record_container_capture_bundle(self, task_id, value):
        """Atomically append source and network client observations, not an authenticity proof."""
        from .browser_source_analysis import analyze_capture, is_browser_source_kind_path
        from .container_browser_capture import prepare_container_capture
        from .production_web_mode import scope_path_is_excluded

        task = self.get(task_id)
        require_website_lane(task)
        scope = _authorized_browser_source_scope(task)
        if scope is None:
            raise TaskError('container_capture_requires_authorized_scope')
        try:
            capture, observations = prepare_container_capture(task, value)
            batch_id, observations = self._validate_browser_observations(capture['capture_id'], observations)
            payload = analyze_capture(capture, task['target_origin'], collector='container_cdp_dom_and_network_partial')
        except ValueError as error:
            raise TaskError(str(error)) from None
        if scope_path_is_excluded(payload['page_path'], scope.excluded_path_prefixes):
            raise TaskError('source_page_path_excluded_by_scope')
        if any(not is_browser_source_kind_path(item['path'], item.get('source_kind')) and
               scope_path_is_excluded(item['path'], scope.excluded_path_prefixes) for item in payload['scripts']):
            raise TaskError('source_script_path_excluded_by_scope')
        if any(scope_path_is_excluded(item['path'], scope.excluded_path_prefixes) for item in observations):
            raise TaskError('container_observation_outside_authorized_scope')
        batch = {'batch_id': batch_id, 'source': 'container_cdp_fixture_observation',
            'classification': 'client_observation_not_vulnerability_evidence', 'observations': observations}
        with self.engine.begin() as conn:
            current = self._task(conn, task_id)
            try:
                require_website_lane(current)
                current_scope = _authorized_browser_source_scope(current)
            except TaskError:
                raise TaskConflict('browser_source_scope_changed') from None
            if current['target_origin'] != task['target_origin'] or current_scope != scope:
                raise TaskConflict('browser_source_scope_changed')
            if current['status'] != 'created':
                raise TaskConflict('browser_source_requires_created_task')
            source_rows = conn.execute(select(events.c.payload).where(events.c.task_id == task_id,
                events.c.type == 'browser_source_analysis')).scalars()
            old_source = next((row for row in source_rows if row.get('capture_id') == capture['capture_id']), None)
            batch_rows = conn.execute(select(events.c.payload).where(events.c.task_id == task_id,
                events.c.type == 'browser_observation_batch')).scalars()
            old_batch = next((row for row in batch_rows if row.get('batch_id') == batch_id), None)
            if old_source is not None or old_batch is not None:
                if (old_source is None or old_batch is None or old_source.get('input_sha256') != payload['input_sha256'] or
                        old_batch != batch):
                    raise TaskConflict('container_capture_payload_conflict')
                return current, old_source, True
            self._event(conn, current, 'browser_source_analysis', payload)
            self._event(conn, current, 'browser_observation_batch', batch)
            return current, payload, False

    @_serialize_sqlite_task_write
    def record_session_import(self, task_id, audit):
        """Store the abstract auth projection for a task — never a cookie.

        The session itself lives in the task's browser partition. This records
        only what may be reasoned about and reported: the mode, the origin, how
        many cookies applied, and the naming-heuristic auth class.
        """
        safe = validate_session_audit(audit)
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            # A finished task must not have its session class rewritten
            # afterwards: that would be historical revisionism.  A task that is
            # still running may legitimately be re-authenticated.
            if task['status'] in {'completed', 'partial', 'failed', 'cancelled'}:
                raise TaskConflict('session_import_requires_active_task')
            # Deduplicate against the *latest* observation only.  Comparing against
            # every historical payload silently swallows a transition back to a state
            # seen earlier: log in, log out, and the newest event would still say
            # "authenticated", so the report would claim a session the user no longer
            # has.  Repeating the same read is still a no-op.
            prior = conn.execute(
                select(events.c.payload)
                .where(events.c.task_id == task_id, events.c.type == SESSION_IMPORT_EVENT)
                .order_by(events.c.sequence.desc()).limit(1)).scalars().first()
            if prior == safe:
                return task, prior, True
            self._event(conn, task, SESSION_IMPORT_EVENT, safe)
            return task, safe, False

    def latest_session_import(self, task_id):
        """Most recent recorded session projection for a task, or ``None``.

        Used to give the model an accurate auth axis instead of a guess: no row
        means "not observed", which is not the same as "anonymous".
        """
        with self.engine.connect() as conn:
            row = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id,
                events.c.type == SESSION_IMPORT_EVENT).order_by(
                events.c.sequence.desc()).limit(1)).scalar()
        return dict(row) if isinstance(row, dict) else None

    @_serialize_sqlite_task_write
    def record_repository_source(self, task_id, selection_id, files, *, source_authorization=None,
                                 repository_root_binding_sha256=None):
        """Record bounded static evidence for a task without storing source text."""
        from .repository_whitebox import analyze_selection, validate_selection
        from .repository_route_analysis import analyze_route_inventory, public_route_inventory
        task = self.get(task_id)
        if task_lane_mode(task) not in {'source_only', 'joined'}:
            raise TaskError('repository_source_requires_source_or_joined_lane')
        if task['status'] != 'created':
            raise TaskConflict('repository_source_requires_created_task')
        try:
            binding, selected = validate_selection(task_id, selection_id, files)
        except ValueError as error:
            raise TaskError(str(error)) from None
        if (repository_root_binding_sha256 is not None and
                (not isinstance(repository_root_binding_sha256, str) or
                 re.fullmatch(r'[0-9a-f]{64}', repository_root_binding_sha256) is None)):
            raise TaskError('invalid_repository_root_binding')
        if (not isinstance(source_authorization, dict) or
                set(source_authorization) != {'authorization_id', 'confirmed', 'confirmation_surface'} or
                source_authorization.get('confirmed') is not True or
                source_authorization.get('confirmation_surface') != 'native_main_dialog'):
            raise TaskError('repository_source_authorization_required')
        try:
            authorization_id = str(uuid.UUID(source_authorization['authorization_id']))
            if authorization_id != source_authorization['authorization_id']:
                raise ValueError
        except (TypeError, ValueError, AttributeError):
            raise TaskError('invalid_repository_source_authorization') from None
        with self.engine.begin() as conn:
            prior = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id, events.c.type == 'repository_source_analysis')).scalars()
            for old in prior:
                if old['binding']['selection_id'] == selection_id:
                    if old['binding']['selection_sha256'] != binding['selection_sha256']:
                        raise TaskConflict('repository_selection_payload_conflict')
                    if old.get('source_authorization', {}).get('authorization_id') != authorization_id:
                        raise TaskConflict('repository_selection_authorization_conflict')
                    old_root = old.get('source_authorization', {}).get('repository_root_binding_sha256')
                    if old_root != repository_root_binding_sha256:
                        raise TaskConflict('repository_selection_root_binding_conflict')
                    public_old = dict(old)
                    if isinstance(old.get('route_inventory'), dict):
                        public_old['route_inventory'] = public_route_inventory(old['route_inventory'])
                    return task, public_old, True
        result = analyze_selection(task_id, selection_id, files)
        try:
            route_inventory = analyze_route_inventory(task_id, binding, selected)
        except (RecursionError, TypeError, ValueError, KeyError, UnicodeError):
            route_inventory = None
        if isinstance(route_inventory, dict):
            result['route_inventory'] = route_inventory
        result['source_authorization'] = {
            'schema': ('bba-repository-source-authorization-v2' if
                repository_root_binding_sha256 is not None else 'bba-repository-source-authorization-v1'),
            'authorization_id': authorization_id,
            'task_id': task_id,
            'selection_id': selection_id,
            'selection_sha256': binding['selection_sha256'],
            'file_count': len(binding['files']),
            'confirmed': True,
            'scope': 'local_static_analysis',
            'source_retention': 'transient_worker_only',
            'confirmation_surface': 'native_main_dialog',
            'attestation': 'desktop_confirmation_claim_not_cryptographic',
        }
        if repository_root_binding_sha256 is not None:
            result['source_authorization']['repository_root_binding_sha256'] = repository_root_binding_sha256
            result['source_authorization']['root_binding_basis'] = 'native_explicit_directory_selection'
        with self.engine.begin() as conn:
            current = self._task(conn, task_id)
            if task_lane_mode(current) not in {'source_only', 'joined'}:
                raise TaskConflict('repository_source_lane_changed')
            if current['status'] != 'created' or current['revision'] != task['revision']:
                raise TaskConflict('repository_source_task_changed')
            self._event(conn, current, 'repository_source_analysis', result)
            public_result = dict(result)
            if isinstance(result.get('route_inventory'), dict):
                public_result['route_inventory'] = public_route_inventory(result['route_inventory'])
            return current, public_result, False

    @_serialize_sqlite_task_write
    def record_repository_dependencies(self, task_id, selection_id, files, *, source_authorization=None,
                                       repository_root_binding_sha256=None):
        """Bind explicitly selected npm manifests/lockfiles without retaining their text."""
        from .dependency_snapshot import analyze_selection, validate_selection
        task = self.get(task_id)
        if task_lane_mode(task) not in {'source_only', 'joined'}:
            raise TaskError('repository_dependency_requires_source_or_joined_lane')
        if task['status'] != 'created':
            raise TaskConflict('repository_dependency_requires_created_task')
        try:
            binding, _selected = validate_selection(task_id, selection_id, files)
        except ValueError as error:
            raise TaskError(str(error)) from None
        if (repository_root_binding_sha256 is not None and
                (not isinstance(repository_root_binding_sha256, str) or
                 re.fullmatch(r'[0-9a-f]{64}', repository_root_binding_sha256) is None)):
            raise TaskError('invalid_repository_root_binding')
        if (not isinstance(source_authorization, dict) or
                set(source_authorization) != {'authorization_id', 'confirmed', 'confirmation_surface'} or
                source_authorization.get('confirmed') is not True or
                source_authorization.get('confirmation_surface') != 'native_main_dialog'):
            raise TaskError('repository_dependency_authorization_required')
        try:
            authorization_id = str(uuid.UUID(source_authorization['authorization_id']))
            if authorization_id != source_authorization['authorization_id']:
                raise ValueError
        except (TypeError, ValueError, AttributeError):
            raise TaskError('invalid_repository_dependency_authorization') from None
        with self.engine.begin() as conn:
            prior = conn.execute(select(events.c.payload).where(
                events.c.task_id == task_id, events.c.type == 'repository_dependency_analysis')).scalars()
            for old in prior:
                old_binding = old.get('binding') if isinstance(old, dict) else None
                if isinstance(old_binding, dict) and old_binding.get('selection_id') == selection_id:
                    if old_binding.get('selection_sha256') != binding['selection_sha256']:
                        raise TaskConflict('repository_dependency_selection_payload_conflict')
                    old_auth = old.get('dependency_authorization')
                    old_auth_id = old_auth.get('authorization_id') if isinstance(old_auth, dict) else None
                    if old_auth_id != authorization_id:
                        raise TaskConflict('repository_dependency_selection_authorization_conflict')
                    old_root = old_auth.get('repository_root_binding_sha256') if isinstance(old_auth, dict) else None
                    if old_root != repository_root_binding_sha256:
                        raise TaskConflict('repository_dependency_selection_root_binding_conflict')
                    return task, old, True
        try:
            result = analyze_selection(task_id, selection_id, files)
        except (OSError, TypeError, ValueError, RecursionError, UnicodeError):
            raise TaskError('repository_dependency_analysis_unavailable') from None
        result['dependency_authorization'] = {
            'schema': ('bba-repository-dependency-authorization-v2' if
                repository_root_binding_sha256 is not None else 'bba-repository-dependency-authorization-v1'),
            'authorization_id': authorization_id,
            'task_id': task_id,
            'selection_id': selection_id,
            'selection_sha256': binding['selection_sha256'],
            'file_count': len(binding['files']),
            'confirmed': True,
            'scope': 'local_dependency_metadata_analysis',
            'source_retention': 'transient_worker_only',
            'confirmation_surface': 'native_main_dialog',
            'attestation': 'desktop_confirmation_claim_not_cryptographic',
        }
        if repository_root_binding_sha256 is not None:
            result['dependency_authorization']['repository_root_binding_sha256'] = repository_root_binding_sha256
            result['dependency_authorization']['root_binding_basis'] = 'native_explicit_directory_selection'
        with self.engine.begin() as conn:
            current = self._task(conn, task_id)
            if task_lane_mode(current) not in {'source_only', 'joined'}:
                raise TaskConflict('repository_dependency_lane_changed')
            if current['status'] != 'created' or current['revision'] != task['revision']:
                raise TaskConflict('repository_dependency_task_changed')
            self._event(conn, current, 'repository_dependency_analysis', result)
            return current, result, False

    @_serialize_sqlite_task_write
    def record_joined_build_deployment_attestation(self, task_id, attestation):
        """Persist only an operator-trusted signature bound to the current joined snapshot."""
        from .joined_evidence_binding import ATTESTATION_EVENT, verify_attestation
        from .repository_evidence_projection import project_repository_evidence
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            if task_lane_mode(task) != 'joined':
                raise TaskError('joined_attestation_requires_joined_lane')
            if task['status'] != 'created':
                raise TaskConflict('joined_attestation_requires_created_task')
            rows = [dict(row) for row in conn.execute(select(events).where(
                events.c.task_id == task_id, events.c.sequence <= task['revision'])
                .order_by(events.c.sequence)).mappings()]
            repository = project_repository_evidence(task, rows)
            if repository.get('state') != 'static_candidates':
                raise TaskError('joined_attestation_requires_current_source_snapshot')
            from .dependency_snapshot import project_dependency_evidence
            dependency = project_dependency_evidence(task, rows,
                window_complete=task['revision'] <= MAX_TASK_EVENT_WINDOW)
            dependency_rows = [row for row in rows if row.get('type') == 'repository_dependency_analysis']
            dependency_observed = bool(dependency_rows)
            dependency_binding = dependency.get('repository_root_binding', {})
            source_binding = repository.get('repository_root_binding', {})
            if dependency_observed:
                if dependency.get('state') not in {'resolved_lockfile_inventory', 'partial_lockfile_inventory'}:
                    raise TaskError('joined_attestation_requires_current_dependency_snapshot')
                if (source_binding.get('state') != 'native_explicit_directory_selection_asserted' or
                        dependency_binding.get('state') != 'native_explicit_directory_selection_asserted'):
                    raise TaskError('joined_attestation_requires_native_root_binding')
                if source_binding.get('sha256') != dependency_binding.get('sha256'):
                    raise TaskError('joined_attestation_repository_root_binding_mismatch')
            verification = verify_attestation(attestation, task_id=task_id,
                selection_sha256=repository.get('selection_sha256'),
                target_origin=task.get('target_origin'),
                dependency_selection_sha256=(dependency.get('selection_sha256') if dependency_observed else None),
                repository_root_binding_sha256=(source_binding.get('sha256') if dependency_observed else None))
            if verification.get('state') != 'verified':
                reason = verification.get('reason')
                if reason == 'trust_store_unconfigured':
                    raise TaskError('joined_attestation_trust_store_unconfigured')
                if reason in {'trust_store_invalid', 'signature_verifier_unavailable'}:
                    raise TaskError('joined_attestation_verifier_unavailable')
                raise TaskError('joined_attestation_' + (reason or 'invalid'))
            attestation_id = attestation['attestation_id']
            prior = conn.execute(select(events.c.payload).where(events.c.task_id == task_id,
                events.c.type == ATTESTATION_EVENT)).scalars().all()
            for old in prior:
                if isinstance(old, dict) and old.get('attestation_id') == attestation_id:
                    if old.get('signature') == attestation.get('signature'):
                        return task, True, verification
                    raise TaskConflict('joined_attestation_id_conflict')
            self._event(conn, task, ATTESTATION_EVENT, dict(attestation))
            return task, False, verification

    @_serialize_sqlite_task_write
    def record_joined_route_dispatch_attestation(self, task_id, attestation):
        """Record a trusted tracer receipt for one exact loopback fixture observation."""
        from .joined_evidence_binding import project_joined_evidence_binding
        from .joined_route_dispatch import ROUTE_DISPATCH_EVENT, verify_route_dispatch_attestation
        from .repository_evidence_projection import project_repository_evidence
        from .repository_route_analysis import validate_route_inventory_receipt

        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            if task_lane_mode(task) != 'joined':
                raise TaskError('joined_route_dispatch_requires_joined_lane')
            if task['status'] != 'created':
                raise TaskConflict('joined_route_dispatch_requires_created_task')
            rows = [dict(row) for row in conn.execute(select(events).where(
                events.c.task_id == task_id, events.c.sequence <= task['revision'])
                .order_by(events.c.sequence)).mappings()]
            repository = project_repository_evidence(task, rows)
            if repository.get('state') != 'static_candidates':
                raise TaskError('joined_route_dispatch_requires_current_source_snapshot')
            from .dependency_snapshot import project_dependency_evidence
            dependency = project_dependency_evidence(task, rows,
                window_complete=task['revision'] <= MAX_TASK_EVENT_WINDOW)
            joined = project_joined_evidence_binding(task, rows, repository,
                dependency_evidence=dependency)
            if (joined.get('attestation', {}).get('state') != 'verified' or
                    joined.get('deployment', {}).get('state') != 'attested'):
                raise TaskError('joined_route_dispatch_requires_verified_deployment')
            source_rows = [row for row in rows if row.get('type') == 'repository_source_analysis' and
                row.get('sequence') == repository.get('source_event_sequence')]
            if len(source_rows) != 1 or not isinstance(source_rows[0].get('payload'), dict):
                raise TaskError('joined_route_dispatch_source_event_incomplete')
            route_inventory = source_rows[0]['payload'].get('route_inventory')
            if not validate_route_inventory_receipt(route_inventory, task_id=task_id,
                    selection_sha256=repository.get('selection_sha256')):
                raise TaskError('joined_route_dispatch_route_inventory_unavailable')
            if not any(route.get('state') == 'static_candidate' and
                    route.get('registration_state') == 'direct_fastapi_app_decorator'
                    for route in route_inventory.get('routes', [])):
                raise TaskError('joined_route_dispatch_no_direct_route_candidate')
            if not isinstance(attestation, dict):
                raise TaskError('joined_route_dispatch_invalid_shape')
            observation_id = attestation.get('observation_id')
            matching_observations = []
            for row in rows:
                payload = row.get('payload')
                if row.get('type') != 'browser_observation_batch' or not isinstance(payload, dict):
                    continue
                observation_source = payload.get('source')
                if observation_source not in {'desktop_chromium_user_session',
                        'isolated_playwright_chromium',
                        DISPOSABLE_TESTCLIENT_OBSERVATION_SOURCE}:
                    continue
                if (observation_source == DISPOSABLE_TESTCLIENT_OBSERVATION_SOURCE and
                        not _disposable_testclient_observations_enabled()):
                    continue
                for observation in payload.get('observations', []):
                    if isinstance(observation, dict) and observation.get('observation_id') == observation_id:
                        matching_observations.append((observation, row.get('created_at'), observation_source))
            if len(matching_observations) != 1:
                raise TaskError('joined_route_dispatch_observation_not_unique')
            observation, observation_recorded_at, _observation_source = matching_observations[0]
            verification = verify_route_dispatch_attestation(attestation, task_id=task_id,
                selection_sha256=repository.get('selection_sha256'), route_inventory=route_inventory,
                deployment_attestation_sha256=joined.get('attestation', {}).get('sha256'),
                deployment_instance_sha256=joined.get('deployment', {}).get('instance_sha256'),
                target_origin=task.get('target_origin'), observation=observation,
                event_recorded_at=time.time(), observation_recorded_at=observation_recorded_at)
            if verification.get('state') != 'verified':
                reason = verification.get('reason')
                if reason == 'trust_store_unconfigured':
                    raise TaskError('joined_route_dispatch_trust_store_unconfigured')
                if reason in {'trust_store_invalid', 'signature_verifier_unavailable'}:
                    raise TaskError('joined_route_dispatch_verifier_unavailable')
                raise TaskError('joined_route_dispatch_' + (reason or 'invalid'))
            prior = conn.execute(select(events.c.payload).where(events.c.task_id == task_id,
                events.c.type == ROUTE_DISPATCH_EVENT)).scalars().all()
            for old in prior:
                if not isinstance(old, dict):
                    continue
                if old.get('attestation_id') == attestation.get('attestation_id'):
                    if old.get('signature') == attestation.get('signature'):
                        return task, True, verification
                    raise TaskConflict('joined_route_dispatch_attestation_id_conflict')
                if old.get('observation_id') == observation_id:
                    raise TaskConflict('joined_route_dispatch_observation_already_bound')
            self._event(conn, task, ROUTE_DISPATCH_EVENT, dict(attestation))
            return task, False, verification

    @_serialize_sqlite_task_write
    def begin_deepseek_chat(self, task_id, request):
        """Bind a text-only DeepSeek request to one quiescent local task.

        Only bounded digests and counts are persisted; chat text never enters
        the task event log. A repeated turn id is not automatically forwarded.
        """
        required = {'task_id', 'turn_id', 'request_sha256', 'task_context_sha256',
                    'model', 'message_count', 'request_chars'}
        sha = re.compile(r'[0-9a-f]{64}')
        if (not isinstance(request, dict) or set(request) != required or
                request.get('task_id') != task_id or
                not isinstance(request.get('turn_id'), str) or
                not sha.fullmatch(request.get('request_sha256', '')) or
                not sha.fullmatch(request.get('task_context_sha256', '')) or
                request.get('model') != 'DeepSeek-V4-Flash-0731' or
                type(request.get('message_count')) is not int or not 1 <= request['message_count'] <= 512 or
                type(request.get('request_chars')) is not int or not 1 <= request['request_chars'] <= 4000000):
            raise TaskError('invalid_deepseek_chat_request_receipt')
        try:
            if str(uuid.UUID(request['turn_id'])) != request['turn_id']:
                raise ValueError
        except (TypeError, ValueError):
            raise TaskError('invalid_chat_turn_id') from None
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            # Text-only DeepSeek chat is safe for terminal task summaries too:
            # it has no tools or execution authority. Active worker states stay
            # excluded so the model sees a stable task snapshot.
            if task['status'] not in {'created', 'paused', 'waiting_input',
                    'partial', 'failed', 'cancelled', 'completed'}:
                raise TaskConflict('deepseek_chat_requires_quiescent_task')
            rows = conn.execute(select(events.c.type, events.c.payload).where(
                events.c.task_id == task_id,
                events.c.type.in_({'deepseek_chat_requested', 'deepseek_chat_completed', 'deepseek_chat_failed'}))
                .order_by(events.c.sequence)).all()
            for kind, payload in rows:
                if payload.get('turn_id') == request['turn_id']:
                    if (payload.get('request_sha256') != request['request_sha256'] or
                            payload.get('task_context_sha256') not in {None, request['task_context_sha256']}):
                        raise TaskConflict('deepseek_turn_id_payload_conflict')
                    raise TaskConflict('deepseek_turn_already_seen_no_automatic_retry')
            self._event(conn, task, 'deepseek_chat_requested', dict(request))
            return task

    @_serialize_sqlite_task_write
    def complete_deepseek_chat(self, task_id, receipt):
        required = {'kind', 'task_id', 'turn_id', 'request_sha256', 'task_context_sha256',
                    'response_sha256', 'provider', 'model', 'response_id', 'finish_reason',
                    'message_count', 'response_chars', 'tools_offered', 'tool_calls_received',
                    'execution_authority', 'finding_authority'}
        sha = re.compile(r'[0-9a-f]{64}')
        if (not isinstance(receipt, dict) or set(receipt) != required or
                receipt.get('kind') != 'deepseek_chat_receipt' or receipt.get('task_id') != task_id or
                not isinstance(receipt.get('turn_id'), str) or
                any(not sha.fullmatch(receipt.get(field, '')) for field in
                    ('request_sha256', 'task_context_sha256', 'response_sha256')) or
                receipt.get('provider') not in {'loopback_8861', 'public_gateway'} or
                receipt.get('model') != 'DeepSeek-V4-Flash-0731' or
                not isinstance(receipt.get('response_id'), str) or not 1 <= len(receipt['response_id']) <= 256 or
                not isinstance(receipt.get('finish_reason'), str) or len(receipt['finish_reason']) > 32 or
                type(receipt.get('message_count')) is not int or not 1 <= receipt['message_count'] <= 512 or
                type(receipt.get('response_chars')) is not int or not 1 <= receipt['response_chars'] <= 1000000 or
                receipt.get('tools_offered') is not False or receipt.get('tool_calls_received') is not False or
                receipt.get('execution_authority') is not False or receipt.get('finding_authority') is not False):
            raise TaskError('invalid_deepseek_chat_receipt')
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            rows = conn.execute(select(events.c.type, events.c.payload).where(
                events.c.task_id == task_id,
                events.c.type.in_({'deepseek_chat_requested', 'deepseek_chat_completed', 'deepseek_chat_failed'}))
                .order_by(events.c.sequence)).all()
            requests = [payload for kind, payload in rows
                        if kind == 'deepseek_chat_requested' and payload.get('turn_id') == receipt['turn_id']]
            terminal = [payload for kind, payload in rows
                        if kind in {'deepseek_chat_completed', 'deepseek_chat_failed'} and
                        payload.get('turn_id') == receipt['turn_id']]
            if len(requests) != 1 or terminal:
                raise TaskConflict('deepseek_chat_request_missing_or_terminal')
            request = requests[0]
            if (request.get('request_sha256') != receipt['request_sha256'] or
                    request.get('task_context_sha256') != receipt['task_context_sha256'] or
                    request.get('message_count') != receipt['message_count']):
                raise TaskError('deepseek_chat_receipt_binding_mismatch')
            self._event(conn, task, 'deepseek_chat_completed', dict(receipt))
            return task

    @_serialize_sqlite_task_write
    def fail_deepseek_chat(self, task_id, turn_id, request_sha256, error_class,
                           *, failure_metadata=None):
        allowed = {'deepseek_http_error', 'deepseek_unavailable', 'deepseek_response_too_large',
                   'deepseek_response_invalid', 'deepseek_plan_response_invalid', 'deepseek_model_identity_mismatch',
                   'deepseek_tool_output_rejected', 'deepseek_provider_configuration_invalid',
                   'deepseek_provider_credential_unavailable'}
        if (not isinstance(turn_id, str) or not re.fullmatch(r'[0-9a-f-]{36}', turn_id) or
                not re.fullmatch(r'[0-9a-f]{64}', request_sha256 or '') or
                not isinstance(error_class, str) or error_class not in allowed):
            raise TaskError('invalid_deepseek_chat_failure')
        safe_failure = _validated_deepseek_failure_metadata(failure_metadata)
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            rows = conn.execute(select(events.c.type, events.c.payload).where(
                events.c.task_id == task_id,
                events.c.type.in_({'deepseek_chat_requested', 'deepseek_chat_completed', 'deepseek_chat_failed'}))
                .order_by(events.c.sequence)).all()
            requests = [payload for kind, payload in rows
                        if kind == 'deepseek_chat_requested' and payload.get('turn_id') == turn_id]
            terminal = [payload for kind, payload in rows
                        if kind in {'deepseek_chat_completed', 'deepseek_chat_failed'} and
                        payload.get('turn_id') == turn_id]
            if (len(requests) != 1 or terminal or
                    requests[0].get('request_sha256') != request_sha256):
                raise TaskConflict('deepseek_chat_request_missing_or_terminal')
            payload = {
                'task_id': task_id, 'turn_id': turn_id, 'request_sha256': request_sha256,
                'error_class': error_class,
            }
            if safe_failure is not None:
                payload['failure_metadata'] = safe_failure
            self._event(conn, task, 'deepseek_chat_failed', payload)
            return task

    @_serialize_sqlite_task_write
    def begin_deepseek_agent_plan(self, task_id, request):
        required = {'task_id', 'turn_id', 'request_sha256', 'task_context_sha256',
                    'model', 'message_count', 'request_chars'}
        sha = re.compile(r'[0-9a-f]{64}')
        if (not isinstance(request, dict) or set(request) != required or
                request.get('task_id') != task_id or
                not re.fullmatch(r'[0-9a-f-]{36}', request.get('turn_id', '')) or
                any(not sha.fullmatch(request.get(key, '')) for key in
                    ('request_sha256', 'task_context_sha256')) or
                request.get('model') != 'DeepSeek-V4-Flash-0731' or
                type(request.get('message_count')) is not int or not 1 <= request['message_count'] <= 512 or
                type(request.get('request_chars')) is not int or not 1 <= request['request_chars'] <= 4000000):
            raise TaskError('invalid_deepseek_agent_plan_request')
        try:
            if str(uuid.UUID(request['turn_id'])) != request['turn_id']:
                raise ValueError
        except (TypeError, ValueError):
            raise TaskError('invalid_chat_turn_id') from None
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            if task['status'] not in {'created', 'paused', 'waiting_input'}:
                raise TaskConflict('deepseek_plan_requires_quiescent_task')
            rows = conn.execute(select(events.c.type, events.c.payload).where(
                events.c.task_id == task_id,
                events.c.type.in_({'deepseek_agent_plan_requested', 'deepseek_agent_plan_completed', 'deepseek_agent_plan_failed'}))
                .order_by(events.c.sequence)).all()
            if any(payload.get('turn_id') == request['turn_id'] for _, payload in rows):
                raise TaskConflict('deepseek_plan_turn_already_seen_no_automatic_retry')
            self._event(conn, task, 'deepseek_agent_plan_requested', dict(request))
            return task

    @_serialize_sqlite_task_write
    def complete_deepseek_agent_plan(self, task_id, receipt):
        required = {'kind', 'task_id', 'turn_id', 'request_sha256', 'task_context_sha256',
                    'plan_sha256', 'model_output_sha256', 'provider', 'model', 'response_id',
                    'finish_reason', 'message_count', 'output_chars', 'decision', 'tool_name',
                    'tool_arguments', 'plan_resolution', 'execution_authority', 'finding_authority'}
        hashes = ('request_sha256', 'task_context_sha256', 'plan_sha256', 'model_output_sha256')
        sha = re.compile(r'[0-9a-f]{64}')
        valid_decision = isinstance(receipt, dict) and receipt.get('decision') in {'call_tool', 'ask', 'answer'}
        valid_tool = (isinstance(receipt, dict) and
                      ((receipt.get('decision') == 'call_tool' and receipt.get('tool_name') in DEEPSEEK_AGENT_TOOLS) or
                       (receipt.get('decision') != 'call_tool' and receipt.get('tool_name') is None)))
        arguments = receipt.get('tool_arguments') if isinstance(receipt, dict) else None
        valid_arguments = isinstance(arguments, dict)
        valid_resolution = (isinstance(receipt, dict) and receipt.get('plan_resolution') in {
            'model_output_accepted', 'static_flow_no_available_observation'})
        if (valid_resolution and receipt.get('plan_resolution') == 'static_flow_no_available_observation'):
            valid_resolution = (receipt.get('decision') == 'answer' and receipt.get('tool_name') is None and
                arguments == {})
        if valid_arguments and receipt.get('decision') == 'call_tool' and receipt.get('tool_name') == 'navigate_safe_link':
            valid_arguments = (set(arguments) == {'capture_id', 'link_id'} and
                isinstance(arguments.get('capture_id'), str) and
                isinstance(arguments.get('link_id'), str) and
                re.fullmatch(r'link_[1-9][0-9]{0,3}', arguments['link_id']) is not None)
            if valid_arguments:
                try:
                    valid_arguments = str(uuid.UUID(arguments['capture_id'])) == arguments['capture_id']
                except (TypeError, ValueError, AttributeError):
                    valid_arguments = False
        elif valid_arguments and receipt.get('decision') == 'call_tool' and receipt.get('tool_name') == 'query_source_candidates':
            valid_arguments = (set(arguments) == {'selection_sha256', 'offset', 'limit'} and
                isinstance(arguments.get('selection_sha256'), str) and
                sha.fullmatch(arguments['selection_sha256']) is not None and
                type(arguments.get('offset')) is int and 32 <= arguments['offset'] <= 192 and
                arguments['offset'] % 8 == 0 and type(arguments.get('limit')) is int and
                arguments['limit'] == 8)
        elif valid_arguments:
            valid_arguments = arguments == {}
        if (not isinstance(receipt, dict) or set(receipt) != required or
                receipt.get('kind') != 'deepseek_agent_plan_receipt' or receipt.get('task_id') != task_id or
                not re.fullmatch(r'[0-9a-f-]{36}', receipt.get('turn_id', '')) or
                any(not sha.fullmatch(receipt.get(key, '')) for key in hashes) or
                receipt.get('provider') not in {'loopback_8861', 'public_gateway'} or receipt.get('model') != 'DeepSeek-V4-Flash-0731' or
                not isinstance(receipt.get('response_id'), str) or not 1 <= len(receipt['response_id']) <= 256 or
                not isinstance(receipt.get('finish_reason'), str) or len(receipt['finish_reason']) > 32 or
                type(receipt.get('message_count')) is not int or not 1 <= receipt['message_count'] <= 512 or
                type(receipt.get('output_chars')) is not int or not 1 <= receipt['output_chars'] <= 1000000 or
                not valid_decision or not valid_tool or not valid_arguments or not valid_resolution or
                receipt.get('execution_authority') is not False or receipt.get('finding_authority') is not False):
            raise TaskError('invalid_deepseek_agent_plan_receipt')
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            rows = conn.execute(select(events.c.type, events.c.payload).where(
                events.c.task_id == task_id,
                events.c.type.in_({'deepseek_agent_plan_requested', 'deepseek_agent_plan_completed',
                    'deepseek_agent_plan_failed', 'browser_source_analysis'}))
                .order_by(events.c.sequence)).all()
            requests = [payload for kind, payload in rows
                        if kind == 'deepseek_agent_plan_requested' and payload.get('turn_id') == receipt['turn_id']]
            terminal = [payload for kind, payload in rows
                        if kind in {'deepseek_agent_plan_completed', 'deepseek_agent_plan_failed'} and
                        payload.get('turn_id') == receipt['turn_id']]
            if len(requests) != 1 or terminal:
                raise TaskConflict('deepseek_plan_request_missing_or_terminal')
            request = requests[0]
            if (request.get('request_sha256') != receipt['request_sha256'] or
                    request.get('task_context_sha256') != receipt['task_context_sha256'] or
                    request.get('message_count') != receipt['message_count']):
                raise TaskError('deepseek_plan_receipt_binding_mismatch')
            if receipt['tool_name'] == 'navigate_safe_link':
                sources = [payload for kind, payload in rows if kind == 'browser_source_analysis']
                latest = sources[-1] if sources else None
                chosen = receipt['tool_arguments']
                candidates = latest.get('navigation_candidates', []) if isinstance(latest, dict) else []
                if (task['status'] != 'created' or latest is None or
                        latest.get('capture_id') != chosen['capture_id'] or
                        not any(isinstance(item, dict) and item.get('link_id') == chosen['link_id']
                            for item in candidates)):
                    raise TaskError('deepseek_plan_navigation_candidate_unavailable')
            self._event(conn, task, 'deepseek_agent_plan_completed', dict(receipt))
            return task

    @_serialize_sqlite_task_write
    def fail_deepseek_agent_plan(self, task_id, turn_id, request_sha256, error_class,
                                 *, failure_metadata=None):
        allowed = {'deepseek_http_error', 'deepseek_unavailable', 'deepseek_response_too_large',
                   'deepseek_response_invalid', 'deepseek_model_identity_mismatch',
                   'deepseek_plan_contract_rejected', 'deepseek_plan_tool_not_allowed',
                   'deepseek_plan_action_not_allowed', 'deepseek_plan_navigation_candidate_unavailable',
                   'deepseek_provider_configuration_invalid', 'deepseek_provider_credential_unavailable'}
        if (not isinstance(turn_id, str) or not re.fullmatch(r'[0-9a-f-]{36}', turn_id) or
                not re.fullmatch(r'[0-9a-f]{64}', request_sha256 or '') or
                not isinstance(error_class, str) or error_class not in allowed):
            raise TaskError('invalid_deepseek_agent_plan_failure')
        safe_failure = _validated_deepseek_failure_metadata(failure_metadata)
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            rows = conn.execute(select(events.c.type, events.c.payload).where(
                events.c.task_id == task_id,
                events.c.type.in_({'deepseek_agent_plan_requested', 'deepseek_agent_plan_completed', 'deepseek_agent_plan_failed'}))
                .order_by(events.c.sequence)).all()
            requests = [payload for kind, payload in rows
                        if kind == 'deepseek_agent_plan_requested' and payload.get('turn_id') == turn_id]
            terminal = [payload for kind, payload in rows
                        if kind in {'deepseek_agent_plan_completed', 'deepseek_agent_plan_failed'} and
                        payload.get('turn_id') == turn_id]
            if (len(requests) != 1 or terminal or requests[0].get('request_sha256') != request_sha256):
                raise TaskConflict('deepseek_plan_request_missing_or_terminal')
            payload = {
                'task_id': task_id, 'turn_id': turn_id, 'request_sha256': request_sha256,
                'error_class': error_class,
            }
            if safe_failure is not None:
                payload['failure_metadata'] = safe_failure
            self._event(conn, task, 'deepseek_agent_plan_failed', payload)
            return task

    @_serialize_sqlite_task_write
    def record_deepseek_agent_tool_result(self, task_id, turn_id, *, status,
                                          tool_name=None, capture_id=None, failure_class=None,
                                          source_capture_id=None, link_id=None,
                                          selection_sha256=None, offset=None, limit=None):
        try:
            if str(uuid.UUID(turn_id)) != turn_id:
                raise ValueError
            for value in (capture_id, source_capture_id):
                if value is not None and str(uuid.UUID(value)) != value:
                    raise ValueError
        except (TypeError, ValueError, AttributeError):
            raise TaskError('invalid_deepseek_agent_tool_receipt') from None
        if link_id is not None and (not isinstance(link_id, str) or
                re.fullmatch(r'link_[1-9][0-9]{0,3}', link_id) is None):
            raise TaskError('invalid_deepseek_agent_tool_receipt')
        if status not in {'completed', 'failed'}:
            raise TaskError('invalid_deepseek_agent_tool_receipt')
        if selection_sha256 is not None and (not isinstance(selection_sha256, str) or
                re.fullmatch(r'[0-9a-f]{64}', selection_sha256) is None):
            raise TaskError('invalid_deepseek_agent_tool_receipt')
        if offset is not None and (type(offset) is not int or not 32 <= offset <= 192 or offset % 8):
            raise TaskError('invalid_deepseek_agent_tool_receipt')
        if limit is not None and (type(limit) is not int or limit != 8):
            raise TaskError('invalid_deepseek_agent_tool_receipt')
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            rows = conn.execute(select(events.c.type, events.c.payload).where(
                events.c.task_id == task_id,
                events.c.type.in_({'deepseek_agent_plan_completed', 'deepseek_agent_tool_completed',
                                   'deepseek_agent_tool_failed', 'browser_source_analysis',
                                   'browser_observation_batch', 'task_control', 'abstract_plan',
                                   'abstract_feedback_plan', 'action_observed','oracle_report',
                                   'active_probe_summary',
                                   'matched_suite_preflight_rebound',
                                   'sql_feedback_candidate_selected','sql_feedback_preflight_rebound'}))
                .order_by(events.c.sequence)).all()
            plans = [payload for kind, payload in rows
                     if kind == 'deepseek_agent_plan_completed' and payload.get('turn_id') == turn_id]
            if len(plans) != 1 or plans[0].get('decision') != 'call_tool':
                raise TaskConflict('deepseek_agent_tool_requires_bound_plan')
            planned_tool = plans[0].get('tool_name')
            tool_name = tool_name or planned_tool
            if tool_name not in DEEPSEEK_AGENT_TOOLS or tool_name != planned_tool:
                raise TaskConflict('deepseek_agent_tool_plan_mismatch')
            lane = task_lane_mode(task)
            if ((lane == 'source_only' and tool_name != 'query_source_candidates') or
                    (lane == 'website_only' and tool_name == 'query_source_candidates')):
                raise TaskConflict('deepseek_agent_tool_lane_mismatch')
            planned_arguments = plans[0].get('tool_arguments', {})
            candidate_arguments = {'selection_sha256': selection_sha256, 'offset': offset, 'limit': limit}
            if tool_name == 'query_source_candidates':
                if candidate_arguments != planned_arguments:
                    raise TaskError('invalid_deepseek_agent_tool_receipt')
            elif any(value is not None for value in candidate_arguments.values()):
                raise TaskError('invalid_deepseek_agent_tool_receipt')
            if status == 'completed':
                if failure_class is not None:
                    raise TaskError('invalid_deepseek_agent_tool_receipt')
                if tool_name == 'analyze_current_page' and capture_id is None:
                    raise TaskError('invalid_deepseek_agent_tool_receipt')
                if tool_name == 'inspect_http_history' and capture_id is not None:
                    raise TaskError('invalid_deepseek_agent_tool_receipt')
                if tool_name == 'query_source_candidates' and (
                        capture_id is not None or source_capture_id is not None or link_id is not None or
                        task['status'] != 'created'):
                    raise TaskError('invalid_deepseek_agent_tool_receipt')
                if tool_name == 'navigate_safe_link':
                    if (capture_id is None or source_capture_id != planned_arguments.get('capture_id') or
                            link_id != planned_arguments.get('link_id')):
                        raise TaskError('invalid_deepseek_agent_tool_receipt')
                elif tool_name == 'run_authorized_preflight':
                    if capture_id is None or source_capture_id is not None or link_id is not None:
                        raise TaskError('invalid_deepseek_agent_tool_receipt')
                    source_rows = [value for kind, value in rows
                                   if kind == 'browser_source_analysis' and value.get('capture_id') == capture_id]
                    starts = [value for kind, value in rows
                              if kind == 'task_control' and value.get('operation') == 'start']
                    plans_for_execution = [value for kind, value in rows if kind == 'abstract_plan']
                    oracle_reports=[value for kind,value in rows if kind=='oracle_report']
                    active_probe_summaries=[value for kind,value in rows
                        if kind=='active_probe_summary']
                    feedback_plan_bodies=[_abstract_receipt_event_body(value) for kind,value in rows
                        if kind=='abstract_feedback_plan']
                    sql_rebounds=[value for kind,value in rows
                        if kind=='sql_feedback_preflight_rebound']
                    sql_candidates=[value for kind,value in rows
                        if kind=='sql_feedback_candidate_selected']
                    oracle_status=(oracle_reports[-1].get('status') if oracle_reports else 'not_evaluated')
                    if (task['status'] not in {'partial', 'waiting_input','completed'} or len(source_rows) != 1 or
                            len(starts) != 1 or not plans_for_execution):
                        raise TaskError('deepseek_agent_preflight_receipt_incomplete')
                    matched_control_receipt=(bool(oracle_reports) and
                        oracle_reports[-1].get('oracle_suite_schema') in {
                            'matched_control_suite_v1','prototype_object_effect_suite_v1'} and
                        oracle_status in {'confirmed_positive','matched_negative'})
                    active_fixture_receipt=False
                    if (active_probe_summaries and not oracle_reports and
                            len(plans_for_execution)>=1):
                        # record_active_probe_summary verifies signed BrowserView
                        # actions at ingest. Recheck either the original single
                        # SQL pass or the paired fresh-reset feedback pass here.
                        from .audit_runtime_contract import digest,verify_signed
                        initial_plan=_abstract_receipt_event_body(plans_for_execution[0])
                        feedback_plan=feedback_plan_bodies[-1] if feedback_plan_bodies else None
                        if len(active_probe_summaries)==1 and feedback_plan is None:
                            summary=active_probe_summaries[0]
                            active_fixture_receipt=_active_probe_summary_allows_tool_completion(
                                summary,task_id=task_id,
                                preflight_sha256=task['config'].get('preflight_sha256'),
                                plan_sha256=digest(initial_plan))
                        elif (len(active_probe_summaries)==2 and feedback_plan is not None and
                                len(feedback_plan_bodies)==1 and len(sql_rebounds)==1 and
                                len(sql_candidates)==1):
                            current_grant=task['config'].get('preflight_receipt')
                            first,second=active_probe_summaries
                            active_fixture_receipt=(
                                _active_probe_summary_allows_tool_completion(
                                    first,task_id=task_id,
                                    preflight_sha256=first.get('preflight_sha256'),
                                    plan_sha256=digest(initial_plan)) and
                                _active_probe_summary_allows_tool_completion(
                                    second,task_id=task_id,
                                    preflight_sha256=task['config'].get('preflight_sha256'),
                                    plan_sha256=digest(feedback_plan)) and
                                first.get('plan_receipt_sha256')==digest(initial_plan) and
                                second.get('plan_receipt_sha256')==digest(feedback_plan) and
                                first.get('preflight_sha256')==sql_rebounds[0].get('parent_preflight_sha256') and
                                second.get('preflight_sha256')==sql_rebounds[0].get('successor_preflight_sha256') and
                                verify_signed(current_grant,'local_preflight') and
                                digest(current_grant['body'])==task['config'].get('preflight_sha256') and
                                sql_rebounds[0].get('feedback_plan_sha256')==digest(feedback_plan) and
                                sql_rebounds[0].get('successor_preflight_sha256')==digest(current_grant['body']) and
                                feedback_plan.get('parent_plan_sha256')==digest(initial_plan) and
                                sql_candidates[0].get('plan_receipt_sha256')==digest(initial_plan))
                    if task['status']=='completed' and not (matched_control_receipt or
                            active_fixture_receipt):
                        raise TaskError('deepseek_agent_preflight_oracle_receipt_incomplete')
                    source = source_rows[0]
                    last_plan = plans_for_execution[-1].get('plan', {})
                    last_feedback = next((value for kind, value in reversed(rows)
                        if kind == 'abstract_feedback_plan'), {})
                    action_count = sum(1 for kind, _ in rows if kind == 'action_observed')
                    feedback_receipt_hashes={value.get('_receipt_body_sha256') for kind,value in rows
                        if kind=='abstract_feedback_plan' and isinstance(value.get('_receipt_body_sha256'),str)}
                    feedback_actions_observed=sum(1 for kind,value in rows if kind=='action_observed' and
                        value.get('plan_receipt_sha256') in feedback_receipt_hashes)
                    evaluator_dispatches=sum(1 for kind,_ in rows if kind=='matched_suite_preflight_rebound')
                    oracle_status=(next((value.get('status') for kind,value in reversed(rows)
                        if kind=='oracle_report'),'not_evaluated'))
                    payload = {
                        'task_id': task_id, 'turn_id': turn_id, 'tool_name': tool_name,
                        'capture_id': capture_id, 'analysis_input_sha256': source['input_sha256'],
                        'task_status': task['status'], 'action_count': action_count,
                        'abstract_plan_action': last_plan.get('action') if isinstance(last_plan, dict) else None,
                        'feedback_action': ((last_feedback.get('plan') or {}).get('action')
                            if isinstance(last_feedback.get('plan'), dict) else None),
                        'feedback_action_changed': (last_feedback.get('action_changed')
                            if isinstance(last_feedback.get('action_changed'), bool) else None),
                        'feedback_strategy_changed': (last_feedback.get('strategy_changed')
                            if isinstance(last_feedback.get('strategy_changed'), bool) else None),
                        'model_feedback_actions_observed': feedback_actions_observed,
                        'evaluator_role_dispatches': evaluator_dispatches,
                        'independent_oracle_status': oracle_status,
                        'preflight_completion_basis': ('active_probe_fixture_summary'
                            if active_fixture_receipt else 'matched_control_oracle'
                            if matched_control_receipt else 'incomplete'),
                        'classification': 'authorized_local_preflight_not_vulnerability_evidence',
                        'execution_authority': False, 'finding_authority': False,
                    }
                elif source_capture_id is not None or link_id is not None:
                    raise TaskError('invalid_deepseek_agent_tool_receipt')
            else:
                allowed_failures = {'source_analysis_failed', 'http_history_unavailable',
                    'task_state_changed', 'browser_unavailable'}
                if tool_name == 'navigate_safe_link':
                    allowed_failures |= {'safe_navigation_candidate_stale',
                        'safe_navigation_candidate_unavailable', 'safe_navigation_target_out_of_scope',
                        'browser_navigation_failed'}
                    if source_capture_id != planned_arguments.get('capture_id') or link_id != planned_arguments.get('link_id'):
                        raise TaskError('invalid_deepseek_agent_tool_receipt')
                elif tool_name == 'query_source_candidates':
                    allowed_failures |= {'source_candidates_stale_or_unavailable'}
                    if capture_id is not None or source_capture_id is not None or link_id is not None:
                        raise TaskError('invalid_deepseek_agent_tool_receipt')
                elif source_capture_id is not None or link_id is not None:
                    raise TaskError('invalid_deepseek_agent_tool_receipt')
                if tool_name == 'run_authorized_preflight':
                    allowed_failures |= {'preflight_unavailable', 'preflight_start_rejected',
                        'preflight_outcome_unknown', 'preflight_failed'}
                if capture_id is not None or failure_class not in allowed_failures:
                    raise TaskError('invalid_deepseek_agent_tool_receipt')
            event_type = 'deepseek_agent_tool_completed' if status == 'completed' else 'deepseek_agent_tool_failed'
            if status == 'completed':
                if tool_name == 'analyze_current_page':
                    source_rows = [value for kind, value in rows
                                   if kind == 'browser_source_analysis' and value.get('capture_id') == capture_id]
                    if len(source_rows) != 1:
                        raise TaskError('deepseek_agent_tool_capture_not_found')
                    source = source_rows[0]
                    payload = {
                        'task_id': task_id, 'turn_id': turn_id, 'tool_name': tool_name,
                        'capture_id': capture_id, 'analysis_input_sha256': source['input_sha256'],
                        'classification': 'static_surfaces_not_vulnerability_evidence',
                        'execution_authority': False, 'finding_authority': False,
                    }
                elif tool_name == 'inspect_http_history':
                    history_after = max(0, task['revision'] - MAX_TASK_EVENT_WINDOW)
                    history_rows = conn.execute(select(events).where(
                        events.c.task_id == task_id,
                        events.c.sequence > history_after,
                        events.c.sequence <= task['revision'],
                    ).order_by(events.c.sequence)).mappings().all()
                    history = project_task_http_history(
                        self, task, event_rows=[dict(row) for row in history_rows])
                    if history['observation_count'] == 0:
                        raise TaskError('deepseek_agent_tool_http_history_empty')
                    payload = {
                        'task_id': task_id, 'turn_id': turn_id, 'tool_name': tool_name,
                        'history_projection_sha256': http_history_projection_receipt_sha256(history),
                        'observation_count': history['observation_count'],
                        'included_count': history['included_count'],
                        'truncated': history['truncated'],
                        'classification': 'client_http_observation_not_vulnerability_evidence',
                        'execution_authority': False, 'finding_authority': False,
                    }
                elif tool_name == 'query_source_candidates':
                    from .repository_evidence_projection import query_repository_candidate_page
                    source_rows = conn.execute(select(events).where(
                        events.c.task_id == task_id,
                        events.c.sequence <= task['revision'],
                    ).order_by(events.c.sequence)).mappings().all()
                    try:
                        page = query_repository_candidate_page(
                            task, [dict(row) for row in source_rows],
                            selection_sha256=selection_sha256, offset=offset, limit=limit)
                    except ValueError:
                        raise TaskError('source_candidates_stale_or_unavailable') from None
                    payload = {
                        'task_id': task_id, 'turn_id': turn_id, 'tool_name': tool_name,
                        **page,
                    }
                elif tool_name == 'navigate_safe_link':
                    source_capture = plans[0]['tool_arguments']['capture_id']
                    selected_link = plans[0]['tool_arguments']['link_id']
                    source_matches = [(index, value) for index, (kind, value) in enumerate(rows)
                        if kind == 'browser_source_analysis' and value.get('capture_id') == source_capture]
                    destination_matches = [(index, value) for index, (kind, value) in enumerate(rows)
                        if kind == 'browser_source_analysis' and value.get('capture_id') == capture_id]
                    if (len(source_matches) != 1 or len(destination_matches) != 1 or
                            source_matches[0][0] >= destination_matches[0][0] or
                            not any(item.get('link_id') == selected_link
                                for item in source_matches[0][1].get('navigation_candidates', [])
                                if isinstance(item, dict))):
                        raise TaskError('deepseek_agent_navigation_capture_not_found')
                    source = source_matches[0][1]
                    destination = destination_matches[0][1]
                    payload = {
                        'task_id': task_id, 'turn_id': turn_id, 'tool_name': tool_name,
                        'source_capture_id': source_capture, 'link_id': selected_link,
                        'capture_id': capture_id, 'analysis_input_sha256': destination['input_sha256'],
                        'source_input_sha256': source['input_sha256'],
                        'classification': 'same_origin_get_navigation_and_source_observation_not_vulnerability_evidence',
                        'execution_authority': False, 'finding_authority': False,
                    }
                elif tool_name == 'run_authorized_preflight':
                    # The execution-bound receipt was constructed above from
                    # its fresh source capture, start event, and abstract plan.
                    pass
                else:
                    raise TaskError('invalid_deepseek_agent_tool_receipt')
            else:
                payload = {
                    'task_id': task_id, 'turn_id': turn_id, 'tool_name': tool_name,
                    'failure_class': failure_class, 'execution_authority': False,
                    'finding_authority': False,
                }
                if tool_name == 'navigate_safe_link':
                    payload['source_capture_id'] = planned_arguments['capture_id']
                    payload['link_id'] = planned_arguments['link_id']
                if tool_name == 'query_source_candidates':
                    payload.update(candidate_arguments)
            prior = [old for kind, old in rows if kind == event_type and old.get('turn_id') == turn_id]
            if prior:
                if len(prior) == 1 and prior[0] == payload:
                    return task, True, prior[0]
                raise TaskConflict('deepseek_agent_tool_result_conflict')
            other_terminal = [kind for kind, old in rows
                              if kind in {'deepseek_agent_tool_completed', 'deepseek_agent_tool_failed'} and
                              old.get('turn_id') == turn_id]
            if other_terminal:
                raise TaskConflict('deepseek_agent_tool_result_conflict')
            self._event(conn, task, event_type, payload)
            return task, False, payload

    def browser_target_graph(self, task_id):
        from .browser_source_analysis import target_graph
        from .repository_evidence_projection import project_repository_evidence, project_repository_graph
        from .joined_evidence_binding import graph_binding_projection, project_joined_evidence_binding
        # One transaction keeps the revision and its events in the same snapshot.
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            rows = conn.execute(select(events).where(events.c.task_id == task_id,
                events.c.sequence <= task['revision']).order_by(events.c.sequence)).mappings().all()
            graph = target_graph(task, rows)
            repository = (project_repository_graph(task, rows)
                if task_lane_mode(task) in {'source_only', 'joined'} else
                {'state': 'not_observed', 'nodes': [], 'edges': []})
            if repository['state'] != 'not_observed':
                graph['nodes'].extend(repository['nodes'])
                graph['edges'].extend(repository['edges'])
                graph['repository_evidence'] = {key: value for key, value in repository.items()
                    if key not in {'nodes', 'edges', 'task_id', 'revision'}}
            repository_summary = graph.get('repository_evidence', {
                'state': 'not_observed', 'selection_sha256': None,
                'source_event_sequence': None, 'selected_file_count': None})
            from .dependency_snapshot import project_dependency_evidence
            dependency = project_dependency_evidence(task, rows,
                window_complete=task['revision'] <= MAX_TASK_EVENT_WINDOW)
            binding = project_joined_evidence_binding(task, rows, repository_summary,
                dependency_evidence=dependency)
            joined_graph = graph_binding_projection(task, binding)
            graph['nodes'].extend(joined_graph['nodes'])
            graph['edges'].extend(joined_graph['edges'])
            graph['joined_evidence_binding'] = {key: binding.get(key) for key in (
                'state', 'established_relations', 'route_to_handler', 'reason')}
            if repository.get('state') != 'not_observed' or any(
                    row.get('type') == 'joined_route_dispatch_attestation' for row in rows):
                from .joined_route_dispatch import project_route_dispatch_evidence
                repository_evidence = project_repository_evidence(task, rows)
                source_rows = [row for row in rows if row.get('type') == 'repository_source_analysis' and
                    row.get('sequence') == repository_evidence.get('source_event_sequence')]
                route_inventory = (source_rows[0].get('payload', {}).get('route_inventory')
                    if len(source_rows) == 1 and isinstance(source_rows[0].get('payload'), dict) else None)
                dispatch_evidence = project_route_dispatch_evidence(
                    task, rows, repository_evidence, binding, route_inventory)
                graph['route_dispatch_evidence'] = dispatch_evidence
                from .repository_evidence_projection import project_fixture_dispatch_candidate_associations
                fixture_scope_associations = project_fixture_dispatch_candidate_associations(
                    dispatch_evidence, repository_evidence)
                graph['fixture_dispatch_candidate_associations'] = fixture_scope_associations
                if dispatch_evidence.get('state') == 'verified_for_disposable_fixture':
                    node_by_id = {node.get('id'): node for node in graph['nodes']
                        if isinstance(node, dict) and isinstance(node.get('id'), str)}
                    deployment_sha = binding.get('deployment', {}).get('instance_sha256')
                    deployment_id = ('deployment-instance:' + deployment_sha
                        if isinstance(deployment_sha, str) and re.fullmatch(r'[0-9a-f]{64}', deployment_sha)
                        else None)
                    for dispatch in dispatch_evidence.get('dispatches', []):
                        if not isinstance(dispatch, dict):
                            continue
                        attestation_sha = dispatch.get('attestation_sha256')
                        route_ref = dispatch.get('route_ref')
                        handler_ref = dispatch.get('handler_ref')
                        observation_ref = dispatch.get('observation_ref')
                        event_sequence = dispatch.get('event_sequence')
                        if (not isinstance(attestation_sha, str) or
                                not re.fullmatch(r'[0-9a-f]{64}', attestation_sha) or
                                not isinstance(route_ref, str) or not re.fullmatch(r'[0-9a-f]{64}', route_ref) or
                                not isinstance(handler_ref, str) or not re.fullmatch(r'[0-9a-f]{64}', handler_ref) or
                                not isinstance(observation_ref, str) or
                                not re.fullmatch(r'[0-9a-f]{64}', observation_ref) or
                                type(event_sequence) is not int or event_sequence < 1):
                            continue
                        route_id = 'repository-route:' + route_ref
                        handler_id = 'repository-handler:' + handler_ref
                        request_id = next((node_id for node_id, node in node_by_id.items()
                            if node.get('type') == 'Request' and observation_ref in
                                node.get('observation_refs', [])), None)
                        if route_id not in node_by_id or handler_id not in node_by_id or not request_id:
                            continue
                        dispatch_id = 'fixture-route-dispatch:' + attestation_sha
                        dispatch_node = {'id': dispatch_id, 'type': 'FixtureRouteDispatch',
                            'classification': 'fixture_route_dispatch_not_vulnerability_evidence',
                            'state': 'verified_for_disposable_fixture',
                            'attestation_sha256': attestation_sha,
                            'method': dispatch.get('method'), 'status': dispatch.get('status'),
                            'signer_key_id': dispatch.get('signer_key_id'),
                            'event_sequence': event_sequence,
                            'finding_authority': False, 'execution_authority': False,
                            'vulnerability_state': 'not_evaluated'}
                        graph['nodes'].append(dispatch_node)
                        node_by_id[dispatch_id] = dispatch_node
                        graph['edges'].extend([
                            {'source': dispatch_id, 'target': request_id,
                                'relation': 'VERIFIED_FIXTURE_DISPATCH_BINDS_BROWSER_OBSERVATION',
                                'event_sequence': event_sequence},
                            {'source': dispatch_id, 'target': route_id,
                                'relation': 'VERIFIED_FIXTURE_DISPATCH_BINDS_STATIC_ROUTE',
                                'event_sequence': event_sequence},
                            {'source': dispatch_id, 'target': handler_id,
                                'relation': 'VERIFIED_FIXTURE_DISPATCH_BINDS_STATIC_HANDLER',
                                'event_sequence': event_sequence},
                        ])
                        if deployment_id and deployment_id in node_by_id:
                            graph['edges'].append({'source': dispatch_id, 'target': deployment_id,
                                'relation': 'VERIFIED_FIXTURE_DISPATCH_BINDS_ATTESTED_DEPLOYMENT',
                                'event_sequence': event_sequence})
                    for association in fixture_scope_associations.get('associations', []):
                        if not isinstance(association, dict):
                            continue
                        dispatch_id = ('fixture-route-dispatch:' +
                            str(association.get('dispatch_attestation_sha256', '')))
                        candidate_id = ('repository-candidate:' +
                            str(association.get('path_candidate_ref', '')))
                        if (dispatch_id not in node_by_id or candidate_id not in node_by_id or
                                not re.fullmatch(r'[0-9a-f]{64}',
                                    str(association.get('association_ref', ''))) or
                                not isinstance(association.get('supporting_evidence_refs'), list) or
                                any(not re.fullmatch(r'[0-9a-f]{64}', str(ref))
                                    for ref in association['supporting_evidence_refs'])):
                            continue
                        graph['edges'].append({
                            'source': dispatch_id, 'target': candidate_id,
                            'relation': 'FIXTURE_DISPATCH_MATCHES_STATIC_CPG_CANDIDATE_SCOPE',
                            'relation_id': association['association_ref'],
                            'task_id': task_id, 'revision': task['revision'],
                            'scope_ref': association['selection_sha256'],
                            'supporting_evidence_refs': association['supporting_evidence_refs'],
                            'producer_id': association['producer_id'],
                            'validity': association['validity'],
                            'site_roles': association['site_roles'],
                            'scope_basis': association['scope_basis'],
                            'event_sequence': association['dispatch_event_sequence'],
                            'source_event_sequence': repository_evidence.get('source_event_sequence'),
                            'path_execution': 'not_established',
                            'value_flow': 'not_established',
                            'finding_authority': False,
                            'execution_authority': False,
                            'limitations': association['limitations'],
                        })
            return graph

    @_serialize_sqlite_task_write
    def claim_browser_candidate(self, task_id, capture_id, source_input_sha256, model_a_input_sha256):
        from .browser_source_candidate import MODEL_ID
        self._require_website_task(task_id)
        if not isinstance(model_a_input_sha256, str) or not re.fullmatch(r'[0-9a-f]{64}', model_a_input_sha256):
            raise TaskError('invalid_model_a_input_digest')
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            rows = conn.execute(select(events.c.type, events.c.payload).where(
                events.c.task_id == task_id)).all()
            for kind, payload in rows:
                if kind == 'browser_candidate_completed' and payload['capture_id'] == capture_id:
                    if (payload['source_input_sha256'] != source_input_sha256 or
                            payload.get('model_a_preflight', {}).get('input_sha256') != model_a_input_sha256):
                        raise TaskConflict('candidate_source_binding_conflict')
                    return payload
            if any(kind in {'browser_candidate_requested','browser_candidate_failed'} and
                   payload.get('capture_id') == capture_id for kind, payload in rows):
                raise TaskConflict('candidate_request_pending_failed_or_unknown_no_automatic_retry')
            if task['status'] != 'created': raise TaskConflict('candidate_requires_created_task')
            if not any(kind == 'browser_source_analysis' and payload['capture_id'] == capture_id and
                       payload['input_sha256'] == source_input_sha256 for kind, payload in rows):
                raise TaskError('candidate_source_observation_missing')
            self._event(conn, task, 'browser_candidate_requested', {'capture_id': capture_id,
                'source_input_sha256': source_input_sha256, 'model_a_input_sha256': model_a_input_sha256,
                'model_id': MODEL_ID})
            return None

    @_serialize_sqlite_task_write
    def finish_browser_candidate(self, task_id, receipt):
        from .audit_runtime_contract import verify_signed
        from .browser_source_candidate import MODEL_ID, CHECKPOINT_SHA
        self._require_website_task(task_id)
        if not verify_signed(receipt, 'browser_source_candidate_forward'):
            raise TaskError('untrusted_browser_candidate_receipt')
        body = receipt['body']
        if (body.get('task_id') != task_id or body.get('model_id') != MODEL_ID or
                body.get('checkpoint_sha256') != CHECKPOINT_SHA or body.get('training') is not False or
                body.get('execution_granted') is not False or body.get('accuracy_evaluated') is not False or
                body.get('model_a_forward_count') != 0):
            raise TaskError('browser_candidate_identity_or_authority_mismatch')
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            rows = conn.execute(select(events.c.type, events.c.payload).where(events.c.task_id == task_id)).all()
            sources = [p for kind, p in rows if kind == 'browser_source_analysis' and p['capture_id'] == body['capture_id']]
            if (len(sources) != 1 or sources[0]['input_sha256'] != body['source_input_sha256'] or
                    [s['source_sha256'] for s in sources[0]['scripts']] != [s['source_sha256'] for s in body['scripts']] or
                    body['forward_count'] != sum(s['forward_count'] for s in body['scripts'])):
                raise TaskError('browser_candidate_source_binding_mismatch')
            requests = [p for kind, p in rows if kind == 'browser_candidate_requested' and
                p['capture_id'] == body['capture_id']]
            if not requests:
                raise TaskError('browser_candidate_not_requested')
            a_preflight = body.get('model_a_preflight')
            if (len(requests) != 1 or not isinstance(a_preflight, dict) or
                    a_preflight.get('input_sha256') != requests[0].get('model_a_input_sha256') or
                    a_preflight.get('forward_count') != 0 or a_preflight.get('accuracy_evaluated') is not False or
                    a_preflight.get('promotion_allowed') is not False):
                raise TaskError('browser_candidate_model_a_input_binding_mismatch')
            if any(kind in {'browser_candidate_completed','browser_candidate_failed'} and
                   p['capture_id'] == body['capture_id'] for kind, p in rows):
                raise TaskConflict('browser_candidate_already_terminal')
            self._event(conn, task, 'browser_candidate_completed', body)
            return task

    @_serialize_sqlite_task_write
    def fail_browser_candidate(self, task_id, capture_id, reason):
        self._require_website_task(task_id)
        allowed = {'candidate_worker_timeout','candidate_worker_failed','candidate_worker_protocol_error',
            'candidate_receipt_binding_mismatch','candidate_forward_count_or_output_invalid',
            'candidate_script_status_invalid','source_capacity_exceeded'}
        if reason not in allowed: reason = 'candidate_worker_failed'
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            rows = conn.execute(select(events.c.type, events.c.payload).where(events.c.task_id == task_id)).all()
            if not any(kind == 'browser_candidate_requested' and p['capture_id'] == capture_id for kind, p in rows):
                raise TaskError('browser_candidate_not_requested')
            if any(kind in {'browser_candidate_completed','browser_candidate_failed'} and p['capture_id'] == capture_id for kind, p in rows):
                raise TaskConflict('browser_candidate_already_terminal')
            self._event(conn, task, 'browser_candidate_failed', {'capture_id': capture_id, 'reason': reason})

    def event_list(self, task_id, after=0, limit=100):
        rows = self._event_rows(task_id, after, limit)
        from .joined_evidence_binding import ATTESTATION_EVENT, public_attestation_event_payload
        from .repository_route_analysis import public_route_inventory
        result = []
        for row in rows:
            if row.get('type') == ATTESTATION_EVENT:
                result.append({**row, 'payload': public_attestation_event_payload(row.get('payload'))})
            elif row.get('type') == 'repository_source_analysis' and isinstance(row.get('payload'), dict):
                payload = dict(row['payload'])
                if isinstance(payload.get('route_inventory'), dict):
                    payload['route_inventory'] = public_route_inventory(payload['route_inventory'])
                result.append({**row, 'payload': payload})
            elif row.get('type') == 'joined_route_dispatch_attestation':
                from .joined_route_dispatch import public_route_dispatch_payload
                result.append({**row, 'payload': public_route_dispatch_payload(row.get('payload'))})
            else:
                result.append(row)
        return result

    def _event_list_for_internal_projection(self, task_id, after=0, limit=100):
        """Read raw task events only for server-side projections that redact their output."""
        return self._event_rows(task_id, after, limit)

    def _event_rows(self, task_id, after, limit):
        self.get(task_id)
        if after < 0 or not 1 <= limit <= 500: raise TaskError('invalid_event_cursor')
        with self.engine.connect() as conn:
            return [dict(x) for x in conn.execute(select(events).where(
                events.c.task_id == task_id, events.c.sequence > after)
                .order_by(events.c.sequence).limit(limit)).mappings()]

    @_serialize_sqlite_task_write
    def transition(self, task_id, following, *, expected_revision=None, preflight_receipt=None):
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            if following in {'preflight', 'discovering', 'analyzing', 'validating', 'reporting'}:
                require_website_lane(task)
            if expected_revision is not None and task['revision'] != expected_revision:
                raise TaskConflict('revision_conflict')
            if task['status'] == following: return task
            if following not in TRANSITIONS[task['status']]: raise TaskConflict('invalid_transition')
            if following == 'discovering':
                if preflight_receipt is None:raise TaskConflict('runtime_preflight_not_integrated')
                from .audit_runtime_contract import verify_preflight, digest
                if not verify_preflight(preflight_receipt,task):raise TaskConflict('untrusted_preflight')
                config=dict(task['config'],preflight_sha256=digest(preflight_receipt['body']),
                    models_registered=True,network_execution_enabled=True,
                    execution_purpose='disposable_evaluator_only',
                    model_authorized_probe=False)
                conn.execute(update(tasks).where(tasks.c.id==task_id).values(config=config))
                task['config']=config
            self._event(conn, task, 'task_transition', {'from': task['status'], 'to': following}, status=following)
            return task

    @_serialize_sqlite_task_write
    def control(self, task_id, operation, *, expected_revision=None):
        destination = {'start': 'preflight', 'pause': 'paused', 'resume': 'preflight', 'cancel': 'cancelled'}
        if operation not in destination: raise TaskError('invalid_control')
        # Validate operation semantics separately: resume cannot start a created
        # task, and repeated start cannot restart a running task.
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            if operation in {'start', 'resume'}:
                require_website_lane(task)
            if expected_revision is not None and task['revision'] != expected_revision: raise TaskConflict('revision_conflict')
            desired = destination[operation]
            if task['status'] == desired: return task
            allowed = {'start': {'created'}, 'pause': {'preflight'} | RUNNING,
                       'resume': {'paused', 'waiting_input'},
                       'cancel': set(TRANSITIONS) - {'completed', 'partial', 'failed', 'cancelled'}}
            if task['status'] not in allowed[operation]: raise TaskConflict('invalid_control_state')
            if operation in {'pause','cancel'}:
                config=dict(task['config']);config.pop('preflight_worker',None)
                conn.execute(update(tasks).where(tasks.c.id==task_id).values(config=config));task['config']=config
            self._event(conn, task, 'task_control', {'operation': operation}, status=desired)
            return task

    @_serialize_sqlite_task_write
    def claim_preflight(self,task_id,*,ttl=300):
        if type(ttl) is not int or not 1<=ttl<=300:raise TaskError('invalid_worker_ttl')
        token=secrets.token_hex(32)
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            require_website_lane(task)
            if task['status']!='preflight':raise TaskConflict('worker_requires_preflight')
            if task['config'].get('preflight_worker'):raise TaskConflict('worker_lease_requires_recovery')
            unsafe=conn.execute(select(actions.c.id).where(actions.c.task_id==task_id,
                actions.c.status.in_(['dispatched','unknown_outcome']))).first()
            if unsafe:raise TaskConflict('unreconciled_action')
            config=dict(task['config'],preflight_worker={'token_hash':canonical_hash(token),'expires_at':time.time()+ttl})
            conn.execute(update(tasks).where(tasks.c.id==task_id).values(config=config));task['config']=config
            self._event(conn,task,'preflight_worker_claimed',{'expires_at':config['preflight_worker']['expires_at']})
        return token

    def _worker_guard(self,task,token,*,allow_running=False):
        lease=task['config'].get('preflight_worker')
        if token is None and lease is None:return  # Existing supervised evaluator API.
        allowed_statuses={'preflight'}
        if allow_running:allowed_statuses.update(RUNNING)
        if (not isinstance(token,str) or not lease or lease['token_hash']!=canonical_hash(token) or
            lease['expires_at']<=time.time() or task['status'] not in allowed_statuses):
            raise TaskConflict('stale_worker_lease')

    def check_preflight_worker(self,task_id,token):
        task=self.get(task_id);self._worker_guard(task,token);return task

    @_serialize_sqlite_task_write
    def recover_preflight_worker(self,task_id,*,now=None):
        with self.engine.begin() as conn:
            task=self._task(conn,task_id);lease=task['config'].get('preflight_worker')
            if not lease or lease['expires_at']>(time.time() if now is None else now):return False
            config=dict(task['config']);config.pop('preflight_worker')
            conn.execute(update(tasks).where(tasks.c.id==task_id).values(config=config));task['config']=config
            self._event(conn,task,'preflight_worker_expired',{'automatic_dispatch':False})
            return True

    @_serialize_sqlite_task_write
    def fail_preflight_worker(self,task_id,token,*,failure=None):
        """Release the lease and record *why*; without `failure` the ledger is unreplayable."""
        with self.engine.begin() as conn:
            task=self._task(conn,task_id);self._worker_guard(task,token)
            config=dict(task['config']);config.pop('preflight_worker',None)
            conn.execute(update(tasks).where(tasks.c.id==task_id).values(config=config));task['config']=config
            payload={'automatic_dispatch':False}
            if failure is not None:
                payload['failure']=failure
            self._event(conn,task,'preflight_worker_failed',payload,status='failed')

    @_serialize_sqlite_task_write
    def renew_preflight_worker(self,task_id,token,*,ttl=300):
        """Keep the single active worker lease alive across a multi-step run."""
        if type(ttl) is not int or not 1<=ttl<=300:raise TaskError('invalid_worker_ttl')
        import math
        now=time.time()
        with self.engine.begin() as conn:
            task=self._task(conn,task_id);config=dict(task['config'])
            lease=config.get('preflight_worker')
            if (not isinstance(token,str) or not isinstance(lease,dict) or
                    lease.get('token_hash')!=canonical_hash(token) or
                    not isinstance(lease.get('expires_at'),(int,float)) or
                    isinstance(lease.get('expires_at'),bool) or
                    not math.isfinite(lease['expires_at']) or lease['expires_at']<=now or
                    task['status'] not in (RUNNING|{'preflight','reporting','waiting_input'})):
                raise TaskConflict('stale_worker_lease')
            lease=dict(lease,expires_at=max(lease['expires_at'],now+ttl))
            config['preflight_worker']=lease
            conn.execute(update(tasks).where(tasks.c.id==task_id).values(config=config))
            return lease['expires_at']

    @_serialize_sqlite_task_write
    def release_preflight_worker(self,task_id,token):
        """Release only this worker's lease after its complete run has returned."""
        with self.engine.begin() as conn:
            task=self._task(conn,task_id);config=dict(task['config'])
            lease=config.get('preflight_worker')
            if lease is None:return False
            if (not isinstance(token,str) or not isinstance(lease,dict) or
                    lease.get('token_hash')!=canonical_hash(token)):
                raise TaskConflict('stale_worker_lease')
            config.pop('preflight_worker',None)
            conn.execute(update(tasks).where(tasks.c.id==task_id).values(config=config))
            self._event(conn,task,'preflight_worker_released',{'status':task['status']})
            return True

    @_serialize_sqlite_task_write
    def propose_action(self, task_id, key, spec):
        self._require_website_task(task_id)
        if not isinstance(key, str) or not 1 <= len(key) <= 128: raise TaskError('invalid_idempotency_key')
        required = {'adapter_ref', 'target_origin', 'role_ref', 'input_hash', 'effect_class'}
        allowed=required|{'plan_receipt_sha256'}
        if (not isinstance(spec,dict) or frozenset(spec) not in {frozenset(required),frozenset(allowed)} or
                not all(isinstance(v, str) and v for v in spec.values())):
            raise TaskError('invalid_abstract_action')
        if spec['effect_class'] not in {'readonly', 'stateful'}: raise TaskError('invalid_effect_class')
        if len(spec['input_hash']) != 64 or any(c not in '0123456789abcdef' for c in spec['input_hash']):
            raise TaskError('invalid_input_hash')
        if ('plan_receipt_sha256' in spec and (len(spec['plan_receipt_sha256']) != 64 or
                any(c not in '0123456789abcdef' for c in spec['plan_receipt_sha256']))):
            raise TaskError('invalid_plan_receipt_hash')
        digest = canonical_hash(spec)
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            existing = conn.execute(select(actions).where(actions.c.task_id == task_id,
                actions.c.idempotency_key == key)).mappings().first()
            if existing:
                if existing['spec_sha256'] != digest: raise TaskConflict('idempotency_payload_conflict')
                return dict(existing)
            if task['status'] not in {'preflight'} | RUNNING: raise TaskConflict('task_not_accepting_actions')
            if spec['target_origin'] != task['target_origin']: raise TaskError('origin_mismatch')
            count = len(conn.execute(select(actions.c.id).where(actions.c.task_id == task_id)).all())
            if count >= task['config']['max_actions']: raise TaskConflict('action_budget_exhausted')
            row = dict(id=str(uuid.uuid4()), task_id=task_id, idempotency_key=key,
                spec=dict(spec), spec_sha256=digest, status='proposed', worker=None, lease_until=None)
            self._event(conn, task, 'action_proposed', {'action_id': row['id']})
            conn.execute(actions.insert().values(**row))
            return row

    def action_list(self, task_id):
        self.get(task_id)
        with self.engine.connect() as conn:
            return [dict(x) for x in conn.execute(select(actions).where(actions.c.task_id == task_id)).mappings()]

    @_serialize_sqlite_task_write
    def recover_expired(self, task_id, *, now=None):
        now = time.time() if now is None else now
        recovered = []
        with self.engine.begin() as conn:
            task = self._task(conn, task_id)
            rows = conn.execute(select(actions).where(actions.c.task_id == task_id,
                actions.c.lease_until <= now, actions.c.status.in_(['leased', 'dispatched']))).mappings().all()
            for row in rows:
                # No auto-dispatch: undispatched leases return to proposed for
                # revalidation. Dispatched outcomes require reconciliation.
                status = 'proposed' if row['status'] == 'leased' else 'unknown_outcome'
                self._event(conn, task, 'action_lease_expired', {'action_id': row['id'], 'to': status})
                conn.execute(update(actions).where(actions.c.id == row['id']).values(
                    status=status, worker=None, lease_until=None))
                recovered.append({'action_id': row['id'], 'status': status})
        return recovered

    @_serialize_sqlite_task_write
    def reconcile_interrupted_task(self,task_id,*,now=None,expected_revision=None):
        """Close a crashed active task without re-sending any dispatched action.

        Persisted observed actions keep their evidence; expired dispatched actions
        become unknown_outcome. An expired preflight worker is failed rather than
        reclaimed. Active leases are left untouched so a live worker can finish.
        """
        now=time.time() if now is None else now
        import math
        if isinstance(now,bool) or not isinstance(now,(int,float)) or not math.isfinite(now):
            raise TaskError('invalid_reconciliation_time')
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision<1):
            raise TaskError('invalid_expected_revision')
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            if expected_revision is not None and task['revision']!=expected_revision:
                raise TaskConflict('revision_conflict')
            if task['status'] not in RUNNING|{'preflight','reporting'}:
                raise TaskConflict('task_not_interrupted')

            initial_status=task['status']
            config=dict(task['config'])
            worker_lease=config.get('preflight_worker')
            if worker_lease is not None:
                expires_at=worker_lease.get('expires_at') if isinstance(worker_lease,dict) else None
                if (isinstance(expires_at,bool) or not isinstance(expires_at,(int,float)) or
                        not math.isfinite(expires_at)):
                    raise TaskError('invalid_preflight_worker_lease')
                if expires_at>now:
                    raise TaskConflict('active_preflight_worker_lease')
                config.pop('preflight_worker',None)
                conn.execute(update(tasks).where(tasks.c.id==task_id).values(config=config))
                task['config']=config
                self._event(conn,task,'preflight_worker_expired',{'automatic_dispatch':False})
            elif initial_status=='preflight':
                # A start/resume transition and its worker submission are separate
                # operations. Give that handoff a short grace period before treating
                # an unclaimed preflight as orphaned.
                last_control=conn.execute(select(events.c.created_at,events.c.payload).where(
                    events.c.task_id==task_id,events.c.type=='task_control')
                    .order_by(events.c.sequence.desc()).limit(1)).first()
                if (last_control and last_control.payload.get('operation') in {'start','resume'} and
                        now-last_control.created_at<3):
                    raise TaskConflict('preflight_worker_start_pending')

            rows=conn.execute(select(actions).where(actions.c.task_id==task_id)).mappings().all()
            for row in rows:
                if row['status'] in {'leased','dispatched'} and (row['lease_until'] is None or row['lease_until']>now):
                    raise TaskConflict('active_dispatch_lease_unresolved')
            observed={x[0].get('action_id') for x in conn.execute(select(events.c.payload).where(
                events.c.task_id==task_id,events.c.type=='action_observed')).all()
                if x[0].get('action_id')}
            reconciled=[]
            for row in rows:
                status=row['status']
                if status=='leased':status='proposed'
                elif status=='dispatched':status='unknown_outcome'
                if row['status']=='observed' and row['id'] not in observed:
                    raise TaskError('observed_action_missing_event')
                if status!=row['status']:
                    conn.execute(update(actions).where(actions.c.id==row['id']).values(
                        status=status,worker=None,lease_until=None))
                reconciled.append({'action_id':row['id'],'status':status,
                    'automatic_redispatch':False})
            if initial_status=='preflight':
                reason='preflight_worker_expired' if worker_lease is not None else 'preflight_worker_not_claimed'
                self._event(conn,task,'task_reconciled_after_interruption',
                    {'actions':reconciled,'verdict':'not_evaluated','automatic_redispatch':False,
                     'reason':reason})
                self._event(conn,task,'task_transition',{'from':'preflight','to':'failed',
                    'reason':reason},status='failed')
                final_status='failed'
            else:
                self._event(conn,task,'task_reconciled_after_interruption',
                    {'actions':reconciled,'verdict':'not_evaluated','automatic_redispatch':False})
                if initial_status!='reporting':
                    self._event(conn,task,'task_transition',{'from':initial_status,'to':'reporting',
                        'reason':'interrupted_evidence_requires_review'},status='reporting')
                self._event(conn,task,'task_transition',{'from':'reporting','to':'partial',
                    'reason':'interrupted_evidence_requires_review'},status='partial')
                final_status='partial'
            return {'task_id':task_id,'status':final_status,'actions':reconciled,
                'automatic_redispatch':False,'verdict':'not_evaluated'}

    @_serialize_sqlite_task_write
    def dispatch_local(self,task_id,action_id,grant,*,command_id=None,
                       executor='electron_visible_browserview'):
        from .audit_runtime_contract import verify_execution_grant
        allowed_executors={'electron_visible_browserview','electron_visible_browser_http'}
        if command_id is not None and executor not in allowed_executors:
            raise TaskError('invalid_local_execution_surface')
        if command_id is not None:
            try:
                if str(uuid.UUID(command_id)) != command_id: raise ValueError
            except (TypeError,ValueError):
                raise TaskError('invalid_browser_command_id') from None
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            if task['status'] not in RUNNING or not verify_execution_grant(grant,task):
                raise TaskConflict('execution_preflight_required')
            row=conn.execute(select(actions).where(actions.c.id==action_id,
                actions.c.task_id==task_id)).mappings().first()
            if row is None:raise TaskError('action_not_found')
            if row['status']!='proposed':raise TaskConflict('action_already_dispatched')
            event={'action_id':action_id,'purpose':'disposable_evaluator_only'}
            if command_id is not None:
                event.update(command_id=command_id,executor=executor)
            self._event(conn,task,'action_dispatched',event)
            conn.execute(update(actions).where(actions.c.id==action_id).values(
                status='dispatched',worker=(executor if command_id else 'local_browser_adapter'),
                lease_until=time.time()+90))
            return dict(row,status='dispatched')

    @_serialize_sqlite_task_write
    def record_local_failure(self,task_id,action_id,command_id,*,outcome,failure_class,
                             executor='electron_visible_browserview'):
        """Persist an allowlisted visible-adapter stop without inventing a receipt."""
        if outcome not in {'not_started','unknown_outcome'}:
            raise TaskError('invalid_browser_execution_outcome')
        allowed={'browser_unavailable','task_state_changed','target_mismatch','browser_session_mismatch',
            'page_precondition_failed','source_hash_mismatch','unsupported_command',
            'browser_result_timeout','browser_execution_unknown','request_body_limit',
            'response_limit_exceeded','browser_redirect_rejected'}
        if failure_class not in allowed:
            raise TaskError('invalid_browser_execution_failure')
        if executor not in {'electron_visible_browserview','electron_visible_browser_http'}:
            raise TaskError('invalid_local_execution_surface')
        try:
            if str(uuid.UUID(command_id)) != command_id: raise ValueError
        except (TypeError,ValueError):
            raise TaskError('invalid_browser_command_id') from None
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            row=conn.execute(select(actions).where(actions.c.id==action_id,
                actions.c.task_id==task_id)).mappings().first()
            dispatches=conn.execute(select(events.c.payload).where(events.c.task_id==task_id,
                events.c.type=='action_dispatched').order_by(events.c.sequence)).scalars().all()
            event=next((item for item in reversed(dispatches)
                if item.get('action_id')==action_id),None)
            if row is None: raise TaskError('action_not_found')
            if (row['status']!='dispatched' or event is None or
                    event.get('command_id')!=command_id or
                    event.get('executor')!=executor):
                raise TaskConflict('browser_failure_dispatch_binding_mismatch')
            if task['status'] not in RUNNING | {'paused','cancelled'}:
                raise TaskConflict('browser_failure_task_not_active')
            self._event(conn,task,'action_execution_stopped',{
                'action_id':action_id,'command_id':command_id,
                'outcome':outcome,'failure_class':failure_class})
            conn.execute(update(actions).where(actions.c.id==action_id).values(
                status=outcome,worker=None,lease_until=None))
            return dict(row,status=outcome)

    @_serialize_sqlite_task_write
    def record_local_result(self,task_id,action_id,receipt):
        from .audit_runtime_contract import verify_signed,digest
        if not verify_signed(receipt,'adapter_execution'):raise TaskError('untrusted_execution_receipt')
        body=receipt['body']
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            row=conn.execute(select(actions).where(actions.c.id==action_id,
                actions.c.task_id==task_id)).mappings().first()
            if (row is None or body.get('task_id')!=task_id or body.get('action_id')!=action_id
                or body.get('spec_sha256')!=row['spec_sha256']
                or body.get('preflight_sha256')!=task['config'].get('preflight_sha256')):
                raise TaskError('execution_receipt_binding_mismatch')
            if row['status']!='dispatched':raise TaskConflict('action_not_dispatched')
            observed={'action_id':action_id,'evidence_sha256':digest(body),
                'receipt':body,'signed_receipt':receipt}
            if row['spec'].get('plan_receipt_sha256') is not None:
                observed['plan_receipt_sha256']=row['spec']['plan_receipt_sha256']
            self._event(conn,task,'action_observed',observed)
            conn.execute(update(actions).where(actions.c.id==action_id).values(
                status='observed',worker=None,lease_until=None))
            return body

    @_serialize_sqlite_task_write
    def rebind_feedback_preflight(self,task_id,previous_grant,successor_grant,feedback_plan,previous_execution):
        """Atomically bind the sole registered safe follow-up to a fresh fixture container."""
        from .audit_runtime_contract import verify_signed,verify_execution_grant,digest,_session_matches
        from .audit_strategy_registry import DOM_FORM_DIALOG,DOM_FORM_SAFE_CONTROL
        if (not verify_signed(previous_grant,'local_preflight') or
                not verify_signed(successor_grant,'local_preflight') or
                not verify_signed(feedback_plan,'abstract_feedback_plan') or
                not verify_signed(previous_execution,'adapter_execution')):
            raise TaskError('feedback_preflight_lineage_untrusted')
        previous=previous_grant['body'];successor=successor_grant['body']
        feedback=feedback_plan['body'];execution=previous_execution['body']
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            if task['status'] not in RUNNING:
                raise TaskConflict('feedback_preflight_task_inactive')
            if (task['config'].get('preflight_sha256')!=digest(previous) or
                    not verify_execution_grant(previous_grant,task)):
                raise TaskConflict('feedback_preflight_parent_stale')
            action_rows=conn.execute(select(actions).where(actions.c.task_id==task_id)).mappings().all()
            if (len(action_rows)!=1 or action_rows[0]['status']!='observed' or
                    action_rows[0]['spec'].get('adapter_ref')!='local-dom-canary-v1' or
                    action_rows[0]['spec'].get('role_ref')!='dom_submit_candidate' or
                    action_rows[0]['spec'].get('effect_class')!='readonly'):
                raise TaskConflict('feedback_preflight_candidate_not_committed')
            action=action_rows[0]
            rows=conn.execute(select(events).where(events.c.task_id==task_id).order_by(events.c.sequence)).mappings().all()
            observations=[row['payload'] for row in rows if row['type']=='action_observed' and
                row['payload'].get('action_id')==action['id']]
            plans=[_abstract_receipt_event_body(row['payload']) for row in rows
                if row['type']=='abstract_plan']
            feedback_rows=[_abstract_receipt_event_body(row['payload']) for row in rows
                if row['type']=='abstract_feedback_plan']
            if (len(observations)!=1 or len(plans)!=1 or not feedback_rows or
                    feedback_rows[-1]!=feedback or
                    plans[0].get('plan',{}).get('rule_ir')!=DOM_FORM_DIALOG or
                    feedback.get('task_id')!=task_id or feedback.get('action_id')!=action['id'] or
                    feedback.get('parent_plan_sha256')!=digest(plans[0]) or
                    feedback.get('execution_sha256')!=digest(execution) or
                    feedback.get('plan',{}).get('action') not in {'ASSEMBLE','REPAIR'} or
                    feedback.get('plan',{}).get('rule_ir')!=DOM_FORM_SAFE_CONTROL or
                    feedback.get('strategy_changed') is not True or
                    feedback.get('execution_authorized') is not False or
                    feedback.get('new_model_forwards')!=0):
                raise TaskError('feedback_preflight_evidence_lineage_mismatch')
            event=observations[0]
            stored_execution=event.get('signed_receipt')
            old_attestation=previous.get('target_attestation')
            new_attestation=successor.get('target_attestation')
            immutable=('image_id','target_implementation_sha256','page_sha256','source_sha256','fixture_profile')
            if (not verify_signed(stored_execution,'adapter_execution') or
                    stored_execution.get('body')!=execution or event.get('receipt')!=execution or
                    event.get('evidence_sha256')!=digest(execution) or
                    execution.get('task_id')!=task_id or execution.get('action_id')!=action['id'] or
                    execution.get('spec_sha256')!=action['spec_sha256'] or
                    execution.get('preflight_sha256')!=digest(previous) or
                    execution.get('session_id')!=previous.get('session_id') or
                    execution.get('target_attestation')!=old_attestation or
                    previous.get('task_id')!=task_id or previous.get('origin')!=task['target_origin'] or
                    successor.get('task_id')!=task_id or successor.get('origin')!=task['target_origin'] or
                    successor.get('purpose')!='disposable_evaluator_only' or
                    successor.get('model_authorized_probe') is not False or
                    successor.get('session_id')==previous.get('session_id') or
                    successor.get('source_sha256')!=previous.get('source_sha256') or
                    successor.get('model_receipt_hashes')!=previous.get('model_receipt_hashes') or
                    successor.get('parent_preflight_sha256')!=digest(previous) or
                    successor.get('successor_action_index')!=2 or
                    successor.get('successor_action_id')!=action['id'] or
                    successor.get('successor_execution_sha256')!=digest(execution) or
                    successor.get('successor_feedback_plan_sha256')!=digest(feedback) or
                    not isinstance(old_attestation,dict) or not isinstance(new_attestation,dict) or
                    any(not isinstance(old_attestation.get(field),str) or not old_attestation[field] or
                        new_attestation.get(field)!=old_attestation[field] for field in immutable) or
                    old_attestation.get('session_id')!=previous.get('session_id') or
                    new_attestation.get('session_id')!=successor.get('session_id') or
                    old_attestation.get('container_id')==new_attestation.get('container_id') or
                    new_attestation.get('network')!='none' or new_attestation.get('readonly_root') is not True or
                    new_attestation.get('mounts')!=[] or
                    not is_dom_matched_suite_profile(new_attestation.get('fixture_profile')) or
                    not _session_matches(successor)):
                raise TaskError('feedback_preflight_successor_binding_mismatch')
            if successor.get('expires_at',0)<=time.time():
                raise TaskConflict('feedback_preflight_successor_expired')
            config=dict(task['config'],preflight_sha256=digest(successor_grant['body']),
                preflight_receipt=successor_grant,
                preflight_lineage={'parent_preflight_sha256':digest(previous),
                    'successor_preflight_sha256':digest(successor),
                    'action_id':action['id'],'execution_sha256':digest(execution),
                    'feedback_plan_sha256':digest(feedback),'action_index':2})
            conn.execute(update(tasks).where(tasks.c.id==task_id).values(config=config))
            task['config']=config
            self._event(conn,task,'feedback_preflight_rebound',{
                'action_id':action['id'],'action_index':2,
                'parent_preflight_sha256':digest(previous),
                'successor_preflight_sha256':digest(successor),
                'execution_sha256':digest(execution),
                'feedback_plan_sha256':digest(feedback),
                'target_identity_sha256':digest({key:new_attestation[key] for key in immutable})})
            return task

    @_serialize_sqlite_task_write
    def record_sql_feedback_candidate(self,task_id,previous_grant,parent_plan,execution):
        """Persist the trusted runner's single raw-free candidate receipt choice."""
        from .audit_runtime_contract import verify_signed,digest
        from .audit_strategy_registry import active_sql_profile_for_strategy
        if (not verify_signed(previous_grant,'local_preflight') or
                not verify_signed(parent_plan,'abstract_planner') or
                not verify_signed(execution,'adapter_execution')):
            raise TaskError('sql_feedback_candidate_lineage_untrusted')
        grant=previous_grant['body'];parent=parent_plan['body'];body=execution['body']
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            if task['status'] not in RUNNING or task['config'].get('preflight_sha256')!=digest(grant):
                raise TaskConflict('sql_feedback_candidate_grant_stale')
            rows=conn.execute(select(events.c.type,events.c.payload).where(
                events.c.task_id==task_id).order_by(events.c.sequence)).all()
            plans=[_abstract_receipt_event_body(payload) for kind,payload in rows if kind=='abstract_plan']
            summaries=[payload for kind,payload in rows if kind=='active_probe_summary']
            observed=[payload for kind,payload in rows if kind=='action_observed' and
                payload.get('action_id')==body.get('action_id')]
            action_row=conn.execute(select(actions.c.id,actions.c.status,actions.c.spec,
                actions.c.spec_sha256).where(actions.c.task_id==task_id,
                    actions.c.id==body.get('action_id'))).mappings().first()
            profile=active_sql_profile_for_strategy(parent.get('plan',{}).get('rule_ir'))
            expected_method='GET' if profile=='active_probe_sql_get_v1' else 'POST'
            observation=body.get('observation',{})
            expected_path_sha256=hashlib.sha256(b'/vuln/sql-search').hexdigest()
            request_bytes=observation.get('request_bytes')
            request_body_sha=observation.get('request_body_sha256')
            if profile=='active_probe_sql_post_v1':
                request_shape_valid=(observation.get('query_field_names')==[] and
                    observation.get('content_type')=='application/x-www-form-urlencoded' and
                    type(request_bytes) is int and 0<request_bytes<=256 and
                    isinstance(request_body_sha,str) and
                    re.fullmatch(r'[0-9a-f]{64}',request_body_sha) is not None)
                expected_effect='stateful'
            else:
                request_shape_valid=(observation.get('query_field_names')==['q'] and
                    request_bytes==0 and request_body_sha==hashlib.sha256(b'').hexdigest() and
                    observation.get('content_type') is None)
                expected_effect='readonly'
            if (profile not in {'active_probe_sql_get_v1','active_probe_sql_post_v1'} or
                    not plans or plans[0]!=parent or len(summaries)!=1 or
                    summaries[0].get('plan_receipt_sha256')!=digest(parent) or
                    summaries[0].get('preflight_sha256')!=digest(grant) or
                    body.get('task_id')!=task_id or body.get('preflight_sha256')!=digest(grant) or
                    body.get('session_id')!=grant.get('session_id') or
                    body.get('target_attestation')!=grant.get('target_attestation') or
                    observation.get('plan_receipt_sha256')!=digest(parent) or
                    observation.get('method')!=expected_method or
                    observation.get('path_sha256')!=expected_path_sha256 or
                    not request_shape_valid or
                    observation.get('raw_request_persisted') is not False or
                    observation.get('raw_response_persisted') is not False or
                    not action_row or action_row['status']!='observed' or
                    action_row['spec'].get('adapter_ref')!='task-bound-browser-http-v1' or
                    action_row['spec'].get('role_ref')!='http_'+expected_method.lower() or
                    action_row['spec'].get('effect_class')!=expected_effect or
                    action_row['spec'].get('input_hash')!=observation.get('request_sha256') or
                    action_row['spec'].get('plan_receipt_sha256')!=digest(parent) or
                    len(observed)!=1 or observed[0].get('signed_receipt')!=execution or
                    observed[0].get('evidence_sha256')!=digest(body) or
                    body.get('action_id') not in summaries[0].get('action_ids',[])):
                raise TaskError('sql_feedback_candidate_not_committed')
            prior=[payload for kind,payload in rows if kind=='sql_feedback_candidate_selected']
            if prior:
                raise TaskConflict('sql_feedback_candidate_already_selected')
            self._event(conn,task,'sql_feedback_candidate_selected',{
                'role_ref':'candidate','action_id':body['action_id'],
                'execution_sha256':digest(body),'plan_receipt_sha256':digest(parent),
                'preflight_sha256':digest(grant),'session_id':body['session_id'],
                'fixture_profile':profile,'method':observation.get('method'),
                'path_sha256':observation.get('path_sha256')})
            return True

    @_serialize_sqlite_task_write
    def rebind_sql_feedback_preflight(self,task_id,previous_grant,successor_grant,
                                      feedback_plan,previous_execution):
        """Bind one SQL sibling replan to a fresh same-image disposable fixture."""
        from .audit_runtime_contract import verify_signed,verify_execution_grant,digest,_session_matches
        from .audit_strategy_registry import (active_sql_profile_for_strategy,
            active_sql_strategies_for_profile,validate_strategy_ref_binding)
        from .audit_abstract_planner import validate_plan
        from .audit_fixture_profiles import (is_active_probe_sql_get_profile,
            is_active_probe_sql_post_profile)
        if (not verify_signed(previous_grant,'local_preflight') or
                not verify_signed(successor_grant,'local_preflight') or
                not verify_signed(feedback_plan,'abstract_feedback_plan') or
                not verify_signed(previous_execution,'adapter_execution')):
            raise TaskError('sql_feedback_preflight_lineage_untrusted')
        previous=previous_grant['body'];successor=successor_grant['body']
        feedback=feedback_plan['body'];execution=previous_execution['body']
        old_attestation=previous.get('target_attestation')
        new_attestation=successor.get('target_attestation')
        profile=old_attestation.get('fixture_profile') if isinstance(old_attestation,dict) else None
        profile_check=(is_active_probe_sql_get_profile if profile=='active_probe_sql_get_v1'
            else is_active_probe_sql_post_profile if profile=='active_probe_sql_post_v1' else None)
        if profile_check is None:
            raise TaskError('sql_feedback_preflight_profile_invalid')
        expected_menu=None
        summary_identity_fields=('image_id','target_implementation_sha256','page_sha256',
            'source_sha256','fixture_profile','network','readonly_root','mounts',
            'domain_state','reset_strategy')
        immutable=summary_identity_fields[:5]+('domain_state','reset_strategy')
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            if task['status'] not in RUNNING:
                raise TaskConflict('sql_feedback_preflight_task_inactive')
            if (task['config'].get('preflight_sha256')!=digest(previous) or
                    not verify_execution_grant(previous_grant,task)):
                raise TaskConflict('sql_feedback_preflight_parent_stale')
            rows=conn.execute(select(events.c.type,events.c.payload).where(
                events.c.task_id==task_id).order_by(events.c.sequence)).all()
            plans=[_abstract_receipt_event_body(payload) for kind,payload in rows if kind=='abstract_plan']
            feedback_rows=[_abstract_receipt_event_body(payload) for kind,payload in rows
                if kind=='abstract_feedback_plan']
            summaries=[payload for kind,payload in rows if kind=='active_probe_summary']
            candidate_selections=[payload for kind,payload in rows
                if kind=='sql_feedback_candidate_selected']
            rebound=[payload for kind,payload in rows if kind=='sql_feedback_preflight_rebound']
            action_rows=conn.execute(select(actions).where(actions.c.task_id==task_id)).mappings().all()
            observations=[payload for kind,payload in rows if kind=='action_observed']
            if (len(plans)!=1 or len(feedback_rows)!=1 or feedback_rows[0]!=feedback or
                    len(summaries)!=1 or rebound or len(candidate_selections)!=1 or not action_rows or
                    any(row['status']!='observed' for row in action_rows)):
                raise TaskConflict('sql_feedback_preflight_parent_not_complete')
            parent=plans[0]
            if (active_sql_profile_for_strategy(parent.get('plan',{}).get('rule_ir'))!=profile or
                    parent.get('fixture_profile')!=profile or
                    feedback.get('parent_plan_sha256')!=digest(parent) or
                    feedback.get('task_id')!=task_id or
                    feedback.get('execution_sha256')!=digest(execution) or
                    feedback.get('action_id')!=execution.get('action_id') or
                    feedback.get('plan',{}).get('action') not in {'ASSEMBLE','REPAIR'} or
                    feedback.get('execution_authorized') is not False or
                    feedback.get('finding_status')!='not_evaluated' or
                    feedback.get('new_model_forwards')!=0 or
                    feedback.get('strategy_changed') is not True or
                    feedback.get('model_receipt_hashes')!=parent.get('model_receipt_hashes') or
                    not validate_strategy_ref_binding(feedback)):
                raise TaskError('sql_feedback_preflight_plan_lineage_mismatch')
            validate_plan(feedback['plan'],feedback.get('missing_axes'))
            expected_menu=[row for row in active_sql_strategies_for_profile(profile)
                if row!=parent.get('plan',{}).get('rule_ir')]
            if (len(expected_menu)!=1 or feedback.get('available_strategies')!=expected_menu or
                    feedback.get('available_strategies_sha256')!=digest(expected_menu) or
                    feedback['plan'].get('rule_ir')!=expected_menu[0] or
                    feedback.get('strategy_changed') is not True or
                    feedback.get('action_changed')!=(feedback['plan'].get('action')!=
                        parent.get('plan',{}).get('action'))):
                raise TaskError('sql_feedback_preflight_strategy_not_sibling')
            first=summaries[0]
            if (first.get('task_id')!=task_id or
                    first.get('plan_receipt_sha256')!=digest(parent) or
                    first.get('preflight_sha256')!=digest(previous) or
                    first.get('session_id')!=previous.get('session_id') or
                    not _sql_feedback_setup_receipts_valid(task_id,task['target_origin'],
                        parent,digest(previous),previous.get('session_id'),old_attestation,
                        [dict(row) for row in action_rows],observations,first.get('action_ids'))):
                raise TaskError('sql_feedback_preflight_summary_not_complete')
            action_by_id={row['id']:dict(row) for row in action_rows}
            observed_by_id={row.get('action_id'):row for row in observations
                if isinstance(row,dict) and isinstance(row.get('action_id'),str)}
            candidate=action_by_id.get(execution.get('action_id'))
            stored_candidate=observed_by_id.get(execution.get('action_id'))
            candidate_selection=candidate_selections[0]
            if (candidate is None or candidate['status']!='observed' or
                    candidate['spec'].get('adapter_ref')!='task-bound-browser-http-v1' or
                    candidate['spec'].get('plan_receipt_sha256')!=digest(parent) or
                    not isinstance(stored_candidate,dict) or
                    stored_candidate.get('receipt')!=execution or
                    stored_candidate.get('signed_receipt')!=previous_execution or
                    stored_candidate.get('evidence_sha256')!=digest(execution) or
                    execution.get('task_id')!=task_id or
                    execution.get('preflight_sha256')!=digest(previous) or
                    execution.get('session_id')!=previous.get('session_id') or
                    execution.get('target_attestation')!=old_attestation or
                    execution.get('observation',{}).get('plan_receipt_sha256')!=digest(parent) or
                    candidate_selection.get('role_ref')!='candidate' or
                    candidate_selection.get('action_id')!=execution.get('action_id') or
                    candidate_selection.get('execution_sha256')!=digest(execution) or
                    candidate_selection.get('preflight_sha256')!=digest(previous) or
                    candidate_selection.get('plan_receipt_sha256')!=digest(parent) or
                    candidate_selection.get('session_id')!=previous.get('session_id') or
                    candidate_selection.get('fixture_profile')!=profile):
                raise TaskError('sql_feedback_preflight_candidate_receipt_invalid')
            expected_profile=profile
            if (previous.get('task_id')!=task_id or previous.get('origin')!=task['target_origin'] or
                    successor.get('task_id')!=task_id or successor.get('origin')!=task['target_origin'] or
                    successor.get('purpose')!='disposable_evaluator_only' or
                    successor.get('model_authorized_probe') is not False or
                    successor.get('session_id')==previous.get('session_id') or
                    successor.get('source_sha256')!=previous.get('source_sha256') or
                    successor.get('model_receipt_hashes')!=previous.get('model_receipt_hashes') or
                    successor.get('parent_preflight_sha256')!=digest(previous) or
                    successor.get('successor_action_index')!=2 or
                    successor.get('successor_action_id')!=execution.get('action_id') or
                    successor.get('successor_execution_sha256')!=digest(execution) or
                    successor.get('successor_feedback_plan_sha256')!=digest(feedback) or
                    successor.get('successor_parent_plan_sha256')!=digest(parent) or
                    not isinstance(old_attestation,dict) or not isinstance(new_attestation,dict) or
                    any(not isinstance(old_attestation.get(field),str) or not old_attestation[field] or
                        new_attestation.get(field)!=old_attestation[field] for field in immutable) or
                    old_attestation.get('session_id')!=previous.get('session_id') or
                    new_attestation.get('session_id')!=successor.get('session_id') or
                    old_attestation.get('container_id')==new_attestation.get('container_id') or
                    old_attestation.get('network')!='none' or
                    old_attestation.get('readonly_root') is not True or
                    old_attestation.get('mounts')!=[] or
                    new_attestation.get('network')!='none' or new_attestation.get('readonly_root') is not True or
                    new_attestation.get('mounts')!=[] or
                    not profile_check(new_attestation.get('fixture_profile')) or
                    not _session_matches(successor)):
                raise TaskError('sql_feedback_preflight_successor_binding_mismatch')
            if successor.get('expires_at',0)<=time.time():
                raise TaskConflict('sql_feedback_preflight_successor_expired')
            config=dict(task['config'],preflight_sha256=digest(successor),
                preflight_receipt=successor_grant,
                preflight_lineage={'parent_preflight_sha256':digest(previous),
                    'successor_preflight_sha256':digest(successor),
                    'action_id':execution['action_id'],'execution_sha256':digest(execution),
                    'parent_plan_sha256':digest(parent),'feedback_plan_sha256':digest(feedback),
                    'action_index':2})
            conn.execute(update(tasks).where(tasks.c.id==task_id).values(config=config))
            task['config']=config
            self._event(conn,task,'sql_feedback_preflight_rebound',{
                'action_id':execution['action_id'],'action_index':2,
                'parent_preflight_sha256':digest(previous),
                'successor_preflight_sha256':digest(successor),
                'parent_plan_sha256':digest(parent),'execution_sha256':digest(execution),
                'feedback_plan_sha256':digest(feedback),
                'first_summary_plan_sha256':first.get('plan_receipt_sha256'),
                'target_identity_sha256':digest({key:new_attestation[key]
                    for key in summary_identity_fields})})
            return task

    @_serialize_sqlite_task_write
    def rebind_matched_suite_preflight(self,task_id,previous_grant,successor_grant,
                                       step_authorization,previous_execution):
        """Advance the fixed local oracle lane to its next isolated container."""
        from .audit_runtime_contract import verify_signed,verify_execution_grant,digest,_session_matches
        from .audit_fixture_profiles import matched_suite_role_sequence
        if (not verify_signed(previous_grant,'local_preflight') or
                not verify_signed(successor_grant,'local_preflight') or
                not verify_signed(step_authorization,'matched_suite_step') or
                not verify_signed(previous_execution,'adapter_execution')):
            raise TaskError('matched_suite_preflight_lineage_untrusted')
        previous=previous_grant['body'];successor=successor_grant['body']
        step=step_authorization['body'];execution=previous_execution['body']
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            if task['status'] not in RUNNING:
                raise TaskConflict('matched_suite_preflight_task_inactive')
            if (task['config'].get('preflight_sha256')!=digest(previous) or
                    not verify_execution_grant(previous_grant,task)):
                raise TaskConflict('matched_suite_preflight_parent_stale')
            profile=(previous.get('target_attestation',{}).get('fixture_profile')
                if isinstance(previous.get('target_attestation'),dict) else None)
            try:role_sequence=matched_suite_role_sequence(profile)
            except ValueError:raise TaskError('matched_suite_preflight_action_sequence_invalid') from None
            expected_adapter=('local-prototype-canary-v1'
                if is_prototype_matched_suite_profile(profile) else 'local-dom-canary-v1')
            action_rows=conn.execute(select(actions).where(actions.c.task_id==task_id)).mappings().all()
            action_index=len(action_rows)+1
            expected_role=(role_sequence[action_index-1]
                if action_index<=len(role_sequence) else None)
            parent_index=task['config'].get('preflight_lineage',{}).get('action_index',1)
            if (len(action_rows)<1 or action_index>len(role_sequence) or
                    any(row['status']!='observed' for row in action_rows) or
                    not all(row['spec'].get('adapter_ref')==expected_adapter and
                        row['spec'].get('target_origin')==task['target_origin'] and
                        row['spec'].get('effect_class')=='readonly' for row in action_rows)):
                raise TaskConflict('matched_suite_preflight_action_sequence_invalid')
            rows=conn.execute(select(events).where(events.c.task_id==task_id).order_by(events.c.sequence)).mappings().all()
            observations=[row['payload'] for row in rows if row['type']=='action_observed']
            if len(observations)!=len(action_rows):
                raise TaskError('matched_suite_preflight_observation_count_mismatch')
            action_by_id={row['id']:row for row in action_rows}
            try:
                observed_roles=[action_by_id[event.get('action_id')]['spec'].get('role_ref')
                    for event in observations]
            except (KeyError,TypeError):
                raise TaskError('matched_suite_preflight_observation_binding_invalid') from None
            if observed_roles!=list(role_sequence[:action_index-1]):
                raise TaskConflict('matched_suite_preflight_action_sequence_invalid')
            event=observations[-1]
            last_action=next((row for row in action_rows if row['id']==event.get('action_id')),None)
            plans=[_abstract_receipt_event_body(row['payload']) for row in rows
                if row['type']=='abstract_plan']
            feedbacks=[_abstract_receipt_event_body(row['payload']) for row in rows
                if row['type']=='abstract_feedback_plan']
            last_action_expected_role= role_sequence[action_index-2]
            receipt=event.get('signed_receipt')
            old_attestation=previous.get('target_attestation');new_attestation=successor.get('target_attestation')
            immutable=('image_id','target_implementation_sha256','page_sha256','source_sha256','fixture_profile')
            if (expected_role is None or step.get('task_id')!=task_id or
                    step.get('action_index')!=action_index or step.get('role_ref')!=expected_role or
                    step.get('parent_preflight_sha256')!=digest(previous) or
                    step.get('parent_execution_sha256')!=digest(execution) or
                    not verify_signed(receipt,'adapter_execution') or receipt.get('body')!=execution or
                    event.get('receipt')!=execution or event.get('evidence_sha256')!=digest(execution) or
                    last_action is None or last_action['spec'].get('role_ref')!=last_action_expected_role or
                    execution.get('task_id')!=task_id or execution.get('action_id')!=last_action['id'] or
                    execution.get('spec_sha256')!=last_action['spec_sha256'] or
                    execution.get('preflight_sha256')!=digest(previous) or
                    execution.get('session_id')!=previous.get('session_id') or
                    execution.get('target_attestation')!=old_attestation or
                    type(parent_index) is not int or parent_index!=action_index-1 or
                    successor.get('task_id')!=task_id or successor.get('origin')!=task['target_origin'] or
                    successor.get('purpose')!='disposable_evaluator_only' or
                    successor.get('model_authorized_probe') is not False or
                    successor.get('session_id')==previous.get('session_id') or
                    successor.get('source_sha256')!=previous.get('source_sha256') or
                    successor.get('model_receipt_hashes')!=previous.get('model_receipt_hashes') or
                    successor.get('parent_preflight_sha256')!=digest(previous) or
                    successor.get('successor_action_index')!=action_index or
                    successor.get('successor_action_id')!=last_action['id'] or
                    successor.get('successor_execution_sha256')!=digest(execution) or
                    successor.get('successor_step_authorization_sha256')!=digest(step) or
                    successor.get('successor_role_ref')!=expected_role or
                    not isinstance(old_attestation,dict) or not isinstance(new_attestation,dict) or
                    any(not isinstance(old_attestation.get(field),str) or not old_attestation[field] or
                        new_attestation.get(field)!=old_attestation[field] for field in immutable) or
                    old_attestation.get('session_id')!=previous.get('session_id') or
                    new_attestation.get('session_id')!=successor.get('session_id') or
                    old_attestation.get('container_id')==new_attestation.get('container_id') or
                    new_attestation.get('network')!='none' or new_attestation.get('readonly_root') is not True or
                    new_attestation.get('mounts')!=[] or
                    not is_browser_matched_suite_profile(new_attestation.get('fixture_profile')) or
                    new_attestation.get('fixture_profile')!=profile or
                    not _session_matches(successor)):
                raise TaskError('matched_suite_preflight_successor_binding_mismatch')
            if len(plans)!=1 or len(feedbacks)!=1:
                raise TaskError('matched_suite_preflight_model_lineage_missing')
            config=dict(task['config'],preflight_sha256=digest(successor_grant['body']),
                preflight_receipt=successor_grant,
                preflight_lineage={'parent_preflight_sha256':digest(previous),
                    'successor_preflight_sha256':digest(successor),
                    'action_id':last_action['id'],'execution_sha256':digest(execution),
                    'step_authorization_sha256':digest(step),'action_index':action_index,
                    'role_ref':expected_role})
            conn.execute(update(tasks).where(tasks.c.id==task_id).values(config=config))
            task['config']=config
            self._event(conn,task,'matched_suite_preflight_rebound',{
                'action_id':last_action['id'],'action_index':action_index,'role_ref':expected_role,
                'parent_preflight_sha256':digest(previous),
                'successor_preflight_sha256':digest(successor),
                'execution_sha256':digest(execution),
                'step_authorization_sha256':digest(step),
                'target_identity_sha256':digest({key:new_attestation[key] for key in immutable})})
            return task

    @_serialize_sqlite_task_write
    def record_runtime_evidence(self,task_id,kind,payload,*,worker_token=None):
        from .audit_runtime_contract import verify_signed,validate_baseline_pair
        if kind!='model_forward_receipts':raise TaskError('invalid_runtime_event')
        rows=payload.get('receipts',[])
        if len(rows)!=2 or any(not verify_signed(r,'model_forward') for r in rows):
            raise TaskError('untrusted_model_receipts')
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            self._worker_guard(task,worker_token)
            try:validate_baseline_pair(rows,task)
            except ValueError as e:raise TaskError(str(e)) from None
            self._event(conn,task,kind,{'receipts':[r['body'] for r in rows]})

    @_serialize_sqlite_task_write
    def record_active_probe_summary(self,task_id,receipt,*,worker_token=None):
        """Persist only a verified raw-free summary of a bounded SQL fixture lane."""
        from .audit_runtime_contract import verify_signed,digest
        from .audit_strategy_registry import active_sql_profile_for_strategy
        def is_sha256(value):
            return isinstance(value,str) and re.fullmatch(r'[0-9a-f]{64}',value) is not None
        legacy_expected={'kind','schema_version','task_id','plan_receipt_sha256','preflight_sha256',
            'session_id','target_identity_sha256','scanner_schema_version','scanner_evidence_sha256',
            'counts','evaluation_status','finding_status','accuracy_evaluated','model_detection_claim',
            'raw_requests_persisted','raw_responses_persisted','reset_verified','action_ids',
            'evidence_sha256','promotion'}
        profiled_expected=legacy_expected|{'fixture_profile'}
        typed_profiled_expected=profiled_expected|{'typed_effect_evidence'}
        if (not verify_signed(receipt,'active_probe_summary') or
                set(receipt['body']) not in (legacy_expected,profiled_expected,typed_profiled_expected)):
            raise TaskError('active_probe_summary_receipt_required')
        body=receipt['body']
        schema_version=body.get('schema_version')
        if (schema_version not in {'bba-task-active-probe-summary-v1',
                'bba-task-active-probe-summary-v2'} or
                (schema_version=='bba-task-active-probe-summary-v2' and
                    (set(body)!=typed_profiled_expected or
                     body.get('fixture_profile') not in {
                         'active_probe_sql_get_v1','active_probe_sql_post_v1'})) or
                body.get('task_id')!=task_id or body.get('scanner_schema_version')!='sift-lab-active-scan-v1' or
                body.get('finding_status')!='not_evaluated' or body.get('accuracy_evaluated') is not False or
                body.get('model_detection_claim') is not False or
                body.get('raw_requests_persisted') is not False or
                body.get('raw_responses_persisted') is not False or body.get('reset_verified') is not True or
                body.get('evaluation_status') not in {'evaluator_confirmed_positive','matched_negative','candidate_only'} or
                not all(is_sha256(body.get(key)) for key in ('plan_receipt_sha256','preflight_sha256',
                    'target_identity_sha256','scanner_evidence_sha256')) or
                body.get('promotion')!={'training':False,'memory':False,
                    'payload_catalog':False,'vulnerability_claim':False}):
            raise TaskError('active_probe_summary_contract_invalid')
        counts=body.get('counts')
        count_keys={'routes','planned','sent','blocked','adapter_required','candidate',
            'clean','abstain','confirmed_positive'}
        if (not isinstance(counts,dict) or set(counts)!=count_keys or
                any(type(counts[key]) is not int or counts[key]<0 for key in count_keys) or
                counts['routes']>8 or counts['planned']>8 or counts['sent']>8 or
                counts['confirmed_positive']>counts['sent'] or
                (body['evaluation_status']=='evaluator_confirmed_positive' and
                    counts['confirmed_positive']<1) or
                (body['evaluation_status']=='matched_negative' and
                    (counts['confirmed_positive']!=0 or counts['candidate']!=0)) or
                (body['evaluation_status']=='candidate_only' and
                    (counts['confirmed_positive']!=0 or counts['candidate']<1))):
            raise TaskError('active_probe_summary_counts_invalid')
        if schema_version=='bba-task-active-probe-summary-v2':
            typed=body.get('typed_effect_evidence')
            if body['evaluation_status']=='evaluator_confirmed_positive':
                row_keys={'candidate','reference','replay','negative'}
                check_keys={'candidate_exceeds_reference','replay_stable',
                    'matched_reference_clean','matched_negative_clean','fresh_reset',
                    'task_browser_receipts_complete'}
                role_keys={'reset','reference','candidate','replay','negative'}
                rows=typed.get('row_counts') if isinstance(typed,dict) else None
                checks=typed.get('checks') if isinstance(typed,dict) else None
                roles=typed.get('role_receipts') if isinstance(typed,dict) else None
                summary_action_ids=body.get('action_ids')
                summary_evidence=body.get('evidence_sha256')
                action_hashes=(dict(zip(summary_action_ids,summary_evidence))
                    if isinstance(summary_action_ids,list) and isinstance(summary_evidence,list) and
                        all(isinstance(value,str) for value in summary_action_ids) else {})
                if (not isinstance(typed,dict) or set(typed)!={'schema_version','oracle_name',
                        'decision','row_counts','checks','role_receipts'} or
                        typed.get('schema_version')!='bba-sql-row-count-evidence-v1' or
                        typed.get('oracle_name')!='codex_vuln_lab_sql_injection_v3' or
                        typed.get('decision')!='confirmed_positive' or
                        not isinstance(rows,dict) or set(rows)!=row_keys or
                        any(type(rows[key]) is not int or rows[key]<0 for key in row_keys) or
                        rows['candidate']<=rows['reference'] or
                        rows['replay']!=rows['candidate'] or
                        rows['negative']>rows['reference'] or
                        not isinstance(checks,dict) or set(checks)!=check_keys or
                        any(checks[key] is not True for key in check_keys) or
                        not isinstance(roles,dict) or set(roles)!=role_keys):
                    raise TaskError('active_probe_summary_typed_effect_invalid')
                for role,ref in roles.items():
                    if not isinstance(ref,dict) or set(ref)!={'action_id','evidence_sha256'}:
                        raise TaskError('active_probe_summary_typed_effect_receipt_unbound')
                    action_id=ref.get('action_id');evidence_hash=ref.get('evidence_sha256')
                    if (not isinstance(action_id,str) or action_id not in action_hashes or
                            not is_sha256(evidence_hash) or action_hashes.get(action_id)!=evidence_hash):
                        raise TaskError('active_probe_summary_typed_effect_receipt_unbound')
            elif typed is not None:
                raise TaskError('active_probe_summary_unconfirmed_typed_effect')
        action_ids=body.get('action_ids');evidence=body.get('evidence_sha256')
        if (not isinstance(action_ids,list) or not action_ids or len(action_ids)>200 or
                any(not isinstance(value,str) or not value for value in action_ids) or
                len(set(action_ids))!=len(action_ids) or not isinstance(evidence,list) or
                len(evidence)!=len(action_ids) or any(not is_sha256(value) for value in evidence) or
                len(set(evidence))!=len(evidence)):
            raise TaskError('active_probe_summary_evidence_invalid')
        with self.engine.begin() as conn:
            task=self._task(conn,task_id);self._worker_guard(task,worker_token,allow_running=True)
            if task['status'] not in RUNNING or task['config'].get('preflight_sha256')!=body['preflight_sha256']:
                raise TaskConflict('active_probe_summary_task_scope_mismatch')
            plan_rows=conn.execute(select(events.c.type,events.c.payload).where(
                events.c.task_id==task_id,
                events.c.type.in_({'abstract_plan','abstract_feedback_plan'}))
                .order_by(events.c.sequence)).all()
            matching_plans=[(kind,_abstract_receipt_event_body(payload))
                for kind,payload in plan_rows
                if digest(_abstract_receipt_event_body(payload))==body['plan_receipt_sha256']]
            plan_kind,plan_body=matching_plans[0] if len(matching_plans)==1 else (None,None)
            strategy=plan_body.get('plan',{}).get('rule_ir') if isinstance(plan_body,dict) else None
            expected_profile=active_sql_profile_for_strategy(strategy)
            active_sql_post=expected_profile=='active_probe_sql_post_v1'
            if (not isinstance(plan_body,dict) or len(matching_plans)!=1 or
                    expected_profile is None or
                    plan_body.get('task_id')!=task_id or
                    (('fixture_profile' in body and body['fixture_profile']!=expected_profile) or
                     (active_sql_post and 'fixture_profile' not in body))):
                raise TaskError('active_probe_summary_plan_binding_invalid')
            if plan_kind=='abstract_feedback_plan':
                parent_rows=[_abstract_receipt_event_body(payload) for kind,payload in plan_rows
                    if kind=='abstract_plan']
                feedback_rebounds=conn.execute(select(events.c.payload).where(
                    events.c.task_id==task_id,
                    events.c.type=='sql_feedback_preflight_rebound').order_by(events.c.sequence)).scalars().all()
                prior_summaries=conn.execute(select(events.c.payload).where(
                    events.c.task_id==task_id,events.c.type=='active_probe_summary')
                    .order_by(events.c.sequence)).scalars().all()
                grant=task['config'].get('preflight_receipt')
                if (len(parent_rows)!=1 or len(prior_summaries)!=1 or
                        not verify_signed(grant,'local_preflight') or len(feedback_rebounds)!=1 or
                        plan_body.get('fixture_profile')!=expected_profile or
                        plan_body.get('execution_authorized') is not False or
                        plan_body.get('new_model_forwards')!=0 or
                        plan_body.get('finding_status')!='not_evaluated' or
                        plan_body.get('parent_plan_sha256')!=digest(parent_rows[0]) or
                        plan_body.get('strategy_changed') is not True or
                        active_sql_profile_for_strategy(parent_rows[0].get('plan',{}).get('rule_ir'))!=expected_profile or
                        plan_body.get('plan',{}).get('rule_ir')==parent_rows[0].get('plan',{}).get('rule_ir') or
                        body.get('preflight_sha256')!=digest(grant['body']) or
                        grant['body'].get('successor_feedback_plan_sha256')!=digest(plan_body) or
                        grant['body'].get('successor_parent_plan_sha256')!=digest(parent_rows[0]) or
                        plan_body.get('execution_sha256')!=grant['body'].get('successor_execution_sha256') or
                        plan_body.get('action_id')!=grant['body'].get('successor_action_id') or
                        feedback_rebounds[0].get('feedback_plan_sha256')!=digest(plan_body) or
                        feedback_rebounds[0].get('successor_preflight_sha256')!=digest(grant['body']) or
                        prior_summaries[0].get('plan_receipt_sha256')!=digest(parent_rows[0]) or
                        prior_summaries[0].get('preflight_sha256')!=grant['body'].get('parent_preflight_sha256') or
                        prior_summaries[0].get('fixture_profile')!=expected_profile):
                    raise TaskError('active_probe_summary_feedback_lineage_invalid')
            elif plan_kind!='abstract_plan':
                raise TaskError('active_probe_summary_plan_kind_invalid')
            action_rows=conn.execute(select(actions).where(actions.c.task_id==task_id)).mappings().all()
            observed_rows=conn.execute(select(events.c.payload).where(events.c.task_id==task_id,
                events.c.type=='action_observed')).scalars().all()
            observed={row.get('action_id'):row for row in observed_rows
                if isinstance(row,dict) and isinstance(row.get('action_id'),str)}
            actions_by_id={row['id']:dict(row) for row in action_rows}
            identity_keys=('image_id','target_implementation_sha256','page_sha256','source_sha256',
                'fixture_profile','network','readonly_root','mounts','domain_state','reset_strategy')
            for action_id,evidence_hash in zip(action_ids,evidence):
                action=actions_by_id.get(action_id);event=observed.get(action_id)
                signed=event.get('signed_receipt') if isinstance(event,dict) else None
                if (action is None or action.get('status')!='observed' or
                        not verify_signed(signed,'adapter_execution') or
                        digest(signed)!=evidence_hash or
                        event.get('evidence_sha256')!=digest(signed['body'])):
                    raise TaskError('active_probe_summary_action_receipt_missing')
                execution=signed['body'];observation=execution.get('observation',{})
                attestation=execution.get('target_attestation',{})
                action_spec=action.get('spec',{})
                identity={key:attestation.get(key) for key in identity_keys}
                route_hashes={hashlib.sha256(path.encode('utf-8')).hexdigest():path
                    for path in ('/','/app.js','/missing','/reset','/health',
                        '/vuln/sql-search','/clean/sql-search')}
                route=route_hashes.get(observation.get('path_sha256'))
                query_names=observation.get('query_field_names')
                sql_routes={'/vuln/sql-search','/clean/sql-search'}
                page_routes={'/','/app.js','/missing','/reset','/health'}
                if active_sql_post:
                    method=observation.get('method')
                    is_sql_request=(method=='POST' and route in sql_routes and query_names==[] and
                        observation.get('content_type')=='application/x-www-form-urlencoded' and
                        type(observation.get('request_bytes')) is int and
                        0<observation['request_bytes']<=256 and
                        is_sha256(observation.get('request_body_sha256')))
                    is_page_request=(method=='GET' and route in page_routes and query_names==[] and
                        observation.get('request_bytes')==0 and
                        observation.get('request_body_sha256')==hashlib.sha256(b'').hexdigest() and
                        observation.get('content_type') is None)
                    route_shape_valid=is_sql_request or is_page_request
                    expected_method='POST' if is_sql_request else 'GET'
                    expected_profile='active_probe_sql_post_v1'
                    expected_effect='stateful' if is_sql_request else 'readonly'
                else:
                    is_sql_request=(route in sql_routes and query_names==['q'])
                    is_page_request=(route in page_routes and query_names==[])
                    route_shape_valid=(is_sql_request or is_page_request)
                    expected_method='GET'
                    expected_profile='active_probe_sql_get_v1'
                    expected_effect='readonly'
                if (execution.get('task_id')!=task_id or
                        execution.get('preflight_sha256')!=body['preflight_sha256'] or
                        execution.get('session_id')!=body['session_id'] or
                        observation.get('plan_receipt_sha256')!=body['plan_receipt_sha256'] or
                        observation.get('execution_surface')!='electron_visible_browserview_session_fetch' or
                        observation.get('method')!=expected_method or not route_shape_valid or
                        (not active_sql_post and (observation.get('request_bytes')!=0 or
                            observation.get('request_body_sha256')!=hashlib.sha256(b'').hexdigest() or
                            observation.get('content_type') is not None)) or
                        action_spec.get('adapter_ref')!='task-bound-browser-http-v1' or
                        action_spec.get('role_ref')!='http_'+expected_method.lower() or
                        action_spec.get('effect_class')!=expected_effect or
                        action_spec.get('target_origin')!=task['target_origin'] or
                        action_spec.get('input_hash')!=observation.get('request_sha256') or
                        action_spec.get('plan_receipt_sha256')!=body['plan_receipt_sha256'] or
                        observation.get('raw_request_persisted') is not False or
                        observation.get('raw_response_persisted') is not False or
                        attestation.get('fixture_profile')!=expected_profile or
                        digest(identity)!=body['target_identity_sha256']):
                    raise TaskError('active_probe_summary_execution_binding_invalid')
            prior=conn.execute(select(events.c.payload).where(events.c.task_id==task_id,
                events.c.type=='active_probe_summary')).scalars().all()
            if any(item.get('plan_receipt_sha256')==body['plan_receipt_sha256'] for item in prior
                    if isinstance(item,dict)):
                raise TaskConflict('active_probe_summary_already_recorded')
            self._event(conn,task,'active_probe_summary',body)

    @_serialize_sqlite_task_write
    def record_candidate_diagnostic(self,task_id,receipt,*,worker_token=None):
        """Persist isolated candidate telemetry, never runtime/send evidence."""
        from .audit_runtime_contract import verify_signed
        if not verify_signed(receipt,'candidate_diagnostic_batch'):
            raise TaskError('untrusted_candidate_diagnostic')
        body=receipt['body'];capture=body.get('capture_receipt',{})
        rows=body.get('candidate_receipts',[]);gate=body.get('compatibility',{})
        if (body.get('trusted_preflight_eligible') is not False or
            not verify_signed(capture,'web_baseline_observation') or
            not isinstance(rows,list) or not 1<=len(rows)<=2 or
            any(not verify_signed(r,'isolated_candidate_forward_observation') for r in rows)):
            raise TaskError('invalid_candidate_diagnostic')
        observed=capture['body'];now=time.time()
        try:
            if not (now-300<=observed['issued_at']<=now<observed['expires_at']<=observed['issued_at']+300):
                raise TaskError('expired_candidate_capture')
            slots=[r['body']['slot'] for r in rows]
            if set(slots) not in ({'B'},{'A','B'}) or len(set(slots))!=len(slots):
                raise TaskError('invalid_candidate_slots')
            if (gate['input_sha256']!=observed['input_sha256'] or
                type(gate['forward_allowed']) is not bool or gate['forward_allowed']!=('A' in slots)):
                raise TaskError('candidate_compatibility_binding')
            for row in rows:
                b=row['body']
                if (b['trusted_preflight_eligible'] is not False or b['forward_count']!=1 or
                    any(b[k]!=observed[k] for k in ('task_id','revision','source_sha256','session_id')) or
                    (b['slot']=='A' and b['input_sha256']!=observed['input_sha256'])):
                    raise TaskError('candidate_receipt_binding')
        except (KeyError,TypeError):
            raise TaskError('malformed_candidate_diagnostic') from None
        with self.engine.begin() as conn:
            task=self._task(conn,task_id);self._worker_guard(task,worker_token)
            if (task['status']!='preflight' or body.get('task_id')!=task_id or
                observed.get('task_id')!=task_id or body.get('revision')!=task['revision'] or
                observed.get('revision')!=task['revision'] or observed.get('origin')!=task['target_origin']):
                raise TaskConflict('stale_candidate_diagnostic')
            self._event(conn,task,'candidate_diagnostic',{'receipt':body,'trusted_preflight_eligible':False})

    @_serialize_sqlite_task_write
    def record_oracle_result(self,task_id,result):
        from .audit_runtime_contract import verify_signed
        receipt=result.get('verification_receipt')
        if not verify_signed(receipt,'oracle_verdict'):raise TaskError('independent_oracle_receipt_required')
        body=receipt['body']
        task_ids=body.get('task_ids')
        evidence_hashes=body.get('evidence_sha256')
        if not isinstance(task_ids,list) or task_id not in task_ids:raise TaskError('oracle_task_mismatch')
        if (not isinstance(evidence_hashes,list) or not evidence_hashes or
            any(not isinstance(value,str) or re.fullmatch(r'[0-9a-f]{64}',value) is None for value in evidence_hashes) or
            len(set(evidence_hashes))!=len(evidence_hashes)):
            raise TaskError('oracle_evidence_invalid')
        suite_schema=body.get('oracle_suite_schema')
        suite_schemas={'matched_control_suite_v1','prototype_object_effect_suite_v1'}
        if suite_schema is not None and suite_schema not in suite_schemas:
            raise TaskError('oracle_suite_schema_invalid')
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            rows=conn.execute(select(events.c.payload).where(events.c.task_id==task_id,
                events.c.type=='action_observed')).all()
            observed={row[0].get('evidence_sha256'):row[0] for row in rows
                if isinstance(row[0],dict) and isinstance(row[0].get('evidence_sha256'),str)}
            known=set(observed)
            if not known.intersection(evidence_hashes):raise TaskError('oracle_evidence_missing')
            if suite_schema in suite_schemas:
                expected={'candidate':'confirmed_positive','reference':'confirmed_positive',
                    'negative':'matched_negative','ASK':'not_evaluated'}
                case_statuses=body.get('case_statuses')
                case_evidence=body.get('case_evidence_sha256')
                case_action_ids=body.get('case_action_ids')
                if (body.get('status')!='confirmed_positive' or body.get('effect_gate')!='passed' or
                    task_ids!=[task_id] or case_statuses!=expected or body.get('fresh_reset') is not True or
                    type(body.get('matched_negative_violation_count')) is not int or
                    body.get('matched_negative_violation_count')!=0 or
                    body.get('confirmation_authority')!='independent_browser_oracle' or
                    body.get('purpose')!='disposable_evaluator_only' or
                    body.get('model_detection_claim') is not False or
                    task['status'] not in RUNNING|{'reporting','completed','partial'} or
                    not isinstance(case_evidence,dict) or set(case_evidence)!=set(expected) or
                    not isinstance(case_action_ids,dict) or set(case_action_ids)!=set(expected)):
                    raise TaskError('oracle_matched_suite_contract_invalid')
                if suite_schema=='prototype_object_effect_suite_v1' and (
                    body.get('effect_type')!='prototype_mutation_object_scoped' or
                    body.get('effect_scope')!='fixture_target_object_prototype_only' or
                    body.get('global_object_prototype_changed') is not False or
                    body.get('fixture_profile')!='prototype_matched_suite_v1'):
                    raise TaskError('oracle_prototype_suite_contract_invalid')
                flattened=[];all_action_ids=[]
                action_rows=conn.execute(select(actions).where(actions.c.task_id==task_id)).mappings().all()
                task_actions={row['id']:dict(row) for row in action_rows}
                lane_roles=({
                    'candidate': {'prototype_submit_candidate'},
                    'reference': {'prototype_submit_reference'},
                    'negative': {'prototype_submit_hard_negative'},
                    'ASK': {'observe_only'},
                } if suite_schema=='prototype_object_effect_suite_v1' else {
                    'candidate': {'dom_submit_candidate'},
                    'reference': {'dom_submit_reference'},
                    'negative': {'dom_submit_hard_negative'},
                    'ASK': {'observe_only'},
                })
                expected_adapter=('local-prototype-canary-v1'
                    if suite_schema=='prototype_object_effect_suite_v1' else 'local-dom-canary-v1')
                for lane in expected:
                    lane_hashes=case_evidence[lane];lane_actions=case_action_ids[lane]
                    if (not isinstance(lane_hashes,list) or not lane_hashes or
                        not isinstance(lane_actions,list) or len(lane_hashes)!=len(lane_actions) or
                        any(not isinstance(value,str) or re.fullmatch(r'[0-9a-f]{64}',value) is None for value in lane_hashes) or
                        any(not isinstance(value,str) or not value for value in lane_actions)):
                        raise TaskError('oracle_matched_suite_evidence_invalid')
                    for evidence_sha,action_id in zip(lane_hashes,lane_actions):
                        entry=observed.get(evidence_sha)
                        execution=entry.get('receipt') if entry else None
                        prototype_binding_invalid=(suite_schema=='prototype_object_effect_suite_v1' and (
                            task_actions.get(action_id,{}).get('spec',{}).get('adapter_ref')!=expected_adapter or
                            task_actions.get(action_id,{}).get('spec',{}).get('role_ref') not in lane_roles[lane] or
                            task_actions.get(action_id,{}).get('spec',{}).get('effect_class')!='readonly'))
                        if (entry is None or entry.get('action_id')!=action_id or
                            not isinstance(execution,dict) or execution.get('task_id')!=task_id or
                            execution.get('action_id')!=action_id or
                            action_id not in task_actions or task_actions[action_id]['status']!='observed' or
                            task_actions[action_id]['spec_sha256']!=execution.get('spec_sha256') or
                            task_actions[action_id]['spec'].get('target_origin')!=task['target_origin'] or
                            prototype_binding_invalid):
                            raise TaskError('oracle_matched_suite_evidence_binding')
                    flattened.extend(lane_hashes);all_action_ids.extend(lane_actions)
                if (flattened!=evidence_hashes or len(set(flattened))!=len(flattened) or
                    len(set(all_action_ids))!=len(all_action_ids)):
                    raise TaskError('oracle_matched_suite_evidence_mismatch')
            self._event(conn,task,'oracle_report',body)
        return {'status':body.get('status','incomplete'),
            'scope':'matched_task_suite' if suite_schema in suite_schemas else 'lane_observation',
            'effect_authority':suite_schema in suite_schemas,
            'finding_authority':suite_schema=='matched_control_suite_v1'}

    @_serialize_sqlite_task_write
    def record_abstract_plan(self,task_id,receipt,*,worker_token=None):
        from .audit_runtime_contract import verify_signed,digest
        from .audit_abstract_planner import validate_plan
        from .audit_strategy_registry import is_registered_strategy_list,validate_strategy_ref_binding
        if not verify_signed(receipt,'abstract_planner'):raise TaskError('untrusted_abstract_plan')
        b=receipt['body']
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            self._worker_guard(task,worker_token)
            if (b['task_id']!=task_id or task['status']!='preflight' or b['revision']!=task['revision'] or
                b['expires_at']<=time.time()):raise TaskConflict('stale_abstract_plan')
            rows=conn.execute(select(events.c.payload).where(events.c.task_id==task_id,
                events.c.type=='model_forward_receipts').order_by(events.c.sequence.desc())).first()
            if rows is None or [digest(r) for r in rows[0]['receipts']]!=b['model_receipt_hashes']:
                raise TaskError('planner_model_binding_mismatch')
            if b['plan_sha256']!=digest(b['plan']) or b['execution_authorized'] is not False:
                raise TaskError('invalid_planner_authority')
            validate_plan(b['plan'],b['missing_axes'])
            # New planner receipts bind the exact adapter menu used for inference.
            # Older signed plan callers remain valid; their adapter must still bind
            # the proposed Rule-IR to its own source/target admission contract.
            strategies=b.get('available_strategies')
            if strategies is not None or 'available_strategies_sha256' in b:
                if (not is_registered_strategy_list(strategies) or
                    b.get('available_strategies_sha256')!=digest(strategies) or
                    (b['plan']['rule_ir'] is not None and b['plan']['rule_ir'] not in strategies)):
                    raise TaskError('planner_strategy_binding_mismatch')
            if not validate_strategy_ref_binding(b):
                raise TaskError('planner_strategy_ref_binding_mismatch')
            if any(r.get('successor_input_sha256')!=b['input_sha256'] for r in rows[0]['receipts']):
                raise TaskError('planner_input_binding_mismatch')
            config=dict(task['config'],abstract_plan_binding={'revision':task['revision']+1,
                'model_receipt_hashes':b['model_receipt_hashes']})
            conn.execute(update(tasks).where(tasks.c.id==task_id).values(config=config));task['config']=config
            # Planner is advisory. ASK atomically enters waiting_input; it never dispatches.
            event_payload = dict(b,
                **{
                    _ABSTRACT_RECEIPT_SIGNATURE_FIELD: receipt['signature'],
                    _ABSTRACT_RECEIPT_SIGNATURE_SCOPE_FIELD: 'process_local_ingest_only',
                    _ABSTRACT_RECEIPT_BODY_SHA256_FIELD: digest(b),
                })
            self._event(conn,task,'abstract_plan',event_payload,
                status='waiting_input' if b['plan']['action']=='ASK' else None)
            return task

    @_serialize_sqlite_task_write
    def record_feedback_plan(self,task_id,receipt):
        from .audit_runtime_contract import verify_signed,digest
        from .audit_abstract_planner import validate_plan,project_probe_feedback
        from .audit_strategy_registry import validate_strategy_ref_binding
        if not verify_signed(receipt,'abstract_feedback_plan'):raise TaskError('untrusted_feedback_plan')
        b=receipt['body']
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            if (task['status'] not in RUNNING or b.get('task_id')!=task_id or
                b.get('revision')!=task['revision'] or b.get('expires_at',0)<=time.time()):
                raise TaskConflict('stale_feedback_plan')
            plans=conn.execute(select(events.c.payload).where(events.c.task_id==task_id,
                events.c.type=='abstract_plan').order_by(events.c.sequence.desc())).first()
            stored_plan = _abstract_receipt_event_body(plans[0]) if plans else None
            observed=conn.execute(select(events.c.payload).where(events.c.task_id==task_id,
                events.c.type=='action_observed')).all()
            if (stored_plan is None or digest(stored_plan)!=b.get('parent_plan_sha256') or
                stored_plan['model_receipt_hashes']!=b.get('model_receipt_hashes') or
                stored_plan['input_sha256']!=b.get('input_sha256') or
                not any(x[0].get('action_id')==b.get('action_id') and
                    x[0].get('evidence_sha256')==b.get('execution_sha256') for x in observed)):
                raise TaskError('feedback_plan_evidence_binding')
            evidence=next(x[0] for x in observed if x[0].get('action_id')==b.get('action_id') and
                x[0].get('evidence_sha256')==b.get('execution_sha256'))
            if digest(project_probe_feedback(evidence['receipt']['observation'],stored_plan))!=b.get('feedback_sha256'):
                raise TaskError('feedback_projection_binding_mismatch')
            if (b.get('plan_sha256')!=digest(b.get('plan')) or b.get('execution_authorized') is not False or
                b.get('new_model_forwards')!=0):raise TaskError('invalid_feedback_authority')
            validate_plan(b['plan'],b['missing_axes'])
            if (not isinstance(b.get('available_strategies'),list) or
                b.get('available_strategies_sha256')!=digest(b.get('available_strategies')) or
                (b['plan']['rule_ir'] is not None and b['plan']['rule_ir'] not in b.get('available_strategies',[]))):
                raise TaskError('feedback_strategy_binding_mismatch')
            if not validate_strategy_ref_binding(b):
                raise TaskError('feedback_strategy_ref_binding_mismatch')
            if b.get('action_changed')!=(b['plan']['action']!=stored_plan['plan']['action']):
                raise TaskError('feedback_change_claim_mismatch')
            strategy_changed=b['plan']['rule_ir']!=stored_plan['plan']['rule_ir']
            if b.get('strategy_changed') is not strategy_changed:
                raise TaskError('feedback_strategy_change_claim_mismatch')
            event_payload = dict(b,
                **{
                    _ABSTRACT_RECEIPT_SIGNATURE_FIELD: receipt['signature'],
                    _ABSTRACT_RECEIPT_SIGNATURE_SCOPE_FIELD: 'process_local_ingest_only',
                    _ABSTRACT_RECEIPT_BODY_SHA256_FIELD: digest(b),
                })
            self._event(conn,task,'abstract_feedback_plan',event_payload,
                status='waiting_input' if b['plan']['action']=='ASK' else None)
            return task

    @_serialize_sqlite_task_write
    def record_feedback_plan_failure(self,task_id,parent_plan,execution,failure_class):
        """Persist a bounded feedback-planner failure bound to an observed action."""
        from .audit_runtime_contract import verify_signed,digest
        if not isinstance(failure_class,str) or failure_class not in FEEDBACK_FAILURE_CLASSES:
            raise TaskError('invalid_feedback_failure_class')
        if (not verify_signed(parent_plan,'abstract_planner') or
            not verify_signed(execution,'adapter_execution')):
            raise TaskError('untrusted_feedback_failure_evidence')
        parent=parent_plan['body'];body=execution['body']
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            if (task['status'] not in RUNNING or parent.get('task_id')!=task_id or
                body.get('task_id')!=task_id or parent.get('revision',0)>=task['revision']):
                raise TaskConflict('stale_feedback_failure')
            plans=conn.execute(select(events.c.payload).where(events.c.task_id==task_id,
                events.c.type=='abstract_plan').order_by(events.c.sequence.desc())).first()
            observed=conn.execute(select(events.c.payload).where(events.c.task_id==task_id,
                events.c.type=='action_observed')).all()
            if (plans is None or digest(_abstract_receipt_event_body(plans[0]))!=digest(parent) or not any(
                row[0].get('action_id')==body.get('action_id') and
                row[0].get('evidence_sha256')==digest(body) and
                row[0].get('receipt')==body for row in observed)):
                raise TaskError('feedback_failure_evidence_binding')
            action=conn.execute(select(actions).where(actions.c.id==body.get('action_id'),
                actions.c.task_id==task_id)).mappings().first()
            if (action is None or action['status']!='observed' or
                action['spec_sha256']!=body.get('spec_sha256')):
                raise TaskError('feedback_failure_action_binding')
            payload={'task_id':task_id,'parent_plan_sha256':digest(parent),
                'action_id':body['action_id'],'execution_sha256':digest(body),
                'failure_class':failure_class,'execution_authorized':False,
                'finding_status':'not_evaluated'}
            self._event(conn,task,'abstract_feedback_plan_failed',payload)
            return task

    @_serialize_sqlite_task_write
    def record_feedback_model_pair(self,task_id,receipt):
        from .audit_runtime_contract import verify_signed,digest
        from .audit_feedback_models import PROFILE,PINS
        from .audit_web_observation import encode_successor
        from .audit_feedback_input import feedback_record
        from .audit_abstract_planner import project_probe_feedback
        if not verify_signed(receipt,'feedback_model_pair'):raise TaskError('untrusted_feedback_model_pair')
        b=receipt['body'];capture=b['capture'];record=capture['input'];observed=capture['receipt']['body']
        if not verify_signed(capture['receipt'],'model_feedback_observation') or encode_successor(record['observations'],record['core_axes'])!=record:
            raise TaskError('untrusted_feedback_model_input')
        if (b.get('execution_authorized') is not False or b.get('actual_forward_count')!=2 or
            len(b['receipts'])!=2 or {x['body'].get('slot') for x in b['receipts']}!={'A','B'}):
            raise TaskError('invalid_feedback_model_authority')
        for receipt2 in b['receipts']:
            r=receipt2['body'];slot=r['slot']
            if (not verify_signed(receipt2,'feedback_model_forward') or r.get('forward_count')!=1 or
                r.get('model_profile')!=PROFILE or r.get('model_id')!=PINS[slot][0] or r.get('checkpoint_sha256')!=PINS[slot][2] or
                r.get('capture_receipt_sha256')!=digest(observed) or r.get('execution_sha256')!=observed['execution_sha256'] or
                r.get('output_sha256')!=digest(r.get('output')) or r.get('execution_authorized') is not False or
                r.get('feedback_conditioned')!=(slot=='A') or r.get('expires_at',0)<=time.time() or
                any(r.get(k)!=observed[k] for k in ('task_id','revision','session_id','source_sha256')) or
                (slot=='A' and r.get('input_sha256')!=record['input_sha256'])):
                raise TaskError('feedback_model_receipt_binding')
        if (b['compatibility'].get('input_sha256')!=record['input_sha256'] or
            b['compatibility'].get('forward_allowed') is not True or observed['input_sha256']!=record['input_sha256'] or
            observed['observation_sha256']!=digest(record['observations']) or observed['core_axes_sha256']!=digest(record['core_axes'])):
            raise TaskError('feedback_model_input_binding')
        with self.engine.begin() as conn:
            task=self._task(conn,task_id)
            if (task['status'] not in RUNNING or b.get('task_id')!=task_id or observed['task_id']!=task_id or
                b.get('revision')!=task['revision'] or observed['revision']!=task['revision'] or
                min(b['expires_at'],observed['expires_at'])<=time.time()):raise TaskConflict('stale_feedback_model_pair')
            rows=conn.execute(select(events.c.payload).where(events.c.task_id==task_id,events.c.type=='action_observed')).all()
            if not any(x[0].get('action_id')==observed['action_id'] and x[0].get('evidence_sha256')==observed['execution_sha256'] for x in rows):
                raise TaskError('feedback_model_action_binding')
            evidence=next(x[0] for x in rows if x[0].get('action_id')==observed['action_id'] and x[0].get('evidence_sha256')==observed['execution_sha256'])
            parent=conn.execute(select(events.c.payload).where(events.c.task_id==task_id,
                events.c.type=='abstract_plan').order_by(events.c.sequence.desc())).first()
            baseline=capture.get('baseline_capture',{})
            if (parent is None or not verify_signed(baseline.get('receipt'),'web_baseline_observation') or
                parent[0]['input_sha256']!=observed.get('baseline_input_sha256') or
                digest(parent[0])!=observed.get('parent_plan_sha256') or
                baseline['receipt']['body']['task_id']!=task_id or
                baseline['input']['input_sha256']!=parent[0]['input_sha256'] or
                digest(project_probe_feedback(evidence['receipt']['observation'],parent[0]))!=observed.get('feedback_sha256')):
                raise TaskError('feedback_model_parent_binding')
            count=len(conn.execute(select(actions.c.id).where(actions.c.task_id==task_id)).all())
            if feedback_record(baseline['input'],evidence['receipt']['observation'],parent[0],
                action_count=count,max_actions=task['config']['max_actions'])!=record:
                raise TaskError('feedback_model_projection_mismatch')
            self._event(conn,task,'feedback_model_forward_pair',b)
            return task

    def report(self,task_id):
        task=self.get(task_id)
        # Reports use persisted receipts and server-validated, sanitized browser observations only.
        with self.engine.connect() as conn:
            rows=conn.execute(select(events).where(events.c.task_id==task_id,
                events.c.sequence<=task['revision']).order_by(events.c.sequence)).mappings().all()
        event_pairs=[(r['type'],r['payload']) for r in rows]
        from .browser_source_analysis import project_source_analysis
        from .browser_interception_contract import project_browser_interceptions
        from .browser_action_projection import project_browser_actions
        from .repository_evidence_projection import project_repository_evidence
        from .joined_evidence_binding import project_joined_evidence_binding
        latest_capture_id = next((row['payload'].get('capture_id') for row in reversed(rows)
            if row['type'] == 'browser_source_analysis' and isinstance(row['payload'], dict) and
            isinstance(row['payload'].get('capture_id'), str)), None)
        dialog_resolution_by_id={}
        for row in rows:
            if row['type']=='browser_dialog_resolution' and isinstance(row['payload'],dict):
                payload=row['payload']
                if (isinstance(payload.get('dialog_id'),str) and
                        payload.get('disposition') in {'dismissed','dismiss_failed'} and
                        payload.get('source')=='desktop_active_task_chromium_cdp'):
                    dialog_resolution_by_id[payload['dialog_id']]=payload['disposition']
        browser_dialog_records=[record for row in rows if row['type']=='browser_dialog_batch'
            and isinstance(row['payload'],dict)
            for record in row['payload'].get('records',[]) if isinstance(record,dict)]
        dialog_types={'alert','confirm','prompt','beforeunload'}
        browser_dialog_records=[record for record in browser_dialog_records
            if isinstance(record.get('dialog_type'),str) and record.get('dialog_type') in dialog_types and
            isinstance(record.get('disposition'),str) and
            record.get('disposition') in {'dismissed','dismiss_failed','left_open_for_user'}]
        browser_dialog_records=[({**record,'opening_disposition':record['disposition'],
                'disposition':dialog_resolution_by_id[record['dialog_id']]}
            if record.get('dialog_id') in dialog_resolution_by_id else record)
            for record in browser_dialog_records]
        analysis_evidence={
            'schema':'bba-task-analysis-evidence-v3',
            'source':project_source_analysis(event_pairs),
            'http':project_http_history(event_pairs),
            'http_interception':project_browser_interceptions(rows),
            'browser_actions':project_browser_actions(rows,task_id=task_id,
                current_capture_id=latest_capture_id),
            'browser_dialogs':{'state':'observed' if browser_dialog_records else 'not_observed',
                'classification':'client_script_effect_not_vulnerability_evidence',
                'dialog_count':len(browser_dialog_records),
                'dismissed_count':sum(record['disposition']=='dismissed' for record in browser_dialog_records),
                'dismiss_failed_count':sum(record['disposition']=='dismiss_failed' for record in browser_dialog_records),
                'left_open_count':sum(record['disposition']=='left_open_for_user' for record in browser_dialog_records),
                'events':browser_dialog_records[-20:],
                'truncated':len(browser_dialog_records)>20},
            'relationship_limit':'A request may be linked to a persisted source capture only by the desktop client’s exact current main-frame binding; this client observation does not identify the initiating script or backend handler, prove data flow, or establish a vulnerability.',
        }
        repository_evidence = project_repository_evidence(task, rows)
        from .dependency_snapshot import project_dependency_evidence
        dependency_evidence = project_dependency_evidence(task, rows,
            window_complete=task['revision'] <= MAX_TASK_EVENT_WINDOW)
        joined_binding = project_joined_evidence_binding(task, rows, repository_evidence,
            dependency_evidence=dependency_evidence)
        analysis_evidence['joined_evidence_binding'] = joined_binding
        if repository_evidence['state'] != 'not_observed' or any(
                row.get('type') == 'joined_route_dispatch_attestation' for row in rows):
            from .joined_route_dispatch import project_route_dispatch_evidence
            source_rows = [row for row in rows if row.get('type') == 'repository_source_analysis' and
                row.get('sequence') == repository_evidence.get('source_event_sequence')]
            route_inventory = (source_rows[0].get('payload', {}).get('route_inventory')
                if len(source_rows) == 1 and isinstance(source_rows[0].get('payload'), dict) else None)
            analysis_evidence['route_dispatch'] = project_route_dispatch_evidence(
                task, rows, repository_evidence, joined_binding, route_inventory)
            from .repository_evidence_projection import project_fixture_dispatch_candidate_associations
            analysis_evidence['fixture_dispatch_candidate_associations'] = \
                project_fixture_dispatch_candidate_associations(
                    analysis_evidence['route_dispatch'], repository_evidence)
        if repository_evidence['state'] != 'not_observed':
            analysis_evidence['repository'] = repository_evidence
        if dependency_evidence['state'] != 'not_observed':
            analysis_evidence['dependencies'] = dependency_evidence
        model_rows=[r['payload'] for r in rows if r['type']=='model_forward_receipts']
        oracle_rows=[r['payload'] for r in rows if r['type']=='oracle_report']
        deepseek_chat_rows=[r['payload'] for r in rows if r['type']=='deepseek_chat_completed']
        deepseek_chat_failures=[r['payload'] for r in rows if r['type']=='deepseek_chat_failed']
        deepseek_plan_rows=[r['payload'] for r in rows if r['type']=='deepseek_agent_plan_completed']
        deepseek_plan_failures=[r['payload'] for r in rows if r['type']=='deepseek_agent_plan_failed']
        deepseek_tool_rows=[r['payload'] for r in rows if r['type']=='deepseek_agent_tool_completed']
        deepseek_tool_failures=[r['payload'] for r in rows if r['type']=='deepseek_agent_tool_failed']
        active_probe_summaries=[r['payload'] for r in rows if r['type']=='active_probe_summary']
        # Which parameter was probed is the product mainline, but the summary schema only
        # ever carried lane/count data.  Derive a raw-free role projection from the very
        # observations the summaries already bound, plus the user-confirmed replay
        # observations, so nothing new is measured and no name leaves this boundary.
        from .audit_param_role import project_from_task_rows, project_from_form_topology
        parameter_roles=project_from_task_rows(rows, task_id)
        # Fall back to the page review when no request was observed.
        #
        # `project_from_task_rows` reads HTTP observations, so a task that only had its
        # page captured reported `parameter_count: 0` even when the page carried 21 forms
        # with 20 named controls. That is true about the requests and misleading about the
        # page. The fallback keeps the two facts apart: it fires only when the request
        # lane produced nothing, and its payload says the roles came from form control
        # shapes rather than from a submitted request.
        if parameter_roles.get('state') == 'not_observed' and analysis_evidence:
            form_roles, _reasons = project_from_form_topology(analysis_evidence)
            if form_roles.get('state') != 'not_observed':
                parameter_roles = {**form_roles,
                    'derived_from': 'page_form_control_shapes',
                    'limit': ('Roles come from the shape of the control names a page review '
                        'recorded, not from a submitted request. Nothing here shows that any '
                        'field is sent, reachable, or reaches a sink.')}
        sql_feedback_preflight_rebounds=[{**r['payload'],'task_id':task_id}
            for r in rows if r['type']=='sql_feedback_preflight_rebound' and isinstance(r['payload'],dict)]
        abstract_plan_events=[r['payload'] for r in rows if r['type']=='abstract_plan']
        abstract_feedback_events=[r['payload'] for r in rows if r['type']=='abstract_feedback_plan']
        abstract_plan_rows=[_abstract_receipt_event_body(payload) for payload in abstract_plan_events]
        abstract_feedback_rows=[_abstract_receipt_event_body(payload) for payload in abstract_feedback_events]
        abstract_plan_envelopes=[envelope for payload in abstract_plan_events
            if (envelope:=_abstract_receipt_envelope(payload)) is not None]
        abstract_feedback_envelopes=[envelope for payload in abstract_feedback_events
            if (envelope:=_abstract_receipt_envelope(payload)) is not None]
        abstract_feedback_failures=[r['payload'] for r in rows if r['type']=='abstract_feedback_plan_failed']
        latest_oracle=oracle_rows[-1] if oracle_rows else None
        if latest_oracle is None:
            verdict={'status':'not_evaluated','reason':'independent_oracle_pending'}
        elif latest_oracle.get('oracle_suite_schema') in {
                'matched_control_suite_v1','prototype_object_effect_suite_v1'}:
            verdict=latest_oracle
        elif latest_oracle.get('status')=='confirmed_positive':
            verdict={'status':'candidate','reason':'matched_control_suite_required',
                'effect_observation':'confirmed_positive','effect_type':latest_oracle.get('effect_type'),
                'evidence_sha256':latest_oracle.get('evidence_sha256',[]),
                'evaluation_task_count':len(set(latest_oracle.get('task_ids',[]))),
                'finding_authority':False}
        elif latest_oracle.get('status')=='matched_negative':
            verdict={'status':'not_evaluated','reason':'matched_control_suite_required',
                'control_observation':'matched_negative','effect_type':latest_oracle.get('effect_type'),
                'evidence_sha256':latest_oracle.get('evidence_sha256',[]),
                'finding_authority':False}
        else:
            verdict=latest_oracle
        oracle_observations=[{'status':row.get('status','incomplete'),
            'effect_type':row.get('effect_type'),
            'evidence_sha256':row.get('evidence_sha256',[]),
            'task_count':len(set(row.get('task_ids',[]))) if isinstance(row.get('task_ids'),list) else 0,
            'matched_control_suite':row.get('oracle_suite_schema') in {
                'matched_control_suite_v1','prototype_object_effect_suite_v1'},
            'oracle_suite_schema':row.get('oracle_suite_schema')}
            for row in oracle_rows]
        from .audit_structured_report import project_structured_effect_assessment
        structured_effect_assessment=project_structured_effect_assessment(
            task,latest_oracle,event_pairs,analysis_evidence)
        # "Which parameter" and "where the page writes" are two different facts.  The
        # second one only exists as a static page review, so it is projected separately
        # and its payload states that no parameter→sink linkage is established.
        from .audit_param_role import project_injection_surfaces_from_analysis
        injection_surfaces=project_injection_surfaces_from_analysis(analysis_evidence)
        session_import = project_session_import(rows)
        return {'task_id':task_id,'task_status':task['status'],'revision':task['revision'],
            # Both lanes belong here. `model_forward_receipts` is the older generic lane;
            # `browser_candidate_completed` is the browser source candidate (Model B),
            # which is the only model that actually runs on a page capture. Reporting only
            # the first made a task whose Model B had genuinely forwarded look like
            # "no model ran" -- `model_receipts: []` next to a signed receipt in
            # `browser_candidate_receipts`, which reads as a contradiction.
            'model_receipts':([r for group in model_rows for r in group['receipts']] +
                [r['payload'] for r in rows if r['type']=='browser_candidate_completed']),
            'browser_candidate_receipts':[r['payload'] for r in rows if r['type']=='browser_candidate_completed'],
            'browser_candidate_failures':[{**r['payload'],'task_id':task_id}
                for r in rows if r['type']=='browser_candidate_failed'],
            'deepseek_chat_receipts':deepseek_chat_rows,
            'deepseek_chat_failures':deepseek_chat_failures,
            'deepseek_agent_plan_receipts':deepseek_plan_rows,
            'deepseek_agent_plan_failures':deepseek_plan_failures,
            'deepseek_agent_tool_receipts':deepseek_tool_rows,
            'deepseek_agent_tool_failures':deepseek_tool_failures,
            'active_probe_summaries':active_probe_summaries,
            'parameter_roles':parameter_roles,
            'injection_surfaces':injection_surfaces,
            'sql_feedback_preflight_rebounds':sql_feedback_preflight_rebounds,
            'abstract_plan_receipts':abstract_plan_rows,
            'abstract_feedback_plan_receipts':abstract_feedback_rows,
            'abstract_plan_receipt_envelopes':abstract_plan_envelopes,
            'abstract_feedback_plan_receipt_envelopes':abstract_feedback_envelopes,
            'abstract_feedback_plan_failures':abstract_feedback_failures,
            'verdict':verdict,'oracle_observations':oracle_observations,
            'analysis_evidence':analysis_evidence,
            'structured_effect_assessment':structured_effect_assessment,
            'session_import':session_import,
            'model_authorized_probe':False,'execution_purpose':task['config'].get('execution_purpose','not_started')}
