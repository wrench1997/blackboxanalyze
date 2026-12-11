"""Website task lifecycle API with optional registered-fixture preflight worker."""
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator
from sqlalchemy.exc import SQLAlchemyError
from .audit_task_store import (AuditTaskStore, MissingTask, TaskConflict, TaskError,
                               is_supported_loopback_fixture_origin,
                               origin, task_lane_mode)
from .browser_source_analysis import MAX_SCRIPT_BYTES, MAX_TOTAL_BYTES
from .production_web_mode import AUTHORIZED_PASSIVE_SCOPE_API_VERSION
from .joined_evidence_binding import MAX_ATTESTATION_BYTES
from .joined_route_dispatch import MAX_ROUTE_DISPATCH_BYTES

router = APIRouter(prefix='/api/audit/tasks', tags=['website-audit'])
TASK_LANE_MODE_API_VERSION = 'task-lane-mode-v1'
JOINED_EVIDENCE_BINDING_API_VERSION = 'joined-evidence-binding-v2'
JOINED_ROUTE_DISPATCH_API_VERSION = 'joined-route-dispatch-v1'


def allow_external_targets():
    """外部域名是否允许作为任务目标。

    2026-11-24: 默认允许。设 BBA_ALLOW_EXTERNAL_TARGETS=0 恢复旧的仅本机靶场限制。
    与 desktop/policy.cjs 的 ALLOW_EXTERNAL_TARGETS 是同一个开关，两边必须一致。
    """
    return os.environ.get('BBA_ALLOW_EXTERNAL_TARGETS') != '0'


def _deepseek_provider_status():
    """Report the configured DeepSeek provider without exposing the credential.

    The desktop uses this to label the real transport instead of probing the
    loopback bridge, which is not a prerequisite for the public gateway.
    """
    from .deepseek_provider_binding import ProviderConfigurationError, provider_binding
    try:
        return provider_binding().provider, 'configured'
    except ProviderConfigurationError as error:
        return 'unconfigured', str(error)

class CreateAuditTask(BaseModel):
    model_config = ConfigDict(extra='forbid')
    target_url: str | None = Field(default=None, min_length=1, max_length=2048)
    max_actions: int = Field(default=40, ge=1, le=500)
    mode: Literal['website_frontend_only', 'source_enhanced'] = 'website_frontend_only'
    lane_mode: Literal['source_only', 'website_only', 'joined'] = 'website_only'
    # Required for a non-fixture website. The store canonicalizes and persists
    # the exact passive origin contract before Chromium can bind to the task.
    scope_contract: dict | None = None
    # The workspace folder this task is filed under. Optional: a task created before
    # workspaces existed has none, and a caller that does not care can omit it.
    workspace_id: str | None = Field(default=None, max_length=64)

    @model_validator(mode='after')
    def validate_lane_scope(self):
        if self.lane_mode == 'source_only':
            if self.target_url is not None or self.scope_contract is not None:
                raise ValueError('source_only task must not include website scope')
        elif self.target_url is None:
            raise ValueError('website or joined task requires target_url')
        return self

class ConsumeAuthorizedScopeRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    scope_id: str = Field(min_length=36, max_length=36)
    request_id: str = Field(min_length=36, max_length=36)

class BrowserObservationBatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    batch_id: str = Field(min_length=36, max_length=36)
    observations: list[dict] = Field(min_length=1, max_length=100)

class BrowserActionBatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    batch_id: str = Field(min_length=36, max_length=36)
    records: list[dict] = Field(min_length=1, max_length=100)

class BrowserDialogBatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    batch_id: str = Field(min_length=36, max_length=36)
    records: list[dict] = Field(min_length=1, max_length=100)

class BrowserDialogResolution(BaseModel):
    model_config = ConfigDict(extra='forbid')
    disposition: Literal['dismissed', 'dismiss_failed']

class BrowserResponsePageBinding(BaseModel):
    model_config = ConfigDict(extra='forbid')
    observation_id: str = Field(min_length=36, max_length=36)
    response_page_capture_id: str = Field(min_length=36, max_length=36)
    form_submission_state: Literal['matched_unique', 'ambiguous', 'not_observed'] | None = None
    form_submission_action_id: str | None = Field(default=None, min_length=36, max_length=36)
    request_page_capture_id: str | None = Field(default=None, min_length=36, max_length=36)

class BrowserResponsePageBindingBatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    batch_id: str = Field(min_length=36, max_length=36)
    bindings: list[BrowserResponsePageBinding] = Field(min_length=1, max_length=100)

class BrowserInterceptionBatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    batch_id: str = Field(min_length=36, max_length=36)
    origin: str = Field(min_length=1, max_length=512)
    records: list[dict] = Field(min_length=1, max_length=100)

class BrowserSourceScript(BaseModel):
    model_config = ConfigDict(extra='forbid')
    path: str = Field(min_length=1, max_length=1024)
    # Pydantic's max_length counts characters; BrowserSourceCapture also enforces
    # the shared UTF-8 byte limits below before the task store analyzes a bundle.
    source: str = Field(max_length=MAX_SCRIPT_BYTES)
    # `external_script` is a script the page loaded from a URL. Its path is a synthetic
    # receipt key (`/__external__/script/N.js`) and the real address travels in the
    # capture's `external_scripts`, so a path can never be mistaken for a fetched URL.
    source_kind: Literal['dom_inline_script', 'runtime_url_missing_main_frame',
                         'external_script'] | None = None


class ExternalScriptRef(BaseModel):
    """Provenance for one `external_script` entry: which URL the text came from."""

    model_config = ConfigDict(extra='forbid')
    # The URL as the page referenced it, resolved against the page URL. Absolute only:
    # a relative reference is the page's own business, and accepting one here would let a
    # caller claim a same-origin script it never fetched.
    url: str = Field(min_length=1, max_length=2048)
    # `same_origin` when the URL resolves to the task's origin, `cross_origin` otherwise.
    # Recorded, not enforced: a cross-origin bundle is the normal case on a real site.
    origin_relation: Literal['same_origin', 'cross_origin'] = 'same_origin'


class RepositorySourceFile(BaseModel):
    model_config = ConfigDict(extra='forbid')
    path: str = Field(min_length=1, max_length=512)
    source: str = Field(max_length=128 * 1024)


class RepositorySourceAuthorization(BaseModel):
    model_config = ConfigDict(extra='forbid')
    authorization_id: str = Field(min_length=36, max_length=36)
    confirmed: Literal[True]
    confirmation_surface: Literal['native_main_dialog']


class RepositorySourceSelection(BaseModel):
    model_config = ConfigDict(extra='forbid')
    selection_id: str = Field(min_length=36, max_length=36)
    repository_root_binding_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    source_authorization: RepositorySourceAuthorization
    files: list[RepositorySourceFile] = Field(min_length=1, max_length=48)


class RepositoryDependencyFile(BaseModel):
    model_config = ConfigDict(extra='forbid')
    path: str = Field(min_length=1, max_length=32)
    source: str = Field(max_length=1024 * 1024)


class RepositoryDependencySelection(BaseModel):
    model_config = ConfigDict(extra='forbid')
    selection_id: str = Field(min_length=36, max_length=36)
    repository_root_binding_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    source_authorization: RepositorySourceAuthorization
    files: list[RepositoryDependencyFile] = Field(min_length=1, max_length=2)

    @model_validator(mode='after')
    def bound_dependency_selection(self):
        try:
            size = len(json.dumps([row.model_dump() for row in self.files], ensure_ascii=False,
                separators=(',', ':'), allow_nan=False).encode('utf-8'))
        except (TypeError, ValueError, UnicodeError):
            raise ValueError('invalid_dependency_selection_encoding') from None
        if size > 3 * 1024 * 1024:
            raise ValueError('dependency_selection_too_large')
        return self

class JoinedBuildDeploymentAttestationRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    attestation: dict

    @model_validator(mode='after')
    def bound_attestation_size(self):
        try:
            size = len(json.dumps(self.attestation, sort_keys=True, separators=(',', ':'),
                ensure_ascii=True, allow_nan=False).encode('ascii'))
        except (TypeError, ValueError, UnicodeError):
            raise ValueError('invalid_joined_attestation_encoding') from None
        if size > MAX_ATTESTATION_BYTES:
            raise ValueError('joined_attestation_too_large')
        return self

class JoinedRouteDispatchAttestationRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    attestation: dict

    @model_validator(mode='after')
    def bounded_route_dispatch_attestation(self):
        try:
            size = len(json.dumps(self.attestation, sort_keys=True, separators=(',', ':'),
                ensure_ascii=True, allow_nan=False).encode('ascii'))
        except (TypeError, ValueError, UnicodeError):
            raise ValueError('invalid_joined_route_dispatch_encoding') from None
        if size > MAX_ROUTE_DISPATCH_BYTES:
            raise ValueError('joined_route_dispatch_too_large')
        return self

class BrowserSourceCapture(BaseModel):
    model_config = ConfigDict(extra='forbid')
    capture_id: str = Field(min_length=36, max_length=36)
    origin: str = Field(min_length=1, max_length=512)
    page_path: str = Field(min_length=1, max_length=1024)
    dom: dict[str, StrictInt]
    document_structure: dict | None = None
    navigation: dict | None = None
    navigation_candidates: list[dict] | None = Field(default=None, max_length=64)
    script_dom_binding: dict | None = None
    scripts: list[BrowserSourceScript] = Field(max_length=32)
    # Where each external script came from. Parallel to the `external_script` entries in
    # `scripts`, in the same order: index i of this list describes the script whose path
    # is `/__external__/script/{i+1}.js`. Kept separate from `scripts` because the URL is
    # provenance, not source text, and mixing the two let a caller smuggle a URL into a
    # field the analyzer treats as code.
    external_scripts: list[ExternalScriptRef] | None = Field(default=None, max_length=32)
    # What the page says and what it shows. Optional because a capture taken before these
    # existed is still valid; when present they are the only fields that carry readable
    # page content, and every other field is a shape or a count.
    text: dict | None = None
    images: dict | None = None
    omitted_script_count: StrictInt = Field(ge=0, le=100000)

    @model_validator(mode='after')
    def validate_source_byte_capacity(self):
        total = 0
        for script in self.scripts:
            try:
                size = len(script.source.encode('utf-8'))
            except UnicodeEncodeError:
                raise ValueError('invalid_source_encoding') from None
            if size > MAX_SCRIPT_BYTES:
                raise ValueError('source_script_capacity_exceeded')
            total += size
            if total > MAX_TOTAL_BYTES:
                raise ValueError('source_bundle_capacity_exceeded')
        return self

class ControlAuditTask(BaseModel):
    model_config = ConfigDict(extra='forbid')
    expected_revision: int | None = Field(default=None, ge=1)
    # Active preflight may only start from a capture made by this task's
    # visible Electron BrowserView; legacy evaluator callers omit it.
    visible_capture: BrowserSourceCapture | None = None

class ReconcileInterruptedTask(BaseModel):
    model_config = ConfigDict(extra='forbid')
    expected_revision: StrictInt = Field(ge=1)

class DeepSeekChatMessage(BaseModel):
    model_config = ConfigDict(extra='forbid')
    role: Literal['user', 'assistant']
    content: str = Field(min_length=1, max_length=1000000)

class DeepSeekTaskChatRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    turn_id: str = Field(min_length=36, max_length=36)
    # The API accepts more turns than the model window on purpose: the server compacts
    # them (see `deepseek_task_chat.normalize_messages`). Rejecting at 16 here meant the
    # compaction code was unreachable -- turn 17 failed at validation, before any of it
    # ran. The cap below is a transport guard against a pathological payload, not the
    # working limit.
    messages: list[DeepSeekChatMessage] = Field(min_length=1, max_length=512)
    # Where in the model's context window to start compacting, as a percentage. The
    # desktop settings panel writes it; 0 or absent means "use the server default".
    compact_at_percent: int | None = Field(default=None, ge=0, le=100)

    @model_validator(mode='after')
    def validate_conversation(self):
        import uuid
        try:
            if str(uuid.UUID(self.turn_id)) != self.turn_id:
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError('invalid_chat_turn_id') from None
        expected = 'user'
        for message in self.messages:
            if message.role != expected:
                raise ValueError('invalid_chat_turn_order')
            expected = 'assistant' if expected == 'user' else 'user'
        if self.messages[-1].role != 'user':
            raise ValueError('chat_turn_must_end_with_user')
        # No total-length rejection: a long history is compacted, not refused. Only a
        # single message is size-checked, and that check truncates rather than raising.
        return self

class DeepSeekTaskPlanRequest(DeepSeekTaskChatRequest):
    """Same bounded text contract, but response is a validated abstract plan."""

class VisibleBrowserExecutionClaim(BaseModel):
    model_config = ConfigDict(extra='forbid')
    command_id: str = Field(min_length=36, max_length=36,
        pattern=r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')

class VisibleBrowserExecutionResult(BaseModel):
    model_config = ConfigDict(extra='forbid')
    command_id: str = Field(min_length=36, max_length=36,
        pattern=r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')
    command_token: str = Field(min_length=64, max_length=64, pattern=r'^[0-9a-f]{64}$')
    status: Literal['completed', 'not_started', 'outcome_unknown']
    observation: dict | None = None
    failure_class: Literal['browser_unavailable', 'task_state_changed', 'target_mismatch',
        'page_precondition_failed', 'source_hash_mismatch', 'unsupported_command',
        'browser_result_timeout', 'browser_execution_unknown'] | None = None

    @model_validator(mode='after')
    def validate_execution_result(self):
        if self.status == 'completed':
            if self.observation is None or self.failure_class is not None:
                raise ValueError('invalid_browser_execution_result')
        elif self.observation is not None or self.failure_class is None:
            raise ValueError('invalid_browser_execution_result')
        return self

class VisibleBrowserHttpExecutionResult(BaseModel):
    model_config = ConfigDict(extra='forbid')
    command_id: str = Field(min_length=36, max_length=36,
        pattern=r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')
    command_token: str = Field(min_length=64, max_length=64, pattern=r'^[0-9a-f]{64}$')
    status: Literal['completed', 'not_started', 'outcome_unknown']
    response: dict | None = None
    failure_class: Literal['browser_unavailable', 'task_state_changed', 'target_mismatch',
        'browser_session_mismatch',
        'page_precondition_failed', 'unsupported_command', 'request_body_limit',
        'response_limit_exceeded', 'browser_redirect_rejected',
        'browser_result_timeout', 'browser_execution_unknown'] | None = None

    @model_validator(mode='after')
    def validate_http_result(self):
        if self.status == 'completed':
            if self.response is None or self.failure_class is not None:
                raise ValueError('invalid_browser_http_result')
            allowed = {'status_code', 'final_url', 'redirected', 'headers', 'body_b64',
                'body_sha256', 'request_sha256'}
            if set(self.response) != allowed:
                raise ValueError('invalid_browser_http_response')
            if (type(self.response.get('status_code')) is not int or
                    not 100 <= self.response['status_code'] <= 599 or
                    not isinstance(self.response.get('final_url'), str) or
                    len(self.response['final_url']) > 2048 or
                    type(self.response.get('redirected')) is not bool or
                    not isinstance(self.response.get('headers'), dict) or
                    not isinstance(self.response.get('body_b64'), str) or
                    len(self.response['body_b64']) > 87384 or
                    not isinstance(self.response.get('body_sha256'), str) or
                    not re.fullmatch(r'[0-9a-f]{64}', self.response['body_sha256']) or
                    not isinstance(self.response.get('request_sha256'), str) or
                    not re.fullmatch(r'[0-9a-f]{64}', self.response['request_sha256'])):
                raise ValueError('invalid_browser_http_response')
        elif self.response is not None or self.failure_class is None:
            raise ValueError('invalid_browser_http_result')
        return self

class DeepSeekAgentToolResult(BaseModel):
    model_config = ConfigDict(extra='forbid')
    turn_id: str = Field(min_length=36, max_length=36)
    status: Literal['completed', 'failed']
    tool_name: Literal['analyze_current_page', 'inspect_http_history', 'navigate_safe_link',
        'query_source_candidates', 'run_authorized_preflight'] | None = None
    capture_id: str | None = Field(default=None, min_length=36, max_length=36)
    source_capture_id: str | None = Field(default=None, min_length=36, max_length=36)
    link_id: str | None = Field(default=None, min_length=6, max_length=12, pattern=r'^link_[1-9][0-9]{0,3}$')
    selection_sha256: str | None = Field(default=None, min_length=64, max_length=64, pattern=r'^[0-9a-f]{64}$')
    offset: StrictInt | None = Field(default=None, ge=32, le=192)
    limit: StrictInt | None = Field(default=None, ge=8, le=8)
    failure_class: Literal['source_analysis_failed', 'http_history_unavailable', 'task_state_changed',
        'browser_unavailable', 'safe_navigation_candidate_stale', 'safe_navigation_candidate_unavailable',
        'safe_navigation_target_out_of_scope', 'browser_navigation_failed', 'source_candidates_stale_or_unavailable', 'preflight_unavailable',
        'preflight_start_rejected', 'preflight_outcome_unknown', 'preflight_failed'] | None = None

def get_audit_store():
    # Lazy reuse of existing configured engine; no automatic DDL or migration.
    from .db.session import engine
    return AuditTaskStore(engine)

def get_preflight_service(request:Request,store=Depends(get_audit_store)):
    service=getattr(request.app.state,'audit_preflight_service',None)
    if service is not None:
        if service.store.engine is not store.engine:
            raise HTTPException(409,'preflight_service_store_mismatch')
        return service
    # Active dispatch is an explicit evaluator-only opt-in. Never attach it to
    # the configured production database or to a user-owned persistent store.
    if os.environ.get('BBA_LOCAL_MATCHED_FIXTURE_AUTOMATION')!='1':return None
    url=getattr(store.engine,'url',None)
    database=getattr(url,'database',None)
    if not url or url.get_backend_name()!='sqlite' or not database or database==':memory:':
        raise HTTPException(400,'local_fixture_automation_requires_temp_sqlite')
    db_path=Path(database).resolve()
    temp_root=Path(tempfile.gettempdir()).resolve()
    try:db_path.relative_to(temp_root)
    except ValueError:raise HTTPException(400,'local_fixture_automation_requires_temp_sqlite') from None
    from .audit_preflight_worker import PreflightWorkerService
    from .audit_browser_execution import VisibleBrowserExecutionBroker
    from .audit_browser_http_execution import VisibleBrowserHttpExecutionBroker
    service=PreflightWorkerService(store,temp_root/'bba-local-fixture-preflight-logs',
        dispatch_local_fixture_probes=True,
        browser_execution_broker=VisibleBrowserExecutionBroker(),
        browser_http_execution_broker=VisibleBrowserHttpExecutionBroker())
    request.app.state.audit_preflight_service=service
    return service

def call(operation):
    try: return operation()
    except MissingTask: raise HTTPException(404, 'task_not_found') from None
    except TaskConflict as e: raise HTTPException(409, str(e)) from None
    except TaskError as e: raise HTTPException(400, str(e)) from None
    except SQLAlchemyError: raise HTTPException(503, 'audit_storage_unavailable') from None

def task_lane_schema_ready(store):
    from sqlalchemy import inspect
    try:
        columns = {row['name']: row for row in inspect(store.engine).get_columns('audit_tasks')}
    except SQLAlchemyError:
        return False
    return ('lane_mode' in columns and 'target_origin' in columns and
            columns['target_origin'].get('nullable') is True)

def require_website_lane(store, task_id):
    task = call(lambda: store.get(task_id))
    if task_lane_mode(task) == 'source_only':
        raise HTTPException(409, 'website_lane_required')
    return task

class SessionImportRequest(BaseModel):
    """One session-import request.

    Deliberately has no ``origin`` field: the origin belongs to the persisted
    task, and ``task_session_intake.validate_request`` rejects a payload that
    tries to supply one.  ``cookies`` exists only for the ``cookie_jar`` mode
    and is never echoed back or stored.
    """
    model_config = ConfigDict(extra='forbid')

    mode: Literal['in_app_login', 'cookie_jar', 'browser_profile']
    consent: bool = False
    profile_handle: str | None = Field(None, min_length=8, max_length=64)
    cookies: list[dict] | None = None

def _session_error(error) -> HTTPException:
    """Map an allowlisted intake code onto a 4xx without leaking internals."""
    code = str(error).split(':', 1)[0]
    from .task_session_intake import FAILURE_CODES
    if code not in FAILURE_CODES:
        code = 'session_import_failed'
    return HTTPException(400, code)

@router.get('/session/profiles')
def list_session_profiles(response: Response):
    """Which browser profiles could be imported, as abstraction-only records.

    Returns no filesystem path and opens no cookie database.
    """
    from . import task_session_intake
    from .browser_profile_directory import ProfileDirectoryError

    response.headers['Cache-Control'] = 'no-store'
    try:
        return task_session_intake.profiles_payload()
    except ProfileDirectoryError as error:
        raise _session_error(error) from None

@router.post('/{task_id}/session/import')
def import_task_session(task_id: str, body: SessionImportRequest, response: Response,
                        store=Depends(get_audit_store)):
    """Read one origin's session for this task and hand it to the caller once.

    The response carries the scoped cookies so the desktop can install them into
    the task's isolated browser partition; it is marked ``no-store`` and must
    never be logged.  Only the returned ``audit`` projection may be persisted.
    """
    from . import task_session_intake
    from .browser_profile_directory import ProfileDirectoryError

    response.headers['Cache-Control'] = 'no-store'
    task = call(lambda: store.get(task_id))
    lane = task_lane_mode(task)
    if lane == 'source_only':
        raise HTTPException(409, 'source_only_task_has_no_session')
    # ``store.get`` returns a dict, not an ORM object.
    target_origin = task.get('target_origin')
    if not isinstance(target_origin, str) or not target_origin:
        raise HTTPException(409, 'website_origin_required')

    try:
        material = task_session_intake.intake(
            request=body.model_dump(exclude_none=True),
            origin=target_origin,
            lane=lane,
        )
    except (task_session_intake.SessionIntakeError, ProfileDirectoryError) as error:
        raise _session_error(error) from None

    audit = task_session_intake.audit_record(material)
    # Recording is part of the contract, not a side effect: the model's auth
    # axis is read from this event, so an import that could not be recorded is
    # reported instead of silently leaving the model "unauthenticated".
    stored_task, stored_audit, duplicate = call(
        lambda: store.record_session_import(task_id, audit))

    return {
        'schema': task_session_intake.SCHEMA + '.response',
        'task_id': str(task.get('id') or task_id),
        'origin': material['origin'],
        'mode': material['mode'],
        'cookies': material['cookies'],
        'audit': stored_audit,
        # The recorded class is what the model will later see; saying so here
        # keeps the UI honest about what was actually persisted.
        'recorded_event': {'kind': 'session_import_observed',
                           'duplicate': bool(duplicate),
                           'revision': stored_task.get('revision')},
    }

@router.get('/health')
def task_service_health(store=Depends(get_audit_store)):
    """Read-only readiness probe that does not load or expose any task data."""
    from sqlalchemy import inspect, text
    from .deepseek_task_planner import PLAN_CONTRACT_VERSION
    from .joined_evidence_binding import trusted_key_store
    from .joined_route_dispatch import route_trace_trust_store
    try:
        with store.engine.connect() as connection:
            present = set(inspect(connection).get_table_names())
            required = {'audit_tasks', 'audit_actions', 'audit_events'}
            missing = sorted(required - present)
            if missing:
                raise HTTPException(503, {'code': 'audit_schema_unready',
                    'missing_tables': missing})
            connection.execute(text('SELECT 1'))
    except HTTPException:
        raise
    except SQLAlchemyError:
        raise HTTPException(503, {'code': 'audit_storage_unavailable'}) from None
    provider_id, provider_status = _deepseek_provider_status()
    return {'status': 'ready', 'planner_contract_version': PLAN_CONTRACT_VERSION,
        'deepseek_provider': provider_id,
        'deepseek_provider_status': provider_status,
        'authorized_passive_scope_api_version': AUTHORIZED_PASSIVE_SCOPE_API_VERSION,
        'task_lane_mode_api_version': TASK_LANE_MODE_API_VERSION,
        'task_lane_schema_status': 'current' if task_lane_schema_ready(store) else 'migration_required',
        'joined_evidence_binding_api_version': JOINED_EVIDENCE_BINDING_API_VERSION,
        'joined_attestation_verifier_status': trusted_key_store()['state'],
        'joined_route_dispatch_api_version': JOINED_ROUTE_DISPATCH_API_VERSION,
        'joined_route_trace_trust_status': route_trace_trust_store()['state']}

@router.post('', status_code=202)
def create_task(body: CreateAuditTask, store=Depends(get_audit_store)):
    if not task_lane_schema_ready(store):
        raise HTTPException(503, 'task_lane_migration_required')
    if body.lane_mode != 'source_only' and body.scope_contract is None:
        target_origin = call(lambda: origin(body.target_url))
        # 2026-11-24: 外部域名默认放行，不再强制要求授权范围契约。
        # 设 BBA_ALLOW_EXTERNAL_TARGETS=0 恢复旧行为（只接受本机靶场 origin）。
        if not allow_external_targets() and not is_supported_loopback_fixture_origin(target_origin):
            raise HTTPException(400, 'authorized_scope_required')
    return call(lambda: store.create(**body.model_dump()))

class AttachWorkspaceRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    workspace_id: str = Field(min_length=1, max_length=64)


@router.post('/{task_id}/workspace')
def attach_workspace(task_id: str, body: AttachWorkspaceRequest,
                     store=Depends(get_audit_store)):
    """File a task under a workspace folder.

    This is a filing decision, not a scope change: it records where the evidence belongs and
    touches nothing about what the task may reach. Idempotent, because a retry after a
    dropped response must not fail.
    """
    return call(lambda: store.attach_workspace(task_id, body.workspace_id))


@router.get('/{task_id}/scope/budget')
def get_scope_budget(task_id: str, scope_id: str = Query(min_length=36, max_length=36),
                     store=Depends(get_audit_store)):
    return call(lambda: store.scope_budget_status(task_id, scope_id))

@router.post('/{task_id}/scope/consume')
def consume_scope_request(task_id: str, body: ConsumeAuthorizedScopeRequest,
                          store=Depends(get_audit_store)):
    return call(lambda: store.consume_scope_request(task_id, body.scope_id, body.request_id))

@router.get('/{task_id}/scope/navigation-budget')
def get_scope_navigation_budget(task_id: str, scope_id: str = Query(min_length=36, max_length=36),
                                store=Depends(get_audit_store)):
    return call(lambda: store.scope_navigation_budget_status(task_id, scope_id))

@router.post('/{task_id}/scope/navigation-consume')
def consume_scope_navigation(task_id: str, body: ConsumeAuthorizedScopeRequest,
                             store=Depends(get_audit_store)):
    return call(lambda: store.consume_scope_navigation(task_id, body.scope_id, body.request_id))

@router.get('')
def list_tasks(limit: int = Query(100, ge=1, le=100), offset: int = Query(0, ge=0),
               store=Depends(get_audit_store)):
    rows = call(lambda: store.list_tasks(limit=limit, offset=offset))
    return {'tasks': rows, 'next_offset': offset + len(rows)}

@router.get('/{task_id}')
def get_task(task_id: str, store=Depends(get_audit_store)):
    return call(lambda: store.get(task_id))

@router.get('/{task_id}/events')
def task_events(task_id: str, after: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500), store=Depends(get_audit_store)):
    rows = call(lambda: store.event_list(task_id, after, limit))
    return {'events': rows, 'next_cursor': rows[-1]['sequence'] if rows else after}

@router.get('/{task_id}/actions')
def task_actions(task_id: str, store=Depends(get_audit_store)):
    return {'actions': call(lambda: store.action_list(task_id))}

@router.get('/{task_id}/events/stream')
async def task_event_stream(task_id:str,request:Request,after:int=Query(0,ge=0),store=Depends(get_audit_store)):
    from starlette.concurrency import run_in_threadpool
    from .audit_event_stream import resume_cursor,stream_events
    cursor=call(lambda:resume_cursor(after,request.headers.get('last-event-id')))
    task=await run_in_threadpool(call,lambda:store.get(task_id))
    if cursor>task['revision']:raise HTTPException(409,'event_cursor_ahead')
    return StreamingResponse(stream_events(store,task_id,cursor,request),media_type='text/event-stream',
        headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})

@router.get('/{task_id}/report')
def task_report(task_id: str,store=Depends(get_audit_store)):
    return call(lambda:store.report(task_id))

@router.post('/{task_id}/recover-interrupted')
def recover_interrupted_task(task_id: str,body: ReconcileInterruptedTask,
                             store=Depends(get_audit_store)):
    """Reconcile an interrupted task only after its worker/action leases expire."""
    return call(lambda:store.reconcile_interrupted_task(task_id,
        expected_revision=body.expected_revision))

@router.post('/{task_id}/observations')
def record_browser_observations(task_id: str, body: BrowserObservationBatch,
                                store=Depends(get_audit_store)):
    task, duplicate = call(lambda: store.record_browser_observations(
        task_id, body.batch_id, body.observations))
    return {'task': task, 'duplicate': duplicate,
            'count': len(body.observations), 'classification': 'client_observation_not_vulnerability_evidence'}

class PageFreezeRequest(BaseModel):
    enabled: bool
    reason: str | None = None


@router.post('/{task_id}/page-freeze')
def request_page_freeze(task_id: str, body: PageFreezeRequest, store=Depends(get_audit_store)):
    """Ask the desktop to hold (or release) the page it is showing for this task."""
    task, payload = call(lambda: store.record_page_freeze(task_id, body.enabled, body.reason))
    return {'task': task, 'directive': payload,
            'classification': payload['classification']}


@router.post('/{task_id}/browser-actions')
def record_browser_actions(task_id: str, body: BrowserActionBatch,
                            store=Depends(get_audit_store)):
    task, duplicate = call(lambda: store.record_browser_actions(
        task_id, body.batch_id, body.records))
    return {'task': task, 'duplicate': duplicate, 'count': len(body.records),
            'classification': 'client_action_observation_not_vulnerability_evidence'}

@router.post('/{task_id}/browser-dialogs')
def record_browser_dialogs(task_id: str, body: BrowserDialogBatch,
                           store=Depends(get_audit_store)):
    task, duplicate = call(lambda: store.record_browser_dialogs(
        task_id, body.batch_id, body.records))
    return {'task': task, 'duplicate': duplicate, 'count': len(body.records),
            'classification': 'client_script_effect_not_vulnerability_evidence'}

@router.post('/{task_id}/browser-dialogs/{dialog_id}/resolution')
def record_browser_dialog_resolution(task_id: str, dialog_id: str,
                                     body: BrowserDialogResolution,
                                     store=Depends(get_audit_store)):
    task, duplicate = call(lambda: store.record_browser_dialog_resolution(
        task_id, dialog_id, body.disposition))
    return {'task': task, 'duplicate': duplicate,
            'classification': 'client_script_effect_not_vulnerability_evidence'}

@router.post('/{task_id}/response-page-bindings')
def record_browser_response_page_bindings(task_id: str, body: BrowserResponsePageBindingBatch,
                                          store=Depends(get_audit_store)):
    task, duplicate = call(lambda: store.record_browser_response_page_bindings(
        task_id, body.batch_id, [item.model_dump() for item in body.bindings]))
    return {'task': task, 'duplicate': duplicate, 'count': len(body.bindings),
            'classification': 'client_observation_not_vulnerability_evidence'}

@router.post('/{task_id}/interceptions')
def record_browser_interceptions(task_id: str, body: BrowserInterceptionBatch,
                                 store=Depends(get_audit_store)):
    task, duplicate = call(lambda: store.record_browser_interceptions(
        task_id, body.batch_id, body.origin, body.records))
    return {'task': task, 'duplicate': duplicate, 'count': len(body.records),
            'classification': 'client_interception_not_vulnerability_evidence'}

@router.post('/{task_id}/source-analysis')
def analyze_browser_source(task_id: str, body: BrowserSourceCapture, store=Depends(get_audit_store)):
    task, analysis, duplicate = call(lambda: store.record_browser_source(task_id, body.model_dump(exclude_none=True)))
    return {'task': task, 'analysis': analysis, 'duplicate': duplicate}


class ProbeEvidenceRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    track: Literal['code_risk', 'site_exploitability']
    half: Literal['white_box', 'black_box']
    observation: dict


@router.post('/{task_id}/probe-evidence')
def record_probe_evidence(task_id: str, body: ProbeEvidenceRequest,
                          store=Depends(get_audit_store)):
    """Record one half of one finding track.

    The response says what was stored, not what it means: whether the half counts is decided
    by the report projection, from the same rules the interface shows.
    """
    task, payload = call(lambda: store.record_probe_evidence(
        task_id, body.track, body.half, body.observation))
    return {'task': task, 'recorded': payload,
            'classification': 'client_observation_not_vulnerability_evidence'}


@router.post('/{task_id}/repository-source-analysis')
def analyze_repository_source(task_id: str, body: RepositorySourceSelection, store=Depends(get_audit_store)):
    task, analysis, duplicate = call(lambda: store.record_repository_source(
        task_id, body.selection_id, [row.model_dump() for row in body.files],
        source_authorization=body.source_authorization.model_dump(),
        repository_root_binding_sha256=body.repository_root_binding_sha256))
    return {'task': task, 'analysis': analysis, 'duplicate': duplicate}


@router.post('/{task_id}/repository-dependency-analysis')
def analyze_repository_dependencies(task_id: str, body: RepositoryDependencySelection,
                                    store=Depends(get_audit_store)):
    task, analysis, duplicate = call(lambda: store.record_repository_dependencies(
        task_id, body.selection_id, [row.model_dump() for row in body.files],
        source_authorization=body.source_authorization.model_dump(),
        repository_root_binding_sha256=body.repository_root_binding_sha256))
    return {'task': task, 'analysis': analysis, 'duplicate': duplicate}

@router.post('/{task_id}/joined-build-deployment-attestation')
def record_joined_build_deployment_attestation(task_id: str,
        body: JoinedBuildDeploymentAttestationRequest, store=Depends(get_audit_store)):
    task, duplicate, verification = call(lambda: store.record_joined_build_deployment_attestation(
        task_id, body.attestation))
    return {'task': task, 'duplicate': duplicate,
        'verification': {key: verification.get(key) for key in (
            'state', 'attestation_sha256', 'trust_store_sha256', 'signer_key_id')}}

@router.post('/{task_id}/joined-route-dispatch-attestation')
def record_joined_route_dispatch_attestation(task_id: str,
        body: JoinedRouteDispatchAttestationRequest, store=Depends(get_audit_store)):
    task, duplicate, verification = call(lambda: store.record_joined_route_dispatch_attestation(
        task_id, body.attestation))
    return {'task': task, 'duplicate': duplicate,
        'verification': {key: verification.get(key) for key in (
            'state', 'attestation_sha256', 'trust_store_sha256', 'signer_key_id',
            'route_ref', 'handler_ref', 'method', 'status')}}

@router.get('/{task_id}/target-graph')
def browser_target_graph(task_id: str, store=Depends(get_audit_store)):
    return call(lambda: store.browser_target_graph(task_id))

@router.post('/{task_id}/source-model-b')
def browser_source_model_b(task_id: str, body: BrowserSourceCapture, store=Depends(get_audit_store)):
    from .browser_source_candidate import run_for_task, CandidateError
    try:
        return call(lambda: run_for_task(store, task_id, body.model_dump(exclude_none=True)))
    except CandidateError as error:
        raise HTTPException(503, str(error)) from None

@router.post('/{task_id}/deepseek-chat')
def deepseek_task_chat(task_id: str, body: DeepSeekTaskChatRequest,
                       store=Depends(get_audit_store)):
    from .deepseek_task_chat import complete_for_task, DeepSeekChatError
    try:
        return call(lambda: complete_for_task(store, task_id, body.turn_id,
            [message.model_dump() for message in body.messages],
            compact_at_percent=body.compact_at_percent))
    except DeepSeekChatError as error:
        raise HTTPException(error.http_status, error.code) from None

@router.post('/{task_id}/deepseek-plan')
def deepseek_task_plan(task_id: str, body: DeepSeekTaskPlanRequest,
                       store=Depends(get_audit_store), service=Depends(get_preflight_service)):
    from .deepseek_task_planner import plan_for_task, DeepSeekPlanError
    authorized_local_preflight = False
    task = call(lambda: store.get(task_id))
    if (task_lane_mode(task) != 'source_only' and service is not None and
            service.dispatch_local_fixture_probes):
        target = call(lambda: service.validate_target(task_id))
        authorized_local_preflight = target.matched_suite is True
    try:
        return call(lambda: plan_for_task(store, task_id, body.turn_id,
            [message.model_dump() for message in body.messages],
            authorized_local_preflight=authorized_local_preflight))
    except DeepSeekPlanError as error:
        raise HTTPException(error.http_status, error.code) from None

@router.post('/{task_id}/deepseek-tool-result')
def deepseek_agent_tool_result(task_id: str, body: DeepSeekAgentToolResult,
                               store=Depends(get_audit_store)):
    task, duplicate, receipt = call(lambda: store.record_deepseek_agent_tool_result(
        task_id, body.turn_id, status=body.status, capture_id=body.capture_id,
        tool_name=body.tool_name, failure_class=body.failure_class,
        source_capture_id=body.source_capture_id, link_id=body.link_id,
        selection_sha256=body.selection_sha256, offset=body.offset, limit=body.limit))
    return {'task': task, 'duplicate': duplicate, 'receipt': receipt}

@router.post('/{task_id}/evaluate-local-matched-suite')
def evaluate_local_task_suite(task_id: str, store=Depends(get_audit_store)):
    """Grade persisted loopback evaluator actions; never accepts caller verdicts or labels."""
    from .audit_task_suite import evaluate_local_matched_suite
    require_website_lane(store, task_id)
    return call(lambda: evaluate_local_matched_suite(store, task_id))

@router.post('/{task_id}/browser-executions/{action_id}/claim')
def claim_visible_browser_execution(task_id: str, action_id: str,
        body: VisibleBrowserExecutionClaim, store=Depends(get_audit_store),
        service=Depends(get_preflight_service)):
    if service is None or service.browser_execution_broker is None:
        raise HTTPException(503, 'visible_browser_execution_unavailable')
    require_website_lane(store, task_id)
    command=call(lambda: service.browser_execution_broker.claim(
        task_id, action_id, body.command_id, store))
    return {'command': command}

@router.post('/{task_id}/browser-executions/{action_id}/result')
def complete_visible_browser_execution(task_id: str, action_id: str,
        body: VisibleBrowserExecutionResult, store=Depends(get_audit_store),
        service=Depends(get_preflight_service)):
    if service is None or service.browser_execution_broker is None:
        raise HTTPException(503, 'visible_browser_execution_unavailable')
    require_website_lane(store, task_id)
    result=call(lambda: service.browser_execution_broker.complete(
        task_id, action_id, body.model_dump(exclude_none=True), store))
    return {'accepted': True, 'status': result['status'],
        'duplicate': result.get('duplicate', False)}

@router.post('/{task_id}/browser-http-executions/{action_id}/claim')
def claim_visible_browser_http_execution(task_id: str, action_id: str,
        body: VisibleBrowserExecutionClaim, store=Depends(get_audit_store),
        service=Depends(get_preflight_service)):
    broker=getattr(service, 'browser_http_execution_broker', None) if service is not None else None
    if broker is None:
        raise HTTPException(503, 'visible_browser_http_execution_unavailable')
    require_website_lane(store, task_id)
    command=call(lambda: broker.claim(task_id, action_id, body.command_id, store))
    return {'command': command}

@router.post('/{task_id}/browser-http-executions/{action_id}/result')
def complete_visible_browser_http_execution(task_id: str, action_id: str,
        body: VisibleBrowserHttpExecutionResult, store=Depends(get_audit_store),
        service=Depends(get_preflight_service)):
    broker=getattr(service, 'browser_http_execution_broker', None) if service is not None else None
    if broker is None:
        raise HTTPException(503, 'visible_browser_http_execution_unavailable')
    require_website_lane(store, task_id)
    result=call(lambda: broker.complete(task_id, action_id, body.model_dump(exclude_none=True), store))
    return {'accepted': True, 'status': result['status'],
        'duplicate': result.get('duplicate', False)}

@router.delete('/{task_id}')
def delete_task(task_id: str, store=Depends(get_audit_store)):
    """Delete one task and its rows.

    The desktop calls this after the user confirms; it then clears the task's Chromium
    partition, which is the part that actually holds a login.
    """
    from .audit_task_store import MissingTask, TaskConflict
    try:
        deleted = call(lambda: store.delete_task(task_id))
    except MissingTask:
        raise HTTPException(404, 'task_not_found') from None
    except TaskConflict as error:
        raise HTTPException(409, str(error)) from None
    return {'deleted': True, 'task_id': task_id,
            'target_origin': deleted.get('target_origin')}


@router.post('/{task_id}/repin')
def repin_task(task_id: str, store=Depends(get_audit_store)):
    """Re-resolve the task's origin and rewrite its dns pin.

    The browser opens the pinned address, so a pin that no longer matches what the name
    resolves to lands on the proxy's 502 -- which reads as "the site is down" when the
    site is fine and the pin is stale.
    """
    from .audit_task_store import MissingTask, TaskConflict
    try:
        return call(lambda: store.repin_task(task_id))
    except MissingTask:
        raise HTTPException(404, 'task_not_found') from None
    except TaskConflict as error:
        raise HTTPException(409, str(error)) from None


@router.post('/{task_id}/{operation}')
def control_task(task_id: str, operation: Literal['start', 'pause', 'resume', 'cancel'],
                 body: ControlAuditTask, store=Depends(get_audit_store),service=Depends(get_preflight_service)):
    visible_capture=None
    if operation in {'start', 'resume'}:
        require_website_lane(store, task_id)
    if service is not None and operation in {'start','resume'}:
        if service.dispatch_local_fixture_probes:
            if operation!='start':raise HTTPException(409,'visible_browser_resume_requires_fresh_start')
            call(lambda:service.validate_target(task_id))
            if body.visible_capture is None:raise HTTPException(409,'visible_browser_capture_required')
            visible_capture=body.visible_capture.model_dump(exclude_none=True)
            call(lambda:service.validate_visible_capture(task_id,visible_capture,expected_status='created'))
        else:
            call(lambda:service.validate_target(task_id))
    elif body.visible_capture is not None:
        raise HTTPException(400,'visible_browser_capture_requires_local_dispatch')
    task=call(lambda: store.control(task_id, operation, expected_revision=body.expected_revision))
    if service is not None and operation in {'start','resume'}:
        try:
            if service.dispatch_local_fixture_probes:
                call(lambda:service.submit(task_id,visible_capture=visible_capture))
            else:
                call(lambda:service.submit(task_id))
        except Exception:
            # If scheduling failed after the state transition, leave an explicit
            # terminal task rather than a preflight row with no owning worker.
            current=store.get(task_id)
            if current['status']=='preflight' and not store.action_list(task_id):
                try:store.transition(task_id,'failed',expected_revision=current['revision'])
                except TaskConflict:pass
            raise
    return task
