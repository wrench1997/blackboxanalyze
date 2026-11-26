"""Task-bound, one-shot HTTP execution through the visible task Chromium.

Commands carry the request wire only in memory to the desktop main process.
The task ledger receives request/response hashes and shape metadata, never the
raw request URL, body, response body, or cookies.
"""
from __future__ import annotations

import base64
from concurrent.futures import Future, TimeoutError as FutureTimeout
from dataclasses import dataclass
import hashlib
import hmac
import secrets
import threading
import time
from urllib.parse import parse_qsl
import uuid

from .audit_browser_http_transport import (
    BrowserHttpRequest, BrowserHttpResponse, MAX_REQUESTS, MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES, SAFE_RESPONSE_HEADERS, request_identity,
)
from .audit_runtime_contract import digest, seal_execution, verify_execution_grant, verify_signed
from .audit_task_store import RUNNING, TaskConflict, TaskError


_ALLOWED_FAILURES = frozenset({
    'browser_unavailable', 'task_state_changed', 'target_mismatch',
    'browser_session_mismatch',
    'page_precondition_failed', 'unsupported_command', 'request_body_limit',
    'response_limit_exceeded', 'browser_redirect_rejected',
    'browser_result_timeout', 'browser_execution_unknown',
})

#: A urlencoded body can legitimately carry many fields; past this many, the lane says
#: "names were not projected" rather than silently reporting a truncated view.
FORM_FIELD_NAME_LIMIT = 64
FORM_FIELD_NAME_MAX_COUNT = 64


def derive_form_field_names(command, identity):
    """Derive urlencoded POST field names from the already-attested in-memory body.

    The request identity exposes ``query_field_names`` but not form names: a POST body is
    represented by its byte length and digest.  Knowing *which* parameter was probed is the
    product mainline, so the names are derived here from the command body -- but only when
    the bytes reproduce the digest the transport attested, and only for a urlencoded body.

    Two deliberate non-goals:

    * the names never enter ``request_sha256``.  That hash identifies *what is sent*; folding
      a derived view into it would change the identity of receipts already on disk.
    * an unreadable, over-large or non-urlencoded body yields ``None``, i.e. "not projected",
      which the report keeps distinct from "there are no parameters".
    """
    if str(command.get('method') or '').upper() != 'POST':
        return None
    if (identity.get('content_type') or '') != 'application/x-www-form-urlencoded':
        return None
    encoded = command.get('body_b64')
    if not isinstance(encoded, str) or not encoded:
        return None
    try:
        body = base64.b64decode(encoded, validate=True)
    except Exception:
        return None
    if hashlib.sha256(body).hexdigest() != identity.get('request_body_sha256'):
        return None
    try:
        text = body.decode('utf-8')
    except UnicodeDecodeError:
        return None
    names = sorted({name[:FORM_FIELD_NAME_LIMIT] for name, _value in
        parse_qsl(text, keep_blank_values=True) if name})
    if not names or len(names) > FORM_FIELD_NAME_MAX_COUNT:
        return None
    return names


@dataclass
class _Pending:
    command: dict
    grant: dict
    target: object
    request: BrowserHttpRequest
    future: Future
    expires_at: float
    claimed: bool = False
    result_request: dict | None = None
    response: dict | None = None


class VisibleBrowserHttpExecutionBroker:
    """Issue one bounded GET/POST to the task's current Chromium session."""

    def __init__(self, *, timeout_seconds: float = 20.0, max_requests: int = MAX_REQUESTS):
        if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or
                not 1 <= timeout_seconds <= 60 or type(max_requests) is not int or
                not 1 <= max_requests <= MAX_REQUESTS):
            raise ValueError('invalid_browser_http_broker_configuration')
        self.timeout_seconds = float(timeout_seconds)
        self.max_requests = max_requests
        self._lock = threading.RLock()
        self._pending: dict[str, _Pending] = {}
        self._request_count: dict[str, int] = {}

    @staticmethod
    def _validate_target(task, grant, target):
        from .audit_local_fixture import LocalFixture
        from .audit_fixture_profiles import (is_active_probe_sql_get_profile,
            is_active_probe_sql_post_profile)
        if type(target) is not LocalFixture or target.matched_suite is not True or not target.verify_identity():
            raise TaskError('matched_suite_fixture_required')
        if task.get('target_origin') != target.origin or not verify_execution_grant(grant, task):
            raise TaskError('execution_preflight_required')
        body = grant['body']
        attestation = target.attestation
        if (body.get('session_id') != target.session_id or
                body.get('source_sha256') != target.script_sha256 or
                (attestation.get('fixture_profile') not in {'dom_matched_suite_v1','http_post_matched_suite_v1'} and
                 not is_active_probe_sql_get_profile(attestation.get('fixture_profile')) and
                 not is_active_probe_sql_post_profile(attestation.get('fixture_profile'))) or
                attestation.get('network') != 'none' or attestation.get('readonly_root') is not True or
                attestation.get('mounts') != [] or attestation.get('source_sha256') != target.script_sha256):
            raise TaskError('browser_http_fixture_attestation_invalid')
        if ((is_active_probe_sql_get_profile(attestation.get('fixture_profile')) or
                is_active_probe_sql_post_profile(attestation.get('fixture_profile'))) and
                ((is_active_probe_sql_get_profile(attestation.get('fixture_profile')) and
                    getattr(target, 'active_probe_sql_get', False) is not True) or
                 (is_active_probe_sql_post_profile(attestation.get('fixture_profile')) and
                    getattr(target, 'active_probe_sql_post', False) is not True) or
                 attestation.get('domain_state') != 'fresh_stateless_process' or
                 attestation.get('reset_strategy') != 'stateless_read_only_reset_v1')):
            raise TaskError('active_probe_fixture_reset_attestation_invalid')

    @staticmethod
    def _validate_request(task, grant, target, request, *, allow_post):
        from .audit_fixture_profiles import (active_probe_sql_get_request_allowed,
            active_probe_sql_post_request_allowed, is_active_probe_sql_get_profile,
            is_active_probe_sql_post_profile)
        if not isinstance(request, BrowserHttpRequest):
            raise TaskError('invalid_browser_http_request')
        if request.task_id != task.get('id') or request.target_origin != target.origin:
            raise TaskError('browser_http_scope_mismatch')
        if request.preflight_sha256 != digest(grant['body']):
            raise TaskError('browser_http_preflight_binding_mismatch')
        if request.method == 'POST' and allow_post is not True:
            raise TaskError('browser_http_post_not_authorized')
        if (target.attestation.get('fixture_profile')=='http_post_matched_suite_v1' and
                request.method!='POST'):
            raise TaskError('browser_http_method_not_allowed_for_fixture')
        if request.method not in {'GET', 'POST'}:
            raise TaskError('browser_http_method_not_allowed')
        if (is_active_probe_sql_get_profile(target.attestation.get('fixture_profile')) and
                not active_probe_sql_get_request_allowed(request.method, request.url)):
            raise TaskError('active_probe_fixture_request_not_allowlisted')
        if (is_active_probe_sql_post_profile(target.attestation.get('fixture_profile')) and
                not active_probe_sql_post_request_allowed(request.method, request.url,
                    dict(request.headers), request.body)):
            raise TaskError('active_probe_fixture_request_not_allowlisted')
        if not isinstance(request.identity, dict) or request.identity != request_identity(
                request.task_id, request.target_origin, request.method, request.url,
                request.headers, request.body):
            raise TaskError('browser_http_request_identity_mismatch')
        if (not isinstance(request.body, bytes) or len(request.body) > MAX_REQUEST_BYTES or
                type(request.headers) not in (dict,)):
            raise TaskError('invalid_browser_http_request')

    @staticmethod
    def _validate_plan_receipt(store, task, grant, target, action, plan_receipt):
        from .audit_strategy_registry import (ACTIVE_SQL_GET_RESPONSE_SHAPE,
            ACTIVE_SQL_POST_RESPONSE_SHAPE, SOURCE_POST_DIALOG,
            active_sql_profile_for_strategy,active_sql_strategies_for_profile,
            is_registered_strategy_list,validate_strategy_ref_binding)
        from .audit_fixture_profiles import (is_active_probe_sql_get_profile,
            is_active_probe_sql_post_profile)
        from .audit_task_store import _abstract_receipt_event_body
        from .audit_abstract_planner import validate_plan
        plan_kind=('abstract_planner' if verify_signed(plan_receipt,'abstract_planner') else
            'abstract_feedback_plan' if verify_signed(plan_receipt,'abstract_feedback_plan') else None)
        if plan_kind is None:
            raise TaskError('browser_http_plan_receipt_untrusted')
        body=plan_receipt['body']
        expected_hash=digest(body)
        active_sql = is_active_probe_sql_get_profile(
            target.attestation.get('fixture_profile'))
        active_sql_post = is_active_probe_sql_post_profile(
            target.attestation.get('fixture_profile'))
        expected_profile = ('active_probe_sql_get_v1' if active_sql else
            'active_probe_sql_post_v1' if active_sql_post else 'http_post_matched_suite_v1')
        selected_strategy=body.get('plan',{}).get('rule_ir')
        # `legacy_broad` is only assigned on the active-SQL branch below but is read again at the
        # `expected_menu` line for *every* profile.  On a non-active-SQL plan that raised
        # UnboundLocalError and aborted `execute_http_plan` before any action was dispatched
        # (surfaced by `tests/test_audit_plan_bound_http.py`).  Default it to False: a plan that is not
        # the legacy broad profile is, by definition, not legacy-broad.
        legacy_broad=False
        if active_sql or active_sql_post:
            selected_profile=active_sql_profile_for_strategy(selected_strategy)
            expected_strategies=active_sql_strategies_for_profile(expected_profile)
            legacy_broad=(selected_strategy==(ACTIVE_SQL_GET_RESPONSE_SHAPE if active_sql else
                ACTIVE_SQL_POST_RESPONSE_SHAPE) and body.get('available_strategies')==[selected_strategy])
            strategy_scope_valid=(selected_profile==expected_profile and
                (plan_kind=='abstract_feedback_plan' or
                 ((selected_strategy in expected_strategies and
                   body.get('available_strategies')==expected_strategies) or legacy_broad)))
        else:
            expected_strategy=SOURCE_POST_DIALOG
            expected_strategies=[expected_strategy]
            strategy_scope_valid=(selected_strategy==expected_strategy and
                body.get('available_strategies')==expected_strategies)
        if (target.attestation.get('fixture_profile')!=expected_profile or
                body.get('task_id')!=task['id'] or
                (plan_kind=='abstract_planner' and
                 body.get('revision')!=grant['body'].get('revision')-1) or
                body.get('expires_at',0)<=time.time() or body.get('execution_authorized') is not False or
                body.get('missing_axes') or body.get('plan_sha256')!=digest(body.get('plan')) or
                body.get('plan',{}).get('action') not in {'ASSEMBLE','REPAIR'} or
                not strategy_scope_valid):
            raise TaskError('browser_http_plan_receipt_scope_mismatch')
        validate_plan(body['plan'],body['missing_axes'])
        available=body.get('available_strategies')
        expected_menu=([selected_strategy] if legacy_broad else expected_strategies)
        if plan_kind=='abstract_feedback_plan':
            from .audit_strategy_registry import strategies_for_feedback
            from .audit_task_store import _abstract_receipt_event_body
            events=store.event_list(task['id'],limit=500)
            parent_rows=[_abstract_receipt_event_body(row['payload']) for row in events
                if row['type']=='abstract_plan']
            feedback_rows=[_abstract_receipt_event_body(row['payload']) for row in events
                if row['type']=='abstract_feedback_plan']
            parent=parent_rows[-1] if parent_rows else None
            expected_menu=([item for item in active_sql_strategies_for_profile(expected_profile)
                if item!=(parent or {}).get('plan',{}).get('rule_ir')]
                if isinstance(parent,dict) else [])
            rebound=[row['payload'] for row in events
                if row['type']=='sql_feedback_preflight_rebound']
            summaries=[row['payload'] for row in events if row['type']=='active_probe_summary']
            candidate=[row['payload'] for row in events
                if row['type']=='sql_feedback_candidate_selected']
            lineage=task.get('config',{}).get('preflight_lineage',{})
            expected_action_changed=(body.get('plan',{}).get('action')!=
                (parent or {}).get('plan',{}).get('action'))
            if (plan_kind!='abstract_feedback_plan' or not isinstance(parent,dict) or
                    len(parent_rows)!=1 or len(feedback_rows)!=1 or feedback_rows[-1]!=body or
                    not rebound or len(summaries)!=1 or len(candidate)!=1 or
                    parent.get('fixture_profile')!=expected_profile or
                    body.get('parent_plan_sha256')!=digest(parent) or
                    body.get('execution_authorized') is not False or
                    body.get('finding_status')!='not_evaluated' or
                    body.get('new_model_forwards')!=0 or
                    body.get('strategy_changed') is not True or
                    body.get('action_changed') is not expected_action_changed or
                    body.get('plan',{}).get('rule_ir')==parent.get('plan',{}).get('rule_ir') or
                    len(expected_menu)!=1 or available!=expected_menu or
                    body.get('available_strategies_sha256')!=digest(expected_menu) or
                    body.get('execution_sha256')!=lineage.get('execution_sha256') or
                    body.get('action_id')!=lineage.get('action_id') or
                    body.get('parent_plan_sha256')!=lineage.get('parent_plan_sha256') or
                    grant['body'].get('successor_feedback_plan_sha256')!=digest(body) or
                    grant['body'].get('successor_parent_plan_sha256')!=digest(parent) or
                    rebound[-1].get('feedback_plan_sha256')!=digest(body) or
                    rebound[-1].get('successor_preflight_sha256')!=digest(grant['body']) or
                    not summaries[0].get('plan_receipt_sha256')==digest(parent) or
                    candidate[0].get('action_id')!=body.get('action_id') or
                    candidate[0].get('execution_sha256')!=body.get('execution_sha256')):
                raise TaskError('browser_http_feedback_plan_lineage_mismatch')
        if (not is_registered_strategy_list(available) or available!=expected_menu or
                body.get('available_strategies_sha256')!=digest(available)):
            raise TaskError('browser_http_plan_strategy_unbound')
        if not validate_strategy_ref_binding(body):
            raise TaskError('browser_http_plan_strategy_ref_unbound')
        plan_event_type=('abstract_feedback_plan' if plan_kind=='abstract_feedback_plan'
            else 'abstract_plan')
        plans=[_abstract_receipt_event_body(row['payload']) for row in store.event_list(task['id'])
            if row['type']==plan_event_type]
        model_rows=[row['payload']['receipts'] for row in store.event_list(task['id'])
            if row['type']=='model_forward_receipts']
        if (not plans or plans[-1]!=body or not model_rows or
                body.get('model_receipt_hashes')!=[digest(row) for row in model_rows[-1]]):
            raise TaskError('browser_http_plan_ledger_binding')
        spec=action.get('spec') if isinstance(action,dict) else None
        if not isinstance(spec,dict) or spec.get('plan_receipt_sha256')!=expected_hash:
            raise TaskError('browser_http_plan_action_binding')
        return expected_hash

    def prepare(self, task, action, grant, target, request, *, allow_post=False,
                plan_receipt=None, store=None):
        """Register the ephemeral wire command before durable action dispatch."""
        self._validate_target(task, grant, target)
        if type(allow_post) is not bool:
            raise TaskError('browser_http_post_authorization_invalid')
        spec = action.get('spec') if isinstance(action, dict) else None
        expected_spec = {
            'adapter_ref': 'task-bound-browser-http-v1',
            'target_origin': target.origin,
            'role_ref': 'http_' + request.method.lower(),
            'input_hash': request.identity['request_sha256'],
            'effect_class': 'stateful' if request.method == 'POST' else 'readonly',
        }
        plan_sha256=None
        if plan_receipt is not None:
            if store is None:raise TaskError('browser_http_plan_store_required')
            plan_sha256=self._validate_plan_receipt(store,task,grant,target,action,plan_receipt)
            expected_spec['plan_receipt_sha256']=plan_sha256
            if target.attestation.get('fixture_profile')=='active_probe_sql_get_v1':
                from .audit_fixture_profiles import active_probe_sql_get_request_allowed
                if (request.method!='GET' or request.body or
                        not active_probe_sql_get_request_allowed(request.method,request.url)):
                    raise TaskError('browser_http_planned_request_contract')
            elif target.attestation.get('fixture_profile')=='active_probe_sql_post_v1':
                from .audit_fixture_profiles import active_probe_sql_post_request_allowed
                if not active_probe_sql_post_request_allowed(request.method,request.url,
                        dict(request.headers),request.body):
                    raise TaskError('browser_http_planned_request_contract')
            else:
                try:
                    import json
                    post_value=json.loads(request.body.decode('utf-8'))
                except (UnicodeDecodeError,ValueError,TypeError):
                    raise TaskError('browser_http_planned_request_contract') from None
                if (request.method!='POST' or request.url!=target.origin+'/echo' or
                        dict(request.headers)!={'accept':'application/json','content-type':'application/json'} or
                        post_value!={'value':'bba-visible-http-contract-v1'}):
                    raise TaskError('browser_http_planned_request_contract')
        elif target.attestation.get('fixture_profile') in {
                'http_post_matched_suite_v1','active_probe_sql_get_v1',
                'active_probe_sql_post_v1'}:
            raise TaskError('browser_http_plan_receipt_required')
        self._validate_request(task, grant, target, request, allow_post=allow_post)
        if spec != expected_spec or action.get('spec_sha256') != digest(spec):
            raise TaskError('browser_http_action_spec_mismatch')
        command_id = str(uuid.uuid4())
        command = {
            'schema': 'bba-task-browser-http-v1',
            'command_id': command_id,
            'command_token': secrets.token_hex(32),
            'task_id': task['id'],
            'action_id': action['id'],
            'target_origin': target.origin,
            'preflight_sha256': digest(grant['body']),
            'method': request.method,
            'url': request.url,
            'headers': dict(request.headers),
            'body_b64': base64.b64encode(request.body).decode('ascii'),
            'request_identity': dict(request.identity),
        }
        if plan_sha256 is not None:command['plan_receipt_sha256']=plan_sha256
        now = time.monotonic()
        pending = _Pending(command=command, grant=grant, target=target,
            request=request, future=Future(), expires_at=now + self.timeout_seconds)
        with self._lock:
            self._prune(now)
            if any(not item.future.done() for item in self._pending.values()):
                raise TaskConflict('browser_http_execution_busy')
            if command_id in self._pending:
                raise TaskConflict('browser_http_command_already_registered')
            self._pending[command_id] = pending
        return command_id

    def claim(self, task_id, action_id, command_id, store):
        with self._lock:
            pending = self._pending.get(command_id)
            if pending is None:
                raise TaskError('browser_http_command_not_found')
            if pending.command['task_id'] != task_id or pending.command['action_id'] != action_id:
                raise TaskError('browser_http_command_scope_mismatch')
            if pending.expires_at <= time.monotonic():
                raise TaskConflict('browser_http_command_expired')
            if pending.claimed:
                raise TaskConflict('browser_http_command_already_claimed')
            task = store.get(task_id)
            action = next((row for row in store.action_list(task_id) if row['id'] == action_id), None)
            event = next((row for row in reversed(store.event_list(task_id, limit=500))
                if row['type'] == 'action_dispatched' and row['payload'].get('action_id') == action_id), None)
            if (task['status'] not in RUNNING or action is None or action['status'] != 'dispatched' or
                    action['spec_sha256'] != digest(action['spec']) or event is None or
                    event['payload'].get('command_id') != command_id or
                    event['payload'].get('executor') != 'electron_visible_browser_http' or
                    task['target_origin'] != pending.command['target_origin']):
                raise TaskConflict('browser_http_action_not_dispatchable')
            pending.claimed = True
            return dict(pending.command)

    @staticmethod
    def _decode_result(command, result):
        if not isinstance(result, dict) or set(result) != {
                'command_id', 'command_token', 'status', 'response'}:
            raise TaskError('invalid_browser_http_result')
        if (result.get('command_id') != command['command_id'] or
                not hmac.compare_digest(str(result.get('command_token', '')), command['command_token'])):
            raise TaskError('browser_http_command_token_invalid')
        if result.get('status') != 'completed':
            raise TaskError('invalid_browser_http_result')
        response = result.get('response')
        if not isinstance(response, dict) or set(response) != {
                'status_code', 'final_url', 'redirected', 'headers', 'body_b64',
                'body_sha256', 'request_sha256'}:
            raise TaskError('invalid_browser_http_response')
        if (type(response['status_code']) is not int or not 100 <= response['status_code'] <= 599 or
                response['final_url'] != command['url'] or response['redirected'] is not False or
                response['request_sha256'] != command['request_identity']['request_sha256'] or
                not isinstance(response['headers'], dict)):
            raise TaskError('browser_http_response_binding_mismatch')
        for name, value in response['headers'].items():
            if (name not in SAFE_RESPONSE_HEADERS or not isinstance(value, str) or len(value) > 1024 or
                    '\r' in value or '\n' in value):
                raise TaskError('browser_http_response_header_invalid')
        encoded = response['body_b64']
        if not isinstance(encoded, str) or len(encoded) > ((MAX_RESPONSE_BYTES + 2) // 3) * 4:
            raise TaskError('browser_http_response_limit')
        try:
            body = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError):
            raise TaskError('browser_http_response_encoding_invalid') from None
        if len(body) > MAX_RESPONSE_BYTES or base64.b64encode(body).decode('ascii') != encoded:
            raise TaskError('browser_http_response_limit')
        body_sha = hashlib.sha256(body).hexdigest()
        if not hmac.compare_digest(str(response['body_sha256']), body_sha):
            raise TaskError('browser_http_response_hash_mismatch')
        return BrowserHttpResponse(status_code=response['status_code'], final_url=response['final_url'],
            redirected=False, headers=dict(response['headers']), body=body), body_sha

    def complete(self, task_id, action_id, result, store):
        if not isinstance(result, dict):
            raise TaskError('invalid_browser_http_result')
        command_id = result.get('command_id')
        with self._lock:
            pending = self._pending.get(command_id)
            if pending is None:
                raise TaskError('browser_http_command_not_found')
            command = pending.command
            if command['task_id'] != task_id or command['action_id'] != action_id:
                raise TaskError('browser_http_command_scope_mismatch')
            if pending.result_request is not None:
                if pending.result_request != result:
                    raise TaskConflict('browser_http_result_payload_conflict')
                return dict(pending.response, duplicate=True)
            if not pending.claimed:
                raise TaskConflict('browser_http_command_not_claimed')
            task = store.get(task_id)
            action = next((row for row in store.action_list(task_id) if row['id'] == action_id), None)
            if (action is None or action['status'] != 'dispatched' or
                    not pending.target.verify_identity() or
                    task['target_origin'] != pending.target.origin or
                    action['spec'] != self._expected_spec(command)):
                raise TaskConflict('browser_http_execution_state_changed')
            if result.get('status') in {'not_started', 'outcome_unknown'}:
                failure_class = result.get('failure_class')
                if failure_class not in _ALLOWED_FAILURES:
                    raise TaskError('invalid_browser_http_failure_class')
                outcome = 'not_started' if result['status'] == 'not_started' else 'unknown_outcome'
                store.record_local_failure(task_id, action_id, command_id,
                    outcome=outcome, failure_class=failure_class,
                    executor='electron_visible_browser_http')
                ack = {'status': result['status'], 'duplicate': False}
                pending.result_request = dict(result)
                pending.response = dict(ack)
                pending.future.set_exception(TaskConflict(
                    'browser_http_execution_' + ('not_started' if outcome == 'not_started'
                        else 'outcome_unknown')))
                return dict(ack)
            response, body_sha = self._decode_result(command, result)
            identity = command['request_identity']
            observation = {
                'execution_surface': 'electron_visible_browserview_session_fetch',
                'task_id': task_id,
                'action_id': action_id,
                'method': command['method'],
                'target_origin': command['target_origin'],
                'path_sha256': identity['path_sha256'],
                'path_segment_count': identity['path_segment_count'],
                'query_field_names': identity['query_field_names'],
                'content_type': identity['content_type'],
                'request_bytes': identity['request_bytes'],
                'request_body_sha256': identity['request_body_sha256'],
                'request_sha256': identity['request_sha256'],
                'status_code': response.status_code,
                'redirected': False,
                'response_bytes': len(response.body),
                'response_body_sha256': body_sha,
                # Location can contain an opaque next-path or query value. It
                # remains available to the in-memory scanner response, but is
                # not retained in the durable task ledger.
                'response_headers': {name: value for name, value in response.headers.items()
                    if name != 'location'},
                'raw_request_persisted': False,
                'raw_response_persisted': False,
            }
            if 'plan_receipt_sha256' in command:
                observation['plan_receipt_sha256']=command['plan_receipt_sha256']
            # A POST lane's body is attested by its digest but its field names are not part
            # of the request identity.  Derive them from the same attested bytes so the
            # report can say which parameter was probed; the raw names stay inside this
            # signed observation and never reach the report.
            form_field_names = derive_form_field_names(command, identity)
            if form_field_names:
                observation['form_field_names'] = form_field_names
            receipt = seal_execution({
                'task_id': task_id, 'action_id': action_id,
                'spec_sha256': action['spec_sha256'],
                'preflight_sha256': digest(pending.grant['body']),
                'session_id': pending.target.session_id,
                'target_attestation': pending.target.attestation,
                'observation': observation,
            })
            observed = store.record_local_result(task_id, action_id, receipt)
            ack = {'status': 'completed', 'evidence_sha256': digest(observed), 'duplicate': False}
            pending.result_request = dict(result)
            pending.response = dict(ack)
            pending.future.set_result(response)
            return dict(ack)

    @staticmethod
    def _expected_spec(command):
        spec={
            'adapter_ref': 'task-bound-browser-http-v1',
            'target_origin': command['target_origin'],
            'role_ref': 'http_' + command['method'].lower(),
            'input_hash': command['request_identity']['request_sha256'],
            'effect_class': 'stateful' if command['method'] == 'POST' else 'readonly',
        }
        if 'plan_receipt_sha256' in command:
            spec['plan_receipt_sha256']=command['plan_receipt_sha256']
        return spec

    def execute_request(self, store, task_id, grant, target, request, *, allow_post=False,
                        plan_receipt=None, return_execution_receipt=False):
        from .audit_fixture_profiles import (is_active_probe_sql_get_profile,
            is_active_probe_sql_post_profile)
        if type(return_execution_receipt) is not bool:
            raise TaskError('browser_http_receipt_return_setting_invalid')
        task = store.get(task_id)
        self._validate_target(task, grant, target)
        self._validate_request(task, grant, target, request, allow_post=allow_post)
        active_sql = is_active_probe_sql_get_profile(
            target.attestation.get('fixture_profile'))
        active_sql_post = is_active_probe_sql_post_profile(
            target.attestation.get('fixture_profile'))
        if (active_sql or active_sql_post) and plan_receipt is None:
            raise TaskError('browser_http_plan_receipt_required')
        if return_execution_receipt and plan_receipt is None:
            raise TaskError('browser_http_plan_receipt_required')
        if task['status'] not in RUNNING:
            raise TaskConflict('browser_http_task_not_running')
        with self._lock:
            count = self._request_count.get(task_id, 0)
            if count >= self.max_requests:
                raise TaskConflict('browser_http_request_budget_exhausted')
            self._request_count[task_id] = count + 1
        spec = {
            'adapter_ref': 'task-bound-browser-http-v1',
            'target_origin': target.origin,
            'role_ref': 'http_' + request.method.lower(),
            'input_hash': request.identity['request_sha256'],
            'effect_class': 'stateful' if request.method == 'POST' else 'readonly',
        }
        if plan_receipt is not None:
            # The persisted plan is revalidated after the action is proposed by
            # prepare(), which binds its receipt hash into both action and command.
            if not (verify_signed(plan_receipt,'abstract_planner') or
                    verify_signed(plan_receipt,'abstract_feedback_plan')):
                raise TaskError('browser_http_plan_receipt_untrusted')
            spec['plan_receipt_sha256']=digest(plan_receipt['body'])
        elif target.attestation.get('fixture_profile')=='http_post_matched_suite_v1':
            raise TaskError('browser_http_plan_receipt_required')
        action = store.propose_action(task_id, 'browser-http:' + str(uuid.uuid4()), spec)
        command_id = self.prepare(task, action, grant, target, request, allow_post=allow_post,
            plan_receipt=plan_receipt,store=store)
        try:
            store.dispatch_local(task_id, action['id'], grant,
                command_id=command_id, executor='electron_visible_browser_http')
        except BaseException:
            with self._lock:
                self._pending.pop(command_id, None)
            raise
        response=self._wait(command_id, store)
        if not return_execution_receipt:
            return response
        observed=next((row['payload'] for row in reversed(store.event_list(task_id,limit=500))
            if row['type']=='action_observed' and row['payload'].get('action_id')==action['id']),None)
        receipt=observed.get('signed_receipt') if isinstance(observed,dict) else None
        if (not verify_signed(receipt,'adapter_execution') or
                receipt['body'].get('action_id')!=action['id']):
            raise TaskError('browser_http_execution_receipt_missing')
        receipt_body=receipt['body']
        if (receipt_body.get('task_id')!=task_id or
                receipt_body.get('preflight_sha256')!=digest(grant['body']) or
                receipt_body.get('session_id')!=target.session_id or
                receipt_body.get('target_attestation')!=target.attestation or
                receipt_body.get('observation',{}).get('request_sha256')!=request.identity['request_sha256']):
            raise TaskError('browser_http_execution_receipt_binding_mismatch')
        return response,receipt

    def _wait(self, command_id, store):
        with self._lock:
            pending = self._pending.get(command_id)
        if pending is None:
            raise TaskError('browser_http_command_not_found')
        try:
            try:
                return pending.future.result(timeout=max(0.0, pending.expires_at - time.monotonic()))
            except FutureTimeout:
                with self._lock:
                    if not pending.future.done():
                        outcome = 'unknown_outcome' if pending.claimed else 'not_started'
                        failure_class = 'browser_execution_unknown' if pending.claimed else 'browser_result_timeout'
                        store.record_local_failure(pending.command['task_id'], pending.command['action_id'],
                            command_id, outcome=outcome, failure_class=failure_class,
                            executor='electron_visible_browser_http')
                        pending.future.set_exception(TaskConflict('browser_http_execution_' + outcome))
                # Consume a racing completion or the terminal timeout above.
                return pending.future.result()
        finally:
            with self._lock:
                self._pending.pop(command_id, None)

    def _prune(self, now):
        for command_id, pending in list(self._pending.items()):
            if pending.expires_at <= now and pending.future.done():
                self._pending.pop(command_id, None)
