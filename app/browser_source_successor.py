"""Build a whole-page input with independently scoped source and HTTP evidence.

The passive HTTP ledger is included only as same-task history. It is never
linked to a particular page script without an observed initiator relationship.
This is a model input contract, not a vulnerability verdict or probe permission.
"""
from __future__ import annotations

import re
import uuid

from .audit_web_observation import encode_successor
from .http_history_projection import (
    REQUEST_SHAPE_SCHEMA, REQUEST_SHAPE_SCHEMA_V1, RESPONSE_SHAPE_SCHEMA, transport_error_class,
    validate_request_shape, validate_response_shape,
)
from .pg331_browser_js_projection import (
    project_browser_javascript_capture,
    project_persisted_browser_javascript_analysis,
)
from .pg331_web_tokenizer import SAFE_METHODS


_RESOURCE_TYPES = frozenset({
    'document', 'stylesheet', 'image', 'media', 'font', 'script', 'texttrack',
    'xhr', 'fetch', 'eventsource', 'websocket', 'manifest', 'other', 'unknown',
})
_RESOURCE_TYPE_ALIASES = {"mainframe": "document", "subframe": "document"}
_CONTENT_TYPES = frozenset({
    'html', 'json', 'javascript', 'css', 'xml', 'image', 'font', 'media',
    'document', 'other', 'unknown', 'not_observed',
})
_LENGTH_BUCKETS = {
    '0-255': '0_255', '256-1023': '256_1023', '1024-4095': '1024_4095',
    '4096-16383': '4096_16383', '16384+': '16384_plus',
    'unknown': 'unknown', 'not_observed': 'not_observed',
}


def _http_key_shape(value: str) -> str:
    """Retain only a query-key shape, never its spelling."""
    if not value:
        return 'empty'
    if re.fullmatch(r'[A-Za-z]+', value):
        return 'alpha'
    if re.fullmatch(r'[A-Za-z0-9_.-]+', value):
        return 'word_mixed'
    return 'mixed'


def _status_class(value) -> str:
    if type(value) is int and 100 <= value <= 599:
        return f'{value // 100}xx'
    if isinstance(value, str) and re.fullmatch(r'net::ERR_[A-Z0-9_]{1,56}', value):
        return 'transport'
    raise ValueError('invalid_http_history_status')


def normalize_task_http_history_for_model(history: dict | None, *, current_capture_id: str | None = None):
    """Convert a task's passive HTTP projection into scope-labeled abstractions."""
    if history is None:
        return None
    if current_capture_id is not None:
        try:
            normalized_current_capture_id = str(uuid.UUID(current_capture_id))
        except (TypeError, ValueError, AttributeError):
            raise ValueError('invalid_http_history_projection') from None
        if normalized_current_capture_id != current_capture_id:
            raise ValueError('invalid_http_history_projection')
    required = {'state', 'observation_count', 'included_count', 'truncated', 'recent_observations'}
    if not isinstance(history, dict) or frozenset(history) not in {frozenset(required),
            frozenset(required | {'window_truncated'})}:
        raise ValueError('invalid_http_history_projection')
    rows = history['recent_observations']
    count, included, truncated = history['observation_count'], history['included_count'], history['truncated']
    window_truncated = history.get('window_truncated')
    if (history['state'] not in {'observed', 'not_observed'} or not isinstance(rows, list) or
            len(rows) > 20 or type(count) is not int or count < 0 or type(included) is not int or
            included != len(rows) or count < included or type(truncated) is not bool or
            truncated != (count > included) or (history['state'] == 'not_observed') != (count == 0) or
            (window_truncated is not None and type(window_truncated) is not bool)):
        raise ValueError('invalid_http_history_projection')
    if not rows:
        return {
            'observation_count': 0, 'included_count': 0, 'truncated': False,
            'window_truncated': window_truncated,
            'observation_scope': 'no_task_http_events' if window_truncated is False else 'not_observed',
            'events': [],
            'method': [], 'resource_type': [], 'status_class': [], 'query_key_count': [],
            'omitted_query_key_count': [], 'query_key_shape': [], 'response_state': [],
            'content_type_class': [], 'declared_length_bucket': [], 'redirect_count': [],
            'redirect_status_code': [], 'page_binding': [], 'response_page_binding': [],
            'form_submission_binding': [],
        }

    events = []
    required_row = {
        'method', 'path_shape', 'query_keys', 'query_key_count',
        'sensitive_or_omitted_query_key_count', 'resource_type', 'status',
    }
    optional_row = {
        'response_shape', 'page_capture_id', 'page_capture_binding_state',
        'response_page_capture_id', 'response_page_capture_binding_state',
        'request_shape', 'transport_error_class', 'form_submission_binding',
    }
    for row in rows:
        if (not isinstance(row, dict) or not required_row.issubset(row) or
                set(row) - required_row - optional_row):
            raise ValueError('invalid_http_history_projection')
        method = row['method'] if isinstance(row['method'], str) and row['method'] in SAFE_METHODS else 'UNKNOWN'
        resource_type = row['resource_type'].casefold() if isinstance(row['resource_type'], str) else 'unknown'
        resource_type = _RESOURCE_TYPE_ALIASES.get(resource_type, resource_type)
        if resource_type not in _RESOURCE_TYPES:
            resource_type = 'other'
        query_keys = row['query_keys']
        query_count = row['query_key_count']
        omitted_count = row['sensitive_or_omitted_query_key_count']
        if (not isinstance(query_keys, list) or len(query_keys) > 8 or
                any(not isinstance(key, str) or len(key) > 64 for key in query_keys) or
                type(query_count) is not int or query_count < len(query_keys) or
                type(omitted_count) is not int or not 0 <= omitted_count <= query_count):
            raise ValueError('invalid_http_history_projection')
        status_class = _status_class(row['status'])

        response = row.get('response_shape')
        if response is None:
            response_state, content_type, length_bucket, redirect_count, redirect_statuses = (
                'not_observed', 'not_observed', 'not_observed', 0, [])
        elif (isinstance(response, dict) and response.get('state') in {'invalid', 'not_observed'} and
                set(response) == {'schema', 'state'}):
            if response['state'] == 'not_observed' and response.get('schema') != RESPONSE_SHAPE_SCHEMA:
                raise ValueError('invalid_http_history_projection')
            response_state = response['state']
            if response_state == 'not_observed':
                content_type, length_bucket, redirect_count, redirect_statuses = (
                    'not_observed', 'not_observed', 0, [])
            else:
                content_type, length_bucket, redirect_count, redirect_statuses = ('unknown', 'unknown', 0, [])
        else:
            response = validate_response_shape(response)
            response_state = response['state']
            content_type = response['content_type_class']
            length_bucket = response['declared_length_bucket']
            redirect_count = response['redirect_count']
            redirect_statuses = response['redirect_statuses']
        if content_type not in _CONTENT_TYPES or length_bucket not in _LENGTH_BUCKETS:
            raise ValueError('invalid_http_history_projection')
        transport_error = row.get('transport_error_class')
        if transport_error is not None:
            allowed_transport_errors = {
                'name_resolution', 'connection', 'timeout', 'tls', 'blocked', 'aborted', 'other', 'invalid',
            }
            expected_transport_error = transport_error_class(row['status'])
            if (transport_error not in allowed_transport_errors or status_class != 'transport' or
                    (transport_error != 'invalid' and transport_error != expected_transport_error)):
                raise ValueError('invalid_http_history_projection')
        request_shape = row.get('request_shape')
        if request_shape is not None:
            if isinstance(request_shape, dict) and request_shape.get('state') == 'invalid' and set(request_shape) == {
                    'schema', 'state'}:
                schema = request_shape.get('schema')
                if schema not in {REQUEST_SHAPE_SCHEMA_V1, REQUEST_SHAPE_SCHEMA}:
                    raise ValueError('invalid_http_history_projection')
                request_shape = {'schema': schema, 'state': 'invalid'}
            else:
                request_shape = validate_request_shape(request_shape)
        page_capture_id = row.get('page_capture_id')
        page_capture_binding_state = row.get('page_capture_binding_state')
        if page_capture_binding_state is not None and page_capture_binding_state != 'invalid':
            raise ValueError('invalid_http_history_projection')
        if page_capture_id is not None:
            try:
                normalized_capture_id = str(uuid.UUID(page_capture_id))
            except (TypeError, ValueError, AttributeError):
                raise ValueError('invalid_http_history_projection') from None
            if normalized_capture_id != page_capture_id or page_capture_binding_state is not None:
                raise ValueError('invalid_http_history_projection')
            page_binding = ('current_source_capture' if page_capture_id == current_capture_id
                else 'other_source_capture')
        elif page_capture_binding_state == 'invalid':
            page_binding = 'unknown'
        else:
            page_binding = 'same_task_unbound'
        response_page_capture_id = row.get('response_page_capture_id')
        response_page_capture_binding_state = row.get('response_page_capture_binding_state')
        if (response_page_capture_binding_state is not None and
                response_page_capture_binding_state != 'invalid'):
            raise ValueError('invalid_http_history_projection')
        if response_page_capture_id is not None:
            try:
                normalized_response_capture_id = str(uuid.UUID(response_page_capture_id))
            except (TypeError, ValueError, AttributeError):
                raise ValueError('invalid_http_history_projection') from None
            if normalized_response_capture_id != response_page_capture_id or response_page_capture_binding_state is not None:
                raise ValueError('invalid_http_history_projection')
            response_page_binding = ('current_source_capture'
                if response_page_capture_id == current_capture_id else 'other_source_capture')
        elif response_page_capture_binding_state == 'invalid':
            response_page_binding = 'unknown'
        else:
            response_page_binding = 'same_task_unbound'
        form_submission_binding = row.get('form_submission_binding', 'not_observed')
        if form_submission_binding not in {'matched_unique', 'ambiguous', 'not_observed', 'invalid'}:
            raise ValueError('invalid_http_history_projection')
        if form_submission_binding == 'matched_unique' and (
                resource_type != 'document' or method not in {'GET', 'POST'} or
                page_binding not in {'current_source_capture', 'other_source_capture'} or
                response_page_binding not in {'current_source_capture', 'other_source_capture'}):
            raise ValueError('invalid_http_history_projection')
        normalized_event = {
            'method': method,
            'resource_type': resource_type,
            'status_class': status_class,
            'query_key_count': query_count,
            'omitted_query_key_count': max(omitted_count, query_count - len(query_keys)),
            'query_key_shapes': [_http_key_shape(key) for key in query_keys],
            'response_state': response_state,
            'content_type_class': content_type,
            'declared_length_bucket': _LENGTH_BUCKETS[length_bucket],
            'redirect_count': redirect_count,
            'redirect_statuses': list(redirect_statuses),
            'page_binding': page_binding,
            'response_page_binding': response_page_binding,
            'form_submission_binding': form_submission_binding,
        }
        if request_shape is not None:
            normalized_event['request_shape'] = request_shape
        if transport_error is not None:
            normalized_event['transport_error_class'] = transport_error
        events.append(normalized_event)
    result = {
        'observation_count': count,
        'included_count': included,
        'truncated': truncated,
        'window_truncated': window_truncated,
        'observation_scope': ('same_task_with_page_bindings'
            if any(event['page_binding'] in {'current_source_capture', 'other_source_capture'} or
                   event['response_page_binding'] in {'current_source_capture', 'other_source_capture'}
                   for event in events)
            else 'same_task_unbound'),
        'events': events,
    }
    for field in ('method', 'resource_type', 'status_class', 'query_key_count',
            'omitted_query_key_count', 'response_state', 'content_type_class',
            'declared_length_bucket', 'redirect_count'):
        result[field] = [event[field] for event in events]
    result['page_binding'] = [event['page_binding'] for event in events]
    result['response_page_binding'] = [event['response_page_binding'] for event in events]
    result['form_submission_binding'] = [event['form_submission_binding'] for event in events]
    result['transport_error_class'] = [
        event.get('transport_error_class', 'not_observed') for event in events
    ]
    result['query_key_shape'] = [shape for event in events for shape in event['query_key_shapes']]
    result['redirect_status_code'] = [status for event in events for status in event['redirect_statuses']]
    return result


def _current_page_transport_axes(event: dict | None) -> tuple[dict | None, dict | None]:
    """Project only the exact request/response pair bound to the current page.

    The task history contains more detail than the primary transport axes, but
    it deliberately omits request bodies, header values, and response bodies.
    Keep those fields unknown rather than deriving them from a nearby form or
    from response shape buckets. Query-key names remain in the history's
    privacy-bounded shape projection only.
    """
    if event is None:
        return None, None

    method = str(event.get('method', 'UNKNOWN')).upper()
    if method not in SAFE_METHODS:
        method = 'UNKNOWN'
    query_count = event.get('query_key_count')
    if type(query_count) is not int or query_count < 0:
        query_count = None
    query_placement = ('query' if method == 'GET' and query_count is not None and query_count > 0
        else 'unknown')

    request = {
        'method': method,
        # Query placement is known only when the redacted history retained a
        # positive query-key count. A GET with no observed query may still have
        # unprojected request data, so do not claim an exclusive path placement.
        'placement': query_placement,
        'content_type_class': 'unknown',
        'encoding_chain': 'unknown',
        'charset_class': 'unknown',
        'parameter_projection_state': 'not_observed',
        'parameters_truncated': False,
        'parameters': [],
        'body_shape': 'unknown',
        'query_count': query_count,
        'form_count': None,
        'json_field_count': None,
        'multipart_part_count': None,
        'header_presence_class': 'unknown',
        'cookie_presence_class': 'unknown',
        'csrf_presence_class': 'unknown',
        'content_length': None,
    }
    request_shape = event.get('request_shape')
    if isinstance(request_shape, dict):
        if request_shape.get('state') == 'invalid':
            request['body_shape'] = 'invalid'
        else:
            media_type = request_shape['media_type_class']
            if media_type != 'unknown':
                request['content_type_class'] = media_type
            if request_shape['state'] == 'not_observed':
                request['body_shape'] = 'not_observed'
            else:
                body_shape = request_shape['body_shape']
                request['body_shape'] = body_shape
                has_body = body_shape != 'empty'
                has_query = query_count is not None and query_count > 0
                request['placement'] = ('mixed' if has_body and has_query else
                    'body' if has_body else 'query' if has_query else 'unknown')
            if request_shape.get('schema') == REQUEST_SHAPE_SCHEMA:
                request['encoding_chain'] = request_shape['encoding_chain']
                request['charset_class'] = request_shape['charset_class']
                request['parameter_projection_state'] = request_shape['parameter_projection_state']
                request['parameters_truncated'] = request_shape['parameters_truncated']
                request['parameters'] = list(request_shape['parameters'])
                placements = {item['placement'] for item in request_shape['parameters']}
                shape_has_query = query_count is not None and query_count > 0 or 'query' in placements
                shape_has_body = request_shape['state'] == 'observed' and request_shape['body_shape'] != 'empty'
                request['placement'] = ('mixed' if shape_has_query and shape_has_body else
                    'query' if shape_has_query else 'body' if shape_has_body else 'unknown')
        # Item and length buckets remain attached to their exact HTTP event;
        # they are not copied into the legacy exact-count fields above.

    status_class = str(event.get('status_class', 'unknown'))
    if status_class not in {'1xx', '2xx', '3xx', '4xx', '5xx', 'transport', 'unknown'}:
        status_class = 'unknown'
    raw_content_type = str(event.get('content_type_class', 'unknown')).casefold()
    if raw_content_type in {'html', 'json', 'text'}:
        content_type = raw_content_type
    elif raw_content_type in {'other', 'javascript', 'css', 'xml', 'image', 'font', 'media', 'document'}:
        content_type = 'other'
    else:
        content_type = 'unknown'
    response_observed = event.get('response_state') == 'observed'
    response = {
        'status_class': status_class,
        'status_shape': 'unknown',
        'content_type_class': content_type,
        'charset_class': 'unknown',
        # The current page is client-observed HTML, but the task-history
        # contract contains only a declared-length bucket, not byte length.
        'body_length': None,
        'body_shape': ('document_markup' if event.get('resource_type') == 'document' and
            content_type == 'html' else 'unknown'),
        'header_presence_class': 'unknown',
        'cache_shape': 'unknown',
        'redirect_hop_count': event.get('redirect_count') if response_observed else None,
        'redirect_location_class': 'unknown',
        'redirect_chain_shape': 'unknown',
        'connection_outcome': ('transport_error' if status_class == 'transport' else
            'received' if status_class != 'unknown' else 'unknown'),
        'csp_script_policy_class': 'unknown',
    }
    return request, response


def build_successor(capture: dict, analysis: dict, task: dict, *, action_count: int,
                    http_history: dict | None = None, browser_actions: dict | None = None,
                    session_import: dict | None = None):
    if capture.get('capture_id') != analysis.get('capture_id'):
        raise ValueError('capture_analysis_binding_mismatch')
    if analysis.get('attestation_status') != 'client_observation_only':
        raise ValueError('unexpected_source_attestation_state')
    javascript = project_browser_javascript_capture(capture, analysis)
    return _build_successor_from_javascript(analysis, task, action_count=action_count,
        http_history=http_history, browser_actions=browser_actions, javascript=javascript,
        session_import=session_import)


def build_successor_from_analysis(analysis: dict, task: dict, *, action_count: int,
                                  http_history: dict | None = None,
                                  browser_actions: dict | None = None,
                                  session_import: dict | None = None):
    """Build a context from the sanitized analysis already stored for a task.

    The original raw script capture is intentionally not persisted in task
    events. This path is only for server-stored analysis receipts (for example,
    the DeepSeek task context); live candidate inference must use
    ``build_successor`` with the exact capture.
    """
    if analysis.get('attestation_status') != 'client_observation_only':
        raise ValueError('unexpected_source_attestation_state')
    javascript = project_persisted_browser_javascript_analysis(
        analysis, expected_origin=task.get('target_origin'))
    return _build_successor_from_javascript(analysis, task, action_count=action_count,
        http_history=http_history, browser_actions=browser_actions, javascript=javascript,
        session_import=session_import)


def _build_successor_from_javascript(analysis: dict, task: dict, *, action_count: int,
                                     http_history: dict | None, browser_actions: dict | None,
                                     javascript: dict, session_import: dict | None = None):
    dom = analysis.get('dom')
    if not isinstance(dom, dict):
        raise ValueError('dom_observation_missing')
    scripts = analysis.get('scripts')
    if not isinstance(scripts, list):
        raise ValueError('script_observation_missing')

    # Both entry points use the same abstract successor builder. The live path
    # has already bound raw source to its receipt; the persisted path receives
    # only the server-generated, sanitized analysis record.
    parsed = (javascript['source_coverage_class'] == 'complete'
        and bool(scripts) and all(row.get('parse_status') == 'parsed' for row in scripts))
    # A page with no <script> elements can still execute inline handlers or
    # javascript: links. Only the bound projection can prove the JS surface is
    # actually empty; otherwise retain an explicit partial/unknown state.
    no_scripts = javascript['source_coverage_class'] == 'no_script_elements'
    syntax_observed = parsed or no_scripts
    parsed_scripts = [row for row in scripts if row.get('parse_status') == 'parsed']
    ast_node_count = (0 if no_scripts else javascript['ast_node_count']
        if javascript['ast_node_count'] is not None else 'not_observed')
    syntax_shape = ('parsed_ast' if parsed else 'empty' if no_scripts
        else 'partial_parsed_ast' if parsed_scripts else 'not_observed')
    document = analysis.get('document_structure')
    if isinstance(document, dict):
        document_observation = dict(document)
    else:
        document_observation = {
            'element_count': dom['element_count'],
            'script_count': dom['script_element_count'],
            'doctype': 'not_observed',
            'html_lang': 'not_observed',
            'title_shape': 'not_observed',
        }
    navigation = analysis.get('navigation')
    navigation_observation = dict(navigation) if isinstance(navigation, dict) else {'link_count': dom['link_count']}
    http_model = normalize_task_http_history_for_model(http_history,
        current_capture_id=analysis['capture_id'])
    current_document_responses = [event for event in (http_model or {}).get('events', [])
        if event['resource_type'] == 'document' and
        event['response_page_binding'] == 'current_source_capture']
    current_document_response = current_document_responses[0] if len(current_document_responses) == 1 else None
    request_transport, response_transport = _current_page_transport_axes(current_document_response)
    # An authenticated session changes what the page could show, so the model
    # needs to know about it — but only as an abstract class, and only when a
    # session was actually recorded for this task.  With no record the axis is
    # omitted, which the tokenizer renders as `auth_state_presence=not_observed`
    # rather than as "anonymous".
    from .task_session_import import auth_axis_from_audit
    auth_axis = auth_axis_from_audit(session_import)
    observation = {
        'document_structure': document_observation,
        'navigation': navigation_observation,
        'request_transport': request_transport,
        'response_transport': response_transport,
        'javascript_surface': {
            'script_count': javascript['script_count'],
            'event_handler_count': javascript['event_handler_count'],
            'ast_node_count': ast_node_count,
            'ast_node_shape': javascript['ast_node_shape'],
            'syntax_shape': syntax_shape,
            'captured_script_count': javascript['captured_script_count'],
            'omitted_script_count': javascript['omitted_script_count'],
            'parse_failure_count': javascript['parse_failure_count'],
            'cpg_unavailable_count': javascript['cpg_unavailable_count'],
            'source_coverage_class': javascript['source_coverage_class'],
            'cpg_coverage_class': javascript['cpg_coverage_class'],
            'source_category': javascript['source_category'],
            'sink_category': javascript['sink_category'],
            'fetch_count': javascript['fetch_count'],
            'fetch_method': javascript['fetch_method'],
            'fetch_target_shape': javascript['fetch_target_shape'],
            'xhr_count': javascript['xhr_count'],
            'xhr_method': javascript['xhr_method'],
            'xhr_target_shape': javascript['xhr_target_shape'],
            'parser_error_class': javascript['parser_error_class'],
            'dynamic_code_presence': javascript['dynamic_code_presence'],
            'storage_api_presence': javascript['storage_api_presence'],
        },
        # No page/runtime failure receipt is currently part of this snapshot.
        # Keep this axis missing so the model asks for telemetry instead of
        # interpreting an HTTP status or an absent error event as "no failure".
        'failure_feedback': None,
        'belief_and_replay': {
            'observation_presence': 'present',
            'history_action': 'none' if action_count == 0 else 'prior_action_recorded',
            'history_length': action_count,
            'step_budget': max(0, task['config']['max_actions'] - action_count),
            'process_step': 'baseline',
        },
        'browser_http_history': http_model,
        # DOM interaction receipts are a separate passive axis from the
        # task's executable probe budget/action ledger above. No field value,
        # label, route, action UUID, or timestamp enters this projection.
        'browser_action_history': browser_actions,
        # Abstract session class only; None means no session was recorded.
        'auth_state': auth_axis,
    }

    def axis(state, value, provenance):
        return {'state': state, 'value': value, 'provenance': provenance}

    core = {
        'method': axis('not_observed', 'not_observed', 'main_document_method_not_captured'),
        'surface_context': axis('observed', 'html_document', 'current_browser_dom'),
        'surface_family': axis('observed', 'document_markup', 'current_browser_dom'),
        'parameter_role': axis('not_observed', 'not_observed', 'form_controls_not_projected'),
        'encoding_observed': axis('not_observed', 'not_observed', 'no_runtime_request_capture'),
        'filter_class': axis('not_observed', 'not_observed', 'no_filter_effect_observation'),
        'filter_state': axis('not_observed', 'not_observed', 'no_filter_effect_observation'),
        'surface_syntax_observed': axis('observed' if syntax_observed else 'not_observed',
            'parsed_ast' if parsed else 'empty' if no_scripts else 'not_observed',
            'captured_same_origin_scripts' if parsed else 'observed_no_script_elements' if no_scripts else 'incomplete_or_unavailable_script_analysis'),
        'surface_shape_observed': axis('observed', 'document', 'current_browser_dom'),
        'response_shape_observed': axis('not_observed', 'not_observed', 'response_shape_not_captured'),
        'history_action': axis('observed', 'none' if action_count == 0 else 'prior_action_recorded', 'task_action_ledger'),
        'belief_state': axis('unknown', 'unknown', 'no_calibrated_prior'),
        'step_budget': axis('observed', max(0, task['config']['max_actions'] - action_count), 'task_action_budget'),
    }
    if current_document_response is not None:
        method = current_document_response['method']
        if method in SAFE_METHODS and method != 'UNKNOWN':
            core['method'] = axis('observed', method.casefold(),
                'same_task_response_page_bound_document_request')
        response_shape = (response_transport or {}).get('body_shape')
        if current_document_response['response_state'] == 'observed':
            if response_shape in {'document_markup', 'other'}:
                core['response_shape_observed'] = axis('observed', response_shape,
                    'same_task_response_page_bound_http_body_shape')
            else:
                core['response_shape_observed'] = axis('unknown', 'unknown',
                    'same_task_response_page_bound_body_shape_unavailable')
        if request_transport is not None:
            parameter_state = request_transport.get('parameter_projection_state')
            parameters = request_transport.get('parameters') or []
            if parameter_state == 'observed' and parameters:
                role_values = sorted({item['role'] for item in parameters})
                role_value = role_values[0] if len(role_values) == 1 else 'mixed'
                core['parameter_role'] = axis('observed', role_value,
                    'same_task_page_bound_http_parameter_shape')
            elif parameter_state == 'partial':
                core['parameter_role'] = axis('unknown', 'partial',
                    'same_task_page_bound_http_parameter_shape_partial')
            encoding = request_transport.get('encoding_chain')
            if encoding not in {None, 'unknown', 'not_observed', 'none'}:
                core['encoding_observed'] = axis('observed', encoding,
                    'same_task_page_bound_http_request_encoding')
    return {
        'record': encode_successor(observation, core),
        'input_contract': 'bba-desktop-browser-source-successor-v7',
        'source_capture_id': analysis['capture_id'],
        'source_attestation': 'client_observation_only',
    }
