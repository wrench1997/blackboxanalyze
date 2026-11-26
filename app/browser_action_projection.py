"""Privacy-bounded projection of real, task-bound Chromium DOM actions."""
from __future__ import annotations

import uuid
from collections.abc import Mapping


MAX_BROWSER_ACTION_ROWS = 20
MAX_TASK_EVENT_WINDOW = 500
_ENUMS = {
    'event_type': {'click', 'input', 'change', 'submit'},
    'target_tag': {'a', 'button', 'form', 'input', 'select', 'summary', 'textarea', 'other'},
    'semantic_role': {'button', 'checkbox', 'combobox', 'form', 'link', 'listbox', 'menuitem',
        'option', 'radio', 'searchbox', 'switch', 'textbox', 'other'},
    'control_type': {'button', 'checkbox', 'color', 'date', 'datetime-local', 'email', 'file',
        'hidden', 'image', 'month', 'number', 'password', 'radio', 'range', 'reset', 'search',
        'select-multiple', 'select-one', 'submit', 'tel', 'text', 'textarea', 'time', 'url',
        'week', 'not_applicable', 'other'},
    'control_state': {'checked', 'empty', 'nonempty', 'not_applicable', 'not_observed', 'unchecked'},
    'form_method': {'dialog', 'get', 'not_applicable', 'other', 'post'},
    'same_origin_form': {'no', 'not_applicable', 'unknown', 'yes'},
    'input_kind': {'delete', 'format', 'history', 'insert', 'not_applicable', 'other', 'replace'},
}


def _canonical_uuid(value):
    try:
        normalized = str(uuid.UUID(value))
    except (TypeError, ValueError, AttributeError):
        return None
    return normalized if normalized == value else None


def _count(value):
    return type(value) is int and 0 <= value <= 256


def project_browser_actions(event_rows, *, task_id, current_capture_id=None,
                            window_truncated=False):
    """Project only allowlisted action shape; never expose IDs, labels or values."""
    task_id = _canonical_uuid(task_id)
    if task_id is None or type(window_truncated) is not bool:
        raise ValueError('invalid_browser_action_scope')
    if current_capture_id is not None and _canonical_uuid(current_capture_id) != current_capture_id:
        raise ValueError('invalid_browser_action_current_capture')
    if not isinstance(event_rows, (list, tuple)):
        raise ValueError('invalid_browser_action_event_window')

    normalized_rows = []
    seen_sequences = set()
    for row in event_rows:
        if not isinstance(row, Mapping) or row.get('task_id') != task_id:
            raise ValueError('invalid_browser_action_event_window')
        sequence = row.get('sequence')
        if type(sequence) is not int or sequence < 1 or sequence in seen_sequences:
            raise ValueError('invalid_browser_action_event_window')
        seen_sequences.add(sequence)
        normalized_rows.append(dict(row))
    normalized_rows.sort(key=lambda item: item['sequence'])

    known_captures = set()
    actions = []
    for row in normalized_rows:
        kind, payload = row.get('type'), row.get('payload')
        if kind == 'browser_source_analysis' and isinstance(payload, Mapping):
            capture_id = _canonical_uuid(payload.get('capture_id'))
            if capture_id:
                known_captures.add(capture_id)
            continue
        if kind != 'browser_action_batch':
            continue
        if (not isinstance(payload, Mapping) or payload.get('source') != 'desktop_chromium_isolated_world_dom_events' or
                payload.get('classification') != 'client_action_observation_not_vulnerability_evidence' or
                not isinstance(payload.get('records'), list) or
                not 1 <= len(payload['records']) <= 100):
            raise ValueError('invalid_browser_action_batch_event')
        for record in payload['records']:
            if not isinstance(record, Mapping):
                raise ValueError('invalid_browser_action_record')
            if any(not isinstance(record.get(field), str) or record[field] not in allowed
                   for field, allowed in _ENUMS.items()):
                raise ValueError('invalid_browser_action_record')
            if (record.get('is_trusted') is not True or not _count(record.get('form_control_count')) or
                    not _count(record.get('form_required_count')) or
                    record['form_required_count'] > record['form_control_count'] or
                    not isinstance(record.get('action_id'), str) or
                    _canonical_uuid(record.get('action_id')) != record.get('action_id') or
                    type(record.get('observed_at_ms')) is not int or
                    not 0 <= record['observed_at_ms'] <= 9_007_199_254_740_991):
                raise ValueError('invalid_browser_action_record')
            if record['form_method'] == 'not_applicable':
                if (record['form_control_count'] != 0 or record['form_required_count'] != 0 or
                        record['same_origin_form'] != 'not_applicable'):
                    raise ValueError('invalid_browser_action_record')
            elif record['same_origin_form'] == 'not_applicable':
                raise ValueError('invalid_browser_action_record')
            if record['event_type'] == 'submit' and record['target_tag'] != 'form':
                raise ValueError('invalid_browser_action_record')
            page_capture_id = record.get('page_capture_id')
            if page_capture_id is None:
                page_binding = 'same_task_unbound'
            elif _canonical_uuid(page_capture_id) != page_capture_id or page_capture_id not in known_captures:
                page_binding = 'unknown'
            else:
                page_binding = ('current_source_capture' if page_capture_id == current_capture_id
                    else 'other_source_capture')
            actions.append({
                'event_type': record['event_type'],
                'target_tag': record['target_tag'],
                'semantic_role': record['semantic_role'],
                'control_type': record['control_type'],
                'control_state': record['control_state'],
                'form_method': record['form_method'],
                'form_control_count': record['form_control_count'],
                'form_required_count': record['form_required_count'],
                'same_origin_form': record['same_origin_form'],
                'input_kind': record['input_kind'],
                'page_binding': page_binding,
            })
    recent = actions[-MAX_BROWSER_ACTION_ROWS:]
    return {
        'state': 'observed' if actions else 'not_observed',
        'action_count': len(actions),
        'included_count': len(recent),
        'truncated': len(actions) > len(recent),
        'window_truncated': window_truncated,
        'events': recent,
    }


def validate_browser_action_history_projection(value, *, expected_window_truncated=None):
    """Validate the privacy-bounded projection consumed by a source-row adapter."""
    required = {'state', 'action_count', 'included_count', 'truncated',
        'window_truncated', 'events'}
    if not isinstance(value, Mapping) or set(value) != required:
        raise ValueError('invalid_browser_action_history_projection')
    count = value.get('action_count')
    included = value.get('included_count')
    truncated = value.get('truncated')
    window_truncated = value.get('window_truncated')
    events = value.get('events')
    if (value.get('state') not in {'observed', 'not_observed'} or
            type(count) is not int or not 0 <= count <= MAX_TASK_EVENT_WINDOW * 100 or
            type(included) is not int or included != min(count, MAX_BROWSER_ACTION_ROWS) or
            type(truncated) is not bool or truncated != (count > included) or
            type(window_truncated) is not bool or
            (expected_window_truncated is not None and
             window_truncated is not expected_window_truncated) or
            not isinstance(events, list) or len(events) != included or
            (value['state'] == 'observed') != (count > 0)):
        raise ValueError('invalid_browser_action_history_projection')

    allowed_page_bindings = {'current_source_capture', 'other_source_capture',
        'same_task_unbound', 'unknown'}
    event_fields = set(_ENUMS) | {'form_control_count', 'form_required_count', 'page_binding'}
    normalized_events = []
    for event in events:
        if not isinstance(event, Mapping) or set(event) != event_fields:
            raise ValueError('invalid_browser_action_history_projection')
        for field, allowed in _ENUMS.items():
            if not isinstance(event.get(field), str) or event[field] not in allowed:
                raise ValueError('invalid_browser_action_history_projection')
        if (not _count(event.get('form_control_count')) or
                not _count(event.get('form_required_count')) or
                event['form_required_count'] > event['form_control_count'] or
                event.get('page_binding') not in allowed_page_bindings):
            raise ValueError('invalid_browser_action_history_projection')
        if event['form_method'] == 'not_applicable':
            if (event['form_control_count'] != 0 or event['form_required_count'] != 0 or
                    event['same_origin_form'] != 'not_applicable'):
                raise ValueError('invalid_browser_action_history_projection')
        elif event['same_origin_form'] == 'not_applicable':
            raise ValueError('invalid_browser_action_history_projection')
        if event['event_type'] == 'submit' and event['target_tag'] != 'form':
            raise ValueError('invalid_browser_action_history_projection')
        normalized_events.append({field: event[field] for field in event_fields})
    # Keep stable event field order for deterministic downstream serialization.
    event_order = list(_ENUMS) + ['form_control_count', 'form_required_count', 'page_binding']
    normalized_events = [{field: event[field] for field in event_order} for event in normalized_events]
    return {
        'state': value['state'], 'action_count': count, 'included_count': included,
        'truncated': truncated, 'window_truncated': window_truncated,
        'events': normalized_events,
    }


def project_task_browser_actions(store, task, *, event_rows=None, current_capture_id=None):
    task_id = task.get('id') if isinstance(task, dict) else None
    revision = task.get('revision') if isinstance(task, dict) else None
    if not isinstance(task_id, str) or type(revision) is not int or revision < 1:
        raise ValueError('invalid_browser_action_scope')
    after = max(0, revision - MAX_TASK_EVENT_WINDOW)
    if event_rows is None:
        event_rows = store.event_list(task_id, after, MAX_TASK_EVENT_WINDOW)
    if not isinstance(event_rows, (list, tuple)):
        raise ValueError('invalid_browser_action_event_window')
    window = []
    for row in event_rows:
        if (not isinstance(row, Mapping) or row.get('task_id') != task_id or
                type(row.get('sequence')) is not int or row['sequence'] < 1):
            raise ValueError('invalid_browser_action_event_window')
        if after < row['sequence'] <= revision:
            window.append(row)
    window.sort(key=lambda item: item['sequence'])
    if [row['sequence'] for row in window] != list(range(after + 1, revision + 1)):
        raise ValueError('incomplete_browser_action_event_window')
    return project_browser_actions(window, task_id=task_id, current_capture_id=current_capture_id,
        window_truncated=revision > MAX_TASK_EVENT_WINDOW)
