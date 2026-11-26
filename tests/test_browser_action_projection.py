import json
import uuid

import pytest

from app.browser_action_projection import (
    project_browser_actions,
    project_task_browser_actions,
    validate_browser_action_history_projection,
)


def _record(*, page_capture_id=None, action_id=None):
    result = {
        'action_id': action_id or str(uuid.uuid4()),
        'event_type': 'input', 'is_trusted': True, 'target_tag': 'input',
        'semantic_role': 'textbox', 'control_type': 'text', 'control_state': 'nonempty',
        'form_method': 'post', 'form_control_count': 1, 'form_required_count': 1,
        'same_origin_form': 'yes', 'input_kind': 'insert', 'observed_at_ms': 1234,
    }
    if page_capture_id is not None:
        result['page_capture_id'] = page_capture_id
    return result


def test_projection_keeps_only_ordered_value_free_shape_and_exact_page_binding():
    task_id = str(uuid.uuid4())
    capture_id = str(uuid.uuid4())
    rows = [
        {'task_id': task_id, 'sequence': 1, 'type': 'browser_source_analysis',
         'payload': {'capture_id': capture_id}},
        {'task_id': task_id, 'sequence': 2, 'type': 'browser_action_batch',
         'payload': {'source': 'desktop_chromium_isolated_world_dom_events',
             'classification': 'client_action_observation_not_vulnerability_evidence',
             'records': [_record(page_capture_id=capture_id)]}},
    ]

    projected = project_browser_actions(rows, task_id=task_id, current_capture_id=capture_id)

    assert projected['state'] == 'observed'
    assert projected['action_count'] == projected['included_count'] == 1
    assert projected['events'][0]['event_type'] == 'input'
    assert projected['events'][0]['page_binding'] == 'current_source_capture'
    serialized = json.dumps(projected)
    assert 'action_id' not in serialized and 'observed_at_ms' not in serialized
    assert 'value' not in serialized and 'name' not in serialized


def test_no_rows_are_not_observed_and_truncated_window_is_explicit():
    task_id = str(uuid.uuid4())
    projected = project_browser_actions([], task_id=task_id, window_truncated=True)
    assert projected == {
        'state': 'not_observed', 'action_count': 0, 'included_count': 0,
        'truncated': False, 'window_truncated': True, 'events': [],
    }
    assert validate_browser_action_history_projection(projected,
        expected_window_truncated=True) == projected


def test_task_projection_requires_complete_revision_window_and_keeps_page_binding():
    task_id = str(uuid.uuid4())
    capture_id = str(uuid.uuid4())
    event_rows = [
        {'task_id': task_id, 'sequence': 1, 'type': 'task_created', 'payload': {}},
        {'task_id': task_id, 'sequence': 2, 'type': 'browser_source_analysis',
         'payload': {'capture_id': capture_id}},
        {'task_id': task_id, 'sequence': 3, 'type': 'browser_action_batch',
         'payload': {'source': 'desktop_chromium_isolated_world_dom_events',
             'classification': 'client_action_observation_not_vulnerability_evidence',
             'records': [_record(page_capture_id=capture_id)]}},
    ]

    class Store:
        def event_list(self, task_id_arg, after, limit):
            assert task_id_arg == task_id and after == 0 and limit == 500
            return event_rows

    projected = project_task_browser_actions(Store(), {'id': task_id, 'revision': 3},
        current_capture_id=capture_id)
    assert projected['events'][0]['page_binding'] == 'current_source_capture'
    with pytest.raises(ValueError, match='incomplete_browser_action_event_window'):
        project_task_browser_actions(Store(), {'id': task_id, 'revision': 4},
            event_rows=event_rows, current_capture_id=capture_id)


@pytest.mark.parametrize('bad_record', [
    {'event_type': {'attacker': 'object'}},
    {'is_trusted': False},
    {'form_control_count': True},
    {'observed_at_ms': 'time'},
])
def test_malformed_persisted_action_batch_fails_closed(bad_record):
    task_id = str(uuid.uuid4())
    record = _record()
    record.update(bad_record)
    rows = [{'task_id': task_id, 'sequence': 1, 'type': 'browser_action_batch',
        'payload': {'source': 'desktop_chromium_isolated_world_dom_events',
            'classification': 'client_action_observation_not_vulnerability_evidence',
            'records': [record]}}]
    with pytest.raises(ValueError):
        project_browser_actions(rows, task_id=task_id)


def test_unknown_batch_shape_is_not_silently_relabelled_as_no_actions():
    task_id = str(uuid.uuid4())
    rows = [{'task_id': task_id, 'sequence': 1, 'type': 'browser_action_batch',
        'payload': {'classification': 'unknown', 'records': []}}]
    with pytest.raises(ValueError, match='invalid_browser_action_batch_event'):
        project_browser_actions(rows, task_id=task_id)


def test_action_projection_validation_rejects_raw_or_inconsistent_fields():
    task_id = str(uuid.uuid4())
    projection = project_browser_actions([], task_id=task_id)
    raw = dict(projection, field_value='private')
    with pytest.raises(ValueError, match='invalid_browser_action_history_projection'):
        validate_browser_action_history_projection(raw)
    inconsistent = dict(projection, action_count=1, state='observed')
    with pytest.raises(ValueError, match='invalid_browser_action_history_projection'):
        validate_browser_action_history_projection(inconsistent)
