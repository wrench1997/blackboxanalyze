"""Pin the single-observation verdict: it correlates a location but can never confirm.

The range runs one action, so the matched-suite oracle (seven reviewed roles, one fresh container per
role) does not apply.  `evaluate_single_observation` grades that one persisted receipt instead, and the
safety property that matters is that it can **only** ever produce `candidate`: it emits no suite schema,
so `record_oracle_result` maps it to `candidate` / `matched_control_suite_required`.

These tests assert the refusals, because a grader that is too permissive here would be the one way a
single action could start looking like a confirmed finding.
"""
from __future__ import annotations

from app.audit_prototype_effect_oracle import (
    LANE_COUNTS, _trusted_rows, evaluate_single_observation)


class _Store:
    def __init__(self, task, actions, events):
        self._task = task
        self._actions = actions
        self._events = events

    def get(self, task_id):
        return self._task

    def action_list(self, task_id):
        return self._actions

    def event_list(self, task_id, limit=400):
        return self._events


def _task(**overrides):
    task = {
        'id': '11111111-1111-4111-8111-111111111111',
        'target_origin': 'http://127.0.0.1:19791',
        'status': 'discovering',
        'config': {'execution_purpose': 'disposable_evaluator_only',
                   'network_execution_enabled': True,
                   'model_authorized_probe': False},
    }
    task.update(overrides)
    return task


def _observed(action_id='22222222-2222-4222-8222-222222222222'):
    return [{'id': action_id, 'status': 'observed'}]


def _no_events():
    return []


def test_a_missing_task_scope_is_refused():
    store = _Store(_task(config={'execution_purpose': 'other'}), _observed(), _no_events())
    verdict = evaluate_single_observation(store, _task()['id'])
    assert verdict['status'] == 'incomplete'
    assert verdict['effect_gate'] == 'blocked'


def test_a_non_loopback_target_is_refused():
    store = _Store(_task(target_origin='https://example.test'), _observed(), _no_events())
    verdict = evaluate_single_observation(store, _task()['id'])
    assert verdict['status'] == 'incomplete'


def test_more_than_one_action_is_refused():
    actions = _observed() + [{'id': '33333333-3333-4333-8333-333333333333', 'status': 'observed'}]
    verdict = evaluate_single_observation(_Store(_task(), actions, _no_events()), _task()['id'])
    assert verdict['status'] == 'incomplete'
    assert verdict['reason'] == 'single_observation_required'


def test_an_unobserved_action_is_refused():
    actions = [{'id': '22222222-2222-4222-8222-222222222222', 'status': 'dispatched'}]
    verdict = evaluate_single_observation(_Store(_task(), actions, _no_events()), _task()['id'])
    assert verdict['status'] == 'incomplete'
    assert verdict['reason'] == 'observed_action_required'


def test_without_a_persisted_receipt_there_is_nothing_to_grade():
    verdict = evaluate_single_observation(_Store(_task(), _observed(), _no_events()), _task()['id'])
    assert verdict['status'] == 'incomplete'
    assert verdict['reason'] == 'single_observed_receipt_required'


def test_the_matched_suite_still_requires_its_full_lane():
    """`expected` is a caller-declared shape; the suite lane counts are untouched."""
    assert LANE_COUNTS['candidate'] == 2
    assert _trusted_rows([{'body': {}}], 'candidate') is None
    assert _trusted_rows([{'body': {}}], 'candidate', expected=1) is None  # still fails the checks
