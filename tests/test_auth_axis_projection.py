"""The auth axis: from a recorded session import to a model-visible token.

Three things are being pinned here, in order of how easy they are to get wrong:

1. the projection from the session-import audit record onto the tokenizer's
   declared fields (notably booleans → present/absent, which the vocabulary
   requires);
2. "not observed" must never render as "anonymous" — an unverified task is not a
   task proven to have no session;
3. the record that reaches the model must not contain a cookie name, value,
   domain or path.

Vocabulary membership is proved separately by
``scripts/probe_auth_axis_vocabulary.py`` against the deployed checkpoint; a unit
test cannot afford to load a 685 MB checkpoint.
"""

from __future__ import annotations

import base64
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ORIGIN = "http://127.0.0.1:19793"


# ---------------------------------------------------------------------------
# projection
# ---------------------------------------------------------------------------

def test_declared_axis_fields_match_the_tokenizer():
    """A drifted field name would emit a token outside the vocabulary."""
    from app import pg331_web_tokenizer as tokenizer
    from app.task_session_import import AUTH_AXIS_FIELDS

    assert AUTH_AXIS_FIELDS == tuple(tokenizer._AUTH_STATE_FIELD_VALUES)


def test_not_observed_axis_is_not_anonymous():
    from app.task_session_import import not_observed_auth_axis

    axis = not_observed_auth_axis()
    assert axis['state'] == 'not_observed'
    assert axis['session_role_class'] == 'unknown'
    assert axis['import_mode'] == 'not_observed'
    # the important distinction: unknown, not "verified anonymous"
    assert axis['session_role_class'] != 'anonymous'


def test_booleans_become_vocabulary_words_not_python_bools():
    """``classify_auth_state`` reports booleans; the vocabulary wants words."""
    from app.task_session_import import auth_axis_from_audit, classify_auth_state

    projection = classify_auth_state(
        [{'name': 'sid', 'value': 'v', 'domain': '127.0.0.1',
          'secure': True, 'http_only': True}], ORIGIN)
    assert projection['credential_class_present'] is True      # a bool, upstream

    axis = auth_axis_from_audit({'mode': 'browser_profile', 'auth': projection})
    assert axis['credential_class_present'] == 'present'
    assert axis['secure_cookie_present'] == 'present'
    assert axis['http_only_cookie_present'] == 'present'
    assert all(not isinstance(value, bool) for value in axis.values())
    assert axis['state'] == 'observed'
    assert axis['import_mode'] == 'browser_profile'


def test_a_session_verified_absent_keeps_its_honest_words():
    from app.task_session_import import auth_axis_from_audit, classify_auth_state

    projection = classify_auth_state([], ORIGIN)
    axis = auth_axis_from_audit({'mode': 'in_app_login', 'auth': projection})
    assert axis['state'] == 'not_observed'
    assert axis['session_role_class'] == 'anonymous'
    assert axis['cookie_count_bucket'] == 'zero'
    assert axis['credential_class_present'] == 'absent'


def test_no_record_yields_no_axis_so_presence_reads_not_observed():
    from app.task_session_import import auth_axis_from_audit

    # Nothing recorded, or nothing usable: omit the axis entirely.
    assert auth_axis_from_audit(None) is None
    assert auth_axis_from_audit({}) is None
    assert auth_axis_from_audit({'auth': 'not-a-mapping'}) is None
    assert auth_axis_from_audit({'auth': {'auth_state': 'unknown'}}) is None
    assert auth_axis_from_audit({'auth': {'auth_state': 'something_else'}}) is None


def test_a_recorded_empty_session_is_distinguishable_from_no_record():
    """`imported and found none` must not collapse into `never imported`."""
    from app.task_session_import import auth_axis_from_audit, classify_auth_state

    assert auth_axis_from_audit(None) is None
    checked = auth_axis_from_audit(
        {'mode': 'browser_profile', 'auth': classify_auth_state([], ORIGIN)})
    assert checked is not None
    assert checked['state'] == 'not_observed'
    assert checked['session_role_class'] == 'anonymous'


def test_out_of_vocabulary_values_degrade_to_unknown_instead_of_leaking():
    """A hand-edited projection must not smuggle an arbitrary string into a token."""
    from app.task_session_import import auth_axis_from_audit

    axis = auth_axis_from_audit({'mode': 'not-a-mode',
        'auth': {'auth_state': 'observed', 'session_role_class': 'root',
                 'auth_scope_class': 'galaxy', 'cookie_count_bucket': 'several',
                 'classification_basis': 'trust_me'}})
    assert axis['import_mode'] == 'unknown'
    assert axis['session_role_class'] == 'unknown'
    assert axis['auth_scope_class'] == 'unknown'
    assert axis['cookie_count_bucket'] == 'unknown'
    assert axis['classification_basis'] == 'unknown'


def test_the_tokenizer_emits_the_axis_without_loss():
    from app import pg331_web_tokenizer as tokenizer
    from app.task_session_import import auth_axis_from_audit, classify_auth_state

    projection = classify_auth_state(
        [{'name': 'admin_token', 'value': 'v', 'domain': '127.0.0.1'}], ORIGIN)
    result = tokenizer.tokenize_web_observation({'auth_state':
        auth_axis_from_audit({'mode': 'browser_profile', 'auth': projection})})
    tokens = result['context_tokens']
    assert 'auth_state_presence=observed' in tokens
    assert 'axis_begin=auth_state' in tokens
    assert 'auth_state_field_session_role_class=privileged' in tokens
    assert 'auth_state_field_classification_basis=cookie_name_shape_heuristic_v1' in tokens
    assert 'axis_end=auth_state' in tokens


def test_the_tokenizer_refuses_a_session_claimed_without_credentials():
    from app import pg331_web_tokenizer as tokenizer

    with pytest.raises(ValueError) as error:
        tokenizer.tokenize_web_observation({'auth_state': {
            'state': 'not_observed', 'import_mode': 'browser_profile',
            'session_role_class': 'authenticated', 'auth_scope_class': 'single_origin',
            'cookie_count_bucket': 'one', 'credential_class_present': 'present',
            'secure_cookie_present': 'absent', 'http_only_cookie_present': 'absent',
            'classification_basis': 'cookie_name_shape_heuristic_v1'}})
    assert 'auth_state_not_observed_but_credential_present' in str(error.value)


# ---------------------------------------------------------------------------
# store boundary
# ---------------------------------------------------------------------------

@pytest.fixture()
def store():
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool

    from app.audit_task_store import AuditTaskStore, metadata

    engine = create_engine('sqlite://', connect_args={'check_same_thread': False},
                           poolclass=StaticPool)
    metadata.create_all(engine)
    try:
        yield AuditTaskStore(engine)
    finally:
        engine.dispose()


def _audit(**overrides):
    from app import task_session_intake as intake
    from app import task_session_import as session_import

    material = session_import.validate_import(
        {'mode': 'cookie_jar', 'consent': True,
         'cookies': [{'name': 'sid', 'value': 'super-secret-value',
                      'domain': '127.0.0.1'}]}, origin=ORIGIN)
    return intake.audit_record({**material, 'lane': 'website_only',
                                'source': {'schema': 'x', 'mode': 'cookie_jar'},
                                **overrides})


def test_a_session_import_is_recorded_and_read_back(store):
    task = store.create(ORIGIN)
    stored_task, stored_audit, duplicate = store.record_session_import(
        task['id'], _audit())
    assert duplicate is False
    assert stored_task['revision'] > task['revision']
    assert stored_audit['auth']['auth_state'] == 'observed'

    latest = store.latest_session_import(task['id'])
    assert latest == stored_audit

    # recording the identical projection again is idempotent
    _, again, duplicate_again = store.record_session_import(task['id'], _audit())
    assert duplicate_again is True
    assert again == stored_audit


def test_no_session_record_means_none_not_a_guess(store):
    task = store.create(ORIGIN)
    assert store.latest_session_import(task['id']) is None


def test_a_cookie_name_or_value_can_never_be_stored(store):
    task = store.create(ORIGIN)
    for injected in (
        {'cookies': [{'name': 'sid', 'value': 'v'}]},
        {'auth': {'auth_state': 'observed', 'name': 'sid'}},
        {'source': {'mode': 'browser_profile', 'value': 'v'}},
        {'source': {'mode': 'browser_profile', 'domain': '127.0.0.1'}},
        {'source': {'mode': 'browser_profile', 'profile_path': r'C:\x\y'}},
        {'source': {'mode': 'browser_profile', 'profile_label': 'Default',
                    'cookie': 'sid=v'}},
    ):
        payload = _audit()
        for key, value in injected.items():
            if key == 'auth':
                payload['auth'].update(value)
            else:
                payload.update({key: value})
        with pytest.raises(Exception) as error:
            store.record_session_import(task['id'], payload)
        assert 'forbidden_key' in str(error.value) or 'unexpected_keys' in str(error.value)


def test_a_wrong_or_hand_edited_audit_is_refused(store):
    task = store.create(ORIGIN)

    wrong_schema = _audit()
    wrong_schema['schema'] = 'bba-session-import-v1.audit'
    with pytest.raises(Exception) as error:
        store.record_session_import(task['id'], wrong_schema)
    assert 'session_audit_schema_mismatch' in str(error.value)

    bad_count = _audit()
    bad_count['imported_cookie_count'] = -1
    with pytest.raises(Exception) as error:
        store.record_session_import(task['id'], bad_count)
    assert 'session_audit_cookie_count_invalid' in str(error.value)

    claims_raw = _audit()
    claims_raw['raw_cookie_persisted'] = True
    with pytest.raises(Exception) as error:
        store.record_session_import(task['id'], claims_raw)
    assert 'session_audit_raw_material_flag_invalid' in str(error.value)

    bad_state = _audit()
    bad_state['auth']['auth_state'] = 'maybe'
    with pytest.raises(Exception) as error:
        store.record_session_import(task['id'], bad_state)
    assert 'session_audit_auth_state_invalid' in str(error.value)


def test_a_finished_task_cannot_have_its_session_class_rewritten(store):
    task = store.create(ORIGIN)
    store.control(task['id'], 'cancel')
    with pytest.raises(Exception) as error:
        store.record_session_import(task['id'], _audit())
    assert 'session_import_requires_active_task' in str(error.value)


# ---------------------------------------------------------------------------
# successor
# ---------------------------------------------------------------------------

def _capture():
    import uuid

    return {'capture_id': str(uuid.uuid4()), 'origin': ORIGIN, 'page_path': '/',
        'dom': {'element_count': 8, 'form_count': 1, 'control_count': 2,
            'link_count': 3, 'script_element_count': 1, 'inline_event_handler_count': 0},
        'scripts': [{'path': '/app.js', 'source': 'function show(x){ node.textContent=x; }'}],
        'omitted_script_count': 0,
        'script_dom_binding': {'schema': 'bba-script-dom-binding-v1',
            'state': 'matched_by_url_and_source_fingerprint', 'dom_script_element_count': 1,
            'inspected_script_count': 1, 'executable_script_count': 1, 'inert_script_count': 0,
            'inventory_truncated_count': 0, 'source_unavailable_count': 0,
            'runtime_script_count': 1, 'matched_inline_count': 0,
            'matched_external_count': 1, 'unmatched_dom_count': 0,
            'unmatched_runtime_count': 0}}


def test_without_a_session_record_the_axis_says_not_observed():
    from app.browser_source_analysis import analyze_capture
    from app.browser_source_successor import build_successor

    body = _capture()
    analysis = analyze_capture(body, body['origin'])
    record = build_successor(body, analysis, {'config': {'max_actions': 12}},
                             action_count=0)['record']
    tokens = record['context_tokens']
    assert 'auth_state_presence=not_observed' in tokens
    assert not any(token.startswith('auth_state_field_') for token in tokens)


def test_a_recorded_session_reaches_the_model_context_as_an_abstract_class():
    from app.browser_source_analysis import analyze_capture
    from app.browser_source_successor import build_successor

    body = _capture()
    analysis = analyze_capture(body, body['origin'])
    record = build_successor(body, analysis, {'config': {'max_actions': 12}},
        action_count=0, session_import=_audit())['record']
    tokens = record['context_tokens']

    assert 'auth_state_presence=observed' in tokens
    assert 'axis_begin=auth_state' in tokens
    assert 'auth_state_field_state=observed' in tokens
    assert 'auth_state_field_import_mode=cookie_jar' in tokens
    assert 'auth_state_field_session_role_class=authenticated' in tokens

    # and the secret itself must not have followed it into the context
    serialized = json.dumps(record, ensure_ascii=False)
    assert 'super-secret-value' not in serialized
    assert '"sid"' not in serialized


def test_the_model_input_hash_changes_when_the_session_changes():
    """Two runs that differ only by session must not look identical to the model."""
    from app.browser_source_analysis import analyze_capture
    from app.browser_source_successor import build_successor

    body = _capture()
    analysis = analyze_capture(body, body['origin'])
    task = {'config': {'max_actions': 12}}
    anonymous = build_successor(body, analysis, task, action_count=0)['record']
    authenticated = build_successor(body, analysis, task, action_count=0,
        session_import=_audit())['record']
    assert anonymous['input_sha256'] != authenticated['input_sha256']


# ---------------------------------------------------------------------------
# the production seam
# ---------------------------------------------------------------------------

def test_a_recorded_session_reaches_the_context_deepseek_actually_reads():
    """The unit tests cover ``build_successor``; DeepSeek calls ``build_task_context``.

    A projection wired into the wrong call site would still leave the model blind,
    so this goes through the real entry point and the real store.
    """
    from app.deepseek_task_chat import build_task_context

    engine, store = _memory_store()
    try:
        task = store.create(ORIGIN)
        store.record_browser_source(task['id'], _capture())
        store.record_session_import(task['id'], _audit())
        reloaded = store.get(task['id'])
        context = build_task_context(store, reloaded)

        projection = context['latest_source_projection']
        tokens = projection['abstract_tokens']
        assert 'auth_state_presence=observed' in tokens
        assert 'auth_state_field_session_role_class=authenticated' in tokens
        assert 'auth_state_field_import_mode=cookie_jar' in tokens
        assert projection['tokens_included'] is True
        assert projection['required_window'] <= 1024

        # the cookie itself must not have travelled with it
        assert 'super-secret-value' not in json.dumps(context, ensure_ascii=False)
    finally:
        engine.dispose()


def test_the_production_context_separates_all_three_auth_states():
    """`no record`, `imported none`, `authenticated` must not collapse into one."""
    from app.deepseek_task_chat import build_task_context

    hashes = set()
    seen = {}
    engine, store = _memory_store()
    try:
        # no import at all
        bare = store.create(ORIGIN)
        store.record_browser_source(bare['id'], _capture())
        context = build_task_context(store, store.get(bare['id']))
        tokens = context['latest_source_projection']['abstract_tokens']
        seen['no_record'] = [t for t in tokens if t.startswith('auth_state')]
        hashes.add(context['latest_source_projection']['input_sha256'])

        # imported, nothing applied to this origin
        empty = store.create(ORIGIN)
        store.record_browser_source(empty['id'], _capture())
        store.record_session_import(empty['id'], _replayed_audit([]))
        context = build_task_context(store, store.get(empty['id']))
        tokens = context['latest_source_projection']['abstract_tokens']
        seen['imported_none'] = [t for t in tokens if t.startswith('auth_state')]
        hashes.add(context['latest_source_projection']['input_sha256'])

        # authenticated
        authed = store.create(ORIGIN)
        store.record_browser_source(authed['id'], _capture())
        store.record_session_import(authed['id'], _audit())
        context = build_task_context(store, store.get(authed['id']))
        tokens = context['latest_source_projection']['abstract_tokens']
        seen['authenticated'] = [t for t in tokens if t.startswith('auth_state')]
        hashes.add(context['latest_source_projection']['input_sha256'])
    finally:
        engine.dispose()

    assert seen['no_record'] == ['auth_state_presence=not_observed']
    assert 'auth_state_field_state=not_observed' in seen['imported_none']
    assert 'auth_state_field_session_role_class=anonymous' in seen['imported_none']
    assert 'auth_state_field_state=observed' in seen['authenticated']
    assert 'auth_state_field_session_role_class=authenticated' in seen['authenticated']
    assert len(hashes) == 3


def _memory_store():
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool

    from app.audit_task_store import AuditTaskStore, metadata

    engine = create_engine('sqlite://', connect_args={'check_same_thread': False},
                           poolclass=StaticPool)
    metadata.create_all(engine)
    return engine, AuditTaskStore(engine)


def _replayed_audit(cookies):
    """The audit a *profile* import produces, including an empty result."""
    from app import task_session_intake as intake
    from app.task_session_import import classify_auth_state, redact_for_audit

    projection = redact_for_audit({'origin': ORIGIN, 'mode': 'browser_profile',
                                   'cookies': cookies,
                                   'auth': classify_auth_state(cookies, ORIGIN)})
    return intake.audit_record({**projection, 'lane': 'website_only',
                                'source': {'schema': 'x', 'mode': 'browser_profile'}})


# ---------------------------------------------------------------------------
# the report projection
# ---------------------------------------------------------------------------

def test_the_report_shows_three_distinct_session_states():
    """The report is where a reader decides how much the session mattered."""
    engine, store = _memory_store()
    try:
        bare = store.create(ORIGIN)
        store.record_browser_source(bare['id'], _capture())
        assert store.report(bare['id'])['session_import']['state'] == 'not_observed'

        empty = store.create(ORIGIN)
        store.record_browser_source(empty['id'], _capture())
        store.record_session_import(empty['id'], _replayed_audit([]))
        assert store.report(empty['id'])['session_import']['state'] == 'observed_unauthenticated'

        authed = store.create(ORIGIN)
        store.record_browser_source(authed['id'], _capture())
        store.record_session_import(authed['id'], _audit())
        projection = store.report(authed['id'])['session_import']
        assert projection['state'] == 'observed_authenticated'
        assert projection['mode'] == 'cookie_jar'
        assert projection['session_role_class'] == 'authenticated'
        assert projection['imported_cookie_count'] == 1
        assert projection['classification_basis'] == 'cookie_name_shape_heuristic_v1'
        # no credential reached the report
        assert 'super-secret-value' not in json.dumps(projection, ensure_ascii=False)
        assert 'sid' not in json.dumps(projection, ensure_ascii=False)
    finally:
        engine.dispose()


def test_a_not_observed_report_says_so_instead_of_looking_anonymous():
    engine, store = _memory_store()
    try:
        task = store.create(ORIGIN)
        projection = store.report(task['id'])['session_import']
        # every field that could imply a verified session stays null
        for key in ('mode', 'session_role_class', 'cookie_count_bucket',
                    'imported_cookie_count', 'classification_basis'):
            assert projection[key] is None
        assert projection['model_context_effect'] == 'auth_axis_not_observed'
        assert '不是权限证明' in projection['claim_boundary']
    finally:
        engine.dispose()
