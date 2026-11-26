import copy
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, update
from sqlalchemy.pool import StaticPool

from app.audit_task_store import (AuditTaskStore, MissingTask, TaskConflict, TaskError,
                                  actions, events, metadata, origin, tasks)
from app.production_web_mode import ProductionScopeContract

@pytest.fixture
def store(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'tasks.sqlite'))
    metadata.create_all(engine)
    yield AuditTaskStore(engine)
    engine.dispose()

def started(store, **kwargs):
    task = store.create('http://127.0.0.1:18761', **kwargs)
    return store.control(task['id'], 'start')

def spec(**kwargs):
    result = dict(adapter_ref='fixture-adapter', target_origin='http://127.0.0.1:18761',
                  role_ref='fixture-role', input_hash='a'*64, effect_class='readonly')
    result.update(kwargs); return result

def passive_fixture_scope(*, allow_private_network=True, origin_value='http://fixture.test:18761', max_requests=12):
    return ProductionScopeContract(
        scope_id='5c7c6a12-4c9d-4f8c-917d-9dd74864a73a',
        authorization_reference='LOCAL-FIXTURE-1',
        base_origins=(origin_value,),
        dns_pins={origin_value: ('127.0.0.1',)},
        allow_private_network=allow_private_network,
        max_requests=max_requests,
        max_depth=2,
        max_redirects=1,
        max_concurrency=1,
        max_response_body_bytes=4096,
    ).to_mapping()

def test_create_persists_exact_passive_scope_and_audit_reference(store):
    scope = passive_fixture_scope()
    task = store.create('http://fixture.test:18761/candidate', scope_contract=scope)

    assert task['target_origin'] == 'http://fixture.test:18761'
    assert task['config']['scope_contract'] == scope
    event = store.event_list(task['id'])[0]
    assert event['type'] == 'task_created'
    assert event['payload']['scope_id'] == scope['scope_id']
    assert event['payload']['scope_mode'] == 'production_passive'
    assert len(event['payload']['scope_contract_sha256']) == 64

def test_create_rejects_unacknowledged_private_dns_pin_and_scope_widening(store):
    with pytest.raises(TaskError, match='invalid_scope_contract'):
        store.create('http://fixture.test:18761/candidate',
                     scope_contract=passive_fixture_scope(allow_private_network=False))

    with pytest.raises(TaskError, match='invalid_scope_contract'):
        store.create('http://fixture.test:18762/candidate', scope_contract=passive_fixture_scope())

@pytest.mark.parametrize('address', ['224.0.0.1', 'ff02::1'])
def test_unacknowledged_multicast_pin_is_rejected_at_create_and_source_scope(store, address):
    from app.audit_task_store import _authorized_browser_source_scope
    scope = passive_fixture_scope(allow_private_network=False)
    scope['dns_pins']['http://fixture.test:18761'] = [address]
    with pytest.raises(TaskError, match='invalid_scope_contract'):
        store.create('http://fixture.test:18761/', scope_contract=scope)
    task = {'target_origin': 'http://fixture.test:18761', 'config': {'scope_contract': scope}}
    with pytest.raises(TaskError, match='source_analysis_requires_authorized_scope'):
        _authorized_browser_source_scope(task)

def test_scope_request_budget_is_durable_and_idempotent(store):
    scope = passive_fixture_scope(max_requests=3)
    task = store.create('http://fixture.test:18761/candidate', scope_contract=scope)
    request_id = str(uuid.uuid4())

    assert store.scope_budget_status(task['id'], scope['scope_id']) == {
        'scope_id': scope['scope_id'],
        'max_requests': 3,
        'scope_requests_used': 0,
        'scope_requests_remaining': 3,
    }
    first = store.consume_scope_request(task['id'], scope['scope_id'], request_id)
    replay = store.consume_scope_request(task['id'], scope['scope_id'], request_id)
    restarted = AuditTaskStore(store.engine)

    assert first['scope_requests_used'] == 1 and first['scope_requests_remaining'] == 2
    assert first['duplicate'] is False
    assert replay['duplicate'] is True and replay['scope_requests_used'] == 1
    assert restarted.scope_budget_status(task['id'], scope['scope_id'])['scope_requests_remaining'] == 2
    assert store.get(task['id'])['revision'] == 2

def test_concurrent_scope_consumption_never_exceeds_request_budget(store):
    scope = passive_fixture_scope(max_requests=3)
    task = store.create('http://fixture.test:18761/candidate', scope_contract=scope)

    def consume(_index):
        try:
            return store.consume_scope_request(task['id'], scope['scope_id'], str(uuid.uuid4()))
        except TaskConflict as error:
            assert str(error) == 'scope_request_budget_exhausted'
            return None

    with ThreadPoolExecutor(max_workers=12) as executor:
        results = list(executor.map(consume, range(24)))

    assert sum(result is not None for result in results) == 3
    assert store.scope_budget_status(task['id'], scope['scope_id'])['scope_requests_used'] == 3

def test_terminal_task_cannot_consume_its_authorized_scope(store):
    scope = passive_fixture_scope()
    task = store.create('http://fixture.test:18761/candidate', scope_contract=scope)
    store.control(task['id'], 'cancel')

    with pytest.raises(TaskConflict, match='task_not_open_for_scope'):
        store.scope_budget_status(task['id'], scope['scope_id'])
    with pytest.raises(TaskConflict, match='task_not_open_for_scope'):
        store.consume_scope_request(task['id'], scope['scope_id'], str(uuid.uuid4()))

def test_scope_navigation_budget_is_durable_idempotent_and_concurrent(store):
    scope = passive_fixture_scope()
    task = store.create('http://fixture.test:18761/', scope_contract=scope, lane_mode='website_only')
    first_id = str(uuid.uuid4())
    first = store.consume_scope_navigation(task['id'], scope['scope_id'], first_id)
    replay = AuditTaskStore(store.engine).consume_scope_navigation(task['id'], scope['scope_id'], first_id)
    assert first['scope_navigations_used'] == 1 and not first['duplicate']
    assert replay['scope_navigations_used'] == 1 and replay['duplicate']
    assert store.scope_navigation_budget_status(task['id'], scope['scope_id'])['scope_navigations_remaining'] == 2

    def consume(_index):
        try:
            return store.consume_scope_navigation(task['id'], scope['scope_id'], str(uuid.uuid4()))
        except TaskConflict as error:
            assert str(error) == 'scope_navigation_budget_exhausted'
            return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(consume, range(12)))
    assert sum(result is not None for result in results) == 2
    assert AuditTaskStore(store.engine).scope_navigation_budget_status(task['id'], scope['scope_id']) == {
        'scope_id': scope['scope_id'], 'max_navigations': 3, 'scope_navigations_used': 3, 'scope_navigations_remaining': 0}
    assert store.scope_budget_status(task['id'], scope['scope_id'])['scope_requests_used'] == 0
    store.control(task['id'], 'cancel')
    with pytest.raises(TaskConflict, match='task_not_open_for_scope'):
        store.consume_scope_navigation(task['id'], scope['scope_id'], first_id)

def test_scope_navigation_budget_api_validates_scope_and_body(store):
    from fastapi import FastAPI
    from app.audit_tasks_api import get_audit_store, router
    app = FastAPI(); app.include_router(router); app.dependency_overrides[get_audit_store] = lambda: store
    client = TestClient(app)
    scope = passive_fixture_scope()
    task = store.create('http://fixture.test:18761/', scope_contract=scope, lane_mode='website_only')
    base = f"/api/audit/tasks/{task['id']}/scope"
    body = {'scope_id': scope['scope_id'], 'request_id': str(uuid.uuid4())}
    response = client.post(base + '/navigation-consume', json=body)
    assert response.status_code == 200 and response.json()['scope_navigations_remaining'] == 2
    assert client.post(base + '/navigation-consume', json=body).json()['duplicate'] is True
    assert client.get(base + '/navigation-budget', params={'scope_id': scope['scope_id']}).json()['scope_navigations_used'] == 1
    assert client.post(base + '/navigation-consume', json={**body, 'unexpected': True}).status_code == 422
    assert client.post(base + '/navigation-consume', json={**body, 'scope_id': str(uuid.uuid4())}).status_code == 400

def test_durable_restart(store):
    task = started(store); store.control(task['id'], 'pause')
    restarted = AuditTaskStore(store.engine)
    assert restarted.get(task['id'])['status'] == 'paused'
    assert [x['sequence'] for x in restarted.event_list(task['id'])] == [1,2,3]

def test_report_projects_task_scoped_sql_feedback_preflight_rebound(store):
    task = store.create('http://127.0.0.1:18761/candidate')
    rebound = {
        'action_index': 2,
        'parent_preflight_sha256': 'a' * 64,
        'successor_preflight_sha256': 'b' * 64,
        'parent_plan_sha256': 'c' * 64,
        'execution_sha256': 'd' * 64,
        'feedback_plan_sha256': 'e' * 64,
        'first_summary_plan_sha256': 'f' * 64,
        'target_identity_sha256': '1' * 64,
    }
    with store.engine.begin() as conn:
        current = store._task(conn, task['id'])
        store._event(conn, current, 'sql_feedback_preflight_rebound', rebound)

    report = store.report(task['id'])

    assert report['sql_feedback_preflight_rebounds'] == [{**rebound, 'task_id': task['id']}]

def test_new_engine_recovers_disk_state(store):
    task = started(store)
    other = create_engine(store.engine.url)
    try: assert AuditTaskStore(other).get(task['id']) == task
    finally: other.dispose()

def test_control_and_cursor(store):
    task = started(store)
    paused = store.control(task['id'], 'pause', expected_revision=2)
    resumed = store.control(task['id'], 'resume', expected_revision=paused['revision'])
    assert resumed['status'] == 'preflight'
    assert [x['sequence'] for x in store.event_list(task['id'], after=2)] == [3,4]
    assert store.control(task['id'], 'cancel')['status'] == 'cancelled'

def test_repeated_control_no_duplicate_event(store):
    task = started(store)
    assert store.control(task['id'], 'start') == task
    assert len(store.event_list(task['id'])) == 2

def test_invalid_resume_on_new_task(store):
    task = store.create('http://127.0.0.1')
    with pytest.raises(TaskConflict): store.control(task['id'], 'resume')

def _completed_preflight_tool_fixture(store, *, active_summary=None, oracle_report=None):
    from app.audit_runtime_contract import digest
    from app.audit_strategy_registry import ACTIVE_SQL_GET_RESPONSE_SHAPE

    task = store.create('http://127.0.0.1:18761/candidate')
    preflight_sha = 'd' * 64
    store.control(task['id'], 'start')
    turn_id = str(uuid.uuid4())
    capture_id = str(uuid.uuid4())
    plan_body = {'task_id': task['id'], 'plan': {
        'action': 'assemble', 'rule_ir': ACTIVE_SQL_GET_RESPONSE_SHAPE}}
    if active_summary is not None:
        active_summary = {
            'kind': 'active_probe_summary',
            'schema_version': 'bba-task-active-probe-summary-v1',
            'task_id': task['id'],
            'plan_receipt_sha256': digest(plan_body),
            'preflight_sha256': preflight_sha,
            'session_id': str(uuid.uuid4()),
            'target_identity_sha256': 'a' * 64,
            'scanner_schema_version': 'sift-lab-active-scan-v1',
            'scanner_evidence_sha256': 'b' * 64,
            'counts': {'routes': 2, 'planned': 2, 'sent': 2, 'blocked': 0,
                'adapter_required': 0, 'candidate': 0, 'clean': 1, 'abstain': 0,
                'confirmed_positive': 1},
            'evaluation_status': 'evaluator_confirmed_positive',
            'finding_status': 'not_evaluated', 'accuracy_evaluated': False,
            'model_detection_claim': False, 'raw_requests_persisted': False,
            'raw_responses_persisted': False, 'reset_verified': True,
            'action_ids': [str(uuid.uuid4())], 'evidence_sha256': ['c' * 64],
            'promotion': {'training': False, 'memory': False,
                'payload_catalog': False, 'vulnerability_claim': False},
            **active_summary,
        }
    with store.engine.begin() as conn:
        current = store._task(conn, task['id'])
        config = dict(current['config'], preflight_sha256=preflight_sha)
        conn.execute(update(tasks).where(tasks.c.id == task['id']).values(config=config))
        current['config'] = config
        store._event(conn, current, 'browser_source_analysis', {
            'capture_id': capture_id, 'input_sha256': 'e' * 64})
        store._event(conn, current, 'task_transition', {'from': 'preflight', 'to': 'discovering'},
            status='discovering')
        store._event(conn, current, 'abstract_plan', plan_body)
        store._event(conn, current, 'deepseek_agent_plan_completed', {
            'task_id': task['id'], 'turn_id': turn_id, 'decision': 'call_tool',
            'tool_name': 'run_authorized_preflight', 'tool_arguments': {}})
        if active_summary is not None:
            store._event(conn, current, 'active_probe_summary', active_summary)
        if oracle_report is not None:
            store._event(conn, current, 'oracle_report', oracle_report)
        store._event(conn, current, 'task_transition', {'from': 'discovering', 'to': 'reporting'},
            status='reporting')
        store._event(conn, current, 'task_transition', {'from': 'reporting', 'to': 'completed'},
            status='completed')
    return task, turn_id, capture_id

def test_completed_active_fixture_preflight_records_chat_receipt_without_promoting_oracle(store):
    task, turn_id, capture_id = _completed_preflight_tool_fixture(store, active_summary={})

    _, duplicate, payload = store.record_deepseek_agent_tool_result(
        task['id'], turn_id, status='completed', tool_name='run_authorized_preflight',
        capture_id=capture_id)

    assert not duplicate
    assert payload['preflight_completion_basis'] == 'active_probe_fixture_summary'
    assert payload['independent_oracle_status'] == 'not_evaluated'
    assert payload['classification'] == 'authorized_local_preflight_not_vulnerability_evidence'
    assert payload['execution_authority'] is False and payload['finding_authority'] is False
    assert store.get(task['id'])['status'] == 'completed'

@pytest.mark.parametrize('summary_override', [
    {'finding_status': 'confirmed_positive'},
    {'accuracy_evaluated': True},
    {'raw_responses_persisted': True},
    {'reset_verified': False},
    {'plan_receipt_sha256': 'f' * 64},
    {'preflight_sha256': 'e' * 64},
])
def test_completed_active_preflight_rejects_unbound_or_finding_authoritative_summary(
        store, summary_override):
    task, turn_id, capture_id = _completed_preflight_tool_fixture(
        store, active_summary=summary_override)

    with pytest.raises(TaskError, match='deepseek_agent_preflight_oracle_receipt_incomplete'):
        store.record_deepseek_agent_tool_result(
            task['id'], turn_id, status='completed', tool_name='run_authorized_preflight',
            capture_id=capture_id)

def test_completed_preflight_without_oracle_or_active_fixture_summary_remains_rejected(store):
    task, turn_id, capture_id = _completed_preflight_tool_fixture(store)

    with pytest.raises(TaskError, match='deepseek_agent_preflight_oracle_receipt_incomplete'):
        store.record_deepseek_agent_tool_result(
            task['id'], turn_id, status='completed', tool_name='run_authorized_preflight',
            capture_id=capture_id)

def test_completed_matched_control_preflight_receipt_remains_supported(store):
    task, turn_id, capture_id = _completed_preflight_tool_fixture(store, oracle_report={
        'oracle_suite_schema': 'matched_control_suite_v1', 'status': 'matched_negative'})

    _, duplicate, payload = store.record_deepseek_agent_tool_result(
        task['id'], turn_id, status='completed', tool_name='run_authorized_preflight',
        capture_id=capture_id)

    assert not duplicate
    assert payload['preflight_completion_basis'] == 'matched_control_oracle'
    assert payload['independent_oracle_status'] == 'matched_negative'

def test_preflight_worker_guard_can_commit_only_while_its_task_is_running(store):
    task = started(store)
    token = store.claim_preflight(task['id'])
    discovering = dict(store.get(task['id']), status='discovering')

    with pytest.raises(TaskConflict, match='stale_worker_lease'):
        store._worker_guard(discovering, token)
    store._worker_guard(discovering, token, allow_running=True)
    with pytest.raises(TaskConflict, match='stale_worker_lease'):
        store._worker_guard(discovering, 'foreign-token', allow_running=True)

def test_stale_revision_rejected(store):
    task = started(store)
    with pytest.raises(TaskConflict): store.control(task['id'], 'pause', expected_revision=1)
    assert store.get(task['id']) == task

def test_runtime_not_silently_started(store):
    task = started(store)
    with pytest.raises(TaskConflict, match='runtime_preflight_not_integrated'):
        store.transition(task['id'], 'discovering')
    assert store.get(task['id'])['config']['network_execution_enabled'] is False

def test_action_idempotency(store):
    task = started(store)
    a = store.propose_action(task['id'], 'key1', spec())
    assert store.propose_action(task['id'], 'key1', spec()) == a
    assert len(store.action_list(task['id'])) == 1
    assert len(store.event_list(task['id'])) == 3

def test_browser_dialogs_are_sanitized_task_bound_observations_even_while_running(store):
    task=store.create('http://127.0.0.1:18761')
    with store.engine.begin() as conn:
        conn.execute(update(tasks).where(tasks.c.id==task['id']).values(status='discovering'))
    batch_id=str(uuid.uuid4())
    record={'dialog_id':str(uuid.uuid4()),'dialog_type':'alert','frame_relation':'main_frame',
        'message_length_bucket':'short','disposition':'dismissed'}
    saved,duplicate=store.record_browser_dialogs(task['id'],batch_id,[record])
    assert not duplicate and saved['status']=='discovering'
    duplicate_task,duplicate=store.record_browser_dialogs(task['id'],batch_id,[record])
    assert duplicate and duplicate_task['revision']==saved['revision']
    event=store.event_list(task['id'])[-1]
    assert event['type']=='browser_dialog_batch'
    assert event['payload']['classification']=='client_script_effect_not_vulnerability_evidence'
    assert 'message' not in event['payload']['records'][0]
    report=store.report(task['id'])
    assert report['verdict']['status']=='not_evaluated'
    assert report['analysis_evidence']['browser_dialogs']['dialog_count']==1
    assert report['analysis_evidence']['browser_dialogs']['dismissed_count']==1


def test_browser_dialog_resolution_is_append_only_and_projects_final_disposition(store):
    task=store.create('http://127.0.0.1:18761')
    dialog_id=str(uuid.uuid4())
    store.record_browser_dialogs(task['id'],str(uuid.uuid4()),[{
        'dialog_id':dialog_id,'dialog_type':'alert','frame_relation':'main_frame',
        'message_length_bucket':'short','disposition':'left_open_for_user'}])

    resolved,duplicate=store.record_browser_dialog_resolution(task['id'],dialog_id,'dismissed')
    replayed,replay_duplicate=store.record_browser_dialog_resolution(task['id'],dialog_id,'dismissed')

    assert not duplicate and replay_duplicate
    assert replayed['revision']==resolved['revision']
    rows=store.event_list(task['id'])
    assert [row['type'] for row in rows[-2:]]==['browser_dialog_batch','browser_dialog_resolution']
    assert rows[-1]['payload']=={
        'dialog_id':dialog_id,'disposition':'dismissed',
        'source':'desktop_active_task_chromium_cdp'}
    projected=store.report(task['id'])['analysis_evidence']['browser_dialogs']
    assert projected['dialog_count']==1 and projected['dismissed_count']==1
    assert projected['left_open_count']==0
    assert projected['events'][0]['opening_disposition']=='left_open_for_user'
    assert store.report(task['id'])['verdict']['status']=='not_evaluated'
    with pytest.raises(TaskConflict,match='browser_dialog_resolution_already_recorded'):
        store.record_browser_dialog_resolution(task['id'],dialog_id,'dismiss_failed')


def test_browser_dialogs_reject_raw_content_and_terminal_tasks(store):
    task=store.create('http://127.0.0.1:18761')
    record={'dialog_id':str(uuid.uuid4()),'dialog_type':'alert','frame_relation':'main_frame',
        'message_length_bucket':'short','disposition':'dismissed','message':'bba-private-marker'}
    with pytest.raises(TaskError,match='invalid_browser_dialog_record'):
        store.record_browser_dialogs(task['id'],str(uuid.uuid4()),[record])
    record.pop('message')
    with store.engine.begin() as conn:
        conn.execute(update(tasks).where(tasks.c.id==task['id']).values(status='completed'))
    with pytest.raises(TaskConflict,match='browser_dialogs_require_open_task'):
        store.record_browser_dialogs(task['id'],str(uuid.uuid4()),[record])
    assert len(store.event_list(task['id']))==1

def test_idempotency_payload_conflict(store):
    task = started(store); store.propose_action(task['id'], 'key1', spec())
    with pytest.raises(TaskConflict): store.propose_action(task['id'], 'key1', spec(role_ref='other-role'))

def test_action_origin_boundary(store):
    task = started(store)
    with pytest.raises(TaskError): store.propose_action(task['id'], 'k', spec(target_origin='http://127.0.0.1:9'))
    assert not store.action_list(task['id'])

def test_action_budget(store):
    task = started(store, max_actions=1); store.propose_action(task['id'], 'one', spec())
    with pytest.raises(TaskConflict): store.propose_action(task['id'], 'two', spec())

def test_paused_task_rejects_new_action(store):
    task = started(store); store.control(task['id'], 'pause')
    with pytest.raises(TaskConflict): store.propose_action(task['id'], 'k', spec())

def test_abstract_fields_only(store):
    task = started(store)
    with pytest.raises(TaskError): store.propose_action(task['id'], 'k', spec(raw_payload='should-not-persist'))

def test_recovery_distinguishes_dispatched(store):
    task = started(store)
    a = store.propose_action(task['id'], 'one', spec())
    b = store.propose_action(task['id'], 'two', spec(effect_class='stateful'))
    # Simulated interrupted worker records, not real browser dispatch.
    with store.engine.begin() as c:
        c.execute(update(actions).where(actions.c.id == a['id']).values(status='leased', lease_until=1))
        c.execute(update(actions).where(actions.c.id == b['id']).values(status='dispatched', lease_until=1))
    result = {x['action_id']:x['status'] for x in store.recover_expired(task['id'], now=2)}
    assert result == {a['id']:'proposed', b['id']:'unknown_outcome'}
    assert not store.recover_expired(task['id'], now=3)

def test_transaction_failure_no_partial_event(store, monkeypatch):
    task = started(store); original = store._event
    def interrupted(*args, **kwargs): original(*args, **kwargs); raise RuntimeError('fixture-crash')
    monkeypatch.setattr(store, '_event', interrupted)
    with pytest.raises(RuntimeError): store.propose_action(task['id'], 'k', spec())
    assert store.get(task['id']) == task
    assert len(store.event_list(task['id'])) == 2 and not store.action_list(task['id'])

def test_sqlite_event_writers_serialize_across_store_instances(store, monkeypatch):
    task = store.create('http://127.0.0.1:18761')
    active = 0
    max_active = 0
    activity_lock = threading.Lock()
    original_event = AuditTaskStore._event

    def observe_event_serialization(self, *args, **kwargs):
        nonlocal active, max_active
        with activity_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.003)
            return original_event(self, *args, **kwargs)
        finally:
            with activity_lock:
                active -= 1

    monkeypatch.setattr(AuditTaskStore, '_event', observe_event_serialization)

    def append_event(index):
        writer = AuditTaskStore(store.engine)
        if index % 2:
            record = {'action_id': str(uuid.uuid4()), 'event_type': 'click',
                'is_trusted': True, 'target_tag': 'button', 'semantic_role': 'button',
                'control_type': 'button', 'control_state': 'not_applicable',
                'form_method': 'not_applicable', 'form_control_count': 0,
                'form_required_count': 0, 'same_origin_form': 'not_applicable',
                'input_kind': 'not_applicable', 'observed_at_ms': index}
            saved, duplicate = writer.record_browser_actions(task['id'], str(uuid.uuid4()), [record])
        else:
            observation = {'kind': 'request', 'method': 'GET', 'path': f'/p/{index}',
                'query_keys': [], 'resource_type': 'XHR', 'status': 200,
                'observation_id': str(uuid.uuid4())}
            saved, duplicate = writer.record_browser_observations(
                task['id'], str(uuid.uuid4()), [observation])
        assert not duplicate
        return saved['revision']

    with ThreadPoolExecutor(max_workers=12) as executor:
        revisions = list(executor.map(append_event, range(24)))

    assert max_active == 1
    assert sorted(revisions) == list(range(2, 26))
    assert [row['sequence'] for row in store.event_list(task['id'])] == list(range(1, 26))

def test_task_isolation(store):
    a = started(store); b = started(store)
    assert store.propose_action(a['id'], 'same', spec())['id'] != store.propose_action(b['id'], 'same', spec())['id']

@pytest.mark.parametrize('value', ['file:///tmp/a','http://user:pass@host','http://[bad','http://host:0','http://bad host'])
def test_invalid_origin(value):
    with pytest.raises(TaskError): origin(value)

def test_origin_canonicalization():
    assert origin('HTTPS://Example.COM:443/a?q=private') == 'https://example.com'
    assert origin('http://[::1]:18761/path') == 'http://[::1]:18761'

def test_explicit_task_lanes_keep_source_only_originless_and_block_website_actions(store):
    source = store.create(lane_mode='source_only')
    assert source['target_origin'] is None
    assert source['lane_mode'] == 'source_only'
    with pytest.raises(TaskError, match='source_only_task_must_not_have_website_scope'):
        store.create('http://127.0.0.1:18761/', lane_mode='source_only')
    with pytest.raises(TaskError, match='website_lane_required'):
        store.record_browser_observations(source['id'], 'not-a-uuid', [])
    with pytest.raises(TaskError, match='website_lane_required'):
        store.control(source['id'], 'start')

    website = store.create('http://127.0.0.1:18761/', lane_mode='website_only')
    with pytest.raises(TaskError, match='repository_source_requires_source_or_joined_lane'):
        store.record_repository_source(website['id'], 'not-a-uuid', [], source_authorization={})

def test_api_lifecycle_and_errors(store):
    from app.main import app
    from app.audit_tasks_api import get_audit_store
    app.dependency_overrides[get_audit_store] = lambda: store
    try:
        with TestClient(app) as client:
            response = client.post('/api/audit/tasks', json={'target_url':'http://127.0.0.1:18761'})
            assert response.status_code == 202
            task = response.json(); tid = task['id']
            assert client.post(f'/api/audit/tasks/{tid}/start', json={}).json()['status'] == 'preflight'
            assert client.post(f'/api/audit/tasks/{tid}/pause', json={'expected_revision':1}).status_code == 409
            assert client.post(f'/api/audit/tasks/{tid}/pause', json={}).json()['status'] == 'paused'
            assert client.post(f'/api/audit/tasks/{tid}/resume', json={}).json()['status'] == 'preflight'
            assert client.get(f'/api/audit/tasks/{tid}/events?after=2').json()['next_cursor'] == 4
            assert client.get('/api/audit/tasks/not-found').status_code == 404
            assert client.post('/api/audit/tasks',json={'target_url':'http://user:pass@host'}).status_code == 400
            assert client.post('/api/audit/tasks',json={'target_url':'http://host','password':'secret'}).status_code == 422
    finally: app.dependency_overrides.pop(get_audit_store, None)

def test_postgres_ddl_compiles_without_creating_live_tables():
    from sqlalchemy.dialects import postgresql
    from sqlalchemy.schema import CreateTable
    for table in metadata.sorted_tables:
        sql = str(CreateTable(table).compile(dialect=postgresql.dialect()))
        assert table.name in sql

def test_frozen_migration_matches_runtime_and_roundtrips(tmp_path):
    import importlib.util
    from pathlib import Path
    from sqlalchemy import inspect
    from sqlalchemy.dialects import postgresql
    from sqlalchemy.schema import CreateTable
    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    root = Path(__file__).resolve().parents[1]
    path = root / 'alembic/versions/003_website_audit_tasks.py'
    module_spec = importlib.util.spec_from_file_location('a1_test_revision', path)
    revision = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(revision)
    assert revision.metadata is not metadata
    legacy_tasks = revision.metadata.tables['audit_tasks']
    assert list(legacy_tasks.c.keys()) == ['id', 'target_origin', 'status', 'revision', 'config', 'created_at']
    assert legacy_tasks.c.target_origin.nullable is False
    for name in ('audit_actions', 'audit_events'):
        assert str(CreateTable(metadata.tables[name]).compile(dialect=postgresql.dialect())) == str(
            CreateTable(revision.metadata.tables[name]).compile(dialect=postgresql.dialect()))
    lane_path = root / 'alembic/versions/004_explicit_task_evidence_lanes.py'
    lane_spec = importlib.util.spec_from_file_location('a2_task_lane_revision', lane_path)
    lane_revision = importlib.util.module_from_spec(lane_spec)
    lane_spec.loader.exec_module(lane_revision)
    assert lane_revision.down_revision == revision.revision
    engine = create_engine('sqlite:///' + str(tmp_path / 'migration.sqlite'))
    try:
        with engine.begin() as conn:
            revision.op = Operations(MigrationContext.configure(conn))
            revision.upgrade()
            conn.execute(revision.metadata.tables['audit_tasks'].insert().values(
                id='aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa', target_origin='http://127.0.0.1:18761',
                status='created', revision=1, config={}, created_at=1.0))
        with engine.begin() as conn:
            lane_revision.op = Operations(MigrationContext.configure(conn))
            lane_revision.upgrade()
        assert set(inspect(engine).get_table_names()) == set(metadata.tables)
        columns = {row['name']: row for row in inspect(engine).get_columns('audit_tasks')}
        assert columns['target_origin']['nullable'] is True
        assert columns['lane_mode']['nullable'] is False
        with engine.connect() as conn:
            task = conn.execute(select(tasks).where(
                tasks.c.id == 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa')).mappings().one()
            assert task['lane_mode'] == 'joined'
            assert task['target_origin'] == 'http://127.0.0.1:18761'
        with engine.begin() as conn:
            lane_revision.op = Operations(MigrationContext.configure(conn))
            lane_revision.downgrade()
        with engine.begin() as conn:
            revision.op = Operations(MigrationContext.configure(conn))
            revision.downgrade()
        assert inspect(engine).get_table_names() == []
    finally:
        engine.dispose()


def _manual_replay_observation(observation_id, *, mode, baseline_id=None, path='/search', query_keys=None):
    comparison = None if mode == 'baseline' else {
        'status': 'unchanged', 'content_type': 'unchanged',
        'body_length': 'unchanged', 'body': 'changed',
    }
    return {
        'kind': 'request', 'method': 'GET', 'path': path,
        'query_keys': ['q', 'view'] if query_keys is None else query_keys,
        'resource_type': 'http_replay', 'status': 200,
        'observation_id': observation_id,
        'manual_replay_comparison': {
            'schema': 'bba-manual-http-replay-comparison-v1', 'mode': mode,
            'baseline_observation_id': baseline_id or observation_id,
            'body_capture_state': 'complete', 'comparison': comparison,
            'classification': 'client_observation_not_vulnerability_evidence',
        },
    }


def _manual_post_replay_observation(observation_id, *, mode, baseline_id=None,
                                    path='/search', shape=None, read_only_confirmed=True):
    comparison = None if mode == 'baseline' else {
        'status': 'unchanged', 'content_type': 'unchanged',
        'body_length': 'changed', 'body': 'changed',
    }
    request_shape = shape or {
        'schema': 'bba-http-request-shape-v2', 'state': 'observed',
        'media_type_class': 'urlencoded', 'body_shape': 'urlencoded_pairs',
        'item_count_bucket': '2-3', 'body_length_bucket': '0-255',
        'encoding_chain': 'form_urlencoded', 'charset_class': 'utf8',
        'parameter_projection_state': 'observed', 'parameters_truncated': False,
        'parameters': [
            {'placement': 'body', 'role': 'query_text_hint', 'name_shape': 'alpha',
             'value_type': 'alpha', 'presence': 'present', 'order': 1},
            {'placement': 'body', 'role': 'form_field', 'name_shape': 'alpha',
             'value_type': 'word_mixed' if mode == 'form_variant' else 'alpha',
             'presence': 'present', 'order': 2},
        ],
    }
    return {
        'kind': 'request', 'method': 'POST', 'path': path, 'query_keys': [],
        'resource_type': 'http_replay', 'status': 200,
        'observation_id': observation_id, 'request_shape': request_shape,
        'manual_replay_comparison': {
            'schema': 'bba-manual-http-replay-comparison-v2', 'mode': mode,
            'baseline_observation_id': baseline_id or observation_id,
            'body_capture_state': 'complete', 'comparison': comparison,
            'classification': 'client_observation_not_vulnerability_evidence',
            'method': 'POST', 'read_only_confirmed': read_only_confirmed,
        },
    }
def test_manual_replay_comparison_requires_a_prior_same_route_baseline(store):
    task = store.create('http://127.0.0.1:19793/')
    baseline_id = str(uuid.uuid4())
    baseline = _manual_replay_observation(baseline_id, mode='baseline')
    store.record_browser_observations(task['id'], str(uuid.uuid4()), [baseline])

    variant = _manual_replay_observation(str(uuid.uuid4()), mode='query_variant', baseline_id=baseline_id)
    store.record_browser_observations(task['id'], str(uuid.uuid4()), [variant])
    saved = store.event_list(task['id'])
    assert len(saved) == 3
    assert saved[-1]['payload']['observations'][0]['manual_replay_comparison']['baseline_observation_id'] == baseline_id

    missing = _manual_replay_observation(str(uuid.uuid4()), mode='query_variant',
        baseline_id=str(uuid.uuid4()))
    with pytest.raises(TaskError, match='manual_http_replay_baseline_not_in_task'):
        store.record_browser_observations(task['id'], str(uuid.uuid4()), [missing])
    mismatched = _manual_replay_observation(str(uuid.uuid4()), mode='query_variant',
        baseline_id=baseline_id, path='/other')
    with pytest.raises(TaskError, match='manual_http_replay_baseline_shape_mismatch'):
        store.record_browser_observations(task['id'], str(uuid.uuid4()), [mismatched])
    assert len(store.event_list(task['id'])) == 3


def test_manual_replay_storage_rejects_body_fingerprint_and_non_replay_rows(store):
    task = store.create('http://127.0.0.1:19793/')
    bad = _manual_replay_observation(str(uuid.uuid4()), mode='baseline')
    bad['manual_replay_comparison']['body_fingerprint'] = 'not-allowed'
    with pytest.raises(TaskError, match='invalid_manual_http_replay_comparison'):
        store.record_browser_observations(task['id'], str(uuid.uuid4()), [bad])
    bad = _manual_replay_observation(str(uuid.uuid4()), mode='baseline')
    bad['resource_type'] = 'xhr'
    with pytest.raises(TaskError, match='invalid_manual_http_replay_observation'):
        store.record_browser_observations(task['id'], str(uuid.uuid4()), [bad])
    assert len(store.event_list(task['id'])) == 1


def test_manual_post_replay_links_only_same_form_structure_and_persists_no_values(store):
    task = store.create('http://127.0.0.1:19793/')
    baseline_id = str(uuid.uuid4())
    baseline = _manual_post_replay_observation(baseline_id, mode='baseline')
    store.record_browser_observations(task['id'], str(uuid.uuid4()), [baseline])
    variant = _manual_post_replay_observation(str(uuid.uuid4()), mode='form_variant', baseline_id=baseline_id)
    store.record_browser_observations(task['id'], str(uuid.uuid4()), [variant])
    events = store.event_list(task['id'])
    serialized = json.dumps(events)
    assert 'body_fingerprint' not in serialized
    assert 'raw_value' not in serialized
    assert events[-1]['payload']['observations'][0]['manual_replay_comparison']['read_only_confirmed'] is True

    mismatched_shape = _manual_post_replay_observation(str(uuid.uuid4()), mode='form_variant',
        baseline_id=baseline_id)
    mismatched_shape['request_shape']['parameters'][1]['name_shape'] = 'mixed'
    with pytest.raises(TaskError, match='manual_http_replay_baseline_shape_mismatch'):
        store.record_browser_observations(task['id'], str(uuid.uuid4()), [mismatched_shape])

    not_acknowledged = _manual_post_replay_observation(str(uuid.uuid4()), mode='baseline',
        read_only_confirmed=False)
    with pytest.raises(TaskError, match='invalid_manual_http_replay_comparison'):
        store.record_browser_observations(task['id'], str(uuid.uuid4()), [not_acknowledged])
    missing_shape = _manual_post_replay_observation(str(uuid.uuid4()), mode='baseline')
    del missing_shape['request_shape']
    with pytest.raises(TaskError, match='invalid_manual_http_replay_observation'):
        store.record_browser_observations(task['id'], str(uuid.uuid4()), [missing_shape])
    assert len(store.event_list(task['id'])) == 3
