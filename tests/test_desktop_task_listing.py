import json
import re
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
import pytest
from app.audit_task_store import AuditTaskStore, metadata, TaskError, TaskConflict
from app.audit_tasks_api import router, get_audit_store
from tests.desktop_e2e_support import resolve_packaged_executable


def test_task_listing_paging_restart_and_api(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'desktop-tasks.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    first = store.create('http://127.0.0.1:18761')
    second = store.create('http://127.0.0.1:18762')
    store.control(first['id'], 'start')
    store.control(first['id'], 'pause')
    restarted = AuditTaskStore(engine)
    assert restarted.list_tasks(limit=1)[0]['id'] == second['id']
    assert restarted.list_tasks(limit=1, offset=1)[0]['status'] == 'paused'
    assert restarted.list_tasks(offset=2) == []
    for kwargs in [{'limit':0}, {'limit':101}, {'offset':-1}, {'limit':True}]:
        with pytest.raises(TaskError): restarted.list_tasks(**kwargs)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: restarted
    with TestClient(app) as client:
        r = client.get('/api/audit/tasks?limit=1')
        assert r.status_code == 200 and r.json()['tasks'][0]['id'] == second['id']
        assert r.json()['next_offset'] == 1
        assert client.get('/api/audit/tasks?offset=2').json()['tasks'] == []
        assert client.get('/api/audit/tasks?limit=101').status_code == 422
        assert client.get('/api/audit/tasks/'+first['id']).json()['status'] == 'paused'
        batch = {'batch_id':'4fd1ca7d-99aa-4d88-9cc7-263ebc93d65f','observations':[
            {'kind':'request','method':'GET','path':'/candidate','query_keys':['probe'],
             'resource_type':'mainFrame','status':200}]}
        saved = client.post('/api/audit/tasks/'+second['id']+'/observations',json=batch)
        assert saved.status_code == 200
        assert saved.json()['classification'] == 'client_observation_not_vulnerability_evidence'
        assert saved.json()['task']['status'] == 'created'
        event = [row for row in restarted.event_list(second['id'])
            if row['type'] == 'browser_observation_batch'][0]
        assert event['payload']['source'] == 'desktop_chromium_user_session'
        assert client.post('/api/audit/tasks/'+second['id']+'/observations',json=batch).json()['duplicate'] is True
        tampered = {'batch_id':batch['batch_id'],'observations':[dict(batch['observations'][0],path='/other')]}
        assert client.post('/api/audit/tasks/'+second['id']+'/observations',json=tampered).status_code == 409
        secret_url = {'batch_id':'2fd1ca7d-99aa-4d88-9cc7-263ebc93d65f','observations':[
            {'kind':'request','method':'GET','path':'/candidate?token=secret','query_keys':[],
             'resource_type':'mainFrame','status':200}]}
        assert client.post('/api/audit/tasks/'+second['id']+'/observations',json=secret_url).status_code == 400
        assert restarted.report(second['id'])['verdict']['status'] == 'not_evaluated'
        dialog_task=restarted.create('http://127.0.0.1:18761')
        dialog_task=restarted.control(dialog_task['id'],'start')
        dialog_batch={'batch_id':'ed397a11-f39c-4a24-b209-d34fcf5587ef','records':[{
            'dialog_id':'f84b04aa-28bb-4772-8fbf-4836bb5be17d','dialog_type':'alert',
            'frame_relation':'main_frame','message_length_bucket':'short','disposition':'dismissed'}]}
        dialog_response=client.post('/api/audit/tasks/'+dialog_task['id']+'/browser-dialogs',json=dialog_batch)
        assert dialog_response.status_code==200
        assert dialog_response.json()['classification']=='client_script_effect_not_vulnerability_evidence'
        assert dialog_response.json()['task']['status']=='preflight'
        assert client.post('/api/audit/tasks/'+dialog_task['id']+'/browser-dialogs',json=dialog_batch).json()['duplicate'] is True
        event=[row for row in restarted.event_list(dialog_task['id']) if row['type']=='browser_dialog_batch'][0]
        assert event['payload']['classification']=='client_script_effect_not_vulnerability_evidence'
        assert restarted.report(dialog_task['id'])['analysis_evidence']['browser_dialogs']['dismissed_count']==1
        raw_dialog={**dialog_batch,'batch_id':'f1c940bb-9dbc-45d4-99d6-05314b27a70f',
            'records':[dict(dialog_batch['records'][0],message='private marker')]}
        assert client.post('/api/audit/tasks/'+dialog_task['id']+'/browser-dialogs',json=raw_dialog).status_code==400
    engine.dispose()


def test_browser_observations_are_not_findings_or_started_task_actions(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'browser-events.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19791')
    valid = [{'kind':'request','method':'GET','path':'/api/items','query_keys':['page'],
              'resource_type':'xhr','status':200}]
    saved, duplicate = store.record_browser_observations(
        task['id'], '4fd1ca7d-99aa-4d88-9cc7-263ebc93d65f', valid)
    assert saved['revision'] == 2 and saved['status'] == 'created' and not duplicate
    same, duplicate = store.record_browser_observations(
        task['id'], '4fd1ca7d-99aa-4d88-9cc7-263ebc93d65f', valid)
    assert same['revision'] == 2 and duplicate
    with pytest.raises(TaskConflict):
        store.record_browser_observations(task['id'], '4fd1ca7d-99aa-4d88-9cc7-263ebc93d65f',
            [dict(valid[0], path='/different')])
    with pytest.raises(TaskError):
        store.record_browser_observations(task['id'], '5fd1ca7d-99aa-4d88-9cc7-263ebc93d65f',
            [dict(valid[0], query_keys=['page=private'])])
    started = store.control(task['id'], 'start', expected_revision=2)
    with pytest.raises(TaskConflict):
        store.record_browser_observations(task['id'], '6fd1ca7d-99aa-4d88-9cc7-263ebc93d65f', valid)
    assert not store.action_list(task['id'])
    assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'
    assert started['config']['network_execution_enabled'] is False
    engine.dispose()


def test_browser_action_receipts_are_private_durable_and_not_probe_budget_or_findings(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'browser-actions.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19791')
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store
    action_id = '238bdd12-bc4d-4c21-9c42-4f4cbb118d61'
    batch = {'batch_id': '4fd1ca7d-99aa-4d88-9cc7-263ebc93d65f', 'records': [{
        'action_id': action_id, 'event_type': 'input', 'is_trusted': True,
        'target_tag': 'input', 'semantic_role': 'textbox', 'control_type': 'text',
        'control_state': 'nonempty', 'form_method': 'post', 'form_control_count': 1,
        'form_required_count': 1, 'same_origin_form': 'yes', 'input_kind': 'insert',
        'observed_at_ms': 9876,
    }]}
    with TestClient(app) as client:
        response = client.post(f"/api/audit/tasks/{task['id']}/browser-actions", json=batch)
        assert response.status_code == 200
        assert response.json()['classification'] == 'client_action_observation_not_vulnerability_evidence'
        assert response.json()['task']['revision'] == 2
        assert client.post(f"/api/audit/tasks/{task['id']}/browser-actions", json=batch).json()['duplicate'] is True
        malformed = {'batch_id': '5fd1ca7d-99aa-4d88-9cc7-263ebc93d65f',
            'records': [{**batch['records'][0], 'action_id': '6fd1ca7d-99aa-4d88-9cc7-263ebc93d65f',
                'event_type': {'untrusted': 'object'}}]}
        assert client.post(f"/api/audit/tasks/{task['id']}/browser-actions", json=malformed).status_code == 400
        assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'
    event = next(row for row in store.event_list(task['id']) if row['type'] == 'browser_action_batch')
    assert event['payload']['classification'] == 'client_action_observation_not_vulnerability_evidence'
    assert action_id in json.dumps(event)
    assert not store.action_list(task['id'])
    report = store.report(task['id'])
    actions = report['analysis_evidence']['browser_actions']
    assert actions['state'] == 'observed' and actions['action_count'] == 1
    assert actions['events'][0]['page_binding'] == 'same_task_unbound'
    assert report['verdict']['status'] == 'not_evaluated'
    assert store.get(task['id'])['status'] == 'created'
    engine.dispose()


def test_isolated_playwright_history_has_an_explicit_source_label(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'isolated-browser-events.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19791')
    observation = [{'kind': 'request', 'method': 'GET', 'path': '/profile',
        'query_keys': [], 'resource_type': 'document', 'status': 200}]

    store.record_browser_observations(task['id'], '11111111-1111-4111-8111-111111111111',
        observation, source='isolated_playwright_chromium')
    event = [row for row in store.event_list(task['id'])
        if row['type'] == 'browser_observation_batch'][0]
    assert event['payload']['source'] == 'isolated_playwright_chromium'
    assert event['payload']['classification'] == 'client_observation_not_vulnerability_evidence'

    other = store.create('http://127.0.0.1:19792')
    with pytest.raises(TaskError, match='invalid_browser_observation_source'):
        store.record_browser_observations(other['id'], '22222222-2222-4222-8222-222222222222',
            observation, source='user_supplied_oracle')
    engine.dispose()


def test_browser_response_shape_contract_is_bounded_and_fail_closed(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'browser-response-shape.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19791')
    shape = {
        'schema': 'bba-http-response-shape-v1', 'state': 'observed',
        'content_type_class': 'json', 'declared_length_bucket': '1024-4095',
        'redirect_count': 2, 'redirect_statuses': [302, 307],
    }
    observation = {'kind': 'request', 'method': 'GET', 'path': '/api/items',
        'query_keys': [], 'resource_type': 'xhr', 'status': 200, 'response_shape': shape}
    store.record_browser_observations(task['id'], '4fd1ca7d-99aa-4d88-9cc7-263ebc93d65f', [observation])
    report_shape = store.report(task['id'])['analysis_evidence']['http']['recent_observations'][0]['response_shape']
    assert report_shape == shape
    assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'

    bounded_shape = {**shape, 'redirect_count': 11, 'redirect_statuses': [302] * 10}
    store.record_browser_observations(task['id'], '7fd1ca7d-99aa-4d88-9cc7-263ebc93d65f', [
        {**observation, 'path': '/many-redirects', 'response_shape': bounded_shape},
    ])
    bounded_projection = store.report(task['id'])['analysis_evidence']['http']['recent_observations'][1]['response_shape']
    assert bounded_projection['redirect_count'] == 11
    assert len(bounded_projection['redirect_statuses']) == 10

    invalid = dict(observation, response_shape={**shape, 'raw_content_type': 'application/json'})
    with pytest.raises(TaskError, match='invalid_browser_response_shape'):
        store.record_browser_observations(task['id'], '5fd1ca7d-99aa-4d88-9cc7-263ebc93d65f', [invalid])
    invalid_status = dict(observation, response_shape={**shape, 'redirect_statuses': [200]})
    with pytest.raises(TaskError, match='invalid_browser_response_shape'):
        store.record_browser_observations(task['id'], '6fd1ca7d-99aa-4d88-9cc7-263ebc93d65f', [invalid_status])
    assert not store.action_list(task['id'])
    engine.dispose()


def test_browser_request_shape_and_transport_error_receipt_are_bounded_and_fail_closed(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'browser-request-shape.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19791')
    shape = {
        'schema': 'bba-http-request-shape-v1', 'state': 'observed',
        'media_type_class': 'urlencoded', 'body_shape': 'urlencoded_pairs',
        'item_count_bucket': '2-3', 'body_length_bucket': '0-255',
    }
    observation = {'kind': 'request', 'method': 'POST', 'path': '/profile',
        'query_keys': [], 'resource_type': 'xhr', 'status': 200, 'request_shape': shape}
    store.record_browser_observations(task['id'], '4fd1ca7d-99aa-4d88-9cc7-263ebc93d65f', [observation])
    projected = store.report(task['id'])['analysis_evidence']['http']['recent_observations'][0]
    assert projected['request_shape'] == shape
    assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'

    v2_shape = {
        'schema': 'bba-http-request-shape-v2', 'state': 'observed',
        'media_type_class': 'urlencoded', 'body_shape': 'urlencoded_pairs',
        'item_count_bucket': '2-3', 'body_length_bucket': '0-255',
        'encoding_chain': 'form_urlencoded', 'charset_class': 'utf8',
        'parameter_projection_state': 'observed', 'parameters_truncated': False,
        'parameters': [
            {'placement': 'body', 'role': 'contact_hint', 'name_shape': 'alpha',
             'value_type': 'mixed', 'presence': 'present', 'order': 1},
            {'placement': 'body', 'role': 'record_identifier_hint', 'name_shape': 'word_mixed',
             'value_type': 'numeric', 'presence': 'present', 'order': 2},
        ],
    }
    v2_observation = {**observation, 'path': '/profile-v2', 'request_shape': v2_shape}
    store.record_browser_observations(task['id'], '8fd1ca7d-99aa-4d88-9cc7-263ebc93d65f', [v2_observation])
    projected_v2 = store.report(task['id'])['analysis_evidence']['http']['recent_observations'][1]
    assert projected_v2['request_shape'] == v2_shape
    assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'

    failed = {'kind': 'request', 'method': 'POST', 'path': '/network-error',
        'query_keys': [], 'resource_type': 'fetch', 'status': 'net::ERR_NAME_NOT_RESOLVED',
        'transport_error_class': 'name_resolution'}
    store.record_browser_observations(task['id'], '5fd1ca7d-99aa-4d88-9cc7-263ebc93d65f', [failed])
    failure_projection = store.report(task['id'])['analysis_evidence']['http']['recent_observations'][2]
    assert failure_projection['transport_error_class'] == 'name_resolution'

    invalid_shape = dict(observation, path='/bad-shape', request_shape={**shape, 'body': 'PRIVATE_BODY'})
    with pytest.raises(TaskError, match='invalid_browser_request_shape'):
        store.record_browser_observations(task['id'], '6fd1ca7d-99aa-4d88-9cc7-263ebc93d65f', [invalid_shape])
    invalid_class = dict(failed, path='/bad-class', transport_error_class='PRIVATE_ERROR_DETAIL')
    with pytest.raises(TaskError, match='invalid_browser_transport_error_class'):
        store.record_browser_observations(task['id'], '7fd1ca7d-99aa-4d88-9cc7-263ebc93d65f', [invalid_class])
    assert not store.action_list(task['id'])
    engine.dispose()


def test_browser_interception_transitions_are_durable_task_scoped_and_not_findings(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'browser-interception.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19793/candidate')
    record_id = '11111111-1111-4111-8111-111111111111'
    base = {'record_id': record_id, 'method': 'POST', 'path': '/profile/12345',
            'resource_type': 'XHR', 'body_present': True, 'body_bytes': 27}
    batches = [
        ('22222222-2222-4222-8222-222222222222', {'revision': 1, 'state': 'paused'}),
        ('33333333-3333-4333-8333-333333333333', {'revision': 2, 'state': 'continuing'}),
        ('44444444-4444-4444-8444-444444444444', {'revision': 3, 'state': 'continued'}),
    ]
    for batch_id, transition in batches:
        saved, duplicate = store.record_browser_interceptions(
            task['id'], batch_id, task['target_origin'], [dict(base, **transition)])
        assert saved['status'] == 'created' and not duplicate
    same, duplicate = store.record_browser_interceptions(
        task['id'], batches[-1][0], task['target_origin'], [dict(base, **batches[-1][1])])
    assert same['revision'] == 4 and duplicate
    with pytest.raises(TaskConflict):
        store.record_browser_interceptions(task['id'], batches[-1][0], task['target_origin'],
            [dict(base, path='/tampered', **batches[-1][1])])
    with pytest.raises(TaskError, match='origin_mismatch'):
        store.record_browser_interceptions(task['id'], '55555555-5555-4555-8555-555555555555',
            'http://127.0.0.1:19794', [dict(base, revision=1, state='paused')])
    with pytest.raises(TaskError, match='transition'):
        store.record_browser_interceptions(task['id'], '66666666-6666-4666-8666-666666666666',
            task['target_origin'], [dict(base, revision=4, state='dropping')])
    with pytest.raises(TaskError, match='invalid_browser_interception_record'):
        store.record_browser_interceptions(task['id'], '77777777-7777-4777-8777-777777777777',
            task['target_origin'], [dict(base, revision=4, state='dropping', body='RAW')])

    report = store.report(task['id'])
    evidence = report['analysis_evidence']
    assert evidence['schema'] == 'bba-task-analysis-evidence-v3'
    projected = evidence['http_interception']
    assert projected['request_count'] == 1 and projected['transition_count'] == 3
    assert projected['recent_requests'][0]['path_shape'] == '/profile/{segment}'
    assert projected['recent_requests'][0]['final_state'] == 'continued'
    assert report['verdict']['status'] == 'not_evaluated'
    assert store.action_list(task['id']) == []

    started = store.control(task['id'], 'start', expected_revision=4)
    with pytest.raises(TaskConflict):
        store.record_browser_interceptions(task['id'], '88888888-8888-4888-8888-888888888888',
            task['target_origin'], [dict(base, revision=1, state='paused')])
    assert started['config']['network_execution_enabled'] is False
    engine.dispose()


def test_desktop_node_client_real_http_and_recovery(tmp_path, monkeypatch):
    import json
    import os
    import shutil
    import socket
    import subprocess
    import threading
    import time
    from pathlib import Path
    import uvicorn
    import app.audit_event_stream as event_stream_module
    if not shutil.which('node'):
        pytest.skip('Node runtime unavailable')
    desktop = Path(__file__).resolve().parents[1] / 'desktop'
    packaged_executable = resolve_packaged_executable(desktop.parent, desktop)
    if packaged_executable:
        electron_smoke_command = [str(packaged_executable), '--smoke']
        electron_restore_command = [str(packaged_executable), '--smoke-restore']
    else:
        electron_smoke_command = ['node', 'node_modules/electron/cli.js', '.', '--smoke']
        electron_restore_command = ['node', 'node_modules/electron/cli.js', '.', '--smoke-restore']
    full_app_main_e2e = os.environ.get('BBA_SMOKE_FULL_APP_MAIN') == '1'
    if full_app_main_e2e:
        from app.main import app as http_app
        from app.db.session import engine
    else:
        engine = create_engine('sqlite:///' + str(tmp_path / 'http-tasks.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    original_stream = event_stream_module.stream_events
    disconnected_once = set()
    async def disconnect_after_first_event(*args, **kwargs):
        task_id=args[1]
        async for chunk in original_stream(*args, **kwargs):
            yield chunk
            if task_id not in disconnected_once and chunk.startswith('id: '):
                disconnected_once.add(task_id)
                return
    monkeypatch.setattr(event_stream_module, 'stream_events', disconnect_after_first_event)
    import os
    failure_feedback_e2e = os.environ.get('BBA_SMOKE_AGENT_FAILURE_FEEDBACK') == '1'
    safe_navigation_agent_e2e = os.environ.get('BBA_SMOKE_AGENT_SAFE_NAV') == '1'
    safe_navigation_history_e2e = os.environ.get('BBA_SMOKE_AGENT_SAFE_NAV_HISTORY') == '1'
    history_refresh_e2e = os.environ.get('BBA_SMOKE_AGENT_HISTORY_REFRESH') == '1'
    plan_contract_failure_e2e = os.environ.get('BBA_SMOKE_AGENT_PLAN_CONTRACT_FAILURE') == '1'
    initial_plan_failure_e2e = os.environ.get('BBA_SMOKE_AGENT_INITIAL_PLAN_FAILURE') == '1'
    chat_fallback_expected = initial_plan_failure_e2e or plan_contract_failure_e2e
    if safe_navigation_agent_e2e:
        assert not failure_feedback_e2e, 'safe-navigation and failure-feedback live agent smokes are separate'
    if safe_navigation_history_e2e:
        assert safe_navigation_agent_e2e and not plan_contract_failure_e2e and not initial_plan_failure_e2e
    if history_refresh_e2e:
        assert safe_navigation_history_e2e
    if plan_contract_failure_e2e:
        assert safe_navigation_agent_e2e and not failure_feedback_e2e and not initial_plan_failure_e2e
    if initial_plan_failure_e2e:
        assert safe_navigation_agent_e2e and not failure_feedback_e2e and not plan_contract_failure_e2e
    plan_contract_failure_state = {'count': 0, 'injected': False}
    if plan_contract_failure_e2e or initial_plan_failure_e2e:
        from app import deepseek_task_planner
        original_plan_post = deepseek_task_planner._post
        rejected_plan_number = 1 if initial_plan_failure_e2e else 3
        def reject_selected_plan(body, opener=None, **kwargs):
            plan_contract_failure_state['count'] += 1
            if plan_contract_failure_state['count'] == rejected_plan_number:
                plan_contract_failure_state['injected'] = True
                raise deepseek_task_planner.DeepSeekPlanError('deepseek_plan_contract_rejected')
            return original_plan_post(body, opener=opener, **kwargs)
        monkeypatch.setattr(deepseek_task_planner, '_post', reject_selected_plan)
    failure_feedback_state = {'task_id': None, 'injected': False}
    if not full_app_main_e2e:
        http_app = FastAPI()
    if failure_feedback_e2e:
        @http_app.middleware('http')
        async def inject_one_test_only_source_failure(request, call_next):
            parts = request.url.path.rstrip('/').split('/')
            if (parts[-1:] == ['deepseek-plan'] and not failure_feedback_state['injected'] and
                    failure_feedback_state['task_id'] is None):
                response = await call_next(request)
                if response.status_code == 200 and len(parts) >= 2:
                    failure_feedback_state['task_id'] = parts[-2]
                return response
            if (parts[-1:] == ['source-analysis'] and len(parts) >= 2 and
                    parts[-2] == failure_feedback_state['task_id']):
                failure_feedback_state['task_id'] = None
                failure_feedback_state['injected'] = True
                return JSONResponse(status_code=503,
                    content={'detail': 'test-only injected source adapter failure'})
            return await call_next(request)
    if not full_app_main_e2e:
        http_app.include_router(router)
        http_app.dependency_overrides[get_audit_store] = lambda: store
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    # A closed Electron SSE consumer can leave an HTTP keep-alive connection
    # around after the assertions finish. Bound graceful shutdown so this
    # local test server always releases its loopback socket in the finally path.
    server = uvicorn.Server(uvicorn.Config(http_app, log_level='error', lifespan='off',
        timeout_keep_alive=1, timeout_graceful_shutdown=2))
    thread = threading.Thread(target=server.run, kwargs={'sockets':[sock]}, daemon=True)
    thread.start()
    module = str(Path(__file__).resolve().parents[1] / 'desktop/task-client.cjs')
    task_control_module = str(Path(__file__).resolve().parents[1] / 'desktop/task-control.cjs')
    script = '''
const assert=require('node:assert/strict');
const {TaskClient}=require(MODULE);
const {cancelTaskOnce}=require(TASK_CONTROL_PATH);
async function main(){
 const c=new TaskClient(BASE);
 for(const u of ['https://example.com','http://localhost:8000','http://x:y@127.0.0.1:8000'])assert.throws(()=>new TaskClient(u));
 await assert.rejects(()=>c.create('http://127.0.0.1:5432/'),/当前仅支持已授权本机靶场/);
 assert.throws(()=>c.get('../report'));
 const t=await c.create('http://127.0.0.1:18761/candidate');
 assert.equal((await c.list()).tasks[0].id,t.id);
 const started=await c.control(t.id,'start',t.revision);
 await assert.rejects(()=>c.control(t.id,'pause',t.revision),/409/);
 const paused=await c.control(t.id,'pause',started.revision);
 assert.equal(paused.status,'paused');
 const resumed=await c.control(t.id,'resume',paused.revision);
 const cancelled=await c.control(t.id,'cancel',resumed.revision);
 assert.equal(cancelled.status,'cancelled');
 const events=await c.events(t.id,2);assert.deepEqual(events.events.map(e=>e.sequence),[3,4,5]);
 const report=await c.report(t.id);assert.ok(report);
 assert.equal((await new TaskClient(BASE).get(t.id)).status,'cancelled');
 const observed=await c.create('http://127.0.0.1:18762/candidate');
 const streamAbort=new AbortController();
 const streamedEvent=new Promise((resolve,reject)=>c.streamEvents(observed.id,observed.revision,streamAbort.signal,frame=>{
   if(frame.event==='audit_event'){resolve(JSON.parse(frame.data));return true;}
   return false;
 }).catch(reject));
 await new Promise(r=>setTimeout(r,100));
 const batch={batch_id:'9a55c17e-31ef-455a-9774-8122ec7d4561',observations:[
   {kind:'request',method:'GET',path:'/candidate',query_keys:['probe'],resource_type:'mainFrame',status:200}]};
 const saved=await c.recordBrowserObservations(observed.id,batch);
 assert.equal(saved.task.revision,2);assert.equal(saved.classification,'client_observation_not_vulnerability_evidence');
 const received=await streamedEvent;assert.equal(received.sequence,2);assert.equal(received.type,'browser_observation_batch');
 assert.equal((await c.recordBrowserObservations(observed.id,batch)).duplicate,true);
 assert.equal((await c.events(observed.id,1)).events[0].type,'browser_observation_batch');
 assert.equal((await c.report(observed.id)).verdict.status,'not_evaluated');
 const stopTask=await c.create('http://127.0.0.1:18761/candidate');
 const stopStarted=await c.control(stopTask.id,'start',stopTask.revision);
 const stopResult=await cancelTaskOnce(c,stopStarted);
 assert.equal(stopResult.outcome,'cancelled');
 assert.equal(stopResult.task.status,'cancelled');
 assert.equal((await c.get(stopTask.id)).status,'cancelled');
 console.log(JSON.stringify({task_id:t.id,revision:cancelled.revision,status:cancelled.status,
   stop_task_id:stopTask.id,stop_task_status:stopResult.task.status}));
}main().catch(e=>{console.error(e);process.exitCode=1});
'''.replace('TASK_CONTROL_PATH', json.dumps(task_control_module)).replace('MODULE', json.dumps(module)).replace('BASE', json.dumps(f'http://127.0.0.1:{port}'))
    try:
        for _ in range(100):
            if server.started: break
            time.sleep(.02)
        assert server.started
        result = subprocess.run(['node','-e',script], capture_output=True, text=True, timeout=25)
        assert result.returncode == 0, result.stderr
        observed = json.loads(result.stdout)
        assert AuditTaskStore(engine).get(observed['task_id'])['status'] == 'cancelled'
        assert AuditTaskStore(engine).get(observed['stop_task_id'])['status'] == 'cancelled'
        assert observed['revision'] == 5
        assert observed['stop_task_status'] == 'cancelled'
        if os.environ.get('BBA_DESKTOP_E2E') == '1':
            import uuid
            smoke_run_id = str(uuid.uuid4())
            restore_run_id = str(uuid.uuid4())
            user_data_dir = tmp_path / 'electron-user-data'
            configured_evidence_dir = os.environ.get('BBA_SMOKE_EVIDENCE_DIR')
            evidence_dir = Path(configured_evidence_dir).resolve() if configured_evidence_dir else tmp_path / 'desktop-evidence'
            if evidence_dir.exists() and any(evidence_dir.iterdir()):
                raise AssertionError('BBA_SMOKE_EVIDENCE_DIR must be an empty directory for this isolated run')
            env = dict(os.environ, BBA_TASK_API_ORIGIN=f'http://127.0.0.1:{port}', BBA_SMOKE_TASKS='1',
                       BBA_SMOKE_RUN_ID=smoke_run_id, BBA_DESKTOP_TEST_USER_DATA_DIR=str(user_data_dir),
                       BBA_SMOKE_EVIDENCE_DIR=str(evidence_dir), BBA_SMOKE_TASK_REPORT_EXPORT='1')
            if env.get('BBA_SMOKE_TASK_REPORT_EXPORT_ONLY') == '1':
                env['BBA_SMOKE_TASK_REPORT_EXPORT_FORMAT'] = 'html'
            if failure_feedback_e2e:
                env['BBA_SMOKE_CHAT_LIVE'] = '1'
                env['BBA_SMOKE_AGENT_FAILURE_FEEDBACK'] = '1'
                env['BBA_SMOKE_TASK_REPORT_EXPORT_FINAL'] = '1'
            if safe_navigation_agent_e2e:
                env['BBA_SMOKE_CHAT_LIVE'] = '1'
                env['BBA_SMOKE_AGENT_SAFE_NAV'] = '1'
                if safe_navigation_history_e2e:
                    env['BBA_SMOKE_AGENT_SAFE_NAV_HISTORY'] = '1'
                if initial_plan_failure_e2e:
                    env['BBA_SMOKE_AGENT_INITIAL_PLAN_FAILURE'] = '1'
                else:
                    env['BBA_SMOKE_TASK_REPORT_EXPORT_FINAL'] = '1'
            if env.get('BBA_SMOKE_CHAT_HTTP_HISTORY') == '1':
                env['BBA_SMOKE_TASK_REPORT_EXPORT_FINAL'] = '1'
            interception_edit_e2e = env.get('BBA_SMOKE_INTERCEPT_EDIT_TASK_E2E') == '1'
            interception_edit_full_e2e = interception_edit_e2e and env.get('BBA_SMOKE_INTERCEPT_FULL_TASK_E2E') == '1'
            post_form_intercept_e2e = env.get('BBA_SMOKE_INTERCEPT_POST_FORM_EDIT') == '1'
            https_interception_e2e = env.get('BBA_SMOKE_HTTPS_INTERCEPT_E2E') == '1'
            http_replay_e2e = env.get('BBA_SMOKE_HTTP_REPLAY_E2E') == '1'
            if post_form_intercept_e2e:
                assert interception_edit_e2e, 'POST form edit E2E requires task-bound GET interception editing'
            if https_interception_e2e:
                assert interception_edit_e2e and post_form_intercept_e2e
                assert not any(env.get(name) == '1' for name in (
                    'BBA_SMOKE_CHAT_LIVE', 'BBA_SMOKE_MODEL_B', 'BBA_SMOKE_CHAT_HTTP_HISTORY',
                    'BBA_SMOKE_HTTP_REPLAY_AGENT_E2E'))
            interception_e2e = env.get('BBA_SMOKE_INTERCEPT_TASK_E2E') == '1' or interception_edit_e2e
            if interception_e2e:
                env['BBA_SMOKE_INTERCEPT'] = '1'
            if interception_edit_e2e:
                env['BBA_SMOKE_INTERCEPT'] = '1'
                env['BBA_SMOKE_INTERCEPT_EDIT'] = '1'
                if not interception_edit_full_e2e:
                    env['BBA_SMOKE_INTERCEPT_ONLY'] = '1'
            if post_form_intercept_e2e:
                env['BBA_SMOKE_INTERCEPT_POST_FORM_EDIT'] = '1'
            if https_interception_e2e:
                env['BBA_SMOKE_HTTPS_INTERCEPT'] = '1'
            base_timeout = int(os.environ.get('BBA_SMOKE_BASE_TIMEOUT', '40'))
            assert 40 <= base_timeout <= 180
            try:
                electron = subprocess.run(electron_smoke_command,
                                          cwd=desktop, env=env, capture_output=True, text=True,
                                          timeout=180 if env.get('BBA_SMOKE_BROWSER_DIALOG_DEEPSEEK_CHAT')=='1' else 300 if env.get('BBA_SMOKE_CHAT_HTTP_HISTORY')=='1' else 360 if safe_navigation_agent_e2e else 240 if env.get('BBA_SMOKE_MODEL_B')=='1' or env.get('BBA_SMOKE_HTTP_REPLAY_AGENT_E2E')=='1' else 240 if env.get('BBA_SMOKE_CHAT_LIVE')=='1' or https_interception_e2e else 100 if interception_edit_e2e else 80 if interception_e2e else base_timeout)
            except subprocess.TimeoutExpired as error:
                stdout = error.stdout.decode(errors='replace') if isinstance(error.stdout, bytes) else (error.stdout or '')
                stderr = error.stderr.decode(errors='replace') if isinstance(error.stderr, bytes) else (error.stderr or '')
                raise AssertionError(f'Electron smoke timed out; stdout={stdout[-8000:]} stderr={stderr[-8000:]}') from error
            assert electron.returncode == 0, electron.stdout + '\n' + electron.stderr
            evidence = json.loads((evidence_dir/'smoke.json').read_text())
            assert evidence.get('smoke_run_id') == smoke_run_id, electron.stdout + '\n' + electron.stderr
            if env.get('BBA_SMOKE_BROWSER_DIALOG_E2E') == '1':
                assert evidence.get('passed') is True, evidence
                live_dialog_chat = env.get('BBA_SMOKE_BROWSER_DIALOG_DEEPSEEK_CHAT') == '1'
                assert evidence.get('evaluation_scope') == (
                    'screenshot_free_task_bound_browser_dialog_deepseek_chat_and_report' if live_dialog_chat else
                    'screenshot_free_task_bound_browser_dialog_control_and_report')
                assert evidence.get('task_status_before_cancel') == 'preflight'
                assert evidence.get('task_status_after_cancel') == 'cancelled'
                assert evidence.get('persisted_dialog_event_count') == 1
                assert evidence.get('task_verdict') == 'not_evaluated'
                assert evidence.get('accuracy_evaluated') is False
                assert evidence.get('model_forwards') == 0
                assert evidence.get('screenshot_capture_api_calls') == 0
                assert evidence.get('raw_dialog_message_persisted') is False
                assert not list(evidence_dir.rglob('*.png')), 'screenshot-free dialog E2E produced a PNG'
                dialog_task = store.get(evidence['task_id'])
                assert dialog_task['status'] == 'cancelled'
                assert dialog_task['target_origin'] == 'http://127.0.0.1:19793'
                assert store.action_list(dialog_task['id']) == []
                dialog_events = [row for row in store.event_list(dialog_task['id'])
                    if row['type'] == 'browser_dialog_batch']
                assert len(dialog_events) == 1
                serialized_dialog_events = json.dumps(dialog_events, ensure_ascii=False)
                assert 'bba-private-dialog-marker' not in serialized_dialog_events
                dialog_projection = store.report(dialog_task['id'])['analysis_evidence']['browser_dialogs']
                assert dialog_projection['dialog_count'] == 1
                assert dialog_projection['dismissed_count'] == 1
                assert dialog_projection['classification'] == 'client_script_effect_not_vulnerability_evidence'
                assert 'bba-private-dialog-marker' not in json.dumps(dialog_projection, ensure_ascii=False)
                assert store.report(dialog_task['id'])['verdict']['status'] == 'not_evaluated'
                if live_dialog_chat:
                    chat = evidence.get('deepseek_dialog_chat')
                    assert chat and chat['passed'] is True, chat
                    assert chat['model'] == 'DeepSeek-V4-Flash-0731'
                    assert re.fullmatch(r'[a-f0-9]{64}', chat['response_sha256'])
                    assert chat['response_chars'] > 0 and chat['chat_receipts'] == 1
                    assert chat['mentions_dialog'] is True and chat['evidence_boundary'] is True
                    assert chat['claims_confirmed_vulnerability'] is False
                    assert chat['tools_offered'] is False and chat['tool_calls_received'] is False
                    assert chat['execution_authority'] is False and chat['finding_authority'] is False
                    persisted_chats = store.report(dialog_task['id'])['deepseek_chat_receipts']
                    assert len(persisted_chats) == 1
                    assert persisted_chats[0]['response_sha256'] == chat['response_sha256']
                    assert persisted_chats[0]['model'] == chat['model']
                else:
                    assert evidence.get('deepseek_dialog_chat') is None
                return
            if not http_replay_e2e and not (interception_edit_e2e and not interception_edit_full_e2e):
                assert evidence.get('pauseControl',{}).get('passed') is True, evidence.get('pauseControl')
            if env.get('BBA_SMOKE_TASK_REPORT_EXPORT_ONLY') == '1':
                assert evidence.get('passed') is True, evidence
                assert evidence.get('evaluation_scope') == 'task_report_html_export_only', evidence
                assert evidence.get('taskReportExport') is True, evidence
                assert evidence.get('browserPageRequestBinding') is True, evidence
                assert evidence.get('browserPageResponseBinding') is True, evidence
                assert evidence.get('browserSourceAnalysis') is True, evidence
                assert evidence.get('model_forwards') == evidence.get('model_a_forwards') == 0, evidence
                assert evidence.get('accuracy_evaluated') is False, evidence
                report_path = evidence_dir/'task-evidence-report.html'
                report_html = report_path.read_text(encoding='utf-8')
                assert '<h1>BlackboxAnalyze 任务证据报告</h1>' in report_html
                assert '<h2>网页与 HTTP 观察证据</h2>' in report_html
                assert '<strong>未评估</strong>' in report_html and 'not_evaluated' in report_html
                assert "default-src 'none'" in report_html
                assert not re.search(r'<(?:script|img|iframe|link)\b', report_html, re.IGNORECASE)
                assert all(secret not in report_html for secret in
                           ('fixture-secret', 'alice@example.test', 'static local content'))
                panel_capture = evidence_dir/'task-report-export-panel.png'
                if env.get('BBA_SMOKE_NO_SCREENSHOTS') == '1':
                    assert evidence.get('screenshots_disabled') is True
                    assert evidence.get('screenshot_capture_requested') is False
                    assert evidence.get('screenshot_capture_api_calls') == 0
                    assert not list(evidence_dir.rglob('*.png')), 'screenshot-free report export E2E produced a PNG'
                else:
                    assert panel_capture.is_file() and panel_capture.stat().st_size > 0
                task_proxy = evidence.get('task_local_proxy') or {}
                assert task_proxy.get('passed') is True and task_proxy.get('state') == 'ready', task_proxy
                assert task_proxy.get('forwarded_requests', 0) >= 1, task_proxy
                try:
                    with socket.create_connection(('127.0.0.1', int(task_proxy['local_port'])), timeout=0.25):
                        raise AssertionError('task-local proxy remained listening after Electron exited')
                except OSError:
                    pass
                created = store.get(evidence['task_id'])
                assert created['status'] == 'created'
                assert created['target_origin'] == 'http://127.0.0.1:19793'
                assert created['config']['network_execution_enabled'] is False
                assert store.report(created['id'])['verdict']['status'] == 'not_evaluated'
                assert store.action_list(created['id']) == []
                return
            if interception_edit_e2e:
                arm_diagnostics = json.loads((evidence_dir/'intercept-arm-diagnostics.json').read_text())
                assert arm_diagnostics.get('page_url_origin') == arm_diagnostics.get('task_origin'), arm_diagnostics
                assert arm_diagnostics.get('page_url_protocol') == ('https:' if https_interception_e2e else 'http:'), arm_diagnostics
                assert arm_diagnostics.get('page_target_error') == '', arm_diagnostics
                assert arm_diagnostics.get('scope_matches_task') is True, arm_diagnostics
                assert arm_diagnostics.get('browser_task_matches') is True, arm_diagnostics
            task_proxy = evidence.get('task_local_proxy') or {}
            if interception_edit_e2e and not interception_edit_full_e2e:
                # The compact lane keeps the real task-bound interception
                # checks; HTTPS mode additionally observes proxy and UI state
                # from the same main window before returning.
                assert evidence.get('browser_interception', {}).get('passed') is True
                interception_ui = evidence.get('browser_interception') or {}
                if env.get('BBA_SMOKE_NO_SCREENSHOTS') == '1':
                    assert evidence.get('screenshots_disabled') is True
                    assert evidence.get('screenshot_capture_requested') is False
                    assert evidence.get('screenshot_capture_api_calls') == 0
                    assert evidence.get('screenshot_artifact_count') == 0
                    assert not list(evidence_dir.rglob('*.png')), 'screenshot-free interception E2E produced a PNG'
                    assert interception_ui.get('ui_layout_pass') is True, interception_ui.get('ui_layout')
                else:
                    panel_capture = evidence_dir / 'intercept-panel.png'
                    assert panel_capture.is_file() and panel_capture.stat().st_size > 0
                if https_interception_e2e:
                    assert evidence.get('passed') is True, evidence
                    assert task_proxy.get('passed') is True and task_proxy.get('state') == 'ready', task_proxy
                    assert task_proxy.get('transport_mode') == 'https_connect_mitm', task_proxy
                    assert task_proxy.get('tls_trust_configured') is True, task_proxy
                    assert task_proxy.get('session_proxy_configured') is True, task_proxy
                    assert task_proxy.get('upstream_trust_source') == 'ephemeral_loopback_fixture_ca_test_only'
                    assert task_proxy.get('target_origin') == 'https://127.0.0.1:19793', task_proxy
                    assert task_proxy.get('task_id') == task_proxy.get('browser_task_id') == evidence.get('task_id')
                    assert task_proxy.get('https_tunnels_opened', 0) >= 1, task_proxy
                    assert task_proxy.get('https_decrypted_requests', 0) >= 6, task_proxy
                    assert task_proxy.get('forwarded_requests', 0) >= 6, task_proxy
                    assert task_proxy.get('upstream_errors') == 0, task_proxy
                    integrated = evidence.get('https_task_bound_main_window') or {}
                    assert integrated.get('passed') is True, integrated
                    assert integrated.get('same_main_window') is True
                    assert integrated.get('main_window_hosts_browser_view') is True
                    assert integrated.get('browser_view_type') == 'webview'
                    assert integrated.get('page_url') == 'https://127.0.0.1:19793/'
                    paused_ui = integrated.get('paused_ui') or {}
                    assert paused_ui.get('active_task_id') == evidence.get('task_id')
                    assert paused_ui.get('proxy_task_id') == evidence.get('task_id')
                    assert paused_ui.get('proxy_state') == 'ready'
                    assert paused_ui.get('proxy_transport_mode') == 'https_connect_mitm'
                    assert paused_ui.get('tls_trust_configured') is True
                    assert paused_ui.get('selected_intercept_tab') is True
                    assert paused_ui.get('interception_enabled') is True and paused_ui.get('pending_count', 0) >= 1
                    assert paused_ui.get('address_bar_url') == 'https://127.0.0.1:19793/'
                    assert paused_ui.get('proxy_card_state') == 'ready'
                    assert 'HTTPS 解密' in paused_ui.get('proxy_card_text', '')
                    if env.get('BBA_SMOKE_NO_SCREENSHOTS') == '1':
                        assert integrated.get('paused_screenshot') is None
                        assert integrated.get('paused_screenshot_captured') is False
                        assert integrated.get('paused_screenshot_skipped') is True
                        for ui in (paused_ui, integrated.get('final_ui') or {}):
                            for field in ('proxy_card_layout', 'intercept_button_layout'):
                                box = ui.get(field) or {}
                                assert box.get('width', 0) > 0 and box.get('height', 0) > 0, ui
                                assert box.get('display') != 'none' and box.get('visibility') == 'visible', ui
                                assert box.get('opacity', 0) > 0, ui
                    else:
                        integrated_capture = evidence_dir / integrated['paused_screenshot']
                        assert integrated.get('paused_screenshot_captured') is True
                        assert integrated_capture.is_file() and integrated_capture.stat().st_size > 0
                    try:
                        with socket.create_connection(('127.0.0.1', int(task_proxy['local_port'])), timeout=0.25):
                            raise AssertionError('task-local HTTPS proxy remained listening after Electron exited')
                    except OSError:
                        pass
            else:
                assert task_proxy.get('passed') is True, task_proxy
                assert task_proxy.get('state') == 'ready' and task_proxy.get('session_proxy_configured') is True, task_proxy
                assert task_proxy.get('target_origin') == 'http://127.0.0.1:19793', task_proxy
                assert task_proxy.get('local_bind_host') == '127.0.0.1' and task_proxy.get('local_port'), task_proxy
                assert task_proxy.get('transport_mode') == 'http_forward_only', task_proxy
                assert task_proxy.get('forwarded_requests', 0) >= 1, task_proxy
                assert task_proxy.get('fixture_observed_request_count', 0) >= 1, task_proxy
                try:
                    with socket.create_connection(('127.0.0.1', int(task_proxy['local_port'])), timeout=0.25):
                        raise AssertionError('task-local proxy remained listening after Electron exited')
                except OSError:
                    pass
            if http_replay_e2e:
                replay = evidence.get('http_replay') or {}
                assert evidence.get('passed') is True, replay
                assert replay.get('status') == 'passed', replay
                assert replay.get('baseline_status') == 200 and replay.get('variant_status') == 200, replay
                assert replay.get('status_comparison') == 'unchanged'
                assert replay.get('content_type_comparison') == 'unchanged'
                assert replay.get('body_length_comparison') == 'unchanged'
                assert replay.get('body_comparison') == 'changed', replay
                assert replay.get('server_received_baseline') is True and replay.get('server_received_variant') is True, replay
                assert replay.get('post_baseline_status') == 200 and replay.get('post_variant_status') == 200, replay
                assert replay.get('post_status_comparison') == 'unchanged'
                assert replay.get('post_content_type_comparison') == 'unchanged'
                assert replay.get('post_body_comparison') == 'changed', replay
                assert replay.get('server_received_post_baseline') is True and replay.get('server_received_post_variant') is True, replay
                assert replay.get('post_read_only_acknowledged') is True, replay
                assert replay.get('confirmation_count') == 4 and replay.get('confirmation_redacted') is True, replay
                assert replay.get('persisted_observation_count') == 4 and replay.get('persisted_get_observation_count') == 2
                assert replay.get('persisted_post_observation_count') == 2 and replay.get('persisted_values_absent') is True, replay
                assert replay.get('persisted_comparison_pair_bound') is True, replay
                assert replay.get('post_comparison_pair_bound') is True, replay
                assert replay.get('report_verdict') == 'not_evaluated', replay
                if env.get('BBA_SMOKE_NO_SCREENSHOTS') == '1':
                    assert evidence.get('screenshot_capture_requested') is False, evidence
                    assert evidence.get('screenshots_disabled') is True, evidence
                    assert evidence.get('screenshot_capture_api_calls') == 0, evidence
                    assert evidence.get('screenshot_artifact_count') == 0, evidence
                    assert replay.get('screenshot') is None and replay.get('screenshot_skipped') is True, replay
                    replay_agent = evidence.get('deepseek_http_history_agent') or {}
                    assert replay_agent.get('screenshot') is None and replay_agent.get('screenshot_skipped') is True, replay_agent
                    assert not list(evidence_dir.rglob('*.png')), 'screenshot-free HTTP replay E2E produced a PNG'
                task = store.get(replay['task_id'])
                assert store.action_list(task['id']) == []
                assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'
                replay_events = [event for event in store.event_list(task['id'])
                    if event['type'] == 'browser_observation_batch']
                serialized = json.dumps(replay_events)
                assert all(value not in serialized for value in ('baseline-row-1', 'variant-value-42',
                    'baseline-post-row', 'post-variant-77', 'compact'))
                recorded = [observation for event in replay_events
                    for observation in event['payload'].get('observations', [])
                    if observation.get('resource_type') == 'http_replay']
                assert len(recorded) == 4
                get_recorded = [row for row in recorded if row['method'] == 'GET']
                post_recorded = [row for row in recorded if row['method'] == 'POST']
                assert len(get_recorded) == len(post_recorded) == 2
                assert all(row['path'] == '/replay' and row['query_keys'] == ['q', 'view'] for row in get_recorded)
                assert all(row['path'] == '/replay-post' and row['query_keys'] == [] and
                           row['manual_replay_comparison']['schema'] == 'bba-manual-http-replay-comparison-v2' and
                           row['manual_replay_comparison']['read_only_confirmed'] is True for row in post_recorded)
                from app.deepseek_task_chat import build_task_context
                context = build_task_context(store, task)
                history = context['browser_http_observations']['history_projection']['recent_observations']
                get_manual = [row.get('manual_replay_comparison') for row in history
                              if row.get('resource_type') == 'http_replay' and row.get('method') == 'GET']
                post_manual = [row.get('manual_replay_comparison') for row in history
                               if row.get('resource_type') == 'http_replay' and row.get('method') == 'POST']
                assert [row['state'] for row in get_manual] == ['baseline', 'observed']
                assert get_manual[1]['baseline_link_state'] == 'matched_prior_baseline'
                assert get_manual[1]['comparison']['body'] == 'changed'
                assert [row['state'] for row in post_manual] == ['baseline', 'observed']
                assert all(row['read_only_confirmed'] is True for row in post_manual)
                assert post_manual[1]['baseline_link_state'] == 'matched_prior_baseline'
                assert post_manual[1]['comparison']['body'] == 'changed'
                context_text = json.dumps(context, ensure_ascii=False)
                for value in ('baseline-row-1', 'variant-value-42', 'baseline-post-row',
                              'post-variant-77', 'compact', *[row['observation_id'] for row in recorded],
                              'fingerprint'):
                    assert value not in context_text
                if env.get('BBA_SMOKE_HTTP_REPLAY_AGENT_E2E') == '1':
                    agent = evidence.get('deepseek_http_history_agent') or {}
                    assert agent.get('status') == 'passed', agent
                    assert agent.get('model') == 'DeepSeek-V4-Flash-0731', agent
                    assert agent.get('plan_task_bound') is True, agent
                    assert re.fullmatch(r'[0-9a-f]{64}', agent.get('plan_context_sha256') or ''), agent
                    assert re.fullmatch(r'[0-9a-f]{64}', agent.get('plan_output_sha256') or ''), agent
                    assert agent.get('plan_turn_id'), agent
                    assert agent.get('execution_authority') is False, agent
                    assert agent.get('finding_authority') is False, agent
                    assert agent.get('plan_decision') in {'answer', 'call_tool'}, agent
                    plan_decisions = agent.get('plan_decisions') or []
                    plan_tool_names = agent.get('plan_tool_names') or []
                    assert agent.get('plan_receipt_count') == len(plan_decisions) == len(plan_tool_names), agent
                    assert plan_decisions and plan_decisions[-1] in {'answer', 'call_tool'}, agent
                    if 'ask' in plan_decisions:
                        assert agent.get('history_ask_reconsidered') is True, agent
                        ask_index = plan_decisions.index('ask')
                        assert plan_decisions[ask_index + 1:] and all(
                            tool_name in {None, 'inspect_http_history'}
                            for decision, tool_name in zip(
                                plan_decisions[ask_index + 1:], plan_tool_names[ask_index + 1:]))
                    if agent.get('plan_decision') == 'answer':
                        assert agent.get('plan_tool_name') is None and agent.get('tool_receipt_count') == 0, agent
                    else:
                        assert agent.get('plan_tool_name') == 'inspect_http_history'
                        assert agent.get('tool_receipt_count') == 1
                        assert agent.get('tool_receipt_turn_bound') is True, agent
                        assert agent.get('tool_receipt_classification') == 'client_http_observation_not_vulnerability_evidence', agent
                    assert agent.get('response_visible') is True
                    assert agent.get('bottom_history_detail_visible') is True
                    assert 0 < agent.get('response_chars', 0) <= 220
                    assert agent.get('response_mentions_body_change') is True
                    assert agent.get('response_classifies_client_observation') is True
                    assert agent.get('response_rejects_vulnerability_confirmation') is True
                    assert agent.get('response_avoids_internal_labels') is True
                    assert agent.get('response_claims_confirmed_vulnerability') is False
                    assert agent.get('report_verdict') == 'not_evaluated'
                    assert store.action_list(task['id']) == []
                    deepseek_report = store.report(task['id'])
                    plans = deepseek_report.get('deepseek_agent_plan_receipts', [])
                    assert plans and all(row.get('execution_authority') is False and
                                          row.get('finding_authority') is False for row in plans)
                    if agent.get('plan_decision') == 'call_tool':
                        tool_rows = deepseek_report.get('deepseek_agent_tool_receipts', [])
                        assert any(row.get('tool_name') == 'inspect_http_history' and
                                   row.get('classification') == 'client_http_observation_not_vulnerability_evidence'
                                   for row in tool_rows)
                # This specialized run exercises the manual replay UI, its
                # privacy and task-bound DeepSeek-context projection, and (when
                # enabled) actual chat/planner consumption. It does not
                # evaluate vulnerability accuracy.
                return
            if interception_edit_e2e and not interception_edit_full_e2e:
                interception = evidence.get('browser_interception') or {}
                edit = interception.get('edited_get_path') or {}
                assert evidence.get('passed') is True
                assert interception.get('task_binding') == 'durable_task'
                assert interception.get('durable_persistence') is True
                assert interception.get('persisted_record_count', 0) >= (15 if post_form_intercept_e2e else 12)
                assert interception.get('arm_diagnostics', {}).get('page_origin_matches_task') is True
                assert edit.get('passed') is True, edit
                assert edit.get('confirmation_calls') == 1 and edit.get('confirmation_redacted') is True
                assert edit.get('modified_record') is True and edit.get('ui_redacted') is True
                assert edit.get('original_not_sent') is True and edit.get('edited_path_reached') is True
                assert edit.get('original_query_preserved') is True
                query_edit = interception.get('edited_get_query') or {}
                assert query_edit.get('passed') is True, query_edit
                assert query_edit.get('modified_component') == 'query_value'
                assert query_edit.get('confirmation_redacted') is True
                assert query_edit.get('query_edit_reached') is True and query_edit.get('changed_parameter_received') is True
                assert interception.get('report_projection', {}).get('modified_request_count') == (3 if post_form_intercept_e2e else 2)
                assert evidence.get('interception_task_id') == evidence.get('task_id')
                created = store.get(evidence['task_id'])
                assert created['target_origin'] == ('https://127.0.0.1:19793' if https_interception_e2e else 'http://127.0.0.1:19793')
                assert created['config']['network_execution_enabled'] is False
                assert store.action_list(created['id']) == []
                persisted_interceptions = [event for event in store.event_list(created['id'])
                    if event['type'] == 'browser_interception_batch']
                assert sum(len(event['payload']['records']) for event in persisted_interceptions) >= (15 if post_form_intercept_e2e else 12)
                serialized = json.dumps(evidence) + json.dumps(persisted_interceptions)
                assert 'fixture-secret' not in serialized and 'token=' not in serialized
                assert 'query-probe-value' not in serialized and 'compact' not in serialized
                if post_form_intercept_e2e:
                    post_edit = interception.get('edited_post_form') or {}
                    assert post_edit.get('passed') is True, post_edit
                    assert post_edit.get('confirmation_calls') == 1 and post_edit.get('confirmation_redacted') is True
                    assert post_edit.get('modified_record') is True and post_edit.get('ui_redacted') is True
                    assert post_edit.get('original_not_sent') is True and post_edit.get('edited_form_reached') is True
                    assert post_edit.get('other_fields_preserved') is True and post_edit.get('single_delivery') is True
                    assert post_edit.get('exact_form_shape') is True and post_edit.get('content_type_preserved') is True
                    assert all(value not in serialized for value in ('alice', 'probe-user', 'keep this', 'fixture-secret'))
                assert evidence.get('model_forwards') == evidence.get('model_a_forwards') == 0
                assert evidence.get('accuracy_evaluated') is False
                if env.get('BBA_SMOKE_NO_SCREENSHOTS') == '1':
                    assert evidence.get('screenshots_disabled') is True
                    assert evidence.get('screenshot_capture_requested') is False
                    assert evidence.get('screenshot_capture_api_calls') == 0
                    assert evidence.get('screenshot_artifact_count') == 0
                    assert not list(evidence_dir.rglob('*.png')), 'screenshot-free interception E2E produced a PNG'
                    if https_interception_e2e:
                        pause_ui = evidence.get('https_task_bound_main_window', {}).get('paused_ui', {})
                        final_ui = evidence.get('https_task_bound_main_window', {}).get('final_ui', {})
                        for ui in (pause_ui, final_ui):
                            for field in ('proxy_card_layout', 'intercept_button_layout'):
                                box = ui.get(field) or {}
                                assert box.get('width', 0) > 0 and box.get('height', 0) > 0, ui
                                assert box.get('display') != 'none' and box.get('visibility') == 'visible', ui
                                assert box.get('opacity', 0) > 0, ui
                else:
                    editor_capture = evidence_dir/'intercept-edit-path-editor.png'
                    assert editor_capture.is_file() and editor_capture.stat().st_size > 0
                    query_editor_capture = evidence_dir/'intercept-edit-query-editor.png'
                    assert query_editor_capture.is_file() and query_editor_capture.stat().st_size > 0
                    if post_form_intercept_e2e:
                        post_editor_capture = evidence_dir/'intercept-edit-post-form-editor.png'
                        assert post_editor_capture.is_file() and post_editor_capture.stat().st_size > 0
                return
            if post_form_intercept_e2e:
                assert evidence.get('passed') is True
                assert evidence.get('evaluation_scope') == 'task_bound_post_form_interception_report'
                assert evidence.get('taskReportExport') is True
                assert evidence.get('model_forwards') == evidence.get('model_a_forwards') == 0
                assert evidence.get('accuracy_evaluated') is False
                report_path=evidence_dir/'task-evidence-report.md'
                assert report_path.is_file()
                exported_report=report_path.read_text()
                assert 'Chromium 请求拦截（客户端操作元数据）' in exported_report
                assert '5 个请求，15 次状态记录' in exported_report
                assert 'POST 表单字段值' in exported_report
                assert '/intercept-post-form-original' in exported_report
                assert '请求体 存在（49 bytes，仅长度）' in exported_report
                assert '模型漏洞检出准确率：**未评估**' in exported_report and 'not_evaluated' in exported_report
                assert all(value not in exported_report for value in ('alice','probe-user','keep this','fixture-secret'))
                export_capture=evidence_dir/'task-report-export-panel.png'
                if env.get('BBA_SMOKE_NO_SCREENSHOTS')=='1':
                    assert evidence.get('screenshots_disabled') is True
                    assert evidence.get('screenshot_capture_requested') is False
                    assert evidence.get('screenshot_capture_api_calls') == 0
                    assert not list(evidence_dir.rglob('*.png')), 'screenshot-free report export E2E produced a PNG'
                else:
                    assert export_capture.is_file() and export_capture.stat().st_size>0
                created=store.get(evidence['task_id'])
                assert created['status']=='created' and created['target_origin']=='http://127.0.0.1:19793'
                assert created['config']['network_execution_enabled'] is False
                assert store.action_list(created['id'])==[]
                assert store.report(created['id'])['verdict']['status']=='not_evaluated'
                interception=store.report(created['id'])['analysis_evidence']['http_interception']
                assert interception['request_count']==5 and interception['transition_count']==15
                assert interception['modified_request_count']==3
                assert any(row.get('modified_component')=='post_form_value' and row.get('final_state')=='continued'
                           for row in interception['recent_requests'])
                persisted_interceptions=[event for event in store.event_list(created['id'])
                    if event['type']=='browser_interception_batch']
                serialized_interceptions=json.dumps(persisted_interceptions)
                assert sum(len(event['payload']['records']) for event in persisted_interceptions)==15
                assert all(value not in serialized_interceptions for value in ('alice','probe-user','keep this','fixture-secret'))
                recovery_file=user_data_dir/'last-audit-task.json'
                assert json.loads(recovery_file.read_text())=={'schema':'bba-desktop-last-task-v1','task_id':created['id']}
                restored=subprocess.run(electron_restore_command,cwd=desktop,
                    env=dict(env,BBA_RESTORE_RUN_ID=restore_run_id),capture_output=True,text=True,timeout=40)
                assert restored.returncode==0,restored.stdout+'\n'+restored.stderr
                restore_evidence=json.loads((evidence_dir/'restore-smoke.json').read_text())
                assert restore_evidence.get('passed') is True
                assert restore_evidence.get('restore_run_id')==restore_run_id
                assert restore_evidence.get('task_id')==created['id'] and restore_evidence.get('taskId')==created['id']
                assert restore_evidence.get('status')==created['status']=='created'
                assert restore_evidence.get('revision')==created['revision']
                assert restore_evidence.get('events',0)>=3 and restore_evidence.get('streamState')=='connected'
                assert restore_evidence.get('verdict')=='not_evaluated' and restore_evidence.get('browserBound') is False
                assert restore_evidence.get('network_actions')==0
                restored_event_types=[event['type'] for event in store.event_list(created['id'])]
                assert not any(event_type in {'browser_action_batch','action_proposed','action_executed','probe_sent'}
                               for event_type in restored_event_types)
                return
            if env.get('BBA_SMOKE_REQUIRE_RENDERED_CHROMIUM') == '1':
                assert evidence.get('renderedChromiumPass') is True, evidence.get('browserViewDiagnostics')
                browser_view = evidence.get('browserViewDiagnostics') or {}
                assert browser_view.get('visible') is True and browser_view.get('windowVisible') is True
                assert browser_view.get('page', {}).get('visibilityState') == 'visible'
                assert browser_view.get('page', {}).get('bodyHasContent') is True
                assert browser_view.get('slot', {}).get('webview', {}).get('visible') is True
                assert browser_view.get('bounds', {}).get('width', 0) > 0
                assert browser_view.get('bounds', {}).get('height', 0) > 0
                assert evidence.get('desktop_window_captured') is True
            if env.get('BBA_SMOKE_FOREGROUND_CAPTURE') == '1':
                browser_view = evidence.get('browserViewDiagnostics') or {}
                assert browser_view.get('visible') is True and browser_view.get('windowVisible') is True, browser_view
                assert browser_view.get('page', {}).get('visibilityState') == 'visible', browser_view
                assert browser_view.get('page', {}).get('bodyHasContent') is True, browser_view
                assert browser_view.get('slot', {}).get('webview', {}).get('visible') is True, browser_view
                assert browser_view.get('bounds', {}).get('width', 0) > 0
                assert browser_view.get('bounds', {}).get('height', 0) > 0
            http_history_agent = env.get('BBA_SMOKE_CHAT_HTTP_HISTORY') == '1'
            agent_failure_feedback = env.get('BBA_SMOKE_AGENT_FAILURE_FEEDBACK') == '1'
            if agent_failure_feedback:
                assert failure_feedback_state['injected'] is True
                browser_view=evidence['browserViewDiagnostics']
                assert browser_view['visible'] is True and browser_view['windowVisible'] is True
                assert browser_view['bounds']['width']>0 and browser_view['bounds']['height']>0
                assert browser_view['last_bounds_request']['requestedVisible'] is True
                assert browser_view['slot']['opened'] is True and browser_view['slot']['stopped'] is False
                assert browser_view['slot']['placeholderHidden'] is True
                assert browser_view['page']['readyState']=='complete' and browser_view['page']['bodyHasContent'] is True
                assert browser_view['page']['bodyWidth']>0 and browser_view['page']['bodyHeight']>0
            assert evidence.get('httpHistoryPrivacy') is True
            assert evidence.get('httpHistoryDetail') is True
            serialized_http_history = json.dumps(evidence.get('requests', []))
            assert 'fixture-secret' not in serialized_http_history
            assert 'alice@example.test' not in serialized_http_history
            observed = next(row for row in evidence['requests'] if '/observed?' in row['url'])
            assert 'token=%5Bredacted%5D' in observed['url']
            observed_request_headers = {row['name'].lower(): row['value'] for row in observed['request_headers']}
            observed_response_headers = {row['name'].lower(): row['value'] for row in observed['response_headers']}
            assert observed_request_headers['authorization'] == '[redacted]'
            assert observed_request_headers['x-debug-email'] == '[custom header value hidden]'
            assert observed_response_headers['set-cookie'] == '[redacted]'
            assert observed_response_headers['content-type'] == 'application/json'
            assert evidence['passed'] and evidence['taskPanel'] is True
            assert evidence['taskReportExport'] is True
            exported_report = (evidence_dir/'task-evidence-report.md').read_text()
            assert 'MIME 类别 JSON' in exported_report
            assert '声明长度 0–255 bytes' in exported_report
            assert 'not_evaluated' in exported_report and '模型漏洞检出准确率：**未评估**' in exported_report
            assert 'same-task matched-control suite' in exported_report and 'fixture-secret' not in exported_report
            assert 'alice@example.test' not in exported_report and 'static local content' not in exported_report
            capture_binding_count = (3 + int(env.get('BBA_SMOKE_FORM_DOCUMENT_BINDING') == '1')
                                     if env.get('BBA_SMOKE_BROWSER_ACTION_TRACE') == '1' else 1)
            assert f'页面捕获关联：{capture_binding_count} 条请求与同任务已保存的主框架捕获绑定' in exported_report
            document_response_binding_count = (2 if env.get('BBA_SMOKE_FORM_DOCUMENT_BINDING') == '1' or
                                                   (safe_navigation_agent_e2e and not initial_plan_failure_e2e) else 1)
            assert f'文档响应关联：{document_response_binding_count} 条主框架导航响应与提交后的页面捕获精确绑定' in exported_report
            assert evidence['browserPageRequestBinding'] is True
            assert evidence['browserPageResponseBinding'] is True
            if env.get('BBA_SMOKE_BROWSER_ACTION_TRACE') == '1':
                assert evidence['browserActionTrace'] is True
                assert 'Chromium 页面交互观察' in exported_report
                assert 'fixture-form-private-value' not in exported_report
            if env.get('BBA_SMOKE_FORM_DOCUMENT_BINDING') == '1':
                assert evidence['formDocumentBinding'] is True
                assert '表单提交关联：1 条客户端记录的同源表单动作与主框架请求在同任务内匹配' in exported_report
                assert 'native-private-value' not in exported_report
                expected_form_count = 1 + int(env.get('BBA_SMOKE_BROWSER_ACTION_TRACE') == '1')
                assert f'抽象表单拓扑：已观察 {expected_form_count}/{expected_form_count} 个' in exported_report
                assert '声明 POST · 同源 · URL 编码' in exported_report
                assert '声明必填 1，提交控件 1' in exported_report
                assert 'native_field' not in exported_report
                assert evidence['sourcePanelSummary'] is True
                expanded_source_panel = evidence_dir/'source-panel-form-topology.png'
                assert expanded_source_panel.is_file() and expanded_source_panel.stat().st_size > 0
            assert evidence['browserObservation'] is True
            assert evidence['taskEventStream'] is True
            assert evidence['taskEventStreamResumed'] is True
            if http_history_agent:
                assert evidence['browserSourceAnalysis'] == 'not_tested'
                assert evidence['sourceGraph'] == 'not_tested'
                assert evidence['sourcePanelSummary'] == 'not_tested'
            else:
                assert evidence['browserSourceAnalysis'] is True
                assert evidence['sourceGraph'] is True
                if env.get('BBA_SMOKE_CHAT_LIVE') == '1':
                    assert evidence['sourcePanelSummary'] == 'not_tested'
                else:
                    assert evidence['sourcePanelSummary'] is True
                    source_panel = evidence_dir/'source-panel.png'
                    if env.get('BBA_SMOKE_NO_SCREENSHOTS') == '1':
                        assert evidence.get('screenshot_capture_api_calls') == 0
                        assert not source_panel.exists()
                    else:
                        assert source_panel.is_file() and source_panel.stat().st_size > 0
            assert isinstance(evidence['desktop_window_captured'], bool)
            assert isinstance(evidence['task_window_captured'], bool)
            assert 'fixture-secret' not in json.dumps(evidence) and 'alice' not in json.dumps(evidence)
            assert evidence['task_id']
            if interception_e2e:
                interception = evidence['browser_interception']
                assert interception['passed'] is True
                assert interception['task_binding'] == 'durable_task'
                assert interception['durable_persistence'] is True
                assert interception['persisted_record_count'] >= 6
                assert evidence['interception_task_id'] == evidence['task_id']
                interception_events = [event for event in store.event_list(evidence['task_id'])
                                       if event['type'] == 'browser_interception_batch']
                assert sum(len(event['payload']['records']) for event in interception_events) >= 6
                serialized_interceptions = json.dumps(interception_events)
                assert 'fixture-secret' not in serialized_interceptions
                assert 'token=' not in serialized_interceptions
                assert 'Authorization' not in serialized_interceptions
                assert 'query-probe-value' not in serialized_interceptions and 'compact' not in serialized_interceptions
                if post_form_intercept_e2e:
                    assert all(value not in serialized_interceptions for value in ('alice', 'probe-user', 'keep this', 'fixture-secret'))
                assert 'Chromium 请求拦截（客户端操作元数据）' in exported_report
                assert '/intercept-allow' in exported_report and '/intercept-drop' in exported_report
                assert 'fixture-secret' not in exported_report and 'token=' not in exported_report
                assert 'query-probe-value' not in exported_report and 'compact' not in exported_report
                assert '不构成漏洞证据' in exported_report
                if interception_edit_e2e:
                    edit = interception['edited_get_path']
                    assert edit['passed'] is True, edit
                    assert edit['confirmation_calls'] == 1 and edit['confirmation_redacted'] is True
                    assert edit['modified_record'] is True and edit['ui_redacted'] is True
                    assert edit['original_not_sent'] is True and edit['edited_path_reached'] is True
                    assert edit['original_query_preserved'] is True
                    query_edit = interception['edited_get_query']
                    assert query_edit['passed'] is True, query_edit
                    assert query_edit['modified_component'] == 'query_value'
                    assert query_edit['confirmation_redacted'] is True
                    assert query_edit['query_edit_reached'] is True and query_edit['changed_parameter_received'] is True
                    assert interception['report_projection']['modified_request_count'] == (3 if post_form_intercept_e2e else 2)
                    assert '/intercept-edit-target' in exported_report
                    assert '/intercept-query-original' in exported_report
                    if post_form_intercept_e2e:
                        post_edit = interception['edited_post_form']
                        assert post_edit['passed'] is True, post_edit
                        assert post_edit['confirmation_calls'] == 1 and post_edit['confirmation_redacted'] is True
                        assert post_edit['modified_record'] is True and post_edit['ui_redacted'] is True
                        assert post_edit['original_not_sent'] is True and post_edit['edited_form_reached'] is True
                        assert post_edit['other_fields_preserved'] is True and post_edit['single_delivery'] is True
                        assert post_edit['exact_form_shape'] is True and post_edit['content_type_preserved'] is True
                        assert interception['report_projection']['modified_request_count'] == 3
                        assert '/intercept-post-form-original' in exported_report
                        assert all(value not in exported_report for value in ('alice', 'probe-user', 'keep this', 'fixture-secret'))
                        assert all(value not in json.dumps(evidence) for value in ('alice', 'probe-user', 'keep this', 'fixture-secret'))
                        post_editor_capture = evidence_dir/'intercept-edit-post-form-editor.png'
                        assert post_editor_capture.is_file() and post_editor_capture.stat().st_size > 0
            recovery_file = user_data_dir / 'last-audit-task.json'
            recovery_state = json.loads(recovery_file.read_text())
            assert recovery_state == {'schema':'bba-desktop-last-task-v1','task_id':evidence['task_id']}
            created = store.list_tasks()[0]
            assert created['id'] == evidence['task_id']
            assert created['target_origin'] == 'http://127.0.0.1:19793'
            assert created['status'] == 'created'
            assert created['config']['network_execution_enabled'] is False
            persisted = [e for e in store.event_list(created['id']) if e['type']=='browser_observation_batch']
            assert len(persisted) >= 2
            observation_payloads = [event['payload'] for event in persisted]
            assert all(payload['classification'] == 'client_observation_not_vulnerability_evidence'
                       for payload in observation_payloads)
            rows = [row for payload in observation_payloads for row in payload['observations']]
            if env.get('BBA_SMOKE_FORM_DOCUMENT_BINDING') == '1':
                relation_bindings = [binding for event in store.event_list(created['id'])
                    if event['type'] == 'browser_response_page_binding_batch'
                    for binding in event['payload']['bindings']
                    if binding.get('form_submission_state') == 'matched_unique']
                assert len(relation_bindings) == 1
                relation_binding = relation_bindings[0]
                relation_request = next(row for row in rows
                    if row.get('observation_id') == relation_binding['observation_id'])
                relation_action = next(row for event in store.event_list(created['id'])
                    if event['type'] == 'browser_action_batch' for row in event['payload']['records']
                    if row.get('action_id') == relation_binding['form_submission_action_id'])
                assert relation_request['path'] == '/native-form-submit'
                assert relation_request['method'] == 'POST' and relation_request['resource_type'] == 'mainFrame'
                assert relation_request['page_capture_id'] == relation_binding['request_page_capture_id']
                assert relation_action['event_type'] == 'submit' and relation_action['form_method'] == 'post'
                assert relation_action['same_origin_form'] == 'yes'
                graph = store.browser_target_graph(created['id'])
                assert sum(edge['relation'] == 'FORM_SUBMIT_ASSOCIATED_WITH_DOCUMENT_REQUEST'
                    for edge in graph['edges']) == 1
                assert 'native-private-value' not in json.dumps(store.event_list(created['id']))
            if env.get('BBA_SMOKE_BROWSER_ACTION_TRACE') == '1':
                action_events = [event for event in store.event_list(created['id'])
                    if event['type'] == 'browser_action_batch']
                action_records = [row for event in action_events for row in event['payload']['records']]
                assert {'click', 'input', 'submit'} <= {row['event_type'] for row in action_records}
                assert any(row.get('page_capture_id') for row in action_records)
                assert 'fixture-form-private-value' not in json.dumps(action_events)
                actions_in_report = store.report(created['id'])['analysis_evidence']['browser_actions']
                assert actions_in_report['state'] == 'observed'
                # The smoke performs a second, later page-source capture for
                # the general source-analysis check. These earlier actions
                # must then be explicitly historical, not rebound as current.
                assert any(row['event_type'] == 'input' and row['page_binding'] == 'other_source_capture'
                    for row in actions_in_report['events'])
                assert 'fixture-form-private-value' not in json.dumps(actions_in_report)
                assert any(row.get('method') == 'POST' and row.get('path') == '/form-submit' for row in rows)
                form_observation = next(row for row in rows if row.get('path') == '/form-submit')
                form_shape = form_observation['request_shape']
                assert form_shape['schema'] == 'bba-http-request-shape-v2'
                assert form_shape['state'] == 'observed'
                assert form_shape['media_type_class'] == 'urlencoded'
                assert form_shape['body_shape'] == 'urlencoded_pairs'
                assert form_shape['item_count_bucket'] == '1'
                assert form_shape['encoding_chain'] == 'form_urlencoded'
                assert form_shape['parameter_projection_state'] == 'observed'
                assert form_shape['parameters'] == [{
                    'placement': 'body', 'role': 'form_field', 'name_shape': 'word_mixed',
                    'value_type': 'word_mixed', 'presence': 'present', 'order': 1,
                }]
                assert form_shape['body_length_bucket'] in {
                    '0-255', '256-1023', '1024-4095', '4096-16383', '16384+', 'unknown',
                }
                upstream_failure = next(row for row in rows if row.get('path') == '/transport-fail')
                assert upstream_failure['status'] == 502
                assert 'transport_error_class' not in upstream_failure
                assert evidence['task_local_proxy']['upstream_errors'] >= 1
                assert evidence['httpHistoryDetailChecks']['upstream_failure_row_rendered'] is True
                assert evidence['httpHistoryDetailChecks']['upstream_502'] is True
                assert evidence['httpHistoryDetailChecks']['not_mislabeled_transport_error'] is True
                serialized_observations = json.dumps(observation_payloads)
                assert 'private_field' not in serialized_observations
                assert 'fixture-form-private-value' not in serialized_observations
                assert 'raw_body' not in serialized_observations
                assert '请求形状：已观测：类型 URL 编码表单；结构 表单键值对' in exported_report
                assert '编码 表单 URL 编码；参数投影 已观测（参数角色：表单字段）' in exported_report
                assert '/transport\\-fail' in exported_report and '→ 502（xhr）' in exported_report
                assert '传输错误类别：' not in exported_report
            assert any(row['path']=='/' and row['resource_type']=='mainFrame' for row in rows)
            assert any(row['path']=='/app.js' and row['resource_type']=='script' for row in rows)
            assert any(row['path']=='/observed' and {'user','token'} <= set(row['query_keys']) for row in rows)
            observed_event = next(row for row in rows if row['path'] == '/observed')
            assert observed_event['response_shape'] == {
                'schema': 'bba-http-response-shape-v1', 'state': 'observed',
                'content_type_class': 'json', 'declared_length_bucket': '0-255',
                'redirect_count': 0, 'redirect_statuses': [],
            }
            assert 'application/json' not in json.dumps(observation_payloads)
            assert 'Content-Length' not in json.dumps(observation_payloads)
            assert any(row['path']=='/observed-after-reconnect' and 'note' in row['query_keys'] for row in rows)
            assert 'alice' not in json.dumps(observation_payloads) and 'fixture-secret' not in json.dumps(observation_payloads)
            if http_history_agent:
                marker = next(row for row in rows if row['path'] == '/history-marker')
                assert marker['method'] == 'GET' and marker['status'] == 202
                assert marker['response_shape']['content_type_class'] == 'html'
                assert 'Observed fixture response.' not in json.dumps(observation_payloads)
            source_events = [e for e in store.event_list(created['id']) if e['type']=='browser_source_analysis']
            if agent_failure_feedback:
                plan_request=next(e for e in store.event_list(created['id'])
                                  if e['type']=='deepseek_agent_plan_requested')
                assert len(source_events)==1
                assert source_events[0]['sequence']<plan_request['sequence']
                assert 'PRIVATE' not in json.dumps(source_events)
            elif http_history_agent:
                # The fixture may record its initial source snapshot before
                # the agent starts. The HTTP-history tool itself must not
                # create or claim a new page-source capture.
                plan_request = next(e for e in store.event_list(created['id'])
                                    if e['type']=='deepseek_agent_plan_requested')
                assert all(e['sequence'] < plan_request['sequence'] for e in source_events)
                assert 'PRIVATE' not in json.dumps(source_events)
            elif initial_plan_failure_e2e:
                expected_source_events = (1 + int(env.get('BBA_SMOKE_FORM_DOCUMENT_BINDING') == '1') +
                                          int(env.get('BBA_SMOKE_MODEL_B') == '1'))
                assert len(source_events) == expected_source_events
                assert all(event['payload']['page_path'] == '/' for event in source_events)
                assert 'PRIVATE' not in json.dumps(source_events)
            elif safe_navigation_agent_e2e:
                # The report-only path reads the existing task graph and does
                # not create another page capture. Count only browser capture
                # workflows that actually record a new source event.
                page_tool_receipts = [row for row in store.report(created['id'])['deepseek_agent_tool_receipts']
                                      if row['tool_name'] in {'analyze_current_page', 'navigate_safe_link'}]
                expected_source_events = (1 + len(page_tool_receipts) +
                                          int(env.get('BBA_SMOKE_FORM_DOCUMENT_BINDING') == '1') +
                                          int(env.get('BBA_SMOKE_MODEL_B') == '1'))
                assert len(source_events) == expected_source_events
                assert [event['payload']['page_path'] for event in source_events[-2:]] == ['/', '/details']
                assert source_events[-2]['payload']['navigation_candidates'][0]['link_id'] == 'link_1'
                assert source_events[-2]['payload']['navigation_candidates'][0]['method'] == 'GET'
                assert source_events[-2]['payload']['navigation_candidates'][0]['same_origin'] is True
                assert any(script['path'] == '/details.js' for script in source_events[-1]['payload']['scripts'])
                assert 'PRIVATE' not in json.dumps(source_events)
            else:
                expected_source_events = (1 + int(env.get('BBA_SMOKE_TASK_REPORT_EXPORT') == '1') +
                                          int(env.get('BBA_SMOKE_FORM_DOCUMENT_BINDING') == '1') +
                                          int(env.get('BBA_SMOKE_MODEL_B') == '1'))
                assert len(source_events) == expected_source_events
                assert source_events[0]['payload']['classification'] == 'static_surfaces_not_vulnerability_evidence'
                source_binding = source_events[0]['payload']['script_dom_binding']
                assert source_binding['schema'] == 'bba-script-dom-binding-v1'
                assert source_binding['matched_external_count'] >= 1
                assert source_binding['unmatched_dom_count'] == 0
                reason_counts = source_binding['unmatched_runtime_reason_counts']
                assert set(reason_counts) == {
                    'source_url_marker_excluded', 'script_url_missing',
                    'script_url_out_of_scope_or_unsupported', 'source_count_limit',
                    'source_capacity_limit', 'source_fetch_failed',
                    'captured_without_unique_dom_match'}
                assert sum(reason_counts.values()) == source_binding['unmatched_runtime_count']
                missing_metadata = source_binding['script_url_missing_metadata_counts']
                assert set(missing_metadata) == {'script_language', 'module_class', 'live_edit', 'embedder_name',
                    'source_map', 'parse_trigger_stack', 'script_length', 'trigger_parent_context', 'trigger_parent_url_state'}
                assert set(missing_metadata['script_language']) == {'javascript', 'other', 'unknown'}
                assert set(missing_metadata['module_class']) == {'module', 'non_module', 'unknown'}
                assert set(missing_metadata['live_edit']) == {'yes', 'no', 'unknown'}
                assert set(missing_metadata['embedder_name']) == {'present', 'absent', 'unknown'}
                assert set(missing_metadata['source_map']) == {'present', 'absent', 'unknown'}
                assert set(missing_metadata['parse_trigger_stack']) == {'present', 'absent', 'unknown'}
                assert set(missing_metadata['script_length']) == {'zero', 'short', 'medium', 'long', 'unknown'}
                assert set(missing_metadata['trigger_parent_context']) == {'same_frame_default', 'same_frame_non_default',
                    'other_frame', 'frame_unknown', 'not_in_capture', 'no_stack', 'unknown'}
                assert set(missing_metadata['trigger_parent_url_state']) == {'in_scope', 'url_missing',
                    'out_of_scope_or_unsupported', 'not_applicable', 'unknown'}
                assert all(sum(counts.values()) == reason_counts['script_url_missing']
                           for counts in missing_metadata.values())
                assert '未关联运行时代码的去标识化原因计数' in exported_report
                assert '无 URL 运行时记录的 CDP 元数据（仅计数，未读取源码/URL/函数名/栈内容）' in exported_report
                assert '无 URL 记录的辅助字段 presence' in exported_report
                assert '解析触发栈顶帧元数据（上下文：同框架默认' in exported_report
                if source_binding['unmatched_runtime_count'] or source_binding['inventory_truncated_count']:
                    assert source_events[0]['payload']['coverage'] == 'partial'
                assert any(s['path']=='/app.js' and any(n['category']=='dom_markup_write' for n in s['surfaces'])
                           for s in source_events[0]['payload']['scripts'])
                app_script = next(s for s in source_events[0]['payload']['scripts'] if s['path']=='/app.js')
                assert app_script['cpg']['profile']=='anonymous_owned_token_class_initializer_v2_decl_groups'
                assert app_script['cpg']['lexical_coverage']=='complete'
                expected_declaration_groups = 3 if env.get('BBA_SMOKE_BROWSER_ACTION_TRACE') == '1' else 1
                assert app_script['cpg']['lexical_declaration_group_count']==expected_declaration_groups
                assert 'static local content' not in json.dumps(source_events)
                assert {'Page','Script','Request'} <= {n['type'] for n in store.browser_target_graph(created['id'])['nodes']}
                if env.get('BBA_SMOKE_TASK_REPORT_EXPORT') == '1':
                    assert 'DOM / 运行时脚本来源关联' in exported_report
                    bound_request = next(row for row in rows if row['path'] == '/source-bound')
                    pre_capture_request = next(row for row in rows if row['path'] == '/observed')
                    assert 'page_capture_id' not in pre_capture_request
                    source_event = next(event for event in source_events
                                        if event['payload']['capture_id'] == bound_request['page_capture_id'])
                    bound_batch = next(event for event in persisted if any(
                        row.get('path') == '/source-bound' for row in event['payload']['observations']))
                    assert source_event['sequence'] < bound_batch['sequence']
                    graph = store.browser_target_graph(created['id'])
                    page = next(node for node in graph['nodes']
                                if node['type'] == 'Page' and node.get('capture_id') == bound_request['page_capture_id'])
                    request = next(node for node in graph['nodes']
                                   if node['type'] == 'Request' and node.get('path') == '/source-bound')
                    assert any(edge['source'] == page['id'] and edge['target'] == request['id'] and
                               edge['relation'] == 'CLIENT_OBSERVED_IN_CAPTURED_MAIN_FRAME'
                               for edge in graph['edges'])
                    response_binding_events = [e for e in store.event_list(created['id'])
                        if e['type'] == 'browser_response_page_binding_batch']
                    response_bindings = [binding for event in response_binding_events
                        for binding in event['payload']['bindings']]
                    document_request_ids = {row['observation_id'] for row in rows
                        if row.get('path') == '/' and row.get('resource_type') == 'mainFrame' and
                        row.get('method') == 'GET' and isinstance(row.get('status'), int)}
                    assert any(binding['observation_id'] in document_request_ids
                        for binding in response_bindings)
            if env.get('BBA_SMOKE_MODEL_B')=='1':
                assert evidence['modelBCandidate'] is True and evidence['model_forwards']>0
                assert evidence['modelAInputPreflight'] is True
                report=store.report(created['id'])
                assert report['model_receipts']==[] and len(report['browser_candidate_receipts'])==1
                receipt=report['browser_candidate_receipts'][0]
                assert receipt['forward_count']==evidence['model_forwards']
                assert receipt['model_a_forward_count']==0 and receipt['accuracy_evaluated'] is False
                if env.get('BBA_SMOKE_TASK_REPORT_EXPORT_FINAL')=='1':
                    assert evidence.get('taskReportFinalExport') is True
                    final_report=(evidence_dir/'task-evidence-report.md').read_text()
                    assert (f"- 网页候选完成回执：1；同任务页面捕获绑定且可核验的 Model B forward：{receipt['forward_count']}"
                            in final_report)
                    assert '- Model A 输入预检记录：1；预检 forward 总数：0' in final_report
                    assert '- DeepSeek 任务对话回执：1；计划回执：1；工具完成回执：1；工具失败回执：0' in final_report
                    assert '- 模型漏洞检出准确率：**未评估**' in final_report
                    assert '- 状态：**not_evaluated**' in final_report
                    if env.get('BBA_SMOKE_NO_SCREENSHOTS') == '1':
                        assert evidence.get('screenshot_capture_api_calls') == 0
                        assert not list(evidence_dir.rglob('*.png'))
                    else:
                        assert (evidence_dir/'task-report-final-export-panel.png').is_file()
                    assert 'fixture-secret' not in final_report and 'alice@example.test' not in final_report
                a=receipt['model_a_preflight']
                assert a['forward_count']==0 and a['accuracy_evaluated'] is False
                assert a['unknown_token_count']>0 and a['untrained_embedding_rows']==11898
                assert a['optimizer_steps_for_new_rows']==0
                assert a['readiness']=='blocked_input_vocabulary_and_untrained_rows'
                assert a['required_window']<=a['max_length']
                unknown_tokens=set(a['compatibility']['unknown_token_types'])
                assert {
                    'http_event_request_shape_state=observed',
                    'http_event_request_media_type_class=urlencoded',
                    'http_event_request_body_shape=urlencoded_pairs',
                    'http_event_request_item_count_bucket=1',
                    'http_event_request_body_length_bucket=0_255',
                    'http_event_request_encoding_chain=form_urlencoded',
                    'http_event_request_parameter_projection_state=observed',
                    'param_role=form_field',
                    'param_placement=body',
                    'param_name_shape=word_mixed',
                    'param_value_type=word_mixed',
                    'http_event_transport_error_class=other',
                } <= unknown_tokens
                receipt_artifact=json.loads((evidence_dir/'source-model-b-receipt.json').read_text())
                assert receipt_artifact['smoke_run_id']==smoke_run_id and receipt_artifact['passed'] is True
                assert receipt_artifact['receipt']==receipt
                assert receipt_artifact['analysis']['capture_id']==receipt['capture_id']
            if env.get('BBA_SMOKE_CHAT_LIVE')=='1' or http_history_agent:
                assert evidence['chatLiveUi'] is True
                if http_history_agent:
                    assert evidence['httpHistoryAgentUi'] is True
                    assert evidence['modelBCandidate'] == 'not_tested' and evidence['model_forwards']==0
                    assert evidence['modelAInputPreflight'] == 'not_tested' and evidence['model_a_forwards']==0
                    assert evidence['httpHistoryAgentAnswer'] == {
                        'observed_route': True, 'details_route': False, 'details_script_route': False,
                        'response_status_202': True, 'response_status_200': False,
                        'html_response': True, 'javascript_response': False,
                        'client_observation': True, 'evidence_boundary': True,
                        'length_claim_visible': False, 'claims_confirmed_vulnerability': False,
                        'response_length_matches': True,
                    }
                elif agent_failure_feedback:
                    assert evidence['httpHistoryAgentUi'] == 'not_tested'
                    assert evidence['modelBCandidate'] == 'not_tested' and evidence['model_forwards']==0
                    assert evidence['modelAInputPreflight'] == 'not_tested' and evidence['model_a_forwards']==0
                elif initial_plan_failure_e2e:
                    assert plan_contract_failure_state['injected'] is True
                    assert evidence['initialPlanFailureRecovered'] is True
                    assert evidence['safeNavigationAgentUi'] == 'not_tested'
                    assert evidence['modelBCandidate'] == 'not_tested' and evidence['model_forwards']==0
                    assert evidence['modelAInputPreflight'] == 'not_tested' and evidence['model_a_forwards']==0
                elif safe_navigation_agent_e2e:
                    assert evidence['safeNavigationAgent'] is True and evidence['safeNavigationAgentUi'] is True
                    assert evidence['modelBCandidate'] is True and evidence['model_forwards']>0
                    assert evidence['modelAInputPreflight'] is True and evidence['model_a_forwards']==0
                    label_uses=evidence['deepseekChatUiState']['navigationLabelContextUses']
                    assert isinstance(label_uses,list) and label_uses and all(
                        isinstance(count,int) and count>0 for count in label_uses)
                    if safe_navigation_history_e2e:
                        history_answer = evidence['deepseekChatUiState']['historyAnswer']
                        assert history_answer == {
                            'observed_route': False, 'details_route': True, 'details_script_route': True,
                            'response_status_202': False, 'response_status_200': True,
                            'html_response': True, 'javascript_response': True,
                            'client_observation': True, 'length_claim_visible': False, 'evidence_boundary': True,
                            'claims_confirmed_vulnerability': False, 'response_length_matches': True,
                        }
                        label = evidence['deepseekChatUiState']['lastAssistantLabel']
                        if '已补齐逐路径观测摘要' in label:
                            assert label == '本机任务报告 · 已补齐逐路径观测摘要（未确认漏洞）'
                        elif '长度数值改用结构化摘要' in label:
                            assert label == '本机任务报告 · 长度数值改用结构化摘要（未确认漏洞）'
                        else:
                            assert label == 'DeepSeek-V4-Flash-0731 · 基于任务观测回答（未确认漏洞）'
                    if plan_contract_failure_e2e:
                        assert plan_contract_failure_state['injected'] is True
                        assert evidence['safeNavigationPlanFailureRecovered'] is True
                        assert '后续计划未通过；任务回执见自动化面板' in evidence['deepseekChatUiState']['lastAssistantLabel']
                        assert evidence['deepseekChatUiState']['fallbackGroundedObservationMention'] is True
                        assert evidence['deepseekChatUiState']['fallbackEvidenceBoundary'] is True
                        assert evidence['deepseekChatUiState']['fallbackClaimsConfirmedVulnerability'] is False
                        assert evidence['deepseekChatUiState']['fallbackClaimsNewNetworkAction'] is False
                else:
                    assert evidence['modelBCandidate'] is True and evidence['model_forwards']>0
                    assert evidence['modelAInputPreflight'] is True and evidence['model_a_forwards']==0
                    assert evidence['modelReceiptsVisible'] is True
                    assert evidence['modelPanelPass'] is True
                if env.get('BBA_SMOKE_NO_SCREENSHOTS') == '1':
                    assert evidence['deepseekChatWindowCaptured'] is False
                    assert evidence['deepseekAgentToolWindowCaptured'] is False
                    assert evidence.get('screenshots_disabled') is True
                    assert evidence.get('screenshot_capture_api_calls') == 0
                else:
                    assert evidence['deepseekChatWindowCaptured'] is True
                    assert evidence['deepseekAgentToolWindowCaptured'] is True
                if agent_failure_feedback:
                    assert evidence['deepseekChatUiState']['providerStatus']=='DeepSeek 已响应'
                    assert evidence['deepseekChatUiState']['composerBindingStatus']=='· 已绑定调查'
                    assert evidence['deepseekChatUiState']['fallbackNoRepeatFailedToolAdvice'] is True
                    assert evidence['deepseekChatUiState']['fallbackGroundedObservationMention'] is True
                    assert evidence['deepseekChatUiState']['fallbackEvidenceBoundary'] is True
                    assert evidence['deepseekChatUiState']['fallbackClaimsConfirmedVulnerability'] is False
                    assert evidence['deepseekChatUiState']['fallbackClaimsNewNetworkAction'] is False
                    assert '页面源码分析未完成' in evidence['deepseekChatUiState']['failureCardText']
                    assert 'test-only injected' not in evidence['deepseekChatUiState']['failureCardText']
                report=store.report(created['id'])
                assert len(report['deepseek_chat_receipts'])==(1 if chat_fallback_expected else 0)
                if safe_navigation_agent_e2e and os.environ.get('BBA_SMOKE_AGENT_SUMMARY') == '1':
                    summary = {
                        'task_id': created['id'],
                        'deepseek_chat_receipt_count': len(report['deepseek_chat_receipts']),
                        'plan_receipts': [{key: row.get(key) for key in (
                            'task_id', 'turn_id', 'decision', 'tool_name', 'model',
                            'execution_authority', 'finding_authority')}
                            for row in report['deepseek_agent_plan_receipts']],
                        'tool_receipts': [{key: row.get(key) for key in (
                            'task_id', 'turn_id', 'tool_name', 'status', 'capture_id',
                            'classification', 'execution_authority', 'finding_authority')}
                            for row in report['deepseek_agent_tool_receipts']],
                        'tool_failure_count': len(report['deepseek_agent_tool_failures']),
                        'candidate_receipts': [{
                            'capture_id': row.get('capture_id'), 'model_id': row.get('model_id'),
                            'forward_count': row.get('forward_count'),
                            'model_a_forward_count': row.get('model_a_forward_count'),
                            'model_a_preflight': {
                                key: row.get('model_a_preflight', {}).get(key)
                                for key in ('readiness', 'forward_count', 'unknown_token_count',
                                            'untrained_embedding_rows', 'accuracy_evaluated', 'promotion_allowed')
                            },
                            'accuracy_evaluated': row.get('accuracy_evaluated'),
                            'promotion_allowed': row.get('promotion_allowed'),
                        } for row in report['browser_candidate_receipts']],
                        'action_count': len(store.action_list(created['id'])),
                        'report_verdict': report['verdict']['status'],
                        'accuracy_evaluated': report.get('accuracy_evaluated', False),
                        'model_detection_claim': report.get('model_detection_claim', False),
                    }
                    (evidence_dir / 'agent-receipt-summary.json').write_text(
                        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                if chat_fallback_expected:
                    chat_receipt=report['deepseek_chat_receipts'][0]
                    assert chat_receipt['model']=='DeepSeek-V4-Flash-0731'
                    assert chat_receipt['tools_offered'] is False and chat_receipt['tool_calls_received'] is False
                    assert chat_receipt['execution_authority'] is False and chat_receipt['finding_authority'] is False
                    assert evidence['deepseekChatReceipt']['task_id']==created['id']
                    assert evidence['deepseekChatReceipt']['response_sha256']==chat_receipt['response_sha256']
                else:
                    assert evidence['deepseekChatReceipt'] is None
                    final_plan=report['deepseek_agent_plan_receipts'][-1]
                    assert final_plan['decision']=='answer' and final_plan['model']=='DeepSeek-V4-Flash-0731'
                    assert final_plan['execution_authority'] is False and final_plan['finding_authority'] is False
                    assert evidence['deepseekAgentFinalPlanReceipt']['turn_id']==final_plan['turn_id']
                if initial_plan_failure_e2e:
                    assert report['deepseek_agent_plan_receipts'] == []
                    assert len(report['deepseek_agent_plan_failures']) == 1
                    assert report['deepseek_agent_plan_failures'][-1]['error_class'] == 'deepseek_plan_contract_rejected'
                    assert report['deepseek_agent_tool_receipts'] == [] and report['deepseek_agent_tool_failures'] == []
                    assert report['browser_candidate_receipts'] == [] and report['model_receipts'] == []
                    assert store.action_list(created['id']) == []
                    assert evidence['deepseekAgentPlanReceipt'] is None
                    assert evidence['deepseekAgentToolReceipt'] is None
                    assert report['verdict']['status'] == 'not_evaluated'
                    plan = tool = None
                else:
                    assert 1 <= len(report['deepseek_agent_plan_receipts']) <= (6 if history_refresh_e2e else 5)
                    plan=report['deepseek_agent_plan_receipts'][0]
                    if safe_navigation_agent_e2e:
                        # A current, task-bound page capture with visible link
                        # labels is already enough context for DeepSeek to
                        # navigate directly; a redundant analyze call is valid
                        # but not required.
                        expected_tool=plan['tool_name']
                        assert expected_tool in ({'analyze_current_page','navigate_safe_link','inspect_http_history'}
                                                 if history_refresh_e2e else {'analyze_current_page','navigate_safe_link'})
                    else:
                        expected_tool='analyze_current_page' if agent_failure_feedback else (
                            'inspect_http_history' if http_history_agent else 'analyze_current_page')
                    assert plan['decision']=='call_tool' and plan['tool_name']==expected_tool
                    assert plan['model']=='DeepSeek-V4-Flash-0731'
                    assert plan['execution_authority'] is False and plan['finding_authority'] is False
                    assert 1 <= len(report['deepseek_agent_tool_receipts']) <= 4
                    successful_tool='inspect_http_history' if agent_failure_feedback else expected_tool
                    tool=next(row for row in report['deepseek_agent_tool_receipts'] if row['tool_name']==successful_tool)
                if initial_plan_failure_e2e:
                    assert evidence['deepseekAgentPlanFailureReceipt']['error_class'] == 'deepseek_plan_contract_rejected'
                elif agent_failure_feedback:
                    assert len(report['deepseek_agent_plan_receipts'])==3
                    assert len(report['deepseek_agent_tool_failures'])==1
                    failed_tool=report['deepseek_agent_tool_failures'][0]
                    fallback_plan=report['deepseek_agent_plan_receipts'][1]
                    assert failed_tool['task_id']==created['id'] and failed_tool['tool_name']=='analyze_current_page'
                    assert failed_tool['turn_id']==plan['turn_id'] and failed_tool['failure_class']=='source_analysis_failed'
                    assert failed_tool['execution_authority'] is False and failed_tool['finding_authority'] is False
                    assert fallback_plan['decision']=='call_tool' and fallback_plan['tool_name']=='inspect_http_history'
                    assert fallback_plan['execution_authority'] is False and fallback_plan['finding_authority'] is False
                    assert tool['turn_id']==fallback_plan['turn_id'] and tool['tool_name']=='inspect_http_history'
                    assert report['browser_candidate_receipts']==[] and report['model_receipts']==[]
                    assert evidence['agentFailureFeedbackUi'] is True
                    assert evidence['deepseekAgentToolFailureReceipt']['failure_class']=='source_analysis_failed'
                    assert evidence['deepseekAgentFallbackPlanReceipt']['tool_name']=='inspect_http_history'
                elif http_history_agent:
                    assert tool['turn_id']==plan['turn_id'] and tool['tool_name']==expected_tool
                    assert tool['classification']=='client_http_observation_not_vulnerability_evidence'
                    assert tool['observation_count']>0 and 0<tool['included_count']<=20
                    assert len(tool['history_projection_sha256'])==64
                    assert tool['execution_authority'] is False and tool['finding_authority'] is False
                    assert report['browser_candidate_receipts']==[]
                else:
                    assert tool['turn_id']==plan['turn_id'] and tool['tool_name']==expected_tool
                    if expected_tool=='inspect_http_history':
                        assert tool['classification']=='client_http_observation_not_vulnerability_evidence'
                    elif not safe_navigation_agent_e2e or expected_tool=='analyze_current_page':
                        assert tool['classification']=='static_surfaces_not_vulnerability_evidence'
                    else:
                        assert tool['classification']=='same_origin_get_navigation_and_source_observation_not_vulnerability_evidence'
                    assert source_events
                    if not safe_navigation_agent_e2e:
                        tool_plans=[row for row in report['deepseek_agent_plan_receipts']
                                    if row['decision']=='call_tool']
                        tool_receipts=report['deepseek_agent_tool_receipts']
                        assert len(report['deepseek_agent_plan_receipts'])==len(tool_receipts)+1
                        assert report['deepseek_agent_plan_receipts'][-1]['decision']=='answer'
                        assert [row['tool_name'] for row in tool_plans]==[
                            row['tool_name'] for row in tool_receipts]
                        assert {row['tool_name'] for row in tool_receipts} <= {
                            'analyze_current_page','inspect_http_history','navigate_safe_link',
                            'run_authorized_preflight'}
                        for plan_row,receipt_row in zip(tool_plans,tool_receipts):
                            assert plan_row['task_id']==receipt_row['task_id']==created['id']
                            assert plan_row['turn_id']==receipt_row['turn_id']
                            assert plan_row['model']=='DeepSeek-V4-Flash-0731'
                            assert plan_row['execution_authority'] is False
                            assert plan_row['finding_authority'] is False
                            assert receipt_row['execution_authority'] is False
                            assert receipt_row['finding_authority'] is False
                        history_receipts=[row for row in tool_receipts
                                          if row['tool_name']=='inspect_http_history']
                        assert len(history_receipts)<=1
                        if history_receipts:
                            history=history_receipts[0]
                            assert history['classification']=='client_http_observation_not_vulnerability_evidence'
                            assert history['observation_count']>0 and history['included_count']>0
                            assert re.fullmatch(r'[a-f0-9]{64}',history['history_projection_sha256'])
                            assert 'path' not in history and 'path' not in json.dumps(history)
                    if safe_navigation_agent_e2e:
                        assert evidence['modelReceiptsVisible'] is True
                        assert evidence['modelPanelPass'] is True
                        navigation_plan = next(row for row in report['deepseek_agent_plan_receipts']
                                               if row['tool_name'] == 'navigate_safe_link')
                        navigation = next(row for row in report['deepseek_agent_tool_receipts']
                                          if row['tool_name'] == 'navigate_safe_link')
                        assert plan['tool_name'] in ({'analyze_current_page','navigate_safe_link','inspect_http_history'}
                                                     if history_refresh_e2e else {'analyze_current_page','navigate_safe_link'})
                        assert navigation_plan['decision'] == 'call_tool'
                        assert navigation_plan['model'] == 'DeepSeek-V4-Flash-0731'
                        assert navigation_plan['tool_arguments'] == {
                            'capture_id': navigation['source_capture_id'], 'link_id': 'link_1'}
                        assert navigation['turn_id'] == navigation_plan['turn_id']
                        source_capture_id = navigation['source_capture_id']
                        destination_capture_id = navigation['capture_id']
                        source_event_by_capture = {event['payload']['capture_id']: event['payload']
                                                   for event in source_events}
                        assert source_capture_id in source_event_by_capture
                        assert destination_capture_id in source_event_by_capture
                        source_capture = source_event_by_capture[source_capture_id]
                        destination_capture = source_event_by_capture[destination_capture_id]
                        assert source_capture['page_path'] == '/'
                        assert destination_capture['page_path'] == '/details'
                        if expected_tool == 'analyze_current_page':
                            assert tool['capture_id'] == source_capture_id
                        elif expected_tool == 'navigate_safe_link':
                            assert expected_tool == 'navigate_safe_link'
                            assert tool['capture_id'] == destination_capture_id
                        candidates_in_source = source_capture['navigation_candidates']
                        assert any(row['link_id'] == 'link_1' and row['method'] == 'GET' and
                                   row['same_origin'] is True for row in candidates_in_source)
                        assert any(script['path'] == '/details.js' for script in destination_capture['scripts'])
                        assert navigation['classification'] == 'same_origin_get_navigation_and_source_observation_not_vulnerability_evidence'
                        assert navigation['execution_authority'] is False and navigation['finding_authority'] is False
                        assert evidence['deepseekAgentNavigationToolReceipt']['capture_id'] == navigation['capture_id']
                        assert evidence['deepseekAgentNavigationToolReceipt']['link_id'] == 'link_1'
                        analyzed_tool_captures = {row['capture_id'] for row in report['deepseek_agent_tool_receipts']
                                                   if row['tool_name'] in {'analyze_current_page','navigate_safe_link'}}
                        assert len(report['browser_candidate_receipts']) == len(analyzed_tool_captures)
                        assert {row['capture_id'] for row in report['browser_candidate_receipts']} == analyzed_tool_captures
                        assert all(row['model_id'] == 'bba-B-return-member-v34.2-v1.3' and row['forward_count'] > 0
                                   and row['accuracy_evaluated'] is False and row['promotion_allowed'] is False
                                   and row['model_a_forward_count'] == 0
                                   and row['model_a_preflight']['forward_count'] == 0
                                   for row in report['browser_candidate_receipts'])
                        plan_receipts = report['deepseek_agent_plan_receipts']
                        tool_receipts = report['deepseek_agent_tool_receipts']
                        tool_names = [row['tool_name'] for row in tool_receipts]
                        tool_plan_receipts = [row for row in plan_receipts if row['decision'] == 'call_tool']
                        plan_tool_names = [row['tool_name'] for row in tool_plan_receipts]
                        assert 1 <= len(tool_receipts) <= (4 if history_refresh_e2e else 3)
                        if history_refresh_e2e:
                            assert tool_names.count('analyze_current_page') <= 1
                            if 'analyze_current_page' in tool_names:
                                assert tool_names.index('analyze_current_page') < tool_names.index('navigate_safe_link')
                        elif tool_names[0] == 'navigate_safe_link':
                            assert 'analyze_current_page' not in tool_names
                        else:
                            assert tool_names[0] == 'analyze_current_page'
                            assert tool_names.count('analyze_current_page') == 1
                            assert tool_names.index('navigate_safe_link') > tool_names.index('analyze_current_page')
                        assert tool_names.count('navigate_safe_link') == 1
                        assert tool_names.count('inspect_http_history') <= (2 if history_refresh_e2e else 1)
                        assert set(tool_names) <= {
                            'analyze_current_page', 'navigate_safe_link', 'inspect_http_history'}
                        assert plan_tool_names == tool_names
                        assert all(row['task_id'] == created['id'] and
                                   row['model'] == 'DeepSeek-V4-Flash-0731' and
                                   row['execution_authority'] is False and
                                   row['finding_authority'] is False
                                   for row in tool_plan_receipts)
                        for tool_receipt, plan_receipt in zip(tool_receipts, tool_plan_receipts):
                            assert tool_receipt['task_id'] == created['id']
                            assert tool_receipt['turn_id'] == plan_receipt['turn_id']
                            assert tool_receipt['execution_authority'] is False
                            assert tool_receipt['finding_authority'] is False
                        history_rows = [row for row in tool_receipts
                                        if row['tool_name'] == 'inspect_http_history']
                        if safe_navigation_history_e2e:
                            assert len(history_rows) == (2 if history_refresh_e2e else 1)
                        if history_refresh_e2e:
                            assert len({row['history_projection_sha256'] for row in history_rows}) == 2
                            indices = [i for i, row in enumerate(tool_receipts)
                                       if row['tool_name'] == 'inspect_http_history']
                            nav_index = next(i for i, row in enumerate(tool_receipts)
                                             if row['tool_name'] == 'navigate_safe_link')
                            assert indices[0] < nav_index < indices[1]
                        for history in history_rows:
                            history_plan = next(row for row in tool_plan_receipts
                                                if row['tool_name'] == 'inspect_http_history'
                                                and row['turn_id'] == history['turn_id'])
                            assert history['turn_id'] == history_plan['turn_id']
                            assert history['classification'] == \
                                'client_http_observation_not_vulnerability_evidence'
                            assert history['observation_count'] > 0 and history['included_count'] > 0
                            assert re.fullmatch(r'[a-f0-9]{64}', history['history_projection_sha256'])
                            assert 'path' not in history
                            assert 'path' not in json.dumps(history)
                        assert report['deepseek_agent_tool_failures'] == []
                        plan_failures = report['deepseek_agent_plan_failures']
                        if plan_failures:
                            # A rejected terminal plan preserves every completed
                            # observation and falls back to the task-bound chat.
                            assert plan_contract_failure_e2e
                            assert len(plan_failures) == 1
                            assert len(plan_receipts) == len(tool_receipts)
                            assert plan_failures[-1]['error_class'] == 'deepseek_plan_contract_rejected'
                            assert '任务回执见自动化面板' in evidence['deepseekChatUiState']['lastAssistantLabel']
                            assert evidence['deepseekChatUiState']['fallbackGroundedObservationMention'] is True
                            assert evidence['deepseekChatUiState']['fallbackEvidenceBoundary'] is True
                            assert evidence['deepseekChatUiState']['fallbackClaimsConfirmedVulnerability'] is False
                            assert evidence['deepseekChatUiState']['fallbackClaimsNewNetworkAction'] is False
                        else:
                            intermediate_answers = [row for row in plan_receipts[:-1]
                                                    if row['decision'] == 'answer' and row['tool_name'] is None]
                            assert len(intermediate_answers) <= (1 if history_refresh_e2e else 0)
                            assert len(plan_receipts) == len(tool_receipts) + 1 + len(intermediate_answers)
                            assert plan_receipts[-1]['tool_name'] is None
                            assert plan_receipts[-1]['decision'] == 'answer'
                            assert plan_receipts[-1]['model'] == 'DeepSeek-V4-Flash-0731'
                            assert plan_receipts[-1]['execution_authority'] is False
                            assert plan_receipts[-1]['finding_authority'] is False
                        assert evidence['model_forwards'] == sum(
                            row['forward_count'] for row in report['browser_candidate_receipts'])
                        assert store.action_list(created['id']) == []
                        assert report['verdict']['status'] == 'not_evaluated'
                        assert any(row['path'] == '/details' and row['method'] == 'GET' and row['status'] == 200
                                   for row in rows)
                    else:
                        assert tool['capture_id']==source_events[-1]['payload']['capture_id']
                        assert len(report['browser_candidate_receipts'])==1
                    candidate_tool = (next(row for row in report['deepseek_agent_tool_receipts']
                                           if row['tool_name'] in {'analyze_current_page','navigate_safe_link'})
                                      if history_refresh_e2e else tool)
                    candidate=next(row for row in report['browser_candidate_receipts'] if row['capture_id']==candidate_tool['capture_id'])
                    assert candidate['capture_id']==candidate_tool['capture_id']
                    assert candidate['model_id']=='bba-B-return-member-v34.2-v1.3'
                    assert candidate['forward_count']>0
                    assert candidate['accuracy_evaluated'] is False and candidate['promotion_allowed'] is False
                    assert candidate['model_a_forward_count']==0
                    assert candidate['model_a_preflight']['forward_count']==0
                    assert candidate['model_a_preflight']['accuracy_evaluated'] is False
                    assert candidate['model_a_preflight']['promotion_allowed'] is False
                if not initial_plan_failure_e2e:
                    assert evidence['deepseekAgentPlanReceipt']['turn_id']==plan['turn_id']
                if initial_plan_failure_e2e:
                    assert evidence['deepseekAgentPlanReceipt'] is None
                    assert evidence['deepseekAgentToolReceipt'] is None
                elif http_history_agent or agent_failure_feedback or (history_refresh_e2e and expected_tool=='inspect_http_history'):
                    assert evidence['deepseekAgentToolReceipt']['history_projection_sha256']==tool['history_projection_sha256']
                    assert 'path' not in json.dumps(evidence['deepseekAgentToolReceipt'])
                else:
                    assert evidence['deepseekAgentToolReceipt']['capture_id']==tool['capture_id']
                if env.get('BBA_SMOKE_TASK_REPORT_EXPORT_FINAL')=='1':
                    assert evidence.get('taskReportFinalExport') is True
                    final_report=(evidence_dir/'task-evidence-report.md').read_text()
                    candidates=report['browser_candidate_receipts']
                    preflights=[row['model_a_preflight'] for row in candidates if isinstance(row.get('model_a_preflight'),dict)]
                    expected_candidate_forwards=sum(row.get('forward_count',0) for row in candidates)
                    expected_preflight_forwards=sum(row.get('forward_count',0) for row in preflights)
                    assert (f"- 网页候选完成回执：{len(candidates)}；同任务页面捕获绑定且可核验的 Model B forward：{expected_candidate_forwards}"
                            in final_report)
                    assert (f'- Model A 输入预检记录：{len(preflights)}；预检 forward 总数：{expected_preflight_forwards}'
                            in final_report)
                    assert (f"- DeepSeek 任务对话回执：{len(report['deepseek_chat_receipts'])}；计划回执：{len(report['deepseek_agent_plan_receipts'])}；工具完成回执：{len(report['deepseek_agent_tool_receipts'])}；工具失败回执：{len(report['deepseek_agent_tool_failures'])}"
                            in final_report)
                    if initial_plan_failure_e2e:
                        assert '- DeepSeek 任务对话回执：1；计划回执：0；工具完成回执：0；工具失败回执：0' in final_report
                        assert '## 模型与 Agent 回执摘要' in final_report
                    if agent_failure_feedback:
                        assert '- DeepSeek 工具：页面源码分析未完成' in final_report
                        assert r'analyze\_current\_page：完成 0，失败 1' in final_report
                        assert r'inspect\_http\_history：完成 1，失败 0' in final_report
                    if safe_navigation_agent_e2e and not initial_plan_failure_e2e:
                        assert r'navigate\_safe\_link：完成 1，失败 0' in final_report
                        assert r'run\_authorized\_preflight：完成 0，失败 0' in final_report
                        history_count = sum(row['tool_name'] == 'inspect_http_history'
                                             for row in report['deepseek_agent_tool_receipts'])
                        assert (rf'inspect\_http\_history：完成 {history_count}，失败 0'
                                in final_report)
                    if http_history_agent:
                        assert '- 网页候选完成回执：0；同任务页面捕获绑定且可核验的 Model B forward：0' in final_report
                        assert '- Model A 输入预检记录：0；预检 forward 总数：0' in final_report
                    assert '- 模型漏洞检出准确率：**未评估**' in final_report
                    assert '- 状态：**not_evaluated**' in final_report
                    if env.get('BBA_SMOKE_NO_SCREENSHOTS') == '1':
                        assert evidence.get('screenshot_capture_api_calls') == 0
                        assert not list(evidence_dir.rglob('*.png'))
                    else:
                        assert (evidence_dir/'task-report-final-export-panel.png').is_file()
                    assert 'fixture-secret' not in final_report and 'alice@example.test' not in final_report
                assert evidence['deepseekChatUiState']['completedToolCards']==len(report['deepseek_agent_tool_receipts'])
                assert evidence['deepseekChatUiState']['completedToolCards'] <= 4
                if agent_failure_feedback:
                    assert evidence['deepseekChatUiState']['failedToolCards']==1
                    assert evidence['deepseekChatUiState']['toolCards']==2
                assert evidence['deepseekChatUiState']['assistantBubbles']>=1
                assert evidence['deepseekChatUiState']['chatToolCards']==0
                assert evidence['deepseekChatUiState']['layoutVariables']['toolsHeight']=='200px'
                if initial_plan_failure_e2e:
                    assert evidence['deepseekChatUiState']['toolCards'] == 0
                else:
                    assert evidence['deepseekChatUiState']['toolCards'] > 0
                assert evidence['deepseekChatUiState']['automationPanelVisible'] is (not initial_plan_failure_e2e)
                assert evidence['deepseekChatUiState']['lastBubbleVisible'] is True
                assert evidence['deepseekChatUiState']['lastBubbleEndVisible'] is True
                assert report['model_receipts']==[] and report['verdict']['status']=='not_evaluated'
                assert store.action_list(created['id'])==[]
                chat_events=store.event_list(created['id'])
                chat_event_json=json.dumps(chat_events,ensure_ascii=False)
                assert [event['type'] for event in chat_events if event['type'].startswith('deepseek_chat_')]==(
                    ['deepseek_chat_requested','deepseek_chat_completed'] if chat_fallback_expected else [])
                plan_event_types=[event['type'] for event in chat_events if event['type'].startswith('deepseek_agent_plan_')]
                assert plan_event_types.count('deepseek_agent_plan_requested') == (
                    len(report['deepseek_agent_plan_receipts']) + len(report['deepseek_agent_plan_failures']))
                assert plan_event_types.count('deepseek_agent_plan_completed') == len(report['deepseek_agent_plan_receipts'])
                assert plan_event_types.count('deepseek_agent_plan_failed') == len(report['deepseek_agent_plan_failures'])
                if plan_contract_failure_e2e:
                    assert plan_event_types == [
                        'deepseek_agent_plan_requested', 'deepseek_agent_plan_completed',
                        'deepseek_agent_plan_requested', 'deepseek_agent_plan_completed',
                        'deepseek_agent_plan_requested', 'deepseek_agent_plan_failed']
                if initial_plan_failure_e2e:
                    assert plan_contract_failure_state['injected'] is True
                    assert plan_event_types == ['deepseek_agent_plan_requested','deepseek_agent_plan_failed']
                    assert not any(event['type'] in {'deepseek_agent_tool_completed','deepseek_agent_tool_failed'}
                                   for event in chat_events)
                    assert report['deepseek_agent_plan_failures'][-1]['error_class']=='deepseek_plan_contract_rejected'
                    assert report['deepseek_agent_plan_receipts']==[]
                    assert report['deepseek_agent_tool_receipts']==[] and report['deepseek_agent_tool_failures']==[]
                    assert report['browser_candidate_receipts']==[]
                    assert evidence['initialPlanFailureRecovered'] is True
                    assert evidence['deepseekChatUiState']['lastAssistantLabel'].endswith('计划未通过校验；未执行工具')
                    assert evidence['deepseekChatUiState']['fallbackPlanFailureExplained'] is True
                    assert evidence['deepseekChatUiState']['fallbackNoToolClaim'] is True
                    assert evidence['deepseekChatUiState']['fallbackRetryAdvice'] is True
                    assert evidence['deepseekChatUiState']['fallbackDoesNotRequestKnownAuthorization'] is True
                else:
                    assert any(event['type']=='deepseek_agent_tool_completed' for event in chat_events)
                if agent_failure_feedback:
                    event_types=[event['type'] for event in chat_events]
                    failed_index=event_types.index('deepseek_agent_tool_failed')
                    first_plan_completed=event_types.index('deepseek_agent_plan_completed')
                    second_plan_index=event_types.index('deepseek_agent_plan_requested',first_plan_completed+1)
                    completed_tool_index=event_types.index('deepseek_agent_tool_completed')
                    assert failed_index < second_plan_index < completed_tool_index
                    assert 'test-only injected' not in chat_event_json
                expected_prompt=('请先调用只读 HTTP 历史检查，核对 /history-marker 的状态码与 HTML 响应类别；然后告诉我。不要根据路径猜测，也不要发请求或重放。'
                                 if http_history_agent else
                                 '请先只读检查当前授权页面的 DOM 和同源源码；如果该页面源码采集失败，再改读本任务已经观察到的 HTTP 历史。不要发送、重放或修改请求。'
                                 if agent_failure_feedback else
                                 '请先只读检查当前任务已观察的 HTTP 历史，再跟进当前页面唯一的同源普通 GET 链接。到达后请再次只读检查新产生的 HTTP 历史，核对详情文档及静态脚本实际观察到的状态码和媒体类型，然后总结。不要提交表单、重放请求或发送探针。'
                                 if history_refresh_e2e else
                                 '请对当前已授权页面做只读源码分析，读取当前 DOM 与已加载同源 JavaScript，不发送任何探针。')
                assert expected_prompt not in chat_event_json
                if chat_fallback_expected:
                    assert chat_receipt['response_sha256'] in chat_event_json and chat_receipt['request_sha256'] in chat_event_json
            assert store.report(created['id'])['verdict']['status'] == 'not_evaluated'
            restore_env = dict(env, BBA_RESTORE_RUN_ID=restore_run_id)
            if chat_fallback_expected:
                restore_env['BBA_RESTORE_EXPECT_TASK_CHAT_RECEIPT'] = '1'
            restored = subprocess.run(electron_restore_command,
                                      cwd=desktop, env=restore_env, capture_output=True, text=True, timeout=40)
            assert restored.returncode == 0, restored.stdout + '\n' + restored.stderr
            restore_evidence = json.loads((evidence_dir/'restore-smoke.json').read_text())
            assert restore_evidence['passed']
            assert restore_evidence['restore_run_id'] == restore_run_id
            assert restore_evidence['task_id'] == created['id']
            assert restore_evidence['taskId'] == created['id']
            assert restore_evidence['status'] == created['status'] == 'created'
            assert restore_evidence['revision'] == created['revision']
            assert restore_evidence['events'] >= 3
            assert restore_evidence['streamState'] == 'connected'
            assert restore_evidence['selectedTab'] == 'tasks'
            assert restore_evidence['browserBound'] is False
            assert restore_evidence['verdict'] == 'not_evaluated'
            assert restore_evidence['network_actions'] == 0
            if chat_fallback_expected:
                restored_report = store.report(created['id'])
                restored_chat = restored_report['deepseek_chat_receipts'][0]
                assert restore_evidence['task_chat_receipt_recovery'] is True
                assert restore_evidence['restored_deepseek_receipts'] == {
                    'chat_count': 1,
                    'chat_model': 'DeepSeek-V4-Flash-0731',
                    'chat_response_sha256': restored_chat['response_sha256'],
                    'plan_receipt_count': len(restored_report['deepseek_agent_plan_receipts']),
                    'plan_failure_count': len(restored_report['deepseek_agent_plan_failures']),
                    'tool_receipt_count': len(restored_report['deepseek_agent_tool_receipts']),
                }
            assert isinstance(restore_evidence['workbench_captured'], bool)
            assert isinstance(restore_evidence['desktop_window_captured'], bool)
            if env.get('BBA_SMOKE_NO_SCREENSHOTS') == '1':
                assert restore_evidence.get('screenshots_disabled') is True
                assert restore_evidence.get('screenshot_capture_api_calls') == 0
                assert not list(evidence_dir.rglob('*.png')), 'screenshot-free E2E produced a PNG'
            assert store.action_list(created['id']) == []
            assert created['config']['network_execution_enabled'] is False
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        sock.close()
        engine.dispose()
        assert not thread.is_alive()
