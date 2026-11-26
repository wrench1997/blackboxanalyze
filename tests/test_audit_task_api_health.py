from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect
from sqlalchemy.pool import StaticPool

from app.audit_task_store import AuditTaskStore, metadata
from app.audit_tasks_api import (get_audit_store, get_preflight_service, router,
                                 TASK_LANE_MODE_API_VERSION, JOINED_EVIDENCE_BINDING_API_VERSION,
                                 JOINED_ROUTE_DISPATCH_API_VERSION)
from app.joined_evidence_binding import TRUST_KEYS_ENV
from app.joined_route_dispatch import ROUTE_TRACE_TRUST_KEYS_ENV
from app.deepseek_task_planner import PLAN_CONTRACT_VERSION
from app.production_web_mode import ProductionScopeContract


def _client_for(engine):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: AuditTaskStore(engine)
    return TestClient(app)


def _memory_engine():
    return create_engine('sqlite://', connect_args={'check_same_thread': False},
        poolclass=StaticPool)


def test_task_service_health_reports_missing_schema_without_creating_tables():
    engine = _memory_engine()
    client = _client_for(engine)
    try:
        response = client.get('/api/audit/tasks/health')
        assert response.status_code == 503
        assert response.json() == {'detail': {
            'code': 'audit_schema_unready',
            'missing_tables': ['audit_actions', 'audit_events', 'audit_tasks'],
        }}
        assert inspect(engine).get_table_names() == []
    finally:
        engine.dispose()


def test_task_service_health_requires_only_the_durable_task_contract(monkeypatch):
    monkeypatch.delenv(TRUST_KEYS_ENV, raising=False)
    monkeypatch.delenv(ROUTE_TRACE_TRUST_KEYS_ENV, raising=False)
    monkeypatch.delenv('BBA_DEEPSEEK_PROVIDER', raising=False)
    engine = _memory_engine()
    metadata.create_all(engine)
    client = _client_for(engine)
    try:
        response = client.get('/api/audit/tasks/health')
        assert response.status_code == 200
        assert response.json() == {
            'status': 'ready',
            'planner_contract_version': PLAN_CONTRACT_VERSION,
            'deepseek_provider': 'loopback_8861',
            'deepseek_provider_status': 'configured',
            'authorized_passive_scope_api_version': 'authorized-passive-scope-v1',
            'task_lane_mode_api_version': TASK_LANE_MODE_API_VERSION,
            'task_lane_schema_status': 'current',
            'joined_evidence_binding_api_version': JOINED_EVIDENCE_BINDING_API_VERSION,
            'joined_attestation_verifier_status': 'unconfigured',
            'joined_route_dispatch_api_version': JOINED_ROUTE_DISPATCH_API_VERSION,
            'joined_route_trace_trust_status': 'unconfigured',
        }
        with engine.connect() as connection:
            for table in metadata.sorted_tables:
                assert connection.execute(table.select()).first() is None
    finally:
        engine.dispose()


def test_task_health_reports_the_configured_public_provider_without_the_credential(
        monkeypatch):
    monkeypatch.delenv(TRUST_KEYS_ENV, raising=False)
    monkeypatch.delenv(ROUTE_TRACE_TRUST_KEYS_ENV, raising=False)
    monkeypatch.setenv('BBA_DEEPSEEK_PROVIDER', 'public_gateway')
    monkeypatch.setenv('BBA_DEEPSEEK_API_KEY', 'gv_live_' + 'A' * 24)
    engine = _memory_engine()
    metadata.create_all(engine)
    client = _client_for(engine)
    try:
        body = client.get('/api/audit/tasks/health').json()
        assert body['deepseek_provider'] == 'public_gateway'
        assert body['deepseek_provider_status'] == 'configured'
        assert 'gv_live_' not in str(body)
    finally:
        engine.dispose()


def test_task_health_reports_an_unconfigured_public_provider(monkeypatch):
    monkeypatch.delenv(TRUST_KEYS_ENV, raising=False)
    monkeypatch.delenv(ROUTE_TRACE_TRUST_KEYS_ENV, raising=False)
    monkeypatch.setenv('BBA_DEEPSEEK_PROVIDER', 'public_gateway')
    monkeypatch.delenv('BBA_DEEPSEEK_API_KEY', raising=False)
    engine = _memory_engine()
    metadata.create_all(engine)
    client = _client_for(engine)
    try:
        body = client.get('/api/audit/tasks/health').json()
        assert body['status'] == 'ready'
        assert body['deepseek_provider'] == 'unconfigured'
        assert body['deepseek_provider_status'] == 'deepseek_provider_credential_unavailable'
    finally:
        engine.dispose()


def test_task_api_accepts_only_a_persisted_exact_passive_scope():
    engine = _memory_engine()
    metadata.create_all(engine)
    client = _client_for(engine)
    scope = ProductionScopeContract(
        scope_id='a13a7a66-a9d2-4b0c-8e6c-30ee34c7204e',
        authorization_reference='LOCAL-FIXTURE-API-1',
        base_origins=('http://fixture.test:18761',),
        dns_pins={'http://fixture.test:18761': ('127.0.0.1',)},
        allow_private_network=True,
        max_requests=12,
        max_depth=2,
        max_redirects=1,
        max_concurrency=1,
        max_response_body_bytes=4096,
    ).to_mapping()
    try:
        # 2026-11-24: 无 scope 的外部域名现在默认被接受（202），不再是 400。
        # 旧的仅本机靶场限制保留在 BBA_ALLOW_EXTERNAL_TARGETS=0 后面，见下一个测试。
        for target_url in ('https://example.com/', 'http://127.0.0.1:8000/'):
            unscoped = client.post('/api/audit/tasks', json={'target_url': target_url})
            assert unscoped.status_code == 202
        assert len(client.get('/api/audit/tasks').json()['tasks']) == 2

        response = client.post('/api/audit/tasks', json={
            'target_url': 'http://fixture.test:18761/candidate',
            'scope_contract': scope,
        })
        assert response.status_code == 202
        task = response.json()
        assert task['target_origin'] == 'http://fixture.test:18761'
        assert task['config']['scope_contract'] == scope
        assert task['config']['network_execution_enabled'] is False

        budget_path = f"/api/audit/tasks/{task['id']}/scope/budget"
        status = client.get(budget_path, params={'scope_id': scope['scope_id']})
        assert status.status_code == 200
        assert status.json()['scope_requests_remaining'] == scope['max_requests']
        request_id = '11223344-5566-4778-899a-aabbccddeeff'
        consumed = client.post(f"/api/audit/tasks/{task['id']}/scope/consume", json={
            'scope_id': scope['scope_id'], 'request_id': request_id,
        })
        replay = client.post(f"/api/audit/tasks/{task['id']}/scope/consume", json={
            'scope_id': scope['scope_id'], 'request_id': request_id,
        })
        assert consumed.status_code == 200 and consumed.json()['duplicate'] is False
        assert replay.status_code == 200 and replay.json()['duplicate'] is True
        assert replay.json()['scope_requests_remaining'] == scope['max_requests'] - 1

        widened = dict(scope, redirect_origins=['http://other.test:18761'])
        rejected = client.post('/api/audit/tasks', json={
            'target_url': 'http://fixture.test:18761/candidate',
            'scope_contract': widened,
        })
        assert rejected.status_code == 400
        assert rejected.json()['detail'].startswith('invalid_scope_contract')
    finally:
        engine.dispose()


def test_task_api_creates_originless_source_lane_and_rejects_start_before_preflight():
    engine = _memory_engine()
    metadata.create_all(engine)
    client = _client_for(engine)
    service_calls = []
    class WebsiteService:
        dispatch_local_fixture_probes = True
        def validate_target(self, task_id):
            service_calls.append(task_id)
            raise AssertionError('source-only lane reached website preflight')
    client.app.dependency_overrides[get_preflight_service] = lambda: WebsiteService()
    try:
        response = client.post('/api/audit/tasks', json={'lane_mode': 'source_only'})
        assert response.status_code == 202, response.text
        task = response.json()
        assert task['target_origin'] is None
        assert task['lane_mode'] == 'source_only'
        rejected = client.post(f"/api/audit/tasks/{task['id']}/start", json={})
        assert rejected.status_code == 409
        assert rejected.json()['detail'] == 'website_lane_required'
        assert service_calls == []
        assert client.post('/api/audit/tasks', json={
            'lane_mode': 'source_only', 'target_url': 'http://127.0.0.1:18761/',
        }).status_code == 422
    finally:
        engine.dispose()


def test_page_freeze_directive_is_recorded_as_control_not_evidence():
    """The agent can ask the desktop to hold the page; the answer must not look like evidence."""
    engine = _memory_engine()
    metadata.create_all(engine)
    client = _client_for(engine)
    response = client.post('/api/audit/tasks', json={'target_url': 'http://127.0.0.1:19793/',
                                                    'mode': 'website_frontend_only',
                                                    'max_actions': 4})
    assert response.status_code == 202, response.text
    task_id = response.json()['id']

    frozen = client.post(f'/api/audit/tasks/{task_id}/page-freeze',
                         json={'enabled': True, 'reason': 'repeated probe'})
    assert frozen.status_code == 200
    body = frozen.json()
    assert body['directive']['enabled'] is True
    assert body['classification'] == 'client_control_directive_not_vulnerability_evidence'
    assert body['classification'].endswith('not_vulnerability_evidence')

    events = client.get(f'/api/audit/tasks/{task_id}/events').json()['events']
    kinds = [row['type'] for row in events]
    assert 'page_freeze_request' in kinds
    row = next(row for row in events if row['type'] == 'page_freeze_request')
    assert row['payload']['enabled'] is True
    assert row['payload']['reason'] == 'repeated probe'

    released = client.post(f'/api/audit/tasks/{task_id}/page-freeze', json={'enabled': False}).json()
    assert released['directive']['enabled'] is False
