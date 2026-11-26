from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, update
from sqlalchemy.pool import StaticPool

from app.audit_task_store import AuditTaskStore, metadata, tasks
from app.audit_tasks_api import get_audit_store, router


def _setup():
    engine = create_engine('sqlite://', connect_args={'check_same_thread': False},
        poolclass=StaticPool)
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store
    return engine, store, TestClient(app)


def _started_preflight(store):
    task = store.create('http://127.0.0.1:18761')
    return store.control(task['id'], 'start')


def test_recovery_api_fails_expired_preflight_lease_closed():
    engine, store, client = _setup()
    try:
        task = _started_preflight(store)
        store.claim_preflight(task['id'])
        claimed = store.get(task['id'])
        config = dict(claimed['config'])
        config['preflight_worker'] = dict(config['preflight_worker'], expires_at=1)
        with engine.begin() as connection:
            connection.execute(update(tasks).where(tasks.c.id == task['id']).values(config=config))

        response = client.post(f"/api/audit/tasks/{task['id']}/recover-interrupted",
            json={'expected_revision': claimed['revision']})
        assert response.status_code == 200
        assert response.json() == {
            'task_id': task['id'], 'status': 'failed',
            'actions': [], 'automatic_redispatch': False, 'verdict': 'not_evaluated',
        }
        assert store.get(task['id'])['status'] == 'failed'
        assert store.action_list(task['id']) == []
    finally:
        engine.dispose()


def test_recovery_api_waits_for_active_worker_and_revision_conflicts():
    engine, store, client = _setup()
    try:
        task = _started_preflight(store)
        store.claim_preflight(task['id'])
        claimed = store.get(task['id'])
        stale = client.post(f"/api/audit/tasks/{task['id']}/recover-interrupted",
            json={'expected_revision': claimed['revision'] - 1})
        assert stale.status_code == 409
        assert stale.json()['detail'] == 'revision_conflict'

        active = client.post(f"/api/audit/tasks/{task['id']}/recover-interrupted",
            json={'expected_revision': claimed['revision']})
        assert active.status_code == 409
        assert active.json()['detail'] == 'active_preflight_worker_lease'
        assert store.get(task['id'])['status'] == 'preflight'
        assert store.get(task['id'])['revision'] == claimed['revision']
    finally:
        engine.dispose()


def test_recovery_api_rejects_unbounded_or_extra_fields():
    engine, store, client = _setup()
    try:
        task = _started_preflight(store)
        bad_revision = client.post(f"/api/audit/tasks/{task['id']}/recover-interrupted",
            json={'expected_revision': True})
        extra = client.post(f"/api/audit/tasks/{task['id']}/recover-interrupted",
            json={'expected_revision': task['revision'], 'force': True})
        assert bad_revision.status_code == 422
        assert extra.status_code == 422
        assert store.get(task['id'])['status'] == 'preflight'
    finally:
        engine.dispose()
