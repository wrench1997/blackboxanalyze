"""Does an ordinary website task get the cross-script location from a page inspection?

The reviewed active-probe path is gated: it needs a live `LocalFixture` and the evaluator mode
(`audit_tasks_api.py`).  The **passive** path is not gated that way: a user creates a task for a
URL, the app captures the visible page and posts it to `source-analysis`, and the analyser runs.

This test drives that exact public path -- task creation through the API, then a capture built from
the range's real two scripts -- and asserts the analysis carries `library_crossing`.  It proves the
product reaches the location from ordinary input; it does **not** claim active probing works.
"""
import json
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.audit_cve_range_lodash import SCRIPT, VENDORED_LODASH
from app.audit_task_store import AuditTaskStore, metadata
from app.audit_tasks_api import get_audit_store, router
from app.browser_source_analysis import DOM_FIELDS

from pathlib import Path

ORIGIN = 'http://127.0.0.1:19791'
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'passive.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store
    with TestClient(app) as c:
        c.store = store
        yield c


def _capture() -> dict:
    library = (ROOT / VENDORED_LODASH).read_text(encoding='utf-8')
    dom = {field: 0 for field in DOM_FIELDS}
    dom.update({'element_count': 4, 'form_count': 1, 'control_count': 3,
                'script_element_count': 2})
    return {
        'capture_id': str(uuid.uuid4()),
        'origin': ORIGIN,
        'page_path': '/',
        'dom': dom,
        'omitted_script_count': 0,
        'scripts': [
            {'path': '/app.js', 'source': SCRIPT},
            {'path': '/lodash.js', 'source': library},
        ],
    }


def test_a_plain_website_task_can_be_created_for_the_range(client):
    """No scope contract is needed for a supported loopback fixture origin."""
    response = client.post('/api/audit/tasks', json={
        'target_url': ORIGIN, 'mode': 'website_frontend_only', 'max_actions': 4})
    assert response.status_code == 202, response.text
    task = response.json()
    assert task['target_origin'] == ORIGIN
    assert task['status'] == 'created'


def test_page_inspection_records_the_cross_script_location(client):
    created = client.post('/api/audit/tasks', json={
        'target_url': ORIGIN, 'mode': 'website_frontend_only', 'max_actions': 4}).json()
    response = client.post(f"/api/audit/tasks/{created['id']}/source-analysis",
        json=_capture())
    assert response.status_code == 200, response.text
    payload = response.json()

    analysis = payload.get('analysis') or payload
    crossing = analysis.get('library_crossing')
    assert isinstance(crossing, dict), 'the passive analysis produced no cross-script crossing'
    assert crossing['status'] == 'static_library_sink_candidate'
    row = crossing['candidates'][0]
    assert row['callee'] == '_.zipObjectDeep'
    assert row['library_path'] == '/lodash.js'
    assert row['library_function'] == 'baseAssignValue'
    assert row['write'].startswith('object[key]')
    # The location is a location, not a verdict.
    assert 'Object.prototype' in crossing['does_not_prove']


def test_the_same_inspection_yields_no_location_without_a_crossing(client):
    """A page whose script never reaches into another script must stay silent."""
    created = client.post('/api/audit/tasks', json={
        'target_url': ORIGIN, 'mode': 'website_frontend_only', 'max_actions': 4}).json()
    capture = _capture()
    capture['scripts'] = [capture['scripts'][0]]
    response = client.post(f"/api/audit/tasks/{created['id']}/source-analysis", json=capture)
    assert response.status_code == 200, response.text
    analysis = response.json().get('analysis') or response.json()
    assert 'library_crossing' not in analysis
