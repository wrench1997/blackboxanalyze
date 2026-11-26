"""The cross-script location must actually reach the model, and must stay a location.

Two failures are being pinned here:

* the summary silently dropped the analyser's evidence (a vocabulary drift meant the model never
  saw any static candidate at all), so "the product found it" was true only inside the database;
* a location is easy to mistake for a verdict, so the payload has to carry its own limit.
"""
from pathlib import Path
import uuid

from app.audit_cve_range_lodash import SCRIPT, VENDORED_LODASH
from app.browser_source_analysis import DOM_FIELDS, analyze_capture
from app.deepseek_task_chat import _latest_library_crossing_context

ORIGIN = 'http://127.0.0.1:19791'
ROOT = Path(__file__).resolve().parents[1]


def _capture(paths):
    """A raw capture, in the shape the Electron side posts."""
    dom = {field: 0 for field in DOM_FIELDS}
    dom.update({'element_count': 4, 'form_count': 1, 'control_count': 3,
                'script_element_count': len(paths)})
    library = (ROOT / VENDORED_LODASH).read_text(encoding='utf-8')
    sources = {'/app.js': SCRIPT, '/lodash.js': library}
    return {
        'capture_id': str(uuid.uuid4()), 'origin': ORIGIN, 'page_path': '/', 'dom': dom,
        'omitted_script_count': 0,
        'scripts': [{'path': path, 'source': sources[path]} for path in paths],
    }


def _payload(paths):
    """The analysed payload, as it is persisted."""
    return analyze_capture(_capture(paths), ORIGIN)


def _rows(payload):
    return [{'type': 'browser_source_analysis', 'payload': payload}]


def test_the_chain_reaches_the_summary():
    payload = _payload(['/app.js', '/lodash.js'])
    context = _latest_library_crossing_context(_rows(payload), payload['capture_id'])
    assert context['state'] == 'observed'
    row = context['candidates'][0]
    assert row['page_path_shape'] == '/app.js'
    assert row['library_path_shape'] == '/lodash.js'
    assert row['library_function'] == 'baseAssignValue'
    assert row['call_line'] >= 1 and row['library_line'] >= 1


def test_the_payload_carries_its_own_limit():
    payload = _payload(['/app.js', '/lodash.js'])
    context = _latest_library_crossing_context(_rows(payload), payload['capture_id'])
    assert 'Object.prototype' in (context['does_not_prove'] or '')
    assert context['execution_authority'] is False
    assert context['finding_authority'] is False


def test_a_single_script_page_reports_nothing():
    payload = _payload(['/app.js'])
    context = _latest_library_crossing_context(_rows(payload), payload['capture_id'])
    assert context['state'] == 'not_recorded'
    assert context['candidates'] == []


def test_the_planner_receives_the_chain_through_the_public_api(monkeypatch):
    """The summary is the only path from the analyser to the model; prove it end to end."""
    import json

    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool

    from app.audit_task_store import AuditTaskStore, metadata
    from app.audit_tasks_api import get_audit_store
    from app.main import app
    from tests.test_deepseek_task_planner import request_body, stub_provider

    engine = create_engine('sqlite://', connect_args={'check_same_thread': False},
        poolclass=StaticPool)
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create(ORIGIN)
    store.record_browser_source(task['id'], _capture(['/app.js', '/lodash.js']))

    app.dependency_overrides[get_audit_store] = lambda: store
    calls = stub_provider(monkeypatch)
    try:
        with TestClient(app) as client:
            response = client.post(f"/api/audit/tasks/{task['id']}/deepseek-plan",
                json=request_body())
    finally:
        app.dependency_overrides.pop(get_audit_store, None)
        engine.dispose()
    assert response.status_code == 200, response.text

    sent = json.loads(calls[0][0].data)
    context = sent['messages'][0]['content']
    assert '"cross_script_write_candidates"' in context
    assert '"/lodash.js"' in context
    assert 'baseAssignValue' in context
    assert '"finding_authority": false' in context or '"finding_authority":false' in context


def test_an_unknown_capture_reports_nothing():
    payload = _payload(['/app.js', '/lodash.js'])
    context = _latest_library_crossing_context(_rows(payload), str(uuid.uuid4()))
    assert context['state'] == 'not_recorded'
