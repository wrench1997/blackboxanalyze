import copy
import pytest
import uuid
from sqlalchemy import create_engine, update

from app.container_browser_capture import prepare_container_capture
from app.audit_task_store import AuditTaskStore, TaskError, TaskConflict, metadata, tasks
from app.production_web_mode import ProductionScopeContract


def fixture():
    task = {'status': 'created', 'target_origin': 'http://bba-target:8080', 'config': {'scope_contract': {'fixture': True}}}
    value = {'capture_id': str(uuid.uuid4()), 'page_path': '/page', 'sources': [{'path': '/custom.js', 'source': 'x', 'bytes': 1}],
        'inline': ['y'], 'dom': {}, 'omitted': 2, 'coverage': 'partial',
        'network': [{'type': 'Document', 'path': '/page', 'status': 200, 'method': 'GET'},
                    {'type': 'Script', 'path': '/custom.js', 'status': 200, 'method': 'GET'}]}
    return task, value


def test_converts_observed_scripts_and_preserves_known_omissions():
    task, value = fixture()
    value['network'].append({'type': 'XHR', 'path': '/api', 'status': 404, 'method': 'GET'})
    capture, observations = prepare_container_capture(task, value)
    assert capture['origin'] == task['target_origin']
    assert capture['omitted_script_count'] == 2
    assert capture['scripts'][1]['source_kind'] == 'dom_inline_script'
    assert [row['resource_type'] for row in observations] == ['mainFrame', 'script', 'xhr']
    assert observations[-1]['status'] == 404


def test_refuses_unbound_missing_or_inconsistent_observations():
    task, value = fixture()
    for bad_task in ({**task, 'status': 'cancelled'}, {**task, 'config': {}}, {}):
        with pytest.raises(ValueError, match='container_capture_task_unavailable'):
            prepare_container_capture(bad_task, value)
    variants = []
    for change in ('missing_document', 'unmatched_script', 'wrong_bytes', 'extra_field', 'bad_capture_id'):
        bad = copy.deepcopy(value)
        if change == 'missing_document': bad['network'].pop(0)
        if change == 'unmatched_script': bad['sources'][0]['path'] = '/other.js'
        if change == 'wrong_bytes': bad['sources'][0]['bytes'] = 2
        if change == 'extra_field': bad['sources'][0]['secret'] = 'ignored'
        if change == 'bad_capture_id': bad['capture_id'] = 'not-a-uuid'
        variants.append(bad)
    for bad in variants:
        with pytest.raises(ValueError):
            prepare_container_capture(task, bad)


def test_scoped_bundle_writes_both_events_or_rolls_back(tmp_path, monkeypatch):
    engine = create_engine('sqlite:///' + str(tmp_path / 'bundle.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    origin = 'http://fixture.test:18761'
    scope = ProductionScopeContract(scope_id=str(uuid.uuid4()), authorization_reference='LOCAL-BUNDLE-FIXTURE',
        base_origins=(origin,), dns_pins={origin: ('127.0.0.1',)}, allow_private_network=True,
        excluded_path_prefixes=('/private',)).to_mapping()
    value = fixture()[1]
    value['dom'] = {'element_count': 1, 'form_count': 0, 'control_count': 0,
        'link_count': 0, 'script_element_count': 2, 'inline_event_handler_count': 0}
    try:
        task = store.create(origin, scope_contract=scope, lane_mode='website_only')
        saved, result, duplicate = store._record_container_capture_bundle(task['id'], value)
        assert duplicate is False
        assert saved['revision'] == task['revision'] + 2
        assert result['coverage'] == 'partial' and result['omitted_script_count'] == 2
        events = [row['type'] for row in store.event_list(task['id'])]
        assert events.count('browser_source_analysis') == events.count('browser_observation_batch') == 1
        assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'
        again, _result, duplicate = store._record_container_capture_bundle(task['id'], value)
        assert duplicate is True and again['revision'] == saved['revision']
        changed = copy.deepcopy(value); changed['network'].append({'type': 'XHR', 'path': '/api', 'status': 200, 'method': 'GET'})
        with pytest.raises(TaskConflict, match='container_capture_payload_conflict'):
            store._record_container_capture_bundle(task['id'], changed)
        changed_source = copy.deepcopy(value); changed_source['sources'][0]['source'] = 'z'
        with pytest.raises(TaskConflict, match='container_capture_payload_conflict'):
            store._record_container_capture_bundle(task['id'], changed_source)

        partial = store.create(origin, scope_contract=scope, lane_mode='website_only')
        source_only, _ = prepare_container_capture(partial, value)
        store._record_container_browser_source(partial['id'], source_only)
        with pytest.raises(TaskConflict, match='container_capture_payload_conflict'):
            store._record_container_capture_bundle(partial['id'], value)
        assert not any(row['type'] == 'browser_observation_batch' for row in store.event_list(partial['id']))

        failing = store.create(origin, scope_contract=scope, lane_mode='website_only')
        original = store._event
        def fail_second(conn, row, kind, payload, **kwargs):
            if kind == 'browser_observation_batch': raise RuntimeError('fixture_write_failure')
            return original(conn, row, kind, payload, **kwargs)
        monkeypatch.setattr(store, '_event', fail_second)
        with pytest.raises(RuntimeError, match='fixture_write_failure'):
            store._record_container_capture_bundle(failing['id'], value)
        assert store.get(failing['id'])['revision'] == failing['revision']
        assert not any(row['type'] in {'browser_source_analysis', 'browser_observation_batch'} for row in store.event_list(failing['id']))

        rejected = copy.deepcopy(value)
        rejected['network'][1]['path'] = '/private/custom.js'
        rejected['sources'][0]['path'] = '/private/custom.js'
        with pytest.raises(TaskError, match='source_script_path_excluded_by_scope'):
            store._record_container_capture_bundle(failing['id'], rejected)
    finally:
        engine.dispose()


def test_bundle_rechecks_cancel_after_analysis(tmp_path, monkeypatch):
    from app import browser_source_analysis
    engine = create_engine('sqlite:///' + str(tmp_path / 'bundle-cancel.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    origin = 'http://fixture.test:18761'
    scope = ProductionScopeContract(scope_id=str(uuid.uuid4()), authorization_reference='LOCAL-BUNDLE-CANCEL',
        base_origins=(origin,), dns_pins={origin: ('127.0.0.1',)}, allow_private_network=True).to_mapping()
    task = store.create(origin, scope_contract=scope, lane_mode='website_only')
    value = fixture()[1]
    value['dom'] = {'element_count': 1, 'form_count': 0, 'control_count': 0,
        'link_count': 0, 'script_element_count': 2, 'inline_event_handler_count': 0}
    original = browser_source_analysis.analyze_capture
    def cancel_during_analysis(*args, **kwargs):
        result = original(*args, **kwargs)
        with engine.begin() as conn:
            conn.execute(update(tasks).where(tasks.c.id == task['id']).values(status='cancelled'))
        return result
    monkeypatch.setattr(browser_source_analysis, 'analyze_capture', cancel_during_analysis)
    try:
        with pytest.raises(TaskConflict, match='browser_source_requires_created_task'):
            store._record_container_capture_bundle(task['id'], value)
        assert not any(row['type'] in {'browser_source_analysis', 'browser_observation_batch'} for row in store.event_list(task['id']))
    finally:
        engine.dispose()
