import copy
import hashlib
import json
from types import SimpleNamespace
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.audit_task_store import AuditTaskStore, TaskConflict, TaskError, metadata
from app.audit_tasks_api import BrowserSourceCapture, get_audit_store, router
from app.production_web_mode import ProductionScopeContract
from app import browser_source_analysis
from app.browser_source_analysis import analyze_capture, javascript_surfaces, project_source_analysis
from app.browser_source_flow import analyze_source_flow
from app.pg331_browser_js_projection import (
    project_browser_javascript_capture,
    project_persisted_browser_javascript_analysis,
)


def capture():
    return {'capture_id': str(uuid.uuid4()), 'origin': 'http://127.0.0.1:19793',
        'page_path': '/', 'dom': {'element_count': 8, 'form_count': 0, 'control_count': 1,
            'link_count': 0, 'script_element_count': 1, 'inline_event_handler_count': 0},
        'document_structure': {'doctype': 'html', 'html_lang': 'present', 'title_shape': 'alpha',
            'head_count': 1, 'meta_count': 1, 'style_count': 0, 'script_count': 1,
            'section_count': 0, 'section_order': [], 'repeated_element_count': 4,
            'elements': [{'tag': 'div', 'depth': 1, 'sibling_count': 2, 'role': 'not_observed',
                'aria_role': 'not_observed', 'id_shape': 'empty', 'class_shape': 'word_mixed',
                'text_shape': 'alpha', 'text_length': 4, 'attribute_presence': ['class']}
                for _ in range(8)]},
        'navigation': {'link_count': 0, 'path_segment_count': 0, 'path_segment_shape': [],
            'query_key_count': 0, 'query_key_shape': [], 'form_action_shape': 'empty',
            'navigation_event': 'page_load', 'links': []},
        'scripts': [{'path': '/app.js', 'source': "const secret='do-not-persist-this';\nnode.innerHTML=location.hash;"}],
        'omitted_script_count': 0,
        'script_dom_binding': {'schema':'bba-script-dom-binding-v1',
            'state':'matched_by_url_and_source_fingerprint','dom_script_element_count':1,
            'inspected_script_count':1,'executable_script_count':1,'inert_script_count':0,
            'inventory_truncated_count':0,'source_unavailable_count':0,'runtime_script_count':1,
            'matched_inline_count':0,'matched_external_count':1,'unmatched_dom_count':0,
            'unmatched_runtime_count':0}}


def _empty_source_flow():
    return {'schema': 'bba-browser-source-flow-v1', 'status': 'no_local_path_observed',
        'paths': [], 'omitted_path_count': 0,
        'analysis_scope': 'same_script_same_function_reaching_definitions'}


def test_container_collector_is_explicit_partial_and_not_a_client_capture_field():
    body = capture()
    desktop = analyze_capture(body, body['origin'])
    container = analyze_capture(body, body['origin'], collector='container_cdp_dom_and_network_partial')
    assert desktop['collector'] == 'desktop_dom_and_cdp_main_frame_scripts'
    assert container['collector'] == 'container_cdp_dom_and_network_partial'
    assert container['coverage'] == 'partial'
    assert container['attestation_status'] == 'client_observation_only'
    assert container['input_sha256'] != desktop['input_sha256']
    assert 'do-not-persist-this' not in json.dumps(container)
    projection = project_source_analysis([('browser_source_analysis', container)])
    assert projection['captures'][0]['collector'] == 'container_cdp_dom_and_network_partial'
    assert projection['captures'][0]['coverage'] == 'partial'
    unrecognized = project_source_analysis([('browser_source_analysis', dict(container, collector='untrusted'))])
    assert unrecognized['captures'][0]['collector'] == 'unknown'
    for invalid in ({}, [], None, 5):
        malformed = project_source_analysis([('browser_source_analysis', dict(container, collector=invalid))])
        assert malformed['captures'][0]['collector'] == 'unknown'
        with pytest.raises(ValueError, match='invalid_source_collector'):
            analyze_capture(body, body['origin'], collector=invalid)
    with pytest.raises(ValueError, match='invalid_source_collector'):
        analyze_capture(body, body['origin'], collector='unknown')
    with pytest.raises(ValueError, match='invalid_source_capture'):
        analyze_capture(dict(body, collector='container_cdp_dom_and_network_partial'), body['origin'])
    with pytest.raises(ValueError):
        BrowserSourceCapture(**dict(body, collector='container_cdp_dom_and_network_partial'))


def test_source_record_rechecks_task_target_after_analysis(tmp_path, monkeypatch):
    from app.audit_task_store import tasks
    from sqlalchemy import update
    engine = create_engine('sqlite:///' + str(tmp_path / 'source-scope-race.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19793')
    original = browser_source_analysis.analyze_capture

    def change_target_during_analysis(*args, **kwargs):
        result = original(*args, **kwargs)
        with engine.begin() as conn:
            conn.execute(update(tasks).where(tasks.c.id == task['id']).values(target_origin='http://127.0.0.1:19791'))
        return result

    monkeypatch.setattr(browser_source_analysis, 'analyze_capture', change_target_during_analysis)
    try:
        with pytest.raises(TaskConflict, match='browser_source_scope_changed'):
            store.record_browser_source(task['id'], capture())
        assert not any(row['type'] == 'browser_source_analysis' for row in store.event_list(task['id']))
    finally:
        engine.dispose()


def test_internal_container_observation_persists_partial_without_raw_source(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'container-source.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19793', lane_mode='website_only')
    body = capture()
    try:
        updated, payload, duplicate = store._record_container_browser_source(task['id'], body)
        assert duplicate is False and updated['revision'] == task['revision'] + 1
        assert payload['collector'] == 'container_cdp_dom_and_network_partial'
        assert payload['coverage'] == 'partial' and payload['attestation_status'] == 'client_observation_only'
        assert 'do-not-persist-this' not in json.dumps(store.event_list(task['id']))
        _task, _payload, duplicate = store._record_container_browser_source(task['id'], body)
        assert duplicate is True
        with pytest.raises(TaskConflict, match='source_capture_payload_conflict'):
            store.record_browser_source(task['id'], body)
        report = store.report(task['id'])
        assert report['analysis_evidence']['source']['captures'][0]['collector'] == 'container_cdp_dom_and_network_partial'
        assert report['analysis_evidence']['source']['captures'][0]['coverage'] == 'partial'
        assert report['verdict']['status'] == 'not_evaluated'
        assert 'do-not-persist-this' not in json.dumps(report)
    finally:
        engine.dispose()


def test_container_network_fixture_source_is_internal_client_observation(tmp_path):
    from app.audit_tasks_api import BrowserObservationBatch
    engine = create_engine('sqlite:///' + str(tmp_path / 'container-network.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    origin = 'http://fixture.test:18761'
    scope = ProductionScopeContract(scope_id=str(uuid.uuid4()), authorization_reference='LOCAL-NETWORK-FIXTURE',
        base_origins=(origin,), dns_pins={origin: ('127.0.0.1',)}, allow_private_network=True,
        excluded_path_prefixes=('/private',)).to_mapping()
    task = store.create(origin, scope_contract=scope, lane_mode='website_only')
    observation = {'kind': 'request', 'method': 'GET', 'path': '/app.js', 'query_keys': [], 'resource_type': 'script', 'status': 200}
    batch_id = str(uuid.uuid4())
    try:
        with pytest.raises(ValueError):
            BrowserObservationBatch(batch_id=batch_id, observations=[observation], source='container_cdp_fixture_observation')
        _task, duplicate = store.record_browser_observations(task['id'], batch_id, [observation], source='container_cdp_fixture_observation')
        assert duplicate is False
        event = next(row for row in store.event_list(task['id']) if row['type'] == 'browser_observation_batch')
        assert event['payload']['source'] == 'container_cdp_fixture_observation'
        assert event['payload']['classification'] == 'client_observation_not_vulnerability_evidence'
        for excluded in ('/private/x', '/%70rivate/x'):
            with pytest.raises(TaskError, match='container_observation_outside_authorized_scope'):
                store.record_browser_observations(task['id'], str(uuid.uuid4()), [dict(observation, path=excluded)],
                    source='container_cdp_fixture_observation')
        assert len([row for row in store.event_list(task['id']) if row['type'] == 'browser_observation_batch']) == 1
        assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'
        unscoped = store.create('http://127.0.0.1:19793', lane_mode='website_only')
        with pytest.raises(TaskError, match='container_observation_outside_authorized_scope'):
            store.record_browser_observations(unscoped['id'], str(uuid.uuid4()), [observation],
                source='container_cdp_fixture_observation')
    finally:
        engine.dispose()


def test_scoped_source_rejects_excluded_external_script_paths(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'excluded-source.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    origin = 'http://fixture.test:18761'
    scope = ProductionScopeContract(scope_id=str(uuid.uuid4()), authorization_reference='LOCAL-SOURCE-FIXTURE',
        base_origins=(origin,), dns_pins={origin: ('127.0.0.1',)}, allow_private_network=True,
        excluded_path_prefixes=('/private',)).to_mapping()
    task = store.create(origin, scope_contract=scope, lane_mode='website_only')
    try:
        for excluded in ('/private/app.js', '/%70rivate/app.js'):
            body = capture(); body['origin'] = origin; body['scripts'][0]['path'] = excluded
            with pytest.raises(TaskError, match='source_script_path_excluded_by_scope'):
                store._record_container_browser_source(task['id'], body)
        assert not any(row['type'] == 'browser_source_analysis' for row in store.event_list(task['id']))
        allowed = capture(); allowed['origin'] = origin
        _task, result, duplicate = store._record_container_browser_source(task['id'], allowed)
        assert duplicate is False and result['coverage'] == 'partial'
    finally:
        engine.dispose()


def test_source_record_rechecks_scope_after_analysis(tmp_path, monkeypatch):
    from app.audit_task_store import tasks
    from sqlalchemy import update
    engine = create_engine('sqlite:///' + str(tmp_path / 'source-scope-change.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    origin = 'http://fixture.test:18761'
    scope = ProductionScopeContract(scope_id=str(uuid.uuid4()), authorization_reference='LOCAL-FIXTURE-SCOPE-CHANGE',
        base_origins=(origin,), dns_pins={origin: ('127.0.0.1',)}, allow_private_network=True).to_mapping()
    task = store.create(origin, scope_contract=scope)
    body = capture(); body['origin'] = origin; body['page_path'] = '/private'
    original = browser_source_analysis.analyze_capture

    def change_scope_during_analysis(*args, **kwargs):
        result = original(*args, **kwargs)
        config = copy.deepcopy(store.get(task['id'])['config'])
        config['scope_contract']['excluded_path_prefixes'] = ['/private']
        with engine.begin() as conn:
            conn.execute(update(tasks).where(tasks.c.id == task['id']).values(config=config))
        return result

    monkeypatch.setattr(browser_source_analysis, 'analyze_capture', change_scope_during_analysis)
    try:
        with pytest.raises(TaskConflict, match='browser_source_scope_changed'):
            store.record_browser_source(task['id'], body)
        assert not any(row['type'] == 'browser_source_analysis' for row in store.event_list(task['id']))
    finally:
        engine.dispose()


def test_source_record_allows_unrelated_revision_after_analysis(tmp_path, monkeypatch):
    engine = create_engine('sqlite:///' + str(tmp_path / 'source-revision-change.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19793')
    original = browser_source_analysis.analyze_capture

    def append_unrelated_event(*args, **kwargs):
        result = original(*args, **kwargs)
        with engine.begin() as conn:
            current = store._task(conn, task['id'])
            store._event(conn, current, 'test_unrelated_observation', {})
        return result

    monkeypatch.setattr(browser_source_analysis, 'analyze_capture', append_unrelated_event)
    try:
        updated, _payload, duplicate = store.record_browser_source(task['id'], capture())
        assert duplicate is False
        assert updated['revision'] == task['revision'] + 2
        assert any(row['type'] == 'browser_source_analysis' for row in store.event_list(task['id']))
    finally:
        engine.dispose()


def test_ast_surfaces_preserve_constant_and_text_controls_without_verdict():
    raw = b'''// fake.innerHTML = input;
const decoy = "x.innerHTML = input";
node.innerHTML = 'constant';
node.textContent = input;
node['outerHTML'] = input;
node.insertAdjacentHTML('beforeend', input);
document.write(input);
eval(input);
new Function(input);
'''
    result = javascript_surfaces(raw)
    assert result['parse_status'] == 'parsed'
    assert [s['category'] for s in result['surfaces']] == [
        'dom_markup_write', 'dom_text_write', 'dom_markup_write', 'dom_markup_call',
        'document_markup_call', 'dynamic_code_call', 'dynamic_function_constructor']
    assert result['surfaces'][0]['line'] == 3
    assert javascript_surfaces(b'function {')['parse_status'] == 'parse_error'
    assert 'vulnerable' not in json.dumps(result)


def test_v3_source_flow_validator_accepts_only_allowlisted_prototype_sinks():
    flow = analyze_source_flow(b'target.__proto__ = JSON.parse(location.hash);')
    assert flow['schema'] == 'bba-browser-source-flow-v3'
    assert browser_source_analysis._valid_source_flow(flow)
    legacy = dict(flow, schema='bba-browser-source-flow-v2',
        analysis_scope='same_script_cpg_reaching_definitions_with_resolved_call_parameters')
    assert not browser_source_analysis._valid_source_flow(legacy)
    legacy_dom = dict(legacy, paths=[dict(flow['paths'][0], sink_category='dom_markup_write')])
    assert browser_source_analysis._valid_source_flow(legacy_dom)
    invalid = dict(flow, paths=[dict(flow['paths'][0], sink_category='arbitrary_sink')])
    assert not browser_source_analysis._valid_source_flow(invalid)
    unhashable = dict(flow, paths=[dict(flow['paths'][0], sink_category=[])])
    assert not browser_source_analysis._valid_source_flow(unhashable)


def test_ast_api_inventory_is_abstract_bound_and_ignores_comments_and_strings():
    source = b'''// fetch('/ignored?private=marker')
const decoy = "localStorage.getItem('not-an-api')";
const query = location.search;
const input = document.querySelector('#search').value;
sessionStorage.getItem('private-key');
window.localStorage.getItem('private-local-key');
globalThis.indexedDB.open('private-db-name');
self.caches.match('/private-cache-path');
window.document.cookie;
fetch('/api/read?private=marker', {method: 'POST'});
const xhr = new XMLHttpRequest();
xhr.open('PUT', '/api/write?private=marker');
setTimeout('runSensitiveCode()', 1);
'''

    result = javascript_surfaces(source)

    assert result['parse_status'] == 'parsed'
    features = result['api_observations']
    assert features == {
        'dynamic_code_count': 1,
        'fetch_calls': [{'method': 'post', 'target_shape': 'path_like'}],
        'source_categories': ['dom_input', 'input'],
        'storage_api_count': 5,
        'xhr_calls': [{'method': 'put', 'target_shape': 'path_like'}],
    }
    rendered = json.dumps(result)
    for private in ('private=marker', 'private-key', 'private-local-key', 'private-db-name',
                    'private-cache-path', 'runSensitiveCode', '/api/read', '/api/write'):
        assert private not in rendered


def test_ast_surface_parser_fails_closed_on_pathological_nesting():
    depth = 70
    source = ("".join(f"function f{i}(){{" for i in range(depth))
              + "return 1;" + "}" * depth).encode()
    result = javascript_surfaces(source)
    assert result == {'parse_status': 'ast_depth_limit', 'surfaces': []}


def test_task_report_source_projection_is_bounded_and_redacts_routes():
    sha = hashlib.sha256(b'report-fixture-source').hexdigest()
    surfaces = [{'category':'dom_markup_write', 'line':i + 1, 'column':2} for i in range(40)]
    events = []
    for i in range(21):
        payload = {
            'capture_id': str(uuid.uuid4()), 'page_path': f'/users/person@example.test/{i}',
            'coverage': 'partial', 'backend_source': 'not_provided',
            'input_sha256': sha, 'omitted_script_count': 1,
            'dom': {'element_count': 1, 'form_count': 0, 'control_count': 0,
                    'link_count': 0, 'script_element_count': 1,
                    'inline_event_handler_count': 0},
            'scripts': [{
                'path':'/static/person@example.test/app.js', 'source_sha256':sha,
                'byte_length':200, 'parse_status':'parsed', 'ast_node_count':30,
                'surfaces':surfaces,
                'cpg': {'status':'projected', 'model_binding':'not_registered',
                        'node_count':10, 'edge_count':9, 'known_gaps':['opaque_semantics'],
                        'lexical_coverage':'partial'},
                'raw_source':'PRIVATE-SOURCE',
            }],
        }
        events.append(('browser_source_analysis', payload))

    projection = project_source_analysis(events)

    assert projection['state'] == 'observed'
    assert projection['capture_count'] == 21
    assert projection['included_count'] == 20
    assert projection['truncated'] is True
    page = projection['captures'][-1]
    assert page['page_path_shape'] == '/users/{segment}/{segment}'
    assert page['static_surface_count'] == 40
    assert len(page['surface_references']) == 32
    assert page['surface_references_omitted_count'] == 8
    assert page['scripts'][0]['cpg_known_gap_count'] == 1
    serialized = json.dumps(projection)
    for secret in ('person@example.test', 'PRIVATE-SOURCE'):
        assert secret not in serialized


def test_native_source_worker_crash_is_contained_without_leaking_source(monkeypatch):
    raw_source = capture()['scripts'][0]['source'].encode()
    def crashed(*args, **kwargs):
        assert raw_source not in kwargs['input']
        return SimpleNamespace(returncode=-1073741819, stdout=b'')
    monkeypatch.setattr(browser_source_analysis.subprocess, 'run', crashed)
    body = capture()
    result = analyze_capture(body, body['origin'])
    script = result['scripts'][0]
    assert script['parse_status'] == 'analysis_worker_native_failure'
    assert script['cpg']['status'] == 'unavailable'
    assert script['cpg']['reason'] == 'analysis_worker_native_failure'
    assert raw_source.decode() not in json.dumps(result)
    assert result['coverage'] == 'partial'


def test_real_source_worker_receipt_projects_fetch_json_to_dom_path_without_request_value_flow():
    from app.audit_local_fixture import POST_DOM_SUITE_SCRIPT

    body = capture()
    body['scripts'][0]['source'] = POST_DOM_SUITE_SCRIPT
    result = analyze_capture(body, body['origin'])
    flow = result['scripts'][0]['source_sink_flow']

    assert browser_source_analysis._valid_source_flow(flow)
    assert flow['schema'] == 'bba-browser-source-flow-v3'
    assert flow['analysis_scope'] == (
        'same_script_cpg_reaching_definitions_with_resolved_call_parameters_and_explicit_prototype_sinks')
    assert [(row['source_category'], row['relation']) for row in flow['paths']] == [
        ('http_response_json', 'resolved_call_parameter')]
    assert POST_DOM_SUITE_SCRIPT not in json.dumps(result)
    assert "getElementById('value')" not in json.dumps(result)


def test_cpg_worker_crash_keeps_successful_syntax_receipt(monkeypatch):
    syntax_receipt = (json.dumps({'stage': 'syntax', 'syntax': {
        'parse_status': 'parsed', 'ast_node_count': 3, 'surfaces': [],
        'source_sink_flow': _empty_source_flow()}}) + '\n').encode()
    monkeypatch.setattr(browser_source_analysis.subprocess, 'run', lambda *args, **kwargs:
        SimpleNamespace(returncode=-1073741819, stdout=syntax_receipt))
    syntax, cpg = browser_source_analysis._analyze_script_isolated(b'function f(){return 1;}')
    assert syntax['parse_status'] == 'parsed' and syntax['ast_node_count'] == 3
    assert cpg['status'] == 'unavailable' and cpg['reason'] == 'analysis_worker_native_failure'


def test_parsed_receipt_without_measured_ast_count_is_not_accepted(monkeypatch):
    output = '\n'.join(json.dumps(frame) for frame in [
        {'stage': 'syntax', 'syntax': {'parse_status': 'parsed', 'surfaces': []}},
        {'stage': 'complete', 'cpg': {'status': 'projected', 'model_binding': 'not_registered'}},
    ]).encode()
    monkeypatch.setattr(browser_source_analysis.subprocess, 'run', lambda *args, **kwargs:
        SimpleNamespace(returncode=0, stdout=output))
    syntax, cpg = browser_source_analysis._analyze_script_isolated(b'function f(){return 1;}')
    assert syntax['parse_status'] == 'analysis_worker_invalid_receipt'
    assert cpg['status'] == 'unavailable'


def test_source_flow_worker_receipt_rejects_raw_or_extra_fields(monkeypatch):
    flow = _empty_source_flow()
    flow['raw_source'] = 'location.hash'
    output = '\n'.join(json.dumps(frame) for frame in [
        {'stage': 'syntax', 'syntax': {
            'parse_status': 'parsed', 'ast_node_count': 3, 'surfaces': [],
            'source_sink_flow': flow}},
        {'stage': 'complete', 'cpg': {'status': 'projected', 'model_binding': 'not_registered'}},
    ]).encode()
    monkeypatch.setattr(browser_source_analysis.subprocess, 'run', lambda *args, **kwargs:
        SimpleNamespace(returncode=0, stdout=output))

    syntax, cpg = browser_source_analysis._analyze_script_isolated(b'const x=1;')

    assert syntax['parse_status'] == 'analysis_worker_invalid_receipt'
    assert cpg['status'] == 'unavailable'


@pytest.mark.parametrize(('returncode', 'expected'), [
    (-1073741819, 'analysis_worker_native_failure'),
    (0xC0000005, 'analysis_worker_native_failure'),
    (-11, 'analysis_worker_process_signal'),
    (66, 'analysis_worker_failed'),
])
def test_source_worker_failure_classification_is_safe_and_portable(returncode, expected):
    assert browser_source_analysis._worker_failure_reason(returncode) == expected


def test_large_benign_script_keeps_all_syntax_surfaces_in_real_worker():
    source = '\n'.join(
        f'function render_{i}(value) {{ const item_{i}=value; node.textContent=item_{i}; return item_{i}; }}'
        for i in range(500)).encode()
    syntax, cpg = browser_source_analysis._analyze_script_isolated(source)
    assert syntax['parse_status'] == 'parsed'
    assert syntax['ast_node_count'] == 8501
    assert len(syntax['surfaces']) == 500
    assert syntax['surfaces'][0]['line'] == 1
    assert syntax['surfaces'][-1]['line'] == 500
    # This bounded benign script now fits the raised, still-fixed CPG window.
    assert cpg['status'] == 'projected'
    assert cpg['node_count'] == 3000
    assert cpg['edge_count'] == 6000


def test_source_projection_is_bounded_and_contains_no_source_or_answers():
    body = capture()
    projection = analyze_capture(body, body['origin'])
    assert projection['scripts'][0]['source_sha256'] == hashlib.sha256(body['scripts'][0]['source'].encode()).hexdigest()
    assert projection['scripts'][0]['surfaces'][0]['line'] == 2
    assert 'do-not-persist-this' not in json.dumps(projection)
    assert 'location.hash' not in json.dumps(projection)
    assert projection['classification'] == 'static_surfaces_not_vulnerability_evidence'
    for key, value in [('origin', 'http://127.0.0.1:18761'), ('page_path', '/?token=secret'),
                       ('omitted_script_count', -1)]:
        invalid = dict(body, **{key: value})
        with pytest.raises(ValueError): analyze_capture(invalid, body['origin'])
    invalid = copy.deepcopy(body)
    invalid['scripts'][0]['source'] = 'x' * 1_048_577
    with pytest.raises(ValueError, match='capacity'): analyze_capture(invalid, body['origin'])
    invalid = copy.deepcopy(body)
    invalid['scripts'][0]['source'] = 'function {'
    assert analyze_capture(invalid, body['origin'])['coverage'] == 'partial'
    assert analyze_capture(dict(body, omitted_script_count=1), body['origin'])['coverage'] == 'partial'
    inline_handler = copy.deepcopy(body)
    inline_handler['dom']['inline_event_handler_count'] = 1
    assert analyze_capture(inline_handler, body['origin'])['coverage'] == 'partial'
    unpaired_runtime_script = copy.deepcopy(body)
    unpaired_runtime_script.pop('script_dom_binding')
    unpaired_runtime_script['scripts'].append({'path': '/', 'source': 'eval("runtime-code");'})
    assert analyze_capture(unpaired_runtime_script, body['origin'])['coverage'] == 'partial'


def test_script_dom_binding_is_checked_and_unresolved_surfaces_force_partial_coverage():
    body=capture()
    result=analyze_capture(body,body['origin'])
    assert result['coverage']=='parsed_main_frame_scripts'
    assert result['script_dom_binding']['matched_external_count']==1
    assert 'script_inventory' not in json.dumps(result)

    partial=copy.deepcopy(body)
    partial['script_dom_binding'].update(state='partial',runtime_script_count=2,
        unmatched_runtime_count=1,unmatched_runtime_reason_counts={
            'source_url_marker_excluded':0,'script_url_missing':0,
            'script_url_out_of_scope_or_unsupported':1,'source_count_limit':0,
            'source_capacity_limit':0,'source_fetch_failed':0,'captured_without_unique_dom_match':0})
    partial['script_dom_binding']['script_url_missing_metadata_counts']={
        'script_language':{'javascript':0,'other':0,'unknown':0},
        'module_class':{'module':0,'non_module':0,'unknown':0},
        'live_edit':{'yes':0,'no':0,'unknown':0},
        'embedder_name':{'present':0,'absent':0,'unknown':0},
        'source_map':{'present':0,'absent':0,'unknown':0},
        'parse_trigger_stack':{'present':0,'absent':0,'unknown':0},
        'script_length':{'zero':0,'short':0,'medium':0,'long':0,'unknown':0},
        'trigger_parent_context':{'same_frame_default':0,'same_frame_non_default':0,'other_frame':0,
            'frame_unknown':0,'not_in_capture':0,'no_stack':0,'unknown':0},
        'trigger_parent_url_state':{'in_scope':0,'url_missing':0,'out_of_scope_or_unsupported':0,
            'not_applicable':0,'unknown':0}}
    result=analyze_capture(partial,partial['origin'])
    assert result['coverage']=='partial'
    assert result['script_dom_binding']['unmatched_runtime_reason_counts']['script_url_out_of_scope_or_unsupported']==1
    assert result['script_dom_binding']['script_url_missing_metadata_counts']['script_language']['unknown']==0

    missing_url=copy.deepcopy(body)
    missing_url['script_dom_binding'].update(state='partial',runtime_script_count=2,
        unmatched_runtime_count=1,unmatched_runtime_reason_counts={
            'source_url_marker_excluded':0,'script_url_missing':1,
            'script_url_out_of_scope_or_unsupported':0,'source_count_limit':0,
            'source_capacity_limit':0,'source_fetch_failed':0,'captured_without_unique_dom_match':0},
        script_url_missing_metadata_counts={
            'script_language':{'javascript':1,'other':0,'unknown':0},
            'module_class':{'module':0,'non_module':1,'unknown':0},
            'live_edit':{'yes':0,'no':1,'unknown':0},
            'embedder_name':{'present':1,'absent':0,'unknown':0},
            'source_map':{'present':1,'absent':0,'unknown':0},
            'parse_trigger_stack':{'present':1,'absent':0,'unknown':0},
            'script_length':{'zero':0,'short':0,'medium':1,'long':0,'unknown':0},
            'trigger_parent_context':{'same_frame_default':1,'same_frame_non_default':0,'other_frame':0,
                'frame_unknown':0,'not_in_capture':0,'no_stack':0,'unknown':0},
            'trigger_parent_url_state':{'in_scope':1,'url_missing':0,'out_of_scope_or_unsupported':0,
                'not_applicable':0,'unknown':0}})
    result=analyze_capture(missing_url,missing_url['origin'])
    assert result['script_dom_binding']['script_url_missing_metadata_counts']['script_language']['javascript']==1

    invalid_metadata=copy.deepcopy(missing_url)
    invalid_metadata['script_dom_binding']['script_url_missing_metadata_counts']['module_class']['non_module']=0
    with pytest.raises(ValueError,match='script_url_missing_metadata_count_mismatch'):
        analyze_capture(invalid_metadata,invalid_metadata['origin'])

    legacy_metadata=copy.deepcopy(missing_url)
    counts=legacy_metadata['script_dom_binding']['script_url_missing_metadata_counts']
    context=counts.pop('trigger_parent_context')
    url_state=counts.pop('trigger_parent_url_state')
    counts['trigger_parent']={'same_frame_in_scope':context['same_frame_default'] if url_state['in_scope'] else 0,
        'same_frame_url_missing':context['same_frame_default'] if url_state['url_missing'] else 0,
        'same_frame_out_of_scope_or_unsupported':context['same_frame_default'] if url_state['out_of_scope_or_unsupported'] else 0,
        'other_frame_or_context':context['other_frame']+context['same_frame_non_default']+context['frame_unknown'],
        'not_in_capture':context['not_in_capture'],'no_stack':context['no_stack'],'unknown':context['unknown']}
    assert analyze_capture(legacy_metadata,legacy_metadata['origin'])['script_dom_binding']['state']=='partial'

    invalid_reasons=copy.deepcopy(partial)
    invalid_reasons['script_dom_binding']['unmatched_runtime_reason_counts']['script_url_out_of_scope_or_unsupported']=0
    with pytest.raises(ValueError,match='unmatched_runtime_reason_count_mismatch'):
        analyze_capture(invalid_reasons,invalid_reasons['origin'])

    invalid=copy.deepcopy(body)
    invalid['script_dom_binding']['state']='partial'
    with pytest.raises(ValueError,match='inconsistent_script_dom_binding_state'):
        analyze_capture(invalid,invalid['origin'])

    legacy=copy.deepcopy(body)
    legacy.pop('script_dom_binding')
    assert analyze_capture(legacy,legacy['origin'])['coverage']=='parsed_main_frame_scripts'


def test_exact_runtime_noop_exclusion_is_explicit_and_does_not_hide_unmatched_code():
    body = capture()
    body['script_dom_binding'].update(runtime_script_count=2,
        zero_effect_noop_excluded_count=1, zero_effect_noop_hash_bound_count=1)
    result = analyze_capture(body, body['origin'])
    assert result['coverage'] == 'parsed_main_frame_scripts'
    assert result['script_dom_binding']['zero_effect_noop_excluded_count'] == 1
    assert project_browser_javascript_capture(body, result)['source_coverage_class'] == 'complete'

    invalid = copy.deepcopy(body)
    invalid['script_dom_binding']['zero_effect_noop_excluded_count'] = 2
    with pytest.raises(ValueError, match='inconsistent_script_dom_matches'):
        analyze_capture(invalid, invalid['origin'])

    invalid_hash_count = copy.deepcopy(body)
    invalid_hash_count['script_dom_binding']['zero_effect_noop_hash_bound_count'] = 2
    with pytest.raises(ValueError, match='inconsistent_script_dom_noop_counts'):
        analyze_capture(invalid_hash_count, invalid_hash_count['origin'])

    unknown = copy.deepcopy(body)
    unknown['scripts'].append({'path':'/__runtime__/url-missing-main-frame/1.js',
        'source':'document.write(1);','source_kind':'runtime_url_missing_main_frame'})
    unknown['script_dom_binding'].update(state='partial', runtime_script_count=3,
        unmatched_runtime_count=1, unmatched_runtime_reason_counts={
            'source_url_marker_excluded':0,'script_url_missing':1,
            'script_url_out_of_scope_or_unsupported':0,'source_count_limit':0,
            'source_capacity_limit':0,'source_fetch_failed':0,'captured_without_unique_dom_match':0},
        script_url_missing_metadata_counts={
            'script_language':{'javascript':1,'other':0,'unknown':0},
            'module_class':{'module':0,'non_module':1,'unknown':0},
            'live_edit':{'yes':0,'no':1,'unknown':0},
            'embedder_name':{'present':0,'absent':1,'unknown':0},
            'source_map':{'present':0,'absent':1,'unknown':0},
            'parse_trigger_stack':{'present':0,'absent':1,'unknown':0},
            'script_length':{'zero':0,'short':1,'medium':0,'long':0,'unknown':0},
            'trigger_parent_context':{'same_frame_default':0,'same_frame_non_default':0,'other_frame':0,
                'frame_unknown':0,'not_in_capture':0,'no_stack':1,'unknown':0},
            'trigger_parent_url_state':{'in_scope':0,'url_missing':0,'out_of_scope_or_unsupported':0,
                'not_applicable':1,'unknown':0}})
    assert analyze_capture(unknown, unknown['origin'])['coverage'] == 'partial'


def test_navigation_scheme_class_is_bounded_and_keeps_legacy_links_compatible():
    body = capture()
    body['navigation']['link_count'] = 1
    body['navigation']['links'] = [{
        'method': 'GET', 'scheme_class': 'javascript', 'target_shape': 'mixed',
        'same_origin': False, 'query_present': False, 'fragment_present': False,
        'path_segment_count': 1, 'path_segment_shape': ['mixed'],
        'query_key_count': 0, 'query_key_shape': [],
    }]
    result = analyze_capture(body, body['origin'])
    assert result['navigation']['links'][0]['scheme_class'] == 'javascript'
    assert result['coverage'] == 'partial'
    legacy = capture()
    legacy['navigation']['link_count'] = 1
    legacy['navigation']['links'] = [{k: v for k, v in body['navigation']['links'][0].items()
        if k != 'scheme_class'}]
    assert analyze_capture(legacy, legacy['origin'])['navigation']['links'][0].get('scheme_class') is None
    body['navigation']['links'][0]['scheme_class'] = 'javascript:window.marker=1'
    with pytest.raises(ValueError, match='invalid_navigation_link_scheme_class'):
        analyze_capture(body, body['origin'])


def test_safe_navigation_candidates_are_task_page_link_ids_with_shapes_only():
    body = capture()
    body['dom']['link_count'] = 1
    body['navigation']['link_count'] = 1
    body['navigation']['links'] = [{
        'method': 'GET', 'scheme_class': 'relative', 'target_shape': 'word_mixed',
        'same_origin': True, 'query_present': True, 'fragment_present': False,
        'path_segment_count': 1, 'path_segment_shape': ['word_mixed'],
        'query_key_count': 1, 'query_key_shape': ['alpha'],
    }]
    body['navigation_candidates'] = [{
        'link_id': 'link_1', 'method': 'GET', 'same_origin': True, 'target_shape': 'word_mixed',
        'query_present': True, 'fragment_present': False,
        'path_segment_count': 1, 'path_segment_shape': ['word_mixed'],
        'query_key_count': 1, 'query_key_shape': ['alpha'],
    }]

    result = analyze_capture(body, body['origin'])
    serialized = json.dumps(result)
    assert result['navigation_candidates'] == body['navigation_candidates']
    without_candidates = copy.deepcopy(body)
    without_candidates.pop('navigation_candidates')
    assert result['input_sha256'] != analyze_capture(without_candidates, body['origin'])['input_sha256']
    assert len(result['input_sha256']) == 64
    assert 'link_1' in serialized and 'word_mixed' in serialized
    assert 'orders' not in serialized and 'token=private-value' not in serialized

    invalid = copy.deepcopy(body)
    invalid['navigation_candidates'][0]['link_id'] = 'link_2'
    with pytest.raises(ValueError, match='invalid_navigation_candidate_id'):
        analyze_capture(invalid, invalid['origin'])
    invalid = copy.deepcopy(body)
    invalid['navigation_candidates'][0]['query_key_shape'] = ['token']
    with pytest.raises(ValueError, match='navigation_candidate_projection_mismatch'):
        analyze_capture(invalid, invalid['origin'])
    invalid = copy.deepcopy(body)
    invalid['navigation']['links'][0]['same_origin'] = False
    with pytest.raises(ValueError, match='unsafe_navigation_candidate'):
        analyze_capture(invalid, invalid['origin'])


def _form_inventory_row(form_id, *, method='get', action='default_document', enctype='urlencoded',
                        controls=None, required=0, submit=0, overrides=None):
    counts = {kind: 0 for kind in browser_source_analysis.FORM_CONTROL_TYPES}
    counts.update(controls or {})
    return {'form_id': form_id, 'method_class': method, 'action_relation': action,
        'enctype_class': enctype, 'control_count': sum(counts.values()),
        'required_count': required, 'submit_count': submit,
        'control_type_counts': counts,
        'submitter_override_counts': {'formaction': 0, 'formmethod': 0, 'formenctype': 0, **(overrides or {})}}


def test_form_topology_is_bounded_value_free_and_legacy_compatible():
    body = capture()
    body['dom']['form_count'] = 2
    body['dom']['control_count'] = 5
    first = _form_inventory_row('form_1', method='post', action='same_origin', enctype='multipart',
        controls={'text': 1, 'password': 1, 'hidden': 1, 'select_multiple': 1, 'submit': 1},
        required=2, submit=1, overrides={'formmethod': 1})
    second = _form_inventory_row('form_2', action='cross_origin')
    body['navigation'].update(form_action_shape='mixed', form_inventory=[first, second],
        form_inventory_omitted_count=0)

    result = analyze_capture(body, body['origin'])
    topology = browser_source_analysis.project_form_topology(result['dom'], result['navigation'])
    assert topology['state'] == 'observed'
    assert topology['form_count'] == topology['observed_count'] == 2
    assert topology['omitted_count'] == 0
    assert topology['forms'][0]['method_class'] == 'post'
    assert topology['forms'][0]['action_relation'] == 'same_origin'
    assert topology['forms'][0]['control_type_counts']['password'] == 1
    assert topology['forms'][0]['submitter_override_counts']['formmethod'] == 1
    assert topology['forms'][1]['action_relation'] == 'cross_origin'
    assert 'value' not in json.dumps(topology)
    report_topology = project_source_analysis([('browser_source_analysis', result)])['captures'][0]['form_topology']
    assert report_topology == topology
    assert 'action_url' not in json.dumps(report_topology)

    legacy = capture()
    legacy['dom']['form_count'] = 1
    legacy_topology = browser_source_analysis.project_form_topology(legacy['dom'], legacy['navigation'])
    assert legacy_topology['state'] == 'count_only'
    assert legacy_topology['form_count'] == 1 and legacy_topology['forms'] == []

    incomplete = copy.deepcopy(body)
    incomplete['navigation']['form_inventory_omitted_count'] = 1
    with pytest.raises(ValueError, match='form_inventory_count_mismatch'):
        analyze_capture(incomplete, body['origin'])
    raw = copy.deepcopy(body)
    raw['navigation']['form_inventory'][0]['action_url'] = '/private/path?token=secret'
    with pytest.raises(ValueError, match='invalid_form_inventory_entry'):
        analyze_capture(raw, body['origin'])
    invalid_override = copy.deepcopy(body)
    invalid_override['navigation']['form_inventory'][0]['submitter_override_counts']['formmethod'] = 2
    with pytest.raises(ValueError, match='form_submitter_override_count_mismatch'):
        analyze_capture(invalid_override, body['origin'])


def test_structural_projection_is_complete_and_rejects_route_or_text_literals():
    body = capture()
    body['document_structure'] = {
        'doctype': 'html', 'html_lang': 'present', 'title_shape': 'alpha',
        'head_count': 1, 'meta_count': 2, 'style_count': 0, 'script_count': 1,
        'section_count': 0, 'section_order': [], 'repeated_element_count': 2,
        'elements': [
            {'tag': 'html', 'depth': 0, 'sibling_count': 1, 'role': 'not_observed',
             'aria_role': 'not_observed', 'id_shape': 'empty', 'class_shape': 'empty',
             'text_shape': 'empty', 'text_length': 0, 'attribute_presence': []}
        ]
    }
    body['dom']['element_count'] = 1
    body['navigation'] = {
        'link_count': 0, 'path_segment_count': 1, 'path_segment_shape': ['alpha'],
        'query_key_count': 1, 'query_key_shape': ['word_mixed'], 'form_action_shape': 'path_like',
        'navigation_event': 'page_load', 'links': []
    }
    result = analyze_capture(body, body['origin'])
    assert result['document_structure']['elements'][0]['tag'] == 'html'
    assert result['navigation']['query_key_count'] == 1
    assert 'do-not-persist-this' not in json.dumps(result)
    assert 'token=secret' not in json.dumps(result)

    unsafe = copy.deepcopy(body)
    unsafe['navigation']['links'] = [{'method': 'GET', 'target_shape': '/admin/private',
        'same_origin': True, 'query_present': False, 'fragment_present': False,
        'path_segment_count': 2, 'path_segment_shape': ['alpha', 'alpha'],
        'query_key_count': 0, 'query_key_shape': []}]
    unsafe['navigation']['link_count'] = 1
    with pytest.raises(ValueError, match='invalid_navigation_link_shape'):
        analyze_capture(unsafe, body['origin'])

    incomplete = copy.deepcopy(body)
    incomplete['document_structure']['elements'] = []
    with pytest.raises(ValueError, match='capacity_or_count_mismatch'):
        analyze_capture(incomplete, body['origin'])


def test_source_task_api_persists_graph_and_recovers_without_dispatch(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'source.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19793')
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store
    body = capture()
    try:
        with TestClient(app) as client:
            endpoint = f"/api/audit/tasks/{task['id']}/source-analysis"
            saved = client.post(endpoint, json=body)
            assert saved.status_code == 200, saved.text
            assert saved.json()['task']['revision'] == 2
            assert client.post(endpoint, json=body).json()['duplicate'] is True
            conflict = copy.deepcopy(body)
            conflict['scripts'][0]['source'] = 'node.textContent=input'
            assert client.post(endpoint, json=conflict).status_code == 409
            bad = dict(body, origin='http://127.0.0.1:18761')
            assert client.post(endpoint, json=bad).status_code == 400
            invalid_dom = copy.deepcopy(body)
            invalid_dom['dom']['form_count'] = True
            assert client.post(endpoint, json=invalid_dom).status_code == 422
            store.record_browser_observations(task['id'], str(uuid.uuid4()), [
                {'kind':'request', 'method':'GET', 'path':'/app.js', 'query_keys':[],
                 'resource_type':'script', 'status':200},
                {'kind':'request', 'method':'GET',
                 'path':'/users/person@example.test/12345678901234567890',
                 'query_keys':['q', 'token'], 'resource_type':'xhr', 'status':200}])
            graph = client.get(f"/api/audit/tasks/{task['id']}/target-graph").json()
            assert {n['type'] for n in graph['nodes']} == {'Task', 'Page', 'Script', 'Request'}
            assert {e['relation'] for e in graph['edges']} == {'OBSERVED_PAGE', 'PARSED_SCRIPT', 'OBSERVED_REQUEST'}
            assert all(e['event_sequence'] in {2, 3} for e in graph['edges'])
            restarted = AuditTaskStore(engine)
            assert restarted.browser_target_graph(task['id']) == graph
            persisted = json.dumps(restarted.event_list(task['id']))
            assert 'do-not-persist-this' not in persisted and 'location.hash' not in persisted
            report = restarted.report(task['id'])
            assert report['verdict']['status'] == 'not_evaluated'
            evidence = report['analysis_evidence']
            assert evidence['schema'] == 'bba-task-analysis-evidence-v3'
            assert 'http_interception' in evidence
            assert evidence['relationship_limit']
            source = evidence['source']
            assert source['state'] == 'observed'
            assert source['classification'] == 'static_surfaces_not_vulnerability_evidence'
            assert source['attestation_status'] == 'client_observation_only'
            assert source['capture_count'] == source['included_count'] == 1
            page = source['captures'][0]
            assert page['page_path_shape'] == '/'
            assert page['script_count'] == 1 and page['omitted_script_count'] == 0
            assert page['static_surface_count'] == 1
            assert page['surface_category_counts'] == {'dom_markup_write': 1}
            assert page['source_sink_flow_status_counts'] == {'candidate_paths_observed': 1}
            assert len(page['source_sink_flow_paths']) == 1
            flow = page['source_sink_flow_paths'][0]
            assert flow['source_category'] == 'url_location'
            assert flow['sink_category'] == 'dom_markup_write'
            assert flow['source_line'] == flow['sink_line'] == 2
            assert flow['source_sha256'] == page['scripts'][0]['source_sha256']
            assert page['surface_references'][0]['script_path_shape'] == '/app.js'
            assert page['surface_references'][0]['category'] == 'dom_markup_write'
            assert page['surface_references'][0]['line'] == 2
            assert page['scripts'][0]['cpg_status'] == 'projected'
            http = evidence['http']
            assert http['state'] == 'observed' and http['observation_count'] == 2
            private_request = http['recent_observations'][1]
            assert private_request['path_shape'] == '/users/{segment}/{segment}'
            assert private_request['query_keys'] == ['q']
            assert private_request['sensitive_or_omitted_query_key_count'] == 1
            safe_report = json.dumps(evidence)
            for secret in ('person@example.test', '12345678901234567890', 'do-not-persist-this',
                           'location.hash', 'token', 'secret'):
                assert secret not in safe_report
            assert restarted.action_list(task['id']) == []
            assert restarted.get(task['id'])['config']['network_execution_enabled'] is False
            store.control(task['id'], 'start')
            assert client.post(endpoint, json=body).json()['duplicate'] is True
            assert client.post(endpoint, json=dict(body, capture_id=str(uuid.uuid4()))).status_code == 409
    finally:
        engine.dispose()


def test_authorized_passive_website_can_submit_browser_source_without_active_preflight(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'passive-source.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store
    scope = ProductionScopeContract(
        scope_id='a13a7a66-a9d2-4b0c-8e6c-30ee34c7204e',
        authorization_reference='LOCAL-FIXTURE-SOURCE-1',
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
        with TestClient(app) as client:
            created = client.post('/api/audit/tasks', json={
                'target_url': 'http://fixture.test:18761/candidate',
                'scope_contract': scope,
            })
            assert created.status_code == 202, created.text
            task = created.json()
            body = capture()
            body['origin'] = task['target_origin']

            saved = client.post(
                f"/api/audit/tasks/{task['id']}/source-analysis", json=body)
            assert saved.status_code == 200, saved.text
            assert saved.json()['analysis']['coverage'] == 'parsed_main_frame_scripts'
            assert saved.json()['task']['status'] == 'created'

            report = client.get(f"/api/audit/tasks/{task['id']}/report").json()
            assert report['verdict']['status'] == 'not_evaluated'
            assert report['analysis_evidence']['source']['attestation_status'] == 'client_observation_only'
            assert store.action_list(task['id']) == []
            assert store.get(task['id'])['config']['network_execution_enabled'] is False
    finally:
        app.dependency_overrides.pop(get_audit_store, None)
        engine.dispose()


def test_browser_source_api_rejects_legacy_unscoped_external_tasks_and_excluded_paths(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'source-scope-gate.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store
    unscoped_task = store.create('https://example.com/')
    scope = ProductionScopeContract(
        scope_id='b2489818-fda0-4810-a4df-9751c29aef18',
        authorization_reference='LOCAL-FIXTURE-EXCLUDED-PATH-1',
        base_origins=('http://fixture.test:18761',),
        dns_pins={'http://fixture.test:18761': ('127.0.0.1',)},
        allow_private_network=True,
        excluded_path_prefixes=('/private',),
        max_requests=12,
        max_depth=2,
        max_redirects=1,
        max_concurrency=1,
        max_response_body_bytes=4096,
    ).to_mapping()
    scoped_task = store.create('http://fixture.test:18761/private/profile', scope_contract=scope)
    try:
        with TestClient(app) as client:
            unscoped_capture = capture()
            unscoped_capture['origin'] = unscoped_task['target_origin']
            rejected = client.post(
                f"/api/audit/tasks/{unscoped_task['id']}/source-analysis", json=unscoped_capture)
            assert rejected.status_code == 400
            assert rejected.json()['detail'] == 'source_analysis_requires_authorized_scope'

            excluded_capture = capture()
            excluded_capture['origin'] = scoped_task['target_origin']
            for path in ('/private/profile', '/%70rivate/profile', '/private%2Fprofile', '/%2Fprivate/profile',
                         '/%2570rivate/profile', '/private;session=opaque/profile', '/public/%ZZ',
                         '/private%00/profile'):
                excluded_capture['capture_id'] = str(uuid.uuid4())
                excluded_capture['page_path'] = path
                excluded = client.post(
                    f"/api/audit/tasks/{scoped_task['id']}/source-analysis", json=excluded_capture)
                assert excluded.status_code == 400
                assert excluded.json()['detail'] == 'source_page_path_excluded_by_scope'

        assert [row['type'] for row in store.event_list(unscoped_task['id'])] == ['task_created']
        assert [row['type'] for row in store.event_list(scoped_task['id'])] == ['task_created']
    finally:
        app.dependency_overrides.pop(get_audit_store, None)
        engine.dispose()


def test_task_source_api_accepts_large_delivered_script_and_persists_only_projection(tmp_path):
    db_path = tmp_path / 'large-source.sqlite'
    engine = create_engine('sqlite:///' + str(db_path))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19793')
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store
    body = capture()
    secret = 'api-large-source-must-not-persist'
    tail = '*/\nnode.textContent=location.hash;'
    source = '/*' + secret + 'x' * (267_739 - 2 - len(secret) - len(tail)) + tail
    assert len(source.encode('utf-8')) == 267_739
    body['scripts'][0]['source'] = source
    try:
        with TestClient(app) as client:
            response = client.post(f"/api/audit/tasks/{task['id']}/source-analysis", json=body)
            assert response.status_code == 200, response.text[:500]
            result = response.json()
            assert result['analysis']['scripts'][0]['byte_length'] == 267_739
            assert result['analysis']['scripts'][0]['cpg']['status'] == 'projected'
            assert client.post(f"/api/audit/tasks/{task['id']}/source-analysis", json=body).json()['duplicate'] is True
        event_dump = json.dumps(store.event_list(task['id']))
        assert source not in event_dump and secret not in event_dump
        engine.dispose()

        reopened_engine = create_engine('sqlite:///' + str(db_path))
        reopened = AuditTaskStore(reopened_engine)
        report = reopened.report(task['id'])
        source_report = report['analysis_evidence']['source']['captures'][0]
        script_report = source_report['scripts'][0]
        assert source_report['coverage'] == 'parsed_main_frame_scripts'
        assert script_report['byte_length'] == 267_739
        assert script_report['cpg_status'] == 'projected'
        assert reopened.browser_target_graph(task['id'])['nodes']
        persisted_dump = json.dumps({
            'events': reopened.event_list(task['id']), 'report': report,
            'graph': reopened.browser_target_graph(task['id']),
        })
        assert source not in persisted_dump and secret not in persisted_dump
        assert report['verdict']['status'] == 'not_evaluated'
        reopened_engine.dispose()
    finally:
        app.dependency_overrides.pop(get_audit_store, None)
        engine.dispose()


def test_browser_source_api_enforces_per_script_and_bundle_utf8_byte_caps():
    from app.browser_source_analysis import MAX_SCRIPT_BYTES, MAX_TOTAL_BYTES

    exact_script = capture()
    exact_script['scripts'] = [{'path': '/large.js', 'source': 'x' * MAX_SCRIPT_BYTES}]
    assert BrowserSourceCapture.model_validate(exact_script).scripts[0].source.__len__() == MAX_SCRIPT_BYTES

    multibyte = capture()
    multibyte['scripts'] = [{'path': '/multibyte.js', 'source': '😀' * (MAX_SCRIPT_BYTES // 4 + 1)}]
    with pytest.raises(ValueError, match='source_script_capacity_exceeded'):
        BrowserSourceCapture.model_validate(multibyte)

    exact_bundle = capture()
    exact_bundle['scripts'] = [
        {'path': f'/part-{index}.js', 'source': 'x' * MAX_SCRIPT_BYTES}
        for index in range(MAX_TOTAL_BYTES // MAX_SCRIPT_BYTES)
    ]
    assert len(BrowserSourceCapture.model_validate(exact_bundle).scripts) == MAX_TOTAL_BYTES // MAX_SCRIPT_BYTES

    oversized_bundle = copy.deepcopy(exact_bundle)
    oversized_bundle['scripts'].append({'path': '/one-byte-over.js', 'source': 'x'})
    with pytest.raises(ValueError, match='source_bundle_capacity_exceeded'):
        BrowserSourceCapture.model_validate(oversized_bundle)


def test_runtime_url_missing_script_provenance_is_persisted_without_raw_source(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'runtime-source.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19793')
    body = capture()
    runtime_source = "const privateRuntimeValue='never-persist-this'; document.body.textContent=location.hash;"
    body['scripts'].append({
        'path': '/__runtime__/url-missing-main-frame/1.js',
        'source': runtime_source,
        'source_kind': 'runtime_url_missing_main_frame',
    })
    body['script_dom_binding'].update(
        state='partial', runtime_script_count=2, unmatched_runtime_count=1)
    body['script_dom_binding']['unmatched_runtime_reason_counts'] = {
        'source_url_marker_excluded': 0,
        'script_url_missing': 1,
        'script_url_out_of_scope_or_unsupported': 0,
        'source_count_limit': 0,
        'source_capacity_limit': 0,
        'source_fetch_failed': 0,
        'captured_without_unique_dom_match': 0,
    }
    try:
        _saved_task, payload, duplicate = store.record_browser_source(task['id'], body)
        assert duplicate is False
        runtime_receipt = next(script for script in payload['scripts'] if 'source_kind' in script)
        assert runtime_receipt['source_kind'] == 'runtime_url_missing_main_frame'
        assert payload['coverage'] == 'partial'
        graph = store.browser_target_graph(task['id'])
        runtime_node = next(node for node in graph['nodes']
            if node['type'] == 'Script' and node.get('source_kind') == 'runtime_url_missing_main_frame')
        assert runtime_node['path'] == '/__runtime__/url-missing-main-frame/1.js'
        persisted_events = json.dumps(store.event_list(task['id']))
        assert runtime_source not in persisted_events
        assert 'never-persist-this' not in persisted_events
        report = store.report(task['id'])
        runtime_report = next(script for script in report['analysis_evidence']['source']['captures'][0]['scripts']
            if script.get('source_kind') == 'runtime_url_missing_main_frame')
        assert runtime_report['source_kind'] == 'runtime_url_missing_main_frame'
        safe_report = json.dumps(report)
        assert runtime_source not in safe_report
        assert 'never-persist-this' not in safe_report
    finally:
        engine.dispose()


def test_dom_inline_script_is_analyzed_and_persisted_with_explicit_provenance(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'inline-source.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    body = capture()
    inline_source = "const privateInline='never-persist-inline'; document.body.textContent=privateInline;"
    body['dom']['script_element_count'] = 2
    body['document_structure']['script_count'] = 2
    body['script_dom_binding'].update(
        dom_script_element_count=2, inspected_script_count=2, executable_script_count=2,
        runtime_script_count=2, matched_inline_count=1, unmatched_dom_count=0,
        unmatched_runtime_count=0)
    body['scripts'].append({
        'path': '/__dom__/inline-script/2.js',
        'source': inline_source,
        'source_kind': 'dom_inline_script',
    })
    task = store.create(body['origin'])
    try:
        _saved_task, payload, duplicate = store.record_browser_source(task['id'], body)
        assert duplicate is False
        inline_receipt = next(script for script in payload['scripts']
            if script.get('source_kind') == 'dom_inline_script')
        assert inline_receipt['source_kind'] == 'dom_inline_script'
        assert payload['coverage'] == 'parsed_main_frame_scripts'
        assert inline_source not in json.dumps(payload)
        graph = store.browser_target_graph(task['id'])
        inline_node = next(node for node in graph['nodes']
            if node['type'] == 'Script' and node.get('source_kind') == 'dom_inline_script')
        assert inline_node['path'] == '/__dom__/inline-script/2.js'
        report = store.report(task['id'])
        inline_report = next(script for script in report['analysis_evidence']['source']['captures'][0]['scripts']
            if script.get('source_kind') == 'dom_inline_script')
        assert inline_report['source_kind'] == 'dom_inline_script'
        serialized = json.dumps(report)
        assert inline_source not in serialized
        assert 'never-persist-inline' not in serialized
    finally:
        engine.dispose()


def test_inline_dom_script_provenance_round_trips_through_the_javascript_projection(tmp_path):
    """An inline DOM script must survive the persisted JavaScript re-projection.

    This is the contract that ``build_task_context`` depends on, and it was broken: the
    collector reports the same inline bytes twice -- once under the document path with no
    ``source_kind``, once under ``/__dom__/inline-script/N.js`` with
    ``source_kind='dom_inline_script'`` -- while the persisted re-projection accepted only
    ``runtime_url_missing_main_frame``.  Any page with an inline ``<script>`` therefore made
    the DeepSeek chat/plan endpoints return 500 instead of answering, which is a failure
    the operator sees as "the model is broken" rather than "an observation is missing".
    """
    engine = create_engine('sqlite:///' + str(tmp_path / 'inline-jsproj.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    body = capture()
    inline_source = "document.body.innerHTML = location.search;"
    body['dom']['script_element_count'] = 2
    body['document_structure']['script_count'] = 2
    body['script_dom_binding'].update(
        dom_script_element_count=2, inspected_script_count=2, executable_script_count=2,
        runtime_script_count=2, matched_inline_count=1, unmatched_dom_count=0,
        unmatched_runtime_count=0)
    body['scripts'].append({
        'path': '/__dom__/inline-script/2.js',
        'source': inline_source,
        'source_kind': 'dom_inline_script',
    })
    task = store.create(body['origin'])
    try:
        _saved_task, payload, duplicate = store.record_browser_source(task['id'], body)
        assert duplicate is False

        # (a) the live path, projecting from the raw bytes
        live = project_browser_javascript_capture(body, analyze_capture(body, body['origin']))
        assert live['source_coverage_class'] in {'complete', 'partial'}

        # (b) the persisted path -- what `build_task_context` actually calls
        persisted = project_persisted_browser_javascript_analysis(
            payload, expected_origin=body['origin'])
        assert persisted['captured_script_count'] == 2
        assert persisted['source_coverage_class'] in {'complete', 'partial'}

        # (c) widening the accepted kinds must not mean "accept anything"
        tampered = copy.deepcopy(payload)
        for script in tampered['scripts']:
            if script.get('source_kind'):
                script['source_kind'] = 'dom_external_script'
        with pytest.raises(ValueError):
            project_persisted_browser_javascript_analysis(
                tampered, expected_origin=body['origin'])
    finally:
        engine.dispose()


def test_task_graph_links_request_only_to_its_exact_persisted_page_capture(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'page-capture-edges.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    body = capture()
    task = store.create(body['origin'])
    try:
        store.record_browser_source(task['id'], body)
        store.record_browser_observations(task['id'], str(uuid.uuid4()), [
            {'kind': 'request', 'method': 'GET', 'path': '/unbound',
                'query_keys': [], 'resource_type': 'fetch', 'status': 200},
            {'kind': 'request', 'method': 'POST', 'path': '/api/action',
                'query_keys': [], 'resource_type': 'xhr', 'status': 200,
                'page_capture_id': body['capture_id'],
                'response_page_capture_id': body['capture_id']},
        ])
        observation_event = next(row for row in store.event_list(task['id'])
            if row['type'] == 'browser_observation_batch')
        assert observation_event['payload']['observations'][1]['response_page_capture_id'] == body['capture_id']
        with pytest.raises(TaskError, match='browser_observation_page_capture_not_in_task'):
            store.record_browser_observations(task['id'], str(uuid.uuid4()), [{
                'kind': 'request', 'method': 'GET', 'path': '/foreign',
                'query_keys': [], 'resource_type': 'fetch', 'status': 200,
                'page_capture_id': str(uuid.uuid4()),
            }])
        with pytest.raises(TaskError, match='invalid_browser_observation_page_capture_id'):
            store.record_browser_observations(task['id'], str(uuid.uuid4()), [{
                'kind': 'request', 'method': 'GET', 'path': '/malformed',
                'query_keys': [], 'resource_type': 'fetch', 'status': 200,
                'page_capture_id': 'not-a-uuid',
            }])
        with pytest.raises(TaskError, match='browser_observation_response_page_capture_not_in_task'):
            store.record_browser_observations(task['id'], str(uuid.uuid4()), [{
                'kind': 'request', 'method': 'POST', 'path': '/foreign-response',
                'query_keys': [], 'resource_type': 'document', 'status': 200,
                'response_page_capture_id': str(uuid.uuid4()),
            }])
        with pytest.raises(TaskError, match='invalid_browser_observation_response_page_capture_id'):
            store.record_browser_observations(task['id'], str(uuid.uuid4()), [{
                'kind': 'request', 'method': 'POST', 'path': '/malformed-response',
                'query_keys': [], 'resource_type': 'document', 'status': 200,
                'response_page_capture_id': 'not-a-uuid',
            }])

        graph = store.browser_target_graph(task['id'])
        page = next(node for node in graph['nodes'] if node['type'] == 'Page')
        assert page['capture_id'] == body['capture_id']
        requests = {node['path']: node['id'] for node in graph['nodes'] if node['type'] == 'Request'}
        frame_edges = [edge for edge in graph['edges']
            if edge['relation'] == 'CLIENT_OBSERVED_IN_CAPTURED_MAIN_FRAME']
        assert len(frame_edges) == 1
        assert frame_edges[0]['source'] == page['id']
        assert frame_edges[0]['target'] == requests['/api/action']
        assert frame_edges[0]['target'] != requests['/unbound']
        assert not any(edge['relation'] == 'SCRIPT_INITIATED_REQUEST' for edge in graph['edges'])
        assert store.browser_target_graph(task['id']) == graph
    finally:
        engine.dispose()


def test_desktop_response_page_binding_is_append_only_exact_and_projected(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'response-page-binding.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19793')
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store
    body = capture()
    observation_id = str(uuid.uuid4())
    request_batch = {'batch_id': str(uuid.uuid4()), 'observations': [{
        'kind': 'request', 'method': 'POST', 'path': '/profile', 'query_keys': [],
        'resource_type': 'mainFrame', 'status': 200, 'observation_id': observation_id,
    }]}
    try:
        with TestClient(app) as client:
            root = f"/api/audit/tasks/{task['id']}"
            assert client.post(root + '/observations', json=request_batch).status_code == 200
            capture_response = client.post(root + '/source-analysis', json=body)
            assert capture_response.status_code == 200
            binding_batch = {'batch_id': str(uuid.uuid4()), 'bindings': [{
                'observation_id': observation_id,
                'response_page_capture_id': body['capture_id'],
            }]}
            saved = client.post(root + '/response-page-bindings', json=binding_batch)
            assert saved.status_code == 200, saved.text
            assert saved.json()['classification'] == 'client_observation_not_vulnerability_evidence'
            assert saved.json()['task']['revision'] == 4
            assert client.post(root + '/response-page-bindings', json=binding_batch).json()['duplicate'] is True

            history = store.report(task['id'])['analysis_evidence']['http']['recent_observations']
            assert history[0]['response_page_capture_id'] == body['capture_id']
            assert 'observation_id' not in history[0]
            from app.browser_source_successor import build_successor
            from app.http_history_projection import project_task_http_history
            successor = build_successor(body, capture_response.json()['analysis'], store.get(task['id']),
                action_count=0, http_history=project_task_http_history(store, store.get(task['id'])))['record']
            assert successor['core_axes']['method'] == {
                'state': 'observed', 'value': 'post',
                'provenance': 'same_task_response_page_bound_document_request',
            }
            assert 'browser_http_history_field_response_page_binding=current_source_capture' in successor['context_tokens']
            graph = client.get(root + '/target-graph').json()
            assert any(edge['relation'] == 'COMMITTED_DOCUMENT_RESPONSE_FOR_CAPTURED_PAGE'
                for edge in graph['edges'])
            assert all('observation_id' not in node for node in graph['nodes'])
            persisted = store.event_list(task['id'])
            observation_event = next(row for row in persisted if row['type'] == 'browser_observation_batch')
            assert 'response_page_capture_id' not in observation_event['payload']['observations'][0]
            assert any(row['type'] == 'browser_response_page_binding_batch' for row in persisted)
            assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'

            unknown_capture = str(uuid.uuid4())
            bad = {'batch_id': str(uuid.uuid4()), 'bindings': [{
                'observation_id': observation_id, 'response_page_capture_id': unknown_capture,
            }]}
            assert client.post(root + '/response-page-bindings', json=bad).status_code == 409
            assert client.post(root + '/response-page-bindings', json={**binding_batch,
                'unexpected': True}).status_code == 422
        store.record_browser_source(task['id'], capture())
        with pytest.raises(TaskConflict, match='response_page_binding_already_recorded'):
            store.record_browser_response_page_bindings(task['id'], str(uuid.uuid4()), [{
                'observation_id': observation_id,
                'response_page_capture_id': str(uuid.uuid4()),
            }])
        with pytest.raises(TaskConflict, match='browser_observation_id_conflict'):
            store.record_browser_observations(task['id'], str(uuid.uuid4()), [{
                **request_batch['observations'][0], 'path': '/duplicate',
            }])
    finally:
        engine.dispose()


def test_form_submit_is_exact_task_relation_not_vulnerability_evidence(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'form-submit-relation.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19793')
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store
    request_page = capture()
    request_page['dom']['form_count'] = 1
    request_page['dom']['control_count'] = 2
    request_page['navigation']['form_action_shape'] = 'word_mixed'
    response_page = capture()
    response_page['page_path'] = '/profile-result'
    action_id = str(uuid.uuid4())
    post_observation_id = str(uuid.uuid4())
    get_observation_id = str(uuid.uuid4())
    action = {
        'action_id': action_id, 'event_type': 'submit', 'is_trusted': True,
        'target_tag': 'form', 'semantic_role': 'form', 'control_type': 'not_applicable',
        'control_state': 'not_applicable', 'form_method': 'post', 'form_control_count': 1,
        'form_required_count': 0, 'same_origin_form': 'yes', 'input_kind': 'not_applicable',
        'observed_at_ms': 1000, 'page_capture_id': request_page['capture_id'],
    }
    try:
        with TestClient(app) as client:
            root = f"/api/audit/tasks/{task['id']}"
            request_saved = client.post(root + '/source-analysis', json=request_page)
            response_saved = client.post(root + '/source-analysis', json=response_page)
            assert request_saved.status_code == response_saved.status_code == 200
            action_saved = client.post(root + '/browser-actions', json={
                'batch_id': str(uuid.uuid4()), 'records': [action],
            })
            assert action_saved.status_code == 200, action_saved.text
            observation_saved = client.post(root + '/observations', json={
                'batch_id': str(uuid.uuid4()), 'observations': [
                    {'kind': 'request', 'method': 'POST', 'path': '/submit', 'query_keys': [],
                     'resource_type': 'mainFrame', 'status': 200,
                     'page_capture_id': request_page['capture_id'], 'observation_id': post_observation_id},
                    {'kind': 'request', 'method': 'GET', 'path': '/method-mismatch', 'query_keys': [],
                     'resource_type': 'mainFrame', 'status': 200,
                     'page_capture_id': request_page['capture_id'], 'observation_id': get_observation_id},
                ],
            })
            assert observation_saved.status_code == 200, observation_saved.text
            with pytest.raises(TaskError, match='form_submission_binding_contract_mismatch'):
                store.record_browser_response_page_bindings(task['id'], str(uuid.uuid4()), [{
                    'observation_id': get_observation_id,
                    'response_page_capture_id': response_page['capture_id'],
                    'form_submission_state': 'matched_unique', 'form_submission_action_id': action_id,
                    'request_page_capture_id': request_page['capture_id'],
                }])

            binding = {
                'observation_id': post_observation_id,
                'response_page_capture_id': response_page['capture_id'],
                'form_submission_state': 'matched_unique',
                'form_submission_action_id': action_id,
                'request_page_capture_id': request_page['capture_id'],
            }
            saved = client.post(root + '/response-page-bindings', json={
                'batch_id': str(uuid.uuid4()), 'bindings': [binding],
            })
            assert saved.status_code == 200, saved.text
            assert saved.json()['classification'] == 'client_observation_not_vulnerability_evidence'
            assert client.post(root + '/response-page-bindings', json={
                'batch_id': str(uuid.uuid4()), 'bindings': [binding],
            }).json()['duplicate'] is True
            with pytest.raises(TaskConflict, match='response_page_binding_already_recorded'):
                store.record_browser_response_page_bindings(task['id'], str(uuid.uuid4()), [{
                    'observation_id': post_observation_id,
                    'response_page_capture_id': response_page['capture_id'],
                    'form_submission_state': 'not_observed',
                }])

            http = store.report(task['id'])['analysis_evidence']['http']
            post_event = next(row for row in http['recent_observations'] if row['path_shape'] == '/submit')
            assert post_event['form_submission_binding'] == 'matched_unique'
            assert post_observation_id not in json.dumps(http)
            from app.browser_source_successor import build_successor
            from app.http_history_projection import project_task_http_history
            successor = build_successor(response_page, response_saved.json()['analysis'], store.get(task['id']),
                action_count=0, http_history=project_task_http_history(store, store.get(task['id'])))['record']
            assert 'browser_http_history_field_form_submission_binding=matched_unique' in successor['context_tokens']
            for internal_id in (post_observation_id, action_id, request_page['capture_id'], response_page['capture_id']):
                assert internal_id not in json.dumps(successor)
            from app.deepseek_task_chat import build_task_context
            deepseek_context = build_task_context(store, store.get(task['id']))
            assert deepseek_context['browser_http_observations']['history_projection'][
                'recent_observations'][0]['form_submission_binding'] == 'matched_unique'
            assert 'browser_http_history_field_form_submission_binding=matched_unique' in deepseek_context[
                'latest_source_projection']['abstract_tokens']
            assert action_id not in json.dumps(deepseek_context)
            assert post_observation_id not in json.dumps(deepseek_context)

            graph = client.get(root + '/target-graph').json()
            requests = {node['path']: node for node in graph['nodes'] if node['type'] == 'Request'}
            interactions = {node['id'] for node in graph['nodes'] if node['type'] == 'Interaction'}
            relation_edges = [edge for edge in graph['edges']
                if edge['relation'] == 'FORM_SUBMIT_ASSOCIATED_WITH_DOCUMENT_REQUEST']
            assert len(relation_edges) == 1
            assert relation_edges[0]['source'] in interactions
            assert relation_edges[0]['target'] == requests['/submit']['id']
            assert graph['classification'] == 'observation_graph_not_vulnerability_verdict'
            assert action_id not in json.dumps(graph) and post_observation_id not in json.dumps(graph)
            assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'
    finally:
        engine.dispose()
