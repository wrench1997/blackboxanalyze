import hashlib
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.audit_local_adapter import LocalBrowserAdapter, PrototypeEffectBrowserAdapter
from app.audit_local_fixture import (LocalFixture, MATCHED_SUITE_SCRIPT, POST_DOM_SUITE_SCRIPT,
    PROTOTYPE_SUITE_SCRIPT)
from app.audit_runtime_contract import issue_preflight, seal_execution, _signature, digest
from app.audit_task_store import AuditTaskStore, TaskError, metadata
from app.audit_task_suite import evaluate_local_matched_suite
from app.audit_tasks_api import get_audit_store, router


@pytest.fixture
def fixture_target(monkeypatch):
    target = LocalFixture.__new__(LocalFixture)
    target.origin = 'http://127.0.0.1:18761'
    target.session_id = 'suite-bootstrap-session'
    target.script_sha256 = hashlib.sha256(MATCHED_SUITE_SCRIPT.encode()).hexdigest()
    target.fixture_profile='dom_matched_suite_v1'
    target.prototype_suite=False
    target.matched_suite = True
    target.attestation = {
        'session_id': target.session_id, 'container_id': 'suite-bootstrap-container',
        'image_id': 'node-test-image', 'network': 'none', 'readonly_root': True,
        'mounts': [], 'source_sha256': target.script_sha256,
        'fixture_profile':'dom_matched_suite_v1',
    }
    monkeypatch.setattr(target, 'verify', lambda: True)
    monkeypatch.setattr('app.audit_local_fixture.session_live', lambda *_: True)
    return target


def staged_suite(tmp_path, target, *, negative_violation=False, omit_lane=None,
                 visible_surface=False, duplicate_browser_context=False,
                 fixture_profile='dom_matched_suite_v1', missing_http_exchange=False):
    script=(PROTOTYPE_SUITE_SCRIPT if fixture_profile=='prototype_matched_suite_v1' else
        POST_DOM_SUITE_SCRIPT if fixture_profile=='dom_post_matched_suite_v1' else MATCHED_SUITE_SCRIPT)
    target.fixture_profile=fixture_profile
    target.prototype_suite=fixture_profile=='prototype_matched_suite_v1'
    target.script_sha256=hashlib.sha256(script.encode()).hexdigest()
    target.attestation={**target.attestation,'fixture_profile':fixture_profile,
        'source_sha256':target.script_sha256}
    engine = create_engine('sqlite:///' + str(tmp_path / 'suite.sqlite'))
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create(target.origin)
    store.record_browser_source(task['id'], {
        'capture_id': str(uuid.uuid4()), 'origin': target.origin, 'page_path': '/',
        'dom': {'element_count': 8, 'form_count': 1, 'control_count': 2,
            'link_count': 0, 'script_element_count': 1, 'inline_event_handler_count': 0},
        'scripts': [{'path': '/app.js', 'source': script}],
        'omitted_script_count': 0,
    })
    task = store.control(task['id'], 'start')
    receipts = []
    for slot in ('A', 'B'):
        body = {'kind': 'model_forward', 'slot': slot, 'forward_count': 1,
            'source_sha256': target.script_sha256}
        receipts.append({'body': body, 'signature': _signature(body)})
    grant = issue_preflight(task, target, receipts)
    task = store.transition(task['id'], 'discovering', preflight_receipt=grant)
    store.transition(task['id'], 'analyzing')
    store.transition(task['id'], 'validating')

    lane_roles = ({
        'candidate': 'prototype_submit_candidate',
        'reference': 'prototype_submit_reference',
        'negative': 'prototype_submit_hard_negative',
        'ASK': 'observe_only',
    } if target.prototype_suite else {
        'candidate': 'dom_submit_candidate',
        'reference': 'dom_submit_reference',
        'negative': 'dom_submit_hard_negative',
        'ASK': 'observe_only',
    })
    if target.prototype_suite:
        lane_sequence=['candidate','negative','candidate','reference','reference','negative','ASK']
    else:
        lane_sequence=['candidate','candidate','reference','reference','negative','negative','ASK']
    adapter = PrototypeEffectBrowserAdapter() if target.prototype_suite else LocalBrowserAdapter(None)
    action_index = 0
    for lane in lane_sequence:
        if lane == omit_lane:
            continue
        action_index += 1
        spec = adapter.specification(target, ask=lane == 'ASK',
            control='ask' if lane == 'ASK' else lane)
        action = store.propose_action(task['id'], f'suite:{lane}:{action_index}', spec)
        store.dispatch_local(task['id'], action['id'], grant)
        submitted = lane != 'ASK'
        positive = lane in {'candidate', 'reference'} or (lane == 'negative' and negative_violation)
        index = action_index
        if target.prototype_suite:
            attestation={
                'session_id':f'{index:032x}','container_id':f'{index:064x}',
                'image_id':'sha256:'+'a'*64,'target_implementation_sha256':'b'*64,
                'page_sha256':'c'*64,'source_sha256':target.script_sha256,'network':'none',
                'readonly_root':True,'mounts':[],'domain_state':'fresh_stateless_process',
                'reset_strategy':'new_container_and_browser_context_per_role',
                'fixture_profile':fixture_profile,
            }
        else:
            attestation={
                'container_id':f'fresh-container-{index}','image_id':'node-test-image',
                'target_implementation_sha256':'b'*64,'page_sha256':'c'*64,
                'source_sha256':target.script_sha256,'network':'none','readonly_root':True,
                'mounts':[],'fixture_profile':fixture_profile,
            }
        observation={
            'baseline':{'result_empty':True,'dialogs':0},'submitted':submitted,
            'dialog_count':0 if target.prototype_suite else 1 if positive else 0,
            'expected_dialog_matches':0 if target.prototype_suite else 1 if positive else 0,
            'result_text_is_canary':False if target.prototype_suite else lane=='negative' and not positive,
            'blocked_requests':0,'browser_source_sha256':target.script_sha256,
            'fresh_browser_context':True,'probe_nonce_sha256':f'{index:064x}',
        }
        if target.prototype_suite:
            observation.update(execution_surface='electron_visible_browserview',
                browser_context_ref=str(uuid.uuid4()),page_origin=target.origin,page_path='/',
                page_ready=True,browser_view_generation=index,browser_view_visible=True,
                source_response_status=200,source_response_redirected=False,
                form_present=True,input_present=True,mode_selector_present=True,
                form_mode='not_observed' if lane=='ASK' else 'safe' if lane=='negative' else 'unsafe',
                prototype_baseline={'state':'observed','object_prototype_changed':False,
                    'canary_inherited':False,'canary_own_property':False,
                    'global_prototype_unchanged':True},
                prototype_effect=({'state':'not_observed','object_prototype_changed':None,
                    'canary_inherited':None,'canary_own_property':None,
                    'global_prototype_unchanged':None} if lane=='ASK' else {
                    'state':'observed','object_prototype_changed':positive,
                    'canary_inherited':positive,'canary_own_property':False,
                    'global_prototype_unchanged':True}))
        if visible_surface:
            observation.update(execution_surface='electron_visible_browserview',
                browser_context_ref=('eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee'
                    if duplicate_browser_context else f'{index:08x}-eeee-4eee-8eee-{index:012x}'),
                browser_view_generation=1 if duplicate_browser_context else index)
        if fixture_profile=='dom_post_matched_suite_v1' and not (missing_http_exchange and index==1):
            observation['http_exchange']=({
                'state':'observed','method':'POST','route':'/echo','status_code':200,
                'redirected':False,'content_type':'application/json','request_bytes':24,
                'response_bytes':24,'request_sha256':'d'*64,'response_sha256':'e'*64,
                'raw_request_persisted':False,'raw_response_persisted':False,
            } if submitted else {
                'state':'not_observed','method':None,'route':None,'status_code':None,
                'redirected':None,'content_type':None,'request_bytes':None,'response_bytes':None,
                'request_sha256':None,'response_sha256':None,
                'raw_request_persisted':False,'raw_response_persisted':False,
            })
        receipt = seal_execution({
            'task_id': task['id'], 'action_id': action['id'],
            'spec_sha256': action['spec_sha256'], 'preflight_sha256': digest(grant['body']),
            'session_id': attestation['session_id'] if target.prototype_suite else f'fresh-session-{index}',
            'target_attestation': attestation,
            'observation': observation,
        })
        store.record_local_result(task['id'], action['id'], receipt)
    return engine, store, task


def make_api(store):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store
    return app


def test_task_api_grades_only_persisted_same_task_local_receipts(tmp_path, fixture_target):
    engine, store, task = staged_suite(tmp_path, fixture_target)
    try:
        with TestClient(make_api(store)) as client:
            response = client.post(f"/api/audit/tasks/{task['id']}/evaluate-local-matched-suite")
        assert response.status_code == 200, response.text
        result = response.json()
        assert result['status'] == 'completed_evaluation_only'
        assert result['model_detection_claim'] is False
        assert result['report']['task_status'] == 'completed'
        assert result['report']['verdict']['status'] == 'confirmed_positive'
        assert result['report']['verdict']['oracle_suite_schema'] == 'matched_control_suite_v1'
        assessment = result['report']['structured_effect_assessment']
        assert assessment['status'] == 'typed_effect_confirmed'
        assert assessment['vulnerability_finding_confirmed'] is False
        assert assessment['severity']['status'] == 'not_assessed'
        assert assessment['affected_location']['status'] == 'static_surface_correlated_not_dataflow_proven'
        assert assessment['affected_location']['candidates'][0]['surface'] == 'dom_markup_write'
        assert assessment['affected_location']['candidates'][0]['source_sha256'] == fixture_target.script_sha256
        assert len(result['report']['model_receipts']) == 0  # Synthetic receipts were not registered as model events.
        assert store.get(task['id'])['status'] == 'completed'
    finally:
        engine.dispose()


def test_post_dom_suite_requires_http_evidence_and_reports_transport_gate(tmp_path,fixture_target):
    engine,store,task=staged_suite(tmp_path,fixture_target,
        fixture_profile='dom_post_matched_suite_v1')
    try:
        with TestClient(make_api(store)) as client:
            response=client.post(f"/api/audit/tasks/{task['id']}/evaluate-local-matched-suite")
        assert response.status_code==200,response.text
        result=response.json()
        assert result['status']=='completed_evaluation_only'
        assert result['suite']['fixture_profile']=='dom_post_matched_suite_v1'
        assert result['suite']['http_transport_gate']=='passed'
        assert result['report']['verdict']['fixture_profile']=='dom_post_matched_suite_v1'
        assert result['report']['verdict']['http_transport_gate']=='passed'
        assert result['report']['structured_effect_assessment']['vulnerability_finding_confirmed'] is False
    finally:
        engine.dispose()


def test_post_dom_suite_missing_exchange_cannot_confirm(tmp_path,fixture_target):
    engine,store,task=staged_suite(tmp_path,fixture_target,
        fixture_profile='dom_post_matched_suite_v1',missing_http_exchange=True)
    try:
        with pytest.raises(TaskError,match='http_exchange_invalid'):
            evaluate_local_matched_suite(store,task['id'])
        assert store.get(task['id'])['status']=='validating'
        assert store.report(task['id'])['verdict']['status']=='not_evaluated'
    finally:
        engine.dispose()


def test_prototype_object_effect_suite_is_persisted_without_a_vulnerability_claim(tmp_path,fixture_target):
    engine,store,task=staged_suite(tmp_path,fixture_target,
        fixture_profile='prototype_matched_suite_v1')
    try:
        with TestClient(make_api(store)) as client:
            response=client.post(f"/api/audit/tasks/{task['id']}/evaluate-local-matched-suite")
        assert response.status_code==200,response.text
        result=response.json()
        assert result['status']=='completed_evaluation_only'
        verdict=result['report']['verdict']
        assert verdict['oracle_suite_schema']=='prototype_object_effect_suite_v1'
        assert verdict['effect_type']=='prototype_mutation_object_scoped'
        assert verdict['global_object_prototype_changed'] is False
        assessment=result['report']['structured_effect_assessment']
        assert assessment['status']=='typed_effect_confirmed'
        assert assessment['vulnerability_finding_confirmed'] is False
        assert assessment['impact']['status']=='evaluator_only'
        assert 'Object.prototype 未变化' in assessment['impact']['summary']
        assert 'textContent' not in assessment['remediation']['summary']
        assert store.get(task['id'])['status']=='completed'
    finally:
        engine.dispose()


def test_missing_suite_lane_does_not_confirm_or_finalize(tmp_path, fixture_target):
    engine, store, task = staged_suite(tmp_path, fixture_target, omit_lane='ASK')
    try:
        with TestClient(make_api(store)) as client:
            response = client.post(f"/api/audit/tasks/{task['id']}/evaluate-local-matched-suite")
        assert response.status_code == 409
        assert response.json()['detail'] == 'matched_suite_action_coverage_incomplete'
        assert store.get(task['id'])['status'] == 'validating'
        assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'
    finally:
        engine.dispose()


def test_hard_negative_effect_blocks_task_confirmation(tmp_path, fixture_target):
    engine, store, task = staged_suite(tmp_path, fixture_target, negative_violation=True)
    try:
        with TestClient(make_api(store)) as client:
            response = client.post(f"/api/audit/tasks/{task['id']}/evaluate-local-matched-suite")
        assert response.status_code == 200, response.text
        result = response.json()
        assert result['status'] == 'blocked'
        assert result['lane_statuses']['negative'] == 'confirmed_positive'
        assert result['model_detection_claim'] is False
        assert store.get(task['id'])['status'] == 'validating'
        assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'
    finally:
        engine.dispose()


def test_visible_suite_requires_unique_main_process_attested_contexts(tmp_path, fixture_target):
    engine, store, task = staged_suite(tmp_path, fixture_target,
        visible_surface=True, duplicate_browser_context=True)
    try:
        with TestClient(make_api(store)) as client:
            response = client.post(f"/api/audit/tasks/{task['id']}/evaluate-local-matched-suite")
        assert response.status_code == 200, response.text
        result = response.json()
        assert result['status'] == 'blocked'
        assert result['effect_gate'] == 'blocked'
        assert result['model_detection_claim'] is False
        assert store.get(task['id'])['status'] == 'validating'
        assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'
    finally:
        engine.dispose()


def test_local_fixture_matched_profile_is_an_explicit_disposable_variant(monkeypatch):
    monkeypatch.setattr('app.audit_local_fixture.docker', lambda *_: pytest.fail('Docker must not run'))
    with pytest.raises(ValueError, match='ambiguous_fixture_selection'):
        LocalFixture(matched_suite=True, guarded=True)
    with pytest.raises(ValueError, match='invalid_relay_port'):
        LocalFixture(relay_port=True)

