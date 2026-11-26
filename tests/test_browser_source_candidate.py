import hashlib
import json
import os
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.audit_task_store import AuditTaskStore, TaskConflict, TaskError, metadata
from app.audit_tasks_api import router, get_audit_store
from app import browser_source_candidate as candidate
from app.browser_source_analysis import analyze_capture
from app.browser_source_successor import build_successor


def capture():
    return {'capture_id':str(uuid.uuid4()), 'origin':'http://127.0.0.1:19793', 'page_path':'/',
        'dom':dict(element_count=3,form_count=0,control_count=0,link_count=0,script_element_count=1,inline_event_handler_count=0),
        'scripts':[{'path':'/observed.js','source':"function show(value){node.textContent=value;}"}],
        'omitted_script_count':0,
        'script_dom_binding':{'schema':'bba-script-dom-binding-v1',
            'state':'matched_by_url_and_source_fingerprint','dom_script_element_count':1,
            'inspected_script_count':1,'executable_script_count':1,'inert_script_count':0,
            'inventory_truncated_count':0,'source_unavailable_count':0,'runtime_script_count':1,
            'matched_inline_count':0,'matched_external_count':1,'unmatched_dom_count':0,
            'unmatched_runtime_count':0}}


def test_candidate_api_receipts_are_separate_idempotent_and_never_findings(tmp_path, monkeypatch):
    """Lifecycle unit test; injected prediction is NOT model capability evidence."""
    count=[]
    successor_records=[]
    def predict(scripts, *, successor_record, **_):
        count.append(True)
        successor_records.append(successor_record)
        return {'model_id':candidate.MODEL_ID,'checkpoint_sha256':candidate.CHECKPOINT_SHA,
            'architecture':candidate.ARCHITECTURE,'device':'cpu','training':False,
            'accuracy_evaluated':False,'execution_granted':False,'model_a_forward_count':0,
            'model_a_preflight':{'model_id':'bba-A-collector-coordinates-v2',
                'checkpoint_sha256':'c3b444587fa2175bcdcb4dec78a228453e030a849f7e55d9ee178385c305af1c',
                'input_sha256':successor_record['input_sha256'],'forward_count':0,
                'accuracy_evaluated':False,'promotion_allowed':False},
            'forward_count':1,'scripts':[{'source_sha256':hashlib.sha256(scripts[0]['source'].encode()).hexdigest(),
                'forward_count':1,'status':'forwarded','score':0.2,'input_sha256':'a'*64}]}
    monkeypatch.setattr(candidate,'forward_candidate',predict)
    engine=create_engine('sqlite:///'+str(tmp_path/'candidate.sqlite'))
    metadata.create_all(engine);store=AuditTaskStore(engine);task=store.create('http://127.0.0.1:19793')
    store.record_browser_observations(task['id'], str(uuid.uuid4()), [{
        'kind': 'request', 'method': 'GET', 'path': '/api/orders/12345678901234567890',
        'query_keys': ['q', 'access_token'], 'resource_type': 'xhr', 'status': 200,
        'response_shape': {
            'schema': 'bba-http-response-shape-v1', 'state': 'observed',
            'content_type_class': 'json', 'declared_length_bucket': '256-1023',
            'redirect_count': 0, 'redirect_statuses': [],
        },
    }])
    app=FastAPI();app.include_router(router);app.dependency_overrides[get_audit_store]=lambda:store
    body=capture();route=f"/api/audit/tasks/{task['id']}/source-model-b"
    try:
        with TestClient(app) as client:
            first=client.post(route,json=body)
            assert first.status_code==200,first.text
            assert first.json()['model_receipt']['forward_count']==1
            assert client.post(route,json=body).json()['duplicate'] is True
            store.control(task['id'],'start')
            assert client.post(route,json=body).json()['duplicate'] is True
            assert len(count)==1
            model_record=successor_records[0]
            assert model_record['schema']=='bba-whole-web-successor-input-v3'
            assert 'js_sink_category=dom_text_write' in model_record['context_tokens']
            assert 'javascript_surface_field_sink_category=dom_text_write' in model_record['context_tokens']
            assert 'browser_http_history_field_observation_scope=same_task_unbound' in model_record['context_tokens']
            assert 'browser_http_history_field_method=get' in model_record['context_tokens']
            assert 'browser_http_history_field_content_type_class=json' in model_record['context_tokens']
            assert '/api/orders' not in json.dumps(model_record)
            assert 'access_token' not in json.dumps(model_record)
        report=store.report(task['id'])
        assert report['model_receipts']==[]  # no fabricated baseline A/B pair
        assert len(report['browser_candidate_receipts'])==1
        assert report['verdict']['status']=='not_evaluated'
        assert store.action_list(task['id'])==[]
        assert store.get(task['id'])['config']['network_execution_enabled'] is False
        assert 'node.textContent' not in json.dumps(store.event_list(task['id']))
        with pytest.raises(TaskError,match='untrusted'):
            store.finish_browser_candidate(task['id'],{'body':first.json()['model_receipt'],'signature':'fake'})
        failed_task=store.create('http://127.0.0.1:19793')
        def unavailable(_, **__): raise candidate.CandidateError('source_capacity_exceeded')
        monkeypatch.setattr(candidate,'forward_candidate',unavailable)
        with TestClient(app) as client:
            route=f"/api/audit/tasks/{failed_task['id']}/source-model-b"
            failed_body=capture()
            assert client.post(route,json=failed_body).status_code==503
            assert client.post(route,json=failed_body).status_code==409
            assert store.event_list(failed_task['id'])[-1]['type']=='browser_candidate_failed'
            assert store.event_list(failed_task['id'])[-1]['payload']['reason']=='source_capacity_exceeded'
            failed_report=store.report(failed_task['id'])
            assert failed_report['browser_candidate_receipts']==[]
            assert failed_report['browser_candidate_failures']==[{
                'capture_id':failed_body['capture_id'],'reason':'source_capacity_exceeded',
                'task_id':failed_task['id']}]
        timeout_task=store.create('http://127.0.0.1:19793')
        def timed_out(_, **__): raise candidate.CandidateError('candidate_worker_timeout')
        monkeypatch.setattr(candidate,'forward_candidate',timed_out)
        timeout_body=capture()
        with TestClient(app) as client:
            route=f"/api/audit/tasks/{timeout_task['id']}/source-model-b"
            response=client.post(route,json=timeout_body)
            assert response.status_code==503 and response.json()['detail']=='candidate_worker_timeout'
            assert client.post(route,json=timeout_body).status_code==409
        timeout_event=store.event_list(timeout_task['id'])[-1]
        assert timeout_event['type']=='browser_candidate_failed'
        assert timeout_event['payload']['reason']=='candidate_worker_timeout'
        timeout_report=store.report(timeout_task['id'])
        assert timeout_report['browser_candidate_receipts']==[]
        assert timeout_report['verdict']['status']=='not_evaluated'
    finally:engine.dispose()


def test_oversized_script_returns_specific_safe_capacity_failure_before_model_load():
    # This synthetic input exercises only the worker's pre-check; the checkpoint
    # and Torch are never loaded, and no source is written to disk or diagnostics.
    oversized = 'x' * (candidate.MODEL_B_MAX_SCRIPT_BYTES + 1)
    with pytest.raises(candidate.CandidateError, match='source_capacity_exceeded'):
        candidate.forward_candidate([{'path':'/large.js','source':oversized}],
            successor_record={'input_sha256':'0' * 64})


def test_worker_timeout_is_bounded_and_reported_as_candidate_timeout(monkeypatch):
    seen={}
    def timeout(*args, **kwargs):
        seen['timeout']=kwargs.get('timeout')
        raise candidate.subprocess.TimeoutExpired(args[0], kwargs.get('timeout'))
    monkeypatch.setattr(candidate.subprocess,'run',timeout)
    with pytest.raises(candidate.CandidateError,match='candidate_worker_timeout'):
        candidate.forward_candidate([{'path':'/app.js','source':'safe'}],
            successor_record={'input_sha256':'0' * 64})
    assert seen['timeout']==candidate.MODEL_B_WORKER_TIMEOUT_SECONDS==120


def test_unknown_worker_failure_code_is_collapsed_without_leaking_diagnostics(monkeypatch):
    class Completed:
        returncode = 1
        stdout = json.dumps({'status':'failed','error_code':'PRIVATE_SOURCE_TEXT',
            'error_type':'ValueError'})
    monkeypatch.setattr(candidate.subprocess, 'run', lambda *args, **kwargs: Completed())
    with pytest.raises(candidate.CandidateError, match='candidate_worker_failed'):
        candidate.forward_candidate([{'path':'/app.js','source':'safe'}],
            successor_record={'input_sha256':'0' * 64})


def test_pending_or_failed_requests_are_not_automatically_reexecuted(tmp_path):
    engine=create_engine('sqlite:///'+str(tmp_path/'pending.sqlite'))
    metadata.create_all(engine);store=AuditTaskStore(engine);task=store.create('http://127.0.0.1:19793')
    body=capture();_,analysis,_=store.record_browser_source(task['id'],body)
    try:
        model_input=build_successor(body,analysis,store.get(task['id']),action_count=0)['record']
        assert store.claim_browser_candidate(task['id'],body['capture_id'],analysis['input_sha256'],model_input['input_sha256']) is None
        with pytest.raises(TaskConflict,match='pending_failed_or_unknown'):
            store.claim_browser_candidate(task['id'],body['capture_id'],analysis['input_sha256'],model_input['input_sha256'])
        store.fail_browser_candidate(task['id'],body['capture_id'],'arbitrary diagnostic text must not leak')
        assert store.event_list(task['id'])[-1]['payload']['reason']=='candidate_worker_failed'
        with pytest.raises(TaskConflict):
            store.claim_browser_candidate(task['id'],body['capture_id'],analysis['input_sha256'],model_input['input_sha256'])
        failed_report=store.report(task['id'])
        assert failed_report['browser_candidate_receipts']==[]
        assert failed_report['browser_candidate_failures']==[{
            'capture_id':body['capture_id'],'reason':'candidate_worker_failed','task_id':task['id']}]
    finally:engine.dispose()


@pytest.mark.skipif(os.environ.get('BBA_SOURCE_MODEL_E2E')!='1',reason='explicit real CPU candidate inference')
def test_real_checkpoint_forward_uses_current_source_not_dataset():
    body=capture()
    analysis=analyze_capture(body,body['origin'])
    successor=build_successor(body,analysis,{'config':{'max_actions':8}},action_count=0)['record']
    result=candidate.forward_candidate(body['scripts'],successor_record=successor)
    assert result['model_id']==candidate.MODEL_ID and result['checkpoint_sha256']==candidate.CHECKPOINT_SHA
    assert result['forward_count']==1 and result['scripts'][0]['forward_count']==1
    assert result['scripts'][0]['status']=='forwarded'
    assert result['device']=='cpu' and result['dataset_modules_loaded']==0 and result['optimizer_steps']==0
    assert result['accuracy_evaluated'] is False and result['promotion_allowed'] is False
    assert result['model_a_forward_count']==0
    assert result['model_a_preflight']['input_sha256']==successor['input_sha256']
    assert result['model_a_preflight']['forward_count']==0
    assert result['model_a_preflight']['readiness']=='blocked_input_vocabulary_and_untrained_rows'
    assert result['model_a_preflight']['unknown_token_count']>0
    assert result['model_a_preflight']['untrained_embedding_rows']==11898
    assert result['model_a_preflight']['optimizer_steps_for_new_rows']==0
    assert 'node.textContent' not in json.dumps(result)
