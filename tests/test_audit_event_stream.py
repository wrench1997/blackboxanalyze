import asyncio
import json
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from fastapi import FastAPI
from fastapi.testclient import TestClient
from app.audit_task_store import AuditTaskStore,metadata,TaskError
from app.audit_tasks_api import router,get_audit_store
from app.audit_event_stream import resume_cursor,stream_events

@pytest.fixture
def stream_client(tmp_path):
    e=create_engine('sqlite:///'+str(tmp_path/'sse.sqlite'));metadata.create_all(e);store=AuditTaskStore(e)
    app=FastAPI();app.include_router(router);app.dependency_overrides[get_audit_store]=lambda:store
    with TestClient(app) as c:yield c,store
    e.dispose()

def ended(store):
    task=store.create('http://127.0.0.1:18761');store.control(task['id'],'start');store.control(task['id'],'cancel')
    return task['id']

def test_sse_replay_and_resume(stream_client):
    c,store=stream_client;task=ended(store)
    response=c.get('/api/audit/tasks/'+task+'/events/stream')
    assert response.status_code==200 and response.headers['content-type'].startswith('text/event-stream')
    assert response.headers['cache-control']=='no-cache'
    assert [line for line in response.text.splitlines() if line.startswith('id:')]==['id: 1','id: 2','id: 3']
    resumed=c.get('/api/audit/tasks/'+task+'/events/stream',headers={'Last-Event-ID':'2'})
    assert 'id: 3\n' in resumed.text and 'id: 2\n' not in resumed.text
    assert 'event: audit_terminal' in resumed.text
    assert len(store.event_list(task))==3 and store.action_list(task)==[]

@pytest.mark.parametrize('header',['-1','abc','１','1\x00','9'*5000,str(2**63)])
def test_invalid_header(header):
    with pytest.raises(TaskError):resume_cursor(0,header)

def test_cursor_errors_and_missing_task(stream_client):
    c,s=stream_client;task=ended(s);url='/api/audit/tasks/'+task+'/events/stream'
    assert c.get(url+'?after=99').status_code==409
    assert c.get(url+'?after=1',headers={'Last-Event-ID':'2'}).status_code==400
    assert c.get('/api/audit/tasks/missing/events/stream').status_code==404
    assert c.get(url+'?after=-1').status_code==422

def test_storage_failure_does_not_emit_fake_cursor(stream_client,monkeypatch):
    c,s=stream_client;task=ended(s)
    def fail(*_):raise SQLAlchemyError('SECRET_DATABASE_DSN')
    monkeypatch.setattr(s,'event_list',fail)
    result=c.get('/api/audit/tasks/'+task+'/events/stream')
    assert 'audit_storage_unavailable' in result.text and 'SECRET' not in result.text
    assert 'id:' not in result.text and 'audit_terminal' not in result.text

def test_disconnect_stops_before_store_access():
    class Disconnected:
        async def is_disconnected(self):return True
    class NoReads:
        def event_list(self,*_):pytest.fail('disconnected stream must stop')
    async def run():return [frame async for frame in stream_events(NoReads(),'id',0,Disconnected())]
    assert asyncio.run(run())==['retry: 1000\n\n']

def test_backlog_drained_before_terminal(stream_client):
    c,s=stream_client;task=s.create('http://127.0.0.1:18761')['id'];s.control(task,'start')
    for _ in range(60):s.control(task,'pause');s.control(task,'resume')
    s.control(task,'cancel')
    text=c.get('/api/audit/tasks/'+task+'/events/stream').text
    ids=[int(line[4:]) for line in text.splitlines() if line.startswith('id: ')]
    assert ids==list(range(1,124)) and '"next_cursor":123' in text

def test_heartbeat_does_not_create_durable_event_ids():
    class Request:
        calls=0
        async def is_disconnected(self):self.calls+=1;return self.calls>1
    class Empty:
        def event_list(self,*_):return []
        def get(self,*_):return {'status':'preflight','revision':2}
    async def run():return [frame async for frame in stream_events(Empty(),'t',2,Request(),poll_seconds=0,heartbeat_seconds=0)]
    assert asyncio.run(run())==['retry: 1000\n\n',': heartbeat\n\n']
