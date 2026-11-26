"""Isolated SQLite contention probe; never opens the application's database."""
import multiprocessing
import json
import queue
import uuid
import pytest

from sqlalchemy import create_engine

from app.audit_task_store import AuditTaskStore, metadata
from app.production_web_mode import ProductionScopeContract


def _consume(database, task_id, scope_id, start, results, kind):
    engine = create_engine('sqlite:///' + database, connect_args={'timeout': 3})
    store = AuditTaskStore(engine)
    results.put(('ready', None))
    try:
        if not start.wait(20):
            results.put(('timeout', None))
            return
        receipt = (store.consume_scope_navigation if kind == 'navigation' else store.consume_scope_request)(task_id, scope_id, str(uuid.uuid4()))
        results.put(('accepted', receipt['scope_navigations_used' if kind == 'navigation' else 'scope_requests_used']))
    except Exception as error:
        # Contending SQLite writers may fail closed with a revision or lock
        # error. Do not retry: retain the actual classification for the parent.
        results.put(('rejected', type(error).__name__ + ':' + str(error).splitlines()[0][:120]))
    finally:
        engine.dispose()


def _append_browser_event(database, task_id, start, results, kind):
    engine = create_engine('sqlite:///' + database, connect_args={'timeout': 5})
    store = AuditTaskStore(engine)
    results.put(('ready', kind))
    try:
        if not start.wait(20):
            results.put(('timeout', kind)); return
        if kind == 'action':
            record = {'action_id': str(uuid.uuid4()), 'event_type': 'click', 'is_trusted': True,
                'target_tag': 'button', 'semantic_role': 'button', 'control_type': 'button',
                'control_state': 'not_applicable', 'form_method': 'not_applicable',
                'form_control_count': 0, 'form_required_count': 0, 'same_origin_form': 'not_applicable',
                'input_kind': 'not_applicable', 'observed_at_ms': 1}
            saved, duplicate = store.record_browser_actions(task_id, str(uuid.uuid4()), [record])
        else:
            observation = {'kind': 'request', 'method': 'GET', 'path': '/fixture', 'query_keys': [],
                'resource_type': 'XHR', 'status': 200, 'observation_id': str(uuid.uuid4())}
            saved, duplicate = store.record_browser_observations(task_id, str(uuid.uuid4()), [observation])
        results.put(('accepted', kind, saved['revision'], duplicate))
    except Exception as error:
        results.put(('rejected', kind, type(error).__name__ + ':' + str(error).splitlines()[0][:120]))
    finally:
        engine.dispose()


def test_browser_action_and_observation_writes_share_sqlite_order_across_processes(tmp_path):
    database = str(tmp_path / 'browser-mixed.sqlite').replace('\\', '/')
    engine = create_engine('sqlite:///' + database); metadata.create_all(engine)
    store = AuditTaskStore(engine); task = store.create('http://127.0.0.1:18761')
    context = multiprocessing.get_context('spawn'); start, results = context.Event(), context.Queue()
    processes = [context.Process(target=_append_browser_event, args=(database, task['id'], start, results, kind))
                 for kind in ('action', 'observation', 'action', 'observation')]
    try:
        for process in processes: process.start()
        ready = [results.get(timeout=60) for _ in processes]
        assert all(item[0] == 'ready' for item in ready), ready
        start.set(); outcomes = [results.get(timeout=30) for _ in processes]
        for process in processes: process.join(timeout=15)
        rows = store.event_list(task['id'])
        report = {'outcomes': outcomes, 'exit_codes': [process.exitcode for process in processes],
                  'event_types': [row['type'] for row in rows], 'final_revision': store.get(task['id'])['revision']}
        with (tmp_path / 'browser-mixed-report.json').open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
        assert all(process.exitcode == 0 for process in processes), report
        assert all(item[0] == 'accepted' and item[3] is False for item in outcomes), report
        assert len({item[2] for item in outcomes}) == 4, report
        assert report['event_types'].count('browser_action_batch') == 2, report
        assert report['event_types'].count('browser_observation_batch') == 2, report
    finally:
        start.set()
        for process in processes:
            if process.is_alive(): process.terminate()
            if process.pid: process.join(timeout=10)
        results.close(); engine.dispose()


@pytest.mark.parametrize('kind', ['navigation', 'request'])
def test_scope_budget_never_overgrants_across_sqlite_processes(tmp_path, kind):
    database = str(tmp_path / 'isolated.sqlite').replace('\\', '/')
    engine = create_engine('sqlite:///' + database)
    metadata.create_all(engine)
    scope = ProductionScopeContract(scope_id=str(uuid.uuid4()), authorization_reference='LOCAL-CONTENTION-FIXTURE',
        base_origins=('http://fixture.test:18761',), dns_pins={'http://fixture.test:18761': ('127.0.0.1',)},
        allow_private_network=True, max_depth=1, max_requests=2).to_mapping()
    store = AuditTaskStore(engine)
    task = store.create('http://fixture.test:18761/', scope_contract=scope, lane_mode='website_only')
    context = multiprocessing.get_context('spawn')
    start, results = context.Event(), context.Queue()
    processes = [context.Process(target=_consume, args=(database, task['id'], scope['scope_id'], start, results, kind)) for _ in range(4)]
    try:
        for process in processes:
            process.start()
        for _ in processes:
            assert results.get(timeout=60) == ('ready', None)
        start.set()
        outcomes = [results.get(timeout=30) for _ in processes]
        for process in processes:
            process.join(timeout=15)
        status = (store.scope_navigation_budget_status if kind == 'navigation' else store.scope_budget_status)(task['id'], scope['scope_id'])
        used_key, remaining_key = (('scope_navigations_used', 'scope_navigations_remaining') if kind == 'navigation' else ('scope_requests_used', 'scope_requests_remaining'))
        event_type = 'scope_navigation_consumed' if kind == 'navigation' else 'scope_request_consumed'
        audit_count = len([row for row in store.event_list(task['id']) if row['type'] == event_type])
        report = tmp_path / 'contention-report.json'
        with report.open('x', encoding='utf-8') as stream:
            json.dump({'outcomes': outcomes, 'process_exit_codes': [process.exitcode for process in processes],
                       'kind': kind, 'used': status[used_key], 'remaining': status[remaining_key],
                       'audit_events': audit_count}, stream, indent=2)
        print(f'contention report: {report}')
        assert all(process.exitcode == 0 for process in processes), outcomes
        assert all(kind in {'accepted', 'rejected'} for kind, _ in outcomes), outcomes
        for outcome_kind, value in outcomes:
            if outcome_kind == 'rejected':
                assert value in {'TaskConflict:revision_conflict', 'TaskConflict:scope_navigation_budget_exhausted', 'TaskConflict:scope_request_budget_exhausted',
                                 'OperationalError:(sqlite3.OperationalError) database is locked'}, outcomes
        accepted = [value for kind, value in outcomes if kind == 'accepted']
        assert len(accepted) == 2, outcomes
        assert len(accepted) == len(set(accepted)), outcomes
        assert status[used_key] == len(accepted)
        assert status[remaining_key] == 2 - len(accepted)
        assert audit_count == len(accepted)
    finally:
        start.set()
        for process in processes:
            if process.is_alive():
                process.terminate()
            if process.pid:
                process.join(timeout=10)
        results.close()
        engine.dispose()


def test_request_and_navigation_reservations_share_sqlite_write_order(tmp_path):
    database = str(tmp_path / 'mixed.sqlite').replace('\\', '/')
    engine = create_engine('sqlite:///' + database); metadata.create_all(engine)
    scope = ProductionScopeContract(scope_id=str(uuid.uuid4()), authorization_reference='LOCAL-CONTENTION-FIXTURE',
        base_origins=('http://fixture.test:18761',), dns_pins={'http://fixture.test:18761': ('127.0.0.1',)},
        allow_private_network=True, max_depth=1, max_requests=2).to_mapping()
    store = AuditTaskStore(engine)
    task = store.create('http://fixture.test:18761/', scope_contract=scope, lane_mode='website_only')
    context = multiprocessing.get_context('spawn'); start, results = context.Event(), context.Queue()
    processes = [context.Process(target=_consume, args=(database, task['id'], scope['scope_id'], start, results, kind))
                 for kind in ('navigation', 'request', 'navigation', 'request')]
    try:
        for process in processes:
            process.start()
        for _ in processes:
            assert results.get(timeout=60) == ('ready', None)
        start.set(); outcomes = [results.get(timeout=30) for _ in processes]
        for process in processes:
            process.join(timeout=15)
        request_budget = store.scope_budget_status(task['id'], scope['scope_id'])
        navigation_budget = store.scope_navigation_budget_status(task['id'], scope['scope_id'])
        report = tmp_path / 'mixed-contention-report.json'
        with report.open('x', encoding='utf-8') as stream:
            json.dump({'outcomes': outcomes, 'process_exit_codes': [process.exitcode for process in processes],
                       'request_used': request_budget['scope_requests_used'],
                       'navigation_used': navigation_budget['scope_navigations_used']}, stream, indent=2)
        print(f'mixed contention report: {report}')
        assert all(process.exitcode == 0 for process in processes), outcomes
        assert all(kind == 'accepted' for kind, _ in outcomes), outcomes
        assert request_budget['scope_requests_used'] == 2
        assert navigation_budget['scope_navigations_used'] == 2
    finally:
        start.set()
        for process in processes:
            if process.is_alive():
                process.terminate()
            if process.pid:
                process.join(timeout=10)
        results.close(); engine.dispose()
