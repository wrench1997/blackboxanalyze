import json
import subprocess

import pytest

from app import repository_whitebox as whitebox


TASK = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa'
OTHER_TASK = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb'
SELECTION = 'cccccccc-cccc-4ccc-8ccc-cccccccccccc'
AUTHORIZATION = {'authorization_id': 'eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee',
    'confirmed': True, 'confirmation_surface': 'native_main_dialog'}
FILES = [
    {'path': 'controllers/wallet_api.py', 'source': '''
from services.wallet_service import WalletService
def handle_withdraw_request(user_input_id, amount):
    service = WalletService()
    return service.process_withdrawal(user_input_id, amount)
'''},
    {'path': 'services/wallet_service.py', 'source': '''
from repos.account_repo import AccountRepo
class WalletService:
    def process_withdrawal(self, acc_id, amount):
        repo = AccountRepo()
        return repo.deduct_balance(acc_id, amount)
'''},
    {'path': 'repos/account_repo.py', 'source': '''
class AccountRepo:
    def deduct_balance(self, acc_id, amount):
        return db.execute("SYNTHETIC_PRIVATE_MARKER", amount, acc_id)
'''},
]
JS_FILES = [
    {'path': 'src/index.js', 'source': "import { relay } from './service.js';\nexport function handle(request) { return relay(request); }"},
    {'path': 'src/service.js', 'source': "import { persist } from './repo.js';\nexport function relay(input) { return persist(input); }"},
    {'path': 'src/repo.js', 'source': 'export function persist(value) { return db.save(value); }'},
]
BUSINESS_FILES = [
    {'path': 'controllers/wallet_api.py', 'source': '''
# SECRET_BSIR_SOURCE_MARKER
from services.wallet_service import WalletService
def handle_withdraw(session_user, user_id, amount):
    service = WalletService()
    return service.withdraw(session_user, user_id, amount)
'''},
    {'path': 'services/wallet_service.py', 'source': '''
from repos.account_repo import AccountRepo
class WalletService:
    def withdraw(self, session_user, user_id, amount):
        if amount <= 0: raise ValueError()
        if amount > 1000: raise ValueError()
        return AccountRepo().deduct_balance(session_user.tenant_id, user_id, amount)
'''},
    {'path': 'repos/account_repo.py', 'source': '''
class AccountRepo:
    def deduct_balance(self, tenant_id, user_id, amount):
        doc = db.fetch_object(user_id, tenant_id=tenant_id)
        doc.balance -= amount
        db.save(doc)
'''}
]


def test_real_cross_file_worker_binds_snapshot_without_returning_source():
    result = whitebox.analyze_selection(TASK, SELECTION, FILES, timeout=30)
    assert result['status'] == 'static_candidate_analysis', result
    assert result['binding']['task_id'] == TASK
    assert result['graph']['files_analyzed'] == 3
    assert result['graph']['call_edges'] >= 2
    assert result['taint_paths']
    assert result['coverage']['state'] == 'partial'
    assert result['coverage']['path_semantics'] == 'directed_dfg_param_return_edges_only'
    assert {row['state'] for row in result['file_coverage']} == {'parsed'}
    exact_paths = [row for row in result['taint_paths']
                   if row['evidence_kind'] == 'ordered_cpg_path' and row['evidence_state'] == 'complete']
    assert exact_paths
    path = exact_paths[0]
    assert path['path_nodes'][0]['file_path'] == path['source_file']
    assert path['path_nodes'][-1]['file_path'] == path['sink_file']
    assert len(path['ordered_relations']) == len(path['path_nodes']) - 1
    assert all(edge['relation'] in {'DFG', 'PARAM_IN', 'RETURN'} for edge in path['ordered_relations'])
    assert path['guard_coverage'] == 'not_semantically_evaluated'
    assert len(path['evidence_hash']) == 64
    assert result['evidence_path_count'] == result['complete_path_count'] + result['incomplete_path_count']
    assert any(row['state'] == 'parsed' and row['parameter_edges'] > 0
               for row in result['cross_file_call_bindings'])
    assert any(row['rule_id'] == 'SEC-LOGIC-003' for row in result['logic_candidates'])
    assert result['finding_authority'] is False
    assert result['accuracy_evaluated'] is False
    assert result['independent_oracle'] == 'not_evaluated'
    assert 'SYNTHETIC_PRIVATE_MARKER' not in json.dumps(result)
    assert all('source' not in row for row in result['binding']['files'])


def test_business_contract_candidate_is_coordinate_only_and_never_a_verdict():
    result = whitebox.analyze_selection(TASK, SELECTION, BUSINESS_FILES, timeout=30)
    assert result['status'] == 'static_candidate_analysis', result
    assert result['schema'] == 'bba-repository-whitebox-candidate-v4'
    evidence = result['business_contract_evidence']
    assert evidence['schema'] == 'bba-business-contract-source-evidence-v1'
    assert evidence['state'] == 'static_candidates_only_not_evaluated'
    assert evidence['candidate_count'] >= 1
    candidate = evidence['candidates'][0]
    assert candidate['classification'] == 'static_candidate'
    assert candidate['evidence_state'] == 'incomplete'
    assert len(candidate['evidence_hash']) == 64
    assert len({span['file_path'] for span in candidate['evidence_spans']}) >= 2
    encoded_business = json.dumps(evidence)
    assert 'SECRET_BSIR_SOURCE_MARKER' not in encoded_business
    for forbidden in ('proved_violation', 'proved_safe', 'SEC-CONTRACT-', 'suggested_patch', 'code_snippet'):
        assert forbidden not in encoded_business
    assert result['finding_authority'] is False
    assert result['independent_oracle'] == 'not_evaluated'


def test_zero_business_candidates_stay_not_evaluated_not_safe():
    result = whitebox.analyze_selection(TASK, SELECTION, [
        {'path': 'src/ping.py', 'source': 'def ping():\n    return 1\n'},
    ], timeout=30)
    assert result['status'] == 'static_candidate_analysis', result
    evidence = result['business_contract_evidence']
    assert evidence['state'] == 'static_candidates_only_not_evaluated'
    assert evidence['candidate_count'] == 0
    assert evidence['candidates'] == []
    assert result['finding_authority'] is False
    assert result['independent_oracle'] == 'not_evaluated'


def test_tampered_business_contract_evidence_hash_invalidates_entire_receipt(monkeypatch):
    real = whitebox.analyze_selection(TASK, SELECTION, BUSINESS_FILES, timeout=30)
    candidate = real['business_contract_evidence']['candidates'][0]
    candidate['evidence_hash'] = '0' * 64
    monkeypatch.setattr(whitebox.subprocess, 'run', lambda *args, **kwargs:
        subprocess.CompletedProcess(args[0], 0, json.dumps(real).encode(), b''))
    rejected = whitebox.analyze_selection(TASK, SELECTION, BUSINESS_FILES, timeout=30)
    assert rejected['status'] == 'incomplete'
    assert rejected['reason'] == 'analysis_worker_invalid_receipt'
    assert rejected['binding']['selection_sha256'] == real['binding']['selection_sha256']


def test_javascript_package_adapter_preserves_exact_cross_module_paths_without_source_text():
    result = whitebox.analyze_selection(TASK, SELECTION, JS_FILES, timeout=30)
    assert result['status'] == 'static_candidate_analysis', result
    assert result['evidence_path_count'] >= 1
    assert result['complete_path_count'] >= 1
    assert any(row['reason'] == 'package_adapter_binding' and row['parameter_edges'] > 0
               for row in result['cross_file_call_bindings'])
    path = next(row for row in result['taint_paths']
                if row['evidence_kind'] == 'ordered_cpg_path' and row['evidence_state'] == 'complete')
    assert {node['file_path'] for node in path['path_nodes']} >= {'src/index.js', 'src/service.js', 'src/repo.js'}
    assert len(path['ordered_relations']) == len(path['path_nodes']) - 1
    assert all(node['file_path'] in {row['file_path'] for row in result['file_coverage']}
               for node in path['path_nodes'])
    assert 'db.save(value)' not in json.dumps(result)


def test_syntax_error_is_a_per_file_failure_while_other_file_coverage_survives():
    result = whitebox.analyze_selection(TASK, SELECTION, [
        {'path': 'broken.py', 'source': 'def broken(:\n    pass\n'},
        {'path': 'valid.py', 'source': 'def valid(value):\n    return value\n'},
    ], timeout=30)
    assert result['status'] == 'static_candidate_analysis', result
    coverage = {row['file_path']: row for row in result['file_coverage']}
    assert coverage['broken.py']['state'] == 'failed'
    assert 'python_syntax_error' in coverage['broken.py']['diagnostic_codes']
    assert coverage['valid.py']['state'] == 'parsed'
    assert result['coverage']['files_failed'] == 1 and result['coverage']['files_parsed'] == 1


def test_guard_relations_are_reported_as_unassessed_control_context():
    result = whitebox.analyze_selection(TASK, SELECTION, [{
        'path': 'guarded.py',
        'source': 'def run(request):\n    if request:\n        return db.execute(request)\n    return None\n',
    }], timeout=30)
    assert result['status'] == 'static_candidate_analysis', result
    path = next(row for row in result['taint_paths']
                if row['evidence_kind'] == 'ordered_cpg_path')
    assert path['guard_coverage'] == 'not_semantically_evaluated'
    assert path['guard_relations']
    assert all(row['assessment'] == 'not_evaluated' for row in path['guard_relations'])
    assert all(row['relation'] in {'control_dependency', 'cfg_dominates'}
               for row in path['guard_relations'])
    assert all(row['predicate_shape'] == 'identifier_or_truthiness'
               for row in path['guard_relations'])
    assert any(row['path_definition_relation'] == 'shared_path_definition'
               for row in path['guard_relations'])
    assert all(row['comparison_operators'] == [] for row in path['guard_relations'])


def test_unrelated_guard_is_a_negative_control_for_path_definition_overlap():
    result = whitebox.analyze_selection(TASK, SELECTION, [{
        'path': 'unrelated_guard.py',
        'source': ('def run(request, feature_enabled):\n'
                   '    if feature_enabled:\n'
                   '        return db.execute(request)\n'
                   '    return None\n'),
    }], timeout=30)
    assert result['status'] == 'static_candidate_analysis', result
    path = next(row for row in result['taint_paths']
                if row['evidence_kind'] == 'ordered_cpg_path')
    assert path['guard_relations']
    assert all(row['path_definition_relation'] == 'no_shared_path_definition'
               for row in path['guard_relations'])
    assert all(row['assessment'] == 'not_evaluated' for row in path['guard_relations'])


def test_tampered_guard_structure_invalidates_the_ordered_path_hash(monkeypatch):
    real = whitebox.analyze_selection(TASK, SELECTION, [{
        'path': 'guard_hash.py',
        'source': 'def run(request):\n    if request is not None:\n        return db.execute(request)\n    return None\n',
    }], timeout=30)
    path = next(row for row in real['taint_paths'] if row['evidence_kind'] == 'ordered_cpg_path')
    path['guard_relations'][0]['path_definition_relation'] = 'unknown'
    monkeypatch.setattr(whitebox.subprocess, 'run', lambda *args, **kwargs:
        subprocess.CompletedProcess(args[0], 0, json.dumps(real).encode(), b''))
    rejected = whitebox.analyze_selection(TASK, SELECTION, [{
        'path': 'guard_hash.py',
        'source': 'def run(request):\n    if request is not None:\n        return db.execute(request)\n    return None\n',
    }], timeout=30)
    assert rejected['status'] == 'incomplete'
    assert rejected['reason'] == 'analysis_worker_invalid_receipt'


def test_unavailable_language_adapter_is_retained_as_file_diagnostic(monkeypatch):
    import builtins
    from app.cpg_engine.global_cpg import ProjectCPGBuilder
    from app.repository_whitebox_evidence import collect_repository_evidence

    files = [{'path': 'src/main.go', 'source': 'package main\n'}]
    binding, selected = whitebox.validate_selection(TASK, SELECTION, files)
    real_import = builtins.__import__
    def unavailable_import(name, *args, **kwargs):
        if name == 'app.cpg_engine.universal_cpg':
            raise ImportError('synthetic adapter dependency failure')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', unavailable_import)
    graph = ProjectCPGBuilder().build_from_files(selected)
    evidence = collect_repository_evidence(binding, selected, graph, [])
    row = evidence['file_coverage'][0]
    assert row['state'] == 'failed'
    assert row['diagnostic_codes'] == ['adapter_dependency_unavailable']
    assert evidence['coverage']['files_failed'] == 1


def test_ambiguous_cross_file_argument_stays_incomplete_without_binding_edges():
    from app.cpg_engine.global_cpg import ProjectCPGBuilder
    from app.repository_whitebox_evidence import _python_cross_file_relations

    graph = ProjectCPGBuilder().build_from_files({
        'entry.py': 'from sink import persist\ndef handle(request):\n    return persist(request + "x")\n',
        'sink.py': 'def persist(value):\n    return db.execute(value)\n',
    })
    relations, audits = _python_cross_file_relations(graph)
    assert audits
    assert any(row['state'] == 'incomplete' and row['reason'] == 'non_identifier_argument_not_proven'
               for row in audits)
    assert not any(row['source_file'] == 'entry.py' and row['target_file'] == 'sink.py'
                   for row in relations)


def test_snapshot_digest_changes_with_task_or_source_and_is_order_independent():
    first, _ = whitebox.validate_selection(TASK, SELECTION, FILES)
    reordered, _ = whitebox.validate_selection(TASK, SELECTION, list(reversed(FILES)))
    other_task, _ = whitebox.validate_selection(OTHER_TASK, SELECTION, FILES)
    changed, _ = whitebox.validate_selection(TASK, SELECTION,
        [dict(FILES[0], source=FILES[0]['source'] + '\n# changed'), *FILES[1:]])
    assert first == reordered
    assert first['selection_sha256'] != other_task['selection_sha256']
    assert first['selection_sha256'] != changed['selection_sha256']


@pytest.mark.parametrize('path', ['../secret.py', '/absolute.py', 'a/../b.py', 'C:/secret.py',
                                  'a\\b.py', 'a//b.py', 'script.PY', 'secrets.env'])
def test_selection_rejects_unsafe_or_unsupported_paths(path):
    with pytest.raises(ValueError, match='invalid_source_path'):
        whitebox.validate_selection(TASK, SELECTION, [{'path': path, 'source': 'x'}])


def test_duplicate_or_oversized_selection_fails_closed():
    with pytest.raises(ValueError, match='duplicate_source_path'):
        whitebox.validate_selection(TASK, SELECTION,
            [{'path': 'a.py', 'source': ''}, {'path': 'A.py', 'source': ''}])
    with pytest.raises(ValueError, match='source_selection_capacity_exceeded'):
        whitebox.validate_selection(TASK, SELECTION,
            [{'path': 'a.py', 'source': 'x' * (whitebox.MAX_FILE_BYTES + 1)}])


def test_worker_timeout_is_incomplete_without_source(monkeypatch):
    def timed_out(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 1)
    monkeypatch.setattr(whitebox.subprocess, 'run', timed_out)
    result = whitebox.analyze_selection(TASK, SELECTION, FILES, timeout=1)
    assert result['status'] == 'incomplete' and result['reason'] == 'analysis_worker_timeout'
    assert 'SYNTHETIC_PRIVATE_MARKER' not in json.dumps(result)


def test_worker_cannot_add_untrusted_fields_or_claim_confirmation(monkeypatch):
    real = whitebox.analyze_selection(TASK, SELECTION, FILES, timeout=30)
    real['finding_authority'] = True
    real['raw_source'] = 'SYNTHETIC_PRIVATE_MARKER'
    monkeypatch.setattr(whitebox.subprocess, 'run', lambda *args, **kwargs:
        subprocess.CompletedProcess(args[0], 0, json.dumps(real).encode(), b''))
    result = whitebox.analyze_selection(TASK, SELECTION, FILES, timeout=30)
    assert result['status'] == 'incomplete'
    assert result['reason'] == 'analysis_worker_invalid_receipt'
    assert 'SYNTHETIC_PRIVATE_MARKER' not in json.dumps(result)


def test_worker_cannot_rebind_an_ordered_node_to_another_selected_file(monkeypatch):
    real = whitebox.analyze_selection(TASK, SELECTION, FILES, timeout=30)
    row = next((item for item in real.get('taint_paths', [])
                if item.get('evidence_kind') == 'ordered_cpg_path'), None)
    if row is None:
        pytest.skip('fixture did not produce an ordered path in this parser version')
    row['path_nodes'][0]['file_path'] = row['sink_file']
    monkeypatch.setattr(whitebox.subprocess, 'run', lambda *args, **kwargs:
        subprocess.CompletedProcess(args[0], 0, json.dumps(real).encode(), b''))
    result = whitebox.analyze_selection(TASK, SELECTION, FILES, timeout=30)
    assert result['status'] == 'incomplete'
    assert result['reason'] == 'analysis_worker_invalid_receipt'


def test_task_api_binds_real_analysis_without_persisting_source(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from app.audit_task_store import AuditTaskStore, metadata
    from app.audit_tasks_api import get_audit_store, router

    engine = create_engine('sqlite:///' + (tmp_path / 'tasks.sqlite').as_posix())
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19793')
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_audit_store] = lambda: store
    body = {'selection_id': SELECTION, 'source_authorization': AUTHORIZATION, 'files': FILES}
    try:
        with TestClient(app) as client:
            missing_authorization = {'selection_id': SELECTION, 'files': FILES}
            assert client.post(f"/api/audit/tasks/{task['id']}/repository-source-analysis",
                json=missing_authorization).status_code == 422
            response = client.post(f"/api/audit/tasks/{task['id']}/repository-source-analysis", json=body)
            assert response.status_code == 200, response.text
            result = response.json()
            assert result['analysis']['status'] == 'static_candidate_analysis'
            assert result['analysis']['binding']['task_id'] == task['id']
            assert result['analysis']['graph']['call_edges'] >= 2
            assert result['duplicate'] is False
            second = client.post(f"/api/audit/tasks/{task['id']}/repository-source-analysis", json=body)
            assert second.status_code == 200 and second.json()['duplicate'] is True
            changed = {'selection_id': SELECTION, 'source_authorization': AUTHORIZATION,
                'files': [dict(FILES[0], source='changed'), *FILES[1:]]}
            assert client.post(f"/api/audit/tasks/{task['id']}/repository-source-analysis", json=changed).status_code == 409
        recorded = store.event_list(task['id'])
        assert [event['type'] for event in recorded].count('repository_source_analysis') == 1
        assert 'SYNTHETIC_PRIVATE_MARKER' not in json.dumps(recorded)
        assert store.report(task['id'])['verdict']['status'] == 'not_evaluated'
    finally:
        engine.dispose()


def test_task_change_during_analysis_rejects_stale_result(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from app.audit_task_store import AuditTaskStore, TaskConflict, metadata

    engine = create_engine('sqlite:///' + (tmp_path / 'tasks.sqlite').as_posix())
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    task = store.create('http://127.0.0.1:19793')
    actual = whitebox.analyze_selection
    def mutate_then_return(task_id, selection_id, files):
        result = actual(task_id, selection_id, files)
        store.control(task_id, 'start')
        return result
    monkeypatch.setattr(whitebox, 'analyze_selection', mutate_then_return)
    try:
        with pytest.raises(TaskConflict, match='repository_source_task_changed'):
            store.record_repository_source(task['id'], SELECTION, FILES,
                source_authorization=AUTHORIZATION)
        assert not any(row['type'] == 'repository_source_analysis' for row in store.event_list(task['id']))
    finally:
        engine.dispose()


def test_repository_source_is_allowed_in_source_only_and_joined_lanes_but_not_website_only(tmp_path):
    from sqlalchemy import create_engine
    from app.audit_task_store import AuditTaskStore, TaskError, metadata

    engine = create_engine('sqlite:///' + (tmp_path / 'lanes.sqlite').as_posix())
    metadata.create_all(engine)
    store = AuditTaskStore(engine)
    try:
        source = store.create(lane_mode='source_only')
        _, analysis, duplicate = store.record_repository_source(source['id'], SELECTION, FILES,
            source_authorization=AUTHORIZATION)
        assert analysis['status'] == 'static_candidate_analysis'
        assert duplicate is False
        assert store.get(source['id'])['target_origin'] is None

        website = store.create('http://127.0.0.1:19793/', lane_mode='website_only')
        with pytest.raises(TaskError, match='repository_source_requires_source_or_joined_lane'):
            store.record_repository_source(website['id'], SELECTION, FILES,
                source_authorization=AUTHORIZATION)

        joined = store.create('http://127.0.0.1:19793/', lane_mode='joined')
        _, analysis, duplicate = store.record_repository_source(joined['id'], SELECTION, FILES,
            source_authorization=AUTHORIZATION)
        assert analysis['status'] == 'static_candidate_analysis'
        assert duplicate is False
    finally:
        engine.dispose()
