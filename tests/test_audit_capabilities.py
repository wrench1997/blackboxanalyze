import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from app import audit_capabilities as capability_module
from app.audit_capabilities import _application_callsite_index, _asset, _bridge_handler_bindings, capabilities


@pytest.fixture
def inventory_root(tmp_path):
    (tmp_path / 'app').mkdir()
    (tmp_path / 'artifacts').mkdir()
    checkpoint = tmp_path / 'artifacts/browser.pt'
    checkpoint.write_bytes(b'fixture-checkpoint-not-pickle')
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (tmp_path / 'app/v601_browser_model.py').write_text(
        f'CHECKPOINT = ROOT / "artifacts/browser.pt"\nEXPECTED_SHA = "{digest}"\n', encoding='utf-8')
    (tmp_path / 'app/logic_pair_model.py').write_text('SCHEMA = "fixture-schema"\n', encoding='utf-8')
    return tmp_path


def test_missing_sources_are_explicit(tmp_path):
    result = capabilities(tmp_path)
    assert not any(x['present'] for x in result['source_inventory'].values())
    assert result['model_candidates'][0]['checkpoint']['status'] == 'unresolved'
    assert result['model_candidates'][1]['checkpoint']['status'] == 'missing'


def test_presence_is_not_loading(inventory_root):
    result = capabilities(inventory_root)
    cp = result['model_candidates'][0]['checkpoint']
    assert cp['status'] == 'present_runtime_unverified'
    assert cp['runtime_loaded'] is None
    assert cp['inventory_loaded'] is False and cp['inventory_forward_count'] == 0
    assert cp['hash_status'] == 'not_checked'
    assert result['model_slots_verified'] is False


def test_pinned_hash_matches_without_deserializing(inventory_root):
    result = capabilities(inventory_root, verify_checkpoint_hashes=True)
    cp = result['model_candidates'][0]['checkpoint']
    assert cp['hash_status'] == 'matched'
    assert cp['actual_sha256'] == cp['expected_sha256']
    assert result['checkpoint_deserialized'] is False


def test_corrupt_checkpoint_is_mismatch(inventory_root):
    (inventory_root / 'artifacts/browser.pt').write_bytes(b'changed')
    result = capabilities(inventory_root, verify_checkpoint_hashes=True)
    assert result['model_candidates'][0]['checkpoint']['hash_status'] == 'mismatch'
    assert result['model_executed'] is False


def test_unpinned_checkpoint_not_reported_verified(inventory_root):
    path = inventory_root / 'research/pg588_checkpoint_final.pt'
    path.parent.mkdir(); path.write_bytes(b'fixture')
    result = capabilities(inventory_root, verify_checkpoint_hashes=True)
    assert result['model_candidates'][3]['checkpoint']['hash_status'] == 'unpinned'


def test_path_escape_not_opened(inventory_root):
    cp = _asset(inventory_root.resolve(), '../other.pt', verify=True)
    assert cp['status'] == 'outside_workspace'
    assert cp['actual_sha256'] is None


def test_application_callsite_index_parses_direct_and_method_calls_without_importing(tmp_path):
    app = tmp_path / 'app'
    app.mkdir()
    (app / 'a.py').write_text(
        'run_active_lab_scan(route="/one")\n'
        'scanner.execute_active_probe_plan(mode="safe")\n'
        'scanner.run_active_lab_scan()\n'
        'execute_active_probe_plan()\n',
        encoding='utf-8',
    )
    (app / 'b.py').write_text(
        'run_active_lab_scan(timeout=2)\n'
        'TaskBoundBrowserHttpTransport(task_id="t")\n',
        encoding='utf-8',
    )

    index = _application_callsite_index(tmp_path)

    assert index['functions']['run_active_lab_scan'] == [
        {'relative_path': 'app/a.py', 'line': 1, 'keyword_names': ['route']},
        {'relative_path': 'app/b.py', 'line': 1, 'keyword_names': ['timeout']},
    ]
    assert index['functions']['TaskBoundBrowserHttpTransport'] == [
        {'relative_path': 'app/b.py', 'line': 2, 'keyword_names': ['task_id']},
    ]
    assert index['methods']['execute_active_probe_plan'] == [
        {'relative_path': 'app/a.py', 'line': 2, 'keyword_names': ['mode']},
    ]


def test_application_callsite_index_skips_unrelated_ast_parses(tmp_path, monkeypatch):
    app = tmp_path / 'app'
    app.mkdir()
    unrelated_source = 'value = 1\n' * 1000
    (app / 'unrelated.py').write_text(unrelated_source, encoding='utf-8')
    (app / 'comment_only.py').write_text(
        '# run_active_lab_scan is documented here, not called\nvalue = 1\n',
        encoding='utf-8',
    )
    (app / 'calls.py').write_text('run_active_lab_scan(route="/fixture")\n', encoding='utf-8')

    parsed_sources = []
    original_parse = capability_module.ast.parse

    def record_parse(source, *args, **kwargs):
        parsed_sources.append(source)
        return original_parse(source, *args, **kwargs)

    monkeypatch.setattr(capability_module.ast, 'parse', record_parse)
    index = _application_callsite_index(tmp_path)

    assert unrelated_source not in parsed_sources
    assert any('# run_active_lab_scan' in source for source in parsed_sources)
    assert index['functions']['run_active_lab_scan'] == [
        {'relative_path': 'app/calls.py', 'line': 1, 'keyword_names': ['route']},
    ]


def test_legacy_dispatch_map_is_bound_to_declared_methods_without_importing(tmp_path):
    source = tmp_path / 'bridge.py'
    source.write_text(
        'class DomainAIToolDispatcher:\n'
        '    def execute_tool(cls, name):\n'
        '        handler_map = {"real": cls._handle_real, "missing": cls._handle_missing}\n'
        '    def _handle_real(cls, args):\n'
        '        return args\n',
        encoding='utf-8',
    )

    assert _bridge_handler_bindings(source) == [
        {'tool_name': 'missing', 'handler_method': '_handle_missing', 'method_defined': False},
        {'tool_name': 'real', 'handler_method': '_handle_real', 'method_defined': True},
    ]


def test_source_constant_code_is_not_executed(inventory_root):
    sentinel = inventory_root / 'executed'
    (inventory_root / 'app/v601_browser_model.py').write_text(
        f'from pathlib import Path\nPath({str(sentinel)!r}).write_text("bad")\nCHECKPOINT = dynamic()\n', encoding='utf-8')
    result = capabilities(inventory_root)
    assert not sentinel.exists()
    assert result['model_candidates'][0]['checkpoint']['status'] == 'unresolved'


def test_snapshot_hash_is_reproducible(inventory_root):
    a = capabilities(inventory_root); b = capabilities(inventory_root)
    assert a == b
    digest = a.pop('snapshot_sha256')
    assert hashlib.sha256(json.dumps(a, sort_keys=True, separators=(',', ':')).encode()).hexdigest() == digest


def test_source_change_changes_snapshot(inventory_root):
    a = capabilities(inventory_root)['snapshot_sha256']
    (inventory_root / 'app/logic_pair_model.py').write_text('SCHEMA="changed"')
    assert capabilities(inventory_root)['snapshot_sha256'] != a


def test_desktop_workbench_inventory_does_not_promote_source_to_runtime_or_accuracy(inventory_root):
    result = capabilities(inventory_root)
    workbench = result['desktop_workbench']
    assert workbench['source_status'] == 'incomplete'
    assert workbench['components']['task_bound_deepseek_agent']['source_status'] == 'missing'
    assert workbench['components']['task_bound_deepseek_agent']['runtime_status'] == 'not_observed'
    assert workbench['components']['task_bound_deepseek_agent']['accuracy_status'] == 'not_applicable_to_source_inventory'
    assert workbench['legacy_agent_bridge']['status'] == 'unavailable'
    assert workbench['model_slots'] == {
        'registration_status': 'not_verified',
        'forward_status': 'not_observed',
        'accuracy_status': 'not_evaluated',
    }
    assert result['model_candidate_inventory_scope'].startswith('legacy_')
    assert result['gaps_scope'] == 'current_desktop_workbench_acceptance'
    assert result['deepseek']['inventory_scope'] == 'legacy_general_orchestrator_only'
    assert 'durable_website_task_controller' not in result['legacy_candidate_inventory_gaps']
    assert result['gaps'] == workbench['acceptance_gaps']
    assert workbench['target_scope'] == 'loopback_only_remote_targets_require_separate_authorization'
    assert 'explicit_authorized_remote_target_support' not in workbench['acceptance_gaps']
    assert workbench['whitebox_asset_adapters']['status'] == 'unavailable'


def test_current_desktop_workbench_sources_are_included_without_runtime_claims():
    result = capabilities()
    assert result['schema'] == 'bba-website-audit-capabilities-v2'
    workbench = result['desktop_workbench']
    assert workbench['source_status'] == 'present'
    for component in workbench['components'].values():
        assert component['source_status'] == 'present'
        assert component['runtime_status'] == 'not_observed'
        assert component['accuracy_status'] == 'not_applicable_to_source_inventory'
        assert all(row['sha256'] for row in component['sources'])
    source_map = result['source_inventory']
    assert source_map['app/browser_source_cpg.py']['present']
    assert source_map['app/browser_source_worker.py']['present']
    assert source_map['desktop/preload.cjs']['present']
    assert source_map['desktop/workbench.css']['present']


def test_whitebox_asset_adapter_inventory_separates_connected_and_pending_assets():
    inventory = capabilities()['desktop_workbench']['whitebox_asset_adapters']
    assert inventory['status'] == 'current'
    assert len(inventory['inventory_sha256']) == 64
    assets = {row['asset_id']: row for row in inventory['assets']}
    assert assets['repository_static_cpg']['adapter_status'] == 'task_adapter_partial'
    assert assets['route_cpg_scope_projection']['adapter_status'] == 'task_adapter_static_only'
    assert assets['joined_fixture_dispatch_proof']['adapter_status'] == 'fixture_adapter_only'
    assert assets['bsir_business_contracts']['adapter_status'] == 'candidate_task_adapter_unverified'
    assert assets['bsir_business_contracts']['runtime_status'] == 'not_observed'
    assert assets['bsir_business_contracts']['accuracy_status'] == 'not_evaluated'
    assert assets['library_contract_logic_evidence']['adapter_status'] == 'research_only_pending_adapter'
    assert assets['dependency_evaluation_bundles']['adapter_status'] == 'candidate_task_adapter_unverified'
    assert assets['dependency_evaluation_bundles']['runtime_status'] == 'not_observed'
    assert assets['dependency_evaluation_bundles']['accuracy_status'] == 'not_evaluated'
    assert assets['repair_candidates']['adapter_status'] == 'legacy_candidate_pending_adapter'
    assert all(row['runtime_status'] == 'not_observed' for row in assets.values())
    assert all(row['accuracy_status'] == 'not_evaluated' for row in assets.values())
    assert assets['repository_static_cpg']['present_source_file_count'] == assets['repository_static_cpg']['source_file_count']


def test_legacy_bridge_tools_are_separated_from_task_bound_planner_tools():
    inventory = capabilities()['desktop_workbench']['legacy_agent_bridge']
    assert inventory['status'] == 'parsed'
    assert {'deep_cpg_symbolic_audit', 'cross_file_taint_tracer', 'adaptive_probe_mutate',
        'execute_multi_step_exploit_chain'} <= set(inventory['legacy_bridge_tools'])
    assert set(inventory['task_bound_desktop_tools']) == {
        'analyze_current_page', 'inspect_http_history', 'navigate_safe_link',
        'query_source_candidates', 'run_authorized_preflight',
    }
    assert {'deep_cpg_symbolic_audit', 'cross_file_taint_tracer',
        'adaptive_probe_mutate'} <= set(inventory['not_directly_exposed_to_task_planner'])
    assert inventory['runtime_status'] == 'not_observed'
    assert inventory['accuracy_status'] == 'not_evaluated'
    assert inventory['source_handler_binding_status'] == 'all_tool_names_bound_to_methods'
    assert inventory['source_handler_defined_count'] == 8
    assert inventory['source_handler_unbound_tools'] == []
    assert len(inventory['source_handler_bindings']) == 8
    assert all(row['method_defined'] for row in inventory['source_handler_bindings'])
    migration = inventory['tool_migration_map']
    assert {row['tool_name'] for row in migration} == set(inventory['legacy_bridge_tools'])
    assert all(row['planner_exposed'] is False for row in migration)
    assert all(row['route_status'] == 'declared_in_goal_doc' and row['desktop_route']
        for row in migration)
    assert all(row['runtime_status'] == 'not_observed' and row['accuracy_status'] == 'not_evaluated'
        for row in migration)


def test_active_probe_engine_and_browser_transport_are_reported_as_composed_but_unobserved():
    workbench = capabilities()['desktop_workbench']
    assert workbench['components']['active_probe_engine_and_typed_lab_oracle']['source_status'] == 'present'
    assert workbench['components']['task_bound_browser_http_transport']['source_status'] == 'present'
    binding = workbench['active_probe_binding']
    assert binding['status'] == 'task_worker_preflight_adapter_composed'
    assert len(binding['active_scanner_callsites']) == 2
    assert len(binding['production_active_scanner_callsites']) == 1
    assert len(binding['supporting_task_adapter_callsites']) == 1
    site = binding['production_active_scanner_callsites'][0]
    assert site['relative_path'] == 'app/main.py'
    assert 'http_transport' not in site['keyword_names']
    assert binding['supporting_task_adapter_callsites'][0]['relative_path'] == \
        'app/audit_active_probe_task.py'
    assert 'http_transport' in binding['supporting_task_adapter_callsites'][0]['keyword_names']
    assert binding['task_worker_adapter_route_callsites'][0]['relative_path'] == \
        'app/audit_preflight_worker.py'
    adapter_site = next(row for row in binding['task_adapter_scanner_callsites']
        if row['relative_path'] == 'app/audit_local_adapter.py')
    assert 'broker' in adapter_site['keyword_names']
    assert binding['task_scanner_transport_factory_callsites'][0]['relative_path'] == \
        'app/audit_active_probe_task.py'
    assert binding['task_bound_transport_constructor_callsites'] == []
    assert len(binding['task_bound_get_transport_factory_callsites']) == 1
    assert binding['task_bound_get_transport_factory_callsites'][0]['relative_path'] == \
        'app/audit_active_probe_task.py'
    assert binding['get_only_executor_contract'] == 'present_task_worker_composed_source_only'
    assert binding['get_only_executor_scope'] == \
        'operator_confirmed_dom_matched_suite_and_active_probe_sql_get_loopback_only'
    assert binding['separate_sql_post_executor_contract'] == \
        'present_exact_fixture_source_only'
    assert binding['separate_sql_post_executor_scope'] == \
        'operator_confirmed_active_probe_sql_post_fixture_exact_form_and_route_allowlist'
    assert len(binding['task_bound_sql_post_transport_factory_callsites']) == 1
    assert binding['task_bound_sql_post_transport_factory_callsites'][0]['relative_path'] == \
        'app/audit_active_probe_task.py'
    assert 'DeepSeek-backed POST planning' in binding['target_contract_gap']
    assert binding['task_planner_exposes_active_scan'] is False
    assert binding['runtime_status'] == 'not_observed'
    assert binding['accuracy_status'] == 'not_evaluated'


def test_no_network_training_or_credentials(inventory_root, monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'secret-sentinel')
    result = capabilities(inventory_root)
    assert result['network_actions'] == 0 and result['training_started'] is False
    assert result['deepseek']['credentials_read'] is False
    assert 'secret-sentinel' not in json.dumps(result)


def test_import_does_not_import_torch():
    result = subprocess.run([sys.executable, '-c',
        'import sys; import app.audit_capabilities; assert "torch" not in sys.modules'],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_fastapi_endpoint_is_inventory_not_execution(monkeypatch, inventory_root):
    from fastapi.testclient import TestClient
    from app.main import app
    expected = capabilities(inventory_root)
    monkeypatch.setattr('app.audit_capabilities.capabilities', lambda: expected)
    response = TestClient(app).get('/api/audit/capabilities')
    assert response.status_code == 200
    assert response.json() == expected
