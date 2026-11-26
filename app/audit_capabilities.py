"""Read-only A0 inventory. File presence is never model execution evidence.

No model imports, checkpoint deserialization, environment reads or network calls.
The inventory describes source bindings; runtime readiness needs later receipts.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'bba-website-audit-capabilities-v2'
SOURCE_FILES = (
    'app/main.py', 'app/audit_capabilities.py',
    'app/deepseek_orchestrator.py', 'app/agent_bridge.py',
    'app/local_server.py', 'app/v601_browser_model.py',
    'app/logic_pair_model.py', 'app/pg417_pipeline.py',
    'extension/sidepanel.js', 'extension/manifest.json',
    # Current Windows workbench path. Keep these source bindings separate from
    # the legacy extension/research-model candidates below.
    'desktop/main.cjs', 'desktop/preload.cjs', 'desktop/renderer.js',
    'desktop/workbench.css', 'desktop/agent-turn-runner.js',
    'desktop/task-client.cjs', 'desktop/policy.cjs', 'desktop/task-browser-session.cjs',
    'desktop/browser-interception.cjs', 'desktop/task-browser-http.cjs',
    'desktop/manual-http-replay.cjs',
    'desktop/task-report-export.cjs', 'desktop/http-observation.cjs',
    'desktop/dependency-selection.cjs',
    'app/audit_tasks_api.py', 'app/audit_task_store.py', 'app/dependency_snapshot.py',
    'app/deepseek_task_planner.py', 'app/deepseek_task_chat.py',
    'app/browser_source_analysis.py', 'app/browser_source_successor.py',
    'app/browser_source_worker.py', 'app/browser_source_cpg.py',
    'app/browser_source_flow.py', 'app/agent_bridge.py',
    'app/repository_route_analysis.py', 'app/joined_route_dispatch.py',
    'app/repository_evidence_projection.py', 'app/repository_whitebox.py',
    'app/repository_whitebox_worker.py', 'app/repository_whitebox_evidence.py',
    'app/joined_evidence_binding.py',
    'app/cpg_engine/global_cpg.py', 'app/cpg_engine/universal_cpg.py',
    'app/cpg_engine/ast_dataflow.py', 'app/cpg_engine/taint_engine.py',
    'app/cpg_engine/bsir_projector.py', 'app/cpg_engine/business_security_ir.py',
    'app/cpg_engine/business_contracts.py', 'app/cpg_engine/library_contract_ir.py',
    'app/cpg_engine/library_contract_solver.py', 'app/cpg_engine/semantic_logic_evidence.py',
    'app/cpg_engine/javascript_package.py', 'app/pg584_dependency_bundle.py',
    'app/dependency_complete_regions.py', 'app/logic_agent/repair_planner.py',
    'app/logic_agent/js_package_repair_planner.py', 'app/pg417_auto_remediator.py',
    'research/bba_route_cpg_scope_association_v1.schema.json',
    'research/whitebox_asset_adapter_inventory_v1.json',
    'research/analysis_trace_cve_catalog_v1.json',
    'app/audit_preflight_worker.py', 'app/audit_browser_execution.py',
    'app/audit_browser_http_execution.py', 'app/audit_browser_http_transport.py',
    'app/audit_independent_oracle.py', 'app/audit_fixture_profiles.py',
    'app/audit_active_probe_task.py', 'app/audit_local_adapter.py',
    'app/audit_strategy_registry.py', 'app/audit_local_fixture.py',
    'app/lab_active_probe.py', 'app/codex_vuln_lab_adapter.py',
    'app/layered_ir_tokenizer.py',
)

DESKTOP_WORKBENCH_COMPONENTS = {
    'desktop_shell': (
        'desktop/main.cjs', 'desktop/preload.cjs', 'desktop/renderer.js',
        'desktop/workbench.css', 'desktop/policy.cjs',
    ),
    'task_controller_and_store': (
        'desktop/task-client.cjs', 'app/audit_tasks_api.py', 'app/audit_task_store.py',
    ),
    'task_bound_deepseek_agent': (
        'desktop/agent-turn-runner.js', 'app/deepseek_task_planner.py',
        'app/deepseek_task_chat.py',
    ),
    'browser_and_http_observation': (
        'desktop/task-browser-session.cjs', 'desktop/browser-interception.cjs',
        'desktop/manual-http-replay.cjs', 'desktop/http-observation.cjs',
        'app/browser_source_analysis.py', 'app/browser_source_successor.py',
        'app/browser_source_worker.py', 'app/browser_source_cpg.py',
        'app/browser_source_flow.py',
    ),
    'legacy_tools_and_task_planner': (
        'app/agent_bridge.py', 'app/deepseek_task_planner.py',
    ),
    'controlled_execution_and_independent_oracle': (
        'app/audit_preflight_worker.py', 'app/audit_browser_execution.py',
        'app/audit_browser_http_execution.py', 'app/audit_independent_oracle.py',
    ),
    'active_probe_engine_and_typed_lab_oracle': (
        'app/lab_active_probe.py', 'app/codex_vuln_lab_adapter.py',
        'app/audit_active_probe_task.py', 'app/audit_fixture_profiles.py',
        'app/audit_local_fixture.py', 'app/audit_local_adapter.py',
        'app/audit_strategy_registry.py', 'app/audit_preflight_worker.py',
        'app/layered_ir_tokenizer.py',
    ),
    'task_bound_browser_http_transport': (
        'app/audit_browser_http_transport.py', 'app/audit_browser_http_execution.py',
        'app/audit_active_probe_task.py', 'desktop/task-browser-http.cjs',
        'desktop/task-client.cjs',
    ),
    'task_report_export': (
        'desktop/task-report-export.cjs', 'app/audit_task_store.py',
    ),
    'joined_source_route_dispatch': (
        'app/repository_route_analysis.py', 'app/repository_evidence_projection.py',
        'app/joined_evidence_binding.py', 'app/joined_route_dispatch.py',
        'app/audit_task_store.py', 'app/audit_tasks_api.py',
        'desktop/task-report-export.cjs', 'desktop/renderer.js',
    ),
}

# These are the documented desktop migration routes for legacy bridge tools.
# They describe intent only; the capability response keeps runtime and accuracy
# status separate so the UI cannot present a migration note as a live capability.
LEGACY_TOOL_DESKTOP_ROUTES = {
    'deep_cpg_symbolic_audit': (
        '浏览器实际交付的页面脚本走源码分析/CPG；后端源码仅在用户选择 source bundle 后分析。'),
    'cross_file_taint_tracer': (
        '可选后端仓库分析；没有后端源码时不阻断网站检测，也不声称服务端覆盖。'),
    'diagnose_whitebox_guard_weaknesses': (
        '作为 source-bound 静态 guard 候选，与 CPG/source-sink 证据并列；不是漏洞确认。'),
    'autonomous_custom_model_inspect': (
        '显示当前 Model A/B 身份、输入与 task-bound forward receipt；不接受旧桥接分数替代。'),
    'query_experience_bank': (
        '可选只读 advisory；仅使用来源可追溯且经审阅的条目。'),
    'mcts_ast_remediate': (
        '仅作为用户选择的修复候选；不自动写入用户文件，修复后需重新分析验证。'),
    'adaptive_probe_mutate': (
        '由可信 registry 选择 opaque variant_ref，再由本地授权 preflight/adapter 执行。'),
    'execute_multi_step_exploit_chain': (
        '拆为固定 disposable fixture lanes；每条有状态链独立 fresh reset、对照与 typed oracle。'),
}


def _top_level_values(source: Path) -> dict[str, ast.expr]:
    if not source.is_file():
        return {}
    try:
        tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    except (SyntaxError, UnicodeError):
        return {}
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            values[node.target.id] = node.value
    return values


def _resolve_string_set(node: ast.expr | None, values: dict[str, ast.expr], seen=None):
    """Resolve only string/set literals and their top-level aliases; never eval code."""
    seen = set() if seen is None else seen
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Name):
        if node.id in seen or node.id not in values:
            return None
        return _resolve_string_set(values[node.id], values, seen | {node.id})
    if isinstance(node, (ast.Set, ast.Tuple, ast.List)):
        result = set()
        for item in node.elts:
            resolved = _resolve_string_set(item, values, seen)
            if resolved is None:
                return None
            result.update(resolved)
        return result
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and
            node.func.id == 'frozenset' and len(node.args) == 1 and not node.keywords):
        return _resolve_string_set(node.args[0], values, seen)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        left = _resolve_string_set(node.left, values, seen)
        right = _resolve_string_set(node.right, values, seen)
        return left | right if left is not None and right is not None else None
    return None


def _bridge_tool_names(source: Path) -> list[str] | None:
    values = _top_level_values(source)
    node = values.get('OPENAI_TOOL_DEFINITIONS')
    try:
        definitions = ast.literal_eval(node) if node is not None else None
    except (ValueError, TypeError):
        return None
    if not isinstance(definitions, list):
        return None
    names = []
    for row in definitions:
        function = row.get('function') if isinstance(row, dict) else None
        name = function.get('name') if isinstance(function, dict) else None
        if not isinstance(name, str) or not name or name in names:
            return None
        names.append(name)
    return sorted(names)


def _bridge_handler_bindings(source: Path) -> list[dict[str, Any]] | None:
    """Read the legacy dispatch map and method declarations without importing code."""
    if not source.is_file():
        return None
    try:
        tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    except (SyntaxError, UnicodeError, OSError):
        return None
    dispatcher = next((node for node in tree.body if isinstance(node, ast.ClassDef)
                       and node.name == 'DomainAIToolDispatcher'), None)
    if dispatcher is None:
        return None
    methods = {node.name for node in dispatcher.body
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    execute = next((node for node in dispatcher.body if isinstance(node, ast.FunctionDef)
                    and node.name == 'execute_tool'), None)
    if execute is None:
        return None
    handler_map = None
    for node in execute.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'handler_map' for target in node.targets
        ):
            handler_map = node.value
            break
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id == 'handler_map':
            handler_map = node.value
            break
    if not isinstance(handler_map, ast.Dict) or len(handler_map.keys) != len(handler_map.values):
        return None
    bindings = []
    for key, value in zip(handler_map.keys, handler_map.values):
        try:
            tool_name = ast.literal_eval(key)
        except (ValueError, TypeError):
            return None
        if (not isinstance(tool_name, str) or not tool_name or
                not isinstance(value, ast.Attribute) or
                not isinstance(value.value, ast.Name) or value.value.id != 'cls'):
            return None
        bindings.append({
            'tool_name': tool_name,
            'handler_method': value.attr,
            'method_defined': value.attr in methods,
        })
    names = [row['tool_name'] for row in bindings]
    if len(names) != len(set(names)):
        return None
    return sorted(bindings, key=lambda row: row['tool_name'])


def _task_planner_tool_names(source: Path) -> list[str] | None:
    values = _top_level_values(source)
    resolved = _resolve_string_set(values.get('ALLOWED_TOOLS'), values)
    return sorted(resolved) if resolved else None


def _application_callsite_index(root: Path) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Index direct app-source calls in one AST pass, without importing code."""
    function_names = {
        'run_active_lab_scan',
        'run_task_bound_sql_active_probe',
        'task_bound_browser_get_transport',
        'task_bound_browser_sql_post_transport',
        'TaskBoundBrowserHttpTransport',
    }
    method_names = {'execute_active_probe_plan'}
    functions = {name: [] for name in function_names}
    methods = {name: [] for name in method_names}
    app_root = root / 'app'
    if not app_root.is_dir():
        return {'functions': functions, 'methods': methods}
    callsite_names = function_names | method_names
    for path in sorted(app_root.glob('*.py')):
        try:
            source = path.read_text(encoding='utf-8-sig')
            # Most of the research tree is unrelated to these application
            # entry points. A literal-name prefilter is lossless here: every
            # AST Name/Attribute we collect must contain that exact identifier
            # in the source. Scan every application file so newly added
            # callsites remain discoverable, but avoid parsing and walking
            # hundreds of files that cannot contain one.
            if not any(name in source for name in callsite_names):
                continue
            tree = ast.parse(source)
        except (SyntaxError, UnicodeError, OSError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            names = None
            if isinstance(node.func, ast.Name) and node.func.id in function_names:
                names = functions
                name = node.func.id
            elif isinstance(node.func, ast.Attribute) and node.func.attr in method_names:
                names = methods
                name = node.func.attr
            if names is not None:
                names[name].append({
                    'relative_path': path.relative_to(root).as_posix(),
                    'line': node.lineno,
                    'keyword_names': sorted(keyword.arg for keyword in node.keywords
                                            if keyword.arg is not None),
                })
    return {'functions': functions, 'methods': methods}


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _whitebox_asset_inventory(root: Path, source_inventory: dict[str, dict]) -> dict:
    """Project the append-only, read-only source/adapter register without importing assets."""
    relative = 'research/whitebox_asset_adapter_inventory_v1.json'
    path = root / relative
    base = {'schema': 'bba-whitebox-asset-adapter-inventory-v1',
            'status': 'unavailable', 'inventory_sha256': None, 'assets': [],
            'counts_by_adapter_status': {}}
    if not path.is_file():
        return base
    try:
        document = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {**base, 'status': 'contract_invalid'}
    if (not isinstance(document, dict) or
            set(document) != {'schema', 'version', 'policy', 'assets'} or
            document.get('schema') != base['schema'] or document.get('version') != 1 or
            document.get('policy') != 'append_only_asset_ids; source_presence_is_not_runtime_or_accuracy_evidence' or
            not isinstance(document.get('assets'), list) or len(document['assets']) > 32):
        return {**base, 'status': 'contract_invalid'}
    asset_ids = set()
    projected = []
    counts = {}
    for row in document['assets']:
        required = {'asset_id', 'label', 'adapter_status', 'entrypoints',
            'implementation_sources', 'scope', 'limits', 'runtime_status', 'accuracy_status'}
        if (not isinstance(row, dict) or set(row) != required or
                not isinstance(row.get('asset_id'), str) or not row['asset_id'] or
                len(row['asset_id']) > 80 or row['asset_id'] in asset_ids or
                not isinstance(row.get('label'), str) or len(row['label']) > 180 or
                row.get('adapter_status') not in {
                    'task_adapter_partial', 'task_adapter_static_only', 'fixture_adapter_only',
                    'research_only_pending_adapter', 'legacy_candidate_pending_adapter',
                    'candidate_task_adapter_unverified'} or
                row.get('runtime_status') != 'not_observed' or
                row.get('accuracy_status') != 'not_evaluated' or
                not isinstance(row.get('scope'), str) or len(row['scope']) > 500 or
                not isinstance(row.get('entrypoints'), list) or
                not isinstance(row.get('implementation_sources'), list) or
                not isinstance(row.get('limits'), list) or
                not all(isinstance(value, str) and 0 < len(value) <= 220
                    for values in (row['entrypoints'], row['implementation_sources'], row['limits'])
                    for value in values)):
            return {**base, 'status': 'contract_invalid'}
        paths = list(dict.fromkeys(row['entrypoints'] + row['implementation_sources']))
        if any(relative_path not in source_inventory for relative_path in paths):
            return {**base, 'status': 'contract_invalid'}
        asset_ids.add(row['asset_id'])
        counts[row['adapter_status']] = counts.get(row['adapter_status'], 0) + 1
        bound_sources = [source_inventory[source_path] | {'relative_path': source_path}
                         for source_path in paths]
        present_count = sum(source.get('present') is True for source in bound_sources)
        projected.append({
            'asset_id': row['asset_id'], 'label': row['label'],
            'adapter_status': row['adapter_status'], 'scope': row['scope'],
            'limits': row['limits'], 'entrypoints': row['entrypoints'],
            'source_files': bound_sources, 'source_file_count': len(bound_sources),
            'present_source_file_count': present_count,
            'source_presence_status': ('present' if present_count == len(bound_sources) else
                'partial' if present_count else 'missing'),
            'runtime_status': row['runtime_status'],
            'accuracy_status': row['accuracy_status'],
        })
    encoded = json.dumps(document, sort_keys=True, separators=(',', ':')).encode()
    return {**base, 'status': 'current',
            'inventory_sha256': hashlib.sha256(encoded).hexdigest(),
            'assets': projected, 'counts_by_adapter_status': counts}


def _literal(source: Path, name: str) -> Any:
    """Read literal constants without importing the module or evaluating code."""
    if not source.is_file():
        return None
    try:
        tree = ast.parse(source.read_text(encoding='utf-8-sig'))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in node.targets
            ):
                return ast.literal_eval(node.value)
    except (SyntaxError, ValueError, TypeError, UnicodeError):
        return None
    return None


def _checkpoint_literal(source: Path) -> str | None:
    if not source.is_file():
        return None
    try:
        tree = ast.parse(source.read_text(encoding='utf-8-sig'))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == 'CHECKPOINT' for t in node.targets
            ):
                value = node.value
                if (isinstance(value, ast.BinOp) and isinstance(value.op, ast.Div)
                        and isinstance(value.left, ast.Name) and value.left.id == 'ROOT'
                        and isinstance(value.right, ast.Constant)
                        and isinstance(value.right.value, str)):
                    return value.right.value
    except (SyntaxError, UnicodeError):
        return None
    return None


def _asset(root: Path, relative: str | None, *, verify: bool, expected: str | None = None) -> dict:
    result = {'relative_path': relative, 'status': 'unresolved', 'bytes': None,
              'expected_sha256': expected, 'actual_sha256': None,
              'hash_status': 'not_checked', 'runtime_loaded': None,
              'inventory_loaded': False, 'inventory_forward_count': 0}
    if relative is None:
        return result
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        result['status'] = 'outside_workspace'
        return result
    if not path.is_file():
        result['status'] = 'missing'
        return result
    result.update(status='present_runtime_unverified', bytes=path.stat().st_size)
    if verify:
        actual = _digest(path)
        result.update(actual_sha256=actual, hash_status=(
            'matched' if expected == actual else 'mismatch' if expected else 'unpinned'))
    return result


def capabilities(root: Path = ROOT, *, verify_checkpoint_hashes: bool = False) -> dict:
    root = Path(root).resolve()
    sources = {name: {'present': (root / name).is_file(),
                      'sha256': _digest(root / name) if (root / name).is_file() else None}
               for name in SOURCE_FILES}
    desktop_components = {}
    for component, paths in DESKTOP_WORKBENCH_COMPONENTS.items():
        bindings = [
            {'relative_path': relative, 'present': sources[relative]['present'],
             'sha256': sources[relative]['sha256']}
            for relative in paths
        ]
        present_count = sum(1 for row in bindings if row['present'])
        desktop_components[component] = {
            'source_status': ('present' if present_count == len(bindings) else
                              'partial' if present_count else 'missing'),
            'sources': bindings,
            # This endpoint is intentionally static and read-only. Runtime
            # participation and accuracy require task-bound receipts/evaluation.
            'runtime_status': 'not_observed',
            'accuracy_status': 'not_applicable_to_source_inventory',
        }
    desktop_workbench_sources_present = all(
        row['source_status'] == 'present' for row in desktop_components.values())
    legacy_tools = _bridge_tool_names(root / 'app/agent_bridge.py')
    legacy_handlers = _bridge_handler_bindings(root / 'app/agent_bridge.py')
    desktop_tools = _task_planner_tool_names(root / 'app/deepseek_task_planner.py')
    legacy_handler_names = {row['tool_name'] for row in legacy_handlers or []}
    legacy_handler_methods = {
        row['tool_name']: row['handler_method'] for row in legacy_handlers or []
        if isinstance(row.get('tool_name'), str)
    }
    legacy_defined_handler_names = {
        row['tool_name'] for row in legacy_handlers or [] if row['method_defined']
    }
    desktop_tool_names = set(desktop_tools or [])
    legacy_handler_status = (
        'all_tool_names_bound_to_methods'
        if legacy_tools is not None and legacy_handlers is not None
        and set(legacy_tools) == legacy_handler_names == legacy_defined_handler_names
        else 'partial_or_unavailable'
    )
    legacy_tool_inventory = {
        'status': 'parsed' if legacy_tools is not None and desktop_tools is not None else 'unavailable',
        'legacy_bridge_tools': legacy_tools or [],
        'source_handler_binding_status': legacy_handler_status,
        'source_handler_bindings': legacy_handlers or [],
        'source_handler_defined_count': len(legacy_defined_handler_names),
        'source_handler_unbound_tools': sorted(
            set(legacy_tools or []) - legacy_defined_handler_names),
        'task_bound_desktop_tools': desktop_tools or [],
        'not_directly_exposed_to_task_planner': (
            sorted(set(legacy_tools) - set(desktop_tools))
            if legacy_tools is not None and desktop_tools is not None else []),
        'tool_migration_map': [
            {
                'tool_name': name,
                'handler_method': legacy_handler_methods.get(name),
                'method_defined': name in legacy_defined_handler_names,
                'planner_exposed': name in desktop_tool_names if desktop_tools is not None else None,
                'route_status': ('declared_in_goal_doc'
                    if name in LEGACY_TOOL_DESKTOP_ROUTES else 'not_mapped'),
                'desktop_route': LEGACY_TOOL_DESKTOP_ROUTES.get(name),
                'mapping_source': 'docs/AI_SECURITY_DESKTOP_GOAL_V2.md:旧 dispatcher 能力迁移到任务适配器的规则',
                'runtime_status': 'not_observed',
                'accuracy_status': 'not_evaluated',
            }
            for name in (legacy_tools or [])
        ],
        'runtime_status': 'not_observed',
        'accuracy_status': 'not_evaluated',
        'interpretation': (
            'Source handler binding is a static AST observation, not runtime execution. '
            'Tool-name separation does not establish adapter parity or accuracy.'),
    }
    desktop_acceptance_gaps = [
        'current_model_identity_and_task_bound_forward_receipts',
        'independent_model_accuracy_and_old_capability_retention',
        'fresh_task_bound_active_probe_and_typed_oracle_acceptance',
        'legacy_tool_adapter_and_regression_acceptance',
        'persistent_report_export_and_signed_windows_delivery',
    ]
    callsites = _application_callsite_index(root)
    function_calls = callsites['functions']
    method_calls = callsites['methods']
    active_scan_sites = function_calls['run_active_lab_scan']
    active_task_worker_sites = method_calls['execute_active_probe_plan']
    active_task_adapter_sites = function_calls['run_task_bound_sql_active_probe']
    active_get_transport_sites = function_calls['task_bound_browser_get_transport']
    active_post_transport_sites = function_calls['task_bound_browser_sql_post_transport']
    production_active_scan_sites = [row for row in active_scan_sites
        if row['relative_path'] == 'app/main.py']
    browser_transport_sites = function_calls['TaskBoundBrowserHttpTransport']
    get_transport_factory_sites = active_get_transport_sites
    post_transport_factory_sites = active_post_transport_sites
    # The factory composes the transport internally; only callsites outside its
    # defining module count as an application integration point.
    production_entrypoints = {'app/main.py', 'app/audit_tasks_api.py',
        'app/audit_preflight_worker.py', 'app/deepseek_task_planner.py'}
    task_execution_layers = production_entrypoints | {
        'app/audit_local_adapter.py', 'app/audit_active_probe_task.py'}
    application_browser_transport_sites = [row for row in browser_transport_sites
        if row['relative_path'] in production_entrypoints]
    application_get_factory_sites = [row for row in get_transport_factory_sites
        if row['relative_path'] in task_execution_layers]
    application_post_factory_sites = [row for row in post_transport_factory_sites
        if row['relative_path'] in task_execution_layers]
    task_worker_composed = (
        any(row['relative_path'] == 'app/audit_preflight_worker.py'
            for row in active_task_worker_sites) and
        any(row['relative_path'] == 'app/audit_local_adapter.py'
            for row in active_task_adapter_sites) and
        any(row['relative_path'] == 'app/audit_active_probe_task.py'
            for row in active_get_transport_sites) and
        any(row['relative_path'] == 'app/audit_active_probe_task.py'
            for row in active_scan_sites))
    if task_worker_composed:
        active_scan_binding_status = 'task_worker_preflight_adapter_composed'
    elif not production_active_scan_sites:
        active_scan_binding_status = 'scanner_callsite_not_found'
    elif any('http_transport' in row['keyword_names'] for row in production_active_scan_sites):
        active_scan_binding_status = 'transport_parameter_passed_at_app_callsite'
    else:
        active_scan_binding_status = 'not_bound_in_application_source'
    active_probe_binding = {
        'scope': 'read_only_static_source_callsite_inventory',
        'status': active_scan_binding_status,
        'active_scanner_callsites': active_scan_sites,
        'production_active_scanner_callsites': production_active_scan_sites,
        'task_worker_adapter_route_callsites': active_task_worker_sites,
        'task_adapter_scanner_callsites': active_task_adapter_sites,
        'task_scanner_transport_factory_callsites': active_get_transport_sites,
        'supporting_task_adapter_callsites': [
            row for row in active_scan_sites if row not in production_active_scan_sites],
        'task_bound_transport_constructor_callsites': application_browser_transport_sites,
        'task_bound_get_transport_factory_callsites': application_get_factory_sites,
        'task_bound_sql_post_transport_factory_callsites': application_post_factory_sites,
        'get_only_executor_contract': (
            'present_task_worker_composed_source_only'
            if (root / 'app/audit_browser_http_transport.py').is_file() else 'missing'),
        'get_only_executor_scope': (
            'operator_confirmed_dom_matched_suite_and_active_probe_sql_get_loopback_only'),
        'separate_sql_post_executor_contract': (
            'present_exact_fixture_source_only'
            if active_post_transport_sites else 'missing'),
        'separate_sql_post_executor_scope': (
            'operator_confirmed_active_probe_sql_post_fixture_exact_form_and_route_allowlist'),
        'task_planner_tool_names': desktop_tools or [],
        'task_planner_exposes_active_scan': bool(
            desktop_tools and 'run_active_lab_scan' in desktop_tools),
        'browser_transport_contract': 'loopback_only_task_and_preflight_bound',
        'target_contract_gap': (
            'the task worker composes the exact SQL GET/POST fixture adapter in source, but '
            'DeepSeek-backed POST planning, current-model identity, '
            'identity, fresh independent accuracy evidence, and other vulnerability families '
            'remain unverified'),
        'runtime_status': 'not_observed',
        'accuracy_status': 'not_evaluated',
        'interpretation': (
            'The default task-bound executor remains GET-only. A separate POST-enabled '
            'transport is available only for the exact synthetic SQL POST profile, with its '
            'route, form field, body size, and value checked by the fixture broker. The task '
            'adapter joins reset, reference, candidate, replay, and negative roles to distinct '
            'same-task signed receipts. Source inventory does not establish live worker POST '
            'planning, provider/model identity, runtime availability, or detector accuracy; '
            'those remain unevaluated.'),
    }
    browser_source = root / 'app/v601_browser_model.py'
    expected = _literal(browser_source, 'EXPECTED_SHA')
    expected = expected if isinstance(expected, str) and len(expected) == 64 else None
    browser = _asset(root, _checkpoint_literal(browser_source),
                     verify=verify_checkpoint_hashes, expected=expected)
    paired = _asset(root, 'research/pg584_checkpoint_v12_5of5_clean_sweep.pt',
                    verify=verify_checkpoint_hashes)
    current_graph = _asset(root, 'research/pg588_checkpoint_final.pt',
                           verify=verify_checkpoint_hashes)
    aar = _asset(root, 'research/pg417_aar_model_40901.pt', verify=verify_checkpoint_hashes)
    whitebox_assets = _whitebox_asset_inventory(root, sources)
    candidates = [
        {'model_id': 'pg384-browser-v1', 'suggested_slot': 'A',
         'binding': 'sidepanel -> autonomous_custom_model_inspect -> v601_browser_model.infer',
         'binding_evidence': ['extension/sidepanel.js', 'app/agent_bridge.py', 'app/v601_browser_model.py'],
         'checkpoint': browser, 'participation': 'runtime_not_observed',
         'execution_gate': 'V601_BROWSER_MODEL=1 and explicit selector',
         'input_contract': 'bba-pg384-browser-adapter-v3',
         'capability': 'partial_token_advisory_only',
         'compatibility': 'per_request_observations_required',
         'limitations': ['missing_axes_remain_ASK', 'no_probe_dispatch', 'no_confirmation']},
        {'model_id': 'pg584-v12-research-candidate', 'suggested_slot': 'B',
         'binding': 'pg585 frozen evaluator; website production binding not established',
         'binding_evidence': ['experiments/pg585_frozen_blind_eval.py', 'app/logic_pair_model.py'],
         'checkpoint': paired, 'participation': 'runtime_not_observed',
         'input_contract': _literal(root / 'app/logic_pair_model.py', 'SCHEMA'),
         'capability': 'research_graph_pair_model',
         'compatibility': 'unverified_current_projector',
         'limitations': ['single_site_contract_needs_validation', 'not_active_model_identity_proof']},
        {'model_id': 'pg417-aar-default-source-candidate', 'suggested_slot': None,
         'binding': 'cross_file_taint_tracer constructs BlackBoxSecurityAnalyzer',
         'binding_evidence': ['app/agent_bridge.py', 'app/pg417_pipeline.py'],
         'checkpoint': aar, 'participation': 'runtime_not_observed',
         'capability': 'legacy_pipeline_candidate', 'compatibility': 'dependency_preflight_pending',
         'limitations': ['dataset_and_parent_checkpoints_required', 'not_confirmed_as_user_second_model']},
        {'model_id': 'pg588-v5-graph-candidate', 'suggested_slot': 'B',
         'binding': 'pg588/pg589 evaluators; website production binding not established',
         'binding_evidence': ['app/logic_pair_model.py', 'experiments/eval_fresh_js_libs.py',
                              'research/pg589_blind_report_v1.json'],
         'checkpoint': current_graph, 'participation': 'runtime_not_observed',
         'input_contract': 'pg588-logic-pairs-v5-zero-oracle',
         'capability': 'single_version_graph_research_candidate',
         'compatibility': 'unverified_website_projection',
         'limitations': ['report_scores_not_runtime_receipts', 'current_service_binding_unverified']},
    ]
    # The registry itself is an inventory, not a health check or activation step.
    snapshot = {'schema': SCHEMA, 'stage': 'A0_source_inventory',
                'status': 'integration_pending', 'entry': 'website',
                'backend_source_required': False, 'model_slots_verified': False,
                'source_inventory': sources, 'model_candidates': candidates,
                'model_candidate_inventory_scope': 'legacy_extension_and_research_candidates_not_verified_desktop_slots',
                'legacy_candidate_inventory_gaps': [
                    'verified_two_model_registration', 'single_site_model_input_contract',
                    'browser_dispatch_receipts', 'hypothesis_action_verification_loop',
                    'unified_evidence_report',
                ],
                'gaps_scope': 'current_desktop_workbench_acceptance',
                'gaps': desktop_acceptance_gaps,
                'desktop_workbench': {
                    'source_status': ('present' if desktop_workbench_sources_present else 'incomplete'),
                    'components': desktop_components,
                    'legacy_agent_bridge': legacy_tool_inventory,
                    'whitebox_asset_adapters': whitebox_assets,
                    'active_probe_binding': active_probe_binding,
                    'target_scope': 'loopback_only_remote_targets_require_separate_authorization',
                    'model_slots': {
                        'registration_status': 'not_verified',
                        'forward_status': 'not_observed',
                        'accuracy_status': 'not_evaluated',
                    },
                    'acceptance_gaps': desktop_acceptance_gaps,
                },
                'deepseek': {'inventory_scope': 'legacy_general_orchestrator_only',
                             'source_present': sources['app/deepseek_orchestrator.py']['present'],
                             'session_storage': 'in_memory_current_implementation',
                             'connectivity': 'not_tested', 'credentials_read': False},
                'model_executed': False, 'network_actions': 0,
                'training_started': False, 'checkpoint_deserialized': False}
    encoded = json.dumps(snapshot, sort_keys=True, separators=(',', ':')).encode()
    snapshot['snapshot_sha256'] = hashlib.sha256(encoded).hexdigest()
    return snapshot
