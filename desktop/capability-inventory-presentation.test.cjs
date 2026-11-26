'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { summarize } = require('./capability-inventory-presentation.js');

test('inventory labels unfinished acceptance gates without presenting source inventory as a pass', () => {
  const view = summarize({
    acceptance_gaps: [
      'current_model_identity_and_task_bound_forward_receipts',
      'fresh_task_bound_active_probe_and_typed_oracle_acceptance',
    ],
    model_slots: { registration_status: 'not_verified', forward_status: 'not_observed', accuracy_status: 'not_evaluated' },
    active_probe_binding: { status: 'task_worker_preflight_adapter_composed', runtime_status: 'not_observed', accuracy_status: 'not_evaluated' },
    target_scope: 'loopback_only_remote_targets_require_separate_authorization',
  });

  assert.equal(view.available, true);
  assert.deepEqual(view.acceptanceGaps.map(item => item.label), [
    '两个检测模型身份与同任务真实 forward 回执',
    'fresh 本地靶场正负对照与 typed oracle',
  ]);
  assert.equal(view.acceptanceGaps.some(item => item.code === 'explicit_authorized_remote_target_support'), false);
  assert.equal(view.modelSlots.forward, '未观察真实 forward');
  assert.equal(view.modelSlots.accuracy, '独立准确率未评估');
  assert.equal(view.activeProbe.source, '源码中已组合任务 preflight / adapter');
  assert.equal(view.activeProbe.runtime, '运行未观察');
  assert.equal(view.localOnlyScope, true);
});

test('missing acceptance gates remain unknown, never a synthetic all-clear', () => {
  const view = summarize({ components: {} });

  assert.equal(view.available, true);
  assert.equal(view.gapsAvailable, false);
  assert.deepEqual(view.acceptanceGaps, []);
  assert.equal(view.modelSlots.registration, '未知');
  assert.equal(view.legacyTools.available, false);
});

test('legacy tool names distinguish planner exposure without claiming functionality was removed', () => {
  const view = summarize({
    legacy_agent_bridge: {
      status: 'parsed',
      legacy_bridge_tools: ['cross_file_taint_tracer', 'deep_cpg_symbolic_audit', 'cross_file_taint_tracer'],
      source_handler_bindings: [
        { tool_name: 'cross_file_taint_tracer', method_defined: true },
        { tool_name: 'deep_cpg_symbolic_audit', method_defined: false },
      ],
      task_bound_desktop_tools: ['analyze_current_page'],
      runtime_status: 'not_observed', accuracy_status: 'not_evaluated',
      tool_migration_map: [
        { tool_name: 'cross_file_taint_tracer', handler_method: '_handle_cross_file_taint_tracer',
          route_status: 'declared_in_goal_doc', desktop_route: '可选后端 source bundle',
          runtime_status: 'not_observed', accuracy_status: 'not_evaluated' },
        { tool_name: 'deep_cpg_symbolic_audit', handler_method: '_handle_deep_cpg_symbolic_audit',
          route_status: 'declared_in_goal_doc', desktop_route: '浏览器页面脚本 CPG',
          runtime_status: 'not_observed', accuracy_status: 'not_evaluated' },
      ],
    },
  });

  assert.deepEqual(view.legacyTools.notDirectlyExposed, [
    'cross_file_taint_tracer', 'deep_cpg_symbolic_audit',
  ]);
  assert.equal(view.legacyTools.total, 2);
  assert.equal(view.legacyTools.plannerTotal, 1);
  assert.equal(view.legacyTools.available, true);
  assert.equal(view.legacyTools.sourceHandlerBoundCount, 1);
  assert.deepEqual(view.legacyTools.sourceHandlerUnbound, ['deep_cpg_symbolic_audit']);
  assert.equal(view.legacyTools.migrationMapAvailable, true);
  assert.deepEqual(view.legacyTools.toolRoutes.map(row => row.toolName), [
    'cross_file_taint_tracer', 'deep_cpg_symbolic_audit',
  ]);
  assert.equal(view.legacyTools.toolRoutes[0].desktopRoute, '可选后端 source bundle');
  assert.equal(view.legacyTools.toolRoutes[0].runtime, '运行未观察');
  assert.equal(view.legacyTools.toolRoutes[0].accuracy, '独立准确率未评估');
  assert.equal(view.legacyTools.runtime, '运行未观察');
  assert.equal(view.legacyTools.accuracy, '独立准确率未评估');
});

test('legacy mapping gaps and unsafe route text remain unknown', () => {
  const view = summarize({
    legacy_agent_bridge: {
      status: 'parsed', legacy_bridge_tools: ['future_tool'], task_bound_desktop_tools: [],
      source_handler_bindings: [], runtime_status: 'not_observed', accuracy_status: 'not_evaluated',
      tool_migration_map: [
        { tool_name: 'future_tool', route_status: 'unexpected_status',
          desktop_route: 'unsafe\nroute', runtime_status: 'observed', accuracy_status: 'passed' },
        { tool_name: 'unrelated_tool', route_status: 'declared_in_goal_doc', desktop_route: 'must not leak' },
      ],
    },
  });

  assert.equal(view.legacyTools.toolRoutes.length, 1);
  assert.equal(view.legacyTools.toolRoutes[0].routeStatus, null);
  assert.equal(view.legacyTools.toolRoutes[0].routeStatusLabel, '承接方向未知');
  assert.equal(view.legacyTools.toolRoutes[0].desktopRoute, null);
  assert.equal(view.legacyTools.toolRoutes[0].runtime, '未知');
  assert.equal(view.legacyTools.toolRoutes[0].accuracy, '未知');
});

test('unknown gate identifiers are shown as bounded text and source lists reject controls', () => {
  const view = summarize({
    acceptance_gaps: ['future_gate_name', 'bad\nvalue'],
    legacy_agent_bridge: {
      status: 'parsed', legacy_bridge_tools: ['safe_name', 'bad\nvalue'],
      task_bound_desktop_tools: [],
    },
  });

  assert.equal(view.acceptanceGaps.length, 1);
  assert.equal(view.acceptanceGaps[0].label, '其他待核对项：future gate name');
  assert.deepEqual(view.legacyTools.notDirectlyExposed, ['safe_name']);
});

test('whitebox adapters distinguish task integration, fixture-only evidence and research assets', () => {
  const view = summarize({
    whitebox_asset_adapters: {
      status: 'current', inventory_sha256: 'a'.repeat(64),
      counts_by_adapter_status: {
        task_adapter_partial: 1, fixture_adapter_only: 1, research_only_pending_adapter: 1,
      },
      assets: [
        { asset_id: 'repository_static_cpg', label: 'repository CPG',
          adapter_status: 'task_adapter_partial', source_presence_status: 'present',
          source_file_count: 2, present_source_file_count: 2, runtime_status: 'not_observed',
          accuracy_status: 'not_evaluated', scope: 'static candidate', limits: ['heuristic_only'],
          source_files: [{ relative_path: 'app/repository_whitebox.py', present: true }] },
        { asset_id: 'fixture_dispatch', label: 'fixture dispatch',
          adapter_status: 'fixture_adapter_only', source_presence_status: 'present',
          source_file_count: 1, present_source_file_count: 1, runtime_status: 'not_observed',
          accuracy_status: 'not_evaluated', scope: 'disposable fixture', limits: [],
          source_files: [] },
        { asset_id: 'bsir', label: 'BSIR', adapter_status: 'research_only_pending_adapter',
          source_presence_status: 'partial', source_file_count: 3, present_source_file_count: 2,
          runtime_status: 'observed', accuracy_status: 'passed', scope: 'candidate', limits: [],
          source_files: [{ relative_path: 'app/bsir.py' }, { relative_path: 'bad\npath' }] },
      ],
    },
  });

  assert.equal(view.whiteboxAssets.available, true);
  assert.equal(view.whiteboxAssets.inventorySha256, 'a'.repeat(64));
  assert.equal(view.whiteboxAssets.assets[0].adapterStatusLabel, '桌面任务 adapter 已接入，覆盖仍有限');
  assert.equal(view.whiteboxAssets.assets[1].adapterStatusLabel, '仅 disposable fixture adapter');
  assert.equal(view.whiteboxAssets.assets[2].runtime, '运行未观察');
  assert.equal(view.whiteboxAssets.assets[2].accuracy, '独立准确率未评估');
  assert.deepEqual(view.whiteboxAssets.assets[2].sourcePaths, ['app/bsir.py']);
});
