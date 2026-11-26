'use strict';
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.BBACapabilityInventoryPresentation = api;
})(globalThis, function () {
  const GAP_LABELS = Object.freeze({
    current_model_identity_and_task_bound_forward_receipts:
      '两个检测模型身份与同任务真实 forward 回执',
    independent_model_accuracy_and_old_capability_retention:
      '独立准确率验收与既有能力回归保留',
    fresh_task_bound_active_probe_and_typed_oracle_acceptance:
      'fresh 本地靶场正负对照与 typed oracle',
    legacy_tool_adapter_and_regression_acceptance:
      '既有白盒、CVE 与黑盒工具的桌面适配和回归',
    persistent_report_export_and_signed_windows_delivery:
      '报告持久化/导出与签名 Windows 交付',
  });
  const REGISTRATION_LABELS = Object.freeze({
    verified: '已验证', not_verified: '未核实', not_observed: '未观察',
    unavailable: '未知',
  });
  const FORWARD_LABELS = Object.freeze({
    observed: '已观察真实 forward', not_observed: '未观察真实 forward',
    unavailable: '未知',
  });
  const ACCURACY_LABELS = Object.freeze({
    passed: '准确率验收通过', not_evaluated: '独立准确率未评估',
    blocked: '准确率验收受阻', unavailable: '未知',
  });
  const RUNTIME_LABELS = Object.freeze({
    observed: '运行已观察', not_observed: '运行未观察', unavailable: '未知',
  });
  const PROBE_SOURCE_LABELS = Object.freeze({
    task_worker_preflight_adapter_composed: '源码中已组合任务 preflight / adapter',
    scanner_callsite_not_found: '未找到 scanner 调用点',
    not_bound_in_application_source: '应用源码尚未绑定',
    transport_parameter_passed_at_app_callsite: '应用源码传入传输器',
  });
  const LEGACY_ROUTE_STATUS_LABELS = Object.freeze({
    declared_in_goal_doc: '目标文档已定义承接方向',
    not_mapped: '尚无桌面承接方向',
  });
  const WHITEBOX_ADAPTER_LABELS = Object.freeze({
    task_adapter_partial: '桌面任务 adapter 已接入，覆盖仍有限',
    task_adapter_static_only: '桌面静态关联 adapter',
    fixture_adapter_only: '仅 disposable fixture adapter',
    research_only_pending_adapter: '研究资产，待接入任务 adapter',
    legacy_candidate_pending_adapter: '旧修复候选，待受限 adapter',
  });
  const SOURCE_PRESENCE_LABELS = Object.freeze({
    present: '登记源码齐全', partial: '登记源码不齐', missing: '登记源码缺失',
  });

  function strings(value, limit = 64) {
    if (!Array.isArray(value)) return [];
    const result = [];
    const seen = new Set();
    for (const item of value) {
      if (typeof item !== 'string' || !item || item.length > 160 || /[\x00-\x1f\x7f]/.test(item) || seen.has(item)) continue;
      seen.add(item);
      result.push(item);
      if (result.length >= limit) break;
    }
    return result;
  }

  function label(status, labels) {
    return typeof status === 'string' && Object.hasOwn(labels, status)
      ? labels[status] : '未知';
  }

  function summarize(workbench) {
    if (!workbench || typeof workbench !== 'object' || Array.isArray(workbench)) {
      return { available: false };
    }

    const gapsAvailable = Array.isArray(workbench.acceptance_gaps);
    const acceptanceGaps = gapsAvailable
      ? strings(workbench.acceptance_gaps).map(code => ({
        code,
        label: GAP_LABELS[code] || `其他待核对项：${code.replace(/_/g, ' ')}`,
      })) : [];
    const slots = workbench.model_slots && typeof workbench.model_slots === 'object'
      && !Array.isArray(workbench.model_slots) ? workbench.model_slots : {};
    const binding = workbench.active_probe_binding && typeof workbench.active_probe_binding === 'object'
      && !Array.isArray(workbench.active_probe_binding) ? workbench.active_probe_binding : {};

    const legacy = workbench.legacy_agent_bridge && typeof workbench.legacy_agent_bridge === 'object'
      && !Array.isArray(workbench.legacy_agent_bridge) ? workbench.legacy_agent_bridge : {};
    const legacyNames = strings(legacy.legacy_bridge_tools);
    const plannerNames = strings(legacy.task_bound_desktop_tools);
    const plannerSet = new Set(plannerNames);
    const handlerRows = Array.isArray(legacy.source_handler_bindings)
      ? legacy.source_handler_bindings.filter(row => row && typeof row === 'object' && !Array.isArray(row))
      : null;
    const handlerNames = new Set((handlerRows || [])
      .filter(row => typeof row.tool_name === 'string' && row.method_defined === true)
      .map(row => row.tool_name));
    const sourceHandlersBound = handlerRows !== null
      ? legacyNames.filter(name => handlerNames.has(name)) : null;
    const sourceHandlersUnbound = sourceHandlersBound !== null
      ? legacyNames.filter(name => !handlerNames.has(name)) : null;
    const notDirectlyExposed = legacy.status === 'parsed'
      && Array.isArray(legacy.legacy_bridge_tools)
      && Array.isArray(legacy.task_bound_desktop_tools)
      ? legacyNames.filter(name => !plannerSet.has(name)) : null;
    const migrationRows = Array.isArray(legacy.tool_migration_map)
      ? legacy.tool_migration_map.filter(row => row && typeof row === 'object' && !Array.isArray(row))
      : null;
    const migrationByName = new Map((migrationRows || [])
      .filter(row => typeof row.tool_name === 'string' && legacyNames.includes(row.tool_name))
      .map(row => [row.tool_name, row]));
    const toolRoutes = legacyNames.map(toolName => {
      const row = migrationByName.get(toolName);
      const routeStatus = row && Object.hasOwn(LEGACY_ROUTE_STATUS_LABELS, row.route_status)
        ? row.route_status : null;
      const desktopRoute = strings([row?.desktop_route], 1)[0] || null;
      return {
        toolName,
        sourceHandlerDefined: handlerRows === null ? null : handlerNames.has(toolName),
        handlerMethod: strings([row?.handler_method], 1)[0] || null,
        plannerExposed: plannerNames.length ? plannerSet.has(toolName) :
          (Array.isArray(legacy.task_bound_desktop_tools) ? false : null),
        routeStatus,
        routeStatusLabel: routeStatus ? LEGACY_ROUTE_STATUS_LABELS[routeStatus] : '承接方向未知',
        desktopRoute,
        runtime: routeStatus ? label(row?.runtime_status, RUNTIME_LABELS) : '未知',
        accuracy: routeStatus ? label(row?.accuracy_status, ACCURACY_LABELS) : '未知',
      };
    });

    const whitebox = workbench.whitebox_asset_adapters &&
      typeof workbench.whitebox_asset_adapters === 'object' &&
      !Array.isArray(workbench.whitebox_asset_adapters) ? workbench.whitebox_asset_adapters : {};
    const whiteboxRows = Array.isArray(whitebox.assets)
      ? whitebox.assets.filter(row => row && typeof row === 'object' && !Array.isArray(row))
      : null;
    const whiteboxAssets = (whiteboxRows || []).map(row => {
      const status = Object.hasOwn(WHITEBOX_ADAPTER_LABELS, row.adapter_status)
        ? row.adapter_status : null;
      const sourcePresence = Object.hasOwn(SOURCE_PRESENCE_LABELS, row.source_presence_status)
        ? row.source_presence_status : null;
      const sourceFiles = Array.isArray(row.source_files)
        ? row.source_files.filter(file => file && typeof file === 'object' && !Array.isArray(file))
        : [];
      return {
        assetId: strings([row.asset_id], 1)[0] || null,
        label: strings([row.label], 1)[0] || '未命名白盒资产',
        adapterStatus: status,
        adapterStatusLabel: status ? WHITEBOX_ADAPTER_LABELS[status] : 'adapter 状态未知',
        sourcePresence,
        sourcePresenceLabel: sourcePresence ? SOURCE_PRESENCE_LABELS[sourcePresence] : '源码状态未知',
        sourceFileCount: Number.isSafeInteger(row.source_file_count) ? row.source_file_count : null,
        presentSourceFileCount: Number.isSafeInteger(row.present_source_file_count)
          ? row.present_source_file_count : null,
        scope: strings([row.scope], 1)[0] || '范围说明未知',
        limits: strings(row.limits, 8),
        sourcePaths: strings(sourceFiles.map(file => file.relative_path), 24),
        // This section is a static source inventory. Ignore runtime/accuracy
        // claims supplied by the inventory payload; only separate receipts may
        // establish those states.
        runtime: '运行未观察',
        accuracy: '独立准确率未评估',
      };
    });

    return {
      available: true,
      gapsAvailable,
      acceptanceGaps,
      modelSlots: {
        registration: label(slots.registration_status, REGISTRATION_LABELS),
        forward: label(slots.forward_status, FORWARD_LABELS),
        accuracy: label(slots.accuracy_status, ACCURACY_LABELS),
      },
      activeProbe: {
        source: label(binding.status, PROBE_SOURCE_LABELS),
        runtime: label(binding.runtime_status, RUNTIME_LABELS),
        accuracy: label(binding.accuracy_status, ACCURACY_LABELS),
      },
      legacyTools: {
        available: notDirectlyExposed !== null,
        total: legacyNames.length,
        plannerTotal: plannerNames.length,
        notDirectlyExposed,
        sourceHandlersAvailable: sourceHandlersBound !== null,
        sourceHandlerBoundCount: sourceHandlersBound?.length ?? null,
        sourceHandlerUnbound: sourceHandlersUnbound,
        migrationMapAvailable: migrationRows !== null,
        toolRoutes,
        runtime: label(legacy.runtime_status, RUNTIME_LABELS),
        accuracy: label(legacy.accuracy_status, ACCURACY_LABELS),
      },
      whiteboxAssets: {
        available: whitebox.status === 'current' && whiteboxRows !== null,
        status: whitebox.status === 'current' ? 'current' : 'unavailable',
        inventorySha256: /^[0-9a-f]{64}$/.test(whitebox.inventory_sha256 || '')
          ? whitebox.inventory_sha256 : null,
        countsByAdapterStatus: whitebox.counts_by_adapter_status &&
          typeof whitebox.counts_by_adapter_status === 'object' &&
          !Array.isArray(whitebox.counts_by_adapter_status)
          ? whitebox.counts_by_adapter_status : {},
        assets: whiteboxAssets,
      },
      localOnlyScope: workbench.target_scope === 'loopback_only_remote_targets_require_separate_authorization',
    };
  }

  return Object.freeze({ summarize });
});
