'use strict';
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.SourceCpgPresentation = api;
})(globalThis, function () {
  function count(value) {
    return Number.isSafeInteger(value) && value >= 0 ? String(value) : '未知';
  }

  function summarize(cpg) {
    if (!cpg) return 'CPG 未记录（历史记录）';
    if (cpg.status !== 'projected') return `CPG 未完成：${cpg.reason || '原因未记录'}`;

    const lexical = cpg.lexical_coverage === 'complete' ? '完整'
      : cpg.lexical_coverage === 'partial' ? '部分'
      : '未记录';
    const hasTerminalCounts = Number.isSafeInteger(cpg.owned_terminal_count)
      && Number.isSafeInteger(cpg.source_terminal_count)
      && cpg.owned_terminal_count >= 0
      && cpg.source_terminal_count >= cpg.owned_terminal_count;
    const terminalCounts = hasTerminalCounts
      ? ` ${count(cpg.owned_terminal_count)}/${count(cpg.source_terminal_count)}` : '';
    const binding = cpg.model_binding === 'not_registered' ? '模型未接入'
      : cpg.model_binding ? '模型绑定已声明' : '模型绑定未记录';
    const gapCount = Array.isArray(cpg.known_gaps) ? cpg.known_gaps.length : 0;
    const gaps = gapCount ? ` · ${gapCount} 类表示缺口` : '';
    return `CPG ${count(cpg.node_count)} 节点 / ${count(cpg.edge_count)} 边 · 词法归属${lexical}${terminalCounts} · ${binding}${gaps}`;
  }

  const FLOW_PATH_FIELDS = [
    'source_category', 'sink_category', 'source_line', 'source_column',
    'sink_line', 'sink_column', 'relation', 'reaching_definition_hops',
    'sanitization', 'control_flow',
  ];
  const FLOW_SCHEMAS = Object.freeze({
    'bba-browser-source-flow-v1': {
      scope: 'same_script_same_function_reaching_definitions',
      sources: new Set(['url_location', 'dom_input_value']),
      relations: new Set(['expression_dependency', 'reaching_definition']),
      sinks: new Set(['dom_markup_write']),
    },
    'bba-browser-source-flow-v2': {
      scope: 'same_script_cpg_reaching_definitions_with_resolved_call_parameters',
      sources: new Set(['url_location', 'dom_input_value', 'http_response_json', 'http_response_text']),
      relations: new Set(['expression_dependency', 'reaching_definition', 'resolved_call_parameter']),
      sinks: new Set(['dom_markup_write']),
    },
    'bba-browser-source-flow-v3': {
      scope: 'same_script_cpg_reaching_definitions_with_resolved_call_parameters_and_explicit_prototype_sinks',
      sources: new Set(['url_location', 'dom_input_value', 'http_response_json', 'http_response_text']),
      relations: new Set(['expression_dependency', 'reaching_definition', 'resolved_call_parameter']),
      sinks: new Set(['dom_markup_write', 'prototype_member_write', 'prototype_set_operation']),
    },
  });
  const SOURCE_LABELS = Object.freeze({
    url_location: 'URL / 页面位置',
    dom_input_value: 'DOM 输入值',
    http_response_json: 'HTTP JSON 响应',
    http_response_text: 'HTTP 文本响应',
  });
  const RELATION_LABELS = Object.freeze({
    expression_dependency: '表达式依赖',
    reaching_definition: '定义传递',
    resolved_call_parameter: '已解析调用参数',
  });
  const SINK_LABELS = Object.freeze({
    dom_markup_write: 'DOM 标记写入',
    prototype_member_write: '原型成员写入',
    prototype_set_operation: '原型设置操作',
  });
  const UNAVAILABLE_LABELS = Object.freeze({
    source_capacity_exceeded: '源码容量上限',
    parse_error: '语法解析失败',
    ast_depth_limit: '语法树深度上限',
    ast_node_capacity_exceeded: '语法树节点上限',
    cpg_unavailable: 'CPG 不可用',
    javascript_syntax_error: 'JavaScript 语法错误',
    javascript_ast_depth_limit: '语法树深度上限',
    cpg_diagnostic: 'CPG 诊断阻止分析',
    reaching_definition_limit: '定义追踪上限',
  });

  function validFlowPath(path, schema) {
    if (!path || typeof path !== 'object' || Array.isArray(path)) return false;
    const keys = Object.keys(path).sort();
    const expected = [...FLOW_PATH_FIELDS].sort();
    if (keys.length !== expected.length || keys.some((key, index) => key !== expected[index])) return false;
    return schema.sources.has(path.source_category)
      && schema.sinks.has(path.sink_category)
      && Number.isSafeInteger(path.source_line) && path.source_line > 0
      && Number.isSafeInteger(path.source_column) && path.source_column > 0
      && Number.isSafeInteger(path.sink_line) && path.sink_line > 0
      && Number.isSafeInteger(path.sink_column) && path.sink_column > 0
      && schema.relations.has(path.relation)
      && Number.isSafeInteger(path.reaching_definition_hops)
      && path.reaching_definition_hops >= 0 && path.reaching_definition_hops <= 32
      && path.sanitization === 'not_evaluated'
      && path.control_flow === 'not_evaluated';
  }

  function hasExactKeys(value, expected) {
    const keys = Object.keys(value);
    return keys.length === expected.length && expected.every(key => Object.hasOwn(value, key));
  }

  function validFlow(flow) {
    if (!flow || typeof flow !== 'object' || Array.isArray(flow)) return null;
    const schema = Object.hasOwn(FLOW_SCHEMAS, flow.schema) ? FLOW_SCHEMAS[flow.schema] : null;
    if (!schema || !Array.isArray(flow.paths) || flow.paths.length > 32
        || !Number.isSafeInteger(flow.omitted_path_count)
        || flow.omitted_path_count < 0 || flow.omitted_path_count > 1_000_000) return null;
    if (flow.status === 'unavailable') {
      if (!hasExactKeys(flow, ['omitted_path_count', 'paths', 'reason', 'schema', 'status'])
          || typeof flow.reason !== 'string' || !/^[a-z][a-z0-9_]{0,63}$/.test(flow.reason)
          || flow.paths.length || flow.omitted_path_count) return null;
      return { schema, state: 'unavailable', paths: [], omitted: 0,
        reason: Object.hasOwn(UNAVAILABLE_LABELS, flow.reason)
          ? UNAVAILABLE_LABELS[flow.reason] : '原因未分类' };
    }
    if (!hasExactKeys(flow, ['analysis_scope', 'omitted_path_count', 'paths', 'schema', 'status'])
        || flow.analysis_scope !== schema.scope
        || !['candidate_paths_observed', 'no_local_path_observed'].includes(flow.status)
        || (flow.status === 'candidate_paths_observed') !== Boolean(flow.paths.length || flow.omitted_path_count)
        || (flow.status === 'no_local_path_observed' && flow.omitted_path_count !== 0)
        || !flow.paths.every(path => validFlowPath(path, schema))) return null;
    return { schema, state: flow.status, paths: flow.paths,
      omitted: flow.omitted_path_count, reason: '' };
  }

  function summarizeSourceFlows(scripts, maxRenderedPaths = 64) {
    const empty = { state: 'not_recorded', scriptCount: 0, candidatePathCount: 0,
      collectorOmittedCount: 0, displayOmittedCount: 0, unavailableCount: 0,
      invalidCount: 0, notRecordedCount: 0, paths: [] };
    if (!Array.isArray(scripts)) return empty;
    const limit = Number.isSafeInteger(maxRenderedPaths) && maxRenderedPaths >= 0
      ? Math.min(maxRenderedPaths, 256) : 64;
    const result = { ...empty, scriptCount: scripts.length, paths: [] };
    if (!scripts.length) { result.state = 'no_scripts'; return result; }
    let observedNoPath = 0;
    for (const [index, script] of scripts.entries()) {
      if (!script || typeof script !== 'object' || !Object.hasOwn(script, 'source_sink_flow')) {
        result.notRecordedCount += 1;
        continue;
      }
      const parsed = validFlow(script.source_sink_flow);
      if (!parsed) { result.invalidCount += 1; continue; }
      if (parsed.state === 'unavailable') { result.unavailableCount += 1; continue; }
      if (parsed.state === 'no_local_path_observed') observedNoPath += 1;
      result.candidatePathCount += parsed.paths.length;
      result.collectorOmittedCount += parsed.omitted;
      for (const path of parsed.paths) {
        if (result.paths.length >= limit) continue;
        result.paths.push({
          scriptIndex: index + 1,
          sourceLabel: SOURCE_LABELS[path.source_category],
          sinkLabel: SINK_LABELS[path.sink_category],
          sourceLine: path.source_line,
          sourceColumn: path.source_column,
          sinkLine: path.sink_line,
          sinkColumn: path.sink_column,
          relationLabel: RELATION_LABELS[path.relation],
          hops: path.reaching_definition_hops,
          scopeLabel: parsed.schema.scope === FLOW_SCHEMAS['bba-browser-source-flow-v1'].scope
            ? '同脚本、同函数定义关系'
            : parsed.schema.scope === FLOW_SCHEMAS['bba-browser-source-flow-v3'].scope
              ? '同脚本 CPG 定义 / 调用参数 / 显式原型操作候选'
              : '同脚本 CPG 定义 / 调用参数关系',
        });
      }
    }
    result.displayOmittedCount = Math.max(0, result.candidatePathCount - result.paths.length);
    const hasPartial = result.unavailableCount > 0 || result.invalidCount > 0 || result.notRecordedCount > 0;
    result.state = hasPartial ? 'partial'
      : result.candidatePathCount || result.collectorOmittedCount ? 'candidate_paths_observed'
      : observedNoPath === scripts.length ? 'no_local_path_observed' : 'partial';
    return result;
  }

  return { summarize, summarizeSourceFlows };
});
