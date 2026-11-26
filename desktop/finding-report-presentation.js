'use strict';
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.BBAFindingReportPresentation = api;
})(globalThis, function () {
  const LANES = Object.freeze([
    ['candidate', '候选正例', 'confirmed_positive'],
    ['reference', '参考正例', 'confirmed_positive'],
    ['negative', '匹配阴性', 'matched_negative'],
    ['ASK', 'ASK / 弃权', 'not_evaluated'],
  ]);
  const EFFECTS = Object.freeze({
    dom_script_execution: 'DOM 脚本执行效果',
    prototype_mutation_object_scoped: '对象作用域原型修改效果',
  });
  const SHA256 = /^[0-9a-f]{64}$/;
  const ACTION_ID = /^[0-9a-f-]{36}$/i;

  function object(value) {
    return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
  }

  function sameKeys(actual, expected) {
    return LANES.every(([lane, , status]) => actual[lane] === status) &&
      Object.keys(actual).length === LANES.length && Object.keys(actual).every(key => expected.has(key));
  }

  function suiteCases(verdict) {
    const statuses = object(verdict.case_statuses);
    const expected = new Set(LANES.map(([lane]) => lane));
    const evidence = object(verdict.case_evidence_sha256);
    const actions = object(verdict.case_action_ids);
    if (!sameKeys(statuses, expected)) return null;

    const rows = [];
    for (const [lane, label] of LANES) {
      if (!Array.isArray(evidence[lane]) || !Array.isArray(actions[lane]) ||
          evidence[lane].length !== actions[lane].length) return null;
      for (let index = 0; index < evidence[lane].length; index += 1) {
        const hash = evidence[lane][index];
        const actionId = actions[lane][index];
        if (typeof hash !== 'string' || !SHA256.test(hash) ||
            typeof actionId !== 'string' || !ACTION_ID.test(actionId)) return null;
        rows.push({ lane, laneLabel: label, replay: index + 1,
          actionId: actionId.slice(0, 8), evidenceHash: hash.slice(0, 12) });
      }
    }
    if (rows.length !== 7) return null;
    return rows;
  }

  function sourceFlowCandidates(assessment) {
    const location = object(object(assessment).affected_location);
    const rows = Array.isArray(location.dataflow_candidates) ? location.dataflow_candidates : [];
    return rows.slice(0, 16).flatMap(row => {
      row = object(row);
      const path = row.script_path_shape;
      if (!['static_same_script_same_function_candidate',
          'static_same_script_resolved_call_candidate'].includes(row.relationship) ||
          typeof row.source_sha256 !== 'string' || !SHA256.test(row.source_sha256) ||
          !['url_location', 'dom_input_value', 'http_response_json', 'http_response_text'].includes(row.source_category) ||
          !['dom_markup_write', 'prototype_member_write', 'prototype_set_operation'].includes(row.sink_category) ||
          !Number.isInteger(row.source_line) || row.source_line < 1 ||
          !Number.isInteger(row.source_column) || row.source_column < 1 ||
          !Number.isInteger(row.sink_line) || row.sink_line < 1 ||
          !Number.isInteger(row.sink_column) || row.sink_column < 1 ||
          !Number.isInteger(row.reaching_definition_hops) || row.reaching_definition_hops < 0 ||
          row.reaching_definition_hops > 32 ||
          !['expression_dependency', 'reaching_definition', 'resolved_call_parameter'].includes(row.relation) ||
          row.sanitization !== 'not_evaluated' || row.control_flow !== 'not_evaluated' ||
          typeof path !== 'string' || path.length > 160 || !/^\/[a-zA-Z0-9_./{}-]*$/.test(path)) return [];
      const inputLabels = {
        url_location: 'URL/页面输入', dom_input_value: 'DOM 表单输入',
        http_response_json: 'HTTP JSON 响应', http_response_text: 'HTTP 文本响应',
      };
      const method = row.relation === 'resolved_call_parameter'
        ? `已解析函数实参/形参候选（${row.reaching_definition_hops} 跳）`
        : row.relation === 'reaching_definition'
          ? `到达定义候选（${row.reaching_definition_hops} 跳）`
          : '表达式依赖候选';
      const sinkLabels = {
        dom_markup_write: 'innerHTML/outerHTML',
        prototype_member_write: 'prototype 成员写入',
        prototype_set_operation: 'setPrototypeOf 操作',
      };
      return [{
        summary: `${inputLabels[row.source_category]} → ${sinkLabels[row.sink_category]} · ${path}:${row.source_line}:${row.source_column} → ${row.sink_line}:${row.sink_column}`,
        method,
      }];
    });
  }

  function captureBound(row, analysisEvidence) {
    const source = object(object(analysisEvidence).source);
    const captures = Array.isArray(source.captures) ? source.captures.slice(-20) : [];
    return captures.some(captureValue => {
      const capture = object(captureValue);
      return capture.capture_id === row.capture_id &&
        (Array.isArray(capture.scripts) ? capture.scripts.slice(0, 32) : []).some(scriptValue => {
          const script = object(scriptValue);
          return script.source_sha256 === row.source_sha256 &&
            script.path_shape === row.script_path_shape;
        });
    });
  }

  function staticSourceFlowCandidates(assessment, analysisEvidence) {
    const rows = Array.isArray(object(assessment).static_source_candidates)
      ? assessment.static_source_candidates.slice(0, 16) : [];
    return rows.flatMap(row => {
      row = object(row);
      const path = row.script_path_shape;
      const sinkLabels = {
        dom_markup_write: 'innerHTML/outerHTML',
        prototype_member_write: 'prototype 成员写入',
        prototype_set_operation: 'setPrototypeOf 操作',
      };
      if (row.status !== 'static_candidate_only' || row.runtime_effect !== 'not_evaluated' ||
          row.finding_claim !== false || !captureBound(row, analysisEvidence) ||
          typeof row.source_sha256 !== 'string' || !SHA256.test(row.source_sha256) ||
          !['url_location', 'dom_input_value', 'http_response_json', 'http_response_text'].includes(row.source_category) ||
          !Object.hasOwn(sinkLabels, row.sink_category) ||
          !Number.isInteger(row.source_line) || row.source_line < 1 ||
          !Number.isInteger(row.source_column) || row.source_column < 1 ||
          !Number.isInteger(row.sink_line) || row.sink_line < 1 ||
          !Number.isInteger(row.sink_column) || row.sink_column < 1 ||
          !Number.isInteger(row.reaching_definition_hops) || row.reaching_definition_hops < 0 ||
          row.reaching_definition_hops > 32 ||
          !['expression_dependency', 'reaching_definition', 'resolved_call_parameter'].includes(row.relation) ||
          row.sanitization !== 'not_evaluated' || row.control_flow !== 'not_evaluated' ||
          typeof path !== 'string' || path.length > 160 || !/^\/[a-zA-Z0-9_./{}-]*$/.test(path)) return [];
      const inputLabels = {
        url_location: 'URL/页面输入', dom_input_value: 'DOM 表单输入',
        http_response_json: 'HTTP JSON 响应', http_response_text: 'HTTP 文本响应',
      };
      const method = row.relation === 'resolved_call_parameter'
        ? `已解析函数实参/形参候选（${row.reaching_definition_hops} 跳）`
        : row.relation === 'reaching_definition'
          ? `到达定义候选（${row.reaching_definition_hops} 跳）` : '表达式依赖候选';
      return [{
        summary: `${inputLabels[row.source_category]} → ${sinkLabels[row.sink_category]} · ${path}:${row.source_line}:${row.source_column} → ${row.sink_line}:${row.sink_column}`,
        method,
      }];
    });
  }

  function matchedSuite(report) {
    const verdict = object(report.verdict);
    const assessment = object(report.structured_effect_assessment);
    const typed = object(assessment.typed_effect);
    const reproduction = object(assessment.reproduction);
    const cases = suiteCases(verdict);
    if (!cases) return null;
    const schemaMatchesEffect = (verdict.oracle_suite_schema === 'matched_control_suite_v1' &&
        verdict.effect_type === 'dom_script_execution') ||
      (verdict.oracle_suite_schema === 'prototype_object_effect_suite_v1' &&
        verdict.effect_type === 'prototype_mutation_object_scoped' &&
        verdict.fixture_profile === 'prototype_matched_suite_v1' &&
        verdict.effect_scope === 'fixture_target_object_prototype_only' &&
        verdict.global_object_prototype_changed === false);
    const contractPassed = schemaMatchesEffect &&
      verdict.status === 'confirmed_positive' && verdict.effect_gate === 'passed' &&
      verdict.fresh_reset === true && verdict.matched_negative_violation_count === 0 &&
      verdict.confirmation_authority === 'independent_browser_oracle' &&
      verdict.purpose === 'disposable_evaluator_only' && verdict.model_detection_claim === false &&
      assessment.status === 'typed_effect_confirmed' && assessment.scope === 'disposable_evaluator_only' &&
      assessment.vulnerability_finding_confirmed === false &&
      typed.status === 'confirmed_in_disposable_evaluator' && typed.type === verdict.effect_type &&
      typed.authority === 'independent_browser_oracle' && typed.fresh_reset === true &&
      typed.matched_negative_violations === 0 && reproduction.status === 'matched_suite_passed' &&
      reproduction.fresh_reset === true &&
      sameKeys(object(reproduction.case_statuses), new Set(LANES.map(([lane]) => lane)));
    return contractPassed ? { verdict, assessment, cases } : null;
  }

  function present(report) {
    report = object(report);
    const verdict = object(report.verdict);
    const assessment = object(report.structured_effect_assessment);
    const suite = matchedSuite(report);
    const staticDetails = staticSourceFlowCandidates(assessment, report.analysis_evidence);
    const detailMap = new Map([...sourceFlowCandidates(assessment), ...staticDetails]
      .map(row => [row.summary, row]));
    const dataflowDetails = [...detailMap.values()];
    const prototypeCount = staticDetails.filter(row => /prototype|setPrototypeOf/.test(row.summary)).length;
    const domFlowCount = dataflowDetails.filter(row => /innerHTML\/outerHTML/.test(row.summary)).length;
    const candidateLocation = prototypeCount
      ? `静态原型修改候选 ${prototypeCount} 条`
      : domFlowCount
        ? `静态数据→DOM 标记写入候选 ${domFlowCount} 条`
        : dataflowDetails.length ? `静态 source→sink 候选 ${dataflowDetails.length} 条`
          : '未关联到可确认的源到汇数据流';
    if (suite) {
      const effectType = suite.verdict.effect_type;
      const lanes = LANES.map(([key, label, expected]) => ({
        key, label, expected,
        count: suite.cases.filter(row => row.lane === key).length,
      }));
      return {
        state: 'confirmed',
        title: EFFECTS[effectType] || '隔离靶场效果',
        badge: '独立验证 · 隔离靶场正负对照通过',
        summary: effectType === 'prototype_mutation_object_scoped'
          ? '目标对象的原型修改效果已在隔离靶场中复现；全局 Object.prototype 未改变，本结果不构成生产漏洞或模型准确率结论。'
          : 'DOM 脚本执行效果已在隔离靶场中复现；本结果只适用于本次隔离评估，不构成生产漏洞或模型准确率结论。',
        scope: '仅一次性隔离评估',
        target: typeof assessment.target_origin === 'string' ? assessment.target_origin : '',
        productionFinding: '生产漏洞：未确认',
        severity: '未评估',
        impact: '真实业务影响尚未评估。',
        location: candidateLocation,
        dataflowDetails,
        rootCause: object(assessment.root_cause).summary || '根因未建立。',
        remediation: object(assessment.remediation).summary || '尚无修复结论。',
        freshReset: true,
        negativeViolations: 0,
        accuracy: '模型准确率：未评估',
        lanes,
        evidenceCount: suite.cases.length,
        evidence: suite.cases,
      };
    }

    const status = verdict.status;
    const candidateOnly = assessment.status === 'candidate';
    const staticOnly = !candidateOnly && staticDetails.length > 0;
    const negative = status === 'matched_negative' || assessment.status === 'matched_negative';
    const pending = !status || status === 'not_evaluated';
    const unsupportedPositive = status === 'confirmed_positive';
    return {
      state: candidateOnly || staticOnly ? 'candidate' : negative ? 'negative' : pending ? 'pending' : 'incomplete',
      title: staticOnly ? '网页脚本静态候选' : candidateOnly ? '候选效果待复核' : negative ? '匹配阴性观察' : pending ? '等待独立验证' : '验证记录不完整',
      badge: staticOnly ? '源码线索 · 未确认' : candidateOnly ? '候选 · 未确认' : negative ? '阴性观察 · 不外推' : pending ? '未评估' : '未确认',
      summary: candidateOnly
        ? '单条候选观测不是漏洞确认；需在同一任务的全新环境复放，并由独立验证完成匹配正负对照。'
        : staticOnly
          ? prototypeCount
            ? '页面脚本中存在显式原型修改 source→sink 候选；这不证明输入可控、运行时发生原型修改或存在漏洞，当前没有同任务独立效果验证。'
            : '页面脚本中存在静态 source→sink 路径候选；这不证明输入可控、运行时效果或漏洞成立，当前没有同任务独立效果验证。'
        : negative
          ? '本条匹配阴性中未观察到目标效果；此结果不代表整站或其他路径安全。'
          : pending
            ? '尚未取得独立验证。'
            : unsupportedPositive
              ? '报告虽标记为已确认，但独立验证合同不完整；按未确认处理。'
              : '独立验证合同缺少必需字段或记录不匹配；当前保持未确认。',
      scope: '当前任务观测',
      target: typeof assessment.target_origin === 'string' ? assessment.target_origin : '',
      productionFinding: '生产漏洞：未确认',
      severity: '未评估',
      impact: '没有通过的同任务 typed 正负对照。',
      location: candidateLocation,
      dataflowDetails,
      rootCause: staticOnly
        ? '根因未建立；页面语法路径尚未证明输入可控、路径可达或运行时原型状态改变。'
        : '根因未建立。',
      remediation: staticOnly && prototypeCount
        ? '尚无修复结论；应先在授权隔离环境中验证候选、参考、修复阴性与 fresh reset，再按真实可达路径复核修复。'
        : '尚无修复结论。',
      freshReset: false,
      negativeViolations: null,
      accuracy: '模型准确率：未评估',
      lanes: [],
      evidenceCount: 0,
      evidence: [],
    };
  }

  return Object.freeze({ present });
});
