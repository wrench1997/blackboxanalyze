'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { present } = require('./finding-report-presentation');

function validReport() {
  const lanes = { candidate: 2, reference: 2, negative: 2, ASK: 1 };
  const caseStatuses = {
    candidate: 'confirmed_positive', reference: 'confirmed_positive',
    negative: 'matched_negative', ASK: 'not_evaluated',
  };
  const caseEvidence = {};
  const caseActions = {};
  let index = 0;
  for (const [lane, count] of Object.entries(lanes)) {
    caseEvidence[lane] = [];
    caseActions[lane] = [];
    for (let replay = 0; replay < count; replay += 1) {
      index += 1;
      caseEvidence[lane].push(String(index).padStart(64, 'a'));
      caseActions[lane].push(`0000000${index}-1111-4111-8111-111111111111`);
    }
  }
  return {
    verdict: {
      oracle_suite_schema: 'matched_control_suite_v1', status: 'confirmed_positive',
      effect_gate: 'passed', fresh_reset: true, matched_negative_violation_count: 0,
      confirmation_authority: 'independent_browser_oracle', purpose: 'disposable_evaluator_only',
      model_detection_claim: false, effect_type: 'dom_script_execution', case_statuses: caseStatuses,
      case_evidence_sha256: caseEvidence, case_action_ids: caseActions,
    },
    structured_effect_assessment: {
      status: 'typed_effect_confirmed', title: 'DOM 脚本执行效果',
      scope: 'disposable_evaluator_only', vulnerability_finding_confirmed: false,
      target_origin: 'http://127.0.0.1:19791',
      typed_effect: { status: 'confirmed_in_disposable_evaluator', type: 'dom_script_execution',
        authority: 'independent_browser_oracle', fresh_reset: true, matched_negative_violations: 0 },
      reproduction: { status: 'matched_suite_passed', fresh_reset: true, case_statuses: caseStatuses },
      severity: { status: 'not_assessed' },
      affected_location: { status: 'static_dataflow_candidate_correlated', dataflow_candidates: [] },
      impact: { summary: '仅在隔离靶场中复现。' },
      root_cause: { summary: '根因未建立。' }, remediation: { summary: '尚无修复结论。' },
    },
  };
}

test('presents a fully matched suite as an evaluator-only typed effect, not a production vulnerability', () => {
  const view = present(validReport());
  assert.equal(view.state, 'confirmed');
  assert.equal(view.title, 'DOM 脚本执行效果');
  assert.equal(view.badge, '独立验证 · 隔离靶场正负对照通过');
  assert.match(view.summary, /DOM 脚本执行效果.*隔离靶场.*不构成生产漏洞或模型准确率结论/);
  assert.equal(view.impact, '真实业务影响尚未评估。');
  assert.doesNotMatch(`${view.badge} ${view.summary}`, /Oracle|typed effect/);
  assert.equal(view.scope, '仅一次性隔离评估');
  assert.equal(view.productionFinding, '生产漏洞：未确认');
  assert.equal(view.accuracy, '模型准确率：未评估');
  assert.equal(view.freshReset, true);
  assert.equal(view.negativeViolations, 0);
  assert.equal(view.evidenceCount, 7);
  assert.deepEqual(view.lanes.map(row => row.count), [2, 2, 2, 1]);
  assert.equal(view.evidence[0].evidenceHash.length, 12);
});

test('presents object-scoped prototype mutation as an evaluator effect, never as a vulnerability claim',()=>{
  const report=validReport();
  report.verdict.oracle_suite_schema='prototype_object_effect_suite_v1';
  report.verdict.effect_type='prototype_mutation_object_scoped';
  report.verdict.fixture_profile='prototype_matched_suite_v1';
  report.verdict.effect_scope='fixture_target_object_prototype_only';
  report.verdict.global_object_prototype_changed=false;
  report.structured_effect_assessment.title='对象作用域原型修改效果';
  report.structured_effect_assessment.typed_effect.type='prototype_mutation_object_scoped';
  report.structured_effect_assessment.root_cause.summary='目标对象原型关系发生变化；全局 Object.prototype 未改变。';
  report.structured_effect_assessment.remediation.summary='检查不可信数据是否进入原型写入。';

  const view=present(report);
  assert.equal(view.state,'confirmed');
  assert.equal(view.title,'对象作用域原型修改效果');
  assert.match(view.summary,/目标对象的原型修改效果.*全局 Object\.prototype 未改变/);
  assert.equal(view.productionFinding,'生产漏洞：未确认');
  assert.equal(view.accuracy,'模型准确率：未评估');
  assert.equal(view.rootCause,'目标对象原型关系发生变化；全局 Object.prototype 未改变。');

  report.verdict.global_object_prototype_changed=true;
  assert.equal(present(report).state,'incomplete');
});

test('shows digest-bound static flow candidates while preserving the non-proof caveat', () => {
  const report = validReport();
  report.structured_effect_assessment.affected_location.dataflow_candidates = [{
    relationship: 'static_same_script_same_function_candidate',
    source_sha256: 'a'.repeat(64),
    source_category: 'url_location', sink_category: 'dom_markup_write',
    script_path_shape: '/assets/app.js', source_line: 4, source_column: 11,
    sink_line: 9, sink_column: 5, relation: 'reaching_definition',
    reaching_definition_hops: 2, sanitization: 'not_evaluated', control_flow: 'not_evaluated',
  }];

  const view = present(report);
  assert.equal(view.location, '静态数据→DOM 标记写入候选 1 条');
  assert.deepEqual(view.dataflowDetails, [{
    summary: 'URL/页面输入 → innerHTML/outerHTML · /assets/app.js:4:11 → 9:5',
    method: '到达定义候选（2 跳）',
  }]);

  report.structured_effect_assessment.affected_location.dataflow_candidates[0].script_path_shape = '/app.js?secret=1';
  assert.deepEqual(present(report).dataflowDetails, []);
});

test('presents a resolved Fetch JSON response path as a candidate, not user-controlled proof', () => {
  const report = validReport();
  report.structured_effect_assessment.root_cause.summary =
    '静态图观察到 HTTP 响应值经已解析函数参数流向 DOM 标记写入的候选路径；服务端是否回显用户输入仍未评估。';
  report.structured_effect_assessment.affected_location.dataflow_candidates = [{
    relationship: 'static_same_script_resolved_call_candidate',
    source_sha256: 'a'.repeat(64),
    source_category: 'http_response_json', sink_category: 'dom_markup_write',
    script_path_shape: '/assets/app.js', source_line: 14, source_column: 23,
    sink_line: 5, sink_column: 8, relation: 'resolved_call_parameter',
    reaching_definition_hops: 2, sanitization: 'not_evaluated', control_flow: 'not_evaluated',
  }];

  const view = present(report);
  assert.equal(view.location, '静态数据→DOM 标记写入候选 1 条');
  assert.deepEqual(view.dataflowDetails, [{
    summary: 'HTTP JSON 响应 → innerHTML/outerHTML · /assets/app.js:14:23 → 5:8',
    method: '已解析函数实参/形参候选（2 跳）',
  }]);
});

test('surfaces a capture-bound prototype mutation path as static-only when no oracle ran', () => {
  const row = {
    capture_id: 'capture-1', script_path_shape: '/assets/app.js', source_sha256: 'a'.repeat(64),
    source_category: 'http_response_json', sink_category: 'prototype_set_operation',
    source_line: 12, source_column: 18, sink_line: 20, sink_column: 7,
    relation: 'resolved_call_parameter', reaching_definition_hops: 2,
    sanitization: 'not_evaluated', control_flow: 'not_evaluated',
    relationship: 'static_same_script_resolved_call_candidate',
    status: 'static_candidate_only', runtime_effect: 'not_evaluated', finding_claim: false,
  };
  const report = {
    verdict: { status: 'not_evaluated' },
    analysis_evidence: { source: { captures: [{ capture_id: 'capture-1', scripts: [{
      path_shape: '/assets/app.js', source_sha256: 'a'.repeat(64),
    }] }] } },
    structured_effect_assessment: { status: 'not_evaluated',
      vulnerability_finding_confirmed: false, static_source_candidates: [row] },
  };

  const view = present(report);
  assert.equal(view.state, 'candidate');
  assert.equal(view.title, '网页脚本静态候选');
  assert.equal(view.badge, '源码线索 · 未确认');
  assert.equal(view.location, '静态原型修改候选 1 条');
  assert.match(view.summary, /不证明输入可控、运行时发生原型修改或存在漏洞/);
  assert.equal(view.freshReset, false);
  assert.deepEqual(view.dataflowDetails, [{
    summary: 'HTTP JSON 响应 → setPrototypeOf 操作 · /assets/app.js:12:18 → 20:7',
    method: '已解析函数实参/形参候选（2 跳）',
  }]);

  report.analysis_evidence.source.captures[0].scripts[0].source_sha256 = 'b'.repeat(64);
  const unbound = present(report);
  assert.equal(unbound.state, 'pending');
  assert.deepEqual(unbound.dataflowDetails, []);
});

test('does not elevate an unpaired candidate observation to a confirmed finding', () => {
  const view = present({
    verdict: { status: 'confirmed_positive', effect_type: 'dom_script_execution' },
    structured_effect_assessment: { status: 'candidate', vulnerability_finding_confirmed: false },
  });
  assert.equal(view.state, 'candidate');
  assert.equal(view.badge, '候选 · 未确认');
  assert.equal(view.evidenceCount, 0);
});

test('malformed matched-suite evidence stays incomplete', () => {
  const report = validReport();
  report.verdict.matched_negative_violation_count = 1;
  const view = present(report);
  assert.equal(view.state, 'incomplete');
  assert.equal(view.productionFinding, '生产漏洞：未确认');
});

test('no oracle remains explicitly not evaluated', () => {
  const view = present({ verdict: { status: 'not_evaluated' } });
  assert.equal(view.state, 'pending');
  assert.match(view.summary, /不构成漏洞确认/);
});

test('a graded single observation reads as a candidate, never as confirmed', () => {
  // The verifier can only grade one observation for a range fixture: `candidate_only`, no suite
  // schema. The panel must say so and must not drift into confirmation wording.
  const candidateReport = validReport();
  candidateReport.structured_effect_assessment.status = 'candidate';
  candidateReport.structured_effect_assessment.scope = 'task_lane_observation';
  candidateReport.structured_effect_assessment.typed_effect = {
    status: 'candidate_only',
    type: 'prototype_mutation_global_object_prototype',
    authority: 'lane_observation',
  };
  candidateReport.structured_effect_assessment.vulnerability_finding_confirmed = false;
  candidateReport.verdict = { status: 'candidate', effect_gate: 'candidate_only' };

  const view = present(candidateReport);
  assert.equal(view.state, 'candidate');
  assert.equal(view.badge, '候选 · 未确认');
  assert.equal(view.productionFinding, '生产漏洞：未确认');
  assert.equal(view.freshReset, false);
  assert.match(view.summary, /不是漏洞确认/);
  assert.doesNotMatch(view.badge, /已确认|已复现/);
  assert.doesNotMatch(view.title, /已确认|已验证通过/);
});
