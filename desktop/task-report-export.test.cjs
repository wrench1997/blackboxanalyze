'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const {
  buildTaskReportHtml, buildTaskReportMarkdown, dependencyEvidenceLines,
  loadStableTaskSnapshot, reportableMatchedSuite, saveTaskReport
} = require('./task-report-export.cjs');

const taskId = '12345678-1234-4234-8234-123456789abc';
const task = { id: taskId, target_origin: 'http://127.0.0.1:18761', status: 'completed', revision: 9 };
const hashes = Array.from({ length: 7 }, (_, i) => (i + 1).toString(16).padStart(64, '0'));
const actions = [
  '12345678-1234-4234-8234-000000000001', '12345678-1234-4234-8234-000000000002',
  '12345678-1234-4234-8234-000000000003', '12345678-1234-4234-8234-000000000004',
  '12345678-1234-4234-8234-000000000005', '12345678-1234-4234-8234-000000000006',
  '12345678-1234-4234-8234-000000000007'
];
const laneRows = {
  candidate: hashes.slice(0, 2), reference: hashes.slice(2, 4),
  negative: hashes.slice(4, 6), ASK: hashes.slice(6)
};
const laneActions = {
  candidate: actions.slice(0, 2), reference: actions.slice(2, 4),
  negative: actions.slice(4, 6), ASK: actions.slice(6)
};

function report(overrides = {}) {
  return {
    task_id: taskId, task_status: task.status, revision: task.revision,
    model_receipts: [], browser_candidate_receipts: [],
    deepseek_chat_receipts: [], deepseek_agent_plan_receipts: [], deepseek_agent_tool_receipts: [],
    deepseek_agent_tool_failures: [],
    deepseek_chat_failures: [], deepseek_agent_plan_failures: [],
    abstract_plan_receipts: [], abstract_feedback_plan_receipts: [], abstract_feedback_plan_failures: [],
    execution_purpose: 'disposable_evaluator_only',
    verdict: { status: 'not_evaluated', reason: 'independent_oracle_pending' },
    oracle_observations: [], ...overrides
  };
}

function matchedReport(overrides = {}) {
  const verdict = {
    status: 'confirmed_positive', oracle_suite_schema: 'matched_control_suite_v1',
    task_ids: [taskId], effect_gate: 'passed', fresh_reset: true,
    matched_negative_violation_count: 0, confirmation_authority: 'independent_browser_oracle',
    purpose: 'disposable_evaluator_only', model_detection_claim: false,
    effect_type: 'dom_script_execution',
    case_statuses: { candidate: 'confirmed_positive', reference: 'confirmed_positive', negative: 'matched_negative', ASK: 'not_evaluated' },
    case_evidence_sha256: laneRows, case_action_ids: laneActions, evidence_sha256: hashes
  };
  const base = report({
    verdict,
    oracle_observations: [{ status: 'confirmed_positive', matched_control_suite: true, evidence_sha256: hashes }]
  });
  return { ...base, ...overrides, verdict: { ...verdict, ...(overrides.verdict || {}) } };
}

test('exports only task-scoped summaries and never raw chat, source, HTTP or model fields', () => {
  const unsafe = report({
    browser_candidate_receipts: [{ task_id: taskId, capture_id: taskId,
      model_id: 'bba-B-return-member-v34.2-v1.3', forward_count: 2, model_a_forward_count: 0,
      training: false, execution_granted: false, accuracy_evaluated: false, promotion_allowed: false,
      scripts: [{ status: 'forwarded', forward_count: 1, score: 0.88, prompt: 'MODEL-INPUT-SECRET' },
        { status: 'forwarded', forward_count: 1 }],
      model_a_preflight: { model_id: 'bba-A-collector-coordinates-v2',
        checkpoint_sha256: 'a'.repeat(64), input_sha256: 'b'.repeat(64), forward_count: 0,
        accuracy_evaluated: false, promotion_allowed: false, readiness: 'blocked', hidden_input: 'RAW-A' },
      raw_source: 'RAW-SOURCE' }],
    deepseek_chat_receipts: [{ task_id: taskId, content: 'CHAT-SECRET', api_key: 'KEY-SECRET' },
      { task_id: 'other-task', content: 'CROSS-TASK-SECRET' }],
    deepseek_agent_plan_receipts: [{ task_id: taskId, user_text: 'PROMPT-SECRET' }],
    deepseek_agent_plan_failures: [{
      task_id: taskId, error_class: 'deepseek_http_error',
      failure_metadata: {
        failure_category: 'connection_error', bridge_http_status: 502,
        upstream_http_status: null, body: 'FAILURE-BODY-SECRET'
      }, message: 'FAILURE-MESSAGE-SECRET'
    }, { task_id: 'other-task', error_class: 'deepseek_http_error',
      failure_metadata: { failure_category: 'http_error', bridge_http_status: 503 } }],
    deepseek_agent_tool_receipts: [{ task_id: taskId, tool_name: 'inspect_http_history', status: 'completed', body: 'HTTP-SECRET' }],
    model_receipts: [
      { slot: 'A', forward_count: 1, prompt: 'MODEL-INPUT-SECRET' },
      { slot: 'B', forward_count: 2, prompt: 'MODEL-INPUT-SECRET-B' }
    ],
    analysis_evidence: {
      schema: 'bba-task-analysis-evidence-v1',
      source: {
        state: 'observed', classification: 'static_surfaces_not_vulnerability_evidence',
        capture_count: 1, included_count: 1, truncated: false,
        captures: [{
          capture_id: taskId, page_path_shape: '/users/alice@example.test/12345678901234567890',
          coverage: 'partial', dom_counts: { element_count: 8, form_count: 1,
            control_count: 2, script_element_count: 1 },
          form_topology: { state: 'observed', form_count: 1, observed_count: 1, omitted_count: 0,
            forms: [{ form_id: 'form_1', method_class: 'post', action_relation: 'same_origin',
              enctype_class: 'urlencoded', control_count: 2, required_count: 1, submit_count: 1,
              control_type_counts: { text: 1, submit: 1 },
              submitter_override_counts: { formaction: 0, formmethod: 1, formenctype: 0 },
              action_url: '/private/path?token=PRIVATE-ACTION-URL', field_names: ['PRIVATE-FIELD-NAME'] }] },
          script_dom_binding: { state: 'partial', executable_script_count: 1,
            runtime_script_count: 1, matched_external_count: 0, matched_inline_count: 0,
            unmatched_dom_count: 1, unmatched_runtime_count: 1 },
          script_count: 1, omitted_script_count: 0, parse_status_counts: { parsed: 1 },
          static_surface_count: 1, surface_category_counts: { dom_markup_write: 1 },
          surface_references_omitted_count: 0,
          scripts: [{ path_shape: '/static/person@example.test/app.js',
            source_sha256: hashes[0], parse_status: 'parsed', ast_node_count: 24,
            static_surface_count: 1, cpg_status: 'projected', cpg_node_count: 11,
            cpg_edge_count: 10, cpg_lexical_coverage: 'complete',
            cpg_known_gap_count: 0, cpg_model_binding: 'not_registered' }],
          surface_references: [{ script_path_shape: '/static/person@example.test/app.js',
            source_sha256: hashes[0], category: 'dom_markup_write', line: 2, column: 3 }],
          source_sink_flow_paths: [{ script_path_shape: '/static/person@example.test/app.js',
            source_sha256: hashes[0], source_category: 'url_location',
            sink_category: 'prototype_member_write', source_line: 4, source_column: 8,
            sink_line: 8, sink_column: 1, relation: 'reaching_definition',
            reaching_definition_hops: 1, sanitization: 'not_evaluated', control_flow: 'not_evaluated' },
          { script_path_shape: '/static/person@example.test/app.js', source_sha256: hashes[0],
            source_category: 'url_location', sink_category: 'unreviewed_sink',
            source_line: 1, source_column: 1, sink_line: 2, sink_column: 2,
            relation: 'expression_dependency', reaching_definition_hops: 0,
            sanitization: 'not_evaluated', control_flow: 'not_evaluated' }],
          raw_source: 'RAW-SOURCE', attacker_value: 'SOURCE-SECRET'
        }]
      },
      http: {
        state: 'observed', observation_count: 3, included_count: 3, truncated: false,
        recent_observations: [{ method: 'GET',
          path_shape: '/account/alice@example.test/0123456789abcdef0123456789abcdef',
          query_keys: ['q', 'token'], sensitive_or_omitted_query_key_count: 1,
          resource_type: 'xhr', status: 200, query_value: 'QUERY-VALUE-SECRET',
          response_shape: { schema: 'bba-http-response-shape-v1', state: 'observed',
            content_type_class: 'json', declared_length_bucket: '1024-4095',
            redirect_count: 1, redirect_statuses: [302] },
          body: 'HTTP-BODY-SECRET' },
          { method: 'GET', path_shape: '/redirect', query_keys: [],
            resource_type: 'document', status: 'net::ERR_ABORTED',
            response_shape: { schema: 'bba-http-response-shape-v1', state: 'partial',
              content_type_class: 'not_observed', declared_length_bucket: 'not_observed',
              redirect_count: 11, redirect_statuses: Array(10).fill(302) } },
          { method: 'POST', path_shape: '/submit', query_keys: [], resource_type: 'xhr', status: 200,
            request_shape: { schema: 'bba-http-request-shape-v1', state: 'observed',
              media_type_class: 'urlencoded', body_shape: 'urlencoded_pairs',
              item_count_bucket: '2-3', body_length_bucket: '0-255',
              raw_body: 'HTTP-REQUEST-SECRET' } }]
      },
      raw_capture: 'WHOLE-RAW-CAPTURE'
    }
  });
  const output = buildTaskReportMarkdown(task, unsafe, new Date('2026-10-19T12:00:00.000Z'));
  assert.match(output, /模型漏洞检出准确率：\*\*未评估\*\*/);
  assert.match(output, /同任务页面捕获绑定且可核验的 Model B forward：2/);
  assert.match(output, /服务端检测模型回执（不含网页候选）：A forward 1；B forward 2；总回执 2/);
  assert.match(output, /Model A 输入预检记录：1；预检 forward 总数：0/);
  assert.match(output, /DeepSeek 任务对话回执：1/);
  assert.match(output, /DeepSeek 规划：服务返回 HTTP 错误/);
  assert.match(output, /连接失败/);
  assert.match(output, /本机桥接 HTTP 502/);
  assert.match(output, /inspect\\_http\\_history/);
  assert.match(output, /## 网页与 HTTP 观察证据/);
  assert.match(output, /抽象表单拓扑：已观察 1\/1 个/);
  assert.match(output, /form_1：声明 POST · 同源 · URL 编码/);
  assert.match(output, /存在提交按钮覆写项（方法 1）/);
  assert.match(output, /DOM \/ 运行时脚本来源关联：部分未关联/);
  assert.match(output, /关联不表示因果或漏洞/);
  assert.match(output, /静态语法位置（非漏洞结论）/);
  assert.match(output, /静态 source→sink 路径候选（非漏洞结论）：URL\/页面输入 → 原型成员写入/);
  assert.match(output, /净化与控制流未评估；源码 SHA-256/);
  assert.doesNotMatch(output, /unreviewed_sink/);
  assert.ok(output.includes('/users/\\{segment\\}/\\{segment\\}'));
  assert.match(output, /GET .+ → 200/);
  assert.match(output, /响应形状：已观察：MIME 类别 JSON；声明长度 1,024–4,095 bytes；重定向 302/);
  assert.match(output, /状态码仅展示 10\/11 次/);
  assert.match(output, /查询键：q/);
  assert.match(output, /请求形状：已观测：类型 URL 编码表单；结构 表单键值对；项数 2–3；正文长度 0–255 bytes/);
  assert.equal(output.includes('HTTP-REQUEST-SECRET'), false);
  assert.match(output, /源码 SHA-256/);
  for (const secret of ['CHAT-SECRET', 'KEY-SECRET', 'CROSS-TASK-SECRET', 'PROMPT-SECRET',
    'HTTP-SECRET', 'MODEL-INPUT-SECRET', 'MODEL-INPUT-SECRET-B', 'RAW-SOURCE', 'RAW-A',
    'FAILURE-BODY-SECRET', 'FAILURE-MESSAGE-SECRET', 'SOURCE-SECRET', 'alice@example.test',
    '0123456789abcdef0123456789abcdef', 'QUERY-VALUE-SECRET', 'HTTP-BODY-SECRET',
    'WHOLE-RAW-CAPTURE', 'PRIVATE-ACTION-URL', 'PRIVATE-FIELD-NAME', 'token']) {
    assert.equal(output.includes(secret), false, `report leaked ${secret}`);
  }
});

test('dependency report distinguishes exact vulnerable pair from fixed reference and keeps reachability unknown', () => {
  const dependency = {
    schema: 'bba-repository-dependency-evidence-v1', task_id: taskId, task_revision: task.revision,
    state: 'resolved_lockfile_inventory',
    classification: 'dependency_version_inventory_not_reachability_evidence',
    finding_authority: false, execution_authority: false, reachable: 'not_established',
    runtime_effect: 'not_evaluated', vulnerability_claim_allowed: false, event_window_complete: true,
    selection_sha256: 'a'.repeat(64), catalog_sha256: 'b'.repeat(64), dependency_event_sequence: 1,
    selected_file_count: 2, analysis_state: 'resolved_lockfile_inventory',
    lockfile_state: 'npm_lockfile_v3', coverage: 'local_exact_pair_catalog_only',
    counts: { manifest_declaration_count: 1, resolved_package_count: 1, unresolved_package_count: 0,
      allowlisted_package_count: 1, match_count: 0, root_unbound_pair_count: 0 },
    matches: [{ case_id: 'uplot-cve-2024-21489', package: 'uplot', cve_id: 'CVE-2024-21489',
      observed_version: '1.6.31', vulnerable_version: '1.6.30', fixed_version: '1.6.31',
      classification: 'known_local_fixed_pair_reference_match',
      manifest_lock_relation: 'direct_declaration_consistent', evidence_status: 'independently_reviewed_behavior_witness',
      source_manifest_status: 'source_and_fixed_hash_verified', source_tarball_sha256: 'c'.repeat(64),
      fixed_tarball_sha256: 'd'.repeat(64),
      source_records: [{ path: 'research/pg543_dist_manifest_v1.json', sha256: 'e'.repeat(64) }] }]
  };
  const lines = dependencyEvidenceLines(dependency, taskId, task.revision).join('\n');
  assert.match(lines, /fixed-pair 参考版本（不证明安全）/);
  assert.match(lines, /运行时可达/);
  assert.match(lines, /不能据此确认漏洞或安全/);
  assert.doesNotMatch(lines, /漏洞已确认/);
});

test('dependency report fails closed on an incomplete or stale contract', () => {
  const lines = dependencyEvidenceLines({ schema: 'bba-repository-dependency-evidence-v1',
    task_id: taskId, task_revision: task.revision, state: 'stale_contract' }, taskId, task.revision).join('\n');
  assert.match(lines, /依赖快照或契约不完整/);
  assert.doesNotMatch(lines, /CVE-2024/);
});

test('dependency report labels lockfiles with unresolved entries as partial', () => {
  const dependency = {
    schema: 'bba-repository-dependency-evidence-v1', task_id: taskId, task_revision: task.revision,
    state: 'partial_lockfile_inventory', analysis_state: 'partial_lockfile_inventory',
    classification: 'dependency_version_inventory_not_reachability_evidence',
    finding_authority: false, execution_authority: false, reachable: 'not_established',
    runtime_effect: 'not_evaluated', vulnerability_claim_allowed: false, event_window_complete: true,
    selection_sha256: 'a'.repeat(64), catalog_sha256: 'b'.repeat(64), dependency_event_sequence: 1,
    selected_file_count: 2, lockfile_state: 'npm_lockfile_v3', coverage: 'partial_local_exact_pair_catalog_only',
    counts: { manifest_declaration_count: 1, resolved_package_count: 1, unresolved_package_count: 1,
      allowlisted_package_count: 1, match_count: 0, root_unbound_pair_count: 0 }, matches: []
  };
  const lines = dependencyEvidenceLines(dependency, taskId, task.revision).join('\n');
  assert.match(lines, /清单完整性：partial/);
  assert.match(lines, /1 个 lockfile 条目无可用精确版本/);
});

test('dependency report keeps source-root-unbound pair metadata unevaluated', () => {
  const dependency = {
    schema: 'bba-repository-dependency-evidence-v1', task_id: taskId, task_revision: task.revision,
    state: 'resolved_lockfile_inventory', analysis_state: 'resolved_lockfile_inventory',
    classification: 'dependency_version_inventory_not_reachability_evidence',
    finding_authority: false, execution_authority: false, reachable: 'not_established',
    runtime_effect: 'not_evaluated', vulnerability_claim_allowed: false, event_window_complete: true,
    selection_sha256: 'a'.repeat(64), catalog_sha256: 'b'.repeat(64), dependency_event_sequence: 1,
    selected_file_count: 2, lockfile_state: 'npm_lockfile_v3', coverage: 'local_exact_pair_catalog_only',
    counts: { manifest_declaration_count: 1, resolved_package_count: 1, unresolved_package_count: 0,
      allowlisted_package_count: 1, match_count: 0, root_unbound_pair_count: 1 },
    matches: [{ case_id: 'ghtml-cve-2024-example', package: 'ghtml', cve_id: 'CVE-2024-00001',
      observed_version: '1.7.2', vulnerable_version: '1.7.2', fixed_version: '2.0.0',
      classification: 'known_local_pair_version_match_source_root_unbound',
      manifest_lock_relation: 'direct_declaration_consistent',
      evidence_status: 'oracle_verified_local_adapter_root_unbound',
      source_manifest_status: 'source_and_fixed_hash_verified', source_tarball_sha256: 'c'.repeat(64),
      fixed_tarball_sha256: 'd'.repeat(64),
      source_records: [{ path: 'research/pg543_dist_manifest_v1.json', sha256: 'e'.repeat(64) }] }]
  };
  const lines = dependencyEvidenceLines(dependency, taskId, task.revision).join('\n');
  assert.match(lines, /本地版本对来源根因未绑定并保留为未评估/);
  assert.match(lines, /本地版本对匹配但来源根因未绑定/);
  assert.match(lines, /不证明所选 lockfile 对应的包字节已安装/);
});

test('exports source-only tasks without inventing a website origin', () => {
  const sourceTask = { ...task, lane_mode: 'source_only', target_origin: null };
  const output = buildTaskReportMarkdown(sourceTask, report());
  assert.match(output, /任务模式：仅源码/);
  assert.match(output, /目标 origin：无网站目标/);
  assert.throws(() => buildTaskReportMarkdown({ ...sourceTask,
    target_origin: 'http://127.0.0.1:18761' }, report()), /仅源码任务报告不应包含目标 origin/);
});

test('binds page-level model status to exactly one same-task capture receipt', () => {
  const forwardedCapture = '22345678-1234-4234-8234-123456789abc';
  const rejectedCapture = '32345678-1234-4234-8234-123456789abc';
  const absentCapture = '42345678-1234-4234-8234-123456789abc';
  const inconsistentCapture = '52345678-1234-4234-8234-123456789abc';
  const otherTask = '92345678-1234-4234-8234-123456789abc';
  const common = {
    model_id: 'bba-B-return-member-v34.2-v1.3', training: false, execution_granted: false,
    accuracy_evaluated: false, promotion_allowed: false, model_a_forward_count: 0,
    model_a_preflight: { model_id: 'bba-A-collector-coordinates-v2',
      checkpoint_sha256: 'a'.repeat(64), input_sha256: 'b'.repeat(64), forward_count: 0,
      accuracy_evaluated: false, promotion_allowed: false,
      readiness: 'blocked_input_vocabulary_and_untrained_rows' }
  };
  const output = buildTaskReportMarkdown(task, report({
    browser_candidate_receipts: [
      { ...common, task_id: taskId, capture_id: forwardedCapture, forward_count: 1,
        scripts: [{ status: 'forwarded', forward_count: 1, score: 0.91 },
          { status: 'input_rejected', forward_count: 0, reason: 'private reason' }] },
      { ...common, task_id: taskId, capture_id: rejectedCapture, forward_count: 0,
        scripts: [{ status: 'input_rejected', forward_count: 0 },
          { status: 'input_rejected', forward_count: 0 }] },
      { ...common, task_id: otherTask, capture_id: absentCapture, forward_count: 99,
        scripts: [{ status: 'forwarded', forward_count: 1 }] },
      { ...common, task_id: taskId, capture_id: inconsistentCapture, forward_count: 0,
        scripts: [{ status: 'forwarded', forward_count: 1 }] }
    ],
    analysis_evidence: {
      schema: 'bba-task-analysis-evidence-v1',
      source: { captures: [forwardedCapture, rejectedCapture, absentCapture, inconsistentCapture]
        .map(capture_id => ({ capture_id, page_path_shape: '/', scripts: [] })) }
    }
  }));

  assert.match(output, /Model B 候选前向 1 次；逐脚本前向 1，输入拒绝 1。候选分数未用于漏洞判定；Model A 输入预检 0 次前向（网页输入词表\/新增坐标未训练）/);
  assert.match(output, /Model B 0 次候选前向；脚本输入拒绝 2 个，不视为模型检测结果/);
  assert.match(output, /没有与本任务及本页捕获 ID 一致的 Model B 完成或失败回执；执行状态未确认/);
  assert.match(output, /汇总前向数与逐脚本状态不一致；前向状态无法验证/);
  assert.match(output, /服务端检测模型回执（不含网页候选）：A forward 0；B forward 0；总回执 0/);
  assert.match(output, /网页候选完成回执：3；同任务页面捕获绑定且可核验的 Model B forward：1/);
  assert.equal(output.includes('99'), false, 'cross-task receipt count must not leak into task summary');
  assert.equal(output.includes('0.91'), false, 'candidate score must not appear in report');
  assert.equal(output.includes('private reason'), false, 'raw worker reason must not appear in report');
});

test('refuses to join when a page capture or its candidate receipt is duplicated', () => {
  const captureId = '62345678-1234-4234-8234-123456789abc';
  const candidate = {
    task_id: taskId, capture_id: captureId, model_id: 'bba-B-return-member-v34.2-v1.3',
    forward_count: 1, scripts: [{ status: 'forwarded', forward_count: 1 }],
    training: false, execution_granted: false, accuracy_evaluated: false,
    promotion_allowed: false, model_a_forward_count: 0,
    model_a_preflight: { model_id: 'bba-A-collector-coordinates-v2',
      checkpoint_sha256: 'a'.repeat(64), input_sha256: 'b'.repeat(64), forward_count: 0,
      accuracy_evaluated: false, promotion_allowed: false }
  };
  const reportWith = (captures, candidates) => buildTaskReportMarkdown(task, report({
    browser_candidate_receipts: candidates,
    analysis_evidence: { schema: 'bba-task-analysis-evidence-v1',
      source: { captures: captures.map(id => ({ capture_id: id, page_path_shape: '/', scripts: [] })) } }
  }));

  const duplicateReceiptReport = reportWith([captureId], [candidate, { ...candidate }]);
  assert.match(duplicateReceiptReport,
    /发现重复的 Model B 完成\/失败状态，关联不唯一/);
  assert.match(duplicateReceiptReport,
    /同任务页面捕获绑定且可核验的 Model B forward：0/);
  assert.match(reportWith([captureId, captureId], [candidate]),
    /该捕获 ID 在页面证据中重复，关联不唯一/);
});

test('reports same-task candidate failures by allowlisted class without exposing diagnostics', () => {
  const captureId = '72345678-1234-4234-8234-123456789abc';
  const output = buildTaskReportMarkdown(task, report({
    browser_candidate_failures: [{ task_id: taskId, capture_id: captureId,
      reason: 'source_capacity_exceeded', diagnostic: 'PRIVATE-SOURCE-DETAIL' },
      { task_id: '92345678-1234-4234-8234-123456789abc', capture_id: captureId,
        reason: 'candidate_worker_failed' }],
    analysis_evidence: { schema: 'bba-task-analysis-evidence-v1',
      source: { captures: [{ capture_id: captureId, page_path_shape: '/', scripts: [] }] } }
  }));
  assert.match(output, /网页候选失败回执：1/);
  assert.match(output, /候选\/预检路径失败（页面脚本超出候选处理上限）；没有完成的候选前向回执/);
  assert.equal(output.includes('PRIVATE-SOURCE-DETAIL'), false);
});

test('surfaces the planner resolution when no safe observation remains available', () => {
  const output = buildTaskReportMarkdown(task, report({
    deepseek_agent_plan_receipts: [{
      task_id: taskId, plan_resolution: 'static_flow_no_available_observation'
    }]
  }), new Date('2026-10-24T12:00:00.000Z'));

  assert.match(output, /无可用安全观测时的确定性答复：1/);
});

test('exports a bounded post-probe DeepSeek feedback receipt without provider or probe contents', () => {
  const content = buildTaskReportMarkdown(task, report({
    abstract_plan_receipts: [{ task_id: taskId, plan: { action: 'ASSEMBLE' } }],
    abstract_plan_receipt_envelopes: [{
      receipt: { body: { task_id: taskId }, signature: 'a'.repeat(64) },
      verified_at_ingest: true, signature_verification_scope: 'process_local_ingest_only'
    }],
    abstract_feedback_plan_receipts: [{
      task_id: taskId, plan: { action: 'ABSTAIN' }, execution_sha256: hashes[0],
      execution_authorized: false, finding_status: 'not_evaluated', new_model_forwards: 0,
      http_completion_received: true, provider_body: 'PROVIDER-SECRET', raw_probe: 'PROBE-SECRET'
    }],
    abstract_feedback_plan_receipt_envelopes: [{
      receipt: { body: { task_id: taskId }, signature: 'b'.repeat(64) },
      verified_at_ingest: true, signature_verification_scope: 'process_local_ingest_only'
    }],
    abstract_feedback_plan_failures: [{
      task_id: taskId, failure_class: 'provider_unavailable', execution_sha256: hashes[1],
      raw_error: 'RAW-ERROR-SECRET'
    }]
  }));
  assert.match(content, /探针后反馈重规划/);
  assert.match(content, /真实 DeepSeek 回执/);
  assert.match(content, /抽象计划签名封套：2；签名仅在写入时的运行进程内校验，不支持脱离进程离线重验/);
  assert.match(content, /未授权后续发送/);
  assert.match(content, /DeepSeek 暂不可用/);
  for (const secret of ['PROVIDER-SECRET', 'PROBE-SECRET', 'RAW-ERROR-SECRET', 'a'.repeat(64), 'b'.repeat(64)]) {
    assert.equal(content.includes(secret), false);
  }
});

test('exports a validated fixture-only active SQL summary without changing the report verdict', () => {
  const summary = {
    kind: 'active_probe_summary', schema_version: 'bba-task-active-probe-summary-v1',
    task_id: taskId, plan_receipt_sha256: hashes[0], preflight_sha256: hashes[1],
    session_id: 'fixture-session-not-rendered', target_identity_sha256: hashes[2],
    scanner_schema_version: 'sift-lab-active-scan-v1', scanner_evidence_sha256: hashes[3],
    counts: { routes: 3, planned: 3, sent: 3, blocked: 0, adapter_required: 0,
      candidate: 1, clean: 2, abstain: 0, confirmed_positive: 1 },
    evaluation_status: 'evaluator_confirmed_positive', finding_status: 'not_evaluated',
    accuracy_evaluated: false, model_detection_claim: false,
    raw_requests_persisted: false, raw_responses_persisted: false, reset_verified: true,
    action_ids: [actions[0], actions[1]], evidence_sha256: [hashes[4], hashes[5]],
    promotion: { training: false, memory: false, payload_catalog: false, vulnerability_claim: false },
    raw_request: 'SQL-SECRET', raw_response: 'RESPONSE-SECRET',
  };
  const output = buildTaskReportMarkdown(task, report({ active_probe_summaries: [summary] }));
  assert.match(output, /## 有界黑盒探测 · 隔离 SQL GET 夹具/);
  assert.match(output, /隔离夹具 typed 正向效果已确认/);
  assert.match(output, /路由 3 · 计划 3 · 已发送 3 · 候选 1 · 阴性对照 2/);
  assert.match(output, /同任务 Chromium 动作回执：2 个；fresh reset：已记录；原始请求\/响应：未保存/);
  assert.match(output, /生产网站漏洞结论，模型检出准确率未评估/);
  assert.match(output, /scanner report SHA-256/);
  assert.equal(output.includes('fixture-session-not-rendered'), false);
  assert.equal(output.includes('SQL-SECRET'), false);
  assert.equal(output.includes('RESPONSE-SECRET'), false);
  assert.match(output, /- 状态：\*\*not_evaluated\*\*/);
  const html = buildTaskReportHtml(task, report({ active_probe_summaries: [summary] }));
  assert.match(html, /有界黑盒探测/);
  assert.equal(html.includes('SQL-SECRET'), false);
  assert.equal(html.includes('fixture-session-not-rendered'), false);

  const postOutput = buildTaskReportMarkdown(task, report({
    active_probe_summaries: [{ ...summary, fixture_profile: 'active_probe_sql_post_v1' }],
  }));
  assert.match(postOutput, /## 有界黑盒探测 · 隔离 SQL POST 夹具/);
  assert.doesNotMatch(postOutput, /## 有界黑盒探测 · 隔离 SQL GET 夹具/);
  assert.match(postOutput, /生产网站漏洞结论，模型检出准确率未评估/);

  const unknownProfile = buildTaskReportMarkdown(task, report({
    active_probe_summaries: [{ ...summary, fixture_profile: 'untrusted-profile' }],
  }));
  assert.match(unknownProfile, /任务内摘要不完整或证据关联无效/);
  assert.doesNotMatch(unknownProfile, /隔离 SQL GET 夹具|隔离 SQL POST 夹具/);

  const rejected = buildTaskReportMarkdown(task, report({ active_probe_summaries: [{
    ...summary, promotion: { ...summary.promotion, vulnerability_claim: true },
  }] }));
  assert.match(rejected, /任务内摘要不完整或证据关联无效；未展示探测结果/);
  assert.doesNotMatch(rejected, /隔离夹具 typed 正向效果已确认/);
});

test('exports typed SQL row-count evidence with role-bound receipt references', () => {
  const roleNames = ['reset','reference','candidate','replay','negative'];
  const roleReceipts = Object.fromEntries(roleNames.map((role,index) => [role, {
    action_id: actions[index], evidence_sha256: hashes[index]
  }]));
  const typedEffectEvidence = {
    schema_version: 'bba-sql-row-count-evidence-v1',
    oracle_name: 'codex_vuln_lab_sql_injection_v3', decision: 'confirmed_positive',
    row_counts: { candidate: 2, reference: 1, replay: 2, negative: 0 },
    checks: { candidate_exceeds_reference: true, replay_stable: true,
      matched_reference_clean: true, matched_negative_clean: true, fresh_reset: true,
      task_browser_receipts_complete: true },
    role_receipts: roleReceipts
  };
  const summary = {
    kind: 'active_probe_summary', schema_version: 'bba-task-active-probe-summary-v2',
    task_id: taskId, plan_receipt_sha256: hashes[0], preflight_sha256: hashes[1],
    session_id: 'fixture-session-not-rendered', target_identity_sha256: hashes[2],
    fixture_profile: 'active_probe_sql_get_v1',
    scanner_schema_version: 'sift-lab-active-scan-v1', scanner_evidence_sha256: hashes[3],
    counts: { routes: 2, planned: 2, sent: 2, blocked: 0, adapter_required: 0,
      candidate: 0, clean: 1, abstain: 0, confirmed_positive: 1 },
    evaluation_status: 'evaluator_confirmed_positive', finding_status: 'not_evaluated',
    accuracy_evaluated: false, model_detection_claim: false,
    raw_requests_persisted: false, raw_responses_persisted: false, reset_verified: true,
    action_ids: actions.slice(0,5), evidence_sha256: hashes.slice(0,5),
    promotion: { training: false, memory: false, payload_catalog: false, vulnerability_claim: false },
    typed_effect_evidence: typedEffectEvidence
  };
  const output = buildTaskReportMarkdown(task, report({ active_probe_summaries: [summary] }));
  assert.match(output, /SQL 结果行数：参考 1 → 候选 2 → 重放 2；匹配阴性 0/);
  assert.match(output, /参考：action `12345678-1234-4234-8234-000000000002` → evidence SHA-256/);
  assert.match(output, /生产网站漏洞结论，模型检出准确率未评估/);
  const invalid = buildTaskReportMarkdown(task, report({ active_probe_summaries: [{
    ...summary, typed_effect_evidence: { ...typedEffectEvidence,
      row_counts: { ...typedEffectEvidence.row_counts, candidate: 1 } }
  }] }));
  assert.match(invalid, /任务内摘要不完整或证据关联无效/);
  assert.doesNotMatch(invalid, /SQL 结果行数：参考/);
});

test('exports the complete task-bound SQL feedback timeline and hides it when fresh-preflight lineage breaks', () => {
  const positiveActions = actions.slice(0, 5);
  const positiveEvidence = hashes.slice(1, 6);
  const positive = {
    kind: 'active_probe_summary', schema_version: 'bba-task-active-probe-summary-v2',
    task_id: taskId, plan_receipt_sha256: 'a'.repeat(64), preflight_sha256: 'b'.repeat(64),
    session_id: 'session-one-not-rendered', target_identity_sha256: 'c'.repeat(64),
    fixture_profile: 'active_probe_sql_post_v1', scanner_schema_version: 'sift-lab-active-scan-v1',
    scanner_evidence_sha256: 'd'.repeat(64),
    counts: { routes: 2, planned: 1, sent: 1, blocked: 0, adapter_required: 0,
      candidate: 0, clean: 0, abstain: 0, confirmed_positive: 1 },
    evaluation_status: 'evaluator_confirmed_positive', finding_status: 'not_evaluated',
    accuracy_evaluated: false, model_detection_claim: false,
    raw_requests_persisted: false, raw_responses_persisted: false, reset_verified: true,
    action_ids: positiveActions, evidence_sha256: positiveEvidence,
    promotion: { training: false, memory: false, payload_catalog: false, vulnerability_claim: false },
    typed_effect_evidence: {
      schema_version: 'bba-sql-row-count-evidence-v1',
      oracle_name: 'codex_vuln_lab_sql_injection_v3', decision: 'confirmed_positive',
      row_counts: { candidate: 2, reference: 1, replay: 2, negative: 0 },
      checks: { candidate_exceeds_reference: true, replay_stable: true,
        matched_reference_clean: true, matched_negative_clean: true, fresh_reset: true,
        task_browser_receipts_complete: true },
      role_receipts: Object.fromEntries(['reset','reference','candidate','replay','negative']
        .map((role,index) => [role, { action_id: positiveActions[index], evidence_sha256: positiveEvidence[index] }]))
    },
    raw_request: 'ROUND-ONE-RAW-REQUEST'
  };
  const negative = {
    ...positive, plan_receipt_sha256: 'e'.repeat(64), preflight_sha256: 'f'.repeat(64),
    session_id: 'session-two-not-rendered', scanner_evidence_sha256: '1'.repeat(64),
    counts: { ...positive.counts, clean: 1, confirmed_positive: 0 },
    evaluation_status: 'matched_negative', action_ids: [actions[5]], evidence_sha256: [hashes[6]],
    typed_effect_evidence: null, raw_request: 'ROUND-TWO-RAW-REQUEST'
  };
  const feedback = { task_id: taskId, execution_sha256: '2'.repeat(64),
    parent_plan_sha256: '3'.repeat(64), plan: { action: 'REPAIR' } };
  const rebound = { task_id: taskId, action_index: 2,
    first_summary_plan_sha256: positive.plan_receipt_sha256,
    parent_preflight_sha256: positive.preflight_sha256,
    successor_preflight_sha256: negative.preflight_sha256,
    feedback_plan_sha256: negative.plan_receipt_sha256,
    target_identity_sha256: negative.target_identity_sha256,
    execution_sha256: feedback.execution_sha256, parent_plan_sha256: feedback.parent_plan_sha256 };
  const source = report({ active_probe_summaries: [positive, negative],
    abstract_feedback_plan_receipts: [feedback], sql_feedback_preflight_rebounds: [rebound] });
  const output = buildTaskReportMarkdown(task, source);
  assert.match(output, /## 有界黑盒探测 · 隔离 SQL POST 夹具/);
  assert.match(output, /### 第 1 轮[\s\S]*隔离夹具 typed 正向效果已确认[\s\S]*SQL 结果行数：参考 1 → 候选 2 → 重放 2；匹配阴性 0/);
  assert.match(output, /### 第 2 轮[\s\S]*本轮未观察到夹具正向效果/);
  assert.match(output, /报告 verdict：not\\_evaluated/);
  const html = buildTaskReportHtml(task, source);
  assert.match(html, /第 1 轮[\s\S]*隔离夹具 typed 正向效果已确认[\s\S]*第 2 轮[\s\S]*本轮未观察到夹具正向效果/);
  for (const secret of ['session-one-not-rendered','session-two-not-rendered',
    'ROUND-ONE-RAW-REQUEST','ROUND-TWO-RAW-REQUEST']) assert.equal(output.includes(secret), false);
  for (const secret of ['session-one-not-rendered','session-two-not-rendered',
    'ROUND-ONE-RAW-REQUEST','ROUND-TWO-RAW-REQUEST']) assert.equal(html.includes(secret), false);

  const broken = buildTaskReportMarkdown(task, report({
    ...source, active_probe_summaries: [positive, negative],
    sql_feedback_preflight_rebounds: [{ ...rebound, successor_preflight_sha256: '9'.repeat(64) }]
  }));
  assert.match(broken, /多轮摘要缺少完整的同任务反馈与 fresh-preflight 关联/);
  assert.doesNotMatch(broken, /隔离夹具 typed 正向效果已确认|SQL 结果行数：参考/);
});

test('exports a failed Agent tool beside the successful recovery tool without raw failure details', () => {
  const output = buildTaskReportMarkdown(task, report({
    deepseek_chat_receipts: [{ task_id: taskId }],
    deepseek_agent_plan_receipts: [{ task_id: taskId }, { task_id: taskId }, { task_id: 'other-task' }],
    deepseek_agent_tool_receipts: [{ task_id: taskId, tool_name: 'inspect_http_history', status: 'completed' }],
    deepseek_agent_tool_failures: [
      { task_id: taskId, tool_name: 'analyze_current_page', failure_class: 'source_analysis_failed',
        raw_error: 'TEST-ONLY-FAILURE-SECRET' },
      { task_id: 'other-task', tool_name: 'inspect_http_history', failure_class: 'http_history_unavailable' }
    ]
  }));
  assert.match(output, /DeepSeek 任务对话回执：1；计划回执：2；工具完成回执：1；工具失败回执：1/);
  assert.equal(output.includes('analyze\\_current\\_page：完成 0，失败 1'), true);
  assert.equal(output.includes('inspect\\_http\\_history：完成 1，失败 0'), true);
  assert.match(output, /DeepSeek 工具：页面源码分析未完成/);
  assert.equal(output.includes('TEST-ONLY-FAILURE-SECRET'), false);
});

test('includes completed same-origin navigation in per-tool report counts', () => {
  const output = buildTaskReportMarkdown(task, report({
    deepseek_agent_tool_receipts: [
      { task_id: taskId, tool_name: 'analyze_current_page', status: 'completed' },
      { task_id: taskId, tool_name: 'navigate_safe_link', status: 'completed' },
      { task_id: 'other-task', tool_name: 'navigate_safe_link', status: 'completed' }
    ],
    deepseek_agent_tool_failures: [
      { task_id: taskId, tool_name: 'navigate_safe_link', failure_class: 'target_unavailable' },
      { task_id: taskId, tool_name: 'run_authorized_preflight', failure_class: 'preflight_failed' },
      { task_id: 'other-task', tool_name: 'run_authorized_preflight', failure_class: 'preflight_failed' }
    ]
  }));
  assert.equal(output.includes('analyze\\_current\\_page：完成 1，失败 0'), true);
  assert.equal(output.includes('navigate\\_safe\\_link：完成 1，失败 1'), true);
  assert.equal(output.includes('inspect\\_http\\_history：完成 0，失败 0'), true);
  assert.equal(output.includes('run\\_authorized\\_preflight：完成 0，失败 1'), true);
});

test('reports repository candidates only with same-task revision-bound evidence', () => {
  const repo = {
    schema: 'bba-repository-evidence-projection-v1', task_id: taskId, task_revision: task.revision,
    state: 'static_candidates', classification: 'repository_static_candidates_not_vulnerability_evidence',
    finding_authority: false, execution_authority: false, accuracy_evaluated: false,
    source_authorization: 'native_confirmation_recorded_unverified', worker_isolation: 'not_attested', coverage: 'partial',
    deployment_binding: 'not_established', website_association: 'not_established',
    candidate_lookup_available: false, event_window_complete: true,
    latest_source_event_coverage: 'proven',
    selection_sha256: 'a'.repeat(64), source_event_sequence: 8, selected_file_count: 2,
    taint_candidate_count: 1, logic_candidate_count: 1, candidate_refs_omitted: 0,
    candidate_refs_omitted_by_kind: { taint_path: 0, logic_rule: 0 }, analysis_candidates_omitted: 0,
    ordered_evidence_path_count: 0, complete_evidence_path_count: 0, incomplete_ordered_path_count: 0,
    incomplete_hint_count: 1, path_search_truncated: false,
    file_state_counts: { parsed: 2, partial: 0, failed: 0, unsupported: 0 },
    candidate_refs: ['taint_path', 'logic_rule'].map((kind, i) => ({ kind,
      classification: 'static_candidate', candidate_ref: hashes[i],
      snapshot_binding: { task_id: taskId, selection_sha256: 'a'.repeat(64), source_event_sequence: 8 },
      origin_semantics: 'unverified_heuristic', evidence_state: 'incomplete', evidence_ref: hashes[4],
      ordered_dataflow: 'not_proven', guard_coverage: 'not_evaluated',
      source_file_ref: hashes[2], sink_file_ref: hashes[3], raw_source: 'REPO_SECRET',
      ...(kind === 'taint_path' ? { guard_structure: {
        reported_relation_count: 2,
        predicate_shapes: ['comparison', 'identifier_or_truthiness'],
        path_definition_relations: { shared_definition: 1, no_shared_definition: 1, unknown: 0 },
        relations_truncated: false, mitigation_assessment: 'not_evaluated'
      } } : {}) })),
    raw_path: 'PRIVATE_PATH', raw_source: 'REPO_SECRET',
  };
  const evidence = value => ({ schema: 'bba-task-analysis-evidence-v2',
    source: { state: 'not_observed' }, http: { state: 'not_observed' }, repository: value });
  const output = buildTaskReportMarkdown(task, report({ analysis_evidence: evidence(repo) }));
  assert.match(output, /后端源码静态证据/);
  assert.match(output, /静态污点候选 1 条，其中有序 CPG 数据流 0 条（完整 0、证据不完整 0）、无序提示 1 条；逻辑规则候选 1 条/);
  assert.match(output, /源码到构建\/部署的关系状态见下方签名绑定节/);
  assert.match(output, /Guard 结构关系：报告 2 个关系，其中共享路径定义 1、未共享 1、未知 0；这不判断该条件是否能阻断或净化数据流。/);
  assert.doesNotMatch(output, /后端源码未提供|REPO_SECRET|PRIVATE_PATH/);
  const html = buildTaskReportHtml(task, report({ analysis_evidence: evidence(repo) }));
  assert.match(html, /后端源码静态证据/);
  assert.doesNotMatch(html, /REPO_SECRET|PRIVATE_PATH/);
  const badGuardSummary = { ...repo, candidate_refs: repo.candidate_refs.map(row => row.kind === 'taint_path'
    ? { ...row, guard_structure: { ...row.guard_structure,
        path_definition_relations: { shared_definition: 2, no_shared_definition: 1, unknown: 0 } } }
    : row) };
  const badGuardOutput = buildTaskReportMarkdown(task, report({ analysis_evidence: evidence(badGuardSummary) }));
  assert.match(badGuardOutput, /源码证据合同无效/);
  for (const invalid of [{ ...repo, task_id: 'other-task' },
                         { ...repo, task_revision: task.revision + 1 },
                         { ...repo, source_event_sequence: task.revision + 1 },
                         { ...repo, finding_authority: true },
                         { ...repo, candidate_refs_omitted_by_kind: { taint_path: 1, logic_rule: 0 } }]) {
    const bad = buildTaskReportMarkdown(task, report({ analysis_evidence: evidence(invalid) }));
    assert.match(bad, /源码(?:分析或证据合同不完整|证据合同无效)/);
    assert.doesNotMatch(bad, /静态污点路径候选 1 条/);
  }
});

test('exports business-contract coordinate candidates without rule verdicts or source text', () => {
  const repo = {
    schema: 'bba-repository-evidence-projection-v1', task_id: taskId, task_revision: task.revision,
    state: 'static_candidates', classification: 'repository_static_candidates_not_vulnerability_evidence',
    finding_authority: false, execution_authority: false, accuracy_evaluated: false,
    source_authorization: 'native_confirmation_recorded_unverified', worker_isolation: 'not_attested', coverage: 'partial',
    deployment_binding: 'not_established', website_association: 'not_established',
    candidate_lookup_available: false, event_window_complete: true,
    latest_source_event_coverage: 'proven',
    selection_sha256: 'a'.repeat(64), source_event_sequence: 8, selected_file_count: 2,
    taint_candidate_count: 0, logic_candidate_count: 0, business_contract_candidate_count: 1,
    business_contract_candidate_omitted: 0, candidate_refs_omitted: 0,
    candidate_refs_omitted_by_kind: { taint_path: 0, logic_rule: 0, business_contract: 0 },
    analysis_candidates_omitted: 0, ordered_evidence_path_count: 0,
    complete_evidence_path_count: 0, incomplete_ordered_path_count: 0,
    incomplete_hint_count: 0, path_search_truncated: false,
    file_state_counts: { parsed: 2, partial: 0, failed: 0, unsupported: 0 },
    candidate_refs: [{ kind: 'business_contract', classification: 'static_candidate',
      candidate_ref: hashes[0], origin_semantics: 'unverified_static_contract_engine',
      snapshot_binding: { task_id: taskId, selection_sha256: 'a'.repeat(64), source_event_sequence: 8 },
      evidence_state: 'incomplete', evidence_ref: hashes[4], ordered_dataflow: 'not_proven',
      guard_coverage: 'not_evaluated', coordinate_binding: 'unordered_evidence_span_set',
      evidence_span_refs: [
        { file_ref: hashes[2], start_line: 12, end_line: 15 },
        { file_ref: hashes[3], start_line: 24, end_line: 27 }
      ] }],
    business_contract_path_associations: {
      schema: 'bba-business-contract-cpg-coordinate-association-v1',
      state: 'no_coordinate_overlap_in_scanned_candidates',
      relation: 'SAME_SNAPSHOT_COORDINATE_OVERLAP',
      basis: 'same_selection_file_ref_and_endpoint_line_within_span',
      business_contract_candidate_ref_count: 1, path_candidate_ref_count: 0,
      association_count: 0, associations_omitted: 0, associations: [],
      candidate_lookup_truncated: false, coordinate_matches_truncated: false,
      semantic_dataflow_relation: 'not_established', runtime_reachability: 'not_established',
      independent_oracle: 'not_evaluated', finding_authority: false
    },
    raw_source: 'SECRET_BUSINESS_SOURCE', raw_verdict: 'proved_violation'
  };
  const output = buildTaskReportMarkdown(task, report({ analysis_evidence: {
    schema: 'bba-task-analysis-evidence-v3', repository: repo
  } }));
  assert.match(output, /跨文件业务规则静态候选 1 条（合同引擎信号未独立验证）/);
  assert.match(output, /业务跨度与有向 CPG 路径端点的同快照坐标重合：0 条/);
  assert.match(output, /不推导业务语义、source→sink 因果或运行时可达/);
  assert.doesNotMatch(output, /SECRET_BUSINESS_SOURCE|proved\_violation/);
  const falselyOrdered = { ...repo, candidate_refs: [{ ...repo.candidate_refs[0],
    source_file_ref: hashes[2], sink_file_ref: hashes[3], source_line: 12, sink_line: 27 }] };
  const falselyOrderedOutput = buildTaskReportMarkdown(task, report({ analysis_evidence: {
    schema: 'bba-task-analysis-evidence-v3', repository: falselyOrdered
  } }));
  assert.match(falselyOrderedOutput, /源码证据合同无效/);
  const invalid = { ...repo, candidate_refs: [{ ...repo.candidate_refs[0],
    evidence_span_refs: [{ ...repo.candidate_refs[0].evidence_span_refs[0], start_line: 0 }] }] };
  const invalidOutput = buildTaskReportMarkdown(task, report({ analysis_evidence: {
    schema: 'bba-task-analysis-evidence-v3', repository: invalid
  } }));
  assert.match(invalidOutput, /源码证据合同无效/);
  assert.doesNotMatch(invalidOutput, /跨文件业务规则静态候选 1 条/);
});

test('exports only exact same-snapshot business-span to CPG-endpoint coordinate overlap', () => {
  const selection = 'a'.repeat(64), sourceFile = 'b'.repeat(64), sinkFile = 'c'.repeat(64);
  const contract = { kind: 'business_contract', classification: 'static_candidate',
    candidate_ref: '1'.repeat(64), snapshot_binding: { task_id: taskId,
      selection_sha256: selection, source_event_sequence: 8 },
    origin_semantics: 'unverified_static_contract_engine', evidence_state: 'incomplete',
    evidence_ref: '2'.repeat(64), ordered_dataflow: 'not_proven', guard_coverage: 'not_evaluated',
    coordinate_binding: 'unordered_evidence_span_set', evidence_span_refs: [
      { file_ref: sourceFile, start_line: 12, end_line: 15 },
      { file_ref: sinkFile, start_line: 24, end_line: 27 }
    ] };
  const path = { kind: 'taint_path', classification: 'static_candidate',
    candidate_ref: '3'.repeat(64), snapshot_binding: { task_id: taskId,
      selection_sha256: selection, source_event_sequence: 8 },
    origin_semantics: 'unverified_heuristic', evidence_state: 'complete',
    evidence_ref: '4'.repeat(64), ordered_dataflow: 'ordered_directed_cpg_path',
    guard_coverage: 'not_semantically_evaluated', source_file_ref: sourceFile, source_line: 12,
    sink_file_ref: sinkFile, sink_line: 24, source_scope_depth: 1, sink_scope_depth: 1 };
  const association = { association_ref: '5'.repeat(64), task_id: taskId,
    task_revision: task.revision, selection_sha256: selection, source_event_sequence: 8,
    producer_id: 'repository_evidence_projection', validity: 'current_source_snapshot',
    scope_ref: selection, business_contract_candidate_ref: contract.candidate_ref,
    business_contract_evidence_ref: contract.evidence_ref, path_candidate_ref: path.candidate_ref,
    path_evidence_ref: path.evidence_ref,
    supporting_evidence_refs: [contract.evidence_ref, path.evidence_ref],
    coordinate_matches: [
      { span_index: 0, endpoint_role: 'source_endpoint', line: 12 },
      { span_index: 1, endpoint_role: 'sink_endpoint', line: 24 }
    ], coordinate_matches_count: 2, coordinate_matches_omitted: 0,
    relation: 'SAME_SNAPSHOT_COORDINATE_OVERLAP',
    basis: 'same_selection_file_ref_and_endpoint_line_within_span',
    semantic_dataflow_relation: 'not_established', runtime_reachability: 'not_established',
    independent_oracle: 'not_evaluated',
    limitations: ['span_set_unordered', 'coordinate_overlap_not_causality'] };
  const repo = { schema: 'bba-repository-evidence-projection-v1', task_id: taskId,
    task_revision: task.revision, state: 'static_candidates',
    classification: 'repository_static_candidates_not_vulnerability_evidence',
    finding_authority: false, execution_authority: false, accuracy_evaluated: false,
    source_authorization: 'native_confirmation_recorded_unverified', worker_isolation: 'not_attested',
    coverage: 'partial', deployment_binding: 'not_established', website_association: 'not_established',
    candidate_lookup_available: false, event_window_complete: true, latest_source_event_coverage: 'proven',
    selection_sha256: selection, source_event_sequence: 8, selected_file_count: 2,
    taint_candidate_count: 1, logic_candidate_count: 0, business_contract_candidate_count: 1,
    business_contract_candidate_omitted: 0, candidate_refs_omitted: 0,
    candidate_refs_omitted_by_kind: { taint_path: 0, logic_rule: 0, business_contract: 0 },
    analysis_candidates_omitted: 0, ordered_evidence_path_count: 1,
    complete_evidence_path_count: 1, incomplete_ordered_path_count: 0, incomplete_hint_count: 0,
    path_search_truncated: false, file_state_counts: { parsed: 2, partial: 0, failed: 0, unsupported: 0 },
    candidate_refs: [contract, path],
    business_contract_path_associations: {
      schema: 'bba-business-contract-cpg-coordinate-association-v1',
      state: 'observed_coordinate_overlaps', relation: 'SAME_SNAPSHOT_COORDINATE_OVERLAP',
      basis: 'same_selection_file_ref_and_endpoint_line_within_span',
      business_contract_candidate_ref_count: 1, path_candidate_ref_count: 1,
      association_count: 1, associations_omitted: 0, associations: [association],
      candidate_lookup_truncated: false, coordinate_matches_truncated: false,
      semantic_dataflow_relation: 'not_established', runtime_reachability: 'not_established',
      independent_oracle: 'not_evaluated', finding_authority: false
    }
  };
  const output = buildTaskReportMarkdown(task, report({ analysis_evidence: {
    schema: 'bba-task-analysis-evidence-v3', repository: repo
  } }));
  assert.match(output, /业务跨度与有向 CPG 路径端点的同快照坐标重合：1 条/);
  assert.match(output, /source endpoint、sink endpoint/);
  assert.match(output, /不推导业务语义、source→sink 因果或运行时可达/);

  const wrongSnapshot = { ...repo, candidate_refs: [contract, { ...path,
    snapshot_binding: { ...path.snapshot_binding, selection_sha256: 'f'.repeat(64) } }] };
  const wrongSnapshotOutput = buildTaskReportMarkdown(task, report({ analysis_evidence: {
    schema: 'bba-task-analysis-evidence-v3', repository: wrongSnapshot
  } }));
  assert.match(wrongSnapshotOutput, /源码证据合同无效/);
  assert.doesNotMatch(wrongSnapshotOutput, /同快照坐标重合：1 条/);

  const forgedRelation = { ...repo, business_contract_path_associations: {
    ...repo.business_contract_path_associations,
    associations: [{ ...association, semantic_dataflow_relation: 'established' }]
  } };
  const forgedOutput = buildTaskReportMarkdown(task, report({ analysis_evidence: {
    schema: 'bba-task-analysis-evidence-v3', repository: forgedRelation
  } }));
  assert.match(forgedOutput, /坐标关联合同不完整；不推断坐标关系或业务语义/);
});

test('exports static FastAPI route candidates separately from fixture-only handler dispatch', () => {
  const repo = {
    schema: 'bba-repository-evidence-projection-v1', task_id: taskId, task_revision: task.revision,
    state: 'static_candidates', classification: 'repository_static_candidates_not_vulnerability_evidence',
    finding_authority: false, execution_authority: false, accuracy_evaluated: false,
    source_authorization: 'native_confirmation_recorded_unverified', worker_isolation: 'not_attested', coverage: 'partial',
    deployment_binding: 'not_established', website_association: 'not_established',
    candidate_lookup_available: false, event_window_complete: true,
    latest_source_event_coverage: 'proven',
    selection_sha256: 'a'.repeat(64), source_event_sequence: 8, selected_file_count: 1,
    taint_candidate_count: 1, logic_candidate_count: 0, candidate_refs_omitted: 0,
    candidate_refs_omitted_by_kind: { taint_path: 0, logic_rule: 0 }, analysis_candidates_omitted: 0,
    ordered_evidence_path_count: 1, complete_evidence_path_count: 1, incomplete_ordered_path_count: 0,
    incomplete_hint_count: 0, path_search_truncated: false,
    file_state_counts: { parsed: 1, partial: 0, failed: 0, unsupported: 0 },
    candidate_refs: [{ kind: 'taint_path', classification: 'static_candidate',
      candidate_ref: 'f'.repeat(64), origin_semantics: 'unverified_heuristic',
      snapshot_binding: { task_id: taskId, selection_sha256: 'a'.repeat(64), source_event_sequence: 8 },
      evidence_state: 'complete', evidence_ref: '1'.repeat(64),
      ordered_dataflow: 'ordered_directed_cpg_path', guard_coverage: 'not_semantically_evaluated',
      source_file_ref: 'a'.repeat(64), sink_file_ref: 'a'.repeat(64),
      source_line: 10, sink_line: 11, source_scope_depth: 1, sink_scope_depth: 1 }],
    route_inventory: { schema: 'bba-python-fastapi-route-inventory-v1',
      selection_sha256: 'a'.repeat(64), coverage: 'complete_for_python_fastapi_direct_decorators',
      static_candidate_count: 2, incomplete_candidate_count: 1, routes_omitted: 0,
      route_manifest_sha256: 'b'.repeat(64), routes: [{ route_ref: 'd'.repeat(64),
        handler_ref: 'e'.repeat(64), cpg_file_ref: 'a'.repeat(64),
        handler_line: 10, handler_end_line: 11, state: 'static_candidate',
        registration_state: 'direct_fastapi_app_decorator' }] },
    route_candidate_associations: { schema: 'bba-route-cpg-scope-association-v1',
      state: 'observed_scope_matches', relation: 'handler_scope_contains_cpg_endpoint',
      runtime_reachability: 'not_established', finding_authority: false, execution_authority: false,
      association_count: 1, associations_omitted: 0, associations: [{
        route_ref: 'd'.repeat(64), handler_ref: 'e'.repeat(64), candidate_ref: 'f'.repeat(64),
        candidate_kind: 'taint_path', relation: 'handler_scope_contains_cpg_endpoint',
        scope_basis: 'same_snapshot_file_ref_line_range_and_top_level_scope_depth',
        runtime_reachability: 'not_established', site_roles: ['source_endpoint', 'sink_endpoint']
      }] },
    raw_source: 'SOURCE_LITERAL_SECRET'
  };
  const dispatch = {
    schema: 'bba-route-dispatch-evidence-v1', task_id: taskId, task_revision: task.revision,
    source_selection_sha256: 'a'.repeat(64),
    state: 'verified_for_disposable_fixture',
    classification: 'fixture_route_dispatch_not_vulnerability_evidence',
    dispatch_count: 1, dispatches: [{
      attestation_sha256: 'c'.repeat(64), route_ref: 'd'.repeat(64), handler_ref: 'e'.repeat(64),
      method: 'GET', status: 200, observation_id: '22345678-1234-4234-8234-123456789abc',
      observation_ref: 'f'.repeat(64), event_sequence: task.revision,
      signer_key_id: 'fixture-trace-key'
    }], dispatches_omitted: 0, finding_authority: false, execution_authority: false,
    vulnerability_state: 'not_evaluated'
  };
  const fixtureScope = {
    schema: 'bba-fixture-dispatch-cpg-scope-association-v1',
    state: 'observed_fixture_scope_matches', task_id: taskId, task_revision: task.revision,
    selection_sha256: 'a'.repeat(64), scope_ref: 'a'.repeat(64),
    relation: 'fixture_dispatch_matches_static_cpg_candidate_scope',
    association_count: 1, associations_omitted: 0,
    associations: [{ association_ref: '9'.repeat(64), task_id: taskId, task_revision: task.revision,
      selection_sha256: 'a'.repeat(64), producer_id: 'repository_evidence_projection',
      validity: 'current_fixture_dispatch_and_source_snapshot',
      dispatch_attestation_sha256: 'c'.repeat(64), dispatch_event_sequence: task.revision,
      observation_ref: 'f'.repeat(64), route_ref: 'd'.repeat(64), handler_ref: 'e'.repeat(64),
      path_candidate_ref: 'f'.repeat(64), path_evidence_ref: '1'.repeat(64),
      scope_association_ref: '8'.repeat(64),
      supporting_evidence_refs: ['c'.repeat(64), '8'.repeat(64), '1'.repeat(64)],
      site_roles: ['source_endpoint', 'sink_endpoint'],
      scope_basis: 'same_snapshot_file_ref_line_range_and_top_level_scope_depth',
      relation: 'fixture_dispatch_matches_static_cpg_candidate_scope',
      path_execution: 'not_established', value_flow: 'not_established' }],
    candidate_lookup_truncated: false, path_execution: 'not_established', value_flow: 'not_established',
    finding_authority: false, execution_authority: false
  };
  const output = buildTaskReportMarkdown(task, report({ analysis_evidence: {
    schema: 'bba-task-analysis-evidence-v3', repository: repo, route_dispatch: dispatch,
    fixture_dispatch_candidate_associations: fixtureScope
  } }));
  assert.match(output, /FastAPI 静态 route inventory：静态候选 2，未解析\/不完整 1/);
  assert.match(output, /路由 handler 与既有 CPG 端点关联：1 条/);
  assert.match(output, /属于源码坐标关联，不证明路由请求触发该数据流或漏洞/);
  assert.match(output, /本地 fixture route→handler 观测/);
  assert.match(output, /可信本地 tracer 记录 1 条与当前源码快照匹配的 disposable fixture handler return/);
  assert.match(output, /来源未记录/);
  assert.match(output, /Fixture dispatch 与静态 CPG scope 关联/);
  assert.match(output, /精确 route\/handler 与静态 CPG scope 匹配 1 条/);
  assert.match(output, /路径执行和值流仍未建立/);
  assert.match(output, /漏洞状态仍为 not\_evaluated/);
  assert.doesNotMatch(output, /SOURCE_LITERAL_SECRET|raw route|生产路由已验证/);
  const invalidScopeLink = { ...repo, route_candidate_associations: {
    ...repo.route_candidate_associations,
    associations: [{ ...repo.route_candidate_associations.associations[0],
      runtime_reachability: 'confirmed' }]
  } };
  const invalidOutput = buildTaskReportMarkdown(task, report({ analysis_evidence: {
    schema: 'bba-task-analysis-evidence-v3', repository: invalidScopeLink, route_dispatch: dispatch,
    fixture_dispatch_candidate_associations: fixtureScope
  } }));
  assert.match(invalidOutput, /路由与 CPG 端点关联合同不完整；不建立源码坐标关系/);
});

test('renders v2 HTTP encoding and privacy-bounded parameter roles in task reports', () => {
  const output = buildTaskReportMarkdown(task, report({ analysis_evidence: {
    schema: 'bba-task-analysis-evidence-v1',
    source: { state: 'not_observed', capture_count: 0, included_count: 0, captures: [] },
    http: { state: 'observed', observation_count: 1, included_count: 1, truncated: false,
      recent_observations: [{ method: 'POST', path_shape: '/submit', query_keys: [], resource_type: 'xhr',
        status: 200, request_shape: {
          schema: 'bba-http-request-shape-v2', state: 'observed', media_type_class: 'urlencoded',
          body_shape: 'urlencoded_pairs', item_count_bucket: '2-3', body_length_bucket: '0-255',
          encoding_chain: 'form_urlencoded', charset_class: 'utf8',
          parameter_projection_state: 'observed', parameters_truncated: false,
          parameters: [
            { role: 'contact_hint', name_shape: 'alpha', value_type: 'mixed', presence: 'present', order: 1,
              raw_name: 'private_contact_field', raw_value: 'secret-contact-value' },
            { role: 'record_identifier_hint', name_shape: 'word_mixed', value_type: 'numeric', presence: 'present', order: 2,
              raw_name: 'private_record_identifier', raw_value: 'secret-record-value' },
          ],
        } }],
    },
  } }), new Date('2026-10-19T12:00:00.000Z'));

  assert.match(output, /请求形状：已观测：类型 URL 编码表单；结构 表单键值对；项数 2–3；正文长度 0–255 bytes；编码 表单 URL 编码；参数投影 已观测（参数角色：联系方式、记录标识）/);
  for (const secret of ['private_contact_field', 'secret-contact-value', 'private_record_identifier',
    'secret-record-value'])
    assert.equal(output.includes(secret), false, `report leaked ${secret}`);
});

test('exports only the matched value-free manual POST replay delta and preserves not-evaluated verdict', () => {
  const output = buildTaskReportMarkdown(task, report({ analysis_evidence: {
    schema: 'bba-task-analysis-evidence-v1',
    source: { state: 'not_observed', capture_count: 0, included_count: 0, captures: [] },
    http: { state: 'observed', observation_count: 2, included_count: 2, truncated: false,
      recent_observations: [{ method: 'POST', path_shape: '/search', query_keys: [],
        resource_type: 'http_replay', status: 200,
        manual_replay_comparison: {
          schema: 'bba-manual-http-replay-comparison-v2', state: 'baseline', mode: 'baseline',
          baseline_link_state: 'self', body_capture_state: 'complete', method: 'POST',
          read_only_confirmed: true, classification: 'client_observation_not_vulnerability_evidence'
        } }, { method: 'POST', path_shape: '/search', query_keys: [],
        resource_type: 'http_replay', status: 200,
        manual_replay_comparison: {
          schema: 'bba-manual-http-replay-comparison-v2', state: 'observed', mode: 'form_variant',
          baseline_link_state: 'matched_prior_baseline', body_capture_state: 'complete', method: 'POST',
          read_only_confirmed: true,
          comparison: { status: 'unchanged', content_type: 'unchanged',
            body_length: 'changed', body: 'changed' },
          classification: 'client_observation_not_vulnerability_evidence'
        } }],
    },
  } }), new Date('2026-10-23T12:00:00.000Z'));
  assert.match(output, /受控重放：已确认只读的 POST 表单基线已保存/);
  assert.match(output, /受控重放对照：状态未变、MIME未变、正文长度桶变化、正文指纹变化；仅为客户端观察，不是漏洞结论/);
  assert.match(output, /状态：\*\*not_evaluated\*\*/);
  assert.equal(output.includes('POST_BODY_SECRET'), false);
});

test('v2 task report includes durable Chromium interception transitions without raw request data', () => {
  const output = buildTaskReportMarkdown(task, report({ analysis_evidence: {
    schema: 'bba-task-analysis-evidence-v2',
    source: { state: 'not_observed', capture_count: 0, included_count: 0, captures: [] },
    http: { state: 'not_observed', observation_count: 0, included_count: 0, recent_observations: [] },
    http_interception: {
      state: 'observed', request_count: 1, transition_count: 3, included_count: 1, truncated: false,
      state_counts: { continued: 1 }, classification: 'client_interception_not_vulnerability_evidence',
      recent_requests: [{ method: 'POST', path_shape: '/profile/{segment}', resource_type: 'XHR',
        body_present: true, body_bytes: 49, modified: true, modified_component: 'post_form_value', final_state: 'continued',
        transitions: [{ state: 'paused' }, { state: 'continuing' }, { state: 'continued' }] }]
    }
  } }), new Date('2026-10-19T12:00:00.000Z'));
  assert.match(output, /Chromium 请求拦截（客户端操作元数据）/);
  assert.match(output, /POST .*\/profile\/\{segment\}.*已暂停 → 正在放行 → 已放行/);
  assert.match(output, /请求体 存在（49 bytes，仅长度）/);
  assert.match(output, /修改组件：POST 表单字段值/);
  assert.match(output, /不构成漏洞证据/);
  for (const secret of ['fixture-secret', 'token=secret', 'raw request body', 'Authorization', 'username', 'alice', 'probe-user'])
    assert.equal(output.includes(secret), false, `report leaked ${secret}`);
});

test('reports JavaScript dialog effects as redacted client observations, not vulnerability confirmation',()=>{
  const marker='bba-private-marker-should-not-appear';
  const output=buildTaskReportMarkdown(task,report({analysis_evidence:{
    schema:'bba-task-analysis-evidence-v2',
    source:{state:'not_observed',capture_count:0,included_count:0,captures:[]},
    http:{state:'not_observed',observation_count:0,included_count:0,recent_observations:[]},
    browser_dialogs:{state:'observed',classification:'client_script_effect_not_vulnerability_evidence',
      dialog_count:1,dismissed_count:1,dismiss_failed_count:0,events:[{
        dialog_id:'22345678-1234-4234-8234-123456789abc',dialog_type:'alert',
        frame_relation:'main_frame',message_length_bucket:'short',disposition:'dismissed',message:marker
      }]}
  }}));
  assert.match(output,/JavaScript 对话框：观察到 1 次；自动关闭 1 次，失败 0 次/);
  assert.match(output,/alert 已自动关闭（主框架）/);
  assert.match(output,/仅属浏览器客户端行为观察，不单独构成漏洞确认/);
  assert.equal(output.includes(marker),false);
  assert.match(output,/状态：\*\*not_evaluated\*\*/);
});

test('report exposes exact page-capture request binding without claiming script attribution', () => {
  const captureId = '22345678-1234-4234-8234-123456789abc';
  const output = buildTaskReportMarkdown(task, report({ analysis_evidence: {
    schema: 'bba-task-analysis-evidence-v2',
    source: { state: 'observed', capture_count: 1, included_count: 1, truncated: false,
      captures: [{ capture_id: captureId, page_path_shape: '/profile', coverage: 'partial',
        dom_counts: { element_count: 2, form_count: 0, control_count: 0, script_element_count: 1 },
        script_dom_binding: { state: 'matched_by_url_and_source_fingerprint',
          executable_script_count: 1, runtime_script_count: 1, matched_external_count: 1,
          matched_inline_count: 0, unmatched_dom_count: 0, unmatched_runtime_count: 0,
          unmatched_runtime_reason_counts: { source_url_marker_excluded: 0,
            script_url_missing: 0, script_url_out_of_scope_or_unsupported: 0,
            source_count_limit: 0, source_capacity_limit: 0,
            source_fetch_failed: 0, captured_without_unique_dom_match: 0 },
          script_url_missing_metadata_counts: {
            script_language: { javascript: 0, other: 0, unknown: 0 },
            module_class: { module: 0, non_module: 0, unknown: 0 },
            live_edit: { yes: 0, no: 0, unknown: 0 },
            embedder_name: { present: 0, absent: 0, unknown: 0 },
            source_map: { present: 0, absent: 0, unknown: 0 },
            parse_trigger_stack: { present: 0, absent: 0, unknown: 0 },
            script_length: { zero: 0, short: 0, medium: 0, long: 0, unknown: 0 },
            trigger_parent_context: { same_frame_default: 0, same_frame_non_default: 0,
              other_frame: 0, frame_unknown: 0, not_in_capture: 0, no_stack: 0, unknown: 0 },
            trigger_parent_url_state: { in_scope: 0, url_missing: 0, out_of_scope_or_unsupported: 0,
              not_applicable: 0, unknown: 0 } } },
        script_count: 1, omitted_script_count: 0, parse_status_counts: { parsed: 1 },
        static_surface_count: 0, surface_category_counts: {}, surface_references: [], scripts: [] }] },
    http: { state: 'observed', observation_count: 2, included_count: 2, truncated: false,
      recent_observations: [
        { method: 'GET', path_shape: '/api/profile', query_keys: [],
          sensitive_or_omitted_query_key_count: 0, resource_type: 'fetch', status: 200,
          page_capture_id: captureId },
        { method: 'POST', path_shape: '/profile', query_keys: [],
          sensitive_or_omitted_query_key_count: 0, resource_type: 'mainFrame', status: 200,
          response_page_capture_id: captureId, form_submission_binding: 'matched_unique' },
      ] },
    http_interception: { state: 'not_observed', request_count: 0, transition_count: 0,
      included_count: 0, truncated: false, recent_requests: [] },
    relationship_limit: 'Exact client-observed main-frame binding only; no script attribution.'
  } }), new Date('2026-10-19T12:00:00.000Z'));
  assert.match(output, /页面捕获关联：1 条请求与同任务已保存的主框架捕获绑定/);
  assert.match(output, /文档响应关联：1 条主框架导航响应与提交后的页面捕获精确绑定/);
  assert.match(output, /表单提交关联：1 条客户端记录的同源表单动作与主框架请求在同任务内匹配/);
  assert.match(output, /不证明字段值流向、脚本调用链、后端处理或漏洞/);
  assert.match(output, /URL 匹配外链 1；源码指纹匹配内联 0/);
  assert.match(output, /未关联运行时代码的去标识化原因计数/);
  assert.match(output, /无 URL 运行时记录的 CDP 元数据（仅计数，未读取源码\/URL\/函数名\/栈内容）/);
  assert.match(output, /无 URL 记录的辅助字段 presence/);
  assert.match(output, /解析触发栈顶帧元数据（上下文：同框架默认/);
  assert.match(output, /已读取但无唯一 DOM 对应 0/);
  assert.match(output, /不表示由哪个脚本发起，也不证明数据流或漏洞/);
  assert.match(output, /not_evaluated/);
});

test('only a complete, same-task, matched-control receipt can export confirmed_positive', () => {
  const full = matchedReport();
  assert.equal(reportableMatchedSuite(task, full), true);
  const output = buildTaskReportMarkdown(task, full, new Date('2026-10-19T12:00:00.000Z'));
  assert.match(output, /状态：\*\*confirmed_positive\*\*/);
  assert.match(output, /same-task matched-control suite：通过/);
  assert.match(output, /仅确认本次隔离靶场中的 typed effect/);
  assert.match(output, /0000000000000000000000000000000000000000000000000000000000000007/);
  assert.match(output, /漏洞检出准确率：\*\*未评估\*\*/);
  assert.match(output, /## 同任务复放路径/);
  assert.match(output, /候选正例：.{0,40}2 个已绑定动作/);
  assert.match(output, /ASK（不发送）：.{0,40}1 个已绑定动作/);
  assert.match(output, /fresh reset：通过/);
  assert.match(output, /12345678-1234-4234-8234-000000000001.*evidence SHA-256/);
  assert.match(output, /不代表模型检出准确率或任意网站漏洞/);

  const tampered = matchedReport({ verdict: { task_ids: ['foreign-task'] } });
  assert.equal(reportableMatchedSuite(task, tampered), false);
  assert.match(buildTaskReportMarkdown(task, tampered), /状态：\*\*candidate\*\*/);
  const missingNegative = matchedReport({ verdict: { case_statuses: { ...full.verdict.case_statuses, negative: 'confirmed_positive' } } });
  assert.equal(reportableMatchedSuite(task, missingNegative), false);
  const invalidAction = matchedReport({ verdict: { case_action_ids: { ...full.verdict.case_action_ids, candidate: ['candidate-1', actions[1]] } } });
  assert.equal(reportableMatchedSuite(task, invalidAction), false);
  assert.match(buildTaskReportMarkdown(task, invalidAction), /状态：\*\*candidate\*\*/);
  assert.doesNotMatch(buildTaskReportMarkdown(task, invalidAction), /## 同任务复放路径/);
  const missingTypedEffect = matchedReport({ verdict: { effect_type: undefined } });
  assert.equal(reportableMatchedSuite(task, missingTypedEffect), false);
  assert.match(buildTaskReportMarkdown(task, missingTypedEffect), /状态：\*\*candidate\*\*/);
});

test('exports the object-scoped prototype effect only with its dedicated evaluator contract',()=>{
  const full=matchedReport({verdict:{oracle_suite_schema:'prototype_object_effect_suite_v1',
    effect_type:'prototype_mutation_object_scoped',fixture_profile:'prototype_matched_suite_v1',
    effect_scope:'fixture_target_object_prototype_only',global_object_prototype_changed:false}});
  assert.equal(reportableMatchedSuite(task,full),true);
  const output=buildTaskReportMarkdown(task,full,new Date('2026-10-19T12:00:00.000Z'));
  assert.match(output,/prototype\\_mutation\\_object\\_scoped/);
  assert.match(output,/仅确认本次隔离靶场中的 typed effect/);
  assert.match(output,/漏洞检出准确率：\*\*未评估\*\*/);
  const globalMutation=matchedReport({verdict:{oracle_suite_schema:'prototype_object_effect_suite_v1',
    effect_type:'prototype_mutation_object_scoped',fixture_profile:'prototype_matched_suite_v1',
    effect_scope:'fixture_target_object_prototype_only',global_object_prototype_changed:true}});
  assert.equal(reportableMatchedSuite(task,globalMutation),false);
});

test('candidate and not-evaluated states stay distinct from a confirmed finding', () => {
  const candidate = report({ verdict: { status: 'candidate', reason: 'matched_control_suite_required', effect_observation: 'confirmed_positive' } });
  assert.match(buildTaskReportMarkdown(task, candidate), /状态：\*\*candidate\*\*/);
  assert.match(buildTaskReportMarkdown(task, candidate), /不能作为已确认漏洞/);
  assert.match(buildTaskReportMarkdown(task, report()), /状态：\*\*not_evaluated\*\*/);
});

test('exports structured typed-effect fields without upgrading them to a product vulnerability', () => {
  const captureId = '22345678-1234-4234-8234-123456789abc';
  const output = buildTaskReportMarkdown(task, matchedReport({
    analysis_evidence: {
      schema: 'bba-task-analysis-evidence-v2',
      source: { captures: [{ capture_id: captureId, scripts: [{
        path_shape: '/assets/app.js', source_sha256: 'a'.repeat(64)
      }] }] }
    },
    structured_effect_assessment: {
      schema: 'bba-structured-effect-assessment-v1', status: 'typed_effect_confirmed',
      title: 'DOM 脚本执行效果', vulnerability_finding_confirmed: false,
      severity: { status: 'not_assessed', value: null },
      affected_location: {
        status: 'static_dataflow_candidate_correlated', dataflow_proof: 'static_candidate_path_only',
        candidates: [{ script_path_shape: '/assets/app.js', source_sha256: 'a'.repeat(64),
          surface: 'dom_markup_write', line: 7, column: 19 }],
        dataflow_candidates: [{
          capture_id: captureId, script_path_shape: '/assets/app.js', source_sha256: 'a'.repeat(64),
          source_category: 'http_response_json', sink_category: 'dom_markup_write',
          source_line: 14, source_column: 23, sink_line: 5, sink_column: 8,
          relation: 'resolved_call_parameter', reaching_definition_hops: 2,
          sanitization: 'not_evaluated', control_flow: 'not_evaluated',
          relationship: 'static_same_script_resolved_call_candidate'
        }]
      },
      impact: { status: 'evaluator_only', summary: '隔离靶场中的浏览器 typed effect 已复现；真实业务影响未评估。' },
      root_cause: { status: 'not_established', summary: '静态图观察到 HTTP 响应值经函数参数流向 DOM 的候选路径；服务端是否回显用户输入未评估。' },
      remediation: { status: 'review_guidance', summary: '若不需要富文本，优先使用 textContent / DOM text API。' },
      reproduction: { status: 'matched_suite_passed', fresh_reset: true }
    }
  }));

  assert.match(output, /## 结构化效果评估/);
  assert.match(output, /隔离靶场 typed effect 已确认/);
  assert.match(output, /产品漏洞确认：否/);
  assert.match(output, /严重性：未评估/);
  assert.match(output, /源码摘要一致；存在局部静态数据到 DOM 写入候选路径/);
  assert.match(output, /静态 source→sink 候选（非漏洞结论）/);
  assert.ok(output.includes('`/assets/app\\.js`:7:19'));
  assert.ok(output.includes('`/assets/app\\.js`:14:23 → 5:8'));
  assert.ok(output.includes('HTTP JSON 响应 → DOM 标记写入'));
  assert.match(output, /已解析函数实参\/形参候选/);
  assert.match(output, /净化与控制流未评估/);
  assert.match(output, /真实业务影响未评估/);
  assert.match(output, /服务端是否回显用户输入/);
  assert.match(output, /HTTP 响应是否来自用户可控输入、净化与运行时因果仍未证明/);
  assert.match(output, /优先使用 textContent/);
  assert.match(output, /同任务正负对照通过；fresh reset 通过/);
  assert.match(output, /不代表模型检出准确率/);
});

test('exports a digest-bound prototype mutation source candidate without claiming runtime effect', () => {
  const captureId = '32345678-1234-4234-8234-123456789abc';
  const output = buildTaskReportMarkdown(task, report({
    analysis_evidence: {
      schema: 'bba-task-analysis-evidence-v2',
      source: { captures: [{ capture_id: captureId, scripts: [{
        path_shape: '/assets/app.js', source_sha256: 'a'.repeat(64),
      }] }] },
    },
    structured_effect_assessment: {
      schema: 'bba-structured-effect-assessment-v1', status: 'not_evaluated',
      title: null, vulnerability_finding_confirmed: false,
      severity: { status: 'not_assessed', value: null },
      affected_location: { status: 'not_correlated_to_oracle_source',
        dataflow_proof: 'not_provided', dataflow_candidates: [] },
      static_source_candidates: [{
        capture_id: captureId, script_path_shape: '/assets/app.js',
        source_sha256: 'a'.repeat(64), source_category: 'http_response_json',
        sink_category: 'prototype_set_operation', source_line: 12,
        source_column: 18, sink_line: 20, sink_column: 7,
        relation: 'resolved_call_parameter', reaching_definition_hops: 2,
        sanitization: 'not_evaluated', control_flow: 'not_evaluated',
        relationship: 'static_same_script_resolved_call_candidate',
        status: 'static_candidate_only', runtime_effect: 'not_evaluated', finding_claim: false,
      }],
      impact: { status: 'not_assessed', summary: '没有通过的同任务 typed 正负对照。' },
      root_cause: { status: 'not_established', summary: '根因未建立。' },
      remediation: { status: 'not_assessed', summary: '尚未验证修复。' },
      reproduction: { status: 'incomplete_or_unmatched', fresh_reset: false },
    },
  }));

  assert.match(output, /静态源码路径候选（非漏洞结论，运行时效果未评估）/);
  assert.match(output, /HTTP JSON 响应 → setPrototypeOf 操作/);
  assert.match(output, /原型修改语法线索不证明运行时原型发生变化/);
  assert.match(output, /产品漏洞确认：否/);
  assert.doesNotMatch(output, /原型污染已确认|漏洞已确认/);
});

test('rejects mismatched task IDs, stale snapshots and unsafe origin text', () => {
  assert.throws(() => buildTaskReportMarkdown(task, report({ task_id: 'other-task' })), /ID 不匹配/);
  assert.throws(() => buildTaskReportMarkdown(task, report({ revision: task.revision + 1 })), /任务有更新/);
  assert.throws(() => buildTaskReportMarkdown({ ...task, target_origin: 'http://user:secret@127.0.0.1:18761' }, report()), /origin 格式无效/);
});

test('exports only v3 joined signature metadata and the precise runtime-window relation', () => {
  const joined = {
    schema: 'bba-joined-evidence-binding-v1', task_id: taskId, task_revision: task.revision,
    lane_mode: 'joined', state: 'deployment_runtime_event_recorded_in_window',
    source_snapshot: { state: 'static_candidates', selection_sha256: '1'.repeat(64),
      source_event_sequence: 3 },
    build: { state: 'attested', manifest_sha256: '2'.repeat(64), artifact_sha256: '3'.repeat(64) },
    deployment: { state: 'attested', manifest_sha256: '4'.repeat(64), instance_sha256: '5'.repeat(64),
      target_origin_match: 'matched' },
    runtime: { event_count: 1, attested_window_event_count: 1,
      attested_window_event_refs: [{ event_sequence: 8, event_type: 'browser_observation_batch',
        event_sha256: '6'.repeat(64), event_recorded_at: 1792100000 }] },
    attestation: { state: 'verified', sha256: '7'.repeat(64), signer_key_id: 'build-key-v1',
      trust_store_sha256: '8'.repeat(64), signature: 'PRIVATE-SIGNATURE-MUST-NOT-EXPORT' },
    established_relations: ['source_snapshot_to_build', 'build_to_deployment',
      'deployment_to_runtime_event_recording_window'],
    route_to_handler: 'not_established', finding_authority: false, execution_authority: false,
    raw_source: 'PRIVATE-SOURCE-MUST-NOT-EXPORT'
  };
  const output = buildTaskReportMarkdown(task, report({ analysis_evidence: {
    schema: 'bba-task-analysis-evidence-v3', joined_evidence_binding: joined
  } }));
  assert.match(output, /源码—依赖—构建—部署—运行时绑定/);
  assert.ok(output.includes('`deployment_to_runtime_event_recording_window`'));
  assert.match(output, /route→handler：\*\*未建立\*\*/);
  assert.doesNotMatch(output, /PRIVATE-SIGNATURE-MUST-NOT-EXPORT|PRIVATE-SOURCE-MUST-NOT-EXPORT/);
});

test('loads a consistent task/report revision and retries one racing update', async () => {
  const newer = { ...task, revision: 10, status: 'partial' };
  const updatedReport = report({ revision: 10, task_status: 'partial' });
  const tasks = [task, newer, newer, newer];
  const reports = [report(), updatedReport];
  const calls = [];
  const client = {
    id: id => `/${id}`,
    async get(id) { calls.push(['get', id]); return tasks.shift(); },
    async report(id) { calls.push(['report', id]); return reports.shift(); }
  };
  const snapshot = await loadStableTaskSnapshot(client, taskId);
  assert.equal(snapshot.task.revision, 10);
  assert.equal(snapshot.report.revision, 10);
  assert.equal(calls.length, 6);
  await assert.rejects(() => loadStableTaskSnapshot({
    id: client.id, get: async () => task, report: async () => report({ revision: 8 })
  }, taskId), /持续更新/);
});

test('renders a self-contained, escaped semantic HTML report', () => {
  const html = buildTaskReportHtml(task, report({
    structured_effect_assessment: {
      schema: 'bba-structured-effect-assessment-v1', status: 'candidate',
      title: '<img onerror=alert(1)>',
      severity: { status: 'not_assessed' }, affected_location: {},
      impact: { summary: '<img src=x onerror=alert(1)>' },
      root_cause: { summary: '没有独立证据' },
      remediation: { summary: '仅供复核' }, reproduction: {}
    }
  }), new Date('2026-10-19T12:00:00.000Z'));
  assert.match(html, /^<!doctype html>/);
  assert.match(html, /<html lang="zh-CN">/);
  assert.match(html, /<h1>BlackboxAnalyze 任务证据报告<\/h1>/);
  assert.match(html, /<h2>结论<\/h2>/);
  assert.match(html, /<ul class="report-list">/);
  assert.match(html, /<strong>not_evaluated<\/strong>/);
  assert.ok(html.includes('disposable_evaluator_only'));
  assert.equal(html.includes('disposable\\_evaluator\\_only'), false);
  assert.match(html, /&lt;img/);
  assert.equal(html.includes('<img'), false);
  assert.equal(html.includes('<script'), false);
  assert.equal(/<[^>]+\sonerror=/.test(html), false);
  assert.match(html, /Content-Security-Policy/);
  assert.equal(html.includes('https://'), false);
});

test('writes Markdown and HTML through the selected save location; cancel writes nothing', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-task-report-'));
  try {
    const filePath = path.join(dir, 'task.md');
    const calls = [];
    const client = {
      id: id => `/${id}`,
      get: async () => task,
      report: async () => report()
    };
    const saved = await saveTaskReport({ taskClient: client, taskId, owner: {},
      dialog: { async showSaveDialog(owner, options) { calls.push({ owner, options }); return { canceled: false, filePath }; } } });
    assert.equal(saved, true);
    assert.match(await fs.readFile(filePath, 'utf8'), /BlackboxAnalyze 任务证据报告/);
    assert.equal(calls[0].options.defaultPath, `blackbox-task-evidence-${taskId.slice(0, 8)}.md`);
    assert.deepEqual(calls[0].options.filters, [
      { name: 'Markdown', extensions: ['md'] },
      { name: 'PDF', extensions: ['pdf'] },
      { name: 'HTML', extensions: ['html'] }
    ]);
    const htmlPath = path.join(dir, 'task.html');
    const savedHtml = await saveTaskReport({ taskClient: client, taskId, owner: {},
      dialog: { async showSaveDialog() { return { canceled: false, filePath: htmlPath, filterIndex: 2 }; } } });
    assert.equal(savedHtml, true);
    assert.match(await fs.readFile(htmlPath, 'utf8'), /^<!doctype html>/);
    const extensionlessPath = path.join(dir, 'extensionless');
    await saveTaskReport({ taskClient: client, taskId,
      dialog: { async showSaveDialog() { return { canceled: false, filePath: extensionlessPath, filterIndex: 2 }; } } });
    assert.match(await fs.readFile(extensionlessPath + '.html', 'utf8'), /^<!doctype html>/);
    // PDF: rendered through the injected renderer, written as bytes. Without a renderer
    // the export must refuse rather than write an empty file.
    const pdfPath = path.join(dir, 'task.pdf');
    const pdfBytes = Buffer.from('%PDF-1.4 fake');
    const rendered = [];
    const savedPdf = await saveTaskReport({ taskClient: client, taskId,
      dialog: { async showSaveDialog() { return { canceled: false, filePath: pdfPath }; } },
      renderPdf: async html => { rendered.push(html); return pdfBytes; } });
    assert.equal(savedPdf, true);
    assert.equal(rendered.length, 1);
    assert.match(rendered[0], /^<!doctype html>/);
    assert.deepEqual(await fs.readFile(pdfPath), pdfBytes);
    await assert.rejects(() => saveTaskReport({ taskClient: client, taskId,
      dialog: { async showSaveDialog() { return { canceled: false, filePath: path.join(dir, 'norender.pdf') }; } } }),
    /PDF 导出不可用/);
    await assert.rejects(() => saveTaskReport({ taskClient: client, taskId,
      dialog: { async showSaveDialog() { return { canceled: false, filePath: path.join(dir, 'task.txt') }; } } }),
    /需使用 \.md、\.pdf 或 \.html/);
    const cancelledPath = path.join(dir, 'cancelled.md');
    const cancelled = await saveTaskReport({ taskClient: client, taskId,
      dialog: { showSaveDialog: async () => ({ canceled: true }) } });
    assert.equal(cancelled, false);
    await assert.rejects(fs.stat(cancelledPath), { code: 'ENOENT' });
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
});

test('report names each model head role including the white-box logic-pair head', () => {
  const legacyReceipts = [
    { slot: 'A', head_role: 'page_observation', model_profile: 'legacy_v1',
      model_id: 'pg384-browser-v1', forward_count: 1 },
    { slot: 'B', head_role: 'whitebox_logic_pair', model_profile: 'legacy_v1',
      model_id: 'pg588-v5-single-graph', forward_count: 1 },
  ];
  const output = buildTaskReportMarkdown(task, report({ model_receipts: legacyReceipts }),
    new Date('2026-10-30T06:00:00.000Z'));
  const roleLine = output.split('\n').find(row => row.includes('pg588-v5-single-graph'));
  assert.ok(roleLine, 'model head role line missing');
  // The white-box head must be presented by role, not as an unlabelled legacy slot.
  assert.match(roleLine, /\u767d\u76d2\u903b\u8f91\u5bf9/);
  assert.match(roleLine, /forward 1/);
  // A loaded and forwarded head is not an accuracy claim.
  assert.match(roleLine, /\u4e0d\u8868\u793a\u51c6\u786e\u7387/);
  assert.doesNotMatch(roleLine, /confirmed_positive/);
});

test('model head role falls back from model identity for receipts stored before R1', () => {
  const stored = [
    { slot: 'A', model_id: 'pg384-browser-v1', forward_count: 1 },
    { slot: 'B', model_id: 'pg588-v5-single-graph', forward_count: 1 },
  ];
  const output = buildTaskReportMarkdown(task, report({ model_receipts: stored }),
    new Date('2026-10-30T06:00:00.000Z'));
  const roleLine = output.split('\n').find(row => row.includes('pg588-v5-single-graph'));
  assert.ok(roleLine, 'model head role line missing for legacy receipts');
  assert.match(roleLine, /\u767d\u76d2\u903b\u8f91\u5bf9/);
});

test('reports the white-box logic-pair head state from the page candidate receipt', () => {
  const captureId = '82345678-1234-4234-8234-123456789abc';
  const shaA = 'a'.repeat(64);
  const shaB = 'b'.repeat(64);
  const base = {
    task_id: taskId, capture_id: captureId, model_id: 'bba-B-return-member-v34.2-v1.3',
    checkpoint_sha256: '4560fa7ab5ecb926e536a862d94a72065884c1383ea284b3dd3e0d2ce379bdaa',
    forward_count: 1, scripts: [{ source_sha256: shaA, status: 'forwarded', forward_count: 1,
      score: 0.5, input_sha256: shaB }],
    training: false, execution_granted: false, accuracy_evaluated: false,
    promotion_allowed: false, model_a_forward_count: 0,
    model_a_preflight: { model_id: 'bba-A-collector-coordinates-v2', checkpoint_sha256: shaA,
      input_sha256: shaB, forward_count: 0, accuracy_evaluated: false, promotion_allowed: false }
  };
  const head = (overrides = {}) => ({
    status: 'passed', head_role: 'whitebox_logic_pair', model_id: 'pg588-v5-single-graph',
    checkpoint_sha256: '3c7137dd8eee9dd42fb602534f3be2c9f0eb445eb156185818dfdb770c17adb6',
    device: 'cpu', training: false, promotion_allowed: false, accuracy_evaluated: false,
    finding_authority: false, execution_granted: false, forward_count: 1, coverage: 'complete',
    scripts: [{ source_sha256: shaA, status: 'forwarded', forward_count: 1, score: 0.03,
      input_sha256: shaB }], ...overrides });
  const render = whiteboxHead => buildTaskReportMarkdown(task, report({
    browser_candidate_receipts: [{ ...base, whitebox_head: whiteboxHead }],
    analysis_evidence: { schema: 'bba-task-analysis-evidence-v1',
      source: { captures: [{ capture_id: captureId, page_path_shape: '/', scripts: [] }] } }
  }));
  const line = value => String(value).split('\n').find(row => row.includes('\u767d\u76d2\u903b\u8f91\u5bf9\u5934'));

  const forwarded = line(render(head()));
  assert.ok(forwarded, 'white-box head line missing');
  assert.match(forwarded, /\u5df2\u771f\u5b9e\u524d\u5411 1 \u6b21/);
  assert.match(forwarded, /\u4e0d\u8868\u793a\u51c6\u786e\u7387/);
  assert.doesNotMatch(forwarded, /confirmed_positive/);

  const unavailable = line(render(head({ status: 'unavailable', reason: 'whitebox_worker_timeout',
    forward_count: 0, coverage: 'none', scripts: [] })));
  assert.match(unavailable, /\u672a\u8fd0\u884c/);
  assert.match(unavailable, /\u672a\u4ea7\u751f\u7ed3\u8bba\u6216\u6743\u9650/);

  // Receipts written before R2 must read as unknown, not as "the head did not run".
  const missing = line(render(undefined));
  assert.match(missing, /\u672a\u5305\u542b\u767d\u76d2\u5934\u8bb0\u5f55/);

  const violation = line(render(head({ finding_authority: true })));
  assert.match(violation, /\u4e0d\u7b26\u5408\u5951\u7ea6/);

  const partial = line(render(head({ coverage: 'partial', scripts: [
    { source_sha256: shaA, status: 'forwarded', forward_count: 1, score: 0.03, input_sha256: shaB },
    { source_sha256: shaB, status: 'input_rejected', forward_count: 0,
      reason: 'whitebox_projection_rejected' }] })));
  assert.match(partial, /\u90e8\u5206\u811a\u672c\u5df2\u524d\u5411/);
  assert.match(partial, /\u88ab\u62d2\u7edd 1 \u4e2a/);
});

test('the report states the session honestly instead of implying one', () => {
  const render = report => buildTaskReportMarkdown(task, report);

  // no import recorded: unobserved, and explicitly NOT "verified anonymous"
  const none = render(report({ session_import: {
    state: 'not_observed', mode: null, imported_cookie_count: null,
    session_role_class: null, auth_scope_class: null, cookie_count_bucket: null,
    credential_class_present: null, classification_basis: null } }));
  assert.match(none, /未导入登录态/);
  assert.match(none, /not_observed/);
  assert.match(none, /不等于/);

  // authenticated: role, count, basis and boundary, but never a cookie
  const authed = render(report({ session_import: {
    state: 'observed_authenticated', mode: 'browser_profile', imported_cookie_count: 3,
    session_role_class: 'authenticated', auth_scope_class: 'single_origin',
    cookie_count_bucket: 'few', credential_class_present: true,
    classification_basis: 'cookie_name_shape_heuristic_v1',
    claim_boundary: 'BUILTINBOUNDARY',
    cookies: [{ name: 'sid', value: 'SUPERSECRET' }] } }));
  assert.match(authed, /已导入登录态/);
  assert.match(authed, /已登录/);
  assert.match(authed, /写入 cookie 3 个/);
  assert.match(authed, /启发式形状/);
  assert.match(authed, /BUILTINBOUNDARY/);
  assert.doesNotMatch(authed, /SUPERSECRET/);
  // the projection never reads `cookies`, so a stray field cannot leak through
  assert.doesNotMatch(authed, /sid=/);

  // imported, nothing applied: distinguishable from both of the above
  const empty = render(report({ session_import: {
    state: 'observed_unauthenticated', mode: 'cookie_jar', imported_cookie_count: 0,
    session_role_class: 'anonymous', auth_scope_class: 'unknown',
    cookie_count_bucket: 'zero', credential_class_present: false,
    classification_basis: 'cookie_name_shape_heuristic_v1' } }));
  assert.match(empty, /没有可用 cookie/);
  assert.match(empty, /observed/);
  assert.notEqual(empty, none);

  // an inconsistent or absent projection must not be guessed at
  const inconsistent = render(report({ session_import: {
    state: 'observed_authenticated', mode: null, imported_cookie_count: null,
    session_role_class: null } }));
  assert.match(inconsistent, /不完整或字段不一致/);
  assert.doesNotMatch(inconsistent, /已登录/);

  const missing = render(report({}));
  assert.match(missing, /未记录登录态投影/);
});

// --- parameter roles: the report must name the parameter class, never the name ---------

function parameterRoleReport(projection) {
  return report({
    active_probe_summaries: [{
      kind: 'active_probe_summary', schema_version: 'bba-task-active-probe-summary-v1',
      task_id: taskId, plan_receipt_sha256: hashes[0], preflight_sha256: hashes[1],
      session_id: 'fixture-session-not-rendered', target_identity_sha256: hashes[2],
      scanner_schema_version: 'sift-lab-active-scan-v1', scanner_evidence_sha256: hashes[3],
      counts: { routes: 2, planned: 2, sent: 2, blocked: 0, adapter_required: 0,
        candidate: 0, clean: 1, abstain: 0, confirmed_positive: 1 },
      evaluation_status: 'evaluator_confirmed_positive', finding_status: 'not_evaluated',
      accuracy_evaluated: false, model_detection_claim: false,
      raw_requests_persisted: false, raw_responses_persisted: false, reset_verified: true,
      action_ids: [actions[0], actions[1]], evidence_sha256: [hashes[4], hashes[5]],
      promotion: { training: false, memory: false, payload_catalog: false,
        vulnerability_claim: false },
    }],
    parameter_roles: projection,
  });
}

const OBSERVED_PARAMETER_ROLES = {
  schema: 'bba-task-parameter-roles-v1', taxonomy_version: 'pg331-parameter-role-v1',
  classification_basis: 'parameter_name_shape_heuristic_v1', state: 'observed',
  projected_observation_count: 2, unprojected_observation_count: 0,
  unprojected_reasons: {}, parameter_count: 2, placements: { query: 2 },
  roles: ['query_term'], role_counts: { query_term: 2 },
  role_is_heuristic_not_semantic_proof: true, raw_names_included: false,
  finding_authority: false, limit: 'a role is not a finding',
};

test('the report names the parameter role without ever printing the name', () => {
  const output = buildTaskReportMarkdown(task, parameterRoleReport(OBSERVED_PARAMETER_ROLES));
  assert.match(output, /- 参数角色：检索词 × 2（共 2 个参数；位置 query × 2）/);
  assert.match(output, /角色由参数名的形状推断/);
  assert.match(output, /不代表参数值可控；不是漏洞结论/);
  // The verdict is untouched by a role projection.
  assert.match(output, /- 状态：\*\*not_evaluated\*\*/);

  const html = buildTaskReportHtml(task, parameterRoleReport(OBSERVED_PARAMETER_ROLES));
  assert.match(html, /参数角色/);
  assert.match(html, /检索词/);
});

test('the report keeps "names were never recorded" distinct from "no parameters"', () => {
  const notObserved = buildTaskReportMarkdown(task, parameterRoleReport({
    ...OBSERVED_PARAMETER_ROLES, state: 'not_observed', projected_observation_count: 0,
    parameter_count: 0, placements: {}, roles: [], role_counts: {},
    unprojected_observation_count: 2,
    unprojected_reasons: { form_field_names_not_projected: 2 },
  }));
  assert.match(notObserved, /参数角色：未观测到可投影的参数名/);
  assert.match(notObserved, /form_field_names_not_projected/);
  assert.match(notObserved, /这不等于该请求没有参数/);
  assert.doesNotMatch(notObserved, /检索词 ×/);
});

test('a partial projection reports both the roles and what could not be projected', () => {
  const partial = buildTaskReportMarkdown(task, parameterRoleReport({
    ...OBSERVED_PARAMETER_ROLES, state: 'partial', projected_observation_count: 1,
    unprojected_observation_count: 1,
    unprojected_reasons: { form_field_names_not_projected: 1 },
    parameter_count: 1, placements: { query: 1 }, role_counts: { query_term: 1 },
  }));
  assert.match(partial, /检索词 × 1/);
  assert.match(partial, /1 条观测无法投影参数名/);
  assert.match(partial, /缺失不等于没有参数/);
});

test('an invalid or authoritative parameter projection is refused, not rendered', () => {
  const injected = buildTaskReportMarkdown(task, parameterRoleReport({
    ...OBSERVED_PARAMETER_ROLES, raw_names_included: true }));
  assert.match(injected, /参数角色：任务内投影不完整或无效/);
  assert.doesNotMatch(injected, /检索词 × /);

  const unauthorized = buildTaskReportMarkdown(task, parameterRoleReport({
    ...OBSERVED_PARAMETER_ROLES, finding_authority: true }));
  assert.match(unauthorized, /参数角色：任务内投影不完整或无效/);

  const undeclaredRole = buildTaskReportMarkdown(task, parameterRoleReport({
    ...OBSERVED_PARAMETER_ROLES, roles: ['sql_injection'], role_counts: { sql_injection: 1 } }));
  assert.match(undeclaredRole, /参数角色：任务内投影不完整或无效/);

  const undeclaredPlacement = buildTaskReportMarkdown(task, parameterRoleReport({
    ...OBSERVED_PARAMETER_ROLES, placements: { cookie: 1 } }));
  assert.match(undeclaredPlacement, /参数角色：任务内投影不完整或无效/);
});

test('a report with no parameter projection simply omits the line', () => {
  const output = buildTaskReportMarkdown(task, parameterRoleReport(undefined));
  assert.match(output, /有界黑盒探测/);
  assert.doesNotMatch(output, /参数角色/);
});

// --- the localization section stands on its own, not only inside a probe section --------

test('a task that only browsed still reports where the investigation is pointed', () => {
  // No active_probe_summary at all: the user logged in and browsed.  Before this section
  // existed the report said nothing about parameters in exactly that situation.
  const output = buildTaskReportMarkdown(task, report({
    parameter_roles: OBSERVED_PARAMETER_ROLES }));

  assert.match(output, /## 参数定位/);
  assert.match(output, /- 参数角色：检索词 × 2（共 2 个参数；位置 query × 2）/);
  assert.match(output, /不构成发送许可/);
  // The section comes before the conclusion so it is read as context, not as a verdict.
  assert.ok(output.indexOf('## 参数定位') < output.indexOf('## 结论'));
});

test('the localization section appears exactly once even when a probe summary exists', () => {
  const output = buildTaskReportMarkdown(task,
    parameterRoleReport(OBSERVED_PARAMETER_ROLES));

  assert.equal((output.match(/## 参数定位/g) || []).length, 1);
  // The same fact printed twice would read as two independent confirmations.
  assert.equal((output.match(/- 参数角色：检索词 × 2/g) || []).length, 1);
});

test('a report without any projection opens no localization section', () => {
  const output = buildTaskReportMarkdown(task, report({}));

  assert.doesNotMatch(output, /## 参数定位/);
  assert.doesNotMatch(output, /参数角色/);
});

test('a not-observed section says so and never shows a role count', () => {
  const output = buildTaskReportMarkdown(task, report({
    parameter_roles: { ...OBSERVED_PARAMETER_ROLES, state: 'not_observed',
      projected_observation_count: 0, parameter_count: 0, placements: {},
      roles: [], role_counts: {}, unprojected_observation_count: 3,
      unprojected_reasons: { form_field_names_not_projected: 3 } } }));

  assert.match(output, /## 参数定位/);
  assert.match(output, /未观测到可投影的参数名/);
  assert.match(output, /没有任何已绑定观测/);
  assert.doesNotMatch(output, /检索词 ×/);
});

// --- where the page writes is a separate fact, never merged into the parameter rows ----

const INJECTION_SURFACES = {
  schema: 'bba-task-injection-surfaces-v1', state: 'observed', surface_count: 3,
  surfaces: ['dom_markup_write', 'prototype_member_write'],
  surface_counts: { dom_markup_write: 2, prototype_member_write: 1 },
  evidence_basis: 'static_source_review_of_delivered_page_scripts',
  runtime_effect: 'not_evaluated', linkage_to_parameters: 'not_established',
  raw_source_included: false, finding_authority: false, limit: 'no linkage claimed',
};

test('the report names injection surfaces without joining them to the parameters', () => {
  const output = buildTaskReportMarkdown(task, report({
    parameter_roles: OBSERVED_PARAMETER_ROLES, injection_surfaces: INJECTION_SURFACES }));

  assert.match(output, /- 注入面（静态源码评审，效果未评估）：DOM 标记写入 ×2；原型成员写入 ×1/);
  assert.match(output, /与上面的参数类来自不同证据源，两者之间未建立数据流关联/);
  // The separation is the whole point: a single row claiming "search_term → innerHTML"
  // would be a dataflow assertion nothing measured.
  assert.doesNotMatch(output, /检索词.*→.*DOM 标记写入/);
  assert.match(output, /- 状态：\*\*not_evaluated\*\*/);
});

test('an unrecorded injection surface says so instead of reading as "writes nowhere"', () => {
  const output = buildTaskReportMarkdown(task, report({
    parameter_roles: OBSERVED_PARAMETER_ROLES,
    injection_surfaces: { ...INJECTION_SURFACES, state: 'not_observed',
      surface_count: 0, surfaces: [], surface_counts: {} } }));

  assert.match(output, /未记录到可命名的写入面/);
  assert.match(output, /这不等于页面没有写入点/);
});

test('an out-of-contract or authoritative surface projection is refused', () => {
  for (const override of [{ linkage_to_parameters: 'established' },
    { runtime_effect: 'observed' }, { finding_authority: true },
    { raw_source_included: true }]) {
    const output = buildTaskReportMarkdown(task, report({
      parameter_roles: OBSERVED_PARAMETER_ROLES,
      injection_surfaces: { ...INJECTION_SURFACES, ...override } }));
    assert.match(output, /注入面：投影不符合契约或越界声明，未据此展示/);
  }

  const undeclared = buildTaskReportMarkdown(task, report({
    parameter_roles: OBSERVED_PARAMETER_ROLES,
    injection_surfaces: { ...INJECTION_SURFACES, surfaces: ['sql_query'],
      surface_counts: { sql_query: 1 } } }));
  assert.match(undeclared, /注入面：投影不符合契约，未据此展示/);
});


const LOCATOR_EVIDENCE = {
  signed_sources: 2, probe_actions: 1, replay_observations: 1,
  evidence_sha256_prefixes: ['0123456789ab'], prefix_chars: 12, finding_authority: false,
};

test('the localisation says which signed sources it rests on', () => {
  const output = buildTaskReportMarkdown(task, report({
    parameter_roles: { ...OBSERVED_PARAMETER_ROLES, locator_evidence: LOCATOR_EVIDENCE } }));

  assert.match(output, /- 定位证据：2 条已签名来源（探测动作 1、手动重放观测 1）/);
  assert.match(output, /证据 SHA-256 前缀 `0123456789ab…`/);
  // A pointer, never a verdict.
  assert.match(output, /- 状态：\*\*not_evaluated\*\*/);
});

test('an inconsistent evidence pointer is refused instead of rendered', () => {
  const mismatched = buildTaskReportMarkdown(task, report({
    parameter_roles: { ...OBSERVED_PARAMETER_ROLES,
      locator_evidence: { ...LOCATOR_EVIDENCE, probe_actions: 3 } } }));
  assert.match(mismatched, /来源计数不完整或无效/);

  const authoritative = buildTaskReportMarkdown(task, report({
    parameter_roles: { ...OBSERVED_PARAMETER_ROLES,
      locator_evidence: { ...LOCATOR_EVIDENCE, finding_authority: true } } }));
  assert.match(authoritative, /来源计数不完整或无效/);

  const badPrefix = buildTaskReportMarkdown(task, report({
    parameter_roles: { ...OBSERVED_PARAMETER_ROLES,
      locator_evidence: { ...LOCATOR_EVIDENCE, evidence_sha256_prefixes: ['ZZZZZZZZZZZZ'] } } }));
  assert.match(badPrefix, /来源计数不完整或无效/);
});

test('a probe-only localisation without a recorded digest says so', () => {
  const output = buildTaskReportMarkdown(task, report({
    parameter_roles: { ...OBSERVED_PARAMETER_ROLES,
      locator_evidence: { signed_sources: 1, probe_actions: 1, replay_observations: 0,
        evidence_sha256_prefixes: [], prefix_chars: 12, finding_authority: false } } }));

  assert.match(output, /1 条已签名来源（探测动作 1）/);
  assert.match(output, /证据摘要未记录/);
  assert.doesNotMatch(output, /定位证据：.*前缀/, output);
});

test('a projection without an evidence pointer prints no evidence line', () => {
  const output = buildTaskReportMarkdown(task, report({
    parameter_roles: OBSERVED_PARAMETER_ROLES }));

  assert.match(output, /## 参数定位/);
  assert.doesNotMatch(output, /定位证据/);
});
