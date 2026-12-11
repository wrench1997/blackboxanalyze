'use strict';
// Closed vocabulary shared with app/browser_source_flow.py.  A value nobody computed is
// still rejected, so widening these guards keeps the anti-fabrication property.
const SANITIZATION_VOCABULARY = new Set(['not_evaluated', 'observed_matching_sink',
  'absent_in_value_expression']);

const fs = require('node:fs/promises');
const path = require('node:path');
const { requestShapeSummary } = require('./http-shape-presentation.js');
const {
  buildRongjiReportHtml,
  computeHostRiskScore,
  hostSecurityGrade,
  networkSecurityGrade,
} = require('./rongji-report-template.cjs');

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const SHA256 = /^[0-9a-f]{64}$/;
const SAFE_QUERY_KEY = /^[A-Za-z][A-Za-z0-9_.-]{0,31}$/;
const SENSITIVE_QUERY_KEY = /(?:auth|cookie|csrf|credential|jwt|key|password|passwd|secret|session|signature|token)/i;
const SAFE_PATH_SEGMENT = /^[A-Za-z0-9._~-]{1,48}$/;
const UUID_PATH_SEGMENT = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const HEX_SECRET_SEGMENT = /^[0-9a-f]{20,}$/i;
const MD_TICK = String.fromCharCode(96);
const LANES = ['candidate', 'reference', 'negative', 'ASK'];
// Mirrors app/audit_param_role.py -> pg331-parameter-role-v1 (append-only in the rules
// file).  A role is a name-shape guess; the exporter must never invent a ninth value.
const PARAMETER_ROLES = ['identifier', 'query_term', 'submit_control', 'anti_csrf',
  'destination', 'account_identifier', 'hidden_field', 'named_field'];
const PARAMETER_PLACEMENTS = ['query', 'form', 'path', 'json', 'unknown'];
const EXPECTED_CASES = {
  candidate: 'confirmed_positive',
  reference: 'confirmed_positive',
  negative: 'matched_negative',
  ASK: 'not_evaluated'
};
const DEEPSEEK_ERROR_LABELS = new Map([
  ['deepseek_http_error', '服务返回 HTTP 错误'],
  ['deepseek_unavailable', '服务暂不可用'],
  ['deepseek_response_too_large', '响应超过大小限制'],
  ['deepseek_response_invalid', '响应格式无效'],
  ['deepseek_plan_response_invalid', '计划响应格式无效'],
  ['deepseek_model_identity_mismatch', '模型身份不匹配'],
  ['deepseek_tool_output_rejected', '工具响应未通过校验'],
  ['deepseek_plan_contract_rejected', '计划未通过合同校验'],
  ['deepseek_plan_tool_not_allowed', '计划请求了未开放工具'],
  ['deepseek_plan_action_not_allowed', '当前任务状态不允许该动作']
]);
const DEEPSEEK_TOOL_FAILURE_LABELS = new Map([
  ['source_analysis_failed', '页面源码分析未完成'],
  ['http_history_unavailable', 'HTTP 历史不可用'],
  ['task_state_changed', '任务状态已变化'],
  ['browser_unavailable', '当前任务 Chromium 不可用']
]);
const ABSTRACT_ACTION_LABELS = new Map([
  ['ASK', '请求补充观测'], ['ASSEMBLE', '组装计划'],
  ['REPAIR', '修订计划'], ['ABSTAIN', '弃权']
]);
const FEEDBACK_FAILURE_LABELS = new Map([
  ['task_state_changed', '任务状态已变化'],
  ['provider_unavailable', 'DeepSeek 暂不可用'],
  ['provider_response_invalid', 'DeepSeek 响应未通过合同校验'],
  ['feedback_strategy_unavailable', '没有新的源绑定后续策略'],
  ['feedback_context_invalid', '反馈证据未通过校验'],
  ['feedback_store_rejected', '任务服务拒绝反馈回执'],
  ['internal_failure', '内部错误']
]);
const FAILURE_CATEGORY_LABELS = new Map([
  ['http_error', 'HTTP 错误'], ['timeout', '连接超时'],
  ['connection_error', '连接失败'], ['network_error', '网络错误'],
  ['url_error', '地址错误'], ['transport_error', '传输错误']
]);
const RESPONSE_TYPE_LABELS = new Map([
  ['html', 'HTML'], ['json', 'JSON'], ['javascript', 'JavaScript'], ['css', 'CSS'],
  ['xml', 'XML'], ['image', '图片'], ['font', '字体'], ['media', '音视频'],
  ['document', '文档'], ['other', '其他'], ['unknown', '未知'],
  ['not_observed', '未观察到']
]);
const RESPONSE_LENGTH_LABELS = new Map([
  ['0-255', '0–255 bytes'], ['256-1023', '256–1,023 bytes'],
  ['1024-4095', '1,024–4,095 bytes'], ['4096-16383', '4,096–16,383 bytes'],
  ['16384+', '16,384 bytes 以上'], ['unknown', '未知'], ['not_observed', '未观察到']
]);
const TRANSPORT_ERROR_LABELS = new Map([
  ['name_resolution', '名称解析失败'], ['connection', '连接失败'], ['timeout', '超时'],
  ['tls', 'TLS 握手或证书错误'], ['blocked', '请求被阻止'], ['aborted', '请求中止'],
  ['other', '其他传输错误'], ['unknown', '类别未知'], ['invalid', '记录无效']
]);
const MODEL_A_READINESS_LABELS = new Map([
  ['blocked_input_vocabulary_and_untrained_rows', '网页输入词表/新增坐标未训练'],
  ['blocked_input_vocabulary', '网页输入词表不兼容'],
  ['quarantined_untrained_collector_coordinates', '网页采集坐标尚未训练'],
  ['preflight_only_no_forward', '预检完成']
]);
const CANDIDATE_FAILURE_LABELS = new Map([
  ['candidate_worker_timeout', '候选进程超时'],
  ['candidate_worker_failed', '候选进程失败'],
  ['candidate_worker_protocol_error', '候选回执格式错误'],
  ['candidate_receipt_binding_mismatch', '回执绑定校验失败'],
  ['candidate_forward_count_or_output_invalid', '前向计数或输出校验失败'],
  ['candidate_script_status_invalid', '脚本处理状态无效'],
  ['source_capacity_exceeded', '页面脚本超出候选处理上限']
]);

function record(value) {
  return value && typeof value === 'object' && !Array.isArray(value) ? value : null;
}

function list(value) {
  return Array.isArray(value) ? value : [];
}

function number(value) {
  return Number.isSafeInteger(value) && value >= 0 ? value : 0;
}

function markdown(value, max = 240) {
  const text = typeof value === 'string' ? value : '';
  return text.normalize('NFKC').replace(/[\u0000-\u001f\u007f]/g, ' ')
    .replace(/\s+/g, ' ').trim().slice(0, max)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/[\\`*_{}\[\]()#+.!|~-]/g, '\\$&');
}

function code(value) {
  return MD_TICK + value + MD_TICK;
}

function safePathShape(value) {
  if (typeof value !== 'string' || value.length > 1024 || !value.startsWith('/') || value.startsWith('//') ||
      value.includes('?') || value.includes('#') || value.includes('\\')) return '/';
  return value.split('/').map(segment => {
    if (!segment) return '';
    if (segment.length > 48 || segment.includes('@') || segment.includes('=') ||
        !SAFE_PATH_SEGMENT.test(segment) || /^[0-9]+$/.test(segment) ||
        UUID_PATH_SEGMENT.test(segment) || HEX_SECRET_SEGMENT.test(segment)) return '{segment}';
    return segment;
  }).join('/').slice(0, 160) || '/';
}

function statusLabel(value) {
  const labels = new Map([
    ['observed', '已观察'], ['not_observed', '未观察'], ['incomplete', '不完整'],
    ['unavailable', '未提供'], ['unknown', '未知']
  ]);
  return labels.get(value) || '未知';
}

const SURFACE_LABELS = new Map([
  ['dom_markup_write', 'DOM 标记写入'],
  ['dom_text_write', 'DOM 文本写入'],
  ['prototype_member_write', '原型成员写入'],
  ['dom_markup_call', 'DOM 标记调用'],
  ['document_markup_call', 'document 写入调用'],
  ['dynamic_code_call', '动态代码调用'],
  ['dynamic_function_constructor', '动态函数构造器']
]);
const FLOW_SOURCE_LABELS = new Map([
  ['url_location', 'URL/页面输入'], ['dom_input_value', 'DOM 表单输入'],
  ['http_response_json', 'HTTP JSON 响应'], ['http_response_text', 'HTTP 文本响应']
]);
const FLOW_SINK_LABELS = new Map([
  ['dom_markup_write', 'DOM 标记写入'],
  ['prototype_member_write', '原型成员写入'],
  ['prototype_set_operation', '原型设置操作']
]);
const FLOW_RELATION_LABELS = new Map([
  ['expression_dependency', '表达式依赖候选'],
  ['reaching_definition', '到达定义候选'],
  ['resolved_call_parameter', '已解析调用参数候选']
]);

function safeCountMap(value, labels) {
  const source = record(value) || {};
  return Object.entries(source)
    .filter(([key, count]) => labels.has(key) && number(count) > 0)
    .map(([key, count]) => labels.get(key) + ' ' + number(count));
}

function validModelAPreflight(value) {
  const preflight = record(value);
  return Boolean(preflight && typeof preflight.model_id === 'string' && preflight.model_id.length > 0 &&
    SHA256.test(preflight.checkpoint_sha256 || '') && SHA256.test(preflight.input_sha256 || '') &&
    preflight.forward_count === 0 && preflight.accuracy_evaluated === false &&
    preflight.promotion_allowed === false);
}

function validatedCandidateCounts(value) {
  const receipt = record(value);
  const scripts = receipt && Array.isArray(receipt.scripts) ? receipt.scripts : null;
  const total = receipt?.forward_count;
  if (!receipt || typeof receipt.model_id !== 'string' || receipt.model_id.length === 0 ||
      !Number.isSafeInteger(total) || total < 0 || !scripts || scripts.length === 0 || scripts.length > 32 ||
      receipt.training !== false || receipt.execution_granted !== false ||
      receipt.accuracy_evaluated !== false || receipt.promotion_allowed !== false ||
      receipt.model_a_forward_count !== 0 || !validModelAPreflight(receipt.model_a_preflight) ||
      !scripts.every(row => {
        const script = record(row);
        return script && ((script.status === 'forwarded' && script.forward_count === 1) ||
          (script.status === 'input_rejected' && script.forward_count === 0));
      })) return null;

  const forwarded = scripts.filter(row => row.status === 'forwarded').length;
  const rejected = scripts.filter(row => row.status === 'input_rejected').length;
  return total === forwarded
    ? { valid: true, total, forwarded, rejected }
    : { valid: false, reason: 'aggregate_count_mismatch' };
}

function verifiedTaskCandidateForwardTotal(taskId, report, candidates, failures) {
  const source = record(record(report?.analysis_evidence)?.source);
  const captureCounts = new Map();
  for (const value of list(source?.captures)) {
    const captureId = record(value)?.capture_id;
    if (typeof captureId === 'string' && UUID.test(captureId))
      captureCounts.set(captureId, (captureCounts.get(captureId) || 0) + 1);
  }
  const grouped = new Map();
  for (const candidate of candidates) {
    const captureId = record(candidate)?.capture_id;
    if (typeof captureId !== 'string' || !UUID.test(captureId)) continue;
    const rows = grouped.get(captureId) || [];
    rows.push(candidate);
    grouped.set(captureId, rows);
  }
  let total = 0;
  for (const [captureId, rows] of grouped) {
    if (rows.length !== 1 || captureCounts.get(captureId) !== 1 ||
        failures.some(row => row?.task_id === taskId && row?.capture_id === captureId)) continue;
    const counts = validatedCandidateCounts(rows[0]);
    if (counts?.valid) total += counts.total;
  }
  return total;
}

function candidateCaptureReceiptLine(taskId, captureId, captureMultiplicity, candidates, failures) {
  if (typeof taskId !== 'string' || !UUID.test(taskId) || typeof captureId !== 'string' || !UUID.test(captureId))
    return '- 同任务模型回执：页面捕获 ID 无效或缺失，不能安全关联模型状态。';
  if (captureMultiplicity !== 1)
    return '- 同任务模型回执：该捕获 ID 在页面证据中重复，关联不唯一；模型状态未确认。';
  const matches = candidates.filter(row => row?.task_id === taskId && row?.capture_id === captureId);
  const failureMatches = failures.filter(row => row?.task_id === taskId && row?.capture_id === captureId);
  if (matches.length > 1 || failureMatches.length > 1)
    return '- 同任务模型回执：发现重复的 Model B 完成/失败状态，关联不唯一；模型状态未确认。';
  if (matches.length && failureMatches.length)
    return '- 同任务模型回执：同一捕获同时存在 Model B 完成与失败状态，记录冲突；模型状态未确认。';
  if (!matches.length && failureMatches.length === 1) {
    const label = CANDIDATE_FAILURE_LABELS.get(failureMatches[0]?.reason) || '失败类别未登记';
    return '- 同任务模型回执：Model B 候选/预检路径失败（' + label + '）；没有完成的候选前向回执。';
  }
  if (!matches.length)
    return '- 同任务模型回执：没有与本任务及本页捕获 ID 一致的 Model B 完成或失败回执；执行状态未确认。';
  if (matches.length !== 1)
    return '- 同任务模型回执：发现 ' + matches.length + ' 条重复的 Model B 回执，关联不唯一；模型状态未确认。';

  const receipt = record(matches[0]);
  const counts = validatedCandidateCounts(receipt);
  if (!counts)
    return '- 同任务模型回执：Model B 回执字段不完整或状态无效；前向状态无法验证。';
  if (!counts.valid && counts.reason === 'aggregate_count_mismatch')
    return '- 同任务模型回执：Model B 汇总前向数与逐脚本状态不一致；前向状态无法验证。';

  const aPreflight = record(receipt.model_a_preflight);
  const aSummary = validModelAPreflight(aPreflight)
    ? '；Model A 输入预检 0 次前向（' +
      (MODEL_A_READINESS_LABELS.get(aPreflight.readiness) || '状态未登记') + '）'
    : '；Model A 预检字段不完整，状态未确认';
  if (counts.forwarded > 0)
    return '- 同任务模型回执：Model B 候选前向 ' + counts.total + ' 次；逐脚本前向 ' + counts.forwarded +
      '，输入拒绝 ' + counts.rejected + '。候选分数未用于漏洞判定' + aSummary + '。';
  return '- 同任务模型回执：Model B 0 次候选前向；脚本输入拒绝 ' + counts.rejected +
    ' 个，不视为模型检测结果' + aSummary + '。';
}

const WHITEBOX_HEAD_FAILURE_LABELS = new Map([
  ['source_capacity_exceeded', '\u9875\u9762\u811a\u672c\u8d85\u51fa\u767d\u76d2\u5934\u8f93\u5165\u4e0a\u9650'],
  ['whitebox_projection_rejected', '\u533f\u540d CPG \u6295\u5f71\u88ab\u62d2\u7edd'],
  ['whitebox_unrepresented_relation', '\u5b58\u5728\u672a\u5efa\u6a21\u7684\u5173\u7cfb\u8fb9'],
  ['whitebox_identity_mismatch', '\u767d\u76d2\u5934 checkpoint \u8eab\u4efd\u4e0d\u5339\u914d'],
  ['whitebox_actual_forward_invalid', '\u767d\u76d2\u5934\u524d\u5411\u8f93\u51fa\u65e0\u6548'],
  ['whitebox_worker_timeout', '\u767d\u76d2\u5934\u8fdb\u7a0b\u8d85\u65f6'],
  ['whitebox_worker_failed', '\u767d\u76d2\u5934\u8fdb\u7a0b\u5931\u8d25'],
  ['whitebox_worker_protocol_error', '\u767d\u76d2\u5934\u8fdb\u7a0b\u56de\u6267\u683c\u5f0f\u9519\u8bef'],
  ['whitebox_receipt_binding_mismatch', '\u767d\u76d2\u5934\u56de\u6267\u7ed1\u5b9a\u4e0d\u4e00\u81f4']
]);

function whiteboxHeadLine(taskId, captureId, candidates, failures) {
  if (typeof taskId !== 'string' || !UUID.test(taskId) ||
      typeof captureId !== 'string' || !UUID.test(captureId))
    return '- \u767d\u76d2\u903b\u8f91\u5bf9\u5934\uff1a\u4efb\u52a1\u6216\u9875\u9762\u6355\u83b7 ID \u65e0\u6548\uff0c\u5934\u72b6\u6001\u672a\u786e\u8ba4\u3002';
  const matches = candidates.filter(row => row?.task_id === taskId && row?.capture_id === captureId);
  const failureMatches = failures.filter(row => row?.task_id === taskId && row?.capture_id === captureId);
  if (matches.length !== 1 || failureMatches.length)
    return '- \u767d\u76d2\u903b\u8f91\u5bf9\u5934\uff1a\u6ca1\u6709\u552f\u4e00\u53ef\u4fe1\u7684\u9875\u9762\u5019\u9009\u56de\u6267\uff0c\u5934\u72b6\u6001\u672a\u786e\u8ba4\u3002';
  const head = record(record(matches[0])?.whitebox_head);
  if (!head)
    return '- \u767d\u76d2\u903b\u8f91\u5bf9\u5934\uff1a\u8be5\u56de\u6267\u672a\u5305\u542b\u767d\u76d2\u5934\u8bb0\u5f55\uff0c\u5934\u72b6\u6001\u672a\u786e\u8ba4\uff08\u4e0d\u7b49\u4e8e\u5934\u672a\u8fd0\u884c\uff09\u3002';
  const contractOk = head.head_role === 'whitebox_logic_pair' &&
    head.model_id === 'pg588-v5-single-graph' && head.device === 'cpu' &&
    head.training === false && head.promotion_allowed === false &&
    head.accuracy_evaluated === false && head.finding_authority === false &&
    head.execution_granted === false;
  if (!contractOk)
    return '- \u767d\u76d2\u903b\u8f91\u5bf9\u5934\uff1a\u8bb0\u5f55\u5b57\u6bb5\u6216\u6743\u9650\u6807\u5fd7\u4e0d\u7b26\u5408\u5951\u7ea6\uff0c\u5934\u72b6\u6001\u672a\u786e\u8ba4\u3002';
  if (head.status === 'unavailable') {
    const label = WHITEBOX_HEAD_FAILURE_LABELS.get(head.reason) || '\u672a\u767b\u8bb0\u539f\u56e0';
    return '- \u767d\u76d2\u903b\u8f91\u5bf9\u5934\uff1a\u672a\u8fd0\u884c\uff08' + label +
      '\uff09\uff1b\u4ec5\u8bb0\u5f55\u4e0d\u53ef\u7528\uff0c\u672a\u4ea7\u751f\u7ed3\u8bba\u6216\u6743\u9650\u3002';
  }
  const rows = list(head.scripts);
  if (head.status !== 'passed' || rows.length === 0)
    return '- \u767d\u76d2\u903b\u8f91\u5bf9\u5934\uff1a\u56de\u6267\u72b6\u6001\u65e0\u6cd5\u9a8c\u8bc1\uff0c\u5934\u72b6\u6001\u672a\u786e\u8ba4\u3002';
  const forwarded = rows.filter(row => record(row)?.status === 'forwarded' && row.forward_count === 1).length;
  const rejected = rows.filter(row => record(row)?.status === 'input_rejected' && row.forward_count === 0).length;
  if (forwarded + rejected !== rows.length || head.forward_count !== forwarded)
    return '- \u767d\u76d2\u903b\u8f91\u5bf9\u5934\uff1a\u9010\u811a\u672c\u72b6\u6001\u4e0e\u6c47\u603b\u524d\u5411\u6b21\u6570\u4e0d\u4e00\u81f4\uff0c\u5934\u72b6\u6001\u672a\u786e\u8ba4\u3002';
  const coverage = head.coverage === 'complete' ? '\u5168\u90e8\u811a\u672c\u5df2\u524d\u5411'
    : head.coverage === 'partial' ? '\u90e8\u5206\u811a\u672c\u5df2\u524d\u5411' : '\u6ca1\u6709\u811a\u672c\u524d\u5411';
  const verdict = forwarded > 0
    ? '\u767d\u76d2\u903b\u8f91\u5bf9\u5934\uff08\u533f\u540d CPG + guard/\u4e1a\u52a1\u5408\u540c\uff09\u5df2\u771f\u5b9e\u524d\u5411 ' +
      forwarded + ' \u6b21\uff0c\u8986\u76d6\uff1a' + coverage + '\uff0c\u811a\u672c\u88ab\u62d2\u7edd ' + rejected + ' \u4e2a'
    : '\u767d\u76d2\u903b\u8f91\u5bf9\u5934 0 \u6b21\u524d\u5411\uff1b\u811a\u672c\u88ab\u62d2\u7edd ' + rejected + ' \u4e2a';
  return '- ' + verdict + '\uff1b\u5206\u6570\u672a\u6821\u51c6\uff0c\u4ec5\u8868\u793a\u8be5\u5934\u5df2\u52a0\u8f7d\u5e76\u524d\u5411\uff0c\u4e0d\u8868\u793a\u51c6\u786e\u7387\u6216\u6f0f\u6d1e\u7ed3\u8bba\u3002';
}

function repositoryEvidenceLines(value, taskId, taskRevision) {
  if (value === undefined || value === null) return [];
  const repo = record(value);
  const validBase = repo?.schema === 'bba-repository-evidence-projection-v1' &&
    repo.task_id === taskId && repo.task_revision === taskRevision &&
    repo.classification === 'repository_static_candidates_not_vulnerability_evidence' &&
    repo.finding_authority === false && repo.execution_authority === false && repo.accuracy_evaluated === false &&
    repo.source_authorization === 'native_confirmation_recorded_unverified' && repo.worker_isolation === 'not_attested' &&
    repo.coverage === 'partial' && repo.deployment_binding === 'not_established' &&
    repo.website_association === 'not_established' && typeof repo.candidate_lookup_available === 'boolean' &&
    repo.latest_source_event_coverage === 'proven';
  const lines = ['', '## 后端源码静态证据'];
  if (!validBase || repo.state !== 'static_candidates') {
    lines.push('- 源码分析或证据合同不完整；覆盖、网站部署关联与漏洞结论均未确认。');
    return lines;
  }
  const count = value => Number.isSafeInteger(value) && value >= 0 && value <= 1000000;
  const validScopeDepth = value => value === undefined || value === null ||
    (Number.isSafeInteger(value) && value >= 0 && value <= 64);
  const refs = repo.candidate_refs, omittedByKind = record(repo.candidate_refs_omitted_by_kind);
  const businessContractSpanRefsValid = row => {
    if (row.kind !== 'business_contract') return row.evidence_span_refs === undefined;
    const spans = list(row.evidence_span_refs);
    return row.coordinate_binding === 'unordered_evidence_span_set' &&
      row.source_file_ref === undefined && row.sink_file_ref === undefined &&
      row.source_line === undefined && row.sink_line === undefined &&
      row.source_scope_depth === undefined && row.sink_scope_depth === undefined &&
      spans.length > 0 && spans.length <= 768 && spans.every(span => record(span) &&
      SHA256.test(span.file_ref || '') && Number.isSafeInteger(span.start_line) && span.start_line > 0 &&
      Number.isSafeInteger(span.end_line) && span.end_line >= span.start_line);
  };
  const snapshotBindingValid = row => {
    const binding = record(row.snapshot_binding);
    return binding?.task_id === taskId && binding.selection_sha256 === repo.selection_sha256 &&
      binding.source_event_sequence === repo.source_event_sequence;
  };
  const guardStructureValid = row => {
    if (row.guard_structure === undefined) return true;
    const value = record(row.guard_structure), relations = record(value?.path_definition_relations);
    const shapes = list(value?.predicate_shapes);
    if (!value || row.kind !== 'taint_path' ||
      Object.keys(value).sort().join(',') !== [
        'mitigation_assessment', 'path_definition_relations', 'predicate_shapes',
        'relations_truncated', 'reported_relation_count'
      ].sort().join(',') ||
      Object.keys(relations || {}).sort().join(',') !== 'no_shared_definition,shared_definition,unknown' ||
      value.mitigation_assessment !== 'not_evaluated' || typeof value.relations_truncated !== 'boolean' ||
      !Array.isArray(value.predicate_shapes) ||
      !Number.isSafeInteger(value.reported_relation_count) || value.reported_relation_count < 0 ||
      shapes.length > 4 || shapes.some(shape => !['constant_or_other', 'identifier_or_truthiness',
        'call_predicate', 'comparison'].includes(shape)) ||
      shapes.join(',') !== [...new Set(shapes)].sort().join(',') ||
      ['shared_definition', 'no_shared_definition', 'unknown'].some(key =>
        !Number.isSafeInteger(relations[key]) || relations[key] < 0) ||
      ['shared_definition', 'no_shared_definition', 'unknown'].reduce((sum, key) => sum + relations[key], 0) !==
        value.reported_relation_count) return false;
    return true;
  };
  const referenceValid = row => {
    if (!record(row) || !['taint_path', 'logic_rule', 'business_contract'].includes(row.kind) ||
      row.classification !== 'static_candidate' ||
      row.origin_semantics !== (row.kind === 'business_contract'
        ? 'unverified_static_contract_engine' : 'unverified_heuristic') || !businessContractSpanRefsValid(row) ||
      !['complete', 'incomplete'].includes(row.evidence_state) || !SHA256.test(row.evidence_ref || '') ||
      !['not_proven', 'ordered_directed_cpg_path'].includes(row.ordered_dataflow) ||
      !['not_evaluated', 'not_semantically_evaluated'].includes(row.guard_coverage) ||
      !SHA256.test(row.candidate_ref || '') || !snapshotBindingValid(row) ||
      !guardStructureValid(row)) return false;
    if (row.kind === 'business_contract') return row.ordered_dataflow === 'not_proven';
    return row.evidence_span_refs === undefined &&
      SHA256.test(row.source_file_ref || '') && SHA256.test(row.sink_file_ref || '') &&
      validScopeDepth(row.source_scope_depth) && validScopeDepth(row.sink_scope_depth);
  };
  const fileStates = record(repo.file_state_counts);
  const hasBusinessContractCount = repo.business_contract_candidate_count !== undefined;
  const expectedOmittedKinds = hasBusinessContractCount
    ? ['taint_path', 'logic_rule', 'business_contract'] : ['taint_path', 'logic_rule'];
  if (!SHA256.test(repo.selection_sha256 || '') || !count(repo.source_event_sequence) ||
      repo.source_event_sequence < 1 || repo.source_event_sequence > taskRevision ||
      !count(repo.selected_file_count) || repo.selected_file_count < 1 ||
      repo.selected_file_count > 48 || !count(repo.taint_candidate_count) || repo.taint_candidate_count > 100 ||
      !count(repo.logic_candidate_count) || repo.logic_candidate_count > 100 ||
      !count(repo.ordered_evidence_path_count) || !count(repo.complete_evidence_path_count) ||
      !count(repo.incomplete_ordered_path_count) ||
      repo.complete_evidence_path_count + repo.incomplete_ordered_path_count !== repo.ordered_evidence_path_count ||
      !count(repo.incomplete_hint_count) ||
      typeof repo.path_search_truncated !== 'boolean' || !fileStates ||
      !['parsed', 'partial', 'failed', 'unsupported'].every(key => count(fileStates[key])) ||
      Object.keys(fileStates).some(key => !['parsed', 'partial', 'failed', 'unsupported'].includes(key)) ||
      Object.values(fileStates).reduce((sum, value) => sum + (count(value) ? value : 0), 0) !== repo.selected_file_count ||
      !count(repo.candidate_refs_omitted) || !count(repo.analysis_candidates_omitted) ||
      (hasBusinessContractCount && (!count(repo.business_contract_candidate_count) ||
        !count(repo.business_contract_candidate_omitted) ||
        repo.business_contract_candidate_count > 1000000 || repo.business_contract_candidate_omitted > 1000000 ||
        repo.business_contract_candidate_omitted > repo.business_contract_candidate_count)) ||
      !Array.isArray(refs) || refs.length > 32 || !refs.every(referenceValid) || !omittedByKind ||
      !expectedOmittedKinds.every(key => count(omittedByKind[key])) ||
      Object.keys(omittedByKind).some(key => !expectedOmittedKinds.includes(key)) ||
      refs.filter(row => row.kind === 'taint_path').length + omittedByKind.taint_path !== repo.taint_candidate_count ||
      refs.filter(row => row.kind === 'logic_rule').length + omittedByKind.logic_rule !== repo.logic_candidate_count ||
      (hasBusinessContractCount && refs.filter(row => row.kind === 'business_contract').length +
        omittedByKind.business_contract + repo.business_contract_candidate_omitted !==
          repo.business_contract_candidate_count) ||
      Object.values(omittedByKind).reduce((sum, value) => sum + (count(value) ? value : 0), 0) !==
        repo.candidate_refs_omitted ||
      repo.candidate_lookup_available !== (repo.candidate_refs_omitted > 0)) {
    lines.push('- 源码证据合同无效；未展示候选数量或作漏洞结论。');
    return lines;
  }
  lines.push('- 已选择 ' + repo.selected_file_count + ' 个文件；源码快照 SHA-256 ' + code(repo.selection_sha256) + '。');
  const routeInventory = record(repo.route_inventory);
  if (routeInventory?.schema === 'bba-python-fastapi-route-inventory-v1' &&
      routeInventory.selection_sha256 === repo.selection_sha256 &&
      SHA256.test(routeInventory.route_manifest_sha256 || '') &&
      Number.isSafeInteger(routeInventory.static_candidate_count) &&
      Number.isSafeInteger(routeInventory.incomplete_candidate_count) &&
      Number.isSafeInteger(routeInventory.routes_omitted)) {
    lines.push('- FastAPI 静态 route inventory：静态候选 ' + number(routeInventory.static_candidate_count) +
      '，未解析/不完整 ' + number(routeInventory.incomplete_candidate_count) +
      '，未展开 ' + number(routeInventory.routes_omitted) + '；覆盖 ' +
      markdown(routeInventory.coverage, 64) + '；manifest SHA-256 ' +
      code(routeInventory.route_manifest_sha256) + '。这只是源码中识别到的装饰器候选，不是部署绑定，也不证明运行时注册或 handler 被调用。');
  } else {
    lines.push('- FastAPI 静态 route inventory：未观察或合同不完整；不得推断仓库没有路由。');
  }
  const routeCandidateScope = record(repo.route_candidate_associations);
  const routeByRef = new Map((Array.isArray(routeInventory?.routes) ? routeInventory.routes : [])
    .map(row => record(row)).filter(row => SHA256.test(row?.route_ref || '')).map(row => [row.route_ref, row]));
  const candidateByRef = new Map((Array.isArray(refs) ? refs : [])
    .map(row => record(row)).filter(row => SHA256.test(row?.candidate_ref || '')).map(row => [row.candidate_ref, row]));
  const validRouteCandidateAssociation = value => {
    const item = record(value);
    const route = item && routeByRef.get(item.route_ref);
    const candidate = item && candidateByRef.get(item.candidate_ref);
    if (!item || !route || !candidate || route.handler_ref !== item.handler_ref ||
        route.state !== 'static_candidate' || route.registration_state !== 'direct_fastapi_app_decorator' ||
        !SHA256.test(route.cpg_file_ref || '') || candidate.kind !== 'taint_path' ||
        candidate.ordered_dataflow !== 'ordered_directed_cpg_path' ||
        item.relation !== 'handler_scope_contains_cpg_endpoint' ||
        item.scope_basis !== 'same_snapshot_file_ref_line_range_and_top_level_scope_depth' ||
        item.runtime_reachability !== 'not_established' || !Array.isArray(item.site_roles)) return false;
    const start = route.handler_line, end = route.handler_end_line;
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 1 || end < start) return false;
    const expectedRoles = [];
    for (const [role, fileKey, lineKey, depthKey] of [
      ['source_endpoint', 'source_file_ref', 'source_line', 'source_scope_depth'],
      ['sink_endpoint', 'sink_file_ref', 'sink_line', 'sink_scope_depth']
    ]) {
      const line = candidate[lineKey];
      if (candidate[fileKey] === route.cpg_file_ref && Number.isSafeInteger(line) &&
          line >= start && line <= end && candidate[depthKey] === 1) expectedRoles.push(role);
    }
    return expectedRoles.length > 0 && JSON.stringify(item.site_roles) === JSON.stringify(expectedRoles);
  };
  if (routeCandidateScope?.schema === 'bba-route-cpg-scope-association-v1' &&
      ['observed_scope_matches', 'no_match_in_scanned_references', 'partial', 'not_established', 'incomplete'].includes(routeCandidateScope.state) &&
      routeCandidateScope.relation === 'handler_scope_contains_cpg_endpoint' &&
      routeCandidateScope.runtime_reachability === 'not_established' &&
      routeCandidateScope.finding_authority === false && routeCandidateScope.execution_authority === false &&
      count(routeCandidateScope.association_count) && count(routeCandidateScope.associations_omitted) &&
      Array.isArray(routeCandidateScope.associations) && routeCandidateScope.associations.length <= 64 &&
      routeCandidateScope.associations.length + routeCandidateScope.associations_omitted === routeCandidateScope.association_count &&
      routeCandidateScope.associations.every(validRouteCandidateAssociation)) {
    lines.push('- 路由 handler 与既有 CPG 端点关联：' + number(routeCandidateScope.association_count) +
      ' 条，状态 ' + markdown(routeCandidateScope.state, 64) +
      '；依据是同一快照文件引用、handler 行范围与顶层 scope depth，属于源码坐标关联，不证明路由请求触发该数据流或漏洞。');
    for (const itemValue of routeCandidateScope.associations.slice(0, 8)) {
      const item = record(itemValue);
      if (!item || !SHA256.test(item.route_ref || '') || !SHA256.test(item.handler_ref || '') ||
          !SHA256.test(item.candidate_ref || '') || item.candidate_kind !== 'taint_path' ||
          item.relation !== 'handler_scope_contains_cpg_endpoint' ||
          item.runtime_reachability !== 'not_established' || !Array.isArray(item.site_roles) ||
          !item.site_roles.length || item.site_roles.length > 2 ||
          item.site_roles.some(role => !['source_endpoint', 'sink_endpoint'].includes(role))) continue;
      lines.push('  - route ref ' + code(item.route_ref) + ' · handler ref ' + code(item.handler_ref) +
        ' · CPG candidate ref ' + code(item.candidate_ref) + ' · 端点 ' +
        item.site_roles.map(role => role === 'source_endpoint' ? 'source' : 'sink').join('、') + '。');
    }
  } else if (repo.route_candidate_associations !== undefined) {
    lines.push('- 路由与 CPG 端点关联合同不完整；不建立源码坐标关系。');
  }
  const businessPathAssociations = record(repo.business_contract_path_associations);
  const businessPathStates = ['observed_coordinate_overlaps', 'no_coordinate_overlap_in_scanned_candidates',
    'no_business_contract_candidates', 'partial', 'not_observed', 'incomplete', 'not_established'];
  const validBusinessPathAssociation = value => {
    const item = record(value);
    const contract = item && candidateByRef.get(item.business_contract_candidate_ref);
    const path = item && candidateByRef.get(item.path_candidate_ref);
    if (!item || !contract || !path || contract.kind !== 'business_contract' ||
        path.kind !== 'taint_path' || path.ordered_dataflow !== 'ordered_directed_cpg_path' ||
        item.task_id !== taskId || item.task_revision !== taskRevision ||
        item.selection_sha256 !== repo.selection_sha256 || item.scope_ref !== repo.selection_sha256 ||
        item.source_event_sequence !== repo.source_event_sequence ||
        item.producer_id !== 'repository_evidence_projection' ||
        item.validity !== 'current_source_snapshot' ||
        item.business_contract_evidence_ref !== contract.evidence_ref ||
        item.path_evidence_ref !== path.evidence_ref ||
        item.relation !== 'SAME_SNAPSHOT_COORDINATE_OVERLAP' ||
        item.semantic_dataflow_relation !== 'not_established' ||
        item.runtime_reachability !== 'not_established' || item.independent_oracle !== 'not_evaluated' ||
        !SHA256.test(item.association_ref || '') || !Array.isArray(item.supporting_evidence_refs) ||
        !sameArray(item.supporting_evidence_refs, [contract.evidence_ref, path.evidence_ref]) ||
        !Array.isArray(item.coordinate_matches) || item.coordinate_matches.length < 1 ||
        item.coordinate_matches.length > 128 || !count(item.coordinate_matches_count) ||
        !count(item.coordinate_matches_omitted) ||
        item.coordinate_matches.length + item.coordinate_matches_omitted !== item.coordinate_matches_count) {
      return false;
    }
    return item.coordinate_matches.every(matchValue => {
      const match = record(matchValue);
      if (!match || !Number.isSafeInteger(match.span_index) || match.span_index < 0 ||
          !Number.isSafeInteger(match.line) || match.line < 1 ||
          !['source_endpoint', 'sink_endpoint'].includes(match.endpoint_role)) return false;
      const span = contract.evidence_span_refs[match.span_index];
      const fileRef = match.endpoint_role === 'source_endpoint' ? path.source_file_ref : path.sink_file_ref;
      const endpointLine = match.endpoint_role === 'source_endpoint' ? path.source_line : path.sink_line;
      return record(span) && span.file_ref === fileRef && endpointLine === match.line &&
        span.start_line <= match.line && match.line <= span.end_line;
    });
  };
  if (businessPathAssociations?.schema === 'bba-business-contract-cpg-coordinate-association-v1' &&
      businessPathStates.includes(businessPathAssociations.state) &&
      businessPathAssociations.relation === 'SAME_SNAPSHOT_COORDINATE_OVERLAP' &&
      businessPathAssociations.basis === 'same_selection_file_ref_and_endpoint_line_within_span' &&
      businessPathAssociations.semantic_dataflow_relation === 'not_established' &&
      businessPathAssociations.runtime_reachability === 'not_established' &&
      businessPathAssociations.independent_oracle === 'not_evaluated' &&
      businessPathAssociations.finding_authority === false &&
      count(businessPathAssociations.association_count) &&
      count(businessPathAssociations.associations_omitted) &&
      typeof businessPathAssociations.candidate_lookup_truncated === 'boolean' &&
      typeof businessPathAssociations.coordinate_matches_truncated === 'boolean' &&
      Array.isArray(businessPathAssociations.associations) &&
      businessPathAssociations.associations.length <= 64 &&
      businessPathAssociations.associations.length + businessPathAssociations.associations_omitted ===
        businessPathAssociations.association_count &&
      businessPathAssociations.associations.every(validBusinessPathAssociation)) {
    lines.push('- 业务跨度与有向 CPG 路径端点的同快照坐标重合：' +
      number(businessPathAssociations.association_count) + ' 条，状态 ' +
      markdown(businessPathAssociations.state, 64) +
      '；跨度无序，只表示文件引用与行号相交，不推导业务语义、source→sink 因果或运行时可达；独立 oracle 未评估。');
    for (const itemValue of businessPathAssociations.associations.slice(0, 8)) {
      const item = record(itemValue);
      if (!item) continue;
      const roles = [...new Set(item.coordinate_matches.map(match =>
        match.endpoint_role === 'source_endpoint' ? 'source endpoint' : 'sink endpoint'))];
      lines.push('  - 合同候选 ref ' + code(item.business_contract_candidate_ref) +
        ' · CPG candidate ref ' + code(item.path_candidate_ref) + ' · 坐标角色 ' + roles.join('、') + '。');
    }
  } else if (repo.business_contract_path_associations !== undefined) {
    lines.push('- 业务跨度与 CPG 路径端点的坐标关联合同不完整；不推断坐标关系或业务语义。');
  }
  lines.push('- 文件状态：parsed ' + fileStates.parsed + '、partial ' + fileStates.partial +
    '、failed ' + fileStates.failed + '、unsupported ' + fileStates.unsupported +
    '；覆盖为 partial。');
  lines.push('- 静态污点候选 ' + repo.taint_candidate_count + ' 条，其中有序 CPG 数据流 ' +
    repo.ordered_evidence_path_count + ' 条（完整 ' + repo.complete_evidence_path_count +
    '、证据不完整 ' + repo.incomplete_ordered_path_count + '）、无序提示 ' + repo.incomplete_hint_count +
    ' 条；逻辑规则候选 ' + repo.logic_candidate_count +
    ' 条；摘要未展开 ' + repo.candidate_refs_omitted + ' 条' +
    (repo.candidate_lookup_available ? '（受限只读分页可查询）' : '') +
    '，分析器另有 ' + repo.analysis_candidates_omitted + ' 条未输出。');
  if (hasBusinessContractCount) {
    lines.push('- 跨文件业务规则静态候选 ' + repo.business_contract_candidate_count +
      ' 条（合同引擎信号未独立验证）；其中 ' + repo.business_contract_candidate_omitted +
      ' 条无可用坐标或在 worker 侧被省略。');
  }
  const guardRows = refs.filter(row => row.kind === 'taint_path' && row.guard_structure);
  if (guardRows.length) {
    const totals = { shared_definition: 0, no_shared_definition: 0, unknown: 0, relations: 0 };
    for (const row of guardRows) {
      const summary = row.guard_structure;
      totals.relations += summary.reported_relation_count;
      for (const key of ['shared_definition', 'no_shared_definition', 'unknown']) {
        totals[key] += summary.path_definition_relations[key];
      }
    }
    lines.push('- Guard 结构关系：报告 ' + totals.relations + ' 个关系，其中共享路径定义 ' +
      totals.shared_definition + '、未共享 ' + totals.no_shared_definition + '、未知 ' + totals.unknown +
      '；这不判断该条件是否能阻断或净化数据流。');
  }
  const callBindings = repo.cross_file_call_bindings;
  if (callBindings !== undefined) {
    if (callBindings?.binding_semantics === 'argument_binding_observation_not_dataflow_proof' &&
        callBindings?.dataflow === 'not_proven' && callBindings?.finding_authority === false) {
      if (callBindings.state === 'observed' && count(callBindings.binding_count) &&
          callBindings.binding_count > 0) {
        const withEdges = count(callBindings.bindings_with_parameter_edges)
          ? callBindings.bindings_with_parameter_edges : 0;
        lines.push('- 跨文件参数绑定 ' + callBindings.binding_count + ' 条（其中带参数边 ' + withEdges +
          '、不完整 ' + (count(callBindings.bindings_incomplete) ? callBindings.bindings_incomplete : 0) +
          '、worker 侧省略 ' + (count(callBindings.bindings_omitted) ? callBindings.bindings_omitted : 0) +
          '）；仅为参数匹配观测，不等于数据流已证明。');
      } else {
        lines.push('- 跨文件参数绑定未记录；这不等于不存在跨文件调用或参数流。');
      }
    } else {
      lines.push('- 跨文件参数绑定投影不符合契约（语义或权限被升级）；未据此展示任何结论。');
    }
  }
  lines.push('- 数据流边只使用有向 DFG/PARAM_IN/RETURN；来源/汇聚目录是启发式且不完备，guard 关系未作语义判定；路径搜索截断：' +
    (repo.path_search_truncated ? '是' : '否') +
    '。静态候选不能确认漏洞或模型准确率；源码到构建/部署的关系状态见下方签名绑定节，桌面授权本身不是密码学证明，系统级 worker 隔离未评估。');
  return lines;
}

function dependencyEvidenceLines(value, taskId, taskRevision) {
  if (value === undefined || value === null) return [];
  const dependency = record(value);
  const lines = ['', '## 本地依赖版本清单'];
  const baseValid = dependency?.schema === 'bba-repository-dependency-evidence-v1' &&
    dependency.task_id === taskId && dependency.task_revision === taskRevision &&
    dependency.classification === 'dependency_version_inventory_not_reachability_evidence' &&
    dependency.finding_authority === false && dependency.execution_authority === false &&
    dependency.reachable === 'not_established' && dependency.runtime_effect === 'not_evaluated' &&
    dependency.vulnerability_claim_allowed === false && dependency.event_window_complete === true;
  if (!baseValid || !['resolved_lockfile_inventory', 'partial_lockfile_inventory'].includes(dependency.state)) {
    lines.push('- 依赖快照或契约不完整；版本影响、部署状态、可达性和漏洞确认均未评估。状态：' +
      markdown(typeof dependency?.state === 'string' ? dependency.state : 'unknown', 64) + '。');
    return lines;
  }
  const counts = record(dependency.counts), matches = list(dependency.matches);
  const count = value => Number.isSafeInteger(value) && value >= 0 && value <= 20000;
  const validSequence = value => Number.isSafeInteger(value) && value >= 1 && value <= taskRevision;
  const validMatch = row => record(row) && typeof row.case_id === 'string' && row.case_id.length <= 96 &&
    typeof row.package === 'string' && /^[a-z0-9@/._-]{1,220}$/.test(row.package) &&
    /^CVE-[0-9]{4}-[0-9]{4,}$/.test(row.cve_id || '') &&
    [row.observed_version, row.vulnerable_version, row.fixed_version].every(version =>
      typeof version === 'string' && /^[0-9A-Za-z][0-9A-Za-z.+_-]{0,127}$/.test(version)) &&
    ['known_local_vulnerable_pair_version_match', 'known_local_fixed_pair_reference_match',
      'known_local_package_version_not_in_pair', 'known_local_pair_version_match_source_root_unbound',
      'direct_manifest_lock_mismatch',
      'direct_manifest_lock_unverified'].includes(row.classification) &&
    ['direct_declaration_consistent', 'not_declared_directly_or_transitive',
      'direct_declaration_mismatch_or_missing', 'direct_consistency_unverified'].includes(row.manifest_lock_relation) &&
    typeof row.evidence_status === 'string' && row.evidence_status.length <= 96 &&
    row.source_manifest_status === 'source_and_fixed_hash_verified' &&
    SHA256.test(row.source_tarball_sha256 || '') && SHA256.test(row.fixed_tarball_sha256 || '') &&
    Array.isArray(row.source_records) && row.source_records.length > 0 && row.source_records.length <= 16 &&
    row.source_records.every(source => record(source) && /^research\/[A-Za-z0-9._/-]{1,180}$/.test(source.path || '') &&
      SHA256.test(source.sha256 || ''));
  if (!SHA256.test(dependency.selection_sha256 || '') || !SHA256.test(dependency.catalog_sha256 || '') ||
      dependency.dependency_event_sequence !== undefined &&
        !validSequence(dependency.dependency_event_sequence) ||
      !count(dependency.selected_file_count) || dependency.selected_file_count < 1 ||
      dependency.selected_file_count > 2 || dependency.analysis_state !== dependency.state ||
      !['npm_lockfile_v1', 'npm_lockfile_v2', 'npm_lockfile_v3'].includes(dependency.lockfile_state) ||
      dependency.coverage !== (dependency.state === 'partial_lockfile_inventory'
        ? 'partial_local_exact_pair_catalog_only' : 'local_exact_pair_catalog_only') || !counts ||
      !['manifest_declaration_count', 'resolved_package_count', 'unresolved_package_count',
        'allowlisted_package_count', 'match_count', 'root_unbound_pair_count']
        .every(key => count(counts[key])) || !Array.isArray(dependency.matches) || matches.length > 128 ||
      !matches.every(validMatch) ||
      ((counts.unresolved_package_count > 0) !== (dependency.state === 'partial_lockfile_inventory')) ||
      counts.match_count !== matches.filter(row =>
        row.classification === 'known_local_vulnerable_pair_version_match').length) {
    lines.push('- 依赖证据合同无效；未展示版本匹配清单，也不作漏洞结论。');
    return lines;
  }
  lines.push('- 当前任务绑定 ' + dependency.selected_file_count + ' 个本地 npm 文件；selection SHA-256 ' +
    code(dependency.selection_sha256) + '；本地精确版本对清单 SHA-256 ' + code(dependency.catalog_sha256) + '。');
  const rootBinding = record(dependency.repository_root_binding) || {};
  if (rootBinding.state === 'native_explicit_directory_selection_asserted' && SHA256.test(rootBinding.sha256 || '')) {
    lines.push('- 原生目录选择绑定 SHA-256 ' + code(rootBinding.sha256) +
      '；该值只记录桌面端的目录选择关系，不是密码学仓库身份或构建来源证明。');
  } else {
    lines.push('- 依赖快照没有可用的原生源码仓库根目录绑定；联合构建关联保持未建立。');
  }
  lines.push('- 清单完整性：' + (dependency.state === 'partial_lockfile_inventory' ? 'partial，仍有 ' +
    number(counts.unresolved_package_count) + ' 个 lockfile 条目无可用精确版本' : '当前扫描条目有精确版本') +
    '；lockfile 状态：' + markdown(dependency.lockfile_state, 40) + '；声明 ' +
    number(counts.manifest_declaration_count) + ' 项、解析 ' + number(counts.resolved_package_count) +
    ' 个包版本，其中本地 vulnerable-pair 版本精确匹配 ' + number(counts.match_count) +
    ' 项；另有 ' + number(counts.root_unbound_pair_count) + ' 项本地版本对来源根因未绑定并保留为未评估。');
  const labels = {
    known_local_vulnerable_pair_version_match: '精确匹配本地 vulnerable-pair 版本',
    known_local_fixed_pair_reference_match: '匹配本地 fixed-pair 参考版本（不证明安全）',
    known_local_package_version_not_in_pair: '版本不在本地精确对中（未评估）',
    known_local_pair_version_match_source_root_unbound: '本地版本对匹配但来源根因未绑定（未评估）',
    direct_manifest_lock_mismatch: 'manifest/lockfile 直接声明不一致（不分类）',
    direct_manifest_lock_unverified: 'npm lockfile v1 无法核对直接声明（不分类）',
  };
  for (const row of matches.slice(0, 32)) {
    lines.push('- ' + markdown(row.package, 220) + '@' + markdown(row.observed_version, 128) + ' · ' +
      markdown(row.cve_id, 32) + ' · ' + labels[row.classification] + '；本地证据状态 ' +
      markdown(row.evidence_status, 96) + '；source/fixed artifact SHA-256 ' +
      code(row.source_tarball_sha256) + ' / ' + code(row.fixed_tarball_sha256) + '。');
  }
  if (matches.length > 32) lines.push('- 另有 ' + number(matches.length - 32) + ' 条本地目录候选未展开。');
  lines.push('- 该清单只覆盖有来源记录的少量 npm 精确版本对；其他生态、版本范围、未匹配包和 lockfile 缺失均未评估。即使后续签名证明同时覆盖源码与依赖摘要，也不证明所选 lockfile 对应的包字节已安装、被代码使用或运行时可达；无运行时效果 oracle，不能据此确认漏洞或安全。');
  return lines;
}

function fixtureDispatchCandidateAssociationLines(value, routeDispatchValue, repositoryValue,
    taskId, taskRevision) {
  if (value === undefined || value === null) {
    return record(routeDispatchValue)?.state === 'verified_for_disposable_fixture' ?
      ['', '## Fixture dispatch 与静态 CPG scope 关联',
        '- 关联摘要缺失；fixture handler dispatch 不能与静态路径候选建立关系。'] : [];
  }
  const summary = record(value), dispatchEvidence = record(routeDispatchValue), repo = record(repositoryValue);
  const lines = ['', '## Fixture dispatch 与静态 CPG scope 关联'];
  const states = ['observed_fixture_scope_matches', 'no_static_scope_match_in_scanned_evidence',
    'partial', 'not_established', 'incomplete'];
  const scopes = record(repo?.route_candidate_associations);
  const candidates = new Map(list(repo?.candidate_refs).map(row => record(row))
    .filter(row => SHA256.test(row?.candidate_ref || '')).map(row => [row.candidate_ref, row]));
  const dispatches = new Map(list(dispatchEvidence?.dispatches).map(row => record(row))
    .filter(row => SHA256.test(row?.attestation_sha256 || '')).map(row => [row.attestation_sha256, row]));
  const count = value => Number.isSafeInteger(value) && value >= 0 && value <= 1000000;
  const validAssociation = value => {
    const item = record(value);
    const dispatch = item && dispatches.get(item.dispatch_attestation_sha256);
    const candidate = item && candidates.get(item.path_candidate_ref);
    const scope = item && list(scopes?.associations).map(row => record(row)).find(row =>
      row?.route_ref === item.route_ref && row?.handler_ref === item.handler_ref &&
      row?.candidate_ref === item.path_candidate_ref);
    if (!item || !dispatch || !candidate || !scope || candidate.kind !== 'taint_path' ||
        candidate.ordered_dataflow !== 'ordered_directed_cpg_path' ||
        item.task_id !== taskId || item.task_revision !== taskRevision ||
        item.selection_sha256 !== repo.selection_sha256 ||
        item.dispatch_event_sequence !== dispatch.event_sequence ||
        item.observation_ref !== dispatch.observation_ref || item.route_ref !== dispatch.route_ref ||
        item.handler_ref !== dispatch.handler_ref ||
        item.path_evidence_ref !== candidate.evidence_ref ||
        item.scope_basis !== 'same_snapshot_file_ref_line_range_and_top_level_scope_depth' ||
        item.relation !== 'fixture_dispatch_matches_static_cpg_candidate_scope' ||
        item.path_execution !== 'not_established' || item.value_flow !== 'not_established' ||
        !SHA256.test(item.association_ref || '') || !SHA256.test(item.scope_association_ref || '') ||
        !sameArray(item.site_roles, scope.site_roles) || !Array.isArray(item.supporting_evidence_refs) ||
        !sameArray(item.supporting_evidence_refs, [dispatch.attestation_sha256,
          item.scope_association_ref, candidate.evidence_ref]) ||
        item.producer_id !== 'repository_evidence_projection' ||
        item.validity !== 'current_fixture_dispatch_and_source_snapshot') return false;
    const binding = record(candidate.snapshot_binding);
    return binding?.task_id === taskId && binding.selection_sha256 === repo.selection_sha256 &&
      binding.source_event_sequence === repo.source_event_sequence;
  };
  const valid = summary?.schema === 'bba-fixture-dispatch-cpg-scope-association-v1' &&
    summary.task_id === taskId && summary.task_revision === taskRevision &&
    summary.selection_sha256 === repo?.selection_sha256 &&
    dispatchEvidence?.task_id === taskId && dispatchEvidence.task_revision === taskRevision &&
    dispatchEvidence.source_selection_sha256 === repo?.selection_sha256 &&
    repo?.latest_source_event_coverage === 'proven' &&
    states.includes(summary.state) &&
    summary.relation === 'fixture_dispatch_matches_static_cpg_candidate_scope' &&
    summary.path_execution === 'not_established' && summary.value_flow === 'not_established' &&
    summary.finding_authority === false && summary.execution_authority === false &&
    count(summary.association_count) && count(summary.associations_omitted) &&
    typeof summary.candidate_lookup_truncated === 'boolean' &&
    Array.isArray(summary.associations) && summary.associations.length <= 64 &&
    summary.associations.length + summary.associations_omitted === summary.association_count &&
    summary.associations.every(validAssociation);
  if (!valid) {
    lines.push('- 关联回执不完整或不匹配当前 task/源码快照；不建立 fixture dispatch 到静态候选的关系。');
    return lines;
  }
  lines.push('- 精确 route/handler 与静态 CPG scope 匹配 ' + number(summary.association_count) +
    ' 条，状态 ' + markdown(summary.state, 64) +
    '；仅表示同一 fixture handler dispatch 与静态 lexical scope 候选对应，路径执行和值流仍未建立。');
  for (const itemValue of summary.associations.slice(0, 8)) {
    const item = record(itemValue), dispatch = item && dispatches.get(item.dispatch_attestation_sha256);
    if (!item || !dispatch) continue;
    lines.push('  - HTTP ' + number(dispatch.status) + ' · route ref ' + code(item.route_ref) +
      ' · handler ref ' + code(item.handler_ref) + ' · CPG candidate ref ' +
      code(item.path_candidate_ref) + ' · 端点 ' + item.site_roles.map(role =>
        role === 'source_endpoint' ? 'source' : 'sink').join('、') + '。');
  }
  return lines;
}

function analysisEvidenceLines(evidence, taskId, candidateReceipts = [], candidateFailures = [], taskRevision = null) {
  const analysis = record(evidence);
  if (!analysis || !['bba-task-analysis-evidence-v1', 'bba-task-analysis-evidence-v2',
      'bba-task-analysis-evidence-v3'].includes(analysis.schema)) {
    return [
      '## 网页与 HTTP 观察证据',
      '- 旧版任务报告未提供来源与流量证据投影。',
      '- 页面/请求观察本身不构成漏洞判定。'
    ];
  }
  const source = record(analysis.source) || {};
  const http = record(analysis.http) || {};
  const interception = record(analysis.http_interception) || {};
  const browserActions = record(analysis.browser_actions) || {};
  const browserDialogs = record(analysis.browser_dialogs) || {};
  const allCaptures = list(source.captures);
  const captures = allCaptures.slice(-20);
  const captureCounts = new Map();
  for (const value of allCaptures) {
    const capture = record(value);
    if (typeof capture?.capture_id === 'string' && UUID.test(capture.capture_id))
      captureCounts.set(capture.capture_id, (captureCounts.get(capture.capture_id) || 0) + 1);
  }
  const taskCandidates = list(candidateReceipts).filter(row => record(row)?.task_id === taskId);
  const taskCandidateFailures = list(candidateFailures).filter(row => record(row)?.task_id === taskId);
  const observations = list(http.recent_observations).slice(-20);
  const pageCaptureBindings = observations.filter(row => {
    const value = record(row);
    return typeof value?.page_capture_id === 'string' && UUID.test(value.page_capture_id);
  }).length;
  const responsePageBindings = observations.filter(row => {
    const value = record(row);
    return value?.resource_type === 'mainFrame' && typeof value.response_page_capture_id === 'string' &&
      UUID.test(value.response_page_capture_id);
  }).length;
  const formSubmissionBindings = observations.filter(row =>
    record(row)?.form_submission_binding === 'matched_unique').length;
  const actionTypeLabels = new Map([
    ['click', '点击'], ['input', '输入变化'], ['change', '字段变更'], ['submit', '表单提交']
  ]);
  const actionCounts = {};
  for (const value of list(browserActions.events)) {
    const action = record(value);
    if (action && actionTypeLabels.has(action.event_type))
      actionCounts[action.event_type] = (actionCounts[action.event_type] || 0) + 1;
  }
  const actionSummary = Object.entries(actionCounts)
    .map(([kind, count]) => actionTypeLabels.get(kind) + ' ' + number(count)).join('，') || '未观察到交互事件';
  const dialogEvents = list(browserDialogs.events).slice(-20);
  const dialogTypeLabels = new Map([['alert','alert'],['confirm','confirm'],['prompt','prompt'],['beforeunload','beforeunload']]);
  const dialogSummary = dialogEvents.map(value => {
    const event = record(value);
    const kind = dialogTypeLabels.get(event?.dialog_type);
    if (!kind) return null;
    return kind + (event.disposition === 'dismissed' ? ' 已自动关闭' :
      event.disposition === 'dismiss_failed' ? ' 自动关闭失败' : ' 为手动接管保持打开') +
      (event.frame_relation === 'main_frame' ? '（主框架）' : event.frame_relation === 'other_frame' ? '（子框架或其他框架）' : '');
  }).filter(Boolean);
  const dialogCount = Number.isSafeInteger(browserDialogs.dialog_count) && browserDialogs.dialog_count >= 0
    ? browserDialogs.dialog_count : dialogSummary.length;
  const dismissedCount = Number.isSafeInteger(browserDialogs.dismissed_count) && browserDialogs.dismissed_count >= 0
    ? browserDialogs.dismissed_count : dialogEvents.filter(value => record(value)?.disposition === 'dismissed').length;
  const dismissalFailedCount = Number.isSafeInteger(browserDialogs.dismiss_failed_count) && browserDialogs.dismiss_failed_count >= 0
    ? browserDialogs.dismiss_failed_count : dialogEvents.filter(value => record(value)?.disposition === 'dismiss_failed').length;
  const leftOpenCount = Number.isSafeInteger(browserDialogs.left_open_count) && browserDialogs.left_open_count >= 0
    ? browserDialogs.left_open_count : dialogEvents.filter(value => record(value)?.disposition === 'left_open_for_user').length;
  const lines = [
    '## 网页与 HTTP 观察证据',
    '- 页面源码观测：' + statusLabel(source.state) + '；' + number(source.capture_count) +
      ' 次捕获，纳入 ' + number(source.included_count) + ' 次' +
      (source.truncated === true ? '，列表已截断' : '') + '。',
    '- 来源属性：浏览器客户端观察；静态语法表面不是漏洞证据，' +
      (analysis.repository == null ? '后端源码未提供。' : '后端源码证据状态见下方。'),
    '- HTTP 观测：' + statusLabel(http.state) + '；' + number(http.observation_count) +
      ' 条请求元数据，展示最近 ' + number(http.included_count) + ' 条' +
      (http.truncated === true ? '，列表已截断' : '') + '。',
    '- 页面捕获关联：' + pageCaptureBindings +
      ' 条请求与同任务已保存的主框架捕获绑定；这是客户端帧观察，不表示由哪个脚本发起，也不证明数据流或漏洞。',
    '- 文档响应关联：' + responsePageBindings +
      ' 条主框架导航响应与提交后的页面捕获精确绑定；仅表示该响应提交为该页面，不证明业务处理或漏洞。',
    '- 表单提交关联：' + formSubmissionBindings +
      ' 条客户端记录的同源表单动作与主框架请求在同任务内匹配；不证明字段值流向、脚本调用链、后端处理或漏洞。',
    '- Chromium 页面交互观察：' + statusLabel(browserActions.state) + '；' +
      number(browserActions.action_count) + ' 条（当前窗口展示 ' + number(browserActions.included_count) +
      ' 条）：' + actionSummary + '。只保留可信 DOM 事件类型与控件形状，不保存输入值；动作与请求同任务共现不证明因果或漏洞。',
    '- JavaScript 对话框：' + (dialogCount ? '观察到 ' + number(dialogCount) + ' 次' :
      browserDialogs.state === 'not_observed' ? '未观察到' : '未提供记录') +
      '；自动关闭 ' + number(dismissedCount) + ' 次，失败 ' + number(dismissalFailedCount) +
      ' 次；为手动接管保留 ' + number(leftOpenCount) + ' 次；消息正文不保存。仅属浏览器客户端行为观察，不单独构成漏洞确认。',
    ''
  ];
  const joined = record(analysis.joined_evidence_binding);
  if (['bba-joined-evidence-binding-v1', 'bba-joined-evidence-binding-v2'].includes(joined?.schema) &&
      joined.task_id === taskId &&
      joined.task_revision === taskRevision) {
    const bindingStates = new Map([
      ['deployment_runtime_event_recorded_in_window', '签名链已验证；本机事件写入时间落在声明窗口内'],
      ['deployment_verified_no_runtime_event_in_window', '签名链已验证；声明窗口内未记录运行时事件'],
      ['deployment_verified_runtime_events_outside_window', '签名链已验证；运行时事件写入时间在声明窗口外'],
      ['not_established', '未建立'], ['incomplete', '不完整'],
      ['source_only_no_website', '仅源码任务；无网站侧证据'],
      ['website_only_no_source', '仅网页任务；无源码侧证据'],
      ['unknown', '未知'],
    ]);
    const state = bindingStates.get(joined.state) || '未登记';
    const attestation = record(joined.attestation) || {};
    const sourceSnapshot = record(joined.source_snapshot) || {};
    const build = record(joined.build) || {};
    const deployment = record(joined.deployment) || {};
    const runtime = record(joined.runtime) || {};
    const hashValue = value => typeof value === 'string' && SHA256.test(value) ? code(value) : '未提供';
    const reasonLabels = new Map([
      ['source_snapshot_incomplete', '源码快照不完整'], ['trust_store_unconfigured', '本机信任根未配置'],
      ['trust_store_invalid', '本机信任根配置无效'], ['signer_key_untrusted', '签名 key 不受信任'],
      ['signature_invalid', '签名无效'], ['attestation_outside_validity_window', '证明已过期或尚未生效'],
      ['source_snapshot_mismatch', '源码快照摘要不匹配'], ['target_origin_mismatch', '目标 origin 不匹配'],
      ['dependency_snapshot_mismatch', '依赖快照摘要不匹配'],
      ['dependency_snapshot_attestation_required', '当前依赖快照需要 v2 双摘要签名证明'],
      ['dependency_snapshot_unavailable', '当前依赖快照不可用'],
      ['repository_root_binding_mismatch', '源码与依赖仓库根绑定不匹配'],
      ['repository_root_binding_unavailable', '仓库根目录绑定不可用'],
      ['task_binding_mismatch', 'task ID 不匹配'], ['invalid_attestation_shape', '证明字段无效'],
      ['ambiguous_attestation_event', '证明事件不唯一'], ['verification_time_invalid', '验证时间无效'],
      ['signature_verifier_unavailable', '签名验证器不可用'],
    ]);
    const relationships = new Set(['source_snapshot_to_build', 'build_to_deployment',
      'selected_dependency_snapshot_to_signed_build', 'deployment_to_runtime_event_recording_window']);
    const established = list(joined.established_relations).filter(value => relationships.has(value));
    lines.push('## 源码—依赖—构建—部署—运行时绑定');
    lines.push('- 绑定状态：' + state + '；证明状态：' +
      (attestation.state === 'verified' ? '信任根签名已验证' : '信任根签名未验证') +
      (joined.reason ? '；状态原因：' + (reasonLabels.get(joined.reason) || '未登记原因') : '') + '。');
    lines.push('- 源码快照：' + (sourceSnapshot.state === 'static_candidates' ? '已观察' : markdown(sourceSnapshot.state, 48)) +
      '；selection SHA-256 ' + hashValue(sourceSnapshot.selection_sha256) +
      '；源码事件序号 ' + number(sourceSnapshot.source_event_sequence) + '。');
    const dependencySnapshot = record(joined.dependency_snapshot) || {};
    const sourceDependencyBinding = record(joined.source_dependency_binding) || {};
    if (typeof dependencySnapshot.state === 'string' &&
        !['not_observed', 'unknown_window_truncated'].includes(dependencySnapshot.state)) {
      lines.push('- 依赖快照：' + markdown(dependencySnapshot.state, 48) +
        '；selection SHA-256 ' + hashValue(dependencySnapshot.selection_sha256) +
        '；源码/依赖原生目录声明 ' + markdown(sourceDependencyBinding.same_native_root_assertion, 40) +
        '；根目录绑定 SHA-256 ' + hashValue(sourceDependencyBinding.root_binding_sha256) +
        '；目录摘要匹配不构成密码学根目录证明。');
    }
    lines.push('- 构建：' + markdown(build.state, 32) +
      '；manifest SHA-256 ' + hashValue(build.manifest_sha256) +
      '；artifact SHA-256 ' + hashValue(build.artifact_sha256) + '。');
    lines.push('- 部署：' + markdown(deployment.state, 32) +
      '；manifest SHA-256 ' + hashValue(deployment.manifest_sha256) +
      '；instance SHA-256 ' + hashValue(deployment.instance_sha256) +
      '；目标 origin 匹配 ' + markdown(deployment.target_origin_match, 32) + '。');
    lines.push('- 运行时：本机事件记录时间窗；记录事件 ' + number(runtime.event_count) +
      '，声明窗口内 ' + number(runtime.attested_window_event_count) +
      '；事件正文由 SHA-256 引用，不进入模型上下文。');
    for (const refValue of list(runtime.attested_window_event_refs).slice(-8)) {
      const ref = record(refValue);
      if (!ref || !Number.isSafeInteger(ref.event_sequence) || ref.event_sequence < 1 ||
          typeof ref.event_type !== 'string' || !/^[a-z_]{1,64}$/.test(ref.event_type) ||
          typeof ref.event_sha256 !== 'string' || !SHA256.test(ref.event_sha256)) continue;
      lines.push('  - 运行时事件 #' + ref.event_sequence + '（' + ref.event_type + '）；SHA-256 ' +
        code(ref.event_sha256) + '；依据本机记录时间。');
    }
    if (attestation.state === 'verified') {
      lines.push('- 签名证明：' + hashValue(attestation.sha256) +
        '；key ID ' + markdown(attestation.signer_key_id, 64) +
        '；trust store SHA-256 ' + hashValue(attestation.trust_store_sha256) +
        '；已建立关系：' + (established.length ? established.map(value => code(value)).join('、') : '无') + '。');
    }
    lines.push('- 通用 route→handler：**未建立**；构建/部署签名链不证明单条请求的脚本发起者、后端处理函数、数据流或漏洞效果。仅当下方 fixture 专项证明通过时，才可描述该 loopback disposable fixture 的 handler dispatch。');
    lines.push('');
  }
  for (const summary of dialogSummary) lines.push('  - ' + summary + '；弹窗文本已脱敏，非漏洞结论。');
  const roleLabels = new Map([
    ['button', '按钮'], ['checkbox', '复选框'], ['combobox', '下拉选择'], ['form', '表单'],
    ['link', '链接'], ['listbox', '列表框'], ['menuitem', '菜单项'], ['option', '选项'],
    ['radio', '单选框'], ['searchbox', '搜索框'], ['switch', '开关'], ['textbox', '文本框'], ['other', '其他']
  ]);
  const pageBindingLabels = new Map([
    ['current_source_capture', '当前捕获页'], ['other_source_capture', '其他捕获页'],
    ['same_task_unbound', '同任务未绑定页面'], ['unknown', '页面关系未知']
  ]);
  const formMethodLabels = new Map([['get', 'GET'], ['post', 'POST'], ['dialog', 'dialog'],
    ['not_applicable', '无表单'], ['other', '其他']]);
  for (const value of list(browserActions.events).slice(-20)) {
    const action = record(value);
    if (!action || !actionTypeLabels.has(action.event_type)) continue;
    lines.push('  - ' + actionTypeLabels.get(action.event_type) + '；控件角色 ' +
      (roleLabels.get(action.semantic_role) || '未知') + '；类型 ' +
      markdown(action.control_type, 32) + '；状态 ' + markdown(action.control_state, 32) +
      '；表单方法 ' + (formMethodLabels.get(action.form_method) || '未知') +
      '；控件数 ' + number(action.form_control_count) + ' / 必填 ' + number(action.form_required_count) +
      '；页面关系 ' + (pageBindingLabels.get(action.page_binding) || '未知') + '。');
  }
  const parseLabels = new Map([
    ['parsed', '已解析'], ['parse_error', '语法错误'], ['ast_depth_limit', 'AST 深度受限'],
    ['surface_capacity_exceeded', '语法表面超容量'], ['analysis_worker_timeout', '分析超时'],
    ['analysis_worker_unavailable', '分析器不可用'], ['analysis_worker_native_failure', '分析器进程异常'],
    ['analysis_worker_process_signal', '分析器进程中断'], ['analysis_worker_failed', '分析失败'],
    ['analysis_worker_invalid_receipt', '分析回执无效'], ['unknown', '未知']
  ]);
  for (const captureValue of captures) {
    const row = record(captureValue);
    if (!row) continue;
    const captureId = typeof row.capture_id === 'string' && UUID.test(row.capture_id)
      ? code(row.capture_id) : '未提供';
    const coverage = row.coverage === 'parsed_main_frame_scripts' ? '主框架脚本已解析'
      : row.coverage === 'partial' ? '部分覆盖' : '未知';
    const dom = record(row.dom_counts) || {};
    lines.push('### 页面捕获 ' + captureId);
    lines.push(candidateCaptureReceiptLine(taskId, row.capture_id,
      captureCounts.get(row.capture_id) || 0, taskCandidates, taskCandidateFailures));
    lines.push(whiteboxHeadLine(taskId, row.capture_id, taskCandidates, taskCandidateFailures));
    lines.push('- 页面路径形状：' + code(markdown(safePathShape(row.page_path_shape), 160)) +
      '；覆盖：' + coverage + '；DOM 元素 ' + number(dom.element_count) + '，表单 ' +
      number(dom.form_count) + '，控件 ' + number(dom.control_count) + '，脚本标签 ' +
      number(dom.script_element_count) + '，遗漏脚本 ' + number(row.omitted_script_count) + '。');
    const formTopology = record(row.form_topology);
    if (formTopology?.state === 'observed') {
      const forms = list(formTopology.forms).slice(0, 32).map(record).filter(Boolean);
      lines.push('- 抽象表单拓扑：已观察 ' + number(formTopology.observed_count) + '/' +
        number(formTopology.form_count) + ' 个；另有 ' + number(formTopology.omitted_count) +
        ' 个未展开。以下是声明结构，不代表实际提交；实际方法与路径以同任务 HTTP 观察为准。');
      const methods = new Map([['get', 'GET'], ['post', 'POST'], ['other', '其他']]);
      const actions = new Map([['default_document', '当前文档'], ['same_origin', '同源'],
        ['cross_origin', '跨源'], ['other_scheme', '其他协议'], ['not_observed', '未观察']]);
      const encodings = new Map([['urlencoded', 'URL 编码'], ['multipart', '多部分'],
        ['text_plain', '纯文本'], ['other', '其他']]);
      const controls = new Map([['text', '文本'], ['password', '密码'], ['email', '邮箱'],
        ['search', '搜索'], ['url_input', 'URL'], ['tel', '电话'], ['number', '数字'],
        ['hidden', '隐藏'], ['checkbox', '复选'], ['radio', '单选'], ['file', '文件'],
        ['submit', '提交'], ['image', '图像提交'], ['reset', '重置'], ['button', '按钮'],
        ['select_one', '单选下拉'], ['select_multiple', '多选下拉'], ['textarea', '多行文本'], ['other', '其他']]);
      for (const form of forms) {
        if (!/^form_[1-9][0-9]{0,1}$/.test(form.form_id || '')) continue;
        const kinds = record(form.control_type_counts) || {};
        const controlSummary = [...controls].filter(([kind]) => number(kinds[kind]) > 0)
          .map(([kind, label]) => label + ' ' + number(kinds[kind])).join('，') || '无已识别控件';
        lines.push('  - ' + form.form_id + '：声明 ' + (methods.get(form.method_class) || '未知方法') +
          ' · ' + (actions.get(form.action_relation) || '未知目标关系') + ' · ' +
          (encodings.get(form.enctype_class) || '未知编码') + '；控件 ' + number(form.control_count) +
          '，声明必填 ' + number(form.required_count) + '，提交控件 ' + number(form.submit_count) +
          '；' + controlSummary + '。');
        const overrides = record(form.submitter_override_counts) || {};
        const overrideText = [['formmethod', '方法'], ['formaction', '目标'], ['formenctype', '编码']]
          .filter(([kind]) => number(overrides[kind]) > 0)
          .map(([kind, label]) => label + ' ' + number(overrides[kind])).join('，');
        if (overrideText) lines.push('    - 存在提交按钮覆写项（' + overrideText + '）；覆写值未采集。');
      }
    } else if (formTopology?.state === 'count_only') {
      lines.push('- 表单拓扑：只观察到数量 ' + number(formTopology.form_count) + '，详细结构未采集。');
    } else if (formTopology?.state === 'invalid') {
      lines.push('- 表单拓扑：结构合同无效，未展开。');
    }
    const scriptBinding = record(row.script_dom_binding);
    if (scriptBinding) {
      const bindingState = scriptBinding.state === 'matched_by_url_and_source_fingerprint' ? '已关联' :
        scriptBinding.state === 'partial' ? '部分未关联' : '未知';
      lines.push('- DOM / 运行时脚本来源关联：' + bindingState + '；可执行脚本 ' +
        number(scriptBinding.executable_script_count) + '，运行时观察 ' +
        number(scriptBinding.runtime_script_count) + '，URL 匹配外链 ' +
        number(scriptBinding.matched_external_count) + '；源码指纹匹配内联 ' +
        number(scriptBinding.matched_inline_count) + '；未关联页面脚本 ' +
        number(scriptBinding.unmatched_dom_count) + '，未关联运行时代码 ' +
        number(scriptBinding.unmatched_runtime_count) + '。关联不表示因果或漏洞。');
      const reasons = record(scriptBinding.unmatched_runtime_reason_counts);
      if (reasons) {
        lines.push('- 未关联运行时代码的去标识化原因计数：sourceURL 标记排除 ' +
          number(reasons.source_url_marker_excluded) + '，无 URL ' +
          number(reasons.script_url_missing) + '，URL 超出范围或协议不支持 ' +
          number(reasons.script_url_out_of_scope_or_unsupported) + '，脚本数上限 ' +
          number(reasons.source_count_limit) + '，源码容量上限 ' +
          number(reasons.source_capacity_limit) + '，源码读取失败 ' +
          number(reasons.source_fetch_failed) + '，已读取但无唯一 DOM 对应 ' +
          number(reasons.captured_without_unique_dom_match) + '。这是采集/关联分类，不是根因或漏洞判断。');
      }
      const missingMetadata = record(scriptBinding.script_url_missing_metadata_counts);
      if (missingMetadata) {
        const language = record(missingMetadata.script_language);
        const moduleClass = record(missingMetadata.module_class);
        const liveEdit = record(missingMetadata.live_edit);
        const scriptLength = record(missingMetadata.script_length);
        const triggerParentContext = record(missingMetadata.trigger_parent_context);
        const triggerParentURLState = record(missingMetadata.trigger_parent_url_state);
        const legacyTriggerParent = record(missingMetadata.trigger_parent);
        const yesNoUnknown = (counts) => number(counts?.present) + ' / ' + number(counts?.absent) + ' / ' + number(counts?.unknown);
        lines.push('- 无 URL 运行时记录的 CDP 元数据（仅计数，未读取源码/URL/函数名/栈内容）：语言 JS / 其他 / 未知 ' +
          number(language?.javascript) + ' / ' + number(language?.other) + ' / ' + number(language?.unknown) +
          '；模块 / 非模块 / 未知 ' + number(moduleClass?.module) + ' / ' + number(moduleClass?.non_module) +
          ' / ' + number(moduleClass?.unknown) + '；Live Edit 是 / 否 / 未知 ' + number(liveEdit?.yes) + ' / ' +
          number(liveEdit?.no) + ' / ' + number(liveEdit?.unknown) + '；代码长度桶 0 / 1–255 / 256–4095 / ≥4096 / 未知 ' +
          number(scriptLength?.zero) + ' / ' + number(scriptLength?.short) + ' / ' + number(scriptLength?.medium) + ' / ' +
          number(scriptLength?.long) + ' / ' + number(scriptLength?.unknown) + '。');
        lines.push('- 无 URL 记录的辅助字段 presence（存在 / 不存在 / 未知）：embedder 名称 ' +
          yesNoUnknown(record(missingMetadata.embedder_name)) + '；source-map 引用 ' +
          yesNoUnknown(record(missingMetadata.source_map)) + '；解析触发栈 ' +
          yesNoUnknown(record(missingMetadata.parse_trigger_stack)) + '。这些信号不推断脚本来源或行为。');
        if (triggerParentContext && triggerParentURLState) {
          lines.push('- 解析触发栈顶帧元数据（上下文：同框架默认 / 同框架非默认 / 其他框架 / 框架未知 / 未观测脚本 / 无栈 / 未知）：' +
            number(triggerParentContext.same_frame_default) + ' / ' + number(triggerParentContext.same_frame_non_default) + ' / ' +
            number(triggerParentContext.other_frame) + ' / ' + number(triggerParentContext.frame_unknown) + ' / ' +
            number(triggerParentContext.not_in_capture) + ' / ' + number(triggerParentContext.no_stack) + ' / ' +
            number(triggerParentContext.unknown) + '；同框架默认上下文的父脚本 URL 状态（授权范围内 / 无 URL / 越界或不支持 / 不适用 / 未知）：' +
            number(triggerParentURLState.in_scope) + ' / ' + number(triggerParentURLState.url_missing) + ' / ' +
            number(triggerParentURLState.out_of_scope_or_unsupported) + ' / ' + number(triggerParentURLState.not_applicable) + ' / ' +
            number(triggerParentURLState.unknown) + '。仅为去标识化元数据关联，不证明来源、数据流或漏洞。');
        } else {
          lines.push('- 旧版解析触发栈顶帧元数据（同框架授权 URL / 同框架无 URL / 同框架越界或不支持 / 其他框架或上下文 / 未观测脚本 / 无栈 / 未知）：' +
            number(legacyTriggerParent?.same_frame_in_scope) + ' / ' + number(legacyTriggerParent?.same_frame_url_missing) + ' / ' +
            number(legacyTriggerParent?.same_frame_out_of_scope_or_unsupported) + ' / ' + number(legacyTriggerParent?.other_frame_or_context) +
            ' / ' + number(legacyTriggerParent?.not_in_capture) + ' / ' + number(legacyTriggerParent?.no_stack) + ' / ' +
            number(legacyTriggerParent?.unknown) + '。仅为去标识化元数据关联，不证明来源、数据流或漏洞。');
        }
      }
    }
    const parseSummary = safeCountMap(row.parse_status_counts, parseLabels).join('，') || '未提供';
    lines.push('- 脚本 ' + number(row.script_count) + ' 个；解析状态：' + parseSummary + '。');
    const categories = safeCountMap(row.surface_category_counts, SURFACE_LABELS);
    lines.push('- 静态语法表面 ' + number(row.static_surface_count) + ' 项' +
      (categories.length ? '：' + categories.join('，') : '') + '。');
    for (const scriptValue of list(row.scripts).slice(0, 32)) {
      const script = record(scriptValue);
      if (!script) continue;
      const digest = typeof script.source_sha256 === 'string' && SHA256.test(script.source_sha256)
        ? '；源码 SHA-256 ' + code(script.source_sha256) : '';
      const cpgState = script.cpg_status === 'projected' ? '已投影'
        : script.cpg_status === 'unavailable' ? '不可用' : '未知';
      const lexical = script.cpg_lexical_coverage === 'complete' ? '完整'
        : script.cpg_lexical_coverage === 'partial' ? '部分' : '未知';
      lines.push('  - ' + code(markdown(safePathShape(script.path_shape), 160)) + '：' +
        markdown(script.parse_status, 64) + '，AST 节点 ' + number(script.ast_node_count) +
        '，静态表面 ' + number(script.static_surface_count) + '，CPG ' + cpgState +
        '（' + number(script.cpg_node_count) + ' 节点 / ' + number(script.cpg_edge_count) +
        ' 边，词法覆盖 ' + lexical + '，已知缺口 ' + number(script.cpg_known_gap_count) +
        '，模型绑定 ' + markdown(script.cpg_model_binding, 64) + '）' + digest + '。');
    }
    for (const referenceValue of list(row.surface_references).slice(0, 32)) {
      const reference = record(referenceValue);
      if (!reference || !SURFACE_LABELS.has(reference.category)) continue;
      const line = number(reference.line);
      const column = number(reference.column);
      if (!line || !column) continue;
      const digest = typeof reference.source_sha256 === 'string' && SHA256.test(reference.source_sha256)
        ? '，源码 SHA-256 ' + code(reference.source_sha256) : '';
      lines.push('  - 静态语法位置（非漏洞结论）：' +
        code(markdown(safePathShape(reference.script_path_shape), 160) + ':' + line + ':' + column) +
        '，' + SURFACE_LABELS.get(reference.category) + digest + '。');
    }
    if (number(row.surface_references_omitted_count)) {
      lines.push('  - 另有 ' + number(row.surface_references_omitted_count) + ' 个语法位置未展开。');
    }
    for (const flowValue of list(row.source_sink_flow_paths).slice(0, 32)) {
      const flow = record(flowValue);
      if (!flow || !FLOW_SOURCE_LABELS.has(flow.source_category) || !FLOW_SINK_LABELS.has(flow.sink_category) ||
          !FLOW_RELATION_LABELS.has(flow.relation) || !Number.isSafeInteger(flow.source_line) || flow.source_line < 1 ||
          !Number.isSafeInteger(flow.source_column) || flow.source_column < 1 ||
          !Number.isSafeInteger(flow.sink_line) || flow.sink_line < 1 ||
          !Number.isSafeInteger(flow.sink_column) || flow.sink_column < 1 ||
          !Number.isSafeInteger(flow.reaching_definition_hops) || flow.reaching_definition_hops < 0 ||
          flow.reaching_definition_hops > 32 || !SANITIZATION_VOCABULARY.has(flow.sanitization) ||
          flow.control_flow !== 'not_evaluated' || typeof flow.source_sha256 !== 'string' ||
          !SHA256.test(flow.source_sha256)) continue;
      const boundFlow = { ...flow, capture_id: row.capture_id };
      if (!sourceDigestBound(analysis, boundFlow)) continue;
      const path = safePathShape(flow.script_path_shape);
      lines.push('  - 静态 source→sink 路径候选（非漏洞结论）：' +
        FLOW_SOURCE_LABELS.get(flow.source_category) + ' → ' + FLOW_SINK_LABELS.get(flow.sink_category) + '；' +
        code(markdown(path, 160)) + ':' + flow.source_line + ':' + flow.source_column + ' → ' +
        flow.sink_line + ':' + flow.sink_column + '；' + FLOW_RELATION_LABELS.get(flow.relation) + ' ' +
        flow.reaching_definition_hops + ' 跳；净化与控制流未评估；源码 SHA-256 ' +
        code(flow.source_sha256) + '。');
    }
    if (number(row.source_sink_flow_paths_omitted_count)) {
      lines.push('  - 另有 ' + number(row.source_sink_flow_paths_omitted_count) +
        ' 条静态路径候选未展开。');
    }
    if (number(row.script_count) > 32) {
      lines.push('  - 另有 ' + (number(row.script_count) - 32) + ' 个脚本未展开。');
    }
    lines.push('');
  }
  if (!observations.length && http.state !== 'not_observed') {
    lines.push('- 未提供可展示的 HTTP 请求摘要。');
  }
  for (const observationValue of observations) {
    const observation = record(observationValue);
    if (!observation) continue;
    const method = typeof observation.method === 'string' && /^[A-Z]{1,32}$/.test(observation.method)
      ? observation.method : 'UNKNOWN';
    const path = safePathShape(observation.path_shape);
    const keys = list(observation.query_keys).filter(key =>
      typeof key === 'string' && SAFE_QUERY_KEY.test(key) && !SENSITIVE_QUERY_KEY.test(key)).slice(0, 8);
    const status = ((Number.isInteger(observation.status) && observation.status >= 100 &&
      observation.status <= 599) || (typeof observation.status === 'string' &&
      /^net::ERR_[A-Z0-9_]{1,56}$/.test(observation.status)))
      ? observation.status : '未提供';
    const resource = typeof observation.resource_type === 'string' &&
      /^[A-Za-z0-9_-]{1,64}$/.test(observation.resource_type)
      ? observation.resource_type : 'unknown';
    const query = keys.length ? '；查询键：' + keys.map(key => markdown(key, 32)).join('、') : '';
    const omitted = number(observation.sensitive_or_omitted_query_key_count);
    lines.push('- ' + method + ' ' + code(markdown(path, 160)) + ' → ' + markdown(String(status), 64) +
      '（' + resource + '）' + query +
      (omitted ? '；敏感/省略键 ' + omitted + ' 个' : ''));
    const responseShape = record(observation.response_shape) || {};
    const redirectStatuses = list(responseShape.redirect_statuses).filter(value =>
      Number.isInteger(value) && value >= 300 && value <= 399).slice(0, 10);
    const redirectCount = number(responseShape.redirect_count);
    let responseSummary = '响应形状未观测';
    if (responseShape.schema === 'bba-http-response-shape-v1' && responseShape.state === 'observed') {
      const typeLabel = RESPONSE_TYPE_LABELS.get(responseShape.content_type_class) || '未知';
      const lengthLabel = RESPONSE_LENGTH_LABELS.get(responseShape.declared_length_bucket) || '未知';
      const chain = redirectStatuses.length ? redirectStatuses.join(' → ') : '无';
      const truncated = redirectCount > redirectStatuses.length
        ? `；状态码仅展示 ${redirectStatuses.length}/${redirectCount} 次` : '';
      responseSummary = `已观察：MIME 类别 ${typeLabel}；声明长度 ${lengthLabel}；重定向 ${chain}${truncated}`;
    } else if (responseShape.schema === 'bba-http-response-shape-v1' && responseShape.state === 'partial') {
      const chain = redirectStatuses.length ? redirectStatuses.join(' → ') : '状态码未取得';
      const truncated = redirectCount > redirectStatuses.length
        ? `；状态码仅展示 ${redirectStatuses.length}/${redirectCount} 次` : '';
      responseSummary = `部分观测：重定向 ${chain}；共观察到 ${redirectCount} 次${truncated}`;
    } else if (responseShape.schema === 'bba-http-response-shape-v1' && responseShape.state === 'invalid') {
      responseSummary = '响应形状记录无效，未纳入摘要';
    }
    lines.push('  响应形状：' + responseSummary + '。');
    const requestSummary = requestShapeSummary(record(observation.request_shape));
    lines.push('  请求形状：' + requestSummary + '。');
    const replay = record(observation.manual_replay_comparison);
    if (replay && (replay.schema === 'bba-manual-http-replay-comparison-v1' ||
        replay.schema === 'bba-manual-http-replay-comparison-v2')) {
      const methodLabel = replay.schema === 'bba-manual-http-replay-comparison-v2' &&
        replay.method === 'POST' && replay.read_only_confirmed === true
        ? '已确认只读的 POST 表单' : replay.schema === 'bba-manual-http-replay-comparison-v1'
          ? 'GET 查询' : null;
      if (methodLabel && replay.state === 'baseline') {
        lines.push(`  受控重放：${methodLabel}基线已保存；参数值未记录。`);
      } else if (methodLabel && replay.state === 'observed' &&
          replay.baseline_link_state === 'matched_prior_baseline') {
        const delta = value => value === 'changed' ? '变化' : value === 'unchanged' ? '未变' : '不确定';
        const comparison = record(replay.comparison) || {};
        lines.push(`  受控重放对照：状态${delta(comparison.status)}、MIME${delta(comparison.content_type)}、` +
          `正文长度桶${delta(comparison.body_length)}、正文指纹${delta(comparison.body)}；` +
          '仅为客户端观察，不是漏洞结论。');
      } else if (replay.state !== 'invalid') {
        lines.push('  受控重放对照：基线未匹配，差异不可用；未作漏洞判定。');
      }
    }
    const transportError = TRANSPORT_ERROR_LABELS.get(observation.transport_error_class);
    if (transportError) {
      lines.push('  传输错误类别：' + transportError + '；这是连接观测，不是漏洞判定。');
    }
  }
  if (analysis.schema === 'bba-task-analysis-evidence-v2') {
    const stateLabels = new Map([
      ['paused', '已暂停'], ['continuing', '正在放行'], ['dropping', '正在丢弃'],
      ['continued', '已放行'], ['dropped', '已丢弃'], ['blocked_by_pause', '任务暂停时被阻止'],
      ['result_unknown', '结果未知'], ['rejected_over_capacity', '超上限拒绝']
    ]);
    const modifiedComponentLabels = new Map([
      ['path', '路径'], ['query_value', '查询参数值'], ['post_form_value', 'POST 表单字段值']
    ]);
    const requests = list(interception.recent_requests).slice(-20);
    const states = safeCountMap(interception.state_counts, stateLabels);
    lines.push('', '### Chromium 请求拦截（客户端操作元数据）');
    lines.push('- 状态：' + statusLabel(interception.state) + '；' + number(interception.request_count) +
      ' 个请求，' + number(interception.transition_count) + ' 次状态记录；展示最近 ' +
      number(interception.included_count) + ' 个' + (interception.truncated === true ? '，列表已截断' : '') + '。');
    lines.push('- 最终状态分布：' + (states.length ? states.join('、') : '未观察到') + '。');
    lines.push('- 记录同源客户端的放行、丢弃和受限修改动作；不含查询值、表单字段名/值、请求头值或正文内容，也不构成漏洞证据。');
    for (const requestValue of requests) {
      const request = record(requestValue);
      if (!request) continue;
      const transitions = list(request.transitions).slice(-8).map(value => {
        const transition = record(value) || {};
        return stateLabels.get(transition.state) || '状态未知';
      });
      const method = typeof request.method === 'string' && /^[A-Z]{1,32}$/.test(request.method)
        ? request.method : 'UNKNOWN';
      const resource = typeof request.resource_type === 'string' && /^[A-Za-z0-9_-]{1,64}$/.test(request.resource_type)
        ? request.resource_type : 'unknown';
      const body = request.body_present === true
        ? '存在（' + number(request.body_bytes) + ' bytes，仅长度）' : '无';
      const finalState = stateLabels.get(request.final_state) || '状态未知';
      const modified = request.modified === true
        ? ' · 修改组件：' + (modifiedComponentLabels.get(request.modified_component) || '未知') : '';
      lines.push('- ' + method + ' ' + code(safePathShape(request.path_shape)) +
        ' · ' + resource + ' · 请求体 ' + body + modified + ' · ' +
        (transitions.length ? transitions.join(' → ') : finalState));
    }
  }
  lines.push('- 请求路径为脱敏形状且不含查询值、请求正文或响应正文；同任务共现不证明脚本与请求之间存在因果/数据流关系。');
  lines.push(...repositoryEvidenceLines(analysis.repository, taskId, taskRevision));
  lines.push(...dependencyEvidenceLines(analysis.dependencies, taskId, taskRevision));
  const routeDispatch = record(analysis.route_dispatch);
  const repositoryEvidence = record(analysis.repository);
  if (routeDispatch?.schema === 'bba-route-dispatch-evidence-v1' &&
      routeDispatch.task_id === taskId && routeDispatch.task_revision === taskRevision &&
      routeDispatch.source_selection_sha256 === repositoryEvidence?.selection_sha256 &&
      repositoryEvidence.latest_source_event_coverage === 'proven' &&
      routeDispatch.classification === 'fixture_route_dispatch_not_vulnerability_evidence' &&
      routeDispatch.finding_authority === false && routeDispatch.execution_authority === false &&
      routeDispatch.vulnerability_state === 'not_evaluated' &&
      Number.isSafeInteger(routeDispatch.dispatch_count) && routeDispatch.dispatch_count >= 0 &&
      Array.isArray(routeDispatch.dispatches) && routeDispatch.dispatches.length <= 32) {
    lines.push('', '## 本地 fixture route→handler 观测');
    if (routeDispatch.state === 'verified_for_disposable_fixture') {
      lines.push('- 可信本地 tracer 记录 ' + number(routeDispatch.dispatch_count) +
        ' 条与当前源码快照匹配的 disposable fixture handler return；每条记录标明采集方式，该关系仅限此 fixture。');
      for (const itemValue of routeDispatch.dispatches.slice(-8)) {
        const item = record(itemValue);
        if (!item || !SHA256.test(item.route_ref || '') || !SHA256.test(item.handler_ref || '') ||
            !SHA256.test(item.attestation_sha256 || '') || !/^[A-Z]{1,12}$/.test(item.method || '') ||
            !Number.isSafeInteger(item.status) || item.status < 100 || item.status > 599) continue;
        const observationSource = item.observation_source === 'isolated_playwright_chromium'
          ? '隔离 Playwright Chromium' : item.observation_source === 'desktop_chromium_user_session'
            ? '任务 BrowserView Chromium' : item.observation_source === 'disposable_fixture_test_client'
              ? '进程内 FastAPI TestClient' : '来源未记录';
        lines.push('  - ' + item.method + ' · HTTP ' + item.status + ' · route ref ' +
          code(item.route_ref) + ' · handler ref ' + code(item.handler_ref) +
          ' · 采集：' + observationSource +
          ' · receipt SHA-256 ' + code(item.attestation_sha256) + '。');
      }
    } else if (routeDispatch.state === 'not_observed') {
      lines.push('- 尚无可验证的本地 handler dispatch 证明；静态候选与同任务请求共现不构成关联。');
    } else {
      lines.push('- dispatch receipt 状态不完整（' + markdown(routeDispatch.reason || '未登记', 64) +
        '）；不建立 route→handler 关系。');
    }
    lines.push('- 这不是漏洞确认、数据流证明或生产环境路由声明；finding 与执行权限均关闭，漏洞状态仍为 not_evaluated。');
    lines.push(...fixtureDispatchCandidateAssociationLines(
      analysis.fixture_dispatch_candidate_associations, routeDispatch, repositoryEvidence,
      taskId, taskRevision));
  }
  return lines;
}

function sameArray(left, right) {
  return Array.isArray(left) && Array.isArray(right) && left.length === right.length &&
    left.every((value, index) => value === right[index]);
}

function validHashes(value, minimum = 1) {
  return Array.isArray(value) && value.length >= minimum &&
    value.every(hash => typeof hash === 'string' && SHA256.test(hash)) &&
    new Set(value).size === value.length;
}

function validActionIds(value, minimum = 1) {
  return Array.isArray(value) && value.length >= minimum &&
    value.every(id => typeof id === 'string' && UUID.test(id)) &&
    new Set(value).size === value.length;
}

function validEffectType(value) {
  return typeof value === 'string' && /^[a-z][a-z0-9_]{0,63}$/.test(value);
}

function reportableMatchedSuite(task, report) {
  const verdict = record(report?.verdict);
  const schemaMatchesEffect=verdict?.oracle_suite_schema==='matched_control_suite_v1'
      ? verdict.effect_type==='dom_script_execution'
      : verdict?.oracle_suite_schema==='prototype_object_effect_suite_v1' &&
        verdict.effect_type==='prototype_mutation_object_scoped' &&
        verdict.fixture_profile==='prototype_matched_suite_v1' &&
        verdict.effect_scope==='fixture_target_object_prototype_only' &&
        verdict.global_object_prototype_changed===false;
  if (report?.task_id !== task?.id || !verdict || !schemaMatchesEffect ||
      verdict.status !== 'confirmed_positive' || verdict.effect_gate !== 'passed' ||
      !validEffectType(verdict.effect_type) ||
      verdict.fresh_reset !== true || verdict.matched_negative_violation_count !== 0 ||
      verdict.confirmation_authority !== 'independent_browser_oracle' ||
      verdict.purpose !== 'disposable_evaluator_only' || verdict.model_detection_claim !== false ||
      !sameArray(verdict.task_ids, [task.id])) return false;

  const caseStatuses = record(verdict.case_statuses);
  const caseEvidence = record(verdict.case_evidence_sha256);
  const caseActions = record(verdict.case_action_ids);
  if (!caseStatuses || !caseEvidence || !caseActions ||
      Object.keys(caseStatuses).sort().join(',') !== [...LANES].sort().join(',') ||
      Object.keys(caseEvidence).sort().join(',') !== [...LANES].sort().join(',') ||
      Object.keys(caseActions).sort().join(',') !== [...LANES].sort().join(',') ||
      LANES.some(lane => caseStatuses[lane] !== EXPECTED_CASES[lane])) return false;

  const flattenedHashes = [];
  const flattenedActions = [];
  for (const lane of LANES) {
    const minimum = lane === 'ASK' ? 1 : 2;
    const hashes = caseEvidence[lane];
    const actions = caseActions[lane];
    if (!validHashes(hashes, minimum) || !validActionIds(actions, minimum) ||
        actions.length !== hashes.length) return false;
    flattenedHashes.push(...hashes);
    flattenedActions.push(...actions);
  }
  if (new Set(flattenedHashes).size !== flattenedHashes.length ||
      new Set(flattenedActions).size !== flattenedActions.length ||
      !validHashes(verdict.evidence_sha256, flattenedHashes.length) ||
      !sameArray(verdict.evidence_sha256, flattenedHashes)) return false;

  const observations = list(report.oracle_observations);
  const latest = observations.at(-1);
  return latest?.status === 'confirmed_positive' && latest.matched_control_suite === true &&
    sameArray(latest.evidence_sha256, flattenedHashes);
}

function conclusion(task, report) {
  const verdict = record(report.verdict) || {};
  if (reportableMatchedSuite(task, report)) {
    return {
      status: 'confirmed_positive',
      text: '独立 oracle 的同任务匹配对照通过：候选与参考均呈现预期效果，匹配阴性未触发，ASK lane 未发送探针。',
      scope: '仅确认本次隔离靶场中的 typed effect；不证明模型检出准确率，也不外推到任意网站。'
    };
  }
  if (verdict.status === 'confirmed_positive' || verdict.effect_observation === 'confirmed_positive' || verdict.status === 'candidate') {
    return {
      status: 'candidate',
      text: '存在候选效果观察，但报告门未验证完整的同任务匹配对照；不能作为已确认漏洞。',
      scope: '需要同任务 candidate/reference/negative/ASK 证据、fresh reset 与完整证据绑定。'
    };
  }
  if (verdict.status === 'matched_negative' || verdict.control_observation === 'matched_negative') {
    return {
      status: 'not_evaluated',
      text: '记录到阴性对照观察；单独的阴性 lane 不构成任务级漏洞结论。',
      scope: '任务级匹配对照尚未通过。'
    };
  }
  if (verdict.status === 'incomplete') {
    return {
      status: 'incomplete',
      text: '独立验证不完整；不作漏洞结论。',
      scope: '存在缺失或无效的验证证据。'
    };
  }
  return {
    status: 'not_evaluated',
    text: '尚无可报告的独立漏洞验证结论。',
    scope: '页面观察、源码线索、模型分数与 DeepSeek 回执本身都不是漏洞确认。'
  };
}

function targetOrigin(task) {
  const lane=task?.lane_mode===undefined||task?.lane_mode===null?'joined':task.lane_mode;
  if(!['source_only','website_only','joined'].includes(lane))throw new Error('任务报告 lane 无效');
  if(lane==='source_only'){
    if(task.target_origin!==null)throw new Error('仅源码任务报告不应包含目标 origin');
    return null;
  }
  if (typeof task.target_origin !== 'string') throw new Error('任务报告缺少目标 origin');
  let url;
  try { url = new URL(task.target_origin); } catch { throw new Error('任务报告目标 origin 无效'); }
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password ||
      url.pathname !== '/' || url.search || url.hash || url.origin !== task.target_origin) {
    throw new Error('任务报告目标 origin 格式无效');
  }
  return url.origin;
}

function validateSnapshot(task, report) {
  if (!task || typeof task !== 'object' || !UUID.test(task.id || '') ||
      !report || typeof report !== 'object' || report.task_id !== task.id) {
    throw new Error('任务与报告 ID 不匹配');
  }
  if (!Number.isSafeInteger(task.revision) || task.revision < 1 ||
      report.revision !== task.revision || report.task_status !== task.status) {
    throw new Error('导出期间任务有更新；请刷新任务后重试');
  }
  return targetOrigin(task);
}

function sum(rows, selector) {
  return rows.reduce((total, row) => total + number(selector(row)), 0);
}

function deepseekFailureLines(report, taskId) {
  const rows = [
    ...list(report.deepseek_agent_plan_failures).filter(row => row?.task_id === taskId)
      .map(row => ['规划', row]),
    ...list(report.deepseek_agent_tool_failures).filter(row => row?.task_id === taskId)
      .map(row => ['工具', row]),
    ...list(report.deepseek_chat_failures).filter(row => row?.task_id === taskId)
      .map(row => ['对话', row])
  ];
  return rows.map(([kind, row]) => {
    const error = (kind === '工具'
      ? DEEPSEEK_TOOL_FAILURE_LABELS.get(row.failure_class)
      : DEEPSEEK_ERROR_LABELS.get(row.error_class)) || '失败原因未分类';
    const metadata = record(row.failure_metadata) || {};
    const category = FAILURE_CATEGORY_LABELS.get(metadata.failure_category) || null;
    const bridgeStatus = Number.isInteger(metadata.bridge_http_status) &&
      metadata.bridge_http_status >= 100 && metadata.bridge_http_status <= 599
      ? metadata.bridge_http_status : null;
    const upstreamStatus = Number.isInteger(metadata.upstream_http_status) &&
      metadata.upstream_http_status >= 100 && metadata.upstream_http_status <= 599
      ? metadata.upstream_http_status : null;
    const details = [category, bridgeStatus === null ? null : `本机桥接 HTTP ${bridgeStatus}`,
      upstreamStatus === null ? null : `模型上游 HTTP ${upstreamStatus}`].filter(Boolean);
    return `- DeepSeek ${kind}：${markdown(error, 80)}${details.length ? `（${details.map(value => markdown(value, 60)).join('；')}）` : ''}`;
  });
}

function abstractFeedbackLines(report, taskId) {
  const plans = list(report.abstract_feedback_plan_receipts)
    .filter(row => row?.task_id === taskId);
  const failures = list(report.abstract_feedback_plan_failures)
    .filter(row => row?.task_id === taskId);
  if (!plans.length && !failures.length) return [];
  const lines = ['### 探针后反馈重规划'];
  for (const [index, row] of plans.entries()) {
    const action = ABSTRACT_ACTION_LABELS.get(row?.plan?.action);
    const executionHash = typeof row?.execution_sha256 === 'string' && SHA256.test(row.execution_sha256)
      ? row.execution_sha256 : null;
    if (!action || row.execution_authorized !== false || row.finding_status !== 'not_evaluated' ||
        row.new_model_forwards !== 0 || !executionHash) {
      lines.push(`- 第 ${index + 1} 条反馈计划：回执不完整，未作能力解释。`);
      continue;
    }
    const source = row.http_completion_received === true ? '真实 DeepSeek 回执' : '非 live-provider 回执';
    lines.push(`- 第 ${index + 1} 条：${action}（${source}）；探针证据 SHA-256 \`${executionHash}\`；未授权后续发送，finding 未评估。`);
  }
  for (const row of failures) {
    const failure = FEEDBACK_FAILURE_LABELS.get(row?.failure_class) || '失败原因未分类';
    const executionHash = typeof row?.execution_sha256 === 'string' && SHA256.test(row.execution_sha256)
      ? row.execution_sha256 : null;
    lines.push(`- 反馈重规划失败：${markdown(failure, 80)}${executionHash ? `；已保留探针证据 SHA-256 \`${executionHash}\`` : ''}；finding 未评估。`);
  }
  return lines;
}

function persistedPlanEnvelopeCount(rows, taskId) {
  return list(rows).filter(row => row?.receipt?.body?.task_id === taskId &&
    row?.verified_at_ingest === true &&
    row?.signature_verification_scope === 'process_local_ingest_only' &&
    typeof row?.receipt?.signature === 'string' && SHA256.test(row.receipt.signature)).length;
}

function linesForHashes(label, hashes) {
  const accepted = list(hashes).filter(hash => typeof hash === 'string' && SHA256.test(hash));
  if (!accepted.length) return [`- ${label}：无可用证据哈希`];
  return [`- ${label}（${accepted.length}）`, ...accepted.map(hash => `  - \`${hash}\``)];
}

function activeProbeSummarySequenceValid(report, taskId, rows) {
  if (rows.length === 1) return true;
  if (rows.length !== 2) return false;
  const [first, second] = rows;
  const firstProfile = first?.fixture_profile ?? 'active_probe_sql_get_v1';
  const secondProfile = second?.fixture_profile ?? 'active_probe_sql_get_v1';
  if (first?.task_id !== taskId || second?.task_id !== taskId ||
      firstProfile !== secondProfile ||
      !['active_probe_sql_get_v1','active_probe_sql_post_v1'].includes(firstProfile) ||
      typeof first?.session_id !== 'string' || !first.session_id ||
      typeof second?.session_id !== 'string' || !second.session_id ||
      first.session_id === second.session_id ||
      !SHA256.test(first?.preflight_sha256 || '') || !SHA256.test(second?.preflight_sha256 || '') ||
      !SHA256.test(first?.plan_receipt_sha256 || '') || !SHA256.test(second?.plan_receipt_sha256 || '') ||
      first.preflight_sha256 === second.preflight_sha256 ||
      first.plan_receipt_sha256 === second.plan_receipt_sha256) return false;
  const rebounds = list(report.sql_feedback_preflight_rebounds)
    .filter(row => row?.task_id === taskId);
  const feedbackPlans = list(report.abstract_feedback_plan_receipts)
    .filter(row => row?.task_id === taskId);
  if (rebounds.length !== 1 || feedbackPlans.length !== 1) return false;
  const rebound = rebounds[0];
  const feedback = feedbackPlans[0];
  return rebound.action_index === 2 &&
    rebound.first_summary_plan_sha256 === first.plan_receipt_sha256 &&
    rebound.parent_preflight_sha256 === first.preflight_sha256 &&
    rebound.successor_preflight_sha256 === second.preflight_sha256 &&
    rebound.feedback_plan_sha256 === second.plan_receipt_sha256 &&
    rebound.target_identity_sha256 === second.target_identity_sha256 &&
    feedback.execution_sha256 === rebound.execution_sha256 &&
    feedback.parent_plan_sha256 === rebound.parent_plan_sha256;
}

function parameterRoleLines(projection) {
  // A role comes from the observed parameter name's shape. It is never a finding, an
  // oracle result, or permission to send anything, and the raw name must never appear.
  const roles = record(projection);
  if (roles?.schema !== 'bba-task-parameter-roles-v1') return [];
  const roleCounts = record(roles.role_counts);
  const placements = record(roles.placements);
  const reasons = record(roles.unprojected_reasons);
  const parameterCount = roles.parameter_count;
  const valid = ['observed', 'partial', 'not_observed'].includes(roles.state) &&
    roles.raw_names_included === false &&
    roles.finding_authority === false &&
    roles.role_is_heuristic_not_semantic_proof === true &&
    Number.isSafeInteger(parameterCount) && parameterCount >= 0 &&
    list(roles.roles).every(role => PARAMETER_ROLES.includes(role)) &&
    Object.keys(roleCounts).every(role => PARAMETER_ROLES.includes(role)) &&
    Object.values(roleCounts).every(count => Number.isSafeInteger(count) && count > 0) &&
    Object.keys(placements).every(key => PARAMETER_PLACEMENTS.includes(key)) &&
    Object.values(placements).every(count => Number.isSafeInteger(count) && count > 0) &&
    Object.keys(reasons).every(key => /^[a-z][a-z0-9_]{0,63}$/.test(key));
  if (!valid) {
    return ['- 参数角色：任务内投影不完整或无效；未据此判断任何参数。'];
  }
  const LABELS = { identifier: '标识符', query_term: '检索词', submit_control: '提交控件',
    anti_csrf: '防 CSRF', destination: '跳转目标', account_identifier: '账户标识',
    hidden_field: '隐藏字段', named_field: '普通命名字段' };
  if (roles.state === 'not_observed') {
    const why = Object.keys(reasons).sort();
    const detail = why.length ? `（${why.join('、')}）` : '';
    return [`- 参数角色：未观测到可投影的参数名${detail}；这不等于该请求没有参数。`];
  }
  const parts = list(roles.roles).map(role => `${LABELS[role] || role} × ${roleCounts[role]}`);
  const placement = Object.entries(placements).map(([key, count]) => `${key} × ${count}`).join('、');
  const lines = [
    `- 参数角色：${parts.join(' · ')}（共 ${parameterCount} 个参数；位置 ${placement}）`,
    '- 角色由参数名的形状推断，不读取模板或处理逻辑，也不代表参数值可控；不是漏洞结论。'
  ];
  if (roles.state === 'partial') {
    lines.push(`- 其中 ${roles.unprojected_observation_count} 条观测无法投影参数名（${Object.keys(reasons).sort().join('、')}）；缺失不等于没有参数。`);
  }
  return lines;
}

function activeProbeSummaryLines(report, taskId) {
  const rows = list(report.active_probe_summaries)
    .filter(row => row?.task_id === taskId);
  if (!rows.length) return [];
  if (rows.length > 1) {
    const firstProfile = rows[0]?.fixture_profile ?? 'active_probe_sql_get_v1';
    const fixtureLane = firstProfile === 'active_probe_sql_get_v1' ? 'SQL GET' :
      firstProfile === 'active_probe_sql_post_v1' ? 'SQL POST' : null;
    const lines = ['', `## 有界黑盒探测 · 隔离 ${fixtureLane || 'SQL'} 夹具`];
    if (!fixtureLane || !activeProbeSummarySequenceValid(report, taskId, rows)) {
      lines.push('- 多轮摘要缺少完整的同任务反馈与 fresh-preflight 关联；未展示轮次结论。');
      return lines;
    }
    const roundBlocks = rows.map((summary, index) => activeProbeSummaryLines({
      ...report, active_probe_summaries: [summary]
    }, taskId));
    if (roundBlocks.some(block => block.some(line => line.includes('任务内摘要不完整或证据关联无效')))) {
      lines.push('- 至少一轮摘要缺少必要类型或证据绑定；未展示轮次结论。');
      return lines;
    }
    for (const [index, block] of roundBlocks.entries()) {
      const title = block.find(line => line.startsWith('- 夹具评估状态：')) || '- 夹具评估状态：回执不完整';
      lines.push('', `### 第 ${index + 1} 轮`, title, ...block.slice(3));
    }
    return lines;
  }
  const summary = record(rows.at(-1));
  const counts = record(summary?.counts);
  const countKeys = ['routes','planned','sent','blocked','adapter_required','candidate',
    'clean','abstain','confirmed_positive'];
  const evidence = list(summary?.evidence_sha256);
  const actionIds = list(summary?.action_ids);
  const promotion = record(summary?.promotion);
  const status = summary?.evaluation_status;
  const fixtureProfile = summary?.fixture_profile ?? 'active_probe_sql_get_v1';
  const fixtureLane = fixtureProfile === 'active_probe_sql_get_v1' ? 'SQL GET' :
    fixtureProfile === 'active_probe_sql_post_v1' ? 'SQL POST' : null;
  const statusMatchesCounts = (status === 'evaluator_confirmed_positive' &&
      number(counts?.confirmed_positive) > 0) ||
    (status === 'matched_negative' && number(counts?.confirmed_positive) === 0 &&
      number(counts?.candidate) === 0) ||
    (status === 'candidate_only' && number(counts?.confirmed_positive) === 0 &&
      number(counts?.candidate) > 0);
  const typedEvidence = record(summary?.typed_effect_evidence);
  const typedEvidenceContractValid = summary?.schema_version === 'bba-task-active-probe-summary-v1'
    ? !Object.hasOwn(summary, 'typed_effect_evidence')
    : summary?.schema_version === 'bba-task-active-probe-summary-v2' &&
      (status !== 'evaluator_confirmed_positive'
        ? summary.typed_effect_evidence === null
        : (() => {
          const rowKeys = ['candidate','reference','replay','negative'];
          const checkKeys = ['candidate_exceeds_reference','replay_stable',
            'matched_reference_clean','matched_negative_clean','fresh_reset',
            'task_browser_receipts_complete'];
          const roleKeys = ['reset','reference','candidate','replay','negative'];
          const hasExactKeys = (value, keys) => value && typeof value === 'object' && !Array.isArray(value) &&
            Object.keys(value).length === keys.length &&
            keys.every(key => Object.hasOwn(value, key));
          const rows = typedEvidence?.row_counts;
          const checks = typedEvidence?.checks;
          const roles = typedEvidence?.role_receipts;
          const evidenceByAction = new Map(actionIds.map((id,index) => [id,evidence[index]]));
          return typedEvidence?.schema_version === 'bba-sql-row-count-evidence-v1' &&
            typedEvidence?.oracle_name === 'codex_vuln_lab_sql_injection_v3' &&
            typedEvidence?.decision === 'confirmed_positive' &&
            hasExactKeys(typedEvidence, ['schema_version','oracle_name','decision',
              'row_counts','checks','role_receipts']) &&
            hasExactKeys(rows, rowKeys) && rowKeys.every(key => Number.isSafeInteger(rows[key]) && rows[key] >= 0) &&
            rows.candidate > rows.reference && rows.replay === rows.candidate &&
            rows.negative <= rows.reference && hasExactKeys(checks, checkKeys) &&
            checkKeys.every(key => checks[key] === true) && hasExactKeys(roles, roleKeys) &&
            roleKeys.every(role => {
              const ref = roles[role];
              return hasExactKeys(ref, ['action_id','evidence_sha256']) &&
                typeof ref.action_id === 'string' && UUID.test(ref.action_id) &&
                SHA256.test(ref.evidence_sha256 || '') &&
                evidenceByAction.get(ref.action_id) === ref.evidence_sha256;
            });
        })());
  const valid = summary?.kind === 'active_probe_summary' &&
    ['bba-task-active-probe-summary-v1','bba-task-active-probe-summary-v2']
      .includes(summary?.schema_version) && typedEvidenceContractValid &&
    summary?.scanner_schema_version === 'sift-lab-active-scan-v1' &&
    summary?.finding_status === 'not_evaluated' && summary?.accuracy_evaluated === false &&
    summary?.model_detection_claim === false && summary?.raw_requests_persisted === false &&
    summary?.raw_responses_persisted === false && summary?.reset_verified === true &&
    fixtureLane !== null &&
    SHA256.test(summary?.scanner_evidence_sha256 || '') &&
    SHA256.test(summary?.target_identity_sha256 || '') &&
    SHA256.test(summary?.plan_receipt_sha256 || '') &&
    SHA256.test(summary?.preflight_sha256 || '') &&
    typeof summary?.session_id === 'string' && summary.session_id.length > 0 &&
    counts && Object.keys(counts).length === countKeys.length &&
    countKeys.every(key => Object.hasOwn(counts, key) && Number.isSafeInteger(counts[key]) && counts[key] >= 0) &&
    counts.routes <= 8 && counts.planned <= 8 && counts.sent <= 8 &&
    counts.confirmed_positive <= counts.sent && statusMatchesCounts &&
    promotion && promotion.training === false && promotion.memory === false &&
    promotion.payload_catalog === false && promotion.vulnerability_claim === false &&
    actionIds.length > 0 && actionIds.length <= 200 &&
    actionIds.every(value => typeof value === 'string' && UUID.test(value)) &&
    new Set(actionIds).size === actionIds.length && evidence.length === actionIds.length &&
    evidence.every(value => typeof value === 'string' && SHA256.test(value)) &&
    new Set(evidence).size === evidence.length;
  const lines = ['', `## 有界黑盒探测 · 隔离 ${fixtureLane || 'SQL'} 夹具`];
  if (!valid) {
    lines.push('- 任务内摘要不完整或证据关联无效；未展示探测结果，也未据此判断漏洞。');
    return lines;
  }
  const statusLabels = {
    evaluator_confirmed_positive: '隔离夹具 typed 正向效果已确认',
    matched_negative: '本轮未观察到夹具正向效果',
    candidate_only: '仅观察到候选差异，正负对照未确认',
  };
  lines.push(`- 夹具评估状态：${statusLabels[status]}`);
  lines.push(`- 路由 ${counts.routes} · 计划 ${counts.planned} · 已发送 ${counts.sent} · 候选 ${counts.candidate} · 阴性对照 ${counts.clean} · 请求补充信息 ${counts.abstain} · evaluator 正向 ${counts.confirmed_positive}`);
  // Parameter roles live in their own `## 参数定位` section so a task that only browsed
  // (no probe) still reports them; printing them here too would duplicate the same fact.
  if (typedEvidence) {
    const rows = typedEvidence.row_counts;
    lines.push(`- SQL 结果行数：参考 ${rows.reference} → 候选 ${rows.candidate} → 重放 ${rows.replay}；匹配阴性 ${rows.negative}；fresh reset、匹配对照与 Chromium 角色回执均通过。`);
    for (const [role,label] of [['reference','参考'],['candidate','候选'],['replay','重放'],['negative','匹配阴性'],['reset','fresh reset']]) {
      const ref = typedEvidence.role_receipts[role];
      lines.push(`  - ${label}：action \`${ref.action_id}\` → evidence SHA-256 \`${ref.evidence_sha256}\``);
    }
  }
  lines.push(`- 同任务 Chromium 动作回执：${actionIds.length} 个；fresh reset：已记录；原始请求/响应：未保存。`);
  lines.push('- 该项仅说明授权隔离夹具中的效果；不是生产网站漏洞结论，模型检出准确率未评估，训练/记忆/payload catalog/漏洞声明均未晋级。');
  lines.push(`- scanner report SHA-256：\`${summary.scanner_evidence_sha256}\``);
  lines.push(`- 计划 SHA-256：\`${summary.plan_receipt_sha256}\`；preflight SHA-256：\`${summary.preflight_sha256}\``);
  if (!typedEvidence) lines.push(...linesForHashes('关联 Chromium 动作回执 SHA-256', evidence));
  return lines;
}

function matchedControlLines(verdict) {
  const labels = {
    candidate: '候选正例', reference: '参考正例', negative: '匹配阴性', ASK: 'ASK（不发送）'
  };
  const lines = [
    '## 同任务复放路径',
    `- fresh reset：${verdict.fresh_reset === true ? '通过' : '未通过'}`,
    `- typed effect：${markdown(verdict.effect_type, 64)}`
  ];
  for (const lane of LANES) {
    const status = markdown(verdict.case_statuses[lane], 40);
    const hashes = verdict.case_evidence_sha256[lane];
    const actions = verdict.case_action_ids[lane];
    lines.push(`- ${labels[lane]}：${status}；${actions.length} 个已绑定动作`);
    for (let index = 0; index < actions.length; index++) {
      lines.push(`  - action \`${actions[index]}\` → evidence SHA-256 \`${hashes[index]}\``);
    }
  }
  lines.push('- 该复放仅确认授权隔离靶场中的 typed effect；不代表模型检出准确率或任意网站漏洞。');
  return lines;
}

function sourceDigestBound(analysisEvidence, flow) {
  const source = record(record(analysisEvidence)?.source);
  const captures = list(source?.captures).slice(-20);
  return captures.some(captureValue => {
    const capture = record(captureValue);
    return capture && capture.capture_id === flow.capture_id &&
      list(capture.scripts).slice(0, 32).some(scriptValue => {
        const script = record(scriptValue);
        return script && script.source_sha256 === flow.source_sha256 &&
          safePathShape(script.path_shape) === safePathShape(flow.script_path_shape);
      });
  });
}

function structuredAssessmentLines(value, { reportable = false, analysisEvidence = null } = {}) {
  const assessment = record(value);
  if (!assessment || assessment.schema !== 'bba-structured-effect-assessment-v1') return [];
  const statusLabels = new Map([
    ['not_evaluated', '未评估'], ['unsupported_effect_type', '效果类型不支持'],
    ['typed_effect_confirmed', '隔离靶场 typed effect 已确认'], ['candidate', '候选'],
    ['matched_negative', '匹配阴性'], ['incomplete', '不完整']
  ]);
  const locationLabels = new Map([
    ['static_dataflow_candidate_correlated', '源码摘要一致；存在局部静态数据到 DOM 写入候选路径'],
    ['static_surface_correlated_not_dataflow_proven', '源码摘要一致；仅定位静态语法面，未证明数据流'],
    ['source_correlated_no_supported_sink', '源码摘要一致；未找到对应语法面'],
    ['not_correlated_to_oracle_source', '未与 oracle 执行源码摘要关联']
  ]);
  const suiteAccepted = assessment.status === 'typed_effect_confirmed' && reportable;
  const status = statusLabels.get(suiteAccepted ? assessment.status
    : assessment.status === 'typed_effect_confirmed' ? 'incomplete' : assessment.status) || '未知';
  const severity = record(assessment.severity) || {};
  const location = record(assessment.affected_location) || {};
  const impact = record(assessment.impact) || {};
  const rootCause = record(assessment.root_cause) || {};
  const remediation = record(assessment.remediation) || {};
  const reproduction = record(assessment.reproduction) || {};
  const lines = [
    '## 结构化效果评估',
    `- 评估状态：${status}`,
    `- 效果类型：${markdown(assessment.title || '未提供', 100)}`,
    '- 产品漏洞确认：否；模型准确率：未评估。',
    `- 严重性：${severity.status === 'not_assessed' ? '未评估' : '未知'}`,
    `- 位置证据：${locationLabels.get(location.status) || '未提供'}`
  ];
  for (const value of list(location.candidates).slice(0, 12)) {
    const row = record(value);
    if (!row || !Number.isSafeInteger(row.line) || row.line < 1 ||
        !Number.isSafeInteger(row.column) || row.column < 1 ||
        typeof row.source_sha256 !== 'string' || !SHA256.test(row.source_sha256)) continue;
    const path = safePathShape(row.script_path_shape);
    lines.push(`  - ${code(markdown(path, 160))}:${row.line}:${row.column} · ${markdown(row.surface, 64)} · 源码 SHA-256 ${code(row.source_sha256)}`);
  }
  const sourceLabels = new Map([
    ['url_location', 'URL/页面输入'], ['dom_input_value', 'DOM 表单输入'],
    ['http_response_json', 'HTTP JSON 响应'], ['http_response_text', 'HTTP 文本响应']
  ]);
  const sinkLabels = new Map([['dom_markup_write', 'DOM 标记写入']]);
  let hasHttpResponseCandidate = false;
  if (location.dataflow_proof === 'static_candidate_path_only') {
    for (const flowValue of list(location.dataflow_candidates).slice(0, 16)) {
      const flow = record(flowValue);
      if (!flow || !['static_same_script_same_function_candidate',
          'static_same_script_resolved_call_candidate'].includes(flow.relationship) ||
          !sourceLabels.has(flow.source_category) || !sinkLabels.has(flow.sink_category) ||
          !Number.isSafeInteger(flow.source_line) || flow.source_line < 1 ||
          !Number.isSafeInteger(flow.source_column) || flow.source_column < 1 ||
          !Number.isSafeInteger(flow.sink_line) || flow.sink_line < 1 ||
          !Number.isSafeInteger(flow.sink_column) || flow.sink_column < 1 ||
          !['expression_dependency', 'reaching_definition', 'resolved_call_parameter'].includes(flow.relation) ||
          !Number.isSafeInteger(flow.reaching_definition_hops) || flow.reaching_definition_hops < 0 ||
          flow.reaching_definition_hops > 32 || !SANITIZATION_VOCABULARY.has(flow.sanitization) ||
          flow.control_flow !== 'not_evaluated' || typeof flow.source_sha256 !== 'string' ||
          !SHA256.test(flow.source_sha256) || !sourceDigestBound(analysisEvidence, flow)) continue;
      const path = safePathShape(flow.script_path_shape);
      if (flow.source_category === 'http_response_json' || flow.source_category === 'http_response_text') {
        hasHttpResponseCandidate = true;
      }
      const relation = flow.relation === 'resolved_call_parameter'
        ? `已解析函数实参/形参候选 ${flow.reaching_definition_hops} 跳`
        : flow.relation === 'reaching_definition'
          ? `到达定义候选 ${flow.reaching_definition_hops} 跳` : '表达式依赖候选';
      lines.push(`  - 静态 source→sink 候选（非漏洞结论）：${sourceLabels.get(flow.source_category)} → ${sinkLabels.get(flow.sink_category)}；` +
        `${code(markdown(path, 160))}:${flow.source_line}:${flow.source_column} → ${flow.sink_line}:${flow.sink_column}；` +
        `${relation}；净化与控制流未评估；源码 SHA-256 ${code(flow.source_sha256)}。`);
    }
  }
  const staticSinkLabels = new Map([
    ['dom_markup_write', 'DOM 标记写入'],
    ['prototype_member_write', '原型成员写入'],
    ['prototype_set_operation', 'setPrototypeOf 操作'],
  ]);
  for (const flowValue of list(assessment.static_source_candidates).slice(0, 16)) {
    const flow = record(flowValue);
    if (!flow || flow.status !== 'static_candidate_only' ||
        flow.runtime_effect !== 'not_evaluated' || flow.finding_claim !== false ||
        !['static_same_script_same_function_candidate',
          'static_same_script_resolved_call_candidate'].includes(flow.relationship) ||
        !sourceLabels.has(flow.source_category) || !staticSinkLabels.has(flow.sink_category) ||
        !Number.isSafeInteger(flow.source_line) || flow.source_line < 1 ||
        !Number.isSafeInteger(flow.source_column) || flow.source_column < 1 ||
        !Number.isSafeInteger(flow.sink_line) || flow.sink_line < 1 ||
        !Number.isSafeInteger(flow.sink_column) || flow.sink_column < 1 ||
        !['expression_dependency', 'reaching_definition', 'resolved_call_parameter'].includes(flow.relation) ||
        !Number.isSafeInteger(flow.reaching_definition_hops) || flow.reaching_definition_hops < 0 ||
        flow.reaching_definition_hops > 32 || !SANITIZATION_VOCABULARY.has(flow.sanitization) ||
        flow.control_flow !== 'not_evaluated' || typeof flow.source_sha256 !== 'string' ||
        !SHA256.test(flow.source_sha256) || !sourceDigestBound(analysisEvidence, flow)) continue;
    const path = safePathShape(flow.script_path_shape);
    const relation = flow.relation === 'resolved_call_parameter'
      ? `已解析函数实参/形参候选 ${flow.reaching_definition_hops} 跳`
      : flow.relation === 'reaching_definition'
        ? `到达定义候选 ${flow.reaching_definition_hops} 跳` : '表达式依赖候选';
    lines.push(`  - 静态源码路径候选（非漏洞结论，运行时效果未评估）：${sourceLabels.get(flow.source_category)} → ${staticSinkLabels.get(flow.sink_category)}；` +
      `${code(markdown(path, 160))}:${flow.source_line}:${flow.source_column} → ${flow.sink_line}:${flow.sink_column}；` +
      `${relation}；输入可控性、净化与控制流未评估；源码 SHA-256 ${code(flow.source_sha256)}。`);
  }
  lines.push(`- 影响：${markdown(suiteAccepted ? (impact.summary || '未评估')
    : assessment.status === 'typed_effect_confirmed' ? '报告侧未接受同任务 suite 合同；本报告不确认 typed effect。'
      : (impact.summary || '未评估'), 260)}`);
  lines.push(`- 根因：${markdown(rootCause.summary || '未建立', 260)}`);
  lines.push(`- 修复建议：${markdown(remediation.summary || '未评估', 260)}`);
  lines.push(`- 复现状态：${suiteAccepted && reproduction.status === 'matched_suite_passed' ? '同任务正负对照通过' : '未完成/未接受同任务匹配复放'}；fresh reset ${suiteAccepted && reproduction.fresh_reset === true ? '通过' : '未证明'}。`);
  lines.push(location.dataflow_proof === 'static_candidate_path_only'
    ? (hasHttpResponseCandidate
      ? '- 静态路径候选仅用于定位；HTTP 响应是否来自用户可控输入、净化与运行时因果仍未证明。'
      : '- 静态路径候选仅用于定位；不证明输入可控、净化失效、运行时因果或生产漏洞。')
    : '- typed effect、业务影响、源到汇数据流和漏洞严重性分开评估；当前只确认已有证据能够支持的部分。');
  if (list(assessment.static_source_candidates).some(value => {
      const row = record(value);
      return row && ['prototype_member_write', 'prototype_set_operation'].includes(row.sink_category) &&
        row.status === 'static_candidate_only' && row.runtime_effect === 'not_evaluated';
    })) {
    lines.push('- 原型修改语法线索不证明运行时原型发生变化、输入可控或漏洞可利用；须由对应 task-bound adapter 与独立 typed oracle 另行验证。');
  }
  return lines;
}

function sessionImportLines(value) {
  const session = record(value);
  if (!session) return ['', '## 登录态', '- 未记录登录态投影；不得假设任务已登录或已确认匿名。'];
  const states = ['not_observed', 'observed_unauthenticated', 'observed_authenticated'];
  const modes = ['in_app_login', 'cookie_jar', 'browser_profile'];
  const roles = ['anonymous', 'authenticated', 'privileged', 'unknown'];
  const modeLabel = new Map([['in_app_login', '在任务内登录'], ['cookie_jar', '粘贴 cookie 列表'],
    ['browser_profile', '导入本机浏览器配置']]);
  const roleLabel = new Map([['anonymous', '匿名'], ['authenticated', '已登录'],
    ['privileged', '可能具备较高权限（命名启发式）'], ['unknown', '未知']]);
  const bucket = new Map([['zero', '0 个'], ['one', '1 个'], ['few', '少量（≤10）'],
    ['many', '较多（>10）']]);
  const state = session.state;
  const mode = session.mode;
  const role = session.session_role_class;
  const count = session.imported_cookie_count;
  const valid = states.includes(state) &&
    (mode === null || modes.includes(mode)) &&
    (role === null || roles.includes(role)) &&
    (count === null || Number.isSafeInteger(count)) &&
    (state === 'not_observed'
      ? mode === null && role === null && count === null
      : typeof mode === 'string' && typeof role === 'string' && Number.isSafeInteger(count));
  if (!valid) {
    return ['', '## 登录态', '- 登录态投影不完整或字段不一致；未据此描述会话状态。'];
  }
  const lines = ['', '## 登录态'];
  if (state === 'not_observed') {
    lines.push('- 未导入登录态：模型看到的会话轴为 `not_observed`（未观测，**不等于**已验证匿名）。');
  } else if (state === 'observed_unauthenticated') {
    lines.push(`- 已导入登录态（${markdown(modeLabel.get(mode) || mode)}）：该任务 origin 没有可用 cookie，`
      + `会话轴为 \`observed\` 且判定为${markdown(roleLabel.get(role) || role)}。`);
  } else {
    const cookieBucket = bucket.get(session.cookie_count_bucket);
    lines.push(`- 已导入登录态（${markdown(modeLabel.get(mode) || mode)}）：判定为`
      + `${markdown(roleLabel.get(role) || role)}；写入 cookie ${count} 个`
      + `${cookieBucket ? `（${cookieBucket}）` : ''}；范围 `
      + `${markdown(session.auth_scope_class === 'single_origin' ? '单 origin' : session.auth_scope_class === 'multi_origin' ? '跨多个域' : '未知')}。`);
  }
  // The basis is named because it is the weakest link in the claim.
  lines.push(`- 分类依据：${markdown(session.classification_basis === 'cookie_name_shape_heuristic_v1'
    ? 'cookie 命名的启发式形状（不是权限证明）' : '未提供')}`);
  lines.push('- 模型上下文：会话轴已进入抽象 token 输入；cookie 名称、值与路径均未进入上下文、本报告或日志。');
  lines.push(`- 边界：${markdown(session.claim_boundary || '登录态只改变可观测量，不构成漏洞证据。')}`);
  return lines;
}

function locatorEvidenceLines(evidence) {
  // A pointer, not a proof: it says which signed receipts the localisation rests on so a
  // reader can find them in the report's own lists.  Anything inconsistent is stated as
  // invalid instead of rendered as if it were verified.
  const row = record(evidence);
  if (!row) return [];
  const sources = row.signed_sources;
  const probes = row.probe_actions;
  const replays = row.replay_observations;
  const prefixes = list(row.evidence_sha256_prefixes);
  const prefixChars = row.prefix_chars;
  const valid = Number.isSafeInteger(sources) && sources > 0 &&
    Number.isSafeInteger(probes) && probes >= 0 &&
    Number.isSafeInteger(replays) && replays >= 0 &&
    probes + replays === sources &&
    Number.isSafeInteger(prefixChars) && prefixChars >= 8 && prefixChars <= 16 &&
    prefixes.every(value => typeof value === 'string' &&
      new RegExp(`^[a-f0-9]{${prefixChars}}$`).test(value)) &&
    new Set(prefixes).size === prefixes.length &&
    row.finding_authority === false;
  if (!valid) return ['- 定位证据：来源计数不完整或无效；未据此展示定位来源。'];
  const where = [];
  if (probes) where.push(`探测动作 ${probes}`);
  if (replays) where.push(`手动重放观测 ${replays}`);
  const pointer = prefixes.length
    ? `；证据 SHA-256 前缀 ${prefixes.map(value => `\`${value}…\``).join('、')}`
    : '；探测动作的证据摘要未记录，仅按观测计数';
  return [`- 定位证据：${sources} 条已签名来源（${where.join('、')}）${pointer}`];
}

function parameterLocalizationLines(value, injectionSurfaces) {
  // Parameter roles used to appear only inside the bounded-probe section, so a task where
  // the user simply logged in and browsed reported nothing about parameters at all.  This
  // is the mainline question ("which parameter"), so it gets its own section -- but only
  // when something was actually projected: "not recorded" is not "no parameters", and an
  // empty section would read as a clean result.
  const projection = record(value);
  if (!projection) return [];
  const summary = parameterRoleLines(projection);
  if (!summary.length) return [];
  // A report is an audit artefact, so "not recorded" is stated rather than omitted: a
  // missing line invites the reader to conclude the request carried no parameters at all.
  // (The panel card takes the opposite decision -- there, an empty card would read as a
  // clean result, so it simply does not appear.)
  const basis = projection.state === 'not_observed'
    ? ['- 定位依据：本任务没有任何已绑定观测可用于推断参数名。']
    : ['- 定位依据：已签名并绑定到本任务的观测（探测摘要绑定的动作，或用户显式确认的手动重放）。'];
  return ['', '## 参数定位', ...summary, ...basis, ...injectionSurfaceLines(injectionSurfaces),
    ...locatorEvidenceLines(projection.locator_evidence),
    '- 边界：参数类只是定位线索，不构成发送许可，也不代表该参数值得主动探测。'];
}

function injectionSurfaceLines(value) {
  // The second half of "where is this reachable" is a *static page review* fact: which
  // sink families the delivered page scripts write into.  It is deliberately not merged
  // into the parameter rows above -- doing so would assert a parameter→sink dataflow that
  // nothing measured.  Both the input guard and the wording keep the two apart.
  const surfaces = record(value);
  if (!surfaces || surfaces.linkage_to_parameters !== 'not_established' ||
      surfaces.runtime_effect !== 'not_evaluated' || surfaces.finding_authority !== false ||
      surfaces.raw_source_included !== false) {
    return surfaces ? ['- 注入面：投影不符合契约或越界声明，未据此展示。'] : [];
  }
  const labels = new Map([
    ['dom_markup_write', 'DOM 标记写入'],
    ['prototype_member_write', '原型成员写入'],
    ['prototype_set_operation', 'setPrototypeOf 操作'],
  ]);
  const counts = record(surfaces.surface_counts);
  if (surfaces.state === 'not_observed' || !counts) {
    return ['- 注入面：本任务的页面源码评审未记录到可命名的写入面；这不等于页面没有写入点。'];
  }
  const rows = [];
  for (const [surface, count] of Object.entries(counts)) {
    if (!labels.has(surface) || !Number.isSafeInteger(count) || count < 1) {
      return ['- 注入面：投影不符合契约，未据此展示。'];
    }
    rows.push(`${labels.get(surface)} ×${count}`);
  }
  if (!rows.length) return ['- 注入面：投影不符合契约，未据此展示。'];
  return [`- 注入面（静态源码评审，效果未评估）：${rows.join('；')}；` +
    '与上面的参数类来自不同证据源，两者之间未建立数据流关联。'];
}

function buildTaskReportMarkdown(task, report, generatedAt = new Date()) {
  const origin = validateSnapshot(task, report);
  const verdict = record(report.verdict) || {};
  const result = conclusion(task, report);
  const candidates = list(report.browser_candidate_receipts).filter(row => record(row)?.task_id === task.id);
  const candidateFailures = list(report.browser_candidate_failures).filter(row => record(row)?.task_id === task.id);
  const modelReceipts = list(report.model_receipts);
  const HEAD_ROLE_LABELS = { whitebox_logic_pair: '白盒逻辑对（CFG/DFG/guard/业务合同）',
    page_observation: '页面/HTTP 观测', value_selection: '取值选择' };
  const modelHeadRole = row => row?.head_role || (String(row?.model_id || '').startsWith('pg588')
    ? 'whitebox_logic_pair' : row?.slot === 'B' ? 'value_selection' : 'page_observation');
  const modelHeadRoles = modelReceipts.map(row => `${row?.slot || '?'}=${HEAD_ROLE_LABELS[modelHeadRole(row)] || modelHeadRole(row)}`
    + `（${row?.model_id || 'unknown'}，forward ${row?.forward_count ?? 0}）`);
  const chatRows = list(report.deepseek_chat_receipts).filter(row => row?.task_id === task.id);
  const plans = list(report.deepseek_agent_plan_receipts).filter(row => row?.task_id === task.id);
  const noObservationPlans = plans.filter(row =>
    row?.plan_resolution === 'static_flow_no_available_observation').length;
  const tools = list(report.deepseek_agent_tool_receipts).filter(row => row?.task_id === task.id);
  const toolFailures = list(report.deepseek_agent_tool_failures).filter(row => row?.task_id === task.id);
  const abstractPlans = list(report.abstract_plan_receipts).filter(row => row?.task_id === task.id);
  const feedbackPlans = list(report.abstract_feedback_plan_receipts).filter(row => row?.task_id === task.id);
  const persistedPlanEnvelopes = persistedPlanEnvelopeCount(report.abstract_plan_receipt_envelopes, task.id) +
    persistedPlanEnvelopeCount(report.abstract_feedback_plan_receipt_envelopes, task.id);
  const feedbackFailures = list(report.abstract_feedback_plan_failures).filter(row => row?.task_id === task.id);
  const feedbackLines = abstractFeedbackLines(report, task.id);
  const deepseekFailures = deepseekFailureLines(report, task.id);
  const toolCounts = ['analyze_current_page', 'inspect_http_history', 'navigate_safe_link', 'run_authorized_preflight'].map(name => {
    const completed = tools.filter(row => row?.tool_name === name).length;
    const failed = toolFailures.filter(row => row?.tool_name === name).length;
    return `- ${markdown(name)}：完成 ${completed}，失败 ${failed}`;
  });
  const reportable = result.status === 'confirmed_positive';
  const hashes = reportable
    ? verdict.evidence_sha256
    : list(report.oracle_observations).flatMap(row => list(row?.evidence_sha256));
  const uniqueHashes = [...new Set(hashes.filter(hash => typeof hash === 'string' && SHA256.test(hash)))];
  const aPreflights = candidates.map(row => row?.model_a_preflight).filter(validModelAPreflight);
  const validatedCandidateForwards = verifiedTaskCandidateForwardTotal(task.id, report, candidates, candidateFailures);
  const generated = generatedAt instanceof Date && Number.isFinite(generatedAt.getTime())
    ? generatedAt.toISOString() : new Date().toISOString();
  const verdictEffect = validEffectType(verdict.effect_type) ? verdict.effect_type : '未提供';
  const executionPurpose = ['not_started', 'disposable_evaluator_only'].includes(report.execution_purpose)
    ? report.execution_purpose : '未提供';
  const reportStatus = typeof task.status === 'string' ? task.status : '未知';
  const sections = [
    '# BlackboxAnalyze 任务证据报告',
    '',
    `生成时间（UTC）：${generated}`,
    '',
    '## 任务',
    `- Task ID：\`${task.id}\``,
    `- 任务模式：${task.lane_mode==='source_only'?'仅源码':task.lane_mode==='website_only'?'仅网页':task.lane_mode==='joined'?'源码+网页':'兼容任务（源码+网页）'}`,
    `- 目标 origin：${origin===null?'无网站目标':markdown(origin)}`,
    `- 状态：${markdown(reportStatus)}`,
    `- Revision：${task.revision}`,
    `- 执行用途：${markdown(executionPurpose)}`,
    ...sessionImportLines(report.session_import),
    ...parameterLocalizationLines(report.parameter_roles, report.injection_surfaces),
    '',
    '## 结论',
    `- 状态：**${result.status}**`,
    `- 说明：${result.text}`,
    `- 适用范围：${result.scope}`,
    `- typed effect：${markdown(verdictEffect)}`,
    '- 模型漏洞检出准确率：**未评估**',
    '',
    '## 模型与 Agent 回执摘要',
    `- 服务端检测模型回执（不含网页候选）：A forward ${sum(modelReceipts, row => row?.slot === 'A' ? row?.forward_count : 0)}；B forward ${sum(modelReceipts, row => row?.slot === 'B' ? row?.forward_count : 0)}；总回执 ${modelReceipts.length}`,
    `- 模型头角色：${modelHeadRoles.length ? modelHeadRoles.join('；') : '无'}（仅表示该头已加载并前向，不表示准确率）`,
    `- 网页候选完成回执：${candidates.length}；同任务页面捕获绑定且可核验的 Model B forward：${validatedCandidateForwards}`,
    `- 网页候选失败回执：${candidateFailures.length}；页面详情只展示白名单失败类别。`,
    `- Model A 输入预检记录：${aPreflights.length}；预检 forward 总数：${sum(aPreflights, row => row?.forward_count)}`,
    `- DeepSeek 任务对话回执：${chatRows.length}；计划回执：${plans.length}；工具完成回执：${tools.length}；工具失败回执：${toolFailures.length}`,
    `- 无可用安全观测时的确定性答复：${noObservationPlans}`,
    `- 抽象页面计划回执：${abstractPlans.length}；探针后反馈重规划：${feedbackPlans.length}；重规划失败：${feedbackFailures.length}`,
    `- 抽象计划签名封套：${persistedPlanEnvelopes}；签名仅在写入时的运行进程内校验，不支持脱离进程离线重验。`,
    ...toolCounts,
    ...(deepseekFailures.length ? ['', '### DeepSeek 未完成记录', ...deepseekFailures] : []),
    ...(feedbackLines.length ? ['', ...feedbackLines] : []),
    '- forward、候选分数和 Agent 回执均不单独构成漏洞证据。',
    '',
    ...analysisEvidenceLines(report.analysis_evidence, task.id, candidates, candidateFailures, task.revision),
    ...activeProbeSummaryLines(report, task.id),
    '',
    '## 独立验证与证据',
    `- 报告 verdict：${markdown(typeof verdict.status === 'string' ? verdict.status : 'not_evaluated')}`,
    `- same-task matched-control suite：${reportable ? '通过' : '未通过或未提供'}`,
    reportable ? `- matched negative violation count：${verdict.matched_negative_violation_count}` : '- matched negative violation count：未确认',
    ...(reportable
      ? linesForHashes('同任务 suite evidence SHA-256', uniqueHashes)
      : linesForHashes('已记录的 oracle evidence SHA-256', uniqueHashes)),
    ...(reportable ? ['', ...matchedControlLines(verdict)] : []),
    '',
    ...structuredAssessmentLines(report.structured_effect_assessment, {
      reportable, analysisEvidence: report.analysis_evidence
    }),
    '',
    '## 报告范围说明',
    '- 本文件导出任务元数据、回执计数、脱敏静态语法位置、HTTP 元数据与 Chromium 拦截动作/路径形状、独立 oracle 状态和证据哈希；不含聊天正文、网页源码、查询值、HTTP 请求/响应正文、Cookie、凭据或原始探针内容。',
    '- 结构化效果评估把 typed effect、源码位置候选、影响状态、根因状态和修复建议分开呈现；源码摘要关联不等于 source-to-sink 数据流证明。',
    '- 隔离靶场的 confirmed_positive 只确认该评估中的 typed effect，不是生产网站漏洞、严重性或模型准确率结论。',
    '- 真实目标的完整漏洞/CVE 报告仍需目标侧独立 oracle、可复核的源到汇证据、业务影响与复现条件。',
    '- 只有同一持久任务中的候选、参考、阴性和 ASK lanes 均满足独立 oracle 合同，才将任务结论显示为 confirmed_positive。'
  ];
  return sections.join('\n') + '\n';
}

function htmlEscape(value) {
  return String(value)
    .replace(/&(?!(?:amp|lt|gt|quot|#39);)/gi, '&amp;')
    .replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function unescapeMarkdownPunctuation(value) {
  const slash = String.fromCharCode(92);
  const punctuation = [slash, String.fromCharCode(96), '*', '_', '{', '}', '[', ']',
    '(', ')', '#', '+', '.', '!', '|', '~', '-'];
  return punctuation.reduce((text, character) =>
    text.split(slash + character).join(character), value);
}

function inlineReportHtml(value) {
  const codeSpans = [];
  const tick = String.fromCharCode(96);
  const codePattern = new RegExp(tick + '([^' + tick + ']+)' + tick, 'g');
  const tokenized = String(value).replace(codePattern, (_match, text) => {
    const safeCode = htmlEscape(unescapeMarkdownPunctuation(text));
    const index = codeSpans.push(safeCode) - 1;
    return '\u0000BBA_CODE_' + index + '\u0000';
  });
  const html = unescapeMarkdownPunctuation(htmlEscape(tokenized)
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>'));
  return html.replace(/\u0000BBA_CODE_(\d+)\u0000/g,
    (_match, index) => '<code>' + codeSpans[Number(index)] + '</code>');
}

function markdownReportHtml(markdownText) {
  const html = [];
  let inList = false;
  const closeList = () => {
    if (inList) html.push('</ul>');
    inList = false;
  };
  for (const rawLine of String(markdownText).split(/\r?\n/)) {
    const line = rawLine.trimEnd();
    if (!line.trim()) {
      closeList();
      continue;
    }
    const heading = /^(#{1,3})\s+(.+)$/.exec(line);
    if (heading) {
      closeList();
      const tag = 'h' + heading[1].length;
      html.push('<' + tag + '>' + inlineReportHtml(heading[2]) + '</' + tag + '>');
      continue;
    }
    const item = /^(\s*)-\s+(.+)$/.exec(line);
    if (item) {
      if (!inList) {
        html.push('<ul class="report-list">');
        inList = true;
      }
      const nested = item[1].length > 0 ? ' class="nested"' : '';
      html.push('<li' + nested + '>' + inlineReportHtml(item[2]) + '</li>');
      continue;
    }
    closeList();
    html.push('<p>' + inlineReportHtml(line) + '</p>');
  }
  closeList();
  return html.join('\n');
}

function buildTaskRongjiModel(task, report, generatedAt = new Date()) {
  const origin = targetOrigin(task);
  const verdict = record(report.verdict) || {};
  const result = conclusion(task, report);
  const assessment = record(report.structured_effect_assessment);
  const hostLabel = origin || '本地源码工作区';
  const isConfirmed = result.status === 'confirmed_positive';
  const vulnDetails = [];
  if (assessment && typeof assessment.title === 'string' && assessment.title.trim()) {
    const sevStatus = String(assessment.severity?.status || '').toLowerCase();
    const severityKey = sevStatus === 'critical' ? 'critical'
      : sevStatus === 'high' ? 'high'
        : sevStatus === 'medium' ? 'medium'
          : sevStatus === 'low' ? 'low'
            : (isConfirmed ? 'high' : 'info');
    const sevLabel = severityKey === 'critical' ? '超危'
      : severityKey === 'high' ? '高危'
        : severityKey === 'medium' ? '中危'
          : severityKey === 'low' ? '低危' : '信息';
    const descParts = [];
    if (assessment.impact?.summary) descParts.push(`影响评估：${String(assessment.impact.summary)}`);
    if (assessment.root_cause?.summary) descParts.push(`根因分析：${String(assessment.root_cause.summary)}`);
    if (assessment.remediation?.summary) descParts.push(`修复建议：${String(assessment.remediation.summary)}`);
    vulnDetails.push({
      id: `BBA-${String(task.id || '').slice(0, 8).toUpperCase()}`,
      severity: sevLabel,
      severityKey,
      category: '应用与逻辑安全检测',
      name: String(assessment.title),
      cve: verdict.effect_type || '',
      count: 1,
      hosts: [hostLabel],
      descriptionLines: descParts.length ? descParts : [result.text],
    });
  } else if (isConfirmed) {
    vulnDetails.push({
      id: `BBA-${String(task.id || '').slice(0, 8).toUpperCase()}`,
      severity: '高危',
      severityKey: 'high',
      category: '独立验证确认项',
      name: verdict.effect_type || '已确认安全效应',
      cve: '',
      count: 1,
      hosts: [hostLabel],
      descriptionLines: [result.text],
    });
  }

  const hostCounts = {
    critical: vulnDetails.filter(v => v.severityKey === 'critical').length,
    high: vulnDetails.filter(v => v.severityKey === 'high').length,
    medium: vulnDetails.filter(v => v.severityKey === 'medium').length,
    low: vulnDetails.filter(v => v.severityKey === 'low').length,
    info: vulnDetails.filter(v => v.severityKey === 'info').length,
  };
  const score = computeHostRiskScore(hostCounts, 1);
  const grade = hostSecurityGrade(score);
  const hosts = [{
    ip: hostLabel,
    hostname: task.lane_mode === 'source_only' ? '源码仓库' : '',
    os: task.lane_mode === 'source_only' ? '静态源码工程' : 'Web 应用服务',
    assetValue: 1,
    ...hostCounts,
    score,
    grade,
  }];
  const overallGrade = networkSecurityGrade(hosts);
  const dt = generatedAt instanceof Date && Number.isFinite(generatedAt.getTime())
    ? generatedAt : new Date();
  const pad = n => String(n).padStart(2, '0');
  const dateStr = `${dt.getFullYear()}-${pad(dt.getMonth() + 1)}-${pad(dt.getDate())}`;
  const timeStr = `${dateStr} ${pad(dt.getHours())}:${pad(dt.getMinutes())}:${pad(dt.getSeconds())}`;

  const catMap = new Map();
  for (const v of vulnDetails) {
    if (!catMap.has(v.category)) {
      catMap.set(v.category, { name: v.category, total: 0, critical: 0, high: 0, medium: 0, low: 0, info: 0 });
    }
    const row = catMap.get(v.category);
    row.total += 1;
    row[v.severityKey] += 1;
  }

  return {
    reportTitle: '榕基漏洞扫描系统(系统扫描)报表',
    operator: '安全工程师',
    reportDate: dateStr,
    scanInfo: {
      taskName: `BBA-${String(task.id || '').slice(0, 8)} (${task.lane_mode || 'audit'})`,
      dangerLevel: overallGrade,
      target: origin === null ? '仅源码任务（无网站目标）' : origin,
      startTime: timeStr,
      endTime: timeStr,
    },
    networkStatus: {
      totalHosts: 1,
      onlineHosts: 1,
      dangerHosts: grade === '危险' ? 1 : 0,
      warnHosts: grade === '比较危险' ? 1 : 0,
      fairHosts: grade === '比较安全' ? 1 : 0,
      safeHosts: grade === '安全' ? 1 : 0,
      grade: overallGrade,
    },
    hosts,
    osDistribution: [{ name: hosts[0].os, count: 1, percent: '100.00%' }],
    weakPasswords: { system: [], application: [] },
    riskSummary: { total: vulnDetails.length, ...hostCounts },
    vulnCategories: [...catMap.values()],
    vulnDetails,
    offlineHosts: [],
    blacklistHosts: [],
    extraSections: [],
  };
}

function buildTaskReportHtml(task, report, generatedAt = new Date()) {
  const body = markdownReportHtml(buildTaskReportMarkdown(task, report, generatedAt))
    .split('\n').map(line => '      ' + line).join('\n');
  const model = buildTaskRongjiModel(task, report, generatedAt);
  return buildRongjiReportHtml(model, {
    extraTocHtml: '<li class="toc-l1"><span class="toc-dots">................</span><a href="#sec-7">7 BlackboxAnalyze 任务证据报告</a></li>',
    extraBodyHtml: `<section class="evidence-appendix" id="sec-7" aria-label="BlackboxAnalyze 任务证据报告">\n${body}\n    </section>`,
  });
}

async function loadStableTaskSnapshot(taskClient, taskId) {
  taskClient.id(taskId);
  for (let attempt = 0; attempt < 2; attempt++) {
    const before = await taskClient.get(taskId);
    if (!before || before.id !== taskId) throw new Error('任务服务返回了不匹配的任务');
    const report = await taskClient.report(taskId);
    const after = await taskClient.get(taskId);
    if (!after || after.id !== taskId || before.target_origin !== after.target_origin ||
        before.lane_mode !== after.lane_mode) {
      throw new Error('任务服务返回了不稳定的任务范围');
    }
    if (report?.task_id === taskId && report.revision === after.revision && report.task_status === after.status) {
      validateSnapshot(after, report);
      return { task: after, report };
    }
  }
  throw new Error('导出期间任务持续更新；请刷新任务后重试');
}

async function saveTaskReport({ taskClient, taskId, dialog, owner, fileSystem = fs,
                                renderPdf = null }) {
  const { task, report } = await loadStableTaskSnapshot(taskClient, taskId);
  const choice = await dialog.showSaveDialog(owner, {
    defaultPath: `blackbox-task-evidence-${task.id.slice(0, 8)}.md`,
    filters: [
      { name: 'Markdown', extensions: ['md'] },
      { name: 'PDF', extensions: ['pdf'] },
      { name: 'HTML', extensions: ['html'] }
    ]
  });
  if (choice?.canceled === true) return false;
  if (!choice || typeof choice.filePath !== 'string' || !choice.filePath) throw new Error('未选择报告保存位置');
  const extension = path.extname(choice.filePath).toLowerCase();
  let format;
  if (extension === '.md') format = 'markdown';
  else if (extension === '.pdf') format = 'pdf';
  else if (extension === '.html' || extension === '.htm') format = 'html';
  else if (!extension) {
    // filterIndex follows the `filters` order above: 0 md, 1 pdf, 2 html.
    format = choice.filterIndex === 1 ? 'pdf' : choice.filterIndex === 2 ? 'html' : 'markdown';
  } else throw new Error('报告文件需使用 .md、.pdf 或 .html 扩展名');
  const outputPath = extension ? choice.filePath
    : choice.filePath + (format === 'html' ? '.html' : format === 'pdf' ? '.pdf' : '.md');

  if (format === 'pdf') {
    // PDF is rendered from the same HTML the .html export writes, so the two can never
    // disagree about what the report says. `renderPdf` is injected by the caller because
    // only the main process can create an offscreen window and call printToPDF; this
    // module stays testable without Electron.
    if (typeof renderPdf !== 'function') throw new Error('PDF 导出不可用：当前环境没有渲染器');
    const bytes = await renderPdf(buildTaskReportHtml(task, report));
    if (!Buffer.isBuffer(bytes) || bytes.length === 0) throw new Error('PDF 渲染没有产出内容');
    await fileSystem.writeFile(outputPath, bytes);
    return true;
  }

  const content = format === 'html'
    ? buildTaskReportHtml(task, report) : buildTaskReportMarkdown(task, report);
  await fileSystem.writeFile(outputPath, content, { encoding: 'utf8' });
  return true;
}

module.exports = {
  buildTaskReportHtml, buildTaskReportMarkdown, dependencyEvidenceLines,
  loadStableTaskSnapshot, reportableMatchedSuite, saveTaskReport
};
