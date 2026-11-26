'use strict';

const AXIS_LABELS = Object.freeze({
  belief_state: '当前状态判断',
  encoding_observed: '编码链观测',
  filter_class: '过滤类别',
  filter_state: '过滤状态',
  history_action: '历史动作',
  parameter_role: '参数角色',
  response_shape_observed: '响应形状',
  step_budget: '剩余步骤预算',
  surface_context: '页面上下文',
  surface_family: '页面类型',
  surface_shape_observed: '页面结构',
  surface_syntax_observed: '脚本语法表面',
});

const ACTIONS = new Set(['ASK', 'ASSEMBLE', 'REPAIR', 'ABSTAIN']);
const ACTION_LABELS = Object.freeze({ ASK: '请求补充观测', ASSEMBLE: '构建验证方案',
  REPAIR: '调整验证方案', ABSTAIN: '暂停并弃权' });
const HYPOTHESES = new Set(['dom_markup_flow', 'request_response_shape_flow', 'property_merge_flow', 'missing_observation', 'failure_feedback']);
const PLAN_KEYS = new Set(['action', 'ask_fields', 'hypothesis_refs', 'rule_ir']);
const TASK_STATUS_LABELS = Object.freeze({
  created: '待开始', preflight: '准备检查', discovering: '探索中', analyzing: '分析中',
  validating: '验证中', reporting: '整理结果', paused: '已暂停', waiting_input: '等待补充信息',
  completed: '已完成', partial: '部分完成', failed: '失败', cancelled: '已取消',
});
const ORACLE_STATUS_LABELS = Object.freeze({
  not_evaluated: '未评估', candidate: '候选，尚未确认',
  confirmed_positive: '隔离靶场正向效果已确认', matched_negative: '匹配阴性，未确认漏洞',
  incomplete: '证据不完整', blocked: '验证受阻',
});
const DEEPSEEK_FAILURES = Object.freeze({
  deepseek_http_error: '服务返回 HTTP 错误',
  deepseek_unavailable: '服务暂不可用',
  deepseek_response_too_large: '响应超过大小限制',
  deepseek_response_invalid: '响应格式无效',
  deepseek_model_identity_mismatch: '模型身份不匹配',
  deepseek_plan_response_invalid: '计划响应格式无效',
  deepseek_plan_contract_rejected: '计划未通过合同校验',
  deepseek_plan_tool_not_allowed: '计划请求了未开放工具',
  deepseek_plan_action_not_allowed: '当前任务状态不允许该动作',
  deepseek_tool_output_rejected: '工具响应未通过校验',
});
const TASK_CHAT_UPSTREAM_FAILURES = new Set([
  'deepseek_http_error', 'deepseek_unavailable', 'deepseek_response_too_large',
  'deepseek_response_invalid', 'deepseek_model_identity_mismatch', 'deepseek_tool_output_rejected',
]);
const AGENT_STOP_LABELS = Object.freeze({
  tool_budget_exhausted: '本轮工具调用次数已用完；下一项提议没有执行。',
  repeated_tool_suppressed: 'DeepSeek 再次提议已执行的工具或链接；重复动作已阻止。',
  planner_contract_rejected_after_tools: '后续计划未通过工具合同校验；没有派发新工具。',
  planner_provider_failed_after_tools: 'DeepSeek 后续规划请求失败；下一项提议没有执行。',
});
const AGENT_TOOL_LABELS = Object.freeze({
  analyze_current_page: '页面源码分析',
  inspect_http_history: 'HTTP 历史整理',
  navigate_safe_link: '同源页面导航',
  run_authorized_preflight: '授权靶场预检',
});
const AUTOMATION_TOOL_FAILURES = Object.freeze({
  source_analysis_failed: '页面源码分析失败。',
  http_history_unavailable: 'HTTP 历史不可用；未发送或重放请求。',
  task_state_changed: '任务状态已变化；此回执没有请求新动作。',
  browser_unavailable: 'Chromium 当前不可用。',
  safe_navigation_candidate_stale: '链接候选已过期；没有按旧页面假设继续。',
  safe_navigation_candidate_unavailable: '链接候选不可用。',
  safe_navigation_target_out_of_scope: '链接目标不在任务授权范围内；没有导航。',
  browser_navigation_failed: '导航失败或结果未知；请核对当前页面，不要假设页面未变化。',
  preflight_unavailable: '授权靶场预检不可用。',
  preflight_start_rejected: '授权靶场预检未获准启动。',
  preflight_outcome_unknown: '授权靶场预检结果未知；不要重放。',
  preflight_failed: '授权靶场预检未成功；工具回执不代表漏洞判定。',
  external_browser_automation_requires_network_isolation:
    '当前浏览器隔离仅覆盖 HTTP/WS；WebRTC UDP 未阻断，外部站点自动化保持关闭。',
});
const INTERNAL_ASSISTANT_LABELS = Object.freeze([
  ['analyze_current_page', '分析当前页面'],
  ['client_http_observation_not_vulnerability_evidence', '浏览器端 HTTP 观察（不是漏洞证据）'],
  ['client_observation_not_vulnerability_evidence', '浏览器端观察（不是漏洞证据）'],
  ['manual_replay_comparison', '手工请求对照'],
  ['matched_prior_baseline', '已与先前基线匹配'],
  ['baseline_link_state', '基线关联状态'],
  ['inspect_http_history', '查看 HTTP 历史'],
  ['navigate_safe_link', '同源安全导航'],
  ['run_authorized_preflight', '授权本地预检'],
  ['typed oracle', '独立验证器'],
  ['partial', '部分完成'],
  ['completed', '已完成'],
  ['failed', '失败'],
  ['cancelled', '已取消'],
  ['not_evaluated', '尚未评估'],
]);
const FAILURE_CATEGORY_LABELS = Object.freeze({
  http_error: 'HTTP 错误',
  timeout: '连接超时',
  connection_error: '连接失败',
  network_error: '网络错误',
  url_error: '地址错误',
  transport_error: '传输错误',
});
const BROWSER_CANDIDATE_FAILURES = Object.freeze({
  source_capacity_exceeded: '当前网页源码超过此模型已支持的输入容量；模型未运行，漏洞结论未评估。',
});
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const MODEL_INPUT_COMPLETENESS = Object.freeze({
  partial_missing_axes: '部分输入；仍缺关键观测轴',
  single_graph_structural_projection: '单个结构图；不代表整页覆盖',
  complete: '输入记录标为完整',
});
const MODEL_INPUT_CONTRACTS = Object.freeze({
  'bba-pg384-browser-adapter-v3': '旧版脚本与路由摘要',
  'pg588-logic-pairs-v5-zero-oracle': '单个结构图投影',
  'bba-whole-web-successor-input-v3': '整页抽象观察',
});
const FEEDBACK_FAILURES = Object.freeze({
  task_state_changed: '任务状态已变化，反馈结果未提交；已观察的动作不会重发。',
  provider_unavailable: 'DeepSeek 反馈规划未完成；已观察的动作已保留，任务以部分完成结束。',
  provider_response_invalid: 'DeepSeek 反馈响应未通过合同校验；已观察的动作已保留。',
  feedback_strategy_unavailable: '没有新的源绑定后续策略；系统没有重复发送探针。',
  feedback_context_invalid: '提交的反馈证据未通过校验；已观察的动作已保留。',
  feedback_store_rejected: '反馈回执未能写入任务记录；漏洞结论保持未评估。',
  internal_failure: '反馈重规划遇到内部错误；已观察的动作已保留。',
});
const ABSTRACT_REFS = Object.freeze({
  transport_ref: new Set(['dom_form', 'http_get', 'http_post']),
  parameter_ref: new Set(['dom_input', 'request_field']),
  variant_ref: new Set(['readonly_dom_dialog', 'bounded_response_shape', 'bounded_property_effect']),
  setup_ref: new Set(['fresh_local']),
  observation_ref: new Set(['typed_effect']),
});

function axisLabel(axis) {
  return AXIS_LABELS[axis] || axis.replace(/_/g, ' ').slice(0, 80);
}

function taskStatusLabel(status) {
  return Object.hasOwn(TASK_STATUS_LABELS, status) ? TASK_STATUS_LABELS[status] : '状态未知';
}

function oracleStatusLabel(status) {
  return Object.hasOwn(ORACLE_STATUS_LABELS, status) ? ORACLE_STATUS_LABELS[status] : '状态未知';
}

function browserDialogResolutionSummary(event) {
  if (!event || event.type !== 'browser_dialog_resolution' ||
      !event.payload || typeof event.payload !== 'object' || Array.isArray(event.payload) ||
      event.payload.source !== 'desktop_active_task_chromium_cdp') return '';
  if (event.payload.disposition === 'dismissed') {
    return '自动化已关闭阻塞弹窗；这只是页面脚本效果观察，不是漏洞确认。';
  }
  if (event.payload.disposition === 'dismiss_failed') {
    return '自动关闭失败，页面可能仍被阻塞；漏洞结论未评估。';
  }
  return '';
}

function browserDialogResolutionPresentations(events, taskId) {
  if (!Array.isArray(events) || typeof taskId !== 'string' || !taskId) return [];
  return events.filter(event => event && typeof event === 'object' &&
    Number.isSafeInteger(event.sequence) && event.sequence > 0 && event.task_id === taskId &&
    browserDialogResolutionSummary(event))
    .sort((a, b) => a.sequence - b.sequence)
    .slice(-10)
    .map(event => ({
      sequence: event.sequence,
      state: event.payload.disposition === 'dismissed' ? 'completed' : 'failed',
      label: event.payload.disposition === 'dismissed' ? '自动关闭' : '未能关闭',
      detail: browserDialogResolutionSummary(event),
    }));
}

function isTaskChatProviderFailure(error) {
  const message = typeof error?.message === 'string' ? error.message : '';
  const match = /^(?:Error invoking remote method ['"]workbench['"]:\s*Error:\s*)?任务服务 HTTP (502|503)：(deepseek_[a-z0-9_]+)$/.exec(message);
  if (!match || !TASK_CHAT_UPSTREAM_FAILURES.has(match[2])) return false;
  return Number(match[1]) === (match[2] === 'deepseek_unavailable' ? 503 : 502);
}

function agentStopReceiptFallback(turnStopReason, toolOutcomes) {
  const stop = AGENT_STOP_LABELS[turnStopReason] || '本轮自动化已停止；下一项提议没有执行。';
  const rows = Array.isArray(toolOutcomes) ? toolOutcomes.slice(0, 6).filter(row =>
    row && typeof row === 'object' && Object.hasOwn(AGENT_TOOL_LABELS, row.tool) &&
    (row.status === 'completed' || row.status === 'failed')) : [];
  const receipts = rows.map(row => `${AGENT_TOOL_LABELS[row.tool]}（${row.status === 'completed' ? '已记录' : '失败'}）`);
  const work = receipts.length
    ? `本轮工具回执：${receipts.join('、')}`
    : '本轮没有可确认的工具回执';
  return `${work}。${stop}DeepSeek 文字总结未能完成；详细结果仍在下方自动化面板和任务报告中。本轮没有新增独立验证结论。`;
}

function automationToolReceiptPresentations(events, taskId) {
  if (!Array.isArray(events) || typeof taskId !== 'string' || !taskId) return [];
  const titleFor = tool => Object.hasOwn(AGENT_TOOL_LABELS, tool) ? AGENT_TOOL_LABELS[tool] : null;
  const rows = events.filter(event => event && typeof event === 'object' &&
    Number.isSafeInteger(event.sequence) && event.sequence > 0 &&
    ['deepseek_agent_tool_completed', 'deepseek_agent_tool_failed'].includes(event.type) &&
    event.payload && typeof event.payload === 'object' && event.payload.task_id === taskId &&
    typeof event.payload.turn_id === 'string' &&
    /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(event.payload.turn_id) &&
    titleFor(event.payload.tool_name) && event.payload.execution_authority === false &&
    event.payload.finding_authority === false)
    .sort((a, b) => a.sequence - b.sequence);
  return rows.map(event => {
    const payload = event.payload;
    const failed = event.type === 'deepseek_agent_tool_failed';
    if (failed) {
      const detail = Object.hasOwn(AUTOMATION_TOOL_FAILURES, payload.failure_class)
        ? AUTOMATION_TOOL_FAILURES[payload.failure_class] : null;
      return detail ? { sequence: event.sequence, turnId: payload.turn_id,
        toolName: payload.tool_name, title: titleFor(payload.tool_name), state: 'failed', detail } : null;
    }
    let detail;
    if (payload.tool_name === 'analyze_current_page' &&
        payload.classification === 'static_surfaces_not_vulnerability_evidence') {
      detail = '静态页面表面回执已保存。';
    } else if (payload.tool_name === 'inspect_http_history' &&
        payload.classification === 'client_http_observation_not_vulnerability_evidence' &&
        Number.isSafeInteger(payload.observation_count) && payload.observation_count >= 0 &&
        Number.isSafeInteger(payload.included_count) && payload.included_count >= 0 &&
        payload.included_count <= payload.observation_count && typeof payload.truncated === 'boolean') {
      detail = `整理了 ${payload.observation_count} 条 HTTP 历史观测，收录 ${payload.included_count} 条${payload.truncated ? '（记录窗口有截断）' : ''}；没有发送或重放请求。`;
    } else if (payload.tool_name === 'navigate_safe_link' &&
        payload.classification === 'same_origin_get_navigation_and_source_observation_not_vulnerability_evidence') {
      detail = '同源页面导航与新页面观察回执已保存；没有因此发送漏洞探针。';
    } else if (payload.tool_name === 'run_authorized_preflight' &&
        payload.classification === 'authorized_local_preflight_not_vulnerability_evidence' &&
        ['active_probe_fixture_summary', 'matched_control_oracle', 'incomplete'].includes(payload.preflight_completion_basis)) {
      detail = '授权靶场预检回执已保存；独立判定与漏洞结论请查看任务报告。';
    } else {
      return null;
    }
    return { sequence: event.sequence, turnId: payload.turn_id,
      toolName: payload.tool_name, title: titleFor(payload.tool_name), state: 'completed', detail };
  }).filter(Boolean);
}

function userFacingAssistantText(value) {
  if (typeof value !== 'string') return value;
  let text = value;
  text = text.replace(/\btask_status\s*[:=]\s*(completed|partial|failed|cancelled|已完成|部分完成|失败|已取消)/gi,
    (_match, status) => ({
      completed: '任务已完成', '已完成': '任务已完成',
      partial: '任务部分完成', '部分完成': '任务部分完成',
      failed: '任务失败', '失败': '任务失败',
      cancelled: '任务已取消', '已取消': '任务已取消',
    })[status.toLowerCase()] || ({'已完成':'任务已完成','部分完成':'任务部分完成','失败':'任务失败','已取消':'任务已取消'})[status] || '任务状态未知');
  text = text.replace(/\btask_status\b/gi, '任务状态');
  text = text.replace(/\bagent_tool_history\b/gi, '工具回执');
  for (const [label, replacement] of INTERNAL_ASSISTANT_LABELS) {
    const escaped = label.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    text = text.replace(new RegExp(`\\b${escaped}\\b`, 'gi'), replacement);
  }
  text = text.replace(/(?:独立\s*)?oracle\s*验证/gi, '独立验证');
  text = text.replace(/(?:独立\s*)?oracle\s*证据/gi, '独立验证证据');
  text = text.replace(/(?:独立\s*){2,}验证器/gi, '独立验证器');
  text = text.replace(/([\u3400-\u9fff])[ \t]+([\u3400-\u9fff])/g, '$1$2');
  text = text.replace(/[ \t]+([，。；：])/g, '$1');
  return text;
}

function terminalPreflightChatPresentation(value, localReceiptSummary, actionCount = null) {
  if (typeof value !== 'string') return { content: value, corrected: false };
  const unsupportedContinuation = /(?:下一计划轮|(?:下一步|下一轮).{0,64}(?:同任务|当前任务).{0,24}(?:Agent|检查|复核|继续|派发)|(?:同一|同)任务.{0,32}(?:下一计划轮|继续派发|继续执行|下一步))/iu;
  const unavailableFollowOnOffer = /(?:(?:我|Agent|助手).{0,12}(?:可|可以|能).{0,16}(?:只读)?(?:查看|检查|读取|复核|导航|执行|派发|重放|发送)|(?:如|如果|若).{0,20}(?:你)?(?:需要|想要|希望).{0,24}(?:我|Agent|助手).{0,8}(?:可|可以|能))/iu;
  const unsupportedEvaluationClaim = /\b(?:oracle|not_evaluated|confirmed_positive|matched_negative)\b|(?:独立\s*(?:验证|评估|验收).{0,24}(?:未评估|尚未运行|未运行|已通过|通过|失败|已确认|未确认|阴性|正向))|(?:正负对照|匹配阴性).{0,24}(?:未评估|尚未运行|未运行|已通过|通过|失败|已确认|未确认)|(?:漏洞.{0,12}(?:已确认|未确认|未评估|已发现)|(?:确认|发现)漏洞)|(?:(?:尚未|未曾|没有|未).{0,8}(?:(?:进行|执行|开展|完成).{0,4})?(?:任何)?(?:漏洞|安全)(?:验证|评估|测试))/iu;
  const noRecordedActionClaim = /(?:(?:本轮|当前流程|当前任务|此次检查)?\s*)?(?:尚未|未曾|没有|未)(?:\s*(?:执行|进行|观察到|发生|记录到))?[^。！？；;\n]{0,40}(?:点击|填表|表单提交|表单交互|提交|发送探测|发送请求|探测|浏览器操作|浏览器交互|页面交互)/iu;
  const recordedActions = Number.isSafeInteger(actionCount) && actionCount > 0;
  const segments = value.split(/(?<=[。！？；;\n])/u);
  let corrected = false;
  const safe = segments.filter(segment => {
    if (unsupportedContinuation.test(segment) || unavailableFollowOnOffer.test(segment) ||
        unsupportedEvaluationClaim.test(segment) || (recordedActions && noRecordedActionClaim.test(segment))) {
      corrected = true;
      return false;
    }
    return true;
  }).join('').trim();
  const localStatus = typeof localReceiptSummary === 'string' && localReceiptSummary.trim()
    ? localReceiptSummary.trim()
    : '本机状态：本轮授权检查已结束；回执和验证状态见自动化面板与任务报告。需要继续检查时，请新建授权调查。';
  const receiptAppended = true;
  const modelSummary = safe.split(localStatus).join('').trim();
  const receipt = `本机核验回执：${localStatus}`;
  const supplemental = modelSummary
    ? `DeepSeek 补充说明（模型无独立验证权限；以本机核验回执为准）：${modelSummary}`
    : '';
  return {
    content: [receipt, supplemental].filter(Boolean).join('\n\n'),
    corrected,
    receiptAppended,
  };
}

const HTTP_HISTORY_METHODS = new Set(['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'HEAD', 'OPTIONS']);
const HTTP_HISTORY_CONTENT_TYPES = Object.freeze({
  html: 'HTML', json: 'JSON', javascript: 'JavaScript', css: 'CSS', xml: 'XML',
  image: '图片', font: '字体', media: '媒体', document: '文档', other: '其他',
});
const HTTP_HISTORY_LENGTH_BUCKETS = Object.freeze({
  '0-255': '0–255 字节', '256-1023': '256–1,023 字节', '1024-4095': '1,024–4,095 字节',
  '4096-16383': '4,096–16,383 字节', '16384+': '至少 16,384 字节',
});

function isSafeRouteShape(value) {
  return typeof value === 'string' && value.length <= 160 &&
    /^(?:\/(?:[A-Za-z0-9._~-]{1,48}|\{segment\}))*\/?$/.test(value);
}

function routeShapeMatches(shape, requested) {
  if (!isSafeRouteShape(shape) || !isSafeRouteShape(requested)) return false;
  const shapeParts = shape.split('/').filter(Boolean);
  const requestedParts = requested.split('/').filter(Boolean);
  return shapeParts.length === requestedParts.length && shapeParts.every((part, index) =>
    part === '{segment}' || part === requestedParts[index]);
}

function requestedHttpRoute(prompt, rows) {
  if (typeof prompt !== 'string' || prompt.length > 4000) return null;
  const routePattern = /(^|[\s"'`（(])\/(?:[A-Za-z0-9._~-]{1,48})(?:\/(?:[A-Za-z0-9._~-]{1,48}))*?(?=$|[\s"'`）()?，,；;：:！!])/g;
  const candidates = [];
  for (const match of prompt.matchAll(routePattern)) candidates.push(match[0].slice(match[1].length));
  return candidates.find(route => rows.some(row => routeShapeMatches(row?.path_shape, route))) || candidates[0] || null;
}

function requestedPageAndScriptObservations(report, prompt) {
  if (typeof prompt !== 'string' || prompt.length > 4000 ||
      !/(?:脚本|script)/i.test(prompt) ||
      !/(?:状态码|媒体类型|响应类别|content[- ]type|status)/i.test(prompt)) return null;
  const evidence = report?.analysis_evidence;
  const captures = evidence?.source?.captures;
  const observations = evidence?.http?.recent_observations;
  if (!Array.isArray(captures) || !Array.isArray(observations) || observations.length > 20) return null;
  const capture = captures.at(-1);
  if (!capture || typeof capture.capture_id !== 'string' ||
      !isSafeRouteShape(capture.page_path_shape) || !Array.isArray(capture.scripts)) return null;
  const pageObservation = observations.find(row => row?.resource_type === 'mainFrame' &&
    row?.response_page_capture_id === capture.capture_id &&
    routeShapeMatches(row?.path_shape, capture.page_path_shape));
  const rows = [];
  if (pageObservation) rows.push({ role: '当前页面', observation: pageObservation });
  const allScriptPaths = [...new Set(capture.scripts.map(row => row?.path_shape)
    .filter(isSafeRouteShape))];
  const scriptPaths = allScriptPaths.slice(0, 10);
  for (const path of scriptPaths) {
    const observation = [...observations].reverse().find(row => row?.resource_type === 'script' &&
      row?.path_shape === path);
    rows.push({ role: '同源静态脚本', path, observation: observation || null });
  }
  return rows.length > 0 ? { rows, omittedScriptCount: Math.max(0, allScriptPaths.length - scriptPaths.length) } : null;
}

function routeMentioned(content, path) {
  return typeof content === 'string' && typeof path === 'string' &&
    content.replace(/\\([./_-])/g, '$1').includes(path);
}

function httpHistoryAnswerIncomplete({ report, prompt, assistantContent }) {
  const requested = requestedPageAndScriptObservations(report, prompt);
  if (!requested || requested.rows.length < 2 || typeof assistantContent !== 'string') return false;
  const text = assistantContent.replace(/\\([./_-])/g, '$1');
  const asksStatus = /(?:状态码|status)/i.test(prompt);
  const asksMedia = /(?:媒体类型|响应类别|content[- ]type)/i.test(prompt);
  for (const { observation, path } of requested.rows) {
    const route = path || observation?.path_shape;
    if (!routeMentioned(text, route)) return true;
    const start = text.indexOf(route);
    const sentenceStart = Math.max(text.lastIndexOf('。', start), text.lastIndexOf('！', start),
      text.lastIndexOf('？', start), text.lastIndexOf('\n', start)) + 1;
    const sentenceEndCandidates = ['。', '！', '？', '\n'].map(mark => text.indexOf(mark, start));
    const sentenceEnd = Math.min(...sentenceEndCandidates.filter(index => index >= 0));
    const segment = text.slice(sentenceStart, sentenceEnd >= 0 ? sentenceEnd : undefined);
    if (!observation) {
      if (!/(?:未观测|未观察|未记录|未知)/i.test(segment)) return true;
      continue;
    }
    if (asksStatus && Number.isInteger(observation.status) && observation.status >= 100 &&
        observation.status <= 599 && !new RegExp(`(?<!\\d)${observation.status}(?!\\d)`).test(segment)) return true;
    if (asksMedia) {
      const response = observation.response_shape;
      if (response?.state !== 'observed') {
        if (!/(?:未观测|未观察|未记录|未知)/i.test(segment)) return true;
      } else {
        const mediaPatterns = {
          html: /\bhtml\b|网页|超文本/i, json: /\bjson\b/i,
          javascript: /\bjavascript\b|\bjs\b|脚本/i, css: /\bcss\b|样式表/i,
          xml: /\bxml\b/i, image: /图片|图像/i, font: /字体/i,
          media: /媒体/i, document: /文档/i, other: /其他|未知/i,
        };
        const mediaPattern = mediaPatterns[response.content_type_class];
        if (mediaPattern && !mediaPattern.test(segment)) return true;
      }
    }
  }
  return false;
}

function httpHistoryObservationSummary(report, prompt) {
  const projection = report?.analysis_evidence?.http;
  const rows = projection?.recent_observations;
  if (!projection || !Array.isArray(rows) || rows.length > 20) return null;
  const pageAndScripts = requestedPageAndScriptObservations(report, prompt);
  if (pageAndScripts) {
    const summaries = pageAndScripts.rows.map(({ role, observation, path }) => {
      const route = path || observation?.path_shape;
      const facts = [route];
      if (observation) {
        if (HTTP_HISTORY_METHODS.has(observation.method)) facts.unshift(observation.method);
        if (Number.isInteger(observation.status) && observation.status >= 100 && observation.status <= 599)
          facts.push(`状态码 ${observation.status}`);
        const response = observation.response_shape;
        const responseType = response?.state === 'observed'
          ? HTTP_HISTORY_CONTENT_TYPES[response.content_type_class] : null;
        facts.push(responseType ? `响应类别 ${responseType}` : '响应类别未观测');
      } else {
        facts.push('HTTP 状态码和响应类别未观测');
      }
      return `${role}：${facts.join('，')}`;
    });
    if (pageAndScripts.omittedScriptCount)
      summaries.push(`另有 ${pageAndScripts.omittedScriptCount} 个脚本路由未展开`);
    return `任务 HTTP 历史：${summaries.join('；')}。本轮未发送或重放请求。`;
  }
  const requestedRoute = requestedHttpRoute(prompt, rows);
  if (requestedRoute) {
    const exact = rows.filter(row => row?.path_shape === requestedRoute && isSafeRouteShape(row.path_shape));
    const matched = exact.length ? exact : rows.filter(row => routeShapeMatches(row?.path_shape, requestedRoute));
    if (!matched.length) {
      const completeness = projection.truncated === true
        ? '当前摘要已截取较早记录，不能据此判断更早历史中是否访问过该路径。'
        : '当前任务摘要中没有这一路径的记录。';
      return `任务 HTTP 历史：未找到 ${requestedRoute} 的匹配记录。${completeness} 本轮未发送或重放请求。`;
    }
    const row = matched[matched.length - 1];
    const facts = [];
    if (HTTP_HISTORY_METHODS.has(row.method)) facts.push(row.method);
    facts.push(row.path_shape);
    if (Number.isInteger(row.status) && row.status >= 100 && row.status <= 599)
      facts.push(`状态码 ${row.status}`);
    const response = row.response_shape;
    if (response && response.state === 'observed') {
      const contentType = HTTP_HISTORY_CONTENT_TYPES[response.content_type_class];
      if (contentType) facts.push(`响应类别 ${contentType}`);
      if (/长度|大小|字节|bytes?/i.test(prompt || '')) {
        const length = HTTP_HISTORY_LENGTH_BUCKETS[response.declared_length_bucket];
        if (length) facts.push(`声明长度区间 ${length}`);
      }
      if (/重定向|redirect/i.test(prompt || '') && Number.isInteger(response.redirect_count))
        facts.push(response.redirect_count === 0 ? '未记录重定向' : `重定向 ${response.redirect_count} 次`);
    } else {
      facts.push('响应类别未观测');
    }
    return `任务 HTTP 历史记录：${facts.join('，')}。本轮未发送或重放请求。`;
  }

  const summaries = rows.slice(-5).filter(row => isSafeRouteShape(row?.path_shape)).map(row => {
    const facts = [];
    if (HTTP_HISTORY_METHODS.has(row.method)) facts.push(row.method);
    facts.push(row.path_shape);
    if (Number.isInteger(row.status) && row.status >= 100 && row.status <= 599) facts.push(String(row.status));
    const response = row.response_shape;
    if (response?.state === 'observed' && HTTP_HISTORY_CONTENT_TYPES[response.content_type_class])
      facts.push(HTTP_HISTORY_CONTENT_TYPES[response.content_type_class]);
    return facts.join(' · ');
  });
  if (!summaries.length) return null;
  const total = Number.isSafeInteger(projection.observation_count) ? projection.observation_count : rows.length;
  const truncation = projection.truncated === true ? '；仅显示最近记录' : '';
  return `任务 HTTP 历史摘要（${total} 条记录${truncation}）：${summaries.join('；')}。本轮未发送或重放请求。`;
}

function containsHttpLengthValueClaim(content) {
  if (typeof content !== 'string') return false;
  return /(?:长度|大小|size|length)[^。；;]{0,16}?(?:\d{1,6}\s*(?:[-–—~至]\s*\d{1,6}|\+)|\d{1,6}\s*(?:字节|bytes?))|\d{1,6}\s*(?:[-–—~至]\s*\d{1,6}|\+)\s*(?:字节|bytes?)/i.test(content);
}

function containsFailedPageSourceRetryAdvice(content) {
  if (typeof content !== 'string') return false;
  return /(?:建议|可以|可先|请先|不妨).{0,20}(?:重新|再次|重试|再试).{0,10}(?:尝试|试着)?(?:获取|采集|读取|分析|检查|抓取).{0,14}(?:页面|源码|脚本)|(?:建议|可以|可先|请先|不妨).{0,20}(?:页面|源码|脚本).{0,14}(?:重新采集|再次采集|重试|再试)/i.test(content);
}

function shouldUseHttpHistorySummaryFallback({ usedTools, preflightWasAttempted, httpHistoryCompleted,
  plannerFallback, assistantContent, failedPageSourceRetryAdvice = false, report = null, prompt = '' }) {
  if (preflightWasAttempted || !httpHistoryCompleted || !Array.isArray(usedTools) ||
      !usedTools.includes('inspect_http_history')) return false;
  return (typeof plannerFallback === 'string' && plannerFallback.length > 0) ||
    typeof assistantContent !== 'string' || assistantContent.trim().length === 0 ||
    containsHttpLengthValueClaim(assistantContent) || failedPageSourceRetryAdvice === true ||
    httpHistoryAnswerIncomplete({ report, prompt, assistantContent });
}

function abstractPlanPresentation(events) {
  const event = Array.isArray(events)
    ? [...events].reverse().find(row => row?.type === 'abstract_plan')
    : null;
  if (!event) return null;

  const body = event.payload;
  const plan = body?.plan;
  if (!body || typeof body !== 'object' || !plan || typeof plan !== 'object' ||
      !ACTIONS.has(plan.action) || body.execution_authorized !== false ||
      body.finding_status !== 'not_evaluated' || !Array.isArray(body.missing_axes) ||
      !Array.isArray(plan.ask_fields) || !Array.isArray(plan.hypothesis_refs) ||
      Object.keys(plan).sort().join(',') !== [...PLAN_KEYS].sort().join(',') ||
      plan.hypothesis_refs.length > 5 || plan.hypothesis_refs.some(ref => !HYPOTHESES.has(ref)) ||
      (['ASK', 'ABSTAIN'].includes(plan.action) && plan.rule_ir !== null)) {
    return {
      state: 'invalid',
      title: '计划回执不完整',
      summary: '已阻止将这条记录解释为检测动作或漏洞结论。',
      fields: [],
      rule: [],
    };
  }

  const missing = [...new Set(body.missing_axes.filter(value => typeof value === 'string'))];
  const asked = [...new Set(plan.ask_fields.filter(value => typeof value === 'string'))];
  if (missing.length !== body.missing_axes.length || asked.length !== plan.ask_fields.length ||
      missing.length > 64 || missing.some(axis => axis.length > 128) ||
      asked.some(axis => axis.length > 128 || !missing.includes(axis)) ||
      (missing.length > 0 && !['ASK', 'ABSTAIN'].includes(plan.action)) ||
      (plan.action !== 'ASK' && asked.length > 0)) {
    return {
      state: 'invalid',
      title: '计划回执不一致',
      summary: '缺失观测与 ASK 字段不匹配；本任务没有执行动作。',
      fields: [],
      rule: [],
    };
  }

  if (plan.action === 'ASK' && asked.length === 0) {
    return {
      state: 'invalid',
      title: '计划回执不一致',
      summary: 'ASK 未指定需要补充的观测；本任务没有执行动作。',
      fields: [],
      rule: [],
    };
  }

  const rule = [];
  if (plan.action === 'ASSEMBLE' || plan.action === 'REPAIR') {
    if (!plan.rule_ir || Object.keys(plan.rule_ir).sort().join(',') !== Object.keys(ABSTRACT_REFS).sort().join(',')) {
      return {
        state: 'invalid',
        title: '计划回执不完整',
        summary: '抽象 Rule-IR 不符合当前受限合同；本任务没有执行动作。',
        fields: [],
        rule: [],
      };
    }
    for (const [key, allowed] of Object.entries(ABSTRACT_REFS)) {
      if (!plan.rule_ir || !allowed.has(plan.rule_ir[key])) {
        return {
          state: 'invalid',
          title: '计划回执不完整',
          summary: '抽象 Rule-IR 不符合当前受限合同；本任务没有执行动作。',
          fields: [],
          rule: [],
        };
      }
      rule.push(`${key.replace(/_ref$/, '').replace(/_/g, ' ')}: ${plan.rule_ir[key]}`);
    }
  }

  const actionTitles = {
    ASK: '等待补齐观测',
    ASSEMBLE: '抽象计划已生成',
    REPAIR: '抽象修复计划已生成',
    ABSTAIN: '当前条件下弃权',
  };
  const summary = plan.action === 'ASK'
    ? `尚缺 ${missing.length} 项观测；当前优先补采 ${asked.length} 项。`
    : plan.action === 'ABSTAIN'
      ? '本轮不会发送探针；当前证据不足以形成安全可验证的下一步。'
      : '这是受限 Rule-IR 草案，不是已发送的探针。';

  return {
    state: plan.action.toLowerCase(),
    action: plan.action,
    actionLabel: ACTION_LABELS[plan.action],
    title: actionTitles[plan.action],
    summary,
    missingCount: missing.length,
    fields: (plan.action === 'ASK' ? asked : missing).map(axisLabel),
    rule,
  };
}

function abstractFeedbackPresentation(events) {
  const event = Array.isArray(events)
    ? [...events].reverse().find(row => ['abstract_feedback_plan', 'abstract_feedback_plan_failed'].includes(row?.type))
    : null;
  if (!event) return null;
  const body = event.payload;
  const invalid = () => ({ state: 'invalid', title: '反馈回执不完整',
    summary: '已观察的动作已保留；反馈内容未被解释为新动作或漏洞结论。', fields: [], rule: [] });
  if (!body || typeof body !== 'object' || Array.isArray(body) ||
      body.execution_authorized !== false || body.finding_status !== 'not_evaluated' ||
      typeof body.action_id !== 'string' || !/^[0-9a-f-]{36}$/i.test(body.action_id) ||
      typeof body.execution_sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(body.execution_sha256)) return invalid();
  if (event.type === 'abstract_feedback_plan_failed') {
    const summary = FEEDBACK_FAILURES[body.failure_class];
    return summary ? { state: 'feedback-failed', title: '探针后重规划未完成', summary, fields: [], rule: [] } : invalid();
  }
  if (body.new_model_forwards !== 0 || typeof body.action_changed !== 'boolean' ||
      typeof body.parent_plan_sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(body.parent_plan_sha256) ||
      typeof body.plan_sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(body.plan_sha256) ||
      !Array.isArray(body.available_strategies) ||
      typeof body.available_strategies_sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(body.available_strategies_sha256)) return invalid();
  if (body.plan?.rule_ir && !body.available_strategies.some(strategy => {
    if (!strategy || typeof strategy !== 'object' || Array.isArray(strategy)) return false;
    const keys = Object.keys(strategy).sort();
    const planKeys = Object.keys(body.plan.rule_ir).sort();
    return keys.length === planKeys.length && keys.every((key, index) => key === planKeys[index] &&
      strategy[key] === body.plan.rule_ir[key]);
  })) return invalid();
  const view = abstractPlanPresentation([{ type: 'abstract_plan', payload: {
    execution_authorized: body.execution_authorized,
    finding_status: body.finding_status,
    missing_axes: body.missing_axes,
    plan: body.plan,
  } }]);
  if (!view || view.state === 'invalid') return invalid();
  const receiptHash = body._receipt_body_sha256;
  const followupObserved = typeof receiptHash === 'string' && /^[0-9a-f]{64}$/.test(receiptHash) &&
    Array.isArray(events) && events.some(row => row?.type === 'action_observed' &&
      row.payload?.plan_receipt_sha256 === receiptHash && row.payload?.receipt?.task_id === body.task_id);
  const evaluatorDispatches = Array.isArray(events)
    ? events.filter(row => row?.type === 'matched_suite_preflight_rebound').length : 0;
  if (followupObserved) {
    return { ...view, state: 'feedback-followup-observed',
      title: '探针后重规划：后续动作已执行',
      summary: 'DeepSeek 选择的源绑定后续动作已有真实执行回执；独立验证尚未完成。',
      executionAuthorized: false };
  }
  if (body.action_changed === false && ['ASSEMBLE', 'REPAIR'].includes(view.action)) {
    if (evaluatorDispatches > 0) {
      return { ...view, state: `feedback-${view.state}`, title: '探针后重规划：模型未追加动作',
        summary: `DeepSeek 的反馈动作未改变；模型没有追加后续动作，独立对照另行执行了 ${evaluatorDispatches} 项。生产漏洞与模型准确率仍以独立报告为准。`,
        executionAuthorized: false };
    }
    return { ...view, state: `feedback-${view.state}`, title: '探针后重规划：动作未改变',
      summary: '反馈计划没有改变下一步动作；系统已安全停止，不会重复派发。漏洞结论仍未评估。',
      executionAuthorized: false };
  }
  if (evaluatorDispatches > 0) {
    const actionSummary = view.action === 'ASK' ? '请求补充信息' :
      view.action === 'ABSTAIN' ? '选择弃权' : '没有选择可执行后续动作';
    return { ...view, state: `feedback-${view.state}`, title: '探针后重规划：独立对照继续',
      summary: `DeepSeek 反馈${actionSummary}；模型没有追加后续动作，独立对照另行执行了 ${evaluatorDispatches} 项。生产漏洞与模型准确率仍以独立报告为准。`,
      executionAuthorized: false };
  }
  const summaries = {
    ASK: 'DeepSeek 根据已提交的探针观测请求补充信息；当前不会自动发送下一步。',
    ABSTAIN: 'DeepSeek 已根据已提交的探针观测选择弃权；本任务没有确认漏洞。',
    ASSEMBLE: body.available_strategies.length
      ? 'DeepSeek 提出了源绑定后续 Rule-IR；尚无后续动作执行回执，漏洞结论仍未评估。'
      : 'DeepSeek 提出了反馈后的 Rule-IR，但没有不同的源绑定适配器；系统没有重复发送。',
    REPAIR: body.available_strategies.length
      ? 'DeepSeek 提出了源绑定修订 Rule-IR；尚无后续动作执行回执，漏洞结论仍未评估。'
      : 'DeepSeek 提出了修订 Rule-IR，但没有不同的源绑定适配器；系统没有重复发送。',
  };
  return { ...view, state: `feedback-${view.state}`, title: `探针后重规划：${view.title}`,
    summary: summaries[view.action], executionAuthorized: false };
}

function deepseekFailureSummary(event) {
  if (!event || !['deepseek_chat_failed', 'deepseek_agent_plan_failed'].includes(event.type)) return '';
  const payload = event.payload;
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) return '';
  const summary = Object.hasOwn(DEEPSEEK_FAILURES, payload.error_class)
    ? DEEPSEEK_FAILURES[payload.error_class] : null;
  if (!summary) return '';

  const metadata = payload.failure_metadata;
  const parts = [summary];
  if (metadata && typeof metadata === 'object' && !Array.isArray(metadata)) {
    const category = Object.hasOwn(FAILURE_CATEGORY_LABELS, metadata.failure_category)
      ? FAILURE_CATEGORY_LABELS[metadata.failure_category] : null;
    if (category) parts.push(category);
    for (const [key, label] of [['bridge_http_status', '本机桥接'], ['upstream_http_status', '模型上游']]) {
      const status = metadata[key];
      if (Number.isInteger(status) && status >= 100 && status <= 599) parts.push(`${label} HTTP ${status}`);
    }
  }
  return ` · ${parts.join(' · ')}`;
}

function browserCandidateFailureSummary(event) {
  if (!event || event.type !== 'browser_candidate_failed') return '';
  const payload = event.payload;
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) return '';
  const summary = Object.hasOwn(BROWSER_CANDIDATE_FAILURES, payload.reason)
    ? BROWSER_CANDIDATE_FAILURES[payload.reason] : null;
  return summary ? ` · ${summary}` : '';
}

function matchedSuiteOracleSummary(verdict) {
  const cases=verdict?.case_statuses;
  const schemaMatchesEffect=(verdict?.oracle_suite_schema==='matched_control_suite_v1'&&
      verdict.effect_type==='dom_script_execution')||
    (verdict?.oracle_suite_schema==='prototype_object_effect_suite_v1'&&
      verdict.effect_type==='prototype_mutation_object_scoped'&&
      verdict.fixture_profile==='prototype_matched_suite_v1'&&
      verdict.effect_scope==='fixture_target_object_prototype_only'&&
      verdict.global_object_prototype_changed===false);
  const expectedKeys=['ASK','candidate','negative','reference'];
  const casesMatch=cases&&typeof cases==='object'&&!Array.isArray(cases)&&
    Object.keys(cases).sort().join(',')===expectedKeys.join(',')&&
    cases.candidate==='confirmed_positive'&&cases.reference==='confirmed_positive'&&
    cases.negative==='matched_negative'&&cases.ASK==='not_evaluated';
  if (!verdict || typeof verdict !== 'object' || Array.isArray(verdict) ||
      !schemaMatchesEffect ||
      verdict.status !== 'confirmed_positive' || verdict.effect_gate !== 'passed' ||
      verdict.fresh_reset !== true || verdict.confirmation_authority !== 'independent_browser_oracle' ||
      verdict.purpose !== 'disposable_evaluator_only' || verdict.model_detection_claim !== false ||
      verdict.matched_negative_violation_count !== 0 || !casesMatch) return null;
  return verdict.effect_type==='prototype_mutation_object_scoped'
    ? '本任务由新建、非持久化的隔离 Chromium 上下文执行；目标对象原型修改效果的正负对照已通过，全局 Object.prototype 未改变；生产漏洞、真实业务影响与模型准确率未评估。'
    : '本任务由新建、非持久化的隔离 Chromium 上下文执行；独立浏览器验证已完成，隔离靶场的正负对照已通过；生产网站漏洞、真实业务影响与模型准确率未评估。';
}

function preflightOutcomePresentation(input = {}) {
  const count = value => Number.isSafeInteger(value) && value >= 0 ? value : null;
  const actionCount = count(input.actionCount);
  const evaluatorCount = count(input.evaluatorRoleDispatches) ?? 0;
  const feedbackCount = count(input.feedbackActionsObserved) ?? 0;
  const taskStatus = taskStatusLabel(input.taskStatus);
  const feedbackLabels = {
    ASK: '请求补充信息', ABSTAIN: '选择弃权', ASSEMBLE: '继续检查', REPAIR: '调整验证',
  };
  const feedbackAction = Object.hasOwn(feedbackLabels, input.feedbackAction)
    ? feedbackLabels[input.feedbackAction] : null;
  const feedbackStrategyChanged = input.feedbackStrategyChanged;
  let feedbackNote;
  if (feedbackCount > 0) {
    feedbackNote = '反馈后的受控动作已在全新隔离会话中执行并记录';
  } else if (evaluatorCount > 0) {
      const proposal = feedbackStrategyChanged === false ? '未选择不同策略' :
        feedbackStrategyChanged === true && feedbackAction ? `选择了不同的受控策略（${feedbackAction}）` :
          feedbackAction ? `提出${feedbackAction}建议` : '未形成可执行的新方案';
    feedbackNote = `模型反馈${proposal}；正负对照由独立评估流程另行执行`;
  } else if (input.feedbackAction === 'ASK') {
    feedbackNote = '反馈请求补充信息；系统已安全停止，没有重复派发';
  } else if (input.feedbackAction === 'ABSTAIN') {
    feedbackNote = '反馈选择弃权；系统已安全停止，没有重复派发';
  } else if (feedbackStrategyChanged === false) {
    feedbackNote = '反馈没有改变受控策略；系统已安全停止，没有重复派发';
  } else if (feedbackStrategyChanged === true && feedbackAction) {
    feedbackNote = `反馈选择了不同的受控策略（${feedbackAction}），但没有取得后续动作回执`;
  } else if (feedbackAction) {
    feedbackNote = `收到${feedbackAction}，但没有后续动作回执`;
  } else {
    feedbackNote = '没有记录反馈方案';
  }

  const oracleNotes = {
    confirmed_positive: '独立验证通过：隔离靶场正负对照结果一致；生产网站漏洞、真实业务影响与模型准确率未评估。',
    matched_negative: '独立验证为匹配阴性；未确认漏洞。',
    not_evaluated: '尚未进行独立验证，不能确认漏洞。',
  };
  const oracleNote = Object.hasOwn(oracleNotes, input.oracleStatus)
    ? oracleNotes[input.oracleStatus] : '独立验证状态未知，不能确认漏洞。';
  const displayCount = actionCount === null ? '数量未知' : `${actionCount} 个动作`;
  const actionScope = evaluatorCount > 0 ? `（模型候选 1 个；独立对照 ${evaluatorCount} 项）` : '';
  const planNote = input.abstractPlanAction === 'ASSEMBLE' || input.abstractPlanAction === 'REPAIR'
    ? '首轮计划已通过受控适配器' : '首轮计划未记录';
  return {
    assistantText: `授权靶场检查已结束：实际记录 ${displayCount}${actionScope}；${feedbackNote}；任务${taskStatus}。${oracleNote}`,
    automationDetail: `完成：同任务可见 Chromium 已记录 ${displayCount}${actionScope}；${planNote}；${feedbackNote}；任务${taskStatus}。${oracleNote}`,
  };
}

function modelInputPresentation(events) {
  const event = Array.isArray(events)
    ? [...events].reverse().find(row => row?.type === 'model_forward_receipts')
    : null;
  if (!event) return null;
  const invalid = () => ({
    state: 'invalid', title: '模型输入回执不完整',
    summary: '未显示这条记录；模型输入和漏洞结论仍保持未评估。', models: [],
  });
  const receipts = event.payload?.receipts;
  if (!Array.isArray(receipts) || receipts.length < 1 || receipts.length > 2) return invalid();

  const seen = new Set();
  const models = [];
  for (const receipt of receipts) {
    if (!receipt || typeof receipt !== 'object' || Array.isArray(receipt) ||
        !['A', 'B'].includes(receipt.slot) || seen.has(receipt.slot) ||
        typeof receipt.model_id !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$/.test(receipt.model_id) ||
        !Number.isSafeInteger(receipt.forward_count) || receipt.forward_count < 0 ||
        typeof receipt.input_contract !== 'string' || receipt.input_contract.length > 96 ||
        typeof receipt.input_completeness !== 'string' || receipt.input_completeness.length > 64) return invalid();
    seen.add(receipt.slot);
    const shape = receipt.input_shape && typeof receipt.input_shape === 'object' && !Array.isArray(receipt.input_shape)
      ? receipt.input_shape : {};
    const missing = shape.missing_axes === undefined ? [] : shape.missing_axes;
    if (!Array.isArray(missing) || missing.length > 64 || missing.some(axis =>
      typeof axis !== 'string' || !/^[a-z0-9_]{1,64}$/.test(axis))) return invalid();
    const output = receipt.output && typeof receipt.output === 'object' && !Array.isArray(receipt.output)
      ? receipt.output : {};
    if (output.actionable !== undefined && typeof output.actionable !== 'boolean') return invalid();
    if (output.effective_action !== undefined && !['ask', 'assemble', 'repair', 'abstain'].includes(output.effective_action)) return invalid();
    if (output.finding_status !== undefined && !['candidate_only', 'not_evaluated', 'confirmed_positive', 'matched_negative'].includes(output.finding_status)) return invalid();
    if (output.score !== undefined && (typeof output.score !== 'number' || !Number.isFinite(output.score) || output.score < 0 || output.score > 1)) return invalid();

    const compatibility = receipt.successor_compatibility;
    if (compatibility !== undefined && compatibility !== null &&
        (!compatibility || typeof compatibility !== 'object' || Array.isArray(compatibility) ||
         !Number.isSafeInteger(compatibility.token_count) || compatibility.token_count < 0 ||
         !Number.isSafeInteger(compatibility.legacy_max_length) || compatibility.legacy_max_length < 1 ||
         typeof compatibility.capacity_fits !== 'boolean' ||
         typeof compatibility.forwarded_to_legacy_model !== 'boolean' ||
         (compatibility.successor_model_binding !== undefined &&
          (typeof compatibility.successor_model_binding !== 'string' ||
           !/^[A-Za-z0-9._-]{1,80}$/.test(compatibility.successor_model_binding))))) return invalid();

    const contractSource = MODEL_INPUT_CONTRACTS[receipt.input_contract] || '受审输入合同';
    const coverage = MODEL_INPUT_COMPLETENESS[receipt.input_completeness] || '完整度状态未登记';
    const actualTokens = Number.isSafeInteger(shape.tokens) && shape.tokens >= 0 ? shape.tokens : null;
    const graphShape = Number.isSafeInteger(shape.nodes) && shape.nodes >= 0 &&
      Number.isSafeInteger(shape.edges) && shape.edges >= 0
      ? `${shape.nodes} 节点 · ${shape.edges} 条关系` : null;
    const device = receipt.device === 'cpu' ? 'CPU' : receipt.device === 'cuda' ? 'GPU' : '设备未登记';
    const decision = output.effective_action === 'ask' ? '模型要求补充观测（ASK）'
      : output.actionable === false ? '本次输出不可执行'
        : output.finding_status === 'candidate_only' ? '仅候选，未校准' : '';
    let compatibilityNote = '';
    if (compatibility) {
      const inputWasNotForwarded = compatibility.forwarded_to_legacy_model === false;
      if (!compatibility.capacity_fits && inputWasNotForwarded) {
        compatibilityNote = `整页输入 ${compatibility.token_count} token 超出旧模型窗口 ${compatibility.legacy_max_length}，未送入旧模型。`;
      } else if (!compatibility.capacity_fits) {
        compatibilityNote = `整页输入 ${compatibility.token_count} token 超出旧模型窗口 ${compatibility.legacy_max_length}。`;
      }
      if (compatibility.successor_model_binding === 'pending_new_checkpoint') {
        compatibilityNote += `新版本 checkpoint 尚未绑定。`;
      }
    }
    models.push({
      slot: receipt.slot,
      identity: receipt.model_id,
      source: contractSource,
      coverage,
      forward: `${receipt.forward_count} 次真实 ${device} forward`,
      actualInput: actualTokens !== null ? `实际输入 ${actualTokens} token` : graphShape || '输入规模未登记',
      missingCount: missing.length,
      missingFields: missing.slice(0, 16).map(axisLabel),
      omittedMissingCount: Math.max(0, missing.length - 16),
      decision,
      score: output.score,
      compatibilityNote,
    });
  }
  const blocked = models.some(model => model.compatibilityNote.includes('未送入旧模型'));
  const incomplete = models.some(model => model.missingCount > 0 || model.coverage === '完整度状态未登记');
  return {
    state: blocked ? 'blocked' : incomplete ? 'partial' : 'observed',
    title: '本轮模型输入',
    summary: blocked
      ? '整页输入没有送入当前绑定的 Model A；本轮回执仅覆盖旧摘要输入，不代表整页覆盖。'
      : '以下是任务绑定的真实模型前向与输入范围。',
    models,
  };
}

function latestPageCandidate(report, pageCandidate) {
  const source = report?.analysis_evidence?.source;
  const captures = Array.isArray(source?.captures) ? source.captures : [];
  const captureId = captures.at(-1)?.capture_id;
  const taskId = report?.task_id;
  if (typeof captureId !== 'string' || !UUID.test(captureId) ||
      typeof taskId !== 'string' || !UUID.test(taskId))
    return { state: pageCandidate ? 'invalid' : 'unverified' };
  if (captures.filter(row => row?.capture_id === captureId).length !== 1)
    return { state: 'invalid' };

  const receipts = (Array.isArray(report.browser_candidate_receipts)
    ? report.browser_candidate_receipts : []).filter(row =>
      row?.task_id === taskId && row?.capture_id === captureId);
  const failures = (Array.isArray(report.browser_candidate_failures)
    ? report.browser_candidate_failures : []).filter(row =>
      row?.task_id === taskId && row?.capture_id === captureId);
  if (receipts.length > 1 || failures.length > 1 || (receipts.length && failures.length))
    return { state: 'invalid' };
  if (failures.length === 1) {
    const reason = failures[0]?.reason;
    return { state: 'failed', failure: Object.hasOwn(BROWSER_CANDIDATE_FAILURES, reason)
      ? BROWSER_CANDIDATE_FAILURES[reason] : '本页候选推理或输入预检失败；没有完成的候选前向回执。' };
  }

  const receipt = receipts[0] || (pageCandidate?.task_id === taskId &&
    pageCandidate?.capture_id === captureId ? pageCandidate : null);
  if (!receipt) return { state: 'missing' };
  const total = receipt.forward_count;
  const scripts = Array.isArray(receipt.scripts) ? receipt.scripts : null;
  if (typeof receipt.model_id !== 'string' || !/^[A-Za-z0-9_.:@-]{1,96}$/.test(receipt.model_id) ||
      !Number.isSafeInteger(total) || total < 0 || !scripts || scripts.length < 1 || scripts.length > 32 ||
      receipt.training !== false || receipt.execution_granted !== false ||
      receipt.accuracy_evaluated !== false || receipt.promotion_allowed !== false ||
      receipt.model_a_forward_count !== 0 ||
      !scripts.every(row => row && typeof row === 'object' &&
        ((row.status === 'forwarded' && row.forward_count === 1) ||
          (row.status === 'input_rejected' && row.forward_count === 0))))
    return { state: 'invalid' };
  const forwarded = scripts.filter(row => row.status === 'forwarded').length;
  const rejected = scripts.length - forwarded;
  if (total !== forwarded) return { state: 'invalid' };
  return { state: forwarded ? 'forwarded' : 'input_rejected', receipt, forwarded, rejected };
}

const PARAMETER_ROLES = ['identifier', 'query_term', 'submit_control', 'anti_csrf',
  'destination', 'account_identifier', 'hidden_field', 'named_field'];
const PARAMETER_PLACEMENTS = ['query', 'form', 'path', 'json', 'unknown'];
const PARAMETER_ROLE_LABELS = {
  identifier: '标识符', query_term: '检索词', submit_control: '提交控件',
  anti_csrf: '防 CSRF', destination: '跳转目标', account_identifier: '账户标识',
  hidden_field: '隐藏字段', named_field: '普通命名字段'
};

function parameterRoleSummary(projection) {
  // Roles come from the observed parameter names' shape, never from the template or the
  // handler, so this is localisation help -- not a finding and not permission to send.
  const roles = projection;
  if (!roles || typeof roles !== 'object' || Array.isArray(roles)) return null;
  if (roles.schema !== 'bba-task-parameter-roles-v1') return null;
  const safeCount = value => Number.isSafeInteger(value) && value >= 0 && value <= 100000;
  const roleCounts = roles.role_counts;
  const placements = roles.placements;
  const reasons = roles.unprojected_reasons;
  const isRecord = value => value && typeof value === 'object' && !Array.isArray(value);
  const valid = ['observed', 'partial', 'not_observed'].includes(roles.state) &&
    roles.raw_names_included === false && roles.finding_authority === false &&
    roles.role_is_heuristic_not_semantic_proof === true &&
    safeCount(roles.parameter_count) && isRecord(roleCounts) && isRecord(placements) &&
    isRecord(reasons) &&
    Array.isArray(roles.roles) && roles.roles.every(role =>
      PARAMETER_ROLES.includes(role) && safeCount(roleCounts[role]) && roleCounts[role] > 0) &&
    Object.keys(roleCounts).every(role => PARAMETER_ROLES.includes(role)) &&
    Object.keys(placements).every(key => PARAMETER_PLACEMENTS.includes(key)) &&
    Object.values(placements).every(count => safeCount(count) && count > 0) &&
    Object.keys(reasons).every(key => /^[a-z][a-z0-9_]{0,63}$/.test(key));
  if (!valid) return '参数角色投影不完整或字段越界；未据此判断任何参数';
  if (roles.state === 'not_observed') {
    const why = Object.keys(reasons).sort();
    return `参数角色未观测${why.length ? `（${why.join('、')}）` : ''}；缺失不等于没有参数`;
  }
  const parts = roles.roles.map(role => `${PARAMETER_ROLE_LABELS[role] || role} × ${roleCounts[role]}`);
  const placement = Object.entries(placements)
    .map(([key, count]) => `${key} × ${count}`).join('、');
  const partial = roles.state === 'partial'
    ? `；另有 ${roles.unprojected_observation_count} 条观测无法投影参数名` : '';
  return `参数角色 ${parts.join(' · ')}（共 ${roles.parameter_count} 个；位置 ${placement}）${partial}；角色由参数名形状推断，不代表值可控`;
}

function activeProbeSummaryCard(activeProbe, parameterRoles) {
  const safeCount = value => Number.isSafeInteger(value) && value >= 0 && value <= 100000 ? value : null;
  if (!activeProbe || typeof activeProbe !== 'object' || Array.isArray(activeProbe))
    return { section: 'detail', name: '有界黑盒探测 · SQL', state: 'invalid',
      status: '回执不完整', detail: '任务内摘要缺失必要类型或安全字段；不据此判断扫描结果。' };
  const fixtureProfile = activeProbe.fixture_profile ?? 'active_probe_sql_get_v1';
  const fixtureLane = fixtureProfile === 'active_probe_sql_get_v1' ? 'SQL GET' :
    fixtureProfile === 'active_probe_sql_post_v1' ? 'SQL POST' : null;
  const cardName = `有界黑盒探测 · ${fixtureLane || 'SQL'}`;
  const counts = activeProbe.counts;
  const countKeys = ['routes','planned','sent','blocked','adapter_required','candidate',
    'clean','abstain','confirmed_positive'];
  const safeCounts = counts && typeof counts === 'object' && !Array.isArray(counts) &&
    Object.keys(counts).length === countKeys.length && countKeys.every(key =>
      Object.hasOwn(counts, key) && safeCount(counts[key]) !== null);
  const promotion = activeProbe.promotion;
  const typedEvidence = activeProbe.typed_effect_evidence;
  const hasExactKeys = (value, keys) => value && typeof value === 'object' &&
    !Array.isArray(value) && Object.keys(value).length === keys.length &&
    keys.every(key => Object.hasOwn(value, key));
  const typedEvidenceValid = activeProbe.schema_version === 'bba-task-active-probe-summary-v1'
    ? !Object.hasOwn(activeProbe, 'typed_effect_evidence')
    : activeProbe.schema_version === 'bba-task-active-probe-summary-v2' &&
      (activeProbe.evaluation_status !== 'evaluator_confirmed_positive'
        ? typedEvidence === null
        : (() => {
          const rowKeys = ['candidate','reference','replay','negative'];
          const checkKeys = ['candidate_exceeds_reference','replay_stable',
            'matched_reference_clean','matched_negative_clean','fresh_reset',
            'task_browser_receipts_complete'];
          const roleKeys = ['reset','reference','candidate','replay','negative'];
          const counts = typedEvidence?.row_counts;
          const checks = typedEvidence?.checks;
          const roles = typedEvidence?.role_receipts;
          const actionIds = activeProbe.action_ids;
          const evidenceHashes = activeProbe.evidence_sha256;
          const evidenceByAction = Array.isArray(actionIds) && Array.isArray(evidenceHashes) &&
            actionIds.length === evidenceHashes.length
            ? new Map(actionIds.map((id,index) => [id,evidenceHashes[index]])) : new Map();
          return typedEvidence?.schema_version === 'bba-sql-row-count-evidence-v1' &&
            typedEvidence?.oracle_name === 'codex_vuln_lab_sql_injection_v3' &&
            typedEvidence?.decision === 'confirmed_positive' &&
            hasExactKeys(typedEvidence, ['schema_version','oracle_name','decision',
              'row_counts','checks','role_receipts']) &&
            hasExactKeys(counts, rowKeys) && rowKeys.every(key => safeCount(counts[key]) !== null) &&
            counts.candidate > counts.reference && counts.replay === counts.candidate &&
            counts.negative <= counts.reference && hasExactKeys(checks, checkKeys) &&
            checkKeys.every(key => checks[key] === true) && hasExactKeys(roles, roleKeys) &&
            roleKeys.every(role => hasExactKeys(roles[role], ['action_id','evidence_sha256']) &&
              typeof roles[role].action_id === 'string' && roles[role].action_id.length > 0 &&
              /^[0-9a-f]{64}$/.test(roles[role].evidence_sha256) &&
              evidenceByAction.get(roles[role].action_id) === roles[role].evidence_sha256);
        })());
  const valid = ['bba-task-active-probe-summary-v1','bba-task-active-probe-summary-v2']
    .includes(activeProbe.schema_version) && typedEvidenceValid &&
    activeProbe.scanner_schema_version === 'sift-lab-active-scan-v1' &&
    fixtureLane !== null &&
    safeCounts && counts.routes <= 8 && counts.planned <= 8 && counts.sent <= 64 &&
    counts.confirmed_positive <= counts.sent && counts.sent <= 8 &&
    activeProbe.finding_status === 'not_evaluated' && activeProbe.model_detection_claim === false &&
    activeProbe.accuracy_evaluated === false && activeProbe.reset_verified === true &&
    activeProbe.raw_requests_persisted === false && activeProbe.raw_responses_persisted === false &&
    promotion && promotion.training === false && promotion.memory === false &&
    promotion.payload_catalog === false && promotion.vulnerability_claim === false &&
    ((activeProbe.evaluation_status === 'evaluator_confirmed_positive' &&
        counts.confirmed_positive > 0) ||
      (activeProbe.evaluation_status === 'matched_negative' &&
        counts.confirmed_positive === 0 && counts.candidate === 0) ||
      (activeProbe.evaluation_status === 'candidate_only' &&
        counts.confirmed_positive === 0 && counts.candidate > 0));
  const statuses = {
    evaluator_confirmed_positive: ['observed','夹具正向对照通过'],
    matched_negative: ['observed','未见夹具正向效果'],
    candidate_only: ['partial','观察到候选差异'],
  };
  const [state,status] = valid && statuses[activeProbe.evaluation_status]
    ? statuses[activeProbe.evaluation_status] : ['invalid','回执不完整'];
  const typedEvidenceDetail = typedEvidenceValid &&
    activeProbe.schema_version === 'bba-task-active-probe-summary-v2' &&
    activeProbe.evaluation_status === 'evaluator_confirmed_positive'
    ? `SQL 结果行数：参考 ${typedEvidence.row_counts.reference} → 候选 ${typedEvidence.row_counts.candidate} → 重放 ${typedEvidence.row_counts.replay}；匹配阴性 ${typedEvidence.row_counts.negative}`
    : '';
  const parameterDetail = parameterRoleSummary(parameterRoles);
  const parameterSuffix = parameterDetail ? `；${parameterDetail}` : '';
  return { section: 'detail', name: cardName, state, status, typedEvidenceDetail,
    parameterDetail,
    detail: valid
      ? `路由 ${counts.routes} · 计划 ${counts.planned} · 已发 ${counts.sent} · typed 正向 ${counts.confirmed_positive}${typedEvidenceDetail ? `；${typedEvidenceDetail}；fresh reset 与 Chromium 角色回执通过` : ''}${parameterSuffix}；仅隔离夹具效果，不是网站漏洞结论，模型准确率未评估。`
      : '任务内摘要缺失必要类型或安全字段；不据此判断扫描结果。' };
}

function activeProbeSummaryHistoryValid(summaries, report) {
  if (!Array.isArray(summaries) || summaries.length === 1) return true;
  if (summaries.length !== 2) return false;
  const [first, second] = summaries;
  const taskId = report?.task_id;
  const sameTask = typeof taskId === 'string' && taskId.length > 0 &&
    first?.task_id === taskId && second?.task_id === taskId;
  const sameProfile = (first?.fixture_profile ?? 'active_probe_sql_get_v1') ===
    (second?.fixture_profile ?? 'active_probe_sql_get_v1');
  if (!sameTask || !sameProfile ||
      !['active_probe_sql_get_v1','active_probe_sql_post_v1'].includes(first?.fixture_profile ?? 'active_probe_sql_get_v1') ||
      typeof first?.session_id !== 'string' || !first.session_id ||
      typeof second?.session_id !== 'string' || !second.session_id ||
      first.session_id === second.session_id ||
      !/^[0-9a-f]{64}$/.test(first?.preflight_sha256 || '') ||
      !/^[0-9a-f]{64}$/.test(second?.preflight_sha256 || '') ||
      !/^[0-9a-f]{64}$/.test(first?.plan_receipt_sha256 || '') ||
      !/^[0-9a-f]{64}$/.test(second?.plan_receipt_sha256 || '') ||
      first.preflight_sha256 === second.preflight_sha256 ||
      first.plan_receipt_sha256 === second.plan_receipt_sha256) return false;
  const rebounds = Array.isArray(report?.sql_feedback_preflight_rebounds)
    ? report.sql_feedback_preflight_rebounds.filter(row => row?.task_id === taskId) : [];
  const feedbackPlans = Array.isArray(report?.abstract_feedback_plan_receipts)
    ? report.abstract_feedback_plan_receipts.filter(row => row?.task_id === taskId) : [];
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

function injectionSurfaceNote(value) {
  // Second half of "where could this be reached", and deliberately a *separate* sentence:
  // the surfaces come from a static review of the page's own scripts, so chain它们 to the
  // parameter classes would assert a dataflow nothing here measured.
  if (!value || typeof value !== 'object' || Array.isArray(value)) return '';
  if (value.linkage_to_parameters !== 'not_established' ||
      value.runtime_effect !== 'not_evaluated' || value.finding_authority !== false ||
      value.raw_source_included !== false) return '；注入面投影越界，未据此展示';
  const labels = { dom_markup_write: 'DOM 标记写入',
    prototype_member_write: '原型成员写入', prototype_set_operation: 'setPrototypeOf 操作' };
  if (value.state === 'not_observed') return '；注入面未记录（不等于没有写入点）';
  const counts = value.surface_counts;
  if (!counts || typeof counts !== 'object' || Array.isArray(counts)) return '';
  const parts = [];
  for (const [surface, count] of Object.entries(counts)) {
    if (!labels[surface] || !Number.isSafeInteger(count) || count < 1) {
      return '；注入面投影越界，未据此展示';
    }
    parts.push(`${labels[surface]} ×${count}`);
  }
  if (!parts.length) return '';
  return `；注入面（静态源码评审）：${parts.join('、')}，与本参数类未建立数据流关联`;
}

const REPOSITORY_KIND_LABELS = { taint_path: '跨文件数据流', logic_rule: '逻辑规则',
  business_contract: '业务合同' };

function repositoryEvidenceCard(report) {
  // The whitebox half carries three candidate kinds plus, since schema v4, per-path guard
  // context.  The report and the model context both show them; without this card the panel
  // was the only surface that stayed silent about the deepest prior investment.
  const repo = report?.analysis_evidence?.repository;
  if (!repo || typeof repo !== 'object' || Array.isArray(repo)) return null;
  if (repo.state === undefined || repo.state === 'not_observed') return null;
  const refs = Array.isArray(repo.candidate_refs) ? repo.candidate_refs : null;
  const boundariesOk = repo.deployment_binding === 'not_established' &&
    repo.website_association === 'not_established' && repo.finding_authority === false;
  if (!boundariesOk || refs === null) {
    return { section: 'detail', name: '源码静态证据 · 白盒', state: 'invalid',
      status: '投影不符合契约',
      detail: '源码静态证据投影越界（部署/站点绑定或结论权限被升级），未据此展示任何结论。' };
  }
  // Cross-file call bindings are argument-matching observations, never a dataflow proof.
  // If the projection upgraded them, the card refuses rather than rendering a stronger claim.
  const callBindings = repo.cross_file_call_bindings;
  if (callBindings !== undefined) {
    const callBindingsOk = callBindings && typeof callBindings === 'object' &&
      !Array.isArray(callBindings) &&
      callBindings.binding_semantics === 'argument_binding_observation_not_dataflow_proof' &&
      callBindings.dataflow === 'not_proven' && callBindings.finding_authority === false;
    if (!callBindingsOk) {
      return { section: 'detail', name: '源码静态证据 · 白盒', state: 'invalid',
        status: '投影不符合契约',
        detail: '源码静态证据把跨文件参数绑定升级成了数据流结论，未据此展示任何内容。' };
    }
  }
  // The route inventory is a bounded FastAPI route/handler list, never a deployment binding.
  // A malformed schema (or any sign it was upgraded) makes the card refuse.
  const routeInventory = repo.route_inventory;
  if (routeInventory !== undefined && routeInventory !== null) {
    const routeInventoryOk = typeof routeInventory === 'object' &&
      !Array.isArray(routeInventory) &&
      routeInventory.schema === 'bba-python-fastapi-route-inventory-v1';
    if (!routeInventoryOk) {
      return { section: 'detail', name: '源码静态证据 · 白盒', state: 'invalid',
        status: '投影不符合契约',
        detail: '源码静态证据把路由清单投影成了无法识别的形状，未据此展示任何内容。' };
    }
    // A route inventory belongs to one source snapshot (the exporter already refuses a
    // mismatch).  Rendering routes from a *different* snapshot next to this selection would
    // silently attribute them to files nobody reviewed here.
    if (routeInventory.selection_sha256 !== undefined &&
        routeInventory.selection_sha256 !== repo.selection_sha256) {
      return { section: 'detail', name: '源码静态证据 · 白盒', state: 'invalid',
        status: '投影不符合契约',
        detail: '源码静态证据的路由清单来自不同源码快照，未据此展示任何内容。' };
    }
  }
  const counts = {};
  let guards = 0;
  let shared = 0;
  let noShared = 0;
  let guardUntruncated = true;
  let mitigationUnassessed = true;
  let contracts = 0;
  let contractsUnordered = true;
  let malformed = 0;
  for (const row of refs) {
    if (!row || typeof row !== 'object' || Array.isArray(row)) { malformed += 1; continue; }
    if (!Object.prototype.hasOwnProperty.call(REPOSITORY_KIND_LABELS, row.kind)) {
      malformed += 1;
      continue;
    }
    counts[row.kind] = (counts[row.kind] || 0) + 1;
    if (row.kind === 'business_contract') {
      contracts += 1;
      if (row.coordinate_binding !== 'unordered_evidence_span_set' ||
          row.ordered_dataflow !== 'not_proven') contractsUnordered = false;
      continue;
    }
    if (row.kind !== 'taint_path' || row.guard_structure === undefined) continue;
    const structure = row.guard_structure;
    if (!structure || typeof structure !== 'object' || Array.isArray(structure)) {
      malformed += 1;
      continue;
    }
    const relations = structure.path_definition_relations;
    if (!relations || typeof relations !== 'object' || Array.isArray(relations)) {
      malformed += 1;
      continue;
    }
    guards += 1;
    if (structure.mitigation_assessment !== 'not_evaluated') mitigationUnassessed = false;
    if (structure.relations_truncated !== false) guardUntruncated = false;
    if (Number.isSafeInteger(relations.shared_definition)) shared += relations.shared_definition;
    if (Number.isSafeInteger(relations.no_shared_definition)) {
      noShared += relations.no_shared_definition;
    }
  }
  if (malformed) {
    return { section: 'detail', name: '源码静态证据 · 白盒', state: 'invalid',
      status: '投影不符合契约',
      detail: '源码静态证据含无法识别的候选字段，未据此展示任何结论。' };
  }
  // A guard is control context, never a mitigation verdict; an unordered span set is never
  // a dataflow path.  Either of those being upgraded makes the card refuse rather than
  // quietly render a stronger claim.
  if (!mitigationUnassessed || !contractsUnordered) {
    return { section: 'detail', name: '源码静态证据 · 白盒', state: 'invalid',
      status: '投影不符合契约',
      detail: '源码静态证据把 guard 或业务跨度集升级成了结论，未据此展示任何内容。' };
  }
  const total = Object.values(counts).reduce((sum, value) => sum + value, 0);
  if (!total) {
    return { section: 'detail', name: '源码静态证据 · 白盒', state: 'partial',
      status: '未记录到源码候选',
      detail: '本次源码评审未记录到静态候选；这不等于代码没有问题，也不等于已检查完备。' };
  }
  const parts = [];
  for (const [kind, label] of Object.entries(REPOSITORY_KIND_LABELS)) {
    if (counts[kind]) parts.push(`${label} ${counts[kind]}`);
  }
  let detail = `已记录静态候选：${parts.join(' · ')}`;
  if (guards) {
    detail += `；guard 关系 ${guards} 条路径（定义重叠 ${shared} / 不重叠 ${noShared}），` +
      '语义缓解未评估';
    if (!guardUntruncated) detail += '，且关系已截断';
  }
  if (contracts) {
    detail += '；业务合同为无序跨度集，数据流未证明';
  }
  if (callBindings && callBindings.state === 'observed' &&
      Number.isSafeInteger(callBindings.binding_count) && callBindings.binding_count > 0) {
    const withEdges = Number.isSafeInteger(callBindings.bindings_with_parameter_edges)
      ? callBindings.bindings_with_parameter_edges : 0;
    detail += `；跨文件参数绑定 ${callBindings.binding_count} 条（带参数边 ${withEdges}），` +
      '仅为参数匹配观测，数据流未证明';
  }
  if (routeInventory && routeInventory.state === 'observed' &&
      Number.isSafeInteger(routeInventory.candidate_count) && routeInventory.candidate_count > 0) {
    detail += `；静态路由 ${routeInventory.candidate_count} 条，不是部署绑定`;
  }
  detail += '；部署与站点绑定未建立，不表示漏洞。';
  return {
    section: 'detail', name: '源码静态证据 · 白盒',
    state: repo.coverage === 'partial' ? 'partial' : 'observed',
    status: repo.coverage === 'partial' ? '部分覆盖' : '已记录静态候选',
    detail,
  };
}

function dependencyEvidenceCard(report) {
  const deps = report?.analysis_evidence?.dependencies;
  if (!deps || typeof deps !== 'object' || Array.isArray(deps)) return null;
  if (deps.state === undefined || deps.state === 'not_observed') return null;
  const matches = Array.isArray(deps.matches) ? deps.matches : null;
  const boundariesOk = deps.reachable === 'not_established' &&
    deps.runtime_effect === 'not_evaluated' && deps.finding_authority === false;
  if (!boundariesOk || matches === null) {
    return { section: 'detail', name: '依赖版本清单', state: 'invalid',
      status: '投影不符合契约',
      detail: '依赖清单把版本匹配升级成了可达性或结论，未据此展示任何内容。' };
  }
  const detail = matches.length
    ? `已记录 ${matches.length} 条精确版本匹配；本地目录只覆盖少量有来源记录的 npm 精确版本对，` +
      '运行时可达未评估，不表示漏洞。'
    : '未记录到命中本地目录的精确版本对；目录很小，这不等于依赖没有已知问题。';
  return {
    section: 'detail', name: '依赖版本清单', state: matches.length ? 'observed' : 'partial',
    status: matches.length ? '已记录版本匹配' : '未命中本地目录',
    detail,
  };
}

function parameterLocalizationCard(parameterRoles, injectionSurfaces) {
  // A role names a *class* of parameter, never the parameter itself, and it is a shape
  // heuristic rather than a semantic fact.  The card exists so the user can see where the
  // investigation is pointed even before any probe has run -- for example after browsing
  // and replaying requests in their own logged-in session.
  const detail = parameterRoleSummary(parameterRoles);
  if (!detail) return null;
  if (detail.startsWith('参数角色投影不完整')) {
    return { section: 'detail', name: '参数定位 · 名字形状', state: 'invalid',
      status: '投影不符合契约', detail: `${detail}；不据此判断任何参数。` };
  }
  // Nothing was projected, so there is nothing to point at.  The report still says why
  // ("not recorded" is not "no parameters"); a panel card here would only add noise and
  // would risk the reader taking an empty card for a clean result.
  if (parameterRoles.state === 'not_observed') return null;
  const state = parameterRoles.state === 'partial' ? 'partial' : 'observed';
  const evidence = parameterRoles.locator_evidence;
  let sourceNote = '；来源未记录';
  if (evidence && typeof evidence === 'object' && !Array.isArray(evidence)) {
    const sources = evidence.signed_sources;
    const probes = evidence.probe_actions;
    const replays = evidence.replay_observations;
    const consistent = Number.isSafeInteger(sources) && sources > 0 &&
      Number.isSafeInteger(probes) && probes >= 0 && Number.isSafeInteger(replays) &&
      replays >= 0 && probes + replays === sources && evidence.finding_authority === false;
    sourceNote = consistent
      ? `；来源 ${sources} 条（探测 ${probes}、重放 ${replays}）`
      : '；来源计数不一致';
  }
  return {
    section: 'detail', name: '参数定位 · 名字形状', state,
    status: parameterRoles.state === 'partial' ? '部分参数名未记录' : '已定位参数类',
    detail: `${detail}${sourceNote}${injectionSurfaceNote(injectionSurfaces)}；这是定位线索，不是漏洞结论，也不是发送许可。`,
  };
}

function taskCapabilityPresentation(events, report, pageCandidate) {
  const rows = Array.isArray(events) ? events.filter(row => row && typeof row === 'object' && !Array.isArray(row)) : [];
  const safeCount = value => Number.isSafeInteger(value) && value >= 0 && value <= 100000 ? value : null;
  const count = type => rows.filter(row => row.type === type).length;
  const evidence = report?.analysis_evidence && typeof report.analysis_evidence === 'object'
    ? report.analysis_evidence : {};
  const source = evidence.source && typeof evidence.source === 'object' ? evidence.source : {};
  const http = evidence.http && typeof evidence.http === 'object' ? evidence.http : {};
  const browserActions = evidence.browser_actions && typeof evidence.browser_actions === 'object'
    ? evidence.browser_actions : {};
  const interceptions = evidence.http_interception && typeof evidence.http_interception === 'object'
    ? evidence.http_interception : {};
  const modelReceipts = Array.isArray(report?.model_receipts) ? report.model_receipts : [];
  const modelForwardCount = slot => {
    const receipts = modelReceipts.filter(row => row && row.slot === slot);
    if (!receipts.length) return 0;
    const values = receipts.map(row => safeCount(row.forward_count));
    return values.some(value => value === null) ? null : values.reduce((sum, value) => sum + value, 0);
  };
  const aForward = modelForwardCount('A');
  const bForward = modelForwardCount('B');
  const currentPageCandidate = latestPageCandidate(report, pageCandidate);
  const currentReceipt = currentPageCandidate.receipt;
  const aPreflight = currentReceipt?.model_a_preflight && typeof currentReceipt.model_a_preflight === 'object'
    ? currentReceipt.model_a_preflight : null;
  const pageCandidateForwards = safeCount(currentReceipt?.forward_count);
  const pageCandidateId = typeof currentReceipt?.model_id === 'string' &&
    /^[A-Za-z0-9_.:@-]{1,96}$/.test(currentReceipt.model_id) ? currentReceipt.model_id : null;
  const aReadiness = typeof aPreflight?.readiness === 'string' &&
    /^[A-Za-z0-9_.:-]{1,80}$/.test(aPreflight.readiness) ? aPreflight.readiness : '状态未登记';
  const aReadinessLabels = {
    blocked_input_vocabulary_and_untrained_rows: '新网页词表 / 新增坐标未训练，Model A 未运行',
    blocked_input_vocabulary: '网页输入词表不兼容，Model A 未运行',
    quarantined_untrained_collector_coordinates: '网页采集坐标尚未训练，Model A 未运行',
    preflight_only_no_forward: '预检完成，Model A 尚未前向',
  };
  const aReadinessLabel = Object.hasOwn(aReadinessLabels, aReadiness)
    ? aReadinessLabels[aReadiness] : '预检状态未登记';
  const aReadinessBlocked = aReadiness.startsWith('blocked') ||
    aReadiness === 'quarantined_untrained_collector_coordinates';
  const receiptCount = (field, fallbackType) => Array.isArray(report?.[field]) ? report[field].length : count(fallbackType);
  const deepseekChat = receiptCount('deepseek_chat_receipts', 'deepseek_chat_completed');
  const deepseekPlans = receiptCount('deepseek_agent_plan_receipts', 'deepseek_agent_plan_completed');
  const deepseekTools = receiptCount('deepseek_agent_tool_receipts', 'deepseek_agent_tool_completed');
  const deepseekFailures = (Array.isArray(report?.deepseek_agent_tool_failures)
    ? report.deepseek_agent_tool_failures.length : count('deepseek_agent_tool_failed')) +
    (Array.isArray(report?.deepseek_agent_plan_failures)
      ? report.deepseek_agent_plan_failures.length : count('deepseek_agent_plan_failed'));
  const sourceCaptures = safeCount(source.capture_count) ?? 0;
  const httpCount = safeCount(http.observation_count) ?? 0;
  const domActionCount = safeCount(browserActions.action_count) ?? 0;
  const interceptCount = safeCount(interceptions.request_count) ?? 0;
  const cpgCounts = Array.isArray(source.captures) ? source.captures.reduce((totals, capture) => {
    const counts = capture?.cpg_status_counts;
    if (!counts || typeof counts !== 'object' || Array.isArray(counts)) return totals;
    for (const [key, value] of Object.entries(counts)) {
      const number = safeCount(value);
      if (number !== null && ['projected', 'unavailable', 'unknown'].includes(key)) totals[key] += number;
    }
    return totals;
  }, { projected: 0, unavailable: 0, unknown: 0 }) : { projected: 0, unavailable: 0, unknown: 0 };
  const oracleStatus = ['not_evaluated', 'candidate', 'confirmed_positive', 'matched_negative',
    'incomplete', 'blocked'].includes(report?.verdict?.status) ? report.verdict.status : 'not_evaluated';
  const oracleLabel = oracleStatusLabel(oracleStatus);
  const actionCount = count('action_observed');
  const feedbackPlans = receiptCount('abstract_feedback_plan_receipts', 'abstract_feedback_plan');
  const modelAState = aForward === null ? 'invalid' :
    aReadinessBlocked ? 'blocked' :
      aForward > 0 || safeCount(aPreflight?.forward_count) > 0 ? 'observed' : 'pending';
  const aHasForward = (aForward ?? 0) > 0 || (safeCount(aPreflight?.forward_count) ?? 0) > 0;
  const modelADetail = aForward === null ? 'A 前向回执字段异常' : aPreflight
    ? `任务内 A forward ${aForward} · ${aReadinessLabel} · 预检 forward ${safeCount(aPreflight.forward_count) ?? '未知'}`
    : `任务内 A forward ${aForward} · 本任务无网页输入预检回执`;
  const modelBState = bForward === null || currentPageCandidate.state === 'invalid' ? 'invalid' :
    currentPageCandidate.state === 'failed' ? 'failed' :
      currentPageCandidate.state === 'input_rejected' ? 'input_rejected' :
        currentPageCandidate.state === 'unverified' ? 'unverified' :
          (bForward > 0 || currentPageCandidate.state === 'forwarded') ? 'observed' : 'pending';
  const modelBStatus = modelBState === 'observed'
    ? (currentPageCandidate.state === 'forwarded' ? '已前向' : '有历史前向；本页未前向')
    : modelBState === 'failed' ? '本页路径失败'
      : modelBState === 'input_rejected' ? '本页输入拒绝'
        : modelBState === 'invalid' ? '回执异常'
          : modelBState === 'unverified' ? '本页关联未确认' : '未运行';
  const modelBDetail = modelBState === 'invalid' ? '本页 Model B 捕获关联或前向回执字段异常；状态未确认' :
    modelBState === 'failed' ? `任务内 B forward ${bForward} · 最新页面候选/预检失败：${currentPageCandidate.failure}` :
      modelBState === 'input_rejected' ? `任务内 B forward ${bForward} · 最新页面 Model B 候选前向 0 次；${currentPageCandidate.rejected} 个脚本输入被拒绝，不视为模型检测结果` :
        modelBState === 'unverified' ? '缺少可唯一绑定的最新页面捕获与任务 ID；网页候选状态未确认' :
          modelBState === 'pending' && currentPageCandidate.state === 'missing'
            ? `任务内 B forward ${bForward} · 最新页面没有 Model B 完成或失败回执，状态未确认 · 准确率未验收`
            : `任务内 B forward ${bForward} · ${currentPageCandidate.state === 'forwarded'
              ? `最新页面 ${pageCandidateId || '模型身份未登记'} forward ${pageCandidateForwards}`
              : '最新页面尚无候选前向'} · 准确率未验收`;

  const deepseekCard = { section: 'primary', name: 'DeepSeek Agent', state: deepseekChat + deepseekPlans + deepseekTools > 0 ? 'observed' : 'pending',
      status: deepseekChat + deepseekPlans + deepseekTools > 0 ? '有同任务回执' : '无回执',
      detail: `对话 ${deepseekChat} · 计划 ${deepseekPlans} · 工具完成 ${deepseekTools} · 失败 ${deepseekFailures}` };
  const browserCard = { section: 'primary', name: 'Chromium 页面观察', state: sourceCaptures + httpCount + domActionCount + interceptCount > 0 ? 'observed' : 'pending',
      status: sourceCaptures + httpCount + domActionCount + interceptCount > 0 ? '已观察' : '无回执',
      detail: `源码捕获 ${sourceCaptures} · HTTP ${httpCount} · DOM 交互 ${domActionCount} · 拦截请求 ${interceptCount}（均非漏洞结论）` };
  const modelState = modelAState === 'invalid' || modelBState === 'invalid' ? 'invalid' :
    modelAState === 'blocked' && modelBState === 'observed' ? 'partial' :
      modelAState === 'blocked' ? 'blocked' :
        modelAState === 'observed' && modelBState === 'observed' ? 'observed' :
          modelAState === 'pending' && modelBState === 'pending' ? 'pending' : 'partial';
  const modelCard = { section: 'primary', name: 'Model A + B · 同任务回执', state: modelState,
    status: `A ${modelAState === 'blocked' ? '输入阻断' : modelAState === 'invalid' ? '回执异常' : aHasForward ? '已前向' : '未运行'} · B ${modelBStatus}`,
    detail: `${modelADetail} · ${modelBDetail}` };
  const oracleCard = { section: 'primary', name: '独立验证', state: oracleStatus === 'not_evaluated' ? 'not_evaluated' : 'observed',
      status: oracleLabel, detail: `${Array.isArray(report?.oracle_observations) ? report.oracle_observations.length : 0} 条 oracle 观测；只按独立报告状态展示` };
  const whiteboxHead = currentReceipt?.whitebox_head && typeof currentReceipt.whitebox_head === 'object' &&
    !Array.isArray(currentReceipt.whitebox_head) ? currentReceipt.whitebox_head : null;
  const whiteboxContractOk = Boolean(whiteboxHead) && whiteboxHead.head_role === 'whitebox_logic_pair' &&
    whiteboxHead.model_id === 'pg588-v5-single-graph' && whiteboxHead.device === 'cpu' &&
    whiteboxHead.training === false && whiteboxHead.promotion_allowed === false &&
    whiteboxHead.accuracy_evaluated === false && whiteboxHead.finding_authority === false &&
    whiteboxHead.execution_granted === false;
  const whiteboxForwards = whiteboxContractOk ? safeCount(whiteboxHead.forward_count) : null;
  const whiteboxRejected = whiteboxContractOk && Array.isArray(whiteboxHead.scripts)
    ? whiteboxHead.scripts.filter(row => row?.status === 'input_rejected').length : 0;
  const whiteboxReasonLabels = {
    source_capacity_exceeded: '\u9875\u9762\u811a\u672c\u8d85\u51fa\u767d\u76d2\u5934\u8f93\u5165\u4e0a\u9650',
    whitebox_projection_rejected: '\u533f\u540d CPG \u6295\u5f71\u88ab\u62d2\u7edd',
    whitebox_unrepresented_relation: '\u5b58\u5728\u672a\u5efa\u6a21\u7684\u5173\u7cfb\u8fb9',
    whitebox_identity_mismatch: 'checkpoint \u8eab\u4efd\u4e0d\u5339\u914d',
    whitebox_actual_forward_invalid: '\u524d\u5411\u8f93\u51fa\u65e0\u6548',
    whitebox_worker_timeout: '\u767d\u76d2\u5934\u8fdb\u7a0b\u8d85\u65f6',
    whitebox_worker_failed: '\u767d\u76d2\u5934\u8fdb\u7a0b\u5931\u8d25',
    whitebox_worker_protocol_error: '\u767d\u76d2\u5934\u56de\u6267\u683c\u5f0f\u9519\u8bef',
    whitebox_receipt_binding_mismatch: '\u767d\u76d2\u5934\u56de\u6267\u7ed1\u5b9a\u4e0d\u4e00\u81f4',
  };
  const whiteboxState = !whiteboxHead ? 'pending'
    : !whiteboxContractOk ? 'invalid'
      : whiteboxHead.status === 'unavailable' ? 'blocked'
        : (whiteboxForwards ?? 0) > 0 ? 'observed' : 'blocked';
  const whiteboxStatus = whiteboxState === 'observed' ? '\u5df2\u524d\u5411'
    : whiteboxState === 'blocked' ? (whiteboxHead?.status === 'unavailable'
      ? '\u672a\u8fd0\u884c' : '\u672a\u524d\u5411')
      : whiteboxState === 'invalid' ? '\u56de\u6267\u5f02\u5e38' : '\u672a\u8bb0\u5f55';
  const whiteboxDetail = whiteboxState === 'observed'
    ? `\u767d\u76d2\u903b\u8f91\u5bf9\u5934\uff08\u533f\u540d CPG + guard/\u4e1a\u52a1\u5408\u540c\uff09\u5df2\u771f\u5b9e\u524d\u5411 ${whiteboxForwards} \u6b21\uff0c\u811a\u672c\u88ab\u62d2\u7edd ${whiteboxRejected} \u4e2a\uff1b\u5206\u6570\u672a\u6821\u51c6\uff0c\u4e0d\u8868\u793a\u51c6\u786e\u7387\u6216\u6f0f\u6d1e\u7ed3\u8bba`
    : whiteboxState === 'blocked' && whiteboxHead?.status === 'unavailable'
      ? `\u767d\u76d2\u903b\u8f91\u5bf9\u5934\u672a\u8fd0\u884c\uff08${whiteboxReasonLabels[whiteboxHead.reason] || '\u672a\u767b\u8bb0\u539f\u56e0'}\uff09\uff1b\u4ec5\u8bb0\u5f55\u4e0d\u53ef\u7528`
      : whiteboxState === 'blocked' ? '\u767d\u76d2\u903b\u8f91\u5bf9\u5934 0 \u6b21\u524d\u5411\uff0c\u672a\u4ea7\u751f\u7ed3\u8bba'
        : whiteboxState === 'invalid' ? '\u767d\u76d2\u5934\u56de\u6267\u5b57\u6bb5\u6216\u6743\u9650\u6807\u5fd7\u4e0d\u7b26\u5408\u5951\u7ea6\uff0c\u72b6\u6001\u672a\u786e\u8ba4'
          : '\u8be5\u9875\u9762\u56de\u6267\u672a\u5305\u542b\u767d\u76d2\u5934\u8bb0\u5f55\uff0c\u72b6\u6001\u672a\u786e\u8ba4\uff08\u4e0d\u7b49\u4e8e\u672a\u8fd0\u884c\uff09';
  const whiteboxCard = { section: 'detail', name: 'Model W \u00b7 \u767d\u76d2\u903b\u8f91\u5bf9\u5934',
    state: whiteboxState, status: whiteboxStatus, detail: whiteboxDetail };

  const activeSummaries = Array.isArray(report?.active_probe_summaries)
    ? report.active_probe_summaries : [];
  const activeProbeCards = activeSummaries.map(summary =>
    activeProbeSummaryCard(summary, report?.parameter_roles));
  const activeProbe = activeProbeCards.at(-1);
  let activeProbeCard;
  if (!activeProbe) {
    activeProbeCard = { section: 'detail', name: '有界黑盒探测 · SQL GET/POST', state: 'pending',
      status: '本任务未运行', detail: '仅对已登记的隔离 SQL GET/POST 夹具开放；这不是任意网站扫描。' };
  } else if (activeSummaries.length > 1 &&
      !activeProbeSummaryHistoryValid(activeSummaries, report)) {
    activeProbeCard = { ...activeProbe, state: 'invalid', status: '回执不完整',
      detail: '探测轮次缺少完整的同任务反馈与 fresh-preflight 关联；不展示轮次结论。' };
  } else if (activeSummaries.length > 1 && activeProbeCards.some(card => card.state === 'invalid')) {
    activeProbeCard = { ...activeProbe, state: 'invalid', status: '回执不完整',
      detail: '至少一轮探测摘要缺少必要类型或安全字段；不展示轮次结论。' };
  } else if (activeSummaries.length > 1) {
    const rounds = activeProbeCards.map((card, index) => {
      const row = activeSummaries[index];
      const counts = row.counts;
      const effect = card.typedEvidenceDetail ? `；${card.typedEvidenceDetail}` : '';
      return `第 ${index + 1} 轮 ${card.status}（已发 ${counts.sent}，typed 正向 ${counts.confirmed_positive}${effect}）`;
    }).join(' → ');
    activeProbeCard = { ...activeProbe, status: `${activeProbe.status}（${activeSummaries.length} 轮）`,
      detail: `${rounds}。仅隔离夹具效果，不是网站漏洞结论，模型准确率未评估。` };
  } else {
    activeProbeCard = activeProbe;
  }
  const executionCard = { section: 'detail', name: '可信 adapter 动作', state: actionCount > 0 ? 'observed' : 'pending',
      status: actionCount > 0 ? '事件窗有回执' : '事件窗未见回执',
      detail: `已载入事件中的 adapter 动作签收 ${actionCount}` };
  const cpgCard = { section: 'detail', name: 'UCPG / 跨文件污点', state: cpgCounts.projected > 0 ? 'observed' : 'pending',
      status: cpgCounts.projected > 0 ? '有结构投影' : '无结构投影',
      detail: `CPG projected ${cpgCounts.projected} · unavailable ${cpgCounts.unavailable}` };
  const cveCard = { section: 'detail', name: 'CVE / 依赖扫描', state: 'not_evaluated', status: '本任务无回执',
      detail: '任务报告没有 CVE / SCA 扫描证据；不据此推断产品整体能力' };
  const latestFeedback = Array.isArray(events) ? [...events].reverse().find(row =>
    row?.type === 'abstract_feedback_plan' && typeof row.payload?._receipt_body_sha256 === 'string') : null;
  const followupObserved = Boolean(latestFeedback && events.some(row => row?.type === 'action_observed' &&
    row.payload?.plan_receipt_sha256 === latestFeedback.payload._receipt_body_sha256 &&
    row.payload?.receipt?.task_id === latestFeedback.payload.task_id));
  const feedbackActionUnchanged = latestFeedback?.payload?.action_changed === false &&
    ['ASSEMBLE', 'REPAIR'].includes(latestFeedback.payload?.plan?.action);
  const latestFeedbackAction = latestFeedback?.payload?.plan?.action;
  const feedbackAskedOrAbstained = ['ASK', 'ABSTAIN'].includes(latestFeedbackAction);
  const evaluatorDispatches = Array.isArray(events)
    ? events.filter(row => row?.type === 'matched_suite_preflight_rebound').length : 0;
  let feedbackPlanStatus;
  let feedbackPlanDetail;
  if (followupObserved) {
    feedbackPlanStatus = '一次后续动作已执行';
    feedbackPlanDetail = `反馈计划 ${feedbackPlans} · 已记录后续动作回执 · 漏洞判定未评估 · WAF 未评估`;
  } else if (evaluatorDispatches > 0) {
    feedbackPlanStatus = `模型未追加动作；独立对照 ${evaluatorDispatches} 项已执行`;
    feedbackPlanDetail = `反馈计划 ${feedbackPlans} · 模型未追加后续动作 · 独立对照已执行 ${evaluatorDispatches} 项 · WAF 未评估`;
  } else if (feedbackActionUnchanged) {
    feedbackPlanStatus = '动作未改变；已安全停止';
    feedbackPlanDetail = `反馈计划 ${feedbackPlans} · 动作未改变 · 系统未重复派发 · 漏洞判定未评估 · WAF 未评估`;
  } else if (feedbackAskedOrAbstained) {
    feedbackPlanStatus = latestFeedbackAction === 'ASK' ? '请求补充信息；已安全停止' : '已弃权；已安全停止';
    feedbackPlanDetail = `反馈计划 ${feedbackPlans} · ${latestFeedbackAction === 'ASK' ? '已请求补充信息' : 'DeepSeek 已弃权'} · 没有后续动作派发 · 漏洞判定未评估 · WAF 未评估`;
  } else {
    feedbackPlanStatus = feedbackPlans > 0 ? '仅有重规划回执' : '无重规划回执';
    feedbackPlanDetail = `反馈计划 ${feedbackPlans} · 尚无后续动作回执 · WAF 未评估`;
  }
  const feedbackPlanCard = { section: 'detail', name: '探针后反馈规划',
      state: followupObserved ? 'observed' : feedbackPlans > 0 ? 'partial' : 'pending',
      status: feedbackPlanStatus, detail: feedbackPlanDetail };
  const parameterCard = parameterLocalizationCard(report?.parameter_roles, report?.injection_surfaces);
  const repositoryCard = repositoryEvidenceCard(report);
  const dependencyCard = dependencyEvidenceCard(report);
  return [deepseekCard, browserCard, modelCard, oracleCard, whiteboxCard, executionCard, activeProbeCard,
    parameterCard, repositoryCard, dependencyCard, cpgCard, cveCard, feedbackPlanCard].filter(Boolean);
}

const presentationAPI = Object.freeze({ abstractPlanPresentation, abstractFeedbackPresentation,
  deepseekFailureSummary, browserCandidateFailureSummary, matchedSuiteOracleSummary, modelInputPresentation,
  taskCapabilityPresentation, userFacingAssistantText, terminalPreflightChatPresentation, httpHistoryObservationSummary,
  containsHttpLengthValueClaim, containsFailedPageSourceRetryAdvice, httpHistoryAnswerIncomplete,
  shouldUseHttpHistorySummaryFallback, preflightOutcomePresentation,
  taskStatusLabel, oracleStatusLabel, browserDialogResolutionSummary, browserDialogResolutionPresentations,
  isTaskChatProviderFailure, agentStopReceiptFallback,
  automationToolReceiptPresentations });
if (typeof module === 'object' && module.exports) module.exports = presentationAPI;
if (typeof globalThis === 'object') {
  Object.defineProperty(globalThis, 'BBAPlanPresentation', {
    value: presentationAPI,
    configurable: false,
    enumerable: false,
    writable: false,
  });
}
