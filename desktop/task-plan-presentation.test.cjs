'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { abstractPlanPresentation, abstractFeedbackPresentation, deepseekFailureSummary, browserCandidateFailureSummary, matchedSuiteOracleSummary, modelInputPresentation, taskCapabilityPresentation, userFacingAssistantText, terminalPreflightChatPresentation, httpHistoryObservationSummary, containsHttpLengthValueClaim, containsFailedPageSourceRetryAdvice, shouldUseHttpHistorySummaryFallback, preflightOutcomePresentation, taskStatusLabel, oracleStatusLabel, isTaskChatProviderFailure, agentStopReceiptFallback, automationToolReceiptPresentations, browserDialogResolutionPresentations } = require('./task-plan-presentation.js');

test('uses an honest local receipt when only the task-bound DeepSeek summary service fails', () => {
  assert.equal(isTaskChatProviderFailure(new Error('任务服务 HTTP 502：deepseek_http_error')), true);
  assert.equal(isTaskChatProviderFailure(new Error('任务服务 HTTP 503：deepseek_unavailable')), true);
  assert.equal(isTaskChatProviderFailure(new Error('任务服务 HTTP 502：deepseek_chat_requires_quiescent_task')), false);
  assert.equal(isTaskChatProviderFailure(new Error('任务 API http://127.0.0.1:8000 当前无法连接')), false);
  assert.equal(isTaskChatProviderFailure(new Error('任务服务 HTTP 503：deepseek_http_error')), false);

  const summary = agentStopReceiptFallback('tool_budget_exhausted', [
    { tool: 'analyze_current_page', status: 'completed', capture_id: 'PRIVATE' },
    { tool: 'inspect_http_history', status: 'failed', failure_class: 'PRIVATE' },
    { tool: 'untrusted_tool', status: 'completed' },
  ]);
  assert.equal(summary,
    '本轮工具回执：页面源码分析（已记录）、HTTP 历史整理（失败）。本轮工具调用次数已用完；下一项提议没有执行。DeepSeek 文字总结未能完成；详细结果仍在下方自动化面板和任务报告中。本轮没有新增独立验证结论。');
  assert.doesNotMatch(summary, /PRIVATE|untrusted_tool|capture_id|failure_class/);
  assert.match(agentStopReceiptFallback('planner_contract_rejected_after_tools', []), /没有可确认的工具回执/);
  assert.match(agentStopReceiptFallback('planner_provider_failed_after_tools', [
    { tool: 'navigate_safe_link', status: 'completed' },
  ]), /DeepSeek 后续规划请求失败；下一项提议没有执行/);
  assert.match(agentStopReceiptFallback('planner_provider_failed_after_tools', [
    { tool: 'run_authorized_preflight', status: 'completed' },
  ]), /授权靶场预检（已记录）/);
});

test('reconstructs only task-bound sanitized Agent tool receipts from durable events', () => {
  const taskId = 'task-local';
  const turnId = '00000000-0000-4000-8000-000000000001';
  const base = { task_id: taskId, turn_id: turnId, execution_authority: false, finding_authority: false };
  const events = [
    { sequence: 5, type: 'deepseek_agent_tool_completed', payload: { ...base,
      tool_name: 'run_authorized_preflight', classification: 'authorized_local_preflight_not_vulnerability_evidence',
      preflight_completion_basis: 'matched_control_oracle', private_value: 'DO_NOT_RENDER' } },
    { sequence: 2, type: 'deepseek_agent_tool_completed', payload: { ...base,
      tool_name: 'analyze_current_page', classification: 'static_surfaces_not_vulnerability_evidence',
      capture_id: 'PRIVATE_CAPTURE', analysis_input_sha256: 'PRIVATE_DIGEST' } },
    { sequence: 3, type: 'deepseek_agent_tool_completed', payload: { ...base,
      tool_name: 'inspect_http_history', classification: 'client_http_observation_not_vulnerability_evidence',
      observation_count: 12, included_count: 10, truncated: true, private_value: 'DO_NOT_RENDER' } },
    { sequence: 4, type: 'deepseek_agent_tool_completed', payload: { ...base,
      tool_name: 'navigate_safe_link', classification: 'same_origin_get_navigation_and_source_observation_not_vulnerability_evidence',
      source_capture_id: 'PRIVATE_SOURCE', link_id: 'link_1', capture_id: 'PRIVATE_DESTINATION' } },
    { sequence: 6, type: 'deepseek_agent_tool_failed', payload: { ...base,
      tool_name: 'run_authorized_preflight', failure_class: 'preflight_outcome_unknown', private_value: 'DO_NOT_RENDER' } },
    { sequence: 7, type: 'deepseek_agent_tool_failed', payload: { ...base,
      tool_name: 'analyze_current_page', failure_class: 'ATTACKER_CONTROLLED_TEXT' } },
    { sequence: 8, type: 'deepseek_agent_tool_completed', payload: { ...base,
      task_id: 'another-task', tool_name: 'analyze_current_page', classification: 'static_surfaces_not_vulnerability_evidence' } },
    { sequence: 9, type: 'deepseek_agent_tool_completed', payload: { ...base,
      tool_name: 'unknown_tool', classification: 'static_surfaces_not_vulnerability_evidence' } },
    { sequence: 10, type: 'deepseek_agent_tool_completed', payload: { ...base,
      tool_name: 'analyze_current_page', classification: 'static_surfaces_not_vulnerability_evidence',
      execution_authority: true } },
    { sequence: 11, type: 'deepseek_agent_tool_failed', payload: { ...base,
      tool_name: 'analyze_current_page', failure_class: 'constructor' } },
  ];

  const receipts = automationToolReceiptPresentations(events, taskId);
  assert.deepEqual(receipts.map(row => [row.sequence, row.toolName, row.state]), [
    [2, 'analyze_current_page', 'completed'],
    [3, 'inspect_http_history', 'completed'],
    [4, 'navigate_safe_link', 'completed'],
    [5, 'run_authorized_preflight', 'completed'],
    [6, 'run_authorized_preflight', 'failed'],
  ]);
  assert.match(receipts[1].detail, /12 条.*10 条.*截断/);
  assert.match(receipts[4].detail, /结果未知；不要重放/);
  assert.match(receipts[3].detail, /独立判定.*任务报告/);
  assert.ok(receipts.every(row => !/PRIVATE|DO_NOT_RENDER|ATTACKER_CONTROLLED_TEXT/.test(JSON.stringify(row))));
  assert.deepEqual(automationToolReceiptPresentations(events, 'missing-task'), []);
});

test('keeps preflight chat and automation summaries natural, non-duplicative, and status-accurate', () => {
  const feedback = preflightOutcomePresentation({
    actionCount: 2, evaluatorRoleDispatches: 0, feedbackActionsObserved: 1,
    feedbackAction: 'ASSEMBLE', feedbackStrategyChanged: true, taskStatus: 'partial',
    oracleStatus: 'not_evaluated', abstractPlanAction: 'ASSEMBLE',
  });
  assert.equal(feedback.assistantText,
    '授权靶场检查已结束：实际记录 2 个动作；反馈后的受控动作已在全新隔离会话中执行并记录；任务部分完成。尚未进行独立验证，不能确认漏洞。');
  assert.doesNotMatch(feedback.assistantText, /oracle|not_evaluated|partial|ASSEMBLE|REPAIR/);
  assert.equal((feedback.assistantText.match(/独立验证/g) || []).length, 1);

  const matched = preflightOutcomePresentation({
    actionCount: 7, evaluatorRoleDispatches: 6, feedbackActionsObserved: 0,
    feedbackAction: 'ASSEMBLE', feedbackStrategyChanged: true, taskStatus: 'completed',
    oracleStatus: 'confirmed_positive', abstractPlanAction: 'ASSEMBLE',
  });
  assert.match(matched.assistantText, /模型反馈选择了不同的受控策略（继续检查）；正负对照由独立评估流程另行执行/);
  assert.match(matched.assistantText, /独立验证通过：隔离靶场正负对照结果一致/);
  assert.doesNotMatch(matched.assistantText, /oracle|confirmed_positive|completed|REPAIR/);
  assert.equal((matched.assistantText.match(/独立验证/g) || []).length, 1);
  assert.match(matched.automationDetail, /首轮计划已通过受控适配器/);
});

test('keeps internal task and oracle enums out of user-facing status labels', () => {
  assert.equal(taskStatusLabel('partial'), '部分完成');
  assert.equal(taskStatusLabel('waiting_input'), '等待补充信息');
  assert.equal(taskStatusLabel('preflight'), '准备检查');
  assert.equal(oracleStatusLabel('not_evaluated'), '未评估');
  assert.equal(oracleStatusLabel('confirmed_positive'), '隔离靶场正向效果已确认');
  assert.equal(oracleStatusLabel('matched_negative'), '匹配阴性，未确认漏洞');
  assert.equal(oracleStatusLabel('unrecognized'), '状态未知');
  const cards = Object.fromEntries(taskCapabilityPresentation([], {
    verdict: { status: 'confirmed_positive' }, analysis_evidence: {},
  }, null).map(card => [card.name, card]));
  assert.equal(cards['独立验证'].status, '隔离靶场正向效果已确认');
  assert.doesNotMatch(cards['独立验证'].status, /confirmed_positive|not_evaluated|matched_negative/);
});

test('renders requested HTTP-history facts from the structured report, not model prose', () => {
  const report = { analysis_evidence: { http: {
    observation_count: 2, included_count: 2, truncated: false,
    recent_observations: [
      { method: 'GET', path_shape: '/other', status: 200,
        response_shape: { state: 'observed', content_type_class: 'json', declared_length_bucket: '256-1023', redirect_count: 0 } },
      { method: 'GET', path_shape: '/history-marker', status: 202,
        response_shape: { state: 'observed', content_type_class: 'html', declared_length_bucket: '0-255', redirect_count: 0 },
        raw_url: 'https://private.invalid/history-marker?token=SECRET', response_body: 'PRIVATE_BODY' },
    ],
  } } };
  const prompt = '请核对 /history-marker 的状态码与 HTML 响应类别。';
  assert.equal(httpHistoryObservationSummary(report, prompt),
    '任务 HTTP 历史记录：GET，/history-marker，状态码 202，响应类别 HTML。本轮未发送或重放请求。');
  assert.doesNotMatch(httpHistoryObservationSummary(report, prompt), /0–255|SECRET|PRIVATE_BODY|\/other/);
  assert.match(httpHistoryObservationSummary(report, '请核对 /history-marker 的长度和重定向。'), /声明长度区间 0–255 字节，未记录重定向/);
});

test('does not turn a missing route in a truncated history window into a negative finding', () => {
  const report = { analysis_evidence: { http: {
    observation_count: 28, included_count: 20, truncated: true,
    recent_observations: [{ method: 'GET', path_shape: '/other', status: 200 }],
  } } };
  const summary = httpHistoryObservationSummary(report, '检查 /not-seen 的请求。');
  assert.match(summary, /未找到 \/not-seen 的匹配记录/);
  assert.match(summary, /不能据此判断更早历史/);
  assert.match(summary, /未发送或重放请求/);
});

test('keeps a grounded DeepSeek answer or ASK and falls back when the answer adds numeric HTTP lengths', () => {
  const common = { usedTools: ['inspect_http_history'], preflightWasAttempted: false,
    httpHistoryCompleted: true };
  assert.equal(shouldUseHttpHistorySummaryFallback({ ...common,
    assistantContent: '观察到 GET /details 返回 200。' }), false);
  assert.equal(shouldUseHttpHistorySummaryFallback({ ...common,
    assistantContent: '还需要确认授权边界。' }), false);
  assert.equal(containsHttpLengthValueClaim('详情长度约256–1023字节'), true);
  assert.equal(containsHttpLengthValueClaim('长度尚未观测，不能判断。'), false);
  assert.equal(shouldUseHttpHistorySummaryFallback({ ...common,
    assistantContent: '详情页状态为200，长度约256–1023字节。' }), true);
  const repeatedFailureAdvice='页面源码采集失败，建议重新尝试采集页面源码后再继续分析。';
  assert.equal(containsFailedPageSourceRetryAdvice(repeatedFailureAdvice), true);
  assert.equal(containsFailedPageSourceRetryAdvice('已改读任务 HTTP 历史，不重试失败的页面源码采集。'), false);
  assert.equal(shouldUseHttpHistorySummaryFallback({ ...common, assistantContent: repeatedFailureAdvice,
    failedPageSourceRetryAdvice: true }), true);
  assert.equal(shouldUseHttpHistorySummaryFallback({ ...common,
    plannerFallback: 'plan_contract_rejected_after_tools',
    assistantContent: 'HTTP history was read.' }), true);
  assert.equal(shouldUseHttpHistorySummaryFallback({ ...common, assistantContent: '' }), true);
  assert.equal(shouldUseHttpHistorySummaryFallback({ ...common,
    preflightWasAttempted: true, assistantContent: '' }), false);
  assert.equal(shouldUseHttpHistorySummaryFallback({ ...common,
    usedTools: ['analyze_current_page'], assistantContent: '' }), false);
  assert.equal(shouldUseHttpHistorySummaryFallback({ ...common,
    httpHistoryCompleted: false, assistantContent: '' }), false);
});

test('uses task-bound page and script rows when a DeepSeek answer omits route-level observations', () => {
  const captureId = '2d393bbf-0595-4c9e-883d-5e8181962c8e';
  const report = { analysis_evidence: {
    source: { captures: [{ capture_id: captureId, page_path_shape: '/details', scripts: [
      { path_shape: '/details.js' },
    ] }] },
    http: { recent_observations: [
      { method: 'GET', path_shape: '/details', resource_type: 'mainFrame', status: 200,
        response_page_capture_id: captureId,
        response_shape: { state: 'observed', content_type_class: 'html' } },
      { method: 'GET', path_shape: '/details.js', resource_type: 'script', status: 200,
        response_shape: { state: 'observed', content_type_class: 'javascript' } },
    ] },
  } };
  const prompt = '核对详情文档及静态脚本实际观察到的状态码和媒体类型。';
  const summary = httpHistoryObservationSummary(report, prompt);
  assert.match(summary, /当前页面：GET，\/details，状态码 200，响应类别 HTML/);
  assert.match(summary, /同源静态脚本：GET，\/details\.js，状态码 200，响应类别 JavaScript/);
  assert.match(summary, /本轮未发送或重放请求/);

  const common = { usedTools: ['inspect_http_history'], preflightWasAttempted: false,
    httpHistoryCompleted: true, report, prompt };
  assert.equal(shouldUseHttpHistorySummaryFallback({ ...common,
    assistantContent: '详情页 /details 返回 200 HTML；静态脚本返回 200 JavaScript。' }), true);
  assert.equal(shouldUseHttpHistorySummaryFallback({ ...common,
    assistantContent: '当前页面 /details：状态码 200，HTML；静态脚本 /details.js：状态码 200，JavaScript。' }), false);
  assert.equal(shouldUseHttpHistorySummaryFallback({ ...common, preflightWasAttempted: true,
    assistantContent: '详情页 /details 返回 200 HTML。' }), false);
});

test('turns leaked planner enums into accurate user-facing Chinese without changing the finding boundary', () => {
  assert.equal(userFacingAssistantText('analyze_current_page -> run_authorized_preflight -> navigate_safe_link'),
    '分析当前页面 -> 授权本地预检 -> 同源安全导航');
  const reply = userFacingAssistantText('manual_replay_comparison: matched_prior_baseline; ' +
    'inspect_http_history saw client_observation_not_vulnerability_evidence, not_evaluated; typed oracle pending.');
  assert.equal(reply, '手工请求对照: 已与先前基线匹配; 查看 HTTP 历史 saw 浏览器端观察（不是漏洞证据）, 尚未评估; 独立验证器 pending.');
  assert.doesNotMatch(reply, /manual_replay_comparison|matched_prior_baseline|inspect_http_history|client_observation_not_vulnerability_evidence|not_evaluated|typed oracle/);
  assert.equal(userFacingAssistantText(null), null);
  assert.equal(userFacingAssistantText('等待独立oracle验证。'), '等待独立验证。');
  assert.equal(userFacingAssistantText('需要oracle证据。'), '需要独立验证证据。');
  assert.equal(userFacingAssistantText('无独立 typed oracle 回执，任务为 partial。'),
    '无独立验证器回执，任务为部分完成。');
  assert.equal(userFacingAssistantText('根据 task_status=已完成，agent_tool_history 已含授权本地预检。'),
    '根据任务已完成，工具回执已含授权本地预检。');
});

test('replaces a same-task next-plan suggestion after the one-shot preflight has ended', () => {
  const result = terminalPreflightChatPresentation('本轮授权本地预检已执行；未确认漏洞。' +
    '下一步可在下一计划轮由 Agent 复看同任务 HTTP 历史；Model B 未运行。');
  assert.equal(result.corrected, true);
  assert.equal(result.receiptAppended, true);
  assert.doesNotMatch(result.content, /下一计划轮|复看同任务/);
  assert.match(result.content, /Model B 未运行/);
  assert.match(result.content, /本机状态：本轮授权检查已结束/);
  const informational = terminalPreflightChatPresentation('当前回执只表示静态观察。',
    '授权靶场检查已结束：独立验证通过。');
  assert.equal(informational.corrected, false);
  assert.equal(informational.receiptAppended, true);
  assert.match(informational.content, /本机核验回执：授权靶场检查已结束：独立验证通过。/);
});

test('removes post-terminal offers to perform another action from the text-only chat', () => {
  const receipt = '授权靶场检查已结束：独立验证通过。';
  const result = terminalPreflightChatPresentation(
    '本轮检查已经完成。若你需要，我可以只读查看一次 HTTP 历史。', receipt);
  assert.equal(result.corrected, true);
  assert.doesNotMatch(result.content, /我可以|查看一次 HTTP 历史/);
  assert.match(result.content, /本机核验回执：授权靶场检查已结束：独立验证通过。/);
});

test('replaces chat claims about withheld evaluator status with the trusted local receipt', () => {
  const receipt = '授权靶场检查已结束：独立验证通过；生产网站漏洞与模型准确率未评估。';
  const result = terminalPreflightChatPresentation(
    '本轮调查已完成，独立 oracle 未评估。页面结构只构成静态观察。', receipt);
  assert.equal(result.corrected, true);
  assert.equal(result.receiptAppended, true);
  assert.equal(result.content, `本机核验回执：${receipt}\n\nDeepSeek 补充说明（模型无独立验证权限；以本机核验回执为准）：页面结构只构成静态观察。`);
  assert.doesNotMatch(result.content, /oracle|not_evaluated|confirmed_positive|matched_negative/);
});

test('removes model action and vulnerability-status guesses that contradict the task receipt', () => {
  const receipt = '授权靶场检查已结束：实际记录 7 个动作；独立验证通过；生产漏洞与模型准确率未评估。';
  const result = terminalPreflightChatPresentation(
    '当前流程未执行任何点击、填表、提交或发送探测。尚未进行漏洞验证。弹窗属于页面脚本效果观察。',
    receipt, 7);
  assert.equal(result.corrected, true);
  assert.match(result.content, /^本机核验回执：授权靶场检查已结束：实际记录 7 个动作；独立验证通过/);
  assert.doesNotMatch(result.content, /未执行任何点击|尚未进行漏洞验证/);
  assert.match(result.content, /弹窗属于页面脚本效果观察/);
});

test('keeps no-action claims when the trusted receipt records zero or an unknown action count', () => {
  const claim = '当前流程未执行任何点击、填表、提交或发送探测。';
  const zero = terminalPreflightChatPresentation(claim, '授权检查已结束：记录 0 个动作。', 0);
  const unknown = terminalPreflightChatPresentation(claim, '授权检查已结束：动作数量未知。', null);
  assert.equal(zero.corrected, false);
  assert.equal(unknown.corrected, false);
  assert.match(zero.content, /未执行任何点击/);
  assert.match(unknown.content, /未执行任何点击/);
});

test('puts the trusted final result before model text that cannot see independent evaluator authority', () => {
  const receipt = '授权靶场检查已结束：独立验证通过；生产网站漏洞与模型准确率未评估。';
  const result = terminalPreflightChatPresentation(
    '现有只读证据到此为止，无法确认任何动态输入可控性或漏洞关系。', receipt);
  assert.equal(result.corrected, false);
  assert.equal(result.receiptAppended, true);
  assert.ok(result.content.indexOf('本机核验回执：') < result.content.indexOf('DeepSeek 补充说明'));
  assert.match(result.content, /^本机核验回执：授权靶场检查已结束：独立验证通过/);
  assert.match(result.content, /DeepSeek 补充说明（模型无独立验证权限；以本机核验回执为准）/);
  assert.equal((result.content.match(/独立验证通过/g) || []).length, 1);
});

test('does not duplicate the local receipt when the model repeats the exact trusted summary', () => {
  const receipt = '授权靶场检查已结束：独立验证通过；生产网站漏洞与模型准确率未评估。';
  const result = terminalPreflightChatPresentation(`说明。${receipt}`, receipt);
  assert.equal(result.corrected, true);
  assert.equal(result.receiptAppended, true);
  assert.equal(result.content, `本机核验回执：${receipt}\n\nDeepSeek 补充说明（模型无独立验证权限；以本机核验回执为准）：说明。`);
  assert.equal((result.content.match(/独立验证通过/g) || []).length, 1);
});

const event = (action, askFields, missingAxes, overrides = {}) => ({
  type: 'abstract_plan',
  sequence: 7,
  payload: {
    execution_authorized: false,
    finding_status: 'not_evaluated',
    missing_axes: missingAxes,
    plan: { action, ask_fields: askFields, hypothesis_refs: [], rule_ir: null },
    ...overrides,
  },
});

test('renders a truthful ASK summary without implying the user must answer model guesses', () => {
  const view = abstractPlanPresentation([
    event('ASK', ['belief_state', 'encoding_observed', 'filter_class', 'filter_state'], [
      'belief_state', 'encoding_observed', 'filter_class', 'filter_state', 'history_action',
      'parameter_role', 'response_shape_observed', 'step_budget', 'surface_context',
      'surface_family', 'surface_shape_observed', 'surface_syntax_observed',
    ]),
  ]);
  assert.equal(view.state, 'ask');
  assert.equal(view.title, '等待补齐观测');
  assert.equal(view.summary, '尚缺 12 项观测；当前优先补采 4 项。');
  assert.deepEqual(view.fields, ['当前状态判断', '编码链观测', '过滤类别', '过滤状态']);
  assert.equal(view.missingCount, 12);
  assert.deepEqual(view.rule, []);
});

test('uses the most recent signed-plan event and never treats it as an execution grant', () => {
  const view = abstractPlanPresentation([
    event('ABSTAIN', [], []),
    event('ASK', ['parameter_role'], ['parameter_role']),
  ]);
  assert.equal(view.action, 'ASK');
  assert.match(view.summary, /尚缺 1 项观测/);
});

test('fails closed for inconsistent or unsupported event data', () => {
  const inconsistent = abstractPlanPresentation([
    event('ASK', ['parameter_role'], ['encoding_observed']),
  ]);
  assert.equal(inconsistent.state, 'invalid');
  assert.equal(inconsistent.title, '计划回执不一致');

  const falselyAuthorized = abstractPlanPresentation([
    event('ASSEMBLE', [], [], { execution_authorized: true }),
  ]);
  assert.equal(falselyAuthorized.state, 'invalid');
  assert.deepEqual(abstractPlanPresentation([{ type: 'abstract_plan', payload: { text: '<img>' } }]).fields, []);

  const incompleteExecutionPlan = abstractPlanPresentation([
    event('ASSEMBLE', [], ['parameter_role']),
  ]);
  assert.equal(incompleteExecutionPlan.state, 'invalid');
});

test('shows only allowlisted DeepSeek failure category and HTTP status metadata', () => {
  const suffix = deepseekFailureSummary({
    type: 'deepseek_agent_plan_failed',
    payload: {
      error_class: 'deepseek_http_error',
      failure_metadata: {
        failure_category: 'connection_error',
        bridge_http_status: 502,
        upstream_http_status: null,
        message: 'PRIVATE_PROVIDER_BODY',
      },
    },
  });
  assert.equal(suffix, ' · 服务返回 HTTP 错误 · 连接失败 · 本机桥接 HTTP 502');
  assert.equal(suffix.includes('PRIVATE_PROVIDER_BODY'), false);
  assert.equal(deepseekFailureSummary({
    type: 'deepseek_chat_failed', payload: { error_class: 'PRIVATE_PROVIDER_BODY' },
  }), '');
  assert.equal(deepseekFailureSummary({
    type: 'deepseek_chat_failed',
    payload: { error_class: 'deepseek_unavailable', failure_metadata: { failure_category: 'PRIVATE' } },
  }), ' · 服务暂不可用');
});

test('explains the frozen model source-capacity stop without leaking arbitrary diagnostics', () => {
  const summary = browserCandidateFailureSummary({
    type: 'browser_candidate_failed',
    payload: { reason: 'source_capacity_exceeded', source: 'PRIVATE_SOURCE' },
  });
  assert.equal(summary, ' · 当前网页源码超过此模型已支持的输入容量；模型未运行，漏洞结论未评估。');
  assert.equal(summary.includes('PRIVATE_SOURCE'), false);
  assert.equal(browserCandidateFailureSummary({
    type: 'browser_candidate_failed', payload: { reason: 'PRIVATE_SOURCE' },
  }), '');
  assert.equal(browserCandidateFailureSummary({
    type: 'deepseek_chat_failed', payload: { reason: 'source_capacity_exceeded' },
  }), '');
});

test('distinguishes a legacy Model A forward from an unforwarded whole-page successor input', () => {
  const view = modelInputPresentation([{
    type: 'model_forward_receipts',
    payload: { receipts: [
      {
        slot: 'A', model_id: 'pg384-browser-v1', input_contract: 'bba-pg384-browser-adapter-v3',
        input_completeness: 'partial_missing_axes', forward_count: 1, device: 'cpu',
        input_shape: { tokens: 3, missing_axes: ['belief_state', 'parameter_role'] },
        successor_compatibility: {
          token_count: 814, legacy_max_length: 128, capacity_fits: false,
          forwarded_to_legacy_model: false, successor_model_binding: 'pending_new_checkpoint',
        },
        output: { effective_action: 'ask', actionable: false, prompt: 'PRIVATE_CONTEXT' },
      },
      {
        slot: 'B', model_id: 'pg588-v5-single-graph', input_contract: 'pg588-logic-pairs-v5-zero-oracle',
        input_completeness: 'single_graph_structural_projection', forward_count: 1, device: 'cpu',
        input_shape: { nodes: 11, edges: 26, unmodeled_edges: 0 },
        output: { score: 0.42, finding_status: 'candidate_only', actionable: false },
      },
    ] },
  }]);
  assert.equal(view.state, 'blocked');
  assert.equal(view.summary, '整页输入没有送入当前绑定的 Model A；本轮回执仅覆盖旧摘要输入，不代表整页覆盖。');
  assert.deepEqual(view.models.map(model => [model.slot, model.identity, model.forward]), [
    ['A', 'pg384-browser-v1', '1 次真实 CPU forward'],
    ['B', 'pg588-v5-single-graph', '1 次真实 CPU forward'],
  ]);
  assert.equal(view.models[0].source, '旧版脚本与路由摘要');
  assert.equal(view.models[0].actualInput, '实际输入 3 token');
  assert.equal(view.models[0].missingCount, 2);
  assert.equal(view.models[0].decision, '模型要求补充观测（ASK）');
  assert.equal(view.models[0].compatibilityNote, '整页输入 814 token 超出旧模型窗口 128，未送入旧模型。新版本 checkpoint 尚未绑定。');
  assert.equal(view.models[1].source, '单个结构图投影');
  assert.equal(view.models[1].score, 0.42);
  assert.equal(view.models[1].decision, '本次输出不可执行');
  assert.equal(JSON.stringify(view).includes('PRIVATE_CONTEXT'), false);
});

test('fails closed on malformed model receipts and arbitrary diagnostics', () => {
  const invalid = modelInputPresentation([{
    type: 'model_forward_receipts',
    payload: { receipts: [{ slot: 'A', model_id: 'bad id', input_contract: 'private',
      input_completeness: 'private', forward_count: 1 }] },
  }]);
  assert.equal(invalid.state, 'invalid');
  assert.deepEqual(invalid.models, []);
  assert.equal(JSON.stringify(invalid).includes('private'), false);
  assert.equal(modelInputPresentation([{ type: 'model_forward_receipts', payload: { receipts: [] } }]).state, 'invalid');
});

test('shows per-task capability states from persisted receipts without implying accuracy', () => {
  const events = [
    { type: 'deepseek_agent_plan_completed', payload: {} },
    { type: 'deepseek_agent_tool_completed', payload: {} },
    { type: 'action_observed', payload: {} },
    { type: 'abstract_feedback_plan', payload: {} },
  ];
  const report = {
    task_id: '01234567-89ab-4cde-8fab-0123456789ab',
    deepseek_chat_receipts: [{}],
    model_receipts: [{ slot: 'A', forward_count: 0 }, { slot: 'B', forward_count: 2 }],
    verdict: { status: 'not_evaluated', challenge_secret: 'MUST_NOT_RENDER' },
    oracle_observations: [],
    analysis_evidence: {
      source: { capture_count: 1, captures: [{ capture_id: '11234567-89ab-4cde-8fab-0123456789ab',
        cpg_status_counts: { projected: 1, unavailable: 1 } }] },
      http: { observation_count: 3 },
      browser_actions: { action_count: 4 },
      http_interception: { request_count: 2 },
    },
  };
  const candidate = { task_id: report.task_id, capture_id: '11234567-89ab-4cde-8fab-0123456789ab',
    model_id: 'model-b-v2', forward_count: 1, scripts: [{ status: 'forwarded', forward_count: 1 }],
    training: false, execution_granted: false, accuracy_evaluated: false, promotion_allowed: false,
    model_a_forward_count: 0,
    model_a_preflight: { readiness: 'blocked_input_vocabulary_and_untrained_rows', forward_count: 0 } };
  const view = taskCapabilityPresentation(events, report, candidate);
  const byName = Object.fromEntries(view.map(card => [card.name, card]));
  assert.equal(byName['DeepSeek Agent'].detail, '对话 1 · 计划 1 · 工具完成 1 · 失败 0');
  assert.equal(byName['Chromium 页面观察'].detail,
    '源码捕获 1 · HTTP 3 · DOM 交互 4 · 拦截请求 2（均非漏洞结论）');
  assert.equal(byName['Model A + B · 同任务回执'].state, 'partial');
  assert.equal(byName['Model A + B · 同任务回执'].status, 'A 输入阻断 · B 已前向');
  assert.match(byName['Model A + B · 同任务回执'].detail,
    /A forward 0.*新网页词表.*未运行.*预检 forward 0.*任务内 B forward 2.*最新页面 model-b-v2 forward 1.*准确率未验收/);
  assert.equal(byName['可信 adapter 动作'].state, 'observed');
  assert.match(byName['可信 adapter 动作'].detail, /已载入事件中的 adapter 动作签收 1/);
  assert.equal(byName['独立验证'].status, '未评估');
  assert.match(byName['UCPG / 跨文件污点'].detail, /projected 1 · unavailable 1/);
  assert.equal(byName['CVE / 依赖扫描'].status, '本任务无回执');
  assert.equal(byName['探针后反馈规划'].state, 'partial');
  assert.equal(byName['探针后反馈规划'].status, '仅有重规划回执');
  assert.match(byName['探针后反馈规划'].detail, /反馈计划 1.*尚无后续动作回执.*WAF 未评估/);
  assert.equal(byName['多步反馈 / WAF'], undefined);
  assert.equal(JSON.stringify(view).includes('MUST_NOT_RENDER'), false);
});

test('keeps absent or malformed capability evidence as pending or invalid, never as a pass', () => {
  const empty = Object.fromEntries(taskCapabilityPresentation([], {}, null).map(card => [card.name, card]));
  assert.equal(empty['DeepSeek Agent'].state, 'pending');
  assert.equal(empty['可信 adapter 动作'].state, 'pending');
  assert.equal(empty['独立验证'].status, '未评估');
  assert.equal(empty['CVE / 依赖扫描'].state, 'not_evaluated');
  assert.equal(empty['探针后反馈规划'].state, 'pending');
  assert.equal(empty['探针后反馈规划'].status, '无重规划回执');

  const malformed = Object.fromEntries(taskCapabilityPresentation([], {
    model_receipts: [{ slot: 'A', forward_count: 'PRIVATE' }, { slot: 'B', forward_count: -1 }],
    verdict: { status: '<script>alert(1)</script>' },
    analysis_evidence: { source: { captures: '<script>PRIVATE</script>' } },
  }, { model_id: '<b>private</b>', forward_count: 'PRIVATE' }).map(card => [card.name, card]));
  assert.equal(malformed['Model A + B · 同任务回执'].state, 'invalid');
  assert.equal(malformed['独立验证'].status, '未评估');
  assert.equal(JSON.stringify(malformed).includes('PRIVATE'), false);
  assert.equal(JSON.stringify(malformed).includes('<script>'), false);
});

test('shows quarantined untrained Model A collector coordinates as blocked, not merely not run', () => {
  const taskId = '01234567-89ab-4cde-8fab-0123456789ab';
  const captureId = '11234567-89ab-4cde-8fab-0123456789ab';
  const cards = Object.fromEntries(taskCapabilityPresentation([], {
    task_id: taskId,
    model_receipts: [{ slot: 'A', forward_count: 0 }, { slot: 'B', forward_count: 1 }],
    verdict: { status: 'not_evaluated' }, analysis_evidence: { source: { captures: [{ capture_id: captureId }] } },
  }, { task_id: taskId, capture_id: captureId, model_id: 'model-b-v2', forward_count: 1,
    scripts: [{ status: 'forwarded', forward_count: 1 }], training: false, execution_granted: false,
    accuracy_evaluated: false, promotion_allowed: false, model_a_forward_count: 0,
    model_a_preflight: { readiness: 'quarantined_untrained_collector_coordinates', forward_count: 0 } })
    .map(card => [card.name, card]));

  assert.equal(cards['Model A + B · 同任务回执'].state, 'partial');
  assert.equal(cards['Model A + B · 同任务回执'].status, 'A 输入阻断 · B 已前向');
  assert.match(cards['Model A + B · 同任务回执'].detail,
    /网页采集坐标尚未训练，Model A 未运行/);
});

test('binds Model B capability status to the latest page, including failure and zero-forward rejection', () => {
  const taskId = '01234567-89ab-4cde-8fab-0123456789ab';
  const oldCapture = '11234567-89ab-4cde-8fab-0123456789ab';
  const latestCapture = '21234567-89ab-4cde-8fab-0123456789ab';
  const common = { task_id: taskId, model_id: 'model-b-v2', training: false,
    execution_granted: false, accuracy_evaluated: false, promotion_allowed: false,
    model_a_forward_count: 0, model_a_preflight: { readiness: 'preflight_only_no_forward', forward_count: 0 } };
  const oldReceipt = { ...common, capture_id: oldCapture, forward_count: 1,
    scripts: [{ status: 'forwarded', forward_count: 1 }] };
  const base = { task_id: taskId, model_receipts: [{ slot: 'A', forward_count: 0 },
    { slot: 'B', forward_count: 1 }], verdict: { status: 'not_evaluated' },
    analysis_evidence: { source: { captures: [{ capture_id: oldCapture }, { capture_id: latestCapture }] } } };
  const failed = Object.fromEntries(taskCapabilityPresentation([], {
    ...base, browser_candidate_receipts: [oldReceipt],
    browser_candidate_failures: [{ task_id: taskId, capture_id: latestCapture, reason: 'source_capacity_exceeded' }],
  }, oldReceipt).map(card => [card.name, card]));
  assert.equal(failed['Model A + B · 同任务回执'].status, 'A 未运行 · B 本页路径失败');
  assert.match(failed['Model A + B · 同任务回执'].detail,
    /任务内 B forward 1.*最新页面候选\/预检失败.*模型未运行/);
  assert.doesNotMatch(failed['Model A + B · 同任务回执'].detail, /网页候选 model-b-v2 forward 1/);

  const rejected = Object.fromEntries(taskCapabilityPresentation([], {
    ...base, browser_candidate_receipts: [oldReceipt, { ...common, capture_id: latestCapture,
      forward_count: 0, scripts: [{ status: 'input_rejected', forward_count: 0 },
        { status: 'input_rejected', forward_count: 0 }] }],
  }, oldReceipt).map(card => [card.name, card]));
  assert.equal(rejected['Model A + B · 同任务回执'].status, 'A 未运行 · B 本页输入拒绝');
  assert.match(rejected['Model A + B · 同任务回执'].detail,
    /任务内 B forward 1.*最新页面 Model B 候选前向 0 次；2 个脚本输入被拒绝，不视为模型检测结果/);
});

test('shows only the sanitized SQL fixture summary and never upgrades the task verdict', () => {
  const summary = {
    schema_version: 'bba-task-active-probe-summary-v1',
    scanner_schema_version: 'sift-lab-active-scan-v1',
    counts: { routes: 3, planned: 3, sent: 3, blocked: 0, adapter_required: 0,
      candidate: 1, clean: 2, abstain: 0, confirmed_positive: 1 },
    evaluation_status: 'evaluator_confirmed_positive', finding_status: 'not_evaluated',
    accuracy_evaluated: false, model_detection_claim: false, reset_verified: true,
    raw_requests_persisted: false, raw_responses_persisted: false,
    promotion: { training: false, memory: false, payload_catalog: false, vulnerability_claim: false },
    secret: 'DO_NOT_RENDER',
  };
  const report = { active_probe_summaries: [summary],
    verdict: { status: 'not_evaluated' }, analysis_evidence: {} };
  const cards = Object.fromEntries(taskCapabilityPresentation([], report, null)
    .map(card => [card.name, card]));
  assert.equal(cards['有界黑盒探测 · SQL GET'].state, 'observed');
  assert.equal(cards['有界黑盒探测 · SQL GET'].status, '夹具正向对照通过');
  assert.match(cards['有界黑盒探测 · SQL GET'].detail,
    /仅隔离夹具效果，不是网站漏洞结论，模型准确率未评估/);
  assert.equal(cards['独立验证'].status, '未评估');
  assert.equal(JSON.stringify(cards).includes('DO_NOT_RENDER'), false);

  const typedEffectEvidence = {
    schema_version: 'bba-sql-row-count-evidence-v1',
    oracle_name: 'codex_vuln_lab_sql_injection_v3', decision: 'confirmed_positive',
    row_counts: { candidate: 2, reference: 1, replay: 2, negative: 0 },
    checks: { candidate_exceeds_reference: true, replay_stable: true,
      matched_reference_clean: true, matched_negative_clean: true, fresh_reset: true,
      task_browser_receipts_complete: true },
    role_receipts: Object.fromEntries(['reset','reference','candidate','replay','negative']
      .map((role,index) => [role, { action_id: `fixture-action-${index}`,
        evidence_sha256: String(index + 1).padStart(64, '0') }]))
  };
  const typedCards = Object.fromEntries(taskCapabilityPresentation([], {
    active_probe_summaries: [{ ...summary, schema_version: 'bba-task-active-probe-summary-v2',
      action_ids: ['fixture-action-0','fixture-action-1','fixture-action-2',
        'fixture-action-3','fixture-action-4'],
      evidence_sha256: Array.from({ length: 5 }, (_,index) => String(index + 1).padStart(64,'0')),
      typed_effect_evidence: typedEffectEvidence }],
    verdict: { status: 'not_evaluated' }, analysis_evidence: {},
  }, null).map(card => [card.name, card]));
  assert.equal(typedCards['有界黑盒探测 · SQL GET'].state, 'observed');
  assert.match(typedCards['有界黑盒探测 · SQL GET'].detail,
    /SQL 结果行数：参考 1 → 候选 2 → 重放 2；匹配阴性 0/);
  const badTypedCards = Object.fromEntries(taskCapabilityPresentation([], {
    active_probe_summaries: [{ ...summary, schema_version: 'bba-task-active-probe-summary-v2',
      action_ids: ['fixture-action-0','fixture-action-1','fixture-action-2',
        'fixture-action-3','fixture-action-4'],
      evidence_sha256: Array.from({ length: 5 }, (_,index) => String(index + 1).padStart(64,'0')),
      typed_effect_evidence: { ...typedEffectEvidence,
        row_counts: { ...typedEffectEvidence.row_counts, candidate: 1 } } }],
    verdict: { status: 'not_evaluated' }, analysis_evidence: {},
  }, null).map(card => [card.name, card]));
  assert.equal(badTypedCards['有界黑盒探测 · SQL GET'].state, 'invalid');

  const postCards = Object.fromEntries(taskCapabilityPresentation([], {
    active_probe_summaries: [{ ...summary, fixture_profile: 'active_probe_sql_post_v1' }],
    verdict: { status: 'not_evaluated' }, analysis_evidence: {},
  }, null).map(card => [card.name, card]));
  assert.equal(postCards['有界黑盒探测 · SQL POST'].state, 'observed');
  assert.equal(postCards['有界黑盒探测 · SQL POST'].status, '夹具正向对照通过');
  assert.equal(postCards['有界黑盒探测 · SQL GET'], undefined);

  const unknownProfile = Object.fromEntries(taskCapabilityPresentation([], {
    active_probe_summaries: [{ ...summary, fixture_profile: 'untrusted-profile' }],
    verdict: { status: 'not_evaluated' }, analysis_evidence: {},
  }, null).map(card => [card.name, card]));
  assert.equal(unknownProfile['有界黑盒探测 · SQL'].state, 'invalid');
  assert.equal(unknownProfile['有界黑盒探测 · SQL'].status, '回执不完整');

  const malformed = Object.fromEntries(taskCapabilityPresentation([], {
    active_probe_summaries: [{ ...summary,
      promotion: { ...summary.promotion, vulnerability_claim: true },
      counts: { ...summary.counts, sent: 'PRIVATE' } }],
    verdict: { status: 'not_evaluated' }, analysis_evidence: {},
  }, null).map(card => [card.name, card]));
  assert.equal(malformed['有界黑盒探测 · SQL GET'].state, 'invalid');
  assert.equal(malformed['有界黑盒探测 · SQL GET'].status, '回执不完整');
  assert.equal(JSON.stringify(malformed).includes('PRIVATE'), false);
});

test('shows both task-bound SQL feedback rounds and fails closed on broken fresh-preflight lineage', () => {
  const actionIds = Array.from({ length: 5 }, (_, index) => `round-action-${index}`);
  const evidenceHashes = Array.from({ length: 5 }, (_, index) => String(index + 1).padStart(64, '0'));
  const roleNames = ['reset','reference','candidate','replay','negative'];
  const typedEffectEvidence = {
    schema_version: 'bba-sql-row-count-evidence-v1',
    oracle_name: 'codex_vuln_lab_sql_injection_v3', decision: 'confirmed_positive',
    row_counts: { candidate: 2, reference: 1, replay: 2, negative: 0 },
    checks: { candidate_exceeds_reference: true, replay_stable: true,
      matched_reference_clean: true, matched_negative_clean: true, fresh_reset: true,
      task_browser_receipts_complete: true },
    role_receipts: Object.fromEntries(roleNames.map((role,index) => [role, {
      action_id: actionIds[index], evidence_sha256: evidenceHashes[index]
    }]))
  };
  const first = {
    kind: 'active_probe_summary', schema_version: 'bba-task-active-probe-summary-v2',
    task_id: 'feedback-task', fixture_profile: 'active_probe_sql_post_v1',
    session_id: 'session-one', preflight_sha256: 'a'.repeat(64),
    plan_receipt_sha256: 'b'.repeat(64), target_identity_sha256: 'c'.repeat(64),
    scanner_schema_version: 'sift-lab-active-scan-v1', scanner_evidence_sha256: 'd'.repeat(64),
    counts: { routes: 2, planned: 1, sent: 1, blocked: 0, adapter_required: 0,
      candidate: 0, clean: 0, abstain: 0, confirmed_positive: 1 },
    evaluation_status: 'evaluator_confirmed_positive', finding_status: 'not_evaluated',
    accuracy_evaluated: false, model_detection_claim: false, reset_verified: true,
    raw_requests_persisted: false, raw_responses_persisted: false,
    action_ids: actionIds, evidence_sha256: evidenceHashes, typed_effect_evidence: typedEffectEvidence,
    promotion: { training: false, memory: false, payload_catalog: false, vulnerability_claim: false }
  };
  const second = {
    ...first, session_id: 'session-two', preflight_sha256: 'e'.repeat(64),
    plan_receipt_sha256: 'f'.repeat(64), scanner_evidence_sha256: '1'.repeat(64),
    counts: { ...first.counts, candidate: 0, clean: 1, confirmed_positive: 0 },
    evaluation_status: 'matched_negative', typed_effect_evidence: null,
    action_ids: ['followup-action'], evidence_sha256: ['2'.repeat(64)]
  };
  const feedback = { task_id: 'feedback-task', execution_sha256: '3'.repeat(64),
    parent_plan_sha256: '4'.repeat(64), plan: { action: 'REPAIR' } };
  const rebound = { task_id: 'feedback-task', action_index: 2,
    first_summary_plan_sha256: first.plan_receipt_sha256,
    parent_preflight_sha256: first.preflight_sha256,
    successor_preflight_sha256: second.preflight_sha256,
    feedback_plan_sha256: second.plan_receipt_sha256,
    target_identity_sha256: second.target_identity_sha256,
    execution_sha256: feedback.execution_sha256, parent_plan_sha256: feedback.parent_plan_sha256 };
  const report = { task_id: 'feedback-task', active_probe_summaries: [first, second],
    sql_feedback_preflight_rebounds: [rebound], abstract_feedback_plan_receipts: [feedback],
    verdict: { status: 'not_evaluated' }, analysis_evidence: {} };
  const cards = Object.fromEntries(taskCapabilityPresentation([], report, null).map(card => [card.name, card]));
  const card = cards['有界黑盒探测 · SQL POST'];
  assert.equal(card.state, 'observed');
  assert.match(card.status, /未见夹具正向效果（2 轮）/);
  assert.match(card.detail, /第 1 轮 夹具正向对照通过/);
  assert.match(card.detail, /SQL 结果行数：参考 1 → 候选 2 → 重放 2；匹配阴性 0/);
  assert.match(card.detail, /第 2 轮 未见夹具正向效果/);
  assert.equal(cards['独立验证'].status, '未评估');

  const broken = Object.fromEntries(taskCapabilityPresentation([], {
    ...report, sql_feedback_preflight_rebounds: [{ ...rebound,
      successor_preflight_sha256: '9'.repeat(64) }]
  }, null).map(card => [card.name, card]));
  assert.equal(broken['有界黑盒探测 · SQL POST'].state, 'invalid');
  assert.doesNotMatch(broken['有界黑盒探测 · SQL POST'].detail, /第 1 轮|第 2 轮|SQL 结果行数/);
});

test('renders committed DeepSeek probe feedback as an unexecuted next-step decision', () => {
  const view = abstractFeedbackPresentation([{
    type: 'abstract_feedback_plan',
    payload: {
      task_id: '01234567-89ab-4cde-8fab-0123456789ab',
      action_id: '11234567-89ab-4cde-8fab-0123456789ab',
      execution_sha256: 'a'.repeat(64), parent_plan_sha256: 'b'.repeat(64),
      plan_sha256: 'c'.repeat(64), available_strategies_sha256: 'd'.repeat(64),
      available_strategies: [], missing_axes: [],
      plan: { action: 'ABSTAIN', ask_fields: [], hypothesis_refs: ['failure_feedback'], rule_ir: null },
      execution_authorized: false, finding_status: 'not_evaluated',
      new_model_forwards: 0, action_changed: true,
    },
  }]);
  assert.equal(view.state, 'feedback-abstain');
  assert.equal(view.action, 'ABSTAIN');
  assert.match(view.title, /探针后重规划/);
  assert.match(view.summary, /没有确认漏洞/);
  assert.equal(view.executionAuthorized, false);
});

test('explains an unchanged feedback action as a safe stop without dispatch', () => {
  const taskId='01234567-89ab-4cde-8fab-0123456789ab';
  const feedback={type:'abstract_feedback_plan',payload:{
    task_id:taskId,action_id:'11234567-89ab-4cde-8fab-0123456789ab',
    execution_sha256:'a'.repeat(64),parent_plan_sha256:'b'.repeat(64),
    _receipt_body_sha256:'e'.repeat(64),
    plan_sha256:'c'.repeat(64),available_strategies_sha256:'d'.repeat(64),
    available_strategies:[{transport_ref:'dom_form',parameter_ref:'dom_input',
      variant_ref:'bounded_property_effect',setup_ref:'fresh_local',observation_ref:'typed_effect'}],
    missing_axes:[],plan:{action:'ASSEMBLE',ask_fields:[],hypothesis_refs:['failure_feedback'],rule_ir:{
      transport_ref:'dom_form',parameter_ref:'dom_input',variant_ref:'bounded_property_effect',
      setup_ref:'fresh_local',observation_ref:'typed_effect'}},
    execution_authorized:false,finding_status:'not_evaluated',new_model_forwards:0,action_changed:false,
  }};
  const view=abstractFeedbackPresentation([feedback]);
  assert.equal(view.state,'feedback-assemble');
  assert.equal(view.title,'探针后重规划：动作未改变');
  assert.match(view.summary,/安全停止.*不会重复派发.*漏洞结论仍未评估/);
  assert.equal(view.executionAuthorized,false);
  const cards=Object.fromEntries(taskCapabilityPresentation([feedback],{
    verdict:{status:'not_evaluated'},analysis_evidence:{}},null).map(card=>[card.name,card]));
  assert.equal(cards['探针后反馈规划'].status,'动作未改变；已安全停止');
  assert.match(cards['探针后反馈规划'].detail,/动作未改变.*系统未重复派发.*漏洞判定未评估/);

  const abstention={...feedback,payload:{...feedback.payload,action_changed:true,
    plan:{...feedback.payload.plan,action:'ABSTAIN',rule_ir:null}}};
  const abstentionCard=Object.fromEntries(taskCapabilityPresentation([abstention],{
    verdict:{status:'not_evaluated'},analysis_evidence:{}},null).map(card=>[card.name,card]))['探针后反馈规划'];
  assert.equal(abstentionCard.status,'已弃权；已安全停止');
  assert.match(abstentionCard.detail,/DeepSeek 已弃权.*没有后续动作派发/);

  const evaluatorRows=Array.from({length:6},()=>({type:'matched_suite_preflight_rebound',payload:{}}));
  const evaluatedView=abstractFeedbackPresentation([feedback,...evaluatorRows]);
  assert.equal(evaluatedView.title,'探针后重规划：模型未追加动作');
  assert.match(evaluatedView.summary,/模型没有追加后续动作.*独立对照另行执行了 6 项/);
  const evaluatedCard=Object.fromEntries(taskCapabilityPresentation([feedback,...evaluatorRows],{
    verdict:{status:'confirmed_positive'},analysis_evidence:{}},null).map(card=>[card.name,card]))['探针后反馈规划'];
  assert.equal(evaluatedCard.status,'模型未追加动作；独立对照 6 项已执行');
  assert.match(evaluatedCard.detail,/模型未追加后续动作.*独立对照已执行 6 项/);
});

test('credits a feedback plan only when its receipt hash is bound to an observed follow-up action', () => {
  const taskId='01234567-89ab-4cde-8fab-0123456789ab',receiptHash='e'.repeat(64);
  const feedback={type:'abstract_feedback_plan',payload:{
    task_id:taskId,action_id:'11234567-89ab-4cde-8fab-0123456789ab',
    execution_sha256:'a'.repeat(64),parent_plan_sha256:'b'.repeat(64),
    plan_sha256:'c'.repeat(64),available_strategies_sha256:'d'.repeat(64),
    _receipt_body_sha256:receiptHash,available_strategies:[{
      transport_ref:'dom_form',parameter_ref:'dom_input',variant_ref:'bounded_property_effect',
      setup_ref:'fresh_local',observation_ref:'typed_effect'}],missing_axes:[],
    plan:{action:'REPAIR',ask_fields:[],hypothesis_refs:['failure_feedback'],rule_ir:{
      transport_ref:'dom_form',parameter_ref:'dom_input',variant_ref:'bounded_property_effect',
      setup_ref:'fresh_local',observation_ref:'typed_effect'}},
    execution_authorized:false,finding_status:'not_evaluated',new_model_forwards:0,action_changed:true,
  }};
  const action={type:'action_observed',payload:{plan_receipt_sha256:receiptHash,
    receipt:{task_id:taskId,action_id:'21234567-89ab-4cde-8fab-0123456789ab'}}};
  const view=abstractFeedbackPresentation([feedback,action]);
  assert.equal(view.state,'feedback-followup-observed');
  assert.match(view.summary,/真实执行回执.*独立验证尚未完成/);
  const cards=Object.fromEntries(taskCapabilityPresentation([feedback,action],{
    verdict:{status:'not_evaluated'},analysis_evidence:{}},null).map(card=>[card.name,card]));
  assert.equal(cards['探针后反馈规划'].state,'observed');
  assert.equal(cards['探针后反馈规划'].status,'一次后续动作已执行');
  assert.match(cards['探针后反馈规划'].detail,/漏洞判定未评估.*WAF 未评估/);
});

test('shows only an allowlisted post-probe planning failure and rejects arbitrary failure text', () => {
  const failure = {
    type: 'abstract_feedback_plan_failed',
    payload: {
      task_id: '01234567-89ab-4cde-8fab-0123456789ab',
      action_id: '11234567-89ab-4cde-8fab-0123456789ab',
      execution_sha256: 'a'.repeat(64), execution_authorized: false,
      finding_status: 'not_evaluated', failure_class: 'provider_unavailable',
      provider_body: 'DO_NOT_RENDER_THIS',
    },
  };
  const view = abstractFeedbackPresentation([failure]);
  assert.equal(view.state, 'feedback-failed');
  assert.match(view.summary, /已观察的动作已保留/);
  assert.equal(view.summary.includes('DO_NOT_RENDER_THIS'), false);
  assert.equal(abstractFeedbackPresentation([{ ...failure,
    payload: { ...failure.payload, failure_class: 'DO_NOT_RENDER_THIS' } }]).state, 'invalid');
});

test('updates visible Chromium receipts only from a complete independent matched-suite verdict', () => {
  const verdict={oracle_suite_schema:'matched_control_suite_v1',effect_type:'dom_script_execution',status:'confirmed_positive',
    effect_gate:'passed',fresh_reset:true,confirmation_authority:'independent_browser_oracle',
    purpose:'disposable_evaluator_only',model_detection_claim:false,matched_negative_violation_count:0,
    case_statuses:{candidate:'confirmed_positive',reference:'confirmed_positive',
      negative:'matched_negative',ASK:'not_evaluated'}};
  const detail=matchedSuiteOracleSummary(verdict);
  assert.match(detail,/新建、非持久化的隔离 Chromium 上下文/);
  assert.match(detail,/隔离靶场的正负对照已通过/);
  assert.match(detail,/生产网站漏洞.*模型准确率未评估/);
  assert.equal(matchedSuiteOracleSummary({...verdict,model_detection_claim:true}),null);
  assert.equal(matchedSuiteOracleSummary({...verdict,matched_negative_violation_count:1}),null);
  assert.equal(matchedSuiteOracleSummary({...verdict,oracle_suite_schema:'unknown'}),null);
});

test('summarizes the separate prototype effect suite without claiming global pollution',()=>{
  const verdict={oracle_suite_schema:'prototype_object_effect_suite_v1',
    effect_type:'prototype_mutation_object_scoped',fixture_profile:'prototype_matched_suite_v1',
    effect_scope:'fixture_target_object_prototype_only',global_object_prototype_changed:false,
    status:'confirmed_positive',effect_gate:'passed',fresh_reset:true,
    confirmation_authority:'independent_browser_oracle',purpose:'disposable_evaluator_only',
    model_detection_claim:false,matched_negative_violation_count:0,
    case_statuses:{candidate:'confirmed_positive',reference:'confirmed_positive',
      negative:'matched_negative',ASK:'not_evaluated'}};
  const summary=matchedSuiteOracleSummary(verdict);
  assert.match(summary,/目标对象原型修改效果的正负对照已通过/);
  assert.match(summary,/全局 Object\.prototype 未改变/);
  assert.equal(matchedSuiteOracleSummary({...verdict,global_object_prototype_changed:true}),null);
});

test('publishes the same presentation function to the sandboxed browser renderer', () => {
  const browser = {};
  vm.runInNewContext(fs.readFileSync(require.resolve('./task-plan-presentation.js'), 'utf8'), browser);
  assert.equal(typeof browser.BBAPlanPresentation?.abstractPlanPresentation, 'function');
  assert.equal(typeof browser.BBAPlanPresentation?.abstractFeedbackPresentation, 'function');
  assert.equal(typeof browser.BBAPlanPresentation?.modelInputPresentation, 'function');
  assert.equal(typeof browser.BBAPlanPresentation?.taskCapabilityPresentation, 'function');
  assert.equal(typeof browser.BBAPlanPresentation?.matchedSuiteOracleSummary, 'function');
  assert.equal(typeof browser.BBAPlanPresentation?.taskStatusLabel, 'function');
  assert.equal(typeof browser.BBAPlanPresentation?.oracleStatusLabel, 'function');
  assert.equal(typeof browser.BBAPlanPresentation?.browserDialogResolutionSummary, 'function');
  assert.equal(browser.BBAPlanPresentation.browserDialogResolutionSummary({
    type: 'browser_dialog_resolution', payload: {
      source: 'desktop_active_task_chromium_cdp', disposition: 'dismissed',
    },
  }), '自动化已关闭阻塞弹窗；这只是页面脚本效果观察，不是漏洞确认。');
  const view = browser.BBAPlanPresentation.abstractPlanPresentation([
    event('ASK', ['parameter_role'], ['parameter_role']),
  ]);
  assert.equal(view.state, 'ask');
  assert.deepEqual(Array.from(view.fields), ['参数角色']);
});

test('presents task-bound browser dialog resolutions without treating them as findings', () => {
  const summary = require('./task-plan-presentation.js').browserDialogResolutionSummary;
  assert.equal(summary({ type: 'browser_dialog_resolution', payload: {
    source: 'desktop_active_task_chromium_cdp', disposition: 'dismissed',
  } }), '自动化已关闭阻塞弹窗；这只是页面脚本效果观察，不是漏洞确认。');
  assert.equal(summary({ type: 'browser_dialog_resolution', payload: {
    source: 'desktop_active_task_chromium_cdp', disposition: 'dismiss_failed',
  } }), '自动关闭失败，页面可能仍被阻塞；漏洞结论未评估。');
  assert.equal(summary({ type: 'browser_dialog_resolution', payload: {
    source: 'untrusted', disposition: 'dismissed', message: 'DO_NOT_RENDER',
  } }), '');
  assert.equal(summary({ type: 'browser_dialog_resolution', payload: {
    source: 'desktop_active_task_chromium_cdp', disposition: 'unknown',
  } }), '');
});

test('restores browser-dialog resolution cards only for the selected task in the automation panel', () => {
  const selected='task-current',other='task-other';
  const event=(sequence,task_id,disposition,extra={})=>({sequence,task_id,type:'browser_dialog_resolution',
    payload:{source:'desktop_active_task_chromium_cdp',disposition,...extra}});
  const rows=browserDialogResolutionPresentations([
    event(9,selected,'dismissed',{message:'DO_NOT_RENDER'}),
    event(7,selected,'dismiss_failed'),
    event(8,other,'dismissed'),
    event(10,selected,'dismissed',{source:'untrusted'}),
    {sequence:11,task_id:selected,type:'browser_dialog_resolution',payload:{source:'desktop_active_task_chromium_cdp',disposition:'unknown'}},
  ],selected);
  assert.deepEqual(rows,[
    {sequence:7,state:'failed',label:'未能关闭',detail:'自动关闭失败，页面可能仍被阻塞；漏洞结论未评估。'},
    {sequence:9,state:'completed',label:'自动关闭',detail:'自动化已关闭阻塞弹窗；这只是页面脚本效果观察，不是漏洞确认。'},
  ]);
  assert.equal(JSON.stringify(rows).includes('DO_NOT_RENDER'),false);
  assert.deepEqual(browserDialogResolutionPresentations([],selected),[]);
});

test('shows the white-box logic-pair head as its own card without inflating Model B', () => {
  const taskId = '11111111-1111-4111-8111-111111111111';
  const captureId = '22222222-1111-4111-8111-111111111111';
  const sha = 'a'.repeat(64);
  const head = (overrides = {}) => ({
    status: 'passed', head_role: 'whitebox_logic_pair', model_id: 'pg588-v5-single-graph',
    device: 'cpu', training: false, promotion_allowed: false, accuracy_evaluated: false,
    finding_authority: false, execution_granted: false, forward_count: 1, coverage: 'complete',
    scripts: [{ source_sha256: sha, status: 'forwarded', forward_count: 1, score: 0.03,
      input_sha256: sha }], ...overrides });
  const candidate = whiteboxHead => ({
    task_id: taskId, capture_id: captureId, model_id: 'bba-B-return-member-v34.2-v1.3',
    forward_count: 1, scripts: [{ source_sha256: sha, status: 'forwarded', forward_count: 1,
      score: 0.5, input_sha256: sha }],
    training: false, execution_granted: false, accuracy_evaluated: false,
    promotion_allowed: false, model_a_forward_count: 0,
    model_a_preflight: { model_id: 'bba-A-collector-coordinates-v2', input_sha256: sha,
      forward_count: 0, accuracy_evaluated: false, promotion_allowed: false,
      readiness: 'blocked_input_vocabulary' },
    whitebox_head: whiteboxHead,
  });
  const cards = whiteboxHead => taskCapabilityPresentation([], {
    task_id: taskId, task_status: 'created', revision: 4,
    analysis_evidence: { schema: 'bba-task-analysis-evidence-v3',
      source: { captures: [{ capture_id: captureId }] } },
    browser_candidate_receipts: [candidate(whiteboxHead)],
    verdict: { status: 'not_evaluated' },
  });
  const whitebox = value => cards(value).find(row => row.name.includes('Model W'));
  const modelB = value => cards(value).find(row => row.name.includes('Model A + B'));

  const observed = whitebox(head());
  assert.equal(observed.state, 'observed');
  assert.match(observed.detail, /已真实前向 1 次/);
  assert.match(observed.detail, /不表示准确率/);
  assert.equal(observed.section, 'detail');

  // The white-box card must not change the page-observation Model B verdict.
  assert.equal(modelB(head()).status, modelB(undefined).status);

  assert.equal(whitebox(head({ status: 'unavailable', reason: 'whitebox_worker_timeout',
    forward_count: 0, coverage: 'none', scripts: [] })).state, 'blocked');
  assert.match(whitebox(head({ status: 'unavailable', reason: 'whitebox_worker_timeout',
    forward_count: 0, coverage: 'none', scripts: [] })).detail, /未运行/);

  assert.equal(whitebox(head({ finding_authority: true })).state, 'invalid');
  assert.equal(whitebox(undefined).state, 'pending');
  assert.match(whitebox(undefined).detail, /未包含白盒头记录/);

  // Card inventory: 4 primary + 6 supplemental detail cards.
  const inventory = cards(head());
  assert.equal(inventory.length, 10);
  assert.equal(inventory.filter(row => row.section === 'primary').length, 4);
});

// --- parameter roles on the capability card -------------------------------------------

const PARAMETER_SUMMARY = {
  schema_version: 'bba-task-active-probe-summary-v1',
  scanner_schema_version: 'sift-lab-active-scan-v1',
  counts: { routes: 2, planned: 2, sent: 2, blocked: 0, adapter_required: 0,
    candidate: 0, clean: 1, abstain: 0, confirmed_positive: 1 },
  evaluation_status: 'evaluator_confirmed_positive', finding_status: 'not_evaluated',
  accuracy_evaluated: false, model_detection_claim: false, reset_verified: true,
  raw_requests_persisted: false, raw_responses_persisted: false,
  promotion: { training: false, memory: false, payload_catalog: false,
    vulnerability_claim: false },
};

const OBSERVED_PARAMETER_ROLES = {
  schema: 'bba-task-parameter-roles-v1', taxonomy_version: 'pg331-parameter-role-v1',
  classification_basis: 'parameter_name_shape_heuristic_v1', state: 'observed',
  projected_observation_count: 2, unprojected_observation_count: 0,
  unprojected_reasons: {}, parameter_count: 2, placements: { query: 2 },
  roles: ['query_term'], role_counts: { query_term: 2 },
  role_is_heuristic_not_semantic_proof: true, raw_names_included: false,
  finding_authority: false, limit: 'a role is not a finding',
};

function parameterCards(parameterRoles) {
  const report = { active_probe_summaries: [PARAMETER_SUMMARY],
    verdict: { status: 'not_evaluated' }, analysis_evidence: {},
    parameter_roles: parameterRoles };
  return Object.fromEntries(taskCapabilityPresentation([], report, null)
    .map(card => [card.name, card]));
}

test('the SQL card names the parameter role class without the raw name', () => {
  const cards = parameterCards(OBSERVED_PARAMETER_ROLES);
  const card = cards['有界黑盒探测 · SQL GET'];
  assert.equal(card.state, 'observed');
  assert.match(card.detail, /参数角色 检索词 × 2（共 2 个；位置 query × 2）/);
  assert.match(card.detail, /角色由参数名形状推断，不代表值可控/);
  // The role projection must not upgrade the verdict or invent a finding.
  assert.doesNotMatch(card.detail, /确认漏洞|已发现/);
  assert.equal(cards['独立验证'].status, '未评估');
});

test('the SQL card keeps "not recorded" distinct from "no parameters"', () => {
  const card = parameterCards({ ...OBSERVED_PARAMETER_ROLES, state: 'not_observed',
    projected_observation_count: 0, parameter_count: 0, placements: {}, roles: [],
    role_counts: {}, unprojected_observation_count: 2,
    unprojected_reasons: { form_field_names_not_projected: 2 }
  })['有界黑盒探测 · SQL GET'];
  assert.match(card.detail, /参数角色未观测/);
  assert.match(card.detail, /form_field_names_not_projected/);
  assert.match(card.detail, /缺失不等于没有参数/);
  assert.doesNotMatch(card.detail, /检索词 ×/);
});

test('a partial role projection says what could not be projected', () => {
  const card = parameterCards({ ...OBSERVED_PARAMETER_ROLES, state: 'partial',
    projected_observation_count: 1, unprojected_observation_count: 1,
    unprojected_reasons: { form_field_names_not_projected: 1 },
    parameter_count: 1, placements: { query: 1 }, role_counts: { query_term: 1 }
  })['有界黑盒探测 · SQL GET'];
  assert.match(card.detail, /检索词 × 1/);
  assert.match(card.detail, /另有 1 条观测无法投影参数名/);
});

test('an invalid or authoritative parameter projection is refused on the card', () => {
  const leaked = parameterCards({ ...OBSERVED_PARAMETER_ROLES, raw_names_included: true })
    ['有界黑盒探测 · SQL GET'];
  assert.match(leaked.detail, /参数角色投影不完整或字段越界/);
  assert.doesNotMatch(leaked.detail, /检索词 × /);

  const authoritative = parameterCards({ ...OBSERVED_PARAMETER_ROLES, finding_authority: true })
    ['有界黑盒探测 · SQL GET'];
  assert.match(authoritative.detail, /参数角色投影不完整或字段越界/);

  const undeclared = parameterCards({ ...OBSERVED_PARAMETER_ROLES,
    roles: ['sql_injection'], role_counts: { sql_injection: 1 } })
    ['有界黑盒探测 · SQL GET'];
  assert.match(undeclared.detail, /参数角色投影不完整或字段越界/);
});

test('a card without a parameter projection simply omits the role sentence', () => {
  const card = parameterCards(undefined)['有界黑盒探测 · SQL GET'];
  assert.equal(card.state, 'observed');
  assert.doesNotMatch(card.detail, /参数角色/);
});

// --- a dedicated parameter-localization card, independent of any probe -----------------

function parameterOnlyCards(parameterRoles, injectionSurfaces) {
  // No active probe summary at all: this is the "logged in, browsed, replayed" state.
  const report = { verdict: { status: 'not_evaluated' }, analysis_evidence: {},
    parameter_roles: parameterRoles, injection_surfaces: injectionSurfaces };
  return taskCapabilityPresentation([], report, null);
}

test('a parameter localization card appears even before any probe has run', () => {
  const cards = parameterOnlyCards(OBSERVED_PARAMETER_ROLES);
  const card = cards.find(row => row.name === '参数定位 · 名字形状');
  assert.ok(card, 'the card must exist when roles are observed');
  assert.equal(card.section, 'detail');
  assert.equal(card.state, 'observed');
  assert.match(card.detail, /检索词 × 2/);
  assert.match(card.detail, /不是漏洞结论/);
  assert.match(card.detail, /不是发送许可/);
  // The raw name never reaches the card.
  assert.doesNotMatch(card.detail, /"q"/);
});

test('the localization card stays out of the primary row and adds exactly one card', () => {
  const withRoles = parameterOnlyCards(OBSERVED_PARAMETER_ROLES);
  const withoutRoles = parameterOnlyCards(undefined);
  assert.equal(withRoles.length, withoutRoles.length + 1);
  assert.equal(withRoles.filter(card => card.section !== 'detail').length,
    withoutRoles.filter(card => card.section !== 'detail').length);
});

test('a missing or not-observed projection produces no localization card', () => {
  assert.equal(parameterOnlyCards(undefined)
    .some(card => card.name === '参数定位 · 名字形状'), false);
  assert.equal(parameterOnlyCards({ ...OBSERVED_PARAMETER_ROLES, state: 'not_observed',
    projected_observation_count: 0, parameter_count: 0, placements: {}, roles: [],
    role_counts: {}, unprojected_observation_count: 3,
    unprojected_reasons: { form_field_names_not_projected: 3 }
  }).some(card => card.name === '参数定位 · 名字形状'), false);
});

test('a partial projection is labelled partial, not observed', () => {
  const card = parameterOnlyCards({ ...OBSERVED_PARAMETER_ROLES, state: 'partial',
    projected_observation_count: 1, unprojected_observation_count: 2,
    unprojected_reasons: { form_field_names_not_projected: 2 },
    parameter_count: 1, placements: { query: 1 }, role_counts: { query_term: 1 }
  }).find(row => row.name === '参数定位 · 名字形状');
  assert.equal(card.state, 'partial');
  assert.match(card.status, /部分参数名未记录/);
  assert.match(card.detail, /2 条观测无法投影参数名/);
});

test('an invalid or self-authorising projection is refused on the localization card', () => {
  for (const bad of [{ raw_names_included: true }, { finding_authority: true },
    { roles: ['sql_injection'], role_counts: { sql_injection: 1 } }]) {
    const card = parameterOnlyCards({ ...OBSERVED_PARAMETER_ROLES, ...bad })
      .find(row => row.name === '参数定位 · 名字形状');
    assert.equal(card.state, 'invalid', JSON.stringify(bad));
    assert.match(card.detail, /不据此判断任何参数/);
    assert.doesNotMatch(card.detail, /检索词 × /);
  }
});

test('the localization card names how many signed sources it rests on', () => {
  const card = parameterOnlyCards({ ...OBSERVED_PARAMETER_ROLES,
    locator_evidence: { signed_sources: 2, probe_actions: 1, replay_observations: 1,
      evidence_sha256_prefixes: ['0123456789ab'], prefix_chars: 12,
      finding_authority: false } })
    .find(row => row.name === '参数定位 · 名字形状');

  assert.equal(card.state, 'observed');
  assert.match(card.detail, /来源 2 条（探测 1、重放 1）/);
  // Still a lead, never a verdict or permission.
  assert.match(card.detail, /不是漏洞结论/);
  assert.doesNotMatch(card.detail, /"q"/);
});

test('a localization card without a source pointer says so instead of implying one', () => {
  const card = parameterOnlyCards(OBSERVED_PARAMETER_ROLES)
    .find(row => row.name === '参数定位 · 名字形状');

  assert.match(card.detail, /来源未记录/);
});

test('an inconsistent source count is stated, not smoothed over', () => {
  const card = parameterOnlyCards({ ...OBSERVED_PARAMETER_ROLES,
    locator_evidence: { signed_sources: 2, probe_actions: 3, replay_observations: 1,
      evidence_sha256_prefixes: [], prefix_chars: 12, finding_authority: false } })
    .find(row => row.name === '参数定位 · 名字形状');

  assert.match(card.detail, /来源计数不一致/);
  assert.doesNotMatch(card.detail, /来源 2 条/);
});

test('the card names injection surfaces while keeping them apart from the roles', () => {
  const card = parameterOnlyCards(OBSERVED_PARAMETER_ROLES, {
    schema: 'bba-task-injection-surfaces-v1', state: 'observed', surface_count: 3,
    surfaces: ['dom_markup_write', 'prototype_member_write'],
    surface_counts: { dom_markup_write: 2, prototype_member_write: 1 },
    runtime_effect: 'not_evaluated', linkage_to_parameters: 'not_established',
    raw_source_included: false, finding_authority: false })
    .find(row => row.name === '参数定位 · 名字形状');

  assert.match(card.detail, /注入面（静态源码评审）：DOM 标记写入 ×2、原型成员写入 ×1/);
  // The separation is the claim under test: no merged "role → sink" sentence.
  assert.match(card.detail, /与本参数类未建立数据流关联/);
  assert.doesNotMatch(card.detail, /检索词[^；]*→/);
  assert.match(card.detail, /不是漏洞结论/);
});

test('an unrecorded or authoritative surface projection is stated, not implied', () => {
  const unrecorded = parameterOnlyCards(OBSERVED_PARAMETER_ROLES, {
    schema: 'bba-task-injection-surfaces-v1', state: 'not_observed', surface_count: 0,
    surfaces: [], surface_counts: {}, runtime_effect: 'not_evaluated',
    linkage_to_parameters: 'not_established', raw_source_included: false,
    finding_authority: false }).find(row => row.name === '参数定位 · 名字形状');
  assert.match(unrecorded.detail, /注入面未记录（不等于没有写入点）/);

  const authoritative = parameterOnlyCards(OBSERVED_PARAMETER_ROLES, {
    state: 'observed', surface_counts: { dom_markup_write: 1 },
    linkage_to_parameters: 'not_established', runtime_effect: 'not_evaluated',
    raw_source_included: false, finding_authority: true })
    .find(row => row.name === '参数定位 · 名字形状');
  assert.match(authoritative.detail, /注入面投影越界，未据此展示/);
  assert.doesNotMatch(authoritative.detail, /DOM 标记写入 ×1/);
});

// --- whitebox (repository) evidence card ------------------------------------------------

const REPOSITORY_BASE = {
  state: 'static_candidates', coverage: 'partial',
  deployment_binding: 'not_established', website_association: 'not_established',
  finding_authority: false,
  cross_file_call_bindings: {
    schema: 'bba-repository-cross-file-bindings-v1', state: 'observed',
    binding_count: 3, bindings_omitted: 0, bindings_incomplete: 0,
    bindings_with_parameter_edges: 2, state_counts: { parsed: 2, incomplete: 1 },
    reason_counts: { exact_argument_binding: 2, argument_or_arity_ambiguous: 1 },
    binding_semantics: 'argument_binding_observation_not_dataflow_proof',
    dataflow: 'not_proven', finding_authority: false,
    execution_authority: false, accuracy_evaluated: false,
  },
  route_inventory: {
    schema: 'bba-python-fastapi-route-inventory-v1', state: 'observed',
    coverage: 'complete_for_python_fastapi_direct_decorators',
    files_total: 4, files_parsed: 4, candidate_count: 2,
    static_candidate_count: 2, incomplete_candidate_count: 0, routes_omitted: 0,
    route_manifest_sha256: '0'.repeat(64), routes: [],
  },
  candidate_refs: [
    { kind: 'taint_path', evidence_state: 'complete',
      guard_structure: { reported_relation_count: 2, predicate_shapes: ['identifier_or_truthiness'],
        path_definition_relations: { shared_definition: 1, no_shared_definition: 1, unknown: 0 },
        relations_truncated: false, mitigation_assessment: 'not_evaluated' } },
    { kind: 'taint_path', evidence_state: 'complete' },
    { kind: 'logic_rule', evidence_state: 'incomplete' },
    { kind: 'business_contract', evidence_state: 'incomplete',
      coordinate_binding: 'unordered_evidence_span_set', ordered_dataflow: 'not_proven',
      evidence_span_refs: [{ file_ref: 'a', start_line: 1, end_line: 1 },
        { file_ref: 'b', start_line: 2, end_line: 2 }] },
  ],
};

function repositoryOnlyCards(repository, dependencies) {
  const report = { verdict: { status: 'not_evaluated' },
    analysis_evidence: { repository, dependencies },
    parameter_roles: undefined, injection_surfaces: undefined };
  return taskCapabilityPresentation([], report, null);
}

function repositoryCard(repository) {
  return repositoryOnlyCards(repository).find(row => row.name === '源码静态证据 · 白盒');
}

function dependencyCard(dependencies) {
  return repositoryOnlyCards(undefined, dependencies).find(row => row.name === '依赖版本清单');
}

test('the whitebox card names each candidate kind and the guard context', () => {
  const card = repositoryCard(REPOSITORY_BASE);
  assert.ok(card, 'the card must exist when repository evidence is present');
  assert.equal(card.section, 'detail');
  assert.equal(card.state, 'partial');
  assert.match(card.detail, /跨文件数据流 2/);
  assert.match(card.detail, /逻辑规则 1/);
  assert.match(card.detail, /业务合同 1/);
  assert.match(card.detail, /guard 关系 1 条路径/);
  assert.match(card.detail, /定义重叠 1 \/ 不重叠 1/);
  assert.match(card.detail, /语义缓解未评估/);
  assert.match(card.detail, /业务合同为无序跨度集，数据流未证明/);
  assert.match(card.detail, /部署与站点绑定未建立/);
  assert.match(card.detail, /不表示漏洞/);
  assert.match(card.detail, /跨文件参数绑定 3 条（带参数边 2），仅为参数匹配观测，数据流未证明/);
  assert.match(card.detail, /静态路由 2 条，不是部署绑定/);
});

test('a guard or span set that was upgraded to a verdict makes the card refuse', () => {
  const mitigated = repositoryCard({ ...REPOSITORY_BASE, candidate_refs: [
    { kind: 'taint_path', guard_structure: {
      reported_relation_count: 1, predicate_shapes: ['comparison'],
      path_definition_relations: { shared_definition: 1, no_shared_definition: 0, unknown: 0 },
      relations_truncated: false, mitigation_assessment: 'mitigated' } }] });
  assert.equal(mitigated.state, 'invalid');
  assert.match(mitigated.detail, /升级成了结论/);
  assert.doesNotMatch(mitigated.detail, /跨文件数据流/);

  const ordered = repositoryCard({ ...REPOSITORY_BASE, candidate_refs: [
    { kind: 'business_contract', coordinate_binding: 'unordered_evidence_span_set',
      ordered_dataflow: 'ordered_directed_cpg_path', evidence_span_refs: [] }] });
  assert.equal(ordered.state, 'invalid');
  assert.match(ordered.detail, /升级成了结论/);
});

test('a cross-file binding aggregate upgraded to dataflow makes the card refuse', () => {
  for (const bad of [{ dataflow: 'ordered_directed_cpg_path' },
    { binding_semantics: 'exact_dataflow_proof' }, { finding_authority: true }]) {
    const card = repositoryCard({ ...REPOSITORY_BASE,
      cross_file_call_bindings: { ...REPOSITORY_BASE.cross_file_call_bindings, ...bad } });
    assert.equal(card.state, 'invalid', JSON.stringify(bad));
    assert.match(card.detail, /跨文件参数绑定/);
    assert.match(card.detail, /升级成了数据流结论/);
  }
});

test('a route inventory with an unrecognised shape makes the card refuse', () => {
  for (const bad of [{ schema: 'something-else' },
    { schema: undefined }, []]) {
    const card = repositoryCard({ ...REPOSITORY_BASE, route_inventory: bad });
    assert.equal(card.state, 'invalid', JSON.stringify(bad));
    assert.match(card.detail, /路由清单/);
    assert.doesNotMatch(card.detail, /静态路由 2 条/);
  }
});

test('a route inventory bound to another source snapshot makes the card refuse', () => {
  const snapshot = 'a'.repeat(64);
  const matching = repositoryCard({ ...REPOSITORY_BASE, selection_sha256: snapshot,
    route_inventory: { ...REPOSITORY_BASE.route_inventory, selection_sha256: snapshot } });
  assert.match(matching.detail, /静态路由 2 条，不是部署绑定/);

  const stale = repositoryCard({ ...REPOSITORY_BASE, selection_sha256: snapshot,
    route_inventory: { ...REPOSITORY_BASE.route_inventory, selection_sha256: 'b'.repeat(64) } });
  assert.equal(stale.state, 'invalid');
  assert.match(stale.detail, /不同源码快照/);
  assert.doesNotMatch(stale.detail, /静态路由 2 条/);
});

test('repository bindings or authority that were upgraded make the card refuse', () => {
  for (const bad of [{ deployment_binding: 'established' },
    { website_association: 'observed' }, { finding_authority: true }]) {
    const card = repositoryCard({ ...REPOSITORY_BASE, ...bad });
    assert.equal(card.state, 'invalid', JSON.stringify(bad));
    assert.match(card.detail, /投影越界/);
  }
});

test('a review with no candidates is partial and never reads as clean', () => {
  const card = repositoryCard({ ...REPOSITORY_BASE, candidate_refs: [] });
  assert.equal(card.state, 'partial');
  assert.match(card.detail, /未记录到静态候选/);
  assert.match(card.detail, /不等于代码没有问题/);
});

test('an unrecognised candidate field makes the card refuse instead of guessing', () => {
  const card = repositoryCard({ ...REPOSITORY_BASE, candidate_refs: [
    { kind: 'sql_injection' }] });
  assert.equal(card.state, 'invalid');
  assert.match(card.detail, /无法识别的候选字段/);
});

test('no repository projection means no whitebox card at all', () => {
  assert.equal(repositoryCard(undefined), undefined);
  assert.equal(repositoryCard({ state: 'not_observed' }), undefined);
});

test('the dependency card reports exact-version matches with its limits', () => {
  const card = dependencyCard({ state: 'resolved_lockfile_inventory', reachable: 'not_established',
    runtime_effect: 'not_evaluated', finding_authority: false,
    matches: [{ package: 'x', observed_version: '1.0.0', case_id: 'CVE-1' }] });
  assert.ok(card, 'the card must exist when a dependency inventory was recorded');
  assert.equal(card.state, 'observed');
  assert.match(card.detail, /1 条精确版本匹配/);
  assert.match(card.detail, /运行时可达未评估/);
  assert.match(card.detail, /不表示漏洞/);
});

test('a dependency inventory with no match is partial, not clean', () => {
  const card = dependencyCard({ state: 'resolved_lockfile_inventory', reachable: 'not_established',
    runtime_effect: 'not_evaluated', finding_authority: false, matches: [] });
  assert.equal(card.state, 'partial');
  assert.match(card.detail, /不等于依赖没有已知问题/);
});

test('a dependency card refuses reachability or authority upgrades', () => {
  for (const bad of [{ reachable: 'established' }, { runtime_effect: 'observed' },
    { finding_authority: true }]) {
    const card = dependencyCard({ state: 'resolved_lockfile_inventory', reachable: 'not_established',
      runtime_effect: 'not_evaluated', finding_authority: false, matches: [], ...bad });
    assert.equal(card.state, 'invalid', JSON.stringify(bad));
    assert.match(card.detail, /升级成了可达性或结论/);
  }
  assert.equal(dependencyCard({ state: 'not_observed' }), undefined);
});

test('a task with no whitebox evidence keeps the card set unchanged', () => {
  const report = { verdict: { status: 'not_evaluated' }, analysis_evidence: {} };
  const names = taskCapabilityPresentation([], report, null).map(row => row.name);
  assert.ok(!names.includes('源码静态证据 · 白盒'));
  assert.ok(!names.includes('依赖版本清单'));
});
