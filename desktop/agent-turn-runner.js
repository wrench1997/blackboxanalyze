'use strict';

(() => {
const TOOL_NAMES = new Set(['analyze_current_page', 'inspect_http_history', 'navigate_safe_link',
  'query_source_candidates', 'run_authorized_preflight']);
const MAX_CHAT_MESSAGES = 16;
const PLAN_PROVIDER_FAILURES = new Set([
  'deepseek_http_error', 'deepseek_unavailable', 'deepseek_response_too_large',
  'deepseek_response_invalid', 'deepseek_model_identity_mismatch', 'deepseek_plan_response_invalid',
]);
// Keep the autonomous turn useful without letting a malformed plan loop.
// Page analysis is once per turn; HTTP history may be read again only after
// its task-bound projection changes. A successful
// safe navigation captures the destination itself, so exploration can continue
// by choosing a fresh link from that newly captured page.
// Give the planner room to follow a few more evidence-backed same-origin
// links in one conversational turn. The task-scoped proxy budget and the
// one-shot preflight contract remain the actual execution bounds.
const MAX_TOOLS = 6;

function validPlan(plan) {
  if (!plan || typeof plan !== 'object' || Array.isArray(plan) ||
      !['call_tool', 'ask', 'answer'].includes(plan.decision) ||
      typeof plan.message !== 'string' || !plan.message.trim() || plan.message.length > 1200) return false;
  const keys = Object.keys(plan).sort().join(',');
  if (plan.decision === 'call_tool' && plan.tool === 'navigate_safe_link') {
    const args = plan.arguments;
    return keys === 'arguments,decision,message,tool' &&
      !!args && typeof args === 'object' && !Array.isArray(args) &&
      Object.keys(args).sort().join(',') === 'capture_id,link_id' &&
      typeof args.capture_id === 'string' &&
      /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(args.capture_id) &&
      typeof args.link_id === 'string' && /^link_[1-9][0-9]{0,3}$/.test(args.link_id);
  }
  if (plan.decision === 'call_tool' && plan.tool === 'query_source_candidates') {
    const args = plan.arguments;
    return keys === 'arguments,decision,message,tool' &&
      !!args && typeof args === 'object' && !Array.isArray(args) &&
      Object.keys(args).sort().join(',') === 'limit,offset,selection_sha256' &&
      typeof args.selection_sha256 === 'string' && /^[0-9a-f]{64}$/.test(args.selection_sha256) &&
      Number.isSafeInteger(args.offset) && args.offset >= 32 && args.offset <= 192 && args.offset % 8 === 0 &&
      args.limit === 8;
  }
  return keys === 'decision,message,tool' &&
    (plan.decision === 'call_tool' ? TOOL_NAMES.has(plan.tool) : plan.tool === null);
}

function continuationMessage(outcomes) {
  const feedback = outcomes.map(row=>`${row.tool}${row.link_id?` ${row.link_id}`:''}: ${row.status}${row.failure_class?` (${row.failure_class})`:''}`).join('；');
  return `工具实际反馈：${feedback}。本轮最多自动调用 ${MAX_TOOLS} 次工具；页面分析最多一次，HTTP 历史有新观测且需要明细时可再检查，未变化则不要重复；安全导航会自动采集新页面，可从新捕获页继续选择尚未使用的同源链接。run_authorized_preflight 是一次性高权限入口，只能在任务仍为 created 且服务端报告本地授权 capability 时调用；开始后任务不能再次执行工具，未知结果绝不重发。请根据更新后的任务观测重新选择下一步；失败不等于完成，不要重复未变化的观测或失败链接。若失败后已成功读取替代观测，最终回答也不要建议用户立即重试原失败动作；只有明确指出失败条件或输入已改变时，才可建议后续重试。系统能自行采集的页面/请求观测不要交给用户手工填写；证据足够时直接归纳，不得把候选分数说成漏洞确认。`;
}

function httpHistoryAskReconsiderationMessage() {
  return '你上一轮选择向用户提问。当前任务摘要表明，同一任务已有尚未读取的 HTTP 观察；读取它只查看已记录的内容，不会发送、重放或修改请求。请重新审视原用户问题：若回答确实依赖请求/响应明细，可选择只读 inspect_http_history；若不依赖这些明细，就直接回答；若确实缺少测试授权、用户身份或人工业务状态等不能自动取得的信息，仍可 ASK。此次复核只允许 inspect_http_history，不要选择页面分析、导航、授权预检、发送或重放动作。';
}

function planContractRepairMessage() {
  return '上一轮结构化计划未通过本地工具合同校验，因此没有派发新的工具。请根据原始用户请求、任务摘要和已完成工具回执重新规划，并只返回符合约定 JSON Schema 的完整对象：decision、tool、message、arguments 四个字段必须齐全且无其他字段；decision 只能是 call_tool、ask、answer；工具必须来自当前允许清单；ask、answer 和无参数工具的 arguments 必须为空对象；navigate_safe_link 只能使用当前摘要提供的 capture_id 与 link_id。若无法确定一个合规动作，请 answer 或 ask，不要猜测参数。';
}

function trimPlanningMessages(messages) {
  while (messages.length > MAX_CHAT_MESSAGES) messages.splice(0, 2);
}

function finalizationMessages(planningMessages, reason) {
  const summaries = {
    repeated_tool_suppressed: 'DeepSeek 重复选择了已执行的工具或链接；重复动作已被阻止。',
    tool_budget_exhausted: `本轮 ${MAX_TOOLS} 次工具调用已用完；下一项提议未执行。`,
    planner_contract_rejected_after_tools: '后续计划未通过工具合同；没有派发新工具。',
    planner_provider_failed_after_tools: 'DeepSeek 后续规划请求失败；没有派发新工具。',
  };
  const context = planningMessages.map(row => ({ ...row }));
  while (context.length > MAX_CHAT_MESSAGES - 2) context.splice(0, 2);
  context.push(
    { role: 'assistant', content: `本轮自动化已收束：${summaries[reason]}` },
    { role: 'user', content: '请基于上面已完成的工具反馈和当前任务摘要，用自然中文回答用户原问题。准确区分已完成观察、被阻止的动作和未知；不得说被阻止的动作已经执行，不要把页面/HTTP观察或模型候选说成漏洞确认，也不要建议重复已完成步骤。' },
  );
  return context;
}

function historyKey(hash) {
  return `inspect_http_history:${typeof hash === 'string' && /^[0-9a-f]{64}$/.test(hash) ? hash : 'unknown'}`;
}

function toolKeyFor(plan, result) {
  if (plan.tool === 'navigate_safe_link')
    return `${plan.tool}:${plan.arguments.capture_id}:${plan.arguments.link_id}`;
  if (plan.tool === 'query_source_candidates')
    return `${plan.tool}:${plan.arguments.selection_sha256}:${plan.arguments.offset}`;
  if (plan.tool === 'inspect_http_history') return historyKey(result?.http_history_projection_sha256);
  return plan.tool;
}

function isPlanContractRejection(error) {
  // Electron IPC preserves the Error message but drops custom Error fields.
  // Accept only this exact, allowlisted TaskClient rendering when that happens.
  if (error?.code === 'deepseek_plan_contract_rejected') return true;
  if (typeof error?.message !== 'string') return false;
  const message = error.message
    .replace(/^Error invoking remote method ['"]workbench['"]:\s*/, '')
    .replace(/^Error:\s*/, '');
  return /^任务服务 HTTP 502：deepseek_plan_(?:contract_rejected|tool_not_allowed|action_not_allowed)$/.test(message);
}

function isRecoverablePlanShapeRejection(error) {
  if (error?.code === 'deepseek_plan_contract_rejected') return true;
  if (typeof error?.message !== 'string') return false;
  const message = error.message
    .replace(/^Error invoking remote method ['"]workbench['"]:\s*/, '')
    .replace(/^Error:\s*/, '');
  return message === '任务服务 HTTP 502：deepseek_plan_contract_rejected';
}

function isPlanToolNotAllowed(error) {
  if (error?.code === 'deepseek_plan_tool_not_allowed') return true;
  if (typeof error?.message !== 'string') return false;
  const message = error.message
    .replace(/^Error invoking remote method ['"]workbench['"]:\s*/, '')
    .replace(/^Error:\s*/, '');
  return /^任务服务 HTTP 502：deepseek_plan_tool_not_allowed$/.test(message);
}

function isPlanProviderFailure(error) {
  if (PLAN_PROVIDER_FAILURES.has(error?.code)) return true;
  if (typeof error?.message !== 'string') return false;
  const message = error.message
    .replace(/^Error invoking remote method ['"]workbench['"]:\s*/, '')
    .replace(/^Error:\s*/, '');
  const match = /^任务服务 HTTP (502|503)：(deepseek_[a-z0-9_]+)$/.exec(message);
  if (!match || !PLAN_PROVIDER_FAILURES.has(match[2])) return false;
  return Number(match[1]) === (match[2] === 'deepseek_unavailable' ? 503 : 502);
}

async function runAgentTurn({ messages, requestPlan, executeTool, complete, onPlan = () => {},
  pullGuidance = null, shouldPause = null }) {
  if (!Array.isArray(messages) || messages.length < 1 || typeof requestPlan !== 'function' ||
      typeof executeTool !== 'function' || typeof complete !== 'function') {
    throw new TypeError('invalid_agent_turn_dependencies');
  }

  const planningMessages = messages.map(row => ({ ...row }));
  const usedTools = [];
  const usedToolKeys = [];
  const toolOutcomes = [];
  let historyRefreshReminderIssued = false;
  let historyAskReconsiderationUsed = false;
  let pendingHistoryAsk = null;
  let planContractRepairUsed = false;
  // One extra planning turn may be used to point out changed, unread HTTP
  // observations. The model still chooses whether a read is relevant. One
  // additional turn may repair a rejected JSON plan; it cannot bypass any
  // server or adapter validation and is never repeated.
  for (let step = 0; step <= MAX_TOOLS + 3; step += 1) {
    // Two things a user must be able to do *while* the agent works: stop it between steps, and say
    // something that changes the next plan.  Both are checked here, before any new request goes out.
    if (typeof shouldPause === 'function' && await shouldPause()) {
      return { decision: 'paused', content: '', model: null, usedTools, toolOutcomes,
        turn_stop_reason: 'paused_by_user' };
    }
    // From the second step only: the first request already carries the user's own sentence.
    if (step > 0 && typeof pullGuidance === 'function') {
      const guidance = await pullGuidance();
      if (typeof guidance === 'string' && guidance.trim()) {
        planningMessages.push({ role: 'user', content: `【运行中的引导】${guidance.trim()}` });
        trimPlanningMessages(planningMessages);
      }
    }
    let result;
    try {
      result = await requestPlan(planningMessages);
    } catch (error) {
      if (pendingHistoryAsk && (isPlanContractRejection(error) || isPlanProviderFailure(error))) {
        return { decision: 'ask', content: pendingHistoryAsk.content, model: pendingHistoryAsk.model,
          usedTools, toolOutcomes, history_ask_reconsideration: 'planner_unavailable' };
      }
      if (!planContractRepairUsed && isRecoverablePlanShapeRejection(error)) {
        planContractRepairUsed = true;
        planningMessages.push(
          { role: 'assistant', content: '本次结构化计划未通过本地合同校验；没有派发新工具。' },
          { role: 'user', content: planContractRepairMessage() },
        );
        trimPlanningMessages(planningMessages);
        continue;
      }
      // A malformed first plan is not a reason to leave the user with an empty
      // turn. After one bounded schema-repair attempt, give the normal,
      // text-only chat endpoint one chance to explain the task state.
      const stoppedAfterTools = usedTools.length > 0;
      const plannerProviderFailed = stoppedAfterTools && isPlanProviderFailure(error);
      if (isPlanContractRejection(error) || plannerProviderFailed) {
        const stopReason = plannerProviderFailed
          ? 'planner_provider_failed_after_tools'
          : 'planner_contract_rejected_after_tools';
        const completionMessages = stoppedAfterTools
          ? finalizationMessages(planningMessages, stopReason)
          : messages;
        const final = await complete(completionMessages, stoppedAfterTools
          ? { turnStopReason: stopReason, toolOutcomes: [...toolOutcomes] }
          : {});
        const stage = usedTools.length > 0 ? 'after_tools' : 'before_tools';
        const plannerFallback = plannerProviderFailed
          ? 'plan_provider_failed_after_tools'
          : isPlanToolNotAllowed(error)
            ? `plan_tool_not_allowed_${stage}`
            : `plan_contract_rejected_${stage}`;
        return { decision: 'answer', content: final.content, model: final.model,
          usedTools, toolOutcomes, planner_fallback: plannerFallback,
          ...(stoppedAfterTools ? { turn_stop_reason: stopReason,
            ...(final.source ? { finalization_source: final.source } : {}) } : {}) };
      }
      throw error;
    }
    const plan = result?.plan;
    if (!validPlan(plan)) {
      if (pendingHistoryAsk) {
        return { decision: 'ask', content: pendingHistoryAsk.content, model: pendingHistoryAsk.model,
          usedTools, toolOutcomes, history_ask_reconsideration: 'plan_rejected' };
      }
      throw new Error('DeepSeek 计划不符合桌面工具合同');
    }
    onPlan({ result, plan, step, usedTools: [...usedTools] });

    if (plan.decision === 'ask') {
      if (!historyAskReconsiderationUsed && result?.read_only_http_history_available === true &&
          !usedTools.includes('inspect_http_history') && usedTools.length < MAX_TOOLS) {
        historyAskReconsiderationUsed = true;
        pendingHistoryAsk = { content: plan.message, model: result.receipt?.model };
        planningMessages.push(
          { role: 'assistant', content: plan.message },
          { role: 'user', content: httpHistoryAskReconsiderationMessage() },
        );
        trimPlanningMessages(planningMessages);
        continue;
      }
      return { decision: 'ask', content: plan.message, model: result.receipt?.model, usedTools, toolOutcomes,
        ...(pendingHistoryAsk ? { history_ask_reconsideration: 'ask_retained' } : {}) };
    }
    if (pendingHistoryAsk && plan.decision === 'call_tool' && plan.tool !== 'inspect_http_history') {
      return { decision: 'ask', content: pendingHistoryAsk.content, model: pendingHistoryAsk.model,
        usedTools, toolOutcomes, history_ask_reconsideration: 'non_history_tool_suppressed' };
    }
    if (plan.decision === 'answer') {
      const historyIndex=usedTools.lastIndexOf('inspect_http_history');
      const newHistoryKey=historyKey(result?.http_history_projection_sha256);
      const navigationSinceHistory=historyIndex>=0 && toolOutcomes.slice(historyIndex+1)
        .some(row=>row.tool==='navigate_safe_link'&&row.status==='completed');
      if(!historyRefreshReminderIssued&&usedTools.length<MAX_TOOLS&&historyIndex>=0&&
         toolOutcomes[historyIndex]?.status==='completed'&&navigationSinceHistory&&
         usedToolKeys[historyIndex]!==historyKey(null)&&newHistoryKey!==historyKey(null)&&
         newHistoryKey!==usedToolKeys[historyIndex]){
        historyRefreshReminderIssued=true;
        planningMessages.push(
          {role:'assistant',content:plan.message},
          {role:'user',content:'导航后本任务出现了新的 HTTP 观测，先前的历史检查只覆盖旧记录。若用户需要新页面请求的状态或响应明细，请先只读检查新历史；若不需要，可直接回答。不要猜测尚未检查的明细。'},
        );
        while(planningMessages.length>MAX_CHAT_MESSAGES)planningMessages.splice(0,2);
        continue;
      }
      // The follow-up plan was built against the refreshed, task-bound
      // observation projection. Replacing its grounded answer with an
      // unrelated chat completion over the original user messages can make
      // the assistant claim that the tool never ran. Use the planner's
      // user-facing answer; tool receipts remain separately persisted.
      return { decision: 'answer', content: plan.message, model: result.receipt?.model, usedTools, toolOutcomes };
    }

    const toolKey=toolKeyFor(plan,result);
    if (usedTools.length >= MAX_TOOLS) {
      const final = await complete(finalizationMessages(planningMessages, 'tool_budget_exhausted'),
        { turnStopReason: 'tool_budget_exhausted', toolOutcomes: [...toolOutcomes] });
      return { decision: 'answer', content: final.content, model: final.model, usedTools, toolOutcomes,
        turn_stop_reason: 'tool_budget_exhausted',
        ...(final.source ? { finalization_source: final.source } : {}) };
    }
    const unknownHistoryKey=historyKey(null);
    if (usedToolKeys.includes(toolKey) || (plan.tool==='inspect_http_history' &&
        (usedToolKeys.includes(unknownHistoryKey) ||
         (toolKey===unknownHistoryKey && usedTools.includes(plan.tool))))) {
      const final = await complete(finalizationMessages(planningMessages, 'repeated_tool_suppressed'),
        { turnStopReason: 'repeated_tool_suppressed', toolOutcomes: [...toolOutcomes] });
      return { decision: 'answer', content: final.content, model: final.model, usedTools, toolOutcomes,
        repeat_suppressed: true, turn_stop_reason: 'repeated_tool_suppressed',
        ...(final.source ? { finalization_source: final.source } : {}) };
    }

    const execution=await executeTool({ result, plan, step: usedTools.length + 1 });
    // Legacy adapters returned no structured result; only the new object
    // contract carries a recoverable, durably recorded failure.
    const outcome=execution===null||typeof execution!=='object'?{status:'completed'}:execution;
    const completedKeys=Object.keys(outcome).sort().join(',');
    const hasHistoryReceipt=plan.tool==='inspect_http_history' &&
      completedKeys==='history_projection_sha256,status' &&
      typeof outcome.history_projection_sha256==='string' &&
      /^[0-9a-f]{64}$/.test(outcome.history_projection_sha256);
    if(!outcome||typeof outcome!=='object'||Array.isArray(outcome)||
      (outcome.status==='completed'?(completedKeys!=='status'&&!hasHistoryReceipt):
        outcome.status!=='failed'||Object.keys(outcome).sort().join(',')!=='failure_class,status'||
        !['source_analysis_failed','http_history_unavailable','safe_navigation_candidate_stale',
          'safe_navigation_candidate_unavailable','browser_navigation_failed','preflight_unavailable',
          'preflight_start_rejected','preflight_outcome_unknown','preflight_failed','task_state_changed',
          'browser_unavailable'].includes(outcome.failure_class)))
      throw new Error('工具反馈不符合已持久化结果合同');
    if(outcome.status==='failed'&&['task_state_changed','browser_unavailable'].includes(outcome.failure_class))
      throw new Error(`工具反馈表明任务状态或浏览器权限已变化（${outcome.failure_class}）；停止本轮工具规划`);
    // Bind successful inspection to the actual persisted receipt, which may
    // differ from the plan snapshot after the renderer flushes observations.
    usedToolKeys.push(plan.tool==='inspect_http_history' && outcome.status==='completed'
      ? historyKey(hasHistoryReceipt ? outcome.history_projection_sha256 : null) : toolKey);
    usedTools.push(plan.tool);
    if (pendingHistoryAsk && plan.tool === 'inspect_http_history') pendingHistoryAsk = null;
    toolOutcomes.push({tool:plan.tool,...(plan.tool==='navigate_safe_link'?{link_id:plan.arguments.link_id}:{}),
      status:outcome.status,...(outcome.status==='failed'?{failure_class:outcome.failure_class}:{})});
    if(outcome.status==='failed'&&outcome.failure_class==='preflight_outcome_unknown'){
      return {decision:'answer',content:'授权预检结果暂时无法确认。为避免重复执行，自动流程已停止；请查看当前任务事件与报告，确认执行记录后再决定下一步。当前没有漏洞确认结论。',
        usedTools,toolOutcomes};
    }
    if(plan.tool==='run_authorized_preflight'&&
       (outcome.status==='completed'||outcome.failure_class==='preflight_failed')){
      // The worker has made the task terminal. Do not ask the planner for
      // another action. The completion callback may use a text-only,
      // task-bound chat to explain the durable receipt; it must never plan or
      // dispatch another tool from this terminal branch.
      const final=await complete(messages,{terminalPreflight:true,toolOutcomes:[...toolOutcomes]});
      return {decision:'answer',content:final.content,model:final.model,usedTools,toolOutcomes,
        post_preflight_summary:true,
        post_preflight_summary_source:final.source==='deepseek_task_chat'
          ?'deepseek_task_chat':'task_service_receipt'};
    }
    planningMessages.push(
      { role: 'assistant', content: plan.message },
      { role: 'user', content: continuationMessage(toolOutcomes) },
    );
    trimPlanningMessages(planningMessages);
  }

  // The loop's final plan is either terminal or a suppressed repeat.
  throw new Error('agent_turn_step_limit_invariant');
}

const api = Object.freeze({ MAX_TOOLS, runAgentTurn, validPlan });
if (typeof module !== 'undefined' && module.exports) module.exports = api;
if (typeof window !== 'undefined') window.BBAAgentTurn = api;
})();
