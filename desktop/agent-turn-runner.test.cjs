'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { MAX_TOOLS, runAgentTurn, validPlan } = require('./agent-turn-runner.js');

const tool = (name, message = `读取 ${name}`) => ({
  plan: { decision: 'call_tool', tool: name, message }, receipt: { model: 'DeepSeek-test' },
});
const terminal = (decision, message = '完成') => ({
  plan: { decision, tool: null, message }, receipt: { model: 'DeepSeek-test' },
});

test('automatically chains distinct read-only observations and then summarizes once', async () => {
  const requested = [], executed = [], completed = [];
  const finalAnswer='已读取页面与 HTTP 历史；当前只有客户端观测，没有漏洞确认。';
  const plans = [tool('analyze_current_page'), tool('inspect_http_history'), terminal('answer',finalAnswer)];
  const result = await runAgentTurn({
    messages: [{ role: 'user', content: '分析当前授权网站' }],
    requestPlan: async messages => { requested.push(messages); return plans.shift(); },
    executeTool: async input => executed.push(input.plan.tool),
    complete: async messages => { completed.push(messages); return { content: '基于观测的总结', model: 'DeepSeek' }; },
  });
  assert.deepEqual(executed, ['analyze_current_page', 'inspect_http_history']);
  assert.equal(requested.length, 3);
  assert.match(requested[1].at(-1).content, /不要交给用户手工填写/);
  assert.deepEqual(result.usedTools, ['analyze_current_page', 'inspect_http_history']);
  assert.equal(result.content, finalAnswer);
  assert.equal(result.model,'DeepSeek-test');
  assert.equal(completed.length, 0);
});

test('a guidance typed while the agent runs changes the next plan request', async () => {
  const requested = [];
  const plans = [tool('analyze_current_page'), terminal('answer', '已按引导调整')];
  let pulled = false;
  const result = await runAgentTurn({
    messages: [{ role: 'user', content: '看看这个页面' }],
    requestPlan: async messages => { requested.push(messages.map(row => row.content)); return plans.shift(); },
    executeTool: async () => ({ status: 'completed' }),
    complete: async () => ({ content: 'unused', model: 'DeepSeek' }),
    pullGuidance: async () => (pulled ? null : (pulled = true, '先只看表单，别管网络请求')),
  });
  assert.equal(requested.length, 2);
  // The first plan is sent before any guidance exists; the second must carry it.
  assert.ok(!requested[0].some(text => /运行中的引导/.test(text)));
  assert.ok(requested[1].some(text => /运行中的引导.*先只看表单/.test(text)));
  assert.deepEqual(result.usedTools, ['analyze_current_page']);
});

test('pausing between steps stops the turn before another plan is requested', async () => {
  let plansRequested = 0;
  let paused = false;
  const result = await runAgentTurn({
    messages: [{ role: 'user', content: '分析当前授权网站' }],
    requestPlan: async () => { plansRequested += 1; return tool('analyze_current_page'); },
    executeTool: async () => { paused = true; return { status: 'completed' }; },
    complete: async () => ({ content: 'should not be used', model: 'DeepSeek' }),
    shouldPause: async () => paused,
  });
  assert.equal(plansRequested, 1);
  assert.equal(result.decision, 'paused');
  assert.equal(result.turn_stop_reason, 'paused_by_user');
  assert.deepEqual(result.usedTools, ['analyze_current_page']);
});

test('asks the user only when the planner reaches a true human-owned dependency', async () => {
  let toolsRun = 0;
  const result = await runAgentTurn({
    messages: [{ role: 'user', content: '分析当前授权网站' }],
    requestPlan: async () => ({ ...terminal('ask', '需要你确认测试授权范围。'),
      read_only_http_history_available: false }),
    executeTool: async () => { toolsRun += 1; },
    complete: async () => { throw new Error('should_not_complete'); },
  });
  assert.equal(result.decision, 'ask');
  assert.equal(toolsRun, 0);
});

test('reconsiders an ASK once when unread task-bound HTTP history is available', async () => {
  const requests = [], executed = [];
  const plans = [
    { ...terminal('ask', '还需要请求响应细节。'), read_only_http_history_available: true },
    terminal('answer', '根据已记录的响应摘要，这只是客户端观察，不能确认漏洞。'),
  ];
  const result = await runAgentTurn({
    messages: [{ role: 'user', content: '分析刚才任务的请求和响应差异。' }],
    requestPlan: async messages => { requests.push(messages.map(row => ({ ...row }))); return plans.shift(); },
    executeTool: async ({ plan }) => { executed.push(plan.tool); return { status: 'completed' }; },
    complete: async () => { throw new Error('unexpected_completion'); },
  });
  assert.equal(requests.length, 2);
  assert.match(requests[1][0].content, /分析刚才任务的请求和响应差异/);
  assert.equal(requests[1].at(-2).content, '还需要请求响应细节。');
  assert.match(requests[1].at(-1).content, /只读 inspect_http_history/);
  assert.match(requests[1].at(-1).content, /不要选择页面分析、导航、授权预检、发送或重放动作/);
  assert.deepEqual(executed, []);
  assert.equal(result.decision, 'answer');
  assert.match(result.content, /不能确认漏洞/);
});

test('reconsidered ASK may choose only the read-only history tool', async () => {
  const requests = [], executed = [];
  const plans = [
    { ...terminal('ask', '还需要请求响应细节。'), read_only_http_history_available: true },
    { plan: { decision: 'call_tool', tool: 'analyze_current_page', message: '继续页面分析。' } },
  ];
  const result = await runAgentTurn({
    messages: [{ role: 'user', content: '分析请求差异。' }],
    requestPlan: async messages => { requests.push(messages); return plans.shift(); },
    executeTool: async ({ plan }) => { executed.push(plan.tool); return { status: 'completed' }; },
    complete: async () => { throw new Error('unexpected_completion'); },
  });
  assert.equal(requests.length, 2);
  assert.deepEqual(executed, []);
  assert.equal(result.decision, 'ask');
  assert.equal(result.content, '还需要请求响应细节。');
  assert.equal(result.history_ask_reconsideration, 'non_history_tool_suppressed');
});

test('reconsideration retains ASK if the planner is unavailable or still needs a human', async () => {
  let requests = 0, toolsRun = 0;
  const result = await runAgentTurn({
    messages: [{ role: 'user', content: '分析请求差异。' }],
    requestPlan: async () => {
      requests += 1;
      if (requests === 1) return { ...terminal('ask', '请确认该用户身份。'),
        read_only_http_history_available: true };
      return terminal('ask', '仍需确认该用户身份。');
    },
    executeTool: async () => { toolsRun += 1; },
    complete: async () => { throw new Error('unexpected_completion'); },
  });
  assert.equal(requests, 2);
  assert.equal(toolsRun, 0);
  assert.equal(result.decision, 'ask');
  assert.equal(result.content, '仍需确认该用户身份。');
  assert.equal(result.history_ask_reconsideration, 'ask_retained');
});

test('does not spend an extra planning call on unread history after exhausting the tool budget', async () => {
  const makeNavigation = index => ({ plan: {
    decision: 'call_tool', tool: 'navigate_safe_link', message: `读取第 ${index} 个页面。`,
    arguments: { capture_id: `${String(index).padStart(8, '0')}-aaaa-4aaa-8aaa-${String(index).padStart(12, '0')}`,
      link_id: `link_${index}` },
  } });
  const plans = Array.from({ length: MAX_TOOLS }, (_, index) => makeNavigation(index + 1));
  plans.push({ ...terminal('ask', '需要你确认下一步。'), read_only_http_history_available: true });
  let requests = 0, executions = 0;
  const result = await runAgentTurn({
    messages: [{ role: 'user', content: '继续探索。' }],
    requestPlan: async () => { requests += 1; return plans.shift(); },
    executeTool: async () => { executions += 1; return { status: 'completed' }; },
    complete: async () => { throw new Error('unexpected_completion'); },
  });
  assert.equal(requests, MAX_TOOLS + 1);
  assert.equal(executions, MAX_TOOLS);
  assert.equal(result.decision, 'ask');
  assert.equal(result.content, '需要你确认下一步。');
});

test('suppresses repeated read tools on the same page state', async () => {
  let planIndex = 0;
  const executed = [];
  let completionMessages = null, completionOptions = null;
  const plans = [tool('analyze_current_page'), tool('analyze_current_page')];
  const result = await runAgentTurn({
    messages: [{ role: 'user', content: '分析' }],
    requestPlan: async () => plans[planIndex++],
    executeTool: async ({ plan }) => executed.push(plan.tool),
    complete: async (messages, options) => {
      completionMessages = messages;
      completionOptions = options;
      return { content: '当前证据有限', model: 'DeepSeek' };
    },
  });
  assert.deepEqual(executed, ['analyze_current_page']);
  assert.equal(result.repeat_suppressed, true);
  assert.equal(result.turn_stop_reason, 'repeated_tool_suppressed');
  assert.equal(result.content, '当前证据有限');
  assert.ok(completionMessages.some(row => row.content.includes('analyze_current_page: completed')));
  assert.match(completionMessages.at(-2).content, /重复选择/);
  assert.match(completionMessages.at(-1).content, /不得说被阻止的动作已经执行/);
  assert.deepEqual(completionMessages.map(row => row.role), ['user', 'assistant', 'user', 'assistant', 'user']);
  assert.equal(completionOptions.turnStopReason, 'repeated_tool_suppressed');
  assert.deepEqual(completionOptions.toolOutcomes.map(row => row.status), ['completed']);
});

test('can inspect changed HTTP history after navigation while retaining the per-turn budget', async () => {
  const a='a'.repeat(64), b='b'.repeat(64);
  const plans=[
    {...tool('inspect_http_history'),http_history_projection_sha256:a},
    {plan:{decision:'call_tool',tool:'navigate_safe_link',message:'读取新页面。',arguments:{
      capture_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',link_id:'link_1'}}},
    {...tool('inspect_http_history'),http_history_projection_sha256:b},
    terminal('answer','已查看新页面与新请求。'),
  ];
  const executed=[];
  const result=await runAgentTurn({
    messages:[{role:'user',content:'探索并检查请求'}],
    requestPlan:async()=>plans.shift(),
    executeTool:async({plan})=>{
      executed.push(plan.tool);
      if(plan.tool==='inspect_http_history')return {status:'completed',history_projection_sha256:executed.length===1?a:b};
      return {status:'completed'};
    },
    complete:async()=>{throw new Error('unexpected_completion');},
  });
  assert.deepEqual(executed,['inspect_http_history','navigate_safe_link','inspect_http_history']);
  assert.equal(result.content,'已查看新页面与新请求。');
  assert.deepEqual(result.toolOutcomes.map(row=>Object.keys(row).sort()),[
    ['status','tool'],['link_id','status','tool'],['status','tool'],
  ]);
});

test('uses the actual history receipt after a flush and suppresses an unchanged projection', async () => {
  const a='a'.repeat(64), b='b'.repeat(64);
  const plans=[{...tool('inspect_http_history'),http_history_projection_sha256:a},
    {...tool('inspect_http_history'),http_history_projection_sha256:b}];
  let executions=0;
  const result=await runAgentTurn({
    messages:[{role:'user',content:'检查请求'}],requestPlan:async()=>plans.shift(),
    executeTool:async()=>{executions++;return {status:'completed',history_projection_sha256:b};},
    complete:async()=>({content:'已读取当前历史。',model:'DeepSeek-test'}),
  });
  assert.equal(executions,1);
  assert.equal(result.repeat_suppressed,true);
});

test('older or malformed history receipts cannot authorize a repeat', async () => {
  const a='a'.repeat(64);
  const plans=[{...tool('inspect_http_history'),http_history_projection_sha256:a},
    {...tool('inspect_http_history'),http_history_projection_sha256:'b'.repeat(64)}];
  let executions=0;
  const result=await runAgentTurn({
    messages:[{role:'user',content:'检查请求'}],requestPlan:async()=>plans.shift(),
    executeTool:async()=>{executions++;return {status:'completed'};},
    complete:async()=>({content:'已读取现有历史。',model:'DeepSeek-test'}),
  });
  assert.equal(executions,1);
  assert.equal(result.repeat_suppressed,true);
});

test('a failed history read can be retried only when the observed projection changes', async () => {
  const a='a'.repeat(64), b='b'.repeat(64);
  const plans=[{...tool('inspect_http_history'),http_history_projection_sha256:a},
    {...tool('inspect_http_history'),http_history_projection_sha256:b},terminal('answer')];
  let executions=0;
  const result=await runAgentTurn({
    messages:[{role:'user',content:'检查请求'}],requestPlan:async()=>plans.shift(),
    executeTool:async()=>++executions===1
      ?{status:'failed',failure_class:'http_history_unavailable'}
      :{status:'completed',history_projection_sha256:b},
    complete:async()=>{throw new Error('unexpected_completion');},
  });
  assert.equal(executions,2);
  assert.deepEqual(result.toolOutcomes,[
    {tool:'inspect_http_history',status:'failed',failure_class:'http_history_unavailable'},
    {tool:'inspect_http_history',status:'completed'},
  ]);
});

test('asks the planner to reconsider an answer when navigation produced unread HTTP observations', async () => {
  const a='a'.repeat(64), b='b'.repeat(64);
  const plans=[
    {...tool('inspect_http_history'),http_history_projection_sha256:a},
    {plan:{decision:'call_tool',tool:'navigate_safe_link',message:'读取新页面。',arguments:{
      capture_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',link_id:'link_1'}}},
    {...terminal('answer','已有旧记录。'),http_history_projection_sha256:b},
    {...tool('inspect_http_history'),http_history_projection_sha256:b},
    {...terminal('answer','已检查新请求。'),http_history_projection_sha256:b},
  ];
  const requests=[], executed=[];
  const result=await runAgentTurn({
    messages:[{role:'user',content:'导航前后都检查 HTTP 请求'}],
    requestPlan:async messages=>{requests.push(messages.map(row=>({...row})));return plans.shift();},
    executeTool:async({plan})=>{executed.push(plan.tool);return plan.tool==='inspect_http_history'
      ?{status:'completed',history_projection_sha256:executed.length===1?a:b}:{status:'completed'};},
    complete:async()=>{throw new Error('unexpected_completion');},
  });
  assert.deepEqual(executed,['inspect_http_history','navigate_safe_link','inspect_http_history']);
  assert.match(requests[3].at(-1).content,/先前的历史检查只覆盖旧记录/);
  assert.equal(result.content,'已检查新请求。');
});

test('changed unread history prompts at most one reconsideration and never forces a tool', async () => {
  const a='a'.repeat(64), b='b'.repeat(64);
  const plans=[
    {...tool('inspect_http_history'),http_history_projection_sha256:a},
    {plan:{decision:'call_tool',tool:'navigate_safe_link',message:'读取新页面。',arguments:{
      capture_id:'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',link_id:'link_1'}}},
    {...terminal('answer','旧观察。'),http_history_projection_sha256:b},
    {...terminal('answer','新请求详情尚未检查。'),http_history_projection_sha256:b},
  ];
  let requests=0, executions=0;
  const result=await runAgentTurn({messages:[{role:'user',content:'浏览页面'}],
    requestPlan:async()=>{requests++;return plans.shift();},
    executeTool:async({plan})=>{executions++;return plan.tool==='inspect_http_history'
      ?{status:'completed',history_projection_sha256:a}:{status:'completed'};},
    complete:async()=>{throw new Error('unexpected_completion');}});
  assert.equal(requests,4);
  assert.equal(executions,2);
  assert.equal(result.content,'新请求详情尚未检查。');
});

test('summarizes the six completed observations and marks the next plan unexecuted at the tool limit', async () => {
  const currentQuestion = '继续探索仍可见的同源页面';
  const messages = Array.from({ length: 15 }, (_, index) => ({
    role: index % 2 ? 'assistant' : 'user',
    content: index === 14 ? currentQuestion : `历史对话 ${index}`,
  }));
  const makeNavigation = index => ({ plan: {
    decision: 'call_tool', tool: 'navigate_safe_link', message: `读取第 ${index} 个候选页面。`,
    arguments: {
      capture_id: `${String(index).padStart(8, '0')}-aaaa-4aaa-8aaa-${String(index).padStart(12, '0')}`,
      link_id: `link_${index}`,
    },
  } });
  const plans = Array.from({ length: MAX_TOOLS + 1 }, (_, index) => makeNavigation(index + 1));
  const executed = [];
  const planningRequests = [];
  let completionMessages = null, completionOptions = null;
  const result = await runAgentTurn({
    messages,
    requestPlan: async context => { planningRequests.push(context); return plans.shift(); },
    executeTool: async ({ plan }) => { executed.push(plan.arguments.link_id); return { status: 'completed' }; },
    complete: async (context, options) => {
      completionMessages = context;
      completionOptions = options;
      return { content: '已总结本轮实际观察。', model: 'DeepSeek' };
    },
  });

  assert.equal(executed.length, MAX_TOOLS);
  assert.deepEqual(executed, Array.from({ length: MAX_TOOLS }, (_, index) => `link_${index + 1}`));
  assert.equal(planningRequests.length, MAX_TOOLS + 1);
  assert.equal(result.turn_stop_reason, 'tool_budget_exhausted');
  assert.ok(completionMessages.length <= 16);
  assert.ok(completionMessages.some(row => row.content === currentQuestion));
  assert.ok(completionMessages.some(row => row.content.includes('navigate_safe_link link_6: completed')));
  assert.match(completionMessages.at(-2).content, /6 次工具调用已用完/);
  assert.equal(completionMessages.at(-1).role, 'user');
  assert.equal(completionOptions.turnStopReason, 'tool_budget_exhausted');
  assert.equal(completionOptions.toolOutcomes.length, MAX_TOOLS);
});

test('summarizes completed observations after a rejected follow-up plan without retrying tools', async () => {
  const firstCapture = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa';
  const secondCapture = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';
  const plans = [
    { plan: { decision: 'call_tool', tool: 'navigate_safe_link', message: '读取当前页候选链接。',
      arguments: { capture_id: firstCapture, link_id: 'link_1' } } },
    { plan: { decision: 'call_tool', tool: 'navigate_safe_link', message: '读取新页候选链接。',
      arguments: { capture_id: secondCapture, link_id: 'link_2' } } },
  ];
  const executed = [];
  let planRequests = 0;
  let completions = 0;
  let completionMessages = null, completionOptions = null;
  const result = await runAgentTurn({
    messages: [{ role: 'user', content: '只读检查当前授权站点' }],
    requestPlan: async () => {
      planRequests += 1;
      if (plans.length) return plans.shift();
      // Electron IPC forwards a wrapped message but strips error.code.
      throw new Error("Error invoking remote method 'workbench': Error: 任务服务 HTTP 502：deepseek_plan_contract_rejected");
    },
    executeTool: async ({ plan }) => { executed.push(plan.arguments.link_id); return { status: 'completed' }; },
    complete: async (messages, options) => {
      completions += 1;
      completionMessages = messages;
      completionOptions = options;
      return { content: '总结已完成的页面观测。', model: 'DeepSeek' };
    },
  });
  assert.deepEqual(executed, ['link_1', 'link_2']);
  assert.equal(planRequests, 4);
  assert.equal(completions, 1);
  assert.equal(result.decision, 'answer');
  assert.equal(result.content, '总结已完成的页面观测。');
  assert.equal(result.planner_fallback, 'plan_contract_rejected_after_tools');
  assert.equal(result.turn_stop_reason, 'planner_contract_rejected_after_tools');
  assert.deepEqual(result.toolOutcomes.map(row => row.status), ['completed', 'completed']);
  assert.ok(completionMessages.some(row => row.content.includes('navigate_safe_link link_2: completed')));
  assert.match(completionMessages.at(-2).content, /没有派发新工具/);
  assert.equal(completionMessages.at(-1).role, 'user');
  assert.equal(completionOptions.turnStopReason, 'planner_contract_rejected_after_tools');
  assert.deepEqual(completionOptions.toolOutcomes.map(row => row.status), ['completed', 'completed']);
});

test('summarizes prior observations after a DeepSeek planner outage without retrying the plan', async () => {
  let planRequests = 0, completions = 0, completionOptions = null;
  const result = await runAgentTurn({
    messages: [{ role: 'user', content: '只读检查当前授权站点' }],
    requestPlan: async () => {
      planRequests += 1;
      if (planRequests === 1) return tool('analyze_current_page');
      throw new Error("Error invoking remote method 'workbench': Error: 任务服务 HTTP 503：deepseek_unavailable");
    },
    executeTool: async () => ({ status: 'completed' }),
    complete: async (_messages, options) => {
      completions += 1;
      completionOptions = options;
      return { content: '根据已记录页面观察作出收尾。', model: 'DeepSeek-test', source: 'deepseek_task_chat' };
    },
  });
  assert.equal(planRequests, 2);
  assert.equal(completions, 1);
  assert.equal(result.planner_fallback, 'plan_provider_failed_after_tools');
  assert.equal(result.turn_stop_reason, 'planner_provider_failed_after_tools');
  assert.equal(completionOptions.turnStopReason, 'planner_provider_failed_after_tools');
  assert.deepEqual(result.usedTools, ['analyze_current_page']);
  assert.deepEqual(result.toolOutcomes.map(row => row.status), ['completed']);
  assert.equal(result.finalization_source, 'deepseek_task_chat');
});

test('does not turn a first-plan provider outage into a fabricated post-tool completion', async () => {
  let toolsRun = 0, completions = 0;
  await assert.rejects(runAgentTurn({
    messages: [{ role: 'user', content: '只读检查当前授权站点' }],
    requestPlan: async () => { throw new Error('任务服务 HTTP 503：deepseek_unavailable'); },
    executeTool: async () => { toolsRun += 1; },
    complete: async () => { completions += 1; return { content: '不应调用' }; },
  }), /deepseek_unavailable/);
  assert.equal(toolsRun, 0);
  assert.equal(completions, 0);
});

test('repairs one rejected first plan from the same task context', async () => {
  const requests = [];
  let planRequests = 0, toolExecutions = 0, completions = 0;
  const result = await runAgentTurn({
    messages: [{ role: 'user', content: '只读检查当前授权站点' }],
    requestPlan: async messages => {
      planRequests += 1;
      requests.push(messages.map(row => ({ ...row })));
      if (planRequests === 1)
        throw new Error("Error invoking remote method 'workbench': Error: 任务服务 HTTP 502：deepseek_plan_contract_rejected");
      return { plan: { decision: 'answer', tool: null,
        message: '当前只读页面分析计划通过合同校验。' } };
    },
    executeTool: async () => { toolExecutions += 1; },
    complete: async () => {
      completions += 1;
      throw new Error('unexpected_completion');
    },
  });
  assert.equal(planRequests, 2);
  assert.equal(toolExecutions, 0);
  assert.equal(completions, 0);
  assert.equal(result.decision, 'answer');
  assert.equal(result.content, '当前只读页面分析计划通过合同校验。');
  assert.deepEqual(result.usedTools, []);
  assert.deepEqual(result.toolOutcomes, []);
  assert.match(requests[1].at(-2).content, /未通过本地合同校验/);
  assert.match(requests[1].at(-1).content, /decision、tool、message、arguments 四个字段必须齐全/);
  assert.match(requests[1].at(-1).content, /不要猜测参数/);
});

test('repairs a rejected follow-up plan without repeating the completed tool', async () => {
  const requests = [];
  let planRequests = 0, toolExecutions = 0, completions = 0;
  const result = await runAgentTurn({
    messages: [{ role: 'user', content: '只读检查当前授权站点' }],
    requestPlan: async messages => {
      planRequests += 1;
      requests.push(messages.map(row => ({ ...row })));
      if (planRequests === 1)
        return { plan: { decision: 'call_tool', tool: 'analyze_current_page',
          message: '读取当前页面证据。' } };
      if (planRequests === 2)
        throw new Error("Error invoking remote method 'workbench': Error: 任务服务 HTTP 502：deepseek_plan_contract_rejected");
      return { plan: { decision: 'answer', tool: null,
        message: '页面观察已完成，不能据此确认漏洞。' } };
    },
    executeTool: async () => { toolExecutions += 1; return { status: 'completed' }; },
    complete: async () => { completions += 1; throw new Error('unexpected_completion'); },
  });
  assert.equal(planRequests, 3);
  assert.equal(toolExecutions, 1);
  assert.equal(completions, 0);
  assert.equal(result.decision, 'answer');
  assert.equal(result.content, '页面观察已完成，不能据此确认漏洞。');
  assert.deepEqual(result.usedTools, ['analyze_current_page']);
  assert.deepEqual(result.toolOutcomes.map(row => row.status), ['completed']);
  assert.ok(requests[2].some(row => row.content.includes('analyze_current_page: completed')));
  assert.match(requests[2].at(-1).content, /只返回符合约定 JSON Schema/);
});

test('falls back safely after the single plan-contract repair is rejected again', async () => {
  let planRequests = 0, toolExecutions = 0, completions = 0;
  const result = await runAgentTurn({
    messages: [{ role: 'user', content: '只读检查当前授权站点' }],
    requestPlan: async () => {
      planRequests += 1;
      throw new Error("Error invoking remote method 'workbench': Error: 任务服务 HTTP 502：deepseek_plan_contract_rejected");
    },
    executeTool: async () => { toolExecutions += 1; },
    complete: async (_messages, options) => {
      completions += 1;
      assert.equal(options.turnStopReason, undefined);
      return { content: '计划仍未通过校验，因此没有执行检测动作。', model: 'DeepSeek' };
    },
  });
  assert.equal(planRequests, 2);
  assert.equal(toolExecutions, 0);
  assert.equal(completions, 1);
  assert.equal(result.decision, 'answer');
  assert.equal(result.planner_fallback, 'plan_contract_rejected_before_tools');
  assert.deepEqual(result.usedTools, []);
  assert.deepEqual(result.toolOutcomes, []);
  assert.match(result.content, /没有执行检测动作/);
});

test('falls back to ordinary chat when the server rejects an unauthorized active tool',async()=>{
  let planRequests=0,executions=0,completions=0;
  const result=await runAgentTurn({
    messages:[{role:'user',content:'请检测这个网页上的漏洞'}],
    requestPlan:async()=>{planRequests++;const error=new Error('任务服务 HTTP 502：deepseek_plan_tool_not_allowed');
      error.code='deepseek_plan_tool_not_allowed';throw error;},
    executeTool:async()=>{executions++;},
    complete:async()=>{completions++;return {content:'当前页面只能只读分析，不能启动主动预检。',model:'DeepSeek-test'};},
  });
  assert.equal(executions,0);
  assert.equal(planRequests,1);
  assert.equal(completions,1);
  assert.equal(result.planner_fallback,'plan_tool_not_allowed_before_tools');
  assert.equal(result.content,'当前页面只能只读分析，不能启动主动预检。');
});

test('does not mask non-contract planner failures with a second provider call', async () => {
  let completions = 0;
  await assert.rejects(runAgentTurn({
    messages: [{ role: 'user', content: '检查' }],
    requestPlan: async () => {
      const error = new Error('deepseek_unavailable'); error.code = 'deepseek_unavailable'; throw error;
    },
    executeTool: async () => ({ status: 'completed' }),
    complete: async () => { completions += 1; return { content: 'not used' }; },
  }), /deepseek_unavailable/);
  assert.equal(completions, 0);
});

test('continues multi-page exploration within six tools and preserves the current user request', async () => {
  const firstCapture = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa';
  const secondCapture = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';
  const thirdCapture = 'cccccccc-cccc-4ccc-8ccc-cccccccccccc';
  const fourthCapture = 'dddddddd-dddd-4ddd-8ddd-dddddddddddd';
  const currentQuestion = '继续探索授权页面并核对 HTTP 观测';
  const plans = [
    tool('analyze_current_page'),
    { plan: { decision: 'call_tool', tool: 'navigate_safe_link', message: '跟进一条页面链接。',
      arguments: { capture_id: firstCapture, link_id: 'link_1' } } },
    { plan: { decision: 'call_tool', tool: 'navigate_safe_link', message: '检查新页的另一条链接。',
      arguments: { capture_id: secondCapture, link_id: 'link_3' } } },
    { plan: { decision: 'call_tool', tool: 'navigate_safe_link', message: '继续检查新捕获页面。',
      arguments: { capture_id: thirdCapture, link_id: 'link_2' } } },
    { plan: { decision: 'call_tool', tool: 'navigate_safe_link', message: '沿新页面继续只读探索。',
      arguments: { capture_id: fourthCapture, link_id: 'link_4' } } },
    tool('inspect_http_history'),
    terminal('answer','已完成多页受控观察。'),
  ];
  const messages = Array.from({ length: 7 }, (_, index) => [
    { role: 'user', content: `之前的问题 ${index + 1}` },
    { role: 'assistant', content: `之前的回答 ${index + 1}` },
  ]).flat();
  messages.push({ role: 'assistant', content: '最近一次对话摘要' });
  messages.push({ role: 'user', content: currentQuestion });
  const executed = [];
  let plannerCalls = 0;
  const result = await runAgentTurn({
    messages,
    requestPlan: async planningMessages => {
      plannerCalls += 1;
      assert.ok(planningMessages.some(row => row.role === 'user' && row.content === currentQuestion),
        'the current request must survive every planner continuation');
      return plans.shift();
    },
    executeTool: async ({ plan }) => {
      executed.push(plan.tool === 'navigate_safe_link' ? plan.arguments : plan.tool);
      return { status: 'completed' };
    },
    complete: async () => ({ content: '已完成多页受控观察。', model: 'DeepSeek-test' }),
  });
  assert.deepEqual(executed, [
    'analyze_current_page',
    { capture_id: firstCapture, link_id: 'link_1' },
    { capture_id: secondCapture, link_id: 'link_3' },
    { capture_id: thirdCapture, link_id: 'link_2' },
    { capture_id: fourthCapture, link_id: 'link_4' },
    'inspect_http_history',
  ]);
  assert.deepEqual(result.usedTools, [
    'analyze_current_page', 'navigate_safe_link', 'navigate_safe_link', 'navigate_safe_link',
    'navigate_safe_link', 'inspect_http_history',
  ]);
  assert.equal(MAX_TOOLS, 6);
  assert.equal(result.usedTools.length, MAX_TOOLS);
  assert.equal(plannerCalls, MAX_TOOLS + 1);
  assert.equal(result.content, '已完成多页受控观察。');
});

test('fails closed on malformed or out-of-scope plan choices', async () => {
  assert.equal(validPlan({ decision: 'call_tool', tool: 'shell', message: 'run' }), false);
  assert.equal(validPlan({ decision: 'call_tool', tool: 'navigate_safe_link', message: 'go',
    arguments: { capture_id: 'bad', link_id: 'link_1' } }), false);
  assert.equal(validPlan({ decision: 'call_tool', tool: 'navigate_safe_link', message: 'go',
    arguments: { capture_id: 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa', link_id: 'link_1', url: 'https://example.com' } }), false);
  assert.equal(validPlan({ decision: 'call_tool', tool: 'query_source_candidates', message: '读取候选页',
    arguments: { selection_sha256: 'a'.repeat(64), offset: 32, limit: 8 } }), true);
  assert.equal(validPlan({ decision: 'call_tool', tool: 'query_source_candidates', message: '读取候选页',
    arguments: { selection_sha256: 'a'.repeat(64), offset: 33, limit: 8 } }), false);
  assert.equal(validPlan({ decision: 'answer', tool: 'analyze_current_page', message: 'done' }), false);
  await assert.rejects(runAgentTurn({
    messages: [{ role: 'user', content: '分析' }],
    requestPlan: async () => ({ plan: { decision: 'call_tool', tool: 'navigate', message: 'go' } }),
    executeTool: async () => {}, complete: async () => ({ content: 'no' }),
  }), /计划不符合/);
});

test('source candidate pages are task-scoped read-only choices and duplicate pages are suppressed', async () => {
  const queryPlan={decision:'call_tool',tool:'query_source_candidates',message:'读取下一页。',
    arguments:{selection_sha256:'a'.repeat(64),offset:32,limit:8}};
  let calls=0,executions=0;
  const result=await runAgentTurn({
    messages:[{role:'user',content:'查看更多源码候选'}],
    requestPlan:async()=>({plan:queryPlan}),
    executeTool:async()=>{executions++;return {status:'completed'};},
    complete:async()=>({content:'仅返回去标识化引用。'}),
  });
  calls=result.usedTools.length;
  assert.equal(executions,1);
  assert.equal(calls,1);
  assert.equal(result.repeat_suppressed,true);
  assert.equal(result.usedTools[0],'query_source_candidates');
});

test('loads beside the plan helper without leaking classic-script lexical bindings', () => {
  const browser = {};
  browser.window = browser;
  vm.runInNewContext(fs.readFileSync(require.resolve('./task-plan-presentation.js'), 'utf8'), browser);
  vm.runInNewContext(fs.readFileSync(require.resolve('./agent-turn-runner.js'), 'utf8'), browser);
  vm.runInNewContext('const api = "renderer binding"; globalThis.rendererApi = api;', browser);
  assert.equal(browser.rendererApi, 'renderer binding');
  assert.equal(typeof browser.BBAAgentTurn.runAgentTurn, 'function');
});

test('feeds a recorded tool failure back to the planner and lets it choose a different observation', async () => {
  const plans=[tool('analyze_current_page'),tool('inspect_http_history'),terminal('answer')];
  const requests=[],executed=[];
  const result=await runAgentTurn({
    messages:[{role:'user',content:'继续检查授权网站'}],
    requestPlan:async messages=>{requests.push(structuredClone(messages));return plans.shift();},
    executeTool:async({plan})=>{
      executed.push(plan.tool);
      return plan.tool==='analyze_current_page'
        ?{status:'failed',failure_class:'source_analysis_failed'}:{status:'completed'};
    },
    complete:async()=>({content:'源码候选未评估，HTTP 观测已检查。',model:'DeepSeek-test'}),
  });
  assert.deepEqual(executed,['analyze_current_page','inspect_http_history']);
  assert.match(requests[1].at(-1).content,/analyze_current_page: failed \(source_analysis_failed\)/);
  assert.match(requests[1].at(-1).content,/不要重复未变化的观测/);
  assert.match(requests[1].at(-1).content,/最终回答也不要建议用户立即重试原失败动作/);
  assert.deepEqual(result.toolOutcomes,[{tool:'analyze_current_page',status:'failed',failure_class:'source_analysis_failed'},
    {tool:'inspect_http_history',status:'completed'}]);
});

test('does not replan after an unrecorded exception or permission/state failure',async()=>{
  let plans=0;
  await assert.rejects(runAgentTurn({
    messages:[{role:'user',content:'检查'}],requestPlan:async()=>{plans++;return tool('analyze_current_page');},
    executeTool:async()=>{throw new Error('task state changed');},complete:async()=>({content:'no'}),
  }),/task state changed/);
  assert.equal(plans,1);
  await assert.rejects(runAgentTurn({
    messages:[{role:'user',content:'检查'}],requestPlan:async()=>tool('analyze_current_page'),
    executeTool:async()=>({status:'failed',failure_class:'task_state_changed'}),complete:async()=>({content:'no'}),
  }),/工具反馈/);
});

test('stops after an unknown one-shot preflight result without reissuing or replanning',async()=>{
  let plans=0,executions=0,completions=0;
  const result=await runAgentTurn({
    messages:[{role:'user',content:'在已授权本地靶场执行检测'}],
    requestPlan:async()=>{plans++;return tool('run_authorized_preflight');},
    executeTool:async()=>{executions++;return {status:'failed',failure_class:'preflight_outcome_unknown'};},
    complete:async()=>{completions++;throw new Error('must_not_guess_after_unknown_execution');},
  });
  assert.equal(plans,1);
  assert.equal(executions,1);
  assert.equal(completions,0);
  assert.equal(result.decision,'answer');
  assert.match(result.content,/避免重复执行/);
  assert.deepEqual(result.toolOutcomes,[{tool:'run_authorized_preflight',status:'failed',
    failure_class:'preflight_outcome_unknown'}]);
});

test('passes terminal preflight outcome to an authoritative summary instead of requesting another plan',async()=>{
  let plans=0,executions=0,completions=0,completionOptions=null;
  const result=await runAgentTurn({
    messages:[{role:'user',content:'在已授权本地靶场执行检测'}],
    requestPlan:async()=>{plans++;return tool('run_authorized_preflight');},
    executeTool:async()=>{executions++;return {status:'completed'};},
    complete:async(_messages,options)=>{completions++;completionOptions=options;return {
      content:'DeepSeek 根据同任务回执作文字总结。',model:'DeepSeek-test',source:'deepseek_task_chat'};},
  });
  assert.equal(plans,1);
  assert.equal(executions,1);
  assert.equal(completions,1);
  assert.deepEqual(completionOptions,{terminalPreflight:true,
    toolOutcomes:[{tool:'run_authorized_preflight',status:'completed'}]});
  assert.equal(result.post_preflight_summary,true);
  assert.equal(result.post_preflight_summary_source,'deepseek_task_chat');
  assert.equal(result.content,'DeepSeek 根据同任务回执作文字总结。');
  assert.equal(result.model,'DeepSeek-test');
  assert.equal(plans,1,'terminal summary must not request a new plan');
});

test('uses the task receipt as the terminal summary when the text-only model is unavailable',async()=>{
  const result=await runAgentTurn({
    messages:[{role:'user',content:'在已授权本地靶场执行检测'}],
    requestPlan:async()=>tool('run_authorized_preflight'),
    executeTool:async()=>({status:'failed',failure_class:'preflight_failed'}),
    complete:async()=>({content:'本机回执：检查失败，未确认漏洞。',model:'本机执行回执'}),
  });
  assert.equal(result.post_preflight_summary,true);
  assert.equal(result.post_preflight_summary_source,'task_service_receipt');
  assert.equal(result.content,'本机回执：检查失败，未确认漏洞。');
});
