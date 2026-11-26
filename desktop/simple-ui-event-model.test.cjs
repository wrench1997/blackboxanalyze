'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const model = require('./simple-ui/event-model.js');

test('nested DSH tool failure is reflected without copying result text', () => {
  const config = { tools: { pwsh: { label: '运行命令', safeArgs: [], result: 'unknown' } } };
  const store = new model.TraceStore(config);
  store.push({ type: 'tool/call', sessionId: 's', data: { name: 'pwsh', callId: 'c', arguments: '{}' } });
  const result = { message: { toolCallId: 'c', isError: true, content: [{ type: 'text', text: 'fixture-private-output' }] } };
  store.push({ type: 'tool/result', sessionId: 's', data: result });
  assert.equal(model.toolFailed(result), true);
  assert.equal(store.entries[0].status, 'error');
  assert.match(store.entries[0].detail, /未成功/);
  assert.doesNotMatch(JSON.stringify(store.entries), /fixture-private-output/);
  assert.equal(model.toolFailed({ message: { isError: false } }), false);
  assert.equal(model.toolFailed({ isError: true }), true);
});

test('a returned shell result does not claim success without an exit status', () => {
  const config = { tools: { pwsh: { kind: 'shell', result: 'unknown' } } };
  const result = { message: { isError: false, content: [{ type: 'text', text: 'fixture-private-output' }] } };
  const summary = model.summarizeToolResult('pwsh', result, config);
  assert.match(summary, /已返回/);
  assert.match(summary, /退出码暂未展示/);
  assert.doesNotMatch(summary, /已完成|fixture-private-output/);
});

test('audit tool summaries keep missing context and pending controls explicit', () => {
  const tools = {
    bba_explain_crossing: { kind: 'tool', result: 'crossing' },
    bba_open_task: { kind: 'tool', result: 'open_task' },
    bba_freeze_page: { kind: 'control', result: 'freeze' },
  };
  const result = value => ({ message: { isError: false, content: [{ type: 'text', text: JSON.stringify(value) }] } });
  const missing = result({ state: 'no_task', locations: [] });
  assert.match(model.summarizeToolResult('bba_explain_crossing', missing, { tools }), /没有可用的调查上下文/);
  assert.equal(model.toolFailed(missing, 'bba_explain_crossing', { tools }), true);
  assert.match(model.summarizeToolResult('bba_explain_crossing', result({ state: 'not_recorded', locations: [] }), { tools }), /尚未记录跨脚本写入位置/);
  assert.match(model.summarizeToolResult('bba_explain_crossing', result({ state: 'observed', locations: [{ sink_guard: { scope: 'none' } }] }), { tools }), /进一步核对/);
  assert.match(model.summarizeToolResult('bba_open_task', result({ state: 'not_authorized', target_origin: 'http://fixture' }), { tools }), /没有执行/);
  assert.match(model.summarizeToolResult('bba_freeze_page', result({ state: 'requested', enabled: true }), { tools }), /等待浏览器应用/);
  assert.doesNotMatch(model.summarizeToolResult('bba_freeze_page', result({ state: 'requested', enabled: true }), { tools }), /已冻结/);
});

test('incomplete or unrecognized tool results do not imply success', () => {
  const tools = {
    audit: { kind: 'tool', result: 'audit_status' },
    freeze: { kind: 'control', result: 'freeze' },
    page: { kind: 'tool', result: 'page_analysis' },
  };
  const result = value => ({ message: { content: [{ type: 'text', text: JSON.stringify(value) }] } });
  assert.match(model.summarizeToolResult('audit', result({}), { tools }), /状态不完整/);
  assert.match(model.summarizeToolResult('freeze', result({ state: 'requested' }), { tools }), /未确认/);
  assert.doesNotMatch(model.summarizeToolResult('page', result({ state: 'unknown' }), { tools }), /分析完成/);
  assert.doesNotMatch(model.summarizeToolResult('unregistered', result({ state: 'unknown' }), { tools }), /已完成/);
});
