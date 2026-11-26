'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const os = require('node:os');

test('context reset stops kernel and flushes before clearing; failed flush retains task', async () => {
  const source = fs.readFileSync(path.join(__dirname, 'main.cjs'), 'utf8');
  const code = source.slice(source.indexOf("    case 'conversation-reset-context':"), source.indexOf("    case 'task-resume-browser':"));
  const order = []; let fail = 'flush';
  const context = vm.createContext({ contextResetting: false, workspaceStartInProgress: false, taskBindingsInProgress: 0,
    dshStarting: false, paused: false, controller: null, sourceAnalysisBusy: false, activeBrowserExecution: null,
    activeBrowserHttpExecution: null, isInterruptedTask: () => false, manualHttpReplay: { isBusy: () => false }, activeTask: { id: 'fixture' },
    dshBridge: {}, dshClosing: null, browserTaskId: 'fixture', targetProxy: null, scope: 'fixture',
    browserVisible: true, latestVisibleCapture: {}, view: null, event: {}, setTimeout, clearTimeout,
    action: async () => { order.push('stop'); context.dshBridge = null; },
    flushAllBrowserEvidence: async () => { order.push('flush'); if (fail === 'flush') throw Error('fixture_flush_failed'); },
    switchBrowserSession: async () => { order.push('browser'); if (fail === 'browser') throw Error('fixture_browser_failed'); },
    writeBoundTask: async id => { assert.equal(id, null); order.push('marker'); if (fail === 'marker') throw Error('fixture_marker_failed'); },
    stopTaskEventStream: () => order.push('stream'), stopInterruptedRecoveryWatch: () => order.push('watch'),
    safeNavigationRegistry: { clear: () => order.push('clear') }, emit: () => {},
  });
  const run = vm.runInContext(`async function run(kind){switch(kind){${code}}}; run`, context);
  await assert.rejects(run('conversation-reset-context'), /fixture_flush_failed/);
  assert.equal(context.activeTask.id, 'fixture');
  assert.equal(context.contextResetting, false);
  assert.deepEqual(order, ['stop', 'flush']);
  fail = 'browser'; order.length = 0;
  await assert.rejects(run('conversation-reset-context'), /fixture_browser_failed/);
  assert.equal(context.activeTask.id, 'fixture');
  assert.equal(context.contextResetting, false);
  assert.deepEqual(order, ['flush', 'browser']);
  fail = 'marker'; order.length = 0;
  await assert.rejects(run('conversation-reset-context'), /fixture_marker_failed/);
  assert.equal(context.activeTask.id, 'fixture');
  assert.equal(context.contextResetting, false);
  assert.deepEqual(order, ['flush', 'browser', 'marker']);
  fail = null; order.length = 0;
  assert.equal((await run('conversation-reset-context')).reset, true);
  assert.deepEqual(order, ['flush', 'browser', 'marker', 'stream', 'watch', 'clear']);
  assert.equal(context.activeTask, null);
  assert.equal(context.scope, null);
});

test('clearing the binding marker writes a null marker without touching recovery', async () => {
  const source = fs.readFileSync(path.join(__dirname, 'main.cjs'), 'utf8');
  const code = source.slice(source.indexOf('async function writeBoundTask(taskId){'), source.indexOf('// The IPC sender check'));
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-context-marker-'));
  const bound = path.join(root, 'bound-audit-task.json');
  const recovery = path.join(root, 'last-audit-task.json');
  fs.writeFileSync(bound, JSON.stringify({ schema: 'bba-desktop-bound-task-v1', task_id: 'fixture-old' }));
  fs.writeFileSync(recovery, 'fixture recovery');
  const context = vm.createContext({ fs: require('node:fs/promises'), path,
    boundTaskPath: () => bound, taskClient: { id: () => { throw Error('null must not be parsed as a task'); } } });
  const write = vm.runInContext(`${code}; writeBoundTask`, context);
  await write(null);
  const result = JSON.parse(fs.readFileSync(bound, 'utf8'));
  assert.equal(result.schema, 'bba-desktop-bound-task-v1');
  assert.equal(result.task_id, null);
  assert.equal(fs.readFileSync(recovery, 'utf8'), 'fixture recovery');
});

test('opening an existing conversation recreates a missing browser after failed cleanup', async () => {
  const source = fs.readFileSync(path.join(__dirname, 'main.cjs'), 'utf8');
  const code = source.slice(source.indexOf('async function bindTask(task) {'), source.indexOf('async function rememberBrowserPage('));
  let switched = 0;
  const task = { id: 'fixture', status: 'created', target_origin: 'http://127.0.0.1:19793' };
  const context = vm.createContext({ workspaceStartInProgress: false, contextResetting: false, taskBindingsInProgress: 0,
    smokeJoinedEvidenceUi: false, validateTaskRecord: () => 'website_only', taskOrigin: () => task.target_origin,
    paused: false, activeTask: task, browserTaskId: task.id, view: null, targetSession: null,
    targetProxyConfigured: false, activeBrowserContext: null, scopeMainFrameNavigations: 0,
    taskWebScope: () => null, switchBrowserSession: async () => { switched++; },
    rememberLastTask: async () => {}, writeBoundTask: async () => {}, emit: () => {}, startTaskEventStream: () => {},
  });
  const bind = vm.runInContext(`${code}; bindTask`, context);
  await bind(task);
  assert.equal(switched, 1);
  assert.equal(context.taskBindingsInProgress, 0);
});
