'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const os = require('node:os');
const { resolveWorkspace } = require('./workspace-selection.cjs');

test('start waits for stop and rejects simultaneous start or stop', async () => {
  const main = fs.readFileSync(path.join(__dirname, 'main.cjs'), 'utf8');
  const start = main.slice(main.indexOf("    case 'dsh-start': {"), main.indexOf("    case 'dsh-prompt': {"));
  const stop = main.slice(main.indexOf("    case 'dsh-stop': {"), main.indexOf("    case 'chat': {"));
  assert.ok(start.includes('dshStarting=true') && stop.includes('dsh_start_in_progress'));
  let release;
  const close = new Promise(resolve => { release = resolve; });
  const context = vm.createContext({
    dshBridge: { close: () => close }, dshClosing: null, dshStarting: false, contextResetting: false, smokeContextReset: false,
    data: {}, setTimeout, clearTimeout, console,
    require: () => ({ resolveWorkspace: () => { throw Error('fixture_reached_workspace'); } }),
    readWorkspaces: () => [], agentWorkspace: () => 'fixture',
  });
  const run = vm.runInContext(`async function run(action){switch(action){${start}${stop}}}; run`, context);
  assert.equal((await run('dsh-stop')).stopped, true);
  const first = run('dsh-start');
  await assert.rejects(run('dsh-start'), /dsh_already_started/);
  await assert.rejects(run('dsh-stop'), /dsh_start_in_progress/);
  let settled = false;
  first.catch(() => { settled = true; });
  await Promise.resolve();
  assert.equal(settled, false);
  release();
  await assert.rejects(first, /fixture_reached_workspace/);
  assert.equal(context.dshStarting, false);
});

test('failed stop prevents a new process from starting', async () => {
  const main = fs.readFileSync(path.join(__dirname, 'main.cjs'), 'utf8');
  const start = main.slice(main.indexOf("    case 'dsh-start': {"), main.indexOf("    case 'dsh-prompt': {"));
  const stop = main.slice(main.indexOf("    case 'dsh-stop': {"), main.indexOf("    case 'chat': {"));
  let attempted = false;
  const context = vm.createContext({
    dshBridge: { close: async () => { throw Error('fixture_close_failed'); } },
    dshClosing: null, dshStarting: false, contextResetting: false, smokeContextReset: false, data: {}, setTimeout, clearTimeout,
    console: { error() {} },
    require: () => { attempted = true; throw Error('unexpected_workspace_access'); },
    readWorkspaces: () => [], agentWorkspace: () => 'fixture',
  });
  const run = vm.runInContext(`async function run(action){switch(action){${start}${stop}}}; run`, context);
  await run('dsh-stop');
  await assert.rejects(run('dsh-start'), /fixture_close_failed/);
  assert.equal(attempted, false);
  assert.equal(context.dshStarting, false);
});

test('workspace startup and task binding reject overlapping changes', async () => {
  const main = fs.readFileSync(path.join(__dirname, 'main.cjs'), 'utf8');
  const start = main.slice(main.indexOf("    case 'dsh-start': {"), main.indexOf("    case 'dsh-prompt': {"));
  const binding = main.slice(main.indexOf('async function bindTask(task) {'), main.indexOf('async function rememberBrowserPage('));
  const context = vm.createContext({ dshBridge: null, dshStarting: false, contextResetting: false, smokeContextReset: false,
    activeTask: { id: 'fixture' }, taskBindingsInProgress: 0,
    workspaceStartInProgress: false, data: { workspace_id: 'fixture' } });
  const run = vm.runInContext(`async function run(action){switch(action){${start}}}; run`, context);
  await assert.rejects(run('dsh-start'), /workspace_task_binding_active/);
  context.activeTask = null;
  context.taskBindingsInProgress = 1;
  await assert.rejects(run('dsh-start'), /workspace_task_binding_active/);
  context.workspaceStartInProgress = true;
  const bind = vm.runInContext(`${binding}; bindTask`, context);
  await assert.rejects(bind({ id: 'fixture' }), /workspace_switch_in_progress/);
});

test('workspace startup passes registered directory into the bridge and receipt', async () => {
  const main = fs.readFileSync(path.join(__dirname, 'main.cjs'), 'utf8');
  const start = main.slice(main.indexOf("    case 'dsh-start': {"), main.indexOf("    case 'dsh-prompt': {"));
  let bridgeOptions, onEvent, exitDuringStart = false, staged = false;
  const fakeBridge = { pid: 123, onEvent(fn) { onEvent = fn; }, async start() {
    if (exitDuringStart) onEvent({ type: 'bridge/exit' });
    return { serverInfo: { name: 'fixture' } };
  }, async close() {} };
  const context = vm.createContext({
    dshBridge: null, dshClosing: null, dshStarting: false, workspaceStartInProgress: false, contextResetting: false, smokeContextReset: false,
    taskBindingsInProgress: 0, activeTask: null, data: { workspace_id: 'fixture', model: 'fixture' },
    readWorkspaces: () => [{ id: 'fixture', path: os.tmpdir() }], agentWorkspace: () => 'fallback',
    require: name => name === 'node:os' ? os : name === './dsh-plugin-contract.cjs'
      ? { inspectBindingPlugin: () => ({ state: 'reviewed' }) } : name === './dsh-managed-profile.cjs'
        ? { stageManagedProfile: () => { staged = true; return { profile: 'managed-fixture' }; } } : { resolveWorkspace },
    path, __dirname, app: { isPackaged: false }, dshBindingContract: 'unavailable', dshWorkspace: null, process: { env: { BBA_SIMPLE_UI: '0' } },
    resolveDshModel: async () => 'fixture',
    kernelBridge: { start: async () => 'http://127.0.0.1:1', env: () => ({}) },
    createDshBridge: options => { bridgeOptions = options; return fakeBridge; },
    PERMISSION_MODES: [], watchApprovalBridge() {}, win: null,
    console: { error() {} }, setTimeout: (fn, ms) => { const timer = setTimeout(fn, ms); timer.unref(); return timer; }, clearTimeout,
  });
  const run = vm.runInContext(`async function run(action){switch(action){${start}}}; run`, context);
  const receipt = await run('dsh-start');
  assert.equal(bridgeOptions.cwd, os.tmpdir());
  assert.equal(staged, true);
  assert.equal(bridgeOptions.profile, 'managed-fixture');
  assert.equal(receipt.workspace_id, 'fixture');
  assert.equal(receipt.workspace_path, os.tmpdir());
  assert.equal(context.dshWorkspace.path, os.tmpdir());
  assert.equal(context.workspaceStartInProgress, false);
  onEvent({ type: 'bridge/exit' });
  assert.equal(context.dshBridge, null);
  assert.equal(context.dshWorkspace, null);
  exitDuringStart = true;
  await assert.rejects(run('dsh-start'), /dsh_exited_during_start/);
  assert.equal(context.dshBridge, null);
  assert.equal(context.workspaceStartInProgress, false);
});

test('unbound prompt requires a reviewed plugin and never sends on rejection', async () => {
  const main = fs.readFileSync(path.join(__dirname, 'main.cjs'), 'utf8');
  const prompt = main.slice(main.indexOf("    case 'dsh-prompt': {"), main.indexOf("    case 'dsh-approval': {"));
  let calls = 0;
  const context = vm.createContext({ dshBridge: { prompt: async () => { calls++; return 'queued'; } }, contextResetting: false,
    dshBindingContract: 'unreviewed', activeTask: null, data: { session_id: 'fixture', text: 'fixture' },
    INVESTIGATOR_BRIEF: 'fixture' });
  const run = vm.runInContext(`async function run(action){switch(action){${prompt}}}; run`, context);
  await assert.rejects(run('dsh-prompt'), /dsh_unbound_plugin_unreviewed/);
  assert.equal(calls, 0);
  context.contextResetting = true;
  await assert.rejects(run('dsh-prompt'), /conversation_context_busy/);
  assert.equal(calls, 0);
  context.contextResetting = false;
  context.dshBindingContract = 'reviewed';
  assert.equal(await run('dsh-prompt'), 'queued');
  context.dshBindingContract = 'unreviewed';
  context.activeTask = { id: 'fixture' };
  assert.equal(await run('dsh-prompt'), 'queued');
  assert.equal(calls, 2);
});

test('kernel state reports a directory only while its process is adopted', async () => {
  const main = fs.readFileSync(path.join(__dirname, 'main.cjs'), 'utf8');
  const state = main.slice(main.indexOf("    case 'dsh-state': {"), main.indexOf('    // Frameless window:'));
  const context = vm.createContext({ dshBridge: { pid: 123 }, dshStarting: false,
    dshWorkspace: { id: 'fixture', path: os.tmpdir() } });
  const run = vm.runInContext(`async function run(action){switch(action){${state}}}; run`, context);
  const running = await run('dsh-state');
  assert.equal(running.workspace_id, 'fixture');
  assert.equal(running.workspace_path, os.tmpdir());
  context.dshBridge = null;
  const stopped = await run('dsh-state');
  assert.equal(stopped.workspace_id, null);
  assert.equal(stopped.workspace_path, null);
});
