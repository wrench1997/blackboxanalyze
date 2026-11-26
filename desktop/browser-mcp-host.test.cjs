'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const { createBrowserController, createBrowserMcpHost } = require('./browser-mcp-host.cjs');

function fakeChild() {
  const child = new EventEmitter();
  child.pid = 12345;
  child.exitCode = null;
  child.unrefCount = 0;
  child.unref = () => { child.unrefCount++; };
  return child;
}

test('host starts the app lazily on first browser call and reuses its bridge', async () => {
  const child = fakeChild();
  const calls = [];
  let ready = false;
  const controller = createBrowserController({
    configPath: 'test-config',
    electronPath: () => 'test-electron.exe',
    spawnProcess: (...args) => { calls.push(['spawn', ...args]); return child; },
    callBridge: async (tool, args, options) => {
      calls.push(['bridge', tool, args, options]);
      if (!ready) {
        ready = true;
        throw new Error('browser_bridge_unavailable');
      }
      return tool === 'browser_status' ? { status: 'ready' } : { status: 'opened' };
    },
    pollIntervalMs: 0,
  });

  assert.deepEqual(await controller.openLocal('http://127.0.0.1:19791/'), { status: 'opened' });
  assert.equal(calls.filter(row => row[0] === 'spawn').length, 1);
  assert.equal(child.unrefCount, 1);
  assert.equal(calls.at(-1)[1], 'browser_open_local');
  await controller.status();
  assert.equal(calls.filter(row => row[0] === 'spawn').length, 1);
});

test('host reuses an already running workbench without spawning a second Electron', async () => {
  let spawnCount = 0;
  const controller = createBrowserController({
    callBridge: async tool => ({ status: 'ready', tool }),
    spawnProcess: () => { spawnCount++; throw new Error('should_not_spawn'); },
  });
  assert.deepEqual(await controller.status(), { status: 'ready', tool: 'browser_status' });
  assert.equal(spawnCount, 0);
});

test('host restarts lazily when a previously reused bridge disappears', async () => {
  let bridgeCallCount = 0, spawnCount = 0;
  const child = fakeChild();
  const controller = createBrowserController({
    callBridge: async () => {
      bridgeCallCount++;
      if (bridgeCallCount === 3 || bridgeCallCount === 4) throw new Error('browser_bridge_unavailable');
      return { status: 'ready' };
    },
    electronPath: () => 'test-electron.exe',
    spawnProcess: () => { spawnCount++; return child; },
    pollIntervalMs: 0,
  });
  await controller.status();
  await controller.status();
  assert.equal(spawnCount, 1);
  assert.equal(bridgeCallCount, 6);
});

test('test-only host shutdown asks its owned workbench to quit before forcing the process tree', async () => {
  const child = fakeChild();
  const tools = [];
  let firstStatus = true;
  let forcedStop = false;
  const controller = createBrowserController({
    configPath: 'test-config',
    electronPath: () => 'test-electron.exe',
    spawnProcess: () => child,
    callBridge: async tool => {
      tools.push(tool);
      if (tool === 'browser_status' && firstStatus) {
        firstStatus = false;
        throw new Error('browser_bridge_unavailable');
      }
      if (tool === '__bba_host_close__') {
        child.exitCode = 0;
        child.emit('exit', 0, null);
        return { status: 'closing' };
      }
      return { status: 'ready' };
    },
    closeOwnedAppOnStdinEnd: true,
    stopOwnedProcess: async () => { forcedStop = true; },
    pollIntervalMs: 0,
  });
  assert.deepEqual(await controller.status(), { status: 'ready' });
  await controller.close();
  assert.ok(tools.includes('__bba_host_close__'));
  assert.equal(forcedStop, false);
});

test('host reports a bounded startup error and terminates only its owned Electron tree', async () => {
  const child = fakeChild();
  let stoppedChild = null;
  let polls = 0;
  const controller = createBrowserController({
    configPath: 'test-config',
    electronPath: () => 'test-electron.exe',
    spawnProcess: () => child,
    callBridge: async () => { polls++; throw new Error('browser_bridge_unavailable'); },
    startupTimeoutMs: 5,
    pollIntervalMs: 1,
    stopOwnedProcess: async value => { stoppedChild = value; },
  });
  await assert.rejects(controller.status(), /browser_workbench_start_timeout/);
  assert.ok(polls > 0);
  assert.equal(stoppedChild, child);
});

test('created MCP host lists tools without starting the GUI app', async () => {
  let spawnCount = 0;
  const host = createBrowserMcpHost({
    callBridge: async () => ({ status: 'ready' }),
    spawnProcess: () => { spawnCount++; throw new Error('should_not_spawn'); },
  });
  const result = await host.handleMessage({ jsonrpc: '2.0', id: 1, method: 'initialize' });
  assert.equal(result.result.serverInfo.name, 'blackboxanalyze-browser');
  const listed = await host.handleMessage({ jsonrpc: '2.0', id: 2, method: 'tools/list' });
  assert.equal(listed.result.tools.length, 6);
  assert.equal(spawnCount, 0);
});
