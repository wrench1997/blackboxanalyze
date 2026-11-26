'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const SOURCE = path.join(__dirname, 'simple-ui', 'host-commands.js');

// The module talks to the kernel through one call and reads the session id off the
// window. A stub for both is enough to exercise the parts that decide what a typed
// `/name` means.
function loadModule({ commands = [], sessionId = 'tauri-test', invoke } = {}) {
  const calls = [];
  const window = { __BBA_SESSION_ID__: sessionId };
  const document = { getElementById: () => null };
  const api = {
    core: {
      invoke: async (name, payload) => {
        calls.push({ name, payload });
        if (invoke) return invoke(name, payload);
        if (name === 'dsh_request' && payload?.method === 'commands-list') {
          return { state: 'available', commands };
        }
        if (name === 'dsh_request' && payload?.method === 'commands-execute') {
          return { state: 'available', command_id: 'cmd-1', result: { kind: 'success', text: 'ok' } };
        }
        return null;
      },
    },
  };
  const sandbox = { window, document, console };
  sandbox.window.__TAURI__ = api;
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(SOURCE, 'utf8'), sandbox);
  return { host: sandbox.window.BBAHostCommands, calls };
}

test('the command list comes from the kernel, not from a hard-coded table', async () => {
  const { host } = loadModule({ commands: [
    { name: 'compact', description: 'Compact older conversation history' },
    { name: 'goal', description: 'Set or view the goal', input: { hint: '[<objective>]' } },
  ] });
  await host.load();
  // The array comes from a vm realm, so it is compared item by item rather than by
  // reference: `deepEqual` on a cross-realm array fails on prototype identity, not on
  // content.
  assert.equal(host.list().map(c => c.name).join(','), 'compact,goal');
  assert.equal(host.get('goal').input.hint, '[<objective>]');
  assert.equal(host.get('compact').input, null);
});

test('a typed /name is a command only when the kernel offers it', async () => {
  const { host } = loadModule({ commands: [{ name: 'goal', description: 'x' }] });
  await host.load();
  assert.equal(host.isCommandLine('/goal'), true);
  assert.equal(host.isCommandLine('/goal 目标'), true);
  // The kernel does not offer this one, so the text is a message, not a command.
  assert.equal(host.isCommandLine('/not-a-command'), false);
  assert.equal(host.isCommandLine('普通消息'), false);
  assert.equal(host.isCommandLine('/'), false);
});

test('the command name is read the way the kernel parses it', async () => {
  const { host } = loadModule({ commands: [] });
  assert.equal(host.nameOf('/goal'), 'goal');
  assert.equal(host.nameOf('/goal 目标'), 'goal');
  assert.equal(host.nameOf('/goal-with-dash arg'), 'goal-with-dash');
  assert.equal(host.nameOf('goal'), '');
  assert.equal(host.nameOf('/'), '');
  // A leading space is trimmed first, so the same line parses the same way.
  assert.equal(host.nameOf('  /goal 目标'), 'goal');
});

test('executing a command sends the whole line to the kernel', async () => {
  const { host, calls } = loadModule({ commands: [{ name: 'goal', description: 'x' }] });
  await host.load();
  const result = await host.execute('/goal 验证目标');
  assert.equal(result.kind, 'success');
  const call = calls.find(c => c.payload?.method === 'commands-execute');
  assert.equal(call.payload.params.line, '/goal 验证目标');
  assert.equal(call.payload.params.sessionId, 'tauri-test');
});

test('a line that is not a command is refused before it reaches the kernel', async () => {
  const { host, calls } = loadModule({ commands: [] });
  const result = await host.execute('普通消息');
  assert.equal(result.kind, 'error');
  assert.equal(calls.filter(c => c.payload?.method === 'commands-execute').length, 0);
});

test('a kernel that cannot answer leaves an empty list and keeps the reason', async () => {
  const { host } = loadModule({ invoke: async () => { throw new Error('dsh_not_started'); } });
  await host.load();
  assert.equal(host.list().length, 0);
  assert.equal(host.loaded, false);
  assert.match(host.error, /dsh_not_started/);
});
