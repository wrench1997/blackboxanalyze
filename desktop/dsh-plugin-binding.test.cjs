'use strict';
// Load an isolated copy of the plugin with a minimal DSH registration stub. The actual
// authenticated loopback bridge is used; no installed profile or target is modified.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { createKernelBridge } = require('./kernel-bridge.cjs');

test('plugin uses live desktop binding and never guesses the newest task', async () => {
  const a = '11111111-1111-4111-8111-111111111111';
  const b = '22222222-2222-4222-8222-222222222222';
  let current = null, failCurrent = false;
  const paths = [];
  const bridge = createKernelBridge({ timeoutMs: 500, handlers: {
    'task-current': async () => { if (failCurrent) throw Error('fixture_disconnected'); return { task_id: current }; },
    'audit-call': async params => { paths.push(params.path); return { task_id: a }; },
  } });
  const endpoint = await bridge.start();
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-plugin-binding-'));
  const pkg = path.join(root, 'node_modules', '@deepseek-ai', 'dsh-tools');
  fs.mkdirSync(pkg, { recursive: true });
  fs.writeFileSync(path.join(root, 'package.json'), JSON.stringify({ type: 'module' }));
  fs.writeFileSync(path.join(pkg, 'package.json'), JSON.stringify({ name: '@deepseek-ai/dsh-tools', type: 'module', exports: './index.js' }));
  fs.writeFileSync(path.join(pkg, 'index.js'), 'export const defineTool = value => value;');
  fs.copyFileSync(path.join(__dirname, '..', 'dsh-plugin-bba', 'index.js'), path.join(root, 'index.js'));
  const oldUrl = process.env.BBA_KERNEL_BRIDGE_URL, oldToken = process.env.BBA_KERNEL_BRIDGE_TOKEN;
  process.env.BBA_KERNEL_BRIDGE_URL = endpoint.url;
  process.env.BBA_KERNEL_BRIDGE_TOKEN = endpoint.token;
  try {
    const plugin = await import(pathToFileURL(path.join(root, 'index.js')).href);
    const tools = new Map();
    plugin.apply({ tools: { register: tool => tools.set(tool.name, tool) } });
    const observations = tools.get('bba_page_observations');
    const boundTask = tools.get('bba_bound_task');
    const context = { signal: AbortSignal.timeout(2000) };
    assert.equal((await observations.execute({}, context)).state, 'no_task');
    assert.equal((await boundTask.execute({}, context)).bound, false);
    assert.deepEqual(paths, [], 'unbound must not read a newest task');
    await observations.execute({ task_id: a }, context);
    assert.deepEqual(paths, [`/api/audit/tasks/${a}/report`], 'an explicit task remains usable while unbound');
    paths.length = 0;
    current = a;
    await observations.execute({}, context);
    assert.deepEqual(paths, [`/api/audit/tasks/${a}/report`]);
    await assert.rejects(observations.execute({ task_id: b }, context), /task_scope_mismatch/);
    assert.equal(paths.length, 1, 'mismatched explicit task must not reach the service');
    current = undefined;
    await assert.rejects(observations.execute({}, context), /task_binding_state_incomplete/);
    failCurrent = true;
    await assert.rejects(observations.execute({}, context), /fixture_disconnected/);
    await assert.rejects(boundTask.execute({}, context), /fixture_disconnected/);
    assert.equal(paths.length, 1, 'a failed binding read must not select another task');
  } finally {
    if (oldUrl === undefined) delete process.env.BBA_KERNEL_BRIDGE_URL; else process.env.BBA_KERNEL_BRIDGE_URL = oldUrl;
    if (oldToken === undefined) delete process.env.BBA_KERNEL_BRIDGE_TOKEN; else process.env.BBA_KERNEL_BRIDGE_TOKEN = oldToken;
    await bridge.stop();
  }
});
