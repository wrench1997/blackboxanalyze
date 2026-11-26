'use strict';
// Real DSH process with an isolated profile and deterministic loopback model/bridge.
// No user profile, database, target or external service is modified.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');
const { randomUUID, createHash } = require('node:crypto');
const { createDshBridge, resolveDsh } = require('./dsh-bridge.cjs');
const { createKernelBridge } = require('./kernel-bridge.cjs');
const { stageManagedProfile } = require('./dsh-managed-profile.cjs');

test('isolated DSH uses the current desktop task rather than a newest-task fallback', { timeout: 90000 }, async t => {
  if (!resolveDsh(null)) return t.skip('DSH runtime unavailable');
  const root = path.resolve(__dirname, '..');
  const profileDir = fs.mkdtempSync(path.join(os.homedir(), '.dsh', 'profiles', 'bba-binding-fixture-'));
  const pluginDir = path.join(profileDir, 'node_modules', 'dsh-plugin-bba-audit');
  fs.mkdirSync(pluginDir, { recursive: true });
  for (const file of ['package.json', 'index.js']) fs.copyFileSync(path.join(root, 'dsh-plugin-bba', file), path.join(pluginDir, file), fs.constants.COPYFILE_EXCL);
  const approvalDir = path.join(profileDir, 'node_modules', 'dsh-plugin-approval-bridge');
  fs.mkdirSync(approvalDir, { recursive: true });
  for (const file of ['package.json', 'index.js']) fs.copyFileSync(path.join(root, 'dsh-plugin-approval-bridge', file), path.join(approvalDir, file), fs.constants.COPYFILE_EXCL);
  fs.writeFileSync(path.join(profileDir, 'package.json'), JSON.stringify({ name: path.basename(profileDir), private: true, type: 'module',
    dependencies: { 'dsh-plugin-bba-audit': 'file:./node_modules/dsh-plugin-bba-audit' },
    dsh: { profile: { bundles: ['@deepseek-ai/dsh-base', '@deepseek-ai/dsh-sdk-app'] } } }));
  fs.writeFileSync(path.join(profileDir, 'cordis.yml'), '[]\n');
  const model = http.createServer((req, res) => {
    let body = ''; req.on('data', chunk => { body += chunk; }); req.on('end', () => {
      const afterTool = JSON.parse(body || '{}').messages?.some(item => item.role === 'tool');
      const chunk = (delta, finish = null) => `data: ${JSON.stringify({ id: 'fixture', object: 'chat.completion.chunk', created: 1, model: 'fake-tool-model', choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.write(chunk({ role: 'assistant', content: '' }));
      if (afterTool) res.write(chunk({ content: '已完成。' }));
      else res.write(chunk({ tool_calls: [{ index: 0, id: 'fixture-call', type: 'function', function: { name: 'bba_page_observations', arguments: '{}' } }] }));
      res.end(chunk({}, afterTool ? 'stop' : 'tool_calls') + 'data: [DONE]\n\n');
    });
  });
  await new Promise(resolve => model.listen(0, '127.0.0.1', resolve));
  fs.writeFileSync(path.join(profileDir, 'cordis.patch.yml'), `- insert:\n    - id: bba-audit\n      name: dsh-plugin-bba-audit\n    - id: approval-bridge\n      name: dsh-plugin-approval-bridge\n- id: llm-pi-ai\n  name: "@deepseek-ai/dsh-llm-pi-ai"\n  config:\n    providers:\n      bba-local:\n        displayName: bba-local\n        api: openai-completions\n        apiKeyEnv: BBA_LOCAL_API_KEY\n        baseURL: http://127.0.0.1:${model.address().port}/v1\n        models:\n          - id: fake-tool-model\n            name: fake-tool-model\n            contextWindow: 128000\n            input:\n              - text\n`);
  const managed = stageManagedProfile(path.dirname(profileDir), path.basename(profileDir), path.join(root, 'dsh-plugin-bba'));
  const task = '11111111-1111-4111-8111-111111111111';
  let current = null;
  const paths = [];
  const kernel = createKernelBridge({ timeoutMs: 1000, handlers: {
    'task-current': async () => ({ task_id: current }),
    'audit-call': async params => { paths.push(params.path); return { task_id: task }; },
  } });
  const events = [];
  let bridge;
  try {
    await kernel.start();
    bridge = createDshBridge({ cwd: root, profile: managed.profile, provider: 'bba-local', model: 'fake-tool-model',
      env: { ...kernel.env(), BBA_LOCAL_API_KEY: 'fixture', BBA_DEEPSEEK_PROVIDER: '', BBA_APPROVAL_DIR: path.join(managed.directory, 'approval') }, timeoutMs: 45000 });
    bridge.onEvent(event => events.push(event));
    await bridge.start();
    assert.ok(fs.readdirSync(path.join(managed.directory, 'approval')).some(name => /^loaded-\d+\.json$/.test(name)),
      'approval bridge did not load in the managed profile');
    async function turn() {
      const id = `fixture-${randomUUID()}`;
      await bridge.prompt(id, '读取观察摘要。');
      const deadline = Date.now() + 30000;
      while (!events.some(event => event.type === 'turn/end' && event.sessionId === id)) {
        assert.ok(Date.now() < deadline, 'turn did not finish');
        await new Promise(resolve => setTimeout(resolve, 100));
      }
      return events.filter(event => event.sessionId === id && event.type === 'tool/result');
    }
    const unbound = await turn();
    assert.match(JSON.stringify(unbound), /no_task/);
    assert.deepEqual(paths, []);
    current = task;
    const bound = await turn();
    assert.match(JSON.stringify(bound), new RegExp(task));
    assert.deepEqual(paths, [`/api/audit/tasks/${task}/report`]);
    const hash = createHash('sha256').update(fs.readFileSync(path.join(managed.directory, 'node_modules', 'dsh-plugin-bba-audit', 'index.js'))).digest('hex');
    fs.writeFileSync(path.join(managed.directory, 'binding-verification.json'), JSON.stringify({ status: 'passed', plugin_sha256: hash, unbound_no_task: true, bound_path: paths[0] }, null, 2));
    t.diagnostic(`isolated profile evidence: ${managed.directory}`);
  } finally {
    if (bridge) await bridge.close();
    await kernel.stop();
    model.closeAllConnections();
    await new Promise(resolve => model.close(resolve));
  }
});
