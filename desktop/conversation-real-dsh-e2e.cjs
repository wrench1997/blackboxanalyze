'use strict';
// Real renderer/preload, encrypted conversation store and DSH process; local deterministic model.
// Creates new profiles and TEMP data only, and never connects to a user task service or target.
const { app, BrowserWindow, ipcMain, safeStorage } = require('electron');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');
const assert = require('node:assert/strict');
const { ConversationStore } = require('./conversation-store.cjs');
const { createDshBridge, resolveDsh } = require('./dsh-bridge.cjs');
const { createKernelBridge } = require('./kernel-bridge.cjs');
const { stageManagedProfile } = require('./dsh-managed-profile.cjs');
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-ui-real-dsh-'));
app.setPath('userData', path.join(root, 'user-data'));

app.whenReady().then(async () => {
  assert.ok(resolveDsh(null), 'DSH runtime unavailable');
  const project = path.resolve(__dirname, '..');
  const profileDir = fs.mkdtempSync(path.join(os.homedir(), '.dsh', 'profiles', 'bba-ui-fixture-'));
  const pluginDir = path.join(profileDir, 'node_modules', 'dsh-plugin-bba-audit');
  fs.mkdirSync(pluginDir, { recursive: true });
  for (const file of ['package.json', 'index.js']) fs.copyFileSync(path.join(project, 'dsh-plugin-bba', file), path.join(pluginDir, file), fs.constants.COPYFILE_EXCL);
  fs.writeFileSync(path.join(profileDir, 'package.json'), JSON.stringify({ name: path.basename(profileDir), private: true, type: 'module', dependencies: { 'dsh-plugin-bba-audit': 'file:./node_modules/dsh-plugin-bba-audit' }, dsh: { profile: { bundles: ['@deepseek-ai/dsh-base', '@deepseek-ai/dsh-sdk-app'] } } }));
  fs.writeFileSync(path.join(profileDir, 'cordis.yml'), '[]\n');
  const model = http.createServer((req, res) => {
    let body = ''; req.on('data', chunk => { body += chunk; }); req.on('end', () => {
      const afterTool = JSON.parse(body || '{}').messages?.some(item => item.role === 'tool');
      const chunk = (delta, finish = null) => `data: ${JSON.stringify({ id: 'fixture', object: 'chat.completion.chunk', created: 1, model: 'fixture-model', choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.write(chunk({ role: 'assistant', content: '' }));
      if (afterTool) res.write(chunk({ content: '测试回答已完成。' }));
      else res.write(chunk({ tool_calls: [{ index: 0, id: 'fixture-call', type: 'function', function: { name: 'bba_page_observations', arguments: '{}' } }] }));
      res.end(chunk({}, afterTool ? 'stop' : 'tool_calls') + 'data: [DONE]\n\n');
    });
  });
  await new Promise(resolve => model.listen(0, '127.0.0.1', resolve));
  fs.writeFileSync(path.join(profileDir, 'cordis.patch.yml'), `- insert:\n    - id: bba-audit\n      name: dsh-plugin-bba-audit\n- id: llm-pi-ai\n  name: "@deepseek-ai/dsh-llm-pi-ai"\n  config:\n    providers:\n      bba-local:\n        displayName: bba-local\n        api: openai-completions\n        apiKeyEnv: BBA_LOCAL_API_KEY\n        baseURL: http://127.0.0.1:${model.address().port}/v1\n        models:\n          - id: fixture-model\n            name: fixture-model\n            contextWindow: 128000\n            input:\n              - text\n`);
  const managed = stageManagedProfile(path.dirname(profileDir), path.basename(profileDir), path.join(project, 'dsh-plugin-bba'));
  let auditCalls = 0;
  const kernel = createKernelBridge({ timeoutMs: 1000, handlers: { 'task-current': async () => ({ task_id: null }), 'audit-call': async () => { auditCalls++; throw Error('unexpected_audit_call'); } } });
  let bridge, win;
  try {
    await kernel.start();
    bridge = createDshBridge({ cwd: root, profile: managed.profile, provider: 'bba-local', model: 'fixture-model', env: { ...kernel.env(), BBA_LOCAL_API_KEY: 'fixture', BBA_DEEPSEEK_PROVIDER: '' }, timeoutMs: 45000 });
    const events = [];
    bridge.onEvent(event => { events.push(event); if (win && !win.isDestroyed()) win.webContents.send('workbench-event', { type: 'dsh', event }); });
    await bridge.start();
    const store = new ConversationStore(root, safeStorage);
    ipcMain.handle('workbench', async (_event, kind, data) => {
      if (kind === 'dsh-state') return { running: true };
      if (kind === 'dsh-prompt') return bridge.prompt(data.session_id, data.text);
      if (kind === 'conversation-create') return store.create(data.workspace_id, data.turns);
      if (kind === 'conversation-save') return store.update(data.id, data.turns);
      if (kind === 'conversation-load') return store.load(data.id);
      if (kind === 'conversations-list') return store.list();
      if (kind === 'workspaces-list') return { workspaces: [] };
      if (kind === 'tasks-list') return { tasks: [], next_offset: 0 };
      throw Error('fixture_unavailable');
    });
    win = new BrowserWindow({ show: false, webPreferences: { contextIsolation: true, sandbox: true, preload: path.join(__dirname, 'preload.cjs') } });
    await win.loadFile(path.join(__dirname, 'simple-ui', 'index.html'));
    await new Promise(resolve => setTimeout(resolve, 300));
    await win.webContents.executeJavaScript(`document.querySelector('#prompt').value='请读取观察摘要';document.querySelector('#composer').requestSubmit()`);
    const deadline = Date.now() + 45000;
    while (!events.some(event => event.type === 'turn/end')) {
      assert.ok(Date.now() < deadline, 'real DSH turn timed out');
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    await new Promise(resolve => setTimeout(resolve, 400));
    const transcript = await win.webContents.executeJavaScript(`document.querySelector('#transcript').innerText`);
    assert.match(transcript, /测试回答已完成/);
    assert.ok(events.some(event => event.type === 'tool/result'), 'tool result missing');
    assert.ok(await win.webContents.executeJavaScript(`document.querySelectorAll('.step-status').length > 0`), 'tool step not rendered');
    assert.equal(auditCalls, 0, 'unbound tool must not access a task');
    const list = await store.list();
    assert.equal(list.conversations.length, 1);
    const saved = await store.load(list.conversations[0].id);
    assert.match(JSON.stringify(saved.turns), /测试回答已完成/);
    fs.writeFileSync(path.join(root, 'result.json'), JSON.stringify({ status: 'passed', real_dsh: true, tool_result: true, audit_calls: auditCalls, stored: true }));
    console.log(`real DSH renderer verification passed: ${root}`);
  } finally {
    if (win && !win.isDestroyed()) win.destroy();
    if (bridge) await bridge.close();
    await kernel.stop();
    model.closeAllConnections();
    await new Promise(resolve => model.close(resolve));
  }
  app.quit();
}).catch(error => { console.error(error); app.exit(1); });
