'use strict';
// End-to-end verification against a real DSH child process for the three repaired tools:
//   1. `skill` (`web-recon-surface`) synced by workbench-customizations into DSH skills root
//   2. `ask_user_question` answered through `dsh-bridge.cjs` (`user-question/ask`)
//   3. `web_fetch` via `bba-http-fetch` against a server emitting leading whitespace before HTTP header names
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const net = require('node:net');
const os = require('node:os');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const { createDshBridge, resolveDsh } = require('./dsh-bridge.cjs');
const { createKernelBridge } = require('./kernel-bridge.cjs');
const { stageManagedProfile } = require('./dsh-managed-profile.cjs');
const { createCustomizationsStore } = require('./workbench-customizations.cjs');

test('real DSH executes skill(web-recon-surface), ask_user_question, and tolerant web_fetch', { timeout: 90000 }, async t => {
  if (!resolveDsh(null)) return t.skip('DSH runtime unavailable');
  const root = path.resolve(__dirname, '..');
  const tempHome = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-tools-home-'));
  const userDataDir = path.join(tempHome, 'userData');
  fs.mkdirSync(userDataDir, { recursive: true });

  // Sync built-in pentest skills into isolated tempHome/.dsh/skills
  createCustomizationsStore({
    userDataDir,
    homeDir: tempHome,
    getWorkspacePath: () => root,
  });
  assert.ok(
    fs.existsSync(path.join(tempHome, '.dsh', 'skills', 'web-recon-surface', 'SKILL.md')),
    'web-recon-surface SKILL.md must be synced into .dsh/skills'
  );

  // Raw TCP HTTP server emitting leading space before header name (the exact Istio/Envoy quirk that crashes undici fetch).
  const malformedServer = net.createServer(socket => {
    socket.once('data', () => {
      socket.end(
        'HTTP/1.1 200 OK\r\n' +
        'Content-Type: text/html; charset=utf-8\r\n' +
        ' content-security-policy: upgrade-insecure-requests\r\n' +
        'Connection: close\r\n' +
        '\r\n' +
        '<html><body><h1>Qimao Tolerant Fetch OK</h1></body></html>'
      );
    });
  });
  await new Promise(resolve => malformedServer.listen(0, '127.0.0.1', resolve));
  const malformedPort = malformedServer.address().port;

  let stepCount = 0;
  const model = http.createServer((req, res) => {
    let raw = '';
    req.on('data', c => { raw += c; });
    req.on('end', () => {
      stepCount++;
      const chunk = (delta, finish = null) =>
        `data: ${JSON.stringify({ id: `r-${stepCount}`, object: 'chat.completion.chunk', created: 1, model: 'fake-tool-model', choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.write(chunk({ role: 'assistant', content: '' }));
      if (stepCount === 1) {
        res.write(chunk({ tool_calls: [
          { index: 0, id: 'call-skill', type: 'function', function: { name: 'skill', arguments: JSON.stringify({ name: 'web-recon-surface' }) } },
          { index: 1, id: 'call-ask', type: 'function', function: { name: 'ask_user_question', arguments: JSON.stringify({ questions: [{ id: 'q1', header: '确认范围', question: '继续排查吗？', options: [{ label: '继续' }, { label: '暂停' }] }] }) } },
          { index: 2, id: 'call-fetch', type: 'function', function: { name: 'web_fetch', arguments: JSON.stringify({ url: `http://127.0.0.1:${malformedPort}/shuku/195958/` }) } },
        ] }));
        res.end(chunk({}, 'tool_calls') + 'data: [DONE]\n\n');
      } else {
        res.write(chunk({ content: '三项工具均成功返回。' }));
        res.end(chunk({}, 'stop') + 'data: [DONE]\n\n');
      }
    });
  });
  await new Promise(resolve => model.listen(0, '127.0.0.1', resolve));

  const profileRoot = path.join(tempHome, '.dsh', 'profiles');
  fs.mkdirSync(profileRoot, { recursive: true });
  const profileDir = fs.mkdtempSync(path.join(profileRoot, 'bba-repair-fixture-'));
  const pluginDir = path.join(profileDir, 'node_modules', 'dsh-plugin-bba-audit');
  fs.mkdirSync(pluginDir, { recursive: true });
  for (const file of ['package.json', 'index.js']) {
    fs.copyFileSync(path.join(root, 'dsh-plugin-bba', file), path.join(pluginDir, file));
  }
  fs.writeFileSync(path.join(profileDir, 'package.json'), JSON.stringify({
    name: path.basename(profileDir),
    private: true,
    type: 'module',
    dependencies: { 'dsh-plugin-bba-audit': 'file:./node_modules/dsh-plugin-bba-audit' },
    dsh: { profile: { bundles: ['@deepseek-ai/dsh-base', '@deepseek-ai/dsh-sdk-app'] } },
  }));
  fs.writeFileSync(path.join(profileDir, 'cordis.yml'), '[]\n');
  fs.writeFileSync(path.join(profileDir, 'cordis.patch.yml'), `- insert:\n    - id: bba-audit\n      name: dsh-plugin-bba-audit\n- id: llm-pi-ai\n  name: "@deepseek-ai/dsh-llm-pi-ai"\n  config:\n    providers:\n      bba-local:\n        displayName: bba-local\n        api: openai-completions\n        apiKeyEnv: BBA_LOCAL_API_KEY\n        baseURL: http://127.0.0.1:${model.address().port}/v1\n        models:\n          - id: fake-tool-model\n            name: fake-tool-model\n            contextWindow: 128000\n            input:\n              - text\n`);

  const managed = stageManagedProfile(path.dirname(profileDir), path.basename(profileDir), path.join(root, 'dsh-plugin-bba'));
  const kernel = createKernelBridge({ timeoutMs: 1000, handlers: { 'task-current': async () => ({ task_id: null }) } });
  const events = [];
  let bridge = null;

  try {
    await kernel.start();
    bridge = createDshBridge({
      cwd: root,
      profile: managed.profile,
      provider: 'bba-local',
      model: 'fake-tool-model',
      env: {
        ...kernel.env(),
        BBA_LOCAL_API_KEY: 'fixture',
        BBA_DEEPSEEK_PROVIDER: '',
        DSH_WEB_FETCH_PROVIDER: 'bba-http-fetch',
        DSH_HOME: path.join(tempHome, '.dsh'),
      },
      timeoutMs: 45000,
    });
    bridge.onEvent(event => {
      events.push(event);
      if (event.type === 'user-question/ask') {
        bridge.answerQuestion(event.requestId, {
          answers: [{ id: 'q1', selected: ['继续'] }],
        });
      }
    });
    await bridge.start();
    const sid = `repair-${randomUUID()}`;
    await bridge.prompt(sid, '请测试三个工具');
    const deadline = Date.now() + 25000;
    while (!events.some(e => e.type === 'turn/end' && e.sessionId === sid)) {
      assert.ok(Date.now() < deadline, 'turn did not finish');
      await new Promise(r => setTimeout(r, 50));
    }

    const toolResults = events.filter(e => e.type === 'tool/result' && e.sessionId === sid);
    assert.equal(toolResults.length, 3, 'all 3 tools must return results');
    const skillRes = toolResults.find(e => e.data?.message?.toolCallId === 'call-skill');
    const askRes = toolResults.find(e => e.data?.message?.toolCallId === 'call-ask');
    const fetchRes = toolResults.find(e => e.data?.message?.toolCallId === 'call-fetch');
    assert.equal(skillRes.data?.message?.isError, false, `skill must succeed: ${JSON.stringify(skillRes)}`);
    assert.match(JSON.stringify(skillRes), /Web 资产测绘与攻击面发现/);
    assert.equal(askRes.data?.message?.isError, false, `ask_user_question must succeed: ${JSON.stringify(askRes)}`);
    assert.match(JSON.stringify(askRes), /继续/);
    assert.equal(fetchRes.data?.message?.isError, false, `web_fetch must succeed: ${JSON.stringify(fetchRes)}`);
    assert.match(JSON.stringify(fetchRes), /Qimao Tolerant Fetch OK/);
  } finally {
    if (bridge) await bridge.close();
    await kernel.stop();
    model.closeAllConnections();
    malformedServer.close();
    await new Promise(resolve => model.close(resolve));
    fs.rmSync(profileDir, { recursive: true, force: true });
    fs.rmSync(managed.directory, { recursive: true, force: true });
    fs.rmSync(tempHome, { recursive: true, force: true });
  }
});
