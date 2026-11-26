'use strict';
// Proves the shell can drive the harness: the test owns both ends (a fake OpenAI-compatible model
// that answers with one tool call, and the shipping `dsh` runtime behind a temporary patch overlay),
// so a failure here is the bridge, not the network.
const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const { createDshBridge, resolveDsh } = require('./dsh-bridge.cjs');
const { spawnSync } = require('node:child_process');

const TOOL = 'bba_audit_status';

function fakeModel() {
  const server = http.createServer((req, res) => {
    if (req.method === 'GET') {
      res.setHeader('content-type', 'application/json');
      res.end(JSON.stringify({ object: 'list', data: [{ id: 'fake-tool-model', object: 'model' }] }));
      return;
    }
    let body = '';
    req.on('data', (chunk) => { body += chunk; });
    req.on('end', () => {
      const parsed = JSON.parse(body || '{}');
      const messages = parsed.messages || [];
      const alreadyCalled = messages.some((m) => m.role === 'tool');
      res.setHeader('content-type', 'text/event-stream');
      res.setHeader('cache-control', 'no-store');
      const chunk = (delta, finish = null) => 'data: ' + JSON.stringify({
        id: 'chatcmpl-fake', object: 'chat.completion.chunk', created: 1, model: 'fake-tool-model',
        choices: [{ index: 0, delta, finish_reason: finish }],
      }) + '\n\n';
      if (alreadyCalled) {
        res.write(chunk({ role: 'assistant', content: '' }));
        res.write(chunk({ content: '审计服务可达。' }));
        res.write(chunk({}, 'stop'));
      } else {
        res.write(chunk({ role: 'assistant', content: '' }));
        res.write(chunk({ tool_calls: [{ index: 0, id: 'call_1', type: 'function',
          function: { name: TOOL, arguments: '{}' } }] }));
        res.write(chunk({}, 'tool_calls'));
      }
      res.end('data: [DONE]\n\n');
    });
  });
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => resolve({ server, port: server.address().port }));
  });
}

// A minimal audit API the plugin talks to; the bridge test only needs a 200 with the expected shape.
function fakeAuditApi() {
  const server = http.createServer((req, res) => {
    res.setHeader('content-type', 'application/json');
    if (req.url.startsWith('/api/audit/capabilities')) {
      res.end(JSON.stringify({ stage: 'A0_source_inventory', status: 'integration_pending' }));
      return;
    }
    if (req.url.startsWith('/api/audit/tasks')) {
      res.end(JSON.stringify({ tasks: [], next_offset: 0 }));
      return;
    }
    res.end('{}');
  });
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => resolve({ server, port: server.address().port }));
  });
}

function writePatch(dir, modelBase) {
  const file = path.join(dir, 'patch.yml');
  fs.writeFileSync(file, [
    '- id: llm-pi-ai',
    '  name: "@deepseek-ai/dsh-llm-pi-ai"',
    '  config:',
    '    providers:',
    '      bba-local:',
    '        displayName: bba-local',
    '        api: openai-completions',
    '        apiKeyEnv: BBA_LOCAL_API_KEY',
    `        baseURL: ${modelBase}`,
    '        models:',
    '          - id: fake-tool-model',
    '            name: fake-tool-model',
    '            contextWindow: 128000',
    '            input:',
    '              - text',
    '',
  ].join('\n'), 'utf8');
  return file;
}

test('the shell drives the harness and receives a tool round trip', { timeout: 240000 }, async () => {
  if (!resolveDsh(null)) return; // no runtime on this machine: the bridge unit is still covered below
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-bridge-'));
  const model = await fakeModel();
  const audit = await fakeAuditApi();
  const patch = writePatch(dir, `http://127.0.0.1:${model.port}/v1`);

  const bridge = createDshBridge({
    profile: 'bba-audit', patch, cwd: dir, provider: 'bba-local', model: 'fake-tool-model',
    env: {
      BBA_AUDIT_API: `http://127.0.0.1:${audit.port}`,
      BBA_LOCAL_API_KEY: 'local-loopback',
    },
    timeoutMs: 180000,
  });
  const events = [];
  bridge.onEvent((event) => events.push(event));
  try {
    const ready = await bridge.start();
    assert.equal(ready.serverInfo.name, 'deepseek-harness-sdk-runtime');

    const sessionId = 'bridge-test-' + Date.now();
    const queued = await bridge.prompt(sessionId, '请调用 bba_audit_status 看审计服务状态。');
    assert.equal(typeof queued.messageId, 'string');

    const deadline = Date.now() + 120000;
    const saw = (predicate) => events.some(predicate);
    while (Date.now() < deadline) {
      if (saw((e) => e.type === 'turn/end')) break;
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
    const types = events.map((event) => event.type);
    assert.ok(types.includes('tool/call'), 'tool call missing: ' + types.join(','));
    const call = events.find((event) => event.type === 'tool/call');
    assert.equal(call.data.name, TOOL);
    const result = events.find((event) => event.type === 'tool/result');
    assert.ok(result, 'tool result missing');
    assert.match(JSON.stringify(result.data), /reachable/);
    const end = events.find((event) => event.type === 'turn/end');
    assert.equal(end.data.reason.kind, 'completed');
  } finally {
    await bridge.close();
    model.server.close();
    audit.server.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('the bridge refuses to start without a runtime', async () => {
  const bridge = createDshBridge({ dshCli: path.join(os.tmpdir(), 'no-such-dsh.cmd'), cwd: os.tmpdir() });
  await assert.rejects(() => bridge.start(), /dsh_cli_unavailable/);
});

test('the bridge refuses an empty prompt', async () => {
  const bridge = createDshBridge({ dshCli: process.execPath, cwd: os.tmpdir() });
  await assert.rejects(() => bridge.prompt('x', '   '), /dsh_not_started|dsh_empty_prompt/);
});
