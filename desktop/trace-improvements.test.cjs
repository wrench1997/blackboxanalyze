'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { pathToFileURL } = require('node:url');

const ROOT = path.resolve(__dirname, '..');
const model = require('./simple-ui/event-model.js');
const { stageManagedProfile } = require('./dsh-managed-profile.cjs');
const { inspectBindingPlugin } = require('./dsh-plugin-contract.cjs');

async function loadPluginWithEnv(envPatch = {}) {
  const saved = {};
  for (const [k, v] of Object.entries(envPatch)) {
    saved[k] = process.env[k];
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  const registered = new Map();
  const pluginPath = path.join(ROOT, 'dsh-plugin-bba', 'index.js');
  const src = fs.readFileSync(pluginPath, 'utf8')
    .replace(/import\s*\{\s*defineTool\s*\}\s*from\s*['"]@deepseek-ai\/dsh-tools['"]/, 'const defineTool = x => x;')
    .replace(/server\.listen\(0,\s*'127\.0\.0\.1'/g, "server.unref(); server.listen(0, '127.0.0.1'");
  const tmpFile = path.join(os.tmpdir(), `bba-trace-imp-${process.pid}-${Date.now()}.mjs`);
  fs.writeFileSync(tmpFile, src, 'utf8');
  try {
    const mod = await import(pathToFileURL(tmpFile).href);
    const ctx = {
      tools: { register(tool) { if (tool?.name) registered.set(tool.name, tool); } },
      commands: { list: () => [], execute: async () => ({}) },
      agents: { get: () => null },
    };
    await mod.apply(ctx);
    return {
      tools: registered,
      restore() {
        for (const [k, v] of Object.entries(saved)) {
          if (v === undefined) delete process.env[k];
          else process.env[k] = v;
        }
      },
    };
  } finally {
    try { fs.unlinkSync(tmpFile); } catch {}
  }
}

test('staged plugin digest passes reviewed contract check', () => {
  const pluginEntry = path.join(ROOT, 'dsh-plugin-bba', 'index.js');
  assert.equal(inspectBindingPlugin(ROOT, () => pluginEntry).state, 'reviewed');
});

test('bba_read_page_text and bba_fetch_source return http_error with body on 403 instead of unreachable', async (t) => {
  const server = http.createServer((req, res) => {
    if (req.url === '/forbidden') {
      res.writeHead(403, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: 'forbidden_role_low', secret_hint: 'need High' }));
      return;
    }
    res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
    res.end('<html><title>OK</title><body><p>hello</p></body></html>');
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const plugin = await loadPluginWithEnv({ BBA_KERNEL_BRIDGE_URL: '', BBA_KERNEL_BRIDGE_TOKEN: '' });
  t.after(() => { server.closeAllConnections?.(); server.close(); plugin.restore(); });

  const origin = `http://127.0.0.1:${server.address().port}`;
  const readPage = plugin.tools.get('bba_read_page_text');
  const fetchSrc = plugin.tools.get('bba_fetch_source');

  const r1 = await readPage.execute({ url: `${origin}/forbidden` }, {});
  assert.equal(r1.state, 'http_error');
  assert.equal(r1.ok, false);
  assert.equal(r1.status, 403);
  assert.match(r1.text, /forbidden_role_low/);

  const r2 = await fetchSrc.execute({ url: `${origin}/forbidden` }, {});
  assert.equal(r2.state, 'http_error');
  assert.equal(r2.ok, false);
  assert.equal(r2.status, 403);
  assert.match(r2.excerpt, /forbidden_role_low/);
});

test('bba_record_finding dispatches record-finding and bba_pentest exposes allow_private_network', async (t) => {
  const calls = [];
  const bridge = http.createServer((req, res) => {
    let raw = '';
    req.on('data', c => { raw += c; });
    req.on('end', () => {
      const body = JSON.parse(raw || '{}');
      calls.push(body);
      if (body.action === 'record-finding') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ ok: true, result: { ok: true, finding_id: 'f-1', task_id: null, persisted_to_ledger: false } }));
        return;
      }
      if (body.action === 'pentest-request') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ ok: true, result: { ok: false, refused: 'scope_build_failed', detail: 'authorized_web_private_address_requires_acknowledgement' } }));
        return;
      }
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ ok: true, result: null }));
    });
  });
  await new Promise(resolve => bridge.listen(0, '127.0.0.1', resolve));
  const plugin = await loadPluginWithEnv({
    BBA_KERNEL_BRIDGE_URL: `http://127.0.0.1:${bridge.address().port}/kernel`,
    BBA_KERNEL_BRIDGE_TOKEN: 'test-token',
  });
  t.after(() => { bridge.closeAllConnections?.(); bridge.close(); plugin.restore(); });

  const pentestTool = plugin.tools.get('bba_pentest');
  assert.ok(pentestTool.parameters.allow_private_network, 'bba_pentest must expose allow_private_network');
  const pRes = await pentestTool.execute({ action: 'recon', target_url: 'https://example.com' }, {});
  assert.match(pRes.hint || '', /allow_private_network=true/);

  const recordTool = plugin.tools.get('bba_record_finding');
  assert.ok(recordTool, 'bba_record_finding must be registered');
  const fRes = await recordTool.execute({
    title: '下单改价为 1 元',
    severity: 'high',
    target_url: 'http://127.0.0.1:8082/lab/1/order',
    endpoint: '/lab/1/order',
    method: 'POST',
    payload: 'price=10000&price=1',
    observed_behavior: 'accepted=true, total=1',
    plain_summary: '把价格参数传两遍就能按 1 元下单。',
  }, {});
  assert.equal(fRes.state, 'recorded');
  assert.equal(fRes.finding_id, 'f-1');
  assert.ok(calls.some(c => c.action === 'record-finding' && c.params?.payload === 'price=10000&price=1'));
});

test('event-model summarizes http_error and record_finding cleanly', () => {
  const cfg = {
    tools: {
      bba_fetch_source: { label: '读取页面源码', group: 'collect', kind: 'tool', safeArgs: ['url'], result: 'fetch_source' },
      bba_read_page_text: { label: '读取页面文字', group: 'collect', kind: 'tool', safeArgs: ['url'], result: 'read_page_text' },
      bba_record_finding: { label: '记录漏洞证据', group: 'control', kind: 'control', safeArgs: ['title'], result: 'record_finding' },
    },
  };
  const s1 = model.summarizeToolResult('bba_fetch_source', { result: JSON.stringify({ state: 'http_error', status: 403, bytes: 512 }) }, cfg);
  assert.match(s1, /HTTP 403/);
  const s2 = model.summarizeToolResult('bba_read_page_text', { result: JSON.stringify({ state: 'http_error', status: 404, char_count: 120 }) }, cfg);
  assert.match(s2, /HTTP 404/);
  const s3 = model.summarizeToolResult('bba_record_finding', { result: JSON.stringify({ state: 'recorded', persisted_to_ledger: true }) }, cfg);
  assert.match(s3, /证据/);
});
