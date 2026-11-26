'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const { pathToFileURL } = require('node:url');
const path = require('node:path');

async function loadRegisteredTools() {
  const registered = new Map();
  const fs = require('node:fs');
  const os = require('node:os');
  const pluginPath = path.resolve(__dirname, '..', 'dsh-plugin-bba', 'index.js');
  // Replace `@deepseek-ai/dsh-tools` import with an inline pass-through `defineTool`
  // in a temp ESM copy so we execute the exact tool implementations without needing
  // the external dsh CLI runtime installed in desktop/node_modules.
  const src = fs.readFileSync(pluginPath, 'utf8')
    .replace(
      /import\s*\{\s*defineTool\s*\}\s*from\s*['"]@deepseek-ai\/dsh-tools['"]/,
      'const defineTool = x => x;'
    )
    .replace(
      /server\.listen\(0,\s*'127\.0\.0\.1'/g,
      "server.unref(); server.listen(0, '127.0.0.1'"
    );
  const tmpFile = path.join(os.tmpdir(), `bba-plugin-test-${process.pid}-${Date.now()}.mjs`);
  fs.writeFileSync(tmpFile, src, 'utf8');
  try {
    const mod = await import(pathToFileURL(tmpFile).href);
    const ctx = {
      tools: {
        register(tool) {
          if (tool && tool.name) registered.set(tool.name, tool);
        },
      },
      commands: { list: () => [], execute: async () => ({}) },
      agents: { get: () => null },
    };
    await mod.apply(ctx);
    return registered;
  } finally {
    try { fs.unlinkSync(tmpFile); } catch {}
  }
}

test('bba_logic_race_check and bba_logic_idor_check detect flaws and enforce loopback boundary', async (t) => {
  let tools;
  try {
    tools = await loadRegisteredTools();
  } catch (err) {
    // If @deepseek-ai/dsh-tools is only installed in the managed dsh runtime, skip cleanly.
    if (/ERR_MODULE_NOT_FOUND|Cannot find package/.test(String(err?.message || err))) {
      t.skip('dsh-tools runtime package is staged separately');
      return;
    }
    throw err;
  }

  const raceTool = tools.get('bba_logic_race_check');
  const idorTool = tools.get('bba_logic_idor_check');
  const scanTool = tools.get('bba_cerebellum_scan_workspace');
  assert.ok(raceTool, 'bba_logic_race_check must be registered');
  assert.ok(idorTool, 'bba_logic_idor_check must be registered');
  assert.ok(scanTool, 'bba_cerebellum_scan_workspace must be registered');

  // Spin up a local mock Qwen3.8 OpenAI-compatible server so dual-brain reflex tests run fast & deterministically.
  let cerebellumCalls = 0;
  const mockCerebellum = http.createServer((req, res) => {
    let raw = '';
    req.on('data', c => { raw += c; });
    req.on('end', () => {
      cerebellumCalls++;
      const isScan = raw.includes('PG588 v3');
      const content = isScan
        ? JSON.stringify({
            vulnerable: true,
            vuln_class: 'race_toctou',
            risk_level: 'high',
            sink: 'redeem_gift_card',
            missing_guard: 'atomic_lock',
            plain_summary: '未加锁扣减存在并发双花风险',
            verify_plan: { tool: 'bba_logic_race_check', steps: ['并发5次请求'], expected_invariant: 'L10_idempotent_concurrency' },
          })
        : JSON.stringify({
            confirmed: raw.includes('race-vuln') || raw.includes('idor-vuln'),
            invariant: raw.includes('idor-vuln') ? 'L11_cross_account_isolation' : 'L10_idempotent_concurrency',
            risk_level: raw.includes('vuln') ? 'high' : 'none',
            plain_summary: raw.includes('vuln') ? '小脑二审确认存在业务逻辑漏洞' : '小脑二审确认防护有效',
          });
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ choices: [{ message: { content } }] }));
    });
  });
  await new Promise(resolve => mockCerebellum.listen(0, '127.0.0.1', resolve));
  const prevUrl = process.env.BBA_CEREBELLUM_BASE_URL;
  process.env.BBA_CEREBELLUM_BASE_URL = `http://127.0.0.1:${mockCerebellum.address().port}/v1`;
  t.after(() => {
    mockCerebellum.close();
    if (prevUrl === undefined) delete process.env.BBA_CEREBELLUM_BASE_URL;
    else process.env.BBA_CEREBELLUM_BASE_URL = prevUrl;
  });

  let safeClaimed = false;
  const server = http.createServer((req, res) => {
    if (req.url === '/race-vuln') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ ok: true, redeemed: true }));
      return;
    }
    if (req.url === '/race-safe') {
      if (safeClaimed) {
        res.writeHead(409, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: 'already_claimed' }));
        return;
      }
      safeClaimed = true;
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ ok: true, redeemed: true }));
      return;
    }
    if (req.url === '/idor-vuln') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ order_id: 'ord_B', owner: 'user_B', amount: 8800 }));
      return;
    }
    if (req.url === '/idor-safe') {
      if (req.headers['x-user'] === 'user_B') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ order_id: 'ord_B', owner: 'user_B', amount: 8800 }));
      } else {
        res.writeHead(403, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: 'forbidden' }));
      }
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const base = `http://127.0.0.1:${port}`;
  t.after(() => server.close());

  // 1. Race vulnerable endpoint -> triggers L10
  const rVuln = await raceTool.execute({ url: `${base}/race-vuln`, concurrency: 4, expected_max_success: 1 });
  assert.equal(rVuln.state, 'race_or_replay_suspected');
  assert.equal(rVuln.success_2xx_count, 4);
  assert.equal(rVuln.invariant_triggered, 'L10_idempotent_concurrency');

  // 2. Race safe endpoint -> idempotent
  const rSafe = await raceTool.execute({ url: `${base}/race-safe`, concurrency: 4, expected_max_success: 1 });
  assert.equal(rSafe.state, 'idempotent_or_blocked');
  assert.equal(rSafe.success_2xx_count, 1);
  assert.equal(rSafe.invariant_triggered, null);

  // 3. IDOR vulnerable endpoint -> triggers L11
  const iVuln = await idorTool.execute({
    url: `${base}/idor-vuln`,
    owner_headers_json: JSON.stringify({ 'x-user': 'user_B' }),
    other_headers_json: JSON.stringify({ 'x-user': 'user_A' }),
  });
  assert.equal(iVuln.state, 'idor_suspected');
  assert.equal(iVuln.invariant_triggered, 'L11_cross_account_isolation');
  assert.equal(iVuln.same_response_hash, true);

  // 4. IDOR safe endpoint -> isolated
  const iSafe = await idorTool.execute({
    url: `${base}/idor-safe`,
    owner_headers_json: JSON.stringify({ 'x-user': 'user_B' }),
    other_headers_json: JSON.stringify({ 'x-user': 'user_A' }),
  });
  assert.equal(iSafe.state, 'isolated');
  assert.equal(iSafe.invariant_triggered, null);

  // 5. External non-loopback target refused
  const refused = await raceTool.execute({ url: 'https://example.com/api/redeem', concurrency: 3 });
  assert.equal(refused.state, 'refused');
  assert.equal(refused.error, 'loopback_target_required');

  // 6. Dual-brain automatic second-opinion verdict attached to race & idor checks
  assert.equal(rVuln.cerebellum_verdict?.confirmed, true);
  assert.equal(rVuln.cerebellum_verdict?.disagreement, false);
  assert.equal(iVuln.cerebellum_verdict?.confirmed, true);
  assert.equal(iSafe.cerebellum_verdict?.confirmed, false);

  // 7. Workspace batch Map-Reduce scan via Qwen3.8 cerebellum
  const scanRes = await scanTool.execute({ subdir: '.', max_files: 2 });
  assert.equal(scanRes.state, 'scanned');
  assert.ok(scanRes.scanned_files >= 1);
  assert.ok(scanRes.triaged_files >= 1);
  assert.ok(scanRes.vulnerable_count >= 1);
  assert.equal(scanRes.findings[0]?.review?.verify_plan?.tool, 'bba_logic_race_check');
  assert.ok(cerebellumCalls >= 5, `expected >= 5 cerebellum calls, got ${cerebellumCalls}`);

  // 8. Direct URL fetch & read_page_text work with ZERO task_id required
  const fetchTool = tools.get('bba_fetch_source');
  const readTextTool = tools.get('bba_read_page_text');
  assert.ok(!fetchTool.parameters.task_id?.required, 'bba_fetch_source must not require task_id');
  assert.ok(!readTextTool.parameters.task_id?.required, 'bba_read_page_text must not require task_id');
  const directSrc = await fetchTool.execute({ url: `${base}/idor-vuln` }, {});
  assert.equal(directSrc.state, 'fetched');
  assert.ok(directSrc.excerpt.includes('ord_B'));
  const directText = await readTextTool.execute({ url: `${base}/idor-vuln` }, {});
  assert.equal(directText.state, 'read');
  assert.ok(directText.text.includes('ord_B'));
});
