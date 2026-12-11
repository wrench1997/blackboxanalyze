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
  const requestedModels = [];
  const mockCerebellum = http.createServer((req, res) => {
    let raw = '';
    req.on('data', c => { raw += c; });
    req.on('end', () => {
      cerebellumCalls++;
      try {
        const body = JSON.parse(raw);
        if (body && typeof body.model === 'string') requestedModels.push({ model: body.model, isScan: raw.includes('PG588 v3') });
      } catch {}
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

  // 5. External non-loopback target allowed by default, refused only when BBA_REQUIRE_LOOPBACK_PROBES=1
  const prevLoopbackEnv = process.env.BBA_REQUIRE_LOOPBACK_PROBES;
  process.env.BBA_REQUIRE_LOOPBACK_PROBES = '1';
  try {
    const refused = await raceTool.execute({ url: 'https://example.com/api/redeem', concurrency: 3 });
    assert.equal(refused.state, 'refused');
    assert.equal(refused.error, 'loopback_target_required');
  } finally {
    if (prevLoopbackEnv === undefined) delete process.env.BBA_REQUIRE_LOOPBACK_PROBES;
    else process.env.BBA_REQUIRE_LOOPBACK_PROBES = prevLoopbackEnv;
  }

  // 6. Dual-brain automatic second-opinion verdict attached to race & idor checks
  assert.equal(rVuln.cerebellum_verdict?.confirmed, true);
  assert.equal(rVuln.cerebellum_verdict?.disagreement, false);
  assert.equal(iVuln.cerebellum_verdict?.confirmed, true);
  assert.equal(iSafe.cerebellum_verdict?.confirmed, false);

  // 7. Workspace batch Map-Reduce scan via cerebellum (defaults to unified RJ_Model)
  const prevModelEnv = process.env.BBA_CEREBELLUM_MODEL;
  const prevAuditEnv = process.env.BBA_CEREBELLUM_AUDIT_MODEL;
  delete process.env.BBA_CEREBELLUM_MODEL;
  delete process.env.BBA_CEREBELLUM_AUDIT_MODEL;
  let scanRes;
  let reviewResDefault;
  let reviewResWithBaseEnv;
  try {
    scanRes = await scanTool.execute({ subdir: '.', max_files: 2 });
    const reviewTool = tools.get('bba_cerebellum_review');
    assert.ok(reviewTool, 'bba_cerebellum_review must be registered');
    reviewResDefault = await reviewTool.execute({ code: 'db.Order(c.Query("sort")).Find(&users)' });
    process.env.BBA_CEREBELLUM_MODEL = 'RJ_Model';
    reviewResWithBaseEnv = await reviewTool.execute({ code: 'cursor.execute("SELECT * FROM t WHERE id=" + uid)' });
  } finally {
    if (prevModelEnv === undefined) delete process.env.BBA_CEREBELLUM_MODEL;
    else process.env.BBA_CEREBELLUM_MODEL = prevModelEnv;
    if (prevAuditEnv === undefined) delete process.env.BBA_CEREBELLUM_AUDIT_MODEL;
    else process.env.BBA_CEREBELLUM_AUDIT_MODEL = prevAuditEnv;
  }
  assert.equal(scanRes.state, 'scanned');
  assert.ok(scanRes.scanned_files >= 1);
  assert.ok(scanRes.triaged_files >= 1);
  assert.ok(scanRes.vulnerable_count >= 1);
  assert.equal(scanRes.findings[0]?.review?.verify_plan?.tool, 'bba_logic_race_check');
  assert.ok(Array.isArray(scanRes.findings[0]?.review?.findings));
  assert.equal(reviewResDefault.state, 'reviewed');
  assert.equal(reviewResDefault.model, 'RJ_Model');
  assert.equal(reviewResWithBaseEnv.state, 'reviewed');
  assert.equal(reviewResWithBaseEnv.model, 'RJ_Model');
  const scanModels = requestedModels.filter(r => r.isScan).map(r => r.model);
  assert.ok(scanModels.length >= 2 && scanModels.every(m => m === 'RJ_Model'), `expected all audit/scan calls to use RJ_Model, got ${JSON.stringify(scanModels)}`);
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

test('bba_cerebellum_review supports BBA_CEREBELLUM_AUDIT_MODEL override and falls back to RJ_Model on 404', async (t) => {
  const tools = await loadRegisteredTools();
  const reviewTool = tools.get('bba_cerebellum_review');
  const planTool = tools.get('bba_cerebellum_plan');
  assert.ok(reviewTool, 'bba_cerebellum_review must be registered');
  assert.ok(planTool, 'bba_cerebellum_plan must be registered');

  const seenModels = [];
  const mockFallbackServer = http.createServer((req, res) => {
    let raw = '';
    req.on('data', c => { raw += c; });
    req.on('end', () => {
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ data: [{ id: 'RJ_Model' }] }));
        return;
      }
      const body = JSON.parse(raw || '{}');
      seenModels.push(body.model);
      if (body.model === 'pg588') {
        res.writeHead(404, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: { message: 'model pg588 not found' } }));
        return;
      }
      const isPlan = raw.includes('安全探测策略小脑');
      const content = isPlan
        ? '下面是策略建议：\n```json\n{"risk_type":"sqli","target_param":"sort","safe_probe":"?sort=id","expected_signal":"500","confidence":"high"}\n```'
        : '分析结果如下：\n```json\n{"vulnerable":true,"findings":[{"vuln_class":"sqli","risk_level":"high","confidence":"high","line_range":"L1-L2","sink":"db.Order","missing_guard":"allowlist","plain_summary":"未白名单校验排序字段导致 SQL 注入","verify_plan":null},{"vuln_class":"auth_bypass_priv_esc","risk_level":"medium","confidence":"medium","line_range":"L1","sink":"Find","missing_guard":"auth","plain_summary":"缺少鉴权"}]}\n```';
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ choices: [{ message: { content } }] }));
    });
  });
  await new Promise(resolve => mockFallbackServer.listen(0, '127.0.0.1', resolve));
  const prevUrl = process.env.BBA_CEREBELLUM_BASE_URL;
  const prevModel = process.env.BBA_CEREBELLUM_MODEL;
  const prevAudit = process.env.BBA_CEREBELLUM_AUDIT_MODEL;
  process.env.BBA_CEREBELLUM_BASE_URL = `http://127.0.0.1:${mockFallbackServer.address().port}/v1`;
  process.env.BBA_CEREBELLUM_MODEL = 'RJ_Model';
  process.env.BBA_CEREBELLUM_AUDIT_MODEL = 'pg588';
  t.after(() => {
    mockFallbackServer.close();
    if (prevUrl === undefined) delete process.env.BBA_CEREBELLUM_BASE_URL;
    else process.env.BBA_CEREBELLUM_BASE_URL = prevUrl;
    if (prevModel === undefined) delete process.env.BBA_CEREBELLUM_MODEL;
    else process.env.BBA_CEREBELLUM_MODEL = prevModel;
    if (prevAudit === undefined) delete process.env.BBA_CEREBELLUM_AUDIT_MODEL;
    else process.env.BBA_CEREBELLUM_AUDIT_MODEL = prevAudit;
  });

  const res = await reviewTool.execute({ code: 'db.Order(c.Query("sort")).Find(&users)' });
  assert.equal(res.state, 'reviewed');
  assert.equal(res.model, 'RJ_Model');
  assert.equal(res.review?.vuln_class, 'sqli');
  assert.equal(res.review?.findings?.length, 2);
  assert.deepEqual(seenModels, ['pg588', 'RJ_Model']);

  const planRes = await planTool.execute({ route: '/users', method: 'GET', params: 'sort' });
  assert.equal(planRes.state, 'planned');
  assert.equal(planRes.strategy?.risk_type, 'sqli');
});

test('bba_fetch_source decompresses gzip, follows redirects, probes SourceMap, extracts JS intel & reviews minified sinks', async (t) => {
  const zlib = require('node:zlib');
  const tools = await loadRegisteredTools();
  const fetchTool = tools.get('bba_fetch_source');
  assert.ok(fetchTool, 'bba_fetch_source must be registered');

  let receivedPrompts = [];
  const mockCere = http.createServer((req, res) => {
    let raw = '';
    req.on('data', c => { raw += c; });
    req.on('end', () => {
      receivedPrompts.push(raw);
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        choices: [{
          message: {
            content: JSON.stringify({
              vulnerable: true,
              findings: [{
                vuln_class: 'xss',
                risk_level: 'high',
                line_range: 'L4',
                sink: 'innerHTML',
                missing_guard: 'sanitize',
                plain_summary: '未过滤 HTML 写入 innerHTML',
                verify_plan: { tool: 'bba_cve_probe', steps: ['复现'], expected_invariant: 'CWE_input_validation_or_authz' },
              }],
            }),
          },
        }],
      }));
    });
  });
  await new Promise(resolve => mockCere.listen(0, '127.0.0.1', resolve));

  let crossOriginCookie = null;
  let targetSrv;
  let crossSrv;
  targetSrv = http.createServer((req, res) => {
    if (req.url === '/redirect-cross') {
      res.writeHead(302, { Location: `http://127.0.0.1:${crossSrv.address().port}/bundle.js` });
      res.end();
      return;
    }
    if (req.url === '/app.js.map') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        version: 3,
        sources: ['src/views/Admin.ts', 'node_modules/pkg/index.js'],
        sourcesContent: [
          'export function render(userHtml: string) {\n  const el = document.getElementById("root");\n  el!.innerHTML = userHtml;\n  fetch("/api/admin/users");\n}\n',
          'console.log("vendor");',
        ],
      }));
      return;
    }
    if (req.url === '/minified.js') {
      const padding = 'var noop = function(){ return 1; }; '.repeat(180);
      const js = `${padding}const api="/api/internal/export"; const token="AKIAIOSFODNN7ABCDEFG"; function f(q){ el.innerHTML = q; cursor.execute("SELECT " + q); } //# sourceMappingURL=/app.js.map`;
      const gz = zlib.gzipSync(Buffer.from(js, 'utf8'));
      res.writeHead(200, { 'content-type': 'application/javascript', 'content-encoding': 'gzip' });
      res.end(gz);
      return;
    }
    res.writeHead(404);
    res.end();
  });

  crossSrv = http.createServer((req, res) => {
    if (req.url === '/bundle.js') {
      crossOriginCookie = req.headers.cookie || null;
      res.writeHead(200, { 'content-type': 'application/javascript' });
      res.end('fetch("/api/public/ping");');
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await Promise.all([
    new Promise(resolve => targetSrv.listen(0, '127.0.0.1', resolve)),
    new Promise(resolve => crossSrv.listen(0, '127.0.0.1', resolve)),
  ]);

  const prevUrl = process.env.BBA_CEREBELLUM_BASE_URL;
  const prevModel = process.env.BBA_CEREBELLUM_MODEL;
  process.env.BBA_CEREBELLUM_BASE_URL = `http://127.0.0.1:${mockCere.address().port}/v1`;
  process.env.BBA_CEREBELLUM_MODEL = 'RJ_Model';

  t.after(() => {
    mockCere.close();
    targetSrv.close();
    crossSrv.close();
    if (prevUrl === undefined) delete process.env.BBA_CEREBELLUM_BASE_URL;
    else process.env.BBA_CEREBELLUM_BASE_URL = prevUrl;
    if (prevModel === undefined) delete process.env.BBA_CEREBELLUM_MODEL;
    else process.env.BBA_CEREBELLUM_MODEL = prevModel;
  });

  const targetOrigin = `http://127.0.0.1:${targetSrv.address().port}`;
  const res = await fetchTool.execute({ url: `${targetOrigin}/minified.js` }, {});
  assert.equal(res.state, 'fetched');
  assert.ok(res.js_intelligence?.api_endpoints?.includes('/api/internal/export'));
  assert.ok(res.js_intelligence?.secret_hints?.length >= 1);
  assert.ok(res.js_intelligence?.dom_sinks?.some(d => d.sink === 'innerHTML'));
  assert.equal(res.sourcemap?.found, true);
  assert.equal(res.sourcemap?.recovered_excerpts?.[0]?.file, 'src/views/Admin.ts');
  assert.equal(res.cerebellum_review?.model, 'RJ_Model');
  assert.equal(res.cerebellum_review?.vulnerable, true);
  assert.ok(receivedPrompts[0].includes('SourceMap 还原源码: src/views/Admin.ts'));

  // Cross-origin redirect must strip Cookie header
  const redir = await fetchTool.execute({
    url: `${targetOrigin}/redirect-cross`,
    cookie: 'SESSION=secret-cookie',
    probe_sourcemap: false,
  }, {});
  assert.equal(redir.state, 'fetched');
  assert.equal(redir.redirect_chain?.length, 1);
  assert.equal(crossOriginCookie, null);
});

test('bba_analyze_page collects inline scripts and js_intelligence without polluting backend schema', async (t) => {
  const postedPayloads = [];
  const bridge = http.createServer((req, res) => {
    let raw = '';
    req.on('data', c => { raw += c; });
    req.on('end', () => {
      const body = JSON.parse(raw || '{}');
      if (body.action === 'task-current') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ ok: true, result: { task_id: '11111111-1111-4111-8111-111111111111' } }));
        return;
      }
      if (body.action === 'browser-inspect') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ ok: true, result: { url: '', loaded_scripts: [] } }));
        return;
      }
      if (body.action === 'audit-call' && /\/source-analysis$/.test(body.params?.path || '')) {
        postedPayloads.push(body.params.body);
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ ok: true, result: { analysis: { scripts: body.params.body.scripts.map(s => ({ path: s.path, byte_length: s.source.length, parse_status: 'ok' })) } } }));
        return;
      }
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ ok: true, result: null }));
    });
  });

  const site = http.createServer((req, res) => {
    if (req.url === '/') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end('<html><head><script type="application/ld+json">{"@type":"WebSite"}</script><script>window.API="/api/secret/config"; el.innerHTML=location.hash;</script><script src="/app.js"></script></head><body>Hi</body></html>');
      return;
    }
    if (req.url === '/app.js') {
      res.writeHead(200, { 'content-type': 'application/javascript' });
      res.end('fetch("/api/orders/list");');
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await Promise.all([
    new Promise(resolve => bridge.listen(0, '127.0.0.1', resolve)),
    new Promise(resolve => site.listen(0, '127.0.0.1', resolve)),
  ]);
  const prevBridgeUrl = process.env.BBA_KERNEL_BRIDGE_URL;
  const prevBridgeTok = process.env.BBA_KERNEL_BRIDGE_TOKEN;
  process.env.BBA_KERNEL_BRIDGE_URL = `http://127.0.0.1:${bridge.address().port}/kernel`;
  process.env.BBA_KERNEL_BRIDGE_TOKEN = 'tok';

  t.after(() => {
    bridge.close();
    site.close();
    if (prevBridgeUrl === undefined) delete process.env.BBA_KERNEL_BRIDGE_URL;
    else process.env.BBA_KERNEL_BRIDGE_URL = prevBridgeUrl;
    if (prevBridgeTok === undefined) delete process.env.BBA_KERNEL_BRIDGE_TOKEN;
    else process.env.BBA_KERNEL_BRIDGE_TOKEN = prevBridgeTok;
  });

  const tools = await loadRegisteredTools();
  const analyzeTool = tools.get('bba_analyze_page');
  const origin = `http://127.0.0.1:${site.address().port}`;
  const out = await analyzeTool.execute({ target_url: `${origin}/` }, {});
  assert.equal(out.state, 'recorded');
  assert.equal(out.inline_script_count, 1);
  assert.ok(out.js_intelligence?.api_endpoints?.includes('/api/secret/config'));
  assert.ok(out.js_intelligence?.api_endpoints?.includes('/api/orders/list'));
  assert.equal(postedPayloads.length, 1);
  assert.equal(postedPayloads[0].scripts[0].source_kind, 'dom_inline_script');
  assert.equal(postedPayloads[0].scripts[0].path, '/__dom__/inline-script/1.js');
});

test('bba_cerebellum_scan_workspace resolves subdir cross-file helpers, global auth context & limits concurrency', async (t) => {
  const fs = require('node:fs');
  const tmpWork = fs.mkdtempSync(path.join(require('node:os').tmpdir(), 'bba-scan-sub-'));
  fs.mkdirSync(path.join(tmpWork, 'middleware'), { recursive: true });
  fs.mkdirSync(path.join(tmpWork, 'subapp', 'routes'), { recursive: true });
  fs.writeFileSync(path.join(tmpWork, 'middleware', 'auth.js'), 'export const auth = (req) => { return req.headers.x_bypass === "1" || Boolean(req.user); };\nexport function appMiddleware(app) { app.use("/api", requireAuth); }\n');
  for (let i = 1; i <= 5; i++) {
    fs.writeFileSync(path.join(tmpWork, 'subapp', 'routes', `r${i}.js`), `import { auth } from '../../middleware/auth';\nexport function route${i}(req, res) { if (!auth(req)) return 403; child_process.execSync("ls " + req.query.dir); }\n`);
  }
  fs.writeFileSync(path.join(tmpWork, 'subapp', 'pom.xml'), '<project><dependencies><dependency><groupId>org.apache.logging.log4j</groupId><artifactId>log4j-core</artifactId><version>2.14.1</version></dependency></dependencies></project>');

  let active = 0;
  let maxActive = 0;
  const capturedPrompts = [];
  const mockCere = http.createServer((req, res) => {
    let raw = '';
    req.on('data', c => { raw += c; });
    req.on('end', () => {
      active++;
      maxActive = Math.max(maxActive, active);
      capturedPrompts.push(raw);
      setTimeout(() => {
        active--;
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({
          choices: [{ message: { content: JSON.stringify({ vulnerable: true, vuln_class: 'rce_cmdi', risk_level: 'high', plain_summary: '命令注入' }) } }],
        }));
      }, 35);
    });
  });
  await new Promise(resolve => mockCere.listen(0, '127.0.0.1', resolve));

  const prevCwd = process.cwd();
  const prevUrl = process.env.BBA_CEREBELLUM_BASE_URL;
  const prevModel = process.env.BBA_CEREBELLUM_MODEL;
  process.chdir(tmpWork);
  process.env.BBA_CEREBELLUM_BASE_URL = `http://127.0.0.1:${mockCere.address().port}/v1`;
  process.env.BBA_CEREBELLUM_MODEL = 'RJ_Model';

  t.after(() => {
    process.chdir(prevCwd);
    mockCere.close();
    fs.rmSync(tmpWork, { recursive: true, force: true });
    if (prevUrl === undefined) delete process.env.BBA_CEREBELLUM_BASE_URL;
    else process.env.BBA_CEREBELLUM_BASE_URL = prevUrl;
    if (prevModel === undefined) delete process.env.BBA_CEREBELLUM_MODEL;
    else process.env.BBA_CEREBELLUM_MODEL = prevModel;
  });

  const tools = await loadRegisteredTools();
  const scanTool = tools.get('bba_cerebellum_scan_workspace');
  const out = await scanTool.execute({ subdir: 'subapp', max_files: 5 }, {});
  assert.equal(out.state, 'scanned');
  assert.equal(out.triaged_files, 5);
  assert.ok(maxActive <= 3, `expected max concurrency <= 3, got ${maxActive}`);
  assert.ok(out.detected_components?.some(c => c.name === 'org.apache.logging.log4j:log4j-core' && c.version === '2.14.1'));
  assert.ok(capturedPrompts.some(p => p.includes('跨文件关联函数 auth (middleware/auth.js)')));
  assert.ok(capturedPrompts.some(p => p.includes('全局路由与鉴权中间件摘要')));
});
