'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');

const managedPolicy = require('./managed-policy.cjs');
const { createManagedControlServer } = require('./managed-control-server.cjs');

test('managed-policy probe_node, suppression matching, and SFT/DPO formatting work consistently', () => {
  const pn = managedPolicy.normalizeProbeNodePolicy({
    enabled: true,
    shared_oob_domain: 'oob.internal.test',
    allow_oob: true,
    nodes: [
      { id: 'n2', name: 'DMZ Probe', url: 'http://10.0.0.20:8910/', tags: ['php', 'ext'], priority: 20 },
      { id: 'n1', name: 'Java Probe', url: 'http://10.0.0.10:8910/', token: 'tok-1', tags: ['java', 'spring'], priority: 10 },
    ],
  });
  assert.equal(pn.nodes.length, 2);
  assert.equal(pn.nodes[0].id, 'n1');

  const selDefault = managedPolicy.selectProbeNode(pn);
  assert.equal(selDefault.url, 'http://10.0.0.10:8910');
  assert.equal(selDefault.token, 'tok-1');
  assert.equal(selDefault.shared_oob_domain, 'oob.internal.test');

  const selPhp = managedPolicy.selectProbeNode(pn, 'php');
  assert.equal(selPhp.url, 'http://10.0.0.20:8910');

  const hit = managedPolicy.matchSuppressionRule(
    { cwe: 'CWE-94', file: 'scripts/dev/gen.js', title: 'Codegen eval' },
    [{ id: 'r1', cwe: 'CWE-94', file_glob: 'scripts/dev/**', reason: 'Dev tool only' }],
  );
  assert.ok(hit);
  assert.equal(hit.id, 'r1');

  const dpo = managedPolicy.formatFlywheelExport([
    {
      id: 'fp1',
      verdict: 'fp',
      language: 'python',
      static_finding: { title: 'Fake SQLi', cwe: 'CWE-89', file: 'dao.py', line: 9, code_snippet: 'cur.execute("SELECT 1")' },
      review_note: 'No tainted input',
    },
  ], 'dpo');
  assert.equal(dpo.count, 1);
  const row = JSON.parse(dpo.jsonl.trim());
  assert.equal(JSON.parse(row.chosen[0].content).vulnerable, false);
  assert.equal(JSON.parse(row.rejected[0].content).vulnerable, true);
});

test('managed-control-server supports probe cluster policy, test-probe, tasks queue, suppressions, knowledge, and flywheel export', async () => {
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-ctrl-ent-'));
  const probeMock = http.createServer((req, res) => {
    if (req.url === '/api/probe/health' || req.url === '/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({
        ok: true,
        service: 'bba-probe-worker',
        version: '1.0.0',
        engines: {
          httpx: { available: true, version: 'v1.13.1' },
          nuclei: { available: true, yaml_count: 14655 },
          trivy: { available: true, version: '0.77.0' },
        },
      }));
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise((resolve) => probeMock.listen(0, '127.0.0.1', resolve));
  const probeAddr = probeMock.address();
  const probeUrl = `http://127.0.0.1:${probeAddr.port}`;

  const server = createManagedControlServer({
    port: 0,
    host: '127.0.0.1',
    dataDir,
    initialAdminPassword: 'AdminTestPass#2026',
  });
  const info = await server.start();
  const baseUrl = `http://127.0.0.1:${info.port}`;

  async function reqJson(method, pathname, { token, body } = {}) {
    const res = await fetch(`${baseUrl}${pathname}`, {
      method,
      headers: {
        ...(body ? { 'Content-Type': 'application/json' } : {}),
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: body ? JSON.stringify(body) : undefined,
    });
    const text = await res.text();
    let json = null;
    try { json = JSON.parse(text); } catch {}
    return { status: res.status, headers: res.headers, text, json };
  }

  try {
    // 1. Admin login
    const adminLogin = await reqJson('POST', '/api/auth/login', {
      body: { username: 'admin', password: 'AdminTestPass#2026', scope: 'admin', device_id: 'admin-ui-1' },
    });
    assert.equal(adminLogin.status, 200);
    const adminToken = adminLogin.json.token;

    // 2. Configure probe_node policy & test probe health
    const polUpdate = await reqJson('PUT', '/api/admin/policy', {
      token: adminToken,
      body: {
        probe_node: {
          enabled: true,
          default_url: probeUrl,
          default_token: 'probe-secret-1',
          shared_oob_domain: 'oob.corp.local',
          allow_oob: true,
          nodes: [{ id: 'lan-1', name: 'Office LAN Probe', url: probeUrl, token: 'probe-secret-1', tags: ['java'], priority: 10 }],
        },
      },
    });
    assert.equal(polUpdate.status, 200);
    assert.equal(polUpdate.json.policy.probe_node.enabled, true);

    const probeTest = await reqJson('POST', '/api/admin/policy/test-probe', {
      token: adminToken,
      body: { probe_url: probeUrl },
    });
    assert.equal(probeTest.status, 200);
    assert.equal(probeTest.json.ok, true);
    assert.equal(probeTest.json.engines.nuclei.yaml_count, 14655);

    // 3. Create analyst account & login client
    const userCreate = await reqJson('POST', '/api/admin/users', {
      token: adminToken,
      body: { username: 'analyst1', display_name: 'Auditor 1', password: 'UserPass#123' },
    });
    assert.equal(userCreate.status, 201);

    const clientLogin = await reqJson('POST', '/api/auth/login', {
      body: { username: 'analyst1', password: 'UserPass#123', scope: 'client', device_id: 'dev-a1', device_name: 'Workstation-A' },
    });
    assert.equal(clientLogin.status, 200);
    const clientToken = clientLogin.json.token;
    assert.equal(clientLogin.json.policy.probe_node.enabled, true);
    assert.equal(clientLogin.json.policy.probe_node.shared_oob_domain, 'oob.corp.local');

    // 4. Task Queue: admin create -> client list -> claim -> report
    const tCreate = await reqJson('POST', '/api/admin/tasks', {
      token: adminToken,
      body: { title: 'Order API Audit', target_url: 'https://orders.corp.local/', authorization_reference: 'AUTH-99', assigned_to: 'analyst1' },
    });
    assert.equal(tCreate.status, 201);
    assert.equal(tCreate.json.ok, true);
    const taskId = tCreate.json.task.id;

    const cTasks = await reqJson('GET', '/api/client/tasks', { token: clientToken });
    assert.equal(cTasks.json.tasks.length, 1);
    assert.equal(cTasks.json.tasks[0].id, taskId);

    const cClaim = await reqJson('POST', `/api/client/tasks/${encodeURIComponent(taskId)}/claim`, {
      token: clientToken,
      body: {},
    });
    assert.equal(cClaim.json.task.status, 'in_progress');

    const cReport = await reqJson('POST', `/api/client/tasks/${encodeURIComponent(taskId)}/report`, {
      token: clientToken,
      body: { status: 'completed', findings_count: 3, confirmed_count: 1, summary: 'Verified 1 high IDOR' },
    });
    assert.equal(cReport.json.task.status, 'completed');
    assert.equal(cReport.json.task.confirmed_count, 1);

    // 5. Suppressions & Knowledge Base -> client /api/client/team-intel
    const sAdd = await reqJson('POST', '/api/admin/suppressions', {
      token: adminToken,
      body: { name: 'Ignore test fixtures', cwe: 'CWE-79', file_glob: 'fixtures/**', reason: 'Test HTML fixtures only' },
    });
    assert.equal(sAdd.status, 200);

    const kAdd = await reqJson('POST', '/api/admin/knowledge', {
      token: adminToken,
      body: { title: 'Gateway SpEL Injection', cve: 'CVE-2022-22947', component: 'spring-cloud-gateway', verify_hint: 'Check actuator gateway routes' },
    });
    assert.equal(kAdd.status, 200);

    const teamIntel = await reqJson('GET', '/api/client/team-intel', { token: clientToken });
    assert.equal(teamIntel.status, 200);
    assert.equal(teamIntel.json.suppressions.length, 1);
    assert.equal(teamIntel.json.knowledge.length, 1);
    assert.equal(teamIntel.json.probe_node.url, probeUrl);

    // 6. Client Flywheel ingest (with duplicate) -> Admin summary + DPO NDJSON export
    const fwIngest = await reqJson('POST', '/api/client/flywheel', {
      token: clientToken,
      body: {
        samples: [
          { verdict: 'tp', language: 'java', static_finding: { title: 'SpEL RCE', cwe: 'CWE-94', file: 'Gateway.java', line: 15 }, review_note: 'Confirmed OOB callback' },
          { verdict: 'fp', language: 'php', static_finding: { title: 'SQLi', cwe: 'CWE-89', file: 'safe.php', line: 33 }, review_note: 'Prepared statement parameter bound' },
          { verdict: 'tp', language: 'java', static_finding: { title: 'SpEL RCE', cwe: 'CWE-94', file: 'Gateway.java', line: 15 }, review_note: 'Duplicate' },
        ],
      },
    });
    assert.equal(fwIngest.status, 200);
    assert.equal(fwIngest.json.total, 2);

    const fwSummary = await reqJson('GET', '/api/admin/flywheel', { token: adminToken });
    assert.equal(fwSummary.json.by_verdict.tp, 1);
    assert.equal(fwSummary.json.by_verdict.fp, 1);

    const fwDpo = await reqJson('GET', '/api/admin/flywheel/export?format=dpo&download=1', { token: adminToken });
    assert.equal(fwDpo.status, 200);
    assert.ok(fwDpo.headers.get('content-type').includes('application/x-ndjson'));
    const dpoLines = fwDpo.text.trim().split('\n').map(JSON.parse);
    assert.equal(dpoLines.length, 2);
  } finally {
    await server.stop();
    await new Promise((resolve) => probeMock.close(resolve));
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});
