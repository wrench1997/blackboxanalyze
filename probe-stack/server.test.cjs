'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');

const {
  ValidationError,
  rewriteTargetForContainer,
  validateCveIds,
  validateTags,
  validateScaPath,
  validateHeaders,
  buildNucleiArgs,
  buildHttpxArgs,
  buildNmapArgs,
  buildSqlmapArgs,
  buildHydraArgs,
  buildScaArgs,
  createProbeServer,
} = require('./server.cjs');

test('rewriteTargetForContainer rewrites loopback URLs while preserving original Host header', () => {
  const r1 = rewriteTargetForContainer('http://127.0.0.1:8900/api/health?a=1', 'host.docker.internal');
  assert.equal(r1.effectiveUrl, 'http://host.docker.internal:8900/api/health?a=1');
  assert.equal(r1.originalHostHeader, '127.0.0.1:8900');
  assert.equal(r1.loopbackRewritten, true);

  const r2 = rewriteTargetForContainer('http://localhost:3000/login', 'host.docker.internal');
  assert.equal(r2.effectiveUrl, 'http://host.docker.internal:3000/login');
  assert.equal(r2.originalHostHeader, 'localhost:3000');
  assert.equal(r2.loopbackRewritten, true);

  const r3 = rewriteTargetForContainer('https://example.com:8443/app', 'host.docker.internal');
  assert.equal(r3.effectiveUrl, 'https://example.com:8443/app');
  assert.equal(r3.loopbackRewritten, false);

  assert.throws(() => rewriteTargetForContainer('file:///etc/passwd'), ValidationError);
  assert.throws(() => rewriteTargetForContainer('http://user:pass@127.0.0.1:8080/'), ValidationError);
});

test('validateCveIds and validateTags reject forbidden tags and malformed values', () => {
  assert.deepEqual(validateCveIds(['cve-2021-44228', 'CVE-2021-44228']), ['CVE-2021-44228']);
  assert.throws(() => validateCveIds(['CVE-2021;id']), ValidationError);

  assert.deepEqual(validateTags(['Spring', 'nextjs']), ['spring', 'nextjs']);
  assert.throws(() => validateTags(['dos']), ValidationError);
  assert.throws(() => validateTags(['intrusive']), ValidationError);
  assert.throws(() => validateTags(['headless']), ValidationError);
  assert.throws(() => validateTags(['spring;rm -rf']), ValidationError);
});

test('validateScaPath permits supported manifests and blocks traversal or arbitrary files', () => {
  assert.equal(validateScaPath('package-lock.json'), 'package-lock.json');
  assert.equal(validateScaPath('services/auth/pom.xml'), 'services/auth/pom.xml');
  assert.throws(() => validateScaPath('../package.json'), ValidationError);
  assert.throws(() => validateScaPath('/etc/passwd'), ValidationError);
  assert.throws(() => validateScaPath('C:\\temp\\pom.xml'), ValidationError);
  assert.throws(() => validateScaPath('src/index.js'), ValidationError);
});

test('validateHeaders rejects CRLF injection', () => {
  assert.deepEqual(validateHeaders({ 'X-Test': '1' }), { 'X-Test': '1' });
  assert.throws(() => validateHeaders({ 'X-Bad': "a\r\nInjected: b" }), ValidationError);
});

test('buildNucleiArgs always enforces safety exclusions and protocol allowlist', () => {
  const args = buildNucleiArgs({
    effectiveUrl: 'http://host.docker.internal:8080/',
    originalHostHeader: '127.0.0.1:8080',
    loopbackRewritten: true,
    templatesDir: '/data/nuclei-templates',
    cveIds: ['CVE-2022-22965'],
    tags: ['spring'],
    severities: ['critical', 'high'],
  });
  const etagsIdx = args.indexOf('-etags');
  assert.notEqual(etagsIdx, -1);
  assert.equal(args[etagsIdx + 1], 'dos,fuzz,bruteforce,intrusive');
  const ptIdx = args.indexOf('-pt');
  assert.notEqual(ptIdx, -1);
  assert.equal(args[ptIdx + 1], 'http,ssl,dns');
  const idIdx = args.indexOf('-id');
  assert.notEqual(idIdx, -1);
  assert.equal(args[idIdx + 1], 'CVE-2022-22965');
  const tagsIdx = args.indexOf('-tags');
  assert.notEqual(tagsIdx, -1);
  assert.equal(tagsIdx !== -1 && args[tagsIdx + 1], 'spring');
  assert.ok(args.includes('-no-interactsh'));
  assert.ok(args.includes('Host: 127.0.0.1:8080'));

  const hArgs = buildHttpxArgs({
    effectiveUrl: 'http://host.docker.internal:8080/',
    originalHostHeader: '127.0.0.1:8080',
    loopbackRewritten: true,
  });
  assert.ok(hArgs.includes('Host: 127.0.0.1:8080'));
});

test('buildScaArgs always skips the DB update', () => {
  // Regression: without --skip-db-update trivy tries to reach mirror.gcr.io on
  // every scan. The container has no egress, so the call blocked until the 180s
  // timeout even though a 1.8 GB DB was already on disk. A scan must never
  // depend on network access, and refreshing the DB is an explicit action.
  const args = buildScaArgs({ cacheDir: '/data/trivy-cache', scanDir: '/tmp/bba-sca-abc' });
  assert.ok(args.includes('--skip-db-update'), 'scan must not attempt a DB download');
  assert.equal(args[0], 'fs');
  const cacheIdx = args.indexOf('--cache-dir');
  assert.notEqual(cacheIdx, -1);
  assert.equal(args[cacheIdx + 1], '/data/trivy-cache');
  assert.equal(args.at(-1), '/tmp/bba-sca-abc', 'scan dir must be the trailing positional arg');
  assert.equal(args.includes('--severity'), false, 'no severity filter when none requested');
});

test('buildScaArgs appends severity filter without disturbing the skip flag', () => {
  const args = buildScaArgs({
    cacheDir: '/data/trivy-cache',
    severities: ['critical', 'high'],
    scanDir: '/tmp/bba-sca-xyz',
  });
  assert.ok(args.includes('--skip-db-update'));
  const sevIdx = args.indexOf('--severity');
  assert.notEqual(sevIdx, -1);
  assert.equal(args[sevIdx + 1], 'CRITICAL,HIGH');
  assert.equal(args.at(-1), '/tmp/bba-sca-xyz');
});

test('HTTP server enforces Bearer token on POST routes while keeping /api/probe/health open', async () => {
  const server = createProbeServer({
    port: 0,
    token: 'secret-probe-token',
    rewriteLoopbackHost: 'host.docker.internal',
    templatesDir: '/tmp/nonexistent-nuclei-templates',
    trivyCacheDir: '/tmp/nonexistent-trivy-cache',
    tmpDir: require('node:os').tmpdir(),
    oobServer: '',
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address();
  const baseUrl = `http://127.0.0.1:${addr.port}`;

  try {
    const healthRes = await fetch(`${baseUrl}/api/probe/health`);
    assert.equal(healthRes.status, 200);
    const healthJson = await healthRes.json();
    assert.equal(healthJson.ok, true);
    assert.equal(healthJson.auth_required, true);

    const unauthPost = await fetch(`${baseUrl}/api/probe/cve-verify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target_url: 'http://127.0.0.1:8900', tags: ['spring'] }),
    });
    assert.equal(unauthPost.status, 401);

    const authPost = await fetch(`${baseUrl}/api/probe/cve-verify`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer secret-probe-token',
      },
      body: JSON.stringify({ target_url: 'http://127.0.0.1:8900', tags: ['spring'] }),
    });
    assert.equal(authPost.status, 200);
    const authJson = await authPost.json();
    assert.equal(authJson.verdict, 'inconclusive');
    assert.equal(authJson.reason, 'templates_not_initialized');

    const badJson = await fetch(`${baseUrl}/api/probe/sca-scan`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer secret-probe-token',
      },
      body: '{not valid json',
    });
    assert.equal(badJson.status, 400);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});

test('buildNmapArgs, buildSqlmapArgs, and buildHydraArgs enforce strict container-safe arguments', () => {
  const nmap = buildNmapArgs({
    host: '127.0.0.1',
    ports: [80, 443, 8900],
    profile: 'version',
    timing: 5,
    scripts: 'http-title',
  });
  assert.equal(nmap.effectiveHost, 'host.docker.internal');
  assert.ok(nmap.args.includes('-sT'));
  assert.ok(nmap.args.includes('-sV'));
  assert.ok(nmap.args.includes('-T4'));
  assert.ok(nmap.args.includes('http-title'));
  assert.throws(() => buildNmapArgs({ host: '127.0.0.1', ports: [80], scripts: 'exploit;id' }), ValidationError);

  const sql = buildSqlmapArgs({
    target_url: 'http://localhost:8080/items?id=1',
    parameter: 'id',
    level: 5,
    risk: 3,
    technique: 'EU',
  });
  assert.equal(sql.effectiveUrl, 'http://host.docker.internal:8080/items?id=1');
  assert.ok(sql.args.includes('--level=3'));
  assert.ok(sql.args.includes('--risk=2'));
  assert.ok(sql.args.includes('--technique=EU'));
  assert.ok(sql.args.includes('Host: localhost:8080'));
  assert.throws(() => buildSqlmapArgs({ target_url: 'http://localhost:8080/', parameter: 'id;ls' }), ValidationError);

  const hyd = buildHydraArgs({
    host: '127.0.0.1',
    port: 22,
    service: 'ssh',
    username: 'root',
    password: '123',
    tasks: 16,
  });
  assert.ok(hyd.args.includes('-t'));
  assert.equal(hyd.args[hyd.args.indexOf('-t') + 1], '4');
  assert.ok(hyd.args.includes('ssh://host.docker.internal'));
  assert.throws(() => buildHydraArgs({ host: '127.0.0.1', port: 22, service: 'evilsvc', username: 'a', password: 'b' }), ValidationError);
});
