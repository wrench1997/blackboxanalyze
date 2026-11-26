'use strict';

// One policy, two execution points.
//
// desktop/task-local-proxy.cjs (desktop execution point) and
// browser-isolation/scoped-http-policy.cjs (container admission point) used to
// carry two hand-written copies of the same passive-scope rules. These tests
// pin that both now delegate to desktop/scoped-request-decision.cjs and that
// they agree request by request.
//
// Origin is out of scope here on purpose: each caller pins origin while parsing
// the target, and that stays where it is.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const { decideScopedRequest } = require('./scoped-request-decision.cjs');
const { buildPassiveWebScope } = require('./authorized-web-scope.cjs');
const { TaskLocalProxy } = require('./task-local-proxy.cjs');
const { createScopedHttpPolicy } = require('../browser-isolation/scoped-http-policy.cjs');

const ORIGIN = 'http://fixture.test:18761';
const PIN = ['127.0.0.1'];

function scope(overrides = {}) {
  return buildPassiveWebScope({
    targetUrl: `${ORIGIN}/`,
    authorizationReference: 'LOCAL-SHARED-DECISION',
    dnsPins: PIN,
    allowPrivateNetwork: true,
    excludedPaths: ['/private'],
    ...overrides,
  });
}

// (method, path, headers, expected allowed, note)
const MATRIX = [
  ['GET', '/ok', {}, true, 'plain GET'],
  ['HEAD', '/ok', {}, true, 'HEAD'],
  ['OPTIONS', '/ok', {}, true, 'OPTIONS'],
  ['POST', '/ok', {}, false, 'POST without body'],
  ['PUT', '/ok', {}, false, 'PUT'],
  ['DELETE', '/ok', {}, false, 'DELETE'],
  ['GET', '/ok', { 'content-length': '5' }, false, 'GET with body'],
  ['GET', '/ok', { 'transfer-encoding': 'chunked' }, false, 'GET chunked'],
  ['GET', '/ok', { 'content-length': '0' }, true, 'explicit zero length'],
  ['GET', '/private/x', {}, false, 'excluded path'],
  ['GET', '/%70rivate/x', {}, false, 'encoded excluded path'],
  ['GET', '/ok?session=secret', {}, false, 'sensitive query'],
  ['GET', '/ok?page=2', {}, true, 'harmless query'],
];

test('the shared decision covers both verdicts and every rule axis', () => {
  const contract = scope();
  const verdicts = new Set();
  for (const [method, path, headers, expected, note] of MATRIX) {
    const decision = decideScopedRequest({
      contract,
      method,
      headers,
      url: new URL(ORIGIN + path),
      requestsSent: 0,
      activeRequests: 0,
    });
    assert.equal(decision.allowed, expected, `${note}: ${decision.reason}`);
    verdicts.add(decision.allowed);
  }
  assert.deepEqual([...verdicts].sort(), [false, true]);
});

test('the shared decision enforces the request and concurrency budgets', () => {
  const contract = scope();
  const base = { contract, method: 'GET', headers: {}, url: new URL(`${ORIGIN}/ok`) };

  assert.equal(decideScopedRequest({ ...base, requestsSent: contract.max_requests - 1, activeRequests: 0 }).allowed, true);
  const exhausted = decideScopedRequest({ ...base, requestsSent: contract.max_requests, activeRequests: 0 });
  assert.equal(exhausted.allowed, false);
  assert.equal(exhausted.reason, 'request_budget_exhausted');

  assert.equal(decideScopedRequest({ ...base, requestsSent: 0, activeRequests: contract.max_concurrency - 1 }).allowed, true);
  const saturated = decideScopedRequest({ ...base, requestsSent: 0, activeRequests: contract.max_concurrency });
  assert.equal(saturated.allowed, false);
  assert.equal(saturated.reason, 'concurrency_budget_exhausted');
});

test('the shared decision refuses to run without a contract or budget state', () => {
  const contract = scope();
  const url = new URL(`${ORIGIN}/ok`);
  assert.throws(() => decideScopedRequest({ contract: null, method: 'GET', headers: {}, url, requestsSent: 0, activeRequests: 0 }),
    /requires_contract/);
  assert.throws(() => decideScopedRequest({ contract, method: 'GET', headers: {}, url, requestsSent: -1, activeRequests: 0 }),
    /requires_budget_state/);
  assert.throws(() => decideScopedRequest({ contract, method: 'GET', headers: {}, url, requestsSent: 0, activeRequests: -1 }),
    /requires_concurrency_state/);
  assert.throws(() => decideScopedRequest({ contract, method: 'GET', headers: {}, url: null, requestsSent: 0, activeRequests: 0 }),
    /requires_url/);
});

test('proxy and container policy agree on every matrix row', async () => {
  const contract = scope();
  const disagreements = [];

  for (const [method, path, headers, expected, note] of MATRIX) {
    const direct = decideScopedRequest({
      contract, method, headers, url: new URL(ORIGIN + path), requestsSent: 0, activeRequests: 0,
    });

    // Container policy: fresh instance per row so budgets never carry over.
    const policy = createScopedHttpPolicy(contract, `${ORIGIN}/`);
    const viaPolicy = await policy.begin({ method, headers }, new URL(ORIGIN + path));

    if (direct.allowed !== viaPolicy) {
      disagreements.push(`${note}: shared=${direct.allowed} policy=${viaPolicy}`);
    }
    if (direct.allowed !== expected) {
      disagreements.push(`${note}: shared=${direct.allowed} expected=${expected}`);
    }
  }
  assert.deepEqual(disagreements, []);
});

test('both execution points delegate to the shared decision instead of re-implementing it', () => {
  const fs = require('node:fs');
  const path = require('node:path');
  const callers = [
    path.join(__dirname, 'task-local-proxy.cjs'),
    path.join(__dirname, '..', 'browser-isolation', 'scoped-http-policy.cjs'),
  ];
  const problems = [];
  for (const file of callers) {
    const source = fs.readFileSync(file, 'utf8');
    const name = path.basename(file);
    if (!/require\(['"][^'"]*scoped-request-decision\.cjs['"]\)/.test(source))
      problems.push(`${name}: does not require scoped-request-decision.cjs`);
    if (!/decideScopedRequest\s*\(/.test(source))
      problems.push(`${name}: does not call decideScopedRequest`);
    // A local copy of the passive method list means the rules were duplicated again.
    if (/\[\s*'GET'\s*,\s*'HEAD'\s*,\s*'OPTIONS'\s*\]/.test(source))
      problems.push(`${name}: still hard-codes the passive method list`);
  }
  assert.deepEqual(problems, []);
});

test('proxy and shared decision agree on every matrix row', async t => {
  const contract = scope();
  const upstream = http.createServer((_request, response) => response.end('upstream-ok'));
  await new Promise(resolve => upstream.listen(0, '127.0.0.1', resolve));
  const upstreamPort = upstream.address().port;
  const origin = `http://fixture.test:${upstreamPort}`;
  const liveContract = buildPassiveWebScope({
    targetUrl: `${origin}/`,
    authorizationReference: 'LOCAL-SHARED-DECISION',
    dnsPins: PIN,
    allowPrivateNetwork: true,
    excludedPaths: ['/private'],
  });

  const proxy = new TaskLocalProxy(origin, { scopeContract: liveContract });
  await proxy.start();
  t.after(async () => { await proxy.close(); await new Promise(resolve => upstream.close(resolve)); });

  const port = proxy.getSnapshot().local_port;
  const request = (method, path, headers) => new Promise(resolve => {
    const req = http.request({
      host: '127.0.0.1', port, path: origin + path, method,
      headers: { host: `fixture.test:${upstreamPort}`, ...headers },
    }, response => {
      let body = '';
      response.on('data', chunk => { body += chunk; });
      response.on('end', () => resolve({ status: response.statusCode, body }));
    });
    req.on('error', error => resolve({ status: 'ERR', body: error.message }));
    req.end();
  });

  const disagreements = [];
  for (const [method, path, headers, expected, note] of MATRIX) {
    const direct = decideScopedRequest({
      contract: liveContract, method, headers,
      url: new URL(origin + path), requestsSent: 0, activeRequests: 0,
    });
    const result = await request(method, path, headers);
    const viaProxy = result.status === 200;
    if (direct.allowed !== viaProxy) {
      disagreements.push(`${note}: shared=${direct.allowed} proxy_status=${result.status}`);
    }
    if (viaProxy !== expected) {
      disagreements.push(`${note}: proxy=${viaProxy} expected=${expected}`);
    }
  }
  assert.deepEqual(disagreements, []);
});
