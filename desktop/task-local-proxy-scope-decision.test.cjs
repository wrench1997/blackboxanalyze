'use strict';

// Convergence guard for the task-local proxy scope decision.
//
// The proxy has two modes today:
//   * scopeContract present  -> _beginScopedRequest enforces the saved contract
//   * scopeContract absent   -> every request is forwarded unchecked
//
// The unchecked mode is reachable: audit_tasks_api.py:518-521 lets a task be
// created without a scope_contract when the target is a supported loopback
// fixture origin, and desktop/main.cjs:422 (taskWebScope) then returns null.
// Measured 2026-11-09: with no contract, /private/secret and
// /admin/destructive/run both returned 200 straight from upstream.
//
// That is an intentional fixture escape hatch, not a bug to delete. The problem
// is that it is implicit: nothing in the code says "this proxy is unscoped on
// purpose", so a caller that forgets to pass a contract silently gets an
// unchecked proxy instead of an error.
//
// These tests pin the intended shape of the fix: an unscoped proxy must be
// requested explicitly and must report itself as unscoped.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const { TaskLocalProxy } = require('./task-local-proxy.cjs');
const { attachTaskLocalProxySession } = require('./task-local-proxy-session.cjs');

function listen(server) {
  return new Promise(resolve => server.listen(0, '127.0.0.1', () => resolve(server.address().port)));
}

function closeServer(server) {
  return new Promise(resolve => server.close(resolve));
}

function requestThroughProxy(proxy, url) {
  const port = proxy.getSnapshot().local_port;
  const target = new URL(url);
  return new Promise(resolve => {
    const request = http.request(
      {
        host: '127.0.0.1',
        port,
        path: target.href,
        method: 'GET',
        headers: { host: target.host },
      },
      response => {
        let body = '';
        response.on('data', chunk => { body += chunk; });
        response.on('end', () => resolve({ status: response.statusCode, body }));
      },
    );
    request.on('error', error => resolve({ status: 'ERR', body: error.message }));
    request.end();
  });
}

test('an unscoped proxy must be requested explicitly, not obtained by omission', async t => {
  const upstream = http.createServer((_request, response) => response.end('upstream-ok'));
  const upstreamPort = await listen(upstream);
  t.after(() => closeServer(upstream));
  const origin = `http://127.0.0.1:${upstreamPort}`;

  // Omitting the contract must fail loudly rather than silently forwarding
  // everything. This is the whole point of the convergence.
  assert.throws(
    () => new TaskLocalProxy(origin),
    /task_proxy_scope_decision_required/,
    'constructing a proxy without a scope decision must throw',
  );

  // The fixture escape hatch stays available, but only when asked for.
  const proxy = new TaskLocalProxy(origin, { unscopedFixture: true });
  await proxy.start();
  t.after(() => proxy.close());

  const snapshot = proxy.getSnapshot();
  assert.equal(snapshot.scope_mode, 'unscoped_fixture');
  assert.equal(snapshot.scope_requests_remaining, null);

  const result = await requestThroughProxy(proxy, `${origin}/private/secret`);
  assert.equal(result.status, 200);
  assert.equal(result.body, 'upstream-ok');
});

test('a scoped proxy reports its contract mode and keeps enforcing it', async t => {
  const upstream = http.createServer((_request, response) => response.end('upstream-ok'));
  const upstreamPort = await listen(upstream);
  t.after(() => closeServer(upstream));
  // A loopback IP literal cannot carry a passive scope (buildPassiveWebScope
  // rejects it), so the scoped fixture uses a hostname pinned to 127.0.0.1,
  // matching the existing task-local-proxy tests.
  const origin = `http://fixture.test:${upstreamPort}`;

  const { buildPassiveWebScope } = require('./authorized-web-scope.cjs');
  const scopeContract = buildPassiveWebScope({
    targetUrl: `${origin}/`,
    authorizationReference: 'LOCAL-CONVERGENCE',
    dnsPins: ['127.0.0.1'],
    allowPrivateNetwork: true,
    excludedPaths: ['/private'],
  });

  const proxy = new TaskLocalProxy(origin, { scopeContract });
  await proxy.start();
  t.after(() => proxy.close());

  const snapshot = proxy.getSnapshot();
  assert.equal(snapshot.scope_mode, 'production_passive');
  assert.equal(snapshot.scope_requests_remaining, scopeContract.max_requests);

  assert.equal((await requestThroughProxy(proxy, `${origin}/ok`)).status, 200);
  assert.equal((await requestThroughProxy(proxy, `${origin}/private/secret`)).status, 403);
});

test('the session helper must state whether the proxy it attaches is scoped', async t => {
  const upstream = http.createServer((_request, response) => response.end('upstream-ok'));
  const upstreamPort = await listen(upstream);
  t.after(() => closeServer(upstream));
  const origin = `http://127.0.0.1:${upstreamPort}`;

  const calls = [];
  const session = {
    setCertificateVerifyProc(callback) { calls.push(['certificate', callback]); },
    async setProxy(config) { calls.push(['proxy', config]); },
    async forceReloadProxyConfig() { calls.push(['reload']); },
  };

  // Attaching without a contract must fail: a session proxy that silently
  // forwards everything is exactly the implicit default this change removes.
  await assert.rejects(
    () => attachTaskLocalProxySession(session, origin),
    /task_proxy_scope_decision_required/,
  );

  const attached = await attachTaskLocalProxySession(session, origin, { unscopedFixture: true });
  t.after(() => attached.proxy.close());
  assert.equal(attached.proxy.getSnapshot().scope_mode, 'unscoped_fixture');
  assert.equal(attached.proxyConfigured, true);
});
