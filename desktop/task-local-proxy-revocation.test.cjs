'use strict';

// Revocation semantics for the task-local proxy.
//
// Measured 2026-11-09: `desktop/main.cjs` 'stop' (around :3072-3090) aborts the
// controller, stops and hides the Chromium view, disarms interception and
// cancels the durable task -- but it never closes or revokes the task proxy.
// The proxy is only closed on task switch (:1155), failed startup (:1689) and
// window teardown (:1830). So after Stop, a request that still reaches the proxy
// is forwarded: measured upstream hits 1 -> 2 across a simulated stop.
//
// That matters because "cancelled" is a promise about the network, not only
// about the UI. These tests pin the intended contract:
//
//   revoke()  -> every later request is refused, and in-flight ones are cut
//
// The proxy must not rely on the caller remembering to close it.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const { TaskLocalProxy } = require('./task-local-proxy.cjs');
const { buildPassiveWebScope } = require('./authorized-web-scope.cjs');

function listen(server) {
  return new Promise(resolve => server.listen(0, '127.0.0.1', () => resolve(server.address().port)));
}

function closeServer(server) {
  return new Promise(resolve => server.close(resolve));
}

function scopedFixture(origin) {
  return buildPassiveWebScope({
    targetUrl: `${origin}/`,
    authorizationReference: 'LOCAL-REVOCATION',
    dnsPins: ['127.0.0.1'],
    allowPrivateNetwork: true,
    excludedPaths: ['/private'],
  });
}

function get(proxy, origin, path) {
  const port = proxy.getSnapshot().local_port;
  return new Promise(resolve => {
    const request = http.request(
      { host: '127.0.0.1', port, path: origin + path, method: 'GET', headers: { host: new URL(origin).host } },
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

test('after revoke, a new request is refused instead of forwarded', async t => {
  let hits = 0;
  const upstream = http.createServer((_request, response) => { hits++; response.end('upstream-ok'); });
  const upstreamPort = await listen(upstream);
  t.after(() => closeServer(upstream));
  const origin = `http://fixture.test:${upstreamPort}`;

  const proxy = new TaskLocalProxy(origin, { scopeContract: scopedFixture(origin) });
  await proxy.start();
  t.after(() => proxy.close());

  assert.equal((await get(proxy, origin, '/ok')).status, 200);
  assert.equal(hits, 1);

  await proxy.revoke('task_cancelled');
  assert.equal(proxy.getSnapshot().revoked, true);
  assert.equal(proxy.getSnapshot().revoked_reason, 'task_cancelled');

  const after = await get(proxy, origin, '/ok');
  assert.equal(after.status, 403, 'a revoked proxy must refuse, not forward');
  assert.equal(hits, 1, 'the upstream must not be contacted after revoke');
});

test('revoke cuts an in-flight request instead of letting it complete', async t => {
  // The upstream holds the response open until we release it, so the request is
  // genuinely in flight when revoke() runs.
  let release;
  const held = new Promise(resolve => { release = resolve; });
  let upstreamStarted;
  const started = new Promise(resolve => { upstreamStarted = resolve; });
  const upstream = http.createServer(async (_request, response) => {
    upstreamStarted();
    await held;
    response.end('late-body');
  });
  const upstreamPort = await listen(upstream);
  t.after(async () => { release(); await closeServer(upstream); });
  const origin = `http://fixture.test:${upstreamPort}`;

  const proxy = new TaskLocalProxy(origin, { scopeContract: scopedFixture(origin) });
  await proxy.start();
  t.after(() => proxy.close());

  const pending = get(proxy, origin, '/slow');
  await started;
  await proxy.revoke('task_cancelled');
  release();

  const result = await pending;
  assert.notEqual(result.status, 200, 'an in-flight request must not complete normally after revoke');
  assert.notEqual(result.body, 'late-body');
});

test('revoke is idempotent and records the first reason', async t => {
  const upstream = http.createServer((_request, response) => response.end('ok'));
  const upstreamPort = await listen(upstream);
  t.after(() => closeServer(upstream));
  const origin = `http://fixture.test:${upstreamPort}`;

  const proxy = new TaskLocalProxy(origin, { scopeContract: scopedFixture(origin) });
  await proxy.start();
  t.after(() => proxy.close());

  await proxy.revoke('task_cancelled');
  await proxy.revoke('something_else');
  assert.equal(proxy.getSnapshot().revoked_reason, 'task_cancelled');
});

test('revoke requires a reason so the refusal is explainable', async t => {
  const upstream = http.createServer((_request, response) => response.end('ok'));
  const upstreamPort = await listen(upstream);
  t.after(() => closeServer(upstream));
  const origin = `http://fixture.test:${upstreamPort}`;

  const proxy = new TaskLocalProxy(origin, { scopeContract: scopedFixture(origin) });
  await proxy.start();
  t.after(() => proxy.close());

  await assert.rejects(() => proxy.revoke(), /revocation_reason_required/);
  assert.equal(proxy.getSnapshot().revoked, false);
});

test('a revoked proxy cannot be un-revoked by another request', async t => {
  const upstream = http.createServer((_request, response) => response.end('ok'));
  const upstreamPort = await listen(upstream);
  t.after(() => closeServer(upstream));
  const origin = `http://fixture.test:${upstreamPort}`;

  const proxy = new TaskLocalProxy(origin, { scopeContract: scopedFixture(origin) });
  await proxy.start();
  t.after(() => proxy.close());

  await proxy.revoke('task_cancelled');
  for (let attempt = 0; attempt < 3; attempt++) {
    assert.equal((await get(proxy, origin, '/ok')).status, 403);
  }
  assert.equal(proxy.getSnapshot().revoked, true);
});
