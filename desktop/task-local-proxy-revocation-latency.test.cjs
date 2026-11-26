'use strict';

// Revocation latency: how long after revoke() is an in-flight request actually cut?
//
// Both revocation latches are synchronous state flips, but the observable effect
// (the client sees its request die) happens on the event loop. Without a measured
// bound, "cancelled" is a promise with no deadline -- which is what (d) in the
// handoff document called out as unmeasured.
//
// These tests measure the real elapsed time from revoke() to the client observing
// termination, and assert a bound generous enough not to be flaky but tight
// enough to be a real promise.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const { TaskLocalProxy } = require('./task-local-proxy.cjs');
const { buildPassiveWebScope } = require('./authorized-web-scope.cjs');

// The promise the product makes: a revoked proxy cuts in-flight traffic within
// this many milliseconds. Measured locally; a real network would add transport
// time, which is why this is a local bound and not a claim about the Internet.
const REVOCATION_LATENCY_BOUND_MS = 250;

function listen(server) {
  return new Promise(resolve => server.listen(0, '127.0.0.1', () => resolve(server.address().port)));
}

function closeServer(server) {
  return new Promise(resolve => server.close(resolve));
}

function scopedFixture(origin) {
  return buildPassiveWebScope({
    targetUrl: `${origin}/`,
    authorizationReference: 'LOCAL-REVOCATION-LATENCY',
    dnsPins: ['127.0.0.1'],
    allowPrivateNetwork: true,
    excludedPaths: ['/private'],
  });
}

test('an in-flight request is cut within the stated bound after revoke', async t => {
  let release;
  const held = new Promise(resolve => { release = resolve; });
  let upstreamStarted;
  const started = new Promise(resolve => { upstreamStarted = resolve; });

  const upstream = http.createServer(async (_request, response) => {
    upstreamStarted();
    await held;
    try { response.end('late-body'); } catch { /* client already gone */ }
  });
  const upstreamPort = await listen(upstream);
  t.after(async () => { release(); await closeServer(upstream); });
  const origin = `http://fixture.test:${upstreamPort}`;

  const proxy = new TaskLocalProxy(origin, { scopeContract: scopedFixture(origin) });
  await proxy.start();
  t.after(() => proxy.close());

  const port = proxy.getSnapshot().local_port;
  const settledAt = new Promise(resolve => {
    const request = http.request(
      { host: '127.0.0.1', port, path: `${origin}/slow`, method: 'GET', headers: { host: `fixture.test:${upstreamPort}` } },
      response => {
        let body = '';
        response.on('data', chunk => { body += chunk; });
        response.on('end', () => resolve({ status: response.statusCode, body, at: Date.now() }));
        response.on('error', () => resolve({ status: 'ERR', body: '', at: Date.now() }));
      },
    );
    request.on('error', () => resolve({ status: 'ERR', body: '', at: Date.now() }));
    request.end();
  });

  await started;
  const revokedAt = Date.now();
  await proxy.revoke('task_cancelled');
  release();

  const result = await settledAt;
  const elapsed = result.at - revokedAt;

  assert.notEqual(result.status, 200, 'the in-flight request must not complete normally');
  assert.notEqual(result.body, 'late-body');
  assert.ok(
    elapsed <= REVOCATION_LATENCY_BOUND_MS,
    `in-flight request took ${elapsed}ms to be cut after revoke; bound is ${REVOCATION_LATENCY_BOUND_MS}ms`,
  );
});

test('a request arriving after revoke is refused without contacting upstream', async t => {
  let hits = 0;
  const upstream = http.createServer((_request, response) => { hits++; response.end('ok'); });
  const upstreamPort = await listen(upstream);
  t.after(() => closeServer(upstream));
  const origin = `http://fixture.test:${upstreamPort}`;

  const proxy = new TaskLocalProxy(origin, { scopeContract: scopedFixture(origin) });
  await proxy.start();
  t.after(() => proxy.close());

  await proxy.revoke('task_cancelled');

  const port = proxy.getSnapshot().local_port;
  const revokedAt = Date.now();
  const status = await new Promise(resolve => {
    const request = http.request(
      { host: '127.0.0.1', port, path: `${origin}/ok`, method: 'GET', headers: { host: `fixture.test:${upstreamPort}` } },
      response => { response.resume(); resolve(response.statusCode); },
    );
    request.on('error', () => resolve('ERR'));
    request.end();
  });
  const elapsed = Date.now() - revokedAt;

  assert.equal(status, 403);
  assert.equal(hits, 0, 'a revoked proxy must not contact upstream at all');
  assert.ok(
    elapsed <= REVOCATION_LATENCY_BOUND_MS,
    `refusal took ${elapsed}ms; bound is ${REVOCATION_LATENCY_BOUND_MS}ms`,
  );
});

test('revoke itself returns promptly', async t => {
  const upstream = http.createServer((_request, response) => response.end('ok'));
  const upstreamPort = await listen(upstream);
  t.after(() => closeServer(upstream));
  const origin = `http://fixture.test:${upstreamPort}`;

  const proxy = new TaskLocalProxy(origin, { scopeContract: scopedFixture(origin) });
  await proxy.start();
  t.after(() => proxy.close());

  const startedAt = Date.now();
  await proxy.revoke('task_cancelled');
  const elapsed = Date.now() - startedAt;

  assert.ok(
    elapsed <= REVOCATION_LATENCY_BOUND_MS,
    `revoke() took ${elapsed}ms; it must not block on network teardown (bound ${REVOCATION_LATENCY_BOUND_MS}ms)`,
  );
});
