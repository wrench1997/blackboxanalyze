'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { buildPassiveWebScope } = require('../desktop/authorized-web-scope.cjs');
const { createScopedHttpPolicy } = require('./scoped-http-policy.cjs');

test('HTTP fixture policy holds concurrency slots and bounds same-origin redirects', async () => {
  const origin = 'http://fixture.test:8080';
  const scope = buildPassiveWebScope({ targetUrl: origin, authorizationReference: 'LOCAL-FIXTURE-ONLY',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true });
  scope.max_concurrency = 1; scope.max_redirects = 1; scope.excluded_path_prefixes = ['/private'];
  const policy = createScopedHttpPolicy(scope, origin);
  const request = { method: 'GET', headers: {} };
  assert.equal(await policy.begin(request, new URL(`${origin}/ok`)), true);
  assert.equal(await policy.begin(request, new URL(`${origin}/ok`)), false);
  assert.equal(policy.redirect('/private', origin), false);
  assert.equal(policy.redirect('http://other.test/', origin), false);
  assert.equal(policy.redirect('/ok', origin), true);
  assert.equal(policy.redirect('/ok', origin), false);
  policy.release();
  assert.equal(await policy.begin(request, new URL(`${origin}/ok`)), true);
  assert.deepEqual(policy.snapshot(), { used: 2, active: 1, redirects: 1 });
});

test('scoped fixture policy refuses an HTTPS target and an unrelated scope', () => {
  const scope = buildPassiveWebScope({ targetUrl: 'http://fixture.test:8080', authorizationReference: 'LOCAL-FIXTURE-ONLY',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true });
  assert.throws(() => createScopedHttpPolicy(scope, 'https://fixture.test:8080'), /container_scope_origin_invalid/);
  assert.throws(() => createScopedHttpPolicy(scope, 'http://other.test:8080'), /container_scope_origin_invalid/);
});

test('durable reservations remain authoritative after a policy restart and fail closed on bad receipts', async () => {
  const origin = 'http://fixture.test:8080';
  const scope = buildPassiveWebScope({ targetUrl: origin, authorizationReference: 'LOCAL-FIXTURE-ONLY',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true });
  scope.max_requests = 2;
  let durableUsed = 0;
  const consume = async requestId => {
    if (durableUsed === scope.max_requests) throw Error('budget_exhausted');
    durableUsed++;
    return { scope_id: scope.scope_id, request_id: requestId, scope_requests_used: durableUsed,
      scope_requests_remaining: scope.max_requests - durableUsed, duplicate: false };
  };
  const request = { method: 'GET', headers: {} }, url = new URL(origin + '/');
  const first = createScopedHttpPolicy(scope, origin, { consumeScopeRequest: consume });
  assert.equal(await first.begin(request, url), true); first.release();
  const restarted = createScopedHttpPolicy(scope, origin, { consumeScopeRequest: consume });
  assert.equal(await restarted.begin(request, url), true); restarted.release();
  assert.equal(await restarted.begin(request, url), false);
  assert.equal(durableUsed, 2);
  const invalid = createScopedHttpPolicy(scope, origin, { consumeScopeRequest: async () => ({ duplicate: true }) });
  assert.equal(await invalid.begin(request, url), false);
  assert.equal(invalid.snapshot().active, 0);
});
