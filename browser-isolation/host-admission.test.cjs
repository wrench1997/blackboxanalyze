'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { IsolatedBrowserHost, guardedFixtureNavigationBudget } = require('./host.cjs');
const { buildPassiveWebScope } = require('../desktop/authorized-web-scope.cjs');

test('a cancelled task cannot use a navigation receipt returned after cancellation', async () => {
  const scope = buildPassiveWebScope({ targetUrl: 'http://bba-target:8080/', authorizationReference: 'LOCAL-FIXTURE', dnsPins: ['172.18.0.2'], allowPrivateNetwork: true });
  const task = { id: '11111111-1111-4111-8111-111111111111', status: 'created', lane_mode: 'website_only', target_origin: 'http://bba-target:8080', config: { scope_contract: scope } };
  const guard = { healthy: true }; let release, signal;
  const entered = new Promise(resolve => { signal = resolve; });
  const held = new Promise(resolve => { release = resolve; });
  const consume = guardedFixtureNavigationBudget({ scope, currentGuard: () => guard, binding: { taskId: task.id, readTask: async () => task,
    consume: async () => { signal(); await held; return { fixture: true }; } } });
  const pending = consume('request'); await entered; task.status = 'cancelled'; release();
  await assert.rejects(pending, /fixture_navigation_task_changed/);
});

test('a denied open does not start a browser or create container resources', async () => {
  const host = new IsolatedBrowserHost({ attestation: null });
  let starts = 0;
  host.start = async () => { starts++; throw Error('unexpected_start'); };
  await assert.rejects(host.open('https://example.test/'), /external_browser_automation_requires_network_isolation/);
  assert.equal(starts, 0);
  assert.deepEqual(host.created, []);
});

test('experimental fixture scope refuses non-fixture targets before creating resources', async () => {
  const host = new IsolatedBrowserHost({ fixtureScopedHttp: true });
  await assert.rejects(host.start({ url: 'http://other.test:8080/' }), /fixture_scope_requires_local_fixture/);
  assert.deepEqual(host.created, []);
});

test('fixture live observer requires scoped task-backed budget setup', () => {
  assert.throws(() => new IsolatedBrowserHost({ fixtureLiveObserver: true }), /fixture_observer_configuration_invalid/);
  assert.throws(() => new IsolatedBrowserHost({ fixtureScopedHttp: true, fixtureLiveObserver: true }), /fixture_observer_configuration_invalid/);
});

test('ambient TLS override cannot disable browser certificate checks', () => {
  const previous = process.env.BBA_ISOLATION_IGNORE_CERT_ERRORS;
  try {
    process.env.BBA_ISOLATION_IGNORE_CERT_ERRORS = '1';
    assert.equal(new IsolatedBrowserHost().ignoreCertificateErrors, false);
    assert.equal(new IsolatedBrowserHost({ ignoreCertificateErrors: 'true' }).ignoreCertificateErrors, false);
    assert.equal(new IsolatedBrowserHost({ ignoreCertificateErrors: true }).ignoreCertificateErrors, true);
  } finally {
    if (previous === undefined) delete process.env.BBA_ISOLATION_IGNORE_CERT_ERRORS;
    else process.env.BBA_ISOLATION_IGNORE_CERT_ERRORS = previous;
  }
});

test('unverifiable Docker cleanup retains ownership and prevents a restart', async () => {
  const host = new IsolatedBrowserHost();
  host.created = [{ type: 'container', name: host.names.browser }];
  const previous = process.env.PATH;
  try {
    process.env.PATH = '';
    await assert.rejects(host.close(), /browser_host_cleanup_unverified/);
    assert.deepEqual(host.created, [{ type: 'container', name: host.names.browser }]);
    await assert.rejects(host.start(), /browser_host_cleanup_required/);
  } finally { process.env.PATH = previous; }
});
