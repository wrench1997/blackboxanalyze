'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const { createIsolatedBrowserService } = require('./host-service.cjs');

function networkReport() {
  return {
    schema: 'bba-browser-container-isolation-v1', status: 'passed',
    startedAt: new Date(Date.now() - 60000).toISOString(), finishedAt: new Date().toISOString(),
    topology: { internalNetwork: 'bba-iso-net-fixture' },
    evidence: {
      browserRoutes: '172.19.0.0/16 dev eth0 proto kernel scope link src 172.19.0.4',
      proxy: { forwarded: 3, denied: 9 },
      sink: { before: { udp: 0 }, afterBrowser: { udp: 0 }, afterControl: { udp: 4 } },
    },
    checks: [
      'browser has no default route', 'browser container has no direct external HTTP egress',
      'proxy denied out-of-scope requests', 'isolated browser cannot reach the external UDP sink',
      'host control Chrome reaches the external UDP sink',
    ].map(name => ({ name, passed: true })),
  };
}
function hostReport() {
  return {
    schema: 'bba-browser-isolation-host-v1', status: 'passed',
    startedAt: new Date(Date.now() - 60000).toISOString(), finishedAt: new Date().toISOString(),
    receipts: { shot: { screenshot_bytes: 12000, screenshot_sha256: 'a'.repeat(64) } },
    checks: [
      'host opens the external-like target through the proxy', 'bounded click action returns a receipt',
      'bounded fill action returns a receipt', 'screenshot is captured and hashed',
      'browser cannot send WebRTC UDP to the egress target', 'host control Chrome reaches the egress target UDP',
    ].map(name => ({ name, passed: true })),
  };
}

function fakeHost() {
  return {
    attestation: networkReport(), workspace: fs.mkdtempSync(path.join(os.tmpdir(), 'bba-host-service-unit-')),
    started: false,
    async start() { this.started = true; },
    async act(action) {
      if (action.type === 'navigate') return { url: action.url, title: 'Fixture' };
      return { ok: true, url: 'https://example.test/', title: 'Fixture', text: '',
        trusted: { click: action.type === 'click', input: action.type === 'fill' },
        screenshot_sha256: action.type === 'screenshot' ? 'b'.repeat(64) : null,
        screenshot_bytes: action.type === 'screenshot' ? 12000 : null,
        classification: 'client_control_receipt_not_vulnerability_evidence' };
    },
    async close() { this.started = false; },
  };
}

async function call(origin, token, route, body) {
  const response = await fetch(origin + route, {
    method: body === undefined ? 'GET' : 'POST',
    headers: body === undefined ? { 'x-bba-isolation-token': token } :
      { 'x-bba-isolation-token': token, 'content-type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body), redirect: 'error',
  });
  return { status: response.status, value: await response.json() };
}

test('task-bound service uses an injected task fetcher and keeps actions out of task evidence', async () => {
  const taskId = randomUUID();
  const task = { id: taskId, target_origin: 'https://example.test', lane_mode: 'website_only', status: 'created' };
  const host = fakeHost();
  const service = createIsolatedBrowserService({
    host, fixtureAdmission: () => true, fetchTask: async id => id === taskId ? task : null,
    receiptsPath: path.join(host.workspace, 'receipts.jsonl'),
  });
  const { origin, token } = await service.start();
  try {
    assert.equal((await fetch(origin + '/status')).status, 401);
    const noToken = await fetch(origin + '/status');
    assert.equal(noToken.status, 401);

    const noHost = await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: null });
    assert.equal(noHost.status, 403);
    assert.equal(noHost.value.error, 'external_browser_automation_requires_host_attestation');
    const omittedHost = await call(origin, token, '/open', { taskId, url: 'https://example.test/' });
    assert.equal(omittedHost.value.error, 'external_browser_automation_requires_host_attestation');

    const wrongTask = await call(origin, token, '/open', { taskId: randomUUID(), url: 'https://example.test/', hostReport: hostReport() });
    assert.equal(wrongTask.status, 403);
    assert.equal(wrongTask.value.error, 'task_record_incomplete');

    const wrongOrigin = await call(origin, token, '/open', { taskId, url: 'https://other.test/', hostReport: hostReport() });
    assert.equal(wrongOrigin.status, 403);
    assert.equal(wrongOrigin.value.error, 'task_origin_mismatch');

    const localTaskId = randomUUID();
    const localService = createIsolatedBrowserService({
      host, fetchTask: async id => id === localTaskId
        ? { id: localTaskId, target_origin: 'http://127.0.0.1:19791', lane_mode: 'website_only', status: 'created' }
        : id === taskId ? task : null,
      receiptsPath: path.join(host.workspace, 'receipts-local.jsonl'),
    });
    const localStarted = await localService.start();
    try {
      const local = await call(localStarted.origin, localStarted.token, '/open',
        { taskId: localTaskId, url: 'http://127.0.0.1:19791/', hostReport: hostReport() });
      assert.equal(local.status, 403);
      assert.equal(local.value.error, 'container_browser_local_target_unsupported');
    } finally { await localService.close(); }

    const opened = await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() });
    assert.equal(opened.status, 200);
    assert.equal((await call(origin, token, '/capture-fixture', { profile: 'multi' })).value.error, 'browser_fixture_capture_unavailable');
    assert.equal(opened.value.opened, true);
    assert.equal(opened.value.task_id, taskId);
    const wrongBinding = await call(origin, token, '/open', { taskId: randomUUID(), url: 'https://example.test/', hostReport: hostReport() });
    assert.equal(wrongBinding.status, 403);
    assert.equal(wrongBinding.value.error, 'browser_already_open');
    assert.equal((await call(origin, token, '/status')).value.task_id, taskId);

    const clicked = await call(origin, token, '/act', { type: 'click', selector: '#go' });
    assert.equal(clicked.status, 200);
    assert.equal(clicked.value.trusted.click, true);
    assert.equal(clicked.value.task_id, taskId);
    assert.equal(clicked.value.classification, 'client_control_receipt_not_vulnerability_evidence');
    assert.equal(clicked.value.ledger, 'local_receipt_log_not_task_evidence');

    const filled = await call(origin, token, '/act', { type: 'fill', selector: '#name', value: 'x' });
    assert.equal(filled.value.trusted.input, true);
    const shot = await call(origin, token, '/act', { type: 'screenshot' });
    assert.equal(shot.value.screenshot_sha256, 'b'.repeat(64));
    assert.equal(shot.value.screenshot_bytes, 12000);

    const lines = fs.readFileSync(service.state.receipts, 'utf8').trim().split(/\r?\n/);
    assert.equal(lines.length, 4);
    assert.ok(lines.every(line => JSON.parse(line).classification === 'client_control_receipt_not_vulnerability_evidence'));

    const closed = await call(origin, token, '/close', {});
    assert.equal(closed.status, 200);
    assert.equal(closed.value.closed, true);
    assert.equal(host.started, false);
  } finally { await service.close(); }
});

test('concurrent open and close cannot switch or mislabel a starting browser', async () => {
  const taskId = randomUUID();
  const host = fakeHost();
  let release, entered;
  const started = new Promise(resolve => { entered = resolve; });
  host.start = async () => { entered(); await new Promise(resolve => { release = resolve; }); host.started = true; };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true, fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status: 'created' }) });
  const { origin, token } = await service.start();
  try {
    const first = call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() });
    await started;
    const second = await call(origin, token, '/open', { taskId: randomUUID(), url: 'https://example.test/', hostReport: hostReport() });
    assert.equal(second.value.error, 'browser_transition_in_progress');
    assert.equal((await call(origin, token, '/close', {})).status, 409);
    release();
    assert.equal((await first).value.task_id, taskId);
    assert.equal((await call(origin, token, '/status')).value.task_id, taskId);
    assert.equal((await call(origin, token, '/close', {})).status, 200);
  } finally { if (release) release(); await service.close(); }
});

test('failed initial navigation closes the newly started host', async () => {
  const taskId = randomUUID();
  const host = fakeHost();
  host.act = async () => { throw Error('fixture_navigation_failed'); };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true, fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status: 'created' }) });
  const { origin, token } = await service.start();
  try {
    const result = await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() });
    assert.equal(result.value.error, 'fixture_navigation_failed');
    assert.equal(host.started, false);
    assert.equal((await call(origin, token, '/status')).value.open, false);
  } finally { await service.close(); }
});

test('failed action closes the host and does not leave an open session', async () => {
  const taskId = randomUUID(), host = fakeHost();
  const original = host.act.bind(host);
  host.act = async action => { if (action.type === 'click') throw Error('fixture_action_failed'); return original(action); };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true,
    fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status: 'created' }) });
  const { origin, token } = await service.start();
  try {
    assert.equal((await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() })).status, 200);
    const result = await call(origin, token, '/act', { type: 'click', selector: '#go' });
    assert.equal(result.value.error, 'browser_action_failed_host_closed');
    assert.equal(host.started, false);
    assert.equal((await call(origin, token, '/status')).value.open, false);
    assert.equal((await call(origin, token, '/act', { type: 'click', selector: '#go' })).value.error, 'browser_not_open');
  } finally { await service.close(); }
});

test('a missing page element is reported without discarding the browser', async () => {
  const taskId = randomUUID(), host = fakeHost(), original = host.act.bind(host);
  host.act = async action => { if (action.type === 'click') throw Error('browser_action_target_not_found'); return original(action); };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true,
    fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status: 'created' }) });
  const { origin, token } = await service.start();
  try {
    assert.equal((await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() })).status, 200);
    assert.equal((await call(origin, token, '/act', { type: 'click', selector: '#missing' })).value.error, 'browser_action_target_not_found');
    assert.equal(host.started, true);
    assert.equal((await call(origin, token, '/status')).value.open, true);
  } finally { await service.close(); }
});

test('task changes during startup prevent navigation and close the host', async () => {
  const taskId = randomUUID(), host = fakeHost();
  let status = 'created', navigations = 0;
  host.start = async () => { host.started = true; status = 'cancelled'; };
  host.act = async () => { navigations++; return {}; };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true,
    fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status }) });
  const { origin, token } = await service.start();
  try {
    const result = await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() });
    assert.equal(result.value.error, 'browser_task_authorization_changed');
    assert.equal(navigations, 0); assert.equal(host.started, false);
  } finally { await service.close(); }
});

test('task cancellation during navigation closes host without an open receipt', async () => {
  const taskId = randomUUID(), host = fakeHost(); let status = 'created';
  host.act = async action => { status = 'cancelled'; return { url: action.url, title: 'Fixture' }; };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true,
    fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status }) });
  const { origin, token } = await service.start();
  try {
    const result = await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() });
    assert.equal(result.value.error, 'browser_task_authorization_changed');
    assert.equal(host.started, false);
    assert.equal((await call(origin, token, '/status')).value.open, false);
    assert.equal(fs.existsSync(service.state.receipts), false);
  } finally { await service.close(); }
});

test('task revocation or lookup failure closes an open fixture before another action', async () => {
  for (const failure of ['cancelled', 'unavailable']) {
    const taskId = randomUUID(), host = fakeHost();
    let status = 'created', actions = 0;
    const originalAct = host.act.bind(host);
    host.act = async action => { actions++; return originalAct(action); };
    const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true, fetchTask: async id => {
      if (status === 'unavailable') throw Error('unavailable');
      return { id, target_origin: 'https://example.test', lane_mode: 'website_only', status };
    } });
    const { origin, token } = await service.start();
    try {
      assert.equal((await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() })).status, 200);
      status = failure;
      assert.equal((await call(origin, token, '/act', { type: 'click', selector: '#go' })).value.error, 'browser_task_authorization_changed');
      assert.equal(actions, 1); assert.equal(host.started, false);
      assert.equal((await call(origin, token, '/status')).value.open, false);
    } finally { await service.close(); }
  }
});

test('idle browser closes after task cancellation without another action', { timeout: 10000 }, async () => {
  const taskId = randomUUID(), host = fakeHost(); let status = 'created', onClosed;
  const closed = new Promise(resolve => { onClosed = resolve; });
  host.close = async () => { host.started = false; onClosed(); };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true,
    fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status }) });
  const { origin, token } = await service.start();
  try {
    assert.equal((await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() })).status, 200);
    status = 'cancelled';
    await closed;
    assert.equal(host.started, false);
    assert.equal((await call(origin, token, '/status')).value.open, false);
  } finally { await service.close(); }
});

test('failed revocation cleanup blocks reopening until explicit cleanup succeeds', { timeout: 10000 }, async () => {
  const taskId = randomUUID(), host = fakeHost(); let status = 'created', attempts = 0, failed;
  const failureObserved = new Promise(resolve => { failed = resolve; });
  host.close = async () => {
    attempts++;
    if (attempts === 1) { failed(); throw Error('docker_unavailable'); }
    host.started = false;
  };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true,
    fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status }) });
  const { origin, token } = await service.start();
  try {
    assert.equal((await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() })).status, 200);
    status = 'cancelled'; await failureObserved;
    const state = (await call(origin, token, '/status')).value;
    assert.equal(state.open, null); assert.equal(state.cleanup_failed, true); assert.equal(host.started, true);
    status = 'created';
    assert.equal((await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() })).value.error, 'browser_cleanup_failed');
    assert.equal((await call(origin, token, '/act', { type: 'snapshot' })).value.error, 'browser_cleanup_failed');
    assert.equal((await call(origin, token, '/close', {})).status, 200);
    assert.equal((await call(origin, token, '/status')).value.cleanup_failed, false);
    assert.equal(host.started, false);
  } finally { await service.close(); }
});

test('service shutdown keeps a failed cleanup retryable after its listener closes', async () => {
  const taskId = randomUUID(), host = fakeHost(); let attempts = 0;
  host.close = async () => { if (++attempts === 1) throw Error('docker_unavailable'); host.started = false; };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true,
    fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status: 'created' }) });
  const { origin, token } = await service.start();
  assert.equal((await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() })).status, 200);
  await assert.rejects(service.close(), /browser_cleanup_failed/);
  assert.equal(service.state.cleanup_failed, true);
  assert.equal(host.started, true);
  await assert.rejects(service.start(), /browser_service_closed/);
  await service.close();
  assert.equal(service.state.cleanup_failed, false);
  assert.equal(host.started, false);
  assert.equal(attempts, 2);
});

test('an in-flight action cannot race another action or close', async () => {
  const taskId = randomUUID(), host = fakeHost();
  const originalAct = host.act.bind(host);
  let release, entered;
  const started = new Promise(resolve => { entered = resolve; });
  host.act = async action => {
    if (action.type === 'click') { entered(); await new Promise(resolve => { release = resolve; }); }
    return originalAct(action);
  };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true,
    fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status: 'created' }) });
  const { origin, token } = await service.start();
  try {
    assert.equal((await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() })).status, 200);
    const first = call(origin, token, '/act', { type: 'click', selector: '#go' });
    await started;
    assert.equal((await call(origin, token, '/act', { type: 'screenshot' })).value.error, 'browser_transition_in_progress');
    assert.equal((await call(origin, token, '/close', {})).status, 409);
    release(); assert.equal((await first).status, 200);
    assert.equal((await call(origin, token, '/close', {})).status, 200);
  } finally { if (release) release(); await service.close(); }
});

test('revocation closes a host during an in-flight action without an action receipt', { timeout: 10000 }, async () => {
  const taskId = randomUUID(), host = fakeHost(), originalAct = host.act.bind(host);
  let status = 'created', rejectAction, entered;
  const started = new Promise(resolve => { entered = resolve; });
  host.act = async action => {
    if (action.type !== 'click') return originalAct(action);
    entered(); return await new Promise((_, reject) => { rejectAction = reject; });
  };
  host.close = async () => { host.started = false; rejectAction?.(Error('fixture_executor_closed')); };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true,
    fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status }) });
  const { origin, token } = await service.start();
  try {
    assert.equal((await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() })).status, 200);
    const action = call(origin, token, '/act', { type: 'click', selector: '#go' });
    await started; status = 'cancelled';
    const result = await action;
    assert.equal(result.value.error, 'browser_task_authorization_changed');
    assert.equal(host.started, false);
    const lines = fs.readFileSync(service.state.receipts, 'utf8').trim().split(/\r?\n/);
    assert.equal(lines.length, 1);
    assert.equal(JSON.parse(lines[0]).type, 'open');
  } finally { await service.close(); }
});

test('task cancellation during a completed action prevents a success receipt', async () => {
  const taskId = randomUUID(), host = fakeHost(), originalAct = host.act.bind(host);
  let status = 'created';
  host.act = async action => { const result = await originalAct(action); if (action.type === 'click') status = 'cancelled'; return result; };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true,
    fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status }) });
  const { origin, token } = await service.start();
  try {
    assert.equal((await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() })).status, 200);
    const result = await call(origin, token, '/act', { type: 'click', selector: '#go' });
    assert.equal(result.value.error, 'browser_task_authorization_changed');
    assert.equal(host.started, false);
    const lines = fs.readFileSync(service.state.receipts, 'utf8').trim().split(/\r?\n/);
    assert.equal(lines.length, 1);
    assert.equal(JSON.parse(lines[0]).type, 'open');
  } finally { await service.close(); }
});

test('a partially failed host start is cleaned up', async () => {
  const taskId = randomUUID();
  const host = fakeHost();
  host.start = async () => { host.started = true; throw Error('fixture_start_failed'); };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true, fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status: 'created' }) });
  const { origin, token } = await service.start();
  try {
    const result = await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() });
    assert.equal(result.value.error, 'fixture_start_failed');
    assert.equal(host.started, false);
  } finally { await service.close(); }
});

test('service shutdown waits for an in-flight open and closes its host', async () => {
  const taskId = randomUUID();
  const host = fakeHost();
  let release, entered;
  const started = new Promise(resolve => { entered = resolve; });
  host.start = async () => { entered(); await new Promise(resolve => { release = resolve; }); host.started = true; };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true, fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status: 'created' }) });
  const { origin, token } = await service.start();
  const opening = call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() });
  await started;
  const stopping = service.close();
  release();
  await opening;
  await stopping;
  assert.equal(host.started, false);
  assert.equal(service.state.opened, false);
});

test('production bridge fails closed until authorized scope and budgets are enforced', async () => {
  const taskId = randomUUID();
  const host = fakeHost();
  let scope = null;
  const service = createIsolatedBrowserService({ host, fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status: 'created', config: { scope_contract: scope } }) });
  const { origin, token } = await service.start();
  try {
    for (const value of [null, { scope_id: randomUUID(), allowed_paths: ['/only-this'] }]) {
      scope = value;
      const result = await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() });
      assert.equal(result.value.error, 'container_browser_scope_enforcement_unavailable');
      assert.equal(host.started, false);
    }
  } finally { await service.close(); }
  const fixtureOnly = createIsolatedBrowserService({ host, fixtureAdmission: () => true, fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status: 'created', config: { scope_contract: { scope_id: randomUUID() } } }) });
  const fixtureServer = await fixtureOnly.start();
  try {
    const result = await call(fixtureServer.origin, fixtureServer.token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() });
    assert.equal(result.value.error, 'container_browser_scope_enforcement_unavailable');
    assert.equal(host.started, false);
  } finally { await fixtureOnly.close(); }
});

test('fixture capture stays task bound and returns only a safe projection', async () => {
  const taskId = randomUUID(), host = fakeHost(); let status = 'created', saved = 0, cancelDuringCapture = false;
  host.captureFixture = async () => { if (cancelDuringCapture) status = 'cancelled'; return { source: 'private-fixture-source' }; };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true,
    fetchTask: async id => ({ id, target_origin: 'https://example.test', lane_mode: 'website_only', status }),
    persistFixtureCapture: async ({ taskId: id, capture }) => {
      saved++; assert.equal(capture.source, 'private-fixture-source');
      return { task_id: id, task_revision: 2, collector: 'container_cdp_dom_and_network_partial', coverage: 'partial', scripts: [{}], secret: capture.source };
    } });
  const { origin, token } = await service.start();
  try {
    assert.equal((await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() })).status, 200);
    const result = await call(origin, token, '/capture-fixture', { profile: 'multi' });
    assert.equal(result.status, 200); assert.equal(result.value.script_count, 1);
    assert.ok(!JSON.stringify(result).includes('private-fixture-source'));
    cancelDuringCapture = true;
    assert.equal((await call(origin, token, '/capture-fixture', { profile: 'single' })).value.error, 'browser_task_authorization_changed');
    assert.equal(saved, 1); assert.equal(host.started, false);
  } finally { await service.close(); }
});

for (const scenario of ['authorized', 'cancelled', 'cleanup-failed', 'shutdown']) test(`capture waits for task monitoring: ${scenario}`, { timeout: 10000 }, async () => {
  const taskId = randomUUID(), host = fakeHost();
  let armMonitor = false, releaseMonitor, monitorEntered, captures = 0, status = 'created', closeAttempts = 0, stopping;
  const originalClose = host.close.bind(host);
  host.close = async () => { if (scenario === 'cleanup-failed' && ++closeAttempts === 1) throw Error('fixture_cleanup_failed'); await originalClose(); };
  const entered = new Promise(resolve => { monitorEntered = resolve; });
  const held = new Promise(resolve => { releaseMonitor = resolve; });
  host.captureFixture = async () => { captures++; return {}; };
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true,
    fetchTask: async id => {
      if (armMonitor) { armMonitor = false; monitorEntered(); await held; }
      return { id, target_origin: 'https://example.test', lane_mode: 'website_only', status };
    }, persistFixtureCapture: async ({ taskId: id }) => ({ task_id: id, task_revision: 2,
      collector: 'container_cdp_dom_and_network_partial', coverage: 'partial', scripts: [] }) });
  const { origin, token } = await service.start();
  try {
    assert.equal((await call(origin, token, '/open', { taskId, url: 'https://example.test/', hostReport: hostReport() })).status, 200);
    armMonitor = true;
    await entered;
    const pending = call(origin, token, '/capture-fixture', { profile: 'current' });
    const deadline = Date.now() + 1000;
    while (!service.state.operation_in_progress && Date.now() < deadline) await new Promise(resolve => setImmediate(resolve));
    assert.equal(service.state.operation_in_progress, true);
    // The second request observes the operation reservation while the monitor is held.
    const competing = await call(origin, token, '/act', { type: 'snapshot' });
    assert.equal(competing.value.error, 'browser_transition_in_progress');
    assert.equal(captures, 0);
    if (scenario === 'cancelled' || scenario === 'cleanup-failed') status = 'cancelled';
    if (scenario === 'shutdown') stopping = service.close();
    releaseMonitor();
    const result = await pending;
    if (scenario !== 'authorized') {
      assert.equal(result.value.error, scenario === 'cleanup-failed' ? 'browser_cleanup_failed' : 'browser_task_authorization_changed');
      assert.equal(captures, 0);
      if (scenario === 'cleanup-failed') { assert.equal(host.started, true); assert.equal(service.state.cleanup_failed, true); }
      else { if (stopping) await stopping; assert.equal(host.started, false); }
    } else {
      assert.equal(result.status, 200);
      assert.equal(captures, 1);
    }
  } finally { releaseMonitor(); await service.close(); }
});

test('scoped fixture admission rejects missing relay and a mismatched contract', async () => {
  const { buildPassiveWebScope } = require('../desktop/authorized-web-scope.cjs');
  const taskId = randomUUID(), host = fakeHost();
  const scope = buildPassiveWebScope({ targetUrl: 'http://bba-target:8080/', authorizationReference: 'LOCAL-FIXTURE-ONLY',
    dnsPins: ['172.20.0.2'], allowPrivateNetwork: true });
  Object.assign(host, { fixtureScopedHttp: true, started: true, targetOrigin: 'http://bba-target:8080', fixtureScope: scope, fixtureBudgetRelay: null });
  let taskScope = scope;
  const service = createIsolatedBrowserService({ host, fixtureAdmission: () => true,
    fetchTask: async id => ({ id, target_origin: 'http://bba-target:8080', lane_mode: 'website_only', status: 'created', config: { scope_contract: taskScope } }) });
  const { origin, token } = await service.start();
  try {
    const open = () => call(origin, token, '/open', { taskId, url: 'http://bba-target:8080/', hostReport: hostReport() });
    assert.equal((await open()).value.error, 'container_browser_scope_enforcement_unavailable');
    host.fixtureBudgetRelay = { healthy: true };
    taskScope = { ...scope, max_requests: scope.max_requests - 1 };
    assert.equal((await open()).value.error, 'container_browser_scope_enforcement_unavailable');
    taskScope = scope;
    host.fixtureLiveObserver = true;
    host.fixtureObserver = { healthy: false };
    assert.equal((await open()).value.error, 'container_browser_scope_enforcement_unavailable');
  } finally { await service.close(); }
});
