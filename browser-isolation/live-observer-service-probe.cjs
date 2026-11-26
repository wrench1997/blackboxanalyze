'use strict';
// Fixed local HTTP fixture. Raw capture stays in the private callback/pipe.
const fs = require('node:fs'), os = require('node:os'), path = require('node:path');
const { spawn, execFile } = require('node:child_process');
const { promisify } = require('node:util');
const { IsolatedBrowserHost } = require('./host.cjs');
const { createIsolatedBrowserService } = require('./host-service.cjs');
const { createTaskServiceOwner } = require('../desktop-tauri/bridge/task-service-owner.cjs');
const { TaskClient } = require('../desktop/task-client.cjs');
const ROOT = path.resolve(__dirname, '..'), docker = promisify(execFile);

function persist(value, database, taskId) {
  return new Promise((resolve, reject) => {
    const env = { ...process.env, PYTHONPATH: ROOT, PYTHONNOUSERSITE: '1', BBA_FIXTURE_TASK_DATABASE: database, BBA_FIXTURE_TASK_ID: taskId };
    delete env.PYTHONHOME;
    const child = spawn(process.env.BBA_TEST_PYTHON, [path.join(__dirname, 'source_session_bundle.py')], { cwd: ROOT, env, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
    let output = ''; const timer = setTimeout(() => child.kill(), 30000);
    child.stdout.setEncoding('utf8'); child.stdout.on('data', chunk => { output += chunk; if (output.length > 65536) child.kill(); });
    child.stderr.resume(); child.stdin.on('error', () => {});
    child.on('error', () => { clearTimeout(timer); reject(Error('fixture_persist_unavailable')); });
    child.on('close', code => { clearTimeout(timer); try { if (code !== 0 || output.length > 65536) throw Error(); resolve(JSON.parse(output)); } catch { reject(Error('fixture_persist_failed')); } });
    child.stdin.end(JSON.stringify(value));
  });
}

async function main() {
  if (!process.env.BBA_TEST_PYTHON || !process.env.BBA_ISOLATION_NETWORK_REPORT || !process.env.BBA_ISOLATION_HOST_REPORT) throw Error('fixture_configuration_missing');
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-live-service-'));
  process.env.BBA_TAURI_INIT_NEW_DATABASE = '1'; delete process.env.BBA_DEEPSEEK_PROVIDER;
  const database = path.join(work, 'tasks.sqlite');
  const owner = createTaskServiceOwner({ python: process.env.BBA_TEST_PYTHON, runner: path.join(ROOT, 'desktop-tauri/backend/task_service_runner.py'),
    cwd: ROOT, databaseUrl: 'sqlite:///' + database.replaceAll('\\', '/') });
  let host, service, task, scope, error = null, rawValid = false; const checks = [];
  const check = (name, passed, detail = {}) => { checks.push({ name, passed: !!passed, detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
  try {
    const api = await owner.start(), client = new TaskClient(api.origin, api.fetcher);
    host = new IsolatedBrowserHost({ attestation: JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_NETWORK_REPORT, 'utf8')),
      fixtureScopedHttp: true, fixtureLiveObserver: true, workspace: path.join(work, 'actions'),
      fixtureBudgetSetup: async value => { scope = value; task = await client.create('http://bba-target:8080/', scope, 'website_only');
        return requestId => client.consumeScopeRequest(task.id, scope.scope_id, requestId); } });
    await host.start({ url: 'http://bba-target:8080/' });
    check('task-owned observer started before browser navigation', host.fixtureObserver?.healthy === true);
    service = createIsolatedBrowserService({ host, fetchTask: id => client.get(id),
      fixtureAdmission: ({ task: row, url }) => row.id === task.id && url === 'http://bba-target:8080/',
      persistFixtureCapture: async ({ taskId, profile, capture }) => {
        rawValid = profile === 'current' && capture.page_path === '/multi-fixture' && capture.sources?.length === 2 && capture.inline?.length === 1;
        return persist(capture, database, taskId);
      } });
    const session = await service.start();
    const call = async (route, body) => { const response = await fetch(session.origin + route, { method: 'POST', headers: {
      'content-type': 'application/json', 'x-bba-isolation-token': session.token }, body: JSON.stringify(body) });
      return { status: response.status, value: await response.json() }; };
    const opened = await call('/open', { taskId: task.id, url: 'http://bba-target:8080/',
      hostReport: JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_HOST_REPORT, 'utf8')) });
    if (opened.status !== 200) throw Error('fixture_session_open_failed');
    const page = await call('/act', { type: 'navigate', url: 'http://bba-target:8080/multi-fixture' });
    check('task-bound action navigates fixture page', page.status === 200 && page.value.url?.endsWith('/multi-fixture'));
    const state = async () => JSON.parse((await docker('docker', ['exec', host.names.target, 'node', '-e',
      "fetch('http://127.0.0.1:8080/state').then(r=>r.text()).then(t=>process.stdout.write(t))"], { encoding: 'utf8', windowsHide: true })).stdout);
    const before = await state();
    const captured = await call('/capture-fixture', { profile: 'current' });
    const after = await state(), report = await client.report(task.id);
    const panel = require('../desktop-tauri/bridge/task-reader.cjs').projectWebObservations(report);
    check('current page captured and recorded without refetch', captured.status === 200 && rawValid && captured.value.script_count === 3 &&
      captured.value.revision === report.revision && panel.http.rows.some(row => row.type === 'xhr') && report.verdict?.status === 'not_evaluated' &&
      after.multi_script_requests === before.multi_script_requests && after.fixture_data_requests === before.fixture_data_requests &&
      !JSON.stringify(captured).includes('window.__multi') && !JSON.stringify(report).includes('fixture_private_body'),
      { script_count: captured.value.script_count, http_count: panel.http.observationCount,
        extra_script_requests: after.multi_script_requests - before.multi_script_requests, extra_xhr_requests: after.fixture_data_requests - before.fixture_data_requests });
    const secondPage = await call('/act', { type: 'navigate', url: 'http://bba-target:8080/multi-fixture' });
    const secondCapture = await call('/capture-fixture', { profile: 'current' });
    const secondReport = await client.report(task.id);
    check('a second navigation captures its own current page', secondPage.status === 200 && secondCapture.status === 200 &&
      secondCapture.value.script_count === 3 && secondCapture.value.revision === secondReport.revision &&
      secondReport.revision > report.revision && secondReport.verdict?.status === 'not_evaluated');
    const cancelled = await api.fetcher(`${api.origin}/api/audit/tasks/${task.id}/cancel`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{}' });
    const denied = await call('/capture-fixture', { profile: 'current' });
    check('task cancellation closes observer and prevents capture', cancelled.ok && denied.value.error === 'browser_task_authorization_changed' &&
      !host.started && host.fixtureObserver === null && !service.state.opened, { error: denied.value.error });
  } catch { error = 'fixture_live_service_failed'; check('fixture completed', false); }
  finally { if (service) await service.close(); if (host) await host.close(); await owner.close(); }
  const out = path.join(ROOT, 'research/browser_isolation_source_20261106'); fs.mkdirSync(out, { recursive: true });
  const file = path.join(out, `live-service-${new Date().toISOString().replace(/[:.]/g, '-')}.json`);
  const report = { schema: 'bba-live-service-fixture-v1', status: !error && checks.length === 5 && checks.every(row => row.passed) ? 'passed' : 'failed', checks, error, work,
    boundary: 'Local fixture client observation only; partial coverage, no production admission or vulnerability finding.' };
  fs.writeFileSync(file, JSON.stringify(report, null, 2), { flag: 'wx' }); console.log('report: ' + file);
  if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(() => { console.error('fixture_start_failed'); process.exitCode = 1; });
