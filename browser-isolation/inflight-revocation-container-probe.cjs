'use strict';
// Fixed local target, fresh private task database, fixture-only browser admission.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const { IsolatedBrowserHost } = require('./host.cjs');
const { createIsolatedBrowserService } = require('./host-service.cjs');
const { createTaskServiceOwner } = require('../desktop-tauri/bridge/task-service-owner.cjs');
const { TaskClient } = require('../desktop/task-client.cjs');
const ROOT = path.resolve(__dirname, '..');

async function main() {
  if (!process.env.BBA_TEST_PYTHON || !process.env.BBA_ISOLATION_NETWORK_REPORT || !process.env.BBA_ISOLATION_HOST_REPORT) throw Error('fixture_configuration_missing');
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-real-task-revocation-'));
  const network = JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_NETWORK_REPORT, 'utf8'));
  const hostReport = JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_HOST_REPORT, 'utf8'));
  process.env.BBA_TAURI_INIT_NEW_DATABASE = '1'; delete process.env.BBA_DEEPSEEK_PROVIDER;
  const owner = createTaskServiceOwner({ python: process.env.BBA_TEST_PYTHON, runner: path.join(ROOT, 'desktop-tauri/backend/task_service_runner.py'),
    cwd: ROOT, databaseUrl: 'sqlite:///' + path.join(work, 'tasks.sqlite').replaceAll('\\', '/') });
  let host = null, service = null, error = null, stage = 'start'; const checks = [];
  const check = (name, passed, detail = {}) => { checks.push({ name, passed: !!passed, detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
  try {
    const api = await owner.start(), client = new TaskClient(api.origin, api.fetcher); stage = 'start_scoped_fixture';
    const post = async (url, body) => { const res = await api.fetcher(api.origin + url, { method: 'POST',
      headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
      return { status: res.status, value: await res.json() }; };
    let scopedTask, scope;
    host = new IsolatedBrowserHost({ attestation: network, workspace: path.join(work, 'browser'), fixtureScopedHttp: true,
      fixtureBudgetSetup: async value => { scope = value; scopedTask = await client.create('http://bba-target:8080/', scope, 'website_only');
        return requestId => client.consumeScopeRequest(scopedTask.id, scope.scope_id, requestId); } });
    await host.start({ url: 'http://bba-target:8080/' });
    const taskId = scopedTask.id;
    stage = 'open_browser';
    service = createIsolatedBrowserService({ host, fetchTask: id => client.get(id), fixtureAdmission: ({ task, url }) =>
      task.id === taskId && url === 'http://bba-target:8080/' });
    const { origin, token } = await service.start();
    const call = async (route, body) => { const res = await fetch(origin + route, { method: 'POST', headers: {
      'content-type': 'application/json', 'x-bba-isolation-token': token }, body: JSON.stringify(body) });
      return { status: res.status, value: await res.json() }; };
    const opened = await call('/open', { taskId, url: 'http://bba-target:8080/', hostReport });
    check('real scoped task service and container open fixture', opened.status === 200 && host.started &&
      (await client.scopeBudget(taskId, scope.scope_id)).scope_requests_used > 0);
    const started = Date.now();
    const pending = call('/act', { type: 'navigate', url: 'http://bba-target:8080/hang-fixture' });
    let observed = false;
    const limit = Date.now() + 10000;
    while (Date.now() < limit && !observed) {
      const result = execFileSync('docker', ['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/state').then(r=>r.text()).then(t=>process.stdout.write(t))"], { encoding: 'utf8', windowsHide: true });
      observed = JSON.parse(result).fixture_hang_requests === 1;
      if (!observed) await new Promise(resolve => setTimeout(resolve, 100));
    }
    check('stalled action reached local target', observed);
    const cancelledAt = Date.now();
    const cancelled = await post(`/api/audit/tasks/${taskId}/cancel`, {});
    check('real task cancelled during stalled action', cancelled.status === 200 && (await client.get(taskId)).status === 'cancelled');
    const hung = await pending;
    const elapsed = Date.now() - started, afterCancel = Date.now() - cancelledAt;
    check('revocation interrupts action and closes host', hung.value.error === 'browser_task_authorization_changed' && elapsed < 29000 && !host.started && !service.state.opened,
      { elapsed_ms: elapsed, after_cancel_ms: afterCancel, error: hung.value.error });
    const denied = await call('/act', { type: 'click', selector: '#click-target' });
    check('closed host refuses subsequent action', denied.value.error === 'browser_not_open');
  } catch (failure) { error = `${stage}:${String(failure.message || 'failed').slice(0, 80)}`; check('fixture completed', false); }
  finally { if (service) await service.close(); if (host) await host.close(); await owner.close(); }
  const names = host ? Object.values(host.names) : [];
  const containers = execFileSync('docker', ['ps', '-a', '--format', '{{.Names}}'], { encoding: 'utf8', windowsHide: true }).split(/\r?\n/);
  const networks = execFileSync('docker', ['network', 'ls', '--format', '{{.Name}}'], { encoding: 'utf8', windowsHide: true }).split(/\r?\n/);
  check('fixture containers and networks removed', names.every(name => !containers.includes(name) && !networks.includes(name)));
  const out = path.join(ROOT, 'research/browser_isolation_host_20261106'); fs.mkdirSync(out, { recursive: true });
  const reportPath = path.join(out, `inflight-revocation-${new Date().toISOString().replace(/[:.]/g, '-')}.json`);
  const report = { schema: 'bba-container-inflight-revocation-fixture-v1', status: checks.every(row => row.passed) && !error ? 'passed' : 'failed', checks, error, work,
    boundary: 'Local fixture-only scoped admission and task-backed budget; not production authorization or vulnerability evidence.' };
  fs.writeFileSync(reportPath, JSON.stringify(report, null, 2), { flag: 'wx' });
  console.log('report: ' + reportPath); if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(() => { console.error('fixture_start_failed'); process.exitCode = 1; });
