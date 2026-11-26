'use strict';
// Local-only, task-bound lifecycle experiment. The production gate is closed.
const fs = require('node:fs'), os = require('node:os'), path = require('node:path');
const { execFile } = require('node:child_process');
const { promisify } = require('node:util');
const { IsolatedBrowserHost } = require('./host.cjs');
const { createIsolatedBrowserService } = require('./host-service.cjs');
const { createTaskServiceOwner } = require('../desktop-tauri/bridge/task-service-owner.cjs');
const { TaskClient } = require('../desktop/task-client.cjs');
const root = path.resolve(__dirname, '..'), exec = promisify(execFile);
const docker = async args => (await exec('docker', args, { windowsHide: true, encoding: 'utf8', timeout: 30000 })).stdout.trim();
async function main() {
  if (!process.env.BBA_TEST_PYTHON || !process.env.BBA_ISOLATION_NETWORK_REPORT || !process.env.BBA_ISOLATION_HOST_REPORT) throw Error('fixture_configuration_missing');
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-depth-service-'));
  process.env.BBA_TAURI_INIT_NEW_DATABASE = '1'; delete process.env.BBA_DEEPSEEK_PROVIDER;
  const owner = createTaskServiceOwner({ python: process.env.BBA_TEST_PYTHON, runner: path.join(root, 'desktop-tauri/backend/task_service_runner.py'),
    cwd: root, databaseUrl: 'sqlite:///' + path.join(work, 'tasks.sqlite').replaceAll('\\', '/') });
  let host, service, task, error = null; const checks = [];
  const check = (name, passed, detail = {}) => { checks.push({ name, passed: !!passed, detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
  try {
    const api = await owner.start(), client = new TaskClient(api.origin, api.fetcher);
    host = new IsolatedBrowserHost({ attestation: JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_NETWORK_REPORT, 'utf8')),
      fixtureScopedHttp: true, fixtureNavigationDepth: true, fixtureLiveObserver: true, workspace: path.join(work, 'actions'),
      fixtureBudgetSetup: async scope => { task = await client.create('http://bba-target:8080/', scope, 'website_only');
        return id => client.consumeScopeRequest(task.id, scope.scope_id, id); },
      fixtureNavigationBudgetSetup: async scope => ({ taskId: task.id, readTask: () => client.get(task.id),
        consume: id => client.consumeScopeNavigation(task.id, scope.scope_id, id) }) });
    await host.start({ url: 'http://bba-target:8080/' });
    check('guard, source observer and task budget are active before navigation', host.fixtureNavigationGuard?.healthy && host.fixtureBudgetRelay?.healthy && host.fixtureObserver?.healthy);
    service = createIsolatedBrowserService({ host, fetchTask: id => client.get(id), fixtureAdmission: ({ task: row, url }) => row.id === task.id && url === 'http://bba-target:8080/' });
    const session = await service.start();
    const call = async (route, body) => { const response = await fetch(session.origin + route, { method: 'POST', headers: { 'content-type': 'application/json', 'x-bba-isolation-token': session.token }, body: JSON.stringify(body) }); return { status: response.status, value: await response.json() }; };
    const opened = await call('/open', { taskId: task.id, url: 'http://bba-target:8080/', hostReport: JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_HOST_REPORT, 'utf8')) });
    if (opened.status !== 200) throw Error('fixture_open_failed');
    for (let i = 0; i < 4; i++) { const result = await call('/act', { type: 'navigate', url: 'http://bba-target:8080/ok' }); if (result.status !== 200) throw Error('fixture_navigation_failed'); }
    const navigationBudget = await client.scopeNavigationBudget(task.id, host.fixtureScope.scope_id);
    check('browser navigations are recorded in the task budget', navigationBudget.scope_navigations_used === 5 && navigationBudget.scope_navigations_remaining === 0,
      { used: navigationBudget.scope_navigations_used, remaining: navigationBudget.scope_navigations_remaining });
    const state = async () => JSON.parse(await docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/state').then(r=>r.text()).then(t=>process.stdout.write(t))"]));
    await docker(['exec', host.names.browser, 'node', '/app/popup-trigger-fixture.cjs']);
    const popupDeadline = Date.now() + 5000; let guardStatus;
    do { guardStatus = await host.fixtureNavigationGuard.status(); if (guardStatus.popup.blocked && !guardStatus.popup.pending) break; await new Promise(resolve => setTimeout(resolve, 100)); } while (Date.now() < popupDeadline);
    const afterPopup = await state();
    check('popup navigation never reaches target', (afterPopup.fixture_popup_navigation_requests || 0) === 0 && guardStatus.popup.blocked >= 1 && !guardStatus.popup.failed && guardStatus.popup.pending === 0,
      { blocked: guardStatus.popup.blocked, pending: guardStatus.popup.pending });
    await docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/ok?from_popup=1').then(r=>r.text()).then(t=>process.stdout.write(t.slice(0,2)))"]);
    const control = await state();
    check('popup target counter detects the unblocked control', control.fixture_popup_navigation_requests === 1);
    const before = await state(); await docker(['exec', host.names.browser, 'node', '/app/navigation-trigger-fixture.cjs']);
    // A status call through CDP waits until the navigation event has had time
    // to reach the target or be rejected; no raw page data is reported.
    await host.snapshot(); const after = await state();
    check('script navigation beyond depth never reaches target', (before.fixture_script_navigation_requests || 0) === 0 && (after.fixture_script_navigation_requests || 0) === 0);
    host.fixtureNavigationGuard.injectDisconnect();
    const deadline = Date.now() + 15000;
    while ((host.started || host.fixtureNavigationGuard) && Date.now() < deadline) await new Promise(resolve => setTimeout(resolve, 100));
    check('guard disconnect closes fixture browser and guard', !host.started && !host.fixtureNavigationGuard && host.created.length === 0);
    const denied = await call('/act', { type: 'navigate', url: 'http://bba-target:8080/ok' });
    check('task session refuses further action after guard loss', denied.status !== 200, { error: denied.value.error });
  } catch (e) { error = String(e.message || e); check('fixture completed', false, { error }); }
  finally { if (service) await service.close(); if (host) await host.close(); await owner.close(); }
  const out = path.join(root, 'research/browser_isolation_scope_20261106'); fs.mkdirSync(out, { recursive: true });
  const file = path.join(out, `depth-service-${new Date().toISOString().replace(/[:.]/g, '-')}.json`);
  const report = { schema: 'bba-depth-service-fixture-v1', status: !error && checks.length === 7 && checks.every(row => row.passed) ? 'passed' : 'failed', checks, error, work,
    boundary: 'Local HTTP fixture only. No atomicity guarantee between CDP disconnect and browser teardown; popups, HTTPS and production admission remain unverified.' };
  fs.writeFileSync(file, JSON.stringify(report, null, 2), { flag: 'wx' }); console.log('report: ' + file);
  if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(e => { console.error(e); process.exitCode = 1; });
