'use strict';
// Local fixture only: deliberately restarts the CDP guard while the proxy's
// budget callback refuses requests until the new guard is healthy.
const fs = require('node:fs'), os = require('node:os'), path = require('node:path');
const { execFile } = require('node:child_process');
const { promisify } = require('node:util');
const { IsolatedBrowserHost } = require('./host.cjs');
const { startFixtureNavigationGuard } = require('./navigation-depth-fixture-host.cjs');
const { createTaskServiceOwner } = require('../desktop-tauri/bridge/task-service-owner.cjs');
const { TaskClient } = require('../desktop/task-client.cjs');
const root = path.resolve(__dirname, '..'), exec = promisify(execFile);
const docker = async args => (await exec('docker', args, { windowsHide: true, encoding: 'utf8', timeout: 30000 })).stdout.trim();
async function main() {
  if (!process.env.BBA_TEST_PYTHON || !process.env.BBA_ISOLATION_NETWORK_REPORT) throw Error('fixture_configuration_missing');
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-depth-restart-'));
  process.env.BBA_TAURI_INIT_NEW_DATABASE = '1'; delete process.env.BBA_DEEPSEEK_PROVIDER;
  const owner = createTaskServiceOwner({ python: process.env.BBA_TEST_PYTHON, runner: path.join(root, 'desktop-tauri/backend/task_service_runner.py'),
    cwd: root, databaseUrl: 'sqlite:///' + path.join(work, 'tasks.sqlite').replaceAll('\\', '/') });
  let host, task, scope, error = null; const checks = [];
  const check = (name, passed, detail = {}) => { checks.push({ name, passed: !!passed, detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
  try {
    const api = await owner.start(), client = new TaskClient(api.origin, api.fetcher);
    host = new IsolatedBrowserHost({ attestation: JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_NETWORK_REPORT, 'utf8')),
      fixtureScopedHttp: true, fixtureNavigationDepth: true, workspace: path.join(work, 'actions'),
      fixtureBudgetSetup: async value => { scope = value; task = await client.create('http://bba-target:8080/', scope, 'website_only');
        return id => client.consumeScopeRequest(task.id, scope.scope_id, id); },
      fixtureNavigationBudgetSetup: async value => ({ taskId: task.id, readTask: () => client.get(task.id),
        consume: id => client.consumeScopeNavigation(task.id, value.scope_id, id) }) });
    await host.start({ url: 'http://bba-target:8080/' });
    for (let i = 0; i < 5; i++) await host.act({ type: 'navigate', url: 'http://bba-target:8080/ok' });
    const beforeBudget = await client.scopeNavigationBudget(task.id, scope.scope_id);
    check('task navigation budget is exhausted before restart', beforeBudget.scope_navigations_used === 5 && beforeBudget.scope_navigations_remaining === 0);
    await host.fixtureNavigationGuard.close();
    host.fixtureNavigationGuard = await startFixtureNavigationGuard(host.names.browser, scope.max_depth,
      () => { void host.close().catch(() => {}); }, { scopeId: scope.scope_id, consumeNavigation: host.fixtureNavigationConsume });
    const fresh = await host.fixtureNavigationGuard.status();
    check('new guard begins with an empty process-local count', fresh.navigation.count === 0);
    const state = async () => JSON.parse(await docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/state').then(r=>r.text()).then(t=>process.stdout.write(t))"]));
    const before = await state(); let actionError = null;
    try { await host.act({ type: 'navigate', url: 'http://bba-target:8080/guard-race' }); }
    catch (e) { actionError = String(e.message || e).slice(0, 120); }
    const after = await state(), guard = await host.fixtureNavigationGuard.status(), budget = await client.scopeNavigationBudget(task.id, scope.scope_id);
    check('persisted budget rejects the first post-restart navigation', guard.navigation.count === 1 && guard.navigation.blocked === 1 &&
      budget.scope_navigations_used === 5 && (after.fixture_guard_race_requests || 0) === (before.fixture_guard_race_requests || 0),
      { local: guard.navigation, used: budget.scope_navigations_used, target_count: after.fixture_guard_race_requests || 0, action_error: actionError });
    await docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/guard-race').then(r=>r.text()).then(t=>process.stdout.write(t.slice(0,2)))"]);
    const control = await state(); check('target counter recognizes direct control', control.fixture_guard_race_requests === 1);
  } catch (e) { error = String(e.message || e); check('fixture completed', false, { error }); }
  finally { if (host) await host.close(); await owner.close(); }
  const out = path.join(root, 'research/browser_isolation_scope_20261106'); fs.mkdirSync(out, { recursive: true });
  const file = path.join(out, `navigation-restart-${new Date().toISOString().replace(/[:.]/g, '-')}.json`);
  const report = { schema: 'bba-navigation-restart-fixture-v1', status: !error && checks.length === 4 && checks.every(row => row.passed) ? 'passed' : 'failed', checks, error, work,
    boundary: 'Local HTTP fixture and single task service; other targets, HTTPS, multi-process concurrency and disconnect race remain unverified.' };
  fs.writeFileSync(file, JSON.stringify(report, null, 2), { flag: 'wx' }); console.log('report: ' + file);
  if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(e => { console.error(e); process.exitCode = 1; });
