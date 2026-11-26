'use strict';
// Fixed local fixture: cancellation is injected after the task API returns a
// navigation receipt, while the CDP request remains paused.
const fs = require('node:fs'), os = require('node:os'), path = require('node:path');
const { execFile } = require('node:child_process');
const { promisify } = require('node:util');
const { IsolatedBrowserHost } = require('./host.cjs');
const { createTaskServiceOwner } = require('../desktop-tauri/bridge/task-service-owner.cjs');
const { TaskClient } = require('../desktop/task-client.cjs');
const root = path.resolve(__dirname, '..'), exec = promisify(execFile);
const docker = async args => (await exec('docker', args, { windowsHide: true, encoding: 'utf8', timeout: 30000 })).stdout.trim();
async function main() {
  if (!process.env.BBA_TEST_PYTHON || !process.env.BBA_ISOLATION_NETWORK_REPORT) throw Error('fixture_configuration_missing');
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-nav-cancel-race-'));
  process.env.BBA_TAURI_INIT_NEW_DATABASE = '1'; delete process.env.BBA_DEEPSEEK_PROVIDER;
  const owner = createTaskServiceOwner({ python: process.env.BBA_TEST_PYTHON, runner: path.join(root, 'desktop-tauri/backend/task_service_runner.py'),
    cwd: root, databaseUrl: 'sqlite:///' + path.join(work, 'tasks.sqlite').replaceAll('\\', '/') });
  let host, task, scope, error = null; const checks = [], observedTaskStates = [];
  const check = (name, passed, detail = {}) => { checks.push({ name, passed: !!passed, detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
  let signalReceipt, release; const receiptReady = new Promise(resolve => { signalReceipt = resolve; });
  const held = new Promise(resolve => { release = resolve; });
  try {
    const api = await owner.start(), client = new TaskClient(api.origin, api.fetcher);
    host = new IsolatedBrowserHost({ attestation: JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_NETWORK_REPORT, 'utf8')),
      fixtureScopedHttp: true, fixtureNavigationDepth: true, workspace: path.join(work, 'actions'),
      fixtureBudgetSetup: async value => { scope = value; task = await client.create('http://bba-target:8080/', scope, 'website_only');
        return id => client.consumeScopeRequest(task.id, scope.scope_id, id); },
      fixtureNavigationBudgetSetup: async value => ({ taskId: task.id, readTask: async () => { const current = await client.get(task.id); observedTaskStates.push(current.status); return current; },
        consume: async id => { const receipt = await client.consumeScopeNavigation(task.id, value.scope_id, id); signalReceipt(); await held; return receipt; } }) });
    await host.start({ url: 'http://bba-target:8080/' });
    const state = async () => JSON.parse(await docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/state').then(r=>r.text()).then(t=>process.stdout.write(t))"]));
    const before = await state();
    const navigation = host.act({ type: 'navigate', url: 'http://bba-target:8080/guard-race' }).then(() => 'settled', () => 'failed');
    await Promise.race([receiptReady, new Promise((_, reject) => setTimeout(() => reject(Error('receipt_not_received')), 10000))]);
    const budget = await client.scopeNavigationBudget(task.id, scope.scope_id);
    const cancelled = await api.fetcher(`${api.origin}/api/audit/tasks/${task.id}/cancel`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{}' });
    release(); await navigation;
    const after = await state(), guard = await host.fixtureNavigationGuard.status();
    check('receipt was consumed before task cancellation', budget.scope_navigations_used === 1 && cancelled.ok);
    check('cancelled task cannot release paused navigation', guard.navigation.blocked === 1 && observedTaskStates.includes('cancelled') &&
      (before.fixture_guard_race_requests || 0) === 0 && (after.fixture_guard_race_requests || 0) === 0,
      { guard: guard.navigation, task_states: observedTaskStates, target_count: after.fixture_guard_race_requests || 0 });
    await docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/guard-race').then(r=>r.text()).then(t=>process.stdout.write(t.slice(0,2)))"]);
    const control = await state(); check('target counter detects direct control', control.fixture_guard_race_requests === 1);
  } catch (e) { error = String(e.message || e); check('fixture completed', false, { error }); }
  finally { release(); if (host) await host.close(); await owner.close(); }
  const out = path.join(root, 'research/browser_isolation_scope_20261106'); fs.mkdirSync(out, { recursive: true });
  const file = path.join(out, `navigation-cancel-race-${new Date().toISOString().replace(/[:.]/g, '-')}.json`);
  const report = { schema: 'bba-navigation-cancel-race-fixture-v1', status: !error && checks.length === 3 && checks.every(row => row.passed) ? 'passed' : 'failed', checks, error, work,
    boundary: 'Fixed local HTTP fixture; cancellation after the final check may still race continuation. No production admission.' };
  fs.writeFileSync(file, JSON.stringify(report, null, 2), { flag: 'wx' }); console.log('report: ' + file);
  if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(e => { console.error(e); process.exitCode = 1; });
