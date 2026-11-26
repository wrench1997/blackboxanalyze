'use strict';
// Fixed local fixture. Cleanup is temporarily held only to inspect target
// counters after the injected guard failure; production admission stays closed.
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
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-depth-budget-race-'));
  process.env.BBA_TAURI_INIT_NEW_DATABASE = '1'; delete process.env.BBA_DEEPSEEK_PROVIDER;
  const owner = createTaskServiceOwner({ python: process.env.BBA_TEST_PYTHON, runner: path.join(root, 'desktop-tauri/backend/task_service_runner.py'),
    cwd: root, databaseUrl: 'sqlite:///' + path.join(work, 'tasks.sqlite').replaceAll('\\', '/') });
  let host, originalClose, error = null, closeRequested = false, receiptConsumed = false; const checks = [];
  const check = (name, passed, detail = {}) => { checks.push({ name, passed: !!passed, detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
  let signalEntered, release; const entered = new Promise(resolve => { signalEntered = resolve; });
  const held = new Promise(resolve => { release = resolve; });
  try {
    const api = await owner.start(), client = new TaskClient(api.origin, api.fetcher);
    host = new IsolatedBrowserHost({ attestation: JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_NETWORK_REPORT, 'utf8')),
      fixtureScopedHttp: true, fixtureNavigationDepth: true, workspace: path.join(work, 'actions'),
      fixtureBudgetSetup: async scope => { const task = await client.create('http://bba-target:8080/', scope, 'website_only');
        return async id => { signalEntered(); await held; const receipt = await client.consumeScopeRequest(task.id, scope.scope_id, id); receiptConsumed = true; return receipt; }; } });
    await host.start({ url: 'http://bba-target:8080/' });
    const state = async () => JSON.parse(await docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/state').then(r=>r.text()).then(t=>process.stdout.write(t))"]));
    const before = await state();
    // Hold destruction just for inspection; this is not a teardown test.
    originalClose = host.close.bind(host); host.close = async () => { closeRequested = true; };
    const navigation = host.act({ type: 'navigate', url: 'http://bba-target:8080/guard-race' }).then(() => 'settled', () => 'failed');
    await Promise.race([entered, new Promise((_, reject) => setTimeout(() => reject(Error('budget_not_entered')), 10000))]);
    host.fixtureNavigationGuard.injectDisconnect(); release();
    await navigation; const after = await state(), proxy = await host.proxyState();
    check('guard loss during budget reservation blocks the fixture request', receiptConsumed && proxy.denied > 0 &&
      (before.fixture_guard_race_requests || 0) === 0 && (after.fixture_guard_race_requests || 0) === 0,
      { receipt_consumed: receiptConsumed, proxy_denied: proxy.denied });
    check('guard loss requested teardown', closeRequested);
    await docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/guard-race').then(r=>r.text()).then(t=>process.stdout.write(t.slice(0,2)))"]);
    const control = await state(); check('target counter recognizes the direct control request', control.fixture_guard_race_requests === 1);
  } catch (e) { error = String(e.message || e); check('fixture completed', false, { error }); }
  finally { release(); if (host) { if (originalClose) host.close = originalClose; await host.close(); } await owner.close(); }
  const out = path.join(root, 'research/browser_isolation_scope_20261106'); fs.mkdirSync(out, { recursive: true });
  const file = path.join(out, `depth-budget-race-${new Date().toISOString().replace(/[:.]/g, '-')}.json`);
  const report = { schema: 'bba-depth-budget-race-fixture-v1', status: !error && checks.length === 3 && checks.every(row => row.passed) ? 'passed' : 'failed', checks, error, work,
    boundary: 'Local HTTP fixture; teardown held by test to inspect target. A later disconnect after budget approval can still race forwarding.' };
  fs.writeFileSync(file, JSON.stringify(report, null, 2), { flag: 'wx' }); console.log('report: ' + file);
  if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(e => { console.error(e); process.exitCode = 1; });
