'use strict';
// Real task cancellation and task-backed budget against a fixed local fixture.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execFile } = require('node:child_process');
const { promisify } = require('node:util');
const { IsolatedBrowserHost } = require('./host.cjs');
const { TaskClient } = require('../desktop/task-client.cjs');
const { createTaskServiceOwner } = require('../desktop-tauri/bridge/task-service-owner.cjs');
const ROOT = path.resolve(__dirname, '..'), docker = promisify(execFile);

async function main() {
  if (!process.env.BBA_TEST_PYTHON || !process.env.BBA_ISOLATION_NETWORK_REPORT) throw Error('fixture_configuration_missing');
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-cancel-budget-'));
  process.env.BBA_TAURI_INIT_NEW_DATABASE = '1'; delete process.env.BBA_DEEPSEEK_PROVIDER;
  const owner = createTaskServiceOwner({ python: process.env.BBA_TEST_PYTHON, runner: path.join(ROOT, 'desktop-tauri/backend/task_service_runner.py'),
    cwd: ROOT, databaseUrl: 'sqlite:///' + path.join(work, 'tasks.sqlite').replaceAll('\\', '/') });
  const attestation = JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_NETWORK_REPORT, 'utf8'));
  let host, task, scope, error = null; const checks = [];
  const check = (name, passed, detail) => { checks.push({ name, passed: !!passed, detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
  const runDocker = async args => (await docker('docker', args, { encoding: 'utf8', windowsHide: true, maxBuffer: 2 * 1024 * 1024, timeout: 30000 })).stdout.trim();
  try {
    const api = await owner.start(), client = new TaskClient(api.origin, api.fetcher);
    host = new IsolatedBrowserHost({ attestation, fixtureScopedHttp: true, workspace: path.join(work, 'browser'),
      fixtureBudgetSetup: async value => { scope = value; task = await client.create('http://bba-target:8080/', scope, 'website_only');
        return requestId => client.consumeScopeRequest(task.id, scope.scope_id, requestId); } });
    await host.start({ url: 'http://bba-target:8080/' });
    const opened = await host.open('http://bba-target:8080/');
    check('scoped task opens local fixture', opened.url === 'http://bba-target:8080/' && (await client.get(task.id)).status === 'created', {});
    const used = (await client.scopeBudget(task.id, scope.scope_id)).scope_requests_used;
    const cancelled = await api.fetcher(`${api.origin}/api/audit/tasks/${task.id}/cancel`, { method: 'POST',
      headers: { 'content-type': 'application/json' }, body: '{}' });
    check('task service records cancellation', cancelled.ok && (await client.get(task.id)).status === 'cancelled', {});
    const targetCount = async () => JSON.parse(await runDocker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/state').then(r=>r.text()).then(t=>process.stdout.write(t))"])).http;
    const before = await targetCount();
    const observed = JSON.parse(await runDocker(['exec', host.names.browser, 'node', '/app/scope-probe-container.cjs']));
    const after = await targetCount();
    check('cancelled task denies subsequent requests before target contact', observed.statuses.every(value => value === 403) && after - before === 1,
      { statuses: observed.statuses, targetCounterDelta: after - before, budgetBeforeCancel: used });
  } catch (failure) { error = String(failure.message || 'fixture_failed').slice(0, 120); check('fixture completed', false, {}); }
  finally { if (host) await host.close(); await owner.close(); }
  const out = path.join(ROOT, 'research/browser_isolation_scope_20261106'); fs.mkdirSync(out, { recursive: true });
  const reportPath = path.join(out, `cancel-budget-${new Date().toISOString().replace(/[:.]/g, '-')}.json`);
  const report = { schema: 'bba-container-cancel-budget-fixture-v1', status: checks.every(row => row.passed) && !error ? 'passed' : 'failed', checks, error, work,
    boundary: 'Real task API and task budget with local HTTP fixture; does not establish browser action revocation, HTTPS or production isolation.' };
  fs.writeFileSync(reportPath, JSON.stringify(report, null, 2), { flag: 'wx' });
  console.log('report: ' + reportPath); if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(() => { console.error('fixture_start_failed'); process.exitCode = 1; });
