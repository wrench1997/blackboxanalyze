'use strict';
// Local disposable fixture only. The task API and database are private to this run.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execFile } = require('node:child_process');
const { promisify } = require('node:util');
const { IsolatedBrowserHost } = require('./host.cjs');
const { TaskClient } = require('../desktop/task-client.cjs');
const { createTaskServiceOwner } = require('../desktop-tauri/bridge/task-service-owner.cjs');
const { startFixtureBudgetRelay } = require('./scope-budget-host.cjs');
const { randomBytes } = require('node:crypto');
const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'research/browser_isolation_scope_20261106');
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const checks = [];
const check = (name, passed, detail) => { checks.push({ name, passed: Boolean(passed), detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
const execFileAsync = promisify(execFile);
const docker = async args => (await execFileAsync('docker', args, { encoding: 'utf8', windowsHide: true, maxBuffer: 4 * 1024 * 1024 })).stdout.trim();

async function main() {
  fs.mkdirSync(OUT, { recursive: true });
  if (!process.env.BBA_TEST_PYTHON || !process.env.BBA_ISOLATION_NETWORK_REPORT) throw Error('fixture_configuration_missing');
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-container-budget-'));
  const databaseUrl = 'sqlite:///' + path.join(work, 'tasks.sqlite').replaceAll('\\', '/');
  process.env.BBA_TAURI_INIT_NEW_DATABASE = '1'; delete process.env.BBA_DEEPSEEK_PROVIDER;
  const owner = createTaskServiceOwner({ python: process.env.BBA_TEST_PYTHON,
    runner: path.join(ROOT, 'desktop-tauri/backend/task_service_runner.py'), cwd: ROOT, databaseUrl });
  let host = null, task = null, scope = null, error = null, secondProxy = null, secondRelay = null;
  try {
    const service = await owner.start();
    const client = new TaskClient(service.origin, service.fetcher);
    const attestation = JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_NETWORK_REPORT, 'utf8'));
    host = new IsolatedBrowserHost({ attestation, fixtureScopedHttp: true, workspace: path.join(work, 'actions'),
      fixtureBudgetSetup: async value => {
        scope = value;
        task = await client.create('http://bba-target:8080/', scope, 'website_only');
        return requestId => client.consumeScopeRequest(task.id, scope.scope_id, requestId);
      } });
    await host.start({ url: 'http://bba-target:8080/' });
    const opened = await host.open('http://bba-target:8080/');
    check('fixture page opened with task-backed budget', opened.url === 'http://bba-target:8080/' && opened.title === 'Container isolation fixture',
      { url: opened.url, title: opened.title });
    const before = await client.scopeBudget(task.id, scope.scope_id);
    const targetCount = async () => JSON.parse(await docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/state').then(r=>r.text()).then(t=>process.stdout.write(t))"])).http;
    const targetBefore = await targetCount();
    const browser = JSON.parse(await docker(['exec', host.names.browser, 'node', '/app/scope-probe-container.cjs']));
    const targetAfter = await targetCount();
    const after = await client.scopeBudget(task.id, scope.scope_id);
    check('one permitted request consumed one durable receipt', JSON.stringify(browser.statuses) === JSON.stringify([403, 403, 403, 403, 200]) &&
      after.scope_requests_used === before.scope_requests_used + 1 && targetAfter - targetBefore === 2,
      { statuses: browser.statuses, usedBefore: before.scope_requests_used, usedAfter: after.scope_requests_used, targetDelta: targetAfter - targetBefore });
    // A fresh second proxy has no local history. Its first request must still
    // consume from the very same task ledger rather than restarting at zero.
    secondProxy = `bba-host-proxy-${process.pid}-${randomBytes(6).toString('hex')}`;
    await docker(['run', '-d', '--rm', '--name', secondProxy, '--network', host.names.internal,
      '-e', 'TARGET_HOST=bba-target', '-e', 'TARGET_PORT=8080', '-e', 'TARGET_SCHEME=http',
      '-e', `BBA_EXPERIMENTAL_HTTP_SCOPE=${JSON.stringify(scope)}`,
      '-e', 'BBA_EXPERIMENTAL_BUDGET_SOCKET=/tmp/bba-fixture-budget.sock',
      '-v', `${path.join(ROOT, 'browser-isolation')}:/app:ro`,
      '-v', `${path.join(ROOT, 'desktop/authorized-web-scope.cjs')}:/desktop/authorized-web-scope.cjs:ro`,
      'node:22-bookworm-slim', 'node', '/app/proxy.cjs']);
    await docker(['network', 'connect', host.names.egress, secondProxy]);
    secondRelay = await startFixtureBudgetRelay(secondProxy, requestId => client.consumeScopeRequest(task.id, scope.scope_id, requestId));
    const beforeRestart = await client.scopeBudget(task.id, scope.scope_id);
    const afterRestartTargetBefore = await targetCount();
    const requestCode = "const h=require('http');const r=h.get({host:process.env.BBA_FIXTURE_PROXY,port:3128,path:'http://bba-target:8080/ok',headers:{host:'bba-target:8080'}},s=>{s.resume();s.on('end',()=>process.stdout.write(String(s.statusCode)))});r.on('error',()=>process.exit(1));";
    const secondStatus = await docker(['exec', '-e', `BBA_FIXTURE_PROXY=${secondProxy}`, host.names.browser, 'node', '-e', requestCode]);
    const afterRestartTargetAfter = await targetCount();
    const afterRestart = await client.scopeBudget(task.id, scope.scope_id);
    check('fresh container proxy consumes the existing task budget', secondStatus === '200' &&
      afterRestart.scope_requests_used === beforeRestart.scope_requests_used + 1 && afterRestartTargetAfter - afterRestartTargetBefore === 2,
      { status: secondStatus, usedBefore: beforeRestart.scope_requests_used, usedAfter: afterRestart.scope_requests_used,
        targetDelta: afterRestartTargetAfter - afterRestartTargetBefore });
    await secondRelay.close(); secondRelay = null;
    await docker(['rm', '-f', secondProxy]); secondProxy = null;
    await host.fixtureBudgetRelay.close(); host.fixtureBudgetRelay = null;
    const beforeOutage = await targetCount();
    const outage = JSON.parse(await docker(['exec', host.names.browser, 'node', '/app/scope-probe-container.cjs']));
    const afterOutage = await targetCount();
    const budgetAfterOutage = await client.scopeBudget(task.id, scope.scope_id);
    check('broker outage rejects before target contact', outage.statuses.every(value => value === 403) &&
      afterOutage - beforeOutage === 1 && budgetAfterOutage.scope_requests_used === afterRestart.scope_requests_used,
      { statuses: outage.statuses, targetDelta: afterOutage - beforeOutage, used: budgetAfterOutage.scope_requests_used });
  } catch (e) { error = String(e.message || e); check('fixture completed', false, error); }
  finally {
    if (secondRelay) await secondRelay.close();
    if (secondProxy) { try { await docker(['rm', '-f', secondProxy]); } catch {} }
    if (host) await host.close(); await owner.close();
  }
  const report = { schema: 'bba-container-persistent-budget-fixture-v1', startedAt: stamp, finishedAt: new Date().toISOString(),
    status: checks.length && checks.every(row => row.passed) ? 'passed' : 'failed', checks, error, work,
    boundary: 'Local HTTP fixture; not a production browser or vulnerability evidence. HTTPS, depth and full isolation remain gated.' };
  const reportPath = path.join(OUT, `persistent-report-${stamp}.json`);
  fs.writeFileSync(reportPath, JSON.stringify(report, null, 2), { flag: 'wx' });
  console.log(`report: ${reportPath}`);
  if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(error => { console.error(error); process.exitCode = 1; });
