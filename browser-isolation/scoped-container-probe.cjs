'use strict';
// Local fixture only: no external URL is accepted, and all resources are owned.
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const { IsolatedBrowserHost } = require('./host.cjs');
const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'research/browser_isolation_scope_20261106');
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const reportPath = path.join(OUT, `report-${stamp}.json`);
const checks = [];
const check = (name, passed, detail) => { checks.push({ name, passed: Boolean(passed), detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
const docker = args => execFileSync('docker', args, { encoding: 'utf8', windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] }).trim();

async function main() {
  fs.mkdirSync(OUT, { recursive: true });
  const networkReport = process.env.BBA_ISOLATION_NETWORK_REPORT;
  if (!networkReport) throw Error('fixture_network_report_required');
  const attestation = JSON.parse(fs.readFileSync(networkReport, 'utf8'));
  const host = new IsolatedBrowserHost({ attestation, fixtureScopedHttp: true, workspace: path.join(OUT, `actions-${stamp}`) });
  let error = null;
  try {
    await host.start({ url: 'http://bba-target:8080/' });
    const opened = await host.open('http://bba-target:8080/');
    check('fixture page opened through scoped proxy', opened.url === 'http://bba-target:8080/', opened.url);
    const targetCount = () => JSON.parse(docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/state').then(r=>r.text()).then(t=>process.stdout.write(t))"])).http;
    const before = targetCount();
    const result = JSON.parse(docker(['exec', host.names.browser, 'node', '/app/scope-probe-container.cjs']));
    const after = targetCount();
    check('browser blocked excluded paths, sensitive query and POST', JSON.stringify(result.statuses) === JSON.stringify([403, 403, 403, 403, 200]), result.statuses);
    // The final /state read itself increments the fixture's count by one.
    check('only allowed browser request reached target', after - before === 2, { before, after });
    const snapshot = await host.proxyState();
    check('scoped proxy counted rejected requests', snapshot.denied >= 4 && snapshot.scope?.used >= 1, snapshot);
    const remaining = 20 - snapshot.scope.used;
    if (!Number.isInteger(remaining) || remaining < 1 || remaining > 20) throw Error('fixture_budget_state_invalid');
    const beforeBudget = targetCount();
    const budget = JSON.parse(docker(['exec', '-e', `BBA_BUDGET_COUNT=${remaining}`, host.names.browser, 'node', '/app/scope-probe-container.cjs']));
    const afterBudget = targetCount();
    const lastSnapshot = await host.proxyState();
    check('browser exhausts its process-local request budget', budget.statuses[4] === 200 &&
      budget.budget.length === remaining && budget.budget.slice(0, -1).every(code => code === 200) &&
      budget.budget.at(-1) === 403 && lastSnapshot.scope?.used === 20,
      { remaining, responses: budget.budget, used: lastSnapshot.scope?.used });
    check('request over budget never reaches target', afterBudget - beforeBudget === remaining + 1,
      { before: beforeBudget, after: afterBudget });
  } catch (e) { error = String(e.message || e); check('fixture completed', false, error); }
  finally { await host.close(); }
  const report = { schema: 'bba-container-scoped-http-fixture-v1', startedAt: stamp, finishedAt: new Date().toISOString(),
    status: checks.length && checks.every(row => row.passed) ? 'passed' : 'failed', checks, error,
    boundary: 'Local fixture only. HTTP scope budget is process-local; HTTPS, persistent task accounting, depth and production admission remain unavailable. No vulnerability evidence.' };
  fs.writeFileSync(reportPath, JSON.stringify(report, null, 2), { flag: 'wx' });
  console.log(`report: ${reportPath}`);
  if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(error => { console.error(error); process.exitCode = 1; });
