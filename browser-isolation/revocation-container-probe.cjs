'use strict';
// Local fixture only: actual Docker browser, simulated task state, no task evidence.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const { execFileSync } = require('node:child_process');
const { IsolatedBrowserHost } = require('./host.cjs');
const { createIsolatedBrowserService } = require('./host-service.cjs');

async function main() {
  if (!process.env.BBA_ISOLATION_NETWORK_REPORT || !process.env.BBA_ISOLATION_HOST_REPORT) throw Error('fixture_configuration_missing');
  const network = JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_NETWORK_REPORT, 'utf8'));
  const hostReport = JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_HOST_REPORT, 'utf8'));
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-revocation-fixture-'));
  const host = new IsolatedBrowserHost({ attestation: network, workspace: work, fixtureScopedHttp: true });
  const taskId = randomUUID(); let status = 'created';
  const task = () => ({ id: taskId, target_origin: 'http://bba-target:8080', lane_mode: 'website_only', status });
  const service = createIsolatedBrowserService({ host, fixtureAdmission: ({ task: row, url }) =>
    row.id === taskId && url === 'http://bba-target:8080/', fetchTask: async id => id === taskId ? task() : null });
  const checks = []; const check = (name, passed) => { checks.push({ name, passed: !!passed }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name}`); };
  let error = null;
  try {
    const { origin, token } = await service.start();
    const call = async (route, body) => { const response = await fetch(origin + route, { method: 'POST',
      headers: { 'content-type': 'application/json', 'x-bba-isolation-token': token }, body: JSON.stringify(body) });
      return { status: response.status, value: await response.json() }; };
    const opened = await call('/open', { taskId, url: 'http://bba-target:8080/', hostReport });
    check('actual container browser opened local fixture', opened.status === 200 && host.started);
    const action = await call('/act', { type: 'click', selector: '#click-target' });
    check('action executed while task active', action.status === 200 && action.value.trusted?.click === true);
    status = 'cancelled';
    const denied = await call('/act', { type: 'click', selector: '#click-target' });
    check('revoked task denies action and closes host', denied.value.error === 'browser_task_authorization_changed' && !host.started && !service.state.opened);
  } catch { error = 'revocation_fixture_failed'; check('fixture completed', false); }
  finally { await service.close(); await host.close(); }
  const names = Object.values(host.names);
  const all = execFileSync('docker', ['ps', '-a', '--format', '{{.Names}}'], { encoding: 'utf8', windowsHide: true }).split(/\r?\n/);
  const networks = execFileSync('docker', ['network', 'ls', '--format', '{{.Name}}'], { encoding: 'utf8', windowsHide: true }).split(/\r?\n/);
  check('fixture containers and networks removed', names.every(name => !all.includes(name) && !networks.includes(name)));
  const out = path.join(__dirname, '../research/browser_isolation_host_20261106'); fs.mkdirSync(out, { recursive: true });
  const reportPath = path.join(out, `revocation-${new Date().toISOString().replace(/[:.]/g, '-')}.json`);
  const report = { schema: 'bba-container-revocation-fixture-v1', status: checks.every(x => x.passed) && !error ? 'passed' : 'failed', checks, error,
    boundary: 'Real local fixture containers with simulated task state; not production authorization or vulnerability evidence.', work };
  fs.writeFileSync(reportPath, JSON.stringify(report, null, 2), { flag: 'wx' });
  console.log('report: ' + reportPath); if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(() => { console.error('fixture_start_failed'); process.exitCode = 1; });
