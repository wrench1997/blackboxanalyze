'use strict';
// Real Chromium + isolated fixed local fixture. This does not enable the
// product gate or establish navigation accounting for arbitrary clients.
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const { IsolatedBrowserHost } = require('./host.cjs');
const root = path.resolve(__dirname, '..');
const out = path.join(root, 'research/browser_isolation_scope_20261106');
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const checks = [];
const check = (name, passed, detail) => { checks.push({ name, passed: Boolean(passed), detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
const docker = args => execFileSync('docker', args, { encoding: 'utf8', windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] }).trim();
async function main() {
  const attestation = JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_NETWORK_REPORT, 'utf8'));
  const host = new IsolatedBrowserHost({ attestation, fixtureScopedHttp: true, workspace: path.join(out, `depth-actions-${stamp}`) });
  let error = null;
  try {
    await host.start({ url: 'http://bba-target:8080/' });
    await host.open('http://bba-target:8080/');
    for (let i = 0; i < 4; i++) await host.act({ type: 'navigate', url: 'http://bba-target:8080/ok' });
    const before = JSON.parse(docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/state').then(r=>r.text()).then(t=>process.stdout.write(t))"])).http;
    const prior = await host.proxyState();
    await host.act({ type: 'navigate', url: 'http://bba-target:8080/ok' });
    const after = JSON.parse(docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/state').then(r=>r.text()).then(t=>process.stdout.write(t))"])).http;
    const later = await host.proxyState();
    check('initial page and four navigations consume the limit', prior.scope?.documents === 5, prior.scope);
    check('next navigation is rejected before the target', later.denied > prior.denied && after - before === 1,
      { denied_before: prior.denied, denied_after: later.denied, target_delta_including_state_read: after - before });
  } catch (e) { error = String(e.message || e); check('fixture completed', false, error); }
  finally { await host.close(); }
  fs.mkdirSync(out, { recursive: true });
  const file = path.join(out, `depth-${stamp}.json`);
  const report = { schema: 'bba-scoped-depth-fixture-v1', status: !error && checks.length === 2 && checks.every(row => row.passed) ? 'passed' : 'failed', checks, error,
    boundary: 'Local fixture Chromium only; process-local count based on Fetch Metadata, not production isolation or vulnerability evidence.' };
  fs.writeFileSync(file, JSON.stringify(report, null, 2), { flag: 'wx' }); console.log('report: ' + file);
  if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(error => { console.error(error); process.exitCode = 1; });
