'use strict';
const fs = require('node:fs'), path = require('node:path');
const { execFile } = require('node:child_process');
const { promisify } = require('node:util');
const { IsolatedBrowserHost } = require('./host.cjs');
const exec = promisify(execFile), root = path.resolve(__dirname, '..');
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const out = path.join(root, 'research/browser_isolation_scope_20261106');
const docker = async args => (await exec('docker', args, { encoding: 'utf8', windowsHide: true, timeout: 30000 })).stdout.trim();
async function main() {
  const attestation = JSON.parse(fs.readFileSync(process.env.BBA_ISOLATION_NETWORK_REPORT, 'utf8'));
  const host = new IsolatedBrowserHost({ attestation, fixtureScopedHttp: true, workspace: path.join(out, `cdp-depth-actions-${stamp}`) });
  const checks = []; let error = null;
  const check = (name, passed, detail) => { checks.push({ name, passed: Boolean(passed), detail }); console.log(`${passed ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`); };
  try {
    await host.start({ url: 'http://bba-target:8080/' });
    const state = async () => JSON.parse(await docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/state').then(r=>r.text()).then(t=>process.stdout.write(t))"]));
    const before = await state();
    const result = JSON.parse(await docker(['exec', host.names.browser, 'node', '/app/navigation-depth-fixture-agent.cjs']));
    const after = await state();
    check('two document navigations accepted and script navigation rejected', result.count === 2 && result.blocked === 1 && !result.failed, result);
    check('script navigation does not reach fixture target', (after.fixture_script_navigation_requests || 0) === (before.fixture_script_navigation_requests || 0),
      { before: before.fixture_script_navigation_requests || 0, after: after.fixture_script_navigation_requests || 0 });
    await docker(['exec', host.names.target, 'node', '-e', "fetch('http://127.0.0.1:8080/ok?from_script=1').then(r=>r.text()).then(t=>process.stdout.write(t.slice(0,2)))"]);
    const control = await state();
    check('target counter detects an unblocked control request', control.fixture_script_navigation_requests === (after.fixture_script_navigation_requests || 0) + 1,
      { control: control.fixture_script_navigation_requests });
  } catch (e) { error = String(e.message || e); check('fixture completed', false, error); }
  finally { await host.close(); }
  fs.mkdirSync(out, { recursive: true });
  const file = path.join(out, `cdp-depth-${stamp}.json`), report = { schema: 'bba-cdp-depth-fixture-v1',
    status: !error && checks.length === 3 && checks.every(item => item.passed) ? 'passed' : 'failed', checks, error,
    boundary: 'Local fixture; single CDP page only. Disconnect, popup, redirect, task revocation and durable budget remain unverified.' };
  fs.writeFileSync(file, JSON.stringify(report, null, 2), { flag: 'wx' }); console.log('report: ' + file);
  if (report.status !== 'passed') process.exitCode = 1;
}
main().catch(e => { console.error(e); process.exitCode = 1; });
