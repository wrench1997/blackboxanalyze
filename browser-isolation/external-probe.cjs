'use strict';
// External-mode probe: the proxy target is a non-fixture hostname on the
// egress network. The browser has no route to that network; it must use the
// allowlist proxy.
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const { IsolatedBrowserHost } = require('./host.cjs');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'research/browser_isolation_external_20261106');
const STAMP = new Date().toISOString().replace(/[:.]/g, '-');
const REPORT = path.join(ROOT, 'research/browser_isolation_container_20261106/report-2026-11-05T17-53-23-918Z.json');
const checks = [];
const targetName = `bba-external-target-${process.pid}-${Date.now().toString(36)}`;

function docker(args) { return execFileSync('docker', args, { encoding: 'utf8', windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] }).trim(); }
function quiet(args) { try { execFileSync('docker', args, { windowsHide: true, stdio: 'ignore' }); } catch {} }
function check(name, passed, detail = '') {
  checks.push({ name, passed: Boolean(passed), detail: String(detail).slice(0, 800) });
  console.log(`${passed ? 'PASS' : 'FAIL'} ${name}${detail ? ` · ${detail}` : ''}`);
}

async function main() {
  fs.mkdirSync(OUT, { recursive: true });
  const origin = 'http://external-target:8080';
  const host = new IsolatedBrowserHost({ attestation: JSON.parse(fs.readFileSync(REPORT, 'utf8')),
    workspace: path.join(OUT, 'actions-' + STAMP) });
  let targetStarted = false;
  try {
    await host.start({ url: origin + '/' });
    check('external mode starts without a fixture target', host.mode === 'external' && host.targetUdpHostPort === null, host.mode);

    docker(['run', '-d', '--rm', '--name', targetName, '--network', host.names.egress,
      '--network-alias', 'external-target', '-e', 'PORT=8080',
      '-v', `${__dirname}:/app:ro`, 'node:22-bookworm-slim', 'node', '/app/target.cjs']);
    targetStarted = true;

    const routes = await host.browserRoutes();
    check('external-mode browser has no default route', !/^default\s/m.test(routes), routes.replace(/\s+/g, ' ').slice(0, 160));

    const opened = await host.open(origin + '/');
    check('external-mode open reaches the external target through the proxy',
      opened.url === origin + '/' && opened.title === 'Container isolation fixture', JSON.stringify({ url: opened.url, title: opened.title }));

    const clicked = await host.act({ type: 'click', selector: '#click-target' });
    check('external-mode click is trusted', clicked.trusted?.click === true, JSON.stringify(clicked.trusted));
    const filled = await host.act({ type: 'fill', selector: '#fill-target', value: 'external-value' });
    check('external-mode fill is trusted', filled.trusted?.input === true, JSON.stringify(filled.trusted));
    const shot = await host.screenshot();
    check('external-mode screenshot is hashed', /^[0-9a-f]{64}$/.test(shot.screenshot_sha256 || '') && shot.screenshot_bytes > 1000,
      `${shot.screenshot_bytes} ${shot.screenshot_sha256}`);

    await host.act({ type: 'navigate', url: 'http://denied.example/' });
    const proxy = await host.proxyState();
    check('proxy denies an origin outside the task target', proxy.denied >= 1 && proxy.forwarded >= 1,
      JSON.stringify(proxy));

    const report = { schema: 'bba-browser-isolation-external-v1', startedAt: STAMP, finishedAt: new Date().toISOString(),
      status: checks.every(row => row.passed) ? 'passed' : 'failed',
      target: { origin, mode: host.mode, fixture_target: false },
      checks };
    const reportPath = path.join(OUT, `report-${STAMP}.json`);
    fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
    console.log(`\n${report.status.toUpperCase()} ${checks.filter(row => row.passed).length}/${checks.length}`);
    console.log(`report: ${reportPath}`);
    process.exitCode = report.status === 'passed' ? 0 : 1;
  } catch (error) {
    console.error(error);
    check('external-mode probe completed', false, error.message);
    fs.writeFileSync(path.join(OUT, `failed-${STAMP}.json`), JSON.stringify({ schema: 'bba-browser-isolation-external-v1', status: 'failed', error: error.message, checks }, null, 2));
    process.exitCode = 1;
  } finally {
    if (targetStarted) quiet(['rm', '-f', targetName]);
    await host.close();
  }
}
main();
