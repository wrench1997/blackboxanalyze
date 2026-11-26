'use strict';
// HTTPS CONNECT probe. The target is TLS with a self-signed external-target
// certificate; Chromium runs with --ignore-certificate-errors for this test
// only. The proxy must tunnel CONNECT to the allowlisted host:port.
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const { IsolatedBrowserHost } = require('./host.cjs');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'research/browser_isolation_tls_20261106');
const STAMP = new Date().toISOString().replace(/[:.]/g, '-');
const REPORT = path.join(ROOT, 'research/browser_isolation_container_20261106/report-2026-11-05T17-53-23-918Z.json');
const checks = [];
const targetName = `bba-tls-target-${process.pid}-${Date.now().toString(36)}`;

function docker(args) { return execFileSync('docker', args, { encoding: 'utf8', windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] }).trim(); }
function quiet(args) { try { execFileSync('docker', args, { windowsHide: true, stdio: 'ignore' }); } catch {} }
function check(name, passed, detail = '') {
  checks.push({ name, passed: Boolean(passed), detail: String(detail).slice(0, 800) });
  console.log(`${passed ? 'PASS' : 'FAIL'} ${name}${detail ? ` · ${detail}` : ''}`);
}

async function main() {
  fs.mkdirSync(OUT, { recursive: true });
  const origin = 'https://external-target:8443';
  const host = new IsolatedBrowserHost({ attestation: JSON.parse(fs.readFileSync(REPORT, 'utf8')),
    workspace: path.join(OUT, 'actions-' + STAMP), ignoreCertificateErrors: true });
  let targetStarted = false;
  try {
    await host.start({ url: origin + '/' });
    check('TLS external mode starts without a fixture target', host.mode === 'external', host.mode);

    docker(['run', '-d', '--rm', '--name', targetName, '--network', host.names.egress,
      '--network-alias', 'external-target', '-e', 'PORT=8443',
      '-e', 'TLS_CERT=/certs/external-target.crt', '-e', 'TLS_KEY=/certs/external-target.key',
      '-v', `${__dirname}:/app:ro`, '-v', `${path.join(__dirname, 'tls')}:/certs:ro`,
      'node:22-bookworm-slim', 'node', '/app/target.cjs']);
    targetStarted = true;

    const routes = await host.browserRoutes();
    check('TLS browser has no default route', !/^default\s/m.test(routes), routes.replace(/\s+/g, ' ').slice(0, 160));

    const opened = await host.open(origin + '/');
    check('HTTPS CONNECT opens the allowlisted TLS target', opened.url === origin + '/' && opened.title === 'Container isolation fixture',
      JSON.stringify({ url: opened.url, title: opened.title }));

    const clicked = await host.act({ type: 'click', selector: '#click-target' });
    check('HTTPS target click is trusted', clicked.trusted?.click === true, JSON.stringify(clicked.trusted));
    const shot = await host.screenshot();
    check('HTTPS target screenshot is hashed', /^[0-9a-f]{64}$/.test(shot.screenshot_sha256 || '') && shot.screenshot_bytes > 1000,
      `${shot.screenshot_bytes} ${shot.screenshot_sha256}`);

    const before = await host.proxyState();
    await host.act({ type: 'navigate', url: 'https://denied.example/' });
    const after = await host.proxyState();
    check('CONNECT to an origin outside the task target is denied', after.denied > before.denied,
      JSON.stringify({ before, after }));

    const report = { schema: 'bba-browser-isolation-tls-v1', startedAt: STAMP, finishedAt: new Date().toISOString(),
      status: checks.every(row => row.passed) ? 'passed' : 'failed',
      target: { origin, tls: true, fixture_target: false, ignore_certificate_errors: true },
      checks };
    const reportPath = path.join(OUT, `report-${STAMP}.json`);
    fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
    console.log(`\n${report.status.toUpperCase()} ${checks.filter(row => row.passed).length}/${checks.length}`);
    console.log(`report: ${reportPath}`);
    process.exitCode = report.status === 'passed' ? 0 : 1;
  } catch (error) {
    console.error(error);
    check('TLS probe completed', false, error.message);
    fs.writeFileSync(path.join(OUT, `failed-${STAMP}.json`), JSON.stringify({ schema: 'bba-browser-isolation-tls-v1', status: 'failed', error: error.message, checks }, null, 2));
    process.exitCode = 1;
  } finally {
    if (targetStarted) quiet(['rm', '-f', targetName]);
    await host.close();
  }
}
main();
