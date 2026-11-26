'use strict';
// Real container-host admission + action receipt probe.
const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');
const { execFileSync } = require('node:child_process');
const { IsolatedBrowserHost } = require('./host.cjs');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'research/browser_isolation_host_20261106');
const STAMP = new Date().toISOString().replace(/[:.]/g, '-');
const REPORT = process.env.BBA_ISOLATION_NETWORK_REPORT || path.join(ROOT, 'research/browser_isolation_container_20261106/report-2026-11-05T17-53-23-918Z.json');
const CHROME = process.env.BBA_TEST_CHROME || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const checks = [];

function check(name, passed, detail = '') {
  checks.push({ name, passed: Boolean(passed), detail: String(detail).slice(0, 800) });
  console.log(`${passed ? 'PASS' : 'FAIL'} ${name}${detail ? ` · ${detail}` : ''}`);
}
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

async function main() {
  fs.mkdirSync(OUT, { recursive: true });
  const attestation = JSON.parse(fs.readFileSync(REPORT, 'utf8'));
  const host = new IsolatedBrowserHost({ attestation, workspace: path.join(OUT, 'actions-' + STAMP) });
  let chrome = null;
  try {
    await host.start();
    check('isolated host started', true, host.names.browser);
    const imageIds = Object.fromEntries(['browser', 'proxy', 'target'].map(role => {
      const value = execFileSync('docker', ['inspect', '--format', '{{.Image}}', host.names[role]], { encoding: 'utf8', windowsHide: true }).trim();
      if (!/^sha256:[0-9a-f]{64}$/.test(value)) throw Error('fixture_runtime_image_identity_invalid');
      return [role, value];
    }));
    const testedImages = attestation.topology?.imageIds;
    check('runtime images match the network fixture', ['browser', 'proxy', 'target'].every(role => imageIds[role] === testedImages?.[role]));
    const routes = await host.browserRoutes();
    check('browser has no default route', !/^default\s/m.test(routes), routes.replace(/\s+/g, ' ').slice(0, 200));

    const invalid = new IsolatedBrowserHost({ attestation: null, workspace: path.join(OUT, 'denied-' + STAMP) });
    let denied = false;
    try { await invalid.open('https://example.test'); } catch (error) { denied = error.message === 'external_browser_automation_requires_network_isolation'; }
    check('external open without attestation is denied', denied, '');

    const opened = await host.open('http://bba-target:8080/');
    check('host opens the external-like target through the proxy', opened.url === 'http://bba-target:8080/' && opened.title === 'Container isolation fixture', JSON.stringify({ url: opened.url, title: opened.title }));

    const clicked = await host.act({ type: 'click', selector: '#click-target' });
    check('bounded click action returns a receipt', clicked.ok === true && /clicked/.test(clicked.text) && clicked.trusted?.click === true,
      JSON.stringify({ text: clicked.text.slice(0, 80), trusted: clicked.trusted }));
    const filled = await host.act({ type: 'fill', selector: '#fill-target', value: 'fixture-value' });
    check('bounded fill action returns a receipt', filled.ok === true && /filled:fixture-value/.test(filled.text) && filled.trusted?.input === true,
      JSON.stringify({ text: filled.text.slice(0, 120), trusted: filled.trusted }));
    const shot = await host.screenshot();
    check('screenshot is captured and hashed', Boolean(shot.screenshot_sha256) && shot.screenshot_bytes > 1000,
      `${shot.screenshot_bytes} bytes ${shot.screenshot_sha256}`);

    const targetUdpBefore = await host.targetUdpCount();
    // The target page __probe uses stun:bba-target:9999; browser has no route to egress.
    await host.act({ type: 'probe' });
    const targetUdpAfterBrowser = await host.targetUdpCount();
    check('browser cannot send WebRTC UDP to the egress target', targetUdpAfterBrowser === targetUdpBefore,
      `${targetUdpBefore} -> ${targetUdpAfterBrowser}`);

    const port = host.targetUdpHostPort;
    check('target UDP is published for the positive control', Number.isInteger(port), String(port));
    chrome = await require('playwright').chromium.launch({ executablePath: CHROME, headless: true, args: ['--no-proxy-server'] });
    const page = await chrome.newPage();
    await page.goto('about:blank');
    await page.evaluate(udpPort => new Promise(resolve => {
      let peer;
      try {
        peer = new RTCPeerConnection({ iceServers: [{ urls: `stun:127.0.0.1:${udpPort}` }] });
        peer.createDataChannel('control');
        peer.createOffer().then(offer => peer.setLocalDescription(offer)).then(() =>
          setTimeout(() => { try { peer.close(); } catch {} resolve(); }, 2000));
      } catch { resolve(); }
    }), port);
    await sleep(1000);
    const targetUdpAfterControl = await host.targetUdpCount();
    check('host control Chrome reaches the egress target UDP', targetUdpAfterControl > targetUdpAfterBrowser,
      `${targetUdpAfterBrowser} -> ${targetUdpAfterControl}`);

    const report = {
      schema: 'bba-browser-isolation-host-v1', startedAt: STAMP, finishedAt: new Date().toISOString(),
      status: checks.every(row => row.passed) ? 'passed' : 'failed',
      topology: { browser: host.names.browser, proxy: host.names.proxy, target: host.names.target,
        internal: host.names.internal, egress: host.names.egress, targetUdpHostPort: port, imageIds },
      receipts: { opened, clicked, filled, shot, browserRoutes: routes },
      checks,
    };
    const reportPath = path.join(OUT, `report-${STAMP}.json`);
    fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
    console.log(`\n${report.status.toUpperCase()} ${checks.filter(row => row.passed).length}/${checks.length}`);
    console.log(`report: ${reportPath}`);
    process.exitCode = report.status === 'passed' ? 0 : 1;
  } catch (error) {
    console.error(error);
    check('host probe completed', false, error.message);
    fs.writeFileSync(path.join(OUT, `failed-${STAMP}.json`), JSON.stringify({ schema: 'bba-browser-isolation-host-v1', status: 'failed', error: error.message, checks }, null, 2));
    process.exitCode = 1;
  } finally {
    if (chrome) await chrome.close().catch(() => {});
    await host.close();
  }
}
main();
