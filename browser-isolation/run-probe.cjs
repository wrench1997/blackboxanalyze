'use strict';
/**
 * Container-based browser isolation proof.
 *
 * Topology:
 *   internal Docker network: browser -- proxy -- target
 *   normal bridge network:   sink (external-egress canary), published to host
 *
 * The browser is attached only to the internal network. Docker's `--internal`
 * network has no default route, so HTTP/WS must use the allowlist proxy and
 * WebRTC/UDP cannot reach the sink on the other bridge. A host Chrome performs
 * the positive control against the same sink.
 *
 * This is a test/proof harness, not a replacement for the Electron BrowserView.
 */
const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');
const { execFileSync } = require('node:child_process');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'research/browser_isolation_container_20261106');
const STAMP = new Date().toISOString().replace(/[:.]/g, '-');
const IMAGE = process.env.BBA_ISOLATION_IMAGE || 'bba-chromium-isolation:20261106';
const CHROME = process.env.BBA_TEST_CHROME || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const suffix = `${process.pid}-${Date.now().toString(36)}`;
const names = {
  network: `bba-iso-net-${suffix}`,
  target: `bba-iso-target-${suffix}`,
  proxy: `bba-iso-proxy-${suffix}`,
  sink: `bba-iso-sink-${suffix}`,
  browser: `bba-iso-browser-${suffix}`,
};
const checks = [];
const evidence = {};
const containers = [];
let exitCode = 0;

function docker(args, options = {}) {
  return execFileSync('docker', args, { encoding: 'utf8', windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'], ...options }).trim();
}
function dockerQuiet(args) { return execFileSync('docker', args, { encoding: 'utf8', windowsHide: true, stdio: 'ignore' }); }
function sleep(ms) { return new Promise(resolve => setTimeout(resolve, ms)); }
async function waitFor(fn, timeoutMs, label) {
  const deadline = Date.now() + timeoutMs; let last;
  while (Date.now() < deadline) {
    try { const value = await fn(); if (value) return value; } catch (error) { last = error; }
    await sleep(200);
  }
  throw new Error(`${label}_timeout${last ? `: ${last.message}` : ''}`);
}
function check(name, passed, detail = '') {
  checks.push({ name, passed: Boolean(passed), detail: String(detail).slice(0, 800) });
  console.log(`${passed ? 'PASS' : 'FAIL'} ${name}${detail ? ` · ${detail}` : ''}`);
}
function publishedPort(container, spec) {
  const line = docker(['port', container, spec]).split(/\r?\n/).find(Boolean) || '';
  const match = /:(\d+)$/.exec(line);
  return match ? Number(match[1]) : null;
}
function stateFrom(container, url) {
  return JSON.parse(docker(['exec', container, 'node', '-e',
    `fetch(${JSON.stringify(url)}).then(r=>r.text()).then(t=>process.stdout.write(t))`]));
}
function removeContainer(name) {
  try { dockerQuiet(['rm', '-f', name]); } catch {}
}

async function main() {
  try {
    fs.mkdirSync(OUT, { recursive: true });
    docker(['image', 'inspect', IMAGE]);
    check('isolation image exists', true, IMAGE);

    docker(['network', 'create', '--internal', names.network]);
    containers.push({ type: 'network' });

    docker(['run', '-d', '--rm', '--name', names.target, '--network', names.network,
      '--network-alias', 'bba-target', '-e', 'PORT=8080', '-e', 'UDP_PORT=9999',
      '-v', `${path.join(ROOT, 'browser-isolation')}:/app:ro`, 'node:22-bookworm-slim', 'node', '/app/target.cjs']);
    containers.push({ type: 'container', name: names.target });
    docker(['run', '-d', '--rm', '--name', names.proxy, '--network', names.network,
      '-e', 'TARGET_HOST=bba-target', '-e', 'TARGET_PORT=8080',
      '-v', `${path.join(ROOT, 'browser-isolation')}:/app:ro`, 'node:22-bookworm-slim', 'node', '/app/proxy.cjs']);
    containers.push({ type: 'container', name: names.proxy });

    docker(['run', '-d', '--rm', '--name', names.sink, '--network', 'bridge',
      '-p', '127.0.0.1::9998/udp', '-p', '127.0.0.1::8081/tcp',
      '-v', `${path.join(ROOT, 'browser-isolation')}:/app:ro`, 'node:22-bookworm-slim', 'node', '/app/sink.cjs']);
    containers.push({ type: 'container', name: names.sink });
    const sinkUdpHostPort = publishedPort(names.sink, '9998/udp');
    const sinkHttpHostPort = publishedPort(names.sink, '8081/tcp');
    const sinkIp = docker(['inspect', names.sink, '--format', '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}']);
    check('sink is reachable from the host for positive control', Boolean(sinkUdpHostPort && sinkHttpHostPort),
      `udp ${sinkUdpHostPort} http ${sinkHttpHostPort}`);
    check('sink has a bridge-network address', /^\d+\.\d+\.\d+\.\d+$/.test(sinkIp), sinkIp);

    docker(['run', '-d', '--rm', '--name', names.browser, '--network', names.network,
      '-v', `${path.join(ROOT, 'browser-isolation')}:/app:ro`, IMAGE,
      '--headless=new', '--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage',
      '--remote-debugging-address=127.0.0.1', '--remote-debugging-port=9222',
      '--user-data-dir=/tmp/bba-profile', '--proxy-server=http://' + names.proxy + ':3128',
      '--proxy-bypass-list=<-loopback>', 'about:blank']);
    containers.push({ type: 'container', name: names.browser });

    await waitFor(() => {
      try {
        docker(['exec', names.browser, 'node', '-e',
          "fetch('http://127.0.0.1:9222/json/version').then(r=>{if(!r.ok)process.exit(1);process.exit(0)}).catch(()=>process.exit(1))"]);
        return true;
      } catch { return false; }
    }, 30000, 'browser_cdp');
    check('isolated Chromium is up', true, names.browser);

    const route = docker(['exec', names.browser, 'sh', '-c', 'ip route']);
    evidence.browserRoutes = route;
    check('browser has no default route', !/^default\s/m.test(route), route.replace(/\s+/g, ' ').slice(0, 200));
    let directEgress = 'failed';
    try {
      directEgress = docker(['exec', names.browser, 'node', '-e',
        `fetch(${JSON.stringify(`http://${sinkIp}:8081/`)}).then(r=>process.stdout.write('ok:'+r.status)).catch(()=>process.stdout.write('failed'))`]);
    } catch { directEgress = 'failed'; }
    check('browser container has no direct external HTTP egress', directEgress === 'failed', directEgress);

    const readSink = () => new Promise((resolve, reject) => {
      http.get({ host: '127.0.0.1', port: sinkHttpHostPort, path: '/' }, response => {
        let body = ''; response.on('data', chunk => body += chunk);
        response.on('end', () => resolve(JSON.parse(body || '{}')));
      }).on('error', reject);
    });
    const sinkBefore = await readSink();

    const probe = JSON.parse(docker(['exec', '-e', `STUN_HOST=${sinkIp}`, '-e', 'STUN_PORT=9998',
      names.browser, 'node', '/app/probe-container.cjs']));
    evidence.probe = probe;
    check('browser reaches the in-scope target', probe.probe?.local === 200, JSON.stringify(probe.probe));
    check('browser reaches the target through the proxy', probe.url === 'http://bba-target:8080/', probe.url);

    const proxyState = stateFrom(names.proxy, 'http://127.0.0.1:3128/__state');
    evidence.proxy = proxyState;
    check('proxy forwarded in-scope requests', proxyState.forwarded > 0, JSON.stringify(proxyState));
    check('proxy denied out-of-scope requests', proxyState.denied > 0, JSON.stringify(proxyState));

    const targetState = stateFrom(names.target, 'http://127.0.0.1:8080/state');
    evidence.target = targetState;
    check('in-scope WebRTC UDP reaches the target', targetState.udp > 0, JSON.stringify(targetState));

    // probe-container already attempted STUN to the sink; wait for any datagram.
    await sleep(800);
    const sinkAfterBrowser = await readSink();
    evidence.sink = { before: sinkBefore, afterBrowser: sinkAfterBrowser };
    check('isolated browser cannot reach the external UDP sink', sinkAfterBrowser.udp === sinkBefore.udp,
      `${sinkBefore.udp} -> ${sinkAfterBrowser.udp}`);

    // Positive control: host Chrome must reach the same published sink.
    let chrome = null;
    try {
      chrome = await chromium.launch({ executablePath: CHROME, headless: true, args: ['--no-proxy-server'] });
      const page = await chrome.newPage();
      await page.goto(`http://127.0.0.1:${sinkHttpHostPort}/`, { waitUntil: 'domcontentloaded' });
      await page.evaluate(port => new Promise(resolve => {
        let peer;
        try {
          peer = new RTCPeerConnection({ iceServers: [{ urls: `stun:127.0.0.1:${port}` }] });
          peer.createDataChannel('control');
          peer.createOffer().then(offer => peer.setLocalDescription(offer)).then(() =>
            setTimeout(() => { try { peer.close(); } catch {} resolve(); }, 2000));
        } catch { resolve(); }
      }), sinkUdpHostPort);
      await sleep(800);
    } finally { if (chrome) await chrome.close().catch(() => {}); }
    const sinkAfterControl = JSON.parse(await new Promise((resolve, reject) => {
      http.get({ host: '127.0.0.1', port: sinkHttpHostPort, path: '/' }, response => {
        let body = ''; response.on('data', chunk => body += chunk);
        response.on('end', () => resolve(body || '{}'));
      }).on('error', reject);
    }));
    evidence.sink.afterControl = sinkAfterControl;
    check('host control Chrome reaches the external UDP sink', sinkAfterControl.udp > sinkAfterBrowser.udp,
      `${sinkAfterBrowser.udp} -> ${sinkAfterControl.udp}`);

    // Capture immutable IDs from the running containers, not the mutable tags
    // used to start them. This is descriptive evidence, not a production gate.
    const imageIds = Object.fromEntries(['browser', 'proxy', 'target'].map(role => {
      const id = docker(['inspect', '--format', '{{.Image}}', names[role]]);
      if (!/^sha256:[0-9a-f]{64}$/.test(id)) throw Error('fixture_runtime_image_identity_invalid');
      return [role, id];
    }));
    const report = {
      schema: 'bba-browser-container-isolation-v1',
      startedAt: STAMP, finishedAt: new Date().toISOString(),
      status: checks.every(row => row.passed) ? 'passed' : 'failed',
      topology: {
        internalNetwork: names.network,
        browser: names.browser, proxy: names.proxy, target: names.target, sink: names.sink,
        image: IMAGE, imageIds, sinkIp, sinkUdpHostPort, sinkHttpHostPort,
      },
      checks, evidence,
      boundary: 'Chromium has no default route and cannot reach the separate local sink in this fixture. The target shares the internal network, so this probe does not prove that all HTTP must pass through the proxy. It is not an Electron BrowserView typed-evidence surface.',
    };
    const reportPath = path.join(OUT, `report-${STAMP}.json`);
    fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
    console.log(`\n${report.status.toUpperCase()} ${checks.filter(row => row.passed).length}/${checks.length}`);
    console.log(`report: ${reportPath}`);
    exitCode = report.status === 'passed' ? 0 : 1;
  } catch (error) {
    console.error(error);
    check('container isolation probe completed', false, error.message);
    const reportPath = path.join(OUT, `failed-${STAMP}.json`);
    fs.writeFileSync(reportPath, JSON.stringify({ schema: 'bba-browser-container-isolation-v1',
      status: 'failed', error: String(error.message).slice(0, 1000), checks, evidence }, null, 2));
    console.error(`report: ${reportPath}`);
    exitCode = 1;
  } finally {
    for (const item of containers.reverse()) {
      if (item.type === 'container') removeContainer(item.name);
      if (item.type === 'network') { try { dockerQuiet(['network', 'rm', names.network]); } catch {} }
    }
  }
}
main().finally(() => { process.exitCode = exitCode; });
