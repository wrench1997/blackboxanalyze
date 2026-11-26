'use strict';

// Disposable Electron integration probe for the real task-local HTTPS proxy path.
// The status-card window is checked through rendered DOM geometry and computed styles;
// this E2E never captures or writes screenshots.
// All sockets are loopback-only and the report contains booleans and counters,
// never request URLs beyond the fixture route or request/response bodies.

const { app, BrowserWindow, ipcMain, session } = require('electron');
const { randomBytes, randomUUID, webcrypto } = require('node:crypto');
const fs = require('node:fs');
const https = require('node:https');
const path = require('node:path');
const { targetURL } = require('../../policy.cjs');
const { generateLoopbackMitmCertificate } = require('../../loopback-mitm-cert.cjs');
const { attachTaskLocalProxySession } = require('../../task-local-proxy-session.cjs');
const x509 = require('@peculiar/x509');

const resultPath = process.argv[2];
const profilePath = process.argv[3];
const FIXTURE_PORTS = [19793, 19791, 18762, 18761];
let upstream;
let window;
let uiWindow;
let targetContents;
let proxy;
let observations = [];
let navigationFailure = null;
let externalBlockedRequests = 0;

ipcMain.handle('workbench', (_event, action) => action === 'health'
  ? { online: false, task_api: { status: 'offline', planner_contract_status: 'unknown' } }
  : null);

function readBody(request, limit = 4096) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    request.on('data', chunk => {
      size += chunk.length;
      if (size > limit) {
        reject(new Error('fixture_body_too_large'));
        request.destroy();
        return;
      }
      chunks.push(chunk);
    });
    request.on('end', () => resolve(Buffer.concat(chunks, size).toString('utf8')));
    request.on('error', reject);
  });
}

async function listenOnAllowedPort(server) {
  for (const port of FIXTURE_PORTS) {
    try {
      await new Promise((resolve, reject) => {
        const onError = error => { server.off('listening', onListen); reject(error); };
        const onListen = () => { server.off('error', onError); resolve(); };
        server.once('error', onError);
        server.once('listening', onListen);
        server.listen({ host: '127.0.0.1', port, exclusive: true });
      });
      return port;
    } catch (error) {
      if (error?.code !== 'EADDRINUSE') throw error;
    }
  }
  throw new Error('no_authorized_fixture_port_available');
}

function closeServer(server) {
  return new Promise(resolve => {
    if (!server?.listening) return resolve();
    server.close(() => resolve());
  });
}

function pemBlock(label, bytes) {
  const base64 = Buffer.from(bytes).toString('base64');
  return `-----BEGIN ${label}-----\n${base64.match(/.{1,64}/g).join('\n')}\n-----END ${label}-----\n`;
}

async function generateFixtureServerChain() {
  const algorithm = {
    name: 'RSASSA-PKCS1-v1_5', hash: 'SHA-256',
    publicExponent: new Uint8Array([1, 0, 1]), modulusLength: 2048,
  };
  const now = Date.now();
  const caKeys = await webcrypto.subtle.generateKey(algorithm, true, ['sign', 'verify']);
  const ca = await x509.X509CertificateGenerator.createSelfSigned({
    serialNumber: randomBytes(16).toString('hex'), name: 'CN=BBA Temporary Fixture Root',
    notBefore: new Date(now - 60_000), notAfter: new Date(now + 60 * 60_000),
    signingAlgorithm: algorithm, keys: caKeys,
    extensions: [
      new x509.BasicConstraintsExtension(true, 0, true),
      new x509.KeyUsagesExtension(x509.KeyUsageFlags.keyCertSign | x509.KeyUsageFlags.cRLSign, true),
      await x509.SubjectKeyIdentifierExtension.create(caKeys.publicKey),
    ],
  });
  const serverKeys = await webcrypto.subtle.generateKey(algorithm, true, ['sign', 'verify']);
  const leaf = await x509.X509CertificateGenerator.create({
    serialNumber: randomBytes(16).toString('hex'), issuer: ca.subject, subject: 'CN=127.0.0.1',
    notBefore: new Date(now - 60_000), notAfter: new Date(now + 60 * 60_000),
    signingAlgorithm: algorithm, publicKey: serverKeys.publicKey, signingKey: caKeys.privateKey,
    extensions: [
      new x509.BasicConstraintsExtension(false, undefined, true),
      new x509.KeyUsagesExtension(x509.KeyUsageFlags.digitalSignature | x509.KeyUsageFlags.keyEncipherment, true),
      new x509.ExtendedKeyUsageExtension(['1.3.6.1.5.5.7.3.1'], true),
      new x509.SubjectAlternativeNameExtension([{ type: x509.IP, value: '127.0.0.1' }], false),
      await x509.SubjectKeyIdentifierExtension.create(serverKeys.publicKey),
    ],
  });
  return {
    caPem: ca.toString('pem'),
    certPem: leaf.toString('pem'),
    keyPem: pemBlock('PRIVATE KEY', await webcrypto.subtle.exportKey('pkcs8', serverKeys.privateKey)),
  };
}

function waitForWebView(contents, expectedURL, timeoutMs = 15000) {
  return new Promise((resolve, reject) => {
    let timer;
    const finish = error => {
      clearTimeout(timer);
      contents.removeListener('did-finish-load', onFinish);
      contents.removeListener('did-fail-load', onFailure);
      if (error) reject(error); else resolve();
    };
    const onFinish = () => { if (contents.getURL() === expectedURL) finish(); };
    const onFailure = (_event, code) => {
      if (code !== -3) finish(new Error('https_fixture_navigation_failed'));
    };
    if (contents.getURL() === expectedURL && !contents.isLoadingMainFrame()) return resolve();
    contents.on('did-finish-load', onFinish);
    contents.on('did-fail-load', onFailure);
    timer = setTimeout(() => finish(new Error('https_fixture_navigation_timeout')), timeoutMs);
  });
}

async function waitForProbeResult(contents, timeoutMs = 15000) {
  let lastState = { page: '', result: '' };
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    lastState = await contents.executeJavaScript(`(() => ({
      page: document.body?.dataset?.pageState || '',
      result: document.querySelector('#result')?.textContent || ''
    }))()`);
    if (lastState.page === 'loaded' && lastState.result.startsWith('POST:/probe:')) return lastState;
    if (lastState.page === 'failed') throw new Error('https_fixture_probe_failed');
    await new Promise(resolve => setTimeout(resolve, 50));
  }
  const error = new Error('https_fixture_probe_timeout');
  error.probeDiagnostics = {
    page_loaded: lastState.page === 'loaded',
    result_waiting: lastState.result === 'waiting',
    tunneled: proxy?.metrics?.https_tunnels_opened || 0,
    decrypted: proxy?.metrics?.https_decrypted_requests || 0,
    forwarded: proxy?.metrics?.forwarded_requests || 0,
    rejected: proxy?.metrics?.rejected_requests || 0,
    upstream_errors: proxy?.metrics?.upstream_errors || 0,
    last_upstream_error_code: proxy?.metrics?.last_upstream_error_code || null,
    navigation_failure: navigationFailure,
    fixture_routes: observations.map(row => `${row.method}:${row.path}`),
  };
  throw error;
}

async function main() {
  if (!resultPath || !profilePath || !randomUUID) throw new Error('e2e_arguments_invalid');
  app.setPath('userData', profilePath);
  await app.whenReady();

  const upstreamCert = await generateFixtureServerChain();
  upstream = https.createServer({ key: upstreamCert.keyPem, cert: upstreamCert.certPem }, async (request, response) => {
    try {
      if (request.method === 'GET' && request.url === '/page') {
        observations.push({ method: request.method, path: request.url });
        response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
        response.end(`<!doctype html><html><body data-page-state="loaded">
          <main>local HTTPS fixture</main><output id="result">waiting</output>
          <script>
            fetch('/probe', { method: 'POST', headers: { 'content-type': 'application/json' },
              body: '{"probe":"https-mitm"}' })
              .then(response => response.json())
              .then(result => { document.querySelector('#result').textContent =
                result.method + ':' + result.path + ':' + result.body; })
              .catch(() => { document.body.dataset.pageState = 'failed'; });
          </script></body></html>`);
        return;
      }
      if (request.method === 'POST' && request.url === '/probe') {
        const body = await readBody(request);
        observations.push({ method: request.method, path: request.url, body });
        response.writeHead(200, { 'content-type': 'application/json' });
        response.end(JSON.stringify({ method: request.method, path: request.url, body }));
        return;
      }
      response.writeHead(404);
      response.end();
    } catch {
      if (!response.headersSent) response.writeHead(413);
      response.end();
    }
  });
  const port = await listenOnAllowedPort(upstream);
  const origin = `https://127.0.0.1:${port}`;
  const target = targetURL(`${origin}/page`);
  if (target.origin !== origin) throw new Error('fixture_origin_policy_mismatch');

  const partition = `persist:bba-task-${randomUUID()}`;
  const taskSession = session.fromPartition(partition);
  taskSession.webRequest.onBeforeRequest({ urls: ['<all_urls>'] }, (details, callback) => {
    let allowed = false;
    try { allowed = new URL(details.url).origin === origin; } catch {}
    if (!allowed) externalBlockedRequests++;
    callback({ cancel: !allowed });
  });
  const attached = await attachTaskLocalProxySession(taskSession, origin, {
    proxyOptions: { upstreamTrustedCa: upstreamCert.caPem },
    unscopedFixture: true,
  });
  proxy = attached.proxy;
  if (!attached.proxyConfigured || !attached.tlsTrustConfigured)
    throw new Error('task_proxy_session_not_ready');

  window = new BrowserWindow({ show: false, width: 720, height: 480,
    webPreferences: { webviewTag: true, contextIsolation: true, nodeIntegration: false, sandbox: true } });
  const attachedView = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('webview_attach_timeout')), 10000);
    window.webContents.once('did-attach-webview', (_event, contents) => {
      clearTimeout(timer);
      contents.on('did-fail-load', (_event, errorCode, errorDescription, _validatedURL, isMainFrame) => {
        if (isMainFrame) navigationFailure = { code: errorCode, description: String(errorDescription).slice(0, 120) };
      });
      resolve(contents);
    });
  });
  const targetURLString = `${origin}/page`;
  const shell = `<!doctype html><html><body><webview id="target" partition="${partition}" src="${targetURLString}"></webview></body></html>`;
  await window.loadURL('data:text/html;charset=utf-8,' + encodeURIComponent(shell));
  targetContents = await attachedView;
  await waitForWebView(targetContents, targetURLString);
  if (targetContents.session !== taskSession) throw new Error('task_webview_session_mismatch');
  const pageState = await waitForProbeResult(targetContents);
  const observedProbe = observations.find(row => row.method === 'POST' && row.path === '/probe');
  const snapshot = proxy.getSnapshot();
  const connectPolicyBalanced = snapshot.rejected_requests === snapshot.connect_scope_rejections &&
    snapshot.connect_scope_rejections === snapshot.connect_requests - snapshot.https_tunnels_opened &&
    snapshot.connect_readiness_rejections === 0;
  const uiTaskId = randomUUID();
  uiWindow = new BrowserWindow({ show: false, width: 1480, height: 900,
    webPreferences: { preload: path.join(__dirname, '../../preload.cjs'),
      contextIsolation: true, nodeIntegration: false, sandbox: true } });
  await uiWindow.loadFile(path.join(__dirname, '../../index.html'));
  const uiProbe = await uiWindow.webContents.executeJavaScript(`(() => {
    opened = true; paused = false; stopped = false;
    activeTask = { id: ${JSON.stringify(uiTaskId)}, target_origin: ${JSON.stringify(origin)}, status: 'created' };
    taskProxyState = { task_id: ${JSON.stringify(uiTaskId)}, state: 'ready', origin: ${JSON.stringify(origin)},
      transport_mode: 'https_connect_mitm', session_proxy_configured: true, tls_trust_configured: true,
      https_decrypted_requests: ${snapshot.https_decrypted_requests}, forwarded_requests: ${snapshot.forwarded_requests},
      rejected_requests: ${snapshot.rejected_requests}, connect_requests: ${snapshot.connect_requests},
      connect_scope_rejections: ${snapshot.connect_scope_rejections},
      connect_readiness_rejections: ${snapshot.connect_readiness_rejections}, upstream_errors: ${snapshot.upstream_errors} };
    switchTab('intercept', { refreshTasks: false });
    const card = document.querySelector('.task-proxy-status');
    const interceptButton = document.querySelector('.intercept-toolbar button');
    const interceptStatus = document.querySelector('.intercept-state')?.textContent || '';
    const tabLabel = document.querySelector('[data-tab="intercept"]')?.textContent || '';
    const selected = document.querySelector('[data-tab="intercept"]')?.classList.contains('selected') === true;
    const layout = element => {
      if (!element) return null;
      const rect = element.getBoundingClientRect();
      const style = getComputedStyle(element);
      return { width: Math.round(rect.width), height: Math.round(rect.height),
        display: style.display, visibility: style.visibility, opacity: Number(style.opacity) };
    };
    return { state: card?.dataset.state || 'missing', text: card?.textContent || '', tabLabel, selected,
      interceptCanEnable: interceptButton?.disabled === false, interceptStatus,
      layout: { viewport: { width: document.documentElement.clientWidth, height: document.documentElement.clientHeight },
        statusCard: layout(card), interceptButton: layout(interceptButton) } };
  })()`);
  await new Promise(resolve => setTimeout(resolve, 250));
  const uiCopyPass = uiProbe.state === 'ready' && uiProbe.text.includes('HTTPS 解密') &&
    uiProbe.text.includes(`CONNECT 范围拒绝 ${snapshot.connect_scope_rejections}`) &&
    uiProbe.text.includes(`CONNECT 未就绪 ${snapshot.connect_readiness_rejections}`) &&
    uiProbe.text.includes('一次性证书') && uiProbe.text.includes('不修改系统或常用浏览器证书') &&
    uiProbe.tabLabel === '请求拦截' && uiProbe.selected && uiProbe.interceptCanEnable &&
    uiProbe.interceptStatus === '可开启拦截';
  const uiLayout = uiProbe.layout || {};
  const visibleBox = box => box && Number.isFinite(box.width) && box.width > 0 &&
    Number.isFinite(box.height) && box.height > 0 && box.display !== 'none' &&
    box.visibility === 'visible' && box.opacity > 0;
  const uiLayoutPass = Number.isFinite(uiLayout.viewport?.width) && uiLayout.viewport.width >= 1200 &&
    Number.isFinite(uiLayout.viewport?.height) && uiLayout.viewport.height >= 700 &&
    visibleBox(uiLayout.statusCard) && visibleBox(uiLayout.interceptButton);
  const passed = pageState.page === 'loaded' && pageState.result.startsWith('POST:/probe:') &&
    observedProbe?.body === '{"probe":"https-mitm"}' && snapshot.https_tunnels_opened > 0 &&
    snapshot.https_decrypted_requests >= 2 && snapshot.forwarded_requests >= 2 &&
    snapshot.tls_trust_configured === true && snapshot.upstream_errors === 0 && connectPolicyBalanced &&
    uiCopyPass && uiLayoutPass;
  if (!passed) {
    const error = new Error('task_local_proxy_https_contract_failed');
    error.probeDiagnostics = {
      page_loaded: pageState.page === 'loaded',
      probe_result_rendered: pageState.result.startsWith('POST:/probe:'),
      fixture_post_observed: observedProbe?.body === '{"probe":"https-mitm"}',
      tunneled: snapshot.https_tunnels_opened,
      decrypted: snapshot.https_decrypted_requests,
      forwarded: snapshot.forwarded_requests,
      rejected: snapshot.rejected_requests,
      connect_requests: snapshot.connect_requests,
      connect_scope_rejections: snapshot.connect_scope_rejections,
      connect_readiness_rejections: snapshot.connect_readiness_rejections,
      connect_policy_balanced: connectPolicyBalanced,
      upstream_errors: snapshot.upstream_errors,
      last_upstream_error_code: snapshot.last_upstream_error_code,
      external_requests_blocked: externalBlockedRequests,
      ui_copy_pass: uiCopyPass,
      ui_layout_pass: uiLayoutPass,
      ui_layout: uiLayout,
    };
    throw error;
  }

  fs.writeFileSync(resultPath, JSON.stringify({
    status: 'passed',
    executor: 'Electron Session + task-local proxy + isolated Chromium webview',
    target_scope: 'authorized_127.0.0.1_fixture_only',
    profile_scope: 'temporary_userData_and_task_partition',
    session_proxy_configured: true,
    task_session_exact_leaf_trust: true,
    webview_uses_task_session: true,
    browser_loaded_https_fixture: true,
    browser_post_observed_by_fixture: true,
    decrypted_requests: snapshot.https_decrypted_requests,
    forwarded_requests: snapshot.forwarded_requests,
    rejected_requests: snapshot.rejected_requests,
    connect_requests: snapshot.connect_requests,
    connect_scope_rejections: snapshot.connect_scope_rejections,
    connect_readiness_rejections: snapshot.connect_readiness_rejections,
    connect_policy_balanced: connectPolicyBalanced,
    task_proxy_status_card_verified: uiCopyPass,
    ui_layout_verified: uiLayoutPass,
    ui_layout: uiLayout,
    screenshot_requested: false,
    screenshot_capture_api_calls: 0,
    screenshot_artifact_count: 0,
    off_scope_task_requests_blocked: externalBlockedRequests,
    system_certificate_store_modified: false,
  }, null, 2));
  uiWindow.destroy(); uiWindow = null;
  window.destroy(); window = null; targetContents = null;
  await proxy.close(); proxy = null;
  await closeServer(upstream); upstream = null;
  await app.quit();
}

main().catch(async error => {
  try { fs.writeFileSync(resultPath, JSON.stringify({
    status: 'failed', failure_class: String(error?.message || 'e2e_failed'),
    ...(error?.probeDiagnostics ? { probe_diagnostics: error.probeDiagnostics } : {}),
  })); } catch {}
  try { targetContents?.destroy(); } catch {}
  try { uiWindow?.destroy(); } catch {}
  try { window?.destroy(); } catch {}
  try { await proxy?.close(); } catch {}
  try { await closeServer(upstream); } catch {}
  app.exit(1);
});
