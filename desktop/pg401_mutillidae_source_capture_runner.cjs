'use strict';

// One-use diagnostic harness for the product's real BrowserSourceCapture.
// It opens only a local loopback relay; the relay independently enforces the
// GET / + static-asset allowlist before forwarding into the isolated target.
const { app, BrowserWindow, session } = require('electron');
const fs = require('node:fs');
const path = require('node:path');
const { BrowserSourceCapture } = require('./source-capture.cjs');

const STATIC_EXTENSIONS = new Set([
  '.css', '.js', '.mjs', '.svg', '.png', '.jpg', '.jpeg', '.gif', '.webp', '.ico',
  '.woff', '.woff2', '.ttf', '.otf', '.eot',
]);
const APPROVED_LOOPBACK_PORTS = new Set(['18761', '18762', '19791', '19793']);
const RESOURCE_TYPES = new Set([
  'mainFrame', 'subFrame', 'stylesheet', 'script', 'image', 'font', 'xhr', 'fetch',
  'webSocket', 'ping', 'cspReport', 'media', 'other',
]);
function progress(phase) {
  process.stderr.write(`BBA_PROGRESS:${phase}\n`);
}
const CDP_PHASES = new Map([
  ['Debugger.enable', 'debugger_enable'], ['Page.enable', 'page_enable'],
  ['Runtime.enable', 'runtime_enable'], ['Runtime.addBinding', 'runtime_add_binding'],
  ['Page.addScriptToEvaluateOnNewDocument', 'page_add_action_script'],
  ['Page.getFrameTree', 'page_get_frame_tree'], ['Page.createIsolatedWorld', 'page_create_isolated_world'],
  ['Runtime.evaluate', 'runtime_evaluate'], ['Debugger.getScriptSource', 'debugger_get_script_source'],
]);

function classifyRequest(method, rawURL, expectedOrigin) {
  let url;
  try { url = new URL(rawURL); } catch { return 'invalid_request'; }
  if (url.origin !== expectedOrigin) return 'external';
  if (String(method).toUpperCase() !== 'GET') return 'method';
  if (url.search || url.hash) return 'query_or_fragment';
  let decoded;
  try { decoded = decodeURIComponent(url.pathname); } catch { return 'unsafe_path'; }
  if (decoded !== url.pathname || decoded.includes('\\') || decoded.includes('//') ||
      decoded.split('/').some(part => part === '.' || part === '..')) return 'unsafe_path';
  if (decoded === '/') return 'document_root';
  if (!/^\/[A-Za-z0-9_./-]{1,240}$/.test(decoded)) return 'unsafe_path';
  const extension = path.posix.extname(decoded).toLowerCase();
  if (!STATIC_EXTENSIONS.has(extension)) return 'dynamic_or_unknown_path';
  if (extension === '.js' || extension === '.mjs') return 'asset_script';
  if (extension === '.css') return 'asset_stylesheet';
  if (['.woff', '.woff2', '.ttf', '.otf', '.eot'].includes(extension)) return 'asset_font';
  return 'asset_image';
}

function resourceType(value) {
  return typeof value === 'string' && RESOURCE_TYPES.has(value) ? value : 'other';
}

function responseType(headers) {
  if (!headers || typeof headers !== 'object') return 'unknown';
  const entry = Object.entries(headers).find(([key]) => key.toLowerCase() === 'content-type');
  const header = Array.isArray(entry?.[1]) ? entry[1][0] : entry?.[1];
  const raw = typeof header === 'string' ? header : header?.value;
  const value = String(raw || '').split(';', 1)[0].trim().toLowerCase();
  if (value === 'text/html' || value === 'application/xhtml+xml') return 'html';
  if (value.startsWith('text/')) return 'text';
  if (value.includes('javascript') || value === 'application/ecmascript') return 'javascript';
  if (value.includes('json')) return 'json';
  return value ? 'other' : 'unknown';
}

function inc(counter, key) {
  counter[key] = (counter[key] || 0) + 1;
}

function localOrigin(value) {
  let url;
  try { url = new URL(value); } catch { return null; }
  if (url.protocol !== 'http:' || url.hostname !== '127.0.0.1' || !APPROVED_LOOPBACK_PORTS.has(url.port) ||
      url.username || url.password || url.search || url.hash) return null;
  return url.origin;
}

async function main() {
  if (process.env.PG401_MUTILLIDAE_ELECTRON !== '1') {
    process.stdout.write('BBA_FAILURE:explicit_live_flag_required\n');
    app.quit();
    return;
  }
  const origin = localOrigin(process.env.PG401_MUTILLIDAE_RELAY_ORIGIN || '');
  const userDataDir = process.env.PG401_MUTILLIDAE_TEMP_USER_DATA || '';
  if (!origin || !userDataDir) {
    process.stdout.write('BBA_FAILURE:local_preflight_contract_invalid\n');
    app.quit();
    return;
  }
  progress('startup');
  fs.mkdirSync(userDataDir, { recursive: true });
  app.setPath('userData', userDataDir);
  app.setPath('sessionData', path.join(userDataDir, 'session'));
  app.setPath('crashDumps', path.join(userDataDir, 'crashDumps'));
  app.setPath('logs', path.join(userDataDir, 'logs'));
  app.commandLine.appendSwitch('disable-background-networking');
  app.commandLine.appendSwitch('disable-sync');
  app.commandLine.appendSwitch('no-first-run');
  app.commandLine.appendSwitch('disable-default-apps');
  app.commandLine.appendSwitch('metrics-recording-only');
  app.commandLine.appendSwitch('disable-component-update');
  app.commandLine.appendSwitch('disable-service-worker');
  app.commandLine.appendSwitch('no-proxy-server');
  app.commandLine.appendSwitch('host-resolver-rules', 'MAP * ~NOTFOUND, EXCLUDE 127.0.0.1');

  await app.whenReady();
  progress('app_ready');
  const isolatedSession = session.fromPartition('bba-pg401-mutillidae-preflight');
  const allowedCategories = new Set([
    'document_root', 'asset_script', 'asset_stylesheet', 'asset_image', 'asset_font',
  ]);
  const blocked = {};
  const blockedByResourceType = {};
  const allowed = {};
  const completedByStatus = {};
  const completedByResourceType = {};
  const outstanding = new Map();
  let mainDocumentStatus = null;
  let mainDocumentContentType = 'unknown';

  isolatedSession.webRequest.onBeforeRequest({ urls: ['<all_urls>'] }, (details, callback) => {
    if (details.url === 'about:blank') {
      callback({ cancel: false });
      return;
    }
    const category = classifyRequest(details.method, details.url, origin);
    if (!allowedCategories.has(category)) {
      inc(blocked, category);
      inc(blockedByResourceType, resourceType(details.resourceType));
      callback({ cancel: true });
      return;
    }
    const type = resourceType(details.resourceType);
    outstanding.set(details.id, { category, type });
    inc(allowed, category);
    callback({ cancel: false });
  });
  isolatedSession.webRequest.onCompleted({ urls: ['<all_urls>'] }, details => {
    const receipt = outstanding.get(details.id);
    outstanding.delete(details.id);
    if (!receipt) return;
    const statusClass = `${Math.floor(details.statusCode / 100)}xx`;
    inc(completedByStatus, statusClass);
    inc(completedByResourceType, receipt.type);
    if (receipt.category === 'document_root') {
      mainDocumentStatus = details.statusCode;
      mainDocumentContentType = responseType(details.responseHeaders);
    }
  });
  isolatedSession.webRequest.onErrorOccurred({ urls: ['<all_urls>'] }, details => {
    outstanding.delete(details.id);
  });
  isolatedSession.on('will-download', event => event.preventDefault());
  isolatedSession.setPermissionRequestHandler((_webContents, _permission, callback) => callback(false));

  const window = new BrowserWindow({
    show: false,
    width: 1280,
    height: 800,
    webPreferences: {
      session: isolatedSession,
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
      allowRunningInsecureContent: false,
      spellcheck: false,
    },
  });
  const contents = window.webContents;
  progress('window_created');
  const sendCommand = contents.debugger.sendCommand.bind(contents.debugger);
  contents.debugger.sendCommand = async (method, ...args) => {
    const command = CDP_PHASES.get(method) || 'other';
    progress(`cdp_${command}_start`);
    const result = await sendCommand(method, ...args);
    progress(`cdp_${command}_done`);
    return result;
  };
  contents.setWindowOpenHandler(() => ({ action: 'deny' }));
  contents.on('will-navigate', (event, url) => {
    if (url === 'about:blank') return;
    if (classifyRequest('GET', url, origin) !== 'document_root') event.preventDefault();
  });

  // Give the hidden renderer a committed initial document before attaching CDP.
  // Electron's Debugger.enable can remain pending on an uninitialized renderer.
  await contents.loadURL('about:blank');
  progress('blank_loaded');
  const sourceCapture = new BrowserSourceCapture(contents);
  progress('capture_created');
  try {
    await sourceCapture.ready;
    if (!await sourceCapture.pageCaptureReady) throw new Error('source_capture_not_ready');
    progress('capture_ready');
    await contents.loadURL(origin + '/');
    progress('page_loaded');
    await new Promise(resolve => setTimeout(resolve, 250));
    progress('source_capture_started');
    const capture = await sourceCapture.capture(origin);
    progress('source_capture_done');
    if (mainDocumentStatus !== 200 || mainDocumentContentType !== 'html') {
      throw new Error('main_document_receipt_invalid');
    }
    const receipt = {
      main_document_status: mainDocumentStatus,
      main_document_content_type_class: mainDocumentContentType,
      allowed_by_category: allowed,
      blocked_by_category: blocked,
      blocked_by_resource_type: blockedByResourceType,
      completed_status_classes: completedByStatus,
      completed_resource_types: completedByResourceType,
      pending_request_count: outstanding.size,
      user_chrome_used: false,
      persistent_browser_profile_used: false,
      user_actions: 0,
    };
    progress('capture_emit');
    process.stdout.write(`BBA_CAPTURE_JSON:${JSON.stringify({ capture, receipt })}\n`);
  } catch (error) {
    const known = new Map([
      ['source_capture_not_ready', 'source_capture_not_ready'],
      ['main_document_receipt_invalid', 'main_document_receipt_invalid'],
      ['当前页面与持久任务目标不一致', 'source_capture_origin_mismatch'],
      ['浏览器页面观测通道未连接', 'source_capture_not_ready'],
      ['浏览器源码通道未连接', 'source_capture_not_ready'],
      ['无法创建隔离页面观测上下文', 'source_capture_isolated_world_unavailable'],
      ['隔离页面观测失败', 'source_capture_dom_failed'],
      ['采集期间页面已切换，请重新分析当前页面', 'source_capture_page_changed'],
      ['采集期间页面脚本发生变化，请重新分析当前页面', 'source_capture_scripts_changed'],
    ]);
    progress('source_capture_failed');
    const message = String(error?.message || 'runtime_failure');
    process.stdout.write(`BBA_FAILURE:${known.get(message) || 'runtime_failure'}\n`);
  } finally {
    try { window.destroy(); } catch {}
    progress('runner_exit');
    try { app.quit(); } catch {}
  }
}

if (process.env.PG401_MUTILLIDAE_ELECTRON === '1') {
  app.whenReady().then(main).catch(() => {
    progress('runner_uncaught');
    process.stdout.write('BBA_FAILURE:runtime_failure\n');
    app.quit();
  });
}

module.exports = { classifyRequest, localOrigin, responseType, resourceType };
