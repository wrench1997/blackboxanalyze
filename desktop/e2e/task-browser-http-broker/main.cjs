'use strict';

// Live bridge contract: task event -> broker claim -> task BrowserView Session.fetch
// -> sanitized task receipt. This test page is a disposable loopback LocalFixture.

const { app, BrowserWindow, session } = require('electron');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { BrowserSourceCapture } = require('../../source-capture.cjs');

const appArgs = process.argv[2] === '--' ? process.argv.slice(3) : process.argv.slice(2);
const [reportPath, profilePath, apiOrigin, taskId, targetOrigin, preflightSha256,
  completionPath, mode] = appArgs;
const workerMode = mode === 'preflight-worker';
let window;
let browserContents;
let terminal = false;
let browserReady = false;
let eventCursor = 0;
const rendererDiagnostics = [];
const stageHistory = [];

function writeStage(stage, extra = {}) {
  if (typeof reportPath !== 'string' || !reportPath) return;
  stageHistory.push(stage);
  try { fs.writeFileSync(reportPath + '.stage', JSON.stringify({ stage,
    browser_ready: browserReady, stage_history: stageHistory.slice(-24), ...extra }, null, 2)); }
  catch {}
}

// Write the first diagnostic before loading the helper module or doing any
// Electron setup. This separates package/entrypoint failures from failures in
// the task-bound WebView path without recording command contents.
writeStage('module_loaded', { argv_count: process.argv.length });
const {
  executeTaskBoundBrowserHttpCommand,
} = require('../../task-browser-http.cjs');

async function jsonRequest(url, { method = 'GET', body = undefined } = {}) {
  const response = await fetch(url, {
    method,
    headers: body === undefined ? undefined : { 'content-type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
    redirect: 'error',
  });
  const text = await response.text();
  let value;
  try { value = JSON.parse(text); } catch { throw new Error('task_api_response_invalid'); }
  if (!response.ok) throw new Error(`task_api_http_${response.status}`);
  return value;
}

function attachWebview(contents) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('webview_attach_timeout')), 15000);
    contents.once('did-attach-webview', (_event, attached) => {
      clearTimeout(timer);
      resolve(attached);
    });
  });
}

function bounded(promise, milliseconds, failureClass) {
  let timer;
  return Promise.race([promise, new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(failureClass)), milliseconds);
  })]).finally(() => clearTimeout(timer));
}

function browserWindowDiagnostic() {
  if (!window || window.isDestroyed()) return { window_alive: false };
  const contents = window.webContents;
  let urlScheme = 'unavailable';
  try { urlScheme = new URL(contents.getURL()).protocol; } catch {}
  return {
    window_alive: true,
    window_visible: window.isVisible(),
    web_contents_destroyed: contents.isDestroyed(),
    web_contents_loading: contents.isLoading(),
    main_frame_loading: contents.isLoadingMainFrame(),
    url_scheme: urlScheme,
  };
}

function reloadAndWait(contents, expectedOrigin) {
  return new Promise((resolve, reject) => {
    let mainFrameStarted = false;
    const cleanup = () => {
      clearTimeout(timer);
      contents.removeListener('did-start-navigation', started);
      contents.removeListener('did-stop-loading', stopped);
      contents.removeListener('did-fail-load', failed);
    };
    const finish = () => {
      let origin;
      try { origin = new URL(contents.getURL()).origin; } catch { return; }
      if (!mainFrameStarted || origin !== expectedOrigin || contents.isLoadingMainFrame()) return;
      cleanup();
      resolve();
    };
    const started = (_event, _url, _inPlace, isMainFrame) => {
      if (isMainFrame) mainFrameStarted = true;
    };
    const stopped = () => finish();
    const failed = (_event, code, description, _url, isMainFrame) => {
      if (isMainFrame && code !== -3) {
        cleanup();
        reject(new Error(`task_fixture_reload_failed:${code}:${String(description || '').slice(0, 120)}`));
      }
    };
    const timer = setTimeout(() => {
      cleanup();
      reject(new Error('task_fixture_reload_timeout'));
    }, 15000);
    contents.on('did-start-navigation', started);
    contents.on('did-stop-loading', stopped);
    contents.on('did-fail-load', failed);
    contents.reload();
  });
}

function waitForMainFrameResponse(taskSession, expectedOrigin) {
  return new Promise((resolve, reject) => {
    const filter = { urls: [`${expectedOrigin}/*`] };
    const redirects = [];
    let finished = false;
    const cleanup = () => {
      clearTimeout(timer);
      try { taskSession.webRequest.onBeforeRedirect(null); } catch {}
      try { taskSession.webRequest.onCompleted(null); } catch {}
    };
    const fail = code => {
      if (finished) return;
      finished = true;
      cleanup();
      reject(new Error(code));
    };
    const matchesRoot = details => {
      if (details?.resourceType !== 'mainFrame' || typeof details.url !== 'string') return false;
      try {
        const url = new URL(details.url);
        return url.origin === expectedOrigin && url.pathname === '/' && !url.search && !url.hash;
      } catch { return false; }
    };
    const onRedirect = details => {
      if (matchesRoot(details) && Number.isInteger(details.statusCode))
        redirects.push(details.statusCode);
    };
    const onCompleted = details => {
      if (!matchesRoot(details) || finished) return;
      finished = true;
      cleanup();
      const header = name => {
        const entry = Object.entries(details.responseHeaders || {}).find(([key]) =>
          key.toLowerCase() === name.toLowerCase());
        return entry ? (Array.isArray(entry[1]) ? entry[1].join(',') : String(entry[1])) : '';
      };
      const mime = String(details.mimeType || header('content-type')).split(';', 1)[0].trim().toLowerCase();
      if (details.method !== 'GET' || details.statusCode !== 200 || mime !== 'text/html' || redirects.length)
        return reject(new Error('task_browser_main_frame_response_contract_failed'));
      const rawLength = header('content-length').trim();
      const length = /^\d+$/.test(rawLength) ? Number(rawLength) : null;
      const declaredLengthBucket = length === null ? 'unknown' : length <= 255 ? '0-255' :
        length <= 1023 ? '256-1023' : length <= 4095 ? '1024-4095' :
        length <= 16383 ? '4096-16383' : '16384+';
      const url = new URL(details.url);
      resolve({
        kind: 'request', method: details.method, path: url.pathname,
        query_keys: [...new Set([...url.searchParams.keys()])].slice(0, 32),
        resource_type: 'mainFrame', status: details.statusCode,
        observation_id: crypto.randomUUID(),
        response_shape: {
          schema: 'bba-http-response-shape-v1', state: 'observed',
          content_type_class: 'html', declared_length_bucket: declaredLengthBucket,
          redirect_count: redirects.length, redirect_statuses: [...redirects],
        },
      });
    };
    const timer = setTimeout(() => fail('task_browser_main_frame_response_timeout'), 15000);
    taskSession.webRequest.onBeforeRedirect(filter, onRedirect);
    taskSession.webRequest.onCompleted(filter, onCompleted);
  });
}

async function captureVisibleBaselineAndStartWorker() {
  writeStage('source_capture_starting');
  const collector = new BrowserSourceCapture(browserContents);
  const ready = await bounded(collector.pageCaptureReady, 15000,
    'visible_source_capture_ready_timeout');
  writeStage('source_capture_ready', { ready, source_capture_error: collector.pageCaptureError || null });
  if (ready !== true || collector.pageCaptureError)
    throw new Error(collector.pageCaptureError || 'visible_source_capture_unavailable');
  writeStage('preflight_reload_started');
  const responsePromise = waitForMainFrameResponse(browserContents.session, targetOrigin);
  const reloadPromise = reloadAndWait(browserContents, targetOrigin);
  await Promise.all([responsePromise, reloadPromise]);
  const mainResponse = await responsePromise;
  writeStage('preflight_reload_completed', { main_frame_status: mainResponse.status,
    main_frame_resource_type: mainResponse.resource_type });
  const visibleCapture = await bounded(collector.capture(targetOrigin), 15000,
    'visible_source_capture_timeout');
  if (visibleCapture.origin !== targetOrigin || visibleCapture.page_path !== '/' ||
      visibleCapture.omitted_script_count !== 0 || !Array.isArray(visibleCapture.scripts) ||
      visibleCapture.scripts.length !== 1 || visibleCapture.scripts[0].path !== '/app.js')
    throw new Error('visible_capture_contract_incomplete');

  const root = `${apiOrigin}/api/audit/tasks/${taskId}`;
  const sourceResult = await jsonRequest(root + '/source-analysis', {
    method: 'POST', body: visibleCapture,
  });
  writeStage('source_analysis_completed', { source_coverage: sourceResult.analysis?.coverage });
  if (sourceResult.analysis?.coverage !== 'parsed_main_frame_scripts')
    throw new Error('visible_capture_source_analysis_incomplete');
  await jsonRequest(root + '/observations', { method: 'POST', body: {
    batch_id: crypto.randomUUID(), observations: [mainResponse],
  } });
  await jsonRequest(root + '/response-page-bindings', { method: 'POST', body: {
    batch_id: crypto.randomUUID(), bindings: [{
      observation_id: mainResponse.observation_id,
      response_page_capture_id: visibleCapture.capture_id,
    }],
  } });
  const task = await jsonRequest(root);
  const started = await jsonRequest(root + '/start', { method: 'POST', body: {
    expected_revision: task.revision, visible_capture: visibleCapture,
  } });
  if (started.status !== 'preflight') throw new Error('visible_capture_preflight_not_started');
  writeStage('worker_preflight_started', {
    source_capture_id: visibleCapture.capture_id,
    source_coverage: sourceResult.analysis.coverage,
    main_frame_status: mainResponse.status,
    main_frame_resource_type: mainResponse.resource_type,
  });
  return {
    source_capture_id: visibleCapture.capture_id,
    source_coverage: sourceResult.analysis.coverage,
    script_count: visibleCapture.scripts.length,
    omitted_script_count: visibleCapture.omitted_script_count,
    main_frame_status: mainResponse.status,
    response_page_binding_recorded: true,
    preflight_started: true,
  };
}

function waitForWebview(contents, expectedOrigin) {
  return new Promise((resolve, reject) => {
    const loadEvents = [];
    const safeState = () => {
      let urlOrigin = null;
      try { urlOrigin = new URL(contents.getURL()).origin; } catch {}
      let isLoadingMainFrame = null;
      try { isLoadingMainFrame = contents.isLoadingMainFrame(); } catch {}
      return { url_origin: urlOrigin, is_loading: contents.isLoading?.() ?? null,
        is_loading_main_frame: isLoadingMainFrame };
    };
    const record = (name, details = {}) => {
      loadEvents.push({ name, ...safeState(), ...details });
      if (loadEvents.length > 12) loadEvents.shift();
      writeStage('webview_loading', { expected_origin: expectedOrigin,
        ...safeState(), load_events: loadEvents });
    };
    const finish = () => {
      let origin;
      try { origin = new URL(contents.getURL()).origin; } catch { return; }
      if (origin === expectedOrigin && !contents.isLoadingMainFrame()) {
        clearTimeout(timer);
        record('did-finish-load');
        cleanup();
        resolve();
      }
    };
    const fail = (_event, code, description) => {
      record('did-fail-load', { error_code: code,
        error_description: String(description || '').slice(0, 160) });
      if (code !== -3) {
        clearTimeout(timer);
        cleanup();
        const error = new Error('task_fixture_page_load_failed');
        error.diagnostics = { expected_origin: expectedOrigin, ...safeState(),
          load_events: loadEvents, error_code: code,
          error_description: String(description || '').slice(0, 160) };
        reject(error);
      }
    };
    const domReady = () => record('dom-ready');
    const stopped = () => {
      record('did-stop-loading');
      finish();
    };
    const navigated = (_event, url) => {
      let urlOrigin = null;
      try { urlOrigin = new URL(url).origin; } catch {}
      record('did-navigate', { navigated_origin: urlOrigin });
    };
    const cleanup = () => {
      contents.removeListener('did-finish-load', finish);
      contents.removeListener('did-fail-load', fail);
      contents.removeListener('dom-ready', domReady);
      contents.removeListener('did-navigate', navigated);
      contents.removeListener('did-stop-loading', stopped);
    };
    const timer = setTimeout(() => {
      cleanup();
      const error = new Error('task_fixture_page_load_timeout');
      error.diagnostics = { expected_origin: expectedOrigin, ...safeState(),
        load_events: loadEvents };
      reject(error);
    }, 15000);
    contents.on('did-finish-load', finish);
    contents.on('did-fail-load', fail);
    contents.on('dom-ready', domReady);
    contents.on('did-navigate', navigated);
    contents.on('did-stop-loading', stopped);
    finish();
  });
}

async function pollForDispatchedHttpAction() {
  writeStage('waiting_for_task_action');
  const deadline = Date.now() + 60000;
  while (Date.now() < deadline) {
    const page = await jsonRequest(`${apiOrigin}/api/audit/tasks/${taskId}/events?after=${eventCursor}&limit=100`);
    for (const event of page.events || []) {
      eventCursor = Math.max(eventCursor, Number(event.sequence) || 0);
      if (event.type === 'action_dispatched' &&
          event.payload?.executor === 'electron_visible_browser_http') {
        writeStage('action_dispatched');
        return {
          actionId: event.payload.action_id,
          commandId: event.payload.command_id,
        };
      }
    }
    if (completionPath && fs.existsSync(completionPath)) return null;
    await new Promise(resolve => setTimeout(resolve, 40));
  }
  throw new Error('task_browser_http_action_not_dispatched');
}

async function executeOneAction({ keepOpen = false } = {}) {
  const dispatched = await pollForDispatchedHttpAction();
  if (dispatched === null) return null;
  const claim = await jsonRequest(
    `${apiOrigin}/api/audit/tasks/${taskId}/browser-http-executions/${dispatched.actionId}/claim`,
    { method: 'POST', body: { command_id: dispatched.commandId } });
  const command = claim.command;
  if (!command || command.action_id !== dispatched.actionId || command.task_id !== taskId)
    throw new Error('task_browser_http_command_binding_failed');
  if (preflightSha256 && command.preflight_sha256 !== preflightSha256)
    throw new Error('claimed_preflight_hash_mismatch');
  writeStage('action_claimed');
  const result = await executeTaskBoundBrowserHttpCommand({
    command, taskId, targetOrigin, preflightSha256: command.preflight_sha256,
    contents: browserContents,
    session: browserContents.session,
    isVisible: () => !window.isDestroyed() && window.isVisible(),
    isActive: () => terminal !== true,
  });
  writeStage('browser_response_received', {
    response_status: result.status_code,
    response_bytes: result.body.length,
  });
  const ack = await jsonRequest(
    `${apiOrigin}/api/audit/tasks/${taskId}/browser-http-executions/${dispatched.actionId}/result`,
    { method: 'POST', body: {
      command_id: command.command_id,
      command_token: command.command_token,
      status: 'completed',
      response: {
        status_code: result.status_code,
        final_url: result.final_url,
        redirected: result.redirected,
        headers: result.headers,
        body_b64: result.body.toString('base64'),
        body_sha256: result.body_sha256,
        request_sha256: result.request_sha256,
      },
    } });
  if (ack.status !== 'completed') throw new Error('task_browser_http_result_not_committed');
  writeStage('task_receipt_committed');
  if (!keepOpen) terminal = true;
  return {
    status: 'passed',
    executor: 'desktop/task-browser-http.cjs',
    execution_surface: 'electron_visible_webview_session_fetch',
    partition_session_matches_webview: true,
    task_origin_matches_page: true,
    action_id: dispatched.actionId,
    method: command.method,
    request_sha256: command.request_identity.request_sha256,
    response_status: result.status_code,
    response_body_sha256: result.body_sha256,
    response_bytes: result.body.length,
    task_receipt_committed: true,
    raw_request_persisted: false,
    raw_response_persisted: false,
    vulnerability_accuracy_evaluated: false,
  };
}

async function main() {
  if (!crypto.randomUUID || !reportPath || !profilePath || !apiOrigin || !taskId ||
      !targetOrigin || (!workerMode && !/^[0-9a-f]{64}$/.test(preflightSha256 || '')) ||
      (workerMode && preflightSha256))
    throw new Error('e2e_arguments_invalid');
  const disableGpu = process.env.BBA_E2E_DISABLE_GPU === '1';
  if (disableGpu) app.disableHardwareAcceleration();
  writeStage('starting', { hardware_acceleration_disabled: disableGpu });
  app.setPath('userData', profilePath);
  await app.whenReady();
  writeStage('electron_ready');
  const partition = `persist:bba-task-${crypto.randomUUID()}`;
  const taskSession = session.fromPartition(partition);
  window = new BrowserWindow({ show: true, width: 900, height: 620,
    webPreferences: { webviewTag: true, contextIsolation: true,
      nodeIntegration: false, sandbox: true } });
  writeStage('window_created', { window_alive: !window.isDestroyed(), webview_tag_enabled: true });
  window.webContents.on('console-message', (_event, level, message) => {
    if (rendererDiagnostics.length < 12)
      rendererDiagnostics.push({ kind: 'console', level,
        message: String(message || '').slice(0, 240) });
  });
  window.webContents.on('did-fail-load', (_event, code, description, url, isMainFrame) => {
    if (rendererDiagnostics.length < 12)
      rendererDiagnostics.push({ kind: 'load_failure', code,
        description: String(description || '').slice(0, 160), is_main_frame: isMainFrame,
        url_scheme: (() => { try { return new URL(url).protocol; } catch { return 'unknown'; } })() });
    writeStage('shell_load_failed', { code, is_main_frame: isMainFrame,
      url_scheme: (() => { try { return new URL(url).protocol; } catch { return 'unknown'; } })() });
  });
  window.webContents.on('did-start-navigation', (_event, url, _inPlace, isMainFrame) =>
    writeStage('shell_navigation_started', { is_main_frame: isMainFrame,
      url_scheme: (() => { try { return new URL(url).protocol; } catch { return 'unknown'; } })() }));
  window.webContents.on('render-process-gone', (_event, details) => {
    if (rendererDiagnostics.length < 12)
      rendererDiagnostics.push({ kind: 'renderer_exit', reason: details?.reason || 'unknown' });
    writeStage('renderer_process_gone', { reason: details?.reason || 'unknown' });
  });
  window.webContents.once('dom-ready', () => writeStage('shell_dom_ready', {
    main_frame_loading: window.webContents.isLoadingMainFrame(),
  }));
  window.webContents.once('did-finish-load', () => writeStage('shell_loaded', {
    main_frame_loading: window.webContents.isLoadingMainFrame(),
  }));
  // Match the real app's file-backed shell. In Electron 44 on this Windows 10
  // host, a data: shell that contains a <webview> starts navigation but never
  // reaches dom-ready, so the embedded Chromium view cannot attach.
  writeStage('shell_load_started', { url_scheme: 'file:' });
  await bounded(window.loadFile(path.join(__dirname, 'shell.html')),
    15000, 'task_browser_shell_load_timeout');
  const shellReady = await window.webContents.executeJavaScript(`(() => ({
    ready_state: document.readyState, body_present: Boolean(document.body),
    webview_count: document.querySelectorAll('webview').length,
  }))()`, true);
  if (shellReady.ready_state !== 'complete' || shellReady.body_present !== true ||
      shellReady.webview_count !== 0)
    throw new Error('task_browser_shell_dom_invalid');
  writeStage('shell_dom_ready', shellReady);
  const attached = attachWebview(window.webContents);
  const webviewConfig = JSON.stringify({ partition, targetUrl: `${targetOrigin}/` });
  await window.webContents.executeJavaScript(`(() => {
    const config = ${webviewConfig};
    const element = document.createElement('webview');
    element.id = 'target';
    element.style.cssText = 'width:100%;height:calc(100% - 44px)';
    element.setAttribute('partition', config.partition);
    element.setAttribute('src', config.targetUrl);
    document.body.appendChild(element);
  })()`, true);
  const attachedContents = await bounded(attached, 15000, 'webview_attach_timeout');
  browserContents = attachedContents;
  const shellDom = await window.webContents.executeJavaScript(`(() => ({
    ready_state: document.readyState,
    body_present: Boolean(document.body),
    webview_count: document.querySelectorAll('webview').length,
  }))()`, true);
  if (shellDom.ready_state !== 'complete' || shellDom.body_present !== true || shellDom.webview_count !== 1)
    throw new Error('task_browser_shell_dom_invalid');
  writeStage('shell_dom_verified', shellDom);
  await waitForWebview(browserContents, targetOrigin);
  if (browserContents.session !== taskSession)
    throw new Error('task_browser_session_mismatch');
  browserReady = true;
  writeStage('browser_ready', {
    partition_session_matches_webview: true,
    task_origin_matches_page: true,
  });
  let visualEvidence = null;
  let pageObservation = null;
  if (workerMode) {
    // The task-bound worker E2E is deliberately screenshot-free. A bounded
    // DOM-state receipt proves Chromium reached the loopback page without
    // copying pixels or page text into an artifact.
    pageObservation = await browserContents.executeJavaScript(`(() => ({
      origin: location.origin, path: location.pathname,
      ready_state: document.readyState, title_present: Boolean(document.title),
      body_present: Boolean(document.body),
      form_count: document.forms.length, script_count: document.scripts.length,
    }))()`, true);
    if (pageObservation.origin !== targetOrigin || pageObservation.path !== '/' ||
        pageObservation.ready_state !== 'complete' || pageObservation.form_count !== 1 ||
        pageObservation.script_count !== 1)
      throw new Error('task_browser_dom_observation_invalid');
    writeStage('browser_page_observed', pageObservation);
  } else {
    const visibleCapture = await browserContents.capturePage();
    const captureSize = visibleCapture.getSize();
    const captureBytes = visibleCapture.toPNG();
    if (captureBytes.length < 128 || captureSize.width < 1 || captureSize.height < 1)
      throw new Error('task_browser_visible_capture_invalid');
    fs.writeFileSync(reportPath + '.webview.png', captureBytes);
    visualEvidence = { captured: true, width: captureSize.width,
      height: captureSize.height, bytes: captureBytes.length };
    writeStage('browser_preview_captured', visualEvidence);
  }
  let workerSetup = null;
  if (workerMode) {
    workerSetup = await captureVisibleBaselineAndStartWorker();
    workerSetup.page_observation = await browserContents.executeJavaScript(`(() => ({
      origin: location.origin, path: location.pathname,
      ready_state: document.readyState, form_count: document.forms.length,
      script_count: document.scripts.length,
    }))()`, true);
  }
  let report;
  if (completionPath) {
    const actions = [];
    while (!fs.existsSync(completionPath)) {
      const action = await executeOneAction({ keepOpen: true });
      if (action === null) break;
      actions.push({
        action_id: action.action_id,
        request_sha256: action.request_sha256,
        response_status: action.response_status,
        response_body_sha256: action.response_body_sha256,
        response_bytes: action.response_bytes,
        task_receipt_committed: action.task_receipt_committed,
      });
      writeStage('task_receipt_committed', { action_count: actions.length });
    }
    terminal = true;
    report = {
      status: 'passed',
      executor: 'desktop/task-browser-http.cjs',
      execution_surface: 'electron_visible_webview_session_fetch',
      partition_session_matches_webview: true,
      task_origin_matches_page: true,
      action_count: actions.length,
      actions,
      task_receipt_committed: actions.length > 0 &&
        actions.every(action => action.task_receipt_committed),
      raw_request_persisted: false,
      raw_response_persisted: false,
      vulnerability_accuracy_evaluated: false,
      ...(workerSetup ? { worker_setup: workerSetup } : {}),
    };
  } else {
    report = await executeOneAction();
  }
  if (visualEvidence) report.visible_webview_capture = visualEvidence;
  if (workerMode) report.visible_webview_observation = pageObservation;
  fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
  browserContents.destroy();
  browserContents = null;
  window.destroy();
  window = null;
  await app.quit();
}

main().catch(async error => {
  terminal = true;
  writeStage('failed', { failure_class: String(error?.message || 'e2e_failed'),
    browser_window: browserWindowDiagnostic(), renderer_diagnostics: rendererDiagnostics,
    ...(error?.diagnostics || {}) });
  try { fs.writeFileSync(reportPath, JSON.stringify({
    status: 'failed', failure_class: String(error?.message || 'e2e_failed'),
    vulnerability_accuracy_evaluated: false,
  }, null, 2)); } catch {}
  try { browserContents?.destroy(); } catch {}
  try { window?.destroy(); } catch {}
  app.exit(1);
});
