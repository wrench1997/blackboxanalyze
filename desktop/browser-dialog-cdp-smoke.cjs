'use strict';

const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { createHash, randomBytes } = require('node:crypto');
const { app, BrowserWindow } = require('electron');
const { BrowserSourceCapture } = require('./source-capture.cjs');
const { isTaskBoundAutomatedBrowserDialog } = require('./task-browser-dialog-gate.cjs');
const { executeVisibleBrowserCommand } = require('./visible-browser-executor.cjs');
const { freshEvaluatorPartition } = require('./task-browser-session.cjs');

const reportPath = process.env.BBA_BROWSER_DIALOG_CDP_REPORT;
const userDataPath = process.env.BBA_DESKTOP_TEST_USER_DATA_DIR;
if (!reportPath || !userDataPath) throw new Error('isolated_report_and_user_data_paths_required');
fs.mkdirSync(path.dirname(reportPath), { recursive: true });
fs.mkdirSync(userDataPath, { recursive: true });
app.setPath('userData', userDataPath);

const PRIVATE_MARKER = 'bba-private-dialog-marker';
const taskId = '71111111-1111-4111-8111-111111111111';
const browserContextRef = '82222222-2222-4222-8222-222222222222';
const actionId = '93333333-3333-4333-8333-333333333333';
const evalPartition = freshEvaluatorPartition(taskId, browserContextRef);
const appScript = `document.querySelector('form#probe').addEventListener('submit', event => {
  event.preventDefault();
  const input = document.querySelector('#value');
  const mode = document.querySelector('#sink-mode');
  const result = document.querySelector('#result');
  if (mode.value === 'unsafe') result.innerHTML = input.value;
  else result.textContent = input.value;
  result.dataset.requestState = 'complete';
});`;
const fixtureHtml = '<!doctype html><title>Local DOM probe fixture</title><body>' +
  '<form id="probe" method="get"><select id="sink-mode"><option value="safe">Safe</option>' +
  '<option value="unsafe">Candidate path</option></select><input id="value">' +
  '<button type="submit">Submit</button></form><div id="result"></div>' +
  '<script src="/app.js"></script></body>';
const report = {
  status: 'running',
  mode: 'real_chromium_local_dialog_cdp',
  scope: '127.0.0.1 disposable fixture only',
  chromium_version: process.versions.chrome || null,
  task_api_requests: 0,
  model_forwards: 0,
  provider_calls: 0,
  external_scanner_probe_actions: 0,
  local_visible_probe_runs: 0,
  screenshot_calls: 0,
  automation_gate_initially_enabled: false,
  probe_dialog_dismiss_commands: 0,
};

function onceWithTimeout(emitter, eventName, timeoutMs = 8000) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      emitter.removeListener(eventName, onEvent);
      reject(new Error(`timeout_waiting_for_${eventName}`));
    }, timeoutMs);
    timer.unref?.();
    const onEvent = value => {
      clearTimeout(timer);
      resolve(value);
    };
    emitter.once(eventName, onEvent);
  });
}

async function closeServer(server) {
  if (!server?.listening) return;
  server.closeAllConnections?.();
  await new Promise(resolve => server.close(resolve));
}

(async () => {
  let server;
  let window;
  let capture;
  const requests = [];
  const dialogEvents = [];
  const dialogTask = { id: taskId, status: 'created' };
  const dialogGate = { paused: false, task: dialogTask, browserTaskId: dialogTask.id };
  try {
    await app.whenReady();
    server = http.createServer((request, response) => {
      requests.push({ method: request.method, path: request.url });
      if (request.url === '/ready') {
        response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
        response.end('<!doctype html><title>Local dialog fixture</title><body>Ready</body>');
        return;
      }
      if (request.url === '/') {
        response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
        response.end(fixtureHtml);
        return;
      }
      if (request.url === '/app.js') {
        response.writeHead(200, { 'content-type': 'application/javascript; charset=utf-8' });
        response.end(appScript);
        return;
      }
      if (request.url?.startsWith('/missing')) {
        response.writeHead(404);
        response.end('missing fixture image');
        return;
      }
      response.writeHead(404);
      response.end('not found');
    });
    await new Promise((resolve, reject) => {
      server.once('error', reject);
    // Keep this disposable server on the repository's explicit loopback allowlist;
    // the active adapter intentionally rejects arbitrary ephemeral target ports.
    server.listen(19793, '127.0.0.1', resolve);
    });
    const address = server.address();
    if (!address || typeof address === 'string') throw new Error('loopback_listener_unavailable');
    report.fixture_origin = `http://127.0.0.1:${address.port}`;

    window = new BrowserWindow({
      show: false,
      webPreferences: { partition: evalPartition, contextIsolation: true, nodeIntegration: false, sandbox: true },
    });
    await window.loadURL(`${report.fixture_origin}/ready`);
    capture = new BrowserSourceCapture(window.webContents, {
      autoDismissDialogs: () => isTaskBoundAutomatedBrowserDialog(dialogGate),
    });
    capture.on('javascript-dialog', row => dialogEvents.push(row));
    report.source_capture_ready = await Promise.race([
      capture.pageCaptureReady,
      new Promise(resolve => setTimeout(() => resolve(false), 10000)),
    ]);
    if (!report.source_capture_ready) {
      report.source_capture_error = capture.pageCaptureError || capture.error || 'capture_ready_timeout';
      throw new Error('browser_source_capture_not_ready');
    }
    const frameTree = await window.webContents.debugger.sendCommand('Page.getFrameTree');
    capture.mainFrameId = frameTree?.frameTree?.frame?.id || null;
    if (!capture.mainFrameId) throw new Error('main_frame_unavailable');
    const opening = onceWithTimeout(capture, 'javascript-dialog');
    const trigger = window.webContents.executeJavaScript(`(()=>{
      const image=new Image();
      image.onerror=()=>{document.body.dataset.before='yes';alert('${PRIVATE_MARKER}');document.body.dataset.after='yes'};
      image.src=${JSON.stringify(`${report.fixture_origin}/missing`)};
      return true;
    })()`);
    const opened = await opening;
    report.opening_disposition = opened.disposition;
    report.dialog_type = opened.dialog_type;
    report.frame_relation = opened.frame_relation;
    report.opening_message_length_bucket = opened.message_length_bucket;
    report.private_message_excluded = !JSON.stringify(opened).includes(PRIVATE_MARKER);
    if (opened.disposition !== 'left_open_for_user' || opened.frame_relation !== 'main_frame' ||
        !report.private_message_excluded) {
      throw new Error('real_chromium_dialog_opening_contract_failed');
    }

    dialogTask.status = 'preflight';
    report.same_task_binding = dialogGate.task.id === dialogGate.browserTaskId;
    report.automation_gate_enabled_after_opening = isTaskBoundAutomatedBrowserDialog(dialogGate);
    const resolution = onceWithTimeout(capture, 'javascript-dialog');
    report.dismiss_returned = await capture.dismissPendingDialogIfAutomated();
    const dismissed = await resolution;
    report.resolution_disposition = dismissed.disposition;
    report.same_dialog_resolution = dismissed.dialog_id === opened.dialog_id;
    report.resolution_message_excluded = !JSON.stringify(dismissed).includes(PRIVATE_MARKER);
    await trigger;
    report.page_resumed_after_dismissal = await window.webContents.executeJavaScript(
      'document.body.dataset.before === "yes" && document.body.dataset.after === "yes"');
    if (dismissed.disposition !== 'dismissed' || !report.same_dialog_resolution ||
        !report.resolution_message_excluded || !report.page_resumed_after_dismissal) {
      throw new Error('real_chromium_dialog_dismissal_contract_failed');
    }

    await window.loadURL(`${report.fixture_origin}/`);
    dialogTask.status = 'analyzing';
    const nonce = `bba-${randomBytes(12).toString('hex')}`;
    const command = {
      schema: 'bba-visible-browser-command-v1',
      command_id: 'a4444444-4444-4444-8444-444444444444',
      task_id: taskId,
      action_id: actionId,
      target_origin: report.fixture_origin,
      expected_source_sha256: createHash('sha256').update(appScript, 'utf8').digest('hex'),
      fixture_profile: 'dom_matched_suite_v1',
      browser_context_ref: browserContextRef,
      adapter_ref: 'local-dom-canary-v1',
      role_ref: 'dom_submit_candidate',
      submitted: true,
      form_mode: 'unsafe',
      nonce,
      allowed_requests: [{ method: 'GET', path: '/' }, { method: 'GET', path: '/app.js' },
        { method: 'GET', path: '/missing' }],
      command_token: randomBytes(32).toString('hex'),
    };
    const debug = window.webContents.debugger;
    const originalSendCommand = debug.sendCommand.bind(debug);
    const originalExecuteJavaScript = window.webContents.executeJavaScript.bind(window.webContents);
    let dismissCount = 0;
    const probeSignals = [];
    const pageEvaluations = [];
    const probeDebugListener = (_event, method, params) => {
      if (method === 'Page.javascriptDialogOpening')
        probeSignals.push({ type: params?.type || null, nonce_match: params?.message === nonce });
      else if (method === 'Page.javascriptDialogClosed')
        probeSignals.push({ closed: true, dismissed: params?.result === false });
    };
    debug.on('message', probeDebugListener);
    window.webContents.executeJavaScript = async (source, userGesture) => {
      const value = await originalExecuteJavaScript(source, userGesture);
      if (source.includes('crypto.subtle.digest') && value && typeof value === 'object') {
        pageEvaluations.push({
          phase: 'preflight',
          page_origin_matches: value.page_origin === report.fixture_origin,
          page_path: value.page_path || null,
          page_ready: value.page_ready === true,
          source_status: value.source_response_status ?? null,
          source_hash_matches: value.browser_source_sha256 === command.expected_source_sha256,
          result_empty: value.result_empty === true,
          form_present: value.form_present === true,
          input_present: value.input_present === true,
          mode_selector_present: value.mode_selector_present === true,
        });
      } else if (source.includes('form.requestSubmit') && value && typeof value === 'object') {
        pageEvaluations.push({ phase: 'submit', submitted: value.submitted === true,
          result_text_is_canary: value.result_text_is_canary === true });
      }
      return value;
    };
    debug.sendCommand = async (method, params) => {
      if (method === 'Page.handleJavaScriptDialog') dismissCount++;
      return originalSendCommand(method, params);
    };
    const beforeProbeDialogEvents = dialogEvents.length;
    const probeReceipt = await executeVisibleBrowserCommand({
      command,
      taskId,
      actionId,
      targetOrigin: report.fixture_origin,
      contents: window.webContents,
      generation: 1,
      browserContext: { taskId, browserContextRef,
        partition: evalPartition, generation: 1, fresh: true },
      isVisible: () => true,
      isActive: () => isTaskBoundAutomatedBrowserDialog({ paused: false,
        task: { id: taskId, status: 'analyzing' }, browserTaskId: taskId }),
      blockedRequestCount: () => 0,
    });
    report.local_visible_probe_runs = 1;
    const probeDialogEvents = dialogEvents.slice(beforeProbeDialogEvents);
    report.probe_receipt_status = probeReceipt.status;
    report.probe_receipt_failure_class = probeReceipt.failure_class || null;
    report.probe_signals = probeSignals;
    report.probe_page_evaluations = pageEvaluations;
    report.probe_dialog_count = probeReceipt.observation?.dialog_count ?? null;
    report.probe_expected_nonce_matches = probeReceipt.observation?.expected_dialog_matches ?? null;
    report.probe_nonce_sha256_matches = probeReceipt.observation?.probe_nonce_sha256 ===
      createHash('sha256').update(nonce, 'utf8').digest('hex');
    report.probe_dialog_dismiss_commands = dismissCount;
    report.probe_dialog_event_count = probeDialogEvents.length;
    report.probe_dialog_disposition = probeDialogEvents[0]?.disposition ?? null;
    report.probe_dialog_message_excluded = probeDialogEvents.every(row => !JSON.stringify(row).includes(nonce));
    report.probe_nonce_excluded = !JSON.stringify(report).includes(nonce);
    report.fixture_requests_within_allowlist = requests.every(row => row.method === 'GET' &&
      ['/', '/ready', '/app.js', '/missing'].includes(row.path));
    if (probeReceipt.status !== 'completed' || report.probe_dialog_count !== 1 ||
        report.probe_expected_nonce_matches !== 1 || !report.probe_nonce_sha256_matches ||
        report.probe_dialog_dismiss_commands !== 1 || report.probe_dialog_event_count !== 1 ||
        report.probe_dialog_disposition !== 'dismissed' || !report.probe_dialog_message_excluded ||
        !report.probe_nonce_excluded || !report.fixture_requests_within_allowlist) {
      throw new Error('real_chromium_probe_dialog_contract_failed');
    }
    report.status = 'passed';
  } catch (error) {
    report.status = 'failed';
    report.failure_class = String(error?.message || 'dialog_cdp_smoke_failed').slice(0, 120);
  } finally {
    if (capture?.contents?.debugger?.isAttached?.()) {
      try { capture.contents.debugger.detach(); } catch {}
    }
    if (window && !window.isDestroyed()) window.destroy();
    await closeServer(server).catch(() => {});
    fs.writeFileSync(reportPath, JSON.stringify(report, null, 2), 'utf8');
    app.quit();
  }
})();
