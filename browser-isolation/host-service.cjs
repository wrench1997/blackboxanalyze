'use strict';
/**
 * Task-bound admission layer for the isolated container browser.
 *
 * Start-up is deliberately explicit: the caller supplies a valid network
 * attestation, and every /open must also supply a valid host action report.
 * The service reads the task from the local task API and refuses a URL whose
 * origin differs from the task's locked target origin.
 *
 * Action receipts are written to a local JSONL audit log only. They are NOT
 * persisted as task browser-action evidence: the container uses CDP trusted
 * input, but the task ledger's browser-action contract is Electron-specific.
 */
const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');
const { randomBytes, randomUUID, createHash } = require('node:crypto');
const { isDeepStrictEqual } = require('node:util');
const { decideExternalAutomation } = require('./attestation.cjs');

const MAX_BODY = 65536;
const ACTIONS = new Set(['navigate', 'click', 'fill', 'screenshot', 'snapshot', 'probe']);

function loopbackOrigin(value) {
  let url;
  try { url = new URL(value); } catch { throw new Error('task_api_origin_invalid'); }
  if (url.protocol !== 'http:' || url.hostname !== '127.0.0.1' || url.username || url.password ||
      (url.pathname !== '/' && url.pathname !== '') || url.search || url.hash) throw new Error('task_api_origin_invalid');
  return url.origin;
}
function isTaskId(value) { return typeof value === 'string' && /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(value); }

function createIsolatedBrowserService({ host, taskApiOrigin, taskToken = '', fetchTask, receiptsPath, token = randomBytes(32).toString('hex'), fixtureAdmission = null, persistFixtureCapture = null } = {}) {
  if (!host || typeof host.start !== 'function') throw new TypeError('host_required');
  if (typeof fetchTask !== 'function' && !taskApiOrigin) throw new Error('task_api_origin_invalid');
  const apiOrigin = typeof fetchTask === 'function' ? null : loopbackOrigin(taskApiOrigin);
  const logPath = receiptsPath || path.join(host.workspace || process.cwd(), 'receipts.jsonl');
  let server = null, origin = null, opened = null, opening = false, closing = false, openingDone = null, actingDone = null, monitoringDone = null, monitorTimer = null, shutdown = null, cleanupFailed = false;

  async function closeHost() {
    try { await host.close(); cleanupFailed = false; }
    catch { cleanupFailed = true; throw Error('browser_cleanup_failed'); }
  }

  const send = (response, status, value) => {
    const body = JSON.stringify(value);
    response.writeHead(status, { 'content-type': 'application/json', 'cache-control': 'no-store' });
    response.end(body);
  };
  const authorized = request => request.headers['x-bba-isolation-token'] === token;

  async function readJson(request) {
    let body = '';
    for await (const chunk of request) {
      body += chunk;
      if (Buffer.byteLength(body, 'utf8') > MAX_BODY) throw new Error('request_too_large');
    }
    try { return JSON.parse(body || '{}'); } catch { throw new Error('request_json_invalid'); }
  }

  async function task(taskId) {
    if (!isTaskId(taskId)) throw new Error('task_id_invalid');
    let value;
    if (typeof fetchTask === 'function') {
      value = await fetchTask(taskId);
    } else {
      const headers = { accept: 'application/json' };
      if (taskToken) headers['x-bba-task-token'] = taskToken;
      const response = await fetch(`${apiOrigin}/api/audit/tasks/${taskId}`, { headers, redirect: 'error', signal: AbortSignal.timeout(5000) });
      if (!response.ok) throw new Error('task_lookup_failed');
      value = await response.json();
    }
    if (!value || value.id !== taskId) throw new Error('task_record_incomplete');
    return value;
  }

  function targetOrigin(value) {
    let url;
    try { url = new URL(value); } catch { throw new Error('target_url_invalid'); }
    if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.hash) throw new Error('target_url_invalid');
    return url.origin;
  }

  function appendReceipt(receipt) {
    fs.mkdirSync(path.dirname(logPath), { recursive: true });
    fs.appendFileSync(logPath, JSON.stringify(receipt) + '\n', 'utf8');
  }

  function fixtureAllowed(row, url) {
    if (typeof fixtureAdmission !== 'function' || fixtureAdmission({ task: row, url }) !== true) return false;
    if (!row.config?.scope_contract) return true; // Legacy in-memory fixture tests only.
    // Only an explicitly injected, already-running local fixture with its
    // task-backed budget relay can opt in. The production bridge injects none.
    const httpFixture = url === 'http://bba-target:8080/' && host.fixtureScopedHttp === true && host.targetOrigin === 'http://bba-target:8080';
    const httpsFixture = url === 'https://bba-target:8443/' && host.fixtureScopedHttps === true && host.targetOrigin === 'https://bba-target:8443';
    if ((!httpFixture && !httpsFixture) || !host.started || host.fixtureBudgetRelay?.healthy !== true || !host.fixtureScope ||
        (host.fixtureLiveObserver === true && host.fixtureObserver?.healthy !== true) ||
        (host.fixtureNavigationDepth === true && host.fixtureNavigationGuard?.healthy !== true)) return false;
    try {
      const { validatePassiveWebScope } = require('../desktop/authorized-web-scope.cjs');
      return isDeepStrictEqual(validatePassiveWebScope(row.config.scope_contract), validatePassiveWebScope(host.fixtureScope));
    } catch { return false; }
  }

  async function requireCurrentTask(taskId, url, expectedOrigin) {
    let timer;
    const current = await Promise.race([
      task(taskId), new Promise((_, reject) => { timer = setTimeout(() => reject(Error('task_lookup_timeout')), 5000); }),
    ]).finally(() => clearTimeout(timer));
    if (current.target_origin !== expectedOrigin || current.status !== 'created' ||
        !['website_only', 'joined'].includes(current.lane_mode) || !fixtureAllowed(current, url))
      throw Error('browser_task_authorization_changed');
  }

  function stopMonitor() { if (monitorTimer) clearTimeout(monitorTimer); monitorTimer = null; }
  function scheduleMonitor() {
    stopMonitor();
    if (!opened || closing) return;
    monitorTimer = setTimeout(() => {
      monitorTimer = null;
      if (!opened || closing) return;
      const binding = opened;
      monitoringDone = (async () => {
        try { await requireCurrentTask(binding.taskId, binding.url, binding.origin); }
        catch {
          if (opened === binding && !closing) {
            closing = true;
            opened = null;
            try { await closeHost(); } catch { /* status exposes the failed cleanup */ } finally { closing = false; }
          }
        }
      })().finally(() => { monitoringDone = null; scheduleMonitor(); });
    }, 2000);
    monitorTimer.unref?.();
  }

  async function open(request, response) {
    if (opening || closing) throw new Error('browser_transition_in_progress');
    if (cleanupFailed) throw new Error('browser_cleanup_failed');
    if (opened) throw new Error('browser_already_open');
    opening = true;
    let finishOpening;
    openingDone = new Promise(resolve => { finishOpening = resolve; });
    let hostStartAttempted = false;
    try {
    const body = await readJson(request);
    const taskId = body.taskId;
    const url = body.url;
    const taskRecord = await task(taskId);
    const originValue = targetOrigin(url);
    const targetHost = new URL(url).hostname;
    if (['127.0.0.1', 'localhost', '[::1]', '::1'].includes(targetHost))
      throw new Error('container_browser_local_target_unsupported');
    if (typeof taskRecord.target_origin !== 'string' || new URL(taskRecord.target_origin).origin !== originValue)
      throw new Error('task_origin_mismatch');
    if (!['website_only', 'joined'].includes(taskRecord.lane_mode)) throw new Error('task_lane_unsupported');
    if (taskRecord.status !== 'created') throw new Error('task_not_created');
    // This host currently enforces only an origin, not the task's authorized
    // path exclusions or request budget. Never interpret that as full scope.
    // fixtureAdmission is injected only by isolated local tests, never by the UI.
    if (!fixtureAllowed(taskRecord, url))
      throw new Error('container_browser_scope_enforcement_unavailable');
    const decision = decideExternalAutomation({
      origin: url, attestation: host.attestation, hostReport: body.hostReport ?? null, host: 'container_chromium',
    });
    if (!decision.allowed) throw new Error(decision.code || 'external_browser_automation_denied');
    hostStartAttempted = true;
    await host.start({ url });
    await requireCurrentTask(taskId, url, originValue);
    const page = await host.act({ type: 'navigate', url });
    await requireCurrentTask(taskId, url, originValue);
    opened = { taskId, url, origin: originValue, title: page.title || '' };
    scheduleMonitor();
    appendReceipt({ at: new Date().toISOString(), type: 'open', task_id: taskId, origin: originValue,
      classification: 'client_control_receipt_not_vulnerability_evidence', attestation: decision.attestation?.valid === true,
      host_attestation: decision.host_attestation?.valid === true });
    return { opened: true, task_id: taskId, origin: originValue, url: opened.url, title: opened.title };
    } catch (error) {
      if (hostStartAttempted && !opened) await closeHost();
      throw error;
    } finally { opening = false; finishOpening(); openingDone = null; }
  }

  async function act(request, response) {
    if (opening || closing || actingDone) throw new Error('browser_transition_in_progress');
    if (cleanupFailed) throw new Error('browser_cleanup_failed');
    if (!opened) throw new Error('browser_not_open');
    const binding = opened;
    let finishAct;
    actingDone = new Promise(resolve => { finishAct = resolve; });
    try {
    if (monitoringDone) await monitoringDone;
    if (cleanupFailed) throw Error('browser_cleanup_failed');
    if (opened !== binding || closing) throw Error('browser_task_authorization_changed');
    const body = await readJson(request);
    if (!ACTIONS.has(body.type)) throw new Error('action_type_invalid');
    try { await requireCurrentTask(binding.taskId, binding.url, binding.origin); }
    catch {
      if (opened === binding) { opened = null; await closeHost(); }
      else if (monitoringDone) await monitoringDone;
      throw Error('browser_task_authorization_changed');
    }
    if (opened !== binding || closing) throw Error('browser_task_authorization_changed');
    let result;
    try { result = await host.act(body); }
    catch (error) {
      if (opened !== binding) { if (monitoringDone) await monitoringDone; throw Error('browser_task_authorization_changed'); }
      if (error?.message === 'browser_action_target_not_found') throw error;
      stopMonitor();
      try { await closeHost(); } finally { opened = null; }
      throw Error('browser_action_failed_host_closed');
    }
    if (opened !== binding || closing) { if (monitoringDone) await monitoringDone; throw Error('browser_task_authorization_changed'); }
    try { await requireCurrentTask(binding.taskId, binding.url, binding.origin); }
    catch {
      if (opened === binding) { opened = null; await closeHost(); }
      else if (monitoringDone) await monitoringDone;
      throw Error('browser_task_authorization_changed');
    }
    if (opened !== binding || closing) { if (monitoringDone) await monitoringDone; throw Error('browser_task_authorization_changed'); }
    const receipt = {
      action_id: randomUUID(), at: new Date().toISOString(), type: body.type,
      task_id: opened.taskId, origin: opened.origin,
      url: result.url || '', title: result.title || '',
      trusted: result.trusted || { click: false, input: false },
      screenshot_sha256: result.screenshot_sha256 || null,
      screenshot_bytes: result.screenshot_bytes || null,
      classification: 'client_control_receipt_not_vulnerability_evidence',
      ledger: 'local_receipt_log_not_task_evidence',
    };
    appendReceipt(receipt);
    return { ...result, action_id: receipt.action_id, task_id: receipt.task_id, classification: receipt.classification, ledger: receipt.ledger };
    } finally { finishAct(); actingDone = null; if (!monitorTimer) scheduleMonitor(); }
  }

  // Test-only capture: the trusted injected callback receives raw bytes and
  // returns a projection. The renderer/production bridge never injects it.
  async function captureFixture(request) {
    if (opening || closing || actingDone) throw Error('browser_transition_in_progress');
    if (cleanupFailed) throw Error('browser_cleanup_failed');
    if (!opened) throw Error('browser_not_open');
    if (typeof persistFixtureCapture !== 'function' || typeof host.captureFixture !== 'function') throw Error('browser_fixture_capture_unavailable');
    const binding = opened;
    let finishAct;
    actingDone = new Promise(resolve => { finishAct = resolve; });
    const ensureCurrent = async () => {
      try { await requireCurrentTask(binding.taskId, binding.url, binding.origin); }
      catch {
        if (opened === binding) { opened = null; await closeHost(); }
        else if (monitoringDone) await monitoringDone;
        throw Error('browser_task_authorization_changed');
      }
      if (opened !== binding || closing) throw Error('browser_task_authorization_changed');
    };
    try {
      if (monitoringDone) await monitoringDone;
      if (cleanupFailed) throw Error('browser_cleanup_failed');
      if (opened !== binding || closing) throw Error('browser_task_authorization_changed');
      const body = await readJson(request);
      if (!body || Object.keys(body).length !== 1 || !['single', 'multi', 'current'].includes(body.profile)) throw Error('browser_fixture_capture_invalid');
      await ensureCurrent();
      let capture;
      try { capture = await host.captureFixture(body.profile); }
      catch {
        if (opened !== binding) { if (monitoringDone) await monitoringDone; throw Error('browser_task_authorization_changed'); }
        stopMonitor(); try { await closeHost(); } finally { opened = null; }
        throw Error('browser_fixture_capture_failed');
      }
      await ensureCurrent();
      let result;
      try { result = await persistFixtureCapture({ taskId: binding.taskId, profile: body.profile, capture }); }
      catch {
        if (opened !== binding || closing) { if (monitoringDone) await monitoringDone; throw Error('browser_task_authorization_changed'); }
        throw Error('browser_fixture_persistence_failed');
      }
      await ensureCurrent();
      if (!result || result.task_id !== binding.taskId || !Number.isSafeInteger(result.task_revision) || result.task_revision < 0 ||
          result.collector !== 'container_cdp_dom_and_network_partial' || result.coverage !== 'partial' ||
          !Array.isArray(result.scripts) || result.scripts.length > 32) throw Error('browser_fixture_projection_invalid');
      return { task_id: binding.taskId, revision: result.task_revision, script_count: result.scripts.length,
        coverage: 'partial', classification: 'client_observation_not_vulnerability_evidence' };
    } finally { finishAct(); actingDone = null; if (!monitorTimer) scheduleMonitor(); }
  }

  async function route(request, response) {
    if (!authorized(request)) return send(response, 401, { error: 'isolation_token_invalid' });
    if (request.method === 'GET' && request.url === '/status') {
      return send(response, 200, { open: cleanupFailed ? null : Boolean(opened), task_id: opened?.taskId || null,
        origin: opened?.origin || null, cleanup_failed: cleanupFailed, receipts: logPath, classification: 'client_control_receipt_not_vulnerability_evidence' });
    }
    if (request.method === 'POST' && request.url === '/open') return send(response, 200, await open(request, response));
    if (request.method === 'POST' && request.url === '/act') return send(response, 200, await act(request, response));
    if (request.method === 'POST' && request.url === '/capture-fixture') return send(response, 200, await captureFixture(request));
    if (request.method === 'POST' && request.url === '/close') {
      if (opening || closing || actingDone || monitoringDone) return send(response, 409, { error: 'browser_transition_in_progress' });
      closing = true;
      stopMonitor();
      try { await closeHost(); opened = null; } finally { closing = false; }
      return send(response, 200, { closed: true });
    }
    return send(response, 404, { error: 'route_not_found' });
  }

  return {
    async start() {
      if (closing) throw new Error('browser_service_closed');
      if (server) return { origin, token };
      server = http.createServer((request, response) => {
        route(request, response).catch(error => send(response, 403, { error: String(error.message || 'isolation_denied').slice(0, 120) }));
      });
      await new Promise((resolve, reject) => {
        server.once('error', reject);
        server.listen(0, '127.0.0.1', resolve);
      });
      origin = `http://127.0.0.1:${server.address().port}`;
      return { origin, token };
    },
    async close() {
      if (shutdown) return shutdown;
      closing = true;
      stopMonitor();
      shutdown = (async () => {
        const serverClosed = server ? new Promise((resolve, reject) => server.close(error => error ? reject(error) : resolve())) : Promise.resolve();
        try {
          if (openingDone) await openingDone;
          if (actingDone) await actingDone;
          if (monitoringDone) await monitoringDone;
          if (opened || cleanupFailed) { await closeHost(); opened = null; }
        } finally { await serverClosed; server = null; }
      })();
      try { return await shutdown; }
      catch (error) { shutdown = null; throw error; }
    },
    get state() { return { origin, token, opened: Boolean(opened), operation_in_progress: Boolean(actingDone), cleanup_failed: cleanupFailed, receipts: logPath }; },
  };
}

module.exports = { createIsolatedBrowserService, MAX_BODY };
