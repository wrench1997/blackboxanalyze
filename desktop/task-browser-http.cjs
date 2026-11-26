'use strict';

// Execute one server-issued, preflight-bound HTTP request with the same
// Chromium Session used by the task BrowserView. The wire bodies live only in
// memory and must never be copied into task events, logs, or model context.

const { isIP } = require('node:net');
const { createHash } = require('node:crypto');

const MAX_REQUEST_BYTES = 16 * 1024;
const MAX_RESPONSE_BYTES = 64 * 1024;
const DEFAULT_TIMEOUT_MS = 12000;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const HASH = /^[0-9a-f]{64}$/i;
const ALLOWED_METHODS = new Set(['GET', 'POST']);
const ALLOWED_HEADERS = new Set(['accept', 'content-type', 'x-sift-probe', 'x-lab-role']);
const WIRE_HEADERS = new Set(['accept', 'content-type', 'x-sift-probe']);
const ALLOWED_CONTENT_TYPES = new Set([
  'application/json', 'application/x-www-form-urlencoded', 'application/xml',
]);
const SAFE_RESPONSE_HEADERS = new Set(['content-type', 'content-length', 'location', 'cache-control']);
const SENSITIVE_QUERY_KEYS = new Set([
  'password', 'passwd', 'secret', 'token', 'access_token', 'refresh_token',
  'csrf', 'csrf_token', 'cookie', 'session', 'sessionid', 'session_id',
  'authorization', 'auth', 'bearer', 'jwt', 'api_key', 'apikey',
  'client_secret', 'credential', 'credentials', 'private_key', 'signature',
]);
const IDENTITY_KEYS = [
  'task_id', 'target_origin', 'method', 'path_sha256', 'path_segment_count',
  'query_field_names', 'content_type', 'request_bytes', 'request_body_sha256',
  'request_sha256',
].sort();
const COMMAND_KEYS = [
  'schema', 'command_id', 'command_token', 'task_id', 'action_id', 'target_origin',
  'preflight_sha256', 'method', 'url', 'headers', 'body_b64', 'request_identity',
].sort();
const PLANNED_COMMAND_KEYS = [...COMMAND_KEYS, 'plan_receipt_sha256'].sort();

function failure(code, message = code) {
  const error = new Error(message);
  error.code = code;
  return error;
}

function sha256(value) {
  return createHash('sha256').update(value).digest('hex');
}

function canonicalJson(value) {
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
  if (value && typeof value === 'object') {
    return `{${Object.keys(value).sort().map(key =>
      `${JSON.stringify(key)}:${canonicalJson(value[key])}`).join(',')}}`;
  }
  return JSON.stringify(value);
}

function canonicalOrigin(value) {
  if (typeof value !== 'string' || !value || value.length > 2048 || /\s/.test(value))
    throw failure('target_mismatch');
  let parsed;
  try { parsed = new URL(value); } catch { throw failure('target_mismatch'); }
  if (!['http:', 'https:'].includes(parsed.protocol) || !parsed.hostname ||
      parsed.username || parsed.password || !['', '/'].includes(parsed.pathname) ||
      parsed.search || parsed.hash)
    throw failure('target_mismatch');
  return parsed.origin;
}

function isLoopbackOrigin(origin) {
  let hostname;
  try { hostname = new URL(origin).hostname.replace(/^\[|\]$/g, '').toLowerCase(); }
  catch { return false; }
  return hostname === 'localhost' || (isIP(hostname) !== 0 &&
    (hostname === '::1' || hostname.startsWith('127.')));
}

function isUuid(value) {
  return typeof value === 'string' && UUID.test(value) &&
    value === value.toLowerCase();
}

function validateRawPath(rawUrl, parsed) {
  const afterScheme = rawUrl.replace(/^[a-z][a-z0-9+.-]*:\/\/[^/?#]*/i, '');
  const rawPath = afterScheme.split(/[?#]/, 1)[0] || '/';
  let segments;
  try { segments = rawPath.split('/').map(part => decodeURIComponent(part)); }
  catch { throw failure('unsupported_command'); }
  if (segments.includes('..')) throw failure('unsupported_command');
  if (!parsed.pathname.startsWith('/')) throw failure('unsupported_command');
}

function expectedRequestIdentity({ taskId, targetOrigin, method, url, headers, body }) {
  const parsed = new URL(url);
  const contentType = String(headers['content-type'] || '').split(';', 1)[0].trim().toLowerCase() || null;
  const queryFieldNames = [...new Set([...parsed.searchParams.keys()].map(key => key.slice(0, 64)))].sort();
  const identity = {
    task_id: taskId,
    target_origin: targetOrigin,
    method,
    path_sha256: sha256(Buffer.from(parsed.pathname || '/', 'utf8')),
    path_segment_count: (parsed.pathname || '/').split('/').filter(Boolean).length,
    query_field_names: queryFieldNames,
    content_type: contentType,
    request_bytes: body.length,
    request_body_sha256: sha256(body),
  };
  return { ...identity, request_sha256: sha256(Buffer.from(canonicalJson(identity), 'utf8')) };
}

function validateTaskBoundBrowserHttpCommand(command, expected) {
  const keys=command&&typeof command==='object'&&!Array.isArray(command)
    ?Object.keys(command).sort().join(','):'';
  const planBound=Object.hasOwn(command||{},'plan_receipt_sha256');
  if (!command || typeof command !== 'object' || Array.isArray(command) ||
      keys !== (planBound?PLANNED_COMMAND_KEYS:COMMAND_KEYS).join(',') ||
      command.schema !== 'bba-task-browser-http-v1' ||
      !isUuid(command.command_id) || !isUuid(command.action_id) ||
      !isUuid(command.task_id) || command.task_id !== expected?.taskId ||
      !HASH.test(command.command_token || '') ||
      !HASH.test(command.preflight_sha256 || '') ||
      (planBound && !HASH.test(command.plan_receipt_sha256 || '')) ||
      command.preflight_sha256 !== expected?.preflightSha256 ||
      !ALLOWED_METHODS.has(command.method))
    throw failure('unsupported_command');

  let targetOrigin;
  try { targetOrigin = canonicalOrigin(command.target_origin); }
  catch { throw failure('target_mismatch'); }
  if (targetOrigin !== expected?.targetOrigin || command.target_origin !== targetOrigin ||
      !isLoopbackOrigin(targetOrigin))
    throw failure('target_mismatch');

  if (typeof command.url !== 'string' || command.url.length > 2048 || /\s/.test(command.url))
    throw failure('unsupported_command');
  let parsed;
  try { parsed = new URL(command.url); } catch { throw failure('unsupported_command'); }
  if (parsed.origin !== targetOrigin || parsed.username || parsed.password || parsed.hash)
    throw failure('target_mismatch');
  validateRawPath(command.url, parsed);
  for (const key of parsed.searchParams.keys()) {
    const normalized = key.toLowerCase().replace(/-/g, '_');
    if (SENSITIVE_QUERY_KEYS.has(normalized)) throw failure('unsupported_command');
  }

  if (!command.headers || typeof command.headers !== 'object' || Array.isArray(command.headers) ||
      Object.getPrototypeOf(command.headers) !== Object.prototype)
    throw failure('unsupported_command');
  const headers = {};
  for (const [key, value] of Object.entries(command.headers)) {
    const name = key.toLowerCase();
    if (!ALLOWED_HEADERS.has(name) || typeof value !== 'string' || value.length > 512 ||
        /[\r\n]/.test(value) || Object.hasOwn(headers, name))
      throw failure('unsupported_command');
    if (name === 'x-lab-role' && !isLoopbackOrigin(targetOrigin))
      throw failure('unsupported_command');
    headers[name] = value;
  }
  const contentType = String(headers['content-type'] || '').split(';', 1)[0].trim().toLowerCase();
  let body;
  if (typeof command.body_b64 !== 'string' || command.body_b64.length > Math.ceil(MAX_REQUEST_BYTES / 3) * 4)
    throw failure('request_body_limit');
  try { body = Buffer.from(command.body_b64, 'base64'); }
  catch { throw failure('unsupported_command'); }
  if (body.toString('base64') !== command.body_b64 || body.length > MAX_REQUEST_BYTES)
    throw failure('request_body_limit');
  if (command.method === 'GET' && body.length !== 0) throw failure('unsupported_command');
  if (command.method === 'POST' && !ALLOWED_CONTENT_TYPES.has(contentType))
    throw failure('unsupported_command');

  const identity = command.request_identity;
  if (!identity || typeof identity !== 'object' || Array.isArray(identity) ||
      Object.keys(identity).sort().join(',') !== IDENTITY_KEYS.join(',') ||
      canonicalJson(identity) !== canonicalJson(expectedRequestIdentity({
        taskId: command.task_id, targetOrigin, method: command.method,
        url: command.url, headers, body,
      })))
    throw failure('request_identity_mismatch');

  return { targetOrigin, url: command.url, method: command.method, headers, body,
    requestIdentity: identity,
    planReceiptSha256:planBound?command.plan_receipt_sha256:null };
}

async function readBoundedResponse(response, maxBytes = MAX_RESPONSE_BYTES) {
  const declared = response.headers?.get?.('content-length');
  if (declared && /^\d+$/.test(declared) && Number(declared) > maxBytes)
    throw failure('response_limit_exceeded');
  if (!response.body) return Buffer.alloc(0);
  const reader = response.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const chunk = Buffer.from(value);
      total += chunk.length;
      if (total > maxBytes) {
        await reader.cancel().catch(() => {});
        throw failure('response_limit_exceeded');
      }
      chunks.push(chunk);
    }
  } finally {
    try { reader.releaseLock(); } catch {}
  }
  return Buffer.concat(chunks, total);
}

async function executeTaskBoundBrowserHttpCommand({
  command, taskId, targetOrigin, preflightSha256, contents, session,
  isVisible, isActive, timeoutMs = DEFAULT_TIMEOUT_MS,
}) {
  const validated = validateTaskBoundBrowserHttpCommand(command,
    { taskId, targetOrigin, preflightSha256 });
  if (!contents || contents.isDestroyed?.() || !contents.session ||
      !session || contents.session !== session)
    throw failure('browser_session_mismatch');
  if (typeof isActive !== 'function' || !isActive()) throw failure('task_state_changed');
  if (typeof isVisible !== 'function' || !isVisible()) throw failure('browser_unavailable');
  let currentOrigin;
  try { currentOrigin = new URL(contents.getURL()).origin; }
  catch { throw failure('page_precondition_failed'); }
  if (currentOrigin !== validated.targetOrigin) throw failure('target_mismatch');
  if (typeof timeoutMs !== 'number' || !Number.isFinite(timeoutMs) || timeoutMs < 100 || timeoutMs > 60000)
    throw failure('invalid_timeout');

  const controller = new AbortController();
  let timeoutTriggered = false;
  const timer = setTimeout(() => {
    timeoutTriggered = true;
    controller.abort();
  }, timeoutMs);
  const wireHeaders = Object.fromEntries(Object.entries(validated.headers)
    .filter(([name]) => WIRE_HEADERS.has(name)));
  const fetchOptions = {
    method: validated.method,
    headers: wireHeaders,
    credentials: 'include',
    redirect: 'manual',
    cache: 'no-store',
    signal: controller.signal,
  };
  if (validated.method === 'POST') fetchOptions.body = validated.body;

  try {
    // Electron Session.fetch uses Chromium's network stack and this exact
    // BrowserView partition. It is not Node's fetch or an independent client.
    const response = await session.fetch(validated.url, fetchOptions);
    if (timeoutTriggered) throw failure('browser_result_timeout');
    if (!isActive()) throw failure('browser_execution_unknown');
    if (!response || response.redirected === true || response.status === 0 ||
        response.type === 'opaqueredirect' ||
        (Number.isInteger(response.status) && response.status >= 300 && response.status < 400))
      throw failure('browser_redirect_rejected');
    if (!Number.isInteger(response.status) || response.status < 100 || response.status > 599)
      throw failure('browser_response_invalid');

    const body = await readBoundedResponse(response);
    if (!isActive()) throw failure('browser_execution_unknown');
    const safeHeaders = {};
    response.headers?.forEach?.((value, key) => {
      const name = String(key).toLowerCase();
      if (SAFE_RESPONSE_HEADERS.has(name) && typeof value === 'string' &&
          value.length <= 1024 && !/[\r\n]/.test(value))
        safeHeaders[name] = value;
    });
    safeHeaders['content-length'] = String(body.length);
    return {
      status_code: response.status,
      final_url: validated.url,
      redirected: false,
      headers: safeHeaders,
      body,
      body_sha256: sha256(body),
      request_sha256: validated.requestIdentity.request_sha256,
    };
  } catch (error) {
    if (error?.code) throw error;
    if (timeoutTriggered || error?.name === 'AbortError') throw failure('browser_result_timeout');
    throw failure('browser_execution_unknown');
  } finally {
    clearTimeout(timer);
  }
}

module.exports = {
  ALLOWED_CONTENT_TYPES,
  DEFAULT_TIMEOUT_MS,
  MAX_REQUEST_BYTES,
  MAX_RESPONSE_BYTES,
  executeTaskBoundBrowserHttpCommand,
  expectedRequestIdentity,
  validateTaskBoundBrowserHttpCommand,
};
