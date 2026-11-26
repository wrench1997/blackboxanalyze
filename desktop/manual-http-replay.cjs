'use strict';

const { createHash, randomUUID } = require('node:crypto');
const { targetURL } = require('./policy.cjs');
const { requestShapeForTaskObservation, responseShapeForTaskObservation } = require('./http-observation.cjs');
const { MAX_EDITABLE_FORM_BYTES, decodeFormComponent, encodeFormComponent, editablePostForm } =
  require('./browser-interception.cjs');

const SCHEMA = 'bba-manual-http-replay-result-v1';
const MANUAL_REPLAY_COMPARISON_SCHEMA = 'bba-manual-http-replay-comparison-v1';
const MANUAL_REPLAY_CLASSIFICATION = 'client_observation_not_vulnerability_evidence';
const MAX_SENDS_PER_TASK_SESSION = 8;
const MAX_RESPONSE_BYTES = 64 * 1024;
const DEFAULT_TIMEOUT_MS = 5000;
const MAX_CAPTURED_POST_FORMS = 32;
const SENSITIVE_QUERY_KEY = /(?:authorization|cookie|token|secret|password|passwd|credential|session|api[-_]?key|csrf|jwt|signature)/i;
const SENSITIVE_FORM_KEY = SENSITIVE_QUERY_KEY;

function exactKeys(value, expected) {
  return value && typeof value === 'object' && !Array.isArray(value) &&
    Object.keys(value).sort().join(',') === [...expected].sort().join(',');
}

function safeQueryKeys(url) {
  return [...new Set([...url.searchParams.keys()])].filter(name =>
    name.length > 0 && name.length <= 64 && !/[\x00-\x1f\x7f]/.test(name) &&
    !SENSITIVE_QUERY_KEY.test(name));
}

function isEligiblePostShape(shape) {
  return !!shape && shape.schema === 'bba-http-request-shape-v2' &&
    shape.state === 'observed' && shape.media_type_class === 'urlencoded' &&
    shape.body_shape === 'urlencoded_pairs' && ['utf8', 'unknown'].includes(shape.charset_class) &&
    ['form_urlencoded', 'mixed'].includes(shape.encoding_chain) &&
    shape.parameter_projection_state === 'observed' && shape.parameters_truncated === false;
}

function capturedPostForm(details, requestHeaders, requestShape) {
  if (String(details?.method || '').toUpperCase() !== 'POST' || !isEligiblePostShape(requestShape)) return null;
  const uploadData = details?.uploadData;
  if (!Array.isArray(uploadData) || uploadData.length !== 1 ||
      !uploadData[0] || Object.hasOwn(uploadData[0], 'file') || !Object.hasOwn(uploadData[0], 'bytes')) return null;
  const raw = uploadData[0].bytes;
  if (!Buffer.isBuffer(raw) && !(raw instanceof Uint8Array)) return null;
  const bytes = Buffer.from(raw);
  if (bytes.length < 1 || bytes.length > MAX_EDITABLE_FORM_BYTES) return null;
  let body;
  try { body = new TextDecoder('utf-8', { fatal: true }).decode(bytes); }
  catch { return null; }
  const fields = editablePostForm({ postData: body, headers: requestHeaders });
  if (!Array.isArray(fields) || fields.length < 1 || fields.length > 64 ||
      fields.some(name => name.length > 64 || SENSITIVE_FORM_KEY.test(name))) return null;
  // Duplicate names make an exact single-field edit ambiguous; do not offer them.
  const segments = body.split('&');
  if (segments.length !== fields.length) return null;
  return { body, fields };
}

function formVariantBody(form, name, value) {
  const segments = form.body.split('&');
  const matches = [];
  try {
    for (let index = 0; index < segments.length; index += 1) {
      const equals = segments[index].indexOf('=');
      if (equals <= 0) return null;
      const fieldName = decodeFormComponent(segments[index].slice(0, equals));
      if (fieldName === name) matches.push({ index, equals,
        current: decodeFormComponent(segments[index].slice(equals + 1)) });
    }
  } catch { return null; }
  if (matches.length !== 1 || matches[0].current === value) return null;
  segments[matches[0].index] = segments[matches[0].index].slice(0, matches[0].equals + 1) +
    encodeFormComponent(value);
  const body = segments.join('&');
  return Buffer.byteLength(body, 'utf8') <= MAX_EDITABLE_FORM_BYTES ? body : null;
}

function bodyLengthBucket(bytes, state) {
  if (state === 'not_observed') return 'not_observed';
  if (state === 'unavailable' || !Number.isInteger(bytes)) return 'unknown';
  if (state === 'partial') return 'unknown';
  if (state === 'truncated') return bytes >= MAX_RESPONSE_BYTES ? '65536+' : 'unknown';
  if (bytes === 0) return '0';
  if (bytes <= 255) return '1-255';
  if (bytes <= 1023) return '256-1023';
  if (bytes <= 4095) return '1024-4095';
  if (bytes <= 16383) return '4096-16383';
  if (bytes <= MAX_RESPONSE_BYTES) return '16384-65536';
  return '65536+';
}

function classifiedFailure(error, timedOut) {
  if (timedOut || error?.name === 'AbortError' || error?.name === 'TimeoutError') return 'timeout';
  return 'connection';
}

async function captureBody(response, maxBytes, signal) {
  if (!response.body) {
    const digest = createHash('sha256').digest('hex');
    return { state: 'complete', bytes: 0, fingerprint: digest };
  }
  if (typeof response.body.getReader !== 'function')
    return { state: 'unavailable', bytes: 0, fingerprint: null };

  const reader = response.body.getReader();
  const cancelOnAbort = () => { try { Promise.resolve(reader.cancel()).catch(() => {}); } catch {} };
  if (signal?.aborted) cancelOnAbort();
  else signal?.addEventListener('abort', cancelOnAbort, { once: true });
  const digest = createHash('sha256');
  let bytes = 0;
  try {
    for (;;) {
      const part = await reader.read();
      if (part.done) return { state: 'complete', bytes, fingerprint: digest.digest('hex') };
      const chunk = Buffer.from(part.value);
      const remaining = Math.max(0, maxBytes - bytes);
      if (chunk.length > remaining) {
        if (remaining) digest.update(chunk.subarray(0, remaining));
        bytes += remaining;
        await reader.cancel().catch(() => {});
        return { state: 'truncated', bytes, fingerprint: null };
      }
      digest.update(chunk);
      bytes += chunk.length;
    }
  } catch {
    await reader.cancel().catch(() => {});
    return { state: 'partial', bytes, fingerprint: null };
  } finally {
    signal?.removeEventListener('abort', cancelOnAbort);
    try { reader.releaseLock(); } catch {}
  }
}

function comparisonFor(baseline, current) {
  if (!baseline) return null;
  const compare = (before, after) => {
    if (['unknown', 'not_observed', 'invalid'].includes(before) ||
        ['unknown', 'not_observed', 'invalid'].includes(after)) return 'inconclusive';
    return before === after ? 'unchanged' : 'changed';
  };
  const body = baseline.bodyFingerprint && current.bodyFingerprint
    ? (baseline.bodyFingerprint === current.bodyFingerprint ? 'unchanged' : 'changed')
    : 'inconclusive';
  return {
    status: compare(baseline.status, current.status),
    content_type: compare(baseline.contentTypeClass, current.contentTypeClass),
    body_length: compare(baseline.bodyLengthBucket, current.bodyLengthBucket),
    body,
  };
}

class ManualHttpReplay {
  constructor({ timeoutMs = DEFAULT_TIMEOUT_MS, maxResponseBytes = MAX_RESPONSE_BYTES,
                maxSendsPerTaskSession = MAX_SENDS_PER_TASK_SESSION, now = Date.now } = {}) {
    if (!Number.isInteger(timeoutMs) || timeoutMs < 100 || timeoutMs > 15000 ||
        !Number.isInteger(maxResponseBytes) || maxResponseBytes < 1 || maxResponseBytes > MAX_RESPONSE_BYTES ||
        !Number.isInteger(maxSendsPerTaskSession) || maxSendsPerTaskSession < 1 ||
        maxSendsPerTaskSession > MAX_SENDS_PER_TASK_SESSION || typeof now !== 'function')
      throw new Error('invalid_manual_http_replay_limits');
    this.timeoutMs = timeoutMs;
    this.maxResponseBytes = maxResponseBytes;
    this.maxSendsPerTaskSession = maxSendsPerTaskSession;
    this.now = now;
    this.tasks = new Map();
  }

  _taskState(taskId) {
    let state = this.tasks.get(taskId);
    if (!state) {
      state = { sends: 0, inFlight: false, baselines: new Map(), postForms: new Map() };
      this.tasks.set(taskId, state);
    }
    return state;
  }

  isBusy(taskId) { return Boolean(this.tasks.get(taskId)?.inFlight); }

  clearBaselines(taskId, requestId) {
    if (taskId && requestId !== undefined) this.tasks.get(taskId)?.baselines.delete(String(requestId));
    else if (taskId) {
      const state = this.tasks.get(taskId);
      state?.baselines.clear(); state?.postForms.clear();
    } else for (const state of this.tasks.values()) {
      state.baselines.clear(); state.postForms.clear();
    }
  }

  capturePostForm(taskId, requestId, details, requestHeaders, requestShape) {
    if (typeof taskId !== 'string' || !taskId || String(requestId).length > 64) return false;
    const captured = capturedPostForm(details, requestHeaders, requestShape);
    const state = captured ? this._taskState(taskId) : null;
    if (!captured) return false;
    const key = String(requestId);
    state.postForms.delete(key);
    state.postForms.set(key, captured);
    while (state.postForms.size > MAX_CAPTURED_POST_FORMS) {
      const oldest = state.postForms.keys().next().value;
      state.postForms.delete(oldest);
      state.baselines.delete(oldest);
    }
    return true;
  }

  postFormFields(taskId, requestId) {
    const form = this.tasks.get(taskId)?.postForms.get(String(requestId));
    return form ? [...form.fields] : [];
  }

  _validate({ command, task, row, pageUrl, session, paused = false, stopped = false }) {
    if (!command || typeof command !== 'object' || Array.isArray(command))
      throw new Error('invalid_manual_http_replay_command');
    const mode = command.mode;
    const method = String(row?.method || '').toUpperCase();
    const post = method === 'POST';
    const expected = mode === 'baseline'
      ? ['confirmed', 'mode', 'request_id', ...(post ? ['read_only_confirmed'] : [])]
      : mode === 'query_variant' && !post
        ? ['confirmed', 'mode', 'parameter_name', 'parameter_value', 'request_id']
        : mode === 'form_variant' && post
          ? ['confirmed', 'mode', 'parameter_name', 'parameter_value', 'read_only_confirmed', 'request_id']
          : [];
    if (!expected.length || !exactKeys(command, expected) || command.confirmed !== true ||
        (post && command.read_only_confirmed !== true) ||
        typeof command.request_id !== 'string' || command.request_id.length < 1 || command.request_id.length > 64)
      throw new Error('invalid_manual_http_replay_command');
    if (!task || typeof task.id !== 'string' || task.id.length > 64 || task.status !== 'created')
      throw new Error('manual_http_replay_requires_created_task');
    if (paused || stopped) throw new Error('manual_http_replay_task_not_active');
    if (!row || String(row.id) !== command.request_id || !['GET', 'POST'].includes(method))
      throw new Error('manual_http_replay_requires_captured_get_or_post');
    if (!Number.isInteger(row.status) || row.status < 100 || row.status > 599)
      throw new Error('manual_http_replay_requires_completed_request');
    if (!session || typeof session.fetch !== 'function') throw new Error('manual_http_replay_browser_unavailable');

    let taskOrigin, page, original;
    try {
      taskOrigin = targetURL(task.target_origin.endsWith('/') ? task.target_origin : task.target_origin + '/').origin;
      page = targetURL(pageUrl);
      original = targetURL(row.url);
    } catch {
      throw new Error('manual_http_replay_loopback_scope_required');
    }
    if (taskOrigin !== task.target_origin || page.origin !== taskOrigin || original.origin !== taskOrigin ||
        original.hash || original.username || original.password)
      throw new Error('manual_http_replay_origin_mismatch');
    if (original.href.length > 8192) throw new Error('manual_http_replay_url_too_long');
    const keys = [...original.searchParams.keys()];
    if (original.pathname.length > 1024 || keys.length > 32 || keys.some(name =>
        name.length < 1 || name.length > 64 || /[\x00-\x1f\x7f=?&#]/.test(name)))
      throw new Error('manual_http_replay_observation_shape_unsupported');
    if (keys.some(name => SENSITIVE_QUERY_KEY.test(name)))
      throw new Error('manual_http_replay_sensitive_query_blocked');

    let url = new URL(original.href);
    if (mode === 'query_variant') {
      const name = command.parameter_name;
      const value = command.parameter_value;
      if (typeof name !== 'string' || name.length < 1 || name.length > 64 ||
          /[\x00-\x1f\x7f=?&#]/.test(name) || SENSITIVE_QUERY_KEY.test(name) ||
          original.searchParams.getAll(name).length !== 1 || !safeQueryKeys(original).includes(name))
        throw new Error('manual_http_replay_parameter_not_editable');
      if (typeof value !== 'string' || value.length > 512 || /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/.test(value))
        throw new Error('manual_http_replay_value_invalid');
    }

    const state = this._taskState(task.id);
    if (state.inFlight) throw new Error('manual_http_replay_already_in_flight');
    if (state.sends >= this.maxSendsPerTaskSession) throw new Error('manual_http_replay_budget_exhausted');
    const baselineKey = `${command.request_id}`;
    const baseline = state.baselines.get(baselineKey) || null;
    if (mode !== 'baseline' && !baseline)
      throw new Error('manual_http_replay_baseline_required');
    if (mode === 'query_variant') url.searchParams.set(command.parameter_name, command.parameter_value);
    const form = post ? state.postForms.get(baselineKey) || null : null;
    if (post && !form) throw new Error('manual_http_replay_post_form_unavailable');
    let postBody = null;
    if (mode === 'form_variant') {
      const name = command.parameter_name;
      const value = command.parameter_value;
      if (typeof name !== 'string' || !form.fields.includes(name) || SENSITIVE_FORM_KEY.test(name))
        throw new Error('manual_http_replay_parameter_not_editable');
      if (typeof value !== 'string' || value.length > 512 || /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/.test(value))
        throw new Error('manual_http_replay_value_invalid');
      postBody = formVariantBody(form, name, value);
      if (postBody === null) throw new Error('manual_http_replay_form_variant_invalid');
    } else if (post) postBody = form.body;
    return { mode, method, taskOrigin, url, state, baselineKey, baseline, postBody, form };
  }

  async run(options) {
    const checked = this._validate(options);
    const { command, task, row, session } = options;
    const { mode, method, url, state, baselineKey, baseline, postBody } = checked;
    const controller = new AbortController();
    let timedOut = false;
    const started = this.now();
    state.sends += 1;
    state.inFlight = true;
    let timer;
    try {
      const timeout = new Promise((_, reject) => {
        timer = setTimeout(() => {
          timedOut = true;
          controller.abort();
          reject(Object.assign(new Error('timeout'), { name: 'TimeoutError' }));
        }, this.timeoutMs);
      });
      let response;
      try {
        response = await Promise.race([
          session.fetch(url.href, {
            method, credentials: 'include', redirect: 'manual', cache: 'no-store',
            ...(method === 'POST' ? {
              headers: { 'content-type': 'application/x-www-form-urlencoded;charset=UTF-8' },
              body: postBody,
            } : {}),
            signal: controller.signal,
          }),
          timeout,
        ]);
      } catch (error) {
        return { public: {
          schema: SCHEMA, task_id: task.id, request_id: command.request_id, method, mode,
          state: 'unknown_outcome', failure_class: classifiedFailure(error, timedOut),
          sends_used: state.sends, sends_remaining: Math.max(0, this.maxSendsPerTaskSession - state.sends),
          persistence: 'not_saved', comparison: null,
        } };
      }
      if (!response || !Number.isInteger(response.status) || response.status < 100 || response.status > 599 ||
          response.type === 'opaqueredirect' || response.type === 'opaque') {
        try { await Promise.race([Promise.resolve().then(() => response?.body?.cancel?.()), timeout]); } catch {}
        return { public: {
          schema: SCHEMA, task_id: task.id, request_id: command.request_id, method, mode,
          state: 'unknown_outcome', failure_class: timedOut ? 'timeout' : 'redirect_or_opaque_response',
          sends_used: state.sends, sends_remaining: Math.max(0, this.maxSendsPerTaskSession - state.sends),
          persistence: 'not_saved', comparison: null,
        } };
      }

      const status = response.status;
      const headers = Object.fromEntries(response.headers?.entries?.() || []);
      const contentType = headers['content-type'] || headers['Content-Type'] || '';
      const isRedirect = status >= 300 && status <= 399;
      const responseShape = responseShapeForTaskObservation({
        status, mime_type: contentType,
        redirect_count: isRedirect ? 1 : 0,
        redirects: isRedirect ? [{ status, url: url.href }] : [],
      }, headers);
      let body;
      if (isRedirect) {
        try { await Promise.race([Promise.resolve().then(() => response.body?.cancel?.()), timeout]); } catch {}
        body = { state: 'not_observed', bytes: 0, fingerprint: null };
      } else {
        try { body = await Promise.race([captureBody(response, this.maxResponseBytes, controller.signal), timeout]); }
        catch { body = { state: 'partial', bytes: 0, fingerprint: null }; }
      }
      if (timedOut) body = { state: 'partial', bytes: 0, fingerprint: null };
      const bodyLength = bodyLengthBucket(body.bytes, body.state);
      const current = {
        status,
        contentTypeClass: responseShape.content_type_class,
        bodyLengthBucket: bodyLength,
        bodyFingerprint: body.fingerprint,
      };
      const comparison = comparisonFor(baseline, current);
      const observationId = randomUUID();
      const baselineObservationId = mode === 'baseline' ? observationId : baseline.observationId;
      if (mode === 'baseline') state.baselines.set(baselineKey, { ...current, observationId, method });

      const durationMs = Math.max(0, this.now() - started);
      const observedAt = new Date(started).toISOString();
      const observation = {
        id: randomUUID(), observation_id: observationId, method, url: url.href,
        type: 'http_replay', status, time: observedAt, started_at: started, duration_ms: durationMs,
        response_shape: responseShape,
        manual_replay_comparison: {
          schema: method === 'POST' ? 'bba-manual-http-replay-comparison-v2' : MANUAL_REPLAY_COMPARISON_SCHEMA,
          mode,
          baseline_observation_id: baselineObservationId,
          body_capture_state: body.state,
          comparison: mode === 'baseline' ? null : comparison,
          classification: MANUAL_REPLAY_CLASSIFICATION,
          ...(method === 'POST' ? { method: 'POST', read_only_confirmed: true } : {}),
        },
      };
      if (method === 'POST') {
        observation.request_shape = requestShapeForTaskObservation({
          url: url.href,
          uploadData: [{ bytes: Buffer.from(postBody, 'utf8') }],
        }, { 'content-type': 'application/x-www-form-urlencoded;charset=UTF-8' });
      }
      return {
        observation,
        public: {
          schema: SCHEMA, task_id: task.id, request_id: command.request_id, method, mode,
          state: body.state === 'complete' || body.state === 'not_observed' ? 'observed' : 'partial',
          status, response_shape: responseShape,
          body_capture_state: body.state,
          ...(timedOut ? { failure_class: 'timeout' } : {}),
          observed_body_length_bucket: bodyLength,
          redirect_followed: false,
          sends_used: state.sends,
          sends_remaining: Math.max(0, this.maxSendsPerTaskSession - state.sends),
          persistence: 'pending', comparison,
        },
      };
    } finally {
      clearTimeout(timer);
      state.inFlight = false;
    }
  }
}

module.exports = {
  DEFAULT_TIMEOUT_MS, MANUAL_REPLAY_CLASSIFICATION, MANUAL_REPLAY_COMPARISON_SCHEMA,
  MAX_CAPTURED_POST_FORMS, MAX_RESPONSE_BYTES, MAX_SENDS_PER_TASK_SESSION,
  ManualHttpReplay, bodyLengthBucket, capturedPostForm, formVariantBody, isEligiblePostShape,
  safeQueryKeys,
};
