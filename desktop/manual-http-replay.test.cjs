'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { ManualHttpReplay } = require('./manual-http-replay.cjs');
const { requestShapeForTaskObservation } = require('./http-observation.cjs');

const task = { id: 'task-local-1', target_origin: 'http://127.0.0.1:19793', status: 'created' };
const row = { id: 41, method: 'GET', url: 'http://127.0.0.1:19793/search?q=baseline&view=compact', status: 200 };

function makeResponse({ status = 200, body = 'ok', headers = { 'content-type': 'text/plain' }, type = 'basic' } = {}) {
  let cancelled = false;
  const stream = body === null ? null : new ReadableStream({
    start(controller) { controller.enqueue(Buffer.from(body)); controller.close(); },
    cancel() { cancelled = true; },
  });
  return { response: { status, type, headers: new Headers(headers), body: stream }, wasCancelled: () => cancelled };
}

function command(mode = 'baseline', extra = {}, request = row) {
  return { request_id: String(request.id), mode, ...extra, confirmed: true,
    ...(String(request.method).toUpperCase() === 'POST' ? { read_only_confirmed: true } : {}) };
}

function run(replay, { mode = 'baseline', extra = {}, request = row, currentTask = task,
  pageUrl = 'http://127.0.0.1:19793/account', session, ...rest } = {}) {
  return replay.run({ command: command(mode, extra, request), task: currentTask, row: request,
    pageUrl, session: session || { fetch: async () => makeResponse().response }, ...rest });
}

const postRow = { id: 42, method: 'POST', url: 'http://127.0.0.1:19793/search', status: 200 };
const postHeaders = { 'content-type': 'application/x-www-form-urlencoded;charset=UTF-8' };
function postDetails(body = 'q=baseline&view=compact') {
  const uploadData = [{ bytes: Buffer.from(body, 'utf8') }];
  return { method: 'POST', uploadData };
}
function rememberPostForm(replay, { request = postRow, body = 'q=baseline&view=compact', headers = postHeaders } = {}) {
  const details = postDetails(body);
  const shape = requestShapeForTaskObservation({ url: request.url, ...details }, headers);
  return replay.capturePostForm(task.id, String(request.id), details, headers, shape);
}

test('sends a user-confirmed captured GET on the task Chromium session and keeps body fingerprint private', async () => {
  const replay = new ManualHttpReplay();
  const calls = [];
  const session = { async fetch(url, options) {
    calls.push({ url, options });
    return makeResponse({ body: 'baseline response', headers: { 'content-type': 'application/json', 'content-length': '17' } }).response;
  } };
  const result = await run(replay, { session });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, row.url);
  assert.deepEqual({ method: calls[0].options.method, credentials: calls[0].options.credentials,
    redirect: calls[0].options.redirect, cache: calls[0].options.cache },
  { method: 'GET', credentials: 'include', redirect: 'manual', cache: 'no-store' });
  assert.equal(result.public.schema, 'bba-manual-http-replay-result-v1');
  assert.equal(result.public.status, 200);
  assert.equal(result.public.state, 'observed');
  assert.equal(result.public.response_shape.content_type_class, 'json');
  assert.equal(result.public.body_capture_state, 'complete');
  assert.equal(result.public.redirect_followed, false);
  assert.equal(result.public.sends_remaining, 7);
  assert.equal(result.observation.type, 'http_replay');
  assert.equal(result.observation.response_shape.state, 'observed');
  assert.deepEqual(result.observation.manual_replay_comparison, {
    schema: 'bba-manual-http-replay-comparison-v1', mode: 'baseline',
    baseline_observation_id: result.observation.observation_id,
    body_capture_state: 'complete', comparison: null,
    classification: 'client_observation_not_vulnerability_evidence',
  });
  assert.doesNotMatch(JSON.stringify(result.public), /baseline response|compact|fingerprint|sha256/);
});

test('query variant requires a captured baseline, changes only the selected safe parameter, and compares without returning body data', async () => {
  const replay = new ManualHttpReplay();
  const calls = [];
  const session = { async fetch(url, options) {
    calls.push({ url, options });
    const value = new URL(url).searchParams.get('q');
    return makeResponse({ body: `result:${value}`, headers: { 'content-type': 'application/json' } }).response;
  } };
  await assert.rejects(() => run(replay, { mode: 'query_variant', extra: {
    parameter_name: 'q', parameter_value: 'variant-secret-value',
  }, session }), /baseline_required/);
  const baseline = await run(replay, { session });
  const result = await run(replay, { mode: 'query_variant', extra: {
    parameter_name: 'q', parameter_value: 'variant-secret-value',
  }, session });
  assert.equal(calls.length, 2);
  const changed = new URL(calls[1].url);
  assert.equal(changed.searchParams.get('q'), 'variant-secret-value');
  assert.equal(changed.searchParams.get('view'), 'compact');
  assert.equal(calls[1].options.redirect, 'manual');
  assert.deepEqual(result.public.comparison, {
    status: 'unchanged', content_type: 'unchanged', body_length: 'unchanged', body: 'changed',
  });
  assert.deepEqual(result.observation.manual_replay_comparison, {
    schema: 'bba-manual-http-replay-comparison-v1', mode: 'query_variant',
    baseline_observation_id: baseline.observation.observation_id,
    body_capture_state: 'complete', comparison: result.public.comparison,
    classification: 'client_observation_not_vulnerability_evidence',
  });
  assert.doesNotMatch(JSON.stringify(result.public), /variant-secret-value|result:|sha256/);
});

test('unknown response shape and unavailable body never appear unchanged', async () => {
  const replay = new ManualHttpReplay();
  const session = { async fetch() {
    return { status: 200, type: 'basic', headers: new Headers(), body: {} };
  } };
  const baseline = await run(replay, { session });
  const variant = await run(replay, { mode: 'query_variant', extra: {
    parameter_name: 'q', parameter_value: 'different',
  }, session });
  assert.equal(baseline.public.body_capture_state, 'unavailable');
  assert.equal(baseline.public.observed_body_length_bucket, 'unknown');
  assert.deepEqual(variant.public.comparison, {
    status: 'unchanged', content_type: 'inconclusive',
    body_length: 'inconclusive', body: 'inconclusive',
  });
  assert.equal(variant.observation.manual_replay_comparison.comparison.content_type, 'inconclusive');
});

test('fails closed for unconfirmed, unsupported-method, incomplete, out-of-scope, and sensitive-query requests', async () => {
  const replay = new ManualHttpReplay();
  const base = { command: command(), task, row, pageUrl: 'http://127.0.0.1:19793/', session: { fetch: async () => makeResponse().response } };
  await assert.rejects(() => replay.run({ ...base, command: { ...base.command, confirmed: false } }), /invalid_manual_http_replay_command/);
  await assert.rejects(() => replay.run({ ...base, row: { ...row, method: 'PUT' } }), /captured_get_or_post/);
  await assert.rejects(() => replay.run({ ...base, row: { ...row, status: 'pending' } }), /completed_request/);
  await assert.rejects(() => replay.run({ ...base, pageUrl: 'http://127.0.0.1:18761/' }), /origin_mismatch/);
  await assert.rejects(() => replay.run({ ...base, row: { ...row, url: 'http://example.test/search?q=x', status: 200 } }), /loopback_scope_required/);
  await assert.rejects(() => replay.run({ ...base, row: { ...row, url: 'http://127.0.0.1:19793/search?token=private', status: 200 } }), /sensitive_query_blocked/);
  await assert.rejects(() => replay.run({ ...base, task: { ...task, status: 'preflight' } }), /created_task/);
  await assert.rejects(() => replay.run({ ...base, paused: true }), /not_active/);
});

test('captures only bounded unique non-sensitive UTF-8 URL-encoded POST form fields in memory', () => {
  const replay = new ManualHttpReplay();
  assert.equal(rememberPostForm(replay), true);
  assert.deepEqual(replay.postFormFields(task.id, postRow.id), ['q', 'view']);
  assert.equal(JSON.stringify(replay.postFormFields(task.id, postRow.id)).includes('baseline'), false);
  assert.equal(rememberPostForm(replay, { headers: { 'content-type': 'application/x-www-form-urlencoded' } }), true,
    'a browser-generated form may omit charset; the captured upload bytes still pass strict UTF-8 decoding');
  assert.equal(rememberPostForm(replay, { body: 'q=one&q=two' }), false);
  assert.equal(rememberPostForm(replay, { body: 'csrf=fixture-secret' }), false);
  assert.equal(rememberPostForm(replay, { body: 'q=one', headers: { 'content-type': 'application/json' } }), false);
  assert.equal(rememberPostForm(replay, { body: 'q=%FF' }), false);
  assert.equal(rememberPostForm(replay, { body: 'q=' + 'x'.repeat(8192) }), false);
  assert.deepEqual(replay.postFormFields(task.id, 999), []);
});

test('sends an explicitly read-only confirmed captured POST baseline without exposing its body', async () => {
  const replay = new ManualHttpReplay();
  assert.equal(rememberPostForm(replay), true);
  const calls = [];
  const session = { async fetch(url, options) {
    calls.push({ url, options });
    return makeResponse({ body: `result:${options.body}`, headers: { 'content-type': 'application/json' } }).response;
  } };
  const result = await run(replay, { request: postRow, session });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, postRow.url);
  assert.equal(calls[0].options.method, 'POST');
  assert.equal(calls[0].options.body, 'q=baseline&view=compact');
  assert.equal(calls[0].options.credentials, 'include');
  assert.equal(calls[0].options.redirect, 'manual');
  assert.equal(calls[0].options.cache, 'no-store');
  assert.deepEqual(calls[0].options.headers, { 'content-type': 'application/x-www-form-urlencoded;charset=UTF-8' });
  assert.equal(result.public.method, 'POST');
  assert.equal(result.public.state, 'observed');
  assert.equal(result.observation.method, 'POST');
  assert.equal(result.observation.request_shape.body_shape, 'urlencoded_pairs');
  assert.deepEqual(result.observation.manual_replay_comparison, {
    schema: 'bba-manual-http-replay-comparison-v2', mode: 'baseline',
    baseline_observation_id: result.observation.observation_id,
    body_capture_state: 'complete', comparison: null,
    classification: 'client_observation_not_vulnerability_evidence',
    method: 'POST', read_only_confirmed: true,
  });
  const serialized = JSON.stringify({ public: result.public, observation: result.observation });
  assert.doesNotMatch(serialized, /q=baseline|view=compact|result:|fingerprint|sha256/);
});

test('POST form variant changes one safe field after a saved baseline and records only value-free shape', async () => {
  const replay = new ManualHttpReplay();
  assert.equal(rememberPostForm(replay), true);
  const calls = [];
  const session = { async fetch(url, options) {
    calls.push({ url, options });
    return makeResponse({ body: `result:${options.body}`, headers: { 'content-type': 'application/json' } }).response;
  } };
  await assert.rejects(() => replay.run({ command: { request_id: String(postRow.id), mode: 'baseline',
    confirmed: true }, task, row: postRow, pageUrl: 'http://127.0.0.1:19793/', session }), /invalid_manual_http_replay_command/);
  const baseline = await run(replay, { request: postRow, session });
  const variant = await run(replay, { request: postRow, mode: 'form_variant',
    extra: { parameter_name: 'q', parameter_value: 'variant-secret-value' }, session });
  assert.equal(calls.length, 2);
  assert.equal(calls[0].options.body, 'q=baseline&view=compact');
  assert.equal(calls[1].options.body, 'q=variant-secret-value&view=compact');
  assert.equal(variant.public.method, 'POST');
  assert.equal(variant.public.comparison.body, 'changed');
  assert.equal(variant.observation.manual_replay_comparison.mode, 'form_variant');
  assert.equal(variant.observation.manual_replay_comparison.baseline_observation_id,
    baseline.observation.observation_id);
  assert.equal(variant.observation.request_shape.parameters.every(row => !('raw_value' in row)), true);
  assert.doesNotMatch(JSON.stringify({ public: variant.public, observation: variant.observation }),
    /q=baseline|view=compact|variant-secret-value|result:|fingerprint|sha256/);
});

test('accepts only a single existing non-sensitive query key and bounded values', async () => {
  const replay = new ManualHttpReplay();
  const session = { fetch: async () => makeResponse().response };
  const localRow = { ...row, url: 'http://127.0.0.1:19793/search?q=a&q=b' };
  await assert.rejects(() => run(replay, { mode: 'query_variant', request: localRow, extra: {
    parameter_name: 'q', parameter_value: 'x',
  }, session }), /parameter_not_editable/);
  await run(replay, { session });
  await assert.rejects(() => run(replay, { mode: 'query_variant', extra: {
    parameter_name: 'q', parameter_value: 'x'.repeat(513),
  }, session }), /value_invalid/);
  await assert.rejects(() => run(replay, { mode: 'query_variant', extra: {
    parameter_name: 'q', parameter_value: 'safe', extra: true,
  }, session }), /invalid_manual_http_replay_command/);
});

test('blocks redirects without following them and marks the body comparison inconclusive', async () => {
  const replay = new ManualHttpReplay();
  let calls = 0;
  const session = { async fetch(url, options) {
    calls += 1;
    assert.equal(options.redirect, 'manual');
    return makeResponse({ status: 302, body: null,
      headers: { location: 'http://127.0.0.1:19793/next?token=private', 'content-type': 'text/html' } }).response;
  } };
  await run(replay, { session });
  const result = await run(replay, { mode: 'query_variant', extra: {
    parameter_name: 'q', parameter_value: 'variant',
  }, session });
  assert.equal(calls, 2);
  assert.equal(result.public.redirect_followed, false);
  assert.equal(result.public.response_shape.redirect_count, 1);
  assert.equal(result.public.comparison.body, 'inconclusive');
  assert.doesNotMatch(JSON.stringify(result.public), /token=private|private/);
});

test('caps response collection at 64 KiB and never compares a partial body as equal', async () => {
  const replay = new ManualHttpReplay({ maxResponseBytes: 32 });
  let cancelled = false;
  const session = { async fetch() {
    const body = new ReadableStream({
      start(controller) { controller.enqueue(Buffer.alloc(80, 65)); },
      cancel() { cancelled = true; },
    });
    return { status: 200, type: 'basic', headers: new Headers({ 'content-type': 'text/plain' }), body };
  } };
  const baseline = await run(replay, { session });
  assert.equal(baseline.public.body_capture_state, 'truncated');
  assert.equal(baseline.public.observed_body_length_bucket, 'unknown');
  assert.equal(cancelled, true);
});

test('counts an unknown outcome as used and never automatically retries', async () => {
  const replay = new ManualHttpReplay({ timeoutMs: 100 });
  let calls = 0;
  const session = { fetch(_url, options) {
    calls += 1;
    return new Promise((_resolve, reject) => options.signal.addEventListener('abort', () => {
      const error = new Error('private transport detail'); error.name = 'AbortError'; reject(error);
    }, { once: true }));
  } };
  const result = await run(replay, { session });
  assert.equal(calls, 1);
  assert.equal(result.public.state, 'unknown_outcome');
  assert.equal(result.public.failure_class, 'timeout');
  assert.equal(result.public.sends_used, 1);
  assert.equal(result.public.sends_remaining, 7);
  assert.doesNotMatch(JSON.stringify(result.public), /private transport detail/);
});

test('bounds a response body that stalls after headers and releases the task', async () => {
  const replay = new ManualHttpReplay({ timeoutMs: 100 });
  let calls = 0, cancelled = false;
  const session = { async fetch() {
    calls += 1;
    if (calls > 1) return makeResponse().response;
    return { status: 200, type: 'basic', headers: new Headers({ 'content-type': 'text/plain' }),
      body: new ReadableStream({ cancel() { cancelled = true; } }) };
  } };
  const result = await run(replay, { session });
  assert.equal(result.public.state, 'partial');
  assert.equal(result.public.failure_class, 'timeout');
  assert.equal(result.public.body_capture_state, 'partial');
  assert.equal(result.public.sends_used, 1);
  assert.equal(cancelled, true);
  assert.equal(replay.isBusy(task.id), false);
  assert.equal((await run(replay, { session })).public.state, 'observed');
  assert.equal(calls, 2);
});

test('bounds redirect body cancellation that never resolves', async () => {
  const replay = new ManualHttpReplay({ timeoutMs: 100 });
  const session = { async fetch() { return {
    status: 302, type: 'basic', headers: new Headers(),
    body: { cancel: () => new Promise(() => {}) },
  }; } };
  const result = await run(replay, { session });
  assert.equal(result.public.state, 'partial');
  assert.equal(result.public.failure_class, 'timeout');
  assert.equal(result.public.redirect_followed, false);
  assert.equal(replay.isBusy(task.id), false);
});

test('bounds opaque response cancellation and retains unknown outcome', async () => {
  const replay = new ManualHttpReplay({ timeoutMs: 100 });
  const session = { async fetch() { return {
    status: 200, type: 'opaque', body: { cancel: () => new Promise(() => {}) },
  }; } };
  const result = await run(replay, { session });
  assert.equal(result.public.state, 'unknown_outcome');
  assert.equal(result.public.failure_class, 'timeout');
  assert.equal(result.public.sends_used, 1);
  assert.equal(replay.isBusy(task.id), false);
});

test('enforces one in-flight request and the task-session send budget', async () => {
  const replay = new ManualHttpReplay({ maxSendsPerTaskSession: 2 });
  let resolve;
  let calls = 0;
  const session = { fetch() {
    calls += 1;
    if(calls===1)return new Promise(r => { resolve = () => r(makeResponse().response); });
    return Promise.resolve(makeResponse().response);
  } };
  const pending = run(replay, { session });
  await new Promise(r => setImmediate(r));
  await assert.rejects(() => run(replay, { session }), /already_in_flight/);
  resolve();
  await pending;
  await run(replay, { mode: 'query_variant', extra: { parameter_name: 'q', parameter_value: 'second' }, session });
  await assert.rejects(() => run(replay, { session }), /budget_exhausted/);
  assert.equal(calls, 2);
});

