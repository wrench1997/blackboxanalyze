'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const { BrowserInterception, MAX_PENDING } = require('./browser-interception.cjs');

const origin = 'http://127.0.0.1:19793';

function fixture() {
  const contents = new EventEmitter();
  const debuggerApi = new EventEmitter();
  contents.debugger = debuggerApi;
  const commands = [];
  let attached = true;
  let paused = false;
  debuggerApi.isAttached = () => attached;
  debuggerApi.sendCommand = async (method, params) => {
    commands.push({ method, params });
    return {};
  };
  const events = [];
  const interception = new BrowserInterception(contents, {
    emit: (type, data) => events.push({ type, data }),
    isPaused: () => paused,
  });
  const request = (requestId, overrides = {}) => debuggerApi.emit('message', {}, 'Fetch.requestPaused', {
    requestId,
    resourceType: 'XHR',
    request: {
      url: `${origin}/submit?token=secret&view=compact`, method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer fixture-secret', 'X-User': 'alice@example.test' },
      postData: '{"secret":"fixture-secret"}',
    },
    ...overrides,
  });
  return { interception, debuggerApi, commands, events, request, setPaused: value => { paused = value; }, setAttached: value => { attached = value; } };
}

test('interception is origin-bound and redacts request metadata before renderer events', async () => {
  const f = fixture();
  const durableQueue = [];
  f.interception.on('interception-request', record => durableQueue.push(record));
  await f.interception.arm(origin);
  assert.deepEqual(f.commands[0], {
    method: 'Fetch.enable',
    params: { patterns: [{ urlPattern: `${origin}/*`, requestStage: 'Request' }], handleAuthRequests: false },
  });
  f.request('cdp-1');
  assert.equal(f.interception.getState().pending_count, 1);
  const record = f.interception.getState().pending[0];
  assert.equal(record.method, 'POST');
  assert.equal(record.url, `${origin}/submit?token=%5Bredacted%5D&view=%5Bredacted%5D`);
  assert.equal(record.body_present, true);
  assert.equal(record.body_bytes, Buffer.byteLength('{"secret":"fixture-secret"}'));
  const serialized = JSON.stringify(record);
  assert.doesNotMatch(serialized, /fixture-secret|alice@example\.test|"secret"/);
  assert.equal(record.request_headers.find(row => row.name === 'Authorization').value, '[redacted]');
  assert.equal(record.request_headers.find(row => row.name === 'X-User').value, '[custom header value hidden]');
  assert.ok(f.events.some(row => row.type === 'interception-request' && row.data.id === record.id));
  assert.equal(durableQueue.at(-1).id, record.id);
  assert.doesNotMatch(JSON.stringify(durableQueue), /fixture-secret|alice@example\.test/);

  const result = await f.interception.continue(record.id);
  assert.equal(result.state, 'continued');
  assert.deepEqual(f.commands.at(-1), { method: 'Fetch.continueRequest', params: { requestId: 'cdp-1' } });
  assert.equal(f.interception.getState().pending_count, 0);
  await assert.rejects(() => f.interception.continue(record.id), /已处理/);
});

test('drop and pause fail the request instead of sending it', async () => {
  const f = fixture();
  await f.interception.arm(origin);
  f.request('drop-me');
  const [record] = f.interception.getState().pending;
  assert.equal((await f.interception.drop(record.id)).state, 'dropped');
  assert.deepEqual(f.commands.at(-1), { method: 'Fetch.failRequest', params: { requestId: 'drop-me', errorReason: 'BlockedByClient' } });

  f.request('pause-me');
  const [pending] = f.interception.getState().pending;
  f.setPaused(true);
  await f.interception.setSuspended(true);
  assert.equal(f.interception.getState().pending_count, 0);
  assert.equal(f.interception.getState().history.find(row => row.id === pending.id).state, 'blocked_by_pause');
  assert.deepEqual(f.commands.at(-1), { method: 'Fetch.failRequest', params: { requestId: 'pause-me', errorReason: 'BlockedByClient' } });
});

test('an explicitly edited GET path stays in-origin and preserves its hidden query only on the wire', async () => {
  const f = fixture();
  await f.interception.arm(origin);
  f.request('edit-get', { request: {
    url: `${origin}/before?token=fixture-secret&view=compact`,
    method: 'GET', headers: { Accept: 'text/plain' }, postData: '',
  } });
  const [pending] = f.interception.getState().pending;
  assert.equal(pending.url, `${origin}/before?token=%5Bredacted%5D&view=%5Bredacted%5D`);
  assert.equal(pending.modified, false);
  const result = await f.interception.editGetPathAndContinue(pending.id, '/after');
  assert.equal(result.state, 'continued');
  assert.equal(result.modified, true);
  assert.equal(result.modified_component, 'path');
  assert.equal(result.url, `${origin}/after?token=%5Bredacted%5D&view=%5Bredacted%5D`);
  assert.deepEqual(f.commands.at(-1), {
    method: 'Fetch.continueRequest',
    params: { requestId: 'edit-get', url: `${origin}/after?token=fixture-secret&view=compact` },
  });
  assert.doesNotMatch(JSON.stringify(f.events), /fixture-secret/);
});

test('an explicitly edited GET query value changes only that unique field and remains redacted', async () => {
  const f = fixture();
  await f.interception.arm(origin);
  f.request('edit-query', { request: {
    url: `${origin}/search?token=fixture-secret&view=compact`,
    method: 'GET', headers: { Accept: 'text/plain' }, postData: '',
  } });
  const [pending] = f.interception.getState().pending;
  assert.equal(pending.url, `${origin}/search?token=%5Bredacted%5D&view=%5Bredacted%5D`);
  const result = await f.interception.editGetQueryValueAndContinue(pending.id, 'token', 'probe+value');
  assert.equal(result.state, 'continued');
  assert.equal(result.modified, true);
  assert.equal(result.modified_component, 'query_value');
  const sent = new URL(f.commands.at(-1).params.url);
  assert.equal(sent.searchParams.get('token'), 'probe+value');
  assert.equal(sent.searchParams.get('view'), 'compact');
  assert.equal(result.url, `${origin}/search?token=%5Bredacted%5D&view=%5Bredacted%5D`);
  assert.doesNotMatch(JSON.stringify(f.events), /fixture-secret|probe\+value|compact/);
});

test('an explicitly edited POST form value reaches only the original request and stays redacted', async () => {
  const f = fixture();
  await f.interception.arm(origin);
  const originalBody = 'name=alice&csrf=fixture-secret&tag=a%20b';
  f.request('edit-post-form', { request: {
    url: `${origin}/submit?view=compact`, method: 'POST',
    headers: {
      'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8',
      'Content-Length': String(Buffer.byteLength(originalBody)),
      'X-Trace': 'fixture-trace',
    },
    postData: originalBody,
  } });
  const [pending] = f.interception.getState().pending;
  assert.deepEqual(pending.form_field_names, ['name', 'csrf', 'tag']);
  assert.doesNotMatch(JSON.stringify(f.events), /alice|fixture-secret|a%20b|fixture-trace/);

  const result = await f.interception.editPostFormValueAndContinue(pending.id, 'name', 'probe+value');
  const sent = f.commands.at(-1);
  const modifiedBody = Buffer.from(sent.params.postData, 'base64').toString('utf8');
  assert.equal(result.state, 'continued');
  assert.equal(result.modified, true);
  assert.equal(result.modified_component, 'post_form_value');
  assert.equal(result.body_bytes, Buffer.byteLength(originalBody));
  assert.equal(modifiedBody, 'name=probe%2Bvalue&csrf=fixture-secret&tag=a%20b');
  assert.equal(Number(sent.params.headers.find(row => row.name.toLowerCase() === 'content-length').value),
    Buffer.byteLength(modifiedBody));
  assert.equal(sent.params.headers.find(row => row.name === 'X-Trace').value, 'fixture-trace');
  const serializedEvents = JSON.stringify(f.events);
  assert.doesNotMatch(serializedEvents, /alice|fixture-secret|probe\+value|a%20b|fixture-trace/);
});

test('POST form editing fails closed for duplicate fields, non-form bodies, length drift, and malformed encoding', async () => {
  const f = fixture();
  await f.interception.arm(origin);
  const make = (id, body, headers = { 'Content-Type': 'application/x-www-form-urlencoded' }) =>
    f.request(id, { request: { url: `${origin}/submit`, method: 'POST', headers, postData: body } });
  make('duplicate', 'q=one&q=two');
  make('json', '{"q":"one"}', { 'Content-Type': 'application/json' });
  make('length-drift', 'q=one', {
    'Content-Type': 'application/x-www-form-urlencoded', 'Content-Length': '99',
  });
  make('malformed', 'q=%zz');
  const pending = f.interception.getState().pending;
  assert.deepEqual(pending[0].form_field_names, ['q']);
  assert.equal(pending[1].form_field_names, undefined);
  assert.deepEqual(pending[2].form_field_names, ['q']);
  assert.equal(pending[3].form_field_names, undefined);
  await assert.rejects(() => f.interception.editPostFormValueAndContinue(pending[0].id, 'q', 'new'), /恰好出现一次/);
  await assert.rejects(() => f.interception.editPostFormValueAndContinue(pending[1].id, 'q', 'new'), /可识别/);
  await assert.rejects(() => f.interception.editPostFormValueAndContinue(pending[2].id, 'q', 'new'), /长度与表单不一致/);
  await assert.rejects(() => f.interception.editPostFormValueAndContinue(pending[3].id, 'q', 'new'), /可识别/);
  assert.equal(f.commands.filter(row => row.method === 'Fetch.continueRequest').length, 0);
  assert.equal(f.interception.getState().pending_count, 4);
});

test('query editing fails closed for duplicate, missing, unchanged, body-bearing, and invalid values', async () => {
  const f = fixture();
  await f.interception.arm(origin);
  const make = (id, url, overrides = {}) => f.request(id, { request: {
    url: `${origin}${url}`, method: 'GET', headers: {}, postData: '', ...overrides,
  } });
  make('duplicate', '/search?tag=a&tag=b');
  make('missing', '/search?tag=a');
  make('unchanged', '/search?tag=a');
  make('get-with-body', '/search?tag=a', { postData: 'opaque-body' });
  const records = f.interception.getState().pending;
  await assert.rejects(() => f.interception.editGetQueryValueAndContinue(records[0].id, 'tag', 'x'), /恰好出现一次/);
  await assert.rejects(() => f.interception.editGetQueryValueAndContinue(records[1].id, 'other', 'x'), /恰好出现一次/);
  await assert.rejects(() => f.interception.editGetQueryValueAndContinue(records[2].id, 'tag', 'a'), /没有变化/);
  await assert.rejects(() => f.interception.editGetQueryValueAndContinue(records[3].id, 'tag', 'x'), /带请求体/);
  await assert.rejects(() => f.interception.editGetQueryValueAndContinue(records[2].id, 'tag', 'x\r\nInjected: yes'), /无效或过长/);
  assert.equal(f.commands.filter(row => row.method === 'Fetch.continueRequest').length, 0);
  assert.equal(f.interception.getState().pending_count, 4);
});

test('edited path fails closed for POST, off-origin, encoded traversal, and unchanged path', async () => {
  const f = fixture();
  await f.interception.arm(origin);
  f.request('edit-post');
  const [post] = f.interception.getState().pending;
  await assert.rejects(() => f.interception.editGetPathAndContinue(post.id, '/changed'), /只允许 GET/);
  assert.equal(f.commands.filter(row => row.method === 'Fetch.continueRequest').length, 0);
  f.request('edit-get', { request: {
    url: `${origin}/before?token=fixture-secret`, method: 'GET', headers: {}, postData: '',
  } });
  const get = f.interception.getState().pending.find(row => row.method === 'GET');
  await assert.rejects(() => f.interception.editGetPathAndContinue(get.id, 'http://example.test/evil'), /绝对路径/);
  await assert.rejects(() => f.interception.editGetPathAndContinue(get.id, '/%2e%2e/admin'), /路径穿越/);
  await assert.rejects(() => f.interception.editGetPathAndContinue(get.id, '/before'), /没有变化/);
  assert.equal(f.commands.filter(row => row.method === 'Fetch.continueRequest').length, 0);
  assert.equal(f.interception.getState().pending_count, 2);
});

test('body-bearing GET cannot use path-only editing', async () => {
  const f = fixture();
  await f.interception.arm(origin);
  f.request('get-with-body', { request: {
    url: `${origin}/before?token=fixture-secret`, method: 'GET', headers: {}, postData: 'opaque-body',
  } });
  const [pending] = f.interception.getState().pending;
  await assert.rejects(() => f.interception.editGetPathAndContinue(pending.id, '/after'), /带请求体/);
  assert.equal(f.commands.filter(row => row.method === 'Fetch.continueRequest').length, 0);
  assert.equal(f.interception.getState().pending_count, 1);
});

test('disarming continues pending requests and HTTPS interception remains limited to authorized origins', async () => {
  const f = fixture();
  await f.interception.arm('https://127.0.0.1:19793');
  assert.equal(f.interception.getState().origin, 'https://127.0.0.1:19793');
  await f.interception.disarm();
  await assert.rejects(() => f.interception.arm('https://example.com'), /仅支持已授权/);
  await f.interception.arm(origin);
  f.request('finish-on-disarm');
  const state = await f.interception.disarm();
  assert.equal(state.enabled, false);
  assert.equal(state.pending_count, 0);
  assert.equal(state.history.at(-1).state, 'continued');
  assert.deepEqual(f.commands.slice(-2), [
    { method: 'Fetch.continueRequest', params: { requestId: 'finish-on-disarm' } },
    { method: 'Fetch.disable', params: undefined },
  ]);
});

test('out-of-scope and over-capacity requests are failed closed', async () => {
  const f = fixture();
  await f.interception.arm(origin);
  f.request('foreign', { request: { url: 'http://example.com/leak', method: 'GET', headers: {} } });
  assert.deepEqual(f.commands.at(-1), { method: 'Fetch.failRequest', params: { requestId: 'foreign', errorReason: 'BlockedByClient' } });
  for (let index = 0; index < MAX_PENDING; index++) f.request(`queued-${index}`);
  assert.equal(f.interception.getState().pending_count, MAX_PENDING);
  f.request('overflow');
  assert.equal(f.interception.getState().history.at(-1).state, 'rejected_over_capacity');
  assert.deepEqual(f.commands.at(-1), { method: 'Fetch.failRequest', params: { requestId: 'overflow', errorReason: 'BlockedByClient' } });
});

test('unknown DevTools command result is terminal and is never automatically retried', async () => {
  const f = fixture();
  await f.interception.arm(origin);
  f.request('uncertain');
  const [record] = f.interception.getState().pending;
  f.debuggerApi.sendCommand = async (method, params) => {
    f.commands.push({ method, params });
    if (method === 'Fetch.continueRequest') throw new Error('timeout');
    return {};
  };
  assert.equal((await f.interception.continue(record.id)).state, 'result_unknown');
  assert.equal(f.interception.getState().pending_count, 0);
  assert.equal(f.commands.filter(row => row.method === 'Fetch.continueRequest').length, 1);
  await assert.rejects(() => f.interception.continue(record.id), /已处理/);
});

test('history cannot cross a task boundary while a request is pending', async () => {
  const f = fixture();
  await f.interception.arm(origin);
  f.request('belongs-to-old-task');
  assert.throws(() => f.interception.clearHistory(), /待处理请求/);
  const [record] = f.interception.getState().pending;
  await f.interception.drop(record.id);
  assert.equal(f.interception.clearHistory().history.length, 0);
});
