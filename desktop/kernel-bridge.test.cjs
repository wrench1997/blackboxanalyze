// The kernel control channel is a loopback RPC surface, so its boundaries are the thing worth
// testing: it must refuse callers without the token, refuse actions outside the allowlist, and
// never bind anywhere but loopback.
const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const { createKernelBridge, ACTIONS } = require('./kernel-bridge.cjs');

const post = (url, body, token) => new Promise((resolve, reject) => {
  const payload = JSON.stringify(body);
  const request = http.request(url, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      'content-length': Buffer.byteLength(payload),
      ...(token ? { authorization: `Bearer ${token}` } : {}),
    },
  }, (response) => {
    let text = '';
    response.on('data', (c) => { text += c; });
    response.on('end', () => {
      let parsed = null;
      try { parsed = JSON.parse(text); } catch { parsed = { raw: text }; }
      resolve({ status: response.statusCode, body: parsed });
    });
  });
  request.on('error', reject);
  request.write(payload); request.end();
});

test('the bridge binds loopback only, on an OS-assigned port', async () => {
  const bridge = createKernelBridge({ handlers: {} });
  const { url } = await bridge.start();
  try {
    assert.match(url, /^http:\/\/127\.0\.0\.1:\d+$/, 'must be loopback with a real port');
    assert.doesNotMatch(url, /:0$/, 'port 0 must be resolved before the address is handed out');
  } finally { await bridge.stop(); }
});

test('a request without the bearer token is refused', async () => {
  const bridge = createKernelBridge({ handlers: { 'task-current': async () => ({ task_id: 'x' }) } });
  const { url } = await bridge.start();
  try {
    const response = await post(url, { action: 'task-current' }, null);
    assert.equal(response.status, 401);
    assert.equal(response.body.error, 'unauthorized');
  } finally { await bridge.stop(); }
});

test('a wrong token is refused even when it is the right length', async () => {
  const bridge = createKernelBridge({ handlers: { 'task-current': async () => ({ task_id: 'x' }) } });
  const { url, token } = await bridge.start();
  try {
    const wrong = 'f'.repeat(token.length);
    const response = await post(url, { action: 'task-current' }, wrong);
    assert.equal(response.status, 401);
  } finally { await bridge.stop(); }
});

test('an action outside the allowlist is refused before any handler runs', async () => {
  let called = false;
  const bridge = createKernelBridge({ handlers: { 'not-allowed': async () => { called = true; } } });
  const { url, token } = await bridge.start();
  try {
    const response = await post(url, { action: 'not-allowed' }, token);
    assert.equal(response.status, 400);
    assert.equal(response.body.error, 'unknown_action');
    assert.equal(called, false, 'the handler must not run for a refused action');
  } finally { await bridge.stop(); }
});

test('an allowed action with a token reaches its handler and returns the result', async () => {
  const bridge = createKernelBridge({
    handlers: { 'task-current': async () => ({ task_id: 'abc', target_origin: 'http://127.0.0.1:1' }) },
  });
  const { url, token } = await bridge.start();
  try {
    const response = await post(url, { action: 'task-current' }, token);
    assert.equal(response.status, 200);
    assert.equal(response.body.ok, true);
    assert.equal(response.body.result.task_id, 'abc');
  } finally { await bridge.stop(); }
});

test('a handler that throws becomes a 500 with the reason, not a hung request', async () => {
  const bridge = createKernelBridge({
    handlers: { 'task-current': async () => { throw new Error('page_has_no_path_field'); } },
  });
  const { url, token } = await bridge.start();
  try {
    const response = await post(url, { action: 'task-current' }, token);
    assert.equal(response.status, 500);
    assert.equal(response.body.ok, false);
    assert.match(response.body.error, /page_has_no_path_field/);
  } finally { await bridge.stop(); }
});

test('the environment carries the address and a token, and nothing else', async () => {
  const bridge = createKernelBridge({ handlers: {} });
  await bridge.start();
  try {
    const env = bridge.env();
    assert.deepEqual(Object.keys(env).sort(),
      ['BBA_KERNEL_BRIDGE_TOKEN', 'BBA_KERNEL_BRIDGE_URL']);
    assert.match(env.BBA_KERNEL_BRIDGE_URL, /^http:\/\/127\.0\.0\.1:\d+$/);
    assert.ok(env.BBA_KERNEL_BRIDGE_TOKEN.length >= 32, 'the token must not be guessable');
  } finally { await bridge.stop(); }
});

test('the allowlist is exactly the actions the window implements', () => {
  // The point of this test is that the set is exact: an action the window does not handle
  // must not be reachable. Adding one here means adding a handler in main.cjs.
  // `drive-xss-probe` was added with its handler and this list was not updated, so the
  // action was unreachable and every bba_drive_xss call came back unknown_action. The list
  // is asserted exactly, which is what made that visible -- keep it exact.
  //
  // `pentest-request` and `logic-request` repeated the same mistake: both handlers existed
  // in main.cjs and neither name was listed here. The plugin now reaches the pentest
  // modules and the logic lab through these two names instead of over HTTP, so they have
  // to be here.
  assert.deepEqual([...ACTIONS].sort(),
    ['audit-call', 'browser-click', 'browser-fill', 'browser-inspect',
     'browser-open', 'browser-screenshot', 'drive-page-probe', 'drive-xss-probe',
     'eval-in-page', 'export-pdf-report', 'logic-request', 'pen-test-request',
     'pentest-request', 'record-finding', 'task-current']);
});

test('a source-analysis body larger than the old 64 KB control ceiling is forwarded', async () => {
  // udit-call forwards a request body to the audit service, and a source-analysis body
  // carries the page's script sources: the vendored lodash alone is ~540 KB. The bridge used
  // to cap every body at 64 KB and destroy the socket, which the plugin saw as a bare
  // etch failed -- a size limit reported as a transport failure, so the model could not
  // tell a dead page from a rejected payload. This pins the data path open.
  let received = 0;
  const bridge = createKernelBridge({
    handlers: {
      'audit-call': async (params) => {
        received = JSON.stringify(params).length;
        return { recorded: true };
      },
    },
  });
  const { url, token } = await bridge.start();
  try {
    const bigSource = 'x'.repeat(600 * 1024);
    const response = await post(url, {
      action: 'audit-call',
      params: { path: '/api/audit/tasks/abc/source-analysis', method: 'POST',
                body: { scripts: [{ path: '/lodash.js', source: bigSource }] } },
    }, token);
    assert.equal(response.status, 200, 'a 600 KB body must not be refused');
    assert.equal(response.body.ok, true);
    assert.deepEqual(response.body.result, { recorded: true });
    assert.ok(received > 600 * 1024, 'the handler must see the whole body');
  } finally { await bridge.stop(); }
});
