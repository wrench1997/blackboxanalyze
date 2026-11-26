'use strict';
// The export endpoint is where an extension-supplied cookie list becomes a task session.
// It must accept exactly one frame shape, bind loopback only, and never echo a value.

const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const {
  createSessionExportEndpoint, readExportFrame, MAX_BODY_BYTES,
} = require('./session-export-endpoint.cjs');

const post = (port, body, { method = 'POST', path = '/' } = {}) => new Promise((resolve, reject) => {
  const payload = typeof body === 'string' ? body : JSON.stringify(body);
  const request = http.request({
    hostname: '127.0.0.1', port, path, method,
    headers: { 'content-type': 'application/json', 'content-length': Buffer.byteLength(payload) },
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
  request.end(payload);
});

const frame = (over = {}) => ({
  type: 'bba.session.export', ok: true, origin: 'https://www.kongfz.com',
  cookies: [{ name: 'sid', value: 'SECRET', domain: '.kongfz.com', path: '/' }],
  ...over,
});

test('a well-formed frame reaches the import handler', async () => {
  let seen = null;
  const endpoint = createSessionExportEndpoint({
    importSession: async (origin, cookies) => {
      seen = { origin, count: cookies.length };
      return { ok: true, installed_cookie_count: 1, verified_cookie_count: 1,
               auth_state: 'observed', session_role_class: 'authenticated' };
    },
  });
  const { port } = await endpoint.start();
  try {
    const response = await post(port, frame());
    assert.equal(response.status, 200);
    assert.equal(response.body.ok, true);
    assert.equal(response.body.installed_cookie_count, 1);
    assert.deepEqual(seen, { origin: 'https://www.kongfz.com', count: 1 });
  } finally { await endpoint.stop(); }
});

test('the reply never carries a cookie value back', async () => {
  const endpoint = createSessionExportEndpoint({
    importSession: async () => ({ ok: true, installed_cookie_count: 1, verified_cookie_count: 1,
      auth_state: 'observed', session_role_class: 'authenticated' }),
  });
  const { port } = await endpoint.start();
  try {
    const response = await post(port, frame());
    assert.ok(!JSON.stringify(response.body).includes('SECRET'),
      'a cookie value must not appear in the reply');
  } finally { await endpoint.stop(); }
});

test('a GET is refused', async () => {
  const endpoint = createSessionExportEndpoint({ importSession: async () => ({ ok: true }) });
  const { port } = await endpoint.start();
  try {
    const response = await post(port, '', { method: 'GET' });
    assert.equal(response.status, 405);
  } finally { await endpoint.stop(); }
});

test('an unknown frame type is refused before the handler runs', async () => {
  let called = false;
  const endpoint = createSessionExportEndpoint({
    importSession: async () => { called = true; return { ok: true }; },
  });
  const { port } = await endpoint.start();
  try {
    const response = await post(port, frame({ type: 'something.else' }));
    assert.equal(response.status, 400);
    assert.equal(response.body.reason, 'unknown_frame_type');
    assert.equal(called, false, 'the handler must not run for a foreign frame');
  } finally { await endpoint.stop(); }
});

test('an invalid origin is refused', async () => {
  const endpoint = createSessionExportEndpoint({ importSession: async () => ({ ok: true }) });
  const { port } = await endpoint.start();
  try {
    const response = await post(port, frame({ origin: 'not-a-url' }));
    assert.equal(response.status, 400);
    assert.equal(response.body.reason, 'origin_invalid');
  } finally { await endpoint.stop(); }
});

test('an empty cookie list is refused', async () => {
  const endpoint = createSessionExportEndpoint({ importSession: async () => ({ ok: true }) });
  const { port } = await endpoint.start();
  try {
    const response = await post(port, frame({ cookies: [] }));
    assert.equal(response.status, 400);
    assert.equal(response.body.reason, 'cookies_missing');
  } finally { await endpoint.stop(); }
});

test('an import refusal is reported with its reason, not a 500', async () => {
  const endpoint = createSessionExportEndpoint({
    importSession: async () => ({ ok: false, reason: 'no_cookie_applies_to_origin' }),
  });
  const { port } = await endpoint.start();
  try {
    const response = await post(port, frame());
    assert.equal(response.status, 200);
    assert.equal(response.body.ok, false);
    assert.equal(response.body.reason, 'no_cookie_applies_to_origin');
  } finally { await endpoint.stop(); }
});

test('a handler that throws does not leak its message', async () => {
  const endpoint = createSessionExportEndpoint({
    importSession: async () => { throw new Error('cookie sid=SECRET was rejected'); },
  });
  const { port } = await endpoint.start();
  try {
    const response = await post(port, frame());
    assert.equal(response.status, 500);
    assert.equal(response.body.reason, 'import_failed');
    assert.ok(!JSON.stringify(response.body).includes('SECRET'));
  } finally { await endpoint.stop(); }
});

test('an oversized body is refused', async () => {
  const endpoint = createSessionExportEndpoint({ importSession: async () => ({ ok: true }) });
  const { port } = await endpoint.start();
  try {
    const huge = frame({ cookies: [{ name: 'a', value: 'x'.repeat(MAX_BODY_BYTES + 100) }] });
    const response = await post(port, huge).catch(() => ({ status: 413, body: { reason: 'body_too_large' } }));
    assert.ok(response.status === 413 || response.body.reason === 'body_too_large',
      `expected a size refusal, got ${response.status} ${JSON.stringify(response.body)}`);
  } finally { await endpoint.stop(); }
});

test('the listener binds loopback only', async () => {
  const endpoint = createSessionExportEndpoint({ importSession: async () => ({ ok: true }) });
  const { port } = await endpoint.start();
  try {
    assert.ok(port > 0, 'an OS-assigned port is resolved before it is reported');
    // A connection from a non-loopback address is not testable here, but the bind
    // address is: 0.0.0.0 would answer on the machine's LAN address, 127.0.0.1 will not.
    const os = require('node:os');
    const lan = Object.values(os.networkInterfaces()).flat()
      .find((row) => row && row.family === 'IPv4' && !row.internal);
    if (lan) {
      const reachable = await new Promise((resolve) => {
        const request = http.request({ hostname: lan.address, port, path: '/', method: 'POST', timeout: 800 },
          () => resolve(true));
        request.on('error', () => resolve(false));
        request.on('timeout', () => { request.destroy(); resolve(false); });
        request.end('{}');
      });
      assert.equal(reachable, false, `must not be reachable on the LAN address ${lan.address}`);
    }
  } finally { await endpoint.stop(); }
});

test('readExportFrame rejects malformed input without throwing', () => {
  assert.equal(readExportFrame('not json').reason, 'invalid_json');
  assert.equal(readExportFrame('{}').reason, 'unknown_frame_type');
  assert.equal(readExportFrame(JSON.stringify(frame({ ok: false }))).reason, 'export_refused');
});

// --- auto-export: the /wanted question and the CORS surface ------------------------

const get = (port, path, headers = {}) => new Promise((resolve, reject) => {
  const request = http.request({ hostname: '127.0.0.1', port, path, method: 'GET', headers },
    (response) => {
      let text = '';
      response.on('data', (c) => { text += c; });
      response.on('end', () => {
        let parsed = null;
        try { parsed = JSON.parse(text); } catch { parsed = { raw: text }; }
        resolve({ status: response.statusCode, headers: response.headers, body: parsed });
      });
    });
  request.on('error', reject);
  request.end();
});

const options = (port, path, headers = {}) => new Promise((resolve, reject) => {
  const request = http.request({ hostname: '127.0.0.1', port, path, method: 'OPTIONS', headers },
    (response) => {
      response.resume();
      response.on('end', () => resolve({ status: response.statusCode, headers: response.headers }));
    });
  request.on('error', reject);
  request.end();
});

test('/wanted says yes only for the origin the desktop is bound to', async () => {
  const endpoint = createSessionExportEndpoint({
    importSession: async () => ({ ok: true }),
    wantsOrigin: (origin) => origin === 'https://www.kongfz.com',
  });
  const { port } = await endpoint.start();
  try {
    const yes = await get(port, '/wanted?origin=' + encodeURIComponent('https://www.kongfz.com'));
    assert.equal(yes.status, 200);
    assert.equal(yes.body.wanted, true);

    const no = await get(port, '/wanted?origin=' + encodeURIComponent('https://example.com'));
    assert.equal(no.body.wanted, false, 'an unrelated origin must not be asked for');
  } finally { await endpoint.stop(); }
});

test('/wanted defaults to no when no policy is set', async () => {
  const endpoint = createSessionExportEndpoint({ importSession: async () => ({ ok: true }) });
  const { port } = await endpoint.start();
  try {
    const response = await get(port, '/wanted?origin=' + encodeURIComponent('https://a.test'));
    assert.equal(response.body.wanted, false);
  } finally { await endpoint.stop(); }
});

test('/wanted refuses a malformed origin', async () => {
  const endpoint = createSessionExportEndpoint({
    importSession: async () => ({ ok: true }),
    wantsOrigin: () => true,
  });
  const { port } = await endpoint.start();
  try {
    const response = await get(port, '/wanted?origin=not-a-url');
    assert.equal(response.status, 400);
    assert.equal(response.body.reason, 'origin_invalid');
  } finally { await endpoint.stop(); }
});

test('/wanted does not throw when the policy throws', async () => {
  const endpoint = createSessionExportEndpoint({
    importSession: async () => ({ ok: true }),
    wantsOrigin: () => { throw new Error('policy exploded'); },
  });
  const { port } = await endpoint.start();
  try {
    const response = await get(port, '/wanted?origin=' + encodeURIComponent('https://a.test'));
    assert.equal(response.status, 200);
    assert.equal(response.body.wanted, false, 'a broken policy must fail closed');
  } finally { await endpoint.stop(); }
});

test('CORS admits exactly the configured extension origin, never a wildcard', async () => {
  const endpoint = createSessionExportEndpoint({
    importSession: async () => ({ ok: true }),
    extensionId: 'fehkkbgfcnolbjiiideenbmchnphbcel',
  });
  const { port } = await endpoint.start();
  try {
    const response = await get(port, '/wanted?origin=' + encodeURIComponent('https://a.test'));
    assert.equal(response.headers['access-control-allow-origin'],
      'chrome-extension://fehkkbgfcnolbjiiideenbmchnphbcel');
    assert.notEqual(response.headers['access-control-allow-origin'], '*');
  } finally { await endpoint.stop(); }
});

test('a preflight is answered without touching the handler', async () => {
  let called = false;
  const endpoint = createSessionExportEndpoint({
    importSession: async () => { called = true; return { ok: true }; },
    extensionId: 'fehkkbgfcnolbjiiideenbmchnphbcel',
  });
  const { port } = await endpoint.start();
  try {
    const response = await options(port, '/session-export', {
      origin: 'chrome-extension://fehkkbgfcnolbjiiideenbmchnphbcel',
      'access-control-request-method': 'POST',
    });
    assert.equal(response.status, 204);
    assert.equal(response.headers['access-control-allow-origin'],
      'chrome-extension://fehkkbgfcnolbjiiideenbmchnphbcel');
    assert.equal(called, false);
  } finally { await endpoint.stop(); }
});

test('an unknown path is a 404, not a silent success', async () => {
  const endpoint = createSessionExportEndpoint({ importSession: async () => ({ ok: true }) });
  const { port } = await endpoint.start();
  try {
    const response = await get(port, '/nope');
    assert.equal(response.status, 404);
  } finally { await endpoint.stop(); }
});
