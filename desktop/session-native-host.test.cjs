'use strict';
// The native host is a pipe between Chrome and the desktop app. Two things must hold:
// the frame protocol must be exactly Chrome's, and a refusal must never carry cookies.

const test = require('node:test');
const assert = require('node:assert/strict');
const { PassThrough } = require('node:stream');
const http = require('node:http');
const {
  readFrame, writeFrame, handleFrame, MAX_FRAME_BYTES,
} = require('./session-native-host.cjs');

/** Encode a frame the way Chrome does. */
function encode(value) {
  const body = Buffer.from(JSON.stringify(value), 'utf8');
  const header = Buffer.alloc(4);
  header.writeUInt32LE(body.length, 0);
  return Buffer.concat([header, body]);
}

test('a frame round-trips through the length prefix', async () => {
  const stream = new PassThrough();
  stream.end(encode({ type: 'bba.session.export', ok: true }));
  const text = await readFrame(stream);
  assert.deepEqual(JSON.parse(text), { type: 'bba.session.export', ok: true });
});

test('two frames in one chunk are split, not merged', async () => {
  const stream = new PassThrough();
  stream.end(Buffer.concat([
    encode({ n: 1 }),
    encode({ n: 2 }),
  ]));
  assert.deepEqual(JSON.parse(await readFrame(stream)), { n: 1 });
  assert.deepEqual(JSON.parse(await readFrame(stream)), { n: 2 });
});

test('a frame split across chunks is reassembled', async () => {
  const stream = new PassThrough();
  const whole = encode({ hello: 'world', pad: 'x'.repeat(200) });
  stream.write(whole.slice(0, 3));
  stream.write(whole.slice(3, 10));
  stream.write(whole.slice(10));
  stream.end();
  const parsed = JSON.parse(await readFrame(stream));
  assert.equal(parsed.hello, 'world');
});

test('clean EOF resolves null rather than hanging', async () => {
  const stream = new PassThrough();
  stream.end();
  assert.equal(await readFrame(stream), null);
});

test('an oversized length is refused before allocating', async () => {
  const stream = new PassThrough();
  const header = Buffer.alloc(4);
  header.writeUInt32LE(MAX_FRAME_BYTES + 1, 0);
  stream.end(header);
  await assert.rejects(() => readFrame(stream), /frame_too_large/);
});

test('writeFrame produces a readable Chrome frame', async () => {
  const stream = new PassThrough();
  writeFrame(stream, { type: 'bba.session.export.result', ok: true });
  stream.end();
  const parsed = JSON.parse(await readFrame(stream));
  assert.equal(parsed.type, 'bba.session.export.result');
});

test('an unparsable frame is refused, not thrown', async () => {
  const reply = await handleFrame('not json');
  assert.equal(reply.ok, false);
  assert.equal(reply.reason, 'invalid_frame');
});

test('an unknown frame type is refused', async () => {
  const reply = await handleFrame(JSON.stringify({ type: 'something.else' }));
  assert.equal(reply.ok, false);
  assert.equal(reply.reason, 'unknown_frame_type');
});

test('a refusal from the extension carries no cookies and no desktop call', async () => {
  const reply = await handleFrame(JSON.stringify({
    type: 'bba.session.export', ok: false, reason: 'no_cookie_applies_to_origin',
  }));
  assert.equal(reply.ok, false);
  assert.equal(reply.reason, 'no_cookie_applies_to_origin');
  // A refusal frame carries no counts at all: there was no install to count, and
  // reporting 0 would read as "the import ran and installed nothing".
  assert.equal(reply.installed_cookie_count, undefined);
  assert.equal(reply.cookies, undefined);
});

test('a successful export reaches the desktop and only the projection comes back', async () => {
  // Stub the desktop endpoint the host posts to.
  const server = http.createServer((request, response) => {
    let body = '';
    request.on('data', (c) => { body += c; });
    request.on('end', () => {
      const sent = JSON.parse(body);
      // The host must forward the cookies it was given, unchanged.
      assert.equal(sent.cookies.length, 2);
      assert.equal(sent.origin, 'https://www.kongfz.com');
      response.writeHead(200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({
        ok: true, installed_cookie_count: 2, verified_cookie_count: 2,
        auth_state: 'observed', session_role_class: 'authenticated',
        // A cookie value must not come back; if the host echoed it, this test would see it.
        cookies: [{ name: 'sid', value: 'LEAK' }],
      }));
    });
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  process.env.BBA_SESSION_HOST_URL = `http://127.0.0.1:${port}/session-export`;

  // Re-require so the env var is read at module load.
  delete require.cache[require.resolve('./session-native-host.cjs')];
  const host = require('./session-native-host.cjs');

  const reply = await host.handleFrame(JSON.stringify({
    type: 'bba.session.export', ok: true, origin: 'https://www.kongfz.com',
    cookies: [{ name: 'a', value: '1' }, { name: 'b', value: '2' }],
  }));

  server.close();
  delete process.env.BBA_SESSION_HOST_URL;

  assert.equal(reply.ok, true);
  assert.equal(reply.installed_cookie_count, 2);
  assert.equal(reply.auth_state, 'observed');
  assert.equal(reply.cookies, undefined, 'the reply must not carry cookies back to the extension');
  assert.ok(!JSON.stringify(reply).includes('LEAK'), 'a cookie value must not survive the round trip');
});

test('the forwarded frame carries type and ok, not just origin and cookies', async () => {
  // The desktop endpoint validates `type` and `ok` before anything else. Dropping either
  // one made a frame this host had already accepted come back as `unknown_frame_type` or
  // `export_refused` -- a reason that named the extension for a bug in this file.
  let seen = null;
  const server = http.createServer((request, response) => {
    const chunks = [];
    request.on('data', (c) => chunks.push(c));
    request.on('end', () => {
      seen = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      response.writeHead(200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ ok: true, installed_cookie_count: 1,
                                    verified_cookie_count: 1 }));
    });
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  const previous = process.env.BBA_SESSION_HOST_URL;
  process.env.BBA_SESSION_HOST_URL = `http://127.0.0.1:${port}/session-export`;
  // The module reads the URL at require time, so re-require with the stub in place.
  delete require.cache[require.resolve('./session-native-host.cjs')];
  const fresh = require('./session-native-host.cjs');
  try {
    const reply = await fresh.handleFrame(JSON.stringify({
      type: 'bba.session.export', ok: true, origin: 'https://example.com',
      cookies: [{ name: 'a', value: 'b', domain: '.example.com', path: '/' }],
    }));
    assert.equal(reply.ok, true);
    assert.equal(seen.type, 'bba.session.export', 'type must reach the desktop');
    assert.equal(seen.ok, true, 'ok must reach the desktop');
    assert.equal(seen.origin, 'https://example.com');
    assert.equal(seen.cookies.length, 1);
  } finally {
    if (previous === undefined) delete process.env.BBA_SESSION_HOST_URL;
    else process.env.BBA_SESSION_HOST_URL = previous;
    delete require.cache[require.resolve('./session-native-host.cjs')];
    await new Promise((resolve) => server.close(resolve));
  }
});

test('an unreachable desktop is reported as a reason, not a crash', async () => {
  process.env.BBA_SESSION_HOST_URL = 'http://127.0.0.1:1/session-export';
  delete require.cache[require.resolve('./session-native-host.cjs')];
  const host = require('./session-native-host.cjs');
  const reply = await host.handleFrame(JSON.stringify({
    type: 'bba.session.export', ok: true, origin: 'https://a.test',
    cookies: [{ name: 'a', value: '1' }],
  }));
  delete process.env.BBA_SESSION_HOST_URL;
  assert.equal(reply.ok, false);
  assert.equal(reply.reason, 'desktop_unreachable');
});
