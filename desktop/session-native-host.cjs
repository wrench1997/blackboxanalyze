'use strict';
// Native messaging host for the session-export extension.
//
// Chrome launches this process when the extension calls
// `chrome.runtime.connectNative('com.bba.session')`, and speaks to it over stdio with
// a length-prefixed JSON frame in each direction. This host is a *pipe*, not a
// decision-maker: it forwards one export frame to the desktop app and prints the
// reply. It never writes a cookie anywhere.
//
// Why a separate process instead of the Electron app itself: Chrome requires the
// native host to be a standalone executable launched by path, and the manifest that
// registers it must live in the registry. Keeping this small means the registration
// does not depend on where Electron is installed.
//
// Frame format (Chrome's, not ours):
//   uint32 little-endian length, then that many bytes of UTF-8 JSON.

const fs = require('node:fs');
const http = require('node:http');

const MAX_FRAME_BYTES = 8 * 1024 * 1024;
// The desktop app's loopback control channel. Overridable so a test can point the
// host at a stub instead of a running app.
const DESKTOP_URL = process.env.BBA_SESSION_HOST_URL || 'http://127.0.0.1:8791/session-export';

/** Read one length-prefixed frame from a stream. Resolves null at clean EOF. */
function readFrame(stream) {
  return new Promise((resolve, reject) => {
    let header = null;
    let need = 4;
    let chunks = [];
    let got = 0;

    const onReadable = () => {
      let chunk;
      while ((chunk = stream.read()) !== null) {
        if (header === null) {
          if (chunk.length < 4) {
            // Keep a partial header for the next read.
            if (!header) header = Buffer.alloc(0);
            header = Buffer.concat([header, chunk]);
            if (header.length < 4) continue;
            chunk = header.slice(4);
            need = header.readUInt32LE(0);
            header = header.slice(0, 4);
          } else {
            need = chunk.readUInt32LE(0);
            header = chunk.slice(0, 4);
            chunk = chunk.slice(4);
          }
          if (need > MAX_FRAME_BYTES) {
            cleanup();
            reject(new Error('frame_too_large'));
            return;
          }
          chunks = [];
          got = 0;
        }
        if (chunk.length) {
          chunks.push(chunk);
          got += chunk.length;
        }
        if (got >= need) {
          const body = Buffer.concat(chunks);
          const rest = body.slice(need);
          cleanup();
          // Push back anything past this frame.
          if (rest.length) stream.unshift(rest);
          resolve(body.slice(0, need).toString('utf8'));
          return;
        }
      }
    };

    const onEnd = () => { cleanup(); resolve(null); };
    const onError = (error) => { cleanup(); reject(error); };
    function cleanup() {
      stream.removeListener('readable', onReadable);
      stream.removeListener('end', onEnd);
      stream.removeListener('error', onError);
    }

    stream.on('readable', onReadable);
    stream.on('end', onEnd);
    stream.on('error', onError);
  });
}

/** Write one length-prefixed frame. */
function writeFrame(stream, value) {
  const body = Buffer.from(JSON.stringify(value), 'utf8');
  const header = Buffer.alloc(4);
  header.writeUInt32LE(body.length, 0);
  stream.write(Buffer.concat([header, body]));
}

/** POST the export to the desktop app and return its reply. */
function forwardToDesktop(payload) {
  return new Promise((resolve) => {
    let url;
    try {
      url = new URL(DESKTOP_URL);
    } catch {
      return resolve({ ok: false, reason: 'desktop_url_invalid' });
    }
    const body = Buffer.from(JSON.stringify(payload), 'utf8');
    const request = http.request({
      hostname: url.hostname,
      port: url.port,
      path: url.pathname,
      method: 'POST',
      headers: { 'content-type': 'application/json', 'content-length': body.length },
      timeout: 15000,
    }, (response) => {
      const chunks = [];
      response.on('data', (c) => chunks.push(c));
      response.on('end', () => {
        let parsed = null;
        try { parsed = JSON.parse(Buffer.concat(chunks).toString('utf8')); }
        catch { parsed = null; }
        if (!parsed) return resolve({ ok: false, reason: 'desktop_reply_unreadable' });
        resolve(parsed);
      });
    });
    request.on('timeout', () => { request.destroy(); resolve({ ok: false, reason: 'desktop_timeout' }); });
    request.on('error', () => resolve({ ok: false, reason: 'desktop_unreachable' }));
    request.end(body);
  });
}

/**
 * One exchange. Exported so a test can drive it without spawning a process.
 * Returns the frame to send back; never throws.
 */
async function handleFrame(text) {
  let payload;
  try {
    payload = JSON.parse(text);
  } catch {
    return { type: 'bba.session.export', ok: false, reason: 'invalid_frame' };
  }
  if (!payload || payload.type !== 'bba.session.export') {
    return { type: 'bba.session.export', ok: false, reason: 'unknown_frame_type' };
  }
  if (payload.ok !== true || !Array.isArray(payload.cookies)) {
    // A refusal from the extension: pass the reason through, carry no cookies.
    return { type: 'bba.session.export', ok: false, reason: String(payload.reason || 'export_refused') };
  }
  // `type` must travel with the frame: the desktop endpoint validates it
  // (`payload.type !== FRAME_TYPE` -> unknown_frame_type) and dropping it here made every
  // export fail with a reason that pointed at the extension instead of at this line.
  // `ok` travels too. The desktop endpoint checks `payload.ok !== true` before it looks at
  // anything else and answers `export_refused` when it is missing -- so a frame that this
  // host had already accepted was refused downstream, and the reason named the extension.
  const reply = await forwardToDesktop({
    type: payload.type,
    ok: true,
    origin: payload.origin,
    cookies: payload.cookies,
  });
  // Only the abstract projection travels back; the desktop already dropped the values.
  return {
    type: 'bba.session.export.result',
    ok: reply.ok === true,
    reason: reply.reason || null,
    installed_cookie_count: Number(reply.installed_cookie_count || 0),
    verified_cookie_count: Number(reply.verified_cookie_count || 0),
    auth_state: reply.auth_state || null,
    session_role_class: reply.session_role_class || null,
  };
}

async function main() {
  // Chrome closes stdin when the extension disconnects; loop until then.
  for (;;) {
    let text;
    try {
      text = await readFrame(process.stdin);
    } catch {
      break;
    }
    if (text === null) break;
    const reply = await handleFrame(text);
    writeFrame(process.stdout, reply);
  }
  process.exit(0);
}

module.exports = { readFrame, writeFrame, handleFrame, forwardToDesktop, MAX_FRAME_BYTES };

if (require.main === module) main();
