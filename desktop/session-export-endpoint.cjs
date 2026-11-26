'use strict';
// Loopback endpoint the extension talks to: "do you want a session for this origin?"
// and "here it is".
//
// Why a listener instead of the kernel bridge: the bridge is bound to a token the kernel
// receives at spawn time, and a browser extension has no way to learn it. This endpoint is
// therefore loopback-only, and it answers exactly two questions.
//
// The auto-export design it serves: the extension asks about the origin of the tab the
// operator just opened. The desktop answers "yes" only when that origin is the bound
// task's origin (or an explicitly requested one). That is what makes the flow need no
// button without turning the extension into a cookie harvester for every site visited.
//
// Boundaries:
//   * binds 127.0.0.1 only, on an OS-assigned or fixed port;
//   * CORS allows exactly one chrome-extension origin, never '*';
//   * never logs a cookie name or value;
//   * the reply carries counts and the auth projection, never the values.

const http = require('node:http');

const MAX_BODY_BYTES = 2 * 1024 * 1024;
const FRAME_TYPE = 'bba.session.export';

/** Parse and shape-check one export frame. */
function readExportFrame(body) {
  let payload;
  try {
    payload = JSON.parse(body);
  } catch {
    return { ok: false, reason: 'invalid_json' };
  }
  if (!payload || payload.type !== FRAME_TYPE) return { ok: false, reason: 'unknown_frame_type' };
  if (payload.ok !== true) return { ok: false, reason: String(payload.reason || 'export_refused') };
  if (typeof payload.origin !== 'string' || !/^https?:\/\/[^\s/]+$/.test(payload.origin)) {
    return { ok: false, reason: 'origin_invalid' };
  }
  if (!Array.isArray(payload.cookies) || !payload.cookies.length) {
    return { ok: false, reason: 'cookies_missing' };
  }
  return { ok: true, origin: payload.origin, cookies: payload.cookies };
}

/**
 * @param {object} options
 * @param {(origin: string, cookies: object[]) => Promise<object>} options.importSession
 * @param {(origin: string) => boolean} [options.wantsOrigin]
 *        True when the desktop is currently bound to a task on this origin. Defaults to
 *        false, so an endpoint with no policy never asks for anything.
 * @param {string} [options.extensionId]  the one origin CORS admits.
 * @param {number} [options.port] 0 for an OS-assigned port.
 */
function createSessionExportEndpoint({
  importSession, wantsOrigin = () => false, extensionId = null, port = 0,
} = {}) {
  if (typeof importSession !== 'function') {
    throw new TypeError('session export endpoint needs an importSession handler');
  }
  let server = null;
  let boundPort = null;

  const allowOrigin = extensionId ? `chrome-extension://${extensionId}` : null;

  const handle = async (request, response) => {
    const send = (status, payload) => {
      const body = JSON.stringify(payload);
      const headers = {
        'content-type': 'application/json; charset=utf-8',
        'content-length': Buffer.byteLength(body),
        'cache-control': 'no-store',
      };
      // One extension origin, never '*': a wildcard would let any page in the browser
      // read the reply.
      if (allowOrigin) {
        headers['access-control-allow-origin'] = allowOrigin;
        headers['vary'] = 'origin';
      }
      response.writeHead(status, headers);
      response.end(body);
    };

    // Preflight: the extension posts JSON, which is not a simple request.
    if (request.method === 'OPTIONS') {
      const headers = {
        'access-control-allow-methods': 'GET, POST, OPTIONS',
        'access-control-allow-headers': 'content-type',
        'access-control-max-age': '600',
        'content-length': '0',
      };
      if (allowOrigin) {
        headers['access-control-allow-origin'] = allowOrigin;
        headers['vary'] = 'origin';
      }
      response.writeHead(204, headers);
      return response.end();
    }

    const url = new URL(request.url || '/', 'http://127.0.0.1');

    // "Do you want a session for this origin?" -- the question the extension asks on
    // every tab activation. Answering false is the common case and costs one round trip.
    if (url.pathname === '/wanted') {
      if (request.method !== 'GET') return send(405, { ok: false, reason: 'method_not_allowed' });
      const origin = String(url.searchParams.get('origin') || '');
      if (!/^https?:\/\/[^\s/]+$/.test(origin)) {
        return send(400, { ok: false, reason: 'origin_invalid' });
      }
      let wanted = false;
      try {
        wanted = wantsOrigin(origin) === true;
      } catch {
        wanted = false;
      }
      return send(200, { ok: true, wanted });
    }

    if (url.pathname !== '/' && url.pathname !== '/session-export') {
      return send(404, { ok: false, reason: 'not_found' });
    }
    if (request.method !== 'POST') return send(405, { ok: false, reason: 'method_not_allowed' });

    let raw = '';
    let tooLarge = false;
    request.setEncoding('utf8');
    request.on('data', (chunk) => {
      if (tooLarge) return;
      raw += chunk;
      if (raw.length > MAX_BODY_BYTES) {
        tooLarge = true;
        request.destroy();
      }
    });
    request.on('error', () => send(400, { ok: false, reason: 'request_error' }));
    request.on('end', async () => {
      if (tooLarge) return send(413, { ok: false, reason: 'body_too_large' });

      const frame = readExportFrame(raw);
      if (!frame.ok) return send(400, { ok: false, reason: frame.reason });

      let result;
      try {
        result = await importSession(frame.origin, frame.cookies);
      } catch {
        // Only the reason travels; the error may quote a cookie.
        return send(500, { ok: false, reason: 'import_failed' });
      }
      if (!result || result.ok !== true) {
        return send(200, { ok: false, reason: (result && result.reason) || 'import_refused' });
      }
      return send(200, {
        ok: true,
        installed_cookie_count: Number(result.installed_cookie_count || 0),
        verified_cookie_count: Number(result.verified_cookie_count || 0),
        auth_state: result.auth_state || null,
        session_role_class: result.session_role_class || null,
      });
    });
  };

  return {
    async start() {
      if (server) return { port: boundPort };
      server = http.createServer((request, response) => {
        handle(request, response).catch(() => {
          try { response.destroy(); } catch { /* already gone */ }
        });
      });
      await new Promise((resolve, reject) => {
        server.once('error', reject);
        server.listen(port, '127.0.0.1', resolve);
      });
      boundPort = server.address().port;
      return { port: boundPort };
    },
    async stop() {
      if (!server) return;
      const closing = server;
      server = null;
      boundPort = null;
      await new Promise((resolve) => closing.close(resolve));
    },
    get port() { return boundPort; },
  };
}

module.exports = { createSessionExportEndpoint, readExportFrame, FRAME_TYPE, MAX_BODY_BYTES };
