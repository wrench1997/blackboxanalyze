/**
 * A loopback control channel for the kernel, so a tool running inside `dsh` can ask this
 * window to do something only the window can do.
 *
 * Why this exists: the audit plugin runs in the kernel process. It cannot see `activeTask`,
 * the `BrowserView`, or any Electron API. Driving the page is exactly that kind of action --
 * only the window owns the browser. Passing a global through `spawn` is not possible, so the
 * window listens on a loopback port and hands the kernel the address in an environment
 * variable.
 *
 * Boundaries, deliberately narrow:
 *   - loopback only, random port, never 0.0.0.0
 *   - a bearer token the kernel gets in its environment; a request without it is refused
 *   - a fixed action allowlist; this is not a general RPC surface
 *   - every call is bounded by a timeout, so a stuck page cannot hang the kernel
 *
 * The channel carries *observations*, never verdicts. What a caller does with them is decided
 * by the report projection, from the same rules the interface shows.
 */
const http = require('node:http');
const crypto = require('node:crypto');

// Every action the kernel may ask this window to perform. A handler that exists but is not
// listed here is unreachable: the request is answered `unknown_action` before the handler
// runs, which reads to the caller as "this tool cannot do that" rather than "this action was
// never wired". `drive-xss-probe` was exactly that -- the handler was added, the list was not.
const ACTIONS = new Set([
  'drive-page-probe', 'drive-xss-probe', 'task-current', 'audit-call',
  // The panel bridges. Both handlers existed in main.cjs and neither name was listed
  // here, so every call answered `unknown_action` -- the exact failure the comment above
  // describes, repeated twice. The plugin reaches the pentest modules and the logic lab
  // through these names now that they no longer go over HTTP.
  'pentest-request', 'pen-test-request', 'logic-request',
  // Record verified findings/evidence directly to the desktop Evidence tab & task ledger.
  'record-finding',
  // Read-only evaluation in the task page. The handler existed in main.cjs and this name
  // was not listed, so `bba_eval_in_page` answered `unknown_action` -- the same failure the
  // comment above describes, a third time. It is what let the model read
  // `String(window.$vue.$linkTo)` and settle the open-redirect question.
  'eval-in-page',
  // Built-in Electron printToPDF report exporter for `bba_export_pdf_report`.
  'export-pdf-report',
  // Side-browser automation actions for interactive website testing (`bba_browser_*`).
  'browser-open', 'browser-inspect', 'browser-click', 'browser-fill', 'browser-screenshot',
]);

// `audit-call` forwards a request body to the audit service, and a source-analysis body
// carries the page's script sources -- the vendored lodash alone is ~540 KB, and a page
// with several bundles passes 1 MB. 64 KB was a control-message ceiling applied to a
// data path, so the socket was destroyed mid-body and the plugin reported `fetch failed`.
const MAX_BODY_BYTES = 8 * 1024 * 1024;

// A drive waits for the page's bundle to run and, when the tag did not execute, injects it
// and waits again. That is 45s + 15s of legitimate work, so a 30s control-message budget cut
// it off and the caller saw a timeout on a drive that was still making progress.
const DRIVE_TIMEOUT_MS = 120000;
function createKernelBridge({ handlers, timeoutMs = DRIVE_TIMEOUT_MS }) {
  const token = crypto.randomBytes(32).toString('hex');
  let server = null;
  let port = null;

  const readBody = (request) => new Promise((resolve, reject) => {
    let raw = '';
    request.setEncoding('utf8');
    request.on('data', (chunk) => {
      raw += chunk;
      // A control message is small, but `audit-call` forwards a request body to the audit
      // service, and a source-analysis body carries the page's script sources: the vendored
      // lodash alone is ~540 KB. The old 64 KB ceiling destroyed the socket mid-body, which
      // the plugin saw as a bare `fetch failed` -- a size limit reported as a transport
      // failure. Bound it generously instead, and say `body_too_large` when it is really hit.
      if (raw.length > MAX_BODY_BYTES) { reject(new Error('body_too_large')); request.destroy(); }
    });
    request.on('end', () => {
      if (!raw) return resolve({});
      try { resolve(JSON.parse(raw)); } catch { reject(new Error('invalid_json')); }
    });
    request.on('error', reject);
  });

  const send = (response, status, payload) => {
    const body = JSON.stringify(payload);
    response.writeHead(status, {
      'content-type': 'application/json; charset=utf-8',
      'content-length': Buffer.byteLength(body),
      'cache-control': 'no-store',
    });
    response.end(body);
  };

  const handle = async (request, response) => {
    // Constant-time compare: the token is a secret, and a timing side channel here would be
    // a way to guess it without ever seeing it.
    const presented = String(request.headers.authorization || '').replace(/^Bearer\s+/i, '');
    const expected = token;
    const ok = presented.length === expected.length
      && crypto.timingSafeEqual(Buffer.from(presented), Buffer.from(expected));
    if (!ok) return send(response, 401, { error: 'unauthorized' });

    if (request.method !== 'POST') return send(response, 405, { error: 'method_not_allowed' });

    let body;
    try { body = await readBody(request); }
    catch (error) { return send(response, 400, { error: String(error.message) }); }

    const action = String(body.action || '');
    if (!ACTIONS.has(action)) return send(response, 400, { error: 'unknown_action', action });
    const handler = handlers[action];
    if (typeof handler !== 'function') return send(response, 501, { error: 'action_unavailable', action });

    try {
      const result = await Promise.race([
        handler(body.params || {}),
        new Promise((_, reject) => setTimeout(() => reject(new Error('action_timeout')), timeoutMs)),
      ]);
      return send(response, 200, { ok: true, result });
    } catch (error) {
      return send(response, 500, { ok: false, error: String(error && error.message || error).slice(0, 300) });
    }
  };

  return {
    /** Start listening on a random loopback port. Returns the address the kernel should use. */
    async start() {
      if (server) return { url: `http://127.0.0.1:${port}`, token };
      server = http.createServer((request, response) => {
        handle(request, response).catch((error) => {
          try { send(response, 500, { error: String(error && error.message || error).slice(0, 200) }); } catch {}
        });
      });
      await new Promise((resolve, reject) => {
        server.once('error', reject);
        // Port 0: the OS picks a free one. Binding a fixed port would collide with whatever
        // else the machine is running, and the kernel only needs to be told where to look.
        server.listen(0, '127.0.0.1', resolve);
      });
      port = server.address().port;
      return { url: `http://127.0.0.1:${port}`, token };
    },

    /** The environment the kernel needs to reach this channel. */
    env() {
      if (!port) return {};
      return { BBA_KERNEL_BRIDGE_URL: `http://127.0.0.1:${port}`, BBA_KERNEL_BRIDGE_TOKEN: token };
    },

    async stop() {
      if (!server) return;
      const closing = server;
      server = null;
      port = null;
      await new Promise((resolve) => closing.close(() => resolve()));
    },

    get address() { return port ? `http://127.0.0.1:${port}` : null; },
    // The token, for the one caller that has to hand it to a process it did not start.
    // Everything else goes through env(); this exists so a plugin that lost the variable
    // can still be told where to look.
    token() { return token; },
  };
}

module.exports = { createKernelBridge, ACTIONS };
