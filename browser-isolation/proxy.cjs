'use strict';
// Allowlist HTTP proxy inside the internal Docker network. The browser can
// reach only this proxy and the target; the proxy refuses every other origin.
const http = require('node:http');
const net = require('node:net');
const { Transform } = require('node:stream');

const port = Number(process.env.PORT || 3128);
const targetHost = process.env.TARGET_HOST || 'bba-target';
const targetPort = Number(process.env.TARGET_PORT || 8080);
const targetScheme = process.env.TARGET_SCHEME || 'http';
if (!['http', 'https'].includes(targetScheme)) throw new Error('proxy_target_scheme_invalid');
const budgetSocket = process.env.BBA_EXPERIMENTAL_BUDGET_SOCKET;
const policy = process.env.BBA_EXPERIMENTAL_HTTP_SCOPE
  ? require('./scoped-http-policy.cjs').createScopedHttpPolicy(JSON.parse(process.env.BBA_EXPERIMENTAL_HTTP_SCOPE), `http://${targetHost}:${targetPort}`,
    { consumeScopeRequest: budgetSocket ? require('./scope-budget-socket.cjs').createBudgetSocketClient(budgetSocket) : null })
  : null;
if (budgetSocket && !policy) throw new Error('container_scope_required');
if (policy && targetScheme !== 'http') throw new Error('container_scope_https_unavailable');
const timeoutMs = Number(process.env.BBA_EXPERIMENTAL_TIMEOUT_MS || 30000);
if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 100 || timeoutMs > 30000) throw new Error('container_scope_timeout_invalid');
let forwarded = 0;
let denied = 0;

function allowed(url) {
  return targetScheme === 'http' && url.hostname === targetHost && Number(url.port || 80) === targetPort &&
    url.protocol === 'http:' && !url.username && !url.password;
}

const server = http.createServer(async (request, response) => {
  if (request.url === '/__state') {
    response.writeHead(200, { 'content-type': 'application/json' });
    response.end(JSON.stringify({ forwarded, denied, ...(policy ? { scope: policy.snapshot() } : {}) }));
    return;
  }
  let url;
  try { url = new URL(request.url); } catch { denied += 1; response.writeHead(400); response.end(); return; }
  // An absolute proxy URL selects the connection, while Host can select a
  // different virtual host on that same connection. Require one matching Host
  // before forwarding; never trust Node's merged view of duplicate headers.
  const hosts = [];
  for (let i = 0; i < request.rawHeaders.length; i += 2)
    if (request.rawHeaders[i].toLowerCase() === 'host') hosts.push(request.rawHeaders[i + 1]);
  if (!allowed(url) || hosts.length !== 1 || hosts[0].toLowerCase() !== url.host.toLowerCase() ||
      (policy && !(await policy.begin(request, url)))) {
    denied += 1;
    response.writeHead(403, { 'content-type': 'application/json' });
    response.end(JSON.stringify({ error: 'proxy_origin_denied' }));
    return;
  }
  if (policy && (request.aborted || response.destroyed)) { policy.release(); return; }
  forwarded += 1;
  const headers = { ...request.headers };
  delete headers['proxy-authorization'];
  delete headers['proxy-connection'];
  if (policy) {
    const hop = new Set(['connection', 'keep-alive', 'proxy-authenticate', 'te', 'trailer', 'transfer-encoding', 'upgrade']);
    for (const value of String(headers.connection || '').split(',')) if (value.trim()) hop.add(value.trim().toLowerCase());
    for (const name of hop) delete headers[name];
  }
  const upstream = http.request({
    host: policy?.pin || targetHost, port: targetPort, method: request.method,
    path: url.pathname + url.search, headers,
  }, upstreamResponse => {
    upstreamResponse.on('aborted', () => response.destroy());
    upstreamResponse.on('error', () => response.destroy());
    if (policy && upstreamResponse.statusCode >= 300 && upstreamResponse.statusCode < 400 &&
        upstreamResponse.statusCode !== 304 && upstreamResponse.headers.location &&
        !policy.redirect(upstreamResponse.headers.location, url)) {
      denied++; upstreamResponse.destroy(); response.writeHead(403); response.end(); return;
    }
    response.writeHead(upstreamResponse.statusCode || 502, upstreamResponse.headers);
    if (!policy) { upstreamResponse.pipe(response); return; }
    let bytes = 0;
    const limiter = new Transform({ transform(chunk, _encoding, callback) {
      bytes += chunk.length;
      callback(bytes > policy.responseLimit ? Error('container_scope_response_limit') : null, chunk);
    } });
    limiter.on('error', () => { upstreamResponse.destroy(); response.destroy(); });
    upstreamResponse.pipe(limiter).pipe(response);
  });
  if (policy) {
    let released = false;
    const deadline = setTimeout(() => { upstream.destroy(); response.destroy(); }, timeoutMs);
    const release = () => { if (!released) { released = true; clearTimeout(deadline); policy.release(); } };
    response.once('finish', release); response.once('close', release);
  }
  if (policy) { request.once('aborted', () => upstream.destroy()); response.once('close', () => { if (!response.writableEnded) upstream.destroy(); }); }
  upstream.on('error', () => { if (response.headersSent) response.destroy(); else { response.writeHead(502); response.end(); } });
  request.pipe(upstream);
});
server.on('connect', (request, socket, head) => {
  let host, port;
  try {
    const match = /^([^:]+):(\d+)$/.exec(request.url || '');
    if (!match) throw new Error('bad_connect_target');
    host = match[1]; port = Number(match[2]);
  } catch { denied += 1; socket.destroy(); return; }
  if (policy || targetScheme !== 'https' || host !== targetHost || port !== targetPort) {
    denied += 1;
    socket.destroy();
    return;
  }
  forwarded += 1;
  const upstream = net.connect(port, host, () => {
    socket.write('HTTP/1.1 200 Connection Established\r\n\r\n');
    if (head && head.length) upstream.write(head);
    upstream.pipe(socket);
    socket.pipe(upstream);
  });
  upstream.on('error', () => socket.destroy());
  socket.on('error', () => upstream.destroy());
});
server.listen(port, '0.0.0.0', () => console.log(JSON.stringify({ service: 'proxy', port: server.address().port, targetHost, targetPort })));

process.on('SIGTERM', () => { console.log(JSON.stringify({ service: 'proxy', forwarded, denied })); process.exit(0); });
