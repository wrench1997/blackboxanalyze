'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const https = require('node:https');
const net = require('node:net');
const tls = require('node:tls');
const { TaskLocalProxy, canonicalLoopbackOrigin, stripHopByHopHeaders } = require('./task-local-proxy.cjs');
const { buildPassiveWebScope } = require('./authorized-web-scope.cjs');
const { generateLoopbackFixtureServerChain, generateLoopbackMitmCertificate } = require('./loopback-mitm-cert.cjs');

function listen(server) {
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      server.off('error', reject);
      resolve(server.address().port);
    });
  });
}

function closeServer(server) {
  return new Promise(resolve => {
    if (!server.listening) return resolve();
    server.close(() => resolve());
  });
}

function requestThroughProxy(proxy, target, { method = 'GET', headers = {}, body = null } = {}) {
  return new Promise((resolve, reject) => {
    const request = http.request({
      host: '127.0.0.1', port: proxy.getSnapshot().local_port, method, path: target, headers,
    }, response => {
      const chunks = [];
      response.on('data', chunk => chunks.push(chunk));
      response.on('end', () => resolve({
        status: response.statusCode,
        headers: response.headers,
        body: Buffer.concat(chunks).toString('utf8'),
      }));
    });
    request.once('error', reject);
    if (body !== null) request.write(body);
    request.end();
  });
}

test('authorized proxy rejects a persisted scope whose IPv6 pin aliases loopback', () => {
  const scopeContract = buildPassiveWebScope({
    targetUrl: 'http://app.example.com/',
    authorizationReference: 'SEC-PROXY-IPV6-LOOPBACK',
    dnsPins: ['93.184.216.34'],
  });
  scopeContract.dns_pins[scopeContract.base_origins[0]] = ['0:0:0:0:0:0:0:1'];
  assert.throws(() => new TaskLocalProxy(scopeContract.base_origins[0], { scopeContract }),
    /private_address_requires_acknowledgement/);
});

test('task proxy canonicalizes only exact, credential-free loopback origins', () => {
  assert.equal(canonicalLoopbackOrigin('http://127.0.0.1:19793').origin, 'http://127.0.0.1:19793');
  assert.throws(() => canonicalLoopbackOrigin('http://localhost:19793'), /task_proxy_origin_invalid/);
  assert.throws(() => canonicalLoopbackOrigin('http://127.0.0.1:19793/path'), /task_proxy_origin_invalid/);
  assert.throws(() => canonicalLoopbackOrigin('http://user:pass@127.0.0.1:19793'), /task_proxy_origin_invalid/);
  assert.throws(() => canonicalLoopbackOrigin('https://127.0.0.1'), /task_proxy_origin_invalid/);
});

test('HTTP forwarding is exact-origin, streams POST bodies, rewrites Host, and strips hop-by-hop headers', async t => {
  let received = null;
  const upstream = http.createServer((request, response) => {
    const chunks = [];
    request.on('data', chunk => chunks.push(chunk));
    request.on('end', () => {
      received = {
        method: request.method,
        url: request.url,
        host: request.headers.host,
        keep: request.headers['x-keep'],
        nominatedHopHeader: request.headers['x-private-hop'],
        body: Buffer.concat(chunks).toString('utf8'),
      };
      response.writeHead(201, { 'content-type': 'text/plain' });
      response.end('accepted');
    });
  });
  const upstreamPort = await listen(upstream);
  const proxy = new TaskLocalProxy(`http://127.0.0.1:${upstreamPort}`, { unscopedFixture: true });
  await proxy.start();
  t.after(async () => { await proxy.close(); await closeServer(upstream); });

  const result = await requestThroughProxy(proxy,
    `http://127.0.0.1:${upstreamPort}/submit?mode=bounded`, {
      method: 'POST',
      headers: {
        host: 'attacker.invalid',
        'content-type': 'text/plain',
        'content-length': '11',
        'x-keep': 'preserved',
        connection: 'x-private-hop',
        'x-private-hop': 'must-not-forward',
      },
      body: 'hello world',
    });

  assert.equal(result.status, 201);
  assert.equal(result.body, 'accepted');
  assert.deepEqual(received, {
    method: 'POST',
    url: '/submit?mode=bounded',
    host: `127.0.0.1:${upstreamPort}`,
    keep: 'preserved',
    nominatedHopHeader: undefined,
    body: 'hello world',
  });
  const snapshot = proxy.getSnapshot();
  assert.equal(snapshot.state, 'ready');
  assert.equal(snapshot.forwarded_requests, 1);
  assert.equal(snapshot.rejected_requests, 0);
  assert.equal(JSON.stringify(snapshot).includes('/submit'), false);
  assert.deepEqual(proxy.electronProxyConfig(), {
    mode: 'fixed_servers',
    proxyRules: `http=127.0.0.1:${snapshot.local_port};https=127.0.0.1:${snapshot.local_port}`,
    proxyBypassRules: '<-loopback>',
  });
});

test('off-origin HTTP and CONNECT requests fail closed without reaching a second listener', async t => {
  let offOriginRequests = 0;
  const allowed = http.createServer((_request, response) => response.end('allowed'));
  const denied = http.createServer((_request, response) => { offOriginRequests++; response.end('denied'); });
  const allowedPort = await listen(allowed);
  const deniedPort = await listen(denied);
  const proxy = new TaskLocalProxy(`http://127.0.0.1:${allowedPort}`, { unscopedFixture: true });
  await proxy.start();
  t.after(async () => { await proxy.close(); await closeServer(allowed); await closeServer(denied); });

  const result = await requestThroughProxy(proxy, `http://127.0.0.1:${deniedPort}/not-allowed`);
  assert.equal(result.status, 403);
  assert.equal(offOriginRequests, 0);
  assert.equal(proxy.getSnapshot().rejected_requests, 1);
  assert.equal(proxy.getSnapshot().connect_scope_rejections, 0);

  const raw = net.connect(proxy.getSnapshot().local_port, '127.0.0.1');
  const tunnelResult = new Promise((resolve, reject) => {
    let data = '';
    raw.once('error', reject);
    raw.on('data', chunk => {
      data += chunk.toString('latin1');
      if (data.includes('\r\n\r\n')) resolve(data);
    });
  });
  raw.write(`CONNECT 127.0.0.1:${deniedPort} HTTP/1.1\r\nHost: 127.0.0.1:${deniedPort}\r\n\r\n`);
  const connectResponse = await tunnelResult;
  assert.match(connectResponse, /^HTTP\/1\.1 403 Forbidden\r\n/);
  assert.equal(offOriginRequests, 0);
  const snapshot = proxy.getSnapshot();
  assert.equal(snapshot.rejected_requests, 2);
  assert.equal(snapshot.connect_scope_rejections, 1);
  assert.equal(snapshot.connect_readiness_rejections, 0);
});

test('authorized hostname proxy pins upstream to the attested IP and stays passive', async t => {
  const observed = [];
  const upstream = http.createServer((request, response) => {
    observed.push({ method: request.method, host: request.headers.host, path: request.url });
    if(request.url==='/redirect'){
      response.writeHead(302,{location:'http://attacker.invalid/outside'});
      response.end();return;
    }
    response.end('pinned-fixture');
  });
  const upstreamPort = await listen(upstream);
  const origin = `http://fixture.test:${upstreamPort}`;
  const scopeContract = buildPassiveWebScope({
    targetUrl: `${origin}/`, authorizationReference: 'LAB-REMOTE-1',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true,
  });
  const proxy = new TaskLocalProxy(origin, { scopeContract });
  await proxy.start();
  t.after(async () => { await proxy.close(); await closeServer(upstream); });

  const allowed = await requestThroughProxy(proxy, `${origin}/read-only`);
  assert.equal(allowed.status, 200);
  assert.equal(allowed.body, 'pinned-fixture');
  assert.deepEqual(observed[0], { method: 'GET', host: `fixture.test:${upstreamPort}`, path: '/read-only' });

  const post = await requestThroughProxy(proxy, `${origin}/submit`, { method: 'POST', body: 'blocked' });
  assert.equal(post.status, 403);
  const offOrigin = await requestThroughProxy(proxy, `http://127.0.0.1:${upstreamPort}/escape`);
  assert.equal(offOrigin.status, 403);
  const redirect = await requestThroughProxy(proxy, `${origin}/redirect`);
  assert.equal(redirect.status, 403);
  assert.equal(observed.length, 2);
  assert.equal(proxy.getSnapshot().forwarded_requests, 2);
  assert.equal(proxy.getSnapshot().scope_rejections, 1);
  assert.equal(proxy.getSnapshot().scope_redirect_rejections, 1);
  assert.equal(proxy.getSnapshot().scope_requests_remaining, 198);
});

test('authorized proxy blocks encoded and normalized aliases of excluded paths before contact', async t => {
  const observed = [];
  const upstream = http.createServer((request, response) => {
    observed.push(request.url);
    response.end('must not reach excluded route');
  });
  const upstreamPort = await listen(upstream);
  const origin = `http://fixture.test:${upstreamPort}`;
  const scopeContract = buildPassiveWebScope({
    targetUrl: `${origin}/`, authorizationReference: 'LAB-EXCLUDED-PATH-1',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true,
  });
  scopeContract.excluded_path_prefixes = ['/admin/destructive/'];
  const proxy = new TaskLocalProxy(origin, { scopeContract });
  await proxy.start();
  t.after(async () => { await proxy.close(); await closeServer(upstream); });

  for (const path of [
    '/admin/destructive/run',
    '/admin%2Fdestructive/run',
    '/%2Fadmin/destructive/run',
    '/%61dmin/destructive/run',
    '/%2561dmin/destructive/run',
    '/admin%2f..%2fdestructive/run',
    '/public%2f..%2fadmin%2fdestructive/run',
    '/admin;session=opaque/destructive/run',
    '/public/%ZZ',
    '/admin%00/destructive/run',
  ]) {
    const result = await requestThroughProxy(proxy, `${origin}${path}`);
    assert.equal(result.status, 403, `${path} must remain outside the passive scope`);
  }
  assert.deepEqual(observed, []);
  assert.equal(proxy.getSnapshot().scope_rejections, 10);
  assert.equal(proxy.getSnapshot().forwarded_requests, 0);
});

test('authorized hostname proxy rejects credential-like query aliases before upstream contact', async t => {
  const observed = [];
  const upstream = http.createServer((request, response) => {
    observed.push(request.url);
    response.end('should not receive credential query');
  });
  const upstreamPort = await listen(upstream);
  const origin = `http://fixture.test:${upstreamPort}`;
  const scopeContract = buildPassiveWebScope({
    targetUrl: `${origin}/`, authorizationReference: 'LAB-SENSITIVE-QUERY-1',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true,
  });
  const proxy = new TaskLocalProxy(origin, { scopeContract });
  await proxy.start();
  t.after(async () => { await proxy.close(); await closeServer(upstream); });

  for (const name of [
    'refresh-token', 'auth_token', 'client-secret', 'session_id', 'X-Amz-Signature',
    't.o.k.e.n', 'to\u0000ken',
  ]) {
    const result = await requestThroughProxy(proxy, `${origin}/read?${encodeURIComponent(name)}=opaque`);
    assert.equal(result.status, 403, `${name} must be rejected`);
  }
  assert.deepEqual(observed, []);
  assert.equal(proxy.getSnapshot().scope_rejections, 7);
  assert.equal(proxy.getSnapshot().forwarded_requests, 0);
});

test('authorized proxy keeps a request slot occupied until the response body completes', async t => {
  let releaseSlowResponse;
  let upstreamRequests = 0;
  const upstream = http.createServer((request, response) => {
    upstreamRequests++;
    if (request.url === '/slow') {
      response.writeHead(200, { 'content-type': 'text/plain' });
      response.write('partial');
      releaseSlowResponse = () => response.end('done');
      return;
    }
    response.end('complete');
  });
  const upstreamPort = await listen(upstream);
  const origin = `http://fixture.test:${upstreamPort}`;
  const scopeContract = buildPassiveWebScope({
    targetUrl: `${origin}/`, authorizationReference: 'LAB-CONCURRENCY-1',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true,
  });
  scopeContract.max_concurrency = 1;
  const proxy = new TaskLocalProxy(origin, { scopeContract });
  await proxy.start();
  t.after(async () => { await proxy.close(); await closeServer(upstream); });

  let completeSlow;
  const slowResponse = new Promise((resolve, reject) => {
    const request = http.get({
      host: '127.0.0.1', port: proxy.getSnapshot().local_port,
      path: `${origin}/slow`,
    }, response => {
      response.once('data', () => resolve());
      response.once('end', () => completeSlow());
      response.once('error', reject);
    });
    request.once('error', reject);
  });
  const slowEnded = new Promise(resolve => { completeSlow = resolve; });
  await slowResponse;
  assert.equal((await requestThroughProxy(proxy, `${origin}/second`)).status, 403);
  assert.equal(upstreamRequests, 1);

  releaseSlowResponse();
  await slowEnded;
  assert.equal((await requestThroughProxy(proxy, `${origin}/third`)).status, 200);
  assert.equal(upstreamRequests, 2);
});

test('truncated upstream aborts the client and releases the authorized request slot', async t => {
  const upstream = http.createServer((request, response) => {
    if (request.url === '/truncated') {
      response.writeHead(200, { 'content-length': '100' }); response.write('partial');
      setTimeout(() => response.destroy(), 20); return;
    }
    response.end('complete');
  });
  const port = await listen(upstream), origin = `http://fixture.test:${port}`;
  const scopeContract = buildPassiveWebScope({ targetUrl: `${origin}/`, authorizationReference: 'LAB-ABORT-1',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true });
  scopeContract.max_concurrency = 1;
  const proxy = new TaskLocalProxy(origin, { scopeContract }); await proxy.start();
  t.after(async () => { await proxy.close(); await closeServer(upstream); });
  const interrupted = await new Promise(resolve => {
    const req = http.get({ host: '127.0.0.1', port: proxy.getSnapshot().local_port, path: `${origin}/truncated` }, response => {
      response.resume(); response.once('end', () => resolve(false)); response.once('aborted', () => resolve(true)); response.once('error', () => resolve(true));
    });
    req.once('error', () => resolve(true));
  });
  assert.equal(interrupted, true);
  assert.equal((await requestThroughProxy(proxy, `${origin}/next`)).status, 200);
});

test('durable scope budget is consumed before forwarding and survives proxy replacement', async t => {
  let backendUsed = 0;
  let upstreamRequests = 0;
  let receiptCalls = 0;
  const upstream = http.createServer((_request, response) => {
    upstreamRequests++;
    response.end('read-only');
  });
  const upstreamPort = await listen(upstream);
  const origin = `http://fixture.test:${upstreamPort}`;
  const scopeContract = buildPassiveWebScope({
    targetUrl: `${origin}/`, authorizationReference: 'LAB-DURABLE-BUDGET-1',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true,
  });
  scopeContract.max_requests = 1;
  const consume = async requestId => {
    receiptCalls++;
    if (backendUsed >= scopeContract.max_requests) throw new Error('scope_request_budget_exhausted');
    backendUsed++;
    return {
      scope_id: scopeContract.scope_id,
      request_id: requestId,
      scope_requests_used: backendUsed,
      scope_requests_remaining: scopeContract.max_requests - backendUsed,
      duplicate: false,
    };
  };
  const first = new TaskLocalProxy(origin, { scopeContract, consumeScopeRequest: consume });
  await first.start();
  t.after(async () => { await first.close(); await closeServer(upstream); });

  assert.equal((await requestThroughProxy(first, `${origin}/first`)).status, 200);
  assert.equal(first.getSnapshot().scope_requests_remaining, 0);
  await first.close();

  const resumed = new TaskLocalProxy(origin, {
    scopeContract,
    scopeRequestsUsed: backendUsed,
    consumeScopeRequest: consume,
  });
  await resumed.start();
  t.after(() => resumed.close());
  assert.equal((await requestThroughProxy(resumed, `${origin}/after-restart`)).status, 403);
  assert.equal(receiptCalls, 1);
  assert.equal(upstreamRequests, 1);
});

test('a failed durable budget receipt blocks the request before target contact', async t => {
  let upstreamRequests = 0;
  const upstream = http.createServer((_request, response) => {
    upstreamRequests++;
    response.end('must-not-reach');
  });
  const upstreamPort = await listen(upstream);
  const origin = `http://fixture.test:${upstreamPort}`;
  const scopeContract = buildPassiveWebScope({
    targetUrl: `${origin}/`, authorizationReference: 'LAB-BUDGET-FAIL-CLOSED-1',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true,
  });
  const proxy = new TaskLocalProxy(origin, {
    scopeContract,
    consumeScopeRequest: async () => { throw new Error('task API unavailable'); },
  });
  await proxy.start();
  t.after(async () => { await proxy.close(); await closeServer(upstream); });

  assert.equal((await requestThroughProxy(proxy, `${origin}/blocked`)).status, 403);
  assert.equal(upstreamRequests, 0);
  assert.equal(proxy.getSnapshot().scope_budget_service_errors, 1);
  assert.equal(proxy.getSnapshot().scope_requests_remaining, scopeContract.max_requests);
});

test('a duplicate budget receipt never authorizes a new request', async t => {
  let upstreamRequests = 0;
  const upstream = http.createServer((_request, response) => { upstreamRequests++; response.end('unexpected'); });
  const port = await listen(upstream), origin = `http://fixture.test:${port}`;
  const scopeContract = buildPassiveWebScope({ targetUrl: `${origin}/`, authorizationReference: 'LAB-DUPLICATE-RECEIPT',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true });
  const proxy = new TaskLocalProxy(origin, { scopeContract, consumeScopeRequest: async requestId => ({
    scope_id: scopeContract.scope_id, request_id: requestId, scope_requests_used: 1,
    scope_requests_remaining: scopeContract.max_requests - 1, duplicate: true,
  }) });
  await proxy.start();
  t.after(async () => { await proxy.close(); await closeServer(upstream); });
  assert.equal((await requestThroughProxy(proxy, `${origin}/blocked`)).status, 403);
  assert.equal(upstreamRequests, 0);
  assert.equal(proxy.getSnapshot().scope_budget_service_errors, 1);
});

test('HTTPS CONNECT decrypts the pinned loopback origin and forwards through validated upstream TLS', async t => {
  const upstreamCertificate = await generateLoopbackFixtureServerChain();
  let observed = null;
  const upstream = https.createServer({ key: upstreamCertificate.keyPem, cert: upstreamCertificate.certPem }, (request, response) => {
    const chunks = [];
    request.on('data', chunk => chunks.push(chunk));
    request.on('end', () => {
      observed = {
        method: request.method,
        url: request.url,
        host: request.headers.host,
        body: Buffer.concat(chunks).toString('utf8'),
      };
      const body = 'accepted-over-tls';
      response.writeHead(202, { 'content-type': 'text/plain', 'content-length': Buffer.byteLength(body) });
      response.end(body);
    });
  });
  const targetPort = await listen(upstream);
  const proxy = new TaskLocalProxy(`https://127.0.0.1:${targetPort}`, {
    upstreamTrustedCa: upstreamCertificate.caPem,
    unscopedFixture: true,
  });
  await proxy.start();
  t.after(async () => { await proxy.close(); await closeServer(upstream); });

  const client = net.connect(proxy.getSnapshot().local_port, '127.0.0.1');
  const connectResponse = await new Promise((resolve, reject) => {
    let buffer = Buffer.alloc(0);
    const onData = chunk => {
      buffer = Buffer.concat([buffer, chunk]);
      const boundary = buffer.indexOf('\r\n\r\n');
      if (boundary < 0) return;
      client.off('data', onData);
      resolve(buffer.subarray(0, boundary).toString('latin1'));
    };
    client.once('error', reject);
    client.on('data', onData);
    client.write(`CONNECT 127.0.0.1:${targetPort} HTTP/1.1\r\nHost: 127.0.0.1:${targetPort}\r\n\r\n`);
  });
  assert.match(connectResponse, /^HTTP\/1\.1 200 Connection Established\r\n/);

  const secure = tls.connect({
    socket: client,
    host: '127.0.0.1',
    ca: proxy.mitmCertificate.certPem,
    ALPNProtocols: ['http/1.1'],
  });
  await new Promise((resolve, reject) => {
    secure.once('secureConnect', resolve);
    secure.once('error', reject);
  });

  const response = await new Promise((resolve, reject) => {
    let buffer = Buffer.alloc(0);
    const onData = chunk => {
      buffer = Buffer.concat([buffer, chunk]);
      const boundary = buffer.indexOf('\r\n\r\n');
      if (boundary < 0) return;
      const headers = buffer.subarray(0, boundary).toString('latin1');
      const length = Number(/\r\ncontent-length:\s*(\d+)/i.exec(headers)?.[1]);
      if (!Number.isInteger(length) || buffer.length < boundary + 4 + length) return;
      secure.off('data', onData);
      resolve({ headers, body: buffer.subarray(boundary + 4, boundary + 4 + length).toString('utf8') });
    };
    secure.once('error', reject);
    secure.on('data', onData);
    const body = 'hello';
    secure.write(`POST /secure?mode=bounded HTTP/1.1\r\nHost: 127.0.0.1:${targetPort}\r\nContent-Type: text/plain\r\nContent-Length: ${body.length}\r\nConnection: close\r\n\r\n${body}`);
  });

  assert.match(response.headers, /^HTTP\/1\.1 202 /);
  assert.equal(response.body, 'accepted-over-tls');
  assert.deepEqual(observed, {
    method: 'POST',
    url: '/secure?mode=bounded',
    host: `127.0.0.1:${targetPort}`,
    body: 'hello',
  });
  const snapshot = proxy.getSnapshot();
  assert.equal(snapshot.https_tunnels_opened, 1);
  assert.equal(snapshot.https_decrypted_requests, 1);
  assert.equal(snapshot.forwarded_requests, 1);
  assert.equal(snapshot.upstream_errors, 0);
  assert.equal(snapshot.transport_mode, 'https_connect_mitm');
  assert.equal(snapshot.tls_trust_configured, true);
  assert.equal(JSON.stringify(snapshot).includes('/secure'), false);
  secure.destroy();
});

test('authorized HTTPS hostname is certificate-checked and forwarded only to its pinned address', async t => {
  const upstreamCertificate = await generateLoopbackFixtureServerChain({ hostname: 'fixture.test' });
  let observed = null;
  const upstream = https.createServer({ key: upstreamCertificate.keyPem, cert: upstreamCertificate.certPem }, (request, response) => {
    observed = { method: request.method, url: request.url, host: request.headers.host };
    response.end('hostname-tls-ok');
  });
  const targetPort = await listen(upstream);
  const origin = `https://fixture.test:${targetPort}`;
  const scopeContract = buildPassiveWebScope({
    targetUrl: `${origin}/`, authorizationReference: 'LAB-HTTPS-1',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true,
  });
  const proxy = new TaskLocalProxy(origin, {
    scopeContract,
    upstreamTrustedCa: upstreamCertificate.caPem,
  });
  await proxy.start();
  t.after(async () => { await proxy.close(); await closeServer(upstream); });

  const client = net.connect(proxy.getSnapshot().local_port, '127.0.0.1');
  const connectResponse = await new Promise((resolve, reject) => {
    let buffer = Buffer.alloc(0);
    const onData = chunk => {
      buffer = Buffer.concat([buffer, chunk]);
      const boundary = buffer.indexOf('\r\n\r\n');
      if (boundary < 0) return;
      client.off('data', onData);
      resolve(buffer.subarray(0, boundary).toString('latin1'));
    };
    client.once('error', reject);
    client.on('data', onData);
    client.write(`CONNECT fixture.test:${targetPort} HTTP/1.1\r\nHost: fixture.test:${targetPort}\r\n\r\n`);
  });
  assert.match(connectResponse, /^HTTP\/1\.1 200 Connection Established\r\n/);

  const secure = tls.connect({
    socket: client,
    host: 'fixture.test',
    servername: 'fixture.test',
    ca: proxy.mitmCertificate.certPem,
    ALPNProtocols: ['http/1.1'],
  });
  await new Promise((resolve, reject) => {
    secure.once('secureConnect', resolve);
    secure.once('error', reject);
  });
  const response = await new Promise((resolve, reject) => {
    const chunks = [];
    secure.once('error', reject);
    secure.on('data', chunk => chunks.push(chunk));
    secure.once('end', () => resolve(Buffer.concat(chunks).toString('latin1')));
    secure.write(`GET /passive HTTP/1.1\r\nHost: fixture.test:${targetPort}\r\nConnection: close\r\n\r\n`);
  });
  assert.match(response, /^HTTP\/1\.1 200 /);
  assert.match(response, /hostname-tls-ok$/);
  assert.deepEqual(observed, { method: 'GET', url: '/passive', host: `fixture.test:${targetPort}` });
  assert.equal(proxy.getSnapshot().scope_mode, 'production_passive');
  assert.equal(proxy.getSnapshot().forwarded_requests, 1);
});

test('HTTPS scope rejects excluded paths and sensitive queries before target contact', async t => {
  const certificate = await generateLoopbackFixtureServerChain({ hostname: 'fixture.test' });
  const observed = [];
  const upstream = https.createServer({ key: certificate.keyPem, cert: certificate.certPem }, (req, res) => { observed.push(req.url); res.end('ok'); });
  const port = await listen(upstream), origin = `https://fixture.test:${port}`;
  const scopeContract = buildPassiveWebScope({ targetUrl: `${origin}/`, authorizationReference: 'LAB-HTTPS-SCOPE', dnsPins: ['127.0.0.1'], allowPrivateNetwork: true });
  scopeContract.excluded_path_prefixes = ['/private'];
  let reservations = 0;
  const proxy = new TaskLocalProxy(origin, { scopeContract, upstreamTrustedCa: certificate.caPem,
    consumeScopeRequest: async requestId => ({ scope_id: scopeContract.scope_id, request_id: requestId,
      scope_requests_used: ++reservations, scope_requests_remaining: scopeContract.max_requests - reservations, duplicate: false }) });
  await proxy.start();
  t.after(async () => { await proxy.close(); await closeServer(upstream); });
  async function through(path) {
    const client = net.connect(proxy.getSnapshot().local_port, '127.0.0.1');
    const response = await new Promise((resolve, reject) => {
      let data = ''; client.once('error', reject);
      client.on('data', function onData(chunk) { data += chunk.toString('latin1'); if (data.includes('\r\n\r\n')) { client.off('data', onData); resolve(data); } });
      client.write(`CONNECT fixture.test:${port} HTTP/1.1\r\nHost: fixture.test:${port}\r\n\r\n`);
    });
    assert.match(response, /^HTTP\/1\.1 200 /);
    const secure = tls.connect({ socket: client, servername: 'fixture.test', ca: proxy.mitmCertificate.certPem, ALPNProtocols: ['http/1.1'] });
    await new Promise((resolve, reject) => { secure.once('secureConnect', resolve); secure.once('error', reject); });
    return await new Promise((resolve, reject) => {
      const chunks = []; secure.once('error', reject); secure.on('data', chunk => chunks.push(chunk));
      secure.once('end', () => resolve(Buffer.concat(chunks).toString('latin1')));
      secure.write(`GET ${path} HTTP/1.1\r\nHost: fixture.test:${port}\r\nConnection: close\r\n\r\n`);
    });
  }
  assert.match(await through('/private/blocked'), /^HTTP\/1\.1 403 /);
  assert.match(await through('/%70rivate/blocked'), /^HTTP\/1\.1 403 /);
  assert.match(await through('/ok?token=fixture'), /^HTTP\/1\.1 403 /);
  assert.deepEqual(observed, []); assert.equal(reservations, 0);
  assert.match(await through('/ok'), /^HTTP\/1\.1 200 /);
  assert.deepEqual(observed, ['/ok']); assert.equal(reservations, 1);
});

test('connection-token headers are removed case-insensitively', () => {
  assert.deepEqual(stripHopByHopHeaders({
    Connection: 'X-Remove, keep-alive',
    'X-Remove': 'secret',
    'X-Stay': 'ok',
    'Proxy-Authorization': 'secret',
  }), { 'X-Stay': 'ok' });
});
