'use strict';

const http = require('node:http');
const https = require('node:https');
const net = require('node:net');
const tls = require('node:tls');
const { randomUUID } = require('node:crypto');
const { Transform } = require('node:stream');
const { EventEmitter } = require('node:events');
const { generateLoopbackMitmCertificate } = require('./loopback-mitm-cert.cjs');
const { authorizedUrlInScope, canonicalOrigin,
  validatePassiveWebScope } = require('./authorized-web-scope.cjs');
const { decideScopedRequest } = require('./scoped-request-decision.cjs');

const HOP_BY_HOP = new Set([
  'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization',
  'proxy-connection', 'te', 'trailer', 'transfer-encoding', 'upgrade',
]);
const MAX_CONNECTIONS = 128;

function listenOnLoopback(server) {
  return new Promise((resolve, reject) => {
    const onError = error => { server.off('listening', onListening); reject(error); };
    const onListening = () => { server.off('error', onError); resolve(server.address()); };
    server.once('error', onError);
    server.once('listening', onListening);
    server.listen({ host: '127.0.0.1', port: 0, exclusive: true });
  });
}

function closeServer(server) {
  if (!server?.listening) return Promise.resolve();
  return new Promise(resolve => server.close(() => resolve()));
}

function canonicalLoopbackOrigin(value) {
  if (typeof value !== 'string' || value.length > 512) throw new Error('task_proxy_origin_invalid');
  let parsed;
  try { parsed = new URL(value); } catch { throw new Error('task_proxy_origin_invalid'); }
  if (!['http:', 'https:'].includes(parsed.protocol) || parsed.hostname !== '127.0.0.1' ||
      !parsed.port || parsed.username || parsed.password || parsed.pathname !== '/' ||
      parsed.search || parsed.hash || parsed.origin !== value) {
    throw new Error('task_proxy_origin_invalid');
  }
  return parsed;
}

function canonicalTaskOrigin(value, scopeContract = null) {
  if (scopeContract === null) return canonicalLoopbackOrigin(value);
  const contract = validatePassiveWebScope(scopeContract);
  if (typeof value !== 'string' || value.length > 512) throw new Error('task_proxy_origin_invalid');
  let parsed;
  try { parsed = new URL(value); } catch { throw new Error('task_proxy_origin_invalid'); }
  if (!['http:', 'https:'].includes(parsed.protocol) || parsed.username || parsed.password ||
      parsed.pathname !== '/' || parsed.search || parsed.hash ||
      canonicalOrigin(parsed.origin) !== contract.base_origins[0])
    throw new Error('task_proxy_origin_invalid');
  return parsed;
}

function stripHopByHopHeaders(headers) {
  const names = new Set(HOP_BY_HOP);
  const connection = Object.entries(headers).find(([name]) => name.toLowerCase() === 'connection')?.[1];
  const connectionValue = Array.isArray(connection) ? connection.join(',') : String(connection || '');
  for (const token of connectionValue.split(',')) {
    const name = token.trim().toLowerCase();
    if (/^[a-z0-9!#$%&'*+.^_`|~-]{1,128}$/.test(name)) names.add(name);
  }
  const result = {};
  for (const [name, value] of Object.entries(headers)) {
    if (names.has(name.toLowerCase()) || value === undefined) continue;
    result[name] = value;
  }
  return result;
}

function responseAndClose(socket, status, phrase) {
  if (!socket || socket.destroyed) return;
  const body = Buffer.from(`${phrase}\n`, 'utf8');
  socket.end(`HTTP/1.1 ${status} ${phrase}\r\nConnection: close\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: ${body.length}\r\n\r\n${body}`);
}

function endHttpError(response, status, phrase) {
  if (!response || response.destroyed || response.headersSent) return;
  const body = Buffer.from(`${phrase}\n`, 'utf8');
  response.writeHead(status, {
    connection: 'close',
    'content-type': 'text/plain; charset=utf-8',
    'content-length': body.length,
  });
  response.end(body);
}

function safeTransportErrorCode(error) {
  return typeof error?.code === 'string' && /^[A-Z0-9_]{1,64}$/.test(error.code)
    ? error.code : 'UNKNOWN';
}

/**
 * Is `host` the same site as `base`?
 *
 * A real page loads its JavaScript, CSS and images from sibling subdomains:
 * `www.zhihu.com` serves the document, `static.zhihu.com` the bundles, `pic2.zhimg.com`
 * the images. A proxy that only admits the exact base origin blocks every one of them,
 * and the page renders as bare server HTML with no scripts, no styles and no images --
 * which reads as "the site did not load" when the document itself loaded fine.
 *
 * Measured on zhihu's sign-in page: 30 of 30 subresources failed, all on
 * `static.zhihu.com` / `pic2.zhimg.com` / `pic3.zhimg.com` / `unpkg.zhimg.com`.
 *
 * The rule is registrable-domain equality, not suffix matching: `evil-zhihu.com` must not
 * pass for `zhihu.com`. Two labels are compared, which covers `zhihu.com` and
 * `zhihu.com.cn`-style names without a public-suffix list.
 */
function sameSite(host, base) {
  const norm = value => String(value || '').trim().toLowerCase().replace(/^www\./, '');
  const a = norm(host), b = norm(base);
  if (!a || !b) return false;
  if (a === b) return true;
  const tail = value => value.split('.').slice(-2).join('.');
  if (tail(a) === tail(b)) return true;
  // A site may serve its assets from a *different* registrable domain. zhihu.com keeps
  // its images on zhimg.com; amazon uses media-amazon.com; many CDNs are separate
  // domains entirely. Registrable-domain equality cannot see that relationship, and
  // guessing from name similarity would be unsound.
  //
  // So the relationship is declared, not inferred: an operator who authorizes a site
  // lists the extra domains its pages load from. Empty by default, which keeps the
  // strict same-site behaviour for every task that does not opt in.
  const extra = Array.isArray(this?.assetHosts) ? this.assetHosts : [];
  return extra.some(entry => {
    const allowed = norm(entry);
    return allowed && (a === allowed || a.endsWith('.' + allowed));
  });
}

/**
 * Compare two `host[:port]` authorities, treating the scheme's default port as absent.
 *
 * `www.zhihu.com` and `www.zhihu.com:443` are the same authority over HTTPS. Chromium
 * emits both forms depending on how the request was initiated, so an exact string
 * compare rejects legitimate same-origin traffic.
 */
function sameAuthority(a, b) {
  const strip = value => {
    const text = String(value || '').trim().toLowerCase();
    if (!text) return '';
    const at = text.lastIndexOf(':');
    if (at === -1) return text;
    const port = text.slice(at + 1);
    if (port === '443' || port === '80') return text.slice(0, at);
    return text;
  };
  return strip(a) === strip(b) && strip(a) !== '';
}

class TaskLocalProxy extends EventEmitter {
  constructor(origin, { maxConnections = MAX_CONNECTIONS, upstreamTrustedCa = null,
    scopeContract = null, consumeScopeRequest = null, scopeRequestsUsed = 0,
    unscopedFixture = false } = {}) {
    super();
    // A proxy with no contract forwards every request unchecked. That mode is a
    // deliberate fixture escape hatch (audit_tasks_api.py:518-521 admits a task
    // without a contract only for a supported loopback fixture origin), so it
    // must be requested explicitly. Omitting the contract used to select it
    // silently, which meant a caller that forgot one got an unchecked proxy
    // instead of an error.
    if (scopeContract === null && unscopedFixture !== true)
      throw new Error('task_proxy_scope_decision_required');
    if (scopeContract !== null && unscopedFixture === true)
      throw new Error('task_proxy_scope_decision_conflict');
    const normalizedScope = scopeContract === null ? null : validatePassiveWebScope(scopeContract);
    const parsed = canonicalTaskOrigin(origin, normalizedScope);
    if (!Number.isInteger(maxConnections) || maxConnections < 1 || maxConnections > MAX_CONNECTIONS)
      throw new Error('task_proxy_connection_limit_invalid');
    if (consumeScopeRequest !== null && typeof consumeScopeRequest !== 'function')
      throw new Error('task_proxy_scope_budget_callback_invalid');
    if (!Number.isSafeInteger(scopeRequestsUsed) || scopeRequestsUsed < 0 ||
        (normalizedScope && scopeRequestsUsed > normalizedScope.max_requests))
      throw new Error('task_proxy_scope_budget_state_invalid');
    this.origin = parsed.origin;
    this.target = parsed;
    this.targetHostname = parsed.hostname.replace(/^\[|\]$/g, '');
    this.scopeContract = normalizedScope;
    // Extra domains this site serves assets from (images, bundles, fonts). Declared by
    // the task, never guessed. See sameSite().
    this.assetHosts = Array.isArray(normalizedScope?.asset_hosts)
      ? normalizedScope.asset_hosts : [];
    this.consumeScopeRequest = consumeScopeRequest;
    this.pinnedAddress = normalizedScope
      ? normalizedScope.dns_pins[normalizedScope.base_origins[0]][0] : null;
    this.scopeRequestsSent = scopeRequestsUsed;
    this.scopeActiveRequests = 0;
    this.scopeRedirects = 0;
    this.maxConnections = maxConnections;
    if (upstreamTrustedCa !== null && typeof upstreamTrustedCa !== 'string' && !Buffer.isBuffer(upstreamTrustedCa))
      throw new Error('task_proxy_upstream_ca_invalid');
    this.upstreamTrustedCa = upstreamTrustedCa;
    this.state = 'idle';
    this.server = http.createServer((request, response) => this._handleRequest(request, response));
    this.server.maxConnections = maxConnections;
    this.server.headersTimeout = 10_000;
    this.server.requestTimeout = 30_000;
    this.server.keepAliveTimeout = 5_000;
    this.secureServer = null;
    this.secureAddress = null;
    this.mitmCertificate = null;
    this.sockets = new Set();
    this.secureSockets = new Set();
    this.agent = this.target.protocol === 'https:'
      ? new https.Agent({ keepAlive: true, maxSockets: maxConnections, maxFreeSockets: 8,
        rejectUnauthorized: true, ...(upstreamTrustedCa ? { ca: upstreamTrustedCa } : {}) })
      : new http.Agent({ keepAlive: true, maxSockets: maxConnections, maxFreeSockets: 8 });
    this.address = null;
    // Revocation is a one-way latch. Once a task is cancelled the proxy must
    // stop forwarding, not wait for the caller to remember to close it: the
    // desktop 'stop' path does not close the proxy (desktop/main.cjs:3072-3090),
    // so without this latch a request that still reaches the proxy after Stop
    // was forwarded (measured upstream hits 1 -> 2 across a simulated stop).
    this.revoked = false;
    this.revokedReason = null;
    this.inFlightUpstreams = new Set();
    this.metrics = {
      request_count: 0,
      forwarded_requests: 0,
      rejected_requests: 0,
      upstream_errors: 0,
      connect_requests: 0,
      connect_scope_rejections: 0,
      connect_readiness_rejections: 0,
      https_tunnels_opened: 0,
      https_decrypted_requests: 0,
      unsupported_upgrades: 0,
      last_upstream_error_code: null,
      scope_rejections: 0,
      scope_redirect_rejections: 0,
      scope_budget_service_errors: 0,
      response_limit_rejections: 0,
      revoked_rejections: 0,
    };
    this.server.on('connection', socket => {
      this.sockets.add(socket);
      socket.once('close', () => this.sockets.delete(socket));
    });
    this.server.on('connect', (request, clientSocket, head) => this._handleConnect(request, clientSocket, head));
    this.server.on('upgrade', (_request, socket) => {
      this.metrics.unsupported_upgrades++;
      this._emitStats();
      responseAndClose(socket, 501, 'Not Implemented');
    });
    this.server.on('clientError', (_error, socket) => {
      this.metrics.rejected_requests++;
      this._emitStats();
      responseAndClose(socket, 400, 'Bad Request');
    });
  }

  async start() {
    if (this.state !== 'idle') throw new Error('task_proxy_already_started');
    try {
      if (this.target.protocol === 'https:') {
        this.mitmCertificate = await generateLoopbackMitmCertificate({ hostname: this.target.hostname });
        this.secureServer = https.createServer({
          key: this.mitmCertificate.keyPem,
          cert: this.mitmCertificate.certPem,
          minVersion: 'TLSv1.2',
          ALPNProtocols: ['http/1.1'],
          requestCert: false,
        }, (request, response) => {
          void this._handleSecureRequest(request, response).catch(() => {
            if (!response.headersSent) endHttpError(response, 502, 'Bad Gateway');
            else response.destroy();
          });
        });
        this.secureServer.maxConnections = this.maxConnections;
        this.secureServer.headersTimeout = 10_000;
        this.secureServer.requestTimeout = 30_000;
        this.secureServer.keepAliveTimeout = 5_000;
        this.secureServer.on('connection', socket => {
          this.secureSockets.add(socket);
          socket.once('close', () => this.secureSockets.delete(socket));
        });
        this.secureServer.on('clientError', (_error, socket) => {
          this.metrics.rejected_requests++;
          this._emitStats();
          responseAndClose(socket, 400, 'Bad Request');
        });
        this.secureAddress = await listenOnLoopback(this.secureServer);
        if (!this.secureAddress || typeof this.secureAddress === 'string' || this.secureAddress.address !== '127.0.0.1')
          throw new Error('task_proxy_tls_bind_failed');
      }
      this.address = await listenOnLoopback(this.server);
    } catch (error) {
      await this.close();
      throw error;
    }
    if (!this.address || typeof this.address === 'string' || this.address.address !== '127.0.0.1') {
      await this.close();
      throw new Error('task_proxy_loopback_bind_failed');
    }
    this.state = 'ready';
    this._emitStats();
    return this.getSnapshot();
  }

  electronProxyConfig() {
    if (this.state !== 'ready' || !this.address) throw new Error('task_proxy_not_ready');
    const endpoint = `127.0.0.1:${this.address.port}`;
    return {
      mode: 'fixed_servers',
      proxyRules: `http=${endpoint};https=${endpoint}`,
      // Chromium otherwise bypasses the proxy for loopback by default.
      proxyBypassRules: '<-loopback>',
    };
  }

  getSnapshot() {
    return {
      state: this.state,
      origin: this.origin,
      local_bind_host: '127.0.0.1',
      local_port: this.address?.port || null,
      transport_mode: this.target.protocol === 'https:' ? 'https_connect_mitm' : 'http_forward_only',
      active_connections: this.sockets.size,
      tls_trust_configured: this.target.protocol === 'https:' && Boolean(this.mitmCertificate?.fingerprint),
      scope_mode: this.scopeContract?.mode || 'unscoped_fixture',
      revoked: this.revoked,
      revoked_reason: this.revokedReason,
      scope_requests_remaining: this.scopeContract
        ? Math.max(0, this.scopeContract.max_requests - this.scopeRequestsSent) : null,
      pinned_address_count: this.scopeContract ? this.scopeContract.dns_pins[this.scopeContract.base_origins[0]].length : null,
      mitm_certificate_fingerprint: this.mitmCertificate?.fingerprint || null,
      mitm_certificate_not_after: this.mitmCertificate?.notAfter || null,
      ...this.metrics,
    };
  }

  getMitmTrustReceipt() {
    if (this.state !== 'ready' || this.target.protocol !== 'https:' || !this.mitmCertificate)
      throw new Error('task_proxy_mitm_not_ready');
    return {
      origin: this.origin,
      hostname: this.target.hostname,
      fingerprint: this.mitmCertificate.fingerprint,
      not_after: this.mitmCertificate.notAfter,
      trust_scope: 'task_session_exact_leaf',
    };
  }

  _emitStats() {
    this.emit('stats', this.getSnapshot());
  }

  // One-way. After this the proxy refuses every request and cuts the ones
  // already talking to upstream. Idempotent: the first reason is kept so the
  // refusal stays explainable.
  async revoke(reason) {
    if (typeof reason !== 'string' || !reason)
      throw new Error('task_proxy_revocation_reason_required');
    if (this.revoked) return;
    this.revoked = true;
    this.revokedReason = reason;
    for (const upstream of this.inFlightUpstreams) {
      try { upstream.destroy(); } catch {}
    }
    this.inFlightUpstreams.clear();
    this._emitStats();
  }

  async _beginScopedRequest(request, response, target) {
    if (this.revoked) {
      this.metrics.revoked_rejections++;
      this.metrics.last_scope_rejection_reason = `revoked:${this.revokedReason}`;
      this._emitStats();
      return false;
    }
    if (!this.scopeContract) return true;
    const decision = decideScopedRequest({
      contract: this.scopeContract,
      method: request.method,
      headers: request.headers,
      url: target,
      requestsSent: this.scopeRequestsSent,
      activeRequests: this.scopeActiveRequests,
    });
    if (!decision.allowed) {
      this.metrics.scope_rejections++;
      this.metrics.last_scope_rejection_reason = decision.reason;
      this._emitStats();
      return false;
    }
    this.scopeActiveRequests++;
    if (!this.consumeScopeRequest) {
      this.scopeRequestsSent++;
      return true;
    }
    try {
      const requestId = randomUUID();
      const receipt = await this.consumeScopeRequest(requestId);
      if (!receipt || receipt.scope_id !== this.scopeContract.scope_id ||
          receipt.request_id !== requestId || !Number.isSafeInteger(receipt.scope_requests_used) ||
          receipt.scope_requests_used < 1 || receipt.scope_requests_used > this.scopeContract.max_requests ||
          receipt.scope_requests_remaining !== this.scopeContract.max_requests - receipt.scope_requests_used ||
          receipt.duplicate !== false)
        throw new Error('authorized_web_scope_budget_receipt_invalid');
      this.scopeRequestsSent = Math.max(this.scopeRequestsSent, receipt.scope_requests_used);
      if (request.aborted || response.destroyed) {
        this.scopeActiveRequests = Math.max(0, this.scopeActiveRequests - 1);
        return false;
      }
      return true;
    } catch {
      this.scopeActiveRequests = Math.max(0, this.scopeActiveRequests - 1);
      this.metrics.scope_budget_service_errors++;
      this.metrics.scope_rejections++;
      this._emitStats();
      return false;
    }
  }

  _releaseScopedRequest(request) {
    if (!this.scopeContract || request.__bbaScopeReleased) return;
    request.__bbaScopeReleased = true;
    this.scopeActiveRequests = Math.max(0, this.scopeActiveRequests - 1);
  }

  _pipeUpstreamResponse(upstreamResponse, response, target) {
    const headers = stripHopByHopHeaders(upstreamResponse.headers);
    const status = upstreamResponse.statusCode || 502;
    if(this.scopeContract&&status>=300&&status<400&&status!==304&&headers.location){
      let redirectUrl='';
      try{redirectUrl=new URL(String(headers.location),target).href;}catch{}
      if(this.scopeRedirects>=this.scopeContract.max_redirects||
         !authorizedUrlInScope(redirectUrl,this.scopeContract)){
        this.metrics.scope_redirect_rejections++;
        this._emitStats();
        upstreamResponse.destroy();
        endHttpError(response,403,'Forbidden');
        return;
      }
      this.scopeRedirects++;
    }
    // A prematurely closed upstream must not leave the client hanging or
    // appear to have delivered a complete response, with or without scope.
    upstreamResponse.once('aborted', () => response.destroy());
    upstreamResponse.once('error', () => response.destroy());
    response.writeHead(status, headers);
    if (!this.scopeContract) {
      upstreamResponse.pipe(response);
      return;
    }
    let bytes = 0;
    const limiter = new Transform({
      transform: (chunk, _encoding, callback) => {
        bytes += chunk.length;
        if (bytes > this.scopeContract.max_response_body_bytes) {
          this.metrics.response_limit_rejections++;
          this._emitStats();
          callback(new Error('authorized_web_response_limit'));
          return;
        }
        callback(null, chunk);
      },
    });
    limiter.on('error', () => { upstreamResponse.destroy(); response.destroy(); });
    upstreamResponse.pipe(limiter).pipe(response);
  }

  _parseRequestTarget(request) {
    const raw = request.url;
    let target;
    try {
      if (typeof raw === 'string' && /^[a-z][a-z0-9+.-]*:\/\//i.test(raw)) {
        target = new URL(raw);
      } else if (typeof raw === 'string' && raw.startsWith('/') && !raw.startsWith('//')) {
        target = new URL(raw, this.origin);
      } else {
        return null;
      }
    } catch { return null; }
    if (target.origin !== this.origin || target.username || target.password || target.hash ||
        target.protocol !== this.target.protocol) return null;
    return target;
  }

  _handleRequest(request, response) {
    this.metrics.request_count++;
    const target = this._parseRequestTarget(request);
    if (this.target.protocol !== 'http:' || !target) {
      this.metrics.rejected_requests++;
      this._emitStats();
      endHttpError(response, 403, 'Forbidden');
      return;
    }
    void this._forwardHttpRequest(request, response, target).catch(() => {
      if (!response.headersSent) endHttpError(response, 502, 'Bad Gateway');
      else response.destroy();
    });
  }

  async _forwardHttpRequest(request, response, target) {
    if (!(await this._beginScopedRequest(request, response, target))) {
      this.metrics.rejected_requests++;
      this._emitStats();
      endHttpError(response, 403, 'Forbidden');
      return;
    }
    const headers = stripHopByHopHeaders(request.headers);
    headers.host = target.host;
    const upstream = http.request({
      protocol: target.protocol,
      hostname: this.pinnedAddress || target.hostname,
      port: target.port,
      method: request.method,
      path: `${target.pathname}${target.search}`,
      headers,
      agent: this.agent,
    }, upstreamResponse => {
      this.metrics.forwarded_requests++;
      this._emitStats();
      this._pipeUpstreamResponse(upstreamResponse, response, target);
    });
    upstream.once('close', () => this._releaseScopedRequest(upstream));
    this.inFlightUpstreams.add(upstream);
    upstream.once('close', () => this.inFlightUpstreams.delete(upstream));
    upstream.on('error', error => {
      this.metrics.upstream_errors++;
      this.metrics.last_upstream_error_code = safeTransportErrorCode(error);
      this._emitStats();
      if (!response.headersSent) endHttpError(response, 502, 'Bad Gateway');
      else response.destroy();
    });
    request.on('aborted', () => upstream.destroy());
    response.on('close', () => { if (!response.writableEnded) upstream.destroy(); });
    request.pipe(upstream);
  }

  _parseDecryptedTarget(request) {
    if (this.target.protocol !== 'https:' || typeof request?.url !== 'string' ||
        request.url.startsWith('//') || request.url.length > 4096) return null;
    let target;
    try {
      if (/^https:\/\//i.test(request.url)) target = new URL(request.url);
      else if (request.url.startsWith('/')) target = new URL(request.url, this.origin);
      else return null;
    } catch { return null; }
    if (process.env.BBA_PROXY_DEBUG === '1')
      console.error('[proxy] target.origin=%j this.origin=%j host=%j target.host=%j',
        target.origin, this.origin, request.headers.host, target.host);
    if (target.protocol !== 'https:' || target.username || target.password || target.hash)
      return null;
    // Same site, not same origin: the document comes from www.zhihu.com and its bundles
    // from static.zhihu.com. Rejecting the siblings left the page with no JS or CSS.
    if (!sameSite.call(this, target.hostname, this.target.hostname)) return null;
    // The Host header comparison must ignore the default port. Chromium sends
    // `Host: www.zhihu.com:443` on some requests and `Host: www.zhihu.com` on others --
    // both are the same authority, but a raw string compare rejected the first form with
    // 403. Measured: `fetch('https://www.zhihu.com/favicon.ico')` from inside the task
    // browser returned 403 for the site's own favicon, which is how this surfaced.
    if (!sameAuthority(request.headers.host, target.host)) return null;
    return target;
  }

  async _handleSecureRequest(request, response) {
    this.metrics.request_count++;
    const target = this._parseDecryptedTarget(request);
    if (!target) {
      this.metrics.rejected_requests++;
      this._emitStats();
      endHttpError(response, 403, 'Forbidden');
      return;
    }
    this.metrics.https_decrypted_requests++;
    if (!(await this._beginScopedRequest(request, response, target))) {
      this.metrics.rejected_requests++;
      this._emitStats();
      endHttpError(response, 403, 'Forbidden');
      return;
    }
    this._emitStats();
    const headers = stripHopByHopHeaders(request.headers);
    headers.host = target.host;
    // The pin belongs to the task's own origin. A sibling subdomain
    // (`static.zhihu.com` when the task is `www.zhihu.com`) has its own address, so
    // reusing the base pin would connect to the wrong host and the TLS handshake would
    // fail with a name mismatch. Only the base origin is pinned; siblings resolve
    // normally, which is the same trust the browser gives them.
    const isBaseOrigin = target.hostname === this.targetHostname;
    const upstreamHost = isBaseOrigin ? (this.pinnedAddress || this.targetHostname) : target.hostname;
    const upstream = https.request({
      hostname: upstreamHost,
      port: Number(target.port || 443),
      method: request.method,
      path: `${target.pathname}${target.search}`,
      headers,
      agent: this.agent,
      ...(net.isIP(target.hostname) ? {} : { servername: target.hostname }),
      checkServerIdentity: (_hostname, certificate) => tls.checkServerIdentity(target.hostname, certificate),
    }, upstreamResponse => {
      this.metrics.forwarded_requests++;
      this._emitStats();
      this._pipeUpstreamResponse(upstreamResponse, response, target);
    });
    upstream.once('close', () => this._releaseScopedRequest(upstream));
    this.inFlightUpstreams.add(upstream);
    upstream.once('close', () => this.inFlightUpstreams.delete(upstream));
    upstream.on('error', error => {
      this.metrics.upstream_errors++;
      this.metrics.last_upstream_error_code = safeTransportErrorCode(error);
      this._emitStats();
      if (!response.headersSent) endHttpError(response, 502, 'Bad Gateway');
      else response.destroy();
    });
    request.on('aborted', () => upstream.destroy());
    response.on('close', () => { if (!response.writableEnded) upstream.destroy(); });
    request.pipe(upstream);
  }

  _handleConnect(request, clientSocket, head) {
    this.metrics.connect_requests++;
    const expectedPort = Number(this.target.port || (this.target.protocol === 'https:' ? 443 : 80));
    const authorityHost = this.target.hostname.includes(':') ? `[${this.target.hostname}]` : this.target.hostname;
    const authority = `${authorityHost}:${expectedPort}`;
    const authorityInScope = this.target.protocol === 'https:' && request.url === authority;
    const tunnelReady = Boolean(this.secureAddress) && this.state === 'ready';
    if (!authorityInScope || !tunnelReady) {
      this.metrics.rejected_requests++;
      if (!authorityInScope) this.metrics.connect_scope_rejections++;
      else this.metrics.connect_readiness_rejections++;
      this._emitStats();
      responseAndClose(clientSocket, 403, 'Forbidden');
      return;
    }
    const upstream = net.connect({ host: '127.0.0.1', port: this.secureAddress.port });
    let connected = false;
    const fail = () => {
      this.metrics.upstream_errors++;
      this._emitStats();
      if (!connected) responseAndClose(clientSocket, 502, 'Bad Gateway');
      else clientSocket.destroy();
    };
    upstream.once('connect', () => {
      connected = true;
      this.metrics.https_tunnels_opened++;
      this._emitStats();
      clientSocket.write('HTTP/1.1 200 Connection Established\r\nProxy-Agent: BlackboxAnalyze\r\n\r\n');
      if (head.length) upstream.write(head);
      upstream.pipe(clientSocket);
      clientSocket.pipe(upstream);
    });
    upstream.once('error', fail);
    upstream.once('close', () => { if (!clientSocket.destroyed) clientSocket.destroy(); });
    clientSocket.once('error', () => upstream.destroy());
    clientSocket.once('close', () => upstream.destroy());
  }

  async close() {
    if (this.state === 'closed') return;
    this.state = 'closing';
    this._emitStats();
    for (const socket of this.sockets) socket.destroy();
    for (const socket of this.secureSockets) socket.destroy();
    this.agent.destroy();
    await Promise.all([closeServer(this.server), closeServer(this.secureServer)]);
    this.state = 'closed';
    this.address = null;
    this.secureAddress = null;
    this.secureServer = null;
    this.mitmCertificate = null;
    this._emitStats();
  }
}

module.exports = { TaskLocalProxy, canonicalLoopbackOrigin, canonicalTaskOrigin, stripHopByHopHeaders };
