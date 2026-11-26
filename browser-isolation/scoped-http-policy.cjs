'use strict';
// Experimental HTTP-only container admission. It is not a complete task scope:
// budgets are process-local and HTTPS, durable accounting and depth are not
// implemented. The production browser gate must remain closed.
const { validatePassiveWebScope, canonicalOrigin } = require('../desktop/authorized-web-scope.cjs');
const { decideScopedRequest } = require('../desktop/scoped-request-decision.cjs');
const { randomUUID } = require('node:crypto');

function createScopedHttpPolicy(rawScope, targetOrigin, { consumeScopeRequest = null } = {}) {
  const scope = validatePassiveWebScope(rawScope);
  if (new URL(targetOrigin).protocol !== 'http:' || canonicalOrigin(targetOrigin) !== scope.base_origins[0])
    throw Error('container_scope_origin_invalid');
  let used = 0, active = 0, redirects = 0;
  if (consumeScopeRequest !== null && typeof consumeScopeRequest !== 'function') throw Error('container_scope_budget_callback_invalid');
  const pin = scope.dns_pins[scope.base_origins[0]][0];
  return {
    pin,
    responseLimit: scope.max_response_body_bytes,
    async begin(request, url) {
      if (canonicalOrigin(url.origin) !== scope.base_origins[0]) return false;
      // Same policy as the desktop execution point; only the accounting differs.
      const decision = decideScopedRequest({
        contract: scope,
        method: request.method,
        headers: request.headers,
        url,
        requestsSent: used,
        activeRequests: active,
      });
      if (!decision.allowed) return false;
      used++; active++;
      if (consumeScopeRequest) {
        const requestId = randomUUID();
        try {
          const receipt = await consumeScopeRequest(requestId);
          if (!receipt || receipt.scope_id !== scope.scope_id || receipt.request_id !== requestId ||
              !Number.isSafeInteger(receipt.scope_requests_used) || receipt.scope_requests_used < 1 ||
              receipt.scope_requests_used > scope.max_requests ||
              receipt.scope_requests_remaining !== scope.max_requests - receipt.scope_requests_used || receipt.duplicate !== false)
            throw Error('container_scope_budget_receipt_invalid');
          used = Math.max(used, receipt.scope_requests_used);
        } catch {
          active = Math.max(0, active - 1);
          return false;
        }
      }
      return true;
    },
    release() { active = Math.max(0, active - 1); },
    redirect(location, base) {
      let next;
      try { next = new URL(location, base); } catch { return false; }
      if (next.username || next.password || next.hash || next.protocol !== 'http:' ||
          canonicalOrigin(next.origin) !== scope.base_origins[0] || redirects >= scope.max_redirects) return false;
      // A redirect target must satisfy the same passive rules as a first request.
      const decision = decideScopedRequest({
        contract: scope,
        method: 'GET',
        headers: {},
        url: next,
        requestsSent: 0,
        activeRequests: 0,
      });
      if (!decision.allowed) return false;
      redirects++;
      return true;
    },
    snapshot() { return { used, active, redirects }; },
  };
}
module.exports = { createScopedHttpPolicy };
