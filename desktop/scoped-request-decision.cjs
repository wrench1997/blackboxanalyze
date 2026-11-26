'use strict';

// Single decision point for "may this request be forwarded under this scope
// contract?".
//
// Before this module existed the same policy was written twice:
//   desktop/task-local-proxy.cjs              _beginScopedRequest
//   browser-isolation/scoped-http-policy.cjs  createScopedHttpPolicy().begin
//
// Both sit on real request paths: the proxy is the desktop execution point
// (desktop/main.cjs:1679 -> attachTaskLocalProxySession -> TaskLocalProxy), and
// the policy is the container admission point. Two copies meant a one-sided
// edit could widen one lane while the other stayed correct, and nothing
// compared them.
//
// This function is pure: it reads the contract plus the request facts and
// returns a verdict. Callers keep their own accounting (durable budget
// receipts, active-request counters, metrics) because those legitimately differ
// between the two lanes.
//
// Origin is deliberately NOT decided here. Each caller already pins origin
// while parsing the request target (task-local-proxy.cjs _parseRequestTarget /
// _parseDecryptedTarget, scoped-http-policy.cjs begin), and folding it in would
// mean two origin checks with subtly different canonicalisation.

const { isSensitiveQueryName, scopePathIsExcluded } = require('./authorized-web-scope.cjs');

const PASSIVE_METHODS = new Set(['GET', 'HEAD', 'OPTIONS']);

function requestHasBody(headers) {
  if (!headers) return false;
  const length = headers['content-length'];
  return (length !== undefined && String(length) !== '0') ||
    headers['transfer-encoding'] !== undefined;
}

function decideScopedRequest({ contract, method, headers, url, requestsSent, activeRequests }) {
  if (!contract) throw new Error('scoped_request_decision_requires_contract');
  if (!url || typeof url.pathname !== 'string') throw new Error('scoped_request_decision_requires_url');
  if (!Number.isSafeInteger(requestsSent) || requestsSent < 0)
    throw new Error('scoped_request_decision_requires_budget_state');
  if (!Number.isSafeInteger(activeRequests) || activeRequests < 0)
    throw new Error('scoped_request_decision_requires_concurrency_state');

  const verb = String(method || '').toUpperCase();
  if (!PASSIVE_METHODS.has(verb)) return { allowed: false, reason: 'method_not_passive' };
  if (requestHasBody(headers)) return { allowed: false, reason: 'request_body_forbidden' };
  for (const [name] of new URLSearchParams(url.search)) {
    if (isSensitiveQueryName(name)) return { allowed: false, reason: 'sensitive_query_forbidden' };
  }
  if (scopePathIsExcluded(url.pathname || '/', contract.excluded_path_prefixes))
    return { allowed: false, reason: 'path_excluded_by_scope' };
  if (requestsSent >= contract.max_requests) return { allowed: false, reason: 'request_budget_exhausted' };
  if (activeRequests >= contract.max_concurrency) return { allowed: false, reason: 'concurrency_budget_exhausted' };
  return { allowed: true, reason: 'scope_contract_passed' };
}

module.exports = { decideScopedRequest, requestHasBody, PASSIVE_METHODS };
