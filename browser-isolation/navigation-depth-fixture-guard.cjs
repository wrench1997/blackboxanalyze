'use strict';
// Research-only CDP guard: caller owns the browser and must terminate it on
// guard disconnect. It is not wired into production admission.
//
// Revocation is a one-way latch. `close()` only disables future interception; a
// request already paused inside `reserveNavigation` would still be continued
// afterwards, which is the race `navigation-cancel-race-probe.cjs` describes.
// `revoke()` makes every later decision a fail, including one that was already
// in flight when it was called.
async function createFixtureNavigationGuard({ call, subscribe, frameId, maxDepth, reserveNavigation = null, onFailure = () => {} } = {}) {
  if (typeof call !== 'function' || typeof subscribe !== 'function' || typeof frameId !== 'string' || !frameId ||
      !Number.isSafeInteger(maxDepth) || maxDepth < 1 || maxDepth > 4 || (reserveNavigation !== null && typeof reserveNavigation !== 'function')) throw Error('fixture_navigation_guard_invalid');
  let count = 0, blocked = 0, failed = false, closed = false;
  let revoked = false, revokedReason = null;
  const pending = new Set();
  const unsubscribe = subscribe((method, event) => {
    if (method !== 'Fetch.requestPaused' || closed) return;
    const isMain = event?.resourceType === 'Document' && event.frameId === frameId;
    let deny = isMain && count >= maxDepth + 1;
    if (isMain && !deny) count++;
    if (deny) blocked++;
    const operation = Promise.resolve().then(async () => {
      if (isMain && !deny && reserveNavigation) {
        try { await reserveNavigation(); } catch { deny = true; blocked++; }
      }
      // Re-check after the await: revoke() may have landed while this request
      // was paused, and a revoked guard must not release it.
      if (revoked && !deny) { deny = true; blocked++; }
      await call(deny ? 'Fetch.failRequest' : 'Fetch.continueRequest',
        deny ? { requestId: event.requestId, errorReason: 'BlockedByClient' } : { requestId: event.requestId });
    })
      .catch(() => { failed = true; onFailure(); }).finally(() => pending.delete(operation));
    pending.add(operation);
  });
  if (typeof unsubscribe !== 'function') throw Error('fixture_navigation_subscription_invalid');
  try { await call('Fetch.enable', { patterns: [{ urlPattern: '*', resourceType: 'Document', requestStage: 'Request' }] }); }
  catch (error) { unsubscribe(); throw error; }
  return {
    state: () => ({ count, blocked, failed, revoked, revoked_reason: revokedReason }),
    async revoke(reason) {
      if (typeof reason !== 'string' || !reason) throw Error('revocation_reason_required');
      if (revoked) return;
      revoked = true;
      revokedReason = reason;
    },
    async close() { if (closed) return; closed = true; await Promise.all(pending); unsubscribe(); await call('Fetch.disable'); },
  };
}
module.exports = { createFixtureNavigationGuard };
