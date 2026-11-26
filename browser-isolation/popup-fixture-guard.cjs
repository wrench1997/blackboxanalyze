'use strict';
// Fixture-only browser-level CDP guard. Popups are paused at creation and
// closed; caller must close Chromium if the browser CDP session is lost.
async function createFixturePopupGuard({ call, subscribe, mainTargetId, onFailure = () => {} } = {}) {
  if (typeof call !== 'function' || typeof subscribe !== 'function' || typeof mainTargetId !== 'string' || !mainTargetId)
    throw Error('fixture_popup_guard_invalid');
  let closed = false, blocked = 0, failed = false; const pending = new Set(), popupSessions = new Set();
  const track = operation => { pending.add(operation); operation.catch(() => { failed = true; onFailure(); }).finally(() => pending.delete(operation)); };
  const unsubscribe = subscribe((method, event, sessionId) => {
    if (method === 'Fetch.requestPaused' && popupSessions.has(sessionId) && !closed) {
      track(call('Fetch.failRequest', { requestId: event.requestId, errorReason: 'BlockedByClient' }, sessionId));
      return;
    }
    if (method !== 'Target.attachedToTarget' || closed) return;
    const info = event?.targetInfo;
    if (info?.type !== 'page' || typeof info.targetId !== 'string') return;
    const popup = info.targetId !== mainTargetId;
    if (popup) blocked++;
    if (popup) popupSessions.add(event.sessionId);
    track(Promise.resolve().then(async () => {
      if (popup) {
        await call('Fetch.enable', { patterns: [{ urlPattern: '*', requestStage: 'Request' }] }, event.sessionId);
        if (event.waitingForDebugger) await call('Runtime.runIfWaitingForDebugger', {}, event.sessionId);
        await call('Target.closeTarget', { targetId: info.targetId });
      } else if (event.waitingForDebugger) await call('Runtime.runIfWaitingForDebugger', {}, event.sessionId);
    }));
  });
  if (typeof unsubscribe !== 'function') throw Error('fixture_popup_subscription_invalid');
  try { await call('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: true, flatten: true,
    filter: [{ type: 'page', exclude: false }] }); }
  catch (error) { unsubscribe(); throw error; }
  return { state: () => ({ blocked, failed, pending: pending.size }), async close() {
    if (closed) return; closed = true; await Promise.allSettled(pending); unsubscribe();
    await call('Target.setAutoAttach', { autoAttach: false, waitForDebuggerOnStart: false, flatten: true });
  } };
}
module.exports = { createFixturePopupGuard };
