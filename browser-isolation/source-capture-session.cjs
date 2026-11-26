'use strict';
const { createSourceNetworkTracker } = require('./source-network-tracker.cjs');
const { collectObservedScripts } = require('./source-body-collector.cjs');

// Caller owns the task-bound browser and CDP transport. This helper has no
// authorization to create a session or to persist data on its own.
async function captureNavigation({ call, subscribe, target, allowsUrl, timeoutMs = 15000 } = {}) {
  if (typeof call !== 'function' || typeof subscribe !== 'function' || typeof allowsUrl !== 'function' ||
      typeof target !== 'string' || allowsUrl(target) !== true || !Number.isSafeInteger(timeoutMs) || timeoutMs < 100 || timeoutMs > 30000)
    throw Error('source_session_configuration_invalid');
  await call('Page.enable');
  await call('Network.enable', { maxTotalBufferSize: 8388608, maxResourceBufferSize: 1048576 });
  const frameId = (await call('Page.getFrameTree'))?.frameTree?.frame?.id;
  if (typeof frameId !== 'string' || !frameId) throw Error('source_session_frame_missing');
  const tracker = createSourceNetworkTracker({ frameId, allowsUrl, maxEntries: 100 });
  let loaded = false, signal;
  const load = new Promise(resolve => { signal = resolve; });
  const unsubscribe = subscribe((method, params) => {
    if (method?.startsWith('Network.')) tracker.observe(method, params);
    if (method === 'Page.loadEventFired') { loaded = true; signal(); }
  });
  if (typeof unsubscribe !== 'function') throw Error('source_session_subscription_invalid');
  let timer;
  try {
    const navigation = await call('Page.navigate', { url: target });
    if (navigation?.errorText || navigation?.frameId !== frameId || typeof navigation?.loaderId !== 'string' || !navigation.loaderId)
      throw Error('source_session_navigation_failed');
    if (!loaded) await Promise.race([load, new Promise((_, reject) => { timer = setTimeout(() => reject(Error('source_session_load_timeout')), timeoutMs); })]);
    const loaderId = navigation.loaderId;
    const snapshot = tracker.snapshot(loaderId);
    if (snapshot.omitted) throw Error('source_session_network_capacity_exceeded');
    const current = async () => {
      const frame = (await call('Page.getFrameTree'))?.frameTree?.frame;
      if (frame?.id !== frameId || frame?.loaderId !== loaderId || typeof frame?.url !== 'string' || !allowsUrl(frame.url))
        throw Error('source_session_document_changed');
      const path = new URL(frame.url).pathname;
      if (!snapshot.rows.some(row => row.type === 'Document' && row.path === path && row.status === 200 && row.finished))
        throw Error('source_session_document_unobserved');
      return { path };
    };
    await current();
    const captured = await collectObservedScripts(snapshot, requestId => call('Network.getResponseBody', { requestId }), { maxScripts: 31, maxTotalBytes: 7340032 });
    const document = await current();
    return { document, snapshot, ...captured, assertCurrent: current };
  } finally { clearTimeout(timer); unsubscribe(); }
}
module.exports = { captureNavigation };
