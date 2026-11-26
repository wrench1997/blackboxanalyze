'use strict';
const { createSourceNetworkTracker } = require('./source-network-tracker.cjs');
const { collectObservedScripts } = require('./source-body-collector.cjs');

// Observe future browser activity; never initiate navigation or network I/O.
// The owner must provide a scope-bound browser session and manage its lifetime.
async function createLiveSourceObserver({ call, subscribe, allowsUrl } = {}) {
  if (typeof call !== 'function' || typeof subscribe !== 'function' || typeof allowsUrl !== 'function')
    throw Error('source_observer_configuration_invalid');
  await call('Page.enable');
  await call('Network.enable', { maxTotalBufferSize: 8388608, maxResourceBufferSize: 1048576 });
  const frameId = (await call('Page.getFrameTree'))?.frameTree?.frame?.id;
  if (typeof frameId !== 'string' || !frameId) throw Error('source_observer_frame_missing');
  const tracker = createSourceNetworkTracker({ frameId, allowsUrl, maxEntries: 100 });
  const unsubscribe = subscribe((method, params) => { if (method?.startsWith('Network.')) tracker.observe(method, params); });
  if (typeof unsubscribe !== 'function') throw Error('source_observer_subscription_invalid');
  let closed = false, busy = false;
  return {
    async snapshot() {
      if (closed || busy) throw Error('source_observer_unavailable');
      busy = true;
      try {
        const frame = (await call('Page.getFrameTree'))?.frameTree?.frame;
        if (frame?.id !== frameId || typeof frame?.loaderId !== 'string' || !frame.loaderId ||
            typeof frame?.url !== 'string' || allowsUrl(frame.url) !== true) throw Error('source_observer_page_unavailable');
        const loaderId = frame.loaderId, pagePath = new URL(frame.url).pathname;
        const snapshot = tracker.snapshot(loaderId);
        if (snapshot.omitted) throw Error('source_observer_network_capacity_exceeded');
        if (!snapshot.rows.some(row => row.type === 'Document' && row.path === pagePath && row.status === 200 && row.finished))
          throw Error('source_observer_document_unobserved');
        const data = await collectObservedScripts(snapshot, requestId => call('Network.getResponseBody', { requestId }),
          { maxScripts: 31, maxTotalBytes: 7340032 });
        const assertCurrent = async () => {
          if (closed) throw Error('source_observer_unavailable');
          const after = (await call('Page.getFrameTree'))?.frameTree?.frame;
          if (after?.id !== frameId || after?.loaderId !== loaderId || after?.url !== frame.url || !allowsUrl(after.url))
            throw Error('source_observer_document_changed');
        };
        await assertCurrent();
        return { pagePath, snapshot, ...data, coverage: 'partial', assertCurrent };
      } finally { busy = false; }
    },
    close() { if (!closed) { closed = true; unsubscribe(); } },
  };
}
module.exports = { createLiveSourceObserver };
