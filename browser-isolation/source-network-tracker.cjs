'use strict';
// Tracks only browser-observed responses. The caller must supply the task's
// URL admission function; no requests are made or source bodies logged here.
function createSourceNetworkTracker({ frameId, allowsUrl, maxEntries = 128 } = {}) {
  if (typeof frameId !== 'string' || !frameId || typeof allowsUrl !== 'function' ||
      !Number.isSafeInteger(maxEntries) || maxEntries < 1 || maxEntries > 128) throw Error('source_tracker_configuration_invalid');
  const requests = new Map(), responses = new Map();
  let omitted = 0, activeLoader = null;
  const retiredLoaders = new Set();
  function allowed(url) { try { return typeof url === 'string' && url.length <= 2048 && allowsUrl(url) === true; } catch { return false; } }
  function observe(method, params) {
    const id = params?.requestId;
    if (typeof id !== 'string' || !id || id.length > 256) return;
    if (method === 'Network.requestWillBeSent') {
      // Start a fresh bounded observation for each main-frame document. CDP
      // may deliver late events from an older loader after a new navigation.
      const loader = typeof params.loaderId === 'string' && params.loaderId ? params.loaderId : null;
      if (params.frameId === frameId && params.type === 'Document' && loader && loader !== activeLoader) {
        if (retiredLoaders.has(loader)) return;
        if (activeLoader) retiredLoaders.add(activeLoader);
        if (retiredLoaders.size > 128) retiredLoaders.delete(retiredLoaders.values().next().value);
        activeLoader = loader; requests.clear(); responses.clear(); omitted = 0;
      }
      if (activeLoader && loader !== activeLoader) return;
      // CDP reuses request IDs across redirects; discard earlier response state.
      requests.delete(id); responses.delete(id);
      if (params.frameId !== frameId || params.request?.method !== 'GET' || !allowed(params.request?.url)) return;
      if (requests.size >= maxEntries) { omitted++; return; }
      requests.set(id, { url: params.request.url, loaderId: typeof params.loaderId === 'string' ? params.loaderId : null });
    } else if (method === 'Network.responseReceived') {
      const request = requests.get(id);
      if (!request || params.frameId !== frameId || !['Document', 'Script', 'XHR', 'Fetch', 'Stylesheet', 'Image', 'Font', 'Media', 'Other'].includes(params.type) ||
          params.response?.url !== request.url || !Number.isSafeInteger(params.response.status) || params.response.status < 100 || params.response.status > 599 || !allowed(request.url) ||
          (request.loaderId !== null && params.loaderId !== request.loaderId)) return;
      let path;
      try { path = new URL(request.url).pathname; } catch { return; }
      responses.set(id, { type: params.type, path, status: params.response.status, method: 'GET', finished: false, loaderId: request.loaderId });
    } else if (method === 'Network.loadingFinished') {
      const row = responses.get(id); if (row) row.finished = true;
    } else if (method === 'Network.loadingFailed') {
      responses.delete(id);
    }
  }
  return { observe, snapshot(loaderId = null) {
    if (loaderId !== null && (typeof loaderId !== 'string' || !loaderId)) throw Error('source_tracker_loader_invalid');
    return { rows: [...responses].filter(([, row]) => loaderId === null || row.loaderId === loaderId)
      .map(([requestId, { loaderId: _loaderId, ...row }]) => ({ requestId, ...row })), omitted };
  } };
}
module.exports = { createSourceNetworkTracker };
