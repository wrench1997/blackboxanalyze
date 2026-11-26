'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { captureNavigation } = require('./source-capture-session.cjs');

function fixture() {
  let callback, loader = 'new', removed = false;
  const base = 'https://local.test';
  const emit = (method, params) => callback(method, params);
  return {
    setLoader(value) { loader = value; }, get removed() { return removed; },
    options: { target: base + '/', allowsUrl: value => value.startsWith(base + '/'),
      subscribe: fn => { callback = fn; return () => { removed = true; }; },
      call: async (method, params) => {
        if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'main', loaderId: loader, url: base + '/' } } };
        if (method === 'Page.navigate') {
          for (const [id, type, path] of [['doc', 'Document', '/'], ['js', 'Script', '/a.js']]) {
            const url = base + path;
            emit('Network.requestWillBeSent', { requestId: id, loaderId: 'new', frameId: 'main', request: { method: 'GET', url } });
            emit('Network.responseReceived', { requestId: id, loaderId: 'new', frameId: 'main', type, response: { url, status: 200 } });
            emit('Network.loadingFinished', { requestId: id });
          }
          emit('Page.loadEventFired', {}); return { frameId: 'main', loaderId: 'new' };
        }
        if (method === 'Network.getResponseBody') return { body: params.requestId === 'js' ? 'fixture' : '', base64Encoded: false };
        return {};
      } },
  };
}
test('captures one loader and rejects later page replacement', async () => {
  const f = fixture(), result = await captureNavigation(f.options);
  assert.equal(result.sources[0].source, 'fixture');
  assert.equal(f.removed, true);
  f.setLoader('replacement');
  await assert.rejects(result.assertCurrent(), /source_session_document_changed/);
});

test('does not return a capture when the document changes during body retrieval', async () => {
  const f = fixture(), original = f.options.call;
  f.options.call = async (method, params) => {
    const result = await original(method, params);
    if (method === 'Network.getResponseBody') f.setLoader('replacement');
    return result;
  };
  await assert.rejects(captureNavigation(f.options), /source_session_document_changed/);
  assert.equal(f.removed, true);
});
