'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { createLiveSourceObserver } = require('./source-live-observer.cjs');

test('observes later navigation without initiating another request and rejects page replacement', async () => {
  let listener, loader = 'blank', url = 'about:blank', changed = false;
  const calls = [];
  const call = async (method, params) => {
    calls.push(method);
    if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'main', loaderId: loader, url } } };
    if (method === 'Network.getResponseBody') { if (changed) loader = 'replacement'; return { body: 'source', base64Encoded: false }; }
    return {};
  };
  const observer = await createLiveSourceObserver({ call, subscribe: fn => { listener = fn; return () => { listener = null; }; },
    allowsUrl: value => value.startsWith('http://fixture.test/') });
  await assert.rejects(observer.snapshot(), /source_observer_page_unavailable/);
  loader = 'page-1'; url = 'http://fixture.test/page';
  for (const [id, type, path] of [['doc', 'Document', '/page'], ['script', 'Script', '/app.js']]) {
    const target = 'http://fixture.test' + path;
    listener('Network.requestWillBeSent', { requestId: id, loaderId: loader, frameId: 'main', request: { method: 'GET', url: target } });
    listener('Network.responseReceived', { requestId: id, loaderId: loader, frameId: 'main', type, response: { url: target, status: 200 } });
    listener('Network.loadingFinished', { requestId: id });
  }
  const result = await observer.snapshot();
  assert.equal(result.sources[0].source, 'source');
  assert.equal(result.pagePath, '/page');
  assert.equal(calls.includes('Page.navigate'), false);
  loader = 'replacement';
  await assert.rejects(result.assertCurrent(), /source_observer_document_changed/);
  loader = 'page-1';
  changed = true;
  await assert.rejects(observer.snapshot(), /source_observer_document_changed/);
  observer.close();
  await assert.rejects(observer.snapshot(), /source_observer_unavailable/);
});
