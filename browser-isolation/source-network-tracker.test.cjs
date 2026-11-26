'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { createSourceNetworkTracker } = require('./source-network-tracker.cjs');

test('tracks only matched in-scope main-frame responses and removes query values', () => {
  const t = createSourceNetworkTracker({ frameId: 'main', allowsUrl: value => new URL(value).origin === 'https://local.test' });
  const req = (id, url, frameId = 'main') => t.observe('Network.requestWillBeSent', { requestId: id, frameId, request: { method: 'GET', url } });
  const res = (id, url, frameId = 'main') => t.observe('Network.responseReceived', { requestId: id, frameId, type: 'Script', response: { url, status: 200 } });
  req('a', 'https://local.test/app.js?private=value'); res('a', 'https://local.test/app.js?private=value');
  t.observe('Network.loadingFinished', { requestId: 'a' });
  req('b', 'https://other.test/other.js'); res('b', 'https://other.test/other.js');
  req('c', 'https://local.test/frame.js', 'child'); res('c', 'https://local.test/frame.js', 'child');
  req('d', 'https://local.test/one.js'); res('d', 'https://local.test/two.js');
  assert.deepEqual(t.snapshot(), { rows: [{ requestId: 'a', type: 'Script', path: '/app.js', status: 200, method: 'GET', finished: true }], omitted: 0 });
  assert.ok(!JSON.stringify(t.snapshot()).includes('private'));
});

test('redirects, failures and limits never retain stale response records', () => {
  const t = createSourceNetworkTracker({ frameId: 'main', allowsUrl: value => new URL(value).hostname === 'local.test', maxEntries: 1 });
  const req = (id, url) => t.observe('Network.requestWillBeSent', { requestId: id, frameId: 'main', request: { method: 'GET', url } });
  const res = (id, url) => t.observe('Network.responseReceived', { requestId: id, frameId: 'main', type: 'Script', response: { url, status: 200 } });
  req('a', 'https://local.test/a.js'); res('a', 'https://local.test/a.js');
  req('b', 'https://local.test/b.js');
  assert.equal(t.snapshot().omitted, 1);
  req('a', 'https://outside.test/a.js');
  assert.deepEqual(t.snapshot().rows, []);
  req('a', 'https://local.test/a.js'); res('a', 'https://local.test/a.js');
  t.observe('Network.loadingFailed', { requestId: 'a' });
  assert.deepEqual(t.snapshot().rows, []);
});

test('loader-specific snapshots do not mix different page navigations', () => {
  const t = createSourceNetworkTracker({ frameId: 'main', allowsUrl: () => true });
  for (const loaderId of ['old', 'new']) {
    const requestId = loaderId, url = `https://local.test/${loaderId}.js`;
    t.observe('Network.requestWillBeSent', { requestId, loaderId, frameId: 'main', request: { method: 'GET', url } });
    t.observe('Network.responseReceived', { requestId, loaderId, frameId: 'main', type: 'Script', response: { url, status: 200 } });
    t.observe('Network.loadingFinished', { requestId });
  }
  assert.deepEqual(t.snapshot('new').rows.map(row => row.path), ['/new.js']);
});

test('a new document clears the previous page capacity and ignores late old events', () => {
  const t = createSourceNetworkTracker({ frameId: 'main', allowsUrl: () => true, maxEntries: 2 });
  const request = (id, loaderId, type, path) => t.observe('Network.requestWillBeSent', {
    requestId: id, loaderId, frameId: 'main', type, request: { method: 'GET', url: 'https://local.test' + path } });
  const response = (id, loaderId, type, path) => t.observe('Network.responseReceived', {
    requestId: id, loaderId, frameId: 'main', type, response: { url: 'https://local.test' + path, status: 200 } });
  request('old-doc', 'old', 'Document', '/old'); response('old-doc', 'old', 'Document', '/old');
  request('old-script', 'old', 'Script', '/old.js');
  request('overflow', 'old', 'Script', '/overflow.js');
  assert.equal(t.snapshot('old').omitted, 1);
  request('new-doc', 'new', 'Document', '/new'); response('new-doc', 'new', 'Document', '/new');
  request('late', 'old', 'Script', '/late.js'); response('late', 'old', 'Script', '/late.js');
  request('late-doc', 'old', 'Document', '/old');
  request('new-script', 'new', 'Script', '/new.js'); response('new-script', 'new', 'Script', '/new.js');
  assert.deepEqual(t.snapshot('new').rows.map(row => row.path), ['/new', '/new.js']);
  assert.equal(t.snapshot('new').omitted, 0);
});
