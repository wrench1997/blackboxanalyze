'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const { loadVisibleTargetPage, loadVisibleSafeLink } = require('./visible-page-navigation.cjs');

const origin = 'http://127.0.0.1:19791';

function mockContents() {
  const contents = new EventEmitter();
  contents.url = 'about:blank';
  contents.loading = false;
  contents.isDestroyed = () => false;
  contents.isLoadingMainFrame = () => contents.loading;
  contents.getURL = () => contents.url;
  contents.loadURL = async () => {};
  return contents;
}

test('waits for the requested page commit and finish when loadURL resolves early', async () => {
  const contents = mockContents();
  const load = loadVisibleTargetPage({ contents, url: `${origin}/`, targetOrigin: origin, timeoutMs: 1000 });
  await new Promise(resolve => setTimeout(resolve, 5));
  contents.emit('did-navigate', {}, 'about:blank');
  contents.url = `${origin}/`;
  contents.loading = true;
  contents.emit('did-navigate', {}, contents.url);
  contents.loading = false;
  contents.emit('did-finish-load');
  assert.equal(await load, `${origin}/`);
  assert.equal(contents.listenerCount('did-navigate'), 0);
  assert.equal(contents.listenerCount('did-finish-load'), 0);
});

test('rejects a committed navigation outside the exact authorized page', async () => {
  const contents = mockContents();
  const load = loadVisibleTargetPage({ contents, url: `${origin}/`, targetOrigin: origin, timeoutMs: 1000 });
  contents.url = 'http://127.0.0.1:19792/';
  contents.emit('did-navigate', {}, contents.url);
  await assert.rejects(load, /target_mismatch/);
});

test('stops waiting when task authority is withdrawn', async () => {
  const contents = mockContents();
  const load = loadVisibleTargetPage({ contents, url: `${origin}/`, targetOrigin: origin,
    timeoutMs: 1000, isActive: () => false });
  await assert.rejects(load, /task_state_changed/);
});

test('loads one selected same-origin GET route and waits for its exact page commit', async () => {
  const contents = mockContents(), target = `${origin}/orders?sort=recent`;
  const load = loadVisibleSafeLink({ contents, url: target, targetOrigin: origin, timeoutMs: 1000 });
  await new Promise(resolve => setTimeout(resolve, 5));
  contents.url = target; contents.loading = true;
  contents.emit('did-navigate', {}, target);
  contents.loading = false; contents.emit('did-finish-load');
  assert.equal(await load, target);
  assert.equal(contents.listenerCount('will-redirect'), 0);
  assert.equal(contents.listenerCount('did-navigate'), 0);
});

test('blocks redirects to another path and rejects cross-origin links before navigation', async () => {
  const contents = mockContents(), target = `${origin}/orders`;
  const load = loadVisibleSafeLink({ contents, url: target, targetOrigin: origin, timeoutMs: 1000 });
  let prevented = false;
  contents.emit('will-redirect', { preventDefault() { prevented = true; } }, `${origin}/admin`);
  assert.equal(prevented, true);
  await assert.rejects(load, /browser_navigation_failed/);
  assert.throws(() => loadVisibleSafeLink({ contents, url: 'https://example.com/', targetOrigin: origin }),
    /safe_navigation_target_out_of_scope/);
});

test('does not finish safe-link navigation after task authority is withdrawn', async () => {
  const contents = mockContents();
  const load = loadVisibleSafeLink({ contents, url: `${origin}/orders`, targetOrigin: origin,
    timeoutMs: 1000, isActive: () => false });
  await assert.rejects(load, /task_state_changed/);
});
