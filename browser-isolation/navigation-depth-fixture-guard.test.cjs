'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { createFixtureNavigationGuard } = require('./navigation-depth-fixture-guard.cjs');

test('guard reserves main-document slots and rejects later navigation before continuation', async () => {
  let listener; const calls = [];
  const guard = await createFixtureNavigationGuard({ frameId: 'main', maxDepth: 1,
    subscribe: fn => { listener = fn; return () => {}; }, call: async (method, args) => { calls.push([method, args]); } });
  for (const [requestId, frameId] of [['a', 'main'], ['b', 'main'], ['c', 'main'], ['child', 'child']])
    listener('Fetch.requestPaused', { requestId, frameId, resourceType: 'Document' });
  await guard.close();
  // Assert the depth accounting this test is about; revocation is a separate
  // dimension covered by navigation-guard-revocation.test.cjs.
  const state = guard.state();
  assert.deepEqual(
    { count: state.count, blocked: state.blocked, failed: state.failed },
    { count: 2, blocked: 1, failed: false },
  );
  assert.equal(state.revoked, false, 'a guard that was never revoked stays unrevoked');
  assert.equal(calls.find(row => row[1]?.requestId === 'c')[0], 'Fetch.failRequest');
  assert.equal(calls.find(row => row[1]?.requestId === 'child')[0], 'Fetch.continueRequest');
});

test('a failed durable reservation rejects a paused navigation', async () => {
  let listener; const calls = [];
  const guard = await createFixtureNavigationGuard({ frameId: 'main', maxDepth: 1,
    subscribe: fn => { listener = fn; return () => {}; }, reserveNavigation: async () => { throw Error('budget unavailable'); },
    call: async (method, args) => { calls.push([method, args]); } });
  listener('Fetch.requestPaused', { requestId: 'blocked', frameId: 'main', resourceType: 'Document' });
  await guard.close();
  assert.equal(calls.find(row => row[1]?.requestId === 'blocked')[0], 'Fetch.failRequest');
  assert.equal(guard.state().blocked, 1);
});
