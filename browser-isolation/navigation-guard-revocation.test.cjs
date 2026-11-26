'use strict';

// Revocation semantics for the CDP navigation guard.
//
// The guard pauses every main-frame Document request and decides continue/fail.
// Its only stop path was `close()`, which does `Fetch.disable` -- that stops
// *future* interception but does nothing about a request that is already paused
// and about to be continued. `browser-isolation/navigation-cancel-race-probe.cjs`
// says so itself: "cancellation after the final check may still race
// continuation".
//
// These tests pin the contract the guard must satisfy:
//
//   revoke(reason) -> every later decision is a fail, and no paused request is
//                     released afterwards
//
// They run against the guard directly with a fake CDP `call`/`subscribe`, so no
// Docker or browser is needed.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { createFixtureNavigationGuard } = require('./navigation-depth-fixture-guard.cjs');

// Minimal CDP double: records every call and lets the test push events.
function fakeCdp() {
  const calls = [];
  let handler = null;
  return {
    calls,
    call: async (method, params) => { calls.push({ method, params }); },
    subscribe: fn => { handler = fn; return () => { handler = null; }; },
    emit: (method, event) => handler?.(method, event),
    verdicts: () => calls
      .filter(c => c.method === 'Fetch.continueRequest' || c.method === 'Fetch.failRequest')
      .map(c => (c.method === 'Fetch.continueRequest' ? 'allow' : 'block')),
  };
}

function documentEvent(requestId) {
  return { resourceType: 'Document', frameId: 'main', requestId };
}

test('after revoke, a paused navigation is failed instead of continued', async () => {
  const cdp = fakeCdp();
  const guard = await createFixtureNavigationGuard({
    call: cdp.call, subscribe: cdp.subscribe, frameId: 'main', maxDepth: 4,
  });

  // One navigation before revoke: must be allowed.
  cdp.emit('Fetch.requestPaused', documentEvent('r1'));
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(cdp.verdicts(), ['allow']);

  await guard.revoke('task_cancelled');
  assert.equal(guard.state().revoked, true);
  assert.equal(guard.state().revoked_reason, 'task_cancelled');

  // A navigation arriving after revoke must be failed, not continued.
  cdp.emit('Fetch.requestPaused', documentEvent('r2'));
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(cdp.verdicts(), ['allow', 'block']);

  await guard.close();
});

test('revoke fails a navigation that is already paused', async () => {
  // reserveNavigation holds the decision open, so the request is genuinely
  // paused when revoke() runs -- this is the race the probe describes.
  let release;
  const held = new Promise(resolve => { release = resolve; });
  const cdp = fakeCdp();
  const guard = await createFixtureNavigationGuard({
    call: cdp.call,
    subscribe: cdp.subscribe,
    frameId: 'main',
    maxDepth: 4,
    reserveNavigation: async () => { await held; },
  });

  cdp.emit('Fetch.requestPaused', documentEvent('r1'));
  await new Promise(resolve => setImmediate(resolve));
  // Nothing decided yet: the request is paused inside reserveNavigation.
  assert.deepEqual(cdp.verdicts(), []);

  await guard.revoke('task_cancelled');
  release();
  await new Promise(resolve => setImmediate(resolve));

  assert.deepEqual(cdp.verdicts(), ['block'], 'a paused navigation must be failed after revoke');
  await guard.close();
});

test('revoke is idempotent and keeps the first reason', async () => {
  const cdp = fakeCdp();
  const guard = await createFixtureNavigationGuard({
    call: cdp.call, subscribe: cdp.subscribe, frameId: 'main', maxDepth: 4,
  });
  await guard.revoke('task_cancelled');
  await guard.revoke('something_else');
  assert.equal(guard.state().revoked_reason, 'task_cancelled');
  await guard.close();
});

test('revoke requires a reason', async () => {
  const cdp = fakeCdp();
  const guard = await createFixtureNavigationGuard({
    call: cdp.call, subscribe: cdp.subscribe, frameId: 'main', maxDepth: 4,
  });
  await assert.rejects(() => guard.revoke(), /revocation_reason_required/);
  assert.equal(guard.state().revoked, false);
  await guard.close();
});

test('a non-revoked guard still allows navigations up to the depth budget', async () => {
  const cdp = fakeCdp();
  const guard = await createFixtureNavigationGuard({
    call: cdp.call, subscribe: cdp.subscribe, frameId: 'main', maxDepth: 1,
  });
  for (let index = 0; index < 4; index++) {
    cdp.emit('Fetch.requestPaused', documentEvent(`r${index}`));
    await new Promise(resolve => setImmediate(resolve));
  }
  // maxDepth + 1 = 2 allowed, then blocked.
  assert.deepEqual(cdp.verdicts(), ['allow', 'allow', 'block', 'block']);
  await guard.close();
});
