'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { createFixturePopupGuard } = require('./popup-fixture-guard.cjs');
test('popup targets are closed and the original target remains usable', async () => {
  let listener; const calls = [];
  const guard = await createFixturePopupGuard({ mainTargetId: 'main', subscribe: fn => { listener = fn; return () => {}; },
    call: async (...args) => calls.push(args) });
  listener('Target.attachedToTarget', { sessionId: 's1', waitingForDebugger: true, targetInfo: { targetId: 'main', type: 'page' } });
  listener('Target.attachedToTarget', { sessionId: 's2', waitingForDebugger: true, targetInfo: { targetId: 'popup', type: 'page' } });
  await guard.close();
  assert.deepEqual(guard.state(), { blocked: 1, failed: false, pending: 0 });
  assert.ok(calls.some(([method, args]) => method === 'Target.closeTarget' && args.targetId === 'popup'));
  assert.ok(calls.some(([method, , session]) => method === 'Fetch.enable' && session === 's2'));
  assert.ok(calls.some(([method, , session]) => method === 'Runtime.runIfWaitingForDebugger' && session === 's1'));
});
