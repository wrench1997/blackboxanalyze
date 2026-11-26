'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const source = fs.readFileSync(require.resolve('./main.cjs'), 'utf8');
const start = source.indexOf('function visibleBrokerDiagnostic(');
const end = source.indexOf('\nasync function executeTaskBrowserAction(', start);
assert.ok(start >= 0 && end > start, 'broker diagnostic must exist');
const fn = source.slice(start, end);

function diagnostic({ enabled = true, dead = false } = {}) {
  const context = { process: { env: { BBA_DESKTOP_E2E: enabled ? '1' : '0' } } };
  vm.runInNewContext(`
    const taskId='task-one', activeTask={id:taskId}, browserTaskId=taskId;
    const view={webContents:{isDestroyed:()=>${dead}},getBounds:()=>({width:800,height:600})};
    const win={isDestroyed:()=>false,isVisible:()=>true}, browserVisible=true;
    const usedFreshBrowserContextRefs=new Set(['PRIVATE_REF']);
    const activeBrowserHttpExecution=null, pendingObservations=[{},{}], observationBatch={observations:[{}]};
    const pendingBrowserActions=[{}], browserActionBatch=null;
    const pendingInterceptions=[], interceptionBatch={records:[{},{}]};
    ${fn}
    globalThis.inspect=visibleBrokerDiagnostic;
  `, context);
  return context.inspect;
}

test('broker diagnostics expose only bounded readiness state and pending counts', () => {
  const state = diagnostic()('task-one', 'PRIVATE_REF');
  assert.equal(state.task_matches, true);
  assert.equal(state.browser_task_matches, true);
  assert.equal(state.view_alive, true);
  assert.equal(state.fresh_ref_reused, true);
  assert.equal(state.observation_pending, 3);
  assert.equal(state.action_pending, 1);
  assert.equal(state.interception_pending, 2);
  assert.doesNotMatch(JSON.stringify(state), /PRIVATE_REF|task-one/);
  assert.equal(diagnostic({ dead: true })('task-one').view_alive, false);
});

test('broker diagnostics are inactive outside desktop E2E', () => {
  assert.equal(Object.keys(diagnostic({ enabled: false })('task-one', 'PRIVATE_REF')).length, 0);
});

test('a queued observation is preserved when the task has already left created state', async () => {
  const begin = source.indexOf('async function flushObservationBatch()');
  const finish = source.indexOf('\nfunction browserActionForTask(', begin);
  assert.ok(begin >= 0 && finish > begin, 'observation flush functions must exist');
  const context = {};
  vm.runInNewContext(`
    let activeTask={id:'task-one',status:'preflight'}, observationSavePromise=null;
    let observationBatch=null, observationFlushTimer=null, pendingObservations=[{status:200}];
    ${source.slice(begin, finish)}
    globalThis.flush=flushAllObservations;
    globalThis.pending=()=>pendingObservations.length;
  `, context);
  await assert.rejects(context.flush(), /浏览器观测尚未写入/);
  assert.equal(context.pending(), 1);
});
