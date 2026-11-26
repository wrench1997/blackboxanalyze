'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { cancelTaskOnce } = require('./task-control.cjs');

const taskId = '54e4f24b-1b30-4e20-a2e6-8b5db32b851a';

test('Stop sends one revision-bound cancel for the active task', async () => {
  const calls = [];
  const result = await cancelTaskOnce({
    async get(id) {
      calls.push(['get', id]);
      return { id: taskId, status: 'preflight', revision: 7 };
    },
    async control(...args) {
      calls.push(args);
      return { id: taskId, status: 'cancelled', revision: 8 };
    }
  }, { id: taskId, status: 'preflight', revision: 2 });

  assert.equal(result.outcome, 'cancelled');
  assert.equal(result.task.status, 'cancelled');
  assert.deepEqual(calls, [['get', taskId], [taskId, 'cancel', 7]]);
});

test('Stop does not send a second control request for a terminal task', async () => {
  let controls = 0;
  const result = await cancelTaskOnce({
    async get() { return { id: taskId, status: 'partial', revision: 9 }; },
    async control() { controls += 1; }
  },
    { id: taskId, status: 'partial', revision: 9 });

  assert.equal(result.outcome, 'already_terminal');
  assert.equal(result.task.status, 'partial');
  assert.equal(controls, 0);
});

test('Stop reports an unbound browser without calling the task API', async () => {
  let calls = 0;
  const result = await cancelTaskOnce({ control: async () => { calls += 1; } }, null);

  assert.equal(result.outcome, 'not_bound');
  assert.equal(calls, 0);
});

test('Stop does not retry after an unknown cancel outcome or expose raw errors', async () => {
  let calls = 0;
  const result = await cancelTaskOnce({
    async get() { return { id: taskId, status: 'discovering', revision: 3 }; },
    async control() {
      calls += 1;
      throw new Error('private provider detail');
    }
  }, { id: taskId, status: 'discovering', revision: 3 });

  assert.equal(result.outcome, 'unconfirmed');
  assert.equal(result.reason, 'cancel_not_confirmed');
  assert.equal(result.task.status, 'discovering');
  assert.equal(calls, 1);
  assert.doesNotMatch(JSON.stringify(result), /private provider detail/);
});

test('Stop does not send cancel when the current task revision cannot be read', async () => {
  let controls = 0;
  const result = await cancelTaskOnce({
    async get() { throw new Error('offline'); },
    async control() { controls += 1; }
  }, { id: taskId, status: 'preflight', revision: 4 });

  assert.equal(result.outcome, 'unconfirmed');
  assert.equal(result.reason, 'task_status_unavailable');
  assert.equal(controls, 0);
});

test('Stop fails closed on stale or malformed task state', async () => {
  let reads = 0, controls = 0;
  const badRevision = await cancelTaskOnce({
    async get() { reads += 1; return { id: taskId, status: 'created', revision: 0 }; },
    async control() { controls += 1; }
  },
    { id: taskId, status: 'created', revision: 0 });
  const unknownState = await cancelTaskOnce({
    async get() { reads += 1; return { id: taskId, status: 'queued', revision: 3 }; },
    async control() { controls += 1; }
  },
    { id: taskId, status: 'queued', revision: 3 });

  assert.equal(badRevision.outcome, 'unconfirmed');
  assert.equal(badRevision.reason, 'invalid_task_snapshot');
  assert.equal(unknownState.outcome, 'unconfirmed');
  assert.equal(unknownState.reason, 'task_state_unrecognized');
  assert.equal(reads, 1);
  assert.equal(controls, 0);
});
