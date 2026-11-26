'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { browserDialogGateReason, isTaskBoundAutomatedBrowserDialog } = require('./task-browser-dialog-gate.cjs');

test('only the bound task in an active automation phase may dismiss a browser dialog', () => {
  for (const status of ['preflight', 'discovering', 'analyzing', 'validating', 'reporting']) {
    assert.equal(isTaskBoundAutomatedBrowserDialog({
      paused: false,
      task: { id: 'task-a', status },
      browserTaskId: 'task-a',
    }), true, `${status} should allow task-bound dismissal`);
  }

  for (const input of [
    { paused: false, task: { id: 'task-a', status: 'created' }, browserTaskId: 'task-a' },
    { paused: false, task: { id: 'task-a', status: 'analyzing' }, browserTaskId: 'task-b' },
    { paused: true, task: { id: 'task-a', status: 'analyzing' }, browserTaskId: 'task-a' },
    { paused: false, task: { id: 'task-a', status: 'completed' }, browserTaskId: 'task-a' },
    { paused: false, task: { id: 'task-a', status: 'unknown' }, browserTaskId: 'task-a' },
    { paused: false, task: null, browserTaskId: 'task-a' },
  ]) {
    assert.equal(isTaskBoundAutomatedBrowserDialog(input), false);
  }
});

test('a retained dialog exposes only the safe reason the automation gate held it open', () => {
  for (const [input, expected] of [
    [{ paused: true, task: { id: 'task-a', status: 'analyzing' }, browserTaskId: 'task-a' }, 'paused'],
    [{ paused: false, task: null, browserTaskId: null }, 'task_unbound'],
    [{ paused: false, task: { id: 'task-a', status: 'analyzing' }, browserTaskId: null }, 'browser_session_unbound'],
    [{ paused: false, task: { id: 'task-a', status: 'analyzing' }, browserTaskId: 'task-b' }, 'task_mismatch'],
    [{ paused: false, task: { id: 'task-a', status: 'created' }, browserTaskId: 'task-a' }, 'task_not_active'],
    [{ paused: false, task: { id: 'task-a', status: 'analyzing' }, browserTaskId: 'task-a' }, null],
  ]) {
    assert.equal(browserDialogGateReason(input), expected);
  }
});
