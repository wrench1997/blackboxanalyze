'use strict';

const AUTOMATED_TASK_STATUSES = new Set([
  'preflight',
  'discovering',
  'analyzing',
  'validating',
  'reporting',
]);

function isTaskBoundAutomatedBrowserDialog({ paused, task, browserTaskId } = {}) {
  return browserDialogGateReason({ paused, task, browserTaskId }) === null;
}

function browserDialogGateReason({ paused, task, browserTaskId } = {}) {
  if (paused === true) return 'paused';
  if (typeof task?.id !== 'string' || task.id.length === 0) return 'task_unbound';
  if (typeof browserTaskId !== 'string' || browserTaskId.length === 0) return 'browser_session_unbound';
  if (task.id !== browserTaskId) return 'task_mismatch';
  if (!AUTOMATED_TASK_STATUSES.has(task.status)) return 'task_not_active';
  return null;
}

module.exports = { browserDialogGateReason, isTaskBoundAutomatedBrowserDialog };
