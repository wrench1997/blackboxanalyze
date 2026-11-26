'use strict';

const TERMINAL = new Set(['completed', 'partial', 'failed', 'cancelled']);
const CANCELLABLE = new Set([
  'created', 'preflight', 'discovering', 'analyzing', 'validating',
  'reporting', 'waiting_input', 'paused'
]);
const TASK_ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

// Stop refreshes the task revision, then sends at most one task-bound cancel.
// A lost response or revision race is unconfirmed; the control is never retried.
async function cancelTaskOnce(taskClient, task) {
  if (!task) return { outcome: 'not_bound', task: null };
  if (typeof task.id !== 'string' || !TASK_ID.test(task.id) ||
      !Number.isSafeInteger(task.revision) || task.revision < 1) {
    return { outcome: 'unconfirmed', task: null, reason: 'invalid_task_snapshot' };
  }
  let current;
  try {
    current = await taskClient.get(task.id);
  } catch {
    return { outcome: 'unconfirmed', task, reason: 'task_status_unavailable' };
  }
  if (current?.id !== task.id || !Number.isSafeInteger(current.revision) || current.revision < 1) {
    return { outcome: 'unconfirmed', task, reason: 'task_state_unrecognized' };
  }
  if (TERMINAL.has(current.status)) return { outcome: 'already_terminal', task:current };
  if (!CANCELLABLE.has(current.status))
    return { outcome: 'unconfirmed', task:current, reason: 'task_state_unrecognized' };
  try {
    const result = await taskClient.control(task.id, 'cancel', current.revision);
    if (result?.id === task.id && result.status === 'cancelled') {
      return { outcome: 'cancelled', task: result };
    }
    return { outcome: 'unconfirmed', task: result?.id === task.id ? result : current,
      reason: 'cancel_not_confirmed' };
  } catch {
    return { outcome: 'unconfirmed', task:current, reason: 'cancel_not_confirmed' };
  }
}

module.exports = { cancelTaskOnce };
