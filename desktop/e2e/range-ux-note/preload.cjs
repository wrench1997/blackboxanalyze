'use strict';
// Stub of the real preload bridge: the renderer only needs `call` and `onEvent`.
// Unknown kinds return undefined exactly like the shipping stub, so a missing
// branch shows up as missing UI instead of being papered over.

const { contextBridge } = require('electron');

const TARGET = 'http://127.0.0.1:19791';
const calls = [];
let hangPlan = false;
// The DSH-core scenario: the renderer asks which core to use and then receives harness events.
const dshMode = (typeof location === 'object' && String(location.search || '').includes('dsh=1'));
let eventSink = null;
let dshEmitted = 0;
let dshSlow = false;
let dshAlive = false;
let dshFailStart = false;
const approvals = [];
contextBridge.exposeInMainWorld('__bbaTestHooks', {
  hangPlan(value) { hangPlan = Boolean(value); },
  emitDsh(event) { if (eventSink) eventSink({ type: 'dsh', event }); },
  dshSlow(value) { dshSlow = Boolean(value); },
  // Kill the stub runtime without emitting anything: only the heartbeat can notice this.
  dshKill() { dshAlive = false; },
  dshFailStart(value) { dshFailStart = Boolean(value); },
  approvals() { return approvals.slice(); },
  emitApproval(requestId, toolName) { if (eventSink) eventSink({ type: 'dsh', event: { type: 'approval/request', requestId, params: { toolName } } }); },
  dshStats() { return { emitted: dshEmitted, hasSink: Boolean(eventSink), calls: calls.slice(-12) }; },
});

function taskRecord() {
  return {
    id: '11111111-1111-4111-8111-111111111111',
    status: 'created',
    lane_mode: 'website_only',
    target_origin: TARGET,
    revision: 1,
    config: {},
  };
}

contextBridge.exposeInMainWorld('workbench', {
  async call(kind, data) {
    calls.push(kind);
    if (kind === 'health') {
      // The renderer reads `r.task_api.status`, not a flat `status`; a flat reply looks
      // like "not_checked" and silently disables the create button.
      return {
        online: false, provider: 'loopback_8861', version: '0.1.8',
        task_api: {
          status: 'ready',
          version: '0.1.8',
          planner_contract_version: 'deepseek-plan-json-schema-v1',
          planner_contract_status: 'current',
          task_lane_mode_api_version: 'task-lane-mode-v1',
          task_lane_schema_status: 'current',
          authorized_scope_api_status: 'current',
          missing_tables: [],
        },
      };
    }
    if (kind === 'tasks-list') return { tasks: [], next_offset: 0 };
    if (kind === 'task-create') {
      // Echo the requested address so the probe can tell the two target kinds apart.
      const requested = data && typeof data.url === 'string' ? data.url : TARGET;
      return { ...taskRecord(), target_origin: new URL(requested).origin };
    }
    if (kind === 'deepseek-agent-plan') {
      // A hanging plan keeps the agent turn in flight, which is what the steering check needs.
      if (hangPlan) return new Promise(() => {});
      return { decision: 'answer', tool: null, message: '好的', receipt: { model: 'stub', turn_id: data?.turn_id } };
    }
    if (kind === 'task-chat-history') return { messages: [] };
    if (kind === 'agent-core') {
      return { core: dshMode ? 'dsh' : 'builtin', dsh_cli_present: true,
        profile: 'bba-audit', provider: 'bba-local', model: 'fake-tool-model' };
    }
    if (kind === 'dsh-start') {
      if (dshFailStart) throw new Error('dsh_start_refused');
      dshAlive = true;
      return { ready: true, server_info: { name: 'stub' }, pid: 1 };
    }
    if (kind === 'dsh-prompt') {
      const text = String(data?.text || '').slice(0, 40);
      const emit = (event) => { dshEmitted += 1; if (eventSink) eventSink({ type: 'dsh', event }); };
      setTimeout(() => emit({ type: 'tool/call', data: { callId: 'c1', name: 'bba_audit_status', arguments: '{}' } }), 30);
      setTimeout(() => emit({ type: 'tool/result', data: { message: { toolCallId: 'c1',
        content: [{ type: 'text', text: '{"reachable":true}' }] } } }), 60);
      const tail = dshSlow ? 2500 : 90;
      setTimeout(() => emit({ type: 'assistant/message', data: { message: { role: 'assistant',
        content: [{ type: 'text', text: '审计服务可达（DSH 内核）：' + text }] } } }), 90);
      setTimeout(() => emit({ type: 'turn/end', data: { reason: { kind: 'completed' } } }), tail + 30);
      return { messageId: 'stub-message-1' };
    }
    if (kind === 'dsh-stop') return { stopped: true };
    if (kind === 'dsh-state') return { running: dshAlive, pid: 1 };
    if (kind === 'dsh-approval') {
      approvals.push({ request_id: data?.request_id, outcome: data?.outcome });
      return { requestId: data?.request_id, outcome: data?.outcome };
    }
    if (kind === 'dsh-resume') return {};
    if (kind === 'capability-inventory') return { schema: 'synthetic', gaps: [] };
    return undefined;
  },
  onEvent(callback) { eventSink = callback; return () => { eventSink = null; }; },
  calls() { return calls.slice(); },
});
