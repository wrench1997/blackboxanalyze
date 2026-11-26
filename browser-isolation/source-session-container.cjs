'use strict';
// Private container process: the owner supplies a task-bound scope and target.
// It emits raw source only on its private stdout and never persists or logs it.
const { createSourceScopeAdmission } = require('./source-scope.cjs');
const { captureNavigation } = require('./source-capture-session.cjs');
const { readDomObservation } = require('./source-dom-observation.cjs');
const { randomUUID } = require('node:crypto');

async function main() {
  const target = process.env.BBA_SOURCE_TARGET;
  const allowsUrl = createSourceScopeAdmission(JSON.parse(process.env.BBA_SOURCE_SCOPE || '{}'));
  if (typeof target !== 'string' || !allowsUrl(target)) throw Error('source_target_out_of_scope');
  const pages = await (await fetch('http://127.0.0.1:9222/json/list')).json();
  const page = pages.find(row => row.type === 'page');
  if (!page) throw Error('source_page_missing');
  const socket = new WebSocket(page.webSocketDebuggerUrl), pending = new Map(), listeners = new Set();
  let id = 0;
  socket.addEventListener('message', event => {
    const message = JSON.parse(event.data);
    if (message.id && pending.has(message.id)) {
      const waiter = pending.get(message.id); pending.delete(message.id);
      message.error ? waiter.reject(Error('source_cdp_failed')) : waiter.resolve(message.result);
    }
    if (message.method) for (const listener of listeners) listener(message.method, message.params);
  });
  await new Promise((resolve, reject) => { socket.addEventListener('open', resolve, { once: true }); socket.addEventListener('error', reject, { once: true }); });
  const call = (method, params = {}) => new Promise((resolve, reject) => {
    const current = ++id; pending.set(current, { resolve, reject }); socket.send(JSON.stringify({ id: current, method, params }));
  });
  try {
    const captured = await captureNavigation({ call, target, allowsUrl,
      subscribe: listener => { listeners.add(listener); return () => listeners.delete(listener); } });
    const value = await readDomObservation(call, { availableSlots: 32 - captured.sources.length, usedBytes: captured.totalBytes });
    await captured.assertCurrent();
    const omissions = Object.values(captured.omissions).reduce((sum, value) => sum + value, value.omitted);
    process.stdout.write(JSON.stringify({ capture_id: randomUUID(), page_path: captured.document.path, sources: captured.sources, inline: value.inline, dom: value.dom,
      omitted: omissions, network: captured.snapshot.rows.map(({ type, path, status, method }) => ({ type, path, status, method })),
      coverage: 'partial' }));
  } finally { socket.close(); }
}
main().catch(() => { process.stderr.write('source_session_capture_failed'); process.exitCode = 1; });
