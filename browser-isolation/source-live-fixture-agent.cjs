'use strict';
// Test-only stdio agent in the isolated browser container. Raw source is sent
// solely through the caller's private pipe; this process never navigates.
const readline = require('node:readline');
const { createSourceScopeAdmission } = require('./source-scope.cjs');
const { createLiveSourceObserver } = require('./source-live-observer.cjs');
const { readDomObservation } = require('./source-dom-observation.cjs');
const { randomUUID } = require('node:crypto');

async function main() {
  const allowsUrl = createSourceScopeAdmission(JSON.parse(process.env.BBA_FIXTURE_SCOPE || '{}'));
  const pages = await (await fetch('http://127.0.0.1:9222/json/list')).json();
  const page = pages.find(row => row.type === 'page');
  if (!page) throw Error('page_missing');
  const socket = new WebSocket(page.webSocketDebuggerUrl), pending = new Map(), listeners = new Set();
  let id = 0;
  socket.addEventListener('message', event => {
    const message = JSON.parse(event.data);
    if (message.id && pending.has(message.id)) {
      const waiter = pending.get(message.id); pending.delete(message.id);
      message.error ? waiter.reject(Error('cdp_failed')) : waiter.resolve(message.result);
    }
    if (message.method) for (const listener of listeners) listener(message.method, message.params);
  });
  await new Promise((resolve, reject) => { socket.addEventListener('open', resolve, { once: true }); socket.addEventListener('error', reject, { once: true }); });
  const call = (method, params = {}) => new Promise((resolve, reject) => {
    const current = ++id; pending.set(current, { resolve, reject }); socket.send(JSON.stringify({ id: current, method, params }));
  });
  const observer = await createLiveSourceObserver({ call, allowsUrl,
    subscribe: listener => { listeners.add(listener); return () => listeners.delete(listener); } });
  process.stdout.write('{"ready":true}\n');
  const lines = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  try {
    for await (const line of lines) {
      if (line !== 'snapshot') throw Error('invalid_command');
      const result = await observer.snapshot();
      const dom = await readDomObservation(call, { availableSlots: 32 - result.sources.length, usedBytes: result.totalBytes });
      await result.assertCurrent();
      const omitted = Object.values(result.omissions).reduce((sum, value) => sum + value, dom.omitted);
      process.stdout.write(JSON.stringify({ capture_id: randomUUID(), page_path: result.pagePath, sources: result.sources,
        inline: dom.inline, dom: dom.dom, omitted,
        network: result.snapshot.rows.map(({ type, path, status, method }) => ({ type, path, status, method })), coverage: result.coverage }) + '\n');
    }
  } finally { observer.close(); socket.close(); }
}
main().catch(() => { process.stderr.write('fixture_observer_failed'); process.exitCode = 1; });
