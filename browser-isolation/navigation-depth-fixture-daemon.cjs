'use strict';
// Fixture-only long-lived CDP owner. EOF closes the session; the host must
// treat any disconnect as loss of protection and close the browser.
const readline = require('node:readline');
const { randomUUID } = require('node:crypto');
const { createFixtureNavigationGuard } = require('./navigation-depth-fixture-guard.cjs');
const { createFixturePopupGuard } = require('./popup-fixture-guard.cjs');
async function main() {
  const maxDepth = Number(process.env.BBA_FIXTURE_MAX_DEPTH);
  const durable = process.env.BBA_FIXTURE_DURABLE_NAVIGATION === '1';
  const reservations = new Map();
  const lines = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  let guard, popupGuard;
  lines.on('line', line => {
    if (line === 'status') { if (guard && popupGuard) process.stdout.write(JSON.stringify({ navigation: guard.state(), popup: popupGuard.state() }) + '\n'); return; }
    let message; try { message = JSON.parse(line); } catch { return; }
    const item = reservations.get(message?.request_id); if (!item) return;
    reservations.delete(message.request_id); clearTimeout(item.timer);
    if (message.ok === true) item.resolve(); else item.reject(Error('fixture_navigation_budget_denied'));
  });
  const reserveNavigation = durable ? () => new Promise((resolve, reject) => {
    if (reservations.size >= 8) return reject(Error('fixture_navigation_budget_busy'));
    const requestId = randomUUID(), timer = setTimeout(() => { reservations.delete(requestId); reject(Error('fixture_navigation_budget_timeout')); }, 2500);
    reservations.set(requestId, { resolve, reject, timer });
    process.stdout.write(JSON.stringify({ type: 'reserve-navigation', request_id: requestId }) + '\n');
  }) : null;
  const pages = await (await fetch('http://127.0.0.1:9222/json/list')).json();
  const page = pages.find(item => item.type === 'page'); if (!page) throw Error('fixture_page_missing');
  const socket = new WebSocket(page.webSocketDebuggerUrl), pending = new Map(), listeners = new Set(); let id = 0;
  socket.addEventListener('message', event => {
    const msg = JSON.parse(event.data);
    if (msg.id && pending.has(msg.id)) { const item = pending.get(msg.id); pending.delete(msg.id); msg.error ? item.reject(Error('cdp_error')) : item.resolve(msg.result); }
    if (msg.method) for (const listener of listeners) listener(msg.method, msg.params);
  });
  socket.addEventListener('close', () => process.exit(1));
  await new Promise((resolve, reject) => { socket.addEventListener('open', resolve, { once: true }); socket.addEventListener('error', reject, { once: true }); });
  const call = (method, params = {}) => new Promise((resolve, reject) => { const n = ++id; pending.set(n, { resolve, reject }); socket.send(JSON.stringify({ id: n, method, params })); });
  const subscribe = listener => { listeners.add(listener); return () => listeners.delete(listener); };
  await call('Page.enable');
  const frameId = (await call('Page.getFrameTree')).frameTree.frame.id;
  guard = await createFixtureNavigationGuard({ call, subscribe, frameId, maxDepth, reserveNavigation, onFailure: () => process.exit(1) });
  const version = await (await fetch('http://127.0.0.1:9222/json/version')).json();
  const browserSocket = new WebSocket(version.webSocketDebuggerUrl), browserPending = new Map(), browserListeners = new Set(); let browserId = 0;
  browserSocket.addEventListener('message', event => {
    const msg = JSON.parse(event.data);
    if (msg.id && browserPending.has(msg.id)) { const item = browserPending.get(msg.id); browserPending.delete(msg.id); msg.error ? item.reject(Error('cdp_error')) : item.resolve(msg.result); }
    if (msg.method) for (const listener of browserListeners) listener(msg.method, msg.params, msg.sessionId);
  });
  browserSocket.addEventListener('close', () => process.exit(1));
  await new Promise((resolve, reject) => { browserSocket.addEventListener('open', resolve, { once: true }); browserSocket.addEventListener('error', reject, { once: true }); });
  const browserCall = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    const n = ++browserId; browserPending.set(n, { resolve, reject }); browserSocket.send(JSON.stringify({ id: n, method, params, ...(sessionId ? { sessionId } : {}) }));
  });
  popupGuard = await createFixturePopupGuard({ call: browserCall, mainTargetId: page.id,
    subscribe: listener => { browserListeners.add(listener); return () => browserListeners.delete(listener); }, onFailure: () => process.exit(1) });
  process.stdout.write('{"ready":true}\n');
  await new Promise(resolve => lines.once('close', resolve));
  for (const item of reservations.values()) { clearTimeout(item.timer); item.reject(Error('fixture_navigation_budget_disconnected')); }
  reservations.clear();
  await popupGuard.close(); await guard.close(); browserSocket.close(); socket.close();
}
main().catch(() => { process.stderr.write('fixture_navigation_guard_failed'); process.exitCode = 1; });
