'use strict';
// Fixed local paths only. Runs inside the disposable fixture browser.
const { createFixtureNavigationGuard } = require('./navigation-depth-fixture-guard.cjs');
async function main() {
  const pages = await (await fetch('http://127.0.0.1:9222/json/list')).json();
  const page = pages.find(item => item.type === 'page'); if (!page) throw Error('fixture_page_missing');
  const socket = new WebSocket(page.webSocketDebuggerUrl), pending = new Map(), listeners = new Set(); let id = 0;
  socket.addEventListener('message', event => {
    const msg = JSON.parse(event.data);
    if (msg.id && pending.has(msg.id)) { const item = pending.get(msg.id); pending.delete(msg.id); msg.error ? item.reject(Error('cdp_error')) : item.resolve(msg.result); }
    if (msg.method) for (const listener of listeners) listener(msg.method, msg.params);
  });
  await new Promise((resolve, reject) => { socket.addEventListener('open', resolve, { once: true }); socket.addEventListener('error', reject, { once: true }); });
  const call = (method, params = {}) => new Promise((resolve, reject) => { const n = ++id; pending.set(n, { resolve, reject }); socket.send(JSON.stringify({ id: n, method, params })); });
  const subscribe = listener => { listeners.add(listener); return () => listeners.delete(listener); };
  await call('Page.enable');
  const frameId = (await call('Page.getFrameTree')).frameTree.frame.id;
  const guard = await createFixtureNavigationGuard({ call, subscribe, frameId, maxDepth: 1 });
  const navigate = async url => {
    let listener; const loaded = new Promise(resolve => { listener = method => { if (method === 'Page.loadEventFired') resolve(); }; listeners.add(listener); });
    try { await call('Page.navigate', { url }); await Promise.race([loaded, new Promise((_, reject) => setTimeout(() => reject(Error('fixture_navigation_timeout')), 10000))]); }
    finally { listeners.delete(listener); }
  };
  try {
    await navigate('http://bba-target:8080/');
    await navigate('http://bba-target:8080/ok');
    await call('Runtime.evaluate', { expression: "setTimeout(() => location.assign('/ok?from_script=1'), 0); 'queued'", returnByValue: true });
    const deadline = Date.now() + 10000;
    while (!guard.state().blocked && Date.now() < deadline) await new Promise(resolve => setTimeout(resolve, 20));
    const state = guard.state();
    if (state.count !== 2 || state.blocked !== 1 || state.failed) throw Error('fixture_navigation_guard_failed');
    process.stdout.write(JSON.stringify(state));
  } finally { await guard.close(); socket.close(); }
}
main().catch(error => { process.stderr.write(String(error.message || error)); process.exitCode = 1; });
