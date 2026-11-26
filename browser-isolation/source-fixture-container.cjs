'use strict';
// Fixed local fixture only. The host receives raw bytes privately and must not
// put them into reports, logs, model prompts or task evidence.
const { createSourceScopeAdmission } = require('./source-scope.cjs');
const { captureNavigation } = require('./source-capture-session.cjs');
async function main() {
  const scheme = process.env.BBA_FIXTURE_SCHEME || 'http';
  if (!['http', 'https'].includes(scheme)) throw Error('fixture_scheme_invalid');
  const base = scheme === 'https' ? 'https://bba-target:8443' : 'http://bba-target:8080';
  const profile = process.env.BBA_FIXTURE_PROFILE || 'single';
  if (!['single', 'multi'].includes(profile)) throw Error('fixture_profile_invalid');
  const pagePath = profile === 'multi' ? '/multi-fixture' : '/';
  const scriptPaths = profile === 'multi' ? ['/fixture-a.js', '/fixture-b.js'] : ['/app.js'];
  const scopeAllows = createSourceScopeAdmission(JSON.parse(process.env.BBA_FIXTURE_SCOPE || '{}'));
  if (!scopeAllows(`${base}${pagePath}`) || scriptPaths.some(path => !scopeAllows(`${base}${path}`))) throw Error('fixture_scope_invalid');
  const pages = await (await fetch('http://127.0.0.1:9222/json/list')).json();
  const page = pages.find(row => row.type === 'page');
  if (!page) throw Error('cdp_page_missing');
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  const pending = new Map(), listeners = new Set();
  let id = 0;
  socket.addEventListener('message', event => {
    const msg = JSON.parse(event.data);
    if (msg.id && pending.has(msg.id)) {
      const waiter = pending.get(msg.id); pending.delete(msg.id);
      msg.error ? waiter.reject(Error('cdp_command_failed')) : waiter.resolve(msg.result);
    }
    if (msg.method) for (const listener of listeners) listener(msg.method, msg.params);
  });
  await new Promise((resolve, reject) => { socket.addEventListener('open', resolve, { once: true }); socket.addEventListener('error', reject, { once: true }); });
  const call = (method, params = {}) => new Promise((resolve, reject) => {
    const current = ++id; pending.set(current, { resolve, reject }); socket.send(JSON.stringify({ id: current, method, params }));
  });
  try {
    const captured = await captureNavigation({ call, subscribe: listener => { listeners.add(listener); return () => listeners.delete(listener); },
      target: `${base}${pagePath}`, allowsUrl: url => scopeAllows(url) && [pagePath, ...scriptPaths].some(path => url === `${base}${path}`) });
    const snapshot = captured.snapshot;
    const rows = snapshot.rows.filter(row => row.type === 'Script' && row.finished);
    if (rows.length !== scriptPaths.length || scriptPaths.some(path => !rows.some(row => row.path === path))) throw Error('fixture_script_observation_incomplete');
    const sources = captured.sources;
    if (sources.length !== scriptPaths.length || Object.values(captured.omissions).some(Boolean)) throw Error('fixture_script_observation_incomplete');
    const result = await call('Runtime.evaluate', { expression: `(() => {
      const nodes = [...document.scripts].filter(s => !s.hasAttribute('src'));
      if (nodes.length !== 1 || nodes[0].textContent.length > 262144) return null;
      const elements = [...document.querySelectorAll('*')];
      const dom = { element_count: elements.length, form_count: document.forms.length,
        control_count: document.querySelectorAll('input,textarea,select,button').length,
        link_count: document.querySelectorAll('a[href]').length, script_element_count: document.scripts.length,
        inline_event_handler_count: elements.reduce((n, el) => n + [...el.attributes].filter(a => /^on[a-z]+$/i.test(a.name)).length, 0) };
      return { loaded: window.__bbaFixtureScriptLoaded === true, scriptElements: document.scripts.length, inline: nodes[0].textContent, dom };
    })()`, returnByValue: true });
    if (typeof result.result?.value?.inline !== 'string' || Buffer.byteLength(result.result.value.inline, 'utf8') > 1048576)
      throw Error('fixture_inline_observation_incomplete');
    await captured.assertCurrent();
    if (profile === 'multi') {
      process.stdout.write(JSON.stringify({ sources, inline: result.result.value.inline, dom: result.result.value.dom,
        network: snapshot.rows.map(({ type, path, status, method }) => ({ type, path, status, method })), omitted: snapshot.omitted }));
      return;
    }
    const { path, source, bytes } = sources[0];
    process.stdout.write(JSON.stringify({ path, source, bytes,
      inline: result.result.value.inline, dom: result.result.value.dom, loaded: result.result?.value?.loaded === true, dom_script_elements: result.result?.value?.scriptElements,
      network: snapshot.rows.map(({ type, path, status, method }) => ({ type, path, status, method })),
      coverage: 'partial_external_response_fixture_only' }));
  } finally { socket.close(); }
}
main().catch(error => { process.stderr.write(String(error.message || error)); process.exitCode = 1; });
