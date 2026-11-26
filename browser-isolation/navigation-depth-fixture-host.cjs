'use strict';
const { spawn } = require('node:child_process');
const readline = require('node:readline');

async function startFixtureNavigationGuard(container, maxDepth, onFailure, { consumeNavigation = null, scopeId = null } = {}) {
  if (!/^(?:bba-host-browser-[0-9]+-[a-z0-9]+|bba-https-browser-[a-f0-9]{12})$/.test(container) || !Number.isSafeInteger(maxDepth) || maxDepth < 1 || maxDepth > 4 || typeof onFailure !== 'function')
    throw Error('fixture_navigation_guard_configuration_invalid');
  if ((consumeNavigation !== null && typeof consumeNavigation !== 'function') ||
      (consumeNavigation && !/^[0-9a-f-]{36}$/i.test(scopeId || ''))) throw Error('fixture_navigation_guard_configuration_invalid');
  const child = spawn('docker', ['exec', '-i', '-e', `BBA_FIXTURE_MAX_DEPTH=${maxDepth}`,
    ...(consumeNavigation ? ['-e', 'BBA_FIXTURE_DURABLE_NAVIGATION=1'] : []), container, 'node', '/app/navigation-depth-fixture-daemon.cjs'],
    { windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
  child.stderr.resume(); child.stdin.on('error', () => {});
  let ready = false, ended = false, closing = false, waiting = null, active = 0;
  const lines = readline.createInterface({ input: child.stdout, crlfDelay: Infinity });
  lines.on('line', line => {
    if (!ready) return;
    let message; try { message = JSON.parse(line); } catch { child.kill(); return; }
    if (message?.type === 'reserve-navigation') {
      const id = message.request_id;
      if (!consumeNavigation || typeof id !== 'string' || !/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(id) || active >= 8) { child.kill(); return; }
      active++;
      Promise.resolve().then(() => consumeNavigation(id)).then(receipt => {
        const valid = receipt && receipt.scope_id === scopeId && receipt.request_id === id && receipt.duplicate === false &&
          Number.isSafeInteger(receipt.scope_navigations_used) && receipt.scope_navigations_used >= 1 && receipt.scope_navigations_used <= maxDepth + 1 &&
          receipt.scope_navigations_remaining === maxDepth + 1 - receipt.scope_navigations_used;
        if (!ended && !closing) child.stdin.write(JSON.stringify({ request_id: id, ok: Boolean(valid) }) + '\n');
      }, () => { if (!ended && !closing) child.stdin.write(JSON.stringify({ request_id: id, ok: false }) + '\n'); }).finally(() => { active--; });
      return;
    }
    if (!waiting) { child.kill(); return; }
    const current = waiting; waiting = null; clearTimeout(current.timer);
    current.resolve(message);
  });
  try {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('fixture_navigation_guard_timeout')), 10000);
      child.once('error', () => { clearTimeout(timer); reject(Error('fixture_navigation_guard_spawn_failed')); });
      child.once('close', () => { ended = true; clearTimeout(timer); if (waiting) { clearTimeout(waiting.timer); waiting.reject(Error('fixture_navigation_guard_exited')); waiting = null; } if (!ready) reject(Error('fixture_navigation_guard_exited')); else if (!closing) onFailure(); });
      lines.once('line', line => { clearTimeout(timer); if (line !== '{"ready":true}') return reject(Error('fixture_navigation_guard_invalid')); ready = true; resolve(); });
    });
  } catch (error) { child.kill(); throw error; }
  return {
    get healthy() { return ready && !ended && !closing && !child.killed && !child.stdin.destroyed; },
    async status() {
      if (!this.healthy || waiting) throw Error('fixture_navigation_guard_unavailable');
      const response = new Promise((resolve, reject) => {
        const timer = setTimeout(() => { waiting = null; reject(Error('fixture_navigation_status_timeout')); }, 5000);
        waiting = { resolve, reject, timer };
      });
      child.stdin.write('status\n'); return response;
    },
    // Only exposed through the private fixture host for fault injection.
    injectDisconnect() { if (!ended) child.kill(); },
    async close() {
      if (ended) return;
      closing = true; const exited = new Promise(resolve => child.once('close', resolve));
      child.stdin.end(); const timer = setTimeout(() => child.kill(), 5000);
      try { await exited; } finally { clearTimeout(timer); }
    },
  };
}
module.exports = { startFixtureNavigationGuard };
