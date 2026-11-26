'use strict';
// Host side of the fixture-only stdio relay. The task and scope are captured
// by the caller and cannot be chosen by the container's request.
const { spawn } = require('node:child_process');
const readline = require('node:readline');

async function startFixtureBudgetRelay(container, consumeScopeRequest) {
  if (!/^bba-host-proxy-[0-9]+-[a-z0-9]+$/.test(container) || typeof consumeScopeRequest !== 'function')
    throw Error('fixture_budget_relay_configuration_invalid');
  const child = spawn('docker', ['exec', '-i', container, 'node', '/app/scope-budget-agent.cjs'],
    { windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
  child.stderr.resume();
  child.stdin.on('error', () => {});
  let ready = false, ended = false, closing = false, active = 0;
  const lines = readline.createInterface({ input: child.stdout, crlfDelay: Infinity });
  const started = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(Error('fixture_budget_relay_timeout')), 8000);
    child.once('error', () => { clearTimeout(timer); reject(Error('fixture_budget_relay_spawn_failed')); });
    child.once('exit', () => { ended = true; if (!ready) { clearTimeout(timer); reject(Error('fixture_budget_relay_exited')); } });
    lines.on('line', line => {
      if (line.length > 4096) { child.kill(); return; }
      let message; try { message = JSON.parse(line); } catch { child.kill(); return; }
      if (message.type === 'ready' && !ready) { ready = true; clearTimeout(timer); resolve(); return; }
      const id = message.request_id;
      if (!ready || message.type !== 'reserve' || typeof id !== 'string' ||
          !/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(id) || active >= 8) { child.kill(); return; }
      active++;
      Promise.resolve().then(() => consumeScopeRequest(id)).then(receipt => {
        if (!ended) child.stdin.write(JSON.stringify({ request_id: id, receipt }) + '\n');
      }, () => { if (!ended) child.stdin.write(JSON.stringify({ request_id: id, error: 'budget_unavailable' }) + '\n'); })
        .finally(() => { active--; });
    });
  });
  try { await started; } catch (error) { child.kill(); throw error; }
  return { get healthy() { return ready && !ended && !closing && !child.killed && !child.stdin.destroyed && !child.stdout.destroyed; }, async close() {
    if (ended) return;
    closing = true;
    const exited = new Promise(resolve => child.once('exit', resolve));
    child.stdin.end();
    const timer = setTimeout(() => child.kill(), 5000);
    try { await exited; } finally { clearTimeout(timer); }
  } };
}
module.exports = { startFixtureBudgetRelay };
