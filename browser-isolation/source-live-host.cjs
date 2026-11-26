'use strict';
// Fixture-only owner for the container-local observation process. No source is
// logged; the caller receives it only over the private child-process pipe.
const { spawn } = require('node:child_process');
const readline = require('node:readline');

async function startFixtureLiveObserver(container, scope) {
  if (!/^(?:bba-host-browser-[0-9]+-[a-z0-9]+|bba-https-browser-[a-f0-9]{12})$/.test(container) || !scope || typeof scope !== 'object')
    throw Error('fixture_observer_configuration_invalid');
  const child = spawn('docker', ['exec', '-i', '-e', `BBA_FIXTURE_SCOPE=${JSON.stringify(scope)}`, container,
    'node', '/app/source-live-fixture-agent.cjs'], { windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
  child.stderr.resume(); child.stdin.on('error', () => {});
  let ready = false, ended = false, closing = false, waiter = null;
  const lines = readline.createInterface({ input: child.stdout, crlfDelay: Infinity });
  const rejectWaiter = () => { if (waiter) { const current = waiter; waiter = null; current.reject(Error('fixture_observer_unavailable')); } };
  child.on('error', rejectWaiter);
  child.on('close', () => { ended = true; rejectWaiter(); });
  lines.on('line', line => {
    if (line.length > 9437184 || !waiter) { child.kill(); rejectWaiter(); return; }
    const current = waiter; waiter = null;
    try { current.resolve(JSON.parse(line)); } catch { current.reject(Error('fixture_observer_invalid_response')); child.kill(); }
  });
  function receive() {
    if (waiter || ended || closing) throw Error('fixture_observer_unavailable');
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => { waiter = null; child.kill(); reject(Error('fixture_observer_timeout')); }, 15000);
      waiter = { resolve: value => { clearTimeout(timer); resolve(value); }, reject: error => { clearTimeout(timer); reject(error); } };
    });
  }
  try {
    const initial = await receive();
    if (initial?.ready !== true || Object.keys(initial).length !== 1) throw Error('fixture_observer_not_ready');
    ready = true;
  } catch (error) { child.kill(); throw error; }
  return {
    get healthy() { return ready && !ended && !closing && !child.killed && !child.stdin.destroyed; },
    async snapshot() {
      if (!this.healthy) throw Error('fixture_observer_unavailable');
      const result = receive(); child.stdin.write('snapshot\n');
      return result;
    },
    async close() {
      if (ended) return;
      closing = true; rejectWaiter();
      const exited = new Promise(resolve => child.once('close', resolve));
      child.stdin.end(); const timer = setTimeout(() => child.kill(), 5000);
      try { await exited; } finally { clearTimeout(timer); }
    },
  };
}
module.exports = { startFixtureLiveObserver };
