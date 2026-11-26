'use strict';
// Probe: does the standalone CLI complete the bridge's JSON-RPC handshake?
// Hard watchdog so a hang can never masquerade as "still running".
const path = require('node:path');
const os = require('node:os');
const { createDshBridge } = require('../dsh-bridge.cjs');

const CLI = process.env.PROBE_CLI || path.resolve(__dirname, 'node_modules', '.bin', 'dsh.cmd');
const BUDGET_MS = Number(process.env.PROBE_BUDGET_MS || 90000);

const watchdog = setTimeout(() => {
  console.log('VERDICT=timeout');
  process.exit(124);
}, BUDGET_MS);
watchdog.unref?.();

(async () => {
  const bridge = createDshBridge({
    dshCli: CLI,
    profile: process.env.PROBE_PROFILE || 'bba-audit',
    provider: process.env.PROBE_PROVIDER || 'bba-local',
    model: process.env.PROBE_MODEL || 'DeepSeek-V4-Flash-0731',
    cwd: os.tmpdir(),
    timeoutMs: 60000,
    approvalRequests: true,
  });
  bridge.onEvent((e) => {
    if (e.type === 'bridge/stderr') { console.log('STDERR', e.text); return; }
    console.log('EVENT', e.type, JSON.stringify(e.data || e.serverInfo || '').slice(0, 300));
  });
  try {
    const result = await bridge.start();
    console.log('INIT_OK', JSON.stringify(result).slice(0, 500));
    console.log('VERDICT=ok');
  } catch (err) {
    console.log('INIT_FAIL', err && err.message);
    console.log('VERDICT=failed');
  } finally {
    try { await bridge.close(); } catch (e) { console.log('CLOSE_ERR', e && e.message); }
    clearTimeout(watchdog);
    process.exit(0);
  }
})();


