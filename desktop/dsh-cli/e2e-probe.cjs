'use strict';
// End-to-end: start the kernel, send one real prompt, confirm a model reply.
const path = require('node:path');
const os = require('node:os');
const { createDshBridge } = require('../dsh-bridge.cjs');
const CLI = path.resolve(__dirname, 'node_modules', '.bin', 'dsh.cmd');
const BUDGET = Number(process.env.E2E_BUDGET_MS || 180000);
const watchdog = setTimeout(() => { console.log('VERDICT=timeout'); process.exit(124); }, BUDGET);
watchdog.unref?.();
(async () => {
  const bridge = createDshBridge({
    dshCli: CLI, profile: 'bba-audit', provider: 'bba-local',
    model: 'DeepSeek-V4-Flash-0731', cwd: os.tmpdir(), timeoutMs: 120000, approvalRequests: true,
  });
  let reply = '';
  let tools = [];
  bridge.onEvent((e) => {
    if (e.type === 'bridge/stderr') { const t = String(e.text||''); if (t.includes('warning') || t.includes('failed to import')) console.log('STDERR', t.slice(0,300)); return; }
    if (e.type === 'session/event') {
      const d = e.data || {};
      if (d.type === 'assistant/message') { const c = d.message?.content; if (typeof c === 'string') reply += c; }
      if (d.type === 'tool/call') tools.push(d.name || d.tool);
    }
  });
  try {
    await bridge.start();
    console.log('STARTED');
    await bridge.prompt('只回复两个字：收到。不要调用任何工具。');
    for (let i = 0; i < 120 && !reply; i++) await new Promise(r => setTimeout(r, 1000));
    console.log('REPLY_LEN', reply.length);
    console.log('REPLY', JSON.stringify(reply.slice(0, 200)));
    console.log('TOOLS', JSON.stringify(tools));
    console.log(reply.length > 0 ? 'VERDICT=ok' : 'VERDICT=no_reply');
  } catch (err) {
    console.log('FAIL', err && err.message);
    console.log('VERDICT=failed');
  } finally {
    try { await bridge.close(); } catch {}
    clearTimeout(watchdog);
    process.exit(0);
  }
})();