'use strict';
// Runs only inside the proxy fixture container. It exposes a private Unix
// socket and relays reservations to its host-owned stdio process.
const readline = require('node:readline');
const { createBudgetSocketServer } = require('./scope-budget-server.cjs');
const socketPath = '/tmp/bba-fixture-budget.sock';
const pending = new Map();
let closed = false;
const input = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
input.on('line', line => {
  if (line.length > 4096) return;
  let message; try { message = JSON.parse(line); } catch { return; }
  const item = pending.get(message?.request_id);
  if (!item) return;
  pending.delete(message.request_id); clearTimeout(item.timer);
  if (message.error) item.reject(Error('budget_unavailable')); else item.resolve(message.receipt);
});
const server = createBudgetSocketServer({ socketPath, consumeScopeRequest: requestId => new Promise((resolve, reject) => {
  if (closed || pending.has(requestId) || pending.size >= 8) return reject(Error('budget_unavailable'));
  const timer = setTimeout(() => { pending.delete(requestId); reject(Error('budget_unavailable')); }, 2500);
  pending.set(requestId, { resolve, reject, timer });
  process.stdout.write(JSON.stringify({ type: 'reserve', request_id: requestId }) + '\n');
}) });
input.on('close', () => {
  closed = true;
  for (const item of pending.values()) { clearTimeout(item.timer); item.reject(Error('budget_unavailable')); }
  pending.clear();
  void server.close().finally(() => process.exit(0));
});
server.start().then(() => process.stdout.write(JSON.stringify({ type: 'ready' }) + '\n'))
  .catch(() => { process.stderr.write('budget_agent_start_failed\n'); process.exitCode = 1; input.close(); });
