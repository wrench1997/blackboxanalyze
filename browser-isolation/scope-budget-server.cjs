'use strict';
// Fixture adapter for a task API budget callback. It exposes no arbitrary URL,
// task or scope selection to the client; those are fixed by the caller.
const net = require('node:net');

function createBudgetSocketServer({ socketPath, consumeScopeRequest }) {
  if (typeof socketPath !== 'string' || !socketPath || socketPath.length > 240 || typeof consumeScopeRequest !== 'function')
    throw Error('budget_socket_configuration_invalid');
  const server = net.createServer(socket => {
    let text = '', handled = false;
    socket.setTimeout(4000, () => socket.destroy());
    socket.on('error', () => {});
    socket.on('data', async chunk => {
      if (handled) return;
      text += chunk.toString('utf8');
      if (Buffer.byteLength(text) > 4096) { handled = true; socket.destroy(); return; }
      const index = text.indexOf('\n');
      if (index < 0) return;
      handled = true;
      try {
        const data = JSON.parse(text.slice(0, index));
        if (!data || Object.keys(data).join(',') !== 'request_id' ||
            typeof data.request_id !== 'string' || !/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(data.request_id))
          throw Error('budget_request_invalid');
        const receipt = await consumeScopeRequest(data.request_id);
        if (!socket.destroyed) socket.end(JSON.stringify(receipt) + '\n');
      } catch { if (!socket.destroyed) socket.end(JSON.stringify({ error: 'budget_unavailable' }) + '\n'); }
    });
  });
  server.maxConnections = 32;
  return { server, start: () => new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(socketPath, () => { server.removeListener('error', reject); resolve(); });
  }), close: () => new Promise(resolve => server.close(resolve)) };
}
module.exports = { createBudgetSocketServer };
