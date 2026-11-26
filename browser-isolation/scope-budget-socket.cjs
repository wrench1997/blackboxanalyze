'use strict';
// Private fixture transport. Failure, timeout, malformed data or disconnect
// rejects the reservation; it never grants a request optimistically.
const net = require('node:net');

function createBudgetSocketClient(socketPath, { timeoutMs = 3000 } = {}) {
  if (typeof socketPath !== 'string' || !socketPath || socketPath.length > 240) throw Error('budget_socket_path_invalid');
  return requestId => new Promise((resolve, reject) => {
    const socket = net.createConnection(socketPath);
    let bytes = '', settled = false;
    const finish = (error, result) => {
      if (settled) return;
      settled = true; clearTimeout(timer); socket.destroy();
      if (error) reject(error); else resolve(result);
    };
    const timer = setTimeout(() => finish(Error('budget_socket_timeout')), timeoutMs);
    socket.once('connect', () => socket.write(JSON.stringify({ request_id: requestId }) + '\n'));
    socket.on('data', chunk => {
      bytes += chunk.toString('utf8');
      if (Buffer.byteLength(bytes) > 4096) return finish(Error('budget_socket_response_too_large'));
      const index = bytes.indexOf('\n');
      if (index < 0) return;
      try { finish(null, JSON.parse(bytes.slice(0, index))); }
      catch { finish(Error('budget_socket_response_invalid')); }
    });
    socket.once('error', () => finish(Error('budget_socket_unavailable')));
    socket.once('end', () => finish(Error('budget_socket_closed')));
  });
}
module.exports = { createBudgetSocketClient };
