'use strict';
// Experimental local fixture only. The real production gate remains closed.
const fs = require('node:fs');
const net = require('node:net');
const { X509Certificate, createHash } = require('node:crypto');
const { TaskLocalProxy } = require('/desktop/task-local-proxy.cjs');

async function main() {
  const scope = JSON.parse(process.env.BBA_FIXTURE_SCOPE || '{}');
  const origin = 'https://bba-target:8443';
  if (scope?.base_origins?.length !== 1 || scope.base_origins[0] !== origin ||
      scope.authorization_reference !== 'LOCAL-HTTPS-FIXTURE') throw Error('fixture_scope_invalid');
  const socket = process.env.BBA_FIXTURE_BUDGET_SOCKET;
  if (socket && socket !== '/tmp/bba-fixture-budget.sock') throw Error('fixture_budget_socket_invalid');
  const consumeScopeRequest = socket ? require('./scope-budget-socket.cjs').createBudgetSocketClient(socket) : null;
  const proxy = new TaskLocalProxy(origin, { scopeContract: scope, upstreamTrustedCa: fs.readFileSync('/cert/ca.pem'), consumeScopeRequest });
  await proxy.start();
  const key = new X509Certificate(proxy.mitmCertificate.certPem).publicKey.export({ type: 'spki', format: 'der' });
  const spki = createHash('sha256').update(key).digest('base64');
  const server = net.createServer(client => {
    const local = net.connect(proxy.getSnapshot().local_port, '127.0.0.1');
    client.on('error', () => local.destroy()); local.on('error', () => client.destroy());
    client.pipe(local); local.pipe(client);
  });
  await new Promise((resolve, reject) => { server.once('error', reject); server.listen(3128, '0.0.0.0', resolve); });
  process.stdout.write(JSON.stringify({ ready: true, spki }) + '\n');
  process.on('SIGTERM', () => { server.close(); void proxy.close().finally(() => process.exit(0)); });
}
main().catch(() => { process.stderr.write('fixture_proxy_failed'); process.exitCode = 1; });
