'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');
const readline = require('node:readline');
const { randomUUID } = require('node:crypto');
const { spawn } = require('node:child_process');
const { buildPassiveWebScope } = require('../desktop/authorized-web-scope.cjs');
const { TaskClient } = require('../desktop/task-client.cjs');
const { createTaskServiceOwner } = require('../desktop-tauri/bridge/task-service-owner.cjs');
const { createBudgetSocketServer } = require('./scope-budget-server.cjs');

function proxy(scope, socketPath) {
  const origin = new URL(scope.base_origins[0]);
  const child = spawn(process.execPath, [path.join(__dirname, 'proxy.cjs')], { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, PORT: '0', TARGET_HOST: origin.hostname, TARGET_PORT: origin.port, TARGET_SCHEME: 'http',
      BBA_EXPERIMENTAL_HTTP_SCOPE: JSON.stringify(scope), BBA_EXPERIMENTAL_BUDGET_SOCKET: socketPath } });
  const ready = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(Error('proxy_start_timeout')), 5000);
    readline.createInterface({ input: child.stdout }).once('line', line => { clearTimeout(timer); try { resolve(JSON.parse(line).port); } catch (e) { reject(e); } });
    child.once('exit', code => { clearTimeout(timer); reject(Error(`proxy_exited_${code}`)); });
  });
  return { child, ready, async close() { if (child.exitCode === null) { const done = new Promise(resolve => child.once('exit', resolve)); child.kill(); await done; } } };
}
function request(port, url) {
  return new Promise((resolve, reject) => {
    http.get({ host: '127.0.0.1', port, path: url, headers: { host: new URL(url).host } }, res => { res.resume(); res.on('end', () => resolve(res.statusCode)); }).on('error', reject);
  });
}

test('task API budget survives proxy restart and broker failure denies before target contact', { timeout: 90000 }, async () => {
  const python = process.env.BBA_TEST_PYTHON;
  assert.ok(python, 'BBA_TEST_PYTHON is required');
  const root = path.resolve(__dirname, '..'), dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-budget-api-'));
  const db = 'sqlite:///' + path.join(dir, 'tasks.sqlite').replaceAll('\\', '/');
  const previousInit = process.env.BBA_TAURI_INIT_NEW_DATABASE;
  const previousProvider = process.env.BBA_DEEPSEEK_PROVIDER;
  process.env.BBA_TAURI_INIT_NEW_DATABASE = '1'; delete process.env.BBA_DEEPSEEK_PROVIDER;
  const owner = createTaskServiceOwner({ python, runner: path.join(root, 'desktop-tauri/backend/task_service_runner.py'), cwd: root, databaseUrl: db });
  let count = 0, broker = null, activeProxy = null;
  const target = http.createServer((_req, res) => { count++; res.end('ok'); });
  await new Promise(resolve => target.listen(0, '127.0.0.1', resolve));
  const origin = `http://fixture.test:${target.address().port}`;
  const socketPath = process.platform === 'win32' ? `\\\\.\\pipe\\bba-budget-${randomUUID()}` : path.join(dir, 'budget.sock');
  try {
    const service = await owner.start(), client = new TaskClient(service.origin, service.fetcher);
    const scope = buildPassiveWebScope({ targetUrl: origin, authorizationReference: 'LOCAL-FIXTURE-ONLY',
      dnsPins: ['127.0.0.1'], allowPrivateNetwork: true });
    scope.max_requests = 2;
    const task = await client.create(origin + '/', scope, 'website_only');
    broker = createBudgetSocketServer({ socketPath, consumeScopeRequest: id => client.consumeScopeRequest(task.id, scope.scope_id, id) });
    await broker.start();
    activeProxy = proxy(scope, socketPath);
    assert.equal(await request(await activeProxy.ready, origin + '/ok'), 200);
    await activeProxy.close();
    activeProxy = proxy(scope, socketPath);
    const port = await activeProxy.ready;
    assert.equal(await request(port, origin + '/ok'), 200);
    assert.equal(await request(port, origin + '/ok'), 403);
    assert.equal((await client.scopeBudget(task.id, scope.scope_id)).scope_requests_used, 2);
    assert.equal(count, 2);
    await activeProxy.close(); activeProxy = null;
    await broker.close(); broker = null;
    activeProxy = proxy(scope, socketPath);
    assert.equal(await request(await activeProxy.ready, origin + '/ok'), 403);
    assert.equal(count, 2);
  } finally {
    if (activeProxy) await activeProxy.close();
    if (broker) await broker.close();
    await owner.close(); target.closeAllConnections(); await new Promise(resolve => target.close(resolve));
    if (previousInit === undefined) delete process.env.BBA_TAURI_INIT_NEW_DATABASE; else process.env.BBA_TAURI_INIT_NEW_DATABASE = previousInit;
    if (previousProvider === undefined) delete process.env.BBA_DEEPSEEK_PROVIDER; else process.env.BBA_DEEPSEEK_PROVIDER = previousProvider;
  }
});
