'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const path = require('node:path');
const readline = require('node:readline');
const { spawn } = require('node:child_process');
const { buildPassiveWebScope } = require('../desktop/authorized-web-scope.cjs');

function request(proxyPort, url, method = 'GET') {
  return new Promise((resolve, reject) => {
    const req = http.request({ host: '127.0.0.1', port: proxyPort, path: url, method, headers: { host: new URL(url).host } }, res => {
      res.resume(); res.on('end', () => resolve(res.statusCode)); res.on('error', reject);
    });
    req.on('error', reject); req.end();
  });
}

test('experimental HTTP scope pins the target and refuses excluded paths, writes, sensitive queries and exhausted budget', { timeout: 20000 }, async () => {
  const seen = [];
  const target = http.createServer((req, res) => { seen.push({ path: req.url, host: req.headers.host }); res.end('ok'); });
  await new Promise(resolve => target.listen(0, '127.0.0.1', resolve));
  const targetPort = target.address().port;
  const origin = `http://fixture.test:${targetPort}`;
  const scope = buildPassiveWebScope({ targetUrl: origin, authorizationReference: 'LOCAL-FIXTURE-ONLY',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true });
  scope.excluded_path_prefixes = ['/private']; scope.max_requests = 1;
  const child = spawn(process.execPath, [path.join(__dirname, 'proxy.cjs')], { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, PORT: '0', TARGET_HOST: 'fixture.test', TARGET_PORT: String(targetPort), TARGET_SCHEME: 'http',
      BBA_EXPERIMENTAL_HTTP_SCOPE: JSON.stringify(scope) } });
  try {
    const port = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('proxy_start_timeout')), 5000);
      readline.createInterface({ input: child.stdout }).once('line', line => { clearTimeout(timer); try { resolve(JSON.parse(line).port); } catch (e) { reject(e); } });
      child.once('exit', code => { clearTimeout(timer); reject(Error(`proxy_exited_${code}`)); });
    });
    for (const [url, method] of [[`${origin}/private/a`, 'GET'], [`${origin}/%70rivate/a`, 'GET'],
      [`${origin}/public?token=fixture`, 'GET'], [`${origin}/public`, 'POST'], [`http://elsewhere.test:${targetPort}/`, 'GET']])
      assert.equal(await request(port, url, method), 403);
    assert.equal(await request(port, `${origin}/public`), 200);
    assert.equal(await request(port, `${origin}/public`), 403);
    assert.deepEqual(seen, [{ path: '/public', host: `fixture.test:${targetPort}` }]);
  } finally {
    if (child.exitCode === null) { const exited = new Promise(resolve => child.once('exit', resolve)); child.kill(); await exited; }
    target.closeAllConnections(); await new Promise(resolve => target.close(resolve));
  }
});

test('experimental HTTP proxy terminates oversized responses', { timeout: 20000 }, async () => {
  const target = http.createServer((_req, res) => res.end('0123456789abcdef'));
  await new Promise(resolve => target.listen(0, '127.0.0.1', resolve));
  const targetPort = target.address().port, origin = `http://fixture.test:${targetPort}`;
  const scope = buildPassiveWebScope({ targetUrl: origin, authorizationReference: 'LOCAL-FIXTURE-ONLY',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true });
  scope.max_response_body_bytes = 8;
  const child = spawn(process.execPath, [path.join(__dirname, 'proxy.cjs')], { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, PORT: '0', TARGET_HOST: 'fixture.test', TARGET_PORT: String(targetPort), TARGET_SCHEME: 'http',
      BBA_EXPERIMENTAL_HTTP_SCOPE: JSON.stringify(scope) } });
  try {
    const port = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('proxy_start_timeout')), 5000);
      readline.createInterface({ input: child.stdout }).once('line', line => { clearTimeout(timer); try { resolve(JSON.parse(line).port); } catch (e) { reject(e); } });
      child.once('exit', code => { clearTimeout(timer); reject(Error(`proxy_exited_${code}`)); });
    });
    const result = await new Promise(resolve => {
      let data = '';
      const req = http.get({ host: '127.0.0.1', port, path: `${origin}/`, headers: { host: `fixture.test:${targetPort}` } }, res => {
        res.on('data', chunk => { data += chunk; });
        res.on('end', () => resolve({ complete: true, data }));
        res.on('aborted', () => resolve({ complete: false, data }));
        res.on('error', () => resolve({ complete: false, data }));
      });
      req.on('error', () => resolve({ complete: false, data }));
    });
    assert.equal(result.complete, false);
    assert.ok(result.data.length <= 8);
  } finally {
    if (child.exitCode === null) { const exited = new Promise(resolve => child.once('exit', resolve)); child.kill(); await exited; }
    target.closeAllConnections(); await new Promise(resolve => target.close(resolve));
  }
});

test('stalled or truncated upstream releases the scope slot and does not report a complete response', { timeout: 15000 }, async () => {
  const target = http.createServer((req, res) => {
    if (req.url === '/stall') return;
    if (req.url === '/truncated') { res.writeHead(200, { 'content-length': '100' }); res.write('short'); return setTimeout(() => res.destroy(), 20); }
    res.end('ok');
  });
  await new Promise(resolve => target.listen(0, '127.0.0.1', resolve));
  const targetPort = target.address().port, origin = `http://fixture.test:${targetPort}`;
  const scope = buildPassiveWebScope({ targetUrl: origin, authorizationReference: 'LOCAL-FIXTURE-ONLY', dnsPins: ['127.0.0.1'], allowPrivateNetwork: true });
  scope.max_concurrency = 1;
  const child = spawn(process.execPath, [path.join(__dirname, 'proxy.cjs')], { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, PORT: '0', TARGET_HOST: 'fixture.test', TARGET_PORT: String(targetPort), TARGET_SCHEME: 'http',
      BBA_EXPERIMENTAL_TIMEOUT_MS: '200', BBA_EXPERIMENTAL_HTTP_SCOPE: JSON.stringify(scope) } });
  try {
    const port = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('proxy_start_timeout')), 5000);
      readline.createInterface({ input: child.stdout }).once('line', line => { clearTimeout(timer); try { resolve(JSON.parse(line).port); } catch (e) { reject(e); } });
      child.once('exit', code => { clearTimeout(timer); reject(Error(`proxy_exited_${code}`)); });
    });
    const interrupted = url => new Promise(resolve => {
      const req = http.get({ host: '127.0.0.1', port, path: url, headers: { host: `fixture.test:${targetPort}` } }, res => {
        res.resume(); res.once('end', () => resolve(false)); res.once('aborted', () => resolve(true)); res.once('error', () => resolve(true));
      });
      req.once('error', () => resolve(true));
    });
    assert.equal(await interrupted(`${origin}/stall`), true);
    assert.equal(await request(port, `${origin}/ok`), 200);
    assert.equal(await interrupted(`${origin}/truncated`), true);
    assert.equal(await request(port, `${origin}/ok`), 200);
  } finally {
    if (child.exitCode === null) { const exited = new Promise(resolve => child.once('exit', resolve)); child.kill(); await exited; }
    target.closeAllConnections(); await new Promise(resolve => target.close(resolve));
  }
});
