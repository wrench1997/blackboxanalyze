'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const net = require('node:net');
const path = require('node:path');
const readline = require('node:readline');
const { spawn } = require('node:child_process');

function startProxy(targetPort, scheme) {
  const child = spawn(process.execPath, [path.join(__dirname, 'proxy.cjs')], { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, PORT: '0', TARGET_HOST: '127.0.0.1', TARGET_PORT: String(targetPort), TARGET_SCHEME: scheme } });
  const ready = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(Error('proxy_start_timeout')), 5000);
    readline.createInterface({ input: child.stdout }).once('line', line => { clearTimeout(timer); try { resolve(JSON.parse(line).port); } catch (e) { reject(e); } });
    child.once('error', reject);
    child.once('exit', code => { clearTimeout(timer); reject(Error(`proxy_exited_${code}`)); });
  });
  return { child, ready };
}
function request(port, target, headers = {}) {
  return new Promise((resolve, reject) => {
    const req = http.get({ host: '127.0.0.1', port, path: target, headers: { host: new URL(target).host, ...headers } }, response => { response.resume(); response.on('end', () => resolve(response.statusCode)); });
    req.on('error', reject);
  });
}
function connect(port, targetPort) {
  return new Promise((resolve, reject) => {
    const socket = net.connect(port, '127.0.0.1'); let data = '';
    const timer = setTimeout(() => { socket.destroy(); reject(Error('proxy_connect_timeout')); }, 5000);
    socket.on('connect', () => socket.write(`CONNECT 127.0.0.1:${targetPort} HTTP/1.1\r\nHost: 127.0.0.1:${targetPort}\r\n\r\n`));
    socket.on('data', chunk => { data += chunk; if (data.includes('\r\n\r\n')) socket.destroy(); });
    socket.on('error', error => { if (error.code !== 'ECONNRESET') reject(error); });
    socket.on('close', () => { clearTimeout(timer); resolve(data.startsWith('HTTP/1.1 200')); });
  });
}

test('HTTP proxy never turns into a tunnel; HTTPS proxy never forwards plaintext HTTP', { timeout: 20000 }, async () => {
  const target = http.createServer((_req, res) => res.end('fixture'));
  await new Promise(resolve => target.listen(0, '127.0.0.1', resolve));
  const targetPort = target.address().port;
  const plain = startProxy(targetPort, 'http');
  const tls = startProxy(targetPort, 'https');
  try {
    const [plainPort, tlsPort] = await Promise.all([plain.ready, tls.ready]);
    const url = `http://127.0.0.1:${targetPort}/fixture`;
    assert.equal(await request(plainPort, url), 200);
    assert.equal(await connect(plainPort, targetPort), false);
    assert.equal(await request(tlsPort, url), 403);
    assert.equal(await connect(tlsPort, targetPort), true);
  } finally {
    for (const proxy of [plain, tls]) {
      const exited = new Promise(resolve => proxy.child.once('exit', resolve));
      proxy.child.kill(); await exited;
    }
    target.closeAllConnections(); await new Promise(resolve => target.close(resolve));
  }
});

test('HTTP proxy blocks virtual-host confusion and does not forward proxy credentials', { timeout: 20000 }, async () => {
  const received = [];
  const target = http.createServer((req, res) => { received.push(req.headers); res.end('fixture'); });
  await new Promise(resolve => target.listen(0, '127.0.0.1', resolve));
  const targetPort = target.address().port;
  const proxy = startProxy(targetPort, 'http');
  try {
    const port = await proxy.ready;
    const url = `http://127.0.0.1:${targetPort}/fixture`;
    assert.equal(await request(port, url, { host: 'other.example' }), 403);
    assert.equal(await request(port, `http://user:secret@127.0.0.1:${targetPort}/fixture`), 403);
    assert.equal(await request(port, url, { 'proxy-authorization': 'fixture-secret', 'proxy-connection': 'keep-alive' }), 200);
    assert.equal(received.length, 1);
    assert.equal(received[0].host, `127.0.0.1:${targetPort}`);
    assert.equal(received[0]['proxy-authorization'], undefined);
    assert.equal(received[0]['proxy-connection'], undefined);
  } finally {
    const exited = new Promise(resolve => proxy.child.once('exit', resolve));
    proxy.child.kill(); await exited;
    target.closeAllConnections(); await new Promise(resolve => target.close(resolve));
  }
});
