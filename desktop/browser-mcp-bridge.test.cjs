'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const net = require('node:net');
const { BrowserMcpServer } = require('./browser-mcp.cjs');
const { startBrowserMcpBridge, callBrowserMcpBridge } = require('./browser-mcp-bridge.cjs');

test('Windows named-pipe bridge authenticates local MCP calls and removes only its own config', {
  skip: process.platform !== 'win32' ? 'Windows named-pipe acceptance runs on Windows.' : false,
}, async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-browser-mcp-bridge-test-'));
  const configPath = path.join(root, 'bridge.json');
  const server = new BrowserMcpServer({
    status: async () => ({ status: 'ready', loopback_only: true }),
    openLocal: async url => ({ status: 'opened', url }),
    readPage: async () => ({ status: 'observed' }),
    click: async value => ({ status: 'clicked', name: value.name }),
    fillText: async () => ({ status: 'filled', value_returned: false }),
    back: async () => ({ status: 'back' }),
  });
  let bridge, hostCloseCount = 0;
  try {
    await assert.rejects(callBrowserMcpBridge('browser_status', {}, { configPath }),
      error => error.message === 'browser_bridge_unavailable');
    bridge = await startBrowserMcpBridge(server, { configPath, onHostClose: () => { hostCloseCount++; } });
    const config = JSON.parse(await fs.readFile(configPath, 'utf8'));
    assert.equal(config.schema, 'bba-browser-mcp-bridge-v1');
    assert.equal(config.pipe_name.startsWith('\\\\.\\pipe\\bba-browser-'), true);
    assert.match(config.token, /^[A-Za-z0-9_-]{43}$/);

    const result = await callBrowserMcpBridge('browser_status', {}, { configPath });
    assert.deepEqual(result, { status: 'ready', loopback_only: true });
    assert.deepEqual(await callBrowserMcpBridge('__bba_host_close__', {}, { configPath }), { status: 'closing' });
    await new Promise(resolve => setTimeout(resolve, 35));
    assert.equal(hostCloseCount, 1);

    const response = await new Promise((resolve, reject) => {
      const socket = net.createConnection({ path: config.pipe_name });
      let buffer = '';
      socket.once('error', reject);
      socket.on('data', chunk => {
        buffer += chunk.toString('utf8');
        const newline = buffer.indexOf('\n');
        if (newline >= 0) { resolve(JSON.parse(buffer.slice(0, newline))); socket.destroy(); }
      });
      socket.once('connect', () => socket.write(`${JSON.stringify({
        id: 'bad-token', token: 'incorrect', tool: 'browser_status', arguments: {},
      })}\n`));
    });
    assert.equal(response.error, 'bridge_auth_or_shape_rejected');
    assert.equal(JSON.stringify(response).includes(config.token), false);

    await bridge.close();
    bridge = null;
    await assert.rejects(fs.access(configPath));
  } finally {
    await bridge?.close();
    await fs.rm(root, { recursive: true, force: true });
  }
});
