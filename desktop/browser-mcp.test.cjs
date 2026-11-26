'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { BrowserMcpServer, TOOLS, loopbackTarget } = require('./browser-mcp.cjs');

function fakeBrowser(overrides = {}) {
  const calls = [];
  const browser = {
    status: async () => ({ status: 'ready', browser_visible: true }),
    openLocal: async url => { calls.push(['openLocal', url]); return { status: 'opened' }; },
    readPage: async () => ({ status: 'observed', content_untrusted: true }),
    click: async value => { calls.push(['click', value]); return { status: 'clicked' }; },
    fillText: async value => { calls.push(['fillText', value]); return { status: 'filled', value_returned: false }; },
    back: async () => ({ status: 'back' }),
    ...overrides,
  };
  return { browser, calls };
}

async function initialize(server) {
  return server.handleMessage({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} });
}

async function call(server, name, args, id = 2) {
  return server.handleMessage({ jsonrpc: '2.0', id, method: 'tools/call', params: { name, arguments: args } });
}

function resultJson(response) {
  return JSON.parse(response.result.content[0].text);
}

test('browser MCP exposes a small DOM-first tool set without screen capture or arbitrary script execution', async () => {
  const { browser } = fakeBrowser();
  const server = new BrowserMcpServer(browser);
  const initialized = await initialize(server);
  assert.equal(initialized.result.serverInfo.name, 'blackboxanalyze-browser');
  assert.equal(initialized.result.capabilities.tools.listChanged, false);
  const listed = await server.handleMessage({ jsonrpc: '2.0', id: 2, method: 'tools/list' });
  const names = listed.result.tools.map(tool => tool.name);
  assert.deepEqual(names, [
    'browser_status', 'browser_open_local', 'browser_read_page',
    'browser_click', 'browser_fill_text', 'browser_back',
  ]);
  assert.ok(!names.some(name => /screenshot|javascript|evaluate|exec/i.test(name)));
  assert.match(initialized.result.instructions, /Only authorized local fixtures/);
});

test('opening validates exact loopback fixture policy before dispatch', async () => {
  assert.equal(loopbackTarget('http://127.0.0.1:18761/candidate?probe=one'),
    'http://127.0.0.1:18761/candidate?probe=one');
  for (const url of [
    'https://example.com/', 'http://localhost:18761/', 'http://127.0.0.1:18760/',
    'http://127.0.0.1:18761@evil.example/', 'javascript:alert(1)',
  ]) assert.throws(() => loopbackTarget(url));

  const { browser, calls } = fakeBrowser();
  const server = new BrowserMcpServer(browser);
  await initialize(server);
  const blocked = await call(server, 'browser_open_local', { url: 'https://example.com/' });
  assert.equal(blocked.result.isError, true);
  assert.equal(resultJson(blocked).failure_class, 'local_fixture_scope_required');
  assert.deepEqual(calls, []);
  const opened = await call(server, 'browser_open_local', { url: 'http://127.0.0.1:18761/' }, 3);
  assert.equal(opened.result.isError, false);
  assert.deepEqual(calls, [['openLocal', 'http://127.0.0.1:18761/']]);
});

test('click and fill require explicit local action confirmation and strict schemas', async () => {
  const { browser, calls } = fakeBrowser();
  const server = new BrowserMcpServer(browser);
  await initialize(server);
  let response = await call(server, 'browser_click', { role: 'button', name: 'Run' });
  assert.equal(response.result.isError, true);
  assert.equal(resultJson(response).failure_class, 'local_action_not_confirmed');
  response = await call(server, 'browser_click', {
    role: 'button', name: 'Run', confirm_local_action: true, unexpected: 'ignored?',
  }, 3);
  assert.equal(response.result.isError, true);
  response = await call(server, 'browser_click', {
    role: 'button', name: 'Run', confirm_local_action: true,
  }, 4);
  assert.equal(response.result.isError, false);
  response = await call(server, 'browser_fill_text', {
    label: 'Search', value: 'private input', confirm_local_action: true,
  }, 5);
  assert.equal(response.result.isError, false);
  assert.doesNotMatch(response.result.content[0].text, /private input/);
  assert.deepEqual(calls, [
    ['click', { role: 'button', name: 'Run' }],
    ['fillText', { label: 'Search', value: 'private input' }],
  ]);
});

test('tool errors do not leak stack traces or callback details', async () => {
  const { browser } = fakeBrowser({ readPage: async () => { throw new Error('EACCES D:\\private\\secret'); } });
  const server = new BrowserMcpServer(browser);
  await initialize(server);
  const response = await call(server, 'browser_read_page', {});
  assert.equal(response.result.isError, true);
  assert.equal(resultJson(response).failure_class, 'browser_operation_failed');
  assert.doesNotMatch(response.result.content[0].text, /private|secret|EACCES/);
});

test('requests before initialize are rejected and unknown tools stay inert', async () => {
  const { browser, calls } = fakeBrowser();
  const server = new BrowserMcpServer(browser);
  const premature = await server.handleMessage({ jsonrpc: '2.0', id: 1, method: 'tools/list' });
  assert.equal(premature.error.code, -32002);
  await initialize(server);
  const unknown = await call(server, 'browser_eval', { javascript: 'document.body.remove()' });
  assert.equal(unknown.result.isError, true);
  assert.equal(resultJson(unknown).failure_class, 'unknown_tool');
  assert.deepEqual(calls, []);
});

test('tool definitions advertise only bounded local fixture interaction', () => {
  const click = TOOLS.find(tool => tool.name === 'browser_click');
  const fill = TOOLS.find(tool => tool.name === 'browser_fill_text');
  assert.equal(click.inputSchema.additionalProperties, false);
  assert.deepEqual(click.inputSchema.required, ['role', 'name', 'confirm_local_action']);
  assert.equal(fill.inputSchema.properties.value.maxLength, 2048);
});
