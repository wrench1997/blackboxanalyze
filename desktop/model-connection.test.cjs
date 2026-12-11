'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const mc = require('./model-connection.cjs');

function readPatch(patch) {
  const text = fs.readFileSync(patch, 'utf8');
  fs.rmSync(path.dirname(patch), { recursive: true, force: true });
  return text;
}

test('writeProviderPatch writes the server window, not a hard-coded 128000', () => {
  const text = readPatch(mc.writeProviderPatch('http://127.0.0.1:8861/v1', 'DeepSeek-V4-Flash-0731', 65536));
  assert.ok(text.includes('contextWindow: 65536'), text);
  assert.ok(text.includes('maxTokens: 8192'), text);
  assert.ok(!text.includes('128000'), 'must not fall back to the old hard-coded window');
});

test('writeProviderPatch caps output budget below the window', () => {
  // Regression: with only contextWindow set, the kernel falls back to a 128000
  // output budget and computes min(window - prompt, 128000). At a 33783-token
  // prompt on a 65536 window that is 31754 requested against 65536 total --
  // one over, because the prompt estimate is off by one. Capping maxTokens
  // keeps the budget off the edge regardless of estimation error.
  const text = readPatch(mc.writeProviderPatch('http://127.0.0.1:8861/v1', 'DeepSeek-V4-Flash-0731', 65536));
  const m = text.match(/maxTokens:\s*(\d+)/);
  assert.ok(m, text);
  assert.ok(Number(m[1]) <= 8192, 'maxTokens must stay well under the window');
  assert.ok(Number(m[1]) < 65536);
});

test('writeProviderPatch caps maxTokens at the window for tiny windows', () => {
  const text = readPatch(mc.writeProviderPatch('http://127.0.0.1:8861/v1', 'DeepSeek-V4-Flash-0731', 4096));
  assert.ok(text.includes('contextWindow: 4096'), text);
  assert.ok(text.includes('maxTokens: 4096'), text);
});
test('writeProviderPatch omits contextWindow when the server did not report one', () => {
  // Asserting a window nobody observed is how the 128000 bug happened: the
  // kernel budgets output against it and the server rejects the request.
  const text = readPatch(mc.writeProviderPatch('http://127.0.0.1:8861/v1', 'DeepSeek-V4-Flash-0731', null));
  assert.equal(text.includes('contextWindow'), false, text);
});

test('writeProviderPatch rejects garbage window values instead of writing them', () => {
  for (const bad of [0, -1, NaN, 'abc', undefined]) {
    const text = readPatch(mc.writeProviderPatch('http://127.0.0.1:8861/v1', 'DeepSeek-V4-Flash-0731', bad));
    assert.equal(text.includes('contextWindow'), false, 'window ' + String(bad) + ' must be omitted');
  }
});

test('probeContextWindow reads max_model_len from /models', async () => {
  const http = require('node:http');
  const server = http.createServer((req, res) => {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({
      object: 'list',
      data: [
        { id: 'other-model', max_model_len: 8192 },
        { id: 'DeepSeek-V4-Flash-0731', max_model_len: 65536 },
      ],
    }));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    const { port } = server.address();
    const value = await mc.probeContextWindow('http://127.0.0.1:' + port + '/v1', '', 'DeepSeek-V4-Flash-0731');
    assert.equal(value, 65536);
  } finally {
    server.close();
  }
});

test('probeContextWindow returns null when the endpoint reports nothing', async () => {
  const http = require('node:http');
  const server = http.createServer((req, res) => {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ object: 'list', data: [{ id: 'DeepSeek-V4-Flash-0731' }] }));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    const { port } = server.address();
    const value = await mc.probeContextWindow('http://127.0.0.1:' + port + '/v1', '', 'DeepSeek-V4-Flash-0731');
    assert.equal(value, null);
  } finally {
    server.close();
  }
});

test('probeContextWindow returns null for an unreachable endpoint', async () => {
  const value = await mc.probeContextWindow('http://127.0.0.1:1/v1', '', 'DeepSeek-V4-Flash-0731');
  assert.equal(value, null);
});
