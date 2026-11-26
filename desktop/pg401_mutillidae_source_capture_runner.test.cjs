'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { classifyRequest, localOrigin, responseType } = require('./pg401_mutillidae_source_capture_runner.cjs');

test('accepts the isolated loopback port used by the desktop BrowserSourceCapture policy', () => {
  assert.equal(localOrigin('http://127.0.0.1:19793'), 'http://127.0.0.1:19793');
  assert.equal(localOrigin('http://127.0.0.1:54321'), null);
  assert.equal(localOrigin('http://localhost:19793'), null);
  assert.equal(localOrigin('https://127.0.0.1:19793'), null);
});

test('permits only the root document and same-origin static GETs', () => {
  const origin = 'http://127.0.0.1:19793';
  assert.equal(classifyRequest('GET', `${origin}/`, origin), 'document_root');
  assert.equal(classifyRequest('GET', `${origin}/assets/main.js`, origin), 'asset_script');
  assert.equal(classifyRequest('POST', `${origin}/`, origin), 'method');
  assert.equal(classifyRequest('GET', `${origin}/index.php?x=1`, origin), 'query_or_fragment');
  assert.equal(classifyRequest('GET', 'https://example.invalid/main.js', origin), 'external');
});

test('classifies Electron webRequest and CDP response header shapes', () => {
  assert.equal(responseType({ 'content-type': ['text/html; charset=utf-8'] }), 'html');
  assert.equal(responseType({ 'Content-Type': [{ value: 'application/javascript' }] }), 'javascript');
  assert.equal(responseType({ 'content-type': ['application/json'] }), 'json');
  assert.equal(responseType({ 'content-type': ['application/octet-stream'] }), 'other');
  assert.equal(responseType({}), 'unknown');
});
