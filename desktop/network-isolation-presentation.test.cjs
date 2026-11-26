'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { NETWORK_ISOLATION, isLoopbackAutomationOrigin, statusForOrigin } = require('./network-isolation-presentation.js');

test('browser isolation is labelled HTTP/WS only, never full network isolation', () => {
  assert.equal(NETWORK_ISOLATION.scope, 'http_ws_only');
  assert.equal(NETWORK_ISOLATION.non_http_egress, 'unverified');
  assert.equal(NETWORK_ISOLATION.external_automation_allowed, false);
  assert.match(NETWORK_ISOLATION.label, /HTTP\/WS/);
  assert.match(NETWORK_ISOLATION.label, /UDP 未隔离/);
  assert.match(NETWORK_ISOLATION.detail, /WebRTC UDP/);
  assert.doesNotMatch(NETWORK_ISOLATION.label, /外部网络已阻断/);
});

test('only the four loopback fixture origins may start browser automation', () => {
  for (const origin of ['http://127.0.0.1:18761', 'http://127.0.0.1:18762', 'http://127.0.0.1:19791', 'http://127.0.0.1:19793', 'https://127.0.0.1:19793']) {
    assert.equal(isLoopbackAutomationOrigin(origin), true, origin);
    assert.equal(statusForOrigin(origin).automation_allowed, true, origin);
    assert.equal(statusForOrigin(origin).target_kind, 'local_fixture', origin);
  }
  for (const origin of ['http://127.0.0.1:9999', 'http://localhost:19793', 'https://example.test', 'http://127.0.0.1:19793/path', 'http://127.0.0.1:19793/?x=1', 'not a url']) {
    assert.equal(isLoopbackAutomationOrigin(origin), false, origin);
    const status = statusForOrigin(origin);
    assert.equal(status.automation_allowed, false, origin);
    assert.equal(status.blocked_code, 'external_browser_automation_requires_network_isolation', origin);
    assert.equal(status.target_kind, 'external_authorized', origin);
  }
});
