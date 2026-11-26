'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { attachTaskLocalProxySession } = require('./task-local-proxy-session.cjs');

function fixture({ failAt = null } = {}) {
  const calls = [];
  const session = {
    setCertificateVerifyProc(callback) { calls.push(['certificate', callback]); },
    async setProxy(config) {
      calls.push(['proxy', config]);
      if (failAt === 'setProxy') throw new Error('set_proxy_failed');
    },
    async forceReloadProxyConfig() {
      calls.push(['reload']);
      if (failAt === 'forceReloadProxyConfig') throw new Error('proxy_reload_failed');
    },
  };
  return { calls, session };
}

test('HTTP task session configures only the task-local forward proxy', async () => {
  const { calls, session } = fixture();
  const result = await attachTaskLocalProxySession(session, 'http://127.0.0.1:18761', { unscopedFixture: true });
  try {
    assert.equal(result.proxyConfigured, true);
    assert.equal(result.tlsTrustConfigured, false);
    assert.deepEqual(calls.map(([name]) => name), ['proxy', 'reload']);
    assert.equal(result.proxy.getSnapshot().transport_mode, 'http_forward_only');
  } finally {
    await result.proxy.close();
  }
});

test('HTTPS task session trusts the exact ephemeral leaf before setting Chromium proxy', async () => {
  const { calls, session } = fixture();
  const result = await attachTaskLocalProxySession(session, 'https://127.0.0.1:19793', { unscopedFixture: true });
  try {
    assert.equal(result.proxyConfigured, true);
    assert.equal(result.tlsTrustConfigured, true);
    assert.deepEqual(calls.map(([name]) => name), ['certificate', 'proxy', 'reload']);
    assert.equal(typeof calls[0][1], 'function');
    assert.equal(result.proxy.getSnapshot().transport_mode, 'https_connect_mitm');
    assert.equal(result.proxy.getMitmTrustReceipt().trust_scope, 'task_session_exact_leaf');
  } finally {
    await result.proxy.close();
  }
});

test('a failed task proxy setup removes temporary session trust and closes proxy', async () => {
  const { calls, session } = fixture({ failAt: 'forceReloadProxyConfig' });
  await assert.rejects(() => attachTaskLocalProxySession(session, 'https://127.0.0.1:19793', { unscopedFixture: true }), /proxy_reload_failed/);
  assert.deepEqual(calls.map(([name]) => name), ['certificate', 'proxy', 'reload', 'certificate']);
  assert.equal(calls.at(-1)[1], null);
});

test('HTTPS proxy E2E checks rendered DOM geometry without screenshot capture', () => {
  const e2ePath = path.join(__dirname, 'e2e', 'task-local-proxy-https-session', 'main.cjs');
  const source = fs.readFileSync(e2ePath, 'utf8');
  assert.doesNotMatch(source, /\b(?:capturePage|toPNG)\s*\(/);
  assert.match(source, /uiLayoutPass/);
  assert.match(source, /screenshot_capture_api_calls:\s*0/);
  assert.match(source, /screenshot_artifact_count:\s*0/);
});
