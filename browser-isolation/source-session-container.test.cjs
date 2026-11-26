'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const { buildPassiveWebScope } = require('../desktop/authorized-web-scope.cjs');

test('generic session rejects an out-of-scope target before contacting CDP', () => {
  const scope = buildPassiveWebScope({ targetUrl: 'http://bba-target:8080/', authorizationReference: 'TEST-LOCAL-SCOPE',
    dnsPins: ['172.20.0.2'], allowPrivateNetwork: true });
  const result = spawnSync(process.execPath, [path.join(__dirname, 'source-session-container.cjs')], { encoding: 'utf8', windowsHide: true,
    env: { ...process.env, BBA_SOURCE_SCOPE: JSON.stringify(scope), BBA_SOURCE_TARGET: 'http://outside.test/private?token=secret' } });
  assert.notEqual(result.status, 0);
  assert.equal(result.stdout, '');
  assert.equal(result.stderr, 'source_session_capture_failed');
});
