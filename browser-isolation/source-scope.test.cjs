'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { buildPassiveWebScope } = require('../desktop/authorized-web-scope.cjs');
const { createSourceScopeAdmission } = require('./source-scope.cjs');

test('source admission snapshots validated scope and rejects excluded or sensitive URLs', () => {
  const scope = buildPassiveWebScope({ targetUrl: 'https://example.test/', authorizationReference: 'TEST-LOCAL-SCOPE', dnsPins: ['192.0.2.1'], allowPrivateNetwork: true });
  scope.excluded_path_prefixes = ['/private'];
  const allowed = createSourceScopeAdmission(scope);
  scope.excluded_path_prefixes.length = 0;
  assert.equal(allowed('https://example.test/app.js?v=1'), true);
  for (const url of ['https://other.test/app.js', 'http://example.test/app.js', 'https://example.test/private/x.js',
    'https://example.test/%70rivate/x.js', 'https://example.test/app.js?token=secret', 'https://user@example.test/app.js'])
    assert.equal(allowed(url), false, url);
  assert.throws(() => createSourceScopeAdmission({}), /authorized_web_scope/);
});
