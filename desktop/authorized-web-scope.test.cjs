'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const {
  authorizedScopeMatches,
  authorizedUrlInScope,
  buildPassiveWebScope,
  createPassiveWebScope,
  isSensitiveQueryName,
  isLoopbackAddress,
  isPrivateOrSpecialAddress,
  scopePathIsExcluded,
  validatePassiveWebScope,
} = require('./authorized-web-scope.cjs');

test('an explicitly authorized exact origin becomes a DNS-pinned passive contract', () => {
  const scope = buildPassiveWebScope({
    targetUrl: 'https://app.example.com/login',
    authorizationReference: 'SEC-2026-1042',
    dnsPins: ['93.184.216.34'],
  });
  assert.equal(scope.mode, 'production_passive');
  assert.equal(scope.base_origins[0], 'https://app.example.com:443');
  assert.deepEqual(scope.redirect_origins, scope.base_origins);
  assert.deepEqual(scope.dns_pins[scope.base_origins[0]], ['93.184.216.34']);
  assert.equal(scope.allow_private_network, false);
  assert.equal(authorizedScopeMatches(scope, 'https://app.example.com'), true);
  assert.equal(authorizedUrlInScope('https://app.example.com/other', scope), true);
  assert.equal(authorizedUrlInScope('https://api.example.com/', scope), false);
  assert.equal(authorizedUrlInScope('https://app.example.com/?session=secret', scope), false);
  assert.equal(validatePassiveWebScope(scope).authorization_reference, 'SEC-2026-1042');
});

test('sensitive query aliases are recognized without rejecting harmless substrings', () => {
  const scope = buildPassiveWebScope({
    targetUrl: 'https://app.example.com/',
    authorizationReference: 'SEC-QUERY-NAMES',
    dnsPins: ['93.184.216.34'],
  });
  const sensitive = [
    'refresh-token', 'auth_token', 'client-secret', 'session_id',
    'X-Amz-Signature', 'X-Amz-Security-Token', 'apiKey', 'privateKey',
    'csrfToken', 'ａｕｔｈ＿ｔｏｋｅｎ', 't.o.k.e.n', 'to\u0000ken', 's.e.c.r.e.t',
  ];
  for (const name of sensitive) {
    assert.equal(isSensitiveQueryName(name), true, `${name} must be sensitive`);
    assert.equal(authorizedUrlInScope(`https://app.example.com/?${encodeURIComponent(name)}=opaque`, scope), false);
    assert.throws(() => buildPassiveWebScope({
      targetUrl: `https://app.example.com/?${encodeURIComponent(name)}=opaque`,
      authorizationReference: 'SEC-QUERY-NAMES',
      dnsPins: ['93.184.216.34'],
    }), /sensitive_query_blocked/);
  }
  for (const name of ['author', 'tokenized', 'session_view', 'token_type', 'cookie_consent', 'search', 'page']) {
    assert.equal(isSensitiveQueryName(name), false, `${name} is a harmless name`);
    assert.equal(authorizedUrlInScope(`https://app.example.com/?${name}=opaque`, scope), true);
  }
});

test('canonical origin preserves public IPv6 authority syntax', () => {
  const scope = buildPassiveWebScope({
    targetUrl: 'https://[2606:4700:4700::1111]/',
    authorizationReference: 'SEC-IPV6-1',
    dnsPins: ['2606:4700:4700::1111'],
  });
  assert.equal(scope.base_origins[0], 'https://[2606:4700:4700::1111]:443');
  assert.equal(authorizedScopeMatches(scope, 'https://[2606:4700:4700::1111]'), true);
});

test('private and loopback destinations require the intended explicit path', async () => {
  assert.throws(() => buildPassiveWebScope({
    targetUrl: 'https://app.example.com/', authorizationReference: 'SEC-1', dnsPins: ['10.0.0.5'],
  }), /private_address_requires_acknowledgement/);
  // Loopback is refused without the acknowledgement, and accepted with it -- the same rule as
  // RFC1918. It used to be an unconditional ban, which made a local target unreachable even
  // after the operator had explicitly said the host was theirs.
  assert.throws(() => buildPassiveWebScope({
    targetUrl: 'http://127.0.0.1:18761/', authorizationReference: 'SEC-1', dnsPins: ['127.0.0.1'],
  }), /private_address_requires_acknowledgement/);
  const loopbackAcknowledged = buildPassiveWebScope({
    targetUrl: 'http://127.0.0.1:18761/', authorizationReference: 'SEC-1',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true,
  });
  assert.equal(loopbackAcknowledged.base_origins[0], 'http://127.0.0.1:18761');
  assert.equal(loopbackAcknowledged.allow_private_network, true);
  await assert.rejects(() => createPassiveWebScope({
    targetUrl: 'https://app.example.com/', authorizationReference: 'SEC-1',
    resolveHost: async () => [{ address: '10.0.0.5', family: 4 }],
  }), /private_address_requires_acknowledgement/);
  const localFixture = await createPassiveWebScope({
    targetUrl: 'http://fixture.test:18761/candidate', authorizationReference: 'LAB-1',
    allowPrivateNetwork: true,
    resolveHost: async hostname => {
      assert.equal(hostname, 'fixture.test');
      return [{ address: '127.0.0.1', family: 4 }];
    },
  });
  assert.equal(localFixture.allow_private_network, true);
  assert.deepEqual(localFixture.dns_pins[localFixture.base_origins[0]], ['127.0.0.1']);
});

test('contracts reject unknown permissions, non-passive modes, and widened origins', () => {
  const scope = buildPassiveWebScope({
    targetUrl: 'http://fixture.test:18761/', authorizationReference: 'LAB-2',
    dnsPins: ['127.0.0.1'], allowPrivateNetwork: true,
  });
  assert.throws(() => validatePassiveWebScope({ ...scope, wildcard: true }), /schema_invalid/);
  assert.throws(() => validatePassiveWebScope({ ...scope, mode: 'production_safe_verify' }), /schema_invalid/);
  assert.throws(() => validatePassiveWebScope({ ...scope, redirect_origins: ['http://other.test:18761'] }), /origin_invalid/);
});

test('excluded paths normalize encoded prefixes and recognize ambiguous path aliases', () => {
  const scope = buildPassiveWebScope({
    targetUrl: 'http://fixture.test:18761/',
    authorizationReference: 'LAB-EXCLUDED-PATH-NORMALIZATION',
    dnsPins: ['127.0.0.1'],
    allowPrivateNetwork: true,
  });
  scope.excluded_path_prefixes = ['/%61dmin//destructive/', '/admin/destructive'];
  const normalized = validatePassiveWebScope(scope);
  assert.deepEqual(normalized.excluded_path_prefixes, ['/admin/destructive']);
  for (const candidate of [
    '/admin/destructive/run',
    '/admin%2Fdestructive/run',
    '/%2Fadmin/destructive/run',
    '/%61dmin/destructive/run',
    '/%2561dmin/destructive/run',
    '/public%2f..%2fadmin%2fdestructive/run',
    '/admin;session=opaque/destructive/run',
    '/ADMIN/destructive/run',
  ]) {
    assert.equal(scopePathIsExcluded(candidate, normalized.excluded_path_prefixes), true, candidate);
  }
  for (const candidate of ['/public/admin/destructive/run', '/adminish/destructive/run'])
    assert.equal(scopePathIsExcluded(candidate, normalized.excluded_path_prefixes), false, candidate);
  assert.throws(() => validatePassiveWebScope({
    ...normalized, excluded_path_prefixes: ['/admin/../public'],
  }), /excluded_path/);
});

test('IPv6 textual aliases cannot hide loopback from passive scope pin checks', () => {
  const loopbackAliases = [
    '0:0:0:0:0:0:0:1',
    '::7f00:1',
    '::ffff:7f00:1',
    '0:0:0:0:0:ffff:7f00:1',
    '0:0:0:0:0:ffff:127.0.0.1',
  ];
  for (const address of loopbackAliases) {
    assert.equal(isPrivateOrSpecialAddress(address), true, `${address} must be special`);
    assert.equal(isLoopbackAddress(address), true, `${address} must be loopback`);
    assert.throws(() => buildPassiveWebScope({
      targetUrl: 'http://app.example.com/',
      authorizationReference: 'SEC-IPV6-LOOPBACK',
      dnsPins: [address],
    }), /private_address_requires_acknowledgement/);
    // Acknowledged, the pin is accepted: the alias is still recognised as loopback (asserted
    // above), it is just no longer an unconditional refusal. The point of this test is that the
    // alias cannot *hide* from the check, and that is what the two assertions above and below
    // establish.
    const acknowledged = buildPassiveWebScope({
      targetUrl: 'http://app.example.com/',
      authorizationReference: 'SEC-IPV6-LOOPBACK',
      dnsPins: [address],
      allowPrivateNetwork: true,
    });
    assert.deepEqual(acknowledged.dns_pins[acknowledged.base_origins[0]], [address]);
  }

  const persistedScope = buildPassiveWebScope({
    targetUrl: 'http://app.example.com/',
    authorizationReference: 'SEC-PERSISTED-SCOPE',
    dnsPins: ['93.184.216.34'],
  });
  persistedScope.dns_pins[persistedScope.base_origins[0]] = ['0:0:0:0:0:0:0:1'];
  assert.throws(() => validatePassiveWebScope(persistedScope), /private_address_requires_acknowledgement/);
});

test('IPv4-mapped public IPv6 pin remains usable without private-network acknowledgement', () => {
  const scope = buildPassiveWebScope({
    targetUrl: 'http://app.example.com/',
    authorizationReference: 'SEC-IPV6-PUBLIC',
    dnsPins: ['::ffff:808:808'],
  });
  assert.deepEqual(scope.dns_pins[scope.base_origins[0]], ['::ffff:808:808']);
  assert.equal(isPrivateOrSpecialAddress('::ffff:808:808'), false);
  assert.equal(isPrivateOrSpecialAddress('2001:0db8::1'), true);
  assert.equal(isPrivateOrSpecialAddress('3fff:0000::1'), true);
  assert.equal(isPrivateOrSpecialAddress('fc00::1'), true);
  assert.equal(isPrivateOrSpecialAddress('fe80::1'), true);
  assert.equal(isPrivateOrSpecialAddress('fec0::1'), true);
  assert.equal(isPrivateOrSpecialAddress('ff02::1'), true);
  assert.equal(isPrivateOrSpecialAddress('100::1'), true);
  assert.equal(isPrivateOrSpecialAddress('2001:2::1'), true);
  assert.equal(isPrivateOrSpecialAddress('2606:4700:4700::1111'), false);
});
