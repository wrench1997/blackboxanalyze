'use strict';

// Regression: authorizedUrlInScope must enforce excluded_path_prefixes.
//
// Before this file existed, authorizedUrlInScope checked only origin and
// sensitive query names. Callers that relied on it as the sole gate were:
//   desktop/task-client.cjs:143          (task creation URL)
//   desktop/task-browser-session.cjs:59  (page navigation)
//   desktop/task-local-proxy.cjs:328     (upstream redirect target)
//   browser-isolation/source-scope.cjs:10
// The redirect path in task-local-proxy.cjs has no second path check, so an
// upstream 302 into an excluded prefix was admitted.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const {
  authorizedUrlInScope,
  buildPassiveWebScope,
  scopePathIsExcluded,
} = require('./authorized-web-scope.cjs');

function scopeWithExcluded(paths) {
  return buildPassiveWebScope({
    targetUrl: 'https://app.example.test/',
    authorizationReference: 'LOCAL-EXCLUDED-PATH-REGRESSION',
    dnsPins: ['93.184.216.34'],
    excludedPaths: paths,
  });
}

test('authorizedUrlInScope rejects a path inside an excluded prefix', () => {
  const scope = scopeWithExcluded(['/private']);
  assert.equal(authorizedUrlInScope('https://app.example.test/ok', scope), true);
  assert.equal(authorizedUrlInScope('https://app.example.test/private', scope), false);
  assert.equal(authorizedUrlInScope('https://app.example.test/private/x', scope), false);
  assert.equal(authorizedUrlInScope('https://app.example.test/private?q=1', scope), false);
});

test('authorizedUrlInScope rejects encoded, traversal and case aliases of an excluded prefix', () => {
  const scope = scopeWithExcluded(['/private']);
  for (const candidate of [
    'https://app.example.test/%70rivate/x',
    'https://app.example.test/PRIVATE/x',
    'https://app.example.test/Private/x',
    'https://app.example.test/a/../private/x',
    'https://app.example.test/./private/x',
    'https://app.example.test/private%2fx',
    'https://app.example.test/private;session=opaque/x',
    'https://app.example.test/%2Fprivate/x',
    'https://app.example.test/%2561dmin/../private/x',
  ]) {
    assert.equal(authorizedUrlInScope(candidate, scope), false, candidate);
  }
});

test('authorizedUrlInScope keeps admitting paths that only look like the excluded prefix', () => {
  const scope = scopeWithExcluded(['/admin/destructive']);
  for (const candidate of [
    'https://app.example.test/public/admin/destructive/run',
    'https://app.example.test/adminish/destructive/run',
    'https://app.example.test/admin',
    'https://app.example.test/',
  ]) {
    assert.equal(authorizedUrlInScope(candidate, scope), true, candidate);
  }
});

test('authorizedUrlInScope agrees with scopePathIsExcluded on the same path set', () => {
  const excluded = ['/admin/destructive', '/private'];
  const scope = scopeWithExcluded(excluded);
  const paths = [
    '/', '/ok', '/admin', '/admin/destructive', '/admin/destructive/run',
    '/private', '/private/x', '/%70rivate/x', '/a/../private/x',
    '/public/admin/destructive/run', '/adminish/destructive/run',
  ];
  for (const path of paths) {
    const expected = !scopePathIsExcluded(path, scope.excluded_path_prefixes);
    assert.equal(
      authorizedUrlInScope(`https://app.example.test${path}`, scope),
      expected,
      `${path}: authorizedUrlInScope must match scopePathIsExcluded`,
    );
  }
});

test('a scope with no excluded prefixes still admits every in-scope path', () => {
  const scope = scopeWithExcluded([]);
  assert.deepEqual(scope.excluded_path_prefixes, []);
  for (const path of ['/', '/ok', '/private/x', '/admin/destructive/run']) {
    assert.equal(authorizedUrlInScope(`https://app.example.test${path}`, scope), true, path);
  }
});

test('excluding the root prefix denies every path on the origin', () => {
  const scope = scopeWithExcluded(['/']);
  assert.equal(authorizedUrlInScope('https://app.example.test/', scope), false);
  assert.equal(authorizedUrlInScope('https://app.example.test/ok', scope), false);
});

test('excluded prefix enforcement does not weaken origin or query checks', () => {
  const scope = scopeWithExcluded(['/private']);
  assert.equal(authorizedUrlInScope('https://api.example.test/ok', scope), false);
  assert.equal(authorizedUrlInScope('https://app.example.test/?session=secret', scope), false);
  assert.equal(authorizedUrlInScope('not a url', scope), false);
});
