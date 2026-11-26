'use strict';
// Unit tests for the cookie installer, using a fake cookie store.
//
// The real-partition behaviour is proved separately by
// `npm run test:session-cookie-partition`, which loads a loopback page inside
// the task partition and asks the fixture whether the cookie actually arrived.
// What this file pins down is the *contract* of the write: domain scoping
// happens before the store is touched, host-only cookies are not turned into
// domain cookies, and no value ever travels back out.

const test = require('node:test');
const assert = require('node:assert/strict');
const {
  installSessionCookies,
  countOriginCookies,
  normalizedOrigin,
  domainApplies,
} = require('./session-cookie-install.cjs');

function fakeStore({ rejectNames = [], rejectAll = false } = {}) {
  const writes = [];
  const stored = [];
  return {
    writes,
    stored,
    // Electron resolves with `undefined` and rejects on failure.  The fake
    // mirrors that exactly so a "return false means rejected" assumption cannot
    // creep back in.
    async set(details) {
      writes.push(details);
      if (rejectAll || rejectNames.includes(details.name)) {
        const error = new Error('rejected_by_cookie_store');
        error.code = 'rejected';
        throw error;
      }
      stored.push({
        name: details.name,
        value: details.value,
        domain: details.domain || new URL(details.url).hostname,
        path: details.path,
      });
    },
    async get() {
      return stored;
    },
    async flushStore() {
      this.flushed = true;
    },
  };
}

test('origin normalization accepts http(s) origins and rejects everything else', () => {
  assert.deepEqual(normalizedOrigin('http://127.0.0.1:19793'),
    { origin: 'http://127.0.0.1:19793', host: '127.0.0.1', secure: false });
  assert.equal(normalizedOrigin('https://127.0.0.1:19793/').secure, true);
  // a trailing slash is normalized away, so the same origin compares equal
  assert.equal(normalizedOrigin('https://a.test/').origin, 'https://a.test');

  for (const bad of ['file:///etc/passwd', 'http://a.test/path', 'a.test',
    'http://a.test?x=1', 'http://', '', null, 42]) {
    assert.equal(normalizedOrigin(bad), null, `must reject ${String(bad)}`);
  }
});

test('domain scoping accepts the exact host and real parent domains only', () => {
  assert.equal(domainApplies('127.0.0.1', '127.0.0.1'), true);
  assert.equal(domainApplies('.example.test', 'app.example.test'), true);
  assert.equal(domainApplies('example.test', 'app.example.test'), true);
  assert.equal(domainApplies('evil.test', 'app.example.test'), false);
  // a bare public suffix would otherwise match "anything.test"
  assert.equal(domainApplies('.com', 'anything.com'), false);
  assert.equal(domainApplies('', 'app.example.test'), false);
  assert.equal(domainApplies('example.test', 'notexample.test'), false);
  // a single-label host is fine as an exact match, but never as a parent match
  assert.equal(domainApplies('localhost', 'localhost'), true);
  assert.equal(domainApplies('localhost', 'app.localhost'), false);
});

test('a cookie for another domain is refused before the store is written', async () => {
  const store = fakeStore();
  const result = await installSessionCookies(store.cookies = store,
    'https://app.example.test', [
      { name: 'ok', value: 'v1', domain: 'app.example.test' },
      { name: 'bad', value: 'v2', domain: 'evil.test' },
    ]);
  assert.equal(result.installed, 1);
  assert.equal(result.skipped, 1);
  assert.deepEqual(store.writes.map(row => row.name), ['ok']);
  assert.deepEqual(result.rows, [
    { name_class: 'written', written: true },
    { name_class: 'rejected_domain_outside_origin', written: false },
  ]);
});

test('a host-only cookie is written without a domain attribute', async () => {
  // Chromium rejects `domain` on an IP host, so passing one would make the
  // cookie silently disappear instead of failing loudly.
  const store = fakeStore();
  await installSessionCookies(store, 'http://127.0.0.1:19793', [
    { name: 'session', value: 'v', domain: '127.0.0.1' },
  ]);
  assert.equal(store.writes.length, 1);
  assert.equal('domain' in store.writes[0], false,
    'a host-only cookie must not carry a domain attribute');
  assert.equal(store.writes[0].url, 'http://127.0.0.1:19793/');
});

test('a domain cookie keeps its domain so subdomains receive it', async () => {
  const store = fakeStore();
  await installSessionCookies(store, 'https://app.example.test', [
    { name: 'session', value: 'v', domain: '.example.test' },
  ]);
  assert.equal(store.writes[0].domain, 'example.test');
});

test('secure is derived from the origin, never downgraded by the record', async () => {
  const https = fakeStore();
  await installSessionCookies(https, 'https://app.example.test', [
    { name: 'a', value: '1', domain: 'app.example.test', secure: false },
  ]);
  assert.equal(https.writes[0].secure, true, 'https origin must force secure');

  const http = fakeStore();
  await installSessionCookies(http, 'http://127.0.0.1:19793', [
    { name: 'b', value: '2', domain: '127.0.0.1', secure: true },
  ]);
  assert.equal(http.writes[0].secure, true, 'an explicitly secure cookie stays secure');
});

test('an unrecognised sameSite value is not guessed into a policy', async () => {
  const store = fakeStore();
  await installSessionCookies(store, 'https://app.example.test', [
    { name: 'a', value: '1', domain: 'app.example.test', same_site: 'lax' },
    { name: 'b', value: '2', domain: 'app.example.test', same_site: 'nonsense' },
  ]);
  assert.equal(store.writes[0].sameSite, 'lax');
  assert.equal(store.writes[1].sameSite, 'unspecified');
});

test('a store that resolves without a value counts as written', async () => {
  // Electron's `cookies.set` resolves with `undefined`.  Reading that as
  // "rejected" made the product report 0 installed while the cookie was in fact
  // stored, and the read-back proved it.  This test pins the correct signal.
  const store = { written: [], async get() { return this.written; } };
  store.set = async details => { store.written.push(details.name); };  // resolves undefined
  const result = await installSessionCookies(store, 'https://app.example.test', [
    { name: 'a', value: '1', domain: 'app.example.test' },
  ]);
  assert.equal(result.installed, 1);
  assert.equal(result.skipped, 0);
  assert.equal(await countOriginCookies(store, 'https://app.example.test'), 1);
});

test('a browser-rejected cookie is counted instead of aborting the rest', async () => {
  const store = fakeStore({ rejectNames: ['bad'] });
  const result = await installSessionCookies(store, 'https://app.example.test', [
    { name: 'good', value: '1', domain: 'app.example.test' },
    { name: 'bad', value: '2', domain: 'app.example.test' },
    { name: 'good2', value: '3', domain: 'app.example.test' },
  ]);
  assert.equal(result.installed, 2);
  assert.equal(result.skipped, 1);
  assert.deepEqual(result.rows.map(row => row.name_class),
    ['written', 'rejected_by_browser', 'written']);
});

test('a throwing store is counted, not propagated', async () => {
  const store = fakeStore();
  let calls = 0;
  store.set = async () => { calls += 1; if (calls === 1) throw new Error('boom'); return true; };
  const result = await installSessionCookies(store, 'https://app.example.test', [
    { name: 'a', value: '1', domain: 'app.example.test' },
    { name: 'b', value: '2', domain: 'app.example.test' },
  ]);
  assert.equal(result.installed, 1);
  assert.equal(result.skipped, 1);
});

test('malformed entries are skipped without inventing a name', async () => {
  const store = fakeStore();
  const result = await installSessionCookies(store, 'https://app.example.test', [
    null, 'nope', {}, { name: '', value: 'v', domain: 'app.example.test' },
    { name: 'ok', value: 'v', domain: 'app.example.test' },
  ]);
  assert.equal(result.installed, 1);
  assert.equal(result.skipped, 4);
  assert.equal(store.writes.length, 1);
});

test('the installer refuses to run without a usable cookie store or origin', async () => {
  await assert.rejects(() => installSessionCookies(null, 'https://a.test', []),
    /no_cookie_store/);
  await assert.rejects(() => installSessionCookies({}, 'https://a.test', []),
    /no_cookie_store/);
  await assert.rejects(() => installSessionCookies(fakeStore(), 'file:///x', []),
    /invalid_origin/);
});

test('the result carries no cookie value and no domain for a refusal', async () => {
  const store = fakeStore();
  const secret = 'super-secret-value-3f9a';
  const result = await installSessionCookies(store, 'https://app.example.test', [
    { name: 'session', value: secret, domain: 'app.example.test' },
    { name: 'foreign', value: secret, domain: 'evil.test' },
  ]);
  const serialized = JSON.stringify(result);
  assert.equal(serialized.includes(secret), false, 'a value must never leave the installer');
  assert.equal(serialized.includes('evil.test'), false,
    'a refused domain must not be echoed back');
});

test('the store is flushed so the cookie survives a partition reload', async () => {
  const store = fakeStore();
  await installSessionCookies(store, 'https://app.example.test', [
    { name: 'a', value: '1', domain: 'app.example.test' },
  ]);
  assert.equal(store.flushed, true);
});

test('read-back counts cookies without exposing any of them', async () => {
  const store = fakeStore();
  await installSessionCookies(store, 'https://app.example.test', [
    { name: 'a', value: '1', domain: 'app.example.test' },
    { name: 'b', value: '2', domain: 'app.example.test' },
  ]);
  const count = await countOriginCookies(store, 'https://app.example.test');
  assert.equal(count, 2);
  await assert.rejects(() => countOriginCookies(null, 'https://a.test'), /no_cookie_store/);
  await assert.rejects(() => countOriginCookies(store, 'bad'), /invalid_origin/);
});
