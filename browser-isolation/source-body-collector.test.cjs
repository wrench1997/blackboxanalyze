'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { collectObservedScripts } = require('./source-body-collector.cjs');
const row = (requestId, extra = {}) => ({ requestId, type: 'Script', path: `/${requestId}.js`, status: 200, finished: true, ...extra });

test('reads only finished observed scripts from the supplied session', async () => {
  const calls = [];
  const snapshot = { omitted: 0, rows: [row('a'), row('b'), row('pending', { finished: false }), row('missing', { status: 404 }), { type: 'Document' }] };
  const result = await collectObservedScripts(snapshot, async id => {
    calls.push(id); return id === 'a' ? { body: 'hello', base64Encoded: false } : { body: '5Lit', base64Encoded: true };
  });
  assert.deepEqual(calls, ['a', 'b']);
  assert.deepEqual(result.sources, [{ path: '/a.js', source: 'hello', bytes: 5 }, { path: '/b.js', source: '中', bytes: 3 }]);
  assert.equal(result.totalBytes, 8);
  assert.equal(result.omissions.unfinished, 1);
  assert.equal(result.omissions.unavailable, 1);
});

test('reports unreadable, invalid, too-large and capacity-limited observations without leaking bodies', async () => {
  const snapshot = { omitted: 2, rows: [row('missing'), row('invalid'), row('huge'), row('one'), row('two'), row('bad', { path: '/private?token=x' })] };
  const result = await collectObservedScripts(snapshot, async id => {
    if (id === 'missing') throw Error('private error');
    if (id === 'invalid') return { body: '////', base64Encoded: true };
    if (id === 'huge') return { body: 'x'.repeat(1_048_577), base64Encoded: false };
    return { body: 'abc', base64Encoded: false };
  }, { maxScripts: 2, maxTotalBytes: 4 });
  assert.deepEqual(result.sources.map(item => item.path), ['/one.js']);
  assert.deepEqual(result.omissions, { tracker: 2, unfinished: 0, capacity: 2, unavailable: 1, invalid: 2 });
  assert.ok(!JSON.stringify(result.omissions).includes('private'));
});
