'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { inspectBindingPlugin } = require('./dsh-plugin-contract.cjs');

test('only the reviewed plugin implementation satisfies the binding contract', () => {
  const root = path.resolve(__dirname, '..');
  const reviewed = path.join(root, 'dsh-plugin-bba', 'index.js');
  assert.equal(inspectBindingPlugin(root, () => reviewed).state, 'reviewed');
  assert.equal(inspectBindingPlugin(root, () => __filename).state, 'unreviewed');
  assert.equal(inspectBindingPlugin(root, () => { throw Error('missing'); }).state, 'unavailable');
  assert.equal(inspectBindingPlugin('relative').state, 'invalid_profile');
});
