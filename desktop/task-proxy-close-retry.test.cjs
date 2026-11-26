'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { once } = require('node:events');
const { TaskLocalProxy } = require('./task-local-proxy.cjs');

test('proxy close can be retried after one listener has already closed', async () => {
  const proxy = new TaskLocalProxy('http://127.0.0.1:19793', { unscopedFixture: true });
  await proxy.start();
  let fail = true;
  const secondListener = { listening: true, close(callback) {
    if (fail) { fail = false; throw Error('fixture_partial_close'); }
    this.listening = false; callback();
  } };
  proxy.secureServer = secondListener;
  const firstClosed = once(proxy.server, 'close');
  try {
    await assert.rejects(proxy.close(), /fixture_partial_close/);
    await firstClosed;
    assert.equal(proxy.server.listening, false);
    assert.equal(proxy.getSnapshot().state, 'closing');
    await proxy.close();
    assert.equal(proxy.getSnapshot().state, 'closed');
    assert.equal(secondListener.listening, false);
  } finally {
    await proxy.close();
  }
});
