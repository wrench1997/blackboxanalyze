'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { readDomObservation } = require('./source-dom-observation.cjs');

test('respects remaining inline slots and byte budget', async () => {
  const call = async () => ({ result: { value: { dom: {}, inline: ['one', 'two'], omitted: 1 } } });
  const result = await readDomObservation(call, { availableSlots: 1, usedBytes: 0 });
  assert.deepEqual(result.inline, ['one']); assert.equal(result.omitted, 2);
  const noBytes = await readDomObservation(call, { availableSlots: 2, usedBytes: 8388607 });
  assert.deepEqual(noBytes.inline, []); assert.equal(noBytes.omitted, 3);
});
