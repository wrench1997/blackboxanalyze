'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

test('opening an old conversation tolerates an absent browser view', async () => {
  const main = fs.readFileSync(path.join(__dirname, 'main.cjs'), 'utf8');
  const branch = main.slice(main.indexOf("    case 'task-bind': {"), main.indexOf("    case 'conversation-reset-context': {"));
  const task = { id: 'fixture', lane_mode: 'source_only' };
  const context = vm.createContext({ view: null, data: { id: task.id }, activeTask: null,
    taskClient: { get: async () => task }, taskIdFrom: value => value.id,
    validateTaskRecord: value => value.lane_mode,
    bindTask: async value => { context.activeTask = value; },
    inScope: () => { throw Error('unexpected_navigation'); } });
  const run = vm.runInContext(`async function run(action){switch(action){${branch}}}; run`, context);
  assert.equal((await run('task-bind')).id, task.id);
});
