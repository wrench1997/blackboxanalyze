'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

test('conversation actions use independent storage and validate workspace', async () => {
  const source = fs.readFileSync(path.join(__dirname, 'main.cjs'), 'utf8');
  const cases = source.slice(source.indexOf("    case 'conversations-list':"), source.indexOf("    case 'task-chat-history-load':"));
  const calls = [];
  const context = vm.createContext({ data: { workspace_id: 'a', turns: [{ role: 'user', content: 'fixture' }] },
    readWorkspaces: () => [{ id: 'a' }], conversationStore: {
      create: async (...args) => { calls.push(args); return { state: 'created' }; },
      list: async () => ({ state: 'available', conversations: [] }),
      load: async () => ({ state: 'missing' }), update: async () => ({ state: 'saved' }),
    } });
  const run = vm.runInContext(`async function run(kind){switch(kind){${cases}}}; run`, context);
  assert.equal((await run('conversation-create')).state, 'created');
  assert.equal(calls[0][0], 'a');
  context.data = { workspace_id: 'unknown', turns: [] };
  await assert.rejects(run('conversation-create'), /workspace_not_found/);
  assert.equal(calls.length, 1);
  assert.equal((await run('conversations-list')).state, 'available');
});
