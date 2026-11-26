'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { ConversationStore } = require('./conversation-store.cjs');

test('independent conversations retain workspace and do not touch task history', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-conversation-fixture-'));
  const safe = { isEncryptionAvailable: () => true,
    encryptString: value => Buffer.from(value.split('').reverse().join('')),
    decryptString: value => value.toString().split('').reverse().join('') };
  const store = new ConversationStore(root, safe);
  const created = await store.create('workspace-a', [{ role: 'user', content: 'fixture question' }]);
  const loaded = await store.load(created.id);
  assert.equal(loaded.state, 'available');
  assert.equal(loaded.workspace_id, 'workspace-a');
  assert.equal(loaded.turns[0].content, 'fixture question');
  assert.doesNotMatch(await fs.readFile(store.file(created.id), 'utf8'), /fixture question/);
  await Promise.all([
    store.update(created.id, [{ role: 'user', content: 'first update' }]),
    store.update(created.id, [{ role: 'user', content: 'second update' }]),
  ]);
  assert.equal((await store.load(created.id)).turns[0].content, 'second update');
  const list = await store.list();
  assert.equal(list.conversations[0].title, 'second update');
  assert.equal(list.conversations[0].workspace_id, 'workspace-a');
  await fs.writeFile(store.file(created.id), 'corrupt fixture');
  assert.equal((await store.update(created.id, [{ role: 'user', content: 'must not overwrite' }])).state, 'corrupt');
  assert.equal(await fs.readFile(store.file(created.id), 'utf8'), 'corrupt fixture');
  assert.equal((await store.list()).unreadable, 1);
  await assert.rejects(fs.stat(path.join(root, 'task-chat-history')), { code: 'ENOENT' });
  assert.equal((await new ConversationStore(root, { isEncryptionAvailable: () => false }).load(created.id)).state, 'secure_storage_unavailable');
  await assert.rejects(store.load('../escape'), /无效/);
});

test('list reads and updates of the same conversation do not overlap', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-conversation-serialization-'));
  const safe = { isEncryptionAvailable: () => true, encryptString: value => Buffer.from(value), decryptString: value => value.toString() };
  const store = new ConversationStore(root, safe);
  const { id } = await store.create(null, [{ role: 'user', content: 'before' }]);
  const readRecord = store.readRecord.bind(store);
  let release, entered;
  const reading = new Promise(resolve => { entered = resolve; });
  const gate = new Promise(resolve => { release = resolve; });
  let reads = 0;
  store.readRecord = async recordId => {
    reads++;
    if (reads === 1) { entered(); await gate; }
    return readRecord(recordId);
  };
  const list = store.list();
  await reading;
  const update = store.update(id, [{ role: 'user', content: 'after' }]);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(reads, 1, 'update must wait for the active list read');
  release();
  await list;
  assert.equal((await update).state, 'saved');
  assert.equal((await store.load(id)).turns[0].content, 'after');
});

test('remove deletes the encrypted file and the row leaves the list', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-conversation-remove-'));
  const safe = { isEncryptionAvailable: () => true,
    encryptString: value => Buffer.from(value), decryptString: value => value.toString() };
  const store = new ConversationStore(root, safe);
  const { id } = await store.create(null, [{ role: 'user', content: 'to be deleted' }]);

  // The file exists before, and its bytes do not contain the plaintext.
  const before = await fs.readFile(store.file(id), 'utf8');
  assert.doesNotMatch(before, /to be deleted/);

  const removed = await store.remove(id);
  assert.equal(removed.state, 'deleted');
  assert.equal(removed.id, id);

  // Gone from disk, not flagged: stat must fail with ENOENT.
  await assert.rejects(fs.stat(store.file(id)), { code: 'ENOENT' });
  // And gone from the list, which walks the directory.
  assert.equal((await store.list()).conversations.length, 0);
  // Loading it reports missing rather than resurrecting anything.
  assert.equal((await store.load(id)).state, 'missing');
});

test('remove on a missing id reports missing and does not throw', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-conversation-remove-missing-'));
  const safe = { isEncryptionAvailable: () => true,
    encryptString: value => Buffer.from(value), decryptString: value => value.toString() };
  const store = new ConversationStore(root, safe);
  const result = await store.remove('00000000-0000-4000-8000-000000000000');
  assert.equal(result.state, 'missing');
});

test('remove refuses a path-shaped id', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-conversation-remove-bad-'));
  const safe = { isEncryptionAvailable: () => true,
    encryptString: value => Buffer.from(value), decryptString: value => value.toString() };
  const store = new ConversationStore(root, safe);
  await assert.rejects(store.remove('../escape'), /无效/);
});

test('a save in flight cannot resurrect a deleted conversation', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-conversation-remove-race-'));
  const safe = { isEncryptionAvailable: () => true,
    encryptString: value => Buffer.from(value), decryptString: value => value.toString() };
  const store = new ConversationStore(root, safe);
  const { id } = await store.create(null, [{ role: 'user', content: 'first' }]);

  // Start a save, then delete. The per-id lock serialises them, so the delete lands after
  // the save and the file must be gone either way.
  const saving = store.update(id, [{ role: 'user', content: 'second' }]);
  const deleting = store.remove(id);
  await Promise.all([saving, deleting]);

  await assert.rejects(fs.stat(store.file(id)), { code: 'ENOENT' });
  assert.equal((await store.load(id)).state, 'missing');
});
