'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { TaskBrowserSessionStore, taskPartition, freshEvaluatorPartition } = require('./task-browser-session.cjs');
const { buildPassiveWebScope } = require('./authorized-web-scope.cjs');

const taskA = '11111111-1111-4111-8111-111111111111';
const taskB = '22222222-2222-4222-8222-222222222222';
const origin = 'http://127.0.0.1:19793';

function secureStorage() {
  return {
    isEncryptionAvailable: () => true,
    encryptString: value => Buffer.from(value, 'utf8').map(byte => byte ^ 0xa5),
    decryptString: value => Buffer.from(value.map(byte => byte ^ 0xa5)).toString('utf8'),
  };
}

test('task browser profiles are persistent and isolated by validated task id', () => {
  assert.equal(taskPartition(taskA), `persist:bba-task-${taskA}`);
  assert.notEqual(taskPartition(taskA), taskPartition(taskB));
  assert.throws(() => taskPartition('../same-origin'), /无效 task ID/);
});

test('evaluator contexts use unique in-memory partitions separate from task profiles', () => {
  const contextA = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa';
  const contextB = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';
  assert.equal(freshEvaluatorPartition(taskA, contextA), `bba-eval-${taskA}-${contextA}`);
  assert.equal(freshEvaluatorPartition(taskA, contextA).startsWith('persist:'), false);
  assert.notEqual(freshEvaluatorPartition(taskA, contextA), freshEvaluatorPartition(taskA, contextB));
  assert.notEqual(freshEvaluatorPartition(taskA, contextA), taskPartition(taskA));
  assert.throws(() => freshEvaluatorPartition('../same-origin', contextA), /无效 task ID/);
  assert.throws(() => freshEvaluatorPartition(taskA, 'reused-or-unknown'), /无效 browser context ref/);
});

test('saved page URL is encrypted locally and can only be restored into the same task origin', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-browser-session-'));
  const store = new TaskBrowserSessionStore(root, secureStorage());
  const url = `${origin}/candidate?probe=fixture-marker-redacted#section`;
  try {
    assert.deepEqual(await store.load(taskA, origin), { state: 'missing' });
    assert.deepEqual(await store.save(taskA, origin, url), { state: 'saved' });
    const persisted = await fs.readFile(store.file(taskA), 'utf8');
    assert.equal(persisted.includes('fixture-marker-redacted'), false);
    assert.equal(persisted.includes(origin), false);
    assert.deepEqual(await store.load(taskA, origin), { state: 'available', url });
    assert.deepEqual(await store.load(taskB, origin), { state: 'missing' });
    assert.deepEqual(await store.load(taskA, 'http://127.0.0.1:19791'), { state: 'scope_mismatch' });
    await store.clear(taskA);
    assert.deepEqual(await store.load(taskA, origin), { state: 'missing' });
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});

test('URL persistence fails closed when OS-backed encryption is unavailable', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-browser-session-'));
  const storage = secureStorage();
  storage.isEncryptionAvailable = () => false;
  const store = new TaskBrowserSessionStore(root, storage);
  try {
    assert.deepEqual(await store.save(taskA, origin, `${origin}/candidate`),
      { state: 'secure_storage_unavailable' });
    assert.deepEqual(await store.load(taskA, origin), { state: 'secure_storage_unavailable' });
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});

test('page persistence rejects cross-origin, credential-bearing, and non-local URLs', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-browser-session-'));
  const store = new TaskBrowserSessionStore(root, secureStorage());
  try {
    await assert.rejects(() => store.save(taskA, origin, 'http://user:secret@127.0.0.1:19793/'), /本机靶场/);
    await assert.rejects(() => store.save(taskA, origin, 'http://127.0.0.1:19791/'), /授权范围/);
    await assert.rejects(() => store.save(taskA, origin, 'https://example.com/'), /本机靶场/);
    assert.equal(await fs.readdir(root).then(rows => rows.length), 0);
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});

test('external page persistence requires its exact task scope and rejects credential query values', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-browser-session-'));
  const store = new TaskBrowserSessionStore(root, secureStorage());
  const externalOrigin = 'https://app.example.test:8443';
  const scope = buildPassiveWebScope({
    targetUrl: `${externalOrigin}/`,
    authorizationReference: 'SEC-SESSION-1',
    dnsPins: ['93.184.216.34'],
  });
  const url = `${externalOrigin}/catalog?page=2`;
  try {
    assert.deepEqual(await store.save(taskA, externalOrigin, url, scope), { state: 'saved' });
    assert.deepEqual(await store.load(taskA, externalOrigin, scope), { state: 'available', url });
    assert.deepEqual(await store.load(taskA, externalOrigin), { state: 'scope_mismatch' });
    await assert.rejects(() => store.save(taskA, externalOrigin, `${externalOrigin}/?token=secret`, scope),
      /授权范围/);
    await assert.rejects(() => store.save(taskA, externalOrigin, 'https://other.example.test/', scope),
      /授权范围/);
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});
