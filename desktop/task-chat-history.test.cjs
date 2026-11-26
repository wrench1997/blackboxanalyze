'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { TaskChatHistoryStore, validateTurns } = require('./task-chat-history.cjs');

const taskA = '11111111-1111-4111-8111-111111111111';
const taskB = '22222222-2222-4222-8222-222222222222';

function secureStorage() {
  return {
    isEncryptionAvailable: () => true,
    encryptString: value => Buffer.from(value, 'utf8').map(byte => byte ^ 0xa5),
    decryptString: value => Buffer.from(value.map(byte => byte ^ 0xa5)).toString('utf8'),
  };
}

// A turn with no steps: the shape a plain question and answer takes.
function turn(role, content) {
  return { role, content, header: '', meta: '', steps: [] };
}

test('task transcripts are encrypted locally and isolated by task id', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-task-chat-'));
  const store = new TaskChatHistoryStore(root, secureStorage());
  const turns = [
    turn('user', '检查当前授权页面'),
    turn('assistant', '我先读取当前页面和已有请求，再决定是否需要补观测。'),
  ];
  try {
    assert.deepEqual(await store.load(taskA), { state: 'missing', turns: [], pending_prompt: null });
    assert.deepEqual(await store.save(taskA, turns), { state: 'saved', message_count: 2 });
    const persisted = await fs.readFile(store.file(taskA), 'utf8');
    assert.equal(persisted.includes('检查当前授权页面'), false);
    assert.equal(persisted.includes('我先读取当前页面'), false);
    assert.deepEqual(await store.load(taskA), { state: 'available', turns, pending_prompt: null });
    const updated = [...turns, turn('user', '继续验证反例'),
      turn('assistant', '检查已完成，是否有效以独立 oracle 为准。')];
    assert.deepEqual(await store.save(taskA, updated), { state: 'saved', message_count: 4 });
    assert.deepEqual(await store.load(taskA), { state: 'available', turns: updated, pending_prompt: null });
    assert.deepEqual(await store.load(taskB), { state: 'missing', turns: [], pending_prompt: null });
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});

test('every tool step inside a turn survives a save and reload', async () => {
  // The point of the v2 shape: a reloaded conversation shows the work, not just the words.
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-task-chat-'));
  const store = new TaskChatHistoryStore(root, secureStorage());
  const turns = [
    turn('user', '看下这个项目有什么问题'),
    {
      role: 'assistant',
      content: '有三个问题。',
      header: '执行了命令、改文件 · 4 步',
      meta: '用时 12秒',
      steps: [
        { kind: 'think', label: '思考', detail: '先确认服务可达', command: '', path: '', failed: false },
        { kind: 'shell', label: '运行命令', detail: '退出码 0',
          command: 'docker ps -a --filter name=bba-host-', path: '', failed: false },
        { kind: 'read', label: '读取', detail: '', command: '', path: 'AGENTS.md', failed: false, status: 'missing' },
        { kind: 'edit', label: '编辑', detail: '', command: '', path: 'AGENTS.md', failed: true },
      ],
    },
  ];
  try {
    await store.save(taskA, turns);
    const loaded = await store.load(taskA);
    assert.equal(loaded.state, 'available');
    assert.equal(loaded.turns.length, 2);
    const steps = loaded.turns[1].steps;
    assert.equal(steps.length, 4);
    assert.deepEqual(steps.map(s => s.kind), ['think', 'shell', 'read', 'edit']);
    assert.equal(steps[1].command, 'docker ps -a --filter name=bba-host-');
    assert.equal(steps[2].path, 'AGENTS.md');
    assert.equal(steps[2].status, 'missing');
    assert.equal(steps[3].failed, true);
    assert.equal(loaded.turns[1].header, '执行了命令、改文件 · 4 步');
    assert.equal(loaded.turns[1].meta, '用时 12秒');
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});

test('a v1 record is read forward instead of being thrown away', async () => {
  // The schema changed; an old conversation must still open, with its steps empty.
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-task-chat-'));
  const storage = secureStorage();
  const store = new TaskChatHistoryStore(root, storage);
  try {
    await fs.mkdir(store.root, { recursive: true });
    const legacy = JSON.stringify({ schema: 'bba-task-chat-history-v1', task_id: taskA,
      messages: [{ role: 'user', content: '旧问题' },
        { role: 'assistant', content: '旧回答' }] });
    const ciphertext = storage.encryptString(legacy);
    await fs.writeFile(store.file(taskA), JSON.stringify({
      schema: 'bba-task-chat-history-v1', task_id: taskA,
      ciphertext: Buffer.from(ciphertext).toString('base64') }));
    const loaded = await store.load(taskA);
    assert.equal(loaded.state, 'available');
    assert.equal(loaded.migrated_from, 'bba-task-chat-history-v1');
    assert.deepEqual(loaded.turns.map(t => t.content), ['旧问题', '旧回答']);
    assert.deepEqual(loaded.turns[0].steps, []);
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});

test('an interrupted user turn is restored as a draft and is never auto-submitted', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-task-chat-'));
  const store = new TaskChatHistoryStore(root, secureStorage());
  const prior = [turn('user', '先分析页面'),
    turn('assistant', '页面已分析；漏洞尚未确认。')];
  try {
    await store.save(taskA, [...prior, turn('user', '继续核对新页面')]);
    // The trailing user turn has no answer, so it is handed back as a draft rather than
    // replayed as a question the assistant already answered.
    const loaded = await store.load(taskA);
    assert.equal(loaded.state, 'available');
    assert.deepEqual(loaded.turns, [...prior, turn('user', '继续核对新页面')]);
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});

test('chat history fails closed when OS-backed encryption is unavailable', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-task-chat-'));
  const storage = secureStorage();
  storage.isEncryptionAvailable = () => false;
  const store = new TaskChatHistoryStore(root, storage);
  try {
    assert.deepEqual(await store.save(taskA, [turn('user', '只读分析')]),
      { state: 'secure_storage_unavailable' });
    assert.deepEqual(await store.load(taskA), { state: 'secure_storage_unavailable',
      turns: [], pending_prompt: null });
    await assert.rejects(() => fs.readdir(store.root), { code: 'ENOENT' });
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});

test('corrupt, tampered, cross-task, and malformed records are not exposed', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-task-chat-'));
  const store = new TaskChatHistoryStore(root, secureStorage());
  try {
    await fs.mkdir(store.root, { recursive: true });
    await fs.writeFile(store.file(taskA), JSON.stringify({ schema: 'wrong', task_id: taskB,
      ciphertext: Buffer.from('secret').toString('base64') }));
    assert.deepEqual(await store.load(taskA), { state: 'corrupt', turns: [], pending_prompt: null });
    await assert.rejects(() => store.load('../other'), /无效 task ID/);
    // A turn must name a speaker; a step must be an object. Both are rejected rather than
    // stored, because a record that cannot be read back is worse than no record.
    assert.throws(() => validateTurns([{ role: 'system', content: 'a' }]), /会话记录格式无效/);
    assert.throws(() => validateTurns([{ role: 'user', content: 'a', steps: ['nope'] }]),
      /会话记录格式无效/);
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});

test('chat history clears only the selected task record', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-task-chat-'));
  const store = new TaskChatHistoryStore(root, secureStorage());
  try {
    await store.save(taskA, [turn('user', '任务 A')]);
    await store.save(taskB, [turn('user', '任务 B')]);
    assert.deepEqual(await store.clear(taskA), { task_id: taskA, cleared: true });
    assert.equal((await store.load(taskA)).state, 'missing');
    assert.equal((await store.load(taskB)).state, 'available');
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});
