'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const { ConversationStore } = require('./conversation-store.cjs');
const { TaskChatHistoryStore } = require('./task-chat-history.cjs');
const {
  formatConversationMarkdown,
  rebuildReadableIndex,
  removeReadableRecord,
  syncAllReadableTranscripts,
} = require('./readable-transcripts.cjs');

test('readable transcripts mirrors encrypted conversations and task histories without altering originals', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-readable-transcripts-'));
  const safe = {
    isEncryptionAvailable: () => true,
    encryptString: v => Buffer.from(v, 'utf8'),
    decryptString: v => v.toString('utf8'),
  };
  const convStore = new ConversationStore(root, safe);
  const taskStore = new TaskChatHistoryStore(root, safe);

  const created = await convStore.create('ws-1', [
    { role: 'user', content: '扫描 target.example.test 开放端口', header: '', meta: '', steps: [] },
    {
      role: 'assistant',
      content: '已完成端口探测，发现 443 开放。',
      header: '分析完成 · 1 步',
      meta: '120ms',
      steps: [
        {
          kind: 'tool',
          label: 'bba_pentest',
          command: 'port_scan target.example.test',
          detail: 'scan_mode=l7_proxy_verified open=[443]',
          path: '',
          failed: false,
          status: 'returned',
        },
      ],
    },
  ]);
  const taskId = '11111111-2222-4333-8444-555555555555';
  await taskStore.save(taskId, [
    { role: 'user', content: '检查 SQL 注入', header: '', meta: '', steps: [] },
    { role: 'assistant', content: '未复现异常。', header: '', meta: '', steps: [] },
  ]);

  const summary = await syncAllReadableTranscripts({
    userDataDir: root,
    conversationStore: convStore,
    taskChatHistoryStore: taskStore,
    readWorkspaces: () => [{ id: 'ws-1', name: 'Demo', path: 'D:\\repos\\demo' }],
  });

  assert.equal(summary.synced, 2);
  assert.equal(summary.count, 2);

  const indexJson = JSON.parse(await fs.readFile(summary.index_path, 'utf8'));
  assert.equal(indexJson.count, 2);
  const convItem = indexJson.items.find(x => x.id === created.id);
  assert.ok(convItem);
  assert.equal(convItem.workspace_path, 'D:\\repos\\demo');
  assert.equal(convItem.steps_count, 1);

  const md = await fs.readFile(convItem.md_path, 'utf8');
  assert.match(md, /扫描 target\.example\.test 开放端口/);
  assert.match(md, /Command: `port_scan target\.example\.test`/);
  assert.match(md, /scan_mode=l7_proxy_verified open=\[443\]/);

  const latestMd = await fs.readFile(summary.latest_path, 'utf8');
  assert.ok(latestMd.length > 0);

  // Removing a conversation updates the readable index cleanly
  await removeReadableRecord(summary.dir, 'conversation', created.id);
  const rebuilt = await rebuildReadableIndex(summary.dir);
  assert.equal(rebuilt.count, 1);
  assert.equal(rebuilt.items[0].id, taskId);
});

test('read-conversations CLI reads synced readable-transcripts with --list, --latest, --id and --out', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-read-cli-'));
  const exportDir = path.join(root, 'exported');
  const readableRoot = path.join(root, 'readable-transcripts');
  const safe = {
    isEncryptionAvailable: () => true,
    encryptString: v => Buffer.from(v, 'utf8'),
    decryptString: v => v.toString('utf8'),
  };
  const convStore = new ConversationStore(root, safe);
  const { id } = await convStore.create(null, [
    { role: 'user', content: '为什么端口扫描 198.18.2.188 被拒', header: '', meta: '', steps: [] },
    { role: 'assistant', content: '因为命中了 Clash fake-ip 段。', header: '', meta: '', steps: [] },
  ]);
  await syncAllReadableTranscripts({
    userDataDir: root,
    readableRoot,
    conversationStore: convStore,
  });

  const cli = path.join(__dirname, 'read-conversations.cjs');
  const listRes = spawnSync(process.execPath, [cli, '--user-data-dir', root, '--list'], { encoding: 'utf8' });
  assert.equal(listRes.status, 0, listRes.stderr);
  assert.match(listRes.stdout, new RegExp(id.slice(0, 8)));

  const idRes = spawnSync(process.execPath, [cli, '--user-data-dir', root, '--id', id.slice(0, 8)], { encoding: 'utf8' });
  assert.equal(idRes.status, 0, idRes.stderr);
  assert.match(idRes.stdout, /Clash fake-ip/);

  const outRes = spawnSync(process.execPath, [cli, '--user-data-dir', root, '--out', exportDir], { encoding: 'utf8' });
  assert.equal(outRes.status, 0, outRes.stderr);
  const exportedLatest = await fs.readFile(path.join(exportDir, 'LATEST.md'), 'utf8');
  assert.match(exportedLatest, /198\.18\.2\.188/);

  const md = formatConversationMarkdown({ id, kind: 'conversation', turns: [{ role: 'user', content: 'hi', steps: [] }] });
  assert.match(md, /## Turn 1 · User/);
});
