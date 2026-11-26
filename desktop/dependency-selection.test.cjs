'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { createHash } = require('node:crypto');
const { selectDependencySnapshot } = require('./dependency-selection.cjs');

const taskId = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa';
const dialog = filePaths => ({ showOpenDialog: async (_owner, options) => {
  assert.equal(options.title, '选择授权分析的 npm manifest 与可选 lockfile');
  return { canceled: false, filePaths };
} });
const rootBinding = root => createHash('sha256').update('bba-native-repository-root-v1\0' +
  taskId + '\0' + (process.platform === 'win32' ? root.toLowerCase() : root), 'utf8').digest('hex');
const select = (files, root) => selectDependencySnapshot({ dialog: dialog(files), owner: null,
  taskId, expectedRootPath: root, expectedRootBindingSha256: rootBinding(root) });

test('native dependency selection returns exact bounded snapshot digests', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-dependency-select-'));
  const manifest = path.join(dir, 'package.json'), lock = path.join(dir, 'package-lock.json');
  const manifestText = '{"name":"local-fixture","dependencies":{"uplot":"^1.6.30"}}';
  const lockText = '{"lockfileVersion":3,"packages":{"":{"dependencies":{"uplot":"^1.6.30"}},"node_modules/uplot":{"version":"1.6.30"}}}';
  await fs.writeFile(manifest, manifestText, 'utf8');
  await fs.writeFile(lock, lockText, 'utf8');
  await fs.writeFile(path.join(dir, 'not-selected.json'), 'PRIVATE-UNSELECTED', 'utf8');
  const result = await select([manifest, lock], dir);
  assert.equal(result.taskId, taskId);
  assert.equal(result.files.length, 2);
  assert.deepEqual(result.manifest.map(row => row.path), ['package-lock.json', 'package.json']);
  assert.equal(result.manifest.find(row => row.path === 'package.json').bytes, Buffer.byteLength(manifestText));
  assert.equal(result.manifest.every(row => /^[0-9a-f]{64}$/.test(row.sha256)), true);
  assert.equal(result.repositoryRootBindingSha256, rootBinding(await fs.realpath(dir)));
  assert.equal(JSON.stringify(result.manifest).includes('PRIVATE-UNSELECTED'), false);
});

test('dependency selection cancellation and file/root/capacity bounds fail closed', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-dependency-select-'));
  const manifest = path.join(dir, 'package.json'), lock = path.join(dir, 'package-lock.json');
  await fs.writeFile(manifest, '{}', 'utf8');
  await fs.writeFile(lock, '{}', 'utf8');
  assert.equal(await selectDependencySnapshot({ dialog: { showOpenDialog: async () => ({ canceled: true }) },
    owner: null, taskId, expectedRootPath: dir, expectedRootBindingSha256: rootBinding(dir) }), null);
  await assert.rejects(select([lock], dir), /必须选择/);
  await assert.rejects(select([manifest, lock, lock], dir));
  await assert.rejects(selectDependencySnapshot({ dialog: dialog([manifest, lock]), owner: null, taskId: 'bad',
    expectedRootPath: dir, expectedRootBindingSha256: rootBinding(dir) }));
  await fs.writeFile(lock, Buffer.alloc(1024 * 1024 + 1));
  await assert.rejects(select([manifest, lock], dir));
});

test('dependency selection rejects files from different directories and unsupported names', async () => {
  const first = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-dependency-select-a-'));
  const second = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-dependency-select-b-'));
  const manifest = path.join(first, 'package.json'), lock = path.join(second, 'package-lock.json');
  await fs.writeFile(manifest, '{}', 'utf8');
  await fs.writeFile(lock, '{}', 'utf8');
  await assert.rejects(selectDependencySnapshot({ dialog: dialog([manifest, lock]), owner: null, taskId,
    expectedRootPath: first, expectedRootBindingSha256: rootBinding(first) }), /同一目录/);
  const unsupported = path.join(first, 'package.yaml');
  await fs.writeFile(unsupported, '{}', 'utf8');
  await assert.rejects(select([manifest, unsupported], first));
});

test('dependency selection must remain inside the explicitly selected repository root', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-dependency-root-'));
  const outside = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-dependency-outside-'));
  const manifest = path.join(outside, 'package.json');
  await fs.writeFile(manifest, '{}', 'utf8');
  await assert.rejects(selectDependencySnapshot({ dialog: dialog([manifest]), owner: null, taskId,
    expectedRootPath: root, expectedRootBindingSha256: rootBinding(root) }), /当前源码快照根目录内/);
});
