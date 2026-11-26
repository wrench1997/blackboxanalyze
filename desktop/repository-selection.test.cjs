'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { selectRepositorySnapshot } = require('./repository-selection.cjs');

const taskId = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa';
const dialog = (...selections) => ({ showOpenDialog: async (_owner, options) => {
  const selected = selections.shift();
  if (options.title === '选择授权分析的本地仓库根目录')
    assert.deepEqual(options.properties, ['openDirectory']);
  if (options.title === '选择授权分析的源码文件')
    assert.ok(options.defaultPath);
  return selected;
} });

test('native selection snapshots only chosen files, task binding and exact UTF-8 digest', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-source-select-'));
  await fs.mkdir(path.join(dir, 'src'));
  const first = path.join(dir, 'src', 'a.py'), second = path.join(dir, 'src', 'b.py');
  await fs.writeFile(first, '\ufeffvalue = 1\n', 'utf8');
  await fs.writeFile(second, 'def run():\n    return 1\n', 'utf8');
  await fs.writeFile(path.join(dir, 'src', 'not-selected.py'), 'PRIVATE', 'utf8');
  const result = await selectRepositorySnapshot({ dialog: dialog(
    { canceled: false, filePaths: [path.join(dir, 'src')] },
    { canceled: false, filePaths: [first, second] }), owner: null, taskId });
  assert.equal(result.taskId, taskId);
  assert.equal(result.rootPath, await fs.realpath(path.join(dir, 'src')));
  assert.match(result.repositoryRootBindingSha256, /^[0-9a-f]{64}$/);
  assert.deepEqual(result.manifest.map(row => row.path), ['a.py', 'b.py']);
  assert.equal(Buffer.from(result.files[0].source).equals(await fs.readFile(first)), true);
  assert.equal(result.manifest[0].sha256.length, 64);
  assert(!JSON.stringify(result.manifest).includes('PRIVATE'));
});

test('selection handles cancellation and rejects unsupported or oversized files', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-source-select-'));
  const unsupported = path.join(dir, 'secret.env'), large = path.join(dir, 'large.py');
  await fs.writeFile(unsupported, 'x');
  await fs.writeFile(large, Buffer.alloc(128 * 1024 + 1));
  assert.equal(await selectRepositorySnapshot({ dialog: dialog(
    { canceled: true, filePaths: [] }), owner: null, taskId }), null);
  await assert.rejects(selectRepositorySnapshot({ dialog: dialog(
    { canceled: false, filePaths: [dir] }, { canceled: false, filePaths: [unsupported] }), owner: null, taskId }));
  await assert.rejects(selectRepositorySnapshot({ dialog: dialog(
    { canceled: false, filePaths: [dir] }, { canceled: false, filePaths: [large] }), owner: null, taskId }));
  await assert.rejects(selectRepositorySnapshot({ dialog: dialog(), owner: null, taskId: 'invalid' }));
});

test('source files outside the explicitly selected repository root are rejected', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-source-root-'));
  const outside = await fs.mkdtemp(path.join(os.tmpdir(), 'bba-source-outside-'));
  const file = path.join(outside, 'escape.py');
  await fs.writeFile(file, 'value = 1\n', 'utf8');
  await assert.rejects(selectRepositorySnapshot({ dialog: dialog(
    { canceled: false, filePaths: [root] }, { canceled: false, filePaths: [file] }), owner: null, taskId }), /仓库根目录内/);
});
