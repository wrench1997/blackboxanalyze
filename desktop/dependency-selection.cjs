'use strict';

// Native-dialog-only package metadata selection. Never accepts paths from the
// renderer/planner and never installs, imports or executes package code.
const fs = require('node:fs/promises');
const path = require('node:path');
const { createHash, randomUUID } = require('node:crypto');
const { TextDecoder } = require('node:util');

const MAX_FILES = 2, MAX_FILE_BYTES = 1024 * 1024, MAX_TOTAL_BYTES = 2 * 1024 * 1024;
const FILES = new Set(['package.json', 'package-lock.json', 'npm-shrinkwrap.json']);
const LOCKS = new Set(['package-lock.json', 'npm-shrinkwrap.json']);
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;

async function rejectLinks(file) {
  let current = path.resolve(file);
  for (;;) {
    const info = await fs.lstat(current);
    if (info.isSymbolicLink()) throw new Error('所选路径包含符号链接或目录联接');
    const parent = path.dirname(current);
    if (parent === current) break;
    current = parent;
  }
}

async function selectDependencySnapshot({ dialog, owner, taskId, expectedRootPath,
  expectedRootBindingSha256 }) {
  if (typeof taskId !== 'string' || !UUID.test(taskId)) throw new Error('无效任务');
  if (typeof expectedRootPath !== 'string' || !expectedRootPath ||
      !/^[0-9a-f]{64}$/.test(expectedRootBindingSha256 || ''))
    throw new Error('请先在当前桌面进程重新选择源码快照');
  await rejectLinks(expectedRootPath);
  const rootInfo = await fs.lstat(expectedRootPath);
  if (!rootInfo.isDirectory()) throw new Error('源码快照根目录不可用');
  const rootPath = await fs.realpath(expectedRootPath);
  const rootIdentity = process.platform === 'win32' ? rootPath.toLowerCase() : rootPath;
  const actualRootBindingSha256 = createHash('sha256')
    .update('bba-native-repository-root-v1\0' + taskId + '\0' + rootIdentity, 'utf8').digest('hex');
  if (actualRootBindingSha256 !== expectedRootBindingSha256)
    throw new Error('当前源码根目录身份已变化；请重新选择源码快照');
  const chosen = await dialog.showOpenDialog(owner, {
    title: '选择授权分析的 npm manifest 与可选 lockfile',
    defaultPath: rootPath,
    properties: ['openFile', 'multiSelections'],
    filters: [{ name: 'npm manifest / lockfile', extensions: ['json'] }],
  });
  if (chosen.canceled) return null;
  if (!Array.isArray(chosen.filePaths) || !chosen.filePaths.length || chosen.filePaths.length > MAX_FILES)
    throw new Error('所选依赖文件数量超出限制');
  const names = chosen.filePaths.map(file => path.resolve(file));
  const directory = path.dirname(names[0]);
  if (names.some(file => path.dirname(file).toLowerCase() !== directory.toLowerCase()))
    throw new Error('manifest 与 lockfile 必须来自同一目录');
  for (const file of names) {
    const relative = path.relative(rootPath, file);
    if (relative === '..' || relative.startsWith('..' + path.sep) || path.isAbsolute(relative))
      throw new Error('依赖清单必须位于当前源码快照根目录内');
  }
  const basenames = names.map(file => path.basename(file));
  if (basenames.some(name => !FILES.has(name)) || new Set(basenames.map(name => name.toLowerCase())).size !== basenames.length)
    throw new Error('只能选择唯一的 package.json 与一个 npm lockfile');
  if (!basenames.includes('package.json')) throw new Error('必须选择 package.json');
  if (basenames.filter(name => LOCKS.has(name)).length > 1) throw new Error('不能同时选择多个 npm lockfile');

  const files = [], manifest = [];
  let total = 0;
  for (const absolute of names) {
    await rejectLinks(absolute);
    const name = path.basename(absolute);
    const before = await fs.lstat(absolute);
    if (!before.isFile() || before.size > MAX_FILE_BYTES) throw new Error('依赖文件过大或不可读取');
    const handle = await fs.open(absolute, 'r');
    let bytes;
    try {
      const opened = await handle.stat();
      if (!opened.isFile() || opened.size !== before.size || opened.mtimeMs !== before.mtimeMs ||
          opened.ino !== before.ino || (before.dev && opened.dev && opened.dev !== before.dev))
        throw new Error('依赖文件选择期间发生变化');
      const buffer = Buffer.alloc(opened.size + 1);
      let offset = 0;
      while (offset < buffer.length) {
        const { bytesRead } = await handle.read(buffer, offset, buffer.length - offset, offset);
        if (!bytesRead) break;
        offset += bytesRead;
      }
      bytes = buffer.subarray(0, offset);
      const after = await handle.stat();
      const afterPath = await fs.lstat(absolute);
      if (afterPath.isSymbolicLink() || !afterPath.isFile() || afterPath.ino !== opened.ino ||
          afterPath.size !== after.size || afterPath.mtimeMs !== after.mtimeMs ||
          after.size !== opened.size || after.mtimeMs !== opened.mtimeMs || bytes.length !== opened.size)
        throw new Error('依赖文件读取期间发生变化');
      await rejectLinks(absolute);
    } finally { await handle.close(); }
    total += bytes.length;
    if (total > MAX_TOTAL_BYTES) throw new Error('依赖文件总大小超出限制');
    let source;
    try { source = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes); }
    catch { throw new Error('依赖文件必须为 UTF-8'); }
    files.push({ path: name, source });
    manifest.push({ path: name, bytes: bytes.length,
      sha256: createHash('sha256').update(bytes).digest('hex') });
  }
  manifest.sort((a, b) => a.path.localeCompare(b.path));
  files.sort((a, b) => a.path.localeCompare(b.path));
  return { taskId, selectionId: randomUUID(), files, manifest, rootPath,
    repositoryRootBindingSha256: actualRootBindingSha256 };
}

module.exports = { selectDependencySnapshot };
