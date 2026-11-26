'use strict';

// Native-dialog selections only: never accept a path supplied by web content or
// the planner. Source stays in the main process and is not returned to renderer.
const fs = require('node:fs/promises');
const path = require('node:path');
const { createHash, randomUUID } = require('node:crypto');
const { TextDecoder } = require('node:util');

const MAX_FILES = 48, MAX_FILE_BYTES = 128 * 1024, MAX_TOTAL_BYTES = 1024 * 1024;
const EXTENSIONS = new Set(['.py', '.go', '.java', '.js', '.jsx', '.ts', '.tsx']);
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

async function selectRepositorySnapshot({ dialog, owner, taskId }) {
  if (typeof taskId !== 'string' || !UUID.test(taskId)) throw new Error('无效任务');
  const rootChoice = await dialog.showOpenDialog(owner, {
    title: '选择授权分析的本地仓库根目录', properties: ['openDirectory'],
  });
  if (rootChoice.canceled) return null;
  if (!Array.isArray(rootChoice.filePaths) || rootChoice.filePaths.length !== 1)
    throw new Error('仓库根目录选择无效');
  const selectedRoot = path.resolve(rootChoice.filePaths[0]);
  await rejectLinks(selectedRoot);
  const rootInfo = await fs.lstat(selectedRoot);
  if (!rootInfo.isDirectory()) throw new Error('仓库根目录必须是普通目录');
  const rootPath = await fs.realpath(selectedRoot);
  const rootIdentity = process.platform === 'win32' ? rootPath.toLowerCase() : rootPath;
  const repositoryRootBindingSha256 = createHash('sha256')
    .update('bba-native-repository-root-v1\0' + taskId + '\0' + rootIdentity, 'utf8').digest('hex');
  const chosen = await dialog.showOpenDialog(owner, {
    title: '选择授权分析的源码文件', defaultPath: rootPath,
    properties: ['openFile', 'multiSelections'],
    filters: [{ name: '支持的源码', extensions: ['py', 'go', 'java', 'js', 'jsx', 'ts', 'tsx'] }],
  });
  if (chosen.canceled) return null;
  if (!Array.isArray(chosen.filePaths) || !chosen.filePaths.length || chosen.filePaths.length > MAX_FILES)
    throw new Error('所选文件数量超出限制');
  const names = chosen.filePaths.map(file => path.resolve(file));
  const seen = new Set(), files = [], manifest = [];
  let total = 0;
  for (const absolute of names) {
    if (!EXTENSIONS.has(path.extname(absolute))) throw new Error('不支持的源码类型');
    await rejectLinks(absolute);
    const relativeToRoot = path.relative(rootPath, absolute);
    if (!relativeToRoot || relativeToRoot === '..' || relativeToRoot.startsWith('..' + path.sep) ||
        path.isAbsolute(relativeToRoot))
      throw new Error('所选源码必须位于刚才选择的仓库根目录内');
    const relative = relativeToRoot.split(path.sep).join('/');
    if (!relative || relative.split('/').some(p => !p || p === '.' || p === '..') || /[\x00-\x1f\x7f:]/.test(relative))
      throw new Error('所选源码路径无效');
    const identity = relative.toLowerCase();
    if (seen.has(identity)) throw new Error('所选源码路径重复');
    seen.add(identity);
    const before = await fs.lstat(absolute);
    if (!before.isFile() || before.size > MAX_FILE_BYTES) throw new Error('源码文件过大或不可读取');
    const handle = await fs.open(absolute, 'r');
    let bytes;
    try {
      const opened = await handle.stat();
      if (!opened.isFile() || opened.size !== before.size || opened.mtimeMs !== before.mtimeMs || opened.ino !== before.ino ||
          (before.dev && opened.dev && opened.dev !== before.dev))
        throw new Error('源码选择期间发生变化');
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
        throw new Error('源码读取期间发生变化');
      await rejectLinks(absolute);
    } finally { await handle.close(); }
    total += bytes.length;
    if (total > MAX_TOTAL_BYTES) throw new Error('源码总大小超出限制');
    let source;
    try { source = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes); }
    catch { throw new Error('源码必须为 UTF-8'); }
    files.push({ path: relative, source });
    manifest.push({ path: relative, bytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') });
  }
  return { taskId, selectionId: randomUUID(), files, manifest, rootPath,
    repositoryRootBindingSha256 };
}

module.exports = { selectRepositorySnapshot };
