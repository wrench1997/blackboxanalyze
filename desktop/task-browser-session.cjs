'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const { httpTargetURL, targetURL } = require('./policy.cjs');
const { authorizedScopeMatches, authorizedUrlInScope, validatePassiveWebScope } = require('./authorized-web-scope.cjs');

const TASK_ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const CONTEXT_REF = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const STATE_SCHEMA = 'bba-task-browser-page-v1';

function scopeMismatch() {
  const error = new Error('浏览器页面超出任务授权范围');
  error.code = 'task_browser_page_scope_mismatch';
  return error;
}

function validTaskId(taskId) {
  if (typeof taskId !== 'string' || !TASK_ID.test(taskId)) throw new Error('无效 task ID');
  return taskId.toLowerCase();
}

function taskPartition(taskId) {
  return `persist:bba-task-${validTaskId(taskId)}`;
}

function freshEvaluatorPartition(taskId, contextRef) {
  const id = validTaskId(taskId);
  if (typeof contextRef !== 'string' || !CONTEXT_REF.test(contextRef))
    throw new Error('无效 browser context ref');
  // Deliberately omit Electron's `persist:` prefix: every evaluator role gets
  // a new in-memory Chromium partition, never the user's task profile.
  return `bba-eval-${id}-${contextRef.toLowerCase()}`;
}

class TaskBrowserSessionStore {
  constructor(userDataDir, safeStorage) {
    if (typeof userDataDir !== 'string' || !userDataDir || !safeStorage ||
        typeof safeStorage.isEncryptionAvailable !== 'function' ||
        typeof safeStorage.encryptString !== 'function' ||
        typeof safeStorage.decryptString !== 'function') throw new TypeError('invalid secure browser-state store');
    this.root = path.join(path.resolve(userDataDir), 'browser-sessions');
    this.safeStorage = safeStorage;
  }

  file(taskId) {
    return path.join(this.root, `${validTaskId(taskId)}.json`);
  }

  taskPageUrl(value, origin, scopeContract) {
    let normalizedOrigin, page;
    if (scopeContract) {
      const scope = validatePassiveWebScope(scopeContract);
      if (!authorizedScopeMatches(scope, origin)) throw scopeMismatch();
      normalizedOrigin = httpTargetURL(`${origin}/`).origin;
      page = httpTargetURL(value);
      if (page.origin !== normalizedOrigin) throw scopeMismatch();
      if (!authorizedUrlInScope(value, scope))
        throw new Error('页面地址超出授权范围或包含被禁止的凭据查询参数');
    } else {
      try {
        normalizedOrigin = targetURL(`${origin}/`).origin;
        page = targetURL(value);
      } catch {
        throw new Error('当前仅支持已授权本机靶场');
      }
    }
    if (page.origin !== normalizedOrigin) throw scopeMismatch();
    return { normalizedOrigin, url: page.href };
  }

  async save(taskId, origin, currentURL, scopeContract = null) {
    const id = validTaskId(taskId);
    const page = this.taskPageUrl(currentURL, origin, scopeContract);
    if (!this.safeStorage.isEncryptionAvailable()) return { state: 'secure_storage_unavailable' };

    const ciphertext = this.safeStorage.encryptString(page.url);
    if (!Buffer.isBuffer(ciphertext) || ciphertext.length < 1 || ciphertext.length > 12288)
      throw new Error('本机浏览器恢复记录加密失败');
    const destination = this.file(id);
    const temporary = `${destination}.${randomUUID()}.tmp`;
    const record = JSON.stringify({ schema: STATE_SCHEMA, task_id: id,
      ciphertext: ciphertext.toString('base64') });
    await fs.mkdir(this.root, { recursive: true });
    try {
      await fs.writeFile(temporary, record, { encoding: 'utf8', flag: 'wx' });
      await fs.rename(temporary, destination);
    } catch (error) {
      await fs.rm(temporary, { force: true }).catch(() => {});
      throw error;
    }
    return { state: 'saved' };
  }

  async load(taskId, origin, scopeContract = null) {
    const id = validTaskId(taskId);
    let normalizedOrigin;
    try {
      if (scopeContract) {
        const scope = validatePassiveWebScope(scopeContract);
        if (!authorizedScopeMatches(scope, origin)) return { state: 'scope_mismatch' };
        normalizedOrigin = httpTargetURL(`${origin}/`).origin;
      } else normalizedOrigin = targetURL(`${origin}/`).origin;
    } catch { return { state: 'scope_mismatch' }; }
    if (!this.safeStorage.isEncryptionAvailable()) return { state: 'secure_storage_unavailable' };
    let raw;
    try {
      raw = await fs.readFile(this.file(id), 'utf8');
    } catch (error) {
      if (error.code === 'ENOENT') return { state: 'missing' };
      return { state: 'invalid' };
    }
    if (Buffer.byteLength(raw, 'utf8') > 16384) return { state: 'invalid' };
    try {
      const record = JSON.parse(raw);
      if (!record || Array.isArray(record) ||
          Object.keys(record).sort().join(',') !== 'ciphertext,schema,task_id' ||
          record.schema !== STATE_SCHEMA || record.task_id !== id ||
          typeof record.ciphertext !== 'string' || !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(record.ciphertext))
        return { state: 'invalid' };
      const ciphertext = Buffer.from(record.ciphertext, 'base64');
      if (ciphertext.length < 1 || ciphertext.length > 12288) return { state: 'invalid' };
      const url = this.safeStorage.decryptString(ciphertext);
      const page = this.taskPageUrl(url, origin, scopeContract);
      if (page.normalizedOrigin !== normalizedOrigin) return { state: 'scope_mismatch' };
      return { state: 'available', url: page.url };
    } catch (error) {
      if (error?.code === 'task_browser_page_scope_mismatch') return { state: 'scope_mismatch' };
      return { state: 'invalid' };
    }
  }

  async clear(taskId) {
    await fs.rm(this.file(taskId), { force: true });
  }
}

module.exports = { TaskBrowserSessionStore, taskPartition, freshEvaluatorPartition, STATE_SCHEMA };
