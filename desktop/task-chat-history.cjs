'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const { randomUUID } = require('node:crypto');

const TASK_ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const STORE_SCHEMA = 'bba-task-chat-history-v2';
// v1 kept 16 alternating chat turns and dropped tool calls entirely. That made a reloaded
// conversation a summary of itself: the reasoning and the commands that produced the answer
// were gone. v2 stores the transcript as it happened -- every turn, every step.
const LEGACY_SCHEMA = 'bba-task-chat-history-v1';
const MAX_TURNS = 400;
const MAX_CONTENT_CHARS = 200000;
const MAX_STEP_CHARS = 20000;
const MAX_STEPS_PER_TURN = 200;
const MAX_TOTAL_CHARS = 4 * 1024 * 1024;
const MAX_CIPHERTEXT_BYTES = 8 * 1024 * 1024;

function validTaskId(taskId) {
  if (typeof taskId !== 'string' || !TASK_ID.test(taskId)) throw new Error('无效 task ID');
  return taskId.toLowerCase();
}

// A turn is one exchange plus everything that happened inside it. The old shape forced
// strict user/assistant alternation, which cannot express a turn that ran twelve tools
// before answering -- so it either dropped the tools or dropped the turn.
function validateTurns(turns) {
  if (!Array.isArray(turns) || turns.length < 1 || turns.length > MAX_TURNS)
    throw new Error('会话记录超出本机保存限制');
  let totalChars = 0;
  const normalized = turns.map(turn => {
    if (!turn || typeof turn !== 'object' || Array.isArray(turn))
      throw new Error('会话记录格式无效');
    const role = turn.role;
    if (role !== 'user' && role !== 'assistant')
      throw new Error('会话记录格式无效');
    if (typeof turn.content !== 'string' || turn.content.length > MAX_CONTENT_CHARS)
      throw new Error('会话记录格式无效');
    totalChars += turn.content.length;

    const rawSteps = Array.isArray(turn.steps) ? turn.steps : [];
    if (rawSteps.length > MAX_STEPS_PER_TURN) throw new Error('会话记录超出本机保存限制');
    const steps = rawSteps.map(step => {
      if (!step || typeof step !== 'object' || Array.isArray(step))
        throw new Error('会话记录格式无效');
      const kind = typeof step.kind === 'string' ? step.kind.slice(0, 32) : 'tool';
      const label = typeof step.label === 'string' ? step.label.slice(0, 200) : '';
      const detail = typeof step.detail === 'string' ? step.detail.slice(0, MAX_STEP_CHARS) : '';
      const command = typeof step.command === 'string' ? step.command.slice(0, MAX_STEP_CHARS) : '';
      const path = typeof step.path === 'string' ? step.path.slice(0, 512) : '';
      const failed = step.failed === true;
      const status = ['returned', 'missing', 'received'].includes(step.status) ? step.status : null;
      totalChars += label.length + detail.length + command.length + path.length;
      return { kind, label, detail, command, path, failed, ...(status ? { status } : {}) };
    });

    const header = typeof turn.header === 'string' ? turn.header.slice(0, 200) : '';
    const meta = typeof turn.meta === 'string' ? turn.meta.slice(0, 80) : '';
    totalChars += header.length + meta.length;
    return { role, content: turn.content, header, meta, steps };
  });
  if (totalChars > MAX_TOTAL_CHARS) throw new Error('会话记录超出本机保存限制');
  return normalized;
}

class TaskChatHistoryStore {
  constructor(userDataDir, safeStorage) {
    if (typeof userDataDir !== 'string' || !userDataDir || !safeStorage ||
        typeof safeStorage.isEncryptionAvailable !== 'function' ||
        typeof safeStorage.encryptString !== 'function' ||
        typeof safeStorage.decryptString !== 'function')
      throw new TypeError('invalid secure chat-history store');
    this.root = path.join(path.resolve(userDataDir), 'task-chat-history');
    this.safeStorage = safeStorage;
  }

  file(taskId) {
    return path.join(this.root, `${validTaskId(taskId)}.json`);
  }

  async save(taskId, turns) {
    const id = validTaskId(taskId);
    const rows = validateTurns(turns);
    if (!this.safeStorage.isEncryptionAvailable()) return { state: 'secure_storage_unavailable' };
    const plaintext = JSON.stringify({ schema: STORE_SCHEMA, task_id: id, turns: rows });
    const ciphertext = this.safeStorage.encryptString(plaintext);
    if (!Buffer.isBuffer(ciphertext) || ciphertext.length < 1 ||
        ciphertext.length > MAX_CIPHERTEXT_BYTES) throw new Error('本机聊天记录加密失败');
    const destination = this.file(id);
    const temporary = `${destination}.${randomUUID()}.tmp`;
    const record = JSON.stringify({ schema: STORE_SCHEMA, task_id: id,
      ciphertext: ciphertext.toString('base64') });
    await fs.mkdir(this.root, { recursive: true });
    try {
      await fs.writeFile(temporary, record, { encoding: 'utf8', flag: 'wx' });
      await fs.rename(temporary, destination);
    } catch (error) {
      await fs.rm(temporary, { force: true }).catch(() => {});
      throw error;
    }
    return { state: 'saved', message_count: rows.length };
  }

  async load(taskId) {
    const id = validTaskId(taskId);
    const empty = { turns: [], pending_prompt: null };
    if (!this.safeStorage.isEncryptionAvailable())
      return { state: 'secure_storage_unavailable', ...empty };
    let record;
    try {
      const encoded = await fs.readFile(this.file(id), 'utf8');
      if (Buffer.byteLength(encoded, 'utf8') > MAX_CIPHERTEXT_BYTES * 2) throw new Error();
      record = JSON.parse(encoded);
    } catch (error) {
      if (error?.code === 'ENOENT') return { state: 'missing', ...empty };
      return { state: 'corrupt', ...empty };
    }
    // The envelope is the same for both schemas; the payload decides how to read it.
    if (!record || typeof record !== 'object' || Array.isArray(record) ||
        Object.keys(record).sort().join(',') !== 'ciphertext,schema,task_id' ||
        (record.schema !== STORE_SCHEMA && record.schema !== LEGACY_SCHEMA) ||
        record.task_id !== id ||
        typeof record.ciphertext !== 'string' || !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(record.ciphertext))
      return { state: 'corrupt', ...empty };
    try {
      const ciphertext = Buffer.from(record.ciphertext, 'base64');
      if (ciphertext.length < 1 || ciphertext.length > MAX_CIPHERTEXT_BYTES)
        return { state: 'corrupt', ...empty };
      const payload = JSON.parse(this.safeStorage.decryptString(ciphertext));
      if (!payload || typeof payload !== 'object' || Array.isArray(payload) ||
          payload.task_id !== id)
        return { state: 'corrupt', ...empty };

      // A v1 record holds plain messages. Read it, convert to turns with no steps, and the
      // next save writes it forward -- an old conversation is not thrown away because the
      // shape changed.
      if (payload.schema === LEGACY_SCHEMA && Array.isArray(payload.messages)) {
        const turns = payload.messages.map(row => ({
          role: row?.role === 'user' ? 'user' : 'assistant',
          content: typeof row?.content === 'string' ? row.content : '',
          header: '', meta: '', steps: [],
        }));
        return { state: 'available', turns, pending_prompt: null, migrated_from: LEGACY_SCHEMA };
      }

      if (payload.schema !== STORE_SCHEMA || !Array.isArray(payload.turns))
        return { state: 'corrupt', ...empty };
      return { state: 'available', turns: validateTurns(payload.turns), pending_prompt: null };
    } catch {
      return { state: 'corrupt', ...empty };
    }
  }

  async clear(taskId) {
    const id = validTaskId(taskId);
    await fs.rm(this.file(id), { force: true });
    return { task_id: id, cleared: true };
  }
}

module.exports = { TaskChatHistoryStore, validTaskId, validateTurns,
  MAX_TURNS, MAX_CONTENT_CHARS, MAX_TOTAL_CHARS };
