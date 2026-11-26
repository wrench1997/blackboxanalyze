'use strict';
const fs = require('node:fs/promises');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const { validTaskId, validateTurns } = require('./task-chat-history.cjs');
const SCHEMA = 'bba-conversation-v1';

// New conversations are stored separately from the existing task history and database.
class ConversationStore {
  constructor(userDataDir, safeStorage) {
    this.root = path.join(path.resolve(userDataDir), 'conversations-v1');
    this.safeStorage = safeStorage;
    this.pending = new Map();
  }
  file(id) { return path.join(this.root, `${validTaskId(id)}.json`); }
  async create(workspaceId, turns) {
    if (!this.safeStorage.isEncryptionAvailable()) return { state: 'secure_storage_unavailable' };
    if (workspaceId !== null && (typeof workspaceId !== 'string' || !workspaceId || workspaceId.length > 128))
      throw new Error('workspace_id_invalid');
    const id = randomUUID(), rows = validateTurns(turns), now = Date.now();
    const payload = { schema: SCHEMA, id, workspace_id: workspaceId, created_at: now, updated_at: now, turns: rows };
    const encrypted = this.safeStorage.encryptString(JSON.stringify(payload));
    if (!Buffer.isBuffer(encrypted) || encrypted.length < 1 || encrypted.length > 8 * 1024 * 1024)
      throw new Error('conversation_encryption_failed');
    const envelope = JSON.stringify({ schema: SCHEMA, id, ciphertext: encrypted.toString('base64') });
    return this.exclusive(id, async () => {
      await fs.mkdir(this.root, { recursive: true });
      await fs.writeFile(this.file(id), envelope, { encoding: 'utf8', flag: 'wx' });
      return { state: 'created', id };
    });
  }
  async exclusive(id, operation) {
    const previous = this.pending.get(id) || Promise.resolve();
    const current = previous.catch(() => {}).then(operation);
    this.pending.set(id, current);
    try { return await current; }
    finally { if (this.pending.get(id) === current) this.pending.delete(id); }
  }
  async load(id) {
    id = validTaskId(id);
    return this.exclusive(id, () => this.readRecord(id));
  }
  async readRecord(id) {
    if (!this.safeStorage.isEncryptionAvailable()) return { state: 'secure_storage_unavailable' };
    try {
      const encoded = await fs.readFile(this.file(id), 'utf8');
      if (Buffer.byteLength(encoded) > 16 * 1024 * 1024) throw Error('oversize');
      const record = JSON.parse(encoded);
      if (record.schema !== SCHEMA || record.id !== id || typeof record.ciphertext !== 'string' ||
          !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(record.ciphertext)) throw Error('invalid');
      const data = JSON.parse(this.safeStorage.decryptString(Buffer.from(record.ciphertext, 'base64')));
      if (data.schema !== SCHEMA || data.id !== id ||
          !(data.workspace_id === null || (typeof data.workspace_id === 'string' && data.workspace_id.length > 0 && data.workspace_id.length <= 128)) ||
          !Number.isSafeInteger(data.created_at) || !Number.isSafeInteger(data.updated_at)) throw Error('invalid');
      return { state: 'available', ...data, turns: validateTurns(data.turns) };
    } catch (error) { return { state: error?.code === 'ENOENT' ? 'missing' : 'corrupt' }; }
  }
  async update(id, turns) {
    id = validTaskId(id);
    return this.exclusive(id, async () => {
      const existing = await this.readRecord(id);
      if (existing.state !== 'available') return { state: existing.state };
      const payload = { schema: SCHEMA, id, workspace_id: existing.workspace_id,
        created_at: existing.created_at, updated_at: Date.now(), turns: validateTurns(turns) };
      const encrypted = this.safeStorage.encryptString(JSON.stringify(payload));
      if (!Buffer.isBuffer(encrypted) || encrypted.length < 1 || encrypted.length > 8 * 1024 * 1024)
        throw new Error('conversation_encryption_failed');
      const envelope = JSON.stringify({ schema: SCHEMA, id, ciphertext: encrypted.toString('base64') });
      const temporary = `${this.file(id)}.${randomUUID()}.tmp`;
      try {
        await fs.writeFile(temporary, envelope, { encoding: 'utf8', flag: 'wx' });
        await fs.rename(temporary, this.file(id));
      } catch (error) { await fs.rm(temporary, { force: true }).catch(() => {}); throw error; }
      return { state: 'saved', id };
    });
  }
  // Permanent delete. Archive only hides a row; this removes the file.
  //
  // The record is encrypted at rest, so "delete" has to mean the ciphertext is gone from
  // disk -- not flagged, not moved to a trash directory that a later list() would still
  // walk. `fs.rm` with force:false so a missing file is reported as missing rather than
  // silently succeeding, and the whole thing runs under the same per-id lock as update()
  // so a save in flight cannot resurrect the file after the delete.
  async remove(id) {
    id = validTaskId(id);
    return this.exclusive(id, async () => {
      if (!this.safeStorage.isEncryptionAvailable()) return { state: 'secure_storage_unavailable' };
      try {
        await fs.rm(this.file(id), { force: false });
      } catch (error) {
        if (error?.code === 'ENOENT') return { state: 'missing', id };
        throw error;
      }
      return { state: 'deleted', id };
    });
  }

  async list() {
    if (!this.safeStorage.isEncryptionAvailable()) return { state: 'secure_storage_unavailable', conversations: [] };
    let names;
    try { names = await fs.readdir(this.root); }
    catch (error) { if (error?.code === 'ENOENT') return { state: 'available', conversations: [], unreadable: 0 }; throw error; }
    const ids = names.filter(name => /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.json$/i.test(name));
    if (ids.length > 10000) throw new Error('conversation_list_limit_exceeded');
    const conversations = []; let unreadable = 0;
    for (const name of ids) {
      const record = await this.load(name.slice(0, -5));
      if (record.state !== 'available') { unreadable++; continue; }
      const first = record.turns.find(turn => turn.role === 'user' && turn.content.trim());
      conversations.push({ id: record.id, workspace_id: record.workspace_id, updated_at: record.updated_at,
        title: first ? first.content.trim().replace(/\s+/g, ' ').slice(0, 80) : '新对话' });
    }
    conversations.sort((a, b) => b.updated_at - a.updated_at || a.id.localeCompare(b.id));
    return { state: 'available', conversations, unreadable };
  }
}
module.exports = { ConversationStore };
