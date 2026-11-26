'use strict';

const { randomUUID } = require('node:crypto');
const { inScope, httpTargetURL, targetURL } = require('./policy.cjs');
const { redactURL, sanitizeHeaders } = require('./http-observation.cjs');

const MAX_PENDING = 8;
const MAX_HISTORY = 100;
const MAX_EDITABLE_FORM_BYTES = 8192;
const MAX_EDITABLE_FORM_FIELDS = 64;

function formHeaderValues(headers, name) {
  if (!headers || typeof headers !== 'object' || Array.isArray(headers)) return [];
  return Object.entries(headers).filter(([key]) => key.toLowerCase() === name);
}

function decodeFormComponent(value) {
  try { return decodeURIComponent(value.replace(/\+/g, ' ')); }
  catch { throw new Error('表单编码无效'); }
}

function encodeFormComponent(value) {
  return new URLSearchParams([['x', value]]).toString().slice(2);
}

function editablePostForm(request) {
  if (!request || typeof request.postData !== 'string' ||
      Buffer.byteLength(request.postData, 'utf8') > MAX_EDITABLE_FORM_BYTES) return null;
  const contentTypes = formHeaderValues(request.headers, 'content-type');
  if (contentTypes.length !== 1 || typeof contentTypes[0][1] !== 'string') return null;
  const [mime, ...params] = contentTypes[0][1].split(';').map(part => part.trim());
  if (mime.toLowerCase() !== 'application/x-www-form-urlencoded') return null;
  for (const param of params) {
    const match = /^charset\s*=\s*["']?([^"']+)["']?$/i.exec(param);
    if (!match || match[1].toLowerCase() !== 'utf-8') return null;
  }
  if (formHeaderValues(request.headers, 'content-encoding').length ||
      formHeaderValues(request.headers, 'transfer-encoding').length) return null;
  const body = request.postData;
  if (!body) return [];
  const segments = body.split('&');
  if (segments.length > MAX_EDITABLE_FORM_FIELDS) return null;
  const names = [];
  try {
    for (const segment of segments) {
      const equals = segment.indexOf('=');
      if (equals <= 0) return null;
      const name = decodeFormComponent(segment.slice(0, equals));
      if (!name || name.length > 128 || /[\x00-\x1f\x7f]/.test(name)) return null;
      // Reject malformed values before exposing the form editor.
      decodeFormComponent(segment.slice(equals + 1));
      names.push(name);
    }
  } catch { return null; }
  return [...new Set(names)];
}

function safePathOverride(value, origin) {
  if (typeof value !== 'string' || !value.startsWith('/') || value.startsWith('//') ||
      value.length > 1024 || /[?#\\\x00-\x20\x7f]/.test(value)) {
    throw new Error('路径必须是本任务 origin 下的绝对路径，且不能含查询串或片段');
  }
  for (const encoded of value.split('/').slice(1)) {
    let segment;
    try { segment = decodeURIComponent(encoded); }
    catch { throw new Error('路径编码无效'); }
    if (segment === '.' || segment === '..' || segment.includes('/') || segment.includes('\\'))
      throw new Error('路径不能包含路径穿越或编码分隔符');
  }
  let parsed;
  try { parsed = new URL(value, `${origin}/`); }
  catch { throw new Error('路径格式无效'); }
  if (parsed.origin !== origin || parsed.search || parsed.hash || parsed.username || parsed.password)
    throw new Error('路径必须属于当前任务授权 origin');
  return parsed.pathname;
}

class BrowserInterception {
  constructor(contents, { ready = Promise.resolve(), emit = () => {}, isPaused = () => false } = {}) {
    this.contents = contents;
    this.debugger = contents.debugger;
    this.ready = ready;
    this.emit = emit;
    this.isPaused = isPaused;
    this.enabled = false;
    this.origin = null;
    this.pending = new Map();
    this.history = [];
    this.error = '';
    this.listeners = new Map();
    this.onMessage = (_event, method, params) => {
      if (method === 'Fetch.requestPaused') void this.#handlePaused(params).catch(() => {
        this.error = 'Chromium 请求拦截失败；请检查 HTTP 历史，不要自动重发';
        this.#publishState();
      });
    };
    this.onDetach = () => {
      this.enabled = false;
      this.origin = null;
      this.error = 'Chromium 拦截通道已断开';
      for (const entry of this.pending.values()) this.#finishRecord(entry.record, 'result_unknown');
      this.pending.clear();
      this.#publishState();
    };
    this.debugger.on('message', this.onMessage);
    this.debugger.on('detach', this.onDetach);
  }

  getState() {
    return {
      enabled: this.enabled,
      origin: this.origin,
      suspended: Boolean(this.isPaused()),
      pending_count: this.pending.size,
      pending: [...this.pending.values()].map(entry => entry.record),
      history: this.history.slice(-MAX_HISTORY),
      error: this.error,
    };
  }

  on(event, listener) {
    if (typeof event !== 'string' || typeof listener !== 'function') throw new TypeError('invalid interception listener');
    const rows = this.listeners.get(event) || [];
    rows.push(listener);
    this.listeners.set(event, rows);
    return this;
  }

  clearHistory() {
    if (this.pending.size) throw new Error('仍有待处理请求，不能切换任务记录');
    this.history = [];
    this.error = '';
    this.#publishState();
    return this.getState();
  }

  async arm(origin) {
    const normalized = httpTargetURL(String(origin).endsWith('/') ? String(origin) : `${origin}/`).origin;
    if (normalized !== origin) throw new Error('拦截目标必须是当前任务授权的 HTTP(S) origin');
    try { targetURL(`${normalized}/`); }
    catch { throw new Error('请求拦截仅支持已授权本机靶场'); }
    await this.ready;
    if (!this.debugger.isAttached()) throw new Error('Chromium 调试通道未连接');
    if (this.enabled && this.origin === normalized) return this.getState();
    if (this.enabled && this.origin !== normalized) await this.disarm({ pendingAction: 'fail' });
    this.enabled = true;
    this.origin = normalized;
    this.error = '';
    try {
      await this.debugger.sendCommand('Fetch.enable', {
        patterns: [{ urlPattern: `${normalized}/*`, requestStage: 'Request' }],
        handleAuthRequests: false,
      });
    } catch (error) {
      this.enabled = false;
      this.origin = null;
      throw error;
    }
    this.#publishState();
    return this.getState();
  }

  async disarm({ pendingAction = 'continue' } = {}) {
    if (!['continue', 'fail'].includes(pendingAction)) throw new Error('无效的拦截收尾动作');
    const hadSession = this.enabled;
    this.enabled = false;
    await Promise.all([...this.pending.keys()].map(id => this.#resolve(id, pendingAction)));
    if (hadSession && this.debugger.isAttached()) {
      try { await this.debugger.sendCommand('Fetch.disable'); }
      catch { this.error = '无法关闭 Chromium 拦截通道'; }
    }
    this.origin = null;
    this.#publishState();
    return this.getState();
  }

  async setSuspended(suspended) {
    if (!suspended) {
      this.#publishState();
      return this.getState();
    }
    await Promise.all([...this.pending.keys()].map(id => this.#resolve(id, 'fail', 'blocked_by_pause')));
    this.#publishState();
    return this.getState();
  }

  async continue(publicId) { return this.#resolve(publicId, 'continue'); }
  async drop(publicId) { return this.#resolve(publicId, 'fail'); }

  async editGetPathAndContinue(publicId, path) {
    const entry = this.pending.get(publicId);
    if (!entry) throw new Error('该请求已处理或不属于当前拦截队列');
    if (entry.record.method !== 'GET') throw new Error('路径编辑目前只允许 GET 请求');
    if (entry.record.body_present) throw new Error('带请求体的 GET 暂不允许路径编辑');
    const rawURL = entry.request?.url;
    let original;
    try { original = new URL(rawURL); }
    catch { throw new Error('原始请求 URL 无效'); }
    if (!this.origin || !inScope(original.href, this.origin))
      throw new Error('原始请求不属于当前任务授权 origin');
    const safePath = safePathOverride(path, this.origin);
    const modified = new URL(original.href);
    modified.pathname = safePath;
    if (modified.href === original.href) throw new Error('路径没有变化');
    return this.#resolve(publicId, 'continue', null, { url: modified.href }, 'path');
  }

  async editGetQueryValueAndContinue(publicId, name, value) {
    const entry = this.pending.get(publicId);
    if (!entry) throw new Error('该请求已处理或不属于当前拦截队列');
    if (entry.record.method !== 'GET') throw new Error('查询参数编辑目前只允许 GET 请求');
    if (entry.record.body_present) throw new Error('带请求体的 GET 暂不允许查询参数编辑');
    if (typeof name !== 'string' || !name || name.length > 256 || /[\x00-\x1f\x7f]/.test(name))
      throw new Error('查询参数名称无效');
    if (typeof value !== 'string' || value.length > 2048 || /[\x00\r\n\x7f]/.test(value))
      throw new Error('新参数值无效或过长');
    const rawURL = entry.request?.url;
    let original;
    try { original = new URL(rawURL); }
    catch { throw new Error('原始请求 URL 无效'); }
    if (!this.origin || !inScope(original.href, this.origin))
      throw new Error('原始请求不属于当前任务授权 origin');
    const matches = original.searchParams.getAll(name);
    if (matches.length !== 1) throw new Error('只允许修改恰好出现一次的现有查询参数');
    if (matches[0] === value) throw new Error('参数值没有变化');
    original.searchParams.set(name, value);
    if (original.href.length > 8192 || original.origin !== this.origin)
      throw new Error('修改后的请求 URL 超出限制或离开授权 origin');
    return this.#resolve(publicId, 'continue', null, { url: original.href }, 'query_value');
  }

  async editPostFormValueAndContinue(publicId, name, value) {
    const entry = this.pending.get(publicId);
    if (!entry) throw new Error('该请求已处理或不属于当前拦截队列');
    if (entry.record.method !== 'POST') throw new Error('正文参数编辑目前只允许 POST 请求');
    if (entry.record.modified) throw new Error('该请求已经修改过，不能再次编辑');
    if (typeof name !== 'string' || !name || name.length > 128 || /[\x00-\x1f\x7f]/.test(name))
      throw new Error('表单字段名称无效');
    if (typeof value !== 'string' || value.length > 2048 || /[\x00-\x1f\x7f]/.test(value))
      throw new Error('新表单值无效或过长');
    const rawURL = entry.request?.url;
    let original;
    try { original = new URL(rawURL); }
    catch { throw new Error('原始请求 URL 无效'); }
    if (!this.origin || !inScope(original.href, this.origin))
      throw new Error('原始请求不属于当前任务授权 origin');
    const names = editablePostForm(entry.request);
    if (!names || !names.includes(name)) throw new Error('仅支持可识别的 UTF-8 表单字段');
    const segments = entry.request.postData.split('&');
    const matches = [];
    for (let index = 0; index < segments.length; index += 1) {
      const segment = segments[index];
      const equals = segment.indexOf('=');
      if (equals <= 0) throw new Error('表单结构无效');
      const fieldName = decodeFormComponent(segment.slice(0, equals));
      if (fieldName === name) matches.push({ index, equals, current: decodeFormComponent(segment.slice(equals + 1)) });
    }
    if (matches.length !== 1) throw new Error('只允许修改恰好出现一次的现有表单字段');
    if (matches[0].current === value) throw new Error('表单值没有变化');
    segments[matches[0].index] = segments[matches[0].index].slice(0, matches[0].equals + 1) + encodeFormComponent(value);
    const modifiedBody = segments.join('&');
    const modifiedBytes = Buffer.byteLength(modifiedBody, 'utf8');
    if (modifiedBytes > MAX_EDITABLE_FORM_BYTES) throw new Error('修改后的表单超过大小限制');

    const overrides = { postData: Buffer.from(modifiedBody, 'utf8').toString('base64') };
    const contentLengths = formHeaderValues(entry.request.headers, 'content-length');
    if (contentLengths.length > 1) throw new Error('请求长度头不唯一，不能安全修改');
    if (contentLengths.length === 1) {
      const [headerName, rawLength] = contentLengths[0];
      const originalBytes = Buffer.byteLength(entry.request.postData, 'utf8');
      if (typeof rawLength !== 'string' || !/^\d+$/.test(rawLength) || Number(rawLength) !== originalBytes)
        throw new Error('原始请求长度与表单不一致，不能安全修改');
      overrides.headers = Object.entries(entry.request.headers).map(([key, headerValue]) => ({
        name: key, value: key.toLowerCase() === 'content-length' ? String(modifiedBytes) : String(headerValue),
      }));
      if (!overrides.headers.some(header => header.name === headerName))
        throw new Error('请求长度头状态变化，不能安全修改');
    }
    return this.#resolve(publicId, 'continue', null, overrides, 'post_form_value');
  }

  async #handlePaused(params) {
    const requestId = params?.requestId;
    if (typeof requestId !== 'string' || !requestId) return;
    if (!this.enabled || !this.origin || !this.debugger.isAttached()) {
      await this.#send(requestId, 'continue');
      return;
    }
    const url = params.request?.url;
    if (this.isPaused() || !inScope(url, this.origin)) {
      await this.#send(requestId, 'fail');
      return;
    }
    if (this.pending.size >= MAX_PENDING) {
      const overflow = this.#makeRecord(params, 'rejected_over_capacity');
      this.#pushHistory(overflow);
      this.#publishRecord(overflow);
      try { await this.#send(requestId, 'fail'); }
      catch (error) {
        this.#setRecordState(overflow, 'result_unknown');
        this.#publishRecord(overflow);
        throw error;
      }
      return;
    }
    const record = this.#makeRecord(params, 'paused');
    this.pending.set(record.id, {
      requestId,
      record,
      // Raw request data remains only in this in-memory pending slot. It is
      // never emitted or persisted; it is needed to preserve the query while
      // a user edits only the path.
      request: {
        url: params.request.url,
        method: params.request.method,
        headers: params.request.headers,
        postData: params.request.postData,
      },
    });
    this.#pushHistory(record);
    this.#publishRecord(record);
    this.#publishState();
  }

  #makeRecord(params, state) {
    const request = params.request || {};
    const url = typeof request.url === 'string' ? request.url : '';
    const postData = typeof request.postData === 'string' ? request.postData : '';
    const record = {
      id: randomUUID(),
      revision: 1,
      method: String(request.method || 'GET').toUpperCase().slice(0, 16),
      url: redactURL(url),
      type: String(params.resourceType || 'Other').slice(0, 40),
      time: new Date().toISOString(),
      request_headers: sanitizeHeaders(request.headers, 'request', url),
      body_present: postData.length > 0,
      body_bytes: Buffer.byteLength(postData, 'utf8'),
      modified: false,
      state,
    };
    const editableFields = request.method?.toUpperCase() === 'POST'
      ? editablePostForm({ postData, headers: request.headers }) : null;
    if (Array.isArray(editableFields) && editableFields.length)
      record.form_field_names = editableFields;
    return record;
  }

  async #resolve(publicId, action, stateOverride = null, continueOverrides = null, modifiedComponent = null) {
    const entry = this.pending.get(publicId);
    if (!entry) throw new Error('该请求已处理或不属于当前拦截队列');
    if (continueOverrides && (continueOverrides.url || continueOverrides.postData)) {
      if (continueOverrides.url) entry.record.url = redactURL(continueOverrides.url);
      entry.record.modified = true;
      entry.record.modified_component = modifiedComponent;
    }
    this.pending.delete(publicId);
    this.#setRecordState(entry.record, stateOverride || (action === 'continue' ? 'continuing' : 'dropping'));
    this.#publishRecord(entry.record);
    try {
      await this.#send(entry.requestId, action, continueOverrides);
      this.#setRecordState(entry.record, stateOverride || (action === 'continue' ? 'continued' : 'dropped'));
    } catch {
      this.#setRecordState(entry.record, 'result_unknown');
      this.error = 'Chromium 未返回拦截动作回执；请检查 HTTP 历史，不要自动重发';
    }
    this.#publishRecord(entry.record);
    this.#publishState();
    return entry.record;
  }

  async #send(requestId, action, continueOverrides = null) {
    if (!this.debugger.isAttached()) throw new Error('Chromium 调试通道未连接');
    if (action === 'continue') return this.debugger.sendCommand('Fetch.continueRequest', {
      requestId, ...(continueOverrides || {}),
    });
    return this.debugger.sendCommand('Fetch.failRequest', { requestId, errorReason: 'BlockedByClient' });
  }

  #finishRecord(record, state) {
    this.#setRecordState(record, state);
    this.#publishRecord(record);
  }

  #setRecordState(record, state) {
    if (record.state === state) return;
    record.state = state;
    record.revision += 1;
  }

  #pushHistory(record) {
    this.history.push(record);
    if (this.history.length > MAX_HISTORY) this.history.splice(0, this.history.length - MAX_HISTORY);
  }

  #publishRecord(record) {
    const value = { ...record };
    this.emit('interception-request', value);
    for (const listener of this.listeners.get('interception-request') || []) listener(value);
  }
  #publishState() { this.emit('interception-state', this.getState()); }
}

module.exports = {
  BrowserInterception, MAX_PENDING, MAX_HISTORY, MAX_EDITABLE_FORM_BYTES,
  decodeFormComponent, encodeFormComponent, editablePostForm,
};
