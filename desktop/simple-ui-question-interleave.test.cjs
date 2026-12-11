'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const crypto = require('node:crypto');

const CHAT_PATH = path.join(__dirname, 'simple-ui', 'chat.js');
const CSS_PATH = path.join(__dirname, 'simple-ui', 'style.css');
const CONFIG_PATH = path.join(__dirname, 'simple-ui', 'config.js');
const MODEL_PATH = path.join(__dirname, 'simple-ui', 'event-model.js');

function matchesSimpleSelector(node, selector) {
  const s = selector.trim();
  if (!s) return false;
  if (s.includes(' ')) {
    // Handles `a > b` or `a b` cleanly for the selectors chat.js queries.
    const parts = s.split(/\s*>\s*/);
    if (parts.length === 2) {
      return matchesSimpleSelector(node, parts[1]) && node.parentNode && matchesSimpleSelector(node.parentNode, parts[0]);
    }
  }
  const tokens = s.split(/(?=[.#\[])/).filter(Boolean);
  let tag = null;
  const classes = [];
  let attr = null;
  for (const tok of tokens) {
    if (tok.startsWith('.')) classes.push(tok.slice(1));
    else if (tok.startsWith('[')) {
      const m = /^\[([^=\]]+)(?:="([^"]*)")?\]$/.exec(tok);
      if (m) attr = { name: m[1], value: m[2] };
    } else if (/^[a-z0-9_-]+$/i.test(tok)) {
      tag = tok.toLowerCase();
    }
  }
  if (tag && node.tagName.toLowerCase() !== tag) return false;
  for (const c of classes) {
    if (!node.classList.contains(c)) return false;
  }
  if (attr) {
    const val = node.getAttribute(attr.name);
    if (attr.value === undefined ? val === null : val !== attr.value) return false;
  }
  return true;
}

function createDomEnv(invokeHandler) {
  class MockClassList {
    constructor(el) { this.el = el; }
    _set() { return new Set(String(this.el._className || '').split(/\s+/).filter(Boolean)); }
    _save(set) { this.el._className = [...set].join(' '); }
    add(...names) { const s = this._set(); for (const n of names) if (n) s.add(n); this._save(s); }
    remove(...names) { const s = this._set(); for (const n of names) s.delete(n); this._save(s); }
    toggle(n, force) {
      const s = this._set();
      const on = force === undefined ? !s.has(n) : Boolean(force);
      if (on) s.add(n); else s.delete(n);
      this._save(s);
      return on;
    }
    contains(n) { return this._set().has(n); }
  }

  class MockElement {
    constructor(tagName = 'div', id = '') {
      this.tagName = String(tagName).toUpperCase();
      this.id = id;
      this.children = [];
      this.parentNode = null;
      this._className = '';
      this.classList = new MockClassList(this);
      this.dataset = {};
      this.attributes = {};
      this.listeners = new Map();
      this.style = {};
      this.hidden = false;
      this.disabled = false;
      this.readOnly = false;
      this.open = false;
      this.value = '';
      this._text = '';
      this._html = '';
      this.scrollHeight = 100;
      this.clientHeight = 100;
      this.scrollTop = 0;
    }
    get isConnected() {
      let cur = this;
      while (cur) {
        if (cur === doc.body || cur.id === 'transcript') return true;
        cur = cur.parentNode;
      }
      return false;
    }
    get className() { return this._className; }
    set className(v) { this._className = String(v || ''); }
    get textContent() {
      if (!this.children.length) return this._text;
      return this.children.map(c => c.textContent).join('');
    }
    set textContent(v) {
      this.children = [];
      this._text = String(v ?? '');
      this._html = '';
    }
    set innerHTML(v) {
      this.children = [];
      this._html = String(v ?? '');
      this._text = '';
    }
    get innerHTML() { return this._html; }
    setAttribute(k, v) { this.attributes[k] = String(v); }
    getAttribute(k) { return Object.hasOwn(this.attributes, k) ? this.attributes[k] : null; }
    _detach(node) {
      if (!node || !node.parentNode) return;
      const siblings = node.parentNode.children;
      const idx = siblings.indexOf(node);
      if (idx >= 0) siblings.splice(idx, 1);
      node.parentNode = null;
    }
    append(...nodes) {
      this._text = '';
      for (const n of nodes) {
        if (typeof n === 'string') {
          const span = new MockElement('span');
          span._text = n;
          span.parentNode = this;
          this.children.push(span);
        } else if (n) {
          this._detach(n);
          n.parentNode = this;
          this.children.push(n);
        }
      }
    }
    prepend(...nodes) {
      this._text = '';
      for (let i = nodes.length - 1; i >= 0; i--) {
        const n = nodes[i];
        if (!n || typeof n === 'string') continue;
        this._detach(n);
        n.parentNode = this;
        this.children.unshift(n);
      }
    }
    after(...nodes) {
      if (!this.parentNode) return;
      const list = this.parentNode.children;
      const idx = list.indexOf(this);
      if (idx < 0) return;
      let offset = 1;
      for (const n of nodes) {
        if (!n || typeof n === 'string') continue;
        this._detach(n);
        n.parentNode = this.parentNode;
        list.splice(idx + offset++, 0, n);
      }
    }
    replaceWith(node) {
      if (!this.parentNode || !node) return;
      const list = this.parentNode.children;
      const idx = list.indexOf(this);
      if (idx < 0) return;
      this._detach(node);
      node.parentNode = this.parentNode;
      list.splice(idx, 1, node);
      this.parentNode = null;
    }
    remove() { this._detach(this); }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    async dispatchEvent(ev) {
      const list = this.listeners.get(ev.type) || [];
      for (const fn of [...list]) await fn(ev);
    }
    async click() {
      if (this.disabled) return;
      await this.dispatchEvent({ type: 'click', target: this, preventDefault() {} });
    }
    focus() {}
    setSelectionRange() {}
    querySelectorAll(selector) {
      const selectors = selector.split(',').map(s => s.trim()).filter(Boolean);
      const out = [];
      const walk = (node) => {
        for (const child of node.children) {
          if (selectors.some(sel => matchesSimpleSelector(child, sel))) out.push(child);
          walk(child);
        }
      };
      walk(this);
      return out;
    }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  }

  const byId = new Map();
  const transcript = new MockElement('div', 'transcript');
  byId.set('transcript', transcript);
  const body = new MockElement('body');
  body.append(transcript);

  const doc = {
    readyState: 'complete',
    body,
    createElement(tag) { return new MockElement(tag); },
    getElementById(id) {
      if (!byId.has(id)) byId.set(id, new MockElement(id === 'prompt' ? 'textarea' : 'div', id));
      return byId.get(id);
    },
    querySelectorAll() { return []; },
    addEventListener() {},
  };

  const intervals = new Set();
  const timeouts = new Set();
  const storage = new Map();
  const windowObj = {
    __TAURI__: {
      core: { invoke: invokeHandler },
      event: { listen: async () => () => {} },
    },
    BBACommands: { register() {}, refresh() {} },
    BBAMarkdown: { render(container, md) { container.textContent = md; } },
    BBAEventModel: require(MODEL_PATH),
    addEventListener() {},
    dispatchEvent() {},
    location: { protocol: 'http:' },
  };
  windowObj.window = windowObj;

  const context = {
    window: windowObj,
    document: doc,
    localStorage: {
      getItem: k => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, String(v)),
      removeItem: k => storage.delete(k),
    },
    crypto: { randomUUID: () => crypto.randomUUID() },
    navigator: {},
    CustomEvent: class CustomEvent { constructor(type, init = {}) { this.type = type; this.detail = init.detail; } },
    Event: class Event { constructor(type) { this.type = type; } },
    MutationObserver: class MutationObserver { observe() {} disconnect() {} },
    ResizeObserver: class ResizeObserver { observe() {} disconnect() {} },
    requestAnimationFrame(cb) { return setTimeout(cb, 0); },
    setInterval(fn, ms) {
      const h = setInterval(fn, ms);
      if (typeof h.unref === 'function') h.unref();
      intervals.add(h);
      return h;
    },
    clearInterval(h) { intervals.delete(h); clearInterval(h); },
    setTimeout(fn, ms) {
      const h = setTimeout(fn, ms);
      if (typeof h.unref === 'function') h.unref();
      timeouts.add(h);
      return h;
    },
    clearTimeout(h) { timeouts.delete(h); clearTimeout(h); },
    console,
    URL,
  };
  vm.createContext(context);
  vm.runInContext(fs.readFileSync(CONFIG_PATH, 'utf8'), context);
  vm.runInContext(fs.readFileSync(MODEL_PATH, 'utf8'), context);
  const chatSrc = fs.readFileSync(CHAT_PATH, 'utf8') +
    '\n;globalThis.__CHAT_EXPORTS__ = { transcript, handleEvent, transcriptSnapshot, renderHistory, userQuestions, getSessionId: () => sessionId, setConnected: v => { connected = v; } };';
  vm.runInContext(chatSrc, context);
  context.__CHAT_EXPORTS__.setConnected(true);
  return {
    ...context.__CHAT_EXPORTS__,
    cleanup() {
      for (const h of intervals) clearInterval(h);
      for (const h of timeouts) clearTimeout(h);
    },
  };
}

test('question card avoids yellow approval styling, submits, collapses form immediately, and handles errors', async () => {
  const sent = [];
  let shouldFail = true;
  const env = createDomEnv(async (cmd, payload) => {
    sent.push({ cmd, payload });
    if (cmd === 'dsh_request' && payload?.method === 'question-answer') {
      if (shouldFail) throw new Error('temporary_ipc_glitch');
      return { requestId: payload.params.requestId, answers: payload.params.answers };
    }
    return {};
  });

  try {
    env.handleEvent({ type: 'turn/start', sessionId: 's1' });
    env.handleEvent({
      type: 'user-question/ask',
      requestId: 'req_q1',
      params: {
        sessionId: 's1',
        questions: [{
          id: 'q1',
          header: '是否继续主动测试',
          question: '要继续做弱口令探测吗？',
          options: [
            { label: '继续测弱口令/认证 (推荐)', description: '对登录接口做安全测试' },
            { label: '到此为止，出报告' },
          ],
        }],
      },
    });

    const card = env.transcript.querySelector('.question-card');
    assert.ok(card, 'question card must render with .question-card');
    assert.equal(card.classList.contains('approval-message'), false, 'question card must NOT inherit yellow .approval-message');

    // Empty click validates without calling backend or locking controls.
    const submitBtn = card.querySelector('.question-btn-submit');
    await submitBtn.click();
    assert.equal(sent.filter(s => s.payload?.method === 'question-answer').length, 0);
    assert.equal(card.querySelector('.question-hint').hidden, false, 'inline validation hint must appear');

    // Select option 1, first submit fails transiently -> controls recover for retry.
    const firstOpt = card.querySelector('.question-option');
    await firstOpt.click();
    assert.equal(firstOpt.getAttribute('aria-pressed'), 'true');
    await submitBtn.click();
    assert.equal(card.classList.contains('question-resolved'), false, 'transient failure must keep card open for retry');
    assert.equal(submitBtn.disabled, false, 'submit button must re-enable after transient failure');
    assert.equal(submitBtn.textContent, '提交回答');

    // Retry succeeds -> form collapses immediately into a 1-line summary pill.
    shouldFail = false;
    await submitBtn.click();
    assert.equal(card.classList.contains('question-resolved'), true, 'card must collapse upon submit');
    assert.equal(card.querySelector('.question-options'), null, 'option buttons must disappear after submit');
    assert.equal(card.querySelector('.question-custom'), null, 'custom input must disappear after submit');
    assert.equal(card.querySelector('.question-actions'), null, 'action buttons must disappear after submit');
    assert.match(card.querySelector('.question-resolved-text').textContent, /已提交回答：继续测弱口令\/认证 \(推荐\)/);
    assert.equal(env.userQuestions.has('req_q1'), false);

    // Second question skipped -> collapses cleanly too.
    env.handleEvent({
      type: 'user-question/ask',
      requestId: 'req_q2',
      params: { sessionId: 's1', questions: [{ id: 'q2', question: '继续吗？', options: [{ label: '是' }] }] },
    });
    const card2 = env.transcript.querySelectorAll('.question-card')[1];
    await card2.querySelector('.question-btn-skip').click();
    assert.equal(card2.classList.contains('question-resolved'), true);
    assert.match(card2.querySelector('.question-resolved-text').textContent, /已跳过此问题/);
  } finally {
    env.cleanup();
  }
});

test('chat text, tool groups, and question cards execute and reload in interleaved chronological order', async () => {
  const env = createDomEnv(async (cmd, payload) => {
    if (cmd === 'dsh_request' && payload?.method === 'question-answer') {
      return { requestId: payload.params.requestId, answers: payload.params.answers };
    }
    return {};
  });

  try {
    const sid = env.getSessionId();
    env.handleEvent({ type: 'turn/start', sessionId: sid });
    env.handleEvent({
      type: 'assistant/message',
      sessionId: sid,
      data: { message: { content: [{ type: 'text', text: '第一步：先做目录探测。' }] } },
    });
    env.handleEvent({
      type: 'tool/call',
      sessionId: sid,
      data: { callId: 'c1', name: 'pwsh', arguments: JSON.stringify({ command: 'curl -I https://example.com' }) },
    });
    env.handleEvent({
      type: 'tool/result',
      sessionId: sid,
      data: { callId: 'c1', message: { toolCallId: 'c1', isError: false, content: [{ type: 'text', text: '200 OK' }] } },
    });
    env.handleEvent({
      type: 'assistant/message',
      sessionId: sid,
      data: { message: { content: [{ type: 'text', text: '第二步：发现管理后台，等待确认。' }] } },
    });
    env.handleEvent({
      type: 'tool/call',
      sessionId: sid,
      data: { callId: 'c2', name: 'ask_user_question', arguments: JSON.stringify({ questions: [{ id: 'q1', question: '继续？' }] }) },
    });
    env.handleEvent({
      type: 'user-question/ask',
      requestId: 'req_interleave',
      params: { sessionId: sid, questions: [{ id: 'q1', question: '继续？', options: [{ label: '继续' }] }] },
    });

    // Submit answer before post-question tool + final summary arrive.
    const qCard = env.transcript.querySelector('.question-card');
    await qCard.querySelector('.question-option').click();
    await qCard.querySelector('.question-btn-submit').click();

    env.handleEvent({
      type: 'tool/result',
      sessionId: sid,
      data: { callId: 'c2', message: { toolCallId: 'c2', isError: false, content: [{ type: 'text', text: '{"answers":[{"id":"q1","selected":["继续"]}]}' }] } },
    });
    env.handleEvent({
      type: 'tool/call',
      sessionId: sid,
      data: { callId: 'c3', name: 'pwsh', arguments: JSON.stringify({ command: 'echo probe' }) },
    });
    env.handleEvent({
      type: 'tool/result',
      sessionId: sid,
      data: { callId: 'c3', message: { toolCallId: 'c3', isError: false, content: [{ type: 'text', text: 'done' }] } },
    });
    env.handleEvent({
      type: 'assistant/message',
      sessionId: sid,
      data: { message: { content: [{ type: 'text', text: '第三步：已完成后续验证。' }] } },
    });
    env.handleEvent({
      type: 'turn/end',
      sessionId: sid,
      data: { reason: { kind: 'completed' } },
    });

    const timeline = env.transcript.children.map(node => {
      if (node.classList.contains('turn-group')) return `tool-group(${node.querySelectorAll('.turn-step').length})`;
      if (node.classList.contains('question-card')) return `question(${node.classList.contains('question-resolved') ? 'resolved' : 'open'})`;
      if (node.classList.contains('assistant-message')) return `assistant(${node.dataset.raw})`;
      return node.className;
    });
    assert.deepEqual(timeline, [
      'assistant(第一步：先做目录探测。)',
      'tool-group(1)',
      'assistant(第二步：发现管理后台，等待确认。)',
      'tool-group(1)',
      'question(resolved)',
      'tool-group(1)',
      'assistant(第三步：已完成后续验证。)',
    ]);

    const snapshot = env.transcriptSnapshot();
    assert.deepEqual(
      JSON.parse(JSON.stringify(snapshot.map(t => ({ content: t.content, steps: t.steps.length })))),
      [
        { content: '第一步：先做目录探测。', steps: 0 },
        { content: '第二步：发现管理后台，等待确认。', steps: 1 },
        { content: '', steps: 1 },
        { content: '第三步：已完成后续验证。', steps: 1 },
      ],
    );

    // Reloading snapshot via renderHistory must reproduce all 3 tool groups and 3 text segments in order.
    env.renderHistory(snapshot);
    const reloaded = env.transcript.children.map(node => {
      if (node.classList.contains('turn-group')) return `tool-group(${node.querySelectorAll('.turn-step').length})`;
      if (node.classList.contains('assistant-message')) return `assistant(${node.dataset.raw})`;
      return node.className;
    });
    assert.deepEqual(reloaded, [
      'assistant(第一步：先做目录探测。)',
      'tool-group(1)',
      'assistant(第二步：发现管理后台，等待确认。)',
      'tool-group(1)',
      'tool-group(1)',
      'assistant(第三步：已完成后续验证。)',
    ]);
  } finally {
    env.cleanup();
  }
});

test('question-card CSS uses white surface without yellow approval background', () => {
  const css = fs.readFileSync(CSS_PATH, 'utf8');
  const rule = /\.question-card\s*\{[^}]*\}/.exec(css)?.[0] || '';
  assert.ok(rule, '.question-card CSS rule must exist');
  assert.match(rule, /background:\s*#ffffff/, '.question-card must use crisp white surface');
  assert.doesNotMatch(rule, /warn-soft|#fffbeb/i, '.question-card must not use yellow background');
  assert.match(css, /\.question-card\.question-resolved\s*\{/, '.question-resolved collapsed style must exist');
});
