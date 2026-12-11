'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function makeElement(tagName = 'div') {
  const listeners = new Map();
  const children = [];
  const classSet = new Set();
  const attrs = new Map();
  const el = {
    tagName: tagName.toUpperCase(),
    children,
    dataset: {},
    style: {},
    hidden: false,
    disabled: false,
    value: '',
    textContent: '',
    _innerHTML: '',
    parentNode: null,
    classList: {
      add: (...names) => names.forEach(n => classSet.add(n)),
      remove: (...names) => names.forEach(n => classSet.delete(n)),
      toggle: (n, force) => (force === undefined ? (classSet.has(n) ? classSet.delete(n) : classSet.add(n)) : (force ? classSet.add(n) : classSet.delete(n))),
      contains: n => classSet.has(n),
    },
    set className(v) {
      classSet.clear();
      String(v || '').split(/\s+/).filter(Boolean).forEach(n => classSet.add(n));
    },
    get className() { return [...classSet].join(' '); },
    set innerHTML(v) {
      this._innerHTML = String(v || '');
      if (!v) children.length = 0;
    },
    get innerHTML() { return this._innerHTML; },
    setAttribute: (k, v) => attrs.set(k, String(v)),
    getAttribute: k => (attrs.has(k) ? attrs.get(k) : null),
    removeAttribute: k => attrs.delete(k),
    append: (...nodes) => {
      for (const n of nodes) {
        if (typeof n === 'object' && n) {
          n.parentNode = el;
          children.push(n);
        }
      }
    },
    prepend: (...nodes) => {
      for (const n of nodes.reverse()) {
        if (typeof n === 'object' && n) {
          n.parentNode = el;
          children.unshift(n);
        }
      }
    },
    replaceChildren: (...nodes) => { children.length = 0; el.append(...nodes); },
    remove: () => {
      if (!el.parentNode) return;
      const idx = el.parentNode.children.indexOf(el);
      if (idx >= 0) el.parentNode.children.splice(idx, 1);
      el.parentNode = null;
    },
    addEventListener: (type, fn) => {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent: ev => {
      const list = listeners.get(ev.type) || [];
      for (const fn of list) fn(ev);
    },
    click: () => {
      const ev = { type: 'click', stopPropagation() {}, preventDefault() {}, target: el };
      for (const fn of (listeners.get('click') || [])) fn(ev);
    },
    focus() {},
    select() {},
    contains: target => target === el || children.some(c => c.contains?.(target)),
    getBoundingClientRect: () => ({ top: 100, bottom: 128, left: 20, right: 48, width: 210, height: 180 }),
    querySelectorAll: sel => {
      const out = [];
      const match = node => {
        if (sel.startsWith('.')) return node.classList.contains(sel.slice(1).split('[')[0]);
        if (sel.startsWith('#')) return node.id === sel.slice(1);
        return false;
      };
      const walk = node => {
        for (const c of node.children) {
          if (match(c)) out.push(c);
          walk(c);
        }
      };
      walk(el);
      return out;
    },
    querySelector: sel => el.querySelectorAll(sel)[0] || null,
    get previousElementSibling() {
      if (!el.parentNode) return null;
      const idx = el.parentNode.children.indexOf(el);
      return idx > 0 ? el.parentNode.children[idx - 1] : null;
    },
    closest: sel => (sel.startsWith('.') && classSet.has(sel.slice(1)) ? el : null),
  };
  return el;
}

test('user message footer keeps copy and undo without resend button', () => {
  const source = fs.readFileSync(path.join(__dirname, 'simple-ui', 'chat.js'), 'utf8');
  assert.doesNotMatch(source, /message-resend-btn/);
  assert.doesNotMatch(source, /重新发送/);
  assert.match(source, /message-undo-btn/);
  assert.match(source, /message-copy-btn/);
});

test('main.cjs supports workspace-update, workspace-delete, and empty v1 workspace list persistence', async () => {
  const source = fs.readFileSync(path.join(__dirname, 'main.cjs'), 'utf8');
  const readFn = source.slice(source.indexOf('function workspacesFile()'), source.indexOf('function workspaceSource()'));
  const cases = source.slice(source.indexOf("    case 'workspaces-list':"), source.indexOf("    case 'capture-page-source':"));

  let stored = JSON.stringify({
    schema: 'bba-workspaces-v1',
    workspaces: [{ id: 'w1', name: 'blackboxanalyze', path: 'D:\\workspace\\blackboxanalyze', targets: [] }],
  });
  const ctx = vm.createContext({
    require: name => (name === 'node:fs' ? {
      readFileSync: () => stored,
      writeFileSync: (_file, content) => { stored = content; },
      existsSync: () => true,
    } : require(name)),
    app: { getPath: () => 'D:\\tmp-userdata' },
    agentWorkspace: () => 'D:\\fallback',
    data: {},
    URL,
  });
  vm.runInContext(readFn, ctx);
  const run = vm.runInContext(`async function run(kind, d){ data = d; switch(kind){${cases}} }; run`, ctx);

  const norm = v => JSON.parse(JSON.stringify(v));
  const updated = await run('workspace-update', { id: 'w1', name: 'sec-proj', targets: ['http://127.0.0.1:8080/api'] });
  assert.equal(updated.workspace.name, 'sec-proj');
  assert.deepEqual(norm(updated.workspace.targets), ['http://127.0.0.1:8080']);

  await assert.rejects(() => run('workspace-update', { id: 'w1', name: '   ' }), /项目名称不能为空/);
  await assert.rejects(() => run('workspace-update', { id: 'w1', targets: ['ftp://127.0.0.1'] }), /HTTP\/HTTPS/);

  const del = await run('workspace-delete', { id: 'w1' });
  assert.deepEqual(norm(del), { deleted: true, id: 'w1' });
  assert.deepEqual(norm(ctx.readWorkspaces()), []);
});

test('tasks.js renders project 3-dot menu with 4 actions and handles settings + explorer + delete', async () => {
  const source = fs.readFileSync(path.join(__dirname, 'simple-ui', 'tasks.js'), 'utf8');
  const body = makeElement('body');
  const ids = new Map();
  for (const id of ['task-list', 'tasks-status', 'tasks-recover', 'tasks-prev', 'tasks-next', 'task-detail', 'conversation-list']) {
    const node = makeElement('div');
    node.id = id;
    body.append(node);
    ids.set(id, node);
  }
  const calls = [];
  const docListeners = new Map();
  const winListeners = new Map();
  const storage = new Map();
  const workspace = { id: 'ws-1', name: 'blackboxanalyze', path: 'D:\\workspace\\blackboxanalyze', targets: ['http://127.0.0.1:8080'], exists: true };

  const sandbox = {
    document: {
      body,
      getElementById: id => ids.get(id) || body.querySelector(`#${id}`),
      createElement: tag => makeElement(tag),
      querySelectorAll: sel => body.querySelectorAll(sel),
      addEventListener: (t, fn) => { if (!docListeners.has(t)) docListeners.set(t, []); docListeners.get(t).push(fn); },
      removeEventListener: () => {},
    },
    window: {
      innerHeight: 900,
      innerWidth: 1200,
      confirm: () => true,
      alert: msg => calls.push(['alert', msg]),
      addEventListener: (t, fn) => { if (!winListeners.has(t)) winListeners.set(t, []); winListeners.get(t).push(fn); },
      dispatchEvent: ev => calls.push(['event', ev.type, ev.detail]),
      __TAURI__: {
        core: {
          invoke: async (_cmd, { method, params }) => {
            calls.push(['invoke', method, params]);
            if (method === 'workspaces-list') return { workspaces: [workspace] };
            if (method === 'conversations-list') return { state: 'available', conversations: [] };
            if (method === 'workspace-update') return { workspace: { ...workspace, name: params.name, targets: params.targets } };
            if (method === 'workspace-delete') return { deleted: true, id: params.id };
            if (method === 'open-file-location') return { ok: true, path: params.path };
            return {};
          },
        },
      },
    },
    localStorage: { getItem: k => storage.get(k) || null, setItem: (k, v) => storage.set(k, v) },
    navigator: { clipboard: { writeText: async txt => { calls.push(['clipboard', txt]); } } },
    CustomEvent: class { constructor(type, init = {}) { this.type = type; this.detail = init.detail; } },
    Event: class { constructor(type) { this.type = type; } },
    URL,
    setTimeout,
    clearTimeout,
  };
  vm.createContext(sandbox);
  vm.runInContext(source, sandbox);
  await new Promise(r => setTimeout(r, 20));

  const taskList = ids.get('task-list');
  const heads = taskList.querySelectorAll('.workspace-head');
  assert.equal(heads.length, 2);
  const projectMoreBtns = heads[0].querySelectorAll('.workspace-more');
  const ungroupedMoreBtns = heads[1].querySelectorAll('.workspace-more');
  assert.equal(projectMoreBtns.length, 1);
  assert.equal(ungroupedMoreBtns.length, 0);

  projectMoreBtns[0].click();
  const menu = body.querySelector('.workspace-menu');
  assert.ok(menu);
  const labels = menu.children.map(btn => btn.querySelector('.menu-label').textContent);
  assert.deepEqual(labels, ['复制项目名称', '项目设置', '在文件管理器中显示', '删除项目']);

  // Copy project name
  menu.children[0].click();
  assert.deepEqual(calls.find(c => c[0] === 'clipboard'), ['clipboard', 'blackboxanalyze']);

  // Show in File Explorer
  const norm = v => JSON.parse(JSON.stringify(v));
  projectMoreBtns[0].click();
  body.querySelector('.workspace-menu').children[2].click();
  assert.deepEqual(norm(calls.find(c => c[0] === 'invoke' && c[1] === 'open-file-location')), ['invoke', 'open-file-location', { path: 'D:\\workspace\\blackboxanalyze' }]);

  // Project Settings -> save update
  projectMoreBtns[0].click();
  body.querySelector('.workspace-menu').children[1].click();
  const dialog = body.querySelector('.ws-settings-dialog');
  assert.ok(dialog);
  const inputs = dialog.querySelectorAll('.ws-settings-input');
  inputs[0].value = 'renamed-proj';
  const buttons = dialog.children[2].children;
  buttons[1].click();
  await new Promise(r => setTimeout(r, 20));
  assert.deepEqual(norm(calls.find(c => c[0] === 'invoke' && c[1] === 'workspace-update')), [
    'invoke', 'workspace-update', { id: 'ws-1', name: 'renamed-proj', targets: ['http://127.0.0.1:8080'] },
  ]);

  // Delete project
  const refreshedMore = ids.get('task-list').querySelectorAll('.workspace-more')[0];
  refreshedMore.click();
  body.querySelector('.workspace-menu').children[3].click();
  await new Promise(r => setTimeout(r, 20));
  assert.deepEqual(norm(calls.find(c => c[0] === 'invoke' && c[1] === 'workspace-delete')), ['invoke', 'workspace-delete', { id: 'ws-1' }]);
});
