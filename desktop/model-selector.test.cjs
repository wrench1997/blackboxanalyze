'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const vm = require('node:vm');

const modelConnection = require('./model-connection.cjs');

test('modelConnection.listModels fetches OpenAI-compatible /models and deduplicates IDs', async () => {
  let seenAuth = '';
  const server = http.createServer((req, res) => {
    seenAuth = String(req.headers.authorization || '');
    if (req.url === '/v1/models') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        object: 'list',
        data: [
          { id: 'DeepSeek-V4-Flash-0731' },
          { id: 'DeepSeek-R1' },
          { id: 'DeepSeek-V4-Flash-0731' },
        ],
      }));
      return;
    }
    res.writeHead(404);
    res.end('{}');
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    const base = `http://127.0.0.1:${server.address().port}/v1`;
    const models = await modelConnection.listModels(base, 'sk-test-token');
    assert.equal(seenAuth, 'Bearer sk-test-token');
    assert.deepEqual(models, ['DeepSeek-V4-Flash-0731', 'DeepSeek-R1']);
    await assert.rejects(() => modelConnection.listModels('not-a-url', ''), /model_probe_parameters_invalid/);
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
});

test('simple-ui uses <select> dropdown for main model with custom fallback and credential IPC', () => {
  const html = fs.readFileSync(path.join(__dirname, 'simple-ui', 'index.html'), 'utf8');
  const chat = fs.readFileSync(path.join(__dirname, 'simple-ui', 'chat.js'), 'utf8');
  const main = fs.readFileSync(path.join(__dirname, 'main.cjs'), 'utf8');
  const shim = fs.readFileSync(path.join(__dirname, 'tauri-ui-shim.js'), 'utf8');

  assert.match(html, /<select[^>]*id="model-name"/);
  assert.match(html, /id="model-name-custom"/);
  assert.match(main, /case 'dsh-provider-models':/);
  assert.match(main, /case 'credential-status':/);
  assert.match(main, /case 'credential-save':/);
  assert.match(main, /case 'credential-delete':/);
  assert.match(shim, /command === 'credential_status'/);
  assert.match(shim, /call\('credential-save'/);
  assert.match(shim, /call\('credential-delete'/);

  // Execute `createModelSelector` directly in vm against minimal SELECT/INPUT stubs.
  const start = chat.indexOf('const CUSTOM_MODEL_SENTINEL =');
  const end = chat.indexOf('const mainModelSelector =');
  assert.ok(start > 0 && end > start);

  const makeEl = tag => ({
    tagName: tag,
    value: '',
    hidden: false,
    children: [],
    listeners: {},
    _text: '',
    get textContent() { return this._text; },
    set textContent(v) { this.children = []; this._text = String(v ?? ''); },
    append(...nodes) { this.children.push(...nodes); },
    addEventListener(t, fn) { (this.listeners[t] ||= []).push(fn); },
    focus() {},
  });
  const selectEl = makeEl('SELECT');
  const customEl = makeEl('INPUT');
  const ctx = {
    document: {
      createElement: tag => makeEl(tag.toUpperCase()),
    },
  };
  vm.createContext(ctx);
  vm.runInContext(`${chat.slice(start, end)}; globalThis.createModelSelector = createModelSelector;`, ctx);

  const selector = ctx.createModelSelector(selectEl, customEl, ['DeepSeek-V4-Flash-0731']);
  assert.equal(selector.getValue(), 'DeepSeek-V4-Flash-0731');
  assert.equal(customEl.hidden, true);

  selector.setOptions(['Model-A', 'Model-B']);
  assert.deepEqual(selectEl.children.map(o => o.value), ['Model-A', 'Model-B', '__custom__']);
  assert.equal(selector.getValue(), 'Model-A');

  selectEl.value = 'Model-B';
  assert.equal(selector.getValue(), 'Model-B');

  selectEl.value = '__custom__';
  for (const fn of selectEl.listeners.change || []) fn();
  assert.equal(customEl.hidden, false);
  customEl.value = 'my-custom-model';
  assert.equal(selector.getValue(), 'my-custom-model');

  selector.setValue('Saved-Preset-Model');
  assert.equal(customEl.hidden, true);
  assert.equal(selector.getValue(), 'Saved-Preset-Model');
  assert.ok(selectEl.children.some(o => o.value === 'Saved-Preset-Model'));
});

test('modelConnection.listModels classifies 401/403 as model_probe_auth_error without retrying and 5xx as model_probe_http_error', async () => {
  let authHits = 0;
  let errHits = 0;
  const server = http.createServer((req, res) => {
    if (req.url === '/auth/v1/models') {
      authHits += 1;
      res.writeHead(401, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: 'unauthorized' }));
      return;
    }
    if (req.url === '/fail/v1/models') {
      errHits += 1;
      res.writeHead(500, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: 'internal' }));
      return;
    }
    res.writeHead(404);
    res.end('{}');
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    const port = server.address().port;
    await assert.rejects(
      () => modelConnection.listModels(`http://127.0.0.1:${port}/auth/v1`, ''),
      /model_probe_auth_error/,
    );
    assert.equal(authHits, 1);
    await assert.rejects(
      () => modelConnection.listModels(`http://127.0.0.1:${port}/fail/v1`, ''),
      /model_probe_http_error/,
    );
    assert.equal(errHits, 2);
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
});

test('modelConnection saveSecret/hasSecret/readSecret/deleteSecret round-trip via safeStorage', async () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-secret-test-'));
  const mockSafeStorage = {
    isEncryptionAvailable: () => true,
    encryptString: s => Buffer.from(`enc:${s}`, 'utf8'),
    decryptString: b => {
      const text = b.toString('utf8');
      if (!text.startsWith('enc:')) throw new Error('bad_cipher');
      return text.slice(4);
    },
  };
  modelConnection.configureSecretStore({ userDataDir: tempDir, safeStorage: mockSafeStorage });
  try {
    const url = 'http://127.0.0.1:19999/v1';
    assert.equal(await modelConnection.hasSecret(url), false);
    await modelConnection.saveSecret(`${url}/`, '  sk-roundtrip-secret  ');
    assert.equal(await modelConnection.hasSecret(url), true);
    assert.equal(await modelConnection.readSecret(url), 'sk-roundtrip-secret');
    const savedUrls = await modelConnection.listSavedConnections();
    assert.ok(savedUrls.includes(url));
    await modelConnection.deleteSecret(url);
    assert.equal(await modelConnection.hasSecret(url), false);
    assert.equal(await modelConnection.readSecret(url), null);
  } finally {
    modelConnection.clearSecretCache();
    modelConnection.configureSecretStore({ userDataDir: '', safeStorage: null });
    fs.rmSync(tempDir, { recursive: true, force: true });
  }
});

test('settings save keeps the page open with a success message and nav foot returns to workbench', () => {
  const html = fs.readFileSync(path.join(__dirname, 'simple-ui', 'index.html'), 'utf8');
  const chat = fs.readFileSync(path.join(__dirname, 'simple-ui', 'chat.js'), 'utf8');
  const start = chat.indexOf("document.getElementById('settings-save').addEventListener");
  const end = chat.indexOf('/* ---------- 对话状态 ---------- */');
  assert.ok(start > 0 && end > start);
  const saveHandler = chat.slice(start, end);
  assert.equal(saveHandler.includes('closeSettings()'), false, 'saving must not close settings');
  assert.ok(saveHandler.includes('保存成功'));
  assert.match(html, /id="settings-back-btn"[\s\S]*?返回工作台/);
  assert.match(html, /id="settings-account-card"[^>]*data-section="account"/);
  assert.match(html, /id="account-logout-btn"[\s\S]*?退出登录/);
  assert.equal(html.includes('managed-logout-btn'), false);
  assert.ok(chat.includes("getElementById('settings-back-btn')?.addEventListener('click', closeSettings)"));
});

test('chat.js probeMessage extracts readable messages from Error instances and IPC errors', () => {
  const chat = fs.readFileSync(path.join(__dirname, 'simple-ui', 'chat.js'), 'utf8');
  const start = chat.indexOf('function probeMessage(error) {');
  const end = chat.indexOf('\n}', start) + 2;
  assert.ok(start > 0 && end > start);
  const ctx = {};
  vm.createContext(ctx);
  vm.runInContext(`${chat.slice(start, end)}; globalThis.probeMessage = probeMessage;`, ctx);

  const httpMsg = ctx.probeMessage(new Error('model_probe_http_error'));
  assert.equal(httpMsg.includes('Error:'), false);
  assert.match(httpMsg, /服务返回了错误状态/);

  const authMsg = ctx.probeMessage(new Error("Error invoking remote method 'workbench': Error: model_probe_auth_error"));
  assert.equal(authMsg.includes('Error:'), false);
  assert.match(authMsg, /鉴权失败/);

  const codeErr = Object.assign(new Error('ignored'), { code: 'model_probe_unreachable' });
  assert.match(ctx.probeMessage(codeErr), /连不上该地址/);
});
