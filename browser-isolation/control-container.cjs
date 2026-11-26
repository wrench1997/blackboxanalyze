'use strict';
// Runs inside the isolated browser container. BBA_ACTION is a bounded JSON
// object supplied by the host; this script is the only CDP client and never
// accepts arbitrary JavaScript from the caller.
const fs = require('node:fs');

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const ACTION_TYPES = new Set(['navigate', 'click', 'fill', 'screenshot', 'snapshot', 'probe']);

function actionFromEnv() {
  let value;
  try { value = JSON.parse(process.env.BBA_ACTION || ''); } catch { throw new Error('action_json_invalid'); }
  if (!value || typeof value !== 'object' || Array.isArray(value) || !ACTION_TYPES.has(value.type)) {
    throw new Error('action_type_invalid');
  }
  if (value.type === 'navigate') {
    if (typeof value.url !== 'string' || value.url.length > 2048) throw new Error('action_url_invalid');
    const parsed = new URL(value.url);
    if (!['http:', 'https:'].includes(parsed.protocol)) throw new Error('action_url_invalid');
  }
  if (['click', 'fill'].includes(value.type)) {
    if (typeof value.selector !== 'string' || !value.selector || value.selector.length > 200) throw new Error('action_selector_invalid');
  }
  if (value.type === 'fill' && (typeof value.value !== 'string' || value.value.length > 1000)) throw new Error('action_value_invalid');
  return value;
}

async function cdp() {
  const targets = await (await fetch('http://127.0.0.1:9222/json/list')).json();
  const page = targets.find(target => target.type === 'page');
  if (!page) throw new Error('cdp_page_missing');
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  const pending = new Map();
  let nextId = 1;
  socket.addEventListener('message', event => {
    const message = JSON.parse(event.data);
    if (!message.id || !pending.has(message.id)) return;
    const waiter = pending.get(message.id);
    pending.delete(message.id);
    if (message.error) waiter.reject(new Error(message.error.message));
    else waiter.resolve(message.result);
  });
  await new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, { once: true });
    socket.addEventListener('error', reject, { once: true });
  });
  const call = (method, params = {}) => new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params }));
  });
  await call('Page.enable');
  return { call, close: () => socket.close() };
}

async function evaluate(call, expression) {
  const result = await call('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  if (result.exceptionDetails) throw new Error('page_evaluation_failed');
  return result.result?.value;
}

async function main() {
  const action = actionFromEnv();
  const { call, close } = await cdp();
  try {
    if (action.type === 'navigate') {
      await call('Page.navigate', { url: action.url });
      await sleep(1500);
    } else if (action.type === 'click') {
      const target = await evaluate(call, `(() => { const el = document.querySelector(${JSON.stringify(action.selector)}); if (!el) return null; el.scrollIntoView({ block: 'center' }); const r = el.getBoundingClientRect(); return { x: r.x + r.width / 2, y: r.y + r.height / 2 }; })()`);
      if (!target) throw new Error('action_selector_not_found');
      await call('Input.dispatchMouseEvent', { type: 'mouseMoved', x: target.x, y: target.y });
      await call('Input.dispatchMouseEvent', { type: 'mousePressed', x: target.x, y: target.y, button: 'left', buttons: 1, clickCount: 1 });
      await call('Input.dispatchMouseEvent', { type: 'mouseReleased', x: target.x, y: target.y, button: 'left', buttons: 0, clickCount: 1 });
      await sleep(300);
    } else if (action.type === 'fill') {
      const focused = await evaluate(call, `(() => { const el = document.querySelector(${JSON.stringify(action.selector)}); if (!el) return false; el.scrollIntoView({ block: 'center' }); el.focus(); if (typeof el.select === 'function') el.select(); return true; })()`);
      if (!focused) throw new Error('action_selector_not_found');
      if (action.value === '') await call('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Backspace', code: 'Backspace', windowsVirtualKeyCode: 8, nativeVirtualKeyCode: 8 });
      else await call('Input.insertText', { text: action.value });
      await sleep(250);
    } else if (action.type === 'screenshot') {
      const shot = await call('Page.captureScreenshot', { format: 'png' });
      fs.writeFileSync('/tmp/bba-action.png', Buffer.from(shot.data, 'base64'));
    } else if (action.type === 'probe') {
      await evaluate(call, 'window.__probe ? window.__probe() : null');
      await sleep(2600);
    }
    const page = await evaluate(call, '({ url: location.href, title: document.title, text: String(document.body && document.body.innerText || "").slice(0, 2000) })');
    const trust = await evaluate(call, '({ click: window.__clickTrusted ?? null, input: window.__inputTrusted ?? null })');
    return {
      ok: true,
      action: action.type,
      url: String(page?.url || ''),
      title: String(page?.title || ''),
      text: String(page?.text || ''),
      trusted: { click: trust?.click === true, input: trust?.input === true },
      classification: 'client_control_receipt_not_vulnerability_evidence',
      screenshot: action.type === 'screenshot' ? '/tmp/bba-action.png' : null,
    };
  } finally { close(); }
}

main().then(result => { process.stdout.write(JSON.stringify(result)); })
  .catch(error => { process.stderr.write(String(error.message || error)); process.exitCode = 1; });
