'use strict';

// The compact UI's composer must be usable from the first paint.
//
// Measured 2026-11-09: `simple-ui/index.html` shipped
//   <textarea id="prompt" ... disabled>
// and `chat.js` only clears `disabled` inside `status()`, which runs when the
// connection state changes. On a fresh start nothing changes it, so the field
// stayed disabled forever and the operator could not type at all.
//
// A control that is only enabled by a later event must not ship disabled.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const HTML = path.join(__dirname, 'simple-ui', 'index.html');
const CHAT = path.join(__dirname, 'simple-ui', 'chat.js');
const SHIM = path.join(__dirname, 'tauri-ui-shim.js');
const MAIN = path.join(__dirname, 'main.cjs');

const html = fs.readFileSync(HTML, 'utf8');
const chat = fs.readFileSync(CHAT, 'utf8');
const shim = fs.readFileSync(SHIM, 'utf8');
const main = fs.readFileSync(MAIN, 'utf8');

test('the composer textarea does not ship disabled', () => {
  const match = /<textarea[^>]*id="prompt"[^>]*>/.exec(html);
  assert.ok(match, 'the prompt textarea must exist');
  assert.ok(!match[0].includes('disabled'),
    `the composer must not ship disabled: ${match[0]}`);
});

test('typing stays available while sending waits for connection and history', () => {
  const start = chat.indexOf('function status(');
  assert.ok(start > 0, 'status() must exist');
  // The window has to cover the whole status() body. It grew when the "never disable
  // the composer" comment was added, and a 900-char slice silently stopped reaching
  // `send.disabled`, which is the assertion below.
  const body = chat.slice(start, start + 1600);
  // The field is never disabled. The test name has always said "typing stays
  // available"; the assertion used to demand `prompt.disabled = busy`, which is the
  // opposite. Typing ahead while a turn runs is the behaviour we want, so the assertion
  // now matches the name.
  assert.match(body, /prompt\.disabled = false;/, 'the field must never be disabled');
  assert.doesNotMatch(body, /prompt\.disabled = busy;/, 'busy must not disable typing');
  assert.match(body, /prompt\.readOnly = false;/, 'the field must stay writable');
  assert.match(body, /syncComposerSendHint\(\);/, 'status() delegates send gating to syncComposerSendHint()');
  const helperStart = chat.indexOf('function syncComposerSendHint(');
  assert.ok(helperStart > 0, 'syncComposerSendHint() must exist');
  const helperBody = chat.slice(helperStart, helperStart + 1200);
  assert.match(helperBody, /send\.disabled = historyLoading \|\| taskBindingPending \|\| conversationSwitchPending \|\| Boolean\(workspacePending\);/,
    'sending stays gated while task binding or history is loading, while remaining enabled for mid-turn steer/followup during busy');
  assert.match(helperBody, /const showStop = busy && !hasDraft;/,
    'only one of Send or Stop is shown at a time in the composer');
  assert.match(helperBody, /if \(stopTurn\) stopTurn\.hidden = !showStop;[\s\S]*send\.hidden = showStop;/,
    'Stop and Send share a single slot controlled by busy + draft');
});

test('all plugin kernelCall actions have matching handlers in main.cjs kernelBridge', () => {
  const pluginSrc = fs.readFileSync(path.join(__dirname, '..', 'dsh-plugin-bba', 'index.js'), 'utf8');
  const start = main.indexOf('kernelBridge=createKernelBridge({ handlers:{');
  const end = main.indexOf('const bridgeAddress=await kernelBridge.start()');
  assert.ok(start > 0 && end > start, 'kernelBridge handlers block must exist in main.cjs');
  const block = main.slice(start, end);
  const handlerKeys = new Set([...block.matchAll(/^\s*['"]([a-z0-9_-]+)['"]\s*:/gm)].map(m => m[1]));
  const calledActions = [...new Set([...pluginSrc.matchAll(/kernelCall\(\s*['"]([a-z0-9_-]+)['"]/g)].map(m => m[1]))];
  const missing = calledActions.filter(k => !handlerKeys.has(k));
  assert.deepEqual(missing, [], `every plugin kernelCall action must exist in kernelBridge handlers, missing: ${missing.join(', ')}`);
});

test('general settings expose steer vs followup mid-run mode defaulting to steer', () => {
  assert.match(html, /id="steer-mode"/, 'steer-mode radio group must exist in general settings');
  assert.match(html, /data-value="steer" aria-checked="true"/, 'steer must be selected by default');
  assert.match(html, /data-value="followup" aria-checked="false"/, 'followup must not be selected by default');
  assert.match(html, /id="queue-dock"/, 'queue dock must sit above the composer');
  assert.match(chat, /const STEER_MODE_DEFAULT = 'steer';/, 'chat.js must default to steer');
  assert.match(chat, /request\('steer',\s*\{\s*sessionId,\s*text:\s*finalPrompt,\s*mode:/, 'mid-turn submit must route through steer');
  assert.match(chat, /request\('queue-action',\s*\{\s*sessionId,\s*itemId:\s*item\.messageId/, 'queue dock actions must call queue-action');
});

test('the compact UI is behind an explicit switch', () => {
  assert.match(main, /BBA_SIMPLE_UI === '1'/, 'the switch must be explicit');
  assert.match(main, /simple-ui\/index\.html/, 'the compact UI path must be referenced');
});

test('the compact UI attaches a browser view and survives a failed handshake', () => {
  // The compact UI now carries a real browser slot in its right-hand panel, so the
  // startup attach must run. It must also stay non-fatal: a page that never answers
  // leaves the app running without a browser instead of exiting.
  assert.match(main, /await attachTarget\(\);/, 'the startup attach must run');
  assert.doesNotMatch(main, /simple_ui_skips_browser_attach/, 'the attach must no longer be skipped');
  assert.match(main, /browser_view_attach_failed/, 'a failed attach must be recorded, not fatal');
  assert.match(main, /simple_ui_skips_task_restore/, 'auto task restore must stay skipped');
});

test('the shim presents the Tauri surface over the Electron bridge', () => {
  assert.match(shim, /window\.__TAURI__ = \{/, 'the shim must install __TAURI__');
  assert.match(shim, /core: \{ invoke \}/, 'invoke must be exposed');
  assert.match(shim, /event: \{ listen \}/, 'listen must be exposed');
  assert.match(shim, /tauri_command_unsupported/, 'unknown commands must fail loudly');
});

test('the shim is loaded before the UI scripts', () => {
  const shimIndex = html.indexOf('tauri-ui-shim.js');
  const firstUiScript = html.indexOf('config.js');
  assert.ok(shimIndex > 0, 'the shim must be referenced');
  assert.ok(shimIndex < firstUiScript, 'the shim must load before the UI scripts');
});

test('the conversation column is capped so history scrolls instead of covering the composer', () => {
  const css = fs.readFileSync(path.join(__dirname, 'simple-ui', 'style.css'), 'utf8');
  const rule = /\.conversation \{[^}]*\}/.exec(css);
  assert.ok(rule, '.conversation rule must exist');
  // The frameless title bar takes its own grid row, so the column fills its cell (100%)
  // rather than the whole viewport; 100vh here overflowed by the bar's height.
  assert.match(rule[0], /height: 100%/, 'the column must fill its grid cell');
  assert.match(rule[0], /min-height: 0/, 'the column must be allowed to shrink');
  assert.match(css, /\.conversation-body \{[^}]*overflow: auto/, 'the history area must scroll');
  assert.match(css, /::-webkit-scrollbar-thumb/, 'scrollbars must be visibly styled');
});

test('the main window is clamped to the usable screen area', () => {
  assert.match(main, /workAreaSize/, 'the window size must be read from the display work area');
  assert.match(main, /Math\.min\(980, workArea\.height\)/, 'height must never exceed the work area');
});

test('the UI origin check names the page that is actually loaded', () => {
  assert.match(main, /const simpleUIPage = process\.env\.BBA_SIMPLE_UI === '0' \? 'index\.html' : 'simple-ui\/index\.html';/,
    'uiURL must follow the compact UI switch or every IPC call is rejected as untrusted');
  assert.match(main, /const uiURL = pathToFileURL\(path\.join\(__dirname, simpleUIPage\)\)\.href;/,
    'uiURL must be derived from the same page constant that is loaded');
});
