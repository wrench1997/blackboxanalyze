'use strict';
// Real keyboard input through CDP, for the panel's browser-fill.
//
// Why this module exists
// ----------------------
// `browser-fill` used to write `el.value = x` and dispatch a synthetic `input` event. On a plain
// <input> that works. On a framework-controlled input it silently fails, and the failure is
// invisible from the DOM: the element shows the value, the framework's state stays empty, and the
// form submits nothing.
//
// The mechanism, measured on tests/pentest/react-controlled-lab.cjs:
//
//   el.value = 'qwerty'            -> DOM "qwerty", React state ""
//   Input.insertText { text }      -> DOM "qwerty", React state "qwerty"
//
// React installs a value setter on the input prototype and records that it has seen the
// assignment. The synthetic `input` event that follows is then discarded as a duplicate, so
// `onChange` never runs. A real key event does not go through that path at all.
//
// What this module provides
// -------------------------
//   1. CDP text insertion (Input.insertText) as the default fill.
//   2. A keystroke mode that sends one keyDown/keyUp pair per character with a randomized
//      delay, for targets that fingerprint typing rhythm.
//   3. A post-fill verification that waits for a re-render and reports whether the value
//      survived -- which is how a framework revert becomes a reported failure instead of a
//      silent one.
//
// The module holds no Electron dependency: it takes a `debug` object with `sendCommand`, which
// is what webContents.debugger already is. That keeps it testable without a browser.

/** How long to wait for a framework to re-render before deciding the value stuck. */
const VERIFY_SETTLE_MS = 220;

/** Default per-character delay range, in milliseconds. */
const KEYSTROKE_MIN_DELAY_MS = 45;
const KEYSTROKE_MAX_DELAY_MS = 160;

/** A value longer than this is not typed character by character; it is inserted. */
const MAX_KEYSTROKE_CHARS = 200;

// --- keystroke planning -----------------------------------------------------

/**
 * A small deterministic PRNG, so a test can assert on a delay sequence.
 *
 * Typing rhythm is a fingerprint. A constant delay is itself a signal, which is why the delays
 * are jittered; a seeded generator keeps that jitter reproducible in tests.
 */
function makeRandom(seed) {
  let state = (Number(seed) || 1) >>> 0;
  return () => {
    state ^= state << 13; state >>>= 0;
    state ^= state >> 17;
    state ^= state << 5; state >>>= 0;
    return state / 0x100000000;
  };
}

/**
 * Split a value into the keystrokes that would produce it.
 *
 * Returns `{ ok, steps, reason }`. A step is `{ char, delayMs }`. Characters outside the BMP are
 * kept whole: splitting a surrogate pair would send two broken halves.
 */
function planKeystrokes(value, {
  minDelayMs = KEYSTROKE_MIN_DELAY_MS,
  maxDelayMs = KEYSTROKE_MAX_DELAY_MS,
  seed = 1,
  maxChars = MAX_KEYSTROKE_CHARS,
} = {}) {
  const text = String(value ?? '');
  if (!text) return { ok: true, steps: [], reason: null };
  if ([...text].length > maxChars) {
    return {
      ok: false,
      steps: [],
      reason: 'value_too_long_for_keystrokes',
      detail: `${[...text].length} characters exceeds the ${maxChars} keystroke limit; `
        + 'use insert mode for long values',
    };
  }
  const low = Math.max(0, Math.min(Number(minDelayMs) || 0, Number(maxDelayMs) || 0));
  const high = Math.max(low, Number(maxDelayMs) || 0);
  const random = makeRandom(seed);
  const steps = [...text].map(char => ({
    char,
    delayMs: Math.round(low + random() * (high - low)),
  }));
  return { ok: true, steps, reason: null };
}

// --- CDP command sequences --------------------------------------------------

/** Key definitions for the characters that are not plain text. */
const NAMED_KEYS = Object.freeze({
  '\n': { key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 },
  '\t': { key: 'Tab', code: 'Tab', windowsVirtualKeyCode: 9 },
});

/**
 * The CDP commands that produce one character.
 *
 * `keyDown` with `text` is what makes the browser generate the character *and* fire keydown;
 * `keyUp` closes the pair. Sending only `char` would insert the character without the key
 * events a rhythm check looks at.
 */
function charCommands(char) {
  const named = NAMED_KEYS[char];
  if (named) {
    return [
      { method: 'Input.dispatchKeyEvent', params: { type: 'keyDown', ...named } },
      { method: 'Input.dispatchKeyEvent', params: { type: 'keyUp', ...named } },
    ];
  }
  return [
    {
      method: 'Input.dispatchKeyEvent',
      params: {
        type: 'keyDown', text: char, unmodifiedText: char, key: char,
      },
    },
    {
      method: 'Input.dispatchKeyEvent',
      params: { type: 'keyUp', key: char },
    },
  ];
}

/** Ctrl+A, so an insert replaces the field rather than appending to it. */
function selectAllCommands() {
  const controlDown = {
    type: 'keyDown', key: 'Control', code: 'ControlLeft',
    windowsVirtualKeyCode: 17, nativeVirtualKeyCode: 17,
  };
  return [
    { method: 'Input.dispatchKeyEvent', params: controlDown },
    {
      method: 'Input.dispatchKeyEvent',
      params: {
        type: 'keyDown', key: 'a', code: 'KeyA', modifiers: 2,
        windowsVirtualKeyCode: 65, nativeVirtualKeyCode: 65,
      },
    },
    { method: 'Input.dispatchKeyEvent', params: { type: 'keyUp', key: 'a', code: 'KeyA', modifiers: 2 } },
    { method: 'Input.dispatchKeyEvent', params: { ...controlDown, type: 'keyUp', modifiers: 0 } },
  ];
}

/**
 * Run a list of CDP commands against a debugger, in order.
 *
 * `debug` is anything with `sendCommand(method, params)` -- webContents.debugger satisfies it,
 * and so does the recorder a test passes in.
 */
async function runCommands(debug, commands) {
  if (!debug || typeof debug.sendCommand !== 'function') {
    throw new Error('cdp_debugger_required');
  }
  for (const command of commands) {
    await debug.sendCommand(command.method, command.params);
  }
}

/**
 * Fill a focused field with real input.
 *
 * `mode: 'insert'` sends one Input.insertText -- fast, trusted, and enough for a framework to
 * see the change. `mode: 'keystrokes'` sends a key pair per character with jitter, for targets
 * that look at typing rhythm. Both clear the field first.
 *
 * Returns `{ ok, mode, chars, elapsedMs }`. It does not verify; the caller does that after a
 * settle, because the revert this is meant to catch only appears on the next render.
 */
async function fillFocusedField(debug, value, {
  mode = 'insert',
  minDelayMs = KEYSTROKE_MIN_DELAY_MS,
  maxDelayMs = KEYSTROKE_MAX_DELAY_MS,
  seed = 1,
  sleep = ms => new Promise(resolve => setTimeout(resolve, ms)),
} = {}) {
  const text = String(value ?? '');
  const started = Date.now();

  await runCommands(debug, selectAllCommands());

  if (mode === 'keystrokes') {
    const plan = planKeystrokes(text, { minDelayMs, maxDelayMs, seed });
    if (!plan.ok) return { ok: false, mode, reason: plan.reason, detail: plan.detail, chars: 0 };
    for (const step of plan.steps) {
      await runCommands(debug, charCommands(step.char));
      if (step.delayMs > 0) await sleep(step.delayMs);
    }
    return { ok: true, mode, chars: plan.steps.length, elapsedMs: Date.now() - started };
  }

  if (text) {
    await debug.sendCommand('Input.insertText', { text });
  } else {
    // An empty value still has to clear the field; Ctrl+A then Backspace.
    await debug.sendCommand('Input.dispatchKeyEvent', {
      type: 'keyDown', key: 'Backspace', code: 'Backspace',
      windowsVirtualKeyCode: 8, nativeVirtualKeyCode: 8,
    });
    await debug.sendCommand('Input.dispatchKeyEvent', {
      type: 'keyUp', key: 'Backspace', code: 'Backspace',
      windowsVirtualKeyCode: 8, nativeVirtualKeyCode: 8,
    });
  }
  return { ok: true, mode: 'insert', chars: [...text].length, elapsedMs: Date.now() - started };
}

// --- page-side scripts ------------------------------------------------------

/**
 * Locate a field by CSS selector or placeholder, focus it, and report what it is.
 *
 * Unlike the MCP path this does not exclude password inputs: filling a login form is the point.
 * The scope is the operator's own authorized target, and the caller is the panel, not a model
 * driving an arbitrary page.
 */
function buildLocateScript({ selector = '', placeholder = '' } = {}) {
  return `(() => {
    const sel = ${JSON.stringify(String(selector || ''))};
    const ph = ${JSON.stringify(String(placeholder || ''))};
    const clean = v => String(v || '').replace(/\\s+/g, ' ').trim();
    const visible = el => {
      const style = getComputedStyle(el), rect = el.getBoundingClientRect();
      return !el.hidden && el.getAttribute('aria-hidden') !== 'true' &&
        style.display !== 'none' && style.visibility !== 'hidden' &&
        rect.width > 0 && rect.height > 0;
    };
    let el = null;
    if (sel) { try { el = document.querySelector(sel); } catch (e) { return { status: 'invalid_selector' }; } }
    if (!el && ph) {
      el = [...document.querySelectorAll('input, textarea, select')]
        .filter(visible)
        .find(node => clean(node.getAttribute('placeholder')).includes(ph));
    }
    if (!el) return { status: 'field_not_found' };
    if (el.disabled) return { status: 'field_disabled' };
    if (el.readOnly) return { status: 'field_read_only' };
    if (!visible(el)) return { status: 'field_not_visible' };
    el.scrollIntoView({ block: 'center', inline: 'center' });
    el.focus();
    const rect = el.getBoundingClientRect();
    return {
      status: 'ready',
      tag: el.localName,
      type: el.type || el.localName,
      name: el.getAttribute('name') || null,
      is_password: String(el.type || '').toLowerCase() === 'password',
      focused: document.activeElement === el,
      x: rect.left + rect.width / 2,
      y: rect.top + rect.height / 2,
      origin: location.origin,
    };
  })()`;
}

/**
 * Read the field back, and say whether the value survived a render.
 *
 * `reverted` is the signature of the failure this module exists to catch: the value was there
 * when it was written and gone a moment later, because the framework re-rendered from its own
 * state. `value_reported` is false for password fields -- the caller learns whether the fill
 * worked without the value being copied into a log.
 */
function buildVerifyScript({ selector = '', placeholder = '', expected = '' } = {}) {
  return `(() => {
    const sel = ${JSON.stringify(String(selector || ''))};
    const ph = ${JSON.stringify(String(placeholder || ''))};
    const expected = ${JSON.stringify(String(expected ?? ''))};
    const clean = v => String(v || '').replace(/\\s+/g, ' ').trim();
    const visible = el => {
      const style = getComputedStyle(el), rect = el.getBoundingClientRect();
      return !el.hidden && el.getAttribute('aria-hidden') !== 'true' &&
        style.display !== 'none' && style.visibility !== 'hidden' &&
        rect.width > 0 && rect.height > 0;
    };
    let el = null;
    if (sel) { try { el = document.querySelector(sel); } catch (e) { return { status: 'invalid_selector' }; } }
    if (!el && ph) {
      el = [...document.querySelectorAll('input, textarea, select')]
        .filter(visible)
        .find(node => clean(node.getAttribute('placeholder')).includes(ph));
    }
    if (!el) return { status: 'field_not_found' };
    const actual = String(el.value ?? '');
    const isPassword = String(el.type || '').toLowerCase() === 'password';
    return {
      status: 'observed',
      matches: actual === expected,
      length: actual.length,
      expected_length: expected.length,
      empty: actual.length === 0,
      is_password: isPassword,
      value_reported: !isPassword,
      value: isPassword ? null : actual,
    };
  })()`;
}

/**
 * Decide what a verification result means.
 *
 * Kept separate from the scripts so the judgement is testable without a browser, and so the
 * caller gets one sentence it can put in front of an operator.
 */
function interpretVerification(before, after, expected) {
  const want = String(expected ?? '');
  if (!after || after.status !== 'observed') {
    return { ok: false, reason: after?.status || 'verification_failed',
      detail: '填完后读不回字段状态' };
  }
  if (after.matches) {
    return { ok: true, reason: null, detail: '值已写入并保持' };
  }
  // The value was there and is now gone: a framework re-rendered from its own state. This is
  // the exact failure a DOM assignment produces, and the reason keystroke mode exists.
  const wasThere = before && before.status === 'observed' && before.matches;
  if (wasThere && !after.matches) {
    return {
      ok: false,
      reason: 'value_reverted_by_framework',
      detail: '值写入后被框架重渲染覆盖，说明这个输入框由框架状态控制；'
        + '改用 keystrokes 模式（真键盘事件）重试',
    };
  }
  if (after.empty && want.length > 0) {
    return {
      ok: false,
      reason: 'value_not_written',
      detail: '字段仍为空，输入没有生效',
    };
  }
  return {
    ok: false,
    reason: 'value_mismatch',
    detail: `字段长度 ${after.length}，期望 ${want.length}`,
  };
}

module.exports = {
  KEYSTROKE_MAX_DELAY_MS,
  KEYSTROKE_MIN_DELAY_MS,
  MAX_KEYSTROKE_CHARS,
  VERIFY_SETTLE_MS,
  buildLocateScript,
  buildVerifyScript,
  charCommands,
  fillFocusedField,
  interpretVerification,
  makeRandom,
  planKeystrokes,
  runCommands,
  selectAllCommands,
};
