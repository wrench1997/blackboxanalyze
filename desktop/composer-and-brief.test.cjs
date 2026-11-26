'use strict';

// Two fixes carried over from the Tauri build, pinned here so they cannot regress.
//
// 1. The composer must stay writable when a run is stopped or the kernel is down.
//    Measured on the Tauri build: `prompt.disabled` was bound to the connection
//    state, so a user who could not connect could not type at all and had no way
//    to tell whether the app was broken. The same shape existed here:
//    `prompt.disabled = stopped || chatHistoryLoading`.
//
// 2. The assistant must answer the operator, not a log reader. The DSH base
//    profile ships a coding-agent persona, so without a role brief the assistant
//    narrates internal field names (A0_source_inventory, sink_guard) at people
//    who asked a plain question.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

// The compact UI (simple-ui/chat.js) is the only renderer now; the old
// renderer.js was removed. These assertions follow the behavior to its new home.
const RENDERER = path.join(__dirname, 'simple-ui', 'chat.js');
const MAIN = path.join(__dirname, 'main.cjs');
const renderer = fs.readFileSync(RENDERER, 'utf8');
const main = fs.readFileSync(MAIN, 'utf8');

function sendButtonFn() {
  // The compact UI keeps the composer state in one function; take the block that
  // sets prompt/send so the assertions below read the same lines a reviewer would.
  const start = renderer.indexOf('prompt.disabled = busy;');
  assert.ok(start > 0, 'the composer state block must exist');
  return renderer.slice(Math.max(0, start - 600), start + 700);
}

test('the composer is not disabled by a stopped run or a missing kernel', () => {
  const fn = sendButtonFn();
  assert.match(fn, /prompt\.disabled\s*=\s*busy\s*;/,
    'prompt.disabled must depend on a running turn only');
  assert.doesNotMatch(fn, /prompt\.disabled\s*=\s*!ready/,
    'a missing kernel must not lock the composer');
});

test('the composer is explicitly kept writable', () => {
  assert.match(sendButtonFn(), /prompt\.readOnly\s*=\s*false\s*;/);
});

test('sending stays gated on the run state, with a stated reason', () => {
  const fn = sendButtonFn();
  assert.match(fn, /send\.disabled\s*=\s*!ready\s*\|\|\s*busy/, 'send must stay gated');
  assert.match(fn, /send\.title\s*=/, 'the disabled send button must explain itself');
});

test('stopping a run does not disable the composer', () => {
  // The stop handler used to set prompt.disabled alongside send.disabled.
  const stopBlocks = renderer.match(/stopRun[^\n]*/g) || [];
  assert.ok(stopBlocks.length >= 1, 'the stop control must still be present');
  for (const block of stopBlocks) {
    assert.ok(!block.includes('prompt.disabled=true'),
      `the stop path must not disable the composer: ${block.slice(0, 80)}`);
  }
});

test('a role brief is defined and prepended to every prompt', () => {
  assert.match(main, /const INVESTIGATOR_BRIEF = \[/, 'the brief must be defined');
  assert.match(main, /dshBridge\.prompt\(sessionId,\s*`\$\{INVESTIGATOR_BRIEF\}\\n\\n\$\{String\(data\?\.text\|\|''\)\}`\)/,
    'every prompt must carry the brief');
});

test('the brief states the role, the audience and the output shape', () => {
  const start = main.indexOf('const INVESTIGATOR_BRIEF = [');
  const end = main.indexOf("].join('\\n')", start);
  assert.ok(start > 0 && end > start, 'the brief must be locatable');
  const brief = main.slice(start, end);
  assert.match(brief, /investigation assistant/i, 'it must name the role');
  assert.match(brief, /operator/i, 'it must name who is reading');
  assert.match(brief, /internal field names|stage codes/i, 'it must call out the failure mode');
  assert.match(brief, /[Ll]ead with the conclusion/, 'conclusion first');
  assert.match(brief, /language they used/, 'answer in the user language');
  assert.match(brief, /not evidence of a vulnerability/i, 'keep the evidence boundary');
  assert.match(brief, /Do not narrate what you are about to do/, 'no "I will now check" preamble');
});
