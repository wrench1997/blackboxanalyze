'use strict';

// A shell step and a tool step must look like the same kind of row.
//
// Measured 2026-11-16: `addToolStep` builds a row with class `turn-step step-${kind}`, so a
// shell step is `turn-step step-shell`. The command text lived in a <pre> that was *also*
// given `class="step-shell"`, and the `.step-shell` rule (blue panel, 1px border, 7px
// radius, monospace, 8px padding) therefore applied to the whole row. A command rendered as
// a code block while a tool call stayed a plain line, which is what the operator saw.
//
// The fix is a name that cannot collide: the row keeps `step-${kind}` (that is how a step
// is named), and the command body is `step-command`. These assertions are static on
// purpose -- the collision is visible in the source, and a test that needs Electron to run
// is a test that gets skipped.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const CHAT = path.join(__dirname, 'simple-ui', 'chat.js');
const CSS = path.join(__dirname, 'simple-ui', 'style.css');

const chat = fs.readFileSync(CHAT, 'utf8');
const css = fs.readFileSync(CSS, 'utf8');

// Every rule whose selector mentions the given class, as raw text.
function rulesFor(className) {
  const found = [];
  const pattern = new RegExp(`[^{}]*\\.${className}\\b[^{}]*\\{[^}]*\\}`, 'g');
  for (const match of css.matchAll(pattern)) found.push(match[0]);
  return found;
}

test('a step row is named by kind, and the command body is not named after it', () => {
  // The row class is built from the kind, so `step-shell` is a row name by construction.
  assert.match(chat, /row\.className = `turn-step step-\$\{kind \|\| 'tool'\}`/,
    'the row must be named `turn-step step-<kind>`');

  // The command body must not reuse that name, or the row inherits the code-block rule.
  const preLine = /const pre = document\.createElement\('pre'\); pre\.className = '([^']+)'/
    .exec(chat);
  assert.ok(preLine, 'the command body <pre> must exist');
  assert.notEqual(preLine[1], 'step-shell',
    'the command body must not be called `step-shell`: that is the row class, so the '
    + 'code-block rule would style the whole row');
  assert.equal(preLine[1], 'step-command');
});

test('no CSS rule styles a shell row as a block', () => {
  // `.step-shell` must not exist as a selector at all: it was the collision.
  const shellRules = rulesFor('step-shell');
  assert.deepEqual(shellRules, [],
    `no rule may target .step-shell, found: ${JSON.stringify(shellRules)}`);

  // The row rule itself must stay a plain line: no background, border, radius or padding.
  const rowRules = rulesFor('turn-step');
  const row = rowRules.find((rule) => /^\.turn-step\s*\{/.test(rule.trim()));
  assert.ok(row, 'the base .turn-step rule must exist');
  for (const property of ['background', 'border', 'border-radius', 'padding']) {
    assert.ok(!new RegExp(`(^|[;{\\s])${property}\\s*:`).test(row),
      `.turn-step must not set ${property}; a row is a line, not a panel: ${row}`);
  }
});

test('the command body keeps its own block styling', () => {
  const commandRules = rulesFor('step-command');
  assert.ok(commandRules.length > 0, '.step-command must have a rule');
  const block = commandRules.find((rule) => /background\s*:/.test(rule));
  assert.ok(block, 'the command body must keep a background so it reads as a code block');
  assert.match(block, /font-family\s*:\s*[^;]*monospace/,
    'the command body must stay monospace');
});

test('a reloaded conversation still reads the command back out', () => {
  // The transcript snapshot restores a step's command from the DOM. When the body's class
  // changed, this selector had to change with it, or a reloaded conversation lost every
  // command it showed live.
  assert.match(chat, /command:\s*row\.querySelector\('\.step-command'\)/,
    "the transcript snapshot must read '.step-command'");
  assert.ok(!/querySelector\('\.step-shell'\)/.test(chat),
    'nothing may still read .step-shell');
});

test('the tool step list stays bounded with its own vertical scrollbar', () => {
  const stepListRules = rulesFor('turn-steps');
  const scrollable = stepListRules.find((rule) => /overflow-y\s*:\s*auto/.test(rule));
  assert.ok(scrollable, '.turn-steps must enable overflow-y: auto');
  assert.match(scrollable, /max-height\s*:/, '.turn-steps must cap max-height so long tool runs scroll');
});
