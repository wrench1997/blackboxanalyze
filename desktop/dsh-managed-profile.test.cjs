'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { stageManagedProfile } = require('./dsh-managed-profile.cjs');
const { inspectBindingPlugin } = require('./dsh-plugin-contract.cjs');

test('managed profile keeps source configuration and uses reviewed plugin', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-managed-test-'));
  const base = path.join(root, 'base'); fs.mkdirSync(base);
  fs.writeFileSync(path.join(base, 'package.json'), '{"name":"fixture"}');
  fs.writeFileSync(path.join(base, 'cordis.yml'), '[]\n');
  fs.writeFileSync(path.join(base, 'cordis.patch.yml'), 'fixture\n');
  fs.mkdirSync(path.join(base, 'node_modules', 'dsh-plugin-bba-audit'), { recursive: true });
  fs.writeFileSync(path.join(base, 'node_modules', 'dsh-plugin-bba-audit', 'index.js'), 'old fixture');
  fs.mkdirSync(path.join(base, 'node_modules', 'other-tool'));
  fs.writeFileSync(path.join(base, 'node_modules', 'other-tool', 'index.js'), 'other fixture');
  const staged = stageManagedProfile(root, 'base', path.resolve(__dirname, '..', 'dsh-plugin-bba'));
  assert.equal(inspectBindingPlugin(staged.directory).state, 'reviewed');
  assert.equal(fs.readFileSync(path.join(base, 'node_modules', 'dsh-plugin-bba-audit', 'index.js'), 'utf8'), 'old fixture');
  assert.equal(fs.readFileSync(path.join(staged.directory, 'cordis.patch.yml'), 'utf8'), 'fixture\n');
  assert.equal(fs.readFileSync(path.join(staged.directory, 'node_modules', 'other-tool', 'index.js'), 'utf8'), 'other fixture');
  assert.throws(() => stageManagedProfile(root, '../base', path.resolve(__dirname)), /managed_profile_invalid/);
});
