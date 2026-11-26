'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const os = require('node:os');
const path = require('node:path');
const { resolveWorkspace } = require('./workspace-selection.cjs');

test('workspace IDs resolve only registered existing directories', () => {
  const folder = os.tmpdir();
  const list = [{ id: 'one', path: folder }];
  assert.deepEqual(resolveWorkspace('one', list, 'fallback'), { id: 'one', path: folder });
  assert.deepEqual(resolveWorkspace(undefined, list, 'fallback'), { id: null, path: 'fallback' });
  assert.throws(() => resolveWorkspace(folder, list, 'fallback'), /workspace_not_found_or_ambiguous/);
  assert.throws(() => resolveWorkspace('one', [...list, ...list], 'fallback'), /workspace_not_found_or_ambiguous/);
  assert.throws(() => resolveWorkspace('bad', [{ id: 'bad', path: 'relative' }], 'fallback'), /workspace_path_invalid/);
  assert.throws(() => resolveWorkspace('gone', [{ id: 'gone', path: path.join(folder, 'bba-nonexistent-workspace-fixture-813c31') }], 'fallback'), /workspace_directory_unavailable/);
});
