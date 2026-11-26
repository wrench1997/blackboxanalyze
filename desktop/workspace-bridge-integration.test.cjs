'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { createDshBridge } = require('./dsh-bridge.cjs');
const { resolveWorkspace } = require('./workspace-selection.cjs');

test('selected workspace reaches process cwd and initialization', { skip: process.platform !== 'win32', timeout: 20000 }, async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-cwd-fixture-'));
  const folder = path.join(root, 'workspace with spaces');
  fs.mkdirSync(folder);
  const server = path.join(root, 'fixture.cjs');
  const launcher = path.join(root, 'fixture.cmd');
  fs.writeFileSync(server, `const rl=require('node:readline').createInterface({input:process.stdin});\nrl.on('line',line=>{const m=JSON.parse(line);process.stdout.write(JSON.stringify({jsonrpc:'2.0',id:m.id,result:{processCwd:process.cwd(),initCwd:m.params.cwd}})+'\\n')});\n`);
  fs.writeFileSync(launcher, `@"${process.execPath}" "${server}"\r\n`);
  const workspace = resolveWorkspace('fixture', [{ id: 'fixture', path: folder }], root);
  const bridge = createDshBridge({ dshCli: launcher, cwd: workspace.path, timeoutMs: 5000 });
  try {
    const result = await bridge.start();
    assert.equal(path.resolve(result.processCwd), path.resolve(folder));
    assert.equal(path.resolve(result.initCwd), path.resolve(folder));
  } finally { await bridge.close(); }
});
