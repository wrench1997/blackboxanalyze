'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const { AuditPipeClient } = require('./audit-pipe-client.cjs');
const penTestBridge = require('../pentest/pen-test-panel-bridge.cjs');
const logicBridge = require('../logic/logic-panel-bridge.cjs');

const REPO_ROOT = path.resolve(__dirname, '..');

function resolvePython() {
  const candidates = [
    path.join(REPO_ROOT, 'research', 'desktop_interactive_workbench_v1', 'python-runtime-20261028-r1', 'Scripts', 'python.exe'),
    path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe'),
    path.join(REPO_ROOT, 'venv', 'Scripts', 'python.exe'),
  ];
  return candidates.find(p => fs.existsSync(p)) || 'python';
}

test('pen-test and logic bridges route over auditPipe and admit non-loopback targets', async () => {
  const dbPath = path.join(os.tmpdir(), `bba-pipe-test-${process.pid}-${Date.now()}.db`);
  const pipe = new AuditPipeClient({
    python: resolvePython(),
    cwd: REPO_ROOT,
    env: {
      PYTHONPATH: REPO_ROOT,
      PYTHONIOENCODING: 'utf-8',
      DATABASE_URL: `sqlite:///${dbPath.replace(/\\/g, '/')}`,
    },
  });

  const bindPipe = (bridge, prefix) => {
    bridge.setTransport(async (route, body, timeoutMs) => {
      const res = await pipe.request('POST', route, body === undefined ? {} : body, timeoutMs);
      if (res.status < 200 || res.status >= 300) {
        const detail = (res.body && (res.body.detail || res.body.error)) || JSON.stringify(res.body || {});
        throw new Error(`${prefix}_${res.status}: ${detail}`);
      }
      return res.body;
    });
  };

  try {
    await pipe.start();
    bindPipe(penTestBridge, 'pen_test_service');
    bindPipe(logicBridge, 'logic_service');

    // Non-loopback hostname must NOT be refused by `_validate_target_url` with
    // "不在允许范围内（仅限 localhost/127.0.0.1）".
    const scanRes = await penTestBridge.dispatch('scan', {
      target_url: 'http://nonexistent-target.invalid/search?q=1',
    });
    assert.equal(scanRes.ok, true, `expected scan over auditPipe to succeed, got: ${JSON.stringify(scanRes)}`);
    assert.equal(scanRes.result?.status, 'scanned');

    const logicRes = await logicBridge.dispatch('reset', { session_id: 'pipe_check_1' });
    assert.equal(logicRes.ok, true, `expected logic reset over auditPipe to succeed, got: ${JSON.stringify(logicRes)}`);
    assert.equal(logicRes.result?.status, 'reset');
  } finally {
    penTestBridge.setTransport(null);
    logicBridge.setTransport(null);
    pipe.stop();
    try { fs.rmSync(dbPath, { force: true }); } catch {}
  }
});
