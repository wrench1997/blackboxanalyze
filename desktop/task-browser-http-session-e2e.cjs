'use strict';

const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

function run() {
  const electron = require('electron');
  if (typeof electron !== 'string' || !fs.existsSync(electron))
    throw new Error('electron_runtime_unavailable');
  const evidenceRoot = process.env.BBA_SMOKE_EVIDENCE_DIR
    ? path.resolve(process.env.BBA_SMOKE_EVIDENCE_DIR)
    : fs.mkdtempSync(path.join(os.tmpdir(), 'bba-task-browser-http-e2e-'));
  fs.mkdirSync(evidenceRoot, { recursive: true });
  if (fs.readdirSync(evidenceRoot).length !== 0)
    throw new Error('evidence_directory_must_be_empty');
  const profileRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-task-browser-http-userdata-'));
  const reportPath = path.join(evidenceRoot, 'session-contract.json');
  const probeApp = path.join(__dirname, 'e2e', 'task-browser-http-session');
  const result = spawnSync(electron, [probeApp, reportPath, profileRoot], {
    // Renderer and GPU child processes can inherit captured output handles on
    // Windows; the JSON receipt is the supported result channel for this probe.
    stdio: 'ignore', windowsHide: true, timeout: 30000,
    env: { ...process.env, ELECTRON_NO_ATTACH_CONSOLE: '1' },
  });
  let report = null;
  try { report = JSON.parse(fs.readFileSync(reportPath, 'utf8')); } catch {}
  if (result.error || result.status !== 0 || report?.status !== 'passed') {
    const error = new Error('task_browser_http_session_e2e_failed');
    error.code = result.error?.code || report?.failure_class || `electron_exit_${result.status}`;
    throw error;
  }
  process.stdout.write(JSON.stringify({ reportPath, report }, null, 2) + '\n');
}

try { run(); }
catch (error) {
  process.stderr.write(JSON.stringify({
    status: 'failed', failure_class: error?.code || error?.message || 'e2e_failed',
  }) + '\n');
  process.exitCode = 1;
}
