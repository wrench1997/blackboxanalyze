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
    : fs.mkdtempSync(path.join(os.tmpdir(), 'bba-task-local-proxy-https-e2e-'));
  fs.mkdirSync(evidenceRoot, { recursive: true });
  if (fs.readdirSync(evidenceRoot).length !== 0)
    throw new Error('evidence_directory_must_be_empty');
  const profileRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-task-local-proxy-https-userdata-'));
  const reportPath = path.join(evidenceRoot, 'https-session-contract.json');
  const probeApp = path.join(__dirname, 'e2e', 'task-local-proxy-https-session');
  const result = spawnSync(electron, [probeApp, reportPath, profileRoot], {
    encoding: 'utf8', windowsHide: true, timeout: 45000,
    env: { ...process.env, ELECTRON_NO_ATTACH_CONSOLE: '1' },
  });
  let report = null;
  try { report = JSON.parse(fs.readFileSync(reportPath, 'utf8')); } catch {}
  if (result.error || result.status !== 0 || report?.status !== 'passed') {
    process.stderr.write((result.stderr || '').slice(-4000));
    if (report) process.stderr.write(`\nprobe_report=${JSON.stringify(report)}\n`);
    const error = new Error('task_local_proxy_https_session_e2e_failed');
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
