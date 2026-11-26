'use strict';

// Spawn wrapper for the 登录态 report-section DOM probe.

const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

function run() {
  const electron = require('electron');
  if (typeof electron !== 'string' || !fs.existsSync(electron))
    throw new Error('electron_runtime_unavailable');

  const workRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-session-report-e2e-'));
  const resultPath = path.join(workRoot, 'session-report-html.json');
  const profilePath = path.join(workRoot, 'user-data');
  const probeApp = path.join(__dirname, 'e2e', 'session-report-html');

  const result = spawnSync(electron, [probeApp, '--', resultPath, profilePath], {
    stdio: 'ignore',
    windowsHide: true,
    timeout: 120000,
    env: { ...process.env, ELECTRON_NO_ATTACH_CONSOLE: '1' },
  });

  let report = null;
  try { report = JSON.parse(fs.readFileSync(resultPath, 'utf8')); } catch {}

  if (result.error || report?.status !== 'passed') {
    const error = new Error('session_report_html_e2e_failed');
    error.code = report?.failure_class || result.error?.code ||
      `electron_exit_${result.status}`;
    error.probeReport = report || null;
    error.workRoot = workRoot;
    throw error;
  }

  try { fs.rmSync(workRoot, { recursive: true, force: true }); } catch {}
  process.stdout.write(JSON.stringify({ reportPath: resultPath, report }, null, 2) + '\n');
}

try { run(); }
catch (error) {
  process.stderr.write(JSON.stringify({
    status: 'failed',
    failure_class: String(error?.message || 'e2e_failed'),
    failure_code: error?.code || null,
    probe_report: error?.probeReport || null,
    kept_work_root: error?.workRoot || null,
  }, null, 2) + '\n');
  process.exit(1);
}
