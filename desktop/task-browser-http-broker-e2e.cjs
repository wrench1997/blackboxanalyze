'use strict';

const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');

function run() {
  const electron = require('electron');
  if (typeof electron !== 'string' || !fs.existsSync(electron))
    throw new Error('electron_runtime_unavailable');
  const [reportPath, profilePath, apiOrigin, taskId, targetOrigin, preflightSha256,
    completionPath, mode] =
    process.argv.slice(2);
  const workerMode = mode === 'preflight-worker';
  if ([reportPath, profilePath, apiOrigin, taskId, targetOrigin]
      .some(value => typeof value !== 'string' || !value) ||
      (!workerMode && !/^[0-9a-f]{64}$/.test(preflightSha256 || '')) ||
      (workerMode && preflightSha256))
    throw new Error('e2e_arguments_invalid');
  const probeApp = path.join(__dirname, 'e2e', 'task-browser-http-broker');
  // Electron's Windows command-line parser can misclassify URL / UUID app
  // arguments as startup targets. The explicit delimiter keeps these values
  // in the application argv on every platform.
  const appArgs = [probeApp, '--', reportPath, profilePath, apiOrigin, taskId,
    targetOrigin, preflightSha256];
  if (completionPath) appArgs.push(completionPath);
  if (mode) appArgs.push(mode);
  const result = spawnSync(electron, appArgs, {
    // Electron renderer/GPU children can inherit stdout handles on Windows.
    // Capturing those pipes with spawnSync can keep the harness blocked after
    // the app has already written its bounded result receipt.
    stdio: 'ignore', windowsHide: false, timeout: completionPath ? 300000 : 90000,
    env: { ...process.env, ELECTRON_NO_ATTACH_CONSOLE: '1' },
  });
  let report = null;
  try { report = JSON.parse(fs.readFileSync(reportPath, 'utf8')); } catch {}
  if (result.error || result.status !== 0 || report?.status !== 'passed') {
    const error = new Error('task_browser_http_broker_e2e_failed');
    error.code = report?.failure_class || result.error?.code || `electron_exit_${result.status}`;
    throw error;
  }
  process.stdout.write(JSON.stringify({ reportPath, report }, null, 2) + '\n');
}

try { run(); }
catch (error) {
  process.stderr.write(JSON.stringify({
    status: 'failed', failure_class: error?.code || error?.message || 'e2e_failed',
    stdout: String(error?.stdout || '').slice(-4000),
    stderr: String(error?.stderr || '').slice(-4000),
  }) + '\n');
  process.exitCode = 1;
}
