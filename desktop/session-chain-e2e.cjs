'use strict';

// Spawn wrapper for the API → partition → wire session-chain probe.
//
// Usage: node session-chain-e2e.cjs <apiBase> [resultPath]
// The API base is loopback-only and is passed straight through; this wrapper
// owns nothing but the Electron process and the disposable profile.

const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

function run() {
  const apiBase = process.argv[2];
  if (typeof apiBase !== 'string' || !/^http:\/\/127\.0\.0\.1:\d+$/.test(apiBase))
    throw new Error('session_chain_api_base_invalid');

  const workRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-session-chain-'));
  const resultPath = process.argv[3] || path.join(workRoot, 'session-chain.json');
  const profilePath = path.join(workRoot, 'user-data');

  // Two ways to run the same probe: the dev Electron runtime with the standalone
  // probe app, or a staged Windows build with `--e2e-session-chain` so the chain
  // is exercised by the shipped binary.
  const packaged = process.env.BBA_SESSION_CHAIN_PACKAGED_EXECUTABLE;
  let command, args, runtime, env;
  if (typeof packaged === 'string' && packaged) {
    if (!fs.existsSync(packaged)) throw new Error('session_chain_packaged_executable_missing');
    runtime = 'packaged';
    command = packaged;
    args = [];
    // Passed by environment: a packaged app's `--` switches are not reliably
    // preserved through Chromium's command-line handling.
    env = { ...process.env, BBA_SESSION_CHAIN: '1', BBA_SESSION_CHAIN_API: apiBase,
      BBA_SESSION_CHAIN_RESULT: resultPath };
  } else {
    const electron = require('electron');
    if (typeof electron !== 'string' || !fs.existsSync(electron))
      throw new Error('electron_runtime_unavailable');
    runtime = 'source_electron';
    command = electron;
    args = [path.join(__dirname, 'e2e', 'session-chain'), '--', apiBase, resultPath, profilePath];
    env = process.env;
  }

  const result = spawnSync(command, args, {
    stdio: 'ignore',
    windowsHide: true,
    timeout: 240000,
    env: { ...env, ELECTRON_NO_ATTACH_CONSOLE: '1' },
  });

  let report = null;
  try { report = JSON.parse(fs.readFileSync(resultPath, 'utf8')); } catch { /* absent */ }
  if (report) report.runtime = runtime;

  if (result.error || report?.status !== 'passed') {
    const error = new Error('session_chain_e2e_failed');
    error.code = report?.failure_class || result.error?.code || `electron_exit_${result.status}`;
    error.probeReport = report || null;
    error.probeEnteredMode = fs.existsSync(`${resultPath}.started`);
    error.workRoot = workRoot;
    throw error;
  }
  try { fs.rmSync(workRoot, { recursive: true, force: true }); } catch { /* keep */ }
  process.stdout.write(JSON.stringify({ reportPath: resultPath, report }, null, 2) + '\n');
}

try { run(); }
catch (error) {
  process.stderr.write(JSON.stringify({
    status: 'failed',
    failure_class: String(error?.message || 'e2e_failed'),
    failure_code: error?.code || null,
    probe_entered_mode: error?.probeEnteredMode === true,
    probe_report: error?.probeReport || null,
    kept_work_root: error?.workRoot || null,
  }, null, 2) + '\n');
  process.exit(1);
}
