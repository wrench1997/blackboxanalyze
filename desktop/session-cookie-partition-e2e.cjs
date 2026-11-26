'use strict';

// Spawn wrapper for the real-partition cookie probe.
//
// Runs Electron once with a disposable user-data directory and a result file,
// then surfaces the probe's own verdict.  Bounded: if the app hangs, the report
// file is simply absent and the wrapper fails rather than hanging a test run.

const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

function run() {
  const electron = require('electron');
  if (typeof electron !== 'string' || !fs.existsSync(electron))
    throw new Error('electron_runtime_unavailable');

  const workRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-session-cookie-'));
  const resultPath = path.join(workRoot, 'session-cookie-partition.json');
  const profilePath = path.join(workRoot, 'user-data');
  const probeApp = path.join(__dirname, 'e2e', 'session-cookie-partition');

  // Electron's Windows command-line parser can misread a path or UUID argument
  // as a startup target; the `--` delimiter keeps these in the app argv.
  const result = spawnSync(electron, [probeApp, '--', resultPath, profilePath], {
    stdio: 'ignore',
    windowsHide: true,
    timeout: 120000,
    env: { ...process.env, ELECTRON_NO_ATTACH_CONSOLE: '1' },
  });

  let report = null;
  try { report = JSON.parse(fs.readFileSync(resultPath, 'utf8')); } catch {}

  if (result.error || report?.status !== 'passed') {
    const error = new Error('session_cookie_partition_e2e_failed');
    error.code = report?.failure_class || result.error?.code ||
      `electron_exit_${result.status}`;
    error.probeReport = report || null;
    error.workRoot = workRoot;
    throw error;
  }

  // The disposable profile is removed only on success; on failure it is kept so
  // the probe can be re-run against the same state.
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
