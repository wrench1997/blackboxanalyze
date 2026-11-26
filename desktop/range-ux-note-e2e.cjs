'use strict';

// Runs the range UX-note probe and fails the caller when the note is missing.
//
// Same shape as the other `test:*` wrappers: spawn Electron with a throwaway profile,
// read the JSON report the probe writes, and surface the probe's own failure class
// instead of a bare exit code.

const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

function run() {
  const electron = require('electron');
  if (typeof electron !== 'string' || !fs.existsSync(electron))
    throw new Error('electron_runtime_unavailable');

  const workRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-range-ux-note-'));
  const resultPath = path.join(workRoot, 'report.json');
  const profilePath = path.join(workRoot, 'user-data');
  const probeApp = path.join(__dirname, 'e2e', 'range-ux-note');

  const env = { ...process.env, ELECTRON_NO_ATTACH_CONSOLE: '1' };
  // Inherited `ELECTRON_RUN_AS_NODE` turns Electron into plain Node and the probe writes
  // nothing at all; measured twice, so drop it explicitly instead of trusting the caller.
  delete env.ELECTRON_RUN_AS_NODE;

  const result = spawnSync(electron, [probeApp, '--', resultPath, profilePath], {
    stdio: 'ignore',
    windowsHide: true,
    timeout: 120000,
    env,
  });

  let report = null;
  try { report = JSON.parse(fs.readFileSync(resultPath, 'utf8')); } catch {}

  if (result.error || report?.status !== 'passed') {
    const error = new Error('range_ux_note_e2e_failed');
    error.code = report?.failure_class || result.error?.code || `electron_exit_${result.status}`;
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
    failure_class: error.code || 'range_ux_note_e2e_failed',
    detail: error.probeReport || null,
    hint: error.message,
  }, null, 2) + '\n');
  process.exitCode = 1;
}
