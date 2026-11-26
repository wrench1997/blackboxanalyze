'use strict';

// Standalone entry for the session-chain probe.
//
// The probe body lives in `desktop/session-chain-probe.cjs` so the packaged
// workbench can run byte-identical code via `--e2e-session-chain`; a package that
// exercised a different copy would prove nothing about what ships.

const { app } = require('electron');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { runSessionChainProbe } = require('../../session-chain-probe.cjs');

const argv = process.argv[2] === '--' ? process.argv.slice(3) : process.argv.slice(2);
const apiBase = argv[0];
const resultPath = argv[1];
const profilePath = argv[2];

if (typeof apiBase !== 'string' || !/^http:\/\/127\.0\.0\.1:\d+$/.test(apiBase) ||
    typeof resultPath !== 'string' || !resultPath ||
    typeof profilePath !== 'string' || !profilePath) {
  process.stderr.write('e2e_arguments_invalid\n');
  process.exit(2);
}

app.setPath('userData', profilePath);
fs.mkdirSync(path.join(profilePath), { recursive: true });

runSessionChainProbe({ apiBase, resultPath }).then(report => {
  app.exit(report?.status === 'passed' ? 0 : 1);
}).catch(error => {
  try {
    fs.writeFileSync(resultPath, JSON.stringify({
      status: 'failed',
      failure_class: String(error?.message || 'session_chain_probe_failed').slice(0, 200),
    }, null, 2));
  } catch { /* nothing left to do */ }
  app.exit(1);
});
