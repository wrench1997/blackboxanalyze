'use strict';

const { spawn } = require('node:child_process');
const path = require('node:path');

const edition = (process.argv[2] || 'personal').trim().toLowerCase();
if (!['personal', 'managed', 'admin'].includes(edition)) {
  console.error('Usage: node launch-edition.cjs <personal|managed|admin> [extra electron args]');
  process.exit(1);
}

const electronBin = require('electron');
const extraArgs = process.argv.slice(3);
const child = spawn(electronBin, ['.', `--edition=${edition}`, ...extraArgs], {
  cwd: __dirname,
  stdio: 'inherit',
  env: { ...process.env, BBA_EDITION: edition },
});
child.on('exit', code => process.exit(code ?? 0));
