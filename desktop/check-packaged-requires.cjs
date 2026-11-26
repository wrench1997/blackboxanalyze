'use strict';

// Every local module a shipped file requires must be in build.files.
//
// Measured 2026-11-09: the packaged app failed at startup with
//   Error: Cannot find module './scoped-request-decision.cjs'
// because task-local-proxy.cjs requires it but the electron-builder `files`
// whitelist did not list it. The build succeeded; the app could not start. That
// is the most expensive place to find a missing file, so this test walks the
// require graph from the shipped entry points.

const fs = require('node:fs');
const path = require('node:path');

const DIR = __dirname;
const pkg = JSON.parse(fs.readFileSync(path.join(DIR, 'package.json'), 'utf8'));
const shipped = new Set(pkg.build.files);

// Entry points the app actually loads.
const ENTRY = ['main.cjs', 'preload.cjs'];

function localRequires(file) {
  const source = fs.readFileSync(path.join(DIR, file), 'utf8');
  const found = [];
  const pattern = /require\(\s*['"](\.[^'"]+)['"]\s*\)/g;
  let match;
  while ((match = pattern.exec(source)) !== null) found.push(match[1].replace(/^\.\//, ''));
  return found;
}

const missing = new Set();
const visited = new Set();
const queue = [...ENTRY];

while (queue.length) {
  const file = queue.pop();
  if (visited.has(file)) continue;
  visited.add(file);
  if (!shipped.has(file)) missing.add(file);
  for (const dep of localRequires(file)) {
    if (fs.existsSync(path.join(DIR, dep))) queue.push(dep);
  }
}

if (missing.size) {
  console.error('These modules are required at runtime but absent from build.files:');
  for (const file of [...missing].sort()) console.error('  ' + file);
  process.exitCode = 1;
} else {
  console.log(`OK: ${visited.size} modules reachable from ${ENTRY.join(', ')} are all shipped`);
}
