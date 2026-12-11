'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const root = __dirname;
const packageJson = JSON.parse(fs.readFileSync(path.join(root, 'package.json'), 'utf8'));
const packagedFiles = new Set(packageJson.build.files.map(file => file.replace(/\\/g, '/')));
const localAssetExtensions = new Set(['.cjs', '.js', '.mjs', '.html', '.css', '.json', '.svg', '.png', '.ico', '.wasm']);

function resolvePackagedFile(owner, reference) {
  if (/^(?:[a-z]+:|\/\/|#)/i.test(reference)) return;
  const base = path.resolve(root, path.dirname(owner), reference);
  const candidates = [base, ...['.cjs', '.js', '.mjs', '.json'].map(extension => `${base}${extension}`),
    path.join(base, 'index.js')];
  const target = candidates.find(candidate => fs.existsSync(candidate));
  assert.ok(target, `${owner} references missing local file: ${reference}`);
  const relative = path.relative(root, target).replace(/\\/g, '/');
  assert.ok(packagedFiles.has(relative), `${owner} references ${relative}, but it is not in build.files`);
}

test('Windows package contains every declared runtime file and local dependency', () => {
  for (const file of packagedFiles) {
    // build.files may carry globs (simple-ui/**/*); only literal entries must exist.
    if (file.includes('*')) continue;
    assert.ok(fs.existsSync(path.join(root, file)), `build.files entry does not exist: ${file}`);
  }

  for (const requiredEntry of [packageJson.main, 'preload.cjs', 'simple-ui/index.html']) {
    assert.ok(packagedFiles.has(requiredEntry) || packagedFiles.has('simple-ui/**/*'),
      `required app entry is not packaged: ${requiredEntry}`);
  }

  for (const file of packagedFiles) {
    const extension = path.extname(file).toLowerCase();
    if (!['.cjs', '.js', '.html', '.css'].includes(extension)) continue;
    const source = fs.readFileSync(path.join(root, file), 'utf8');

    for (const match of source.matchAll(/\brequire\s*\(\s*(['"])(\.{1,2}\/[^'"]+)\1\s*\)/g)) {
      resolvePackagedFile(file, match[2]);
    }
    for (const match of source.matchAll(/(?:path\.)?join\s*\(\s*__dirname\s*,\s*(['"])([^'"]+)\1\s*\)/g)) {
      if (localAssetExtensions.has(path.extname(match[2]).toLowerCase())) resolvePackagedFile(file, match[2]);
    }
    if (extension === '.html') {
      for (const match of source.matchAll(/(?:src|href)\s*=\s*['"]([^'"]+)['"]/gi)) {
        if (localAssetExtensions.has(path.extname(match[1].split(/[?#]/, 1)[0]).toLowerCase())) {
          resolvePackagedFile(file, match[1].split(/[?#]/, 1)[0]);
        }
      }
    }
    if (extension === '.css') {
      for (const match of source.matchAll(/url\(\s*['"]?([^)'"\s]+)['"]?\s*\)/gi)) {
        if (localAssetExtensions.has(path.extname(match[1].split(/[?#]/, 1)[0]).toLowerCase())) {
          resolvePackagedFile(file, match[1].split(/[?#]/, 1)[0]);
        }
      }
    }
  }
});

test('Windows package includes the main-process IPC DTO dependency', () => {
  const mainSource = fs.readFileSync(path.join(root, packageJson.main), 'utf8');
  assert.match(mainSource, /require\s*\(\s*['"]\.\/ipc-dto\.cjs['"]\s*\)/,
    'main process must declare its IPC DTO helper dependency');
  assert.ok(packagedFiles.has('ipc-dto.cjs'),
    'main-process dependency ipc-dto.cjs must be present in build.files');
});

test('Windows package includes the disposable runtime trace correlation signer', () => {
  const mainSource = fs.readFileSync(path.join(root, packageJson.main), 'utf8');
  assert.match(mainSource, /require\s*\(\s*['"]\.\/runtime-trace-correlation\.cjs['"]\s*\)/,
    'main process must declare its disposable runtime trace correlation helper dependency');
  assert.ok(packagedFiles.has('runtime-trace-correlation.cjs'),
    'runtime trace correlation helper must be present in build.files');
});

test('Windows package includes the task-bound dependency selection helper', () => {
  const mainSource = fs.readFileSync(path.join(root, packageJson.main), 'utf8');
  assert.match(mainSource, /require\s*\(\s*['"]\.\/dependency-selection\.cjs['"]\s*\)/,
    'main process must declare the dependency selection helper');
  assert.ok(packagedFiles.has('dependency-selection.cjs'),
    'dependency selection helper must be present in build.files');
});

const packagedAppAsar = process.env.BBA_PACKAGED_APP_ASAR?.trim();
test('built app.asar matches the current source for critical entry points when supplied', {
  skip: packagedAppAsar ? false : 'Set BBA_PACKAGED_APP_ASAR to audit a built Windows package.'
}, () => {
  const archivePath = path.resolve(packagedAppAsar);
  assert.ok(fs.statSync(archivePath).isFile(), `app.asar does not exist: ${archivePath}`);
  const { extractFile } = require('@electron/asar');
  const files = [
    'main.cjs',
    'ipc-dto.cjs',
    'replay-response-contract.cjs',
    'simple-ui/index.html',
    'simple-ui/chat.js',
    'task-plan-presentation.js',
    'capability-inventory-presentation.js',
    'agent-turn-runner.js',
    'task-client.cjs',
    'dependency-selection.cjs',
    'task-control.cjs',
    'authorized-web-scope.cjs',
    'task-local-proxy.cjs',
    'task-chat-history.cjs',
    'task-report-export.cjs',
    'runtime-trace-correlation.cjs',
    'browser-mcp.cjs',
    'browser-mcp-bridge.cjs',
    'browser-mcp-stdio.cjs'
  ];

  for (const file of files) {
    const packaged = extractFile(archivePath, file);
    const source = fs.readFileSync(path.join(root, file));
    assert.deepEqual(packaged, source, `built app.asar is stale or altered at ${file}`);
  }
});

test('Windows NSIS installer configuration includes safe overwrite hooks and MAX_PATH pruning', () => {
  assert.equal(packageJson.build?.nsis?.include, 'build/installer.nsh');
  const nsh = fs.readFileSync(path.join(root, 'build', 'installer.nsh'), 'utf8');
  for (const macro of ['customCheckAppRunning', 'customRemoveFiles', 'customUnInstallCheck']) {
    assert.ok(nsh.includes(macro), `build/installer.nsh must define ${macro}`);
  }
  const afterPack = fs.readFileSync(path.join(root, 'build', 'after-pack.cjs'), 'utf8');
  assert.ok(afterPack.includes('pruneLongDevtoolsDocs'), 'after-pack.cjs must prune long DevTools doc paths');
  assert.ok(afterPack.includes('assertSafeRelativePaths'), 'after-pack.cjs must guard relative path length');
});
