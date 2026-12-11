'use strict';
const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');

const ROOT = __dirname;
const EDITION_FILE = path.join(ROOT, 'edition.json');
const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));

const EDITION_PRESETS = {
  personal: {
    edition: 'personal',
    controlServerUrl: 'http://127.0.0.1:8900',
    appId: 'com.rongji.blackboxanalyze.personal',
    productName: 'Blackbox Analyze 个人版',
    artifactName: 'Blackbox-Analyze-Personal-${version}-Setup.${ext}',
    shortcutName: 'Blackbox Analyze 个人版',
  },
  managed: {
    edition: 'managed',
    controlServerUrl: process.env.BBA_CONTROL_SERVER_URL || 'http://127.0.0.1:8900',
    appId: 'com.rongji.blackboxanalyze.managed',
    productName: 'Blackbox Analyze 管理版',
    artifactName: 'Blackbox-Analyze-Managed-${version}-Setup.${ext}',
    shortcutName: 'Blackbox Analyze 管理版',
  },
  admin: {
    edition: 'admin',
    controlServerUrl: 'http://127.0.0.1:8900',
    appId: 'com.rongji.blackboxanalyze.admin',
    productName: 'Blackbox Analyze 控制端',
    artifactName: 'Blackbox-Analyze-Admin-${version}-Setup.${ext}',
    shortcutName: 'Blackbox Analyze 控制端',
  },
};

function parseArg(flag, fallback = null) {
  const args = process.argv.slice(2);
  const eq = args.find(a => a.startsWith(`${flag}=`));
  if (eq) return eq.slice(flag.length + 1);
  const idx = args.indexOf(flag);
  return idx >= 0 && args[idx + 1] ? args[idx + 1] : fallback;
}

const requestedEdition = String(parseArg('--edition', 'all')).trim().toLowerCase();
const targetType = String(parseArg('--target', 'dir')).trim().toLowerCase(); // 'dir' | 'nsis'
const controlUrlOverride = parseArg('--control-server', null);

if (!['dir', 'nsis'].includes(targetType)) {
  console.error(`Unsupported --target=${targetType}; expected dir or nsis`);
  process.exit(1);
}

const editionsToBuild = requestedEdition === 'all'
  ? ['personal', 'managed', 'admin']
  : (requestedEdition === 'clients' ? ['personal', 'managed'] : [requestedEdition]);

for (const ed of editionsToBuild) {
  if (!EDITION_PRESETS[ed]) {
    console.error(`Unknown edition: ${ed}`);
    process.exit(1);
  }
}

const originalEditionContent = fs.existsSync(EDITION_FILE)
  ? fs.readFileSync(EDITION_FILE, 'utf8')

  : JSON.stringify({ edition: 'personal', controlServerUrl: 'http://127.0.0.1:8900' }, null, 2) + '\n';

// package.json is temporarily stripped of build.publish for personal builds;
// keep the original bytes so it can be restored verbatim afterwards.
const originalPkgContent = fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8');

function buildOne(ed) {
  const spec = EDITION_PRESETS[ed];
  const controlUrl = (ed === 'managed' && controlUrlOverride) ? controlUrlOverride : spec.controlServerUrl;
  fs.writeFileSync(EDITION_FILE, JSON.stringify({
    edition: spec.edition,
    controlServerUrl: controlUrl,
  }, null, 2) + '\n', 'utf8');

  // Only managed/admin builds poll an update feed. A personal install has no
  // control server to push it a version, and baking a publish URL into it would
  // make it phone the LAN host on its own. electron-builder's CLI cannot express
  // an empty publish array, so strip it from package.json for this build and put
  // it back afterwards -- the same save/restore pattern edition.json already uses.
  const pkgPath = path.join(ROOT, 'package.json');
  const originalPkg = fs.readFileSync(pkgPath, 'utf8');
  if (spec.edition === 'personal') {
    const stripped = JSON.parse(originalPkg);
    if (stripped.build) delete stripped.build.publish;
    fs.writeFileSync(pkgPath, JSON.stringify(stripped, null, 2) + '\n', 'utf8');
  }

  const outDir = path.join('dist', ed);
  const builderCli = path.join(ROOT, 'node_modules', 'electron-builder', 'cli.js');
  const args = [
    builderCli,
    '--win', targetType, '--x64',
    `--config.directories.output=${outDir}`,
    `--config.appId=${spec.appId}`,
    `--config.productName=${spec.productName}`,
    `--config.win.artifactName=${spec.artifactName}`,
    `--config.nsis.shortcutName=${spec.shortcutName}`,
  ];
  // Only managed/admin builds poll an update feed. A personal install has no
  // control server to push it a version, and baking a publish URL into it would
  // make it phone the LAN host on its own -- so publish is cleared for personal.
  if (spec.edition === 'personal') {
    // (publish is stripped from package.json below instead of passed on the CLI)
  }
  console.log(`\n=== Building ${ed} (${targetType}) -> ${outDir} ===`);
  const result = spawnSync(process.execPath, args, {
    cwd: ROOT,
    stdio: 'inherit',
  });
  if (result.status !== 0) {
    throw new Error(`electron-builder failed for ${ed} with code ${result.status}`);
  }
  // Restore package.json so the publish config is back for the next build.
  if (spec.edition === 'personal') {
    fs.writeFileSync(pkgPath, originalPkg, 'utf8');
  }
}

try {
  for (const ed of editionsToBuild) {
    buildOne(ed);
  }
  console.log(`\nBuild complete (${pkg.version}):`);
  for (const ed of editionsToBuild) {
    console.log(`  - ${ed}: ${path.join(ROOT, 'dist', ed)}`);
  }
} finally {
  fs.writeFileSync(EDITION_FILE, originalEditionContent, 'utf8');
  // Restore package.json verbatim: a personal build strips build.publish, and
  // a build that died mid-way must not leave the tree without it.
  try { fs.writeFileSync(path.join(ROOT, 'package.json'), originalPkgContent, 'utf8'); } catch {}
}
