'use strict';
// Copy the things electron-builder cannot carry into the packaged app.
//
// Three trees land here, and each is here for a different reason.
//
// 1. dsh-cli/node_modules
//    electron-builder's `extraResources` filter silently drops `node_modules` even when the
//    filter is `**/*`: the tree is treated as a build artifact, not a resource, so every build
//    shipped a kernel that died at boot with ERR_MODULE_NOT_FOUND on @deepseek-ai/dsh/lib/bin.js.
//    Copying after the pack is the only place the exclusion does not apply.
//
//    The tree is copied verbatim. Pruning it by dependency graph does not work -- dsh-base
//    declares the entire tree as dependencies, so a closure walk keeps all 585 packages -- and
//    removing by guesswork breaks optional plugins at runtime (dropping @mixmark-io killed
//    tool-web). Size is not worth that risk.
//
// 2. pentest-toolkit
//    ~490 MB of third-party binaries staged by tools/pentest-toolkit/fetch-toolkit.ps1. Not in
//    the repo, so not in `extraResources`. A missing toolkit is not a build failure: an app
//    without nmap still works, it just cannot scan ports with nmap.
//
// 3. pentest-intel
//    The vulnerability intelligence database, built from the seed JSON by
//    pentest/intel/build-intel-db.cjs. This one IS a build failure when missing, because an app
//    that ships without it answers "no known CVEs" for everything -- which reads as a clean bill
//    of health and is the worst possible failure mode for this data.
const fs = require('node:fs');
const path = require('node:path');

const SOURCE = path.resolve(__dirname, '..', 'dsh-cli', 'node_modules');
const RELATIVE = path.join('resources', 'dsh-cli', 'node_modules');

const TOOLKIT_SOURCE = path.resolve(__dirname, '..', '..', 'tools', 'pentest-toolkit', 'stage');
const TOOLKIT_RELATIVE = path.join('resources', 'pentest-toolkit');

const INTEL_SOURCE = path.resolve(__dirname, '..', '..', 'pentest', 'intel', 'vuln-intel.sqlite');
const INTEL_RELATIVE = path.join('resources', 'pentest-intel', 'vuln-intel.sqlite');

const HEAVY_WORDLISTS_SKIP = new Set([
  'passwords-rockyou.txt',
  'passwords-top1000000.txt',
  'usernames-top1m.txt',
]);

function copyToolkit(appOutDir) {
  if (!fs.existsSync(TOOLKIT_SOURCE)) {
    console.warn('[afterPack] no pentest toolkit staged; run tools/pentest-toolkit/fetch-toolkit.ps1 '
      + 'to include embedded python/wordlists in the installer');
    return { copied: false, reason: 'not_staged' };
  }
  const manifestPath = path.join(TOOLKIT_SOURCE, 'manifest.json');
  if (!fs.existsSync(manifestPath)) {
    throw new Error(`afterPack: toolkit staged at ${TOOLKIT_SOURCE} but manifest.json is missing`);
  }
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  if (manifest.schema !== 'bba-pentest-toolkit-v1') {
    throw new Error(`afterPack: toolkit manifest schema is ${manifest.schema}, expected bba-pentest-toolkit-v1`);
  }

  const target = path.join(appOutDir, TOOLKIT_RELATIVE);
  if (fs.existsSync(target)) fs.rmSync(target, { recursive: true, force: true });
  fs.mkdirSync(target, { recursive: true });

  const bundleHeavy = process.env.BBA_BUNDLE_HEAVY_TOOLKIT === '1';
  if (bundleHeavy) {
    fs.cpSync(TOOLKIT_SOURCE, target, { recursive: true, force: true });
    const missing = [];
    for (const tool of manifest.tools || []) {
      const entry = path.join(target, String(tool.entry).replace(/\//g, path.sep));
      if (!fs.existsSync(entry)) missing.push(`${tool.id} (${tool.entry})`);
    }
    if (missing.length) {
      throw new Error(`afterPack: toolkit copied but these entry points are missing: ${missing.join(', ')}`);
    }
    return { copied: true, mode: 'full', tools: (manifest.tools || []).length, bytes: manifest.total_bytes || 0 };
  }

  // Slim Docker-hybrid edition: keep embedded python (AST/CPG engine) and compact wordlists;
  // omit heavy/AV-flagged binaries (hashcat, john, nmap, hydra, sqlmap) & 150MB rockyou/top1M lists
  // since nmap/sqlmap/hydra execute seamlessly via the Docker probe container (bba-probe-worker).
  const srcPython = path.join(TOOLKIT_SOURCE, 'python');
  if (fs.existsSync(srcPython)) {
    fs.cpSync(srcPython, path.join(target, 'python'), { recursive: true, force: true });
  }
  const srcWordlists = path.join(TOOLKIT_SOURCE, 'wordlists');
  const dstWordlists = path.join(target, 'wordlists');
  const keptWordlists = [];
  if (fs.existsSync(srcWordlists)) {
    fs.mkdirSync(dstWordlists, { recursive: true });
    for (const ent of fs.readdirSync(srcWordlists, { withFileTypes: true })) {
      if (!ent.isFile()) continue;
      if (HEAVY_WORDLISTS_SKIP.has(ent.name.toLowerCase())) continue;
      fs.copyFileSync(path.join(srcWordlists, ent.name), path.join(dstWordlists, ent.name));
      keptWordlists.push(ent.name);
    }
  }

  const keptTools = (manifest.tools || []).filter(t => t && t.id === 'python');
  const slimManifest = {
    schema: 'bba-pentest-toolkit-v1',
    mode: 'docker_hybrid',
    generated_at: new Date().toISOString(),
    platform: manifest.platform || 'win32-x64',
    stage_root: manifest.stage_root || 'pentest-toolkit',
    docker_offloaded_tools: ['nmap', 'sqlmap', 'hydra', 'httpx', 'nuclei', 'trivy'],
    removed_tools: ['hashcat', 'john'],
    tools: keptTools,
    wordlists: (manifest.wordlists || []).filter(w => !HEAVY_WORDLISTS_SKIP.has(String(w?.name || '').toLowerCase())),
    copied_wordlists: keptWordlists,
  };
  fs.writeFileSync(path.join(target, 'manifest.json'), JSON.stringify(slimManifest, null, 2) + '\n', 'utf8');

  let copiedBytes = 0;
  const stack = [target];
  while (stack.length) {
    const dir = stack.pop();
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) stack.push(full);
      else if (ent.isFile()) copiedBytes += fs.statSync(full).size;
    }
  }
  for (const tool of keptTools) {
    const entry = path.join(target, String(tool.entry).replace(/\//g, path.sep));
    if (!fs.existsSync(entry)) {
      throw new Error(`afterPack: slim toolkit missing required entry point: ${tool.id} (${tool.entry})`);
    }
  }
  return { copied: true, mode: 'docker_hybrid', tools: keptTools.length, bytes: copiedBytes };
}

function copyIntel(appOutDir) {
  if (!fs.existsSync(INTEL_SOURCE)) {
    throw new Error(
      `afterPack: vulnerability intel database missing at ${INTEL_SOURCE}. `
      + 'Run: node pentest/intel/build-intel-db.cjs'
    );
  }
  const target = path.join(appOutDir, INTEL_RELATIVE);
  fs.mkdirSync(path.dirname(target), { recursive: true });
  fs.copyFileSync(INTEL_SOURCE, target);

  // Prove it opens and has the schema the app expects, rather than trusting the copy.
  const { DatabaseSync } = require('node:sqlite');
  const db = new DatabaseSync(target, { readOnly: true });
  try {
    const schema = db.prepare('SELECT value FROM meta WHERE key = ?').get('schema');
    if (!schema || schema.value !== 'bba-vuln-intel-db-v1') {
      throw new Error(`afterPack: intel database schema is ${schema && schema.value}, expected bba-vuln-intel-db-v1`);
    }
    const counts = {
      components: db.prepare('SELECT COUNT(*) AS n FROM components').get().n,
      vulns: db.prepare('SELECT COUNT(*) AS n FROM vulns').get().n,
      templates: db.prepare('SELECT COUNT(*) AS n FROM templates').get().n,
    };
    if (!counts.components || !counts.vulns || !counts.templates) {
      throw new Error(`afterPack: intel database is empty: ${JSON.stringify(counts)}`);
    }
    return Object.assign({ copied: true, bytes: fs.statSync(target).size }, counts);
  } finally {
    db.close();
  }
}

function pruneLongDevtoolsDocs(appOutDir) {
  // Chromium DevTools markdown help files inside dsh-experimental-inspector reach 192
  // relative characters, exceeding Windows MAX_PATH (260) inside NSIS CopyFiles.
  // Pruning only the static `descriptions/` docs keeps inspector JS modules intact.
  const docsDir = path.join(
    appOutDir, 'resources', 'dsh-cli', 'node_modules',
    '@deepseek-ai', 'dsh-experimental-inspector', 'lib', 'devtools',
    'models', 'issues_manager', 'descriptions',
  );
  if (!fs.existsSync(docsDir)) return { removed: false, count: 0 };
  let count = 0;
  for (const ent of fs.readdirSync(docsDir, { withFileTypes: true })) {
    if (ent.isFile()) count++;
  }
  fs.rmSync(docsDir, { recursive: true, force: true });
  return { removed: true, count };
}

function assertSafeRelativePaths(appOutDir, maxAllowed = 160) {
  let maxLen = 0;
  let maxRel = '';
  const stack = [appOutDir];
  while (stack.length) {
    const dir = stack.pop();
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      const rel = path.relative(appOutDir, full);
      if (rel.length > maxLen) {
        maxLen = rel.length;
        maxRel = rel;
      }
      if (ent.isDirectory()) stack.push(full);
    }
  }
  if (maxLen > maxAllowed) {
    throw new Error(`afterPack: relative path length ${maxLen} exceeds ${maxAllowed}: ${maxRel}`);
  }
  return { maxLen, maxRel };
}

exports.default = async function afterPack(context) {
  const target = path.join(context.appOutDir, RELATIVE);
  if (!fs.existsSync(SOURCE)) throw new Error(`afterPack: missing source ${SOURCE}`);
  if (!fs.existsSync(target)) {
    fs.cpSync(SOURCE, target, { recursive: true, dereference: true, force: true });

    // Prove the entry point the launcher imports actually landed, rather than
    // trusting that the copy completed.
    const entry = path.join(target, '@deepseek-ai', 'dsh', 'lib', 'bin.js');
    if (!fs.existsSync(entry)) throw new Error('afterPack: dsh entry point missing after copy');
  }

  const pruned = pruneLongDevtoolsDocs(context.appOutDir);
  if (pruned.removed) {
    console.log(`[afterPack] pruned ${pruned.count} long DevTools doc files for MAX_PATH safety`);
  }

  const intel = copyIntel(context.appOutDir);
  console.log(`[afterPack] vuln intel: ${intel.components} components, ${intel.vulns} CVEs, `
    + `${intel.templates} templates (${(intel.bytes / 1024).toFixed(0)} KB)`);

  const toolkit = copyToolkit(context.appOutDir);
  if (toolkit.copied) {
    console.log(`[afterPack] pentest toolkit: ${toolkit.tools} tools, `
      + `${(toolkit.bytes / 1048576).toFixed(1)} MB`);
  }

  const pathCheck = assertSafeRelativePaths(context.appOutDir, 160);
  console.log(`[afterPack] max relative path length: ${pathCheck.maxLen} chars`);
  return;
};

exports.copyIntel = copyIntel;
exports.copyToolkit = copyToolkit;
exports.pruneLongDevtoolsDocs = pruneLongDevtoolsDocs;
exports.assertSafeRelativePaths = assertSafeRelativePaths;
