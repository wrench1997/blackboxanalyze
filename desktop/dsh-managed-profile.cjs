'use strict';
const fs = require('node:fs');
const path = require('node:path');
const { inspectBindingPlugin } = require('./dsh-plugin-contract.cjs');

function sameOptionalFile(a, b) {
  const hasA = fs.existsSync(a);
  const hasB = fs.existsSync(b);
  if (!hasA && !hasB) return true;
  if (hasA !== hasB) return false;
  return fs.readFileSync(a).equals(fs.readFileSync(b));
}

function modulesMatch(baseModules, targetModules) {
  if (!fs.existsSync(baseModules)) return true;
  if (!fs.existsSync(targetModules)) return false;
  for (const entry of fs.readdirSync(baseModules, { withFileTypes: true })) {
    if (entry.name === 'dsh-plugin-bba-audit' || entry.name.startsWith('.')) continue;
    const src = fs.realpathSync(path.join(baseModules, entry.name));
    if (!fs.statSync(src).isDirectory()) continue;
    if (!fs.existsSync(path.join(targetModules, entry.name))) return false;
  }
  return true;
}

function cleanupLegacyRandomProfiles(profilesRoot, activeName) {
  try {
    for (const entry of fs.readdirSync(profilesRoot, { withFileTypes: true })) {
      if (!entry.isDirectory() || entry.name === activeName) continue;
      if (!/^bba-managed-[A-Za-z0-9]{6}$/.test(entry.name)) continue;
      try {
        fs.rmSync(path.join(profilesRoot, entry.name), { recursive: true, force: true });
      } catch { /* in use or already gone */ }
    }
  } catch { /* best-effort housekeeping */ }
}

const DEFAULT_PROFILE_PACKAGE_JSON = JSON.stringify({
  name: 'dsh-profile-bba-audit',
  private: true,
  type: 'module',
  dsh: {
    profile: {
      bundles: [
        '@deepseek-ai/dsh-base',
        '@deepseek-ai/dsh-sdk-app',
      ],
    },
  },
}, null, 2) + '\n';

const DEFAULT_CORDIS_YML = '[]\n';

const DEFAULT_CORDIS_PATCH_YML = [
  '- insert:',
  '    - id: bba-audit',
  '      name: dsh-plugin-bba-audit',
  '    - id: approval-bridge',
  '      name: dsh-plugin-approval-bridge',
  '- id: system-prompt',
  '  name: "@deepseek-ai/dsh-system-prompt"',
  '  config:',
  '    personaPrefix: >-',
  '      You are a coding agent powered by the {{model}} model.',
  '',
  '      回答一律用中文。这是硬性要求，不是偏好。',
  '      载荷、代码、路径、哈希、函数名、行号、URL、版本号保持原样，不要翻译、不要改写。',
  '      不要截断——它们是可复现的证据，翻译后就不再是同一件事。',
  '      结论先写，证据后附。不确定就说不确定，不要用猜测填空。',
  '- id: llm-pi-ai',
  '  name: "@deepseek-ai/dsh-llm-pi-ai"',
  '  config:',
  '    providers:',
  '      bba-local:',
  '        displayName: bba-local',
  '        api: openai-completions',
  '        apiKeyEnv: BBA_LOCAL_API_KEY',
  '        baseURL: http://127.0.0.1:8861/v1',
  '        models:',
  '          - id: DeepSeek-V4-Flash-0731',
  '            name: DeepSeek-V4-Flash-0731',
  '            contextWindow: 131072',
  '            input:',
  '              - text',
  '',
].join('\n');

function resolveApprovalPluginSource(pluginSource, explicitSource) {
  const candidates = [
    explicitSource,
    path.resolve(pluginSource, '..', 'approval-bridge-plugin'),
    path.resolve(pluginSource, '..', 'dsh-plugin-approval-bridge'),
  ].filter(Boolean);
  for (const dir of candidates) {
    if (fs.existsSync(path.join(dir, 'package.json')) && fs.existsSync(path.join(dir, 'index.js'))) {
      return dir;
    }
  }
  return '';
}

// Reuse a deterministic staged profile per sourceName when intact and matching; rebuild otherwise.
function stageManagedProfile(profilesRoot, sourceName, pluginSource, options = {}) {
  if (!path.isAbsolute(profilesRoot) || !path.isAbsolute(pluginSource) ||
      typeof sourceName !== 'string' || !/^[a-zA-Z0-9._-]+$/.test(sourceName) || sourceName === '.' || sourceName === '..')
    throw new Error('managed_profile_invalid');
  fs.mkdirSync(profilesRoot, { recursive: true });
  const base = path.join(profilesRoot, sourceName);
  const hasBaseProfile = fs.existsSync(path.join(base, 'package.json')) && fs.existsSync(path.join(base, 'cordis.yml'));
  const approvalSource = resolveApprovalPluginSource(pluginSource, options.approvalPluginSource);
  const managedName = `bba-managed-${sourceName}`;
  const profile = path.join(profilesRoot, managedName);

  cleanupLegacyRandomProfiles(profilesRoot, managedName);

  const reusable = (() => {
    try {
      if (!fs.existsSync(profile)) return false;
      if (hasBaseProfile) {
        for (const file of ['package.json', 'cordis.yml', 'cordis.patch.yml']) {
          if (!sameOptionalFile(path.join(base, file), path.join(profile, file))) return false;
        }
        if (!modulesMatch(path.join(base, 'node_modules'), path.join(profile, 'node_modules'))) return false;
      } else {
        if (!fs.existsSync(path.join(profile, 'package.json')) || !fs.existsSync(path.join(profile, 'cordis.yml'))) {
          return false;
        }
      }
      const pluginDir = path.join(profile, 'node_modules', 'dsh-plugin-bba-audit');
      if (!sameOptionalFile(path.join(pluginSource, 'package.json'), path.join(pluginDir, 'package.json'))) return false;
      if (!sameOptionalFile(path.join(pluginSource, 'index.js'), path.join(pluginDir, 'index.js'))) return false;
      if (approvalSource) {
        const approvalDir = path.join(profile, 'node_modules', 'dsh-plugin-approval-bridge');
        if (!fs.existsSync(path.join(approvalDir, 'index.js'))) return false;
      }
      return inspectBindingPlugin(profile).state === 'reviewed';
    } catch {
      return false;
    }
  })();

  if (reusable) {
    return { profile: managedName, directory: profile };
  }

  try { fs.rmSync(profile, { recursive: true, force: true }); } catch { /* fall back below */ }
  const targetDir = fs.existsSync(profile) ? fs.mkdtempSync(path.join(profilesRoot, 'bba-managed-')) : profile;
  if (!fs.existsSync(targetDir)) fs.mkdirSync(targetDir, { recursive: true });

  if (hasBaseProfile) {
    for (const file of ['package.json', 'cordis.yml', 'cordis.patch.yml']) {
      const source = path.join(base, file);
      if (fs.existsSync(source)) fs.copyFileSync(source, path.join(targetDir, file), fs.constants.COPYFILE_EXCL);
      else if (file !== 'cordis.patch.yml') throw new Error('managed_profile_incomplete');
    }
  } else {
    fs.writeFileSync(path.join(targetDir, 'package.json'), DEFAULT_PROFILE_PACKAGE_JSON, 'utf8');
    fs.writeFileSync(path.join(targetDir, 'cordis.yml'), DEFAULT_CORDIS_YML, 'utf8');
    fs.writeFileSync(path.join(targetDir, 'cordis.patch.yml'), DEFAULT_CORDIS_PATCH_YML, 'utf8');
  }
  const modules = path.join(targetDir, 'node_modules');
  fs.mkdirSync(modules);
  const sourceModules = path.join(base, 'node_modules');
  if (fs.existsSync(sourceModules)) {
    for (const entry of fs.readdirSync(sourceModules, { withFileTypes: true })) {
      if (entry.name === 'dsh-plugin-bba-audit' || entry.name.startsWith('.')) continue;
      const source = fs.realpathSync(path.join(sourceModules, entry.name));
      if (fs.statSync(source).isDirectory()) fs.symlinkSync(source, path.join(modules, entry.name), 'junction');
    }
  }
  if (approvalSource && !fs.existsSync(path.join(modules, 'dsh-plugin-approval-bridge'))) {
    const approvalDir = path.join(modules, 'dsh-plugin-approval-bridge');
    fs.mkdirSync(approvalDir);
    for (const file of ['package.json', 'index.js']) {
      fs.copyFileSync(path.join(approvalSource, file), path.join(approvalDir, file), fs.constants.COPYFILE_EXCL);
    }
  }
  const plugin = path.join(modules, 'dsh-plugin-bba-audit');
  fs.mkdirSync(plugin);
  for (const file of ['package.json', 'index.js']) fs.copyFileSync(path.join(pluginSource, file), path.join(plugin, file), fs.constants.COPYFILE_EXCL);
  if (inspectBindingPlugin(targetDir).state !== 'reviewed') throw new Error('managed_plugin_unreviewed');
  return { profile: path.basename(targetDir), directory: targetDir };
}
module.exports = { stageManagedProfile };
