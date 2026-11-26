'use strict';
const fs = require('node:fs');
const path = require('node:path');
const { inspectBindingPlugin } = require('./dsh-plugin-contract.cjs');

// Create a new profile; the user's source profile and its packages remain untouched.
function stageManagedProfile(profilesRoot, sourceName, pluginSource) {
  if (!path.isAbsolute(profilesRoot) || !path.isAbsolute(pluginSource) ||
      typeof sourceName !== 'string' || !/^[a-zA-Z0-9._-]+$/.test(sourceName) || sourceName === '.' || sourceName === '..')
    throw new Error('managed_profile_invalid');
  const base = path.join(profilesRoot, sourceName);
  const profile = fs.mkdtempSync(path.join(profilesRoot, 'bba-managed-'));
  for (const file of ['package.json', 'cordis.yml', 'cordis.patch.yml']) {
    const source = path.join(base, file);
    if (fs.existsSync(source)) fs.copyFileSync(source, path.join(profile, file), fs.constants.COPYFILE_EXCL);
    else if (file !== 'cordis.patch.yml') throw new Error('managed_profile_incomplete');
  }
  const modules = path.join(profile, 'node_modules');
  fs.mkdirSync(modules);
  const sourceModules = path.join(base, 'node_modules');
  if (fs.existsSync(sourceModules)) {
    for (const entry of fs.readdirSync(sourceModules, { withFileTypes: true })) {
      if (entry.name === 'dsh-plugin-bba-audit' || entry.name.startsWith('.')) continue;
      const source = fs.realpathSync(path.join(sourceModules, entry.name));
      if (fs.statSync(source).isDirectory()) fs.symlinkSync(source, path.join(modules, entry.name), 'junction');
    }
  }
  const plugin = path.join(modules, 'dsh-plugin-bba-audit');
  fs.mkdirSync(plugin);
  for (const file of ['package.json', 'index.js']) fs.copyFileSync(path.join(pluginSource, file), path.join(plugin, file), fs.constants.COPYFILE_EXCL);
  if (inspectBindingPlugin(profile).state !== 'reviewed') throw new Error('managed_plugin_unreviewed');
  return { profile: path.basename(profile), directory: profile };
}
module.exports = { stageManagedProfile };
