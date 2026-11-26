'use strict';
// Copy the vendored DSH CLI dependency tree into the packaged app.
//
// electron-builder's `extraResources` filter silently drops `node_modules` even
// when the filter is `**/*`: the tree is treated as a build artifact, not a
// resource, so every build shipped a kernel that died at boot with
// ERR_MODULE_NOT_FOUND on @deepseek-ai/dsh/lib/bin.js. Copying after the pack
// is the only place the exclusion does not apply.
//
// The tree is copied verbatim. Pruning it by dependency graph does not work --
// dsh-base declares the entire tree as dependencies, so a closure walk keeps all
// 585 packages -- and removing by guesswork breaks optional plugins at runtime
// (dropping @mixmark-io killed tool-web). Size is not worth that risk.
const fs = require('node:fs');
const path = require('node:path');

const SOURCE = path.resolve(__dirname, '..', 'dsh-cli', 'node_modules');
const RELATIVE = path.join('resources', 'dsh-cli', 'node_modules');

exports.default = async function afterPack(context) {
  const target = path.join(context.appOutDir, RELATIVE);
  if (!fs.existsSync(SOURCE)) throw new Error(`afterPack: missing source ${SOURCE}`);
  if (fs.existsSync(target)) return; // already carried by extraResources

  fs.cpSync(SOURCE, target, { recursive: true, dereference: true, force: true });

  // Prove the entry point the launcher imports actually landed, rather than
  // trusting that the copy completed.
  const entry = path.join(target, '@deepseek-ai', 'dsh', 'lib', 'bin.js');
  if (!fs.existsSync(entry)) throw new Error('afterPack: dsh entry point missing after copy');
  return;
};