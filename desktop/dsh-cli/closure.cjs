'use strict';
const fs = require('node:fs');
const path = require('node:path');
const NM = path.resolve(__dirname, 'node_modules');
const PROFILE = process.env.CLOSURE_PROFILE || path.join(process.env.USERPROFILE || '', '.dsh', 'profiles', 'bba-audit');
function readJson(f) { try { return JSON.parse(fs.readFileSync(f, 'utf8')); } catch { return null; } }
function pkgDir(n) { const p = path.join(NM, n); return fs.existsSync(path.join(p, 'package.json')) ? p : null; }
function roots() {
  const list = ['@deepseek-ai/dsh'];
  const pp = readJson(path.join(PROFILE, 'package.json'));
  const b = pp && pp.dsh && pp.dsh.profile && pp.dsh.profile.bundles;
  if (Array.isArray(b)) for (const x of b) if (typeof x === 'string') list.push(x);
  for (const dep of Object.keys((pp && pp.dependencies) || {})) if (dep.startsWith('dsh-plugin-')) list.push(dep);
  return [...new Set(list)];
}
function depsOf(pkg) {
  const out = new Set();
  for (const f of ['dependencies', 'optionalDependencies', 'peerDependencies'])
    for (const n of Object.keys((pkg && pkg[f]) || {})) out.add(n);
  return [...out];
}
const keep = new Set(), missing = new Set(), queue = [];
function enqueue(n) { if (n && !keep.has(n)) queue.push(n); }
for (const r of roots()) enqueue(r);
while (queue.length) {
  const n = queue.shift();
  if (keep.has(n)) continue;
  const dir = pkgDir(n);
  if (!dir) { missing.add(n); continue; }
  keep.add(n);
  for (const dep of depsOf(readJson(path.join(dir, 'package.json')))) enqueue(dep);
}
const present = [];
for (const e of fs.readdirSync(NM, { withFileTypes: true })) {
  if (!e.isDirectory() || e.name === '.bin') continue;
  if (e.name.startsWith('@')) {
    for (const s of fs.readdirSync(path.join(NM, e.name), { withFileTypes: true }))
      if (s.isDirectory()) present.push(e.name + '/' + s.name);
  } else present.push(e.name);
}
function sizeOf(n) {
  let t = 0; const st = [path.join(NM, n)];
  while (st.length) {
    const c = st.pop(); let es;
    try { es = fs.readdirSync(c, { withFileTypes: true }); } catch { continue; }
    for (const e of es) { const f = path.join(c, e.name); if (e.isDirectory()) st.push(f); else { try { t += fs.statSync(f).size; } catch {} } }
  }
  return t;
}
const prunable = present.filter(n => !keep.has(n)).map(n => ({ name: n, mb: sizeOf(n) / 1048576 })).sort((a, b) => b.mb - a.mb);
const keepMb = present.filter(n => keep.has(n)).reduce((s, n) => s + sizeOf(n), 0) / 1048576;
console.log(JSON.stringify({
  roots: roots(), keepCount: keep.size, keepMb: +keepMb.toFixed(1),
  pruneCount: prunable.length, pruneMb: +prunable.reduce((s, p) => s + p.mb, 0).toFixed(1),
  missing: [...missing],
  topPrunable: prunable.slice(0, 25).map(p => ({ name: p.name, mb: +p.mb.toFixed(2) })),
  prunableNames: prunable.map(p => p.name),
}, null, 2));