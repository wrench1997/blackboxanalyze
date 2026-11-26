'use strict';
// Remove dead-weight files from the vendored CLI tree.
// Deletes files only (never directories), and reports exactly what it touched.
const fs = require('node:fs');
const path = require('node:path');

const root = path.resolve(__dirname, 'node_modules');
const exts = new Set((process.argv[2] || '.map,.pdb').split(',').map(s => s.trim()).filter(Boolean));

let removed = 0;
let bytes = 0;
const failures = [];

function walk(dir) {
  let entries;
  try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch { return; }
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) { walk(full); continue; }
    if (!entry.isFile()) continue;
    if (!exts.has(path.extname(entry.name).toLowerCase())) continue;
    try {
      const size = fs.statSync(full).size;
      fs.unlinkSync(full);
      removed += 1;
      bytes += size;
    } catch (error) {
      failures.push(`${full}: ${error.code || error.message}`);
    }
  }
}

walk(root);
console.log(JSON.stringify({
  extensions: [...exts],
  removed,
  freedMB: Number((bytes / 1048576).toFixed(1)),
  failures: failures.slice(0, 10),
  failureCount: failures.length,
}, null, 2));
