'use strict';
const fs = require('node:fs');
const path = require('node:path');

// Resolve only registered workspace IDs; renderer input is never a filesystem path.
function resolveWorkspace(id, workspaces, fallback) {
  if (id === undefined || id === null) return { id: null, path: fallback };
  if (typeof id !== 'string' || !id) throw new Error('workspace_id_invalid');
  const matches = workspaces.filter(item => item && item.id === id);
  if (matches.length !== 1) throw new Error('workspace_not_found_or_ambiguous');
  const folder = matches[0].path;
  if (typeof folder !== 'string' || !path.isAbsolute(folder)) throw new Error('workspace_path_invalid');
  try { if (!fs.statSync(folder).isDirectory()) throw new Error('not_directory'); }
  catch { throw new Error('workspace_directory_unavailable'); }
  return { id, path: folder };
}
module.exports = { resolveWorkspace };
