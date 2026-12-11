'use strict';
// Keep the managed-edition installer downloadable on the LAN.
//
// The control server (managed-control-server.cjs) only serves a fixed whitelist
// of UI files, so upgrade_url needs its own host. This is that host: read-only,
// one directory, bound to the LAN interface.
//
// Started at logon by a shortcut in the user's Startup folder (see
// install-autostart.ps1). It is a plain node process, not a Windows service,
// because registering a service needs administrator rights and the download
// endpoint does not need that much privilege.
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');

const ROOT = process.argv[2] || path.join(__dirname, '..', 'release');
const PORT = Number(process.argv[3] || 8920);
const HOST = process.argv[4] || '0.0.0.0';

const TYPES = {
  '.exe': 'application/vnd.microsoft.portable-executable',
  '.blockmap': 'application/octet-stream',
  '.yml': 'text/yaml',
  '.json': 'application/json',
};

const resolvedRoot = path.resolve(ROOT);

function listInstallers() {
  try {
    // The update feed needs all three: latest.yml is the manifest electron-updater
    // reads, the .exe is the payload, and the .blockmap drives differential download.
    return fs.readdirSync(resolvedRoot)
      .filter(f => /\.(exe|yml|blockmap)$/i.test(f))
      .sort();
  } catch {
    return [];
  }
}

const server = http.createServer((req, res) => {
  const urlPath = decodeURIComponent((req.url || '/').split('?')[0]);

  if (urlPath === '/' || urlPath === '/health') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ ok: true, service: 'bba-download', root: resolvedRoot, files: listInstallers() }));
    return;
  }

  // Resolve inside ROOT only: a traversal attempt must not escape the directory.
  const target = path.resolve(resolvedRoot, '.' + urlPath);
  if (target !== resolvedRoot && !target.startsWith(resolvedRoot + path.sep)) {
    res.writeHead(403); res.end('forbidden'); return;
  }

  fs.stat(target, (err, stat) => {
    if (err || !stat.isFile()) { res.writeHead(404); res.end('not found'); return; }
    res.writeHead(200, {
      'Content-Type': TYPES[path.extname(target).toLowerCase()] || 'application/octet-stream',
      'Content-Length': stat.size,
      'Content-Disposition': `attachment; filename="${path.basename(target)}"`,
    });
    if (req.method === 'HEAD') { res.end(); return; }
    fs.createReadStream(target).pipe(res);
  });
});

server.on('error', error => {
  // A second copy already bound the port: that is the normal case after a
  // restart, so exit quietly instead of logging a crash on every logon.
  if (error && error.code === 'EADDRINUSE') process.exit(0);
  console.error('bba-download failed:', error && error.message);
  process.exit(1);
});

server.listen(PORT, HOST, () => {
  console.log(`bba-download listening on http://${HOST}:${PORT} root=${resolvedRoot}`);
});
