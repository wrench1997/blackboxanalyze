'use strict';
/**
 * Read, list, search, or export Blackbox Analyze desktop conversation transcripts in plain
 * Markdown / JSON so both humans and external AI tools can inspect them offline.
 *
 * Usage:
 *   node desktop/read-conversations.cjs                # print latest conversation Markdown
 *   node desktop/read-conversations.cjs --list         # list all conversations & tasks
 *   node desktop/read-conversations.cjs --id <prefix>  # print a specific conversation/task
 *   node desktop/read-conversations.cjs --search <kw>  # filter by keyword in title or text
 *   node desktop/read-conversations.cjs --json         # emit JSON instead of Markdown
 *   node desktop/read-conversations.cjs --out <dir>    # copy readable archive to <dir>
 *   node desktop/read-conversations.cjs --sync         # force re-decrypt via Electron first
 */

const fs = require('node:fs');
const fsp = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const { spawnSync } = require('node:child_process');

function parseArgs(argv) {
  const opts = {
    list: false,
    latest: false,
    json: false,
    sync: false,
    id: '',
    search: '',
    out: '',
    userDataDir: '',
    help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--list' || a === '-l') opts.list = true;
    else if (a === '--latest') opts.latest = true;
    else if (a === '--json') opts.json = true;
    else if (a === '--sync' || a === '-s') opts.sync = true;
    else if (a === '--help' || a === '-h') opts.help = true;
    else if ((a === '--id' || a === '-i') && argv[i + 1]) opts.id = String(argv[++i]);
    else if (a.startsWith('--id=')) opts.id = a.slice(5);
    else if ((a === '--search' || a === '-q') && argv[i + 1]) opts.search = String(argv[++i]);
    else if (a.startsWith('--search=')) opts.search = a.slice(9);
    else if ((a === '--out' || a === '-o') && argv[i + 1]) opts.out = String(argv[++i]);
    else if (a.startsWith('--out=')) opts.out = a.slice(6);
    else if (a === '--user-data-dir' && argv[i + 1]) opts.userDataDir = String(argv[++i]);
    else if (a.startsWith('--user-data-dir=')) opts.userDataDir = a.slice(16);
  }
  return opts;
}

function candidateUserDataDirs() {
  const dirs = [];
  if (process.env.BBA_USER_DATA_DIR) dirs.push(path.resolve(process.env.BBA_USER_DATA_DIR));
  if (process.platform === 'win32') {
    const appData = process.env.APPDATA || path.join(os.homedir(), 'AppData', 'Roaming');
    dirs.push(path.join(appData, 'Blackbox Analyze'));
    dirs.push(path.join(appData, 'blackbox-analyze-desktop'));
  } else if (process.platform === 'darwin') {
    const base = path.join(os.homedir(), 'Library', 'Application Support');
    dirs.push(path.join(base, 'Blackbox Analyze'));
    dirs.push(path.join(base, 'blackbox-analyze-desktop'));
  } else {
    const cfg = process.env.XDG_CONFIG_HOME || path.join(os.homedir(), '.config');
    dirs.push(path.join(cfg, 'Blackbox Analyze'));
    dirs.push(path.join(cfg, 'blackbox-analyze-desktop'));
  }
  return Array.from(new Set(dirs));
}

function resolveUserDataDir(explicitDir) {
  if (explicitDir) return path.resolve(explicitDir);
  const candidates = candidateUserDataDirs();
  for (const dir of candidates) {
    if (
      fs.existsSync(path.join(dir, 'readable-transcripts', 'index.json')) ||
      fs.existsSync(path.join(dir, 'conversations-v1')) ||
      fs.existsSync(path.join(dir, 'task-chat-history'))
    ) {
      return dir;
    }
  }
  return candidates[0];
}

function newestEncryptedMtimeMs(userDataDir) {
  let newest = 0;
  for (const sub of ['conversations-v1', 'task-chat-history']) {
    const dir = path.join(userDataDir, sub);
    if (!fs.existsSync(dir)) continue;
    for (const name of fs.readdirSync(dir)) {
      if (!name.endsWith('.json')) continue;
      try {
        const st = fs.statSync(path.join(dir, name));
        if (st.mtimeMs > newest) newest = st.mtimeMs;
      } catch { /* ignore */ }
    }
  }
  return newest;
}

function needsSync(userDataDir) {
  const indexPath = path.join(userDataDir, 'readable-transcripts', 'index.json');
  const newestEncrypted = newestEncryptedMtimeMs(userDataDir);
  if (!fs.existsSync(indexPath)) return newestEncrypted > 0;
  try {
    const indexMtime = fs.statSync(indexPath).mtimeMs;
    return newestEncrypted > indexMtime + 500;
  } catch {
    return newestEncrypted > 0;
  }
}

function findElectronRunner() {
  const desktopDir = __dirname;
  const electronExe = process.platform === 'win32'
    ? path.join(desktopDir, 'node_modules', 'electron', 'dist', 'electron.exe')
    : path.join(desktopDir, 'node_modules', 'electron', 'dist', 'electron');
  if (fs.existsSync(electronExe)) {
    return { cmd: electronExe, baseArgs: [desktopDir], cwd: desktopDir };
  }
  const packagedExe = path.join(desktopDir, 'dist', 'win-unpacked', 'Blackbox Analyze.exe');
  if (fs.existsSync(packagedExe)) {
    return { cmd: packagedExe, baseArgs: [], cwd: desktopDir };
  }
  return null;
}

function runElectronSync(userDataDir) {
  const runner = findElectronRunner();
  if (!runner) {
    throw new Error('Electron executable not found for decrypt sync (tried desktop/node_modules/electron and desktop/dist/win-unpacked).');
  }
  const args = [
    ...runner.baseArgs,
    '--export-conversations',
    `--user-data-dir=${userDataDir}`,
  ];
  const res = spawnSync(runner.cmd, args, {
    cwd: runner.cwd,
    env: Object.assign({}, process.env, { BBA_USER_DATA_DIR: userDataDir }),
    encoding: 'utf8',
    timeout: 30000,
    windowsHide: true,
  });
  if (res.status !== 0) {
    throw new Error(`Electron sync failed (exit ${res.status}): ${(res.stderr || res.stdout || '').trim().slice(0, 300)}`);
  }
}

function loadIndex(userDataDir) {
  const indexPath = path.join(userDataDir, 'readable-transcripts', 'index.json');
  if (!fs.existsSync(indexPath)) return { items: [], count: 0 };
  return JSON.parse(fs.readFileSync(indexPath, 'utf8'));
}

async function copyReadableArchive(srcDir, dstDir) {
  await fsp.mkdir(dstDir, { recursive: true });
  await fsp.cp(srcDir, dstDir, { recursive: true, force: true });
}

function formatRowLine(item, idx) {
  const dt = item.updated_iso ? item.updated_iso.replace('T', ' ').slice(0, 19) : '-';
  return `${String(idx + 1).padStart(2, ' ')}. [${item.kind === 'task' ? 'task' : 'conv'}] ${item.id} | ${dt} | turns=${item.turns_count} steps=${item.steps_count} err=${item.failed_steps_count} | ${item.title}`;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    console.log([
      'Usage: node desktop/read-conversations.cjs [options]',
      '',
      '  --list             List all readable conversations & tasks',
      '  --latest           Print the most recent conversation (default)',
      '  --id <prefix>      Print matching conversation/task by full UUID or prefix',
      '  --search <text>    Filter by title or body text',
      '  --json             Output JSON instead of Markdown',
      '  --out <dir>        Export the full readable-transcripts folder to <dir>',
      '  --sync             Re-decrypt encrypted desktop stores via Electron before reading',
      '  --user-data-dir <dir>  Override Blackbox Analyze userData directory',
    ].join('\n'));
    return;
  }

  const userDataDir = resolveUserDataDir(opts.userDataDir);
  if (opts.sync || needsSync(userDataDir)) {
    runElectronSync(userDataDir);
  }

  const readableDir = path.join(userDataDir, 'readable-transcripts');
  const index = loadIndex(userDataDir);
  let items = Array.isArray(index.items) ? index.items : [];

  if (opts.out) {
    if (!fs.existsSync(readableDir)) {
      throw new Error(`No readable transcripts found under ${readableDir}`);
    }
    const targetDir = path.resolve(opts.out);
    await copyReadableArchive(readableDir, targetDir);
    console.log(JSON.stringify({ ok: true, exported_to: targetDir, count: items.length, latest: path.join(targetDir, 'LATEST.md') }, null, 2));
    return;
  }

  if (opts.search) {
    const q = opts.search.toLowerCase();
    items = items.filter((item) => {
      if (String(item.title || '').toLowerCase().includes(q)) return true;
      try {
        return fs.readFileSync(item.md_path, 'utf8').toLowerCase().includes(q);
      } catch {
        return false;
      }
    });
  }

  if (opts.list) {
    if (opts.json) {
      console.log(JSON.stringify({ dir: readableDir, count: items.length, items }, null, 2));
      return;
    }
    console.log(`Readable transcripts directory: ${readableDir} (${items.length} total)`);
    if (!items.length) {
      console.log('(no conversations found)');
      return;
    }
    items.forEach((it, idx) => console.log(formatRowLine(it, idx)));
    return;
  }

  let selected = null;
  if (opts.id) {
    const needle = opts.id.trim().toLowerCase();
    selected = items.find(it => it.id.toLowerCase() === needle || it.id.toLowerCase().startsWith(needle));
    if (!selected) {
      throw new Error(`No conversation/task found matching id/prefix: ${opts.id}`);
    }
  } else {
    selected = items[0] || null;
  }

  if (!selected) {
    console.log(`No conversations found in ${readableDir}`);
    return;
  }

  const targetFile = opts.json ? selected.json_path : selected.md_path;
  process.stdout.write(fs.readFileSync(targetFile, 'utf8'));
}

main().catch((err) => {
  console.error(String(err && err.message || err));
  process.exit(1);
});
