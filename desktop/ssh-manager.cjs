'use strict';
/**
 * SSH Remote Login & Host Manager for Blackbox Analyze.
 *
 * - Parses ~/.ssh/config into structured host entries (read-only by default, optional append).
 * - Persists custom app-managed SSH hosts and active execution environment in userData/ssh-hosts.json.
 * - Tests SSH reachability non-interactively with `ssh -o BatchMode=yes -o ConnectTimeout=8`.
 * - Runs bounded remote commands or opens an interactive terminal session for password/2FA login.
 */
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const { spawn } = require('node:child_process');
const { randomUUID } = require('node:crypto');

function parseSshConfigText(text) {
  const hosts = [];
  const lines = String(text || '').replace(/\r\n?/g, '\n').split('\n');
  let current = null;

  const flush = () => {
    if (!current || !current.aliases.length) return;
    for (const alias of current.aliases) {
      if (!alias || /[*?!]/.test(alias)) continue;
      hosts.push({
        id: `ssh-config:${alias}`,
        alias,
        hostName: current.hostName || alias,
        user: current.user || '',
        port: current.port || 22,
        identityFile: current.identityFile || '',
        proxyJump: current.proxyJump || '',
        source: 'ssh-config',
      });
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.replace(/#.*$/, '').trim();
    if (!line) continue;
    const match = line.match(/^(\S+)\s*(?:=|\s+)\s*(.+)$/);
    if (!match) continue;
    const key = match[1].toLowerCase();
    const value = match[2].trim().replace(/^"(.*)"$/, '$1');
    if (key === 'host') {
      flush();
      current = {
        aliases: value.split(/\s+/).filter(Boolean),
        hostName: '',
        user: '',
        port: 22,
        identityFile: '',
        proxyJump: '',
      };
      continue;
    }
    if (!current) continue;
    if (key === 'hostname') current.hostName = value;
    else if (key === 'user') current.user = value;
    else if (key === 'port') {
      const p = Number.parseInt(value, 10);
      if (Number.isInteger(p) && p > 0 && p <= 65535) current.port = p;
    } else if (key === 'identityfile') current.identityFile = value;
    else if (key === 'proxyjump') current.proxyJump = value;
  }
  flush();
  return hosts;
}

function sanitizeHostAlias(value) {
  const clean = String(value || '').trim();
  if (!clean || !/^[A-Za-z0-9._@-]{1,120}$/.test(clean) || clean.startsWith('-')) {
    throw new Error('ssh_alias_invalid');
  }
  return clean;
}

function sanitizeHostName(value) {
  const clean = String(value || '').trim();
  if (!clean || !/^[A-Za-z0-9._:\[\]-]{1,253}$/.test(clean) || clean.startsWith('-')) {
    throw new Error('ssh_hostname_invalid');
  }
  return clean;
}

function sanitizeUser(value) {
  const clean = String(value || '').trim();
  if (!clean) return '';
  if (!/^[A-Za-z0-9._-]{1,64}$/.test(clean) || clean.startsWith('-')) {
    throw new Error('ssh_user_invalid');
  }
  return clean;
}

function sanitizePort(value) {
  if (value === undefined || value === null || value === '') return 22;
  const port = Number.parseInt(String(value), 10);
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('ssh_port_invalid');
  return port;
}

function buildSshArgs(host, { batchMode = true, connectTimeout = 8 } = {}) {
  const args = [];
  if (batchMode) args.push('-o', 'BatchMode=yes');
  args.push('-o', `ConnectTimeout=${connectTimeout}`);
  args.push('-o', 'StrictHostKeyChecking=accept-new');
  if (host.source === 'ssh-config') {
    args.push(host.alias);
    return args;
  }
  if (host.port && Number(host.port) !== 22) args.push('-p', String(host.port));
  if (host.identityFile) args.push('-i', host.identityFile);
  if (host.proxyJump) args.push('-J', host.proxyJump);
  const target = host.user ? `${host.user}@${host.hostName}` : host.hostName;
  args.push(target);
  return args;
}

function runSshCommand(args, remoteCommand, timeoutMs = 12000) {
  return new Promise(resolve => {
    const started = Date.now();
    const fullArgs = remoteCommand ? [...args, remoteCommand] : [...args];
    let stdout = '';
    let stderr = '';
    let settled = false;
    const done = payload => {
      if (settled) return;
      settled = true;
      resolve({ ...payload, latencyMs: Date.now() - started });
    };
    let child;
    try {
      child = spawn('ssh', fullArgs, { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    } catch (err) {
      return done({ ok: false, code: -1, stdout: '', stderr: String(err?.message || err) });
    }
    const timer = setTimeout(() => {
      try { child.kill(); } catch {}
      done({ ok: false, code: -1, stdout: stdout.slice(0, 4000), stderr: 'ssh_timeout' });
    }, timeoutMs);
    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stdout.on('data', chunk => { if (stdout.length < 16000) stdout += chunk; });
    child.stderr.on('data', chunk => { if (stderr.length < 8000) stderr += chunk; });
    child.on('error', err => {
      clearTimeout(timer);
      done({ ok: false, code: -1, stdout, stderr: String(err?.code || err?.message || 'ssh_spawn_error') });
    });
    child.on('exit', code => {
      clearTimeout(timer);
      done({ ok: code === 0, code: code ?? -1, stdout: stdout.trim(), stderr: stderr.trim() });
    });
  });
}

function createSshManager({ userDataDir, homeDir = os.homedir() }) {
  const storeFile = path.join(userDataDir, 'ssh-hosts.json');
  const sshConfigPath = path.join(homeDir, '.ssh', 'config');

  function readStore() {
    try {
      const raw = JSON.parse(fs.readFileSync(storeFile, 'utf8'));
      if (raw && typeof raw === 'object') {
        return {
          schema: 'bba-ssh-v1',
          customHosts: Array.isArray(raw.customHosts) ? raw.customHosts : [],
          activeEnv: raw.activeEnv && typeof raw.activeEnv === 'object'
            ? raw.activeEnv
            : { mode: 'local', alias: '', hostId: '', remoteDir: '' },
          lastStatusByHost: raw.lastStatusByHost && typeof raw.lastStatusByHost === 'object' ? raw.lastStatusByHost : {},
        };
      }
    } catch { /* fresh */ }
    return {
      schema: 'bba-ssh-v1',
      customHosts: [],
      activeEnv: { mode: 'local', alias: '', hostId: '', remoteDir: '' },
      lastStatusByHost: {},
    };
  }

  function writeStore(state) {
    fs.mkdirSync(userDataDir, { recursive: true });
    fs.writeFileSync(storeFile, JSON.stringify(state, null, 2), 'utf8');
  }

  function readConfigHosts() {
    if (!fs.existsSync(sshConfigPath)) return [];
    try {
      return parseSshConfigText(fs.readFileSync(sshConfigPath, 'utf8'));
    } catch {
      return [];
    }
  }

  function listHosts() {
    const store = readStore();
    const configHosts = readConfigHosts().map(h => ({
      ...h,
      lastStatus: store.lastStatusByHost[h.alias] || null,
    }));
    const customHosts = store.customHosts.map(h => ({
      ...h,
      source: 'custom',
      lastStatus: store.lastStatusByHost[h.alias] || null,
    }));
    return {
      configPath: sshConfigPath,
      configHosts,
      customHosts,
      activeEnv: store.activeEnv,
    };
  }

  function findHost(identifier) {
    const { configHosts, customHosts } = listHosts();
    const all = [...customHosts, ...configHosts];
    return all.find(h => h.id === identifier || h.alias === identifier) || null;
  }

  function saveHost(input) {
    const hostName = sanitizeHostName(input?.hostName || input?.host);
    const alias = sanitizeHostAlias(input?.alias || hostName);
    const user = sanitizeUser(input?.user || '');
    const port = sanitizePort(input?.port);
    const identityFile = String(input?.identityFile || '').trim().slice(0, 300);
    const proxyJump = String(input?.proxyJump || '').trim().slice(0, 120);
    const remoteDir = String(input?.remoteDir || '').trim().slice(0, 300);
    const record = {
      id: String(input?.id || '').trim() || `custom:${randomUUID().slice(0, 8)}`,
      alias,
      hostName,
      user,
      port,
      identityFile,
      proxyJump,
      remoteDir,
      source: 'custom',
      updatedAt: Date.now(),
    };
    const store = readStore();
    const idx = store.customHosts.findIndex(h => h.id === record.id || h.alias === record.alias);
    if (idx >= 0) store.customHosts[idx] = { ...store.customHosts[idx], ...record, id: store.customHosts[idx].id };
    else store.customHosts.push(record);
    writeStore(store);

    if (input?.appendToSshConfig === true) {
      const sshDir = path.dirname(sshConfigPath);
      fs.mkdirSync(sshDir, { recursive: true });
      const block = [
        '',
        `Host ${alias}`,
        `    HostName ${hostName}`,
        ...(user ? [`    User ${user}`] : []),
        ...(port !== 22 ? [`    Port ${port}`] : []),
        ...(identityFile ? [`    IdentityFile ${identityFile}`] : []),
        ...(proxyJump ? [`    ProxyJump ${proxyJump}`] : []),
        '    ServerAliveInterval 30',
        '',
      ].join('\n');
      fs.appendFileSync(sshConfigPath, block, 'utf8');
    }
    return record;
  }

  function deleteHost(id) {
    const store = readStore();
    const before = store.customHosts.length;
    const removed = store.customHosts.find(h => h.id === id || h.alias === id);
    store.customHosts = store.customHosts.filter(h => h.id !== id && h.alias !== id);
    if (removed && store.activeEnv?.mode === 'ssh' && (store.activeEnv.hostId === removed.id || store.activeEnv.alias === removed.alias)) {
      store.activeEnv = { mode: 'local', alias: '', hostId: '', remoteDir: '' };
    }
    writeStore(store);
    return { deleted: store.customHosts.length < before, id, activeEnv: store.activeEnv };
  }

  function selectEnvironment({ mode = 'local', alias = '', hostId = '', remoteDir = '' } = {}) {
    const store = readStore();
    if (mode !== 'ssh') {
      store.activeEnv = { mode: 'local', alias: '', hostId: '', remoteDir: '' };
      writeStore(store);
      return store.activeEnv;
    }
    const target = findHost(hostId || alias);
    if (!target) throw new Error('ssh_host_not_found');
    store.activeEnv = {
      mode: 'ssh',
      alias: target.alias,
      hostId: target.id,
      hostName: target.hostName,
      user: target.user || '',
      port: target.port || 22,
      remoteDir: String(remoteDir || target.remoteDir || '').trim().slice(0, 300),
    };
    writeStore(store);
    return store.activeEnv;
  }

  function getActiveEnvironment() {
    return readStore().activeEnv;
  }

  async function testConnection(input) {
    const host = (input?.hostId || input?.alias)
      ? findHost(input.hostId || input.alias)
      : {
          source: 'custom',
          alias: sanitizeHostAlias(input?.alias || input?.hostName || input?.host),
          hostName: sanitizeHostName(input?.hostName || input?.host),
          user: sanitizeUser(input?.user || ''),
          port: sanitizePort(input?.port),
          identityFile: String(input?.identityFile || '').trim(),
          proxyJump: String(input?.proxyJump || '').trim(),
        };
    if (!host) throw new Error('ssh_host_not_found');
    const args = buildSshArgs(host, { batchMode: true, connectTimeout: 8 });
    const res = await runSshCommand(args, 'echo __BBA_SSH_OK__ && uname -srm && pwd', 12000);
    const lines = res.stdout.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
    const ok = res.ok && lines.includes('__BBA_SSH_OK__');
    const idx = lines.indexOf('__BBA_SSH_OK__');
    const remoteOs = ok && lines[idx + 1] ? lines[idx + 1] : '';
    const remotePwd = ok && lines[idx + 2] ? lines[idx + 2] : '';
    const status = {
      ok,
      alias: host.alias,
      latencyMs: res.latencyMs,
      remoteOs,
      remotePwd,
      error: ok ? '' : (res.stderr || `exit_${res.code}`).slice(0, 260),
      checkedAt: Date.now(),
    };
    const store = readStore();
    store.lastStatusByHost[host.alias] = status;
    writeStore(store);
    return status;
  }

  async function execRemote({ hostId, alias, command }) {
    const host = findHost(hostId || alias);
    if (!host) throw new Error('ssh_host_not_found');
    const cmd = String(command || '').trim();
    if (!cmd || cmd.length > 2000) throw new Error('ssh_command_invalid');
    const args = buildSshArgs(host, { batchMode: true, connectTimeout: 8 });
    return runSshCommand(args, cmd, 20000);
  }

  function openInteractiveTerminal({ hostId, alias }) {
    const host = findHost(hostId || alias);
    if (!host) throw new Error('ssh_host_not_found');
    const args = buildSshArgs(host, { batchMode: false, connectTimeout: 10 });
    if (process.platform === 'win32') {
      const sshCmd = ['ssh', ...args].map(a => (/\s/.test(a) ? `"${a}"` : a)).join(' ');
      const child = spawn('cmd.exe', ['/c', 'start', `SSH - ${host.alias}`, 'powershell.exe', '-NoExit', '-Command', sshCmd], {
        detached: true,
        stdio: 'ignore',
        windowsHide: false,
      });
      child.unref();
      return { launched: true, alias: host.alias };
    }
    return { launched: false, error: 'unsupported_platform' };
  }

  return {
    listHosts,
    saveHost,
    deleteHost,
    selectEnvironment,
    getActiveEnvironment,
    testConnection,
    execRemote,
    openInteractiveTerminal,
    sshConfigPath,
  };
}

module.exports = {
  createSshManager,
  parseSshConfigText,
  buildSshArgs,
};
