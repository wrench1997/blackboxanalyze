'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { createHash, randomUUID } = require('node:crypto');

const VALID_EDITIONS = Object.freeze(['personal', 'managed', 'admin']);
const DEFAULT_CONTROL_SERVER_URL = 'http://127.0.0.1:8900';
const DEFAULT_ADMIN_PORT = 8900;

function normalizeEdition(value) {
  const raw = String(value || '').trim().toLowerCase();
  if (raw === 'personal' || raw === 'managed' || raw === 'admin') return raw;
  return null;
}

function validControlServerUrl(value) {
  if (typeof value !== 'string' || !value.trim() || value.length > 1024) return null;
  const trimmed = value.trim();
  const candidate = (!trimmed.includes('://') && !/^[a-z][a-z0-9+.-]*:/i.test(trimmed))
    ? `http://${trimmed}`
    : trimmed;
  let url;
  try {
    url = new URL(candidate);
  } catch {
    return null;
  }
  if (!['http:', 'https:'].includes(url.protocol)) return null;
  if (!url.hostname || url.username || url.password || url.search || url.hash) return null;
  return url.href.replace(/\/+$/, '');
}

function encryptPasswordWithSafeStorage(password, safeStorage) {
  if (typeof password !== 'string' || !password) return '';
  if (!safeStorage || typeof safeStorage.isEncryptionAvailable !== 'function' || !safeStorage.isEncryptionAvailable()) {
    return '';
  }
  try {
    return safeStorage.encryptString(password).toString('base64');
  } catch {
    return '';
  }
}

function decryptPasswordWithSafeStorage(encoded, safeStorage) {
  if (typeof encoded !== 'string' || !encoded.trim()) return '';
  if (!safeStorage || typeof safeStorage.isEncryptionAvailable !== 'function' || !safeStorage.isEncryptionAvailable()) {
    return '';
  }
  try {
    return safeStorage.decryptString(Buffer.from(encoded, 'base64'));
  } catch {
    return '';
  }
}

function readJsonSafe(filePath) {
  try {
    if (!filePath || !fs.existsSync(filePath)) return null;
    const raw = fs.readFileSync(filePath, 'utf8');
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

function writeJsonAtomic(filePath, data) {
  const dir = path.dirname(filePath);
  fs.mkdirSync(dir, { recursive: true });
  const temp = `${filePath}.${process.pid}.${Date.now()}.tmp`;
  fs.writeFileSync(temp, JSON.stringify(data, null, 2) + '\n', { encoding: 'utf8', mode: 0o600 });
  fs.renameSync(temp, filePath);
}

function editionFlagFromArgv(argv = process.argv) {
  const args = Array.isArray(argv) ? argv : [];
  if (args.includes('--admin-console') || args.includes('--admin')) return 'admin';
  for (let i = 0; i < args.length; i += 1) {
    const arg = String(args[i] || '');
    if (arg.startsWith('--edition=')) {
      const parsed = normalizeEdition(arg.slice('--edition='.length));
      if (parsed) return parsed;
    } else if (arg === '--edition' && args[i + 1]) {
      const parsed = normalizeEdition(args[i + 1]);
      if (parsed) return parsed;
    }
  }
  return null;
}

function controlServerFlagFromArgv(argv = process.argv) {
  const args = Array.isArray(argv) ? argv : [];
  for (let i = 0; i < args.length; i += 1) {
    const arg = String(args[i] || '');
    if (arg.startsWith('--control-server=')) {
      return validControlServerUrl(arg.slice('--control-server='.length));
    } else if (arg === '--control-server' && args[i + 1]) {
      return validControlServerUrl(args[i + 1]);
    }
  }
  return null;
}

function resolveEdition(options = {}) {
  const argv = options.argv || process.argv;
  const env = options.env || process.env;
  const rootDir = options.rootDir || __dirname;

  const editionMeta = readJsonSafe(path.join(rootDir, 'edition.json'));
  const fromFile = normalizeEdition(editionMeta?.edition);

  // In packaged builds, lock managed/admin editions to edition.json so CLI flags or env vars cannot downgrade to personal.
  if (options.isPackaged === true && (fromFile === 'managed' || fromFile === 'admin') && options.allowPackagedOverride !== true) {
    return fromFile;
  }

  const fromArgv = editionFlagFromArgv(argv);
  if (fromArgv) return fromArgv;

  const fromEnv = normalizeEdition(env.BBA_EDITION);
  if (fromEnv) return fromEnv;

  if (fromFile) return fromFile;

  return 'personal';
}

function findDistributedClientConfig(options = {}) {
  const candidates = [];
  if (options.userDataDir) {
    candidates.push(path.join(options.userDataDir, 'managed-client-config.json'));
  }
  if (typeof options.exePath === 'string' && options.exePath) {
    candidates.push(path.join(path.dirname(options.exePath), 'managed-client-config.json'));
  }
  if (typeof process.resourcesPath === 'string' && process.resourcesPath) {
    candidates.push(path.join(process.resourcesPath, 'managed-client-config.json'));
  }
  if (options.rootDir) {
    candidates.push(path.join(options.rootDir, 'managed-client-config.json'));
  }
  for (const file of candidates) {
    const data = readJsonSafe(file);
    if (data) return { file, data };
  }
  return null;
}

function loadManagedClientPreferences(options = {}) {
  const argv = options.argv || process.argv;
  const env = options.env || process.env;
  const rootDir = options.rootDir || __dirname;
  const userDataDir = options.userDataDir || null;

  const editionMeta = readJsonSafe(path.join(rootDir, 'edition.json')) || {};
  const userPrefFile = userDataDir ? path.join(userDataDir, 'managed-client-config.json') : null;
  const userPref = userPrefFile ? readJsonSafe(userPrefFile) : null;
  const distributed = findDistributedClientConfig({ ...options, userDataDir: null });

  const distributedLocked = Boolean(distributed?.data?.lockServerUrl);
  const distributedUrl = validControlServerUrl(distributed?.data?.controlServerUrl);
  const serverLocked = distributedLocked;

  const serverUrl = (distributedLocked && distributedUrl)
    ? (options.isPackaged === true
      ? distributedUrl
      : (controlServerFlagFromArgv(argv) || validControlServerUrl(env.BBA_CONTROL_SERVER_URL) || distributedUrl))
    : (
      controlServerFlagFromArgv(argv) ||
      validControlServerUrl(env.BBA_CONTROL_SERVER_URL) ||
      validControlServerUrl(userPref?.controlServerUrl) ||
      distributedUrl ||
      validControlServerUrl(editionMeta.controlServerUrl) ||
      DEFAULT_CONTROL_SERVER_URL
    );

  const safeStorage = options.safeStorage || null;
  const rememberPassword = typeof userPref?.rememberPassword === 'boolean'
    ? userPref.rememberPassword
    : (typeof userPref?.rememberUsername === 'boolean' ? userPref.rememberUsername : true);
  const rememberUsername = typeof userPref?.rememberUsername === 'boolean'
    ? userPref.rememberUsername
    : rememberPassword;

  const rememberedUsername = rememberUsername && typeof userPref?.rememberedUsername === 'string'
    ? userPref.rememberedUsername.trim().slice(0, 64)
    : '';
  const rememberedPassword = rememberPassword && typeof userPref?.rememberedPasswordEnc === 'string'
    ? decryptPasswordWithSafeStorage(userPref.rememberedPasswordEnc, safeStorage)
    : '';

  return {
    serverUrl,
    rememberUsername,
    rememberedUsername,
    rememberPassword,
    rememberedPassword,
    serverLocked,
  };
}

function saveManagedClientPreferences(userDataDir, patch = {}, options = {}) {
  if (!userDataDir) throw new Error('user_data_dir_required');
  const filePath = path.join(userDataDir, 'managed-client-config.json');
  const existing = readJsonSafe(filePath) || {};
  const next = { ...existing };
  const safeStorage = options.safeStorage || null;

  if (patch.controlServerUrl !== undefined) {
    const cleanUrl = validControlServerUrl(patch.controlServerUrl);
    if (!cleanUrl) throw new Error('invalid_control_server_url');
    next.controlServerUrl = cleanUrl;
  }
  if (patch.rememberUsername !== undefined) {
    next.rememberUsername = Boolean(patch.rememberUsername);
    if (!next.rememberUsername) {
      delete next.rememberedUsername;
      if (patch.rememberPassword === undefined) {
        next.rememberPassword = false;
        delete next.rememberedPasswordEnc;
      }
    }
  }
  if (patch.rememberedUsername !== undefined) {
    const name = String(patch.rememberedUsername || '').trim().slice(0, 64);
    if (name && (patch.rememberUsername !== false && next.rememberUsername !== false)) {
      next.rememberedUsername = name;
    } else if (!name) {
      delete next.rememberedUsername;
    }
  }
  if (patch.rememberPassword !== undefined) {
    next.rememberPassword = Boolean(patch.rememberPassword);
    if (!next.rememberPassword) {
      delete next.rememberedPasswordEnc;
    }
  }
  if (patch.rememberedPassword !== undefined) {
    const pwd = String(patch.rememberedPassword || '');
    if (pwd && patch.rememberPassword !== false && next.rememberPassword !== false) {
      const enc = encryptPasswordWithSafeStorage(pwd, safeStorage);
      if (enc) {
        next.rememberedPasswordEnc = enc;
        if (next.rememberPassword === undefined) next.rememberPassword = true;
      }
    } else if (!pwd) {
      delete next.rememberedPasswordEnc;
    }
  }
  next.updatedAt = new Date().toISOString();
  writeJsonAtomic(filePath, next);
  return next;
}

function loadAdminLoginPreferences(userDataDir, options = {}) {
  if (!userDataDir) {
    return { serverUrl: '', rememberPassword: true, rememberedUsername: '', rememberedPassword: '' };
  }
  const filePath = path.join(userDataDir, 'admin-login-prefs.json');
  const existing = readJsonSafe(filePath);
  const safeStorage = options.safeStorage || null;
  const serverUrl = validControlServerUrl(existing?.serverUrl) || '';
  const rememberPassword = existing && typeof existing.rememberPassword === 'boolean'
    ? existing.rememberPassword
    : true;
  const rememberedUsername = rememberPassword && typeof existing?.rememberedUsername === 'string'
    ? existing.rememberedUsername.trim().slice(0, 64)
    : '';
  const rememberedPassword = rememberPassword && typeof existing?.rememberedPasswordEnc === 'string'
    ? decryptPasswordWithSafeStorage(existing.rememberedPasswordEnc, safeStorage)
    : '';
  return { serverUrl, rememberPassword, rememberedUsername, rememberedPassword };
}

function saveAdminLoginPreferences(userDataDir, patch = {}, options = {}) {
  if (!userDataDir) throw new Error('user_data_dir_required');
  const filePath = path.join(userDataDir, 'admin-login-prefs.json');
  const existing = readJsonSafe(filePath) || {};
  const safeStorage = options.safeStorage || null;
  const remember = patch.remember !== undefined
    ? Boolean(patch.remember)
    : (typeof existing.rememberPassword === 'boolean' ? existing.rememberPassword : true);
  const next = {
    rememberPassword: remember,
    updatedAt: new Date().toISOString(),
  };
  if (patch.serverUrl !== undefined) {
    const cleaned = validControlServerUrl(patch.serverUrl);
    if (cleaned) next.serverUrl = cleaned;
  } else if (typeof existing.serverUrl === 'string') {
    const cleaned = validControlServerUrl(existing.serverUrl);
    if (cleaned) next.serverUrl = cleaned;
  }
  if (remember) {
    const username = String(patch.username ?? existing.rememberedUsername ?? '').trim().slice(0, 64);
    if (username) next.rememberedUsername = username;
    if (patch.password !== undefined) {
      const enc = encryptPasswordWithSafeStorage(String(patch.password || ''), safeStorage);
      if (enc) next.rememberedPasswordEnc = enc;
    } else if (typeof existing.rememberedPasswordEnc === 'string') {
      next.rememberedPasswordEnc = existing.rememberedPasswordEnc;
    }
  }
  writeJsonAtomic(filePath, next);
  return next;
}

function computeMachineFingerprint(netsOverride = null) {
  const macs = [];
  try {
    const nets = netsOverride || os.networkInterfaces();
    for (const [ifaceName, list] of Object.entries(nets || {})) {
      if (!Array.isArray(list)) continue;
      if (/(?:vethernet|wsl|hyper-v|docker|vmnet|vbox|virtual|meta|clash|mihomo|sing-box|tailscale|wireguard|zerotier|loopback|npcap|\btun\d*\b|\btap\d*\b|\butun\d*\b)/i.test(String(ifaceName))) {
        continue;
      }
      for (const info of list) {
        if (!info || info.internal) continue;
        const mac = String(info.mac || '').trim().toLowerCase();
        if (!mac || mac === '00:00:00:00:00:00') continue;
        if (!macs.includes(mac)) macs.push(mac);
      }
    }
  } catch { /* ignore interface probe errors */ }
  macs.sort();
  const material = [os.hostname(), os.platform(), os.arch(), macs.join(',')].join('|');
  return createHash('sha256').update(material).digest('hex').slice(0, 24);
}

function getDeviceIdentity(userDataDir) {
  const deviceName = String(os.hostname() || 'Windows-PC').slice(0, 80);
  const machineFingerprint = computeMachineFingerprint();
  if (!userDataDir) {
    return { deviceId: `ephemeral-${randomUUID()}`, deviceName, machineFingerprint };
  }
  const filePath = path.join(userDataDir, 'device-identity.json');
  const existing = readJsonSafe(filePath);
  if (existing && typeof existing.deviceId === 'string' && /^[a-z0-9-]{8,80}$/i.test(existing.deviceId)) {
    return { deviceId: existing.deviceId, deviceName, machineFingerprint };
  }
  const created = {
    deviceId: `dev-${randomUUID()}`,
    createdAt: new Date().toISOString(),
  };
  try {
    writeJsonAtomic(filePath, created);
  } catch { /* non-fatal if read-only dir */ }
  return { deviceId: created.deviceId, deviceName, machineFingerprint };
}

function loadAdminServerPreferences(userDataDir) {
  const defaults = { host: '0.0.0.0', port: DEFAULT_ADMIN_PORT };
  if (!userDataDir) return defaults;
  const filePath = path.join(userDataDir, 'admin-server-config.json');
  const existing = readJsonSafe(filePath);
  if (!existing) return defaults;
  const host = typeof existing.host === 'string' && existing.host.trim() ? existing.host.trim() : '0.0.0.0';
  const port = Number.isInteger(existing.port) && existing.port >= 1 && existing.port <= 65535
    ? existing.port
    : DEFAULT_ADMIN_PORT;
  return { host, port };
}

function saveAdminServerPreferences(userDataDir, patch = {}) {
  if (!userDataDir) throw new Error('user_data_dir_required');
  const filePath = path.join(userDataDir, 'admin-server-config.json');
  const current = loadAdminServerPreferences(userDataDir);
  const host = typeof patch.host === 'string' && patch.host.trim() ? patch.host.trim() : current.host;
  const portNum = Number(patch.port);
  const port = Number.isInteger(portNum) && portNum >= 1 && portNum <= 65535 ? portNum : current.port;
  const next = { host, port, updatedAt: new Date().toISOString() };
  writeJsonAtomic(filePath, next);
  return next;
}

function editionDisplayName(edition) {
  switch (normalizeEdition(edition)) {
    case 'managed': return '管理版';
    case 'admin': return '管理版控制端';
    default: return '个人版';
  }
}

module.exports = {
  VALID_EDITIONS,
  DEFAULT_CONTROL_SERVER_URL,
  DEFAULT_ADMIN_PORT,
  normalizeEdition,
  validControlServerUrl,
  resolveEdition,
  loadManagedClientPreferences,
  saveManagedClientPreferences,
  loadAdminLoginPreferences,
  saveAdminLoginPreferences,
  getDeviceIdentity,
  computeMachineFingerprint,
  loadAdminServerPreferences,
  saveAdminServerPreferences,
  editionDisplayName,
};
