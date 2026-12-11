'use strict';

const http = require('node:http');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const crypto = require('node:crypto');
const {
  compareSemver,
  normalizeScopeRules,
  normalizeProbeNodePolicy,
  selectProbeNode,
  formatFlywheelExport,
} = require('./managed-policy.cjs');

const DEFAULT_PERMISSIONS = Object.freeze({
  pentest: true,
  browser: true,
  ssh: true,
  export: true,
  custom_model: true,
});

const DEFAULT_POLICY = Object.freeze({
  announcement: '',
  heartbeatIntervalSec: 60,
  requireOnlineHeartbeat: true,
  requireDeviceApproval: false,
  minClientVersion: '',
  upgradeUrl: '',
  scopePolicy: {
    allowlist: [],
    denylist: [],
  },
  managedModel: {
    enabled: false,
    proxyMode: true,
    baseUrl: '',
    model: '',
    apiKey: '',
    cerebellumBaseUrl: '',
    cerebellumModel: '',
    cerebellumApiKey: '',
  },
  probeNode: {
    enabled: false,
    default_url: '',
    default_token: '',
    shared_oob_domain: '',
    allow_oob: false,
    allow_client_override: true,
    nodes: [],
  },
});

const MIME_TYPES = Object.freeze({
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
});

const AUTH_EVENTS = new Set([
  'login_success',
  'admin_login_success',
  'login_failed',
  'login_rate_limited',
  'admin_login_denied',
  'login_denied_disabled',
  'login_denied_expired',
  'login_denied_device_limit',
  'login_denied_device_pending',
  'login_denied_device_revoked',
  'login_denied_version',
  'logout',
  'password_changed',
  'token_refreshed',
]);

function classifyAuditCategory(event, explicitCategory = '') {
  if (explicitCategory === 'auth' || explicitCategory === 'admin' || explicitCategory === 'activity') {
    return explicitCategory;
  }
  const ev = String(event || '');
  if (ev.startsWith('client_')) return 'activity';
  if (AUTH_EVENTS.has(ev)) return 'auth';
  return 'admin';
}

function todayUtcDate() {
  return new Date().toISOString().slice(0, 10);
}

function normalizeUserUsage(rawUsage) {
  const today = todayUtcDate();
  const u = rawUsage && typeof rawUsage === 'object' ? rawUsage : {};
  const sameDay = u.todayDate === today;
  return {
    todayDate: today,
    todayRequests: sameDay ? Math.max(0, Number(u.todayRequests) || 0) : 0,
    todayTokens: sameDay ? Math.max(0, Number(u.todayTokens) || 0) : 0,
    totalRequests: Math.max(0, Number(u.totalRequests) || 0),
    totalTokens: Math.max(0, Number(u.totalTokens) || 0),
  };
}

function hashPassword(password, saltHex = null) {
  const salt = saltHex ? Buffer.from(saltHex, 'hex') : crypto.randomBytes(16);
  const derived = crypto.scryptSync(String(password), salt, 64);
  return `scrypt$${salt.toString('hex')}$${derived.toString('hex')}`;
}

function verifyPassword(password, storedHash) {
  if (typeof storedHash !== 'string') return false;
  const parts = storedHash.split('$');
  if (parts.length !== 3 || parts[0] !== 'scrypt') return false;
  try {
    const salt = Buffer.from(parts[1], 'hex');
    const expected = Buffer.from(parts[2], 'hex');
    const actual = crypto.scryptSync(String(password), salt, 64);
    if (actual.length !== expected.length) return false;
    return crypto.timingSafeEqual(actual, expected);
  } catch {
    return false;
  }
}

function generateStrongPassword(len = 12) {
  const chars = 'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789!@#$%';
  const bytes = crypto.randomBytes(len);
  let out = '';
  for (let i = 0; i < len; i += 1) {
    out += chars[bytes[i] % chars.length];
  }
  return out;
}

function b64urlEncode(input) {
  return Buffer.from(input).toString('base64url');
}

function b64urlDecode(input) {
  return Buffer.from(String(input || ''), 'base64url').toString('utf8');
}

function normalizePermissions(raw) {
  const src = raw && typeof raw === 'object' ? raw : {};
  return {
    pentest: src.pentest !== false,
    browser: src.browser !== false,
    ssh: src.ssh !== false,
    export: src.export !== false,
    custom_model: src.custom_model !== false,
  };
}

function maskKey(key) {
  if (!key) return '';
  const s = String(key);
  if (s.length <= 8) return '****';
  return `${s.slice(0, 4)}****${s.slice(-4)}`;
}

function sanitizeUser(user) {
  const usage = normalizeUserUsage(user.usage);
  return {
    id: user.id,
    username: user.username,
    display_name: user.displayName || user.username,
    role: user.role,
    enabled: Boolean(user.enabled),
    expires_at: user.expiresAt || null,
    max_devices: Number.isInteger(user.maxDevices) ? user.maxDevices : 1,
    daily_request_limit: Number.isInteger(user.dailyRequestLimit) ? user.dailyRequestLimit : 0,
    daily_token_limit: Number.isInteger(user.dailyTokenLimit) ? user.dailyTokenLimit : 0,
    usage: {
      today_date: usage.todayDate,
      today_requests: usage.todayRequests,
      today_tokens: usage.todayTokens,
      total_requests: usage.totalRequests,
      total_tokens: usage.totalTokens,
    },
    permissions: normalizePermissions(user.permissions),
    notes: String(user.notes || ''),
    must_change_password: Boolean(user.mustChangePassword),
    created_at: user.createdAt,
    updated_at: user.updatedAt,
    last_login_at: user.lastLoginAt || null,
  };
}

function sanitizeDevice(dev) {
  return {
    device_key: dev.deviceKey,
    device_id: dev.deviceId,
    user_id: dev.userId,
    username: dev.username,
    device_name: dev.deviceName,
    machine_fingerprint: dev.machineFingerprint || '',
    status: dev.status || 'approved',
    ip: dev.ip || '',
    app_version: dev.appVersion || '',
    first_seen_at: dev.firstSeenAt,
    last_seen_at: dev.lastSeenAt,
    approved_by: dev.approvedBy || null,
    approved_at: dev.approvedAt || null,
  };
}

function clampHeartbeatSec(raw) {
  const n = Number(raw);
  if (!Number.isFinite(n)) return 60;
  return Math.max(5, Math.min(3600, Math.round(n)));
}

function sanitizeClientPolicy(policy) {
  const p = policy || DEFAULT_POLICY;
  const m = p.managedModel || {};
  const hasManagedModel = Boolean(m.enabled && m.baseUrl && m.model);
  const proxyMode = m.proxyMode !== false;
  const sp = p.scopePolicy || {};
  return {
    announcement: String(p.announcement || ''),
    heartbeat_interval_sec: clampHeartbeatSec(p.heartbeatIntervalSec ?? 60),
    require_online_heartbeat: p.requireOnlineHeartbeat !== false,
    require_device_approval: Boolean(p.requireDeviceApproval),
    min_client_version: String(p.minClientVersion || ''),
    upgrade_url: String(p.upgradeUrl || ''),
    scope_policy: {
      allowlist: normalizeScopeRules(sp.allowlist),
      denylist: normalizeScopeRules(sp.denylist),
    },
    managed_model: hasManagedModel
      ? (proxyMode
        ? {
            enabled: true,
            proxy_mode: true,
            base_url: '/api/llm/v1',
            model: String(m.model),
            api_key: '',
            has_api_key: Boolean(m.apiKey),
            cerebellum_base_url: m.cerebellumBaseUrl ? '/api/llm/cerebellum/v1' : '',
            cerebellum_model: String(m.cerebellumModel || ''),
            cerebellum_api_key: '',
            has_cerebellum_api_key: Boolean(m.cerebellumApiKey),
          }
        : {
            enabled: true,
            proxy_mode: false,
            base_url: String(m.baseUrl),
            model: String(m.model),
            api_key: String(m.apiKey || ''),
            has_api_key: Boolean(m.apiKey),
            cerebellum_base_url: String(m.cerebellumBaseUrl || ''),
            cerebellum_model: String(m.cerebellumModel || ''),
            cerebellum_api_key: String(m.cerebellumApiKey || ''),
            has_cerebellum_api_key: Boolean(m.cerebellumApiKey),
          })
      : { enabled: false },
    probe_node: normalizeProbeNodePolicy(p.probeNode),
  };
}

function sanitizeAdminPolicy(policy) {
  const p = policy || DEFAULT_POLICY;
  const m = p.managedModel || {};
  const sp = p.scopePolicy || {};
  return {
    announcement: String(p.announcement || ''),
    heartbeat_interval_sec: clampHeartbeatSec(p.heartbeatIntervalSec ?? 60),
    require_online_heartbeat: p.requireOnlineHeartbeat !== false,
    require_device_approval: Boolean(p.requireDeviceApproval),
    min_client_version: String(p.minClientVersion || ''),
    upgrade_url: String(p.upgradeUrl || ''),
    scope_policy: {
      allowlist: normalizeScopeRules(sp.allowlist),
      denylist: normalizeScopeRules(sp.denylist),
    },
    managed_model: {
      enabled: Boolean(m.enabled),
      proxy_mode: m.proxyMode !== false,
      base_url: String(m.baseUrl || ''),
      model: String(m.model || ''),
      has_api_key: Boolean(m.apiKey),
      api_key_masked: maskKey(m.apiKey),
      cerebellum_base_url: String(m.cerebellumBaseUrl || ''),
      cerebellum_model: String(m.cerebellumModel || ''),
      has_cerebellum_api_key: Boolean(m.cerebellumApiKey),
      cerebellum_api_key_masked: maskKey(m.cerebellumApiKey),
    },
    probe_node: (() => {
      const pn = normalizeProbeNodePolicy(p.probeNode);
      return {
        enabled: pn.enabled,
        default_url: pn.default_url,
        has_default_token: Boolean(pn.default_token),
        default_token_masked: maskKey(pn.default_token),
        shared_oob_domain: pn.shared_oob_domain,
        allow_oob: pn.allow_oob,
        allow_client_override: pn.allow_client_override,
        nodes: pn.nodes.map(n => ({
          id: n.id,
          name: n.name,
          url: n.url,
          tags: n.tags,
          priority: n.priority,
          enabled: n.enabled,
          has_token: Boolean(n.token),
          token_masked: maskKey(n.token),
        })),
      };
    })(),
  };
}

function normalizePublicUrl(value) {
  if (typeof value !== 'string' || !value.trim() || value.length > 1024) return '';
  try {
    const u = new URL(value.trim());
    if ((u.protocol !== 'http:' && u.protocol !== 'https:') || u.username || u.password || u.search || u.hash) {
      return '';
    }
    return u.href.replace(/\/+$/, '');
  } catch {
    return '';
  }
}

function parseIpv4Octets(addr) {
  const parts = String(addr || '').trim().split('.');
  if (parts.length !== 4) return null;
  const nums = parts.map(p => (/^\d+$/.test(p) ? Number(p) : -1));
  if (nums.some(n => n < 0 || n > 255)) return null;
  return nums;
}

function isRfc1918Octets(o) {
  if (!o) return false;
  return (o[0] === 192 && o[1] === 168)
    || o[0] === 10
    || (o[0] === 172 && o[1] >= 16 && o[1] <= 31);
}

function isVirtualInterface(ifaceName, info) {
  const name = String(ifaceName || '');
  if (/(?:vethernet|wsl|hyper-v|docker|vmnet|vbox|virtual|meta|clash|mihomo|sing-box|tailscale|wireguard|zerotier|loopback|npcap|\btun\d*\b|\btap\d*\b|\butun\d*\b)/i.test(name)) {
    return true;
  }
  const mac = String(info?.mac || '').trim().toLowerCase();
  return !mac
    || mac === '00:00:00:00:00:00'
    || mac.startsWith('00:15:5d:')
    || mac.startsWith('00:50:56:')
    || mac.startsWith('00:0c:29:')
    || mac.startsWith('08:00:27:');
}

function getLanUrls(port, netsOverride = null) {
  const physical192 = [];
  const physical10 = [];
  const physical172 = [];
  const physicalOther = [];
  const virtualPrivate = [];
  try {
    const nets = netsOverride || os.networkInterfaces();
    for (const [ifaceName, list] of Object.entries(nets || {})) {
      if (!Array.isArray(list)) continue;
      for (const info of list) {
        if (!info || info.internal) continue;
        if (info.family !== 'IPv4' && info.family !== 4) continue;
        const o = parseIpv4Octets(info.address);
        if (!o) continue;
        if (o[0] === 127) continue;
        if (o[0] === 169 && o[1] === 254) continue;
        if (o[0] === 198 && (o[1] === 18 || o[1] === 19)) continue;
        const url = `http://${info.address}:${port}`;
        const virtual = isVirtualInterface(ifaceName, info);
        const rfc1918 = isRfc1918Octets(o);
        if (virtual) {
          if (rfc1918) virtualPrivate.push(url);
          continue;
        }
        if (o[0] === 192 && o[1] === 168) physical192.push(url);
        else if (o[0] === 10) physical10.push(url);
        else if (o[0] === 172 && o[1] >= 16 && o[1] <= 31) physical172.push(url);
        else physicalOther.push(url);
      }
    }
  } catch { /* ignore interface probe errors */ }
  return [...new Set([
    ...physical192,
    ...physical10,
    ...physical172,
    ...physicalOther,
    ...virtualPrivate,
    `http://127.0.0.1:${port}`,
  ])];
}

function isRunningInDocker() {
  try {
    return fs.existsSync('/.dockerenv');
  } catch {
    return false;
  }
}

function resolveRequestOrigin(req, trustProxy = false) {
  const rawHost = String(
    (trustProxy && req.headers['x-forwarded-host']) || req.headers.host || '',
  ).split(',')[0].trim();
  if (!rawHost || /[\s/\\@]/.test(rawHost)) return '';
  let proto = 'http';
  if (trustProxy && typeof req.headers['x-forwarded-proto'] === 'string') {
    const fwdProto = req.headers['x-forwarded-proto'].split(',')[0].trim().toLowerCase();
    if (fwdProto === 'http' || fwdProto === 'https') proto = fwdProto;
  }
  return normalizePublicUrl(`${proto}://${rawHost}`);
}

function isValidUsername(name) {
  return typeof name === 'string' && /^[a-zA-Z0-9._-]{2,48}$/.test(name.trim());
}

function isValidHttpUrl(value) {
  if (!value) return true;
  try {
    const u = new URL(String(value).trim());
    return (u.protocol === 'http:' || u.protocol === 'https:') && !u.username && !u.password;
  } catch {
    return false;
  }
}

function replaceFileAtomicSync(tempPath, targetPath) {
  for (let attempt = 0; attempt < 4; attempt += 1) {
    try {
      fs.renameSync(tempPath, targetPath);
      return;
    } catch (err) {
      if ((err?.code === 'EPERM' || err?.code === 'EBUSY') && attempt < 3) {
        // Brief sync pause before retry / copy fallback on Windows.
        const end = Date.now() + 15 * (attempt + 1);
        while (Date.now() < end) { /* wait */ }
        continue;
      }
      if (err?.code === 'EPERM' || err?.code === 'EBUSY') {
        fs.copyFileSync(tempPath, targetPath);
        try { fs.unlinkSync(tempPath); } catch {}
        return;
      }
      throw err;
    }
  }
}

class ManagedControlStore {
  constructor({ dataDir, initialAdminPassword, onEvent = null } = {}) {
    this.dataDir = dataDir ? path.resolve(dataDir) : path.resolve(process.cwd(), 'managed-control-data');
    this.storeFile = path.join(this.dataDir, 'control-store.json');
    this.initialAdminPassword = initialAdminPassword || process.env.BBA_ADMIN_PASSWORD || 'Admin@123456';
    this.onEvent = typeof onEvent === 'function' ? onEvent : null;
    this.rateLimits = new Map();
    this._saveTimer = null;
    this._rateLimitTimer = setInterval(() => this._pruneRateLimits(), 5 * 60 * 1000);
    if (typeof this._rateLimitTimer.unref === 'function') this._rateLimitTimer.unref();
    this.data = this._loadOrInit();
  }

  _emitEvent(eventName, target, payload) {
    if (!this.onEvent) return;
    try {
      this.onEvent(eventName, target, payload);
    } catch { /* ignore subscriber delivery errors */ }
  }

  _normalizePolicyObject(rawPolicy) {
    const src = rawPolicy && typeof rawPolicy === 'object' ? rawPolicy : {};
    const mm = src.managedModel && typeof src.managedModel === 'object' ? src.managedModel : {};
    const sp = src.scopePolicy && typeof src.scopePolicy === 'object' ? src.scopePolicy : {};
    return {
      ...DEFAULT_POLICY,
      ...src,
      heartbeatIntervalSec: clampHeartbeatSec(src.heartbeatIntervalSec ?? DEFAULT_POLICY.heartbeatIntervalSec),
      requireOnlineHeartbeat: src.requireOnlineHeartbeat !== false,
      requireDeviceApproval: Boolean(src.requireDeviceApproval),
      minClientVersion: String(src.minClientVersion || '').trim().slice(0, 40),
      upgradeUrl: normalizePublicUrl(src.upgradeUrl || ''),
      scopePolicy: {
        allowlist: normalizeScopeRules(sp.allowlist),
        denylist: normalizeScopeRules(sp.denylist),
      },
      managedModel: {
        ...DEFAULT_POLICY.managedModel,
        ...mm,
        proxyMode: mm.proxyMode !== false,
      },
      probeNode: normalizeProbeNodePolicy(src.probeNode || src.probe_node || DEFAULT_POLICY.probeNode),
    };
  }

  _loadOrInit() {
    fs.mkdirSync(this.dataDir, { recursive: true });
    let corruptBackupFile = '';
    if (fs.existsSync(this.storeFile)) {
      try {
        const parsed = JSON.parse(fs.readFileSync(this.storeFile, 'utf8'));
        if (parsed && typeof parsed === 'object' && Array.isArray(parsed.users)) {
          parsed.sessions = Array.isArray(parsed.sessions) ? parsed.sessions : [];
          parsed.devices = Array.isArray(parsed.devices) ? parsed.devices : [];
          parsed.tasks = Array.isArray(parsed.tasks) ? parsed.tasks : [];
          parsed.suppressions = Array.isArray(parsed.suppressions) ? parsed.suppressions : [];
          parsed.knowledge = Array.isArray(parsed.knowledge) ? parsed.knowledge : [];
          parsed.flywheel = Array.isArray(parsed.flywheel) ? parsed.flywheel : [];
          parsed.auditLogs = Array.isArray(parsed.auditLogs)
            ? parsed.auditLogs.map(l => ({ ...l, category: classifyAuditCategory(l.event, l.category) }))
            : [];
          parsed.users = parsed.users.map(u => ({
            ...u,
            dailyRequestLimit: Number.isInteger(u.dailyRequestLimit) ? u.dailyRequestLimit : 0,
            dailyTokenLimit: Number.isInteger(u.dailyTokenLimit) ? u.dailyTokenLimit : 0,
            usage: normalizeUserUsage(u.usage),
          }));
          parsed.policy = this._normalizePolicyObject(parsed.policy);
          if (!parsed.secretHex || parsed.secretHex.length < 32) {
            parsed.secretHex = crypto.randomBytes(32).toString('hex');
          }
          this._pruneExpiredSessions(parsed);
          return parsed;
        }
        throw new Error('invalid_store_schema');
      } catch (err) {
        corruptBackupFile = `control-store.corrupt.${Date.now()}.json`;
        const backupPath = path.join(this.dataDir, corruptBackupFile);
        try {
          replaceFileAtomicSync(this.storeFile, backupPath);
        } catch {
          try { fs.copyFileSync(this.storeFile, backupPath); } catch {}
        }
        console.error(`[bba-managed-control] store corrupt (${err?.message || 'parse_failed'}), backed up to ${corruptBackupFile}`);
      }
    }

    const now = new Date().toISOString();
    const initial = {
      schema: 'bba-managed-control-v1',
      secretHex: crypto.randomBytes(32).toString('hex'),
      users: [
        {
          id: `usr-${crypto.randomUUID()}`,
          username: 'admin',
          displayName: '系统管理员',
          role: 'admin',
          passwordHash: hashPassword(this.initialAdminPassword),
          enabled: true,
          expiresAt: null,
          maxDevices: 0,
          dailyRequestLimit: 0,
          dailyTokenLimit: 0,
          usage: normalizeUserUsage(null),
          permissions: { ...DEFAULT_PERMISSIONS },
          notes: '默认超级管理员账号',
          mustChangePassword: !process.env.BBA_ADMIN_PASSWORD,
          createdAt: now,
          updatedAt: now,
          lastLoginAt: null,
        },
      ],
      sessions: [],
      devices: [],
      tasks: [],
      suppressions: [],
      knowledge: [],
      flywheel: [],
      policy: this._normalizePolicyObject(DEFAULT_POLICY),
      auditLogs: [
        {
          id: `log-${crypto.randomUUID()}`,
          time: now,
          category: 'admin',
          event: corruptBackupFile ? 'store_corrupt_backed_up' : 'server_initialized',
          actor: 'system',
          username: 'admin',
          ip: '127.0.0.1',
          device: 'server',
          detail: corruptBackupFile
            ? `原数据文件损坏已自动备份为 ${corruptBackupFile} 并重新初始化`
            : '管理版控制端存储已初始化',
        },
      ],
    };
    this._save(initial);
    return initial;
  }

  _save(target = this.data) {
    if (target === this.data && this._saveTimer) {
      clearTimeout(this._saveTimer);
      this._saveTimer = null;
    }
    fs.mkdirSync(this.dataDir, { recursive: true });
    const temp = `${this.storeFile}.${process.pid}.${Date.now()}.${crypto.randomBytes(4).toString('hex')}.tmp`;
    fs.writeFileSync(temp, JSON.stringify(target, null, 2) + '\n', { encoding: 'utf8', mode: 0o600 });
    replaceFileAtomicSync(temp, this.storeFile);
  }

  _scheduleSave(delayMs = 30000) {
    if (this._saveTimer) return;
    this._saveTimer = setTimeout(() => {
      this._saveTimer = null;
      try {
        this._save();
      } catch (err) {
        console.error('[bba-managed-control] deferred save failed:', err?.message || err);
      }
    }, delayMs);
    if (typeof this._saveTimer.unref === 'function') this._saveTimer.unref();
  }

  flushPendingSave() {
    if (this._saveTimer) {
      clearTimeout(this._saveTimer);
      this._saveTimer = null;
      this._save();
    }
  }

  dispose() {
    if (this._rateLimitTimer) {
      clearInterval(this._rateLimitTimer);
      this._rateLimitTimer = null;
    }
    this.flushPendingSave();
  }

  _pruneExpiredSessions(data = this.data) {
    const now = Date.now();
    const before = data.sessions.length;
    data.sessions = data.sessions.filter(s => Date.parse(s.expiresAt) > now);
    return data.sessions.length !== before;
  }

  _pruneRateLimits() {
    const now = Date.now();
    for (const [k, rec] of this.rateLimits.entries()) {
      if (rec.lockedUntil && rec.lockedUntil > now) continue;
      if (now - rec.firstAttemptAt > 5 * 60 * 1000) {
        this.rateLimits.delete(k);
      }
    }
  }

  appendAudit(event, { actor = '', username = '', ip = '', device = '', detail = '', category = '' } = {}) {
    this.data.auditLogs.unshift({
      id: `log-${crypto.randomUUID()}`,
      time: new Date().toISOString(),
      category: classifyAuditCategory(event, category),
      event: String(event),
      actor: String(actor || '').slice(0, 64),
      username: String(username || '').slice(0, 64),
      ip: String(ip || '').slice(0, 64),
      device: String(device || '').slice(0, 120),
      detail: String(detail || '').slice(0, 400),
    });
    if (this.data.auditLogs.length > 10000) {
      this.data.auditLogs.length = 10000;
    }
  }

  signToken(payload) {
    const body = b64urlEncode(JSON.stringify(payload));
    const sig = crypto
      .createHmac('sha256', Buffer.from(this.data.secretHex, 'hex'))
      .update(`v1.${body}`)
      .digest('base64url');
    return `v1.${body}.${sig}`;
  }

  verifyToken(token) {
    if (typeof token !== 'string') return null;
    const parts = token.split('.');
    if (parts.length !== 3 || parts[0] !== 'v1') return null;
    try {
      const expectedSig = crypto
        .createHmac('sha256', Buffer.from(this.data.secretHex, 'hex'))
        .update(`v1.${parts[1]}`)
        .digest();
      const actualSig = Buffer.from(parts[2], 'base64url');
      if (expectedSig.length !== actualSig.length || !crypto.timingSafeEqual(expectedSig, actualSig)) {
        return null;
      }
      const payload = JSON.parse(b64urlDecode(parts[1]));
      if (!payload || typeof payload.jti !== 'string' || typeof payload.uid !== 'string') return null;
      return payload;
    } catch {
      return null;
    }
  }

  _checkLimitKey(key) {
    const now = Date.now();
    const rec = this.rateLimits.get(key);
    if (!rec) return { blocked: false };
    if (rec.lockedUntil && rec.lockedUntil > now) {
      return { blocked: true, retryAfterSec: Math.ceil((rec.lockedUntil - now) / 1000) };
    }
    if (now - rec.firstAttemptAt > 5 * 60 * 1000) {
      this.rateLimits.delete(key);
      return { blocked: false };
    }
    return { blocked: false };
  }

  checkRateLimit(ip, usernameLower = '') {
    const byIp = this._checkLimitKey(`ip|${ip}`);
    if (byIp.blocked) return byIp;
    if (usernameLower) {
      const byPair = this._checkLimitKey(`pair|${ip}|${usernameLower}`);
      if (byPair.blocked) return byPair;
    }
    return { blocked: false };
  }

  _bumpFailureKey(key, threshold, lockMs) {
    const now = Date.now();
    const rec = this.rateLimits.get(key);
    if (!rec || now - rec.firstAttemptAt > 5 * 60 * 1000) {
      this.rateLimits.set(key, { count: 1, firstAttemptAt: now, lockedUntil: 0 });
      return;
    }
    rec.count += 1;
    if (rec.count >= threshold) {
      rec.lockedUntil = now + lockMs;
    }
  }

  recordLoginFailure(ip, usernameLower = '') {
    if (this.rateLimits.size > 500) this._pruneRateLimits();
    this._bumpFailureKey(`ip|${ip}`, 20, 180 * 1000);
    if (usernameLower) {
      this._bumpFailureKey(`pair|${ip}|${usernameLower}`, 5, 60 * 1000);
    }
  }

  clearRateLimit(ip, usernameLower = '') {
    if (usernameLower) this.rateLimits.delete(`pair|${ip}|${usernameLower}`);
    this.rateLimits.delete(`ip|${ip}`);
  }

  _upsertDeviceOnLogin(user, { deviceId, deviceName, machineFingerprint, ip, appVersion }) {
    const deviceKey = `${user.id}:${deviceId}`;
    const now = new Date().toISOString();
    let dev = this.data.devices.find(d => d.deviceKey === deviceKey);

    if (dev && dev.status === 'revoked') {
      dev.lastSeenAt = now;
      dev.ip = String(ip || dev.ip || '');
      dev.appVersion = String(appVersion || dev.appVersion || '');
      return { allowed: false, code: 'device_revoked', device: dev };
    }

    const requireApproval = Boolean(this.data.policy.requireDeviceApproval) && user.role !== 'admin';
    if (requireApproval && (!dev || dev.status !== 'approved')) {
      if (!dev) {
        dev = {
          deviceKey,
          deviceId,
          userId: user.id,
          username: user.username,
          deviceName,
          machineFingerprint: String(machineFingerprint || '').slice(0, 64),
          status: 'pending',
          ip: String(ip || ''),
          appVersion: String(appVersion || ''),
          firstSeenAt: now,
          lastSeenAt: now,
          approvedBy: null,
          approvedAt: null,
        };
        this.data.devices.push(dev);
      } else {
        dev.status = 'pending';
        dev.deviceName = deviceName;
        dev.machineFingerprint = String(machineFingerprint || dev.machineFingerprint || '').slice(0, 64);
        dev.ip = String(ip || '');
        dev.appVersion = String(appVersion || '');
        dev.lastSeenAt = now;
      }
      return { allowed: false, code: 'device_pending_approval', device: dev };
    }

    if (!dev) {
      dev = {
        deviceKey,
        deviceId,
        userId: user.id,
        username: user.username,
        deviceName,
        machineFingerprint: String(machineFingerprint || '').slice(0, 64),
        status: 'approved',
        ip: String(ip || ''),
        appVersion: String(appVersion || ''),
        firstSeenAt: now,
        lastSeenAt: now,
        approvedBy: 'auto',
        approvedAt: now,
      };
      this.data.devices.push(dev);
    } else {
      dev.deviceName = deviceName;
      if (machineFingerprint) dev.machineFingerprint = String(machineFingerprint).slice(0, 64);
      dev.ip = String(ip || '');
      dev.appVersion = String(appVersion || '');
      dev.lastSeenAt = now;
    }
    return { allowed: true, device: dev };
  }

  login({
    username,
    password,
    deviceId = '',
    deviceName = '',
    machineFingerprint = '',
    ip = '',
    appVersion = '',
    scope = 'client',
  }) {
    const cleanUser = String(username || '').trim();
    const userLower = cleanUser.toLowerCase();
    const limit = this.checkRateLimit(ip, userLower);
    if (limit.blocked) {
      this.appendAudit('login_rate_limited', {
        actor: cleanUser,
        username: cleanUser,
        ip,
        device: deviceName || deviceId,
        detail: `登录失败次数过多，锁定 ${limit.retryAfterSec} 秒`,
      });
      this._save();
      return { ok: false, status: 429, code: 'login_rate_limited', message: `失败次数过多，请 ${limit.retryAfterSec} 秒后重试。` };
    }

    const user = this.data.users.find(u => u.username.toLowerCase() === userLower);
    if (!user || !verifyPassword(password, user.passwordHash)) {
      this.recordLoginFailure(ip, userLower);
      this.appendAudit('login_failed', {
        actor: cleanUser || 'unknown',
        username: cleanUser,
        ip,
        device: deviceName || deviceId,
        detail: '账号或密码错误',
      });
      this._save();
      return { ok: false, status: 401, code: 'invalid_credentials', message: '账号或密码错误' };
    }

    if (scope === 'admin' && user.role !== 'admin') {
      this.appendAudit('admin_login_denied', {
        actor: user.username,
        username: user.username,
        ip,
        device: deviceName || deviceId,
        detail: '普通账号尝试登录管理控制端被拒绝',
      });
      this._save();
      return { ok: false, status: 403, code: 'admin_only', message: '该账号不是管理员账号' };
    }

    if (!user.enabled) {
      this.appendAudit('login_denied_disabled', {
        actor: user.username,
        username: user.username,
        ip,
        device: deviceName || deviceId,
        detail: '账号已被停用',
      });
      this._save();
      return { ok: false, status: 403, code: 'account_disabled', message: '账号已被管理员停用' };
    }

    if (user.expiresAt && Date.parse(user.expiresAt) <= Date.now()) {
      this.appendAudit('login_denied_expired', {
        actor: user.username,
        username: user.username,
        ip,
        device: deviceName || deviceId,
        detail: `账号已于 ${user.expiresAt} 过期`,
      });
      this._save();
      return { ok: false, status: 403, code: 'account_expired', message: '账号已超过有效期' };
    }

    const cleanAppVersion = String(appVersion || '').trim();
    const minVer = String(this.data.policy.minClientVersion || '').trim();
    if (scope !== 'admin' && minVer && cleanAppVersion) {
      const cmp = compareSemver(cleanAppVersion, minVer);
      if (cmp !== null && cmp < 0) {
        this.appendAudit('login_denied_version', {
          actor: user.username,
          username: user.username,
          ip,
          device: deviceName || deviceId,
          detail: `客户端版本 (${cleanAppVersion}) 低于要求 (${minVer})`,
        });
        this._save();
        return {
          ok: false,
          status: 426,
          code: 'client_version_outdated',
          message: `当前客户端版本 (${cleanAppVersion}) 过低，需升级至 ${minVer} 或更高版本。`,
          min_version: minVer,
          upgrade_url: String(this.data.policy.upgradeUrl || ''),
        };
      }
    }

    this._pruneExpiredSessions();
    const cleanDeviceId = String(deviceId || '').trim() || `dev-${crypto.randomUUID()}`;
    const cleanDeviceName = String(deviceName || '').trim() || 'Desktop';

    if (scope === 'client' && user.role !== 'admin') {
      const devCheck = this._upsertDeviceOnLogin(user, {
        deviceId: cleanDeviceId,
        deviceName: cleanDeviceName,
        machineFingerprint,
        ip,
        appVersion: cleanAppVersion,
      });
      if (!devCheck.allowed) {
        if (devCheck.code === 'device_revoked') {
          this.appendAudit('login_denied_device_revoked', {
            actor: user.username,
            username: user.username,
            ip,
            device: `${cleanDeviceName} (${cleanDeviceId.slice(0, 12)})`,
            detail: '设备已被管理员拉黑禁用',
          });
          this._save();
          return { ok: false, status: 403, code: 'device_revoked', message: '当前终端设备已被管理员拉黑禁用，请联系管理员处理。' };
        }
        this.appendAudit('login_denied_device_pending', {
          actor: user.username,
          username: user.username,
          ip,
          device: `${cleanDeviceName} (${cleanDeviceId.slice(0, 12)})`,
          detail: '新终端等待管理员审批',
        });
        this._save();
        return { ok: false, status: 403, code: 'device_pending_approval', message: '新终端设备已登记，请等待管理员在控制端审批通过后再登录。' };
      }

      const maxDev = Number.isInteger(user.maxDevices) ? user.maxDevices : 1;
      const existingSameDevice = this.data.sessions.filter(
        s => s.userId === user.id && s.scope === 'client' && s.deviceId === cleanDeviceId,
      );
      if (existingSameDevice.length) {
        const dropIds = new Set(existingSameDevice.map(s => s.tokenId));
        this.data.sessions = this.data.sessions.filter(s => !dropIds.has(s.tokenId));
      }
      if (maxDev > 0) {
        const activeCount = this.data.sessions.filter(s => s.userId === user.id && s.scope === 'client').length;
        if (activeCount >= maxDev) {
          this.appendAudit('login_denied_device_limit', {
            actor: user.username,
            username: user.username,
            ip,
            device: cleanDeviceName,
            detail: `超出最大并发设备数 (${maxDev})`,
          });
          this._save();
          return { ok: false, status: 403, code: 'device_limit_reached', message: `同时在线设备数已达上限 (${maxDev})` };
        }
      }
    }

    this.clearRateLimit(ip, userLower);
    const nowMs = Date.now();
    const ttlMs = scope === 'admin' ? 12 * 3600 * 1000 : 24 * 3600 * 1000;
    const expiresAt = new Date(nowMs + ttlMs).toISOString();
    const tokenId = `tok-${crypto.randomUUID()}`;

    const session = {
      tokenId,
      userId: user.id,
      username: user.username,
      displayName: user.displayName || user.username,
      role: user.role,
      scope: scope === 'admin' ? 'admin' : 'client',
      deviceId: cleanDeviceId,
      deviceName: cleanDeviceName,
      ip: String(ip || ''),
      appVersion: cleanAppVersion,
      createdAt: new Date(nowMs).toISOString(),
      lastHeartbeatAt: new Date(nowMs).toISOString(),
      expiresAt,
    };
    this.data.sessions.push(session);
    user.lastLoginAt = session.createdAt;
    this.appendAudit(scope === 'admin' ? 'admin_login_success' : 'login_success', {
      actor: user.username,
      username: user.username,
      ip,
      device: `${cleanDeviceName} (${cleanDeviceId.slice(0, 12)})`,
      detail: scope === 'admin' ? '管理员登录控制端' : '管理版客户端登录成功',
    });
    this._save();

    const token = this.signToken({
      jti: tokenId,
      uid: user.id,
      role: user.role,
      scope: session.scope,
      iat: Math.floor(nowMs / 1000),
      exp: Math.floor((nowMs + ttlMs) / 1000),
    });

    return {
      ok: true,
      token,
      expires_at: expiresAt,
      user: sanitizeUser(user),
      permissions: normalizePermissions(user.permissions),
      policy: sanitizeClientPolicy(this.data.policy),
    };
  }

  authenticateBearer(authHeader, { requiredScope = null, requiredRole = null } = {}) {
    const raw = String(authHeader || '');
    const m = /^Bearer\s+(.+)$/i.exec(raw.trim());
    if (!m) return { ok: false, status: 401, code: 'auth_required', message: '缺少认证令牌' };

    const claims = this.verifyToken(m[1].trim());
    if (!claims) return { ok: false, status: 401, code: 'session_revoked', message: '登录令牌无效' };

    const session = this.data.sessions.find(s => s.tokenId === claims.jti);
    if (!session) {
      return { ok: false, status: 401, code: 'session_revoked', message: '会话已被强制下线或已退出' };
    }
    const sessExpMs = Date.parse(session.expiresAt);
    if (!Number.isFinite(sessExpMs) || sessExpMs <= Date.now()) {
      this.data.sessions = this.data.sessions.filter(s => s.tokenId !== session.tokenId);
      this._save();
      return { ok: false, status: 401, code: 'session_expired', message: '会话已过期' };
    }
    if (claims.exp && claims.exp * 1000 <= Date.now() && sessExpMs <= Date.now()) {
      return { ok: false, status: 401, code: 'session_expired', message: '登录已过期' };
    }

    const user = this.data.users.find(u => u.id === session.userId);
    if (!user) {
      return { ok: false, status: 401, code: 'session_revoked', message: '账号不存在' };
    }
    if (!user.enabled) {
      return { ok: false, status: 403, code: 'account_disabled', message: '账号已被管理员停用' };
    }
    if (user.expiresAt && Date.parse(user.expiresAt) <= Date.now()) {
      return { ok: false, status: 403, code: 'account_expired', message: '账号已过期' };
    }
    if (requiredScope && session.scope !== requiredScope) {
      return { ok: false, status: 403, code: 'permission_denied', message: '令牌作用域不匹配' };
    }
    if (requiredRole && user.role !== requiredRole) {
      return { ok: false, status: 403, code: 'admin_only', message: '需要管理员权限' };
    }
    return { ok: true, user, session };
  }

  _maybeRefreshSessionToken(auth) {
    const remainingMs = Date.parse(auth.session.expiresAt) - Date.now();
    const thresholdMs = 6 * 3600 * 1000;
    if (remainingMs > thresholdMs) return null;
    const nowMs = Date.now();
    const ttlMs = auth.session.scope === 'admin' ? 12 * 3600 * 1000 : 24 * 3600 * 1000;
    const newExpiresAt = new Date(nowMs + ttlMs).toISOString();
    auth.session.expiresAt = newExpiresAt;
    const refreshedToken = this.signToken({
      jti: auth.session.tokenId,
      uid: auth.user.id,
      role: auth.user.role,
      scope: auth.session.scope,
      iat: Math.floor(nowMs / 1000),
      exp: Math.floor((nowMs + ttlMs) / 1000),
    });
    return { token: refreshedToken, expires_at: newExpiresAt };
  }

  heartbeat(authHeader, { ip = '', deviceId = '' } = {}) {
    const auth = this.authenticateBearer(authHeader);
    if (!auth.ok) return auth;
    auth.session.lastHeartbeatAt = new Date().toISOString();
    if (ip) auth.session.ip = String(ip);
    if (deviceId && !auth.session.deviceId) auth.session.deviceId = String(deviceId);
    const refreshed = this._maybeRefreshSessionToken(auth);
    this._scheduleSave();
    return {
      ok: true,
      user: sanitizeUser(auth.user),
      permissions: normalizePermissions(auth.user.permissions),
      policy: sanitizeClientPolicy(this.data.policy),
      server_time: new Date().toISOString(),
      expires_at: auth.session.expiresAt,
      ...(refreshed ? { refreshed_token: refreshed.token } : {}),
    };
  }

  refreshToken(authHeader, { ip = '' } = {}) {
    const auth = this.authenticateBearer(authHeader);
    if (!auth.ok) return auth;
    const nowMs = Date.now();
    const ttlMs = auth.session.scope === 'admin' ? 12 * 3600 * 1000 : 24 * 3600 * 1000;
    const newExpiresAt = new Date(nowMs + ttlMs).toISOString();
    auth.session.expiresAt = newExpiresAt;
    auth.session.lastHeartbeatAt = new Date(nowMs).toISOString();
    if (ip) auth.session.ip = String(ip);
    const token = this.signToken({
      jti: auth.session.tokenId,
      uid: auth.user.id,
      role: auth.user.role,
      scope: auth.session.scope,
      iat: Math.floor(nowMs / 1000),
      exp: Math.floor((nowMs + ttlMs) / 1000),
    });
    this.appendAudit('token_refreshed', {
      actor: auth.user.username,
      username: auth.user.username,
      ip,
      device: auth.session.deviceName,
      detail: '会话凭证已滑动续期',
    });
    this._scheduleSave();
    return { ok: true, token, expires_at: newExpiresAt };
  }

  logout(authHeader, { ip = '' } = {}) {
    const raw = String(authHeader || '');
    const m = /^Bearer\s+(.+)$/i.exec(raw.trim());
    if (!m) return { ok: true };
    const claims = this.verifyToken(m[1].trim());
    if (!claims) return { ok: true };
    const existing = this.data.sessions.find(s => s.tokenId === claims.jti);
    if (existing) {
      this.data.sessions = this.data.sessions.filter(s => s.tokenId !== claims.jti);
      this.appendAudit('logout', {
        actor: existing.username,
        username: existing.username,
        ip,
        device: existing.deviceName,
        detail: '主动退出登录',
      });
      this._save();
    }
    return { ok: true };
  }

  createUser(actor, payload = {}, ip = '', { skipSave = false } = {}) {
    const username = String(payload.username || '').trim();
    if (!isValidUsername(username)) {
      return { ok: false, status: 400, code: 'invalid_username', message: '账号格式无效：仅支持 2-48 位字母、数字、点、下划线或短横线。' };
    }
    if (this.data.users.some(u => u.username.toLowerCase() === username.toLowerCase())) {
      return { ok: false, status: 409, code: 'username_exists', message: '该账号已存在，请换一个账号名。' };
    }
    const password = String(payload.password || '');
    if (password.length < 6 || password.length > 128) {
      return { ok: false, status: 400, code: 'invalid_password', message: '密码长度需在 6 到 128 个字符之间。' };
    }
    const role = payload.role === 'admin' ? 'admin' : 'user';
    const maxDevicesRaw = Number(payload.max_devices ?? payload.maxDevices ?? 1);
    const maxDevices = Number.isInteger(maxDevicesRaw) && maxDevicesRaw >= 0 && maxDevicesRaw <= 100 ? maxDevicesRaw : 1;
    const reqLimitRaw = Number(payload.daily_request_limit ?? payload.dailyRequestLimit ?? 0);
    const dailyRequestLimit = Number.isInteger(reqLimitRaw) && reqLimitRaw >= 0 && reqLimitRaw <= 1000000 ? reqLimitRaw : 0;
    const tokLimitRaw = Number(payload.daily_token_limit ?? payload.dailyTokenLimit ?? 0);
    const dailyTokenLimit = Number.isInteger(tokLimitRaw) && tokLimitRaw >= 0 && tokLimitRaw <= 1000000000 ? tokLimitRaw : 0;

    let expiresAt = null;
    if (payload.expires_at || payload.expiresAt) {
      const ts = Date.parse(String(payload.expires_at || payload.expiresAt));
      if (!Number.isFinite(ts)) {
        return { ok: false, status: 400, code: 'invalid_expires_at', message: '有效期格式无效。' };
      }
      expiresAt = new Date(ts).toISOString();
    }

    const now = new Date().toISOString();
    const user = {
      id: `usr-${crypto.randomUUID()}`,
      username,
      displayName: String(payload.display_name ?? payload.displayName ?? username).trim().slice(0, 64) || username,
      role,
      passwordHash: hashPassword(password),
      enabled: payload.enabled !== false,
      expiresAt,
      maxDevices,
      dailyRequestLimit,
      dailyTokenLimit,
      usage: normalizeUserUsage(null),
      permissions: normalizePermissions(payload.permissions),
      notes: String(payload.notes || '').trim().slice(0, 300),
      mustChangePassword: Boolean(payload.must_change_password ?? payload.mustChangePassword),
      createdAt: now,
      updatedAt: now,
      lastLoginAt: null,
    };
    this.data.users.push(user);
    this.appendAudit('user_created', {
      actor: actor.username,
      username: user.username,
      ip,
      detail: `创建${role === 'admin' ? '管理员' : '普通'}账号（上限 ${maxDevices === 0 ? '不限' : maxDevices} 台设备）`,
    });
    if (!skipSave) this._save();
    return { ok: true, user: sanitizeUser(user) };
  }

  createBatchUsers(actor, items = [], ip = '') {
    if (!Array.isArray(items) || items.length === 0) {
      return { ok: false, status: 400, code: 'empty_batch', message: '请提供至少一条待创建的账号记录。' };
    }
    if (items.length > 100) {
      return { ok: false, status: 400, code: 'batch_too_large', message: '单次批量创建最多支持 100 个账号。' };
    }
    const created = [];
    const errors = [];
    for (let i = 0; i < items.length; i += 1) {
      const row = items[i] && typeof items[i] === 'object' ? items[i] : {};
      const password = String(row.password || '').trim() || generateStrongPassword(12);
      const res = this.createUser(actor, { ...row, password }, ip, { skipSave: true });
      if (res.ok) {
        created.push({ user: res.user, password });
      } else {
        errors.push({ index: i, username: String(row.username || ''), code: res.code, message: res.message });
      }
    }
    if (created.length > 0) {
      this.appendAudit('users_batch_created', {
        actor: actor.username,
        username: actor.username,
        ip,
        detail: `批量创建 ${created.length} 个账号${errors.length ? `（失败 ${errors.length} 个）` : ''}`,
      });
      this._save();
    }
    return { ok: true, created, errors };
  }

  updateUser(actor, userId, payload = {}, ip = '') {
    const user = this.data.users.find(u => u.id === userId);
    if (!user) return { ok: false, status: 404, code: 'user_not_found', message: '账号不存在。' };

    if (user.id === actor.id && payload.enabled === false) {
      return { ok: false, status: 400, code: 'cannot_disable_self', message: '不能停用当前正在使用的管理员账号。' };
    }
    if (user.role === 'admin' && payload.role === 'user') {
      const adminCount = this.data.users.filter(u => u.role === 'admin' && u.enabled).length;
      if (adminCount <= 1) {
        return { ok: false, status: 400, code: 'last_admin_required', message: '系统至少需要保留一个启用的管理员账号。' };
      }
    }

    if (payload.display_name !== undefined || payload.displayName !== undefined) {
      user.displayName = String(payload.display_name ?? payload.displayName ?? '').trim().slice(0, 64) || user.username;
    }
    if (payload.notes !== undefined) {
      user.notes = String(payload.notes || '').trim().slice(0, 300);
    }
    if (payload.role === 'admin' || payload.role === 'user') {
      user.role = payload.role;
    }
    if (payload.max_devices !== undefined || payload.maxDevices !== undefined) {
      const m = Number(payload.max_devices ?? payload.maxDevices);
      if (Number.isInteger(m) && m >= 0 && m <= 100) user.maxDevices = m;
    }
    if (payload.daily_request_limit !== undefined || payload.dailyRequestLimit !== undefined) {
      const n = Number(payload.daily_request_limit ?? payload.dailyRequestLimit);
      if (Number.isInteger(n) && n >= 0 && n <= 1000000) user.dailyRequestLimit = n;
    }
    if (payload.daily_token_limit !== undefined || payload.dailyTokenLimit !== undefined) {
      const n = Number(payload.daily_token_limit ?? payload.dailyTokenLimit);
      if (Number.isInteger(n) && n >= 0 && n <= 1000000000) user.dailyTokenLimit = n;
    }
    if (payload.must_change_password !== undefined || payload.mustChangePassword !== undefined) {
      user.mustChangePassword = Boolean(payload.must_change_password ?? payload.mustChangePassword);
    }
    if (payload.expires_at !== undefined || payload.expiresAt !== undefined) {
      const rawExp = payload.expires_at ?? payload.expiresAt;
      if (!rawExp) {
        user.expiresAt = null;
      } else {
        const ts = Date.parse(String(rawExp));
        if (!Number.isFinite(ts)) {
          return { ok: false, status: 400, code: 'invalid_expires_at', message: '有效期格式无效。' };
        }
        user.expiresAt = new Date(ts).toISOString();
      }
    }
    if (payload.permissions !== undefined) {
      user.permissions = normalizePermissions(payload.permissions);
    }
    let kickedTokenIds = [];
    if (payload.enabled !== undefined) {
      user.enabled = Boolean(payload.enabled);
      if (!user.enabled) {
        kickedTokenIds = this.data.sessions.filter(s => s.userId === user.id).map(s => s.tokenId);
        this.data.sessions = this.data.sessions.filter(s => s.userId !== user.id);
      }
    }
    user.updatedAt = new Date().toISOString();
    this.appendAudit(payload.enabled === false ? 'user_disabled' : 'user_updated', {
      actor: actor.username,
      username: user.username,
      ip,
      detail: payload.enabled === false
        ? `停用账号${kickedTokenIds.length ? `并强制下线 ${kickedTokenIds.length} 个会话` : ''}`
        : '更新账号配置与权限',
    });
    this._save();
    if (kickedTokenIds.length) {
      this._emitEvent('session_revoked', { tokenIds: kickedTokenIds }, { code: 'account_disabled', message: '账号已被管理员停用' });
    } else if (user.enabled) {
      const userClientTokens = this.data.sessions.filter(s => s.userId === user.id && s.scope === 'client').map(s => s.tokenId);
      if (userClientTokens.length) {
        this._emitEvent('policy_updated', { tokenIds: userClientTokens }, { reason: 'user_updated' });
      }
    }
    return { ok: true, user: sanitizeUser(user), kicked_sessions: kickedTokenIds.length };
  }

  resetUserPassword(actor, userId, { password, kickSessions = true, mustChangePassword = false } = {}, ip = '') {
    const user = this.data.users.find(u => u.id === userId);
    if (!user) return { ok: false, status: 404, code: 'user_not_found', message: '账号不存在。' };
    const cleanPass = String(password || '');
    if (cleanPass.length < 6 || cleanPass.length > 128) {
      return { ok: false, status: 400, code: 'invalid_password', message: '密码长度需在 6 到 128 个字符之间。' };
    }
    user.passwordHash = hashPassword(cleanPass);
    user.mustChangePassword = Boolean(mustChangePassword);
    user.updatedAt = new Date().toISOString();

    let kickedTokenIds = [];
    if (kickSessions) {
      const keep = s => s.userId !== user.id || (s.scope === 'admin' && user.id === actor.id);
      kickedTokenIds = this.data.sessions.filter(s => !keep(s)).map(s => s.tokenId);
      this.data.sessions = this.data.sessions.filter(keep);
    }
    this.appendAudit('password_reset', {
      actor: actor.username,
      username: user.username,
      ip,
      detail: `重置密码${kickedTokenIds.length ? `并下线 ${kickedTokenIds.length} 个会话` : ''}`,
    });
    this._save();
    if (kickedTokenIds.length) {
      this._emitEvent('session_revoked', { tokenIds: kickedTokenIds }, { code: 'session_revoked', message: '密码已被管理员重置，请重新登录' });
    }
    return { ok: true, kicked_sessions: kickedTokenIds.length };
  }

  kickUserSessions(actor, userId, ip = '') {
    const user = this.data.users.find(u => u.id === userId);
    if (!user) return { ok: false, status: 404, code: 'user_not_found', message: '账号不存在。' };
    const keep = s => s.userId !== user.id || (s.scope === 'admin' && user.id === actor.id);
    const kickedTokenIds = this.data.sessions.filter(s => !keep(s)).map(s => s.tokenId);
    this.data.sessions = this.data.sessions.filter(keep);
    this.appendAudit('session_revoked', {
      actor: actor.username,
      username: user.username,
      ip,
      detail: `管理员强制下线账号所有终端（共 ${kickedTokenIds.length} 个）`,
    });
    this._save();
    if (kickedTokenIds.length) {
      this._emitEvent('session_revoked', { tokenIds: kickedTokenIds }, { code: 'session_revoked', message: '当前登录会话已被管理员强制下线，请重新登录。' });
    }
    return { ok: true, kicked_sessions: kickedTokenIds.length };
  }

  kickSessionById(actor, tokenId, ip = '') {
    const target = this.data.sessions.find(s => s.tokenId === tokenId);
    if (!target) return { ok: false, status: 404, code: 'session_not_found', message: '会话不存在或已下线。' };
    this.data.sessions = this.data.sessions.filter(s => s.tokenId !== tokenId);
    this.appendAudit('session_revoked', {
      actor: actor.username,
      username: target.username,
      ip,
      device: target.deviceName,
      detail: `强制下线设备 ${target.deviceName}`,
    });
    this._save();
    this._emitEvent('session_revoked', { tokenIds: [tokenId] }, { code: 'session_revoked', message: '当前登录会话已被管理员强制下线，请重新登录。' });
    return { ok: true };
  }

  deleteUser(actor, userId, ip = '') {
    const user = this.data.users.find(u => u.id === userId);
    if (!user) return { ok: false, status: 404, code: 'user_not_found', message: '账号不存在。' };
    if (user.id === actor.id) {
      return { ok: false, status: 400, code: 'cannot_delete_self', message: '不能删除当前正在登录的管理员账号。' };
    }
    if (user.role === 'admin') {
      const adminCount = this.data.users.filter(u => u.role === 'admin').length;
      if (adminCount <= 1) {
        return { ok: false, status: 400, code: 'last_admin_required', message: '系统至少需要保留一个管理员账号。' };
      }
    }
    const kickedTokenIds = this.data.sessions.filter(s => s.userId === userId).map(s => s.tokenId);
    this.data.users = this.data.users.filter(u => u.id !== userId);
    this.data.sessions = this.data.sessions.filter(s => s.userId !== userId);
    this.data.devices = this.data.devices.filter(d => d.userId !== userId);
    this.appendAudit('user_deleted', {
      actor: actor.username,
      username: user.username,
      ip,
      detail: '删除账号',
    });
    this._save();
    if (kickedTokenIds.length) {
      this._emitEvent('session_revoked', { tokenIds: kickedTokenIds }, { code: 'session_revoked', message: '账号已被管理员删除' });
    }
    return { ok: true };
  }

  approveDevice(actor, deviceKey, ip = '') {
    const dev = this.data.devices.find(d => d.deviceKey === deviceKey);
    if (!dev) return { ok: false, status: 404, code: 'device_not_found', message: '终端设备记录不存在。' };
    dev.status = 'approved';
    dev.approvedBy = actor.username;
    dev.approvedAt = new Date().toISOString();
    this.appendAudit('device_approved', {
      actor: actor.username,
      username: dev.username,
      ip,
      device: `${dev.deviceName} (${dev.deviceId.slice(0, 12)})`,
      detail: '批准终端设备准入',
    });
    this._save();
    return { ok: true, device: sanitizeDevice(dev) };
  }

  revokeDevice(actor, deviceKey, ip = '') {
    const dev = this.data.devices.find(d => d.deviceKey === deviceKey);
    if (!dev) return { ok: false, status: 404, code: 'device_not_found', message: '终端设备记录不存在。' };
    dev.status = 'revoked';
    const kickedTokenIds = this.data.sessions
      .filter(s => s.userId === dev.userId && s.deviceId === dev.deviceId)
      .map(s => s.tokenId);
    this.data.sessions = this.data.sessions.filter(s => !(s.userId === dev.userId && s.deviceId === dev.deviceId));
    this.appendAudit('device_revoked', {
      actor: actor.username,
      username: dev.username,
      ip,
      device: `${dev.deviceName} (${dev.deviceId.slice(0, 12)})`,
      detail: `拉黑终端设备${kickedTokenIds.length ? `并下线 ${kickedTokenIds.length} 个会话` : ''}`,
    });
    this._save();
    if (kickedTokenIds.length) {
      this._emitEvent('session_revoked', { tokenIds: kickedTokenIds }, { code: 'device_revoked', message: '当前终端设备已被管理员拉黑禁用。' });
    }
    return { ok: true, device: sanitizeDevice(dev), kicked_sessions: kickedTokenIds.length };
  }

  deleteDevice(actor, deviceKey, ip = '') {
    const dev = this.data.devices.find(d => d.deviceKey === deviceKey);
    if (!dev) return { ok: false, status: 404, code: 'device_not_found', message: '终端设备记录不存在。' };
    const kickedTokenIds = this.data.sessions
      .filter(s => s.userId === dev.userId && s.deviceId === dev.deviceId)
      .map(s => s.tokenId);
    this.data.devices = this.data.devices.filter(d => d.deviceKey !== deviceKey);
    this.data.sessions = this.data.sessions.filter(s => !(s.userId === dev.userId && s.deviceId === dev.deviceId));
    this.appendAudit('device_deleted', {
      actor: actor.username,
      username: dev.username,
      ip,
      device: `${dev.deviceName} (${dev.deviceId.slice(0, 12)})`,
      detail: '解绑并移除终端设备',
    });
    this._save();
    if (kickedTokenIds.length) {
      this._emitEvent('session_revoked', { tokenIds: kickedTokenIds }, { code: 'session_revoked', message: '当前终端绑定已被管理员解除，请重新登录。' });
    }
    return { ok: true, kicked_sessions: kickedTokenIds.length };
  }

  updatePolicy(actor, payload = {}, ip = '') {
    const next = this._normalizePolicyObject(this.data.policy);
    if (payload.announcement !== undefined) {
      next.announcement = String(payload.announcement || '').trim().slice(0, 500);
    }
    if (payload.heartbeat_interval_sec !== undefined || payload.heartbeatIntervalSec !== undefined) {
      const sec = Number(payload.heartbeat_interval_sec ?? payload.heartbeatIntervalSec);
      if (Number.isFinite(sec) && sec >= 5 && sec <= 3600) {
        next.heartbeatIntervalSec = Math.round(sec);
      }
    }
    if (payload.require_online_heartbeat !== undefined) {
      next.requireOnlineHeartbeat = Boolean(payload.require_online_heartbeat);
    }
    if (payload.require_device_approval !== undefined) {
      next.requireDeviceApproval = Boolean(payload.require_device_approval);
    }
    if (payload.min_client_version !== undefined) {
      const v = String(payload.min_client_version || '').trim().slice(0, 40);
      if (v && compareSemver(v, '0.0.0') === null) {
        return { ok: false, status: 400, code: 'invalid_version', message: '最低版本号格式无效，请使用如 0.1.15 的三段式版本号。' };
      }
      next.minClientVersion = v;
    }
    if (payload.upgrade_url !== undefined) {
      const rawUp = String(payload.upgrade_url || '').trim();
      if (rawUp && !normalizePublicUrl(rawUp)) {
        return { ok: false, status: 400, code: 'invalid_url', message: '升级地址 URL 格式无效。' };
      }
      next.upgradeUrl = rawUp ? normalizePublicUrl(rawUp) : '';
    }
    const sp = payload.scope_policy || payload.scopePolicy;
    if (sp && typeof sp === 'object') {
      next.scopePolicy = {
        allowlist: normalizeScopeRules(sp.allowlist),
        denylist: normalizeScopeRules(sp.denylist),
      };
    }

    const mm = payload.managed_model || payload.managedModel;
    if (mm && typeof mm === 'object') {
      const baseUrl = mm.base_url !== undefined ? String(mm.base_url || '').trim() : next.managedModel.baseUrl;
      const cereUrl = mm.cerebellum_base_url !== undefined
        ? String(mm.cerebellum_base_url || '').trim()
        : next.managedModel.cerebellumBaseUrl;
      if (!isValidHttpUrl(baseUrl) || !isValidHttpUrl(cereUrl)) {
        return { ok: false, status: 400, code: 'invalid_url', message: '模型网关 URL 格式无效。' };
      }
      next.managedModel.enabled = Boolean(mm.enabled);
      if (mm.proxy_mode !== undefined) {
        next.managedModel.proxyMode = Boolean(mm.proxy_mode);
      }
      next.managedModel.baseUrl = baseUrl.replace(/\/+$/, '');
      if (mm.model !== undefined) next.managedModel.model = String(mm.model || '').trim().slice(0, 200);
      if (mm.clear_api_key === true) {
        next.managedModel.apiKey = '';
      } else if (mm.api_key !== undefined && String(mm.api_key).trim()) {
        next.managedModel.apiKey = String(mm.api_key).trim().slice(0, 2500);
      }
      next.managedModel.cerebellumBaseUrl = cereUrl.replace(/\/+$/, '');
      if (mm.cerebellum_model !== undefined) {
        next.managedModel.cerebellumModel = String(mm.cerebellum_model || '').trim().slice(0, 200);
      }
      if (mm.clear_cerebellum_api_key === true) {
        next.managedModel.cerebellumApiKey = '';
      } else if (mm.cerebellum_api_key !== undefined && String(mm.cerebellum_api_key).trim()) {
        next.managedModel.cerebellumApiKey = String(mm.cerebellum_api_key).trim().slice(0, 2500);
      }
    }
    const pnPayload = payload.probe_node || payload.probeNode;
    if (pnPayload && typeof pnPayload === 'object') {
      const prevPn = normalizeProbeNodePolicy(next.probeNode);
      const prevById = new Map(prevPn.nodes.map(n => [n.id, n]));
      const mergedNodes = Array.isArray(pnPayload.nodes)
        ? pnPayload.nodes.map((node) => {
            if (!node || typeof node !== 'object') return node;
            const prev = node.id ? prevById.get(String(node.id).trim()) : null;
            if (node.clear_token === true) return { ...node, token: '' };
            if (!String(node.token || '').trim() && prev && prev.token) {
              return { ...node, token: prev.token };
            }
            return node;
          })
        : prevPn.nodes;
      const mergedDefaultToken = pnPayload.clear_default_token === true
        ? ''
        : (pnPayload.default_token !== undefined && String(pnPayload.default_token).trim()
          ? String(pnPayload.default_token).trim()
          : prevPn.default_token);
      next.probeNode = normalizeProbeNodePolicy({
        ...prevPn,
        ...pnPayload,
        default_token: mergedDefaultToken,
        nodes: mergedNodes,
      });
    }
    this.data.policy = next;
    this.appendAudit('policy_updated', {
      actor: actor.username,
      username: actor.username,
      ip,
      detail: `更新全局策略（模型下发：${next.managedModel.enabled ? (next.managedModel.proxyMode ? '代理模式' : '直连模式') : '关闭'}，心跳：${next.heartbeatIntervalSec}s）`,
    });
    this._save();
    this._emitEvent('policy_updated', 'all_clients', { reason: 'policy_updated' });
    return { ok: true, policy: sanitizeAdminPolicy(this.data.policy) };
  }

  changeOwnPassword(actor, { oldPassword, newPassword } = {}, ip = '') {
    const user = this.data.users.find(u => u.id === actor.id);
    if (!user) return { ok: false, status: 404, code: 'user_not_found', message: '账号不存在。' };
    if (!verifyPassword(oldPassword, user.passwordHash)) {
      return { ok: false, status: 400, code: 'invalid_credentials', message: '原密码不正确。' };
    }
    const cleanNew = String(newPassword || '');
    if (cleanNew.length < 6 || cleanNew.length > 128) {
      return { ok: false, status: 400, code: 'invalid_password', message: '新密码长度需在 6 到 128 个字符之间。' };
    }
    if (cleanNew === String(oldPassword || '')) {
      return { ok: false, status: 400, code: 'password_unchanged', message: '新密码不能与原密码相同。' };
    }
    user.passwordHash = hashPassword(cleanNew);
    user.mustChangePassword = false;
    user.updatedAt = new Date().toISOString();
    this.appendAudit(user.role === 'admin' ? 'admin_password_changed' : 'password_changed', {
      actor: user.username,
      username: user.username,
      ip,
      detail: user.role === 'admin' ? '管理员修改登录密码' : '用户自主修改登录密码',
    });
    this._save();
    return { ok: true, user: sanitizeUser(user) };
  }

  recordClientAudit(auth, events = [], ip = '') {
    const list = Array.isArray(events) ? events.slice(0, 50) : [];
    let accepted = 0;
    for (const item of list) {
      if (!item || typeof item !== 'object') continue;
      const rawEv = String(item.event || 'client_activity').trim().replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 64);
      const event = rawEv.startsWith('client_') ? rawEv : `client_${rawEv}`;
      const detail = String(item.detail || item.target || '').trim().slice(0, 400);
      this.appendAudit(event, {
        category: 'activity',
        actor: auth.user.username,
        username: auth.user.username,
        ip: ip || auth.session.ip,
        device: auth.session.deviceName || auth.session.deviceId,
        detail,
      });
      accepted += 1;
    }
    if (accepted > 0) this._scheduleSave();
    return { ok: true, accepted };
  }

  checkLlmQuota(user) {
    if (!user) return { ok: false, status: 401, code: 'auth_required', message: '账号不存在' };
    const usage = normalizeUserUsage(user.usage);
    user.usage = usage;
    const reqLimit = Number.isInteger(user.dailyRequestLimit) ? user.dailyRequestLimit : 0;
    const tokLimit = Number.isInteger(user.dailyTokenLimit) ? user.dailyTokenLimit : 0;
    if (reqLimit > 0 && usage.todayRequests >= reqLimit) {
      return { ok: false, status: 429, code: 'quota_exceeded', message: `今日模型调用次数已达上限 (${reqLimit})，请联系管理员调整配额。` };
    }
    if (tokLimit > 0 && usage.todayTokens >= tokLimit) {
      return { ok: false, status: 429, code: 'quota_exceeded', message: `今日模型 Token 用量已达上限 (${tokLimit})，请联系管理员调整配额。` };
    }
    return { ok: true };
  }

  recordLlmUsage(userId, { requests = 0, tokens = 0 } = {}) {
    const user = this.data.users.find(u => u.id === userId);
    if (!user) return;
    const usage = normalizeUserUsage(user.usage);
    const reqInc = Math.max(0, Number(requests) || 0);
    const tokInc = Math.max(0, Number(tokens) || 0);
    usage.todayRequests += reqInc;
    usage.totalRequests += reqInc;
    usage.todayTokens += tokInc;
    usage.totalTokens += tokInc;
    user.usage = usage;
    if (reqInc > 0 || tokInc > 0) {
      this._scheduleSave();
    }
  }

  // --- Enterprise Tasks / Team Intel / Knowledge / Flywheel -----------------

  listTasks({ status = '', assignedTo = '' } = {}) {
    this.data.tasks = Array.isArray(this.data.tasks) ? this.data.tasks : [];
    const stFilter = String(status || '').trim().toLowerCase();
    const userFilter = String(assignedTo || '').trim().toLowerCase();
    let list = this.data.tasks.slice();
    if (stFilter) list = list.filter(t => String(t.status || '').toLowerCase() === stFilter);
    if (userFilter) list = list.filter(t => String(t.assigned_to || '').toLowerCase() === userFilter);
    return list.sort((a, b) => String(b.created_at || '').localeCompare(String(a.created_at || '')));
  }

  createTask(actor, payload = {}, ip = '') {
    this.data.tasks = Array.isArray(this.data.tasks) ? this.data.tasks : [];
    const title = String(payload.title || '').trim().slice(0, 180);
    const targetUrl = String(payload.target_url || '').trim().slice(0, 500);
    if (!title || !targetUrl) {
      return { ok: false, status: 400, code: 'invalid_task', message: '任务名称与目标 URL 不能为空。' };
    }
    const now = new Date().toISOString();
    const task = {
      id: `tsk-${crypto.randomUUID().slice(0, 12)}`,
      title,
      target_url: targetUrl,
      mode: String(payload.mode || 'auto_audit').trim().slice(0, 48),
      priority: String(payload.priority || 'normal').trim().slice(0, 24),
      assigned_to: String(payload.assigned_to || '').trim().slice(0, 80),
      authorization_reference: String(payload.authorization_reference || '').trim().slice(0, 120),
      probe_tag: String(payload.probe_tag || '').trim().slice(0, 48),
      notes: String(payload.notes || '').trim().slice(0, 600),
      status: 'queued',
      created_by: actor.username,
      created_at: now,
      updated_at: now,
      claimed_by: '',
      claimed_device: '',
      claimed_at: null,
      completed_at: null,
      summary: '',
      findings_count: 0,
      confirmed_count: 0,
      result_data: null,
    };
    this.data.tasks.unshift(task);
    if (this.data.tasks.length > 1000) this.data.tasks.length = 1000;
    this.appendAudit('task_created', {
      actor: actor.username,
      username: actor.username,
      ip,
      detail: `下发审计任务：${task.title} -> ${task.target_url}`,
    });
    this._save();
    this._emitEvent('task_queued', 'all_clients', { task_id: task.id, title: task.title });
    return { ok: true, task };
  }

  cancelTask(actor, taskId, ip = '') {
    this.data.tasks = Array.isArray(this.data.tasks) ? this.data.tasks : [];
    const task = this.data.tasks.find(t => t.id === taskId);
    if (!task) return { ok: false, status: 404, code: 'task_not_found', message: '任务不存在。' };
    task.status = 'cancelled';
    task.updated_at = new Date().toISOString();
    this.appendAudit('task_cancelled', {
      actor: actor.username,
      username: actor.username,
      ip,
      detail: `取消审计任务：${task.title} (${task.id})`,
    });
    this._save();
    return { ok: true, task };
  }

  deleteTask(actor, taskId, ip = '') {
    this.data.tasks = Array.isArray(this.data.tasks) ? this.data.tasks : [];
    const idx = this.data.tasks.findIndex(t => t.id === taskId);
    if (idx < 0) return { ok: false, status: 404, code: 'task_not_found', message: '任务不存在。' };
    const [removed] = this.data.tasks.splice(idx, 1);
    this.appendAudit('task_deleted', {
      actor: actor.username,
      username: actor.username,
      ip,
      detail: `删除审计任务：${removed.title} (${removed.id})`,
    });
    this._save();
    return { ok: true };
  }

  listClientTasks(auth) {
    this.data.tasks = Array.isArray(this.data.tasks) ? this.data.tasks : [];
    const uname = String(auth?.user?.username || '').toLowerCase();
    return this.data.tasks.filter((t) => {
      if (t.status === 'cancelled') return false;
      const assigned = String(t.assigned_to || '').trim().toLowerCase();
      return !assigned || assigned === uname || t.claimed_by === auth.user.username;
    });
  }

  claimClientTask(auth, taskId, ip = '') {
    this.data.tasks = Array.isArray(this.data.tasks) ? this.data.tasks : [];
    const task = this.data.tasks.find(t => t.id === taskId);
    if (!task) return { ok: false, status: 404, code: 'task_not_found', message: '任务不存在。' };
    if (task.status !== 'queued' && task.claimed_by !== auth.user.username) {
      return { ok: false, status: 409, code: 'task_already_claimed', message: '任务已被其他节点认领。' };
    }
    const now = new Date().toISOString();
    task.status = 'in_progress';
    task.claimed_by = auth.user.username;
    task.claimed_device = auth.session?.deviceName || auth.session?.deviceId || '';
    task.claimed_at = task.claimed_at || now;
    task.updated_at = now;
    this.appendAudit('task_claimed', {
      category: 'activity',
      actor: auth.user.username,
      username: auth.user.username,
      ip,
      device: task.claimed_device,
      detail: `认领任务：${task.title} (${task.id})`,
    });
    this._save();
    return { ok: true, task };
  }

  reportClientTask(auth, taskId, payload = {}, ip = '') {
    this.data.tasks = Array.isArray(this.data.tasks) ? this.data.tasks : [];
    const task = this.data.tasks.find(t => t.id === taskId);
    if (!task) return { ok: false, status: 404, code: 'task_not_found', message: '任务不存在。' };
    const status = ['completed', 'failed', 'in_progress'].includes(String(payload.status || '').toLowerCase())
      ? String(payload.status).toLowerCase()
      : 'completed';
    const now = new Date().toISOString();
    task.status = status;
    task.updated_at = now;
    if (status === 'completed' || status === 'failed') task.completed_at = now;
    if (payload.summary !== undefined) task.summary = String(payload.summary || '').slice(0, 1200);
    if (payload.findings_count !== undefined) task.findings_count = Math.max(0, Number(payload.findings_count) || 0);
    if (payload.confirmed_count !== undefined) task.confirmed_count = Math.max(0, Number(payload.confirmed_count) || 0);
    if (payload.result_data !== undefined) task.result_data = payload.result_data;
    this.appendAudit('task_reported', {
      category: 'activity',
      actor: auth.user.username,
      username: auth.user.username,
      ip,
      detail: `回传任务状态 ${status}：${task.title}（实证 ${task.confirmed_count} / 线索 ${task.findings_count}）`,
    });
    this._save();
    return { ok: true, task };
  }

  listSuppressions() {
    this.data.suppressions = Array.isArray(this.data.suppressions) ? this.data.suppressions : [];
    return this.data.suppressions;
  }

  upsertSuppression(actor, payload = {}, ip = '') {
    this.data.suppressions = Array.isArray(this.data.suppressions) ? this.data.suppressions : [];
    const name = String(payload.name || payload.reason || '').trim().slice(0, 140);
    if (!name) return { ok: false, status: 400, code: 'invalid_suppression', message: '抑制规则名称或原因不能为空。' };
    const now = new Date().toISOString();
    const id = String(payload.id || `sup-${crypto.randomUUID().slice(0, 8)}`).trim();
    const rule = {
      id,
      name,
      cwe: String(payload.cwe || '').trim().slice(0, 40),
      file_glob: String(payload.file_glob || '').trim().slice(0, 200),
      file_contains: String(payload.file_contains || '').trim().slice(0, 200),
      title_contains: String(payload.title_contains || '').trim().slice(0, 200),
      sink_contains: String(payload.sink_contains || '').trim().slice(0, 200),
      cpg_contains: String(payload.cpg_contains || '').trim().slice(0, 200),
      reason: String(payload.reason || name).trim().slice(0, 400),
      enabled: payload.enabled !== false,
      updated_by: actor.username,
      updated_at: now,
    };
    const idx = this.data.suppressions.findIndex(r => r.id === id);
    if (idx >= 0) this.data.suppressions[idx] = rule;
    else this.data.suppressions.unshift(rule);
    this.appendAudit('suppression_saved', {
      actor: actor.username,
      username: actor.username,
      ip,
      detail: `更新误报抑制规则：${rule.name}`,
    });
    this._save();
    this._emitEvent('team_intel_updated', 'all_clients', { type: 'suppression' });
    return { ok: true, rule };
  }

  deleteSuppression(actor, ruleId, ip = '') {
    this.data.suppressions = Array.isArray(this.data.suppressions) ? this.data.suppressions : [];
    const idx = this.data.suppressions.findIndex(r => r.id === ruleId);
    if (idx < 0) return { ok: false, status: 404, code: 'not_found', message: '抑制规则不存在。' };
    const [removed] = this.data.suppressions.splice(idx, 1);
    this.appendAudit('suppression_deleted', {
      actor: actor.username,
      username: actor.username,
      ip,
      detail: `删除误报抑制规则：${removed.name}`,
    });
    this._save();
    this._emitEvent('team_intel_updated', 'all_clients', { type: 'suppression' });
    return { ok: true };
  }

  listKnowledge() {
    this.data.knowledge = Array.isArray(this.data.knowledge) ? this.data.knowledge : [];
    return this.data.knowledge;
  }

  upsertKnowledge(actor, payload = {}, ip = '') {
    this.data.knowledge = Array.isArray(this.data.knowledge) ? this.data.knowledge : [];
    const title = String(payload.title || '').trim().slice(0, 180);
    if (!title) return { ok: false, status: 400, code: 'invalid_knowledge', message: '知识条目名称不能为空。' };
    const now = new Date().toISOString();
    const id = String(payload.id || `kb-${crypto.randomUUID().slice(0, 8)}`).trim();
    const tags = Array.isArray(payload.tags)
      ? payload.tags.map(t => String(t).trim()).filter(Boolean)
      : String(payload.tags || '').split(',').map(t => t.trim()).filter(Boolean);
    const entry = {
      id,
      title,
      cve: String(payload.cve || '').trim().slice(0, 48),
      cwe: String(payload.cwe || '').trim().slice(0, 40),
      component: String(payload.component || '').trim().slice(0, 80),
      severity: String(payload.severity || 'high').trim().toLowerCase(),
      pattern: String(payload.pattern || '').trim().slice(0, 600),
      verify_hint: String(payload.verify_hint || '').trim().slice(0, 600),
      remediation: String(payload.remediation || '').trim().slice(0, 600),
      tags: tags.slice(0, 16),
      updated_by: actor.username,
      updated_at: now,
    };
    const idx = this.data.knowledge.findIndex(k => k.id === id);
    if (idx >= 0) this.data.knowledge[idx] = entry;
    else this.data.knowledge.unshift(entry);
    this.appendAudit('knowledge_saved', {
      actor: actor.username,
      username: actor.username,
      ip,
      detail: `维护团队漏洞知识库：${entry.title}`,
    });
    this._save();
    this._emitEvent('team_intel_updated', 'all_clients', { type: 'knowledge' });
    return { ok: true, entry };
  }

  deleteKnowledge(actor, entryId, ip = '') {
    this.data.knowledge = Array.isArray(this.data.knowledge) ? this.data.knowledge : [];
    const idx = this.data.knowledge.findIndex(k => k.id === entryId);
    if (idx < 0) return { ok: false, status: 404, code: 'not_found', message: '知识条目不存在。' };
    const [removed] = this.data.knowledge.splice(idx, 1);
    this.appendAudit('knowledge_deleted', {
      actor: actor.username,
      username: actor.username,
      ip,
      detail: `删除团队漏洞知识条目：${removed.title}`,
    });
    this._save();
    this._emitEvent('team_intel_updated', 'all_clients', { type: 'knowledge' });
    return { ok: true };
  }

  getClientTeamIntel() {
    return {
      ok: true,
      suppressions: this.listSuppressions().filter(s => s.enabled !== false),
      knowledge: this.listKnowledge(),
      probe_node: selectProbeNode(this.data.policy),
    };
  }

  ingestClientFlywheel(auth, samples = [], ip = '') {
    this.data.flywheel = Array.isArray(this.data.flywheel) ? this.data.flywheel : [];
    const list = Array.isArray(samples) ? samples.slice(0, 100) : [];
    const byId = new Map(this.data.flywheel.map(s => [s.id, s]));
    let added = 0;
    let updated = 0;
    for (const raw of list) {
      if (!raw || typeof raw !== 'object') continue;
      const sf = raw.static_finding && typeof raw.static_finding === 'object' ? raw.static_finding : {};
      const verdict = ['tp', 'fp', 'fn'].includes(String(raw.verdict || '').toLowerCase())
        ? String(raw.verdict).toLowerCase()
        : 'uncertain';
      const fpKey = `${sf.file || ''}|${sf.line || 0}|${sf.cwe || ''}|${sf.title || ''}|${verdict}`;
      const id = String(raw.id || '').trim()
        || crypto.createHash('sha256').update(fpKey).digest('hex').slice(0, 16);
      const record = {
        ...raw,
        id,
        verdict,
        submitted_by: auth.user.username,
        submitted_at: new Date().toISOString(),
      };
      if (byId.has(id)) updated += 1;
      else added += 1;
      byId.set(id, record);
    }
    this.data.flywheel = Array.from(byId.values()).slice(-5000);
    if (added > 0 || updated > 0) {
      this.appendAudit('flywheel_ingested', {
        category: 'activity',
        actor: auth.user.username,
        username: auth.user.username,
        ip,
        detail: `上传 RJ_Model 飞轮样本（新增 ${added}，更新 ${updated}）`,
      });
      this._scheduleSave(5000);
    }
    return { ok: true, added, updated, total: this.data.flywheel.length };
  }

  getFlywheelSummary({ verdict = '', limit = 50 } = {}) {
    this.data.flywheel = Array.isArray(this.data.flywheel) ? this.data.flywheel : [];
    const byVerdict = { tp: 0, fp: 0, fn: 0, uncertain: 0 };
    const byLanguage = {};
    for (const s of this.data.flywheel) {
      const v = s.verdict in byVerdict ? s.verdict : 'uncertain';
      byVerdict[v] += 1;
      const lang = String(s.language || 'unknown').toLowerCase();
      byLanguage[lang] = (byLanguage[lang] || 0) + 1;
    }
    let filtered = this.data.flywheel.slice();
    const vFilter = String(verdict || '').trim().toLowerCase();
    if (vFilter) filtered = filtered.filter(s => s.verdict === vFilter);
    filtered.sort((a, b) => String(b.submitted_at || b.created_at || '').localeCompare(String(a.submitted_at || a.created_at || '')));
    const cap = Math.max(1, Math.min(200, Number(limit || 50) || 50));
    return {
      ok: true,
      total: this.data.flywheel.length,
      by_verdict: byVerdict,
      by_language: byLanguage,
      hard_negatives: byVerdict.fp,
      samples: filtered.slice(0, cap),
    };
  }

  exportFlywheel(format = 'sft') {
    this.data.flywheel = Array.isArray(this.data.flywheel) ? this.data.flywheel : [];
    return formatFlywheelExport(this.data.flywheel, format);
  }

  exportBackup() {
    this.flushPendingSave();
    return {
      schema: 'bba-managed-control-backup-v1',
      exported_at: new Date().toISOString(),
      data: JSON.parse(JSON.stringify(this.data)),
    };
  }

  restoreBackup(actor, payload = {}, ip = '') {
    const candidate = payload?.data && typeof payload.data === 'object' ? payload.data : payload;
    if (!candidate || typeof candidate !== 'object' || !Array.isArray(candidate.users)) {
      return { ok: false, status: 400, code: 'invalid_backup', message: '备份文件格式无效：缺少 users 数据。' };
    }
    const enabledAdmins = candidate.users.filter(u => u && u.role === 'admin' && u.enabled !== false && typeof u.passwordHash === 'string');
    if (enabledAdmins.length === 0) {
      return { ok: false, status: 400, code: 'invalid_backup', message: '备份中至少需要包含一个启用的管理员账号。' };
    }
    if (fs.existsSync(this.storeFile)) {
      const preRestore = path.join(this.dataDir, `control-store.pre-restore.${Date.now()}.json`);
      try { fs.copyFileSync(this.storeFile, preRestore); } catch {}
    }
    const restored = {
      schema: 'bba-managed-control-v1',
      secretHex: typeof candidate.secretHex === 'string' && candidate.secretHex.length >= 32
        ? candidate.secretHex
        : crypto.randomBytes(32).toString('hex'),
      users: candidate.users.map(u => ({
        ...u,
        dailyRequestLimit: Number.isInteger(u.dailyRequestLimit) ? u.dailyRequestLimit : 0,
        dailyTokenLimit: Number.isInteger(u.dailyTokenLimit) ? u.dailyTokenLimit : 0,
        usage: normalizeUserUsage(u.usage),
      })),
      sessions: Array.isArray(candidate.sessions) ? candidate.sessions : [],
      devices: Array.isArray(candidate.devices) ? candidate.devices : [],
      tasks: Array.isArray(candidate.tasks) ? candidate.tasks : [],
      suppressions: Array.isArray(candidate.suppressions) ? candidate.suppressions : [],
      knowledge: Array.isArray(candidate.knowledge) ? candidate.knowledge : [],
      flywheel: Array.isArray(candidate.flywheel) ? candidate.flywheel : [],
      policy: this._normalizePolicyObject(candidate.policy),
      auditLogs: Array.isArray(candidate.auditLogs)
        ? candidate.auditLogs.map(l => ({ ...l, category: classifyAuditCategory(l.event, l.category) }))
        : [],
    };
    this._pruneExpiredSessions(restored);
    this.data = restored;
    this.appendAudit('store_restored', {
      actor: actor.username,
      username: actor.username,
      ip,
      detail: `恢复控制端全量备份（${restored.users.length} 个账号）`,
    });
    this._save();
    return { ok: true, users_count: restored.users.length };
  }
}

function readBodyBuffer(req, limitBytes = 256 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', chunk => {
      size += chunk.length;
      if (size > limitBytes) {
        reject(Object.assign(new Error('payload_too_large'), { status: 413 }));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

async function readBodyJson(req, limitBytes = 256 * 1024) {
  const buf = await readBodyBuffer(req, limitBytes);
  if (!buf.length) return {};
  try {
    const parsed = JSON.parse(buf.toString('utf8'));
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    throw Object.assign(new Error('invalid_json'), { status: 400 });
  }
}

function parseCorsOrigins(raw) {
  if (Array.isArray(raw)) {
    return raw.map(s => String(s || '').trim()).filter(Boolean);
  }
  const str = String(raw || '').trim();
  if (!str) return [];
  return str.split(',').map(s => s.trim()).filter(Boolean);
}

function corsHeadersFor(req, allowedOrigins) {
  const base = {
    'Access-Control-Allow-Methods': 'GET, POST, PUT, PATCH, DELETE, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
  };
  if (!allowedOrigins || allowedOrigins.length === 0 || allowedOrigins.includes('*')) {
    return { ...base, 'Access-Control-Allow-Origin': '*' };
  }
  const origin = String(req?.headers?.origin || '').trim();
  if (origin && allowedOrigins.includes(origin)) {
    return { ...base, 'Access-Control-Allow-Origin': origin, Vary: 'Origin' };
  }
  return { ...base, Vary: 'Origin' };
}

const SECURITY_HEADERS = Object.freeze({
  'X-Content-Type-Options': 'nosniff',
  'X-Frame-Options': 'DENY',
  'Referrer-Policy': 'no-referrer',
});

function sendJson(req, res, status, payload, allowedOrigins = []) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    ...corsHeadersFor(req, allowedOrigins),
    ...SECURITY_HEADERS,
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

function clientIp(req, trustProxy = false) {
  if (trustProxy) {
    const fwd = String(req.headers['x-forwarded-for'] || '').split(',')[0].trim();
    if (fwd) return fwd.replace(/^::ffff:/, '');
  }
  return String(req.socket?.remoteAddress || '127.0.0.1').replace(/^::ffff:/, '');
}

function extractUsageTokensFromJson(obj) {
  const u = obj?.usage;
  if (!u || typeof u !== 'object') return 0;
  const total = Number(u.total_tokens);
  if (Number.isFinite(total) && total > 0) return Math.round(total);
  const prompt = Number(u.prompt_tokens) || 0;
  const completion = Number(u.completion_tokens) || 0;
  return Math.max(0, Math.round(prompt + completion));
}

async function testUpstreamModelEndpoint(baseUrl, apiKey, configuredModel = '') {
  const cleanUrl = String(baseUrl || '').trim().replace(/\/+$/, '');
  if (!cleanUrl) return { configured: false, ok: false, error: 'not_configured' };
  const t0 = Date.now();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8000);
  try {
    const headers = { Accept: 'application/json' };
    if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
    const res = await fetch(`${cleanUrl}/models`, {
      method: 'GET',
      headers,
      signal: controller.signal,
      redirect: 'error',
    });
    const latencyMs = Date.now() - t0;
    if (!res.ok) {
      return { configured: true, ok: false, status: res.status, latency_ms: latencyMs, error: `HTTP ${res.status}` };
    }
    const body = await res.json().catch(() => null);
    const models = Array.isArray(body?.data)
      ? body.data.map(m => String(m?.id || '').trim()).filter(Boolean)
      : [];
    return {
      configured: true,
      ok: true,
      status: res.status,
      latency_ms: latencyMs,
      models: models.slice(0, 30),
      model_matched: configuredModel ? models.includes(configuredModel) : null,
    };
  } catch (err) {
    return {
      configured: true,
      ok: false,
      latency_ms: Date.now() - t0,
      error: err?.name === 'AbortError' ? '连接超时 (8s)' : String(err?.message || '连接失败'),
    };
  } finally {
    clearTimeout(timer);
  }
}

async function testProbeEndpoint(probeUrl, token = '') {
  const cleanUrl = String(probeUrl || '').trim().replace(/\/+$/, '');
  if (!cleanUrl || !isValidHttpUrl(cleanUrl)) {
    return { configured: Boolean(cleanUrl), ok: false, error: '探针 URL 格式无效' };
  }
  const t0 = Date.now();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 6000);
  try {
    const headers = {};
    if (token) headers.Authorization = `Bearer ${token}`;
    let res = await fetch(`${cleanUrl}/api/probe/health`, {
      method: 'GET',
      headers,
      signal: controller.signal,
      redirect: 'error',
    });
    if (res.status === 404 || res.status === 405) {
      res = await fetch(`${cleanUrl}/health`, {
        method: 'GET',
        headers,
        signal: controller.signal,
        redirect: 'error',
      });
    }
    const latencyMs = Date.now() - t0;
    const body = await res.json().catch(() => null);
    if (!res.ok) {
      return { configured: true, ok: false, status: res.status, latency_ms: latencyMs, error: `HTTP ${res.status}` };
    }
    return {
      configured: true,
      ok: Boolean(body && (body.ok !== false)),
      status: res.status,
      latency_ms: latencyMs,
      probe_url: cleanUrl,
      engines: body && body.engines ? body.engines : null,
      version: body && body.version ? body.version : '',
    };
  } catch (err) {
    return {
      configured: true,
      ok: false,
      latency_ms: Date.now() - t0,
      probe_url: cleanUrl,
      error: err?.name === 'AbortError' ? '连接超时 (6s)' : String(err?.message || '连接失败'),
    };
  } finally {
    clearTimeout(timer);
  }
}

function createManagedControlServer(options = {}) {
  const sseClients = new Map(); // tokenId -> Set<ServerResponse>

  function addSseClient(tokenId, res) {
    if (!sseClients.has(tokenId)) sseClients.set(tokenId, new Set());
    sseClients.get(tokenId).add(res);
  }

  function removeSseClient(tokenId, res) {
    const set = sseClients.get(tokenId);
    if (!set) return;
    set.delete(res);
    if (set.size === 0) sseClients.delete(tokenId);
  }

  function writeSseFrame(res, eventName, payload) {
    try {
      res.write(`event: ${eventName}\ndata: ${JSON.stringify(payload || {})}\n\n`);
    } catch { /* closed stream */ }
  }

  function pushSseEvent(eventName, target, payload) {
    if (target === 'all_clients') {
      for (const set of sseClients.values()) {
        for (const res of set) writeSseFrame(res, eventName, payload);
      }
      return;
    }
    const ids = Array.isArray(target?.tokenIds) ? target.tokenIds : [];
    for (const id of ids) {
      const set = sseClients.get(id);
      if (!set) continue;
      for (const res of set) {
        writeSseFrame(res, eventName, payload);
        if (eventName === 'session_revoked') {
          try { res.end(); } catch {}
        }
      }
    }
  }

  const store = options.store || new ManagedControlStore({
    dataDir: options.dataDir,
    initialAdminPassword: options.initialAdminPassword,
    onEvent: pushSseEvent,
  });
  if (options.store && !options.store.onEvent) {
    options.store.onEvent = pushSseEvent;
  }

  const uiDir = options.uiDir || path.join(__dirname, 'simple-ui');
  const appVersion = options.appVersion || '0.1.15';
  let actualPort = Number(options.port ?? 8900);
  const host = String(options.host || '0.0.0.0');
  const configuredPublicUrl = normalizePublicUrl(options.publicUrl ?? process.env.BBA_PUBLIC_URL ?? '');
  const trustProxy = options.trustProxy !== undefined
    ? Boolean(options.trustProxy)
    : ['1', 'true', 'yes'].includes(String(process.env.BBA_TRUST_PROXY || '').trim().toLowerCase());
  const allowedCorsOrigins = parseCorsOrigins(options.corsOrigins ?? process.env.BBA_CORS_ORIGINS ?? '');

  const sseKeepAliveTimer = setInterval(() => {
    for (const set of sseClients.values()) {
      for (const res of set) {
        try { res.write(': ping\n\n'); } catch {}
      }
    }
  }, 30000);
  if (typeof sseKeepAliveTimer.unref === 'function') sseKeepAliveTimer.unref();

  const staticFiles = new Map([
    ['/', 'admin.html'],
    ['/admin', 'admin.html'],
    ['/admin.html', 'admin.html'],
    ['/admin.js', 'admin.js'],
    ['/admin.css', 'admin.css'],
    ['/style.css', 'style.css'],
    ['/assets/rongji-mark.png', 'assets/rongji-mark.png'],
    ['/assets/rongji-logo-horizontal.png', 'assets/rongji-logo-horizontal.png'],
    ['/assets/rongji-logo-vertical.png', 'assets/rongji-logo-vertical.png'],
  ]);

  async function handleLlmProxy(req, res, pathname, reqUrl) {
    const auth = store.authenticateBearer(req.headers.authorization);
    if (!auth.ok) {
      sendJson(req, res, auth.status || 401, auth, allowedCorsOrigins);
      return;
    }
    const mm = store.data.policy.managedModel || {};
    if (!mm.enabled || mm.proxyMode === false) {
      sendJson(req, res, 403, { ok: false, code: 'proxy_disabled', message: '控制端未启用托管模型代理模式。' }, allowedCorsOrigins);
      return;
    }
    const isCerebellum = pathname === '/api/llm/cerebellum/v1' || pathname.startsWith('/api/llm/cerebellum/v1/');
    const prefix = isCerebellum ? '/api/llm/cerebellum/v1' : '/api/llm/v1';
    const upstreamBase = (isCerebellum ? mm.cerebellumBaseUrl : mm.baseUrl || '').replace(/\/+$/, '');
    const upstreamKey = isCerebellum ? (mm.cerebellumApiKey || mm.apiKey || '') : (mm.apiKey || '');
    if (!upstreamBase) {
      sendJson(req, res, 503, { ok: false, code: 'upstream_not_configured', message: '管理员尚未配置模型服务上游地址。' }, allowedCorsOrigins);
      return;
    }
    const quota = store.checkLlmQuota(auth.user);
    if (!quota.ok) {
      sendJson(req, res, quota.status || 429, quota, allowedCorsOrigins);
      return;
    }

    const suffix = pathname.slice(prefix.length) || '';
    const targetUrl = `${upstreamBase}${suffix}${reqUrl.search || ''}`;
    const method = String(req.method || 'GET').toUpperCase();
    if (!['GET', 'POST'].includes(method)) {
      sendJson(req, res, 405, { ok: false, code: 'method_not_allowed', message: '代理仅支持 GET/POST 请求' }, allowedCorsOrigins);
      return;
    }

    const rawBody = method === 'POST' ? await readBodyBuffer(req, 8 * 1024 * 1024) : null;
    const fwdHeaders = {
      Accept: String(req.headers.accept || 'application/json'),
    };
    if (rawBody && rawBody.length > 0) {
      fwdHeaders['Content-Type'] = String(req.headers['content-type'] || 'application/json');
    }
    if (upstreamKey) {
      fwdHeaders.Authorization = `Bearer ${upstreamKey}`;
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 120000);
    req.on('close', () => {
      if (!res.writableEnded) controller.abort();
    });

    let upstreamRes;
    try {
      upstreamRes = await fetch(targetUrl, {
        method,
        headers: fwdHeaders,
        body: rawBody && rawBody.length > 0 ? rawBody : undefined,
        signal: controller.signal,
        redirect: 'error',
      });
    } catch (err) {
      clearTimeout(timer);
      const isTimeout = err?.name === 'AbortError';
      sendJson(req, res, 502, {
        ok: false,
        code: isTimeout ? 'upstream_timeout' : 'upstream_unreachable',
        message: isTimeout ? '上游模型服务响应超时' : '无法连接到上游模型服务',
      }, allowedCorsOrigins);
      return;
    }

    clearTimeout(timer);
    store.recordLlmUsage(auth.user.id, { requests: 1, tokens: 0 });
    const ct = String(upstreamRes.headers.get('content-type') || 'application/json');
    const outHeaders = {
      ...corsHeadersFor(req, allowedCorsOrigins),
      ...SECURITY_HEADERS,
      'Content-Type': ct,
      'Cache-Control': 'no-store',
    };

    if (ct.toLowerCase().includes('text/event-stream') && upstreamRes.body) {
      res.writeHead(upstreamRes.status, {
        ...outHeaders,
        Connection: 'keep-alive',
      });
      const reader = upstreamRes.body.getReader();
      const decoder = new TextDecoder();
      let sseTail = '';
      let maxUsageTokens = 0;
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value) {
            res.write(Buffer.from(value));
            sseTail += decoder.decode(value, { stream: true });
            const lines = sseTail.split(/\r?\n/);
            sseTail = lines.pop() || '';
            for (const line of lines) {
              if (!line.startsWith('data:')) continue;
              const jsonText = line.slice(5).trim();
              if (!jsonText || jsonText === '[DONE]') continue;
              try {
                const parsed = JSON.parse(jsonText);
                const t = extractUsageTokensFromJson(parsed);
                if (t > maxUsageTokens) maxUsageTokens = t;
              } catch { /* ignore partial/non-json */ }
            }
          }
        }
      } catch { /* stream interrupted */ }
      if (maxUsageTokens > 0) {
        store.recordLlmUsage(auth.user.id, { requests: 0, tokens: maxUsageTokens });
      }
      if (!res.writableEnded) res.end();
      return;
    }

    const respBuf = Buffer.from(await upstreamRes.arrayBuffer());
    if (ct.toLowerCase().includes('application/json')) {
      try {
        const parsed = JSON.parse(respBuf.toString('utf8'));
        const t = extractUsageTokensFromJson(parsed);
        if (t > 0) store.recordLlmUsage(auth.user.id, { requests: 0, tokens: t });
      } catch { /* ignore non-json */ }
    }
    res.writeHead(upstreamRes.status, outHeaders);
    res.end(respBuf);
  }

  const server = http.createServer(async (req, res) => {
    try {
      const reqUrl = new URL(req.url || '/', 'http://127.0.0.1');
      const pathname = reqUrl.pathname;
      const method = String(req.method || 'GET').toUpperCase();
      if (method === 'OPTIONS') {
        res.writeHead(204, {
          ...corsHeadersFor(req, allowedCorsOrigins),
          ...SECURITY_HEADERS,
          'Access-Control-Max-Age': '600',
        });
        res.end();
        return;
      }
      const ip = clientIp(req, trustProxy);

      if (method === 'GET' && staticFiles.has(pathname)) {
        const rel = staticFiles.get(pathname);
        const filePath = path.join(uiDir, rel);
        if (!fs.existsSync(filePath)) {
          sendJson(req, res, 404, { ok: false, code: 'ui_not_found', message: '管理控制台页面不存在' }, allowedCorsOrigins);
          return;
        }
        const ext = path.extname(rel).toLowerCase();
        res.writeHead(200, {
          ...SECURITY_HEADERS,
          'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
          'Cache-Control': 'no-store',
        });
        fs.createReadStream(filePath).pipe(res);
        return;
      }

      if (method === 'GET' && pathname === '/api/health') {
        sendJson(req, res, 200, {
          ok: true,
          service: 'bba-managed-control',
          version: appVersion,
          announcement: String(store.data.policy.announcement || ''),
          heartbeat_interval_sec: clampHeartbeatSec(store.data.policy.heartbeatIntervalSec ?? 60),
          require_online_heartbeat: store.data.policy.requireOnlineHeartbeat !== false,
          require_device_approval: Boolean(store.data.policy.requireDeviceApproval),
          min_client_version: String(store.data.policy.minClientVersion || ''),
          users_count: store.data.users.filter(u => u.role !== 'admin').length,
        }, allowedCorsOrigins);
        return;
      }

      if (method === 'POST' && pathname === '/api/auth/login') {
        const body = await readBodyJson(req);
        const result = store.login({
          username: body.username,
          password: body.password,
          deviceId: body.device_id,
          deviceName: body.device_name,
          machineFingerprint: body.machine_fingerprint,
          appVersion: body.app_version,
          scope: body.scope === 'admin' ? 'admin' : 'client',
          ip,
        });
        sendJson(req, res, result.ok ? 200 : (result.status || 401), result, allowedCorsOrigins);
        return;
      }

      if (method === 'POST' && pathname === '/api/auth/heartbeat') {
        const body = await readBodyJson(req);
        const result = store.heartbeat(req.headers.authorization, {
          ip,
          deviceId: body.device_id,
        });
        sendJson(req, res, result.ok ? 200 : (result.status || 401), result, allowedCorsOrigins);
        return;
      }

      if (method === 'POST' && pathname === '/api/auth/refresh') {
        const result = store.refreshToken(req.headers.authorization, { ip });
        sendJson(req, res, result.ok ? 200 : (result.status || 401), result, allowedCorsOrigins);
        return;
      }

      if (method === 'POST' && pathname === '/api/auth/logout') {
        const result = store.logout(req.headers.authorization, { ip });
        sendJson(req, res, 200, result, allowedCorsOrigins);
        return;
      }

      if (method === 'POST' && pathname === '/api/auth/change-password') {
        const auth = store.authenticateBearer(req.headers.authorization);
        if (!auth.ok) {
          sendJson(req, res, auth.status || 401, auth, allowedCorsOrigins);
          return;
        }
        const body = await readBodyJson(req);
        const result = store.changeOwnPassword(auth.user, {
          oldPassword: body.old_password ?? body.oldPassword,
          newPassword: body.new_password ?? body.newPassword,
        }, ip);
        sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
        return;
      }

      if (method === 'GET' && pathname === '/api/auth/events') {
        const auth = store.authenticateBearer(req.headers.authorization);
        if (!auth.ok) {
          sendJson(req, res, auth.status || 401, auth, allowedCorsOrigins);
          return;
        }
        res.writeHead(200, {
          ...corsHeadersFor(req, allowedCorsOrigins),
          ...SECURITY_HEADERS,
          'Content-Type': 'text/event-stream; charset=utf-8',
          'Cache-Control': 'no-store',
          Connection: 'keep-alive',
        });
        const tokenId = auth.session.tokenId;
        addSseClient(tokenId, res);
        writeSseFrame(res, 'connected', {
          token_id: tokenId,
          heartbeat_interval_sec: clampHeartbeatSec(store.data.policy.heartbeatIntervalSec ?? 60),
          server_time: new Date().toISOString(),
        });
        req.on('close', () => removeSseClient(tokenId, res));
        return;
      }

      if (method === 'POST' && pathname === '/api/client/audit') {
        const auth = store.authenticateBearer(req.headers.authorization);
        if (!auth.ok) {
          sendJson(req, res, auth.status || 401, auth, allowedCorsOrigins);
          return;
        }
        const body = await readBodyJson(req);
        const result = store.recordClientAudit(auth, body.events || [], ip);
        sendJson(req, res, 200, result, allowedCorsOrigins);
        return;
      }

      if (method === 'GET' && pathname === '/api/client/tasks') {
        const auth = store.authenticateBearer(req.headers.authorization);
        if (!auth.ok) { sendJson(req, res, auth.status || 401, auth, allowedCorsOrigins); return; }
        sendJson(req, res, 200, { ok: true, tasks: store.listClientTasks(auth) }, allowedCorsOrigins);
        return;
      }

      const clientTaskClaimMatch = pathname.match(/^\/api\/client\/tasks\/([^/]+)\/claim$/);
      if (method === 'POST' && clientTaskClaimMatch) {
        const auth = store.authenticateBearer(req.headers.authorization);
        if (!auth.ok) { sendJson(req, res, auth.status || 401, auth, allowedCorsOrigins); return; }
        const result = store.claimClientTask(auth, decodeURIComponent(clientTaskClaimMatch[1]), ip);
        sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
        return;
      }

      const clientTaskReportMatch = pathname.match(/^\/api\/client\/tasks\/([^/]+)\/report$/);
      if (method === 'POST' && clientTaskReportMatch) {
        const auth = store.authenticateBearer(req.headers.authorization);
        if (!auth.ok) { sendJson(req, res, auth.status || 401, auth, allowedCorsOrigins); return; }
        const body = await readBodyJson(req, 2 * 1024 * 1024);
        const result = store.reportClientTask(auth, decodeURIComponent(clientTaskReportMatch[1]), body, ip);
        sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
        return;
      }

      if (method === 'GET' && pathname === '/api/client/team-intel') {
        const auth = store.authenticateBearer(req.headers.authorization);
        if (!auth.ok) { sendJson(req, res, auth.status || 401, auth, allowedCorsOrigins); return; }
        sendJson(req, res, 200, store.getClientTeamIntel(), allowedCorsOrigins);
        return;
      }

      if (method === 'POST' && pathname === '/api/client/flywheel') {
        const auth = store.authenticateBearer(req.headers.authorization);
        if (!auth.ok) { sendJson(req, res, auth.status || 401, auth, allowedCorsOrigins); return; }
        const body = await readBodyJson(req, 4 * 1024 * 1024);
        const samples = Array.isArray(body.samples) ? body.samples : (body.sample ? [body.sample] : []);
        const result = store.ingestClientFlywheel(auth, samples, ip);
        sendJson(req, res, 200, result, allowedCorsOrigins);
        return;
      }

      if (pathname === '/api/llm/v1' || pathname.startsWith('/api/llm/v1/')
          || pathname === '/api/llm/cerebellum/v1' || pathname.startsWith('/api/llm/cerebellum/v1/')) {
        await handleLlmProxy(req, res, pathname, reqUrl);
        return;
      }

      // All /api/admin/* endpoints strictly require an authenticated admin session.
      if (pathname.startsWith('/api/admin/')) {
        const auth = store.authenticateBearer(req.headers.authorization, {
          requiredScope: 'admin',
          requiredRole: 'admin',
        });
        if (!auth.ok) {
          sendJson(req, res, auth.status || 401, auth, allowedCorsOrigins);
          return;
        }
        store._pruneExpiredSessions();

        if (method === 'GET' && pathname === '/api/admin/overview') {
          const normalUsers = store.data.users.filter(u => u.role !== 'admin');
          const clientSessions = store.data.sessions.filter(s => s.scope === 'client');
          const recentFailed = store.data.auditLogs.filter(l => l.event === 'login_failed').length;
          const pendingDevices = store.data.devices.filter(d => d.status === 'pending').length;
          const activityLogsCount = store.data.auditLogs.filter(l => l.category === 'activity').length;
          let llmRequestsToday = 0;
          let llmTokensToday = 0;
          for (const u of store.data.users) {
            const usage = normalizeUserUsage(u.usage);
            llmRequestsToday += usage.todayRequests;
            llmTokensToday += usage.todayTokens;
          }

          const requestOrigin = resolveRequestOrigin(req, trustProxy);
          const publicUrl = configuredPublicUrl || requestOrigin;
          const loopbackOnly = host === '127.0.0.1' || host === 'localhost' || host === '::1';
          const lanUrls = loopbackOnly ? [`http://127.0.0.1:${actualPort}`] : getLanUrls(actualPort);
          const inDocker = isRunningInDocker();
          const preferredUrl = publicUrl || (!inDocker && lanUrls[0]) || requestOrigin || lanUrls[0] || `http://127.0.0.1:${actualPort}`;
          const urls = inDocker
            ? [...new Set([publicUrl, requestOrigin, `http://127.0.0.1:${actualPort}`].filter(Boolean))]
            : [...new Set([publicUrl, ...lanUrls].filter(Boolean))];
          sendJson(req, res, 200, {
            ok: true,
            server: {
              host,
              port: actualPort,
              public_url: publicUrl,
              preferred_url: preferredUrl,
              urls,
              data_dir: store.dataDir,
            },
            stats: {
              total_users: normalUsers.length,
              enabled_users: normalUsers.filter(u => u.enabled).length,
              online_clients: clientSessions.length,
              failed_logins: recentFailed,
              pending_devices: pendingDevices,
              llm_requests_today: llmRequestsToday,
              llm_tokens_today: llmTokensToday,
              activity_logs_count: activityLogsCount,
            },
            admin: sanitizeUser(auth.user),
            policy: sanitizeAdminPolicy(store.data.policy),
          }, allowedCorsOrigins);
          return;
        }

        if (method === 'GET' && pathname === '/api/admin/users') {
          const sessionsByUser = new Map();
          for (const s of store.data.sessions) {
            if (s.scope !== 'client') continue;
            sessionsByUser.set(s.userId, (sessionsByUser.get(s.userId) || 0) + 1);
          }
          const users = store.data.users.map(u => ({
            ...sanitizeUser(u),
            active_sessions: sessionsByUser.get(u.id) || 0,
          }));
          sendJson(req, res, 200, { ok: true, users }, allowedCorsOrigins);
          return;
        }

        if (method === 'POST' && pathname === '/api/admin/users') {
          const body = await readBodyJson(req);
          const result = store.createUser(auth.user, body, ip);
          sendJson(req, res, result.ok ? 201 : (result.status || 400), result, allowedCorsOrigins);
          return;
        }

        if (method === 'POST' && pathname === '/api/admin/users/batch') {
          const body = await readBodyJson(req, 512 * 1024);
          const result = store.createBatchUsers(auth.user, body.users || body.items || [], ip);
          sendJson(req, res, result.ok ? 201 : (result.status || 400), result, allowedCorsOrigins);
          return;
        }

        const userMatch = /^\/api\/admin\/users\/([^/]+)(?:\/(reset-password|kick))?$/.exec(pathname);
        if (userMatch) {
          const userId = decodeURIComponent(userMatch[1]);
          const sub = userMatch[2] || '';
          if (method === 'PUT' && !sub) {
            const body = await readBodyJson(req);
            const result = store.updateUser(auth.user, userId, body, ip);
            sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
            return;
          }
          if (method === 'DELETE' && !sub) {
            const result = store.deleteUser(auth.user, userId, ip);
            sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
            return;
          }
          if (method === 'POST' && sub === 'reset-password') {
            const body = await readBodyJson(req);
            const result = store.resetUserPassword(auth.user, userId, body, ip);
            sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
            return;
          }
          if (method === 'POST' && sub === 'kick') {
            const result = store.kickUserSessions(auth.user, userId, ip);
            sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
            return;
          }
        }

        if (method === 'GET' && pathname === '/api/admin/sessions') {
          const sessions = store.data.sessions.map(s => ({
            token_id: s.tokenId,
            user_id: s.userId,
            username: s.username,
            display_name: s.displayName,
            role: s.role,
            scope: s.scope,
            device_id: s.deviceId,
            device_name: s.deviceName,
            ip: s.ip,
            app_version: s.appVersion,
            created_at: s.createdAt,
            last_heartbeat_at: s.lastHeartbeatAt,
            expires_at: s.expiresAt,
          }));
          sendJson(req, res, 200, { ok: true, sessions }, allowedCorsOrigins);
          return;
        }

        const sessionMatch = /^\/api\/admin\/sessions\/([^/]+)$/.exec(pathname);
        if (method === 'DELETE' && sessionMatch) {
          const tokenId = decodeURIComponent(sessionMatch[1]);
          const result = store.kickSessionById(auth.user, tokenId, ip);
          sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
          return;
        }

        if (method === 'GET' && pathname === '/api/admin/devices') {
          const statusFilter = String(reqUrl.searchParams.get('status') || '').trim();
          let devices = store.data.devices;
          if (statusFilter) devices = devices.filter(d => d.status === statusFilter);
          sendJson(req, res, 200, {
            ok: true,
            devices: devices.map(sanitizeDevice).sort((a, b) => Date.parse(b.last_seen_at || 0) - Date.parse(a.last_seen_at || 0)),
          }, allowedCorsOrigins);
          return;
        }

        const deviceMatch = /^\/api\/admin\/devices\/([^/]+)(?:\/(approve|revoke))?$/.exec(pathname);
        if (deviceMatch) {
          const deviceKey = decodeURIComponent(deviceMatch[1]);
          const sub = deviceMatch[2] || '';
          if (method === 'POST' && sub === 'approve') {
            const result = store.approveDevice(auth.user, deviceKey, ip);
            sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
            return;
          }
          if (method === 'POST' && sub === 'revoke') {
            const result = store.revokeDevice(auth.user, deviceKey, ip);
            sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
            return;
          }
          if (method === 'DELETE' && !sub) {
            const result = store.deleteDevice(auth.user, deviceKey, ip);
            sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
            return;
          }
        }

        if (method === 'GET' && pathname === '/api/admin/policy') {
          sendJson(req, res, 200, { ok: true, policy: sanitizeAdminPolicy(store.data.policy) }, allowedCorsOrigins);
          return;
        }

        if (method === 'PUT' && pathname === '/api/admin/policy') {
          const body = await readBodyJson(req);
          const result = store.updatePolicy(auth.user, body, ip);
          sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
          return;
        }

        if (method === 'POST' && pathname === '/api/admin/policy/test-model') {
          const body = await readBodyJson(req);
          const curMm = store.data.policy.managedModel || {};
          const mainUrl = body.base_url !== undefined ? String(body.base_url || '').trim() : curMm.baseUrl;
          const mainKey = body.api_key !== undefined && String(body.api_key).trim()
            ? String(body.api_key).trim()
            : (body.clear_api_key ? '' : curMm.apiKey);
          const mainModel = body.model !== undefined ? String(body.model || '').trim() : curMm.model;

          const cereUrl = body.cerebellum_base_url !== undefined ? String(body.cerebellum_base_url || '').trim() : curMm.cerebellumBaseUrl;
          const cereKey = body.cerebellum_api_key !== undefined && String(body.cerebellum_api_key).trim()
            ? String(body.cerebellum_api_key).trim()
            : (body.clear_cerebellum_api_key ? '' : (curMm.cerebellumApiKey || mainKey));
          const cereModel = body.cerebellum_model !== undefined ? String(body.cerebellum_model || '').trim() : curMm.cerebellumModel;

          if (!isValidHttpUrl(mainUrl) || !isValidHttpUrl(cereUrl)) {
            sendJson(req, res, 400, { ok: false, code: 'invalid_url', message: '模型服务 URL 格式无效。' }, allowedCorsOrigins);
            return;
          }
          const [mainResult, cerebellumResult] = await Promise.all([
            testUpstreamModelEndpoint(mainUrl, mainKey, mainModel),
            cereUrl ? testUpstreamModelEndpoint(cereUrl, cereKey, cereModel) : Promise.resolve({ configured: false }),
          ]);
          sendJson(req, res, 200, {
            ok: Boolean(mainResult.ok && (!cerebellumResult.configured || cerebellumResult.ok)),
            main: mainResult,
            cerebellum: cerebellumResult,
          }, allowedCorsOrigins);
          return;
        }

        if (method === 'GET' && pathname === '/api/admin/logs') {
          const q = String(reqUrl.searchParams.get('q') || '').trim().toLowerCase();
          const categoryFilter = String(reqUrl.searchParams.get('category') || '').trim();
          const eventFilter = String(reqUrl.searchParams.get('event') || '').trim();
          const offset = Math.max(0, Number(reqUrl.searchParams.get('offset') || 0) || 0);
          const limit = Math.max(1, Math.min(500, Number(reqUrl.searchParams.get('limit') || 200) || 200));
          let logs = store.data.auditLogs;
          if (categoryFilter) logs = logs.filter(l => l.category === categoryFilter);
          if (eventFilter) logs = logs.filter(l => l.event === eventFilter);
          if (q) {
            logs = logs.filter(l =>
              l.username.toLowerCase().includes(q) ||
              l.actor.toLowerCase().includes(q) ||
              l.detail.toLowerCase().includes(q) ||
              l.ip.toLowerCase().includes(q) ||
              l.device.toLowerCase().includes(q));
          }
          const total = logs.length;
          sendJson(req, res, 200, {
            ok: true,
            total,
            offset,
            limit,
            logs: logs.slice(offset, offset + limit),
          }, allowedCorsOrigins);
          return;
        }

        if (method === 'POST' && pathname === '/api/admin/change-password') {
          const body = await readBodyJson(req);
          const result = store.changeOwnPassword(auth.user, {
            oldPassword: body.old_password,
            newPassword: body.new_password,
          }, ip);
          sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
          return;
        }

        if (method === 'GET' && pathname === '/api/admin/backup') {
          sendJson(req, res, 200, { ok: true, backup: store.exportBackup() }, allowedCorsOrigins);
          return;
        }

        if (method === 'POST' && pathname === '/api/admin/restore') {
          const body = await readBodyJson(req, 16 * 1024 * 1024);
          const result = store.restoreBackup(auth.user, body.backup || body, ip);
          sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
          return;
        }

        if (method === 'POST' && pathname === '/api/admin/policy/test-probe') {
          const body = await readBodyJson(req);
          const curPn = normalizeProbeNodePolicy(store.data.policy.probeNode);
          const selected = selectProbeNode(curPn);
          const targetProbeUrl = String(body.probe_url || body.url || selected.url || curPn.default_url || '').trim();
          const targetToken = body.probe_token !== undefined && String(body.probe_token).trim()
            ? String(body.probe_token).trim()
            : (body.token !== undefined && String(body.token).trim()
              ? String(body.token).trim()
              : (selected.token || curPn.default_token || ''));
          const result = await testProbeEndpoint(targetProbeUrl, targetToken);
          sendJson(req, res, 200, result, allowedCorsOrigins);
          return;
        }

        if (method === 'GET' && pathname === '/api/admin/tasks') {
          const st = reqUrl.searchParams.get('status') || '';
          const assignedTo = reqUrl.searchParams.get('assigned_to') || '';
          sendJson(req, res, 200, { ok: true, tasks: store.listTasks({ status: st, assignedTo }) }, allowedCorsOrigins);
          return;
        }

        if (method === 'POST' && pathname === '/api/admin/tasks') {
          const body = await readBodyJson(req);
          const result = store.createTask(auth.user, body, ip);
          sendJson(req, res, result.ok ? 201 : (result.status || 400), result, allowedCorsOrigins);
          return;
        }

        const adminTaskCancelMatch = pathname.match(/^\/api\/admin\/tasks\/([^/]+)\/cancel$/);
        if (method === 'POST' && adminTaskCancelMatch) {
          const result = store.cancelTask(auth.user, decodeURIComponent(adminTaskCancelMatch[1]), ip);
          sendJson(req, res, result.ok ? 200 : (result.status || 404), result, allowedCorsOrigins);
          return;
        }

        const adminTaskDelMatch = pathname.match(/^\/api\/admin\/tasks\/([^/]+)$/);
        if (method === 'DELETE' && adminTaskDelMatch) {
          const result = store.deleteTask(auth.user, decodeURIComponent(adminTaskDelMatch[1]), ip);
          sendJson(req, res, result.ok ? 200 : (result.status || 404), result, allowedCorsOrigins);
          return;
        }

        if (method === 'GET' && pathname === '/api/admin/suppressions') {
          sendJson(req, res, 200, { ok: true, suppressions: store.listSuppressions() }, allowedCorsOrigins);
          return;
        }

        if (method === 'POST' && pathname === '/api/admin/suppressions') {
          const body = await readBodyJson(req);
          const result = store.upsertSuppression(auth.user, body, ip);
          sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
          return;
        }

        const adminSuppDelMatch = pathname.match(/^\/api\/admin\/suppressions\/([^/]+)$/);
        if (method === 'DELETE' && adminSuppDelMatch) {
          const result = store.deleteSuppression(auth.user, decodeURIComponent(adminSuppDelMatch[1]), ip);
          sendJson(req, res, result.ok ? 200 : (result.status || 404), result, allowedCorsOrigins);
          return;
        }

        if (method === 'GET' && pathname === '/api/admin/knowledge') {
          sendJson(req, res, 200, { ok: true, knowledge: store.listKnowledge() }, allowedCorsOrigins);
          return;
        }

        if (method === 'POST' && pathname === '/api/admin/knowledge') {
          const body = await readBodyJson(req);
          const result = store.upsertKnowledge(auth.user, body, ip);
          sendJson(req, res, result.ok ? 200 : (result.status || 400), result, allowedCorsOrigins);
          return;
        }

        const adminKbDelMatch = pathname.match(/^\/api\/admin\/knowledge\/([^/]+)$/);
        if (method === 'DELETE' && adminKbDelMatch) {
          const result = store.deleteKnowledge(auth.user, decodeURIComponent(adminKbDelMatch[1]), ip);
          sendJson(req, res, result.ok ? 200 : (result.status || 404), result, allowedCorsOrigins);
          return;
        }

        if (method === 'GET' && pathname === '/api/admin/flywheel') {
          const verdict = reqUrl.searchParams.get('verdict') || '';
          const limit = reqUrl.searchParams.get('limit') || 50;
          sendJson(req, res, 200, store.getFlywheelSummary({ verdict, limit }), allowedCorsOrigins);
          return;
        }

        if (method === 'GET' && pathname === '/api/admin/flywheel/export') {
          const format = reqUrl.searchParams.get('format') || 'sft';
          const download = reqUrl.searchParams.get('download') === '1';
          const exported = store.exportFlywheel(format);
          if (download) {
            const filename = `rj_model_flywheel_${exported.format}.jsonl`;
            res.writeHead(200, {
              ...corsHeadersFor(req, allowedCorsOrigins),
              ...SECURITY_HEADERS,
              'Content-Type': 'application/x-ndjson; charset=utf-8',
              'Content-Disposition': `attachment; filename="${filename}"`,
            });
            res.end(exported.jsonl);
            return;
          }
          sendJson(req, res, 200, {
            ok: true,
            format: exported.format,
            count: exported.count,
            jsonl: exported.jsonl,
          }, allowedCorsOrigins);
          return;
        }
      }

      sendJson(req, res, 404, { ok: false, code: 'not_found', message: '接口不存在' }, allowedCorsOrigins);
    } catch (error) {
      const status = Number(error?.status) || 500;
      sendJson(req, res, status, { ok: false, code: error?.message || 'server_error', message: String(error?.message || '服务器错误') }, allowedCorsOrigins);
    }
  });

  return {
    store,
    server,
    start() {
      return new Promise((resolve, reject) => {
        server.once('error', reject);
        server.listen(actualPort, host, () => {
          server.removeListener('error', reject);
          const addr = server.address();
          actualPort = typeof addr === 'object' && addr ? addr.port : actualPort;
          const loopbackOnly = host === '127.0.0.1' || host === 'localhost' || host === '::1';
          const lanUrls = loopbackOnly ? [`http://127.0.0.1:${actualPort}`] : getLanUrls(actualPort);
          const urls = [...new Set([configuredPublicUrl, ...lanUrls].filter(Boolean))];
          resolve({
            host,
            port: actualPort,
            publicUrl: configuredPublicUrl,
            preferredUrl: configuredPublicUrl || urls[0] || `http://127.0.0.1:${actualPort}`,
            urls,
            dataDir: store.dataDir,
          });
        });
      });
    },
    stop() {
      clearInterval(sseKeepAliveTimer);
      for (const set of sseClients.values()) {
        for (const res of set) {
          try { res.end(); } catch {}
        }
      }
      sseClients.clear();
      store.dispose();
      return new Promise(resolve => {
        server.close(() => resolve());
      });
    },
    info() {
      const loopbackOnly = host === '127.0.0.1' || host === 'localhost' || host === '::1';
      const lanUrls = loopbackOnly ? [`http://127.0.0.1:${actualPort}`] : getLanUrls(actualPort);
      const urls = [...new Set([configuredPublicUrl, ...lanUrls].filter(Boolean))];
      return {
        host,
        port: actualPort,
        publicUrl: configuredPublicUrl,
        preferredUrl: configuredPublicUrl || urls[0] || `http://127.0.0.1:${actualPort}`,
        urls,
        dataDir: store.dataDir,
      };
    },
  };
}

if (require.main === module) {
  const args = process.argv.slice(2);
  const argVal = (flag, fallback) => {
    const eq = args.find(a => a.startsWith(`${flag}=`));
    if (eq) return eq.slice(flag.length + 1);
    const idx = args.indexOf(flag);
    return idx >= 0 && args[idx + 1] ? args[idx + 1] : fallback;
  };
  const port = Number(argVal('--port', process.env.BBA_CONTROL_PORT || 8900));
  const host = String(argVal('--host', process.env.BBA_CONTROL_HOST || '0.0.0.0'));
  const dataDir = argVal('--data-dir', process.env.BBA_CONTROL_DATA_DIR || path.resolve(__dirname, 'managed-control-data'));
  const publicUrl = argVal('--public-url', process.env.BBA_PUBLIC_URL || '');
  const trustProxy = args.includes('--trust-proxy')
    ? true
    : ['1', 'true', 'yes'].includes(String(process.env.BBA_TRUST_PROXY || '').trim().toLowerCase());
  const corsOrigins = argVal('--cors-origins', process.env.BBA_CORS_ORIGINS || '');
  const instance = createManagedControlServer({ port, host, dataDir, publicUrl, trustProxy, corsOrigins });
  const shutdown = () => {
    instance.stop().finally(() => process.exit(0));
  };
  process.once('SIGINT', shutdown);
  process.once('SIGTERM', shutdown);
  instance.start().then(info => {
    console.log(`[bba-managed-control] listening on ${info.host}:${info.port}`);
    if (publicUrl) console.log(`  Public Console: ${normalizePublicUrl(publicUrl)}/admin`);
    for (const u of info.urls) console.log(`  Admin Console: ${u}/admin`);
  }).catch(err => {
    console.error('[bba-managed-control] failed to start:', err);
    process.exit(1);
  });
}

module.exports = {
  ManagedControlStore,
  createManagedControlServer,
  getLanUrls,
  hashPassword,
  verifyPassword,
  normalizePermissions,
  DEFAULT_PERMISSIONS,
  DEFAULT_POLICY,
};
