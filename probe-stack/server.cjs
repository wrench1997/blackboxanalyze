'use strict';
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const crypto = require('node:crypto');
const { spawn } = require('node:child_process');

const DEFAULT_PORT = 8910;
const DEFAULT_TEMPLATES_DIR = '/data/nuclei-templates';
const DEFAULT_TRIVY_CACHE_DIR = '/data/trivy-cache';
const DEFAULT_TMP_DIR = os.tmpdir();

const FORBIDDEN_NUCLEI_TAGS = new Set([
  'dos',
  'fuzz',
  'bruteforce',
  'intrusive',
  'exploit',
  'code',
  'headless',
  'javascript',
  'file',
]);

const ALLOWED_HYDRA_SERVICES = new Set([
  'ssh', 'ftp', 'http-get', 'http-post-form', 'mysql', 'postgres', 'redis', 'smb', 'rdp', 'telnet', 'vnc',
]);

const ALLOWED_NMAP_SCRIPTS = new Set([
  'banner', 'http-title', 'http-headers', 'ssl-cert', 'smb-os-discovery', 'ssh-hostkey', 'mysql-info', 'redis-info',
]);

const ALLOWED_SEVERITIES = new Set(['info', 'low', 'medium', 'high', 'critical', 'unknown']);

const ALLOWED_SCA_FILENAMES = new Set([
  'package.json',
  'package-lock.json',
  'yarn.lock',
  'pnpm-lock.yaml',
  'pom.xml',
  'build.gradle',
  'build.gradle.kts',
  'gradle.lockfile',
  'requirements.txt',
  'pipfile.lock',
  'poetry.lock',
  'pyproject.toml',
  'go.mod',
  'go.sum',
  'composer.json',
  'composer.lock',
  'gemfile.lock',
  'cargo.lock',
  'packages.lock.json',
]);

const MAX_JSON_BODY_BYTES = 5 * 1024 * 1024;
const MAX_SCA_FILES = 20;
const MAX_SCA_TOTAL_BYTES = 4 * 1024 * 1024;

class ValidationError extends Error {
  constructor(code, message, status = 400) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

function getConfig(env = process.env) {
  const portRaw = Number(env.BBA_PROBE_PORT || DEFAULT_PORT);
  const port = Number.isInteger(portRaw) && portRaw > 0 && portRaw <= 65535 ? portRaw : DEFAULT_PORT;
  const rewriteRaw = env.BBA_REWRITE_LOOPBACK_HOST === undefined
    ? 'host.docker.internal'
    : String(env.BBA_REWRITE_LOOPBACK_HOST || '').trim();
  return {
    port,
    token: String(env.BBA_PROBE_TOKEN || '').trim(),
    rewriteLoopbackHost: rewriteRaw,
    templatesDir: String(env.NUCLEI_TEMPLATES_DIR || DEFAULT_TEMPLATES_DIR).trim(),
    trivyCacheDir: String(env.TRIVY_CACHE_DIR || DEFAULT_TRIVY_CACHE_DIR).trim(),
    tmpDir: String(env.BBA_PROBE_TMP_DIR || DEFAULT_TMP_DIR).trim(),
    oobServer: String(env.BBA_OOB_SERVER || '').trim(),
  };
}

function rewriteTargetForContainer(rawUrl, rewriteHost = 'host.docker.internal') {
  const raw = String(rawUrl || '').trim();
  if (!raw) throw new ValidationError('target_url_required', 'target_url is required');
  if (/[\s\u0000-\u001f\u007f]/.test(raw)) {
    throw new ValidationError('invalid_target_url', 'target_url contains control characters or whitespace');
  }
  let parsed;
  try {
    parsed = new URL(raw);
  } catch {
    throw new ValidationError('invalid_target_url', 'target_url must be a valid http/https URL');
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new ValidationError('unsupported_scheme', 'target_url must use http or https');
  }
  if (parsed.username || parsed.password) {
    throw new ValidationError('credentials_in_url', 'target_url must not contain embedded credentials');
  }
  const hostLower = parsed.hostname.toLowerCase();
  const isLoopback = hostLower === 'localhost'
    || hostLower === '127.0.0.1'
    || hostLower === '[::1]'
    || hostLower === '::1';
  const originalHostHeader = parsed.host;
  if (isLoopback && rewriteHost) {
    const cleanRewrite = String(rewriteHost).trim();
    if (!/^[A-Za-z0-9.-]+$/.test(cleanRewrite)) {
      throw new ValidationError('invalid_rewrite_host', 'invalid loopback rewrite host');
    }
    const portSuffix = parsed.port ? `:${parsed.port}` : '';
    const effectiveUrl = `${parsed.protocol}//${cleanRewrite}${portSuffix}${parsed.pathname}${parsed.search}`;
    return {
      targetUrl: parsed.toString(),
      effectiveUrl,
      originalHostHeader,
      loopbackRewritten: true,
    };
  }
  return {
    targetUrl: parsed.toString(),
    effectiveUrl: parsed.toString(),
    originalHostHeader,
    loopbackRewritten: false,
  };
}

function rewriteHostForContainer(rawHost, rewriteHost = 'host.docker.internal') {
  const host = String(rawHost || '').trim();
  if (!host) throw new ValidationError('host_required', 'host is required');
  if (/[/:@\s\u0000-\u001f\u007f]/.test(host) || !/^[A-Za-z0-9._-]+$/.test(host)) {
    throw new ValidationError('invalid_host', 'host must be a plain hostname or IPv4 address');
  }
  const low = host.toLowerCase();
  const isLoopback = low === 'localhost' || low === '127.0.0.1' || low === '::1';
  if (isLoopback && rewriteHost) {
    const cleanRewrite = String(rewriteHost).trim();
    if (!/^[A-Za-z0-9.-]+$/.test(cleanRewrite)) {
      throw new ValidationError('invalid_rewrite_host', 'invalid loopback rewrite host');
    }
    return { host, effectiveHost: cleanRewrite, loopbackRewritten: true };
  }
  return { host, effectiveHost: host, loopbackRewritten: false };
}

function buildNmapArgs({
  host,
  ports = [],
  profile = 'connect',
  timing = 4,
  scripts = '',
  rewriteLoopbackHost = 'host.docker.internal',
}) {
  const resolved = rewriteHostForContainer(host, rewriteLoopbackHost);
  const portList = Array.isArray(ports)
    ? Array.from(new Set(ports.map(Number).filter(p => Number.isInteger(p) && p >= 1 && p <= 65535))).slice(0, 64)
    : [];
  if (!portList.length) {
    throw new ValidationError('ports_required', 'nmap requires a non-empty array of valid TCP ports (1..65535)');
  }
  const timingClamped = Math.max(2, Math.min(4, Number.isFinite(Number(timing)) ? Math.round(Number(timing)) : 4));
  const prof = String(profile || 'connect').trim().toLowerCase();
  const args = ['-sT', '-Pn', '-n', `--host-timeout`, '60s', `-T${timingClamped}`, '-p', portList.join(','), '-oX', '-'];
  if (prof === 'version') {
    args.push('-sV', '--version-light');
  }
  const cleanScript = String(scripts || '').trim().toLowerCase();
  if (cleanScript) {
    if (!ALLOWED_NMAP_SCRIPTS.has(cleanScript)) {
      throw new ValidationError('script_not_allowed', `nmap script "${cleanScript}" is not in safe allowlist`);
    }
    args.push('--script', cleanScript);
  }
  args.push(resolved.effectiveHost);
  return { args, host: resolved.host, effectiveHost: resolved.effectiveHost, loopbackRewritten: resolved.loopbackRewritten };
}

/**
 * Build the trivy fs invocation for an SCA scan.
 *
 * `--skip-db-update` is not an optimisation, it is required for the scan to work
 * at all: the DB is baked into the image and the container has no egress, so
 * without it trivy blocks trying to reach mirror.gcr.io and the call dies at the
 * 180s timeout with a present-but-unused 1.8 GB cache. Refreshing the DB is an
 * explicit update-feeds action, never a side effect of scanning.
 */
function buildScaArgs({ cacheDir, severities = [], scanDir }) {
  const args = [
    'fs',
    '--format', 'json',
    '--scanners', 'vuln',
    '--quiet',
    '--skip-db-update',
    '--cache-dir', cacheDir,
  ];
  if (severities.length) {
    args.push('--severity', severities.map(s => s.toUpperCase()).join(','));
  }
  args.push(scanDir);
  return args;
}

function buildSqlmapArgs({
  url,
  target_url,
  parameter = '',
  level = 1,
  risk = 1,
  technique = '',
  data = '',
  cookie = '',
  method = '',
  outputDir = '/data/tmp',
  rewriteLoopbackHost = 'host.docker.internal',
}) {
  const target = rewriteTargetForContainer(url || target_url, rewriteLoopbackHost);
  const lvl = Math.max(1, Math.min(3, Number.isFinite(Number(level)) ? Math.round(Number(level)) : 1));
  const rsk = Math.max(1, Math.min(2, Number.isFinite(Number(risk)) ? Math.round(Number(risk)) : 1));
  const args = [
    '-u', target.effectiveUrl,
    '--batch',
    '--disable-coloring',
    '--threads=1',
    '--timeout=15',
    '--retries=1',
    `--level=${lvl}`,
    `--risk=${rsk}`,
    '--output-dir', outputDir,
  ];
  if (target.loopbackRewritten && target.originalHostHeader) {
    args.push('--headers', `Host: ${target.originalHostHeader}`);
  }
  const paramClean = String(parameter || '').trim();
  if (paramClean) {
    if (!/^[A-Za-z0-9_.-]{1,64}$/.test(paramClean)) {
      throw new ValidationError('invalid_parameter', 'sqlmap parameter contains invalid characters');
    }
    args.push('-p', paramClean);
  }
  const techClean = String(technique || '').trim().toUpperCase();
  if (techClean) {
    if (!/^[BEUSTQ]{1,6}$/.test(techClean)) {
      throw new ValidationError('invalid_technique', 'sqlmap technique must consist of characters B,E,U,S,T,Q');
    }
    args.push(`--technique=${techClean}`);
  }
  const mtd = String(method || '').trim().toUpperCase();
  if (mtd) {
    if (!['GET', 'POST', 'PUT', 'DELETE', 'PATCH'].includes(mtd)) {
      throw new ValidationError('invalid_method', `unsupported sqlmap HTTP method "${mtd}"`);
    }
    args.push(`--method=${mtd}`);
  }
  if (data !== undefined && data !== null && String(data).length > 0) {
    args.push('--data', String(data).slice(0, 4096));
  }
  if (cookie !== undefined && cookie !== null && String(cookie).length > 0) {
    if (/[\r\n]/.test(String(cookie))) throw new ValidationError('invalid_cookie', 'cookie contains newline');
    args.push('--cookie', String(cookie).slice(0, 2048));
  }
  return { args, targetUrl: target.targetUrl, effectiveUrl: target.effectiveUrl, loopbackRewritten: target.loopbackRewritten };
}

function buildHydraArgs({
  host,
  port,
  service,
  username = '',
  password = '',
  userFile = '',
  passFile = '',
  tasks = 4,
  rewriteLoopbackHost = 'host.docker.internal',
}) {
  const resolved = rewriteHostForContainer(host, rewriteLoopbackHost);
  const pNum = Number(port);
  if (!Number.isInteger(pNum) || pNum < 1 || pNum > 65535) {
    throw new ValidationError('invalid_port', 'hydra requires a valid integer port (1..65535)');
  }
  const svc = String(service || '').trim().toLowerCase();
  if (!ALLOWED_HYDRA_SERVICES.has(svc)) {
    throw new ValidationError('invalid_service', `unsupported hydra service "${svc}"`);
  }
  const cleanUser = String(username || '').trim();
  const cleanPass = String(password || '');
  if ((!cleanUser && !userFile) || (!cleanPass && !passFile)) {
    throw new ValidationError('credentials_required', 'hydra requires username/userFile and password/passFile');
  }
  const thr = Math.max(1, Math.min(4, Number.isFinite(Number(tasks)) ? Math.round(Number(tasks)) : 4));
  const args = ['-t', String(thr), '-w', '6', '-f', '-s', String(pNum)];
  if (userFile) args.push('-L', userFile);
  else args.push('-l', cleanUser.slice(0, 128));
  if (passFile) args.push('-P', passFile);
  else args.push('-p', cleanPass.slice(0, 128));
  args.push(`${svc}://${resolved.effectiveHost}`);
  return { args, host: resolved.host, effectiveHost: resolved.effectiveHost, loopbackRewritten: resolved.loopbackRewritten };
}

function validateHeaders(headers) {
  if (headers === undefined || headers === null) return {};
  if (typeof headers !== 'object' || Array.isArray(headers)) {
    throw new ValidationError('invalid_headers', 'headers must be an object');
  }
  const entries = Object.entries(headers);
  if (entries.length > 15) {
    throw new ValidationError('too_many_headers', 'at most 15 custom headers allowed');
  }
  const out = {};
  for (const [k, v] of entries) {
    const name = String(k || '').trim();
    if (!/^[A-Za-z0-9-]+$/.test(name)) {
      throw new ValidationError('invalid_header_name', `invalid header name: ${name}`);
    }
    const val = String(v ?? '');
    if (/[\r\n\u0000]/.test(val) || val.length > 2048) {
      throw new ValidationError('invalid_header_value', `invalid value for header ${name}`);
    }
    out[name] = val;
  }
  return out;
}

function validateCveIds(list) {
  if (list === undefined || list === null) return [];
  if (!Array.isArray(list)) {
    throw new ValidationError('invalid_cve_ids', 'cve_ids must be an array');
  }
  if (list.length > 20) {
    throw new ValidationError('too_many_cves', 'at most 20 cve_ids per request');
  }
  const out = [];
  const seen = new Set();
  for (const item of list) {
    const id = String(item || '').trim().toUpperCase();
    if (!/^CVE-\d{4}-\d{4,7}$/.test(id)) {
      throw new ValidationError('invalid_cve_id', `invalid CVE id: ${String(item || '')}`);
    }
    if (!seen.has(id)) {
      seen.add(id);
      out.push(id);
    }
  }
  return out;
}

function validateTags(list) {
  if (list === undefined || list === null) return [];
  if (!Array.isArray(list)) {
    throw new ValidationError('invalid_tags', 'tags must be an array');
  }
  if (list.length > 10) {
    throw new ValidationError('too_many_tags', 'at most 10 tags per request');
  }
  const out = [];
  const seen = new Set();
  for (const item of list) {
    const tag = String(item || '').trim().toLowerCase();
    if (!/^[a-z0-9][a-z0-9_-]{0,40}$/.test(tag)) {
      throw new ValidationError('invalid_tag', `invalid tag: ${String(item || '')}`);
    }
    if (FORBIDDEN_NUCLEI_TAGS.has(tag)) {
      throw new ValidationError('forbidden_tag', `tag "${tag}" is disabled by safety policy`);
    }
    if (!seen.has(tag)) {
      seen.add(tag);
      out.push(tag);
    }
  }
  return out;
}

function validateSeverities(list) {
  if (list === undefined || list === null) return [];
  if (!Array.isArray(list)) {
    throw new ValidationError('invalid_severity', 'severity must be an array');
  }
  const out = [];
  const seen = new Set();
  for (const item of list) {
    const s = String(item || '').trim().toLowerCase();
    if (!ALLOWED_SEVERITIES.has(s)) {
      throw new ValidationError('invalid_severity', `unsupported severity: ${String(item || '')}`);
    }
    if (!seen.has(s)) {
      seen.add(s);
      out.push(s);
    }
  }
  return out;
}

function validateScaPath(relPath) {
  const raw = String(relPath || '').trim();
  if (!raw || raw.includes('\u0000') || raw.includes('\\') || raw.startsWith('/') || /^[A-Za-z]:/.test(raw)) {
    throw new ValidationError('invalid_file_path', `unsafe SCA file path: ${raw}`);
  }
  const parts = raw.split('/');
  if (parts.length > 8 || parts.some(p => !p || p === '.' || p === '..')) {
    throw new ValidationError('invalid_file_path', `invalid relative SCA path: ${raw}`);
  }
  const base = parts[parts.length - 1];
  const lowerBase = base.toLowerCase();
  const allowed = ALLOWED_SCA_FILENAMES.has(lowerBase) || lowerBase.endsWith('.csproj');
  if (!allowed) {
    throw new ValidationError('unsupported_manifest', `unsupported manifest/lockfile: ${base}`);
  }
  return parts.join('/');
}

function buildHttpxArgs({
  effectiveUrl,
  originalHostHeader,
  loopbackRewritten,
  headers = {},
  timeoutSec = 10,
  followRedirects = true,
}) {
  const clampedTimeout = Math.max(3, Math.min(30, Number(timeoutSec) || 10));
  const args = [
    '-u', effectiveUrl,
    '-json',
    '-silent',
    '-no-color',
    '-title',
    '-tech-detect',
    '-status-code',
    '-content-type',
    '-web-server',
    '-tls-grab',
    '-ip',
    '-timeout', String(clampedTimeout),
    '-retries', '1',
    '-disable-update-check',
  ];
  if (followRedirects !== false) {
    args.push('-follow-redirects');
  }
  const mergedHeaders = Object.assign({}, headers);
  const hasHostHeader = Object.keys(mergedHeaders).some(k => k.toLowerCase() === 'host');
  if (loopbackRewritten && !hasHostHeader && originalHostHeader) {
    mergedHeaders.Host = originalHostHeader;
  }
  for (const [k, v] of Object.entries(mergedHeaders)) {
    args.push('-H', `${k}: ${v}`);
  }
  return args;
}

function buildNucleiArgs({
  effectiveUrl,
  originalHostHeader,
  loopbackRewritten,
  templatesDir,
  cveIds = [],
  tags = [],
  severities = [],
  headers = {},
  timeoutSec = 10,
  rateLimit = 15,
  allowOob = false,
  oobServer = '',
}) {
  const clampedReqTimeout = Math.max(3, Math.min(30, Number(timeoutSec) || 10));
  const clampedRate = Math.max(1, Math.min(50, Number(rateLimit) || 15));
  const args = [
    '-u', effectiveUrl,
    '-t', templatesDir,
    '-etags', 'dos,fuzz,bruteforce,intrusive',
    '-pt', 'http,ssl,dns',
    '-jsonl',
    '-silent',
    '-nc',
    '-disable-update-check',
    '-timeout', String(clampedReqTimeout),
    '-rate-limit', String(clampedRate),
    '-concurrency', '10',
  ];
  if (cveIds.length) {
    args.push('-id', Array.from(new Set(cveIds)).join(','));
  }
  if (tags.length) {
    args.push('-tags', Array.from(new Set(tags)).join(','));
  }
  if (severities.length) {
    args.push('-severity', severities.join(','));
  }
  if (allowOob && oobServer) {
    args.push('-iserver', oobServer);
  } else {
    args.push('-no-interactsh');
  }
  const mergedHeaders = Object.assign({}, headers);
  const hasHostHeader = Object.keys(mergedHeaders).some(k => k.toLowerCase() === 'host');
  if (loopbackRewritten && !hasHostHeader && originalHostHeader) {
    mergedHeaders.Host = originalHostHeader;
  }
  for (const [k, v] of Object.entries(mergedHeaders)) {
    args.push('-H', `${k}: ${v}`);
  }
  return args;
}

function spawnCommand(bin, args, options = {}) {
  const timeoutMs = Math.max(1000, Number(options.timeoutMs) || 60000);
  const maxOutputBytes = Math.max(65536, Number(options.maxOutputBytes) || 2 * 1024 * 1024);
  return new Promise((resolve) => {
    const start = Date.now();
    let stdout = '';
    let stderr = '';
    let timedOut = false;
    let settled = false;

    const child = spawn(bin, args, {
      shell: false,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: options.env || process.env,
    });

    const timer = setTimeout(() => {
      timedOut = true;
      try { child.kill('SIGKILL'); } catch {}
    }, timeoutMs);

    child.stdout.on('data', (chunk) => {
      if (stdout.length < maxOutputBytes) {
        stdout += chunk.toString('utf8');
      }
    });
    child.stderr.on('data', (chunk) => {
      if (stderr.length < maxOutputBytes) {
        stderr += chunk.toString('utf8');
      }
    });
    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve({
        ok: false,
        code: null,
        timedOut,
        error: err.message,
        stdout,
        stderr,
        elapsedMs: Date.now() - start,
      });
    });
    child.on('close', (code) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve({
        ok: !timedOut && code === 0,
        code,
        timedOut,
        stdout,
        stderr,
        elapsedMs: Date.now() - start,
      });
    });
  });
}

function parseJsonLines(raw) {
  const rows = [];
  for (const line of String(raw || '').split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed.startsWith('{')) continue;
    try {
      rows.push(JSON.parse(trimmed));
    } catch {}
  }
  return rows;
}

function countTemplates(dir) {
  try {
    if (!fs.existsSync(dir)) return { present: false, yaml_count: 0 };
    let count = 0;
    const queue = [{ p: dir, depth: 0 }];
    while (queue.length && count < 20000) {
      const cur = queue.pop();
      let entries;
      try {
        entries = fs.readdirSync(cur.p, { withFileTypes: true });
      } catch {
        continue;
      }
      for (const ent of entries) {
        if (ent.name.startsWith('.')) continue;
        const full = path.join(cur.p, ent.name);
        if (ent.isDirectory()) {
          if (cur.depth < 6) queue.push({ p: full, depth: cur.depth + 1 });
        } else if (ent.isFile() && (ent.name.endsWith('.yaml') || ent.name.endsWith('.yml'))) {
          count += 1;
        }
      }
    }
    return { present: count > 0, yaml_count: count };
  } catch {
    return { present: false, yaml_count: 0 };
  }
}

function hasTrivyDb(cacheDir) {
  try {
    const dbFile = path.join(cacheDir, 'db', 'trivy.db');
    if (fs.existsSync(dbFile)) {
      const st = fs.statSync(dbFile);
      return { present: st.size > 0, size_bytes: st.size };
    }
  } catch {}
  return { present: false, size_bytes: 0 };
}

function extractEngineVersion(runRes) {
  const raw = `${runRes.stdout || ''}\n${runRes.stderr || ''}`.replace(/\x1b\[[0-9;]*m/g, '');
  const match = raw.match(/(?:Current Version|Nuclei Engine Version|Version):\s*([^\s]+)/i);
  if (match && match[1]) return match[1].trim();
  const firstNonEmpty = raw.split(/\r?\n/).map(s => s.trim()).find(Boolean);
  return firstNonEmpty || null;
}

async function detectEngineVersions(cfg) {
  const [httpxRes, nucleiRes, trivyRes, nmapRes, sqlmapRes, hydraRes] = await Promise.all([
    spawnCommand('httpx', ['-version'], { timeoutMs: 8000 }),
    spawnCommand('nuclei', ['-version'], { timeoutMs: 8000 }),
    spawnCommand('trivy', ['--version'], { timeoutMs: 8000 }),
    spawnCommand('nmap', ['--version'], { timeoutMs: 8000 }),
    spawnCommand('sqlmap', ['--version'], { timeoutMs: 8000 }),
    spawnCommand('hydra', ['-h'], { timeoutMs: 8000 }),
  ]);
  const httpxVer = extractEngineVersion(httpxRes);
  const nucleiVer = extractEngineVersion(nucleiRes);
  const trivyVer = extractEngineVersion(trivyRes);
  const nmapVer = extractEngineVersion(nmapRes);
  const sqlmapVer = extractEngineVersion(sqlmapRes);
  const hydraVer = extractEngineVersion(hydraRes);
  return {
    httpx: { available: Boolean(httpxRes.ok || httpxVer), version: httpxVer },
    nuclei: {
      available: Boolean(nucleiRes.ok || nucleiVer),
      version: nucleiVer,
      templates_dir: cfg.templatesDir,
    },
    trivy: {
      available: Boolean(trivyRes.ok || trivyVer),
      version: trivyVer,
      cache_dir: cfg.trivyCacheDir,
    },
    nmap: { available: Boolean(nmapRes.ok || nmapVer), version: nmapVer },
    sqlmap: { available: Boolean(sqlmapRes.ok || sqlmapVer), version: sqlmapVer },
    hydra: { available: Boolean(hydraVer), version: hydraVer },
  };
}

function checkBearerAuth(req, expectedToken) {
  if (!expectedToken) return true;
  const auth = String(req.headers.authorization || '');
  if (!auth.startsWith('Bearer ')) return false;
  const got = Buffer.from(auth.slice(7).trim(), 'utf8');
  const exp = Buffer.from(expectedToken, 'utf8');
  if (got.length !== exp.length) return false;
  return crypto.timingSafeEqual(got, exp);
}

function readJsonBody(req, maxBytes = MAX_JSON_BODY_BYTES) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    req.on('data', (chunk) => {
      total += chunk.length;
      if (total > maxBytes) {
        reject(new ValidationError('payload_too_large', `request body exceeds ${maxBytes} bytes`, 413));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      const text = Buffer.concat(chunks).toString('utf8').trim();
      if (!text) {
        resolve({});
        return;
      }
      try {
        const parsed = JSON.parse(text);
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
          reject(new ValidationError('invalid_json_object', 'request body must be a JSON object'));
          return;
        }
        resolve(parsed);
      } catch {
        reject(new ValidationError('invalid_json', 'malformed JSON request body'));
      }
    });
    req.on('error', (err) => reject(new ValidationError('read_error', err.message, 400)));
  });
}

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
  });
  res.end(body);
}

function createProbeServer(customCfg) {
  const cfg = customCfg || getConfig();
  let versionCachePromise = null;
  let updateFeedsInFlight = null;

  function getCachedEngineVersions() {
    if (!versionCachePromise) {
      versionCachePromise = detectEngineVersions(cfg);
    }
    return versionCachePromise;
  }

  async function handleHealth() {
    const engines = await getCachedEngineVersions();
    const tplStats = countTemplates(cfg.templatesDir);
    const trivyStats = hasTrivyDb(cfg.trivyCacheDir);
    return {
      ok: true,
      service: 'bba-probe-worker',
      version: '1.0.0',
      port: cfg.port,
      auth_required: Boolean(cfg.token),
      loopback_rewrite_host: cfg.rewriteLoopbackHost || null,
      oob_configured: Boolean(cfg.oobServer),
      engines: {
        httpx: engines.httpx,
        nuclei: Object.assign({}, engines.nuclei, tplStats),
        trivy: Object.assign({}, engines.trivy, { db_present: trivyStats.present, db_size_bytes: trivyStats.size_bytes }),
        nmap: engines.nmap,
        sqlmap: engines.sqlmap,
        hydra: engines.hydra,
      },
    };
  }

  async function handleFingerprint(body) {
    const target = rewriteTargetForContainer(body.target_url, cfg.rewriteLoopbackHost);
    const headers = validateHeaders(body.headers);
    const args = buildHttpxArgs({
      effectiveUrl: target.effectiveUrl,
      originalHostHeader: target.originalHostHeader,
      loopbackRewritten: target.loopbackRewritten,
      headers,
      timeoutSec: body.timeout_sec,
      followRedirects: body.follow_redirects,
    });
    const run = await spawnCommand('httpx', args, { timeoutMs: 45000 });
    const rows = parseJsonLines(run.stdout);
    const row = rows[0] || null;
    if (!row && !run.ok) {
      return {
        ok: false,
        refused: run.timedOut ? 'probe_timeout' : 'httpx_failed',
        detail: (run.stderr || run.error || 'httpx returned no fingerprint data').slice(0, 400),
        target_url: target.targetUrl,
        effective_url: target.effectiveUrl,
        loopback_rewritten: target.loopbackRewritten,
        elapsed_ms: run.elapsedMs,
      };
    }
    if (!row) {
      return {
        ok: true,
        target_url: target.targetUrl,
        effective_url: target.effectiveUrl,
        loopback_rewritten: target.loopbackRewritten,
        reachable: false,
        status_code: null,
        title: null,
        webserver: null,
        content_type: null,
        technologies: [],
        tls: null,
        final_url: null,
        elapsed_ms: run.elapsedMs,
      };
    }
    return {
      ok: true,
      target_url: target.targetUrl,
      effective_url: target.effectiveUrl,
      loopback_rewritten: target.loopbackRewritten,
      reachable: true,
      status_code: typeof row.status_code === 'number' ? row.status_code : null,
      title: row.title || null,
      webserver: row.webserver || null,
      content_type: row.content_type || null,
      content_length: typeof row.content_length === 'number' ? row.content_length : null,
      technologies: Array.isArray(row.tech) ? row.tech : [],
      host_ip: row.host || null,
      final_url: row.final_url || row.url || target.effectiveUrl,
      tls: row.tls || null,
      elapsed_ms: run.elapsedMs,
    };
  }

  async function handleCveVerify(body) {
    const target = rewriteTargetForContainer(body.target_url, cfg.rewriteLoopbackHost);
    const headers = validateHeaders(body.headers);
    const cveIds = validateCveIds(body.cve_ids);
    const tags = validateTags(body.tags);
    const severities = validateSeverities(body.severity);

    if (cveIds.length === 0 && tags.length === 0) {
      throw new ValidationError('filter_required', 'cve_ids or tags must be specified for bounded CVE verification');
    }

    const tplStats = countTemplates(cfg.templatesDir);
    if (!tplStats.present) {
      return {
        ok: true,
        target_url: target.targetUrl,
        effective_url: target.effectiveUrl,
        loopback_rewritten: target.loopbackRewritten,
        verdict: 'inconclusive',
        reason: 'templates_not_initialized',
        hint: 'Nuclei templates directory is empty; call POST /api/probe/update-feeds first.',
        matched_count: 0,
        findings: [],
        elapsed_ms: 0,
      };
    }

    const timeoutMs = Math.max(15000, Math.min(180000, (Number(body.timeout_sec) || 60) * 1000));
    const args = buildNucleiArgs({
      effectiveUrl: target.effectiveUrl,
      originalHostHeader: target.originalHostHeader,
      loopbackRewritten: target.loopbackRewritten,
      templatesDir: cfg.templatesDir,
      cveIds,
      tags,
      severities,
      headers,
      timeoutSec: Math.min(30, Math.max(5, Number(body.request_timeout_sec) || 10)),
      rateLimit: body.rate_limit,
      allowOob: body.allow_oob === true,
      oobServer: cfg.oobServer,
    });

    const run = await spawnCommand('nuclei', args, { timeoutMs });
    const rows = parseJsonLines(run.stdout);
    const findings = rows.slice(0, 100).map((r) => ({
      template_id: r['template-id'] || null,
      name: r.info && r.info.name ? r.info.name : null,
      severity: r.info && r.info.severity ? r.info.severity : null,
      description: r.info && r.info.description ? String(r.info.description).slice(0, 500) : null,
      tags: r.info && Array.isArray(r.info.tags) ? r.info.tags : [],
      cve_ids: r.info && r.info.classification && Array.isArray(r.info.classification['cve-id'])
        ? r.info.classification['cve-id']
        : [],
      matched_at: r['matched-at'] || r.matched || null,
      matcher_name: r['matcher-name'] || null,
      extracted_results: Array.isArray(r['extracted-results']) ? r['extracted-results'].slice(0, 10) : [],
      curl_command: undefined,
    }));

    const noMatchingSafeTemplates = !run.ok && /no templates provided for scan/i.test(`${run.stderr || ''}\n${run.stdout || ''}`);
    let verdict = 'not_found';
    if (findings.length > 0) {
      verdict = 'confirmed';
    } else if (!run.ok) {
      verdict = 'inconclusive';
    }

    let reason = null;
    let hint;
    if (verdict === 'inconclusive') {
      if (run.timedOut) {
        reason = 'scan_timeout';
      } else if (noMatchingSafeTemplates) {
        reason = 'no_matching_safe_templates';
        hint = '未匹配到符合安全策略的模板（该 CVE 可能暂无官方模板，或因包含 intrusive/dos/fuzz 标签被安全策略屏蔽）。';
      } else {
        reason = 'scanner_error';
      }
    }

    return {
      ok: true,
      target_url: target.targetUrl,
      effective_url: target.effectiveUrl,
      loopback_rewritten: target.loopbackRewritten,
      verdict,
      reason,
      hint,
      matched_count: findings.length,
      templates_loaded: tplStats.yaml_count,
      filters: { cve_ids: cveIds, tags, severity: severities },
      findings,
      elapsed_ms: run.elapsedMs,
      stderr_excerpt: !run.ok ? String(run.stderr || '').slice(0, 400) : undefined,
    };
  }

  async function handleScaScan(body) {
    if (!Array.isArray(body.files) || body.files.length === 0) {
      throw new ValidationError('files_required', 'files array is required for sca-scan');
    }
    if (body.files.length > MAX_SCA_FILES) {
      throw new ValidationError('too_many_files', `at most ${MAX_SCA_FILES} manifest files per scan`);
    }
    const severities = validateSeverities(body.severity);

    const validatedFiles = [];
    let totalBytes = 0;
    for (const entry of body.files) {
      if (!entry || typeof entry !== 'object') {
        throw new ValidationError('invalid_file_entry', 'each file entry must be { path, content }');
      }
      const rel = validateScaPath(entry.path);
      const content = String(entry.content ?? '');
      totalBytes += Buffer.byteLength(content, 'utf8');
      if (totalBytes > MAX_SCA_TOTAL_BYTES) {
        throw new ValidationError('sca_payload_too_large', 'total manifest content exceeds 4 MB');
      }
      validatedFiles.push({ rel, content });
    }

    fs.mkdirSync(cfg.tmpDir, { recursive: true });
    const scanDir = fs.mkdtempSync(path.join(cfg.tmpDir, 'bba-sca-'));
    try {
      for (const f of validatedFiles) {
        const dest = path.join(scanDir, f.rel);
        const resolved = path.resolve(dest);
        if (!resolved.startsWith(path.resolve(scanDir) + path.sep)) {
          throw new ValidationError('path_escape', 'resolved file escapes scan directory');
        }
        fs.mkdirSync(path.dirname(resolved), { recursive: true });
        fs.writeFileSync(resolved, f.content, 'utf8');
      }

      const args = buildScaArgs({ cacheDir: cfg.trivyCacheDir, severities, scanDir });

      const run = await spawnCommand('trivy', args, { timeoutMs: 180000, maxOutputBytes: 10 * 1024 * 1024 });
      if (!run.ok) {
        return {
          ok: false,
          refused: run.timedOut ? 'sca_timeout' : 'trivy_failed',
          detail: (run.stderr || run.error || 'trivy fs scan failed').slice(0, 600),
          elapsed_ms: run.elapsedMs,
        };
      }

      let parsed = {};
      try {
        parsed = JSON.parse(run.stdout || '{}');
      } catch {
        return {
          ok: false,
          refused: 'trivy_invalid_output',
          detail: 'trivy returned malformed JSON output',
          elapsed_ms: run.elapsedMs,
        };
      }

      const findings = [];
      const bySeverity = { critical: 0, high: 0, medium: 0, low: 0, unknown: 0 };
      const results = Array.isArray(parsed.Results) ? parsed.Results : [];
      for (const r of results) {
        const target = r.Target || '';
        const vulns = Array.isArray(r.Vulnerabilities) ? r.Vulnerabilities : [];
        for (const v of vulns) {
          const sev = String(v.Severity || 'UNKNOWN').toLowerCase();
          bySeverity[sev] = (bySeverity[sev] || 0) + 1;
          if (findings.length < 200) {
            findings.push({
              target,
              cve_id: v.VulnerabilityID || null,
              package_name: v.PkgName || null,
              installed_version: v.InstalledVersion || null,
              fixed_version: v.FixedVersion || null,
              severity: sev,
              title: v.Title || null,
              primary_url: v.PrimaryURL || null,
            });
          }
        }
      }

      const totalVulns = Object.values(bySeverity).reduce((a, b) => a + b, 0);
      return {
        ok: true,
        files_scanned: validatedFiles.map(f => f.rel),
        total_vulnerabilities: totalVulns,
        by_severity: bySeverity,
        findings,
        truncated: totalVulns > findings.length,
        elapsed_ms: run.elapsedMs,
      };
    } finally {
      try { fs.rmSync(scanDir, { recursive: true, force: true }); } catch {}
    }
  }

  async function handleUpdateFeeds(body) {
    if (updateFeedsInFlight) return updateFeedsInFlight;
    const targetsRaw = Array.isArray(body.targets) && body.targets.length
      ? body.targets.map(t => String(t || '').trim().toLowerCase())
      : ['nuclei', 'trivy'];
    const invalid = targetsRaw.filter(t => t !== 'nuclei' && t !== 'trivy');
    if (invalid.length) {
      throw new ValidationError('invalid_feed_target', `unsupported update target: ${invalid.join(', ')}`);
    }

    updateFeedsInFlight = (async () => {
      const report = { ok: true, results: {} };
      if (targetsRaw.includes('nuclei')) {
        fs.mkdirSync(cfg.templatesDir, { recursive: true });
        let run = await spawnCommand(
          'nuclei',
          ['-ut', '-ud', cfg.templatesDir, '-v', '-nc'],
          { timeoutMs: 900000 }
        );
        let tplStats = countTemplates(cfg.templatesDir);
        if (!tplStats.present) {
          const gitDir = path.join(cfg.templatesDir, '.git');
          if (fs.existsSync(gitDir)) {
            run = await spawnCommand('git', ['-C', cfg.templatesDir, 'pull', '--ff-only'], { timeoutMs: 900000 });
          } else {
            run = await spawnCommand(
              'git',
              ['clone', '--depth', '1', 'https://github.com/projectdiscovery/nuclei-templates.git', cfg.templatesDir],
              { timeoutMs: 900000 }
            );
          }
          tplStats = countTemplates(cfg.templatesDir);
        }
        report.results.nuclei = {
          ok: Boolean(run.ok || tplStats.present),
          elapsed_ms: run.elapsedMs,
          templates_present: tplStats.present,
          yaml_count: tplStats.yaml_count,
          detail: (run.stdout || run.stderr || '').slice(-400),
        };
      }
      if (targetsRaw.includes('trivy')) {
        fs.mkdirSync(cfg.trivyCacheDir, { recursive: true });
        const run = await spawnCommand(
          'trivy',
          ['image', '--download-db-only', '--timeout', '15m', '--cache-dir', cfg.trivyCacheDir],
          { timeoutMs: 900000 }
        );
        const dbStats = hasTrivyDb(cfg.trivyCacheDir);
        report.results.trivy = {
          ok: Boolean(run.ok && dbStats.present),
          elapsed_ms: run.elapsedMs,
          db_present: dbStats.present,
          db_size_bytes: dbStats.size_bytes,
          detail: (run.stdout || run.stderr || '').slice(-400),
        };
      }
      versionCachePromise = null;
      report.ok = Object.values(report.results).every(r => r && r.ok);
      return report;
    })();

    try {
      return await updateFeedsInFlight;
    } finally {
      updateFeedsInFlight = null;
    }
  }

  async function handleToolkitRun(body) {
    const tool = String(body.tool || '').trim().toLowerCase();
    const timeoutMs = Math.max(5000, Math.min(180000, Number(body.timeout_ms) || 120000));
    const cleanupPaths = [];
    try {
      let bin = '';
      let args = [];
      let effectiveTarget = '';
      let loopbackRewritten = false;

      if (tool === 'nmap') {
        bin = 'nmap';
        const built = buildNmapArgs({
          host: body.host,
          ports: body.ports,
          profile: body.profile,
          timing: body.timing,
          scripts: body.scripts,
          rewriteLoopbackHost: cfg.rewriteLoopbackHost,
        });
        args = built.args;
        effectiveTarget = built.effectiveHost;
        loopbackRewritten = built.loopbackRewritten;
      } else if (tool === 'sqlmap') {
        bin = 'sqlmap';
        fs.mkdirSync(cfg.tmpDir, { recursive: true });
        const sqlmapOutDir = fs.mkdtempSync(path.join(cfg.tmpDir, 'bba-sqlmap-'));
        cleanupPaths.push(sqlmapOutDir);
        const built = buildSqlmapArgs({
          url: body.url,
          target_url: body.target_url,
          parameter: body.parameter,
          level: body.level,
          risk: body.risk,
          technique: body.technique,
          data: body.data,
          cookie: body.cookie,
          method: body.method,
          outputDir: sqlmapOutDir,
          rewriteLoopbackHost: cfg.rewriteLoopbackHost,
        });
        args = built.args;
        effectiveTarget = built.effectiveUrl;
        loopbackRewritten = built.loopbackRewritten;
      } else if (tool === 'hydra') {
        bin = 'hydra';
        fs.mkdirSync(cfg.tmpDir, { recursive: true });
        const hydraDir = fs.mkdtempSync(path.join(cfg.tmpDir, 'bba-hydra-'));
        cleanupPaths.push(hydraDir);
        let userFile = '';
        let passFile = '';
        if (Array.isArray(body.users) && body.users.length) {
          userFile = path.join(hydraDir, 'users.txt');
          fs.writeFileSync(userFile, body.users.slice(0, 20).map(s => String(s || '').trim()).filter(Boolean).join('\n') + '\n', 'utf8');
        }
        if (Array.isArray(body.passwords) && body.passwords.length) {
          passFile = path.join(hydraDir, 'passwords.txt');
          fs.writeFileSync(passFile, body.passwords.slice(0, 30).map(s => String(s || '').trim()).filter(Boolean).join('\n') + '\n', 'utf8');
        }
        const built = buildHydraArgs({
          host: body.host,
          port: body.port,
          service: body.service,
          username: body.username,
          password: body.password,
          userFile,
          passFile,
          tasks: body.tasks,
          rewriteLoopbackHost: cfg.rewriteLoopbackHost,
        });
        args = built.args;
        effectiveTarget = built.effectiveHost;
        loopbackRewritten = built.loopbackRewritten;
      } else {
        throw new ValidationError('unsupported_toolkit_tool', 'tool must be one of nmap, sqlmap, hydra');
      }

      const run = await spawnCommand(bin, args, { timeoutMs, maxOutputBytes: 512 * 1024 });
      const rawOut = `${run.stdout || ''}${run.stderr ? `\n${run.stderr}` : ''}`.trim();
      const maxLen = 262144;
      return {
        ok: Boolean(run.ok || (tool === 'hydra' && /login:/i.test(rawOut))),
        tool,
        execution_mode: 'docker_probe',
        effective_target: effectiveTarget,
        loopback_rewritten: loopbackRewritten,
        timed_out: Boolean(run.timedOut),
        truncated: rawOut.length > maxLen,
        exit_code: run.code,
        elapsed_ms: run.elapsedMs,
        output: rawOut.slice(0, maxLen),
      };
    } finally {
      for (const p of cleanupPaths) {
        try { fs.rmSync(p, { recursive: true, force: true }); } catch {}
      }
    }
  }

  const server = http.createServer(async (req, res) => {
    try {
      if (req.method === 'OPTIONS') {
        res.writeHead(204, {
          'Access-Control-Allow-Origin': '*',
          'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
          'Access-Control-Allow-Headers': 'Content-Type, Authorization',
        });
        res.end();
        return;
      }

      const urlObj = new URL(req.url || '/', `http://127.0.0.1:${cfg.port}`);
      const pathname = urlObj.pathname;

      if (req.method === 'GET' && pathname === '/api/probe/health') {
        const health = await handleHealth();
        sendJson(res, 200, health);
        return;
      }

      if (!checkBearerAuth(req, cfg.token)) {
        sendJson(res, 401, { ok: false, refused: 'unauthorized', detail: 'missing or invalid probe bearer token' });
        return;
      }

      if (req.method !== 'POST') {
        sendJson(res, 405, { ok: false, refused: 'method_not_allowed', detail: 'method not allowed' });
        return;
      }

      const body = await readJsonBody(req);
      let out;
      switch (pathname) {
        case '/api/probe/fingerprint':
          out = await handleFingerprint(body);
          break;
        case '/api/probe/cve-verify':
          out = await handleCveVerify(body);
          break;
        case '/api/probe/sca-scan':
          out = await handleScaScan(body);
          break;
        case '/api/probe/update-feeds':
          out = await handleUpdateFeeds(body);
          break;
        case '/api/probe/toolkit-run':
          out = await handleToolkitRun(body);
          break;
        default:
          sendJson(res, 404, { ok: false, refused: 'not_found', detail: `unknown route: ${pathname}` });
          return;
      }
      sendJson(res, 200, out);
    } catch (err) {
      if (err instanceof ValidationError) {
        sendJson(res, err.status || 400, { ok: false, refused: err.code, detail: err.message });
        return;
      }
      sendJson(res, 500, { ok: false, refused: 'internal_error', detail: String(err && err.message || err).slice(0, 400) });
    }
  });

  return server;
}

if (require.main === module) {
  const cfg = getConfig();
  const server = createProbeServer(cfg);
  server.listen(cfg.port, '0.0.0.0', () => {
    console.log(`[bba-probe-worker] listening on 0.0.0.0:${cfg.port} (auth=${Boolean(cfg.token)}, loopback_rewrite=${cfg.rewriteLoopbackHost || 'off'})`);
  });
}

module.exports = {
  FORBIDDEN_NUCLEI_TAGS,
  ALLOWED_SEVERITIES,
  ALLOWED_SCA_FILENAMES,
  ALLOWED_HYDRA_SERVICES,
  ALLOWED_NMAP_SCRIPTS,
  ValidationError,
  getConfig,
  rewriteTargetForContainer,
  rewriteHostForContainer,
  validateHeaders,
  validateCveIds,
  validateTags,
  validateSeverities,
  validateScaPath,
  buildHttpxArgs,
  buildNucleiArgs,
  buildNmapArgs,
  buildSqlmapArgs,
  buildHydraArgs,
  buildScaArgs,
  createProbeServer,
};
