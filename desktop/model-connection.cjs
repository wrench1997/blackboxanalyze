'use strict';

// Resolve the model connection the operator already saved, so a fresh start works
// with no typing. The Tauri build stores the API key in the Windows Credential
// Manager under `BlackboxAnalyze/Tauri/model/<baseUrl>`; this module reads that
// same entry (the user's own credential, written by this product) and writes the
// provider overlay the DSH kernel needs. The key is never logged or returned to
// the renderer: callers get it only as an environment value for the kernel.

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execFile } = require('node:child_process');

const PREFIX = 'BlackboxAnalyze/Tauri/model/';

// Under Electron the inherited stdio can leave these helpers waiting on a pipe that
// never closes, so every child gets its own ignored stdio and a hard timeout. The
// audit must never hang the main process just to read a saved credential.
function run(file, args, timeoutMs = 15000) {
  return new Promise((resolve, reject) => {
    execFile(file, args, {
      windowsHide: true, timeout: timeoutMs, maxBuffer: 1 << 20,
      stdio: ['ignore', 'pipe', 'ignore'],
    }, (error, stdout) => {
      if (error) reject(error); else resolve(String(stdout));
    });
  });
}

function validBaseUrl(value) {
  if (typeof value !== 'string' || !value.trim() || value.length > 2048) return null;
  let url;
  try { url = new URL(value.trim()); } catch { return null; }
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) return null;
  return url.href.replace(/\/$/, '');
}

// Parse `cmdkey /list` output; only entries this product wrote are considered.
function parseSavedTargets(text) {
  const out = [];
  for (const line of String(text).split(/\r?\n/)) {
    const at = line.indexOf(PREFIX);
    if (at < 0) continue;
    const url = validBaseUrl(line.slice(at + PREFIX.length).trim());
    if (url && !out.includes(url)) out.push(url);
  }
  return out;
}

async function listSavedConnections() {
  const out = [];
  for (const key of Object.keys(readDiskSecretMap())) {
    const url = validBaseUrl(key);
    if (url && !out.includes(url)) out.push(url);
  }
  if (process.platform === 'win32') {
    try {
      for (const url of parseSavedTargets(await run('cmdkey.exe', ['/list']))) {
        if (!out.includes(url)) out.push(url);
      }
    } catch { /* cmdkey optional */ }
  }
  return out;
}

const READ_SCRIPT = `
$ErrorActionPreference='Stop'
Add-Type -TypeDefinition @'
using System;using System.Runtime.InteropServices;
public class BbaCred{
 [StructLayout(LayoutKind.Sequential,CharSet=CharSet.Unicode)] public struct C{public uint Flags;public uint Type;public string TargetName;public string Comment;public long LastWritten;public uint BlobSize;public IntPtr Blob;public uint Persist;public uint AttrCount;public IntPtr Attrs;public string Alias;public string User;}
 [DllImport("advapi32.dll",CharSet=CharSet.Unicode,SetLastError=true)] public static extern bool CredReadW(string t,uint ty,uint f,out IntPtr p);
 [DllImport("advapi32.dll")] public static extern void CredFree(IntPtr p);
 public static string Read(string t){IntPtr p;if(!CredReadW(t,1,0,out p))return null;try{var c=(C)Marshal.PtrToStructure(p,typeof(C));if(c.Blob==IntPtr.Zero||c.BlobSize==0||c.BlobSize>2500)return null;var b=new byte[c.BlobSize];Marshal.Copy(c.Blob,b,0,(int)c.BlobSize);return Convert.ToBase64String(b);}finally{CredFree(p);}}
}
'@
$v=[BbaCred]::Read($env:BBA_CRED_TARGET)
if($v){[Console]::Out.Write($v)}
`;

const secretCache = new Map();
let secretStoreConfig = { userDataDir: '', safeStorage: null };
const SECRET_CACHE_FILENAME = 'model-secrets-cache.json';

function configureSecretStore(options = {}) {
  secretStoreConfig = {
    userDataDir: typeof options.userDataDir === 'string' ? options.userDataDir : '',
    safeStorage: options.safeStorage || null,
  };
}

function secretCacheFilePath() {
  return secretStoreConfig.userDataDir
    ? path.join(secretStoreConfig.userDataDir, SECRET_CACHE_FILENAME)
    : '';
}

function canUseSafeStorage() {
  const ss = secretStoreConfig.safeStorage;
  return Boolean(ss && typeof ss.isEncryptionAvailable === 'function' && ss.isEncryptionAvailable());
}

function readDiskSecretMap() {
  const filePath = secretCacheFilePath();
  if (!filePath) return {};
  try {
    if (!fs.existsSync(filePath)) return {};
    const parsed = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

function writeDiskSecretMap(map) {
  const filePath = secretCacheFilePath();
  if (!filePath) return;
  try {
    fs.mkdirSync(path.dirname(filePath), { recursive: true });
    const tmp = `${filePath}.${process.pid}.${Date.now()}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(map, null, 2) + '\n', { encoding: 'utf8', mode: 0o600 });
    fs.renameSync(tmp, filePath);
  } catch { /* best-effort cache */ }
}

function cacheSecret(baseUrl, secret) {
  const url = validBaseUrl(baseUrl);
  if (!url || typeof secret !== 'string' || !secret) return;
  secretCache.set(url, { value: secret, at: Date.now() });
  if (!canUseSafeStorage() || !secretCacheFilePath()) return;
  try {
    const encrypted = secretStoreConfig.safeStorage.encryptString(secret).toString('base64');
    const map = readDiskSecretMap();
    if (map[url] !== encrypted) {
      map[url] = encrypted;
      writeDiskSecretMap(map);
    }
  } catch { /* non-fatal */ }
}

function readCachedDiskSecret(url) {
  if (!url || !canUseSafeStorage()) return null;
  const map = readDiskSecretMap();
  const encoded = map[url];
  if (typeof encoded !== 'string' || !encoded) return null;
  try {
    const decoded = secretStoreConfig.safeStorage.decryptString(Buffer.from(encoded, 'base64'));
    return decoded && !/[\x00-\x1f\x7f]/.test(decoded) ? decoded : null;
  } catch {
    return null;
  }
}

function clearSecretCache(baseUrl) {
  const url = validBaseUrl(baseUrl);
  if (url) {
    secretCache.delete(url);
    const map = readDiskSecretMap();
    if (Object.prototype.hasOwnProperty.call(map, url)) {
      delete map[url];
      writeDiskSecretMap(map);
    }
  } else {
    secretCache.clear();
    const filePath = secretCacheFilePath();
    if (filePath) {
      try { if (fs.existsSync(filePath)) fs.unlinkSync(filePath); } catch { /* ignore */ }
    }
  }
}

async function readSecret(baseUrl) {
  const url = validBaseUrl(baseUrl);
  if (!url) return null;
  const cached = secretCache.get(url);
  if (cached && Date.now() - cached.at < 60000) return cached.value;
  const diskCached = readCachedDiskSecret(url);
  if (diskCached) {
    secretCache.set(url, { value: diskCached, at: Date.now() });
    return diskCached;
  }
  if (process.platform !== 'win32') return null;
  const encoded = Buffer.from(READ_SCRIPT, 'utf16le').toString('base64');
  try {
    const stdout = await new Promise((resolve, reject) => {
      execFile('powershell.exe', ['-NoProfile', '-NonInteractive', '-EncodedCommand', encoded], {
        windowsHide: true, timeout: 20000, maxBuffer: 1 << 16,
        stdio: ['ignore', 'pipe', 'ignore'],
        env: { ...process.env, BBA_CRED_TARGET: PREFIX + url },
      }, (error, out) => (error ? reject(error) : resolve(String(out))));
    });
    const text = Buffer.from(stdout.trim(), 'base64').toString('utf8');
    const clean = text && !/[\x00-\x1f\x7f]/.test(text) ? text : null;
    if (clean) cacheSecret(url, clean);
    return clean;
  } catch { return null; }
}

async function saveSecret(baseUrl, secret) {
  const url = validBaseUrl(baseUrl);
  if (!url) throw new Error('base_url_invalid');
  const clean = typeof secret === 'string' ? secret.trim() : '';
  if (!clean || clean.length > 2500 || /[\x00-\x1f\x7f]/.test(clean)) {
    throw new Error('secret_invalid');
  }
  cacheSecret(url, clean);
  return { saved: true, baseUrl: url };
}

async function hasSecret(baseUrl) {
  const url = validBaseUrl(baseUrl);
  if (!url) return false;
  return Boolean(await readSecret(url));
}

async function deleteSecret(baseUrl) {
  const url = validBaseUrl(baseUrl);
  if (!url) throw new Error('base_url_invalid');
  clearSecretCache(url);
  if (process.platform === 'win32') {
    await run('cmdkey.exe', ['/delete:' + PREFIX + url]).catch(() => {});
  }
  return { deleted: true, baseUrl: url };
}

async function listModels(baseUrl, apiKey) {
  const url = validBaseUrl(baseUrl);
  if (!url) throw new Error('model_probe_parameters_invalid');
  let lastCode = 'model_probe_unreachable';
  for (const waitMs of [5000, 8000]) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), waitMs);
    try {
      const response = await fetch(`${url}/models`, {
        signal: controller.signal, redirect: 'error',
        headers: apiKey ? { authorization: `Bearer ${apiKey}` } : {},
      });
      if (!response.ok) {
        if (response.status === 401 || response.status === 403) {
          lastCode = 'model_probe_auth_error';
          break;
        }
        lastCode = 'model_probe_http_error';
        if (response.status >= 400 && response.status < 500) break;
        continue;
      }
      const body = await response.json();
      if (!body || !Array.isArray(body.data)) {
        lastCode = 'model_probe_invalid_response';
        continue;
      }
      const seen = new Set();
      const models = [];
      for (const item of body.data) {
        const id = typeof item?.id === 'string' ? item.id.trim() : '';
        if (id && !seen.has(id)) { seen.add(id); models.push(id); }
      }
      return models;
    } catch {
      lastCode = 'model_probe_unreachable';
    } finally { clearTimeout(timer); }
  }
  throw new Error(lastCode);
}

async function probeFirstModel(baseUrl, apiKey) {
  try {
    const models = await listModels(baseUrl, apiKey);
    return models[0] || '';
  } catch {
    return '';
  }
}

function pruneStalePatches() {
  // Best-effort housekeeping: never throw, never touch a directory a live kernel holds.
  try {
    const root = os.tmpdir();
    // Only sweep directories that are clearly abandoned. A kernel reads its overlay once
    // at startup and then holds no handle, so "in use" cannot be detected by trying to
    // delete it; age is the only reliable signal.
    const cutoff = Date.now() - 24 * 60 * 60 * 1000;
    for (const entry of fs.readdirSync(root, { withFileTypes: true })) {
      if (!entry.isDirectory() || !entry.name.startsWith('bba-provider-')) continue;
      const full = path.join(root, entry.name);
      try {
        if (fs.statSync(full).mtimeMs > cutoff) continue;
        for (const file of fs.readdirSync(full)) fs.unlinkSync(path.join(full, file));
        fs.rmdirSync(full);
      } catch { /* already gone */ }
    }
  } catch { /* housekeeping is optional */ }
}

/**
 * Read the server's own context window for one model.
 *
 * The provider patch used to hard-code `contextWindow: 128000`. When the server
 * was later capped at 65536 the kernel kept budgeting output against 128000,
 * computed a ~98k completion budget, and every request was rejected with
 * "max_completion_tokens cannot be greater than max_model_len" -- including a
 * one-word prompt, because the budget is derived from the window, not from the
 * input. The server is the only side that knows its window, so ask it.
 *
 * Returns null when the endpoint does not report one, so callers can omit the
 * field entirely rather than assert a number nobody observed.
 */
async function probeContextWindow(baseUrl, apiKey, modelId) {
  const url = validBaseUrl(baseUrl);
  if (!url) return null;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 5000);
  try {
    const response = await fetch(`${url}/models`, {
      signal: controller.signal, redirect: 'error',
      headers: apiKey ? { authorization: `Bearer ${apiKey}` } : {},
    });
    if (!response.ok) return null;
    const body = await response.json().catch(() => null);
    const list = Array.isArray(body?.data) ? body.data : [];
    const hit = list.find(m => m?.id === modelId) || list[0];
    const value = Number(hit?.max_model_len || hit?.context_length || hit?.context_window || hit?.max_context_tokens || 0);
    return Number.isFinite(value) && value > 0 ? Math.floor(value) : null;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function writeProviderPatch(baseUrl, model, contextWindow) {
  const url = validBaseUrl(baseUrl);
  if (!url) throw new Error('base_url_invalid');
  if (typeof model !== 'string' || !model.trim() || model.length > 200) throw new Error('model_invalid');
  const windowTokens = Number.isFinite(Number(contextWindow)) && Number(contextWindow) > 0
    ? Math.floor(Number(contextWindow)) : null;
  // Every start used to leave its overlay behind, so the temp directory filled with
  // bba-provider-* folders nobody would ever read again. Sweep the ones that are not
  // in use before creating a new one; a directory still held by a running kernel is
  // skipped rather than deleted out from under it.
  pruneStalePatches();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-provider-'));
  const patch = path.join(dir, 'provider.yml');
  const q = JSON.stringify;
  // This file is passed as `--patch`, and `--patch` replaces the profile's own
  // `cordis.patch.yml` rather than adding to it. Writing only the provider entry therefore
  // dropped the plugin registration, and the kernel started with no audit tools at all --
  // the model then reported "I don't have a tool named bba_bound_task" while the plugin sat
  // correctly installed in the profile. The overlay has to carry both halves.
  fs.writeFileSync(patch, [
    '- insert:',
    '    - id: bba-audit',
    '      name: dsh-plugin-bba-audit',
    '    - id: approval-bridge',
    '      name: dsh-plugin-approval-bridge',
    '- id: llm-pi-ai', '  name: "@deepseek-ai/dsh-llm-pi-ai"', '  config:', '    providers:',
    '      bba-local:', '        displayName: bba-local', '        api: openai-completions',
    '        apiKeyEnv: BBA_LOCAL_API_KEY', `        baseURL: ${q(url)}`,
    '        models:', `          - id: ${q(model.trim())}`, `            name: ${q(model.trim())}`,
    ...(windowTokens ? ['            contextWindow: ' + windowTokens, '            maxTokens: ' + Math.min(8192, windowTokens)] : []),
    '            input:', '              - text', '',
  ].join('\n'), { encoding: 'utf8', flag: 'wx' });
  return patch;
}

// Pick the connection for a start request: explicit fields win, otherwise the
// first saved one. Returns null when nothing is configured (caller keeps the
// profile default and the failure stays visible rather than guessed).
async function resolveConnection(data = {}) {
  let baseUrl = validBaseUrl(data.baseUrl ?? data.base_url);
  let model = typeof data.model === 'string' ? data.model.trim() : '';
  let apiKey = typeof data.apiKey === 'string' && data.apiKey ? data.apiKey : (typeof data.api_key === 'string' ? data.api_key : '');
  if (!baseUrl) {
    const saved = await listSavedConnections();
    baseUrl = saved[0] || null;
  }
  if (!baseUrl) return null;
  if (!apiKey) apiKey = (await readSecret(baseUrl)) || '';
  if (!model) model = await probeFirstModel(baseUrl, apiKey);
  if (!model) return { baseUrl, model: '', apiKey: apiKey ? 'present' : '', patch: null, error: 'model_not_resolved' };
  const contextWindow = await probeContextWindow(baseUrl, apiKey, model);
  return { baseUrl, model, apiKey, patch: writeProviderPatch(baseUrl, model, contextWindow), contextWindow };
}

module.exports = { PREFIX, validBaseUrl, parseSavedTargets, listSavedConnections, configureSecretStore, cacheSecret, readSecret, saveSecret, hasSecret, deleteSecret, clearSecretCache, listModels, probeFirstModel, probeContextWindow, writeProviderPatch, resolveConnection };
