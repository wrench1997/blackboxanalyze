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
  if (process.platform !== 'win32') return [];
  try { return parseSavedTargets(await run('cmdkey.exe', ['/list'])); } catch { return []; }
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

async function readSecret(baseUrl) {
  const url = validBaseUrl(baseUrl);
  if (!url || process.platform !== 'win32') return null;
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
    return text && !/[\x00-\x1f\x7f]/.test(text) ? text : null;
  } catch { return null; }
}

async function probeFirstModel(baseUrl, apiKey) {
  const url = validBaseUrl(baseUrl);
  if (!url) return '';
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8000);
  try {
    const response = await fetch(`${url}/models`, {
      signal: controller.signal, redirect: 'error',
      headers: apiKey ? { authorization: `Bearer ${apiKey}` } : {},
    });
    const body = await response.json();
    return String((body && Array.isArray(body.data) && body.data[0] && body.data[0].id) || '');
  } catch { return ''; } finally { clearTimeout(timer); }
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

function writeProviderPatch(baseUrl, model) {
  const url = validBaseUrl(baseUrl);
  if (!url) throw new Error('base_url_invalid');
  if (typeof model !== 'string' || !model.trim() || model.length > 200) throw new Error('model_invalid');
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
    '            contextWindow: 128000', '            input:', '              - text', '',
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
  return { baseUrl, model, apiKey, patch: writeProviderPatch(baseUrl, model) };
}

module.exports = { PREFIX, validBaseUrl, parseSavedTargets, listSavedConnections, readSecret, probeFirstModel, writeProviderPatch, resolveConnection };
