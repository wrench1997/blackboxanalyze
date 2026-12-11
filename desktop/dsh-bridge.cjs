'use strict';
/**
 * Drives a DeepSeek Harness runtime from the desktop shell.
 *
 * The harness owns the agent loop (goal, steering, pause, approvals); this module only:
 *   - spawns `dsh` with a profile (plus an optional `--patch` overlay),
 *   - performs the JSON-RPC handshake over stdio,
 *   - forwards `session.event` notifications to the caller,
 *   - queues one prompt and stops the child on close.
 *
 * It deliberately does not format anything for the UI: the shell decides how a `tool/call` or an
 * `assistant/message` becomes a card.
 */
const { spawn } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const DSH_RELATIVE = ['DeepSeek Harness', 'resources', 'runtime', 'cli', 'bin', 'dsh.cmd'];
const DSH_DEFAULT = process.env.LOCALAPPDATA
  ? path.join(process.env.LOCALAPPDATA, 'Programs', ...DSH_RELATIVE) : null;

// The CLI shipped inside this app. It carries its own node.exe, so a customer machine
// needs no Node install and no separate DeepSeek Harness download.
const DSH_BUNDLED_RELATIVE = ['dsh-cli', 'bin', 'dsh.cmd'];

// Packaged: resources/dsh-cli/... ; dev: desktop/dsh-cli/... next to this file.
function bundledDsh(env = process.env) {
  const roots = [
    env.BBA_DSH_BUNDLED_ROOT,
    typeof process.resourcesPath === 'string' ? process.resourcesPath : null,
    __dirname,
  ];
  for (const root of roots) {
    if (!root) continue;
    const candidate = path.join(root, ...DSH_BUNDLED_RELATIVE);
    try { if (fs.statSync(candidate).isFile()) return candidate; } catch { /* try next root */ }
  }
  return null;
}

function resolveDsh(explicit, env = process.env) {
  // A configured path is authoritative: a typo must not silently launch a
  // different installation. Default lookup follows the current Windows user.
  const configured = explicit || env.BBA_DSH_CLI;
  if (configured) {
    try { return fs.statSync(configured).isFile() ? configured : null; } catch { return null; }
  }
  const candidates = [
    // Bundled first: it is the version this build was tested against, and it does not
    // depend on anything the customer happens to have installed.
    bundledDsh(env),
    env.LOCALAPPDATA && path.join(env.LOCALAPPDATA, 'Programs', ...DSH_RELATIVE),
    env.ProgramFiles && path.join(env.ProgramFiles, ...DSH_RELATIVE),
  ];
  return candidates.find(candidate => {
    if (!candidate) return false;
    try { return fs.statSync(candidate).isFile(); } catch { return false; }
  }) || null;
}

async function terminateChild(child, spawnProcess = spawn) {
  if (child.exitCode !== null || child.signalCode !== null) return;
  if (!Number.isInteger(child.pid) || child.pid <= 0) throw new Error('dsh_stop_pid_unavailable');
  const code = await new Promise((resolve, reject) => {
    let killer;
    try {
      // Inherited stdio leaves taskkill waiting on a pipe the host never closes, which
      // wedges the whole IPC channel. Give it its own ignored stdio.
      killer = spawnProcess('taskkill', ['/T', '/F', '/PID', String(child.pid)],
        { windowsHide: true, stdio: 'ignore' });
    }
    catch { reject(new Error('dsh_stop_failed')); return; }
    killer.once('error', () => reject(new Error('dsh_stop_failed')));
    killer.once('exit', resolve);
  });
  if (code !== 0) throw new Error('dsh_stop_failed');
  if (child.exitCode !== null || child.signalCode !== null) return;
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => { child.removeListener('exit', exited); reject(new Error('dsh_stop_unconfirmed')); }, 5000);
    function exited() { clearTimeout(timer); resolve(); }
    child.once('exit', exited);
    if (child.exitCode !== null || child.signalCode !== null) { child.removeListener('exit', exited); clearTimeout(timer); resolve(); }
  });
}

/**
 * @param {object} options
 * @param {string} [options.profile] profile name under $DSH_HOME/profiles
 * @param {string} [options.patch] extra patch-list overlay file
 * @param {string} options.cwd working directory recorded on the session
 * @param {string} [options.provider] provider route for initialize
 * @param {string} [options.model] model name for initialize
 * @param {object} [options.env] extra environment
 * @param {number} [options.timeoutMs] per-request timeout
 */
function createDshBridge(options = {}) {
  const profile = options.profile || 'bba-audit';
  const cwd = options.cwd || process.cwd();
  const provider = options.provider || 'bba-local';
  const model = options.model || 'fake-tool-model';
  const timeoutMs = Number.isFinite(options.timeoutMs) ? options.timeoutMs : 120000;
  const listeners = new Set();
  const pending = new Map();
  let child = null;
  let closing = null;
  let buffer = '';
  let nextId = 1;
  let stderrTail = '';
  const serverRequests = new Set();
  const approvalTimeoutMs = Number.isFinite(options.approvalTimeoutMs) ? options.approvalTimeoutMs : 120000;

  const emit = (event) => { for (const listener of listeners) listener(event); };

  function settle(id, message) {
    const entry = pending.get(id);
    if (!entry) return;
    pending.delete(id);
    clearTimeout(entry.timer);
    if (message.error) entry.reject(new Error(message.error.message || 'dsh_error'));
    else entry.resolve(message.result);
  }

  function onLine(line) {
    if (!line.trim()) return;
    let message;
    try { message = JSON.parse(line); } catch { emit({ type: 'bridge/junk', raw: line.slice(0, 200) }); return; }
    if (typeof message.id === 'number' && pending.has(message.id)) { settle(message.id, message); return; }
    // A server-to-client request carries both an id and a method: the harness is asking *us*
    // (approval, user question) and will wait for a reply on that id.
    if (message.id !== undefined && typeof message.method === 'string') {
      if (String(message.method).startsWith('approval/')) {
        serverRequests.add(message.id);
        emit({ type: message.method, requestId: message.id, params: message.params || {} });
        if (approvalTimeoutMs > 0) {
          const timer = setTimeout(() => {
            if (!serverRequests.has(message.id)) return;
            serverRequests.delete(message.id);
            respondRequest(message.id, { outcome: 'unavailable' });
            emit({ type: 'approval/timeout', requestId: message.id });
          }, approvalTimeoutMs);
          if (typeof timer.unref === 'function') timer.unref();
        }
        return;
      }
      if (message.method === 'user-question/ask') {
        serverRequests.add(message.id);
        emit({ type: 'user-question/ask', requestId: message.id, params: message.params || {} });
        return;
      }
    }
    if (typeof message.method === 'string') {
      const params = message.params || {};
      const event = params.event || {};
      emit({
        type: event.type || message.method,
        method: message.method,
        sessionId: params.sessionId,
        seq: event.seq,
        data: event.data,
      });
    }
  }

  function request(method, params) {
    const id = nextId++;
    const payload = JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n';
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        pending.delete(id);
        reject(new Error(`dsh_timeout: ${method}`));
      }, timeoutMs);
      pending.set(id, { resolve, reject, timer });
      try { child.stdin.write(payload); }
      catch (error) { clearTimeout(timer); pending.delete(id); reject(error); }
    });
  }

  function resolveDirectNodeLaunch(cliPath, profileArgs) {
    const binDir = path.dirname(cliPath);
    const rootDir = path.dirname(binDir);
    const nodeExe = path.join(rootDir, 'runtime', process.platform === 'win32' ? 'node.exe' : 'node');
    const launchMjs = path.join(rootDir, 'launch.mjs');
    try {
      if (fs.statSync(nodeExe).isFile() && fs.statSync(launchMjs).isFile()) {
        return { command: nodeExe, args: [launchMjs, ...profileArgs] };
      }
    } catch { /* fall back to wrapper script */ }
    return null;
  }

  async function start() {
    const cli = resolveDsh(options.dshCli);
    if (!cli) throw new Error('dsh_cli_unavailable');
    const profileArgs = ['--profile', profile];
    if (options.patch) {
      if (!fs.existsSync(options.patch)) throw new Error('dsh_patch_missing');
      profileArgs.push('--patch', options.patch);
    }
    const direct = resolveDirectNodeLaunch(cli, profileArgs);
    const spawnCmd = direct ? direct.command : 'cmd.exe';
    const spawnArgs = direct ? direct.args : ['/c', cli, ...profileArgs];
    const compileCache = process.env.NODE_COMPILE_CACHE || path.join(os.tmpdir(), 'bba-dsh-compile-cache');
    child = spawn(spawnCmd, spawnArgs, {
      cwd,
      env: { NODE_COMPILE_CACHE: compileCache, ...process.env, ...(options.env || {}) },
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    });
    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stdout.on('data', (chunk) => {
      buffer += chunk;
      let index;
      while ((index = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, index);
        buffer = buffer.slice(index + 1);
        onLine(line);
      }
    });
    child.stderr.on('data', (chunk) => {
      stderrTail = (stderrTail + chunk).slice(-2000);
      emit({ type: 'bridge/stderr', text: String(chunk).slice(0, 500) });
    });
    child.on('exit', (code) => {
      emit({ type: 'bridge/exit', code });
      for (const [id, entry] of pending) {
        clearTimeout(entry.timer);
        pending.delete(id);
        entry.reject(new Error(`dsh_exited_${code}`));
      }
    });
    const result = await request('initialize', {
      cwd, provider, model,
      // Opt in: without this the runtime never asks us and approvals stay with whatever
      // answerer the profile installed.
      approvalRequests: options.approvalRequests !== false,
      capabilities: {
        userQuestions: options.userQuestions !== false,
      },
    });
    emit({ type: 'bridge/ready', serverInfo: result && result.serverInfo, stderr: stderrTail.slice(-400) });
    return result;
  }

  async function prompt(sessionId, text) {
    if (!child) throw new Error('dsh_not_started');
    if (typeof text !== 'string' || !text.trim()) throw new Error('dsh_empty_prompt');
    return request('session/prompt', {
      sessionId,
      contentBlocks: [{ type: 'text', text }],
    });
  }

  const APPROVALS = new Set(['allowed-once', 'rejected', 'cancelled', 'unavailable']);

  function respondRequest(id, result) {
    try { child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, result }) + '\n'); }
    catch { /* the runtime is gone; nothing to answer */ }
  }

  /** Answer one approval request. Unknown outcomes are refused locally, not guessed. */
  function approve(requestId, outcome) {
    if (!serverRequests.has(requestId)) throw new Error('approval_request_unknown');
    if (!APPROVALS.has(outcome)) throw new Error('approval_outcome_invalid');
    serverRequests.delete(requestId);
    respondRequest(requestId, { outcome });
    return { requestId, outcome };
  }

  /** Answer or dismiss one `user-question/ask` request from `ask_user_question`. */
  function answerQuestion(requestId, payload) {
    if (!serverRequests.has(requestId)) throw new Error('question_request_unknown');
    serverRequests.delete(requestId);
    if (payload && payload.cancelled === true) {
      respondRequest(requestId, { cancelled: true });
      return { requestId, cancelled: true };
    }
    const answers = Array.isArray(payload?.answers) ? payload.answers : [];
    respondRequest(requestId, { answers });
    return { requestId, answers };
  }

  async function resume(sessionId) {
    if (!child) throw new Error('dsh_not_started');
    if (typeof sessionId !== 'string' || !sessionId) throw new Error('dsh_session_id_required');
    return request('session/resume', { sessionId });
  }

  function onEvent(listener) {
    listeners.add(listener);
    return () => listeners.delete(listener);
  }

  async function close() {
    if (!child) return;
    if (closing) return closing;
    const owned = child;
    closing = terminateChild(owned).then(() => { if (child === owned) child = null; });
    try { await closing; } finally { closing = null; }
  }

  // call is the escape hatch for kernel methods this bridge does not wrap yet;
  // it keeps the same request/response contract and the same timeout.
  return { start, prompt, resume, approve, answerQuestion, call: request, onEvent, close, get pid() { return child && child.pid; } };
}

module.exports = { createDshBridge, resolveDsh, DSH_DEFAULT, terminateChild };
