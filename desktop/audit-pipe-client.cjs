'use strict';

/**
 * The audit service as a child process on a pipe, instead of a server on a port.
 *
 * Why this exists: the desktop app and the audit service are always on the same machine, so
 * a listening socket only adds ways to fail. A port can be taken by something else, a
 * background service can outlive the app that started it, and a service that dies leaves the
 * app talking to nothing. A pipe has none of those: the child dies with the parent, there is
 * no port to collide, and a broken pipe is an immediate, unambiguous error.
 *
 * Protocol: one JSON object per line each way. The child answers every frame with the same
 * `id`, so responses can be matched without assuming they arrive in order.
 */

const { spawn } = require('node:child_process');
const path = require('node:path');

const READY_TIMEOUT_MS = 30000;
const DEFAULT_TIMEOUT_MS = 5000;

class AuditPipeClient {
  /**
   * @param {object} options
   * @param {string} options.python  absolute path to the python executable
   * @param {string} options.cwd     repository root, so `app.audit_stdio` resolves
   * @param {object} [options.env]   extra environment for the child
   * @param {string} [options.module] module to run, default app.audit_stdio
   */
  constructor(options) {
    if (!options || typeof options.python !== 'string' || !options.python)
      throw new TypeError('audit pipe client needs a python path');
    if (typeof options.cwd !== 'string' || !options.cwd)
      throw new TypeError('audit pipe client needs a working directory');
    this.python = options.python;
    this.cwd = options.cwd;
    this.module = options.module || 'app.audit_stdio';
    this.env = options.env || {};
    this.child = null;
    this.nextId = 1;
    this.pending = new Map();
    this.buffer = '';
    this.starting = null;
    this.stderrTail = [];
    this.stopped = false;
  }

  /** Start the child and resolve when it reports ready. Safe to call repeatedly. */
  start() {
    if (this.child) return Promise.resolve();
    if (this.starting) return this.starting;
    this.stopped = false;
    this.starting = new Promise((resolve, reject) => {
      const child = spawn(this.python, ['-c',
        // `-m app.audit_stdio` makes the module `__main__`, and on Windows a multiprocessing
        // spawn then re-executes `__main__` -- which started a second server on the same
        // stdin. Importing the module and calling main() keeps it out of `__main__`, so
        // nothing re-runs it. Also prepend cwd/PYTHONPATH explicitly so Windows embeddable
        // Python (whose `._pth` ignores env PYTHONPATH) still finds `app`.
        'import os, sys; '
        + '[sys.path.insert(0, p) for p in reversed([os.getcwd()] + [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]) if p and p not in sys.path]; '
        + 'from app.audit_stdio import main; sys.exit(main())'], {
        cwd: this.cwd,
        env: { ...process.env, ...this.env, PYTHONUNBUFFERED: '1' },
        stdio: ['pipe', 'pipe', 'pipe'],
        windowsHide: true,
      });
      this.child = child;

      let settled = false;
      const fail = error => {
        if (settled) return;
        settled = true;
        this.starting = null;
        this.child = null;
        try { child.kill(); } catch { /* already gone */ }
        reject(error);
      };
      const timer = setTimeout(() => fail(new Error('audit_stdio_ready_timeout')), READY_TIMEOUT_MS);

      child.stdout.setEncoding('utf8');
      child.stdout.on('data', chunk => this._onData(chunk, () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        this.starting = null;
        resolve();
      }));

      child.stderr.setEncoding('utf8');
      child.stderr.on('data', chunk => {
        // The child's own logging. Kept in a short ring so a failure can say what it said,
        // without letting an unbounded log grow in memory.
        for (const line of String(chunk).split('\n')) {
          if (!line.trim()) continue;
          this.stderrTail.push(line);
          if (this.stderrTail.length > 40) this.stderrTail.shift();
        }
      });

      child.on('error', error => fail(error));
      child.on('exit', code => {
        const wasStarting = !settled;
        this.child = null;
        this.starting = null;
        const detail = this.stderrTail.slice(-6).join(' | ');
        const error = new Error(
          `audit_stdio_exited: code=${code}${detail ? ` :: ${detail}` : ''}`);
        error.code = 'task_api_offline';
        for (const [, entry] of this.pending) {
          clearTimeout(entry.timer);
          entry.reject(error);
        }
        this.pending.clear();
        if (wasStarting) fail(error);
      });
    });
    return this.starting;
  }

  _onData(chunk, onReady) {
    this.buffer += chunk;
    let index;
    while ((index = this.buffer.indexOf('\n')) >= 0) {
      const line = this.buffer.slice(0, index).trim();
      this.buffer = this.buffer.slice(index + 1);
      if (!line) continue;
      let frame;
      try { frame = JSON.parse(line); } catch { continue; }
      if (frame.ready) { onReady(); continue; }
      const entry = this.pending.get(frame.id);
      if (!entry) continue;
      this.pending.delete(frame.id);
      clearTimeout(entry.timer);
      entry.resolve(frame);
    }
  }

  /**
   * One request. Mirrors the shape the HTTP client's `request` returns so callers do not
   * care which transport is underneath.
   */
  async request(method, route, body, timeoutMs = DEFAULT_TIMEOUT_MS, signal) {
    await this.start();
    if (!this.child) throw Object.assign(new Error('任务服务未启动'), { code: 'task_api_offline' });
    if (signal?.aborted) throw new Error('aborted');
    const id = this.nextId++;
    const frame = JSON.stringify({ id, method: String(method).toUpperCase(), path: route,
      body: body === undefined ? null : body }) + '\n';
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        const error = new Error('任务服务响应超时');
        error.code = 'task_api_timeout';
        reject(error);
      }, timeoutMs);
      const onAbort = () => {
        this.pending.delete(id);
        clearTimeout(timer);
        reject(new Error('aborted'));
      };
      if (signal) signal.addEventListener('abort', onAbort, { once: true });
      this.pending.set(id, {
        timer,
        resolve: frame => {
          if (signal) signal.removeEventListener('abort', onAbort);
          resolve(frame);
        },
        reject: error => {
          if (signal) signal.removeEventListener('abort', onAbort);
          reject(error);
        },
      });
      try { this.child.stdin.write(frame); }
      catch (error) {
        this.pending.delete(id);
        clearTimeout(timer);
        reject(Object.assign(error, { code: 'task_api_offline' }));
      }
    });
  }

  /** Stop the child. A pipe client that is not stopped leaves a python process behind. */
  stop() {
    this.stopped = true;
    const child = this.child;
    this.child = null;
    if (!child) return;
    try { child.stdin.end(); } catch { /* already closed */ }
    try { child.kill(); } catch { /* already gone */ }
  }

  /** Whether a child is currently running. */
  get running() { return Boolean(this.child); }
}

module.exports = { AuditPipeClient };
