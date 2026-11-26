'use strict';

const path = require('node:path');
const { spawn } = require('node:child_process');
const { BrowserMcpServer } = require('./browser-mcp.cjs');
const { browserMcpConfigPath, callBrowserMcpBridge } = require('./browser-mcp-bridge.cjs');

const STARTUP_TIMEOUT_MS = 45000;
const POLL_INTERVAL_MS = 150;
const SHUTDOWN_TIMEOUT_MS = 6000;

function delay(ms) { return new Promise(resolve => setTimeout(resolve, ms)); }

function defaultElectronPath() {
  const configured = process.env.BBA_BROWSER_MCP_ELECTRON_PATH;
  if (configured) return path.resolve(configured);
  try {
    const electronPath = require('electron');
    if (typeof electronPath === 'string' && electronPath) return electronPath;
  } catch {}
  throw new Error('browser_workbench_unavailable');
}

async function stopProcessTree(child) {
  if (!Number.isInteger(child?.pid)) return;
  if (process.platform !== 'win32') {
    try { child.kill('SIGTERM'); } catch {}
    return;
  }
  await new Promise(resolve => {
    const killer = spawn('taskkill.exe', ['/PID', String(child.pid), '/T', '/F'], {
      stdio: 'ignore', windowsHide: true,
    });
    killer.once('error', resolve);
    killer.once('exit', resolve);
  });
}

function waitForExit(child, timeoutMs) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return Promise.resolve(true);
  return new Promise(resolve => {
    const timer = setTimeout(() => { child.off('exit', onExit); resolve(false); }, timeoutMs);
    const onExit = () => { clearTimeout(timer); resolve(true); };
    child.once('exit', onExit);
  });
}

function createBrowserController({
  configPath = browserMcpConfigPath(),
  callBridge = callBrowserMcpBridge,
  spawnProcess = spawn,
  electronPath = defaultElectronPath,
  appPath = __dirname,
  startupTimeoutMs = STARTUP_TIMEOUT_MS,
  pollIntervalMs = POLL_INTERVAL_MS,
  closeOwnedAppOnStdinEnd = process.env.BBA_BROWSER_MCP_CLOSE_APP_ON_STDIN_END === '1',
  stopOwnedProcess = stopProcessTree,
} = {}) {
  let ownedApp = null;
  let startup = null;
  let startupReady = false;

  async function bridgeStatus(timeoutMs = 900) {
    try {
      const value = await callBridge('browser_status', {}, { configPath, timeoutMs });
      return value?.status === 'ready' ? value : null;
    } catch { return null; }
  }

  async function ensureReady() {
    if (startup && !startupReady) return startup;
    if (startup && startupReady) {
      const active = await bridgeStatus();
      if (active) return active;
      if (ownedApp && ownedApp.exitCode === null && ownedApp.signalCode === null)
        throw new Error('browser_bridge_unavailable');
      startup = null;
      startupReady = false;
    }
    startup = (async () => {
      const existing = await bridgeStatus();
      if (existing) { startupReady = true; return existing; }

      const app = spawnProcess(electronPath(), [appPath, '--mcp-browser'], {
        env: process.env,
        stdio: 'ignore',
        windowsHide: false,
      });
      ownedApp = app;
      let exited = null;
      const markExited = () => {
        exited = true;
        if (ownedApp === app) {
          ownedApp = null;
          startup = null;
          startupReady = false;
        }
      };
      app.once('error', markExited);
      app.once('exit', markExited);

      const deadline = Date.now() + startupTimeoutMs;
      while (Date.now() < deadline) {
        if (exited || app.exitCode !== null) throw new Error('browser_workbench_unavailable');
        const state = await bridgeStatus(1000);
        if (state) {
          app.unref?.();
          startupReady = true;
          return state;
        }
        await delay(pollIntervalMs);
      }
      throw new Error('browser_workbench_start_timeout');
    })().catch(async error => {
      const app = ownedApp;
      ownedApp = null;
      startup = null;
      startupReady = false;
      if (app) await stopOwnedProcess(app);
      throw error;
    });
    return startup;
  }

  const call = async (tool, args) => {
    await ensureReady();
    return callBridge(tool, args, { configPath });
  };

  return {
    status: () => call('browser_status', {}),
    openLocal: url => call('browser_open_local', { url }),
    readPage: () => call('browser_read_page', {}),
    click: value => call('browser_click', { ...value, confirm_local_action: true }),
    fillText: value => call('browser_fill_text', { ...value, confirm_local_action: true }),
    back: () => call('browser_back', {}),
    async close() {
      if (closeOwnedAppOnStdinEnd && ownedApp) {
        const app = ownedApp;
        ownedApp = null;
        try { await callBridge('__bba_host_close__', {}, { configPath, timeoutMs: 1500 }); } catch {}
        const exitedGracefully = await waitForExit(app, SHUTDOWN_TIMEOUT_MS);
        if (!exitedGracefully) await stopOwnedProcess(app);
      }
    },
  };
}

function createBrowserMcpHost(options) {
  const browser = createBrowserController(options);
  return new BrowserMcpServer(browser, { onClose: () => browser.close() });
}

if (require.main === module) {
  createBrowserMcpHost().run(process.stdin, process.stdout, process.stderr);
}

module.exports = { createBrowserController, createBrowserMcpHost, defaultElectronPath, stopProcessTree };
