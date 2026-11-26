'use strict';

const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const net = require('node:net');
const { randomBytes, randomUUID, timingSafeEqual } = require('node:crypto');

const CONFIG_SCHEMA = 'bba-browser-mcp-bridge-v1';
const MAX_LINE_CHARS = 1024 * 1024;

function browserMcpConfigPath() {
  if (process.env.BBA_BROWSER_MCP_CONFIG_PATH) return path.resolve(process.env.BBA_BROWSER_MCP_CONFIG_PATH);
  const localAppData = process.env.LOCALAPPDATA || path.join(os.homedir(), 'AppData', 'Local');
  return path.join(localAppData, 'BlackboxAnalyze', 'browser-mcp-bridge.json');
}

function safeError(error) {
  const message = typeof error?.message === 'string' ? error.message : '';
  return /^[a-z0-9_:-]{1,80}$/i.test(message) ? message : 'browser_operation_failed';
}

function tokenMatches(provided, expected) {
  if (typeof provided !== 'string' || typeof expected !== 'string') return false;
  const a = Buffer.from(provided, 'utf8'), b = Buffer.from(expected, 'utf8');
  return a.length === b.length && timingSafeEqual(a, b);
}

async function writeConfig(file, value) {
  await fs.mkdir(path.dirname(file), { recursive: true });
  const temporary = `${file}.${process.pid}.${value.instance_id}.tmp`;
  try {
    await fs.writeFile(temporary, JSON.stringify(value), { encoding: 'utf8', mode: 0o600, flag: 'wx' });
    await fs.rename(temporary, file);
  } catch (error) {
    await fs.rm(temporary, { force: true }).catch(() => {});
    throw error;
  }
}

async function startBrowserMcpBridge(browserMcpServer, { configPath = browserMcpConfigPath(), onHostClose = null } = {}) {
  if (process.platform !== 'win32') throw new Error('windows_named_pipe_required');
  if (!browserMcpServer || typeof browserMcpServer.callTool !== 'function')
    throw new TypeError('browser_mcp_server_required');

  const pipeName = `\\\\.\\pipe\\bba-browser-${randomBytes(16).toString('hex')}`;
  const token = randomBytes(32).toString('base64url');
  const instanceId = randomUUID();
  const sockets = new Set();
  const server = net.createServer(socket => {
    socket.setNoDelay(true);
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
    let pending = '';
    let queue = Promise.resolve();
    socket.on('data', chunk => {
      pending += chunk.toString('utf8');
      if (pending.length > MAX_LINE_CHARS) { socket.destroy(); return; }
      let newline;
      while ((newline = pending.indexOf('\n')) >= 0) {
        const line = pending.slice(0, newline).trim();
        pending = pending.slice(newline + 1);
        if (!line) continue;
        queue = queue.then(async () => {
          let request;
          try { request = JSON.parse(line); }
          catch { socket.write(`${JSON.stringify({ id: null, error: 'invalid_bridge_request' })}\n`); return; }
          const id = typeof request?.id === 'string' && request.id.length <= 128 ? request.id : null;
          const exactKeys = request && typeof request === 'object' && !Array.isArray(request) &&
            Object.keys(request).sort().join(',') === 'arguments,id,token,tool';
          if (!exactKeys || !id || !tokenMatches(request.token, token) ||
              typeof request.tool !== 'string' || !request.arguments ||
              typeof request.arguments !== 'object' || Array.isArray(request.arguments)) {
            socket.write(`${JSON.stringify({ id, error: 'bridge_auth_or_shape_rejected' })}\n`);
            socket.end();
            return;
          }
          if (request.tool === '__bba_host_close__' && typeof onHostClose === 'function') {
            socket.write(`${JSON.stringify({ id, result: { status: 'closing' } })}\n`);
            setTimeout(() => { void Promise.resolve(onHostClose()).catch(() => {}); }, 25);
            return;
          }
          try {
            const result = await browserMcpServer.callTool(request.tool, request.arguments);
            socket.write(`${JSON.stringify({ id, result })}\n`);
          } catch (error) {
            socket.write(`${JSON.stringify({ id, error: safeError(error) })}\n`);
          }
        }).catch(() => socket.destroy());
      }
    });
  });

  await new Promise((resolve, reject) => {
    const onError = error => { server.off('listening', onListening); reject(error); };
    const onListening = () => { server.off('error', onError); resolve(); };
    server.once('error', onError);
    server.once('listening', onListening);
    server.listen(pipeName);
  });

  const config = { schema: CONFIG_SCHEMA, pipe_name: pipeName, token, instance_id: instanceId,
    created_at: new Date().toISOString() };
  try { await writeConfig(configPath, config); }
  catch (error) {
    await new Promise(resolve => server.close(() => resolve())).catch(() => {});
    throw error;
  }

  let closed = false;
  return {
    configPath,
    async close() {
      if (closed) return;
      closed = true;
      for (const socket of sockets) socket.destroy();
      await new Promise(resolve => {
        try { server.close(() => resolve()); }
        catch { resolve(); }
      });
      try {
        const current = JSON.parse(await fs.readFile(configPath, 'utf8'));
        if (current?.schema === CONFIG_SCHEMA && current.instance_id === instanceId)
          await fs.rm(configPath, { force: true });
      } catch (error) {
        if (error?.code !== 'ENOENT') throw error;
      }
    },
  };
}

async function callBrowserMcpBridge(tool, args, { configPath = browserMcpConfigPath(), timeoutMs = 15000 } = {}) {
  let config;
  try {
    const raw = await fs.readFile(configPath, 'utf8');
    if (Buffer.byteLength(raw, 'utf8') > 4096) throw new Error('browser_bridge_unavailable');
    config = JSON.parse(raw);
  } catch { throw new Error('browser_bridge_unavailable'); }
  if (!config || config.schema !== CONFIG_SCHEMA || typeof config.pipe_name !== 'string' ||
      !/^\\\\\.\\pipe\\bba-browser-[a-f0-9]{32}$/.test(config.pipe_name) ||
      typeof config.token !== 'string' || !/^[A-Za-z0-9_-]{43}$/.test(config.token))
    throw new Error('browser_bridge_unavailable');

  const requestId = randomUUID();
  return new Promise((resolve, reject) => {
    let pending = '';
    let settled = false;
    const socket = net.createConnection({ path: config.pipe_name });
    const timer = setTimeout(() => finish(new Error('browser_bridge_timeout')), timeoutMs);
    const finish = (error, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      socket.destroy();
      if (error) reject(error); else resolve(value);
    };
    socket.once('error', () => finish(new Error('browser_bridge_unavailable')));
    socket.on('data', chunk => {
      pending += chunk.toString('utf8');
      if (pending.length > MAX_LINE_CHARS) { finish(new Error('browser_bridge_response_invalid')); return; }
      const newline = pending.indexOf('\n');
      if (newline < 0) return;
      let response;
      try { response = JSON.parse(pending.slice(0, newline)); }
      catch { finish(new Error('browser_bridge_response_invalid')); return; }
      if (response?.id !== requestId || Object.keys(response).sort().join(',') !==
          (Object.prototype.hasOwnProperty.call(response, 'result') ? 'id,result' : 'error,id')) {
        finish(new Error('browser_bridge_response_invalid')); return;
      }
      if (typeof response.error === 'string') finish(new Error(response.error));
      else finish(null, response.result);
    });
    socket.once('connect', () => {
      socket.write(`${JSON.stringify({ id: requestId, token: config.token, tool, arguments: args })}\n`);
    });
  });
}

module.exports = { browserMcpConfigPath, startBrowserMcpBridge, callBrowserMcpBridge, CONFIG_SCHEMA };
