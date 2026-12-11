'use strict';

const { validControlServerUrl } = require('./edition-config.cjs');

const ERROR_MESSAGES = Object.freeze({
  invalid_server_url: '控制端服务器地址格式无效，请填写 http:// 或 https:// 开头的地址。',
  server_unreachable: '无法连接到管理版控制端，请确认控制端服务已启动且网络可达。',
  server_timeout: '连接管理版控制端超时，请检查服务器地址或防火墙设置。',
  invalid_credentials: '账号或密码错误，请核对管理者分配的登录凭据。',
  account_disabled: '该账号已被管理员停用，请联系管理员处理。',
  account_expired: '该账号已超过使用有效期，请联系管理员续期。',
  device_limit_reached: '该账号同时在线终端数量已达上限，请先在其他设备退出或联系管理员强制下线。',
  login_rate_limited: '登录失败次数过多，请稍后再试。',
  session_revoked: '当前登录会话已被管理员强制下线，请重新登录。',
  session_expired: '登录凭证已过期，请重新输入账号密码登录。',
  admin_only: '该账号不是管理员账号，无法登录控制端。',
  auth_required: '当前为管理版客户端，请先使用管理员分配的账号密码登录。',
  permission_denied: '管理员已限制此功能权限，当前账号无权执行该操作。',
  device_pending_approval: '新终端设备已登记，请等待管理员在控制端审批通过后再登录。',
  device_revoked: '当前终端设备已被管理员拉黑禁用，请联系管理员处理。',
  client_version_outdated: '当前客户端版本过低，请先升级到管理员要求的最低版本。',
  quota_exceeded: '今日模型调用次数或 Token 用量已达管理员设置的上限。',
  scope_denied: '目标地址不在管理员允许的测试范围策略内，操作已被拦截。',
  password_change_required: '首次登录需先修改初始密码后方可使用工作台。',
});

function formatAuthError(code, fallback) {
  const key = String(code || '').trim();
  if (ERROR_MESSAGES[key]) return ERROR_MESSAGES[key];
  if (fallback && typeof fallback === 'string') return fallback;
  return key ? `认证失败 (${key})` : '认证请求失败';
}

async function requestJson(serverUrl, path, { method = 'GET', body = undefined, token = '', timeoutMs = 8000 } = {}) {
  const base = validControlServerUrl(serverUrl);
  if (!base) {
    const err = new Error(ERROR_MESSAGES.invalid_server_url);
    err.code = 'invalid_server_url';
    throw err;
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let res;
  try {
    const headers = { Accept: 'application/json' };
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    if (token) headers.Authorization = `Bearer ${token}`;
    res = await fetch(`${base}${path}`, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: controller.signal,
      redirect: 'error',
    });
  } catch (error) {
    const isAbort = error?.name === 'AbortError';
    const code = isAbort ? 'server_timeout' : 'server_unreachable';
    const err = new Error(ERROR_MESSAGES[code]);
    err.code = code;
    throw err;
  } finally {
    clearTimeout(timer);
  }

  let parsed = null;
  try {
    const text = await res.text();
    parsed = text ? JSON.parse(text) : {};
  } catch {
    parsed = null;
  }

  if (!res.ok || (parsed && parsed.ok === false)) {
    const code = String(parsed?.code || parsed?.error || `http_${res.status}`);
    const message = formatAuthError(code, parsed?.message);
    const err = new Error(message);
    err.code = code;
    err.status = res.status;
    err.payload = parsed;
    throw err;
  }
  if (!parsed || typeof parsed !== 'object') {
    const err = new Error('控制端返回了无效的响应格式。');
    err.code = 'invalid_server_response';
    throw err;
  }
  return parsed;
}

async function pingServer(serverUrl, timeoutMs = 5000) {
  return requestJson(serverUrl, '/api/health', { method: 'GET', timeoutMs });
}

async function login({ serverUrl, username, password, deviceId, deviceName, machineFingerprint, appVersion }) {
  const cleanUser = String(username || '').trim();
  const cleanPass = String(password || '');
  if (!cleanUser || !cleanPass) {
    const err = new Error('请输入管理员分配的账号和密码。');
    err.code = 'credentials_required';
    throw err;
  }
  return requestJson(serverUrl, '/api/auth/login', {
    method: 'POST',
    body: {
      username: cleanUser,
      password: cleanPass,
      device_id: String(deviceId || ''),
      device_name: String(deviceName || ''),
      machine_fingerprint: String(machineFingerprint || ''),
      app_version: String(appVersion || ''),
      scope: 'client',
    },
    timeoutMs: 10000,
  });
}

async function changePassword({ serverUrl, token, oldPassword, newPassword }) {
  return requestJson(serverUrl, '/api/auth/change-password', {
    method: 'POST',
    token,
    body: {
      old_password: String(oldPassword || ''),
      new_password: String(newPassword || ''),
    },
    timeoutMs: 10000,
  });
}

async function reportClientAudit({ serverUrl, token, events }) {
  if (!token || !Array.isArray(events) || !events.length) return { ok: true, accepted: 0 };
  return requestJson(serverUrl, '/api/client/audit', {
    method: 'POST',
    token,
    body: { events: events.slice(0, 50) },
    timeoutMs: 6000,
  });
}

async function heartbeat({ serverUrl, token, deviceId }) {
  return requestJson(serverUrl, '/api/auth/heartbeat', {
    method: 'POST',
    token,
    body: { device_id: String(deviceId || '') },
    timeoutMs: 6000,
  });
}

async function logout({ serverUrl, token }) {
  if (!token) return { ok: true };
  return requestJson(serverUrl, '/api/auth/logout', {
    method: 'POST',
    token,
    body: {},
    timeoutMs: 4000,
  });
}

module.exports = {
  ERROR_MESSAGES,
  formatAuthError,
  pingServer,
  login,
  heartbeat,
  logout,
  changePassword,
  reportClientAudit,
};
