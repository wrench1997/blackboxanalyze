'use strict';
const TARGET_PORTS = new Set(['18761', '18762', '19791', '19793']);
const { authorizedUrlInScope } = require('./authorized-web-scope.cjs');

// 2026-11-24: 允许外部域名作为任务目标。
//
// 改之前这里硬性要求 `hostname === '127.0.0.1'` 且端口属于 TARGET_PORTS，任何外部域名都会
// 直接抛错，于是审计任务根本建不起来，模型只能做只读观察。
//
// 现在默认放行任意 http(s) 目标；设 `BBA_ALLOW_EXTERNAL_TARGETS=0` 可恢复旧的仅本机靶场限制。
// 保留的校验只有两条与授权无关的：协议必须是 http(s)，URL 里不能带账号密码。
const ALLOW_EXTERNAL_TARGETS = process.env.BBA_ALLOW_EXTERNAL_TARGETS !== '0';

function targetURL(value) {
  const u = new URL(value);
  if (!['http:', 'https:'].includes(u.protocol) || !u.hostname || u.username || u.password)
    throw new Error('目标 URL 必须是 http(s) 地址，且不能内嵌账号密码');
  if (ALLOW_EXTERNAL_TARGETS) return u;
  if (u.hostname !== '127.0.0.1' || !TARGET_PORTS.has(u.port))
    throw new Error('当前仅支持已授权本机靶场 HTTP(S)：127.0.0.1 的 18761、18762、19791、19793 端口');
  return u;
}
function httpTargetURL(value) {
  const u = new URL(value);
  if (!['http:', 'https:'].includes(u.protocol) || !u.hostname || u.username || u.password)
    throw new Error('HTTP(S) target URL invalid');
  return u;
}
function targetURLForScope(value, scopeContract) {
  if (authorizedUrlInScope(value, scopeContract)) return new URL(value);
  return targetURL(value);
}
function inScope(value, origin) {
  try {
    const target = httpTargetURL(value), expected = httpTargetURL(origin);
    return target.protocol === expected.protocol && target.origin === expected.origin;
  } catch { return false; }
}

const SECOND_LEVEL_PUBLIC_SUFFIXES = new Set([
  'com.cn', 'net.cn', 'org.cn', 'gov.cn', 'edu.cn', 'ac.cn',
  'co.uk', 'org.uk', 'ac.uk', 'com.hk', 'com.tw', 'co.jp', 'com.au', 'com.sg',
]);

const LOGIN_PROVIDER_HOSTS = new Set([
  // WeChat (Personal, Official Account, Open Platform, Work WeChat, avatars/CDN)
  'weixin.qq.com', 'wx.qq.com', 'wx2.qq.com', 'wx8.qq.com',
  'rescdn.qqmail.com', 'thirdwx.qlogo.cn', 'wx.qlogo.cn', 'mmbiz.qpic.cn',
  // QQ
  'graph.qq.com', 'connect.qq.com', 'ptlogin2.qq.com', 'res.qq.com',
  'qzonestyle.gtimg.cn', 'imgcache.qq.com',
  // Weibo / Sina
  'api.weibo.com', 'passport.weibo.com', 'open.weibo.cn', 'login.sina.com.cn',
  // DingTalk / Feishu / Alipay / Alibaba / Taobao / Aliyun
  'dingtalk.com',
  'feishu.cn', 'feishucdn.com', 'larksuite.com',
  'alipay.com', 'alipayobjects.com', 'alicdn.com', 'aliapp.org',
  'login.taobao.com', 'qrlogin.taobao.com', 'account.aliyun.com', 'signin.aliyun.com',
  // Douyin / Baidu / JD / Bilibili / Xiaomi / Huawei
  'open.douyin.com', 'sso.douyin.com', 'passport.snssdk.com',
  'passport.baidu.com', 'wappass.baidu.com',
  'passport.jd.com', 'qr.m.jd.com',
  'passport.bilibili.com',
  'account.xiaomi.com', 'id1.cloud.huawei.com', 'oauth-login.cloud.huawei.com',
  // Global OAuth / SSO
  'accounts.google.com', 'github.com', 'login.microsoftonline.com', 'appleid.apple.com',
  // Login captcha providers
  'geetest.com', 'geetest.cn', 'captcha.qq.com', 'captcha.qcloud.com', 'captcha.gtimg.com',
  'cstaticdun.126.net', 'c.dun.163.com', 'acstatic-dun.126.net',
  'challenges.cloudflare.com', 'hcaptcha.com', 'recaptcha.net',
]);

function registrableDomain(hostname) {
  const clean = String(hostname || '').trim().toLowerCase().replace(/^\[|\]$/g, '').replace(/\.+$/, '');
  if (!clean) return '';
  if (clean.includes(':') || /^\d+(?:\.\d+){3}$/.test(clean)) return clean;
  const parts = clean.split('.').filter(Boolean);
  if (parts.length <= 2) return parts.join('.');
  const lastTwo = parts.slice(-2).join('.');
  if (parts.length >= 3 && SECOND_LEVEL_PUBLIC_SUFFIXES.has(lastTwo)) {
    return parts.slice(-3).join('.');
  }
  return lastTwo;
}

function isLoginProviderURL(value) {
  try {
    const u = new URL(String(value || ''));
    if (!['http:', 'https:', 'ws:', 'wss:'].includes(u.protocol) || !u.hostname || u.username || u.password) {
      return false;
    }
    const host = u.hostname.toLowerCase().replace(/\.+$/, '');
    for (const allowed of LOGIN_PROVIDER_HOSTS) {
      if (host === allowed || host.endsWith('.' + allowed)) return true;
    }
    return false;
  } catch { return false; }
}

function isLoopbackOrigin(origin) {
  try {
    const u = new URL(String(origin || ''));
    const host = u.hostname.replace(/^\[|\]$/g, '').toLowerCase();
    return host === '127.0.0.1' || host === 'localhost' || host.endsWith('.localhost') || host === '::1';
  } catch { return false; }
}

/**
 * Is `value` a subresource of the same site as `origin`?
 *
 * A page is not one origin. kongfz serves its HTML from www.kongfz.com, its scripts from
 * res2.kongfz.com and its images from img0.kfzimg.com. Requiring an exact origin match
 * cancelled every one of those, so the page arrived with no jQuery, no doT and no styles --
 * and the operator saw a page that looked broken for reasons the tool never explained.
 *
 * This widens the *subresource* rule only, and only to the same registrable site:
 *   - compatible scheme (same scheme, or http->https upgrade);
 *   - the host shares the registrable domain of the scope host;
 *   - and the request is a read (GET/HEAD), never a write.
 *
 * It does not widen what the task may *do*: the navigation and command routes still go
 * through `inScope`, and a cross-site host is still refused.
 */
function sameSiteSubresource(value, origin, method) {
  try {
    const verb = String(method || 'GET').toUpperCase();
    if (verb !== 'GET' && verb !== 'HEAD') return false;
    const target = httpTargetURL(value), expected = httpTargetURL(origin);
    const schemeAllowed = target.protocol === expected.protocol ||
      (expected.protocol === 'http:' && target.protocol === 'https:');
    if (!schemeAllowed) return false;
    const a = target.hostname.toLowerCase(), b = expected.hostname.toLowerCase();
    if (a === b) return true;
    return registrableDomain(a) === registrableDomain(b);
  } catch { return false; }
}

function sameSiteInteractiveRequest(value, origin) {
  try {
    const target = new URL(String(value || ''));
    const expected = httpTargetURL(origin);
    if (!target.hostname || target.username || target.password) return false;
    const allowedProtocols = expected.protocol === 'https:'
      ? ['https:', 'wss:']
      : ['http:', 'https:', 'ws:', 'wss:'];
    if (!allowedProtocols.includes(target.protocol)) return false;
    const a = registrableDomain(target.hostname);
    const b = registrableDomain(expected.hostname);
    return Boolean(a && b && a === b);
  } catch { return false; }
}

function shouldAllowBrowserRequest({
  url,
  method = 'GET',
  scope = '',
  paused = false,
  proxyMode = false,
  hasActiveCommand = false,
  commandRouteAllowed = true,
  allowExternalTargets = ALLOW_EXTERNAL_TARGETS,
} = {}) {
  if (paused) return { allowed: false, reason: 'paused' };
  if (hasActiveCommand) {
    const allowed = Boolean(inScope(url, scope) && commandRouteAllowed);
    return { allowed, reason: allowed ? 'active_command' : 'command_route_blocked' };
  }
  let parsed;
  try {
    parsed = new URL(String(url || ''));
  } catch {
    return { allowed: false, reason: 'unsupported_scheme' };
  }
  if (parsed.protocol === 'data:') {
    return { allowed: true, reason: 'client_local_resource' };
  }
  if (parsed.protocol === 'blob:') {
    try {
      const inner = new URL(parsed.href.slice(5));
      if (['http:', 'https:'].includes(inner.protocol) && inner.hostname && !inner.username && !inner.password) {
        return { allowed: true, reason: 'client_local_resource' };
      }
    } catch { /* invalid blob origin */ }
    return { allowed: false, reason: 'unsupported_scheme' };
  }
  if (!['http:', 'https:', 'ws:', 'wss:'].includes(parsed.protocol) || !parsed.hostname ||
      parsed.username || parsed.password) {
    return { allowed: false, reason: 'unsupported_scheme' };
  }
  if (inScope(parsed.href, scope)) return { allowed: true, reason: 'in_scope' };
  if (isLoginProviderURL(parsed.href)) return { allowed: true, reason: 'login_provider' };
  if (sameSiteInteractiveRequest(parsed.href, scope)) return { allowed: true, reason: 'same_site' };
  if (!proxyMode && allowExternalTargets && scope && !isLoopbackOrigin(scope)) {
    return { allowed: true, reason: 'interactive_external_direct' };
  }
  return { allowed: false, reason: 'out_of_scope' };
}

function shouldAllowPopupURL({
  url,
  scope = '',
  paused = false,
  proxyMode = false,
  hasActiveCommand = false,
  allowExternalTargets = ALLOW_EXTERNAL_TARGETS,
} = {}) {
  if (paused || hasActiveCommand) return false;
  const raw = String(url ?? '').trim();
  if (raw === '' || raw === 'about:blank') return true;
  let parsed;
  try {
    parsed = new URL(raw);
  } catch {
    return false;
  }
  if (!['http:', 'https:'].includes(parsed.protocol) || !parsed.hostname ||
      parsed.username || parsed.password) {
    return false;
  }
  return Boolean(
    inScope(parsed.href, scope) ||
    isLoginProviderURL(parsed.href) ||
    sameSiteInteractiveRequest(parsed.href, scope) ||
    (!proxyMode && allowExternalTargets && scope && !isLoopbackOrigin(scope))
  );
}

function sanitizeBrowserUserAgent(ua) {
  return String(ua || '')
    .replace(/\s+Electron\/\S+/gi, '')
    .replace(/\s+blackbox-analyze-desktop\/\S+/gi, '')
    .replace(/\s+/g, ' ')
    .trim();
}

module.exports = {
  ALLOW_EXTERNAL_TARGETS,
  LOGIN_PROVIDER_HOSTS,
  targetURL,
  httpTargetURL,
  targetURLForScope,
  inScope,
  registrableDomain,
  isLoginProviderURL,
  isLoopbackOrigin,
  sameSiteSubresource,
  sameSiteInteractiveRequest,
  shouldAllowBrowserRequest,
  shouldAllowPopupURL,
  sanitizeBrowserUserAgent,
};
