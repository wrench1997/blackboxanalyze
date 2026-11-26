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

/**
 * Is `value` a subresource of the same site as `origin`?
 *
 * A page is not one origin. kongfz serves its HTML from www.kongfz.com, its scripts from
 * res2.kongfz.com and its images from img0.kfzimg.com. Requiring an exact origin match
 * cancelled every one of those, so the page arrived with no jQuery, no doT and no styles --
 * and the operator saw a page that looked broken for reasons the tool never explained.
 *
 * This widens the *subresource* rule only, and only to the same registrable site:
 *   - same scheme;
 *   - the host is equal to, or a subdomain of, the scope host, or vice versa;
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
    if (target.protocol !== expected.protocol) return false;
    const a = target.hostname.toLowerCase(), b = expected.hostname.toLowerCase();
    if (a === b) return true;
    // Compare the registrable name: `www.kongfz.com` and `res2.kongfz.com` both reduce to
    // `kongfz.com`, so the script host is admitted. The earlier version also required one
    // host to be a suffix of the other, which rejected exactly this case -- the scope host
    // carries a `www.` label that the script host does not.
    //
    // This is a last-two-labels heuristic, not the public suffix list. It is deliberately
    // narrow: it only ever admits a host that shares the scope's own registrable name, and
    // the caller has already restricted this to GET/HEAD.
    const registrable = (host) => host.split('.').slice(-2).join('.');
    return registrable(a) === registrable(b);
  } catch { return false; }
}

module.exports = { targetURL, httpTargetURL, targetURLForScope, inScope, sameSiteSubresource };
