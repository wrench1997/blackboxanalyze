'use strict';
/**
 * Browser network-isolation status shared by the Electron main process and the
 * workbench renderer.
 *
 * P0-a audit (2026-11-05): out-of-scope HTTP/beacon/WebSocket are cancelled by
 * `webRequest`, but WebRTC UDP still reaches a local sink in all runs. The UI
 * must therefore say "HTTP/WS only", never "external network blocked".
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.BBANetworkIsolation = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  const LOOPBACK_PORTS = new Set(['18761', '18762', '19791', '19793']);
  const NETWORK_ISOLATION = Object.freeze({
    scope: 'http_ws_only',
    non_http_egress: 'unverified',
    label: 'HTTP/WS 已阻断 · UDP 未隔离',
    short: 'HTTP/WS only',
    detail: 'P0-a 审计：越界 HTTP/beacon/WebSocket 被取消；WebRTC UDP 仍到达本地 sink（每轮 4 个 20 字节 STUN 包）。外部站点主动探测/自动化保持关闭，直到进程级网络隔离通过。',
    audit_report: 'research/browser_egress_audit_20261105/report-2026-11-05T11-30-37-372Z.json',
    external_automation_allowed: false,
  });

  function isLoopbackAutomationOrigin(value) {
    if (typeof value !== 'string' || value.length > 2048) return false;
    try {
      const url = new URL(value);
      return ['http:', 'https:'].includes(url.protocol) && url.hostname === '127.0.0.1' &&
        LOOPBACK_PORTS.has(url.port) && (url.pathname === '/' || url.pathname === '') &&
        !url.username && !url.password && !url.search && !url.hash;
    } catch { return false; }
  }

  function statusForOrigin(value) {
    const local = isLoopbackAutomationOrigin(value);
    return {
      ...NETWORK_ISOLATION,
      target_kind: local ? 'local_fixture' : 'external_authorized',
      automation_allowed: local,
      blocked_code: local ? null : 'external_browser_automation_requires_network_isolation',
    };
  }

  return { NETWORK_ISOLATION, isLoopbackAutomationOrigin, statusForOrigin };
});
