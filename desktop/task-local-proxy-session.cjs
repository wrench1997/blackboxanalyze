'use strict';

const { TaskLocalProxy } = require('./task-local-proxy.cjs');
const { bindTaskMitmTrust } = require('./loopback-mitm-cert.cjs');

async function attachTaskLocalProxySession(taskSession, origin, { proxyOptions = {}, scopeContract = null, unscopedFixture = false } = {}) {
  if (!taskSession || typeof taskSession.setProxy !== 'function' ||
      typeof taskSession.forceReloadProxyConfig !== 'function')
    throw new Error('task_proxy_session_api_unavailable');

  // The caller must say which mode it wants. Attaching a session proxy with no
  // contract used to forward every request unchecked; that is now an explicit
  // choice so a forgotten contract fails here instead of silently widening scope.
  if (scopeContract === null && unscopedFixture !== true)
    throw new Error('task_proxy_scope_decision_required');

  const proxy = new TaskLocalProxy(origin, { ...proxyOptions, scopeContract, unscopedFixture });
  let tlsTrustConfigured = false;
  try {
    await proxy.start();
    if (origin.startsWith('https:')) {
      const trust = proxy.getMitmTrustReceipt();
      bindTaskMitmTrust(taskSession, origin, trust.fingerprint);
      tlsTrustConfigured = true;
    }
    await taskSession.setProxy(proxy.electronProxyConfig());
    await taskSession.forceReloadProxyConfig();
    return { proxy, proxyConfigured: true, tlsTrustConfigured };
  } catch (error) {
    try { taskSession.setCertificateVerifyProc?.(null); } catch {}
    try { await proxy.close(); } catch {}
    throw error;
  }
}

module.exports = { attachTaskLocalProxySession };
