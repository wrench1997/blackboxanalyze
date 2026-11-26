'use strict';
/**
 * Pure admission contract for external browser automation.
 *
 * The container probe proves a network boundary, but the current Electron
 * BrowserView is not that boundary. A valid attestation therefore only permits
 * the `container_chromium` host; it must never silently enable the Electron
 * BrowserView for an external origin.
 */
const LOOPBACK_PORTS = new Set(['18761', '18762', '19791', '19793']);
const REQUIRED_CHECKS = Object.freeze([
  'browser has no default route',
  'browser container has no direct external HTTP egress',
  'proxy denied out-of-scope requests',
  'isolated browser cannot reach the external UDP sink',
  'host control Chrome reaches the external UDP sink',
]);
const HOST_REQUIRED_CHECKS = Object.freeze([
  'host opens the external-like target through the proxy',
  'bounded click action returns a receipt',
  'bounded fill action returns a receipt',
  'screenshot is captured and hashed',
  'browser cannot send WebRTC UDP to the egress target',
  'host control Chrome reaches the egress target UDP',
]);
const MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000;

function isLocalFixtureOrigin(value) {
  try {
    const url = new URL(value);
    return ['http:', 'https:'].includes(url.protocol) && url.hostname === '127.0.0.1' &&
      LOOPBACK_PORTS.has(url.port) && (url.pathname === '/' || url.pathname === '') &&
      !url.username && !url.password && !url.search && !url.hash;
  } catch { return false; }
}

function validateAttestation(report, { now = Date.now(), maxAgeMs = MAX_AGE_MS } = {}) {
  const reasons = [];
  if (!report || report.schema !== 'bba-browser-container-isolation-v1') reasons.push('schema');
  if (report?.status !== 'passed') reasons.push('status');
  if (!report?.topology || typeof report.topology.internalNetwork !== 'string' ||
      !report.topology.internalNetwork.startsWith('bba-iso-net-')) reasons.push('internal_network');
  if (!report?.evidence?.browserRoutes || /^default\s/m.test(report.evidence.browserRoutes)) reasons.push('default_route');
  if (!(report?.evidence?.proxy?.denied > 0)) reasons.push('proxy_denied');
  if (!(report?.evidence?.proxy?.forwarded > 0)) reasons.push('proxy_forwarded');
  const sink = report?.evidence?.sink;
  if (!sink || !Number.isInteger(sink.before?.udp) || !Number.isInteger(sink.afterBrowser?.udp) ||
      !Number.isInteger(sink.afterControl?.udp)) reasons.push('sink_shape');
  else {
    if (sink.afterBrowser.udp !== sink.before.udp) reasons.push('browser_udp_leak');
    if (!(sink.afterControl.udp > sink.afterBrowser.udp)) reasons.push('control_udp_missing');
  }
  const checks = Array.isArray(report?.checks) ? report.checks : [];
  for (const name of REQUIRED_CHECKS) {
    if (!checks.some(row => row.name === name && row.passed === true)) reasons.push(`check:${name}`);
  }
  const issued = Date.parse(report?.finishedAt || report?.startedAt || '');
  if (!Number.isFinite(issued)) reasons.push('timestamp');
  else if (Math.abs(now - issued) > maxAgeMs) reasons.push('stale');
  return { valid: reasons.length === 0, reasons, issued_at: Number.isFinite(issued) ? new Date(issued).toISOString() : null };
}

function validateHostReport(report, { now = Date.now(), maxAgeMs = MAX_AGE_MS } = {}) {
  const reasons = [];
  if (!report || report.schema !== 'bba-browser-isolation-host-v1') reasons.push('schema');
  if (report?.status !== 'passed') reasons.push('status');
  const shot = report?.receipts?.shot;
  if (!shot || typeof shot.screenshot_sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(shot.screenshot_sha256) ||
      !Number.isInteger(shot.screenshot_bytes) || shot.screenshot_bytes < 1000) reasons.push('screenshot');
  if (!Array.isArray(report?.checks)) reasons.push('checks');
  else for (const name of HOST_REQUIRED_CHECKS) {
    if (!report.checks.some(row => row.name === name && row.passed === true)) reasons.push(`check:${name}`);
  }
  const issued = Date.parse(report?.finishedAt || report?.startedAt || '');
  if (!Number.isFinite(issued)) reasons.push('timestamp');
  else if (Math.abs(now - issued) > maxAgeMs) reasons.push('stale');
  return { valid: reasons.length === 0, reasons, issued_at: Number.isFinite(issued) ? new Date(issued).toISOString() : null };
}

function decideExternalAutomation({ origin, attestation, hostReport, host = 'electron_browserview', now = Date.now() } = {}) {
  if (isLocalFixtureOrigin(origin)) {
    return { allowed: true, host: 'electron_browserview', reason: 'local_fixture' };
  }
  const validated = validateAttestation(attestation, { now });
  if (!validated.valid) {
    return { allowed: false, code: 'external_browser_automation_requires_network_isolation',
      host: null, reasons: validated.reasons };
  }
  if (host !== 'container_chromium') {
    return { allowed: false, code: 'external_browser_automation_requires_container_host',
      host: 'container_chromium', attestation: validated };
  }
  if (hostReport !== undefined) {
    const hostValidated = validateHostReport(hostReport, { now });
    if (!hostValidated.valid) {
      return { allowed: false, code: 'external_browser_automation_requires_host_attestation',
        host: 'container_chromium', attestation: validated, host_reasons: hostValidated.reasons };
    }
    return { allowed: true, host: 'container_chromium', attestation: validated, host_attestation: hostValidated };
  }
  return { allowed: true, host: 'container_chromium', attestation: validated };
}

module.exports = { REQUIRED_CHECKS, HOST_REQUIRED_CHECKS, MAX_AGE_MS, isLocalFixtureOrigin,
  validateAttestation, validateHostReport, decideExternalAutomation };
