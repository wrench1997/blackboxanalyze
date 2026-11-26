'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { validateAttestation, validateHostReport, decideExternalAutomation } = require('./attestation.cjs');

function validReport() {
  return {
    schema: 'bba-browser-container-isolation-v1',
    status: 'passed',
    startedAt: '2026-11-05T17:53:23.918Z',
    finishedAt: '2026-11-05T17:53:30.000Z',
    topology: { internalNetwork: 'bba-iso-net-1' },
    evidence: {
      browserRoutes: '172.19.0.0/16 dev eth0 proto kernel scope link src 172.19.0.4',
      proxy: { forwarded: 3, denied: 9 },
      sink: { before: { udp: 0 }, afterBrowser: { udp: 0 }, afterControl: { udp: 4 } },
    },
    checks: [
      'browser has no default route',
      'browser container has no direct external HTTP egress',
      'proxy denied out-of-scope requests',
      'isolated browser cannot reach the external UDP sink',
      'host control Chrome reaches the external UDP sink',
    ].map(name => ({ name, passed: true })),
  };
}

function validHostReport() {
  return {
    schema: 'bba-browser-isolation-host-v1',
    status: 'passed',
    startedAt: '2026-11-05T17:58:23.783Z',
    finishedAt: '2026-11-05T17:58:30.000Z',
    receipts: { shot: { screenshot_bytes: 11944, screenshot_sha256: 'a'.repeat(64) } },
    checks: [
      'host opens the external-like target through the proxy',
      'bounded click action returns a receipt',
      'bounded fill action returns a receipt',
      'screenshot is captured and hashed',
      'browser cannot send WebRTC UDP to the egress target',
      'host control Chrome reaches the egress target UDP',
    ].map(name => ({ name, passed: true })),
  };
}

test('a complete container report is a valid attestation', () => {
  const result = validateAttestation(validReport(), { now: Date.parse('2026-11-06T00:00:00Z') });
  assert.equal(result.valid, true, JSON.stringify(result.reasons));
});

test('a leaked UDP report or missing positive control invalidates the attestation', () => {
  const leaked = validReport();
  leaked.evidence.sink.afterBrowser.udp = 4;
  assert.equal(validateAttestation(leaked, { now: Date.parse('2026-11-06T00:00:00Z') }).valid, false);
  const noControl = validReport();
  noControl.evidence.sink.afterControl.udp = 0;
  const result = validateAttestation(noControl, { now: Date.parse('2026-11-06T00:00:00Z') });
  assert.equal(result.valid, false);
  assert.ok(result.reasons.includes('control_udp_missing'));
});

test('a stale or unproven report cannot unlock external automation', () => {
  const stale = validateAttestation(validReport(), { now: Date.parse('2026-12-01T00:00:00Z') });
  assert.equal(stale.valid, false);
  assert.ok(stale.reasons.includes('stale'));
});

test('host action receipts are a second, separate admission gate', () => {
  const now = Date.parse('2026-11-06T00:00:00Z');
  const host = validHostReport();
  assert.equal(validateHostReport(host, { now }).valid, true);
  const leaked = validHostReport();
  leaked.checks = leaked.checks.filter(row => row.name !== 'browser cannot send WebRTC UDP to the egress target');
  assert.equal(validateHostReport(leaked, { now }).valid, false);
  const noShot = validHostReport();
  noShot.receipts.shot.screenshot_sha256 = 'bad';
  assert.equal(validateHostReport(noShot, { now }).valid, false);
});

test('external automation still requires the container host, never the Electron BrowserView', () => {
  const report = validReport();
  const now = Date.parse('2026-11-06T00:00:00Z');
  const local = decideExternalAutomation({ origin: 'http://127.0.0.1:19793', attestation: report, host: 'electron_browserview', now });
  assert.equal(local.allowed, true);
  const electron = decideExternalAutomation({ origin: 'https://example.test', attestation: report, host: 'electron_browserview', now });
  assert.equal(electron.allowed, false);
  assert.equal(electron.code, 'external_browser_automation_requires_container_host');
  assert.equal(electron.host, 'container_chromium');
  const container = decideExternalAutomation({ origin: 'https://example.test', attestation: report, host: 'container_chromium', now });
  assert.equal(container.allowed, true);
  const withoutHost = decideExternalAutomation({ origin: 'https://example.test', attestation: report,
    hostReport: null, host: 'container_chromium', now });
  assert.equal(withoutHost.allowed, false);
  assert.equal(withoutHost.code, 'external_browser_automation_requires_host_attestation');
  const withHost = decideExternalAutomation({ origin: 'https://example.test', attestation: report,
    hostReport: validHostReport(), host: 'container_chromium', now });
  assert.equal(withHost.allowed, true);
  const missing = decideExternalAutomation({ origin: 'https://example.test', attestation: null, host: 'container_chromium', now });
  assert.equal(missing.allowed, false);
  assert.equal(missing.code, 'external_browser_automation_requires_network_isolation');
});
