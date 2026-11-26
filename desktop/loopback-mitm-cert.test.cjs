'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { createPrivateKey, X509Certificate } = require('node:crypto');
const { createSecureContext } = require('node:tls');
const {
  CERTIFICATE_LIFETIME_MS,
  bindLoopbackMitmTrust,
  bindTaskMitmTrust,
  generateLoopbackFixtureServerChain,
  generateLoopbackMitmCertificate,
  normalizedFingerprint,
} = require('./loopback-mitm-cert.cjs');

test('MITM leaf is ephemeral, server-only, and valid only for the loopback target IP', async () => {
  const now = Date.now();
  const certificate = await generateLoopbackMitmCertificate({ now });
  const parsed = new X509Certificate(certificate.certPem);
  const privateKey = createPrivateKey(certificate.keyPem);

  assert.equal(parsed.subject, 'CN=127.0.0.1');
  assert.equal(parsed.issuer, parsed.subject);
  assert.equal(parsed.ca, false);
  assert.equal(parsed.checkIP('127.0.0.1'), '127.0.0.1');
  assert.equal(parsed.checkIP('127.0.0.2'), undefined);
  assert.equal(privateKey.asymmetricKeyType, 'rsa');
  assert.equal(normalizedFingerprint(parsed.fingerprint256), certificate.fingerprint);
  assert.ok(Date.parse(certificate.notAfter) > now);
  assert.ok(Date.parse(certificate.notAfter) <= now + CERTIFICATE_LIFETIME_MS + 60_000);
  assert.doesNotThrow(() => createSecureContext({
    key: certificate.keyPem,
    cert: certificate.certPem,
    minVersion: 'TLSv1.2',
    ALPNProtocols: ['http/1.1'],
  }));
  assert.equal(JSON.stringify({ fingerprint: certificate.fingerprint }).includes(certificate.keyPem), false);
});

test('MITM trust accepts only the generated leaf certificate for the task host', async () => {
  const certificate = await generateLoopbackMitmCertificate();
  const differentCertificate = await generateLoopbackMitmCertificate();
  let verify;
  const session = { setCertificateVerifyProc: proc => { verify = proc; } };
  const receipt = bindLoopbackMitmTrust(session, 'https://127.0.0.1:19793', certificate.fingerprint);
  assert.deepEqual(receipt, {
    hostname: '127.0.0.1',
    fingerprint: certificate.fingerprint,
    trust_scope: 'task_session_exact_leaf',
  });

  const check = request => new Promise(resolve => verify(request, resolve));
  assert.equal(await check({ hostname: '127.0.0.1', certificate: { data: certificate.certPem } }), 0);
  assert.equal(await check({ hostname: '127.0.0.2', certificate: { data: certificate.certPem } }), -3);
  assert.equal(await check({ hostname: '127.0.0.1', certificate: { data: differentCertificate.certPem } }), -3);
  assert.equal(await check({ hostname: 'example.com', certificate: { data: certificate.certPem } }), -3);
});

test('isolated HTTPS fixture uses a temporary CA and a loopback-only server leaf', async () => {
  const now = Date.now();
  const chain = await generateLoopbackFixtureServerChain({ now });
  const ca = new X509Certificate(chain.caPem);
  const leaf = new X509Certificate(chain.certPem);
  const privateKey = createPrivateKey(chain.keyPem);

  assert.equal(ca.ca, true);
  assert.equal(leaf.ca, false);
  assert.equal(leaf.issuer, ca.subject);
  assert.equal(leaf.checkIP('127.0.0.1'), '127.0.0.1');
  assert.equal(leaf.checkIP('127.0.0.2'), undefined);
  assert.equal(privateKey.asymmetricKeyType, 'rsa');
  assert.equal(normalizedFingerprint(ca.fingerprint256), chain.caFingerprint);
  assert.equal(normalizedFingerprint(leaf.fingerprint256), chain.leafFingerprint);
  assert.ok(Date.parse(chain.notAfter) > now);
  assert.ok(Date.parse(chain.notAfter) <= now + 60 * 60_000 + 60_000);
  assert.doesNotThrow(() => createSecureContext({ key: chain.keyPem, cert: chain.certPem }));
  assert.equal(JSON.stringify({ caFingerprint: chain.caFingerprint }).includes(chain.keyPem), false);
});

test('authorized website MITM trust is tied to one DNS hostname and one ephemeral leaf', async () => {
  const certificate = await generateLoopbackMitmCertificate({ hostname: 'app.example.test' });
  const parsed = new X509Certificate(certificate.certPem);
  assert.equal(parsed.checkHost('app.example.test'), 'app.example.test');
  assert.equal(parsed.checkHost('api.example.test'), undefined);
  let verify;
  const session = { setCertificateVerifyProc: proc => { verify = proc; } };
  const receipt = bindTaskMitmTrust(session, 'https://app.example.test:443', certificate.fingerprint);
  assert.equal(receipt.hostname, 'app.example.test');
  const check = request => new Promise(resolve => verify(request, resolve));
  assert.equal(await check({ hostname: 'app.example.test', certificate: { data: certificate.certPem } }), 0);
  assert.equal(await check({ hostname: 'api.example.test', certificate: { data: certificate.certPem } }), -3);
  assert.throws(() => bindTaskMitmTrust(session, 'https://app.example.test/path', certificate.fingerprint),
    /mitm_trust_scope_invalid/);
});

test('MITM trust cannot be bound outside the exact HTTPS loopback task origin', () => {
  const session = { setCertificateVerifyProc() {} };
  const fingerprint = 'AB'.repeat(32);
  assert.throws(() => bindLoopbackMitmTrust(session, 'http://127.0.0.1:19793', fingerprint), /mitm_trust_scope_invalid/);
  assert.throws(() => bindLoopbackMitmTrust(session, 'https://example.com:443', fingerprint), /mitm_trust_scope_invalid/);
  assert.throws(() => bindLoopbackMitmTrust(session, 'https://127.0.0.1', fingerprint), /mitm_trust_scope_invalid/);
  assert.throws(() => bindLoopbackMitmTrust(session, 'https://127.0.0.1:19793', 'not-a-fingerprint'), /mitm_trust_scope_invalid/);
});
