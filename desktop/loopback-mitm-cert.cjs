'use strict';

require('reflect-metadata');

const { randomBytes, webcrypto, X509Certificate } = require('node:crypto');
const { createSecureContext } = require('node:tls');
const x509 = require('@peculiar/x509');
const net = require('node:net');
const { domainToASCII } = require('node:url');

x509.cryptoProvider.set(webcrypto);

const TARGET_IP = '127.0.0.1';
const CERTIFICATE_LIFETIME_MS = 8 * 60 * 60 * 1000;
const SERVER_AUTH_OID = '1.3.6.1.5.5.7.3.1';

function pemBlock(label, bytes) {
  const base64 = Buffer.from(bytes).toString('base64');
  return `-----BEGIN ${label}-----\n${base64.match(/.{1,64}/g).join('\n')}\n-----END ${label}-----\n`;
}

function serialNumber() {
  const bytes = randomBytes(16);
  bytes[0] &= 0x7f;
  if (bytes.every(byte => byte === 0)) bytes[15] = 1;
  return bytes.toString('hex');
}

async function generateLoopbackMitmCertificate({ now = Date.now(), hostname = TARGET_IP } = {}) {
  if (!Number.isFinite(now)) throw new Error('mitm_certificate_clock_invalid');
  hostname = normalizeCertificateHost(hostname);
  const signingAlgorithm = {
    name: 'RSASSA-PKCS1-v1_5',
    hash: 'SHA-256',
    publicExponent: new Uint8Array([1, 0, 1]),
    modulusLength: 2048,
  };
  const keys = await webcrypto.subtle.generateKey(signingAlgorithm, true, ['sign', 'verify']);
  const certificate = await x509.X509CertificateGenerator.createSelfSigned({
    serialNumber: serialNumber(),
    name: `CN=${hostname}`,
    notBefore: new Date(now - 60_000),
    notAfter: new Date(now + CERTIFICATE_LIFETIME_MS),
    signingAlgorithm,
    keys,
    extensions: [
      new x509.BasicConstraintsExtension(false, undefined, true),
      new x509.KeyUsagesExtension(
        x509.KeyUsageFlags.digitalSignature | x509.KeyUsageFlags.keyEncipherment,
        true,
      ),
      new x509.ExtendedKeyUsageExtension([SERVER_AUTH_OID], true),
      new x509.SubjectAlternativeNameExtension([
        { type: net.isIP(hostname) ? x509.IP : x509.DNS, value: hostname },
      ], false),
      await x509.SubjectKeyIdentifierExtension.create(keys.publicKey),
    ],
  });
  const certPem = certificate.toString('pem');
  const keyPem = pemBlock('PRIVATE KEY', await webcrypto.subtle.exportKey('pkcs8', keys.privateKey));
  const parsed = new X509Certificate(certPem);
  const matchedHost = net.isIP(hostname) ? parsed.checkIP(hostname) : parsed.checkHost(hostname);
  if (parsed.ca || matchedHost !== hostname)
    throw new Error('mitm_certificate_constraints_invalid');
  // Fail before binding a proxy if Electron/Node cannot load the generated material.
  createSecureContext({ key: keyPem, cert: certPem, minVersion: 'TLSv1.2', ALPNProtocols: ['http/1.1'] });
  return {
    certPem,
    keyPem,
    hostname,
    fingerprint: parsed.fingerprint256.replace(/:/g, '').toUpperCase(),
    notAfter: parsed.validTo,
  };
}

async function generateLoopbackFixtureServerChain({ now = Date.now(), hostname = TARGET_IP } = {}) {
  if (!Number.isFinite(now)) throw new Error('fixture_certificate_clock_invalid');
  hostname = normalizeCertificateHost(hostname);
  const signingAlgorithm = {
    name: 'RSASSA-PKCS1-v1_5',
    hash: 'SHA-256',
    publicExponent: new Uint8Array([1, 0, 1]),
    modulusLength: 2048,
  };
  const notBefore = new Date(now - 60_000);
  const notAfter = new Date(now + 60 * 60_000);
  const caKeys = await webcrypto.subtle.generateKey(signingAlgorithm, true, ['sign', 'verify']);
  const ca = await x509.X509CertificateGenerator.createSelfSigned({
    serialNumber: serialNumber(),
    name: 'CN=Blackbox Analyze Temporary Fixture Root',
    notBefore,
    notAfter,
    signingAlgorithm,
    keys: caKeys,
    extensions: [
      new x509.BasicConstraintsExtension(true, 0, true),
      new x509.KeyUsagesExtension(x509.KeyUsageFlags.keyCertSign | x509.KeyUsageFlags.cRLSign, true),
      await x509.SubjectKeyIdentifierExtension.create(caKeys.publicKey),
    ],
  });
  const serverKeys = await webcrypto.subtle.generateKey(signingAlgorithm, true, ['sign', 'verify']);
  const leaf = await x509.X509CertificateGenerator.create({
    serialNumber: serialNumber(),
    issuer: ca.subject,
    subject: `CN=${hostname}`,
    notBefore,
    notAfter,
    signingAlgorithm,
    publicKey: serverKeys.publicKey,
    signingKey: caKeys.privateKey,
    extensions: [
      new x509.BasicConstraintsExtension(false, undefined, true),
      new x509.KeyUsagesExtension(
        x509.KeyUsageFlags.digitalSignature | x509.KeyUsageFlags.keyEncipherment,
        true,
      ),
      new x509.ExtendedKeyUsageExtension([SERVER_AUTH_OID], true),
      new x509.SubjectAlternativeNameExtension([
        { type: net.isIP(hostname) ? x509.IP : x509.DNS, value: hostname },
      ], false),
      await x509.SubjectKeyIdentifierExtension.create(serverKeys.publicKey),
    ],
  });
  const caPem = ca.toString('pem');
  const certPem = leaf.toString('pem');
  const keyPem = pemBlock('PRIVATE KEY', await webcrypto.subtle.exportKey('pkcs8', serverKeys.privateKey));
  const parsedCa = new X509Certificate(caPem);
  const parsedLeaf = new X509Certificate(certPem);
  const matchedHost = net.isIP(hostname) ? parsedLeaf.checkIP(hostname) : parsedLeaf.checkHost(hostname);
  if (!parsedCa.ca || parsedLeaf.ca || matchedHost !== hostname ||
      parsedLeaf.issuer !== parsedCa.subject)
    throw new Error('fixture_certificate_constraints_invalid');
  createSecureContext({ key: keyPem, cert: certPem, minVersion: 'TLSv1.2', ALPNProtocols: ['http/1.1'] });
  return { caPem, certPem, keyPem, caFingerprint: parsedCa.fingerprint256.replace(/:/g, '').toUpperCase(),
    leafFingerprint: parsedLeaf.fingerprint256.replace(/:/g, '').toUpperCase(), notAfter: parsedLeaf.validTo };
}

function normalizedFingerprint(value) {
  return typeof value === 'string' ? value.replace(/[^a-f0-9]/gi, '').toUpperCase() : '';
}

function normalizeCertificateHost(value) {
  if (typeof value !== 'string' || value.length < 1 || value.length > 253)
    throw new Error('mitm_certificate_hostname_invalid');
  const raw = value.replace(/^\[|\]$/g, '').replace(/\.$/, '').toLowerCase();
  if (net.isIP(raw)) return raw;
  const ascii = domainToASCII(raw);
  if (!ascii || ascii.length > 253 || ascii.includes('*') ||
      ascii.split('.').some(label => !/^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/.test(label)))
    throw new Error('mitm_certificate_hostname_invalid');
  return ascii;
}

function bindTaskMitmTrust(taskSession, origin, certificateFingerprint) {
  if (!taskSession || typeof taskSession.setCertificateVerifyProc !== 'function')
    throw new Error('mitm_session_certificate_api_unavailable');
  let target;
  try { target = new URL(origin); } catch { throw new Error('mitm_origin_invalid'); }
  let hostname;
  try { hostname = normalizeCertificateHost(target.hostname); } catch { throw new Error('mitm_trust_scope_invalid'); }
  const expectedFingerprint = normalizedFingerprint(certificateFingerprint);
  // URL omits an explicitly written default port (https://host:443). The
  // certificate is host-bound; the proxy separately enforces the exact origin
  // including its effective port.
  if (target.protocol !== 'https:' || target.username || target.password ||
      (target.pathname !== '/' && target.pathname !== '') || target.search || target.hash ||
      !expectedFingerprint || expectedFingerprint.length !== 64)
    throw new Error('mitm_trust_scope_invalid');

  taskSession.setCertificateVerifyProc((request, callback) => {
    let requestFingerprint = '';
    try {
      const certificatePem = request?.certificate?.data;
      if (typeof certificatePem === 'string')
        requestFingerprint = normalizedFingerprint(new X509Certificate(certificatePem).fingerprint256);
    } catch {}
    if (request?.hostname === hostname && requestFingerprint === expectedFingerprint) {
      callback(0);
      return;
    }
    callback(-3);
  });
  return { hostname, fingerprint: expectedFingerprint, trust_scope: 'task_session_exact_leaf' };
}

function bindLoopbackMitmTrust(taskSession, origin, certificateFingerprint) {
  let target;
  try { target = new URL(origin); } catch { throw new Error('mitm_origin_invalid'); }
  if (target.protocol !== 'https:' || target.hostname !== TARGET_IP || !target.port)
    throw new Error('mitm_trust_scope_invalid');
  return bindTaskMitmTrust(taskSession, origin, certificateFingerprint);
}

module.exports = {
  CERTIFICATE_LIFETIME_MS,
  bindTaskMitmTrust,
  bindLoopbackMitmTrust,
  generateLoopbackMitmCertificate,
  generateLoopbackFixtureServerChain,
  normalizedFingerprint,
  normalizeCertificateHost,
};
