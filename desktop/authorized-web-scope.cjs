'use strict';

const { randomUUID } = require('node:crypto');
const dns = require('node:dns/promises');
const net = require('node:net');
const path = require('node:path');

const MAX_DNS_PINS = 8;
const MAX_REQUESTS = 200;
const MAX_RESPONSE_BYTES = 256 * 1024;
const SENSITIVE_QUERY_ATOMS = new Set([
  'auth', 'authorization', 'bearer', 'cookie', 'credential', 'credentials',
  'csrf', 'jwt', 'nonce', 'pass', 'passwd', 'password', 'passphrase',
  'secret', 'session', 'signature', 'sig', 'token', 'xsrf',
]);
const SENSITIVE_QUERY_COMPOUNDS = new Set([
  'accesskey', 'apikey', 'clientkey', 'clientsecret', 'idtoken',
  'privatekey', 'refreshtoken', 'securitytoken', 'sessionid', 'signingkey',
]);
const QUERY_METADATA_SUFFIXES = new Set([
  'alg', 'algorithm', 'banner', 'consent', 'count', 'enabled', 'expires',
  'expiration', 'expiry', 'field', 'format', 'length', 'method', 'mode',
  'name', 'notice', 'policy', 'required', 'scheme', 'scope', 'size',
  'state', 'status', 'timeout', 'ttl', 'type', 'version', 'view',
]);
const SENSITIVE_KEY_COMBINATIONS = [
  ['access', 'key'], ['api', 'key'], ['client', 'key'],
  ['private', 'key'], ['secret', 'key'], ['signing', 'key'],
];
const SCOPE_KEYS = [
  'scope_id', 'authorization_reference', 'base_origins', 'dns_pins', 'mode', 'allow_private_network',
  'redirect_origins', 'excluded_path_prefixes', 'approved_idempotent_routes',
  'approved_stateful_routes', 'max_requests', 'max_depth', 'max_redirects',
  'max_concurrency', 'max_request_body_bytes', 'max_response_body_bytes',
].sort().join(',');
const MAX_SCOPE_PATH_DECODE_PASSES = 8;

function parsedHttpUrl(value) {
  if (typeof value !== 'string' || value.length > 2048) throw new Error('authorized_web_url_invalid');
  let url;
  try { url = new URL(value); } catch { throw new Error('authorized_web_url_invalid'); }
  const hostname = url.hostname.replace(/^\[|\]$/g, '');
  if (!['http:', 'https:'].includes(url.protocol) || !url.hostname || hostname.endsWith('.') ||
      url.username || url.password || url.hash)
    throw new Error('authorized_web_url_invalid');
  return url;
}

function canonicalOrigin(value) {
  const url = parsedHttpUrl(value);
  if (url.pathname !== '/' || url.search) throw new Error('authorized_web_origin_invalid');
  const defaultPort = url.protocol === 'https:' ? '443' : '80';
  return `${url.protocol}//${url.hostname.toLowerCase()}:${url.port || defaultPort}`;
}

function browserOrigin(value) {
  return parsedHttpUrl(value).origin;
}

function isSensitiveQueryName(name) {
  if (typeof name !== 'string' || !name) return false;
  const normalized = name.normalize('NFKC').replace(/([a-z0-9])([A-Z])/g, '$1 $2');
  const words = normalized.toLowerCase().match(/[a-z0-9]+/g) || [];
  if (!words.length) return false;
  const compact = words.join('');
  if (SENSITIVE_QUERY_COMPOUNDS.has(compact) || SENSITIVE_QUERY_ATOMS.has(compact)) return true;
  for (let index = 0; index < words.length; index++) {
    if (!SENSITIVE_QUERY_ATOMS.has(words[index])) continue;
    const suffix = words.slice(index + 1);
    if (!suffix.length || !suffix.every(word => QUERY_METADATA_SUFFIXES.has(word))) return true;
  }
  return SENSITIVE_KEY_COMBINATIONS.some(pair => {
    const index = words.findIndex((word, at) => word === pair[0] && words[at + 1] === pair[1]);
    if (index < 0) return false;
    const suffix = words.slice(index + 2);
    return !suffix.length || !suffix.every(word => QUERY_METADATA_SUFFIXES.has(word));
  });
}

function ipv6Words(address) {
  if (net.isIP(address) !== 6) return null;
  let normalized = address.toLowerCase();
  const lastColon = normalized.lastIndexOf(':');
  const dottedTail = normalized.slice(lastColon + 1);
  if (dottedTail.includes('.')) {
    if (net.isIP(dottedTail) !== 4) return null;
    const [a, b, c, d] = dottedTail.split('.').map(Number);
    const firstWord = ((a << 8) | b).toString(16);
    const secondWord = ((c << 8) | d).toString(16);
    normalized = `${normalized.slice(0, lastColon + 1)}${firstWord}:${secondWord}`;
  }

  let groups;
  if (normalized.includes('::')) {
    const parts = normalized.split('::');
    if (parts.length !== 2) return null;
    const left = parts[0] ? parts[0].split(':') : [];
    const right = parts[1] ? parts[1].split(':') : [];
    const zeroCount = 8 - left.length - right.length;
    if (zeroCount < 1) return null;
    groups = [...left, ...Array(zeroCount).fill('0'), ...right];
  } else {
    groups = normalized.split(':');
  }
  if (groups.length !== 8 || groups.some(group => !/^[0-9a-f]{1,4}$/.test(group))) return null;
  return groups.map(group => Number.parseInt(group, 16));
}

function ipv4FromIpv6Words(words) {
  return [words[6] >>> 8, words[6] & 0xff, words[7] >>> 8, words[7] & 0xff].join('.');
}

function isIpv4MappedIpv6(words) {
  return words.slice(0, 5).every(word => word === 0) && words[5] === 0xffff;
}

function hasIpv4CompatiblePrefix(words) {
  return words.slice(0, 6).every(word => word === 0);
}

function isPrivateOrSpecialAddress(raw) {
  const address = String(raw).toLowerCase().replace(/^\[|\]$/g, '');
  const family = net.isIP(address);
  if (family === 4) {
    const octets = address.split('.').map(Number);
    const [a, b, c] = octets;
    return a === 0 || a === 10 || a === 127 ||
      (a === 100 && b >= 64 && b <= 127) ||
      (a === 169 && b === 254) ||
      (a === 172 && b >= 16 && b <= 31) ||
      (a === 192 && (b === 0 || b === 2 || b === 168)) ||
      (a === 198 && (b === 18 || b === 19 || b === 51 && c === 100)) ||
      (a === 203 && b === 0 && c === 113) || a >= 224;
  }
  if (family === 6) {
    const words = ipv6Words(address);
    if (!words) return true;
    if (words.every(word => word === 0) ||
        (words.slice(0, 7).every(word => word === 0) && words[7] === 1)) return true;
    if (isIpv4MappedIpv6(words) || hasIpv4CompatiblePrefix(words))
      return isPrivateOrSpecialAddress(ipv4FromIpv6Words(words));

    const [first, second] = words;
    return (first & 0xfe00) === 0xfc00 || // unique-local fc00::/7
      (first & 0xffc0) === 0xfe80 || // link-local fe80::/10
      (first & 0xffc0) === 0xfec0 || // deprecated site-local fec0::/10
      (first & 0xff00) === 0xff00 || // multicast ff00::/8
      (first === 0x0100 && words[1] === 0 && words[2] === 0 && words[3] === 0) || // discard-only 100::/64
      (first === 0x2001 && second <= 0x01ff) || // IETF protocol assignments 2001::/23
      (first === 0x2001 && second === 0x0db8) || // documentation 2001:db8::/32
      (first === 0x3fff && (second & 0xf000) === 0); // documentation 3fff::/20
  }
  return true;
}

function isLoopbackAddress(raw) {
  const address = String(raw).toLowerCase().replace(/^\[|\]$/g, '');
  if (net.isIP(address) === 4) return Number(address.split('.')[0]) === 127;
  if (net.isIP(address) !== 6) return false;
  const words = ipv6Words(address);
  if (!words) return false;
  if (words.slice(0, 7).every(word => word === 0) && words[7] === 1) return true;
  return (isIpv4MappedIpv6(words) || hasIpv4CompatiblePrefix(words)) &&
    isLoopbackAddress(ipv4FromIpv6Words(words));
}

function normalizePins(addresses, { allowPrivateNetwork = false } = {}) {
  if (!Array.isArray(addresses) || addresses.length < 1 || addresses.length > MAX_DNS_PINS)
    throw new Error('authorized_web_dns_pins_invalid');
  const unique = [];
  for (const raw of addresses) {
    if (typeof raw !== 'string') throw new Error('authorized_web_dns_pins_invalid');
    const address = raw.trim().replace(/^\[|\]$/g, '');
    if (!net.isIP(address)) throw new Error('authorized_web_dns_pins_invalid');
    if (!allowPrivateNetwork && isPrivateOrSpecialAddress(address))
      throw new Error('authorized_web_private_address_requires_acknowledgement');
    if (!unique.includes(address)) unique.push(address);
  }
  return unique;
}

function validateAuthorizationReference(value) {
  if (typeof value !== 'string') throw new Error('authorized_web_authorization_reference_required');
  const reference = value.trim();
  if (reference.length < 3 || reference.length > 160 || /[\u0000-\u001f\u007f]/.test(reference))
    throw new Error('authorized_web_authorization_reference_invalid');
  return reference;
}

function buildPassiveWebScope({
  targetUrl,
  authorizationReference,
  dnsPins,
  allowPrivateNetwork = false,
  excludedPaths = [],
  scopeId = randomUUID(),
} = {}) {
  const target = parsedHttpUrl(targetUrl);
  const origin = canonicalOrigin(target.origin);
  const targetHost=target.hostname.replace(/^\[|\]$/g,'').toLowerCase();
  // Loopback is governed by the same explicit acknowledgement as RFC1918, not by a separate
  // outright ban.
  //
  // The old rule refused every loopback target unconditionally, which made a local test target
  // impossible to point the panel at even after the operator had said "yes, this one is mine".
  // That asymmetry was the bug: 10.0.0.5 was reachable with `allowPrivateNetwork: true` and
  // 127.0.0.1 was not, though both are "a host the operator owns and named".
  //
  // The acknowledgement is still required. Without it, a target that resolves to 127.0.0.1 is
  // refused exactly as before, so the gate has not been widened for a caller that did not ask.
  if((targetHost==='localhost'||targetHost.endsWith('.localhost'))&&allowPrivateNetwork!==true)
    throw new Error('authorized_web_loopback_target_forbidden');
  const reference = validateAuthorizationReference(authorizationReference);
  if (typeof allowPrivateNetwork !== 'boolean') throw new Error('authorized_web_scope_invalid');
  if (typeof scopeId !== 'string' || !/^[0-9a-f-]{36}$/i.test(scopeId)) throw new Error('authorized_web_scope_invalid');
  const pins = normalizePins(dnsPins, { allowPrivateNetwork });
  const literalHost = target.hostname.replace(/^\[|\]$/g, '');
  if(net.isIP(literalHost)&&isLoopbackAddress(literalHost)&&allowPrivateNetwork!==true)
    throw new Error('authorized_web_loopback_target_forbidden');
  if (net.isIP(literalHost) && (pins.length !== 1 || pins[0] !== literalHost))
    throw new Error('authorized_web_ip_literal_pin_mismatch');
  // A `.test` hostname is the fixture convention and needs no acknowledgement. Anything else
  // that pins to loopback needs the same explicit flag as a private address.
  if(pins.some(isLoopbackAddress)&&allowPrivateNetwork!==true&&!targetHost.endsWith('.test'))
    throw new Error('authorized_web_loopback_pin_forbidden');
  if (target.search) {
    for (const [name] of new URLSearchParams(target.search)) {
      if (isSensitiveQueryName(name)) throw new Error('authorized_web_sensitive_query_blocked');
    }
  }
  const contract = {
    scope_id: scopeId,
    authorization_reference: reference,
    base_origins: [origin],
    dns_pins: { [origin]: pins },
    mode: 'production_passive',
    allow_private_network: allowPrivateNetwork,
    redirect_origins: [origin],
    excluded_path_prefixes: excludedPaths,
    approved_idempotent_routes: [],
    approved_stateful_routes: [],
    max_requests: MAX_REQUESTS,
    max_depth: 4,
    max_redirects: 3,
    max_concurrency: 2,
    max_request_body_bytes: 16 * 1024,
    max_response_body_bytes: MAX_RESPONSE_BYTES,
  };
  return validatePassiveWebScope(contract);
}

async function createPassiveWebScope({
  targetUrl,
  authorizationReference,
  allowPrivateNetwork = false,
  excludedPaths = [],
  resolveHost = (hostname) => dns.lookup(hostname, { all: true, verbatim: true }),
} = {}) {
  const target = parsedHttpUrl(targetUrl);
  const host = target.hostname.replace(/^\[|\]$/g, '');
  let answers;
  if (net.isIP(host)) answers = [{ address: host }];
  else {
    try { answers = await resolveHost(host); }
    catch { throw new Error('authorized_web_dns_resolution_failed'); }
  }
  const pins = [...new Set((Array.isArray(answers) ? answers : [])
    .map(row => typeof row === 'string' ? row : row?.address)
    .filter(value => typeof value === 'string'))].slice(0, MAX_DNS_PINS);
  if (!pins.length) throw new Error('authorized_web_dns_resolution_empty');
  return buildPassiveWebScope({ targetUrl, authorizationReference, dnsPins: pins, allowPrivateNetwork, excludedPaths });
}

function validatePassiveWebScope(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value) ||
      Object.keys(value).sort().join(',') !== SCOPE_KEYS || value.schema !== undefined)
    throw new Error('authorized_web_scope_schema_invalid');
  if (typeof value.scope_id !== 'string' || !/^[0-9a-f-]{36}$/i.test(value.scope_id) ||
      value.mode !== 'production_passive' || typeof value.allow_private_network !== 'boolean')
    throw new Error('authorized_web_scope_schema_invalid');
  const reference = validateAuthorizationReference(value.authorization_reference);
  if (!Array.isArray(value.base_origins) || value.base_origins.length !== 1 ||
      !Array.isArray(value.redirect_origins) || value.redirect_origins.length !== 1 ||
      !Array.isArray(value.excluded_path_prefixes) ||
      !Array.isArray(value.approved_idempotent_routes) ||
      !Array.isArray(value.approved_stateful_routes))
    throw new Error('authorized_web_scope_schema_invalid');
  const origin = canonicalOrigin(value.base_origins[0]);
  if (value.base_origins[0] !== origin || value.redirect_origins[0] !== origin)
    throw new Error('authorized_web_scope_origin_invalid');
  for (const name of ['excluded_path_prefixes', 'approved_idempotent_routes', 'approved_stateful_routes']) {
    if (value[name].some(item => typeof item !== 'string' || item.length > 512))
      throw new Error('authorized_web_scope_schema_invalid');
  }
  const excludedPathPrefixes = [...new Set(value.excluded_path_prefixes.map(canonicalExcludedPathPrefix))];
  if (!value.dns_pins || typeof value.dns_pins !== 'object' || Array.isArray(value.dns_pins) ||
      Object.keys(value.dns_pins).join(',') !== origin)
    throw new Error('authorized_web_scope_dns_pins_invalid');
  const dnsPins = normalizePins(value.dns_pins[origin], { allowPrivateNetwork: true });
  if(!value.allow_private_network&&dnsPins.some(isPrivateOrSpecialAddress))
    throw new Error('authorized_web_private_address_requires_acknowledgement');
  const numeric = {
    max_requests: [1, MAX_REQUESTS], max_depth: [1, 4], max_redirects: [0, 3],
    max_concurrency: [1, 2], max_request_body_bytes: [1, 16 * 1024],
    max_response_body_bytes: [1, MAX_RESPONSE_BYTES],
  };
  for (const [name, [minimum, maximum]] of Object.entries(numeric)) {
    if (!Number.isSafeInteger(value[name]) || value[name] < minimum || value[name] > maximum)
      throw new Error('authorized_web_scope_budget_invalid');
  }
  return {
    scope_id: value.scope_id,
    authorization_reference: reference,
    base_origins: [origin],
    dns_pins: { [origin]: dnsPins },
    mode: value.mode,
    allow_private_network: value.allow_private_network,
    redirect_origins: [origin],
    excluded_path_prefixes: excludedPathPrefixes,
    approved_idempotent_routes: [...value.approved_idempotent_routes],
    approved_stateful_routes: [...value.approved_stateful_routes],
    max_requests: value.max_requests,
    max_depth: value.max_depth,
    max_redirects: value.max_redirects,
    max_concurrency: value.max_concurrency,
    max_request_body_bytes: value.max_request_body_bytes,
    max_response_body_bytes: value.max_response_body_bytes,
  };
}

function scopePathDecodeVariants(rawPath) {
  if (typeof rawPath !== 'string' || !rawPath.startsWith('/') || rawPath.startsWith('//') ||
      /[?#\u0000-\u001f\u007f]/.test(rawPath))
    throw new Error('authorized_web_scope_path_invalid');
  const variants = [];
  let current = rawPath;
  for (let pass = 0; pass <= MAX_SCOPE_PATH_DECODE_PASSES; pass++) {
    if (/[\u0000-\u001f\u007f]/.test(current))
      throw new Error('authorized_web_scope_path_invalid');
    if (variants.includes(current)) return { variants, tooDeep: false };
    variants.push(current);
    let decoded;
    try { decoded = decodeURIComponent(current); }
    catch { throw new Error('authorized_web_scope_path_invalid'); }
    if (decoded === current) return { variants, tooDeep: false };
    current = decoded;
  }
  return { variants, tooDeep: true };
}

function scopePathForms(rawPath) {
  const normalized = rawPath.normalize('NFKC').replace(/\\/g, '/');
  const parameterless = normalized.split('/').map(segment => segment.split(';', 1)[0]).join('/');
  const normalize = value => path.posix.normalize(`/${value.replace(/^\/+/, '')}`);
  return new Set([
    normalized,
    parameterless,
    normalize(normalized),
    normalize(parameterless),
  ]);
}

function hasParentScopePathSegment(rawPath) {
  const normalized = rawPath.normalize('NFKC').replace(/\\/g, '/');
  return normalized.split('/').some(segment => segment.split(';', 1)[0] === '..');
}

function canonicalExcludedPathPrefix(rawPath) {
  const { variants, tooDeep } = scopePathDecodeVariants(rawPath);
  if (tooDeep || variants.some(item => /[?#\u0000-\u001f\u007f]/.test(item) || hasParentScopePathSegment(item)))
    throw new Error('authorized_web_scope_excluded_path_invalid');
  const normalized = variants[variants.length - 1].normalize('NFKC').replace(/\\/g, '/');
  const parameterless = normalized.split('/').map(segment => segment.split(';', 1)[0]).join('/');
  const canonical = path.posix.normalize(`/${parameterless.replace(/^\/+/, '')}`);
  return canonical === '/' ? '/' : canonical.replace(/\/+$/, '');
}

function scopePathIsExcluded(rawPath, excludedPathPrefixes) {
  if (!Array.isArray(excludedPathPrefixes) || !excludedPathPrefixes.length) return false;
  let decoded;
  try { decoded = scopePathDecodeVariants(rawPath); }
  catch { return true; }
  if (decoded.tooDeep || decoded.variants.some(hasParentScopePathSegment)) return true;
  const prefixes = excludedPathPrefixes.map(canonicalExcludedPathPrefix).map(value => value.toLowerCase());
  for (const variant of decoded.variants) {
    for (const candidate of scopePathForms(variant)) {
      const key = candidate.toLowerCase();
      if (prefixes.some(prefix => prefix === '/' || key === prefix || key.startsWith(`${prefix}/`) ||
          key.startsWith(`${prefix};`) || key.startsWith(`${prefix}?`) || key.startsWith(`${prefix}#`)))
        return true;
    }
  }
  return false;
}

function authorizedScopeMatches(scope, value) {
  try {
    const contract = validatePassiveWebScope(scope);
    return canonicalOrigin(value) === contract.base_origins[0];
  } catch { return false; }
}

function authorizedUrlInScope(value, scope) {
  try {
    const target = parsedHttpUrl(value);
    const contract = validatePassiveWebScope(scope);
    if (canonicalOrigin(target.origin) !== contract.base_origins[0]) return false;
    for (const [name] of new URLSearchParams(target.search)) {
      if (isSensitiveQueryName(name)) return false;
    }
    // Excluded prefixes are part of the saved contract, so every caller that
    // treats this function as the gate must enforce them here. Callers that
    // also check paths separately (task-local-proxy.cjs:278) stay correct;
    // callers that did not (task creation, page navigation, redirect target)
    // were admitting excluded paths before this check existed.
    if (scopePathIsExcluded(target.pathname || '/', contract.excluded_path_prefixes)) return false;
    return true;
  } catch { return false; }
}

module.exports = {
  MAX_REQUESTS,
  authorizedScopeMatches,
  authorizedUrlInScope,
  browserOrigin,
  buildPassiveWebScope,
  canonicalOrigin,
  createPassiveWebScope,
  isPrivateOrSpecialAddress,
  isLoopbackAddress,
  isSensitiveQueryName,
  scopePathIsExcluded,
  validatePassiveWebScope,
};
