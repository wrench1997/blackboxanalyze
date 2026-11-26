'use strict';
// Install one task's origin-scoped session cookies into that task's isolated
// Chromium partition.
//
// Extracted from main.cjs so it can be unit-tested with a fake cookie store and
// exercised against a real Electron partition without launching the whole app.
//
// Rules, all enforced here rather than trusted from the caller:
//   * every cookie's domain must be a suffix of the task origin's host, so a
//     malformed or over-broad response cannot widen the scope;
//   * a cookie is written with an explicit domain/path/secure/sameSite derived
//     from the validated record, never from a default;
//   * values are only ever passed to `cookies.set` — they are never returned,
//     logged or emitted;
//   * a rejected cookie is counted, not thrown, so one bad entry cannot abort
//     the rest.

const SAME_SITE = new Set(['unspecified', 'no_restriction', 'lax', 'strict']);

function normalizedOrigin(origin) {
  if (typeof origin !== 'string') return null;
  const trimmed = origin.trim().replace(/\/+$/, '');
  if (!/^https?:\/\/[^\s/?#]+$/.test(trimmed)) return null;
  let parsed;
  try { parsed = new URL(trimmed); } catch { return null; }
  if (!parsed.hostname) return null;
  return { origin: trimmed, host: parsed.hostname.toLowerCase(), secure: parsed.protocol === 'https:' };
}

function domainApplies(domain, host) {
  const clean = String(domain || '').replace(/^\./, '').toLowerCase();
  if (!clean) return false;
  // An exact host match is always fine, including a single-label host such as
  // `localhost`: the cookie is host-only and cannot reach anything else.
  if (host === clean) return true;
  // A *parent* domain match must contain a dot, otherwise a bare public suffix
  // (`.com`) would match every `anything.com` host.
  if (!clean.includes('.')) return false;
  return host.endsWith('.' + clean);
}

/**
 * Write `cookies` into `cookieStore` (an Electron `session.cookies`) for `origin`.
 *
 * @returns {Promise<{installed:number, skipped:number, rows:Array<object>}>}
 *   `rows` carries only the abstract shape of what was attempted — never a value.
 */
async function installSessionCookies(cookieStore, origin, cookies) {
  const target = normalizedOrigin(origin);
  if (!target) throw new Error('session_cookie_install_invalid_origin');
  if (!cookieStore || typeof cookieStore.set !== 'function')
    throw new Error('session_cookie_install_no_cookie_store');
  const list = Array.isArray(cookies) ? cookies : [];

  const url = target.origin + '/';
  let installed = 0;
  let skipped = 0;
  const rows = [];

  for (const cookie of list) {
    if (!cookie || typeof cookie !== 'object') { skipped += 1; continue; }
    const name = typeof cookie.name === 'string' ? cookie.name : '';
    const value = typeof cookie.value === 'string' ? cookie.value : '';
    if (!name) { skipped += 1; continue; }
    if (!domainApplies(cookie.domain, target.host)) {
      // Recorded without the domain: a domain string is a scope hint, and the
      // point of this branch is that we refused it.
      rows.push({ name_class: 'rejected_domain_outside_origin', written: false });
      skipped += 1;
      continue;
    }
    const path = typeof cookie.path === 'string' && cookie.path.startsWith('/')
      ? cookie.path : '/';
    const sameSite = SAME_SITE.has(cookie.same_site) ? cookie.same_site : 'unspecified';
    const details = {
      url,
      name,
      value,
      path,
      secure: target.secure || cookie.secure === true,
      httpOnly: cookie.http_only === true,
      sameSite,
    };
    // Chromium writes two different kinds of cookie, and conflating them is not
    // harmless:
    //   * a host-only cookie (source domain has no leading dot) must be written
    //     WITHOUT a domain attribute.  Passing one turns it into a domain
    //     cookie, and for an IP host Chromium rejects the domain attribute
    //     outright, so the cookie would silently never be stored.
    //   * a domain cookie (leading dot) keeps its domain so subdomains get it.
    if (typeof cookie.domain === 'string' && cookie.domain.startsWith('.'))
      details.domain = cookie.domain.replace(/^\./, '').toLowerCase();
    if (Number.isSafeInteger(cookie.expires) && cookie.expires > 0)
      details.expirationDate = cookie.expires;
    try {
      // Electron's `cookies.set` resolves with `undefined` and reports failure
      // by rejecting.  Treating a truthy return as success would count every
      // cookie as rejected while it is actually stored — so completion, not a
      // return value, is the success signal.
      await cookieStore.set(details);
      installed += 1;
      rows.push({ name_class: 'written', written: true });
    } catch {
      skipped += 1;
      rows.push({ name_class: 'rejected_by_browser', written: false });
    }
  }

  if (typeof cookieStore.flushStore === 'function') {
    try { await cookieStore.flushStore(); } catch { /* flushing is best-effort */ }
  }
  return { installed, skipped, rows };
}

/**
 * Read back how many cookies the partition now holds for `origin`.
 *
 * Only the count travels outward: it is the verification that the write landed,
 * and it says nothing about which cookie or what it contains.
 */
async function countOriginCookies(cookieStore, origin) {
  const target = normalizedOrigin(origin);
  if (!target) throw new Error('session_cookie_install_invalid_origin');
  if (!cookieStore || typeof cookieStore.get !== 'function')
    throw new Error('session_cookie_install_no_cookie_store');
  const rows = await cookieStore.get({ url: target.origin + '/' });
  return Array.isArray(rows) ? rows.length : 0;
}

module.exports = { installSessionCookies, countOriginCookies, normalizedOrigin, domainApplies };
