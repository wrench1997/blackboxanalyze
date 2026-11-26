'use strict';
// Hand the current origin's session to the desktop task, with no button.
//
// Every worker wake writes a heartbeat to chrome.storage.local. That is the only way to
// tell from outside whether this file is actually running: the extension's LevelDB is
// empty until something writes to it, and Chrome's own logs are not readable without a
// debug port. `bba.heartbeat` is that signal -- it carries the manifest version, so a
// stale worker is visible as an old number rather than as silence.
try {
  chrome.storage.local.set({
    'bba.heartbeat': {
      at: Date.now(),
      version: chrome.runtime.getManifest().version,
      hasSweep: typeof sweepActiveTab !== 'undefined',
    },
  });
} catch { /* storage unavailable: nothing to report with */ }
//
// The operator opens the page they want audited. This worker asks the desktop whether it
// is bound to a task on that origin; only if the answer is yes does it read the cookies
// and send them. A page the desktop does not care about is never touched, so this is not
// a harvester that drains every site the operator visits.
//
// Why the desktop answers instead of the extension deciding: only the desktop knows which
// task is bound. Putting that policy here would mean the extension had to guess, and a
// wrong guess either leaks a session to the wrong task or silently does nothing.
//
// Nothing is cached: a cookie value is read, sent, and dropped. The per-origin "already
// sent" marker below stores a timestamp and a hash, never a value.

const DEFAULT_ENDPOINT = 'http://127.0.0.1:8791';
const FRAME_TYPE = 'bba.session.export';
const MAX_COOKIES = 200;
//: How long to remember that an origin was already handed over, so a reload does not
//: re-send the same session on every navigation.
const RESEND_AFTER_MS = 5 * 60 * 1000;

async function endpoint() {
  const stored = await chrome.storage.local.get('endpoint');
  return String(stored.endpoint || DEFAULT_ENDPOINT).replace(/\/+$/, '');
}

/** Ask the desktop whether it wants a session for this origin. */
async function desktopWants(origin) {
  const base = await endpoint();
  try {
    const response = await fetch(`${base}/wanted?origin=${encodeURIComponent(origin)}`, {
      method: 'GET',
      cache: 'no-store',
    });
    if (!response.ok) return false;
    const body = await response.json();
    return body && body.wanted === true;
  } catch {
    // The desktop is not running. That is the normal state most of the time.
    return false;
  }
}

function domainApplies(cookieDomain, host) {
  if (typeof cookieDomain !== 'string' || !cookieDomain) return false;
  const domain = cookieDomain.replace(/^\./, '').toLowerCase();
  const target = String(host || '').toLowerCase();
  return Boolean(target) && (target === domain || target.endsWith('.' + domain));
}

function toJarEntry(cookie, host) {
  if (!cookie || typeof cookie.name !== 'string' || !cookie.name) return null;
  if (typeof cookie.value !== 'string') return null;
  const domain = cookie.domain || host;
  if (!domainApplies(domain, host)) return null;
  return {
    name: cookie.name,
    value: cookie.value,
    domain,
    path: typeof cookie.path === 'string' && cookie.path.startsWith('/') ? cookie.path : '/',
    secure: cookie.secure === true,
    httpOnly: cookie.httpOnly === true,
    sameSite: cookie.sameSite || 'unspecified',
    expires: typeof cookie.expirationDate === 'number' ? Math.floor(cookie.expirationDate) : null,
  };
}

/** Read the cookies that apply to `url`. Returns null when there are none. */
async function readCookies(url) {
  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    return null;
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;

  let raw;
  try {
    raw = await chrome.cookies.getAll({ url: parsed.href });
  } catch {
    return null;
  }
  if (!Array.isArray(raw) || !raw.length) return null;

  const host = parsed.hostname;
  const entries = [];
  const seen = new Set();
  for (const cookie of raw) {
    const entry = toJarEntry(cookie, host);
    if (!entry) continue;
    const key = `${entry.name}\u0000${entry.domain.replace(/^\./, '').toLowerCase()}\u0000${entry.path}`;
    if (seen.has(key)) continue;
    seen.add(key);
    entries.push(entry);
    if (entries.length >= MAX_COOKIES) break;
  }
  if (!entries.length) return null;
  return { origin: parsed.origin, cookies: entries, count: entries.length };
}

/** Post the export. Returns the desktop's reply, or a reason. */
async function sendExport(payload) {
  const base = await endpoint();
  try {
    const response = await fetch(`${base}/session-export`, {
      method: 'POST',
      cache: 'no-store',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!response.ok) return { ok: false, reason: `desktop_${response.status}` };
    return await response.json();
  } catch {
    return { ok: false, reason: 'desktop_unreachable' };
  }
}

/** Remember that this origin was handed over, without storing any value. */
async function markSent(origin, count) {
  const stored = await chrome.storage.local.get('sent');
  const sent = stored.sent && typeof stored.sent === 'object' ? stored.sent : {};
  sent[origin] = { at: Date.now(), count };
  // Keep the map small: drop entries older than a day.
  const cutoff = Date.now() - 24 * 60 * 60 * 1000;
  for (const key of Object.keys(sent)) {
    if (!sent[key] || sent[key].at < cutoff) delete sent[key];
  }
  await chrome.storage.local.set({ sent });
}

async function recentlySent(origin) {
  const stored = await chrome.storage.local.get('sent');
  const row = stored.sent && stored.sent[origin];
  return Boolean(row && Date.now() - row.at < RESEND_AFTER_MS);
}

/** The whole flow for one tab. Never throws. */
async function handleTab(tab) {
  if (!tab || !tab.url) return { skipped: 'no_url' };
  let origin;
  try {
    origin = new URL(tab.url).origin;
  } catch {
    return { skipped: 'not_a_page' };
  }
  if (!/^https?:/.test(origin)) return { skipped: 'not_http' };

  if (!(await desktopWants(origin))) return { skipped: 'desktop_not_interested' };
  if (await recentlySent(origin)) return { skipped: 'already_sent' };

  const exported = await readCookies(tab.url);
  if (!exported) return { skipped: 'no_cookies' };

  const reply = await sendExport({
    type: FRAME_TYPE,
    ok: true,
    origin: exported.origin,
    cookies: exported.cookies,
  });
  if (reply && reply.ok) {
    await markSent(origin, exported.count);
    // The badge is the only UI: it says the session reached the task without a click.
    try {
      await chrome.action.setBadgeText({ text: String(reply.installed_cookie_count || exported.count) });
      await chrome.action.setBadgeBackgroundColor({ color: '#2f6dd0' });
    } catch { /* badge is cosmetic */ }
    return { sent: exported.count, installed: reply.installed_cookie_count };
  }
  return { failed: (reply && reply.reason) || 'unknown' };
}

// Every way a page can become the one the operator is looking at.
chrome.tabs.onActivated.addListener(({ tabId }) => {
  chrome.tabs.get(tabId).then(handleTab).catch(() => {});
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  // `status: complete` means the document settled; `url` alone fires too early to read
  // cookies for the new origin.
  if (changeInfo.status !== 'complete') return;
  if (!tab || !tab.active) return;
  handleTab(tab).catch(() => {});
});

chrome.runtime.onInstalled.addListener(() => {
  chrome.action.setBadgeText({ text: '' });
});

/**
 * Sweep the active tab once, now.
 *
 * The two listeners above only fire on a *transition*: a tab becoming active, or a
 * document finishing a load. Neither happens when Chrome starts straight onto a URL --
 * the tab is already active and the load already completed before this worker woke, so
 * the extension sat idle on the exact page the desktop was waiting for.
 *
 * Measured: with Chrome launched at kongfz.com and the desktop bound to that origin,
 * `has_started_service_worker` was true and the extension's storage was still empty --
 * `handleTab` had never run.
 */
async function sweepActiveTab() {
  try {
    const tabs = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
    for (const tab of tabs) await handleTab(tab);
  } catch { /* no window yet, or the tab went away */ }
}

chrome.runtime.onStartup.addListener(() => { sweepActiveTab(); });
// The worker is also woken by any event, including this alarm. One minute is the floor
// Chrome allows for alarms; the point is that a page opened before the worker existed
// still gets picked up without the operator having to switch tabs.
try {
  chrome.alarms.create('bba-session-sweep', { periodInMinutes: 1 });
  chrome.alarms.onAlarm.addListener((alarm) => {
    if (alarm && alarm.name === 'bba-session-sweep') sweepActiveTab();
  });
} catch { /* alarms permission missing: the listeners above still cover navigation */ }

// And once on every worker wake, which is the case that was actually broken.
sweepActiveTab();

// Exposed for the test harness; the worker itself does not call this.
if (typeof globalThis !== 'undefined') {
  globalThis.__bbaSessionWorker = { handleTab, readCookies, toJarEntry, domainApplies, desktopWants };
}
