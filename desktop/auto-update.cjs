'use strict';
/**
 * Auto-update for the managed edition.
 *
 * The control server only ever told a client "your version is too old, here is a
 * download link" -- the user had to notice, fetch the installer and run it. This
 * module closes that loop: it asks the LAN update feed whether a newer build
 * exists, downloads it in the background, and installs on the next quit.
 *
 * Feed layout (served by download-server.cjs from the release directory):
 *   latest.yml                     electron-builder's manifest: version + sha512 + path
 *   Blackbox-Analyze-Managed-Setup.exe
 *
 * Deliberate limits:
 *   - managed/admin editions only. A personal install has no control server and
 *     nobody to push it a version, so it must not phone home on its own.
 *   - the feed URL is fixed by the build, not by the user: a compromised or
 *     mistyped URL would otherwise be a code-execution path.
 *   - every failure is reported as a state string, never thrown into the UI
 *     thread: an update check must never break a running session.
 */

const DEFAULT_FEED_URL = 'http://192.168.166.8:8920';

function normalizeFeedUrl(value) {
  const raw = String(value || '').trim().replace(/\/+$/, '');
  if (!raw) return '';
  let parsed;
  try { parsed = new URL(raw); } catch { return ''; }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return '';
  return raw;
}

/**
 * Resolve the feed for this build.
 *
 * `BBA_UPDATE_FEED` wins so a test or a re-pointed deployment does not need a
 * rebuild; otherwise the URL baked in at package time; otherwise the LAN default.
 */
function resolveFeedUrl({ env = process.env, baked = '' } = {}) {
  return normalizeFeedUrl(env.BBA_UPDATE_FEED)
    || normalizeFeedUrl(baked)
    || normalizeFeedUrl(DEFAULT_FEED_URL);
}

function createUpdater({
  app,
  autoUpdater,
  feedUrl,
  edition,
  logger = console,
  // Tests drive these instead of real timers.
  setTimeout: scheduleTimeout = setTimeout,
  clearTimeout: cancelTimeout = clearTimeout,
  initialDelayMs = 60_000,
  intervalMs = 6 * 60 * 60 * 1000,
} = {}) {
  const state = {
    supported: false,
    feed_url: '',
    phase: 'idle',          // idle | checking | available | downloading | downloaded | up-to-date | error | disabled
    current_version: '',
    available_version: '',
    progress_percent: null,
    error: '',
    last_checked_at: null,
    auto_download: true,
  };

  let checkTimer = null;
  let intervalTimer = null;
  let wired = false;

  function snapshot() {
    return { ...state };
  }

  function setPhase(phase, patch = {}) {
    state.phase = phase;
    Object.assign(state, patch);
    return snapshot();
  }

  function isSupportedEdition() {
    return edition === 'managed' || edition === 'admin';
  }

  function wire() {
    if (wired) return;
    wired = true;

    autoUpdater.autoDownload = true;
    // Installing on quit is the least disruptive moment: a running scan or an
    // open investigation must not be interrupted by the app restarting itself.
    autoUpdater.autoInstallOnAppQuit = true;
    autoUpdater.allowPrerelease = false;
    autoUpdater.logger = {
      info: (...args) => logger.log('[update]', ...args),
      warn: (...args) => logger.warn('[update]', ...args),
      error: (...args) => logger.error('[update]', ...args),
      debug: () => {},
    };

    autoUpdater.on('checking-for-update', () => setPhase('checking'));
    autoUpdater.on('update-available', info => setPhase('available', {
      available_version: String(info?.version || ''),
      last_checked_at: new Date().toISOString(),
    }));
    autoUpdater.on('update-not-available', () => setPhase('up-to-date', {
      available_version: '',
      last_checked_at: new Date().toISOString(),
    }));
    autoUpdater.on('download-progress', progress => {
      const percent = Number(progress?.percent);
      state.phase = 'downloading';
      state.progress_percent = Number.isFinite(percent) ? Math.round(percent * 10) / 10 : null;
    });
    autoUpdater.on('update-downloaded', info => setPhase('downloaded', {
      available_version: String(info?.version || state.available_version || ''),
      progress_percent: 100,
    }));
    autoUpdater.on('error', error => {
      // A missing latest.yml on the feed is the common case while the release
      // directory has not been refreshed yet; report it, do not crash.
      setPhase('error', { error: String(error?.message || error || 'update_error').slice(0, 300) });
    });
  }

  async function check({ manual = false } = {}) {
    if (!state.supported) return snapshot();
    try {
      wire();
      setPhase('checking', { error: '' });
      await autoUpdater.checkForUpdates();
    } catch (error) {
      setPhase('error', { error: String(error?.message || error || 'update_check_failed').slice(0, 300) });
    }
    if (!manual) state.last_checked_at = state.last_checked_at || new Date().toISOString();
    return snapshot();
  }

  function start() {
    state.current_version = String(app?.getVersion?.() || '');
    state.feed_url = feedUrl || '';

    if (!isSupportedEdition()) {
      return setPhase('disabled', { supported: false });
    }
    if (!feedUrl) {
      return setPhase('error', { supported: false, error: 'update_feed_not_configured' });
    }
    if (!app?.isPackaged) {
      // Running from source: there is no installed app to replace, and the
      // dev tree would be overwritten. Stay quiet instead of erroring.
      return setPhase('disabled', { supported: false, error: 'not_packaged' });
    }

    state.supported = true;
    wire();
    autoUpdater.setFeedURL({ provider: 'generic', url: feedUrl });

    // First check is delayed: the app is busy starting a kernel and a browser at
    // launch, and an update probe competing with that makes startup feel slow.
    checkTimer = scheduleTimeout(() => { void check(); }, initialDelayMs);
    if (typeof checkTimer?.unref === 'function') checkTimer.unref();
    intervalTimer = setInterval(() => { void check(); }, intervalMs);
    if (typeof intervalTimer?.unref === 'function') intervalTimer.unref();

    return setPhase('idle');
  }

  function stop() {
    if (checkTimer) { cancelTimeout(checkTimer); checkTimer = null; }
    if (intervalTimer) { clearInterval(intervalTimer); intervalTimer = null; }
  }

  /**
   * Install now. Only valid once a build has been downloaded; quitting is the
   * actual install step, so this is the "restart and apply" button.
   */
  function installNow() {
    if (state.phase !== 'downloaded') {
      return { ok: false, error: 'no_update_downloaded', state: snapshot() };
    }
    // isSilent=false so the NSIS installer shows its normal progress window;
    // isForceRunAfter=true brings the app back up, which is what the operator
    // expects after pressing "restart and update".
    setImmediate(() => autoUpdater.quitAndInstall(false, true));
    return { ok: true, state: snapshot() };
  }

  return { start, stop, check, installNow, snapshot, state };
}

module.exports = {
  DEFAULT_FEED_URL,
  normalizeFeedUrl,
  resolveFeedUrl,
  createUpdater,
};
