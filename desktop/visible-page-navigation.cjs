'use strict';

const { httpTargetURL } = require('./policy.cjs');

function loadVisibleTargetPage({ contents, url, targetOrigin, isActive = () => true, timeoutMs = 15000 }) {
  let target;
  try { target = new URL(url); } catch { throw new Error('target_mismatch'); }
  if (target.origin !== targetOrigin || target.pathname !== '/' || target.search || target.hash ||
      target.username || target.password || !['http:', 'https:'].includes(target.protocol) ||
      !Number.isInteger(timeoutMs) || timeoutMs < 1 || typeof isActive !== 'function')
    throw new Error('target_mismatch');
  if (!contents || contents.isDestroyed?.()) throw new Error('browser_unavailable');

  return new Promise((resolve, reject) => {
    let settled = false;
    let committed = false;
    let ready = false;
    let timer;
    let poll;
    const cleanup = () => {
      clearTimeout(timer);
      clearInterval(poll);
      contents.removeListener('did-navigate', onNavigate);
      contents.removeListener('did-finish-load', onFinishLoad);
      contents.removeListener('did-fail-load', onFailLoad);
      contents.removeListener('destroyed', onDestroyed);
    };
    const finish = (error) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (error) reject(error);
      else resolve(target.href);
    };
    const currentMatches = () => {
      if (contents.isDestroyed?.()) throw new Error('browser_unavailable');
      if (!isActive()) throw new Error('task_state_changed');
      let current;
      try { current = new URL(contents.getURL()); } catch { return false; }
      return current.href === target.href && contents.isLoadingMainFrame?.() !== true;
    };
    const checkReady = () => {
      try {
        const matches = currentMatches();
        if (committed && ready && matches) finish();
      } catch (error) { finish(error); }
    };
    const onNavigate = (_event, navigatedUrl) => {
      if (navigatedUrl === 'about:blank') return;
      let navigated;
      try { navigated = new URL(navigatedUrl); } catch { finish(new Error('target_mismatch')); return; }
      if (navigated.href !== target.href) {
        finish(new Error(navigated.origin === target.origin ? 'page_precondition_failed' : 'target_mismatch'));
        return;
      }
      committed = true;
      checkReady();
    };
    const onFinishLoad = () => {
      try {
        const current = new URL(contents.getURL());
        if (current.href === target.href) ready = true;
      } catch {}
      checkReady();
    };
    const onFailLoad = (_event, code, _description, failedUrl, isMainFrame) => {
      if (!isMainFrame || code === -3 || failedUrl === 'about:blank') return;
      let failed;
      try { failed = new URL(failedUrl); } catch { finish(new Error('page_precondition_failed')); return; }
      if (failed.origin === target.origin && failed.pathname === target.pathname)
        finish(new Error('page_precondition_failed'));
    };
    const onDestroyed = () => finish(new Error('browser_unavailable'));

    contents.on('did-navigate', onNavigate);
    contents.on('did-finish-load', onFinishLoad);
    contents.on('did-fail-load', onFailLoad);
    contents.once('destroyed', onDestroyed);
    timer = setTimeout(() => finish(new Error('page_precondition_failed')), timeoutMs);
    poll = setInterval(checkReady, 50);

    let load;
    try { load = contents.loadURL(target.href); }
    catch (error) { finish(new Error(error?.message === 'target_mismatch' ? 'target_mismatch' : 'page_precondition_failed')); return; }
    Promise.resolve(load).catch(error => {
      finish(new Error(error?.message === 'target_mismatch' ? 'target_mismatch' : 'page_precondition_failed'));
    });
  });
}

function loadVisibleSafeLink({ contents, url, targetOrigin, isActive = () => true, timeoutMs = 15000 }) {
  let target;
  try { target = httpTargetURL(String(url)); } catch { throw new Error('safe_navigation_target_out_of_scope'); }
  if (target.origin !== targetOrigin || target.hash || !Number.isInteger(timeoutMs) || timeoutMs < 1 ||
      typeof isActive !== 'function' || !contents || contents.isDestroyed?.())
    throw new Error('safe_navigation_target_out_of_scope');

  return new Promise((resolve, reject) => {
    let settled = false, committed = false, ready = false, timer, poll;
    const cleanup = () => {
      clearTimeout(timer); clearInterval(poll);
      contents.removeListener('did-navigate', onNavigate);
      contents.removeListener('did-finish-load', onFinishLoad);
      contents.removeListener('did-fail-load', onFailLoad);
      contents.removeListener('will-redirect', onRedirect);
      contents.removeListener('destroyed', onDestroyed);
    };
    const finish = (error, stop = false) => {
      if (settled) return;
      settled = true; cleanup();
      if (error && stop && !contents.isDestroyed?.()) contents.stop?.();
      if (error) reject(error); else resolve(target.href);
    };
    const currentMatches = () => {
      if (contents.isDestroyed?.()) throw new Error('browser_unavailable');
      if (!isActive()) throw new Error('task_state_changed');
      return contents.getURL() === target.href && contents.isLoadingMainFrame?.() !== true;
    };
    const checkReady = () => {
      try { if (currentMatches() && committed && ready) finish(); }
      catch (error) { finish(error, true); }
    };
    const onNavigate = (_event, navigatedUrl) => {
      if (navigatedUrl === 'about:blank') return;
      let navigated;
      try { navigated = httpTargetURL(navigatedUrl); }
      catch { finish(new Error('safe_navigation_target_out_of_scope'), true); return; }
      if (navigated.origin !== targetOrigin || navigated.href !== target.href) {
        finish(new Error('browser_navigation_failed'), true); return;
      }
      committed = true; checkReady();
    };
    const onRedirect = (event, redirectedUrl) => {
      let redirected;
      try { redirected = httpTargetURL(redirectedUrl); } catch {}
      if (!redirected || redirected.origin !== targetOrigin || redirected.href !== target.href) {
        event.preventDefault(); finish(new Error('browser_navigation_failed'));
      }
    };
    const onFinishLoad = () => {
      if (contents.getURL() === target.href) ready = true;
      checkReady();
    };
    const onFailLoad = (_event, code, _description, failedUrl, isMainFrame) => {
      if (!isMainFrame || code === -3 || failedUrl === 'about:blank') return;
      finish(new Error('browser_navigation_failed'));
    };
    const onDestroyed = () => finish(new Error('browser_unavailable'));
    contents.on('did-navigate', onNavigate);
    contents.on('did-finish-load', onFinishLoad);
    contents.on('did-fail-load', onFailLoad);
    contents.on('will-redirect', onRedirect);
    contents.once('destroyed', onDestroyed);
    timer = setTimeout(() => finish(new Error('browser_navigation_failed'), true), timeoutMs);
    poll = setInterval(checkReady, 50);
    let load;
    try { load = contents.loadURL(target.href); }
    catch { finish(new Error('browser_navigation_failed'), true); return; }
    Promise.resolve(load).catch(() => finish(new Error('browser_navigation_failed'), true));
  });
}

module.exports = { loadVisibleTargetPage, loadVisibleSafeLink };
