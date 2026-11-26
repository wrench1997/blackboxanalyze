'use strict';
// Status is read-only and does not start a browser service. Cleanup is always
// explicit; a missing or malformed response is never treated as success.
(function () {
  const warning = document.getElementById('browser-cleanup-warning');
  const message = document.getElementById('browser-cleanup-message');
  const retry = document.getElementById('browser-cleanup-retry');
  const invoke = window.__TAURI__?.core?.invoke;
  if (!warning || !message || !retry || !invoke) return;
  let generation = 0;
  let cleanupFailed = false;

  function unknown() {
    if (cleanupFailed) return;
    message.textContent = '无法读取调查现场状态，请检查服务连接后重新打开调查面板。';
    retry.hidden = true;
    warning.hidden = false;
  }

  async function refresh() {
    const current = ++generation;
    try {
      const state = await invoke('dsh_request', { method: 'isolation-status', params: {} });
      if (current !== generation) return;
      if (state?.cleanup_failed === true) {
        cleanupFailed = true;
        message.textContent = '调查现场无法确认已关闭，暂不能打开新现场。';
        retry.hidden = false;
        warning.hidden = false;
      } else if (state?.cleanup_failed === false) {
        cleanupFailed = false;
        warning.hidden = true;
      } else unknown();
    } catch { if (current === generation) unknown(); }
  }

  retry.addEventListener('click', async () => {
    retry.disabled = true;
    ++generation;
    try {
      const result = await invoke('dsh_request', { method: 'isolation-close', params: {} });
      if (result?.closed !== true) throw new Error('cleanup_unconfirmed');
      await refresh();
      if (!warning.hidden) message.textContent = '仍无法确认调查现场已关闭，请检查容器服务后重试。';
    } catch { message.textContent = '清理未完成，请检查容器服务后重试。'; }
    finally { retry.disabled = false; }
  });
  document.getElementById('surface-toggle')?.addEventListener('click', () => { void refresh(); });
  void refresh();
})();
