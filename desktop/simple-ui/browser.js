'use strict';
/**
 * 任务浏览器：把主进程创建的隔离 <webview> 挂到右侧栏。
 *
 * 主进程会发 `browser-view-create`，然后等这一页回 `browser-view-ready`；
 * 不回就 8 秒超时、整个应用退出。所以这里只做三件事：
 *   1. 按主进程给的 partition 建 webview，dom-ready 后回报 webContentsId；
 *   2. 把槽位的真实位置同步给主进程（webview 是原生层，CSS 管不到它）；
 *   3. 用户切到别的标签页或收起面板时，把 webview 藏起来，别挡住对话。
 *
 * 这里不做任何判断：页面能不能访问、能读到什么，都由主进程的授权范围决定。
 */
(function () {
  const api = window.__TAURI__;
  const surface = document.getElementById('investigation-surface');
  const slot = document.getElementById('browser-slot');
  const urlLabel = document.getElementById('browser-url');
  const errorBox = document.getElementById('browser-error');
  const reloadButton = document.getElementById('browser-reload');
  const goButton = document.getElementById('browser-go');
  const backButton = document.getElementById('browser-back');
  const forwardButton = document.getElementById('browser-forward');
  const empty = document.getElementById('browser-empty');
  const tabs = [...document.querySelectorAll('#panel-tabs [data-tab]')];

  let webview = null;
  let generation = 0;
  // 当前任务授权的 origin。地址栏用它把 `zhihu.com` 对齐成 `www.zhihu.com`。
  let scopeOrigin = '';
  let visible = false;
  let hasPage = false;

  function setPageState(open) {
    hasPage = open;
    if (empty) empty.hidden = open;
    if (reloadButton) { reloadButton.disabled = !open; reloadButton.title = open ? '重新加载当前页面' : '打开页面后可刷新'; }
    // 回车键按钮只在地址栏有内容时可用：空地址栏按它没有意义。
    if (goButton) goButton.disabled = !String(urlLabel?.value || '').trim();
    // 后退/前进的可用性由 webview 自己报告（canGoBack / canGoForward），
    // 这里只在没有页面时先禁用；有页面时由 syncNavState 覆盖。
    if (!open) {
      if (backButton) backButton.disabled = true;
      if (forwardButton) forwardButton.disabled = true;
    }
  }

  /**
   * 问 webview 能不能后退/前进，并据此启用按钮。
   *
   * 不能靠历史长度猜：webview 的导航历史包含重定向和 about:blank，
   * 长度大于 1 不等于「能后退」。Electron 的 webview 元素直接暴露
   * canGoBack() / canGoForward()，用它。
   */
  function syncNavState() {
    if (!webview) {
      if (backButton) backButton.disabled = true;
      if (forwardButton) forwardButton.disabled = true;
      return;
    }
    try {
      if (backButton) backButton.disabled = !webview.canGoBack();
      if (forwardButton) forwardButton.disabled = !webview.canGoForward();
    } catch {
      // webview 还没 attach 完，方法会抛；下一次导航事件会再同步。
      if (backButton) backButton.disabled = true;
      if (forwardButton) forwardButton.disabled = true;
    }
  }

  const call = (action, data) => window.workbench.call(action, data);

  /**
   * 显示或清除浏览器错误。空字符串 = 清除。
   *
   * pin 过期的错误旁边出现「重新固定地址」按钮 —— 那条错误用户能看懂，
   * 但看懂了也修不了，只能删任务重建。按钮把「知道为什么」变成「能修好」。
   */
  function showError(text) {
    if (!errorBox) return;
    const message = String(text || '').trim();
    errorBox.textContent = message;
    const row = document.getElementById('browser-error-row');
    const repin = document.getElementById('browser-repin');
    if (row) row.hidden = !message;
    else errorBox.hidden = !message;
    if (repin) repin.hidden = !/DNS 固定地址|pin 的 IP|Bad Gateway|Gateway Timeout/i.test(message);
  }

  /** 重新固定地址：重新解析任务 origin 并写回 pin，然后重载页面。 */
  async function doRepin() {
    const repin = document.getElementById('browser-repin');
    if (!repin) return;
    const label = repin.textContent;
    repin.disabled = true;
    repin.textContent = '正在重新解析…';
    try {
      const result = await window.__TAURI__.core.invoke('dsh_request', {
        method: 'task-repin', params: {},
      });
      const pins = (result && result.dns_pins) || {};
      const origin = Object.keys(pins)[0];
      const addresses = origin ? pins[origin] : [];
      showError('');
      if (urlLabel && result && result.reloaded) urlLabel.textContent = '正在重新打开…';
      // 只在控制台留一行，不弹窗 —— 这个操作成功了不需要打断用户。
      console.info('[browser] repinned', origin, addresses);
    } catch (error) {
      showError('重新固定地址失败：' + String(error && error.message || error).slice(0, 200));
    } finally {
      repin.disabled = false;
      repin.textContent = label;
    }
  }

  function currentTab() {
    const selected = tabs.find((tab) => tab.getAttribute('aria-selected') === 'true');
    return selected ? selected.dataset.tab : 'overview';
  }

  let syncBoundsRetry = null;
  let syncBoundsTries = 0;

  // The webview is a native layer above the page: it only knows the rectangle it was
  // told, so every layout change has to be pushed explicitly.
  function syncBounds() {
    if (!webview || !slot) return;
    const wantsVisible = visible && currentTab() === 'browser' && !surface?.hidden;
    const rect = slot.getBoundingClientRect();
    webview.classList.toggle('browser-view-hidden', !wantsVisible);
    // A zero rectangle means the slot is not laid out yet -- the browser panel is still
    // `display:none` because the user is on another tab, or the surface just opened and
    // the browser has not been measured. Pushing 0x0 to the native view leaves it with no
    // area, so the page never paints and every subresource request is skipped: the
    // operator sees a blank panel and reads it as "the page did not load".
    //
    // Retry once the layout settles rather than sending the empty rectangle.
    if (wantsVisible && (rect.width < 1 || rect.height < 1)) {
      // A single 120ms retry was not enough: the panel can stay unmeasured for longer
      // while the surface animates open, and one missed retry left the native view at
      // 0x0 for the rest of the session. Keep trying for ~2s, then give up quietly.
      if (syncBoundsRetry) clearTimeout(syncBoundsRetry);
      if (syncBoundsTries < 16) {
        syncBoundsTries += 1;
        syncBoundsRetry = setTimeout(() => { syncBoundsRetry = null; syncBounds(); }, 130);
      }
      return;
    }
    syncBoundsTries = 0;
    call('bounds', {
      x: rect.x, y: rect.y, width: rect.width, height: rect.height, visible: wantsVisible,
    }).catch(() => {});
  }

  function removeWebview() {
    if (!webview) return;
    webview.remove();
    webview = null;
    generation = 0;
    setPageState(false);
    if (urlLabel) urlLabel.value = '';
  }

  function createWebview(data) {
    if (!data || typeof data.partition !== 'string' || !Number.isInteger(data.generation)) return;
    if (webview && generation === data.generation) return;
    removeWebview();
    showError('');

    const element = document.createElement('webview');
    element.id = 'target-webview';
    element.className = 'browser-webview browser-view-hidden';
    element.setAttribute('partition', data.partition);
    element.setAttribute('src', 'about:blank');
    // `allowpopups` has to be on the element, not only in will-attach-webview.
    // A webview that does not declare it never emits a window-open request at all, so the
    // host's setWindowOpenHandler is never called and `window.open` silently returns null.
    // That is why every social login button on zhihu did nothing: QQ / WeChat open their
    // credential form in a popup, the popup never existed, and no handler ever ran to log
    // why. The main process still decides per URL whether to admit it.
    element.setAttribute('allowpopups', '');
    element.setAttribute('webpreferences',
      'nodeIntegration=no,nodeIntegrationInSubFrames=no,contextIsolation=yes,sandbox=yes,'
      + 'webSecurity=yes,webviewTag=no,allowRunningInsecureContent=no');

    element.addEventListener('dom-ready', () => {
      if (webview !== element) return;
      let webContentsId;
      try { webContentsId = element.getWebContentsId(); } catch {
        showError('Chromium 隔离会话未能初始化');
        return;
      }
      call('browser-view-ready', { generation: data.generation, webContentsId })
        .then(() => { if (webview === element) syncBounds(); })
        .catch((error) => {
          if (webview !== element) return;
          showError('Chromium 隔离会话连接失败：' + String(error?.message || error));
        });
    }, { once: true });

    element.addEventListener('did-fail-load', (event) => {
      if (webview !== element || !event.isMainFrame || event.errorCode === -3) return;
      showError('无法打开目标：' + String(event.errorDescription || event.errorCode));
      syncBounds();
    });

    element.addEventListener('did-navigate', (event) => {
      if (webview !== element) return;
      const url = String(event.url || '');
      if (urlLabel) urlLabel.value = url === 'about:blank' ? '' : url;
      setPageState(/^https?:\/\//i.test(url));
      syncNavState();
    });

    // 前进/后退也要刷新按钮状态：did-navigate 会触发，但同页跳转只发 in-page。
    element.addEventListener('did-navigate-in-page', () => {
      if (webview !== element) return;
      syncNavState();
    });
    element.addEventListener('dom-ready', () => {
      if (webview !== element) return;
      syncNavState();
    });

    slot.append(element);
    webview = element;
    generation = data.generation;
    visible = true;
    if (urlLabel) urlLabel.value = '';
    syncBounds();
  }

  // --- events from the main process -------------------------------------------
  if (window.workbench && typeof window.workbench.onEvent === 'function') {
    window.workbench.onEvent((value) => {
      if (!value || typeof value.type !== 'string') return;
      if (value.type === 'browser-view-create') createWebview(value.data);
      else if (value.type === 'browser-view-remove') {
        if (Number.isInteger(value.data?.generation) && value.data.generation !== generation) return;
        removeWebview();
      }
      // The main process has always emitted `browser-error` -- a dead view, a failed
      // navigation, a gateway page under a URL that looks right -- and nothing here
      // listened. The panel showed a blank area or someone else's error page with no
      // explanation, which is the "打不开" half of this complaint.
      else if (value.type === 'browser-error') {
        showError(String(value.data?.message || '浏览器出错'));
      }
      // A page that finished loading clears a stale error: the next attempt worked.
      else if (value.type === 'browser-page-load') {
        if (value.data?.state === 'loaded') showError('');
        else if (value.data?.message) showError(String(value.data.message));
      }
    });
  }

  // --- layout ------------------------------------------------------------------
  for (const tab of tabs) {
    tab.addEventListener('click', () => setTimeout(syncBounds, 0));
  }
  window.addEventListener('resize', syncBounds);
  if (typeof ResizeObserver === 'function') new ResizeObserver(syncBounds).observe(slot);
  if (surface) new MutationObserver(syncBounds).observe(surface, { attributes: true, attributeFilter: ['hidden'] });

  /**
   * 把地址栏里敲的东西变成一个可导航的 URL。
   *
   * 接受三种输入：完整 URL、裸域名（zhihu.com）、以及带路径的裸域名
   * （zhihu.com/question/123）。裸域名补 https:// —— 现在没有哪个目标站
   * 还只支持 http，猜 http 只会多一次跳转。
   */
  function normalizeAddress(raw) {
    const text = String(raw || '').trim();
    if (!text) return null;
    if (/^[a-z][a-z0-9+.-]*:/i.test(text) && !/^https?:\/\//i.test(text)) return null;
    const withScheme = /^https?:\/\//i.test(text) ? text : 'https://' + text.replace(/^\/+/, '');
    let target;
    try { target = new URL(withScheme); } catch { return null; }
    // 任务授权的是 `www.zhihu.com`，用户敲 `zhihu.com`。这两个是同一个站，
    // 但 origin 字符串不相等，主进程的授权检查会拒掉 —— 表现就是「敲了网址
    // 按回车没反应」。这里把裸域名对齐到任务授权的那一个 host。
    const authorized = (() => {
      try { return new URL(scopeOrigin || '').hostname; } catch { return ''; }
    })();
    if (authorized && target.hostname !== authorized) {
      const strip = value => value.replace(/^www\./, '');
      if (strip(target.hostname) === strip(authorized)) target.hostname = authorized;
    }
    return target.href;
  }

  /**
   * 打开地址栏里的网址。Enter 和右边的回车键按钮走同一条路。
   *
   * 一个入口，不是两个：两条路各自实现一次，迟早有一条会漏掉 scope 校验
   * 或者错误提示，然后同一件事在两个地方表现不一样。
   */
  async function goToAddress() {
    // 先问一次当前任务授权的 origin：地址栏要把 `zhihu.com` 对齐成
    // `www.zhihu.com`，否则主进程的 origin 检查会拒掉，用户看到的是「没反应」。
    if (!scopeOrigin) {
      try {
        const current = await call('task-current', null);
        if (current && !current.__workbenchIpcError && current.target_origin) {
          scopeOrigin = String(current.target_origin);
        }
      } catch { /* 没有绑定任务时保持空，normalizeAddress 会原样返回 */ }
    }
    const target = normalizeAddress(urlLabel?.value);
    if (!target) {
      showError('地址无效：请输入网址，例如 zhihu.com');
      return;
    }
    showError('');
    // `navigate` 收的是 URL 字符串本身，不是 {url} 对象 —— 传对象会被
    // String(data) 变成 "[object Object]"。走这个动作而不是直接改 webview 的
    // src，是为了让 scope 校验、证据记录、错误提示都还在同一条路上。
    // `call()` 不 reject：preload 把 IPC 错误包成 `{__workbenchIpcError:true,message}`
    // 当返回值传回来。只挂 `.catch` 等于把失败静默吞掉 —— 用户点了没反应，
    // 也不知道为什么。这里显式检查返回值。
    call('navigate', target).then((result) => {
      if (result && result.__workbenchIpcError) {
        showError('无法打开：' + String(result.message || result.code || '未知原因'));
      }
    }).catch((error) => {
      showError('无法打开：' + String(error?.message || error));
    });
  }

  urlLabel?.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter') return;
    event.preventDefault();
    goToAddress();
  });

  // 地址栏有内容时启用回车键按钮，空的时候禁用。
  urlLabel?.addEventListener('input', () => {
    if (goButton) goButton.disabled = !String(urlLabel.value || '').trim();
  });

  goButton?.addEventListener('click', goToAddress);

  // 点进地址栏时全选，和浏览器一样：想换地址直接敲，不用先手动删。
  urlLabel?.addEventListener('focus', () => { try { urlLabel.select(); } catch {} });

  backButton?.addEventListener('click', () => {
    try { if (webview?.canGoBack()) webview.goBack(); } catch { /* 视图已销毁 */ }
  });
  forwardButton?.addEventListener('click', () => {
    try { if (webview?.canGoForward()) webview.goForward(); } catch { /* 视图已销毁 */ }
  });
  reloadButton?.addEventListener('click', () => { call('reload').catch(() => {}); });
  document.getElementById('browser-repin')?.addEventListener('click', doRepin);

  window.BBABrowser = { syncBounds, syncNavState, get generation() { return generation; } };
})();
