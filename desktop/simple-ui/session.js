'use strict';
/**
 * 登录态面板。
 *
 * 后端早就能列出本机 Chrome/Edge 的 profile 并导入某个 origin 的 cookie，
 * 但 UI 里一直没有入口——browser-empty 那句「浏览器配置和登录状态导入暂不可用」
 * 让整件事看起来没做。这个文件把已有的 API 接到界面上。
 *
 * 面板只做三件事：列 profile、收集操作者输入、发一次导入请求。
 * 它不读 cookie、不显示 cookie 值、不判断安全结论——那三件事都在后端。
 */
(function () {
  const panel = document.getElementById('session-panel');
  if (!panel) return;

  const els = {
    mode: document.getElementById('session-mode'),
    profile: document.getElementById('session-profile'),
    // profileFields 已随「从本机浏览器导入」一起移除。
    jar: document.getElementById('session-jar'),
    jarFields: document.getElementById('session-jar-fields'),
    consent: document.getElementById('session-consent'),
    importBtn: document.getElementById('session-import'),
    verifyBtn: document.getElementById('session-verify'),
    refresh: document.getElementById('session-refresh'),
    status: document.getElementById('session-status'),
    meta: document.getElementById('session-meta'),
    boundary: document.getElementById('session-boundary'),
    result: document.getElementById('session-result'),
    // 摘要行：登录态并进浏览器 tab 后，用户先看到的是这一行，不是整个表单。
    summary: document.getElementById('session-summary'),
    summaryText: document.getElementById('session-summary-text'),
    summaryHint: document.getElementById('session-summary-hint'),
  };

  let profiles = [];
  let busy = false;

  /**
   * 把后端的稳定错误码翻成「发生了什么 + 该怎么办」。
   *
   * 后端故意只返回错误码（cookies_db_locked_by_browser 之类），因为码是稳定的、
   * 可测的；但操作者看到的必须是一句能行动的话。特别是锁库那一条——
   * 用户不知道 Chrome 会锁 cookie 库，也不知道关掉就能解决。
   */
  const ERROR_COPY = {
    cookies_db_locked_by_browser: {
      title: 'Chrome / Edge 正在运行，cookie 库被锁住了',
      // 「关掉浏览器再试」是唯一能解锁的动作，但它只解决锁，解决不了下一个问题：
      // Chrome 127+ 的 cookie 全是 v20（App-Bound），关掉浏览器也解不开。
      //
      // 实测：Chrome 关掉后文件可读，4 条 kongfz cookie 全是 v20，一条都解不出。
      // 所以这条路（读库）在 Chrome 127+ 上永远走不通，不该让用户以为关掉就行。
      action: '这条路要读 Chrome 的 cookie 库，而 Chrome 127+ 的 cookie 是 App-Bound 加密的，'
        + '关掉浏览器也解不开 —— 所以「关掉再试」通常还是失败。\n\n'
        + '能用的两条路：\n'
        + '· 换成「在任务内自己登录」—— 在右侧浏览器里输一次账号密码，不需要读任何库。\n'
        + '· 换成「粘贴 cookie 列表」—— 从 Chrome DevTools 复制 Cookie 头。\n\n'
        + '如果你装了本应用的浏览器扩展，打开目标网站时它会自动把登录态送过来，'
        + '这条路不受 v20 影响，也不需要关浏览器。',
      canRetry: true,
      // 光说「换成 X」等于让用户自己去找下拉框。这个按钮直接换过去。
      switchTo: 'in_app_login',
      switchLabel: '改用「在任务内自己登录」',
    },
    no_cookie_applies_to_origin: {
      title: '这个 profile 里没有当前目标域名的 cookie',
      action: '换一个 profile 试试，或者先在这个浏览器里登录目标网站。'
        + '注意：Chrome 127 之后用 v20（App-Bound）加密的 cookie 读不出来，'
        + '那是 Chrome 的安全机制，不是这里的问题。',
      canRetry: false,
    },
    app_bound_encryption_unsupported: {
      title: 'cookie 用了 Chrome 的 App-Bound 加密（v20），读不出来',
      action: '这是 Chrome 127+ 的安全机制，密钥绑定在 Chrome 进程上，外部程序无解。'
        + '\n\n可行的替代：在任务浏览器里手动登录一次，或者用「粘贴 cookie 列表」。',
      canRetry: false,
      switchTo: 'in_app_login',
      switchLabel: '改用「在任务内自己登录」',
    },
    cookies_db_unreadable: {
      title: 'cookie 库读不了',
      action: '关掉浏览器再试；还不行就是这个 profile 的 cookie 库损坏或权限不足。',
      canRetry: true,
    },
    cookies_db_missing: {
      title: '这个 profile 没有 cookie 库',
      action: '这个浏览器 profile 可能从没打开过，或者被清理过。换一个 profile。',
      canRetry: false,
    },
    local_state_missing: {
      title: '找不到浏览器的 Local State（主密钥文件）',
      action: '这个 profile 不完整。换一个 profile，或者先正常打开一次该浏览器。',
      canRetry: false,
    },
    consent_required: {
      title: '需要先勾选确认',
      action: '勾上「我确认这是我有权使用的账号」再试。',
      canRetry: true,
    },
    source_only_task_has_no_session: {
      title: '这个任务没有浏览器会话',
      action: '源码分析任务不打开浏览器，登录态对它没有意义。换一个网站任务。',
      canRetry: false,
    },
    unknown_profile_handle: {
      title: '这个 profile 已经不在了',
      action: '点「刷新」重新读一次列表——浏览器可能被卸载或改了名字。',
      canRetry: true,
    },
  };

  /** 从错误对象里取稳定错误码。后端把码放在 message 末尾（"任务服务 HTTP 400：xxx"）。 */
  function errorCodeOf(error) {
    const text = String((error && error.message) || error || '');
    const m = /[:：]\s*([a-z][a-z0-9_]{3,80})\s*$/.exec(text);
    if (m) return m[1];
    const m2 = /([a-z][a-z0-9_]{3,80})/.exec(text);
    return m2 ? m2[1] : null;
  }

  /**
   * 摘要行：一行说清「这个任务有没有登录态」。
   *
   * tone 决定圆点颜色：idle（灰）/ ok（绿）/ refused（红）/ busy（蓝）。
   * 这是用户打开浏览器 tab 时第一眼看到的东西，所以它必须说结论，不是过程。
   */
  function setSummary(text, hint, tone) {
    if (els.summaryText) els.summaryText.textContent = text;
    if (els.summaryHint) els.summaryHint.textContent = hint || '';
    if (els.summary) els.summary.dataset.tone = tone || 'idle';
  }

  /** 展开/收起表单。摘要行是唯一的开关。 */
  function setExpanded(open) {
    if (!els.summary || !panel) return;
    panel.hidden = !open;
    els.summary.setAttribute('aria-expanded', String(open));
    els.summary.classList.toggle('expanded', open);
  }

  function setStatus(text, tone) {
    if (!els.status) return;
    els.status.textContent = text;
    els.status.dataset.tone = tone || 'idle';
  }

  /** 按模式显示字段。没显示的字段不参与请求。 */
  function applyMode() {
    const mode = els.mode.value;
    // 「从本机浏览器导入」已移除，profile 字段随之消失。
    if (els.jarFields) els.jarFields.hidden = mode !== 'cookie_jar';
    // 任务内登录不是「不需要操作」，是「操作在浏览器里」。按钮要说明这一点，
    // 而不是把自己禁掉 —— 禁掉的按钮等于告诉用户这条路不通。
    if (els.importBtn) {
      els.importBtn.disabled = false;
      els.importBtn.textContent = mode === 'in_app_login'
        ? '打开浏览器去登录' : '导入到当前任务';
    }
    // 核对按钮只在任务内登录模式下有意义。
    if (els.verifyBtn) els.verifyBtn.hidden = mode !== 'in_app_login';
    if (els.consent) {
      const needs = mode !== 'in_app_login';
      els.consent.disabled = !needs;
      const label = els.consent.closest('label');
      if (label) label.hidden = !needs;
    }
  }

  /** 从后端读本机 profile 列表。 */
  async function loadProfiles() {
    if (!els.profile) return;
    els.profile.innerHTML = '<option value="">正在读取…</option>';
    if (els.meta) els.meta.textContent = '正在读取任务登录态…';
    try {
      // `session-profiles` is a first-class action in the main process (main.cjs L3306),
      // which forwards to taskClient.sessionProfiles(). The first version used
      // `audit-call` with the raw path -- that action exists only on the kernel bridge,
      // not in the renderer's dispatch chain, so it answered `Unsupported action`.
      const d = await window.__TAURI__.core.invoke('dsh_request', {
        method: 'session-profiles',
        params: {},
      });
      profiles = Array.isArray(d && d.profiles) ? d.profiles : [];
      const importable = profiles.filter(p => p.importable);
      els.profile.innerHTML = '';
      if (!importable.length) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = '没有找到可导入的浏览器';
        els.profile.append(opt);
        if (els.meta) els.meta.textContent = '本机没有可导入的 Chrome / Edge profile。';
        return;
      }
      for (const p of importable) {
        const opt = document.createElement('option');
        opt.value = p.handle;
        // 显示名 + cookie 新鲜度：一个上周写过的 cookie 和一个今天写过的，
        // 对「我现在还登录着吗」这个问题的答案不一样。
        const fresh = { today: '今天有写入', this_week: '本周有写入', older: '较久未写入' }[p.cookies_last_write] || '';
        opt.textContent = p.display_name + (fresh ? ' · ' + fresh : '');
        els.profile.append(opt);
      }
      // 说「找到了什么」，而不是「没找到什么」。
      //
      // 旧文案是 `3 个可导入 · 未安装：brave, chrome_beta, chrome_dev, chromium`。
      // 用户看到 `chrome_beta`、`chrome_dev` 里有 "chrome"，读成「Chrome 没装」——
      // 而 Chrome 就在上面第一行。这里改成先列出找到的浏览器家族。
      const families = [...new Set(importable.map(p => p.family_label || p.family))]
        .filter(Boolean);
      if (els.meta) {
        els.meta.textContent = families.length
          ? `找到 ${families.join('、')}，共 ${importable.length} 个 profile`
          : `${importable.length} 个可导入`;
      }
      // `importable` only means "the cookie database and its master key exist". It does
      // not mean the cookies can be read: Chrome 127+ encrypts them with App-Bound
      // encryption, which no external process can undo. Saying "3 个可导入" and then
      // failing on every one of them is what made this feel broken -- the panel promised
      // something it could not deliver, and the user only found out after clicking.
      //
      // The honest line is below the list, not in place of it: the profiles are real and
      // worth trying (an older Chrome, or Edge on a machine without App-Bound, will work).
      if (els.boundary) {
        els.boundary.textContent =
          '登录态只改变「能看到什么」，不改变「能做什么」：真实网站仍是只读被动观测。'
          + ' 会话 cookie 本身不是漏洞证据。应用不显示、不保存任何 cookie 值。'
          + '\n\n注意：Chrome 127 之后用 App-Bound（v20）加密的 cookie，外部程序读不出来。'
          + '如果你的 Chrome 是 127 或更新，导入会失败并说明原因 —— 那不是这里的 bug。'
          + '可行的替代：在任务浏览器里手动登录一次，或用「粘贴 cookie 列表」。';
      }
    } catch (error) {
      els.profile.innerHTML = '<option value="">读取失败</option>';
      if (els.meta) els.meta.textContent = '读不到任务登录态。';
      setStatus('读取失败：' + String(error && error.message || error).slice(0, 160), 'refused');
    }
  }

  /** 解析粘贴的 cookie：Cookie 请求头或 JSON 数组。 */
  function parseJar(text) {
    const raw = String(text || '').trim();
    if (!raw) return [];
    if (raw.startsWith('[')) {
      try {
        const arr = JSON.parse(raw);
        return Array.isArray(arr) ? arr : [];
      } catch { return []; }
    }
    // `a=1; b=2` 形式
    return raw.split(';').map(part => {
      const i = part.indexOf('=');
      if (i <= 0) return null;
      return { name: part.slice(0, i).trim(), value: part.slice(i + 1).trim() };
    }).filter(Boolean);
  }

  function render(payload) {
    if (!els.result) return;
    els.result.textContent = '';
    if (!payload) return;
    const box = document.createElement('div');
    box.className = payload.ok === false ? 'pentest-refusal' : 'session-result-box';

    const head = document.createElement('strong');
    let detailText;
    let actionText = null;
    let canRetry = false;
    let switchTo = null;
    let switchLabel = null;

    if (payload.ok === false) {
      const code = payload.code || payload.reason || payload.refused || null;
      const copy = code ? ERROR_COPY[code] : null;
      if (copy) {
        head.textContent = copy.title;
        actionText = copy.action;
        canRetry = copy.canRetry;
        switchTo = copy.switchTo || null;
        switchLabel = copy.switchLabel || null;
        detailText = code;
      } else {
        head.textContent = '导入被拒绝';
        detailText = String(payload.detail || payload.message || code || '未知原因').slice(0, 300);
      }
    } else {
      head.textContent = '导入完成';
      const bits = [];
      if (payload.installed_cookie_count !== undefined) bits.push(`写入 ${payload.installed_cookie_count} 条`);
      if (payload.verified_cookie_count !== undefined) bits.push(`校验 ${payload.verified_cookie_count} 条`);
      if (payload.origin) bits.push(`域名 ${payload.origin}`);
      if (payload.auth_state) bits.push(`登录态 ${payload.auth_state}`);
      detailText = bits.join(' · ') || '已导入。';
    }

    box.append(head);
    const detail = document.createElement('p');
    detail.textContent = detailText;
    box.append(detail);

    if (actionText) {
      const act = document.createElement('p');
      act.className = 'session-action';
      act.textContent = actionText;
      box.append(act);
    }
    // 「重试」对锁库/v20 这两类错误基本没用：锁库要关浏览器，v20 关掉也解不开。
    // 真正能解决问题的是换一条路，所以那个按钮放在前面，而且用主色。
    if (switchTo) {
      const swap = document.createElement('button');
      swap.type = 'button';
      swap.className = 'ghost-button session-switch';
      swap.textContent = switchLabel || '换一种导入方式';
      swap.addEventListener('click', () => {
        els.mode.value = switchTo;
        applyMode();
        els.result.textContent = '';
        setStatus('已切换到「' + (els.mode.selectedOptions[0]?.textContent || switchTo) + '」', 'idle');
        // 任务内登录不需要点导入，直接开始，省掉一次点击。
        if (switchTo === 'in_app_login') void startInAppLogin();
      });
      box.append(swap);
    }
    if (canRetry) {
      const retry = document.createElement('button');
      retry.type = 'button';
      retry.className = 'ghost-button';
      retry.textContent = '重试';
      retry.addEventListener('click', doImport);
      box.append(retry);
    }

    els.result.append(box);
  }

  /**
   * 任务内登录：把浏览器切到目标站点，让用户自己登。
   *
   * 这条路的全部意义是「不碰本机 cookie 库」—— Chrome 127+ 的 v20 加密读不出来，
   * 但用户在自己的任务浏览器里输一次账号密码完全可行，而且那正是我们要的隔离。
   *
   * 之前这个模式是空壳：`if (mode === 'in_app_login') return;` 什么都不做，
   * 按钮还写着「这个模式不需要导入」。用户选了它，面板毫无反应 —— 那是「导入不出来」
   * 的另一半，而且比失败更糟，因为连失败都没有。
   */
  async function startInAppLogin() {
    if (busy) return;
    busy = true;
    setStatus('正在打开目标站点…', 'busy');
    try {
      const cur = await window.__TAURI__.core.invoke('dsh_request', {
        method: 'task-current', params: {},
      });
      const taskId = cur && cur.task_id ? cur.task_id : null;
      const origin = cur && cur.target_origin ? cur.target_origin : null;
      if (!taskId) {
        setStatus('先选一个任务，再在它的浏览器里登录。', 'refused');
        return;
      }
      if (!origin) {
        setStatus('这个任务没有网站目标，没有可登录的页面。', 'refused');
        return;
      }
      // 浏览器已经由 task-bind 打开到目标站点了（上一轮修的）。这里不重复导航 ——
      // 重复导航会把用户已经填了一半的登录表单冲掉。
      setStatus('在右侧浏览器里登录 ' + origin + '，登录完回来点「我登录好了」。', 'ok');
      setSummary('登录态：等你登录', '在右侧浏览器里登录，完成后点下面的按钮', 'busy');
      if (els.verifyBtn) els.verifyBtn.hidden = false;
    } catch (error) {
      setStatus('打开失败：' + String(error && error.message || error).slice(0, 160), 'refused');
    } finally {
      busy = false;
    }
  }

  /**
   * 登录后核对：读任务分区里现在有没有目标域名的 cookie。
   *
   * 这是 in_app_login 的闭环 —— 用户登完不知道成没成，这一步告诉他。
   * 只报条数，不读值。
   */
  async function verifyInAppLogin() {
    if (busy) return;
    busy = true;
    setStatus('正在核对登录态…', 'busy');
    try {
      // `task-session-observe` 已经做完了整条链：读任务分区的 cookie、交给
      // importTaskSession(mode:'in_app_login') 分类、必要时重载页面。
      // 面板不需要自己读 cookie —— 那会变成第二份实现。
      const cur = await window.__TAURI__.core.invoke('dsh_request', {
        method: 'task-current', params: {},
      });
      const taskId = cur && cur.task_id ? cur.task_id : null;
      if (!taskId) { setStatus('先选一个任务。', 'refused'); return; }
      const d = await window.__TAURI__.core.invoke('dsh_request', {
        method: 'task-session-observe', params: { task_id: taskId },
      });
      const count = d && Number.isInteger(d.observed_cookie_count)
        ? d.observed_cookie_count : null;
      const origin = cur && cur.target_origin ? cur.target_origin : '';
      if (count === null) {
        setStatus('核对失败：没有返回条数。', 'refused');
        return;
      }
      // Cookie count is not a login signal. kongfz hands every anonymous visitor a
      // PHPSESSID, so "1 条 cookie" was true for a visitor who had never logged in --
      // the panel said 已登录 while the page still showed 登录 / 注册.
      //
      // The backend already classifies this: `session_role_class` is `authenticated` or
      // `privileged` only when the cookie names look like a session, and
      // `observed_authenticated` requires it. Read that, not the count.
      const role = d && d.session_role_class ? String(d.session_role_class) : 'unknown';
      const signedIn = role === 'authenticated' || role === 'privileged';
      if (signedIn) {
        setStatus(`已登录：${origin}（${count} 条 cookie，角色 ${role}）。`, 'ok');
        setSummary(`登录态：已登录（${role}）`, origin, 'ok');
        if (els.verifyBtn) els.verifyBtn.hidden = true;
      } else if (count > 0) {
        // Cookies exist but none of them look like a session. Say that precisely --
        // "有 cookie 但没登录" is a different situation from "没有 cookie".
        setStatus(`还没登录：${origin} 有 ${count} 条 cookie，但没有会话凭据（角色 ${role}）。`
          + ' 在右侧浏览器里完成登录后再点一次。', 'refused');
        setSummary('登录态：有 cookie，但没登录', '在右侧浏览器里完成登录', 'refused');
      } else {
        setStatus(`还没登录：${origin} 没有 cookie。在右侧浏览器里登录后再点一次。`, 'refused');
        setSummary('登录态：还没登录上', '在右侧浏览器里完成登录', 'refused');
      }
    } catch (error) {
      setStatus('核对失败：' + String(error && error.message || error).slice(0, 160), 'refused');
    } finally {
      busy = false;
    }
  }

  async function doImport() {
    if (busy) return;
    const mode = els.mode.value;
    if (mode === 'in_app_login') { void startInAppLogin(); return; }
    if (!els.consent.checked) {
      setStatus('需要先勾选确认。', 'refused');
      return;
    }

    // 只剩 cookie_jar 一条路：in_app_login 在函数开头就分流走了。
    const request = { mode, consent: true };
    const cookies = parseJar(els.jar.value);
    if (!cookies.length) { setStatus('粘贴的 cookie 解析不出条目。', 'refused'); return; }
    request.cookies = cookies;

    busy = true;
    els.importBtn.disabled = true;
    setStatus('正在导入…', 'busy');
    try {
      // main.cjs 的 handler 用 taskClient.id(data.task_id) 校验，不传就报「无效 task ID」。
      // 先问当前绑定，再带上它。
      const cur = await window.__TAURI__.core.invoke('dsh_request', {
        method: 'task-current', params: {},
      });
      const taskId = cur && cur.task_id ? cur.task_id : null;
      if (!taskId) {
        setStatus('没有绑定任务。先在任务列表里选一个。', 'refused');
        busy = false;
        els.importBtn.disabled = false;
        applyMode();
        return;
      }
      const d = await window.__TAURI__.core.invoke('dsh_request', {
        method: 'task-session-import',
        params: { task_id: taskId, request },
      });
      render(Object.assign({ ok: true }, d));
      setStatus('完成', 'ok');
      const installed = d && d.installed_cookie_count;
      const origin = d && d.origin;
      setSummary(
        installed === undefined ? '登录态：已导入' : `登录态：已导入 ${installed} 条`,
        origin ? `域名 ${origin}` : '只保留当前任务目标域名的 cookie',
        'ok');
    } catch (error) {
      const message = String(error && error.message || error);
      const code = errorCodeOf(error);
      render({ ok: false, code, detail: message });
      const copy = code ? ERROR_COPY[code] : null;
      setStatus(copy ? copy.title : '导入失败', 'refused');
      setSummary(copy ? copy.title : '登录态：导入失败',
                 copy ? copy.action : '展开看详细原因', 'refused');
    } finally {
      busy = false;
      els.importBtn.disabled = false;
      applyMode();
    }
  }

  if (els.mode) els.mode.addEventListener('change', applyMode);
  // 刷新现在只重算摘要：profile 列表已经不存在了。
  if (els.refresh) els.refresh.addEventListener('click', () => { void initSummary(); });
  if (els.importBtn) els.importBtn.addEventListener('click', doImport);
  if (els.verifyBtn) els.verifyBtn.addEventListener('click', verifyInAppLogin);

  // ---------- 摘要行接线 ----------

  if (els.summary) {
    els.summary.addEventListener('click', () => {
      const open = els.summary.getAttribute('aria-expanded') !== 'true';
      setExpanded(open);
    });
  }

  /**
   * 初始摘要：先问有没有绑定任务。
   *
   * 没有任务就没有分区，也就没有登录态可谈 —— 这时候说「未导入」是误导，
   * 应该说「先选任务」。
   */
  async function initSummary() {
    try {
      const cur = await window.__TAURI__.core.invoke('dsh_request', {
        method: 'task-current', params: {},
      });
      if (!cur || !cur.task_id) {
        setSummary('登录态：先选一个任务', '登录态属于具体任务，不绑定任务就没有会话', 'idle');
        return;
      }
      setSummary('登录态：未导入', '在任务浏览器里登录，或粘贴 cookie', 'idle');
    } catch {
      setSummary('登录态：未导入', '在任务浏览器里登录，或粘贴 cookie', 'idle');
    }
  }

  // 绑定状态变了，摘要要跟着变。
  //
  // 之前只在页面加载时算一次，所以绑好任务之后面板还写着「登录态：先选一个任务」——
  // 用户看到的是自相矛盾的两句话：顶部 chip 说 kongfz.com，登录态说没选任务。
  window.addEventListener('bba-task-binding', () => { void initSummary(); });
  window.addEventListener('bba-binding-cleared', () => { void initSummary(); });

  applyMode();
  setExpanded(false);
  void initSummary();
  // profile 列表等第一次展开再读，这里不预加载。
})();
