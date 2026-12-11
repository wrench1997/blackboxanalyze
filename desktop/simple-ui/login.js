'use strict';

(function () {
  const wb = window.workbench;
  const $ = id => document.getElementById(id);

  const form = $('login-form');
  const usernameInput = $('login-username');
  const passwordInput = $('login-password');
  const rememberInput = $('login-remember');
  const submitBtn = $('login-submit');
  const submitText = $('login-submit-text');
  const errorBox = $('login-error');
  const noticeBox = $('login-notice');
  const announcementBox = $('server-announcement');
  const capslockHint = $('capslock-hint');
  const togglePwdBtn = $('toggle-password');

  const serverDot = $('server-dot');
  const serverStatusText = $('server-status-text');
  const serverPingBtn = $('server-ping-btn');
  const serverUrlInput = $('server-url-input');
  const serverLockHint = $('server-lock-hint');

  const forcePwdForm = $('force-pwd-form');
  const fpNewInput = $('fp-new-password');
  const fpConfirmInput = $('fp-confirm-password');
  const fpSubmitBtn = $('fp-submit');
  const fpCancelBtn = $('fp-cancel');
  const loginCardTitle = document.querySelector('.login-card-head h2');

  let currentServerUrl = 'http://127.0.0.1:8900';
  let serverLocked = false;
  let busy = false;
  let pendingForcePwdOld = '';
  let pendingRemember = true;

  function normalizeServerInput(raw) {
    const trimmed = String(raw || '').trim();
    if (!trimmed) return '';
    if (!trimmed.includes('://') && !/^[a-z][a-z0-9+.-]*:/i.test(trimmed)) {
      return `http://${trimmed}`.replace(/\/+$/, '');
    }
    return trimmed.replace(/\/+$/, '');
  }

  async function call(action, data) {
    if (!wb || typeof wb.call !== 'function') {
      throw new Error('桌面桥接未就绪');
    }
    const res = await wb.call(action, data);
    if (res && res.__workbenchIpcError) {
      const err = new Error(res.message || res.code || '操作失败');
      err.code = res.code;
      throw err;
    }
    return res;
  }

  $('win-min')?.addEventListener('click', () => { void call('window-minimize'); });
  $('win-max')?.addEventListener('click', () => { void call('window-maximize'); });
  $('win-close')?.addEventListener('click', () => { void call('window-close'); });

  function showError(msg) {
    if (!errorBox) return;
    errorBox.textContent = msg || '';
    errorBox.hidden = !msg;
  }

  function showNotice(msg) {
    if (!noticeBox) return;
    noticeBox.textContent = msg || '';
    noticeBox.hidden = !msg;
  }

  function showAnnouncement(msg) {
    if (!announcementBox) return;
    announcementBox.textContent = msg ? `公告：${msg}` : '';
    announcementBox.hidden = !msg;
  }

  function setBusy(next) {
    busy = Boolean(next);
    if (submitBtn) submitBtn.disabled = busy;
    if (submitText) submitText.textContent = busy ? '正在登录…' : '登录';
  }

  async function pingControlServer(urlToTest, { timeoutMs = 5000 } = {}) {
    const target = normalizeServerInput(urlToTest || currentServerUrl || '');
    if (!target) {
      if (serverDot) serverDot.dataset.state = 'offline';
      if (serverStatusText) serverStatusText.textContent = '请填写验证地址';
      return false;
    }
    if (serverDot) serverDot.dataset.state = 'checking';
    if (serverStatusText) serverStatusText.textContent = `正在测试连接 ${target}…`;
    try {
      const res = await call('auth-server-ping', { server_url: target, timeout_ms: timeoutMs });
      if (res?.ok) {
        currentServerUrl = target;
        if (!serverLocked && serverUrlInput && serverUrlInput.value.trim()) {
          serverUrlInput.value = target;
        }
        if (serverDot) serverDot.dataset.state = 'online';
        if (serverStatusText) serverStatusText.textContent = `连接正常 · ${target}`;
        showAnnouncement(res.announcement || '');
        return true;
      }
      throw new Error(res?.message || '验证服务无响应');
    } catch (err) {
      if (serverDot) serverDot.dataset.state = 'offline';
      if (serverStatusText) serverStatusText.textContent = `无法连接 · ${target}`;
      showAnnouncement('');
      return false;
    }
  }

  togglePwdBtn?.addEventListener('click', () => {
    if (!passwordInput) return;
    const shown = passwordInput.type === 'password';
    passwordInput.type = shown ? 'text' : 'password';
    const openIco = togglePwdBtn.querySelector('.eye-open');
    const offIco = togglePwdBtn.querySelector('.eye-off');
    if (openIco) openIco.hidden = shown;
    if (offIco) offIco.hidden = !shown;
    togglePwdBtn.setAttribute('aria-pressed', String(shown));
    togglePwdBtn.setAttribute('aria-label', shown ? '隐藏密码' : '显示密码');
  });

  passwordInput?.addEventListener('keydown', event => {
    if (!capslockHint || typeof event.getModifierState !== 'function') return;
    capslockHint.hidden = !event.getModifierState('CapsLock');
  });
  passwordInput?.addEventListener('keyup', event => {
    if (!capslockHint || typeof event.getModifierState !== 'function') return;
    capslockHint.hidden = !event.getModifierState('CapsLock');
  });

  serverUrlInput?.addEventListener('blur', async () => {
    if (serverLocked) return;
    const normalized = normalizeServerInput(serverUrlInput.value);
    if (!normalized) return;
    serverUrlInput.value = normalized;
    if (normalized !== currentServerUrl) {
      try {
        const res = await call('auth-server-config', { server_url: normalized });
        currentServerUrl = res?.server_url || normalized;
      } catch { /* validated on submit/ping */ }
    }
  });

  serverPingBtn?.addEventListener('click', async () => {
    showError('');
    const target = normalizeServerInput(serverUrlInput?.value || currentServerUrl);
    if (!serverLocked && target) {
      try {
        const res = await call('auth-server-config', { server_url: target });
        currentServerUrl = res?.server_url || target;
        if (serverUrlInput) serverUrlInput.value = currentServerUrl;
      } catch (err) {
        showError(err?.message || '验证地址格式无效，请填写例如 192.168.1.10:8900');
        serverUrlInput?.focus();
        return;
      }
    }
    await pingControlServer(target);
  });

  form?.addEventListener('submit', async event => {
    event.preventDefault();
    if (busy) return;
    showError('');

    const rawServer = serverLocked ? currentServerUrl : (serverUrlInput?.value || currentServerUrl);
    const serverUrl = normalizeServerInput(rawServer);
    const username = (usernameInput?.value || '').trim();
    const password = passwordInput?.value || '';
    const remember = Boolean(rememberInput?.checked);

    if (!serverUrl) {
      showError('请填写验证地址（例如 192.168.1.10:8900）。');
      serverUrlInput?.focus();
      return;
    }
    if (!serverLocked && serverUrlInput) {
      serverUrlInput.value = serverUrl;
    }
    if (!username) {
      showError('请输入账号。');
      usernameInput?.focus();
      return;
    }
    if (!password) {
      showError('请输入密码。');
      passwordInput?.focus();
      return;
    }

    setBusy(true);
    try {
      const res = await call('auth-login', {
        username,
        password,
        server_url: serverUrl,
        remember_username: remember,
        remember_password: remember,
      });
      if (res?.must_change_password) {
        pendingForcePwdOld = password;
        pendingRemember = remember;
        if (form) form.hidden = true;
        if (forcePwdForm) forcePwdForm.hidden = false;
        if (loginCardTitle) loginCardTitle.textContent = '修改初始密码';
        if (fpNewInput) fpNewInput.value = '';
        if (fpConfirmInput) fpConfirmInput.value = '';
        showNotice('管理员要求首次登录必须修改初始密码。');
        setBusy(false);
        fpNewInput?.focus();
        return;
      }
      // Main process navigates the window to the workbench on success.
    } catch (err) {
      let msg = err?.message || '登录失败，请检查验证地址、账号或密码。';
      if (err?.code === 'client_version_outdated' && err?.payload?.upgrade_url) {
        msg = `${msg} 下载地址：${err.payload.upgrade_url}`;
      }
      showError(msg);
      if (err?.code === 'invalid_credentials' && passwordInput) {
        passwordInput.value = '';
        passwordInput.focus();
      } else if (err?.code === 'invalid_server_url' && !serverLocked && serverUrlInput) {
        serverUrlInput.focus();
      }
      setBusy(false);
    }
  });

  forcePwdForm?.addEventListener('submit', async event => {
    event.preventDefault();
    showError('');
    const newPassword = fpNewInput?.value || '';
    const confirmPassword = fpConfirmInput?.value || '';
    if (newPassword.length < 6 || newPassword.length > 128) {
      showError('新密码长度需在 6 到 128 个字符之间。');
      fpNewInput?.focus();
      return;
    }
    if (newPassword !== confirmPassword) {
      showError('两次输入的新密码不一致。');
      fpConfirmInput?.focus();
      return;
    }
    if (newPassword === pendingForcePwdOld) {
      showError('新密码不能与原密码相同。');
      fpNewInput?.focus();
      return;
    }
    if (fpSubmitBtn) fpSubmitBtn.disabled = true;
    try {
      await call('auth-change-password', {
        old_password: pendingForcePwdOld,
        new_password: newPassword,
        remember: pendingRemember,
      });
      // Main process transitions to the workbench on completion.
    } catch (err) {
      showError(err?.message || '修改密码失败');
      if (fpSubmitBtn) fpSubmitBtn.disabled = false;
    }
  });

  fpCancelBtn?.addEventListener('click', async () => {
    pendingForcePwdOld = '';
    if (forcePwdForm) forcePwdForm.hidden = true;
    if (form) form.hidden = false;
    if (loginCardTitle) loginCardTitle.textContent = '账号登录';
    showError('');
    showNotice('');
    try { await call('auth-logout', {}); } catch {}
  });

  async function init() {
    try {
      const status = await call('auth-status', {});
      currentServerUrl = status.server_url || currentServerUrl;
      serverLocked = Boolean(status.server_locked);
      if (serverUrlInput) {
        serverUrlInput.value = currentServerUrl;
        serverUrlInput.disabled = serverLocked;
      }
      if (serverLockHint) serverLockHint.hidden = !serverLocked;
      const shouldRemember = status.remember_password !== false && status.remember_username !== false;
      if (rememberInput) rememberInput.checked = shouldRemember;
      if (usernameInput && status.remembered_username) {
        usernameInput.value = status.remembered_username;
      }
      if (passwordInput && status.remembered_password) {
        passwordInput.value = status.remembered_password;
      }
      if (status.logout_reason) {
        showNotice(status.logout_reason);
      }
      if (!serverUrlInput?.value.trim() && !serverLocked) serverUrlInput?.focus();
      else if (usernameInput && !usernameInput.value) usernameInput.focus();
      else if (passwordInput && !passwordInput.value) passwordInput.focus();
      else submitBtn?.focus();
      void pingControlServer(currentServerUrl, { timeoutMs: 2500 });
    } catch (err) {
      showError(err?.message || '初始化登录状态失败');
    }
  }

  void init();
})();
