'use strict';
/**
 * 个人版 / 管理版状态展示、账号登出、改密与控制端下发策略同步。
 */
(function () {
  const wb = window.workbench;
  if (!wb || typeof wb.call !== 'function') return;
  const $ = id => document.getElementById(id);

  let currentAuth = null;
  // Version label comes from package.json via the main process (app-info).
  // Never hardcode a version string in the UI again: bump package.json only.
  let appVersion = '';

  function applyAppVersion(version) {
    const v = String(version || '').trim();
    if (!v) return;
    appVersion = v;
    document.querySelectorAll('[data-app-version]').forEach(el => {
      el.textContent = `v${v}`;
    });
  }

  function formatTime(iso) {
    if (!iso) return '永久有效';
    try {
      const d = new Date(iso);
      return Number.isFinite(d.getTime()) ? d.toLocaleString('zh-CN', { hour12: false }) : iso;
    } catch { return iso; }
  }

  function formatUsageSummary(user) {
    const usage = user?.usage || {};
    const reqUsed = Number(usage.today_requests) || 0;
    const tokUsed = Number(usage.today_tokens) || 0;
    const reqLim = Number(user?.daily_request_limit) || 0;
    const tokLim = Number(user?.daily_token_limit) || 0;
    const reqPart = reqLim > 0 ? `${reqUsed}/${reqLim} 次` : `${reqUsed} 次 (不限)`;
    const tokPart = tokLim > 0 ? `${tokUsed}/${tokLim} Tokens` : `${tokUsed} Tokens`;
    return `${reqPart} · ${tokPart}`;
  }

  function formatScopeSummary(scopePolicy) {
    const allow = Array.isArray(scopePolicy?.allowlist) ? scopePolicy.allowlist : [];
    const deny = Array.isArray(scopePolicy?.denylist) ? scopePolicy.denylist : [];
    if (!allow.length && !deny.length) return '未限制目标范围';
    const parts = [];
    if (allow.length) parts.push(`白名单 ${allow.length} 条`);
    if (deny.length) parts.push(`黑名单 ${deny.length} 条`);
    return parts.join('，');
  }

  function applyAuthUI(auth) {
    currentAuth = auth;
    const isManaged = auth?.edition === 'managed';
    const user = auth?.user || null;
    const perms = auth?.permissions || {};
    const policy = auth?.policy || {};

    const titleLabel = $('titlebar-label');
    if (titleLabel) {
      titleLabel.textContent = isManaged
        ? `Blackbox Analyze · 管理版${user?.username ? ` (${user.username})` : ''}`
        : 'Blackbox Analyze · 个人版';
    }

    const badge = $('edition-badge-pill');
    if (badge) {
      badge.textContent = isManaged ? `管理版 · ${user?.username || '已认证'}` : '个人版';
      badge.dataset.edition = isManaged ? 'managed' : 'personal';
    }

    const settingsNavRlhf = $('settings-nav-rlhf');
    if (settingsNavRlhf) settingsNavRlhf.hidden = isManaged;
    if (isManaged) {
      const rlhfSection = document.querySelector('.settings-section[data-section="rlhf"]');
      if (rlhfSection) rlhfSection.hidden = true;
    }

    const editionTitle = $('account-edition-title');
    if (editionTitle) editionTitle.textContent = isManaged ? '管理版（受控客户端）' : '个人版（本地独立版）';
    const editionDesc = $('account-edition-desc');
    if (editionDesc) {
      editionDesc.textContent = isManaged
        ? '当前程序受管理版控制端统一认证与策略管控，需使用管理员分配的账号密码登录。'
        : '当前程序为本地独立个人版，无需控制端登录即可使用全部本地功能。';
    }

    const cardAvatar = $('settings-account-avatar');
    const cardName = $('settings-account-name');
    const cardSub = $('settings-account-sub');
    if (isManaged && user) {
      const displayName = String(user.display_name || user.username || '已登录账号').trim();
      const subText = (user.username && user.username !== displayName)
        ? String(user.username)
        : (auth.server_url ? String(auth.server_url).replace(/^https?:\/\//i, '') : '管理版');
      if (cardAvatar) cardAvatar.textContent = displayName.slice(0, 1).toUpperCase() || 'U';
      if (cardName) cardName.textContent = displayName;
      if (cardSub) cardSub.textContent = subText;
    } else {
      if (cardAvatar) cardAvatar.textContent = '个';
      if (cardName) cardName.textContent = '本地个人版';
      if (cardSub) cardSub.textContent = appVersion ? `v${appVersion} · 独立模式` : '独立模式';
    }

    const managedDetails = $('account-managed-details');
    if (managedDetails) managedDetails.hidden = !isManaged;

    if (isManaged && user) {
      if ($('account-username')) {
        $('account-username').textContent = `${user.username}${user.display_name && user.display_name !== user.username ? ` (${user.display_name})` : ''}`;
      }
      if ($('account-server-url')) $('account-server-url').textContent = auth.server_url || '—';
      if ($('account-expires-at')) $('account-expires-at').textContent = formatTime(user.expires_at);
      if ($('account-announcement')) {
        const msg = String(policy.announcement || '').trim();
        $('account-announcement').textContent = msg || '暂无控制端公告';
      }
      if ($('account-usage')) $('account-usage').textContent = formatUsageSummary(user);
      if ($('account-scope-summary')) $('account-scope-summary').textContent = formatScopeSummary(policy.scope_policy);

      const permLabels = [
        ['pentest', '渗透探测面板'],
        ['browser', '内置安全浏览器'],
        ['ssh', 'SSH 远程登录'],
        ['export', '报告与对话导出'],
        ['custom_model', '自定义模型 API'],
      ];
      const permBox = $('account-permissions-list');
      if (permBox) {
        permBox.replaceChildren();
        for (const [key, label] of permLabels) {
          const allowed = perms[key] !== false;
          const span = document.createElement('span');
          span.className = `account-perm-pill ${allowed ? 'allowed' : 'denied'}`;
          span.textContent = `${allowed ? '✓' : '✕'} ${label}`;
          permBox.append(span);
        }
      }
    }

    // Apply managed policy & feature permissions in workbench UI.
    if (isManaged) {
      const mm = policy.managed_model || {};
      const managedModelActive = Boolean(mm.enabled && mm.model);
      const modelNotice = $('managed-model-notice');
      if (modelNotice) {
        if (managedModelActive) {
          modelNotice.textContent = mm.proxy_mode !== false
            ? '当前已使用管理员托管模型代理服务（API Key 由控制端统一保管），无需手动配置。'
            : '当前已使用管理员统一配置的模型服务，无需手动设置。';
          modelNotice.hidden = false;
        } else if (perms.custom_model === false) {
          modelNotice.textContent = '管理员已限制修改本机模型接口配置。';
          modelNotice.hidden = false;
        } else {
          modelNotice.hidden = true;
        }
      }
      const customModelDisabled = perms.custom_model === false || managedModelActive;
      for (const id of ['model-url', 'model-name', 'model-name-custom', 'model-detect', 'model-key', 'settings-save', 'key-delete']) {
        const el = $(id);
        if (el) el.disabled = customModelDisabled;
      }
      for (const btn of document.querySelectorAll('#model-presets .preset-card')) {
        btn.disabled = customModelDisabled;
      }

      if (managedModelActive) {
        window.dispatchEvent(new CustomEvent('bba-managed-model-updated', {
          detail: {
            ...mm,
            resolved_base_url: String(mm.base_url || '').startsWith('/') && auth.server_url
              ? `${String(auth.server_url).replace(/\/+$/, '')}${mm.base_url}`
              : mm.base_url,
          },
        }));
      }

      const sshNav = document.querySelector('.settings-nav-item[data-section="ssh"]');
      if (sshNav) sshNav.hidden = perms.ssh === false;

      const pentestTab = document.querySelector('[data-tab="pentest"]');
      if (pentestTab) pentestTab.hidden = perms.pentest === false;

      const browserHidden = perms.browser === false;
      const browserTab = document.querySelector('[data-tab="browser"]');
      if (browserTab) browserTab.hidden = browserHidden;
      for (const selector of [
        '[data-conv-action="browser"]',
        '[data-overview-action="browser"]',
        '[data-context-action="browser"]',
      ]) {
        for (const el of document.querySelectorAll(selector)) el.hidden = browserHidden;
      }

      const exportDenied = perms.export === false;
      for (const id of ['export-conversation-btn', 'overview-export-conversation', 'open-transcripts-btn', 'overview-open-transcripts']) {
        const el = $(id);
        if (el) el.disabled = exportDenied;
      }
      for (const selector of ['[data-conv-action="export"]', '[data-conv-action="open-transcripts"]']) {
        for (const el of document.querySelectorAll(selector)) {
          el.disabled = exportDenied;
          el.hidden = exportDenied;
        }
      }
    }
  }

  async function doLogout() {
    if (!currentAuth || currentAuth.edition !== 'managed') return;
    try {
      await wb.call('auth-logout', {});
    } catch { /* main process redirects window on logout */ }
  }

  $('account-logout-btn')?.addEventListener('click', () => { void doLogout(); });

  $('account-change-pwd-form')?.addEventListener('submit', async event => {
    event.preventDefault();
    const statusEl = $('acct-pwd-status');
    const oldPwd = $('acct-old-pwd')?.value || '';
    const newPwd = $('acct-new-pwd')?.value || '';
    if (!oldPwd || newPwd.length < 6) {
      if (statusEl) statusEl.textContent = '请输入当前密码与至少 6 位新密码';
      return;
    }
    if (statusEl) statusEl.textContent = '正在更新…';
    try {
      const res = await wb.call('auth-change-password', { old_password: oldPwd, new_password: newPwd });
      if (res && res.__workbenchIpcError) throw new Error(res.message || res.code || '修改失败');
      if ($('acct-old-pwd')) $('acct-old-pwd').value = '';
      if ($('acct-new-pwd')) $('acct-new-pwd').value = '';
      if (statusEl) statusEl.textContent = '密码已更新';
    } catch (err) {
      if (statusEl) statusEl.textContent = err?.message || '修改失败';
    }
  });

  wb.onEvent(value => {
    if (value && value.type === 'auth-session-updated' && value.data) {
      applyAuthUI(value.data);
    }
  });

  async function init() {
    try {
      const info = await wb.call('app-info', {});
      if (info && !info.__workbenchIpcError) applyAppVersion(info.version);
    } catch { /* non-fatal in browser fixture mode */ }
    try {
      const auth = await wb.call('auth-status', {});
      if (auth && !auth.__workbenchIpcError) {
        applyAuthUI(auth);
      }
    } catch { /* non-fatal in browser fixture mode */ }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => { void init(); });
  } else {
    void init();
  }
})();
