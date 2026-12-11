'use strict';

(function () {
  const wb = window.workbench;
  const isElectron = Boolean(wb && typeof wb.call === 'function');
  const $ = id => document.getElementById(id);

  let adminToken = sessionStorage.getItem('bba.admin.token') || '';
  let apiBase = window.location.protocol.startsWith('http')
    ? window.location.origin
    : 'http://127.0.0.1:8900';
  let currentOverview = null;
  let cachedUsers = [];
  let activeTab = 'users';
  let logsOffset = 0;
  const LOGS_PAGE_SIZE = 50;
  let lastBatchCsv = '';
  let clearMainKeyFlag = false;
  let clearCereKeyFlag = false;
  let clearProbeTokenFlag = false;
  let autoRefreshTimer = null;

  async function ipc(action, data) {
    if (!isElectron) throw new Error('非桌面模式');
    const res = await wb.call(action, data);
    if (res && res.__workbenchIpcError) {
      throw new Error(res.message || res.code || '桌面操作失败');
    }
    return res;
  }

  if (isElectron) {
    const winBtns = $('electron-win-buttons');
    if (winBtns) winBtns.hidden = false;
    $('win-min')?.addEventListener('click', () => { void ipc('window-minimize'); });
    $('win-max')?.addEventListener('click', () => { void ipc('window-maximize'); });
    $('win-close')?.addEventListener('click', () => { void ipc('window-close'); });
    const portBox = $('electron-port-box');
    if (portBox) portBox.hidden = false;
    const remoteBtn = $('electron-remote-btn');
    if (remoteBtn) remoteBtn.hidden = false;
  } else {
    const remLabel = $('admin-remember-label');
    if (remLabel) remLabel.textContent = '记住账号';
  }

  function normalizeServerInput(raw) {
    const trimmed = String(raw || '').trim();
    if (!trimmed) return '';
    if (!trimmed.includes('://') && !/^[a-z][a-z0-9+.-]*:/i.test(trimmed)) {
      return `http://${trimmed}`.replace(/\/+$/, '');
    }
    return trimmed.replace(/\/+$/, '');
  }

  function isLoopbackUrl(urlStr) {
    try {
      const u = new URL(normalizeServerInput(urlStr));
      return u.hostname === '127.0.0.1' || u.hostname === 'localhost' || u.hostname === '::1' || u.hostname === '[::1]';
    } catch {
      return false;
    }
  }

  async function api(path, { method = 'GET', body = undefined, serverUrl = '', timeoutMs = 10000, omitToken = false } = {}) {
    const base = normalizeServerInput(serverUrl || apiBase) || apiBase;
    if (isElectron) {
      return ipc('admin-api-request', {
        server_url: base,
        path,
        method,
        body,
        token: omitToken ? '' : adminToken,
        timeout_ms: timeoutMs,
      });
    }
    const headers = { Accept: 'application/json' };
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    if (!omitToken && adminToken) headers.Authorization = `Bearer ${adminToken}`;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    let res;
    try {
      res = await fetch(`${base}${path}`, {
        method,
        headers,
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timer);
    }
    const parsed = await res.json().catch(() => ({}));
    if (!res.ok || parsed.ok === false) {
      const err = new Error(parsed.message || `请求失败 (${res.status})`);
      err.status = res.status;
      err.code = parsed.code;
      throw err;
    }
    return parsed;
  }

  function esc(str) {
    return String(str ?? '').replace(/[&<>"']/g, ch => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    })[ch]);
  }

  function fmtTime(iso) {
    if (!iso) return '—';
    try {
      const d = new Date(iso);
      return Number.isFinite(d.getTime()) ? d.toLocaleString('zh-CN', { hour12: false }) : iso;
    } catch { return iso; }
  }

  function genPassword(len = 12) {
    const chars = 'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789!@#$%';
    const arr = new Uint32Array(len);
    crypto.getRandomValues(arr);
    return Array.from(arr, n => chars[n % chars.length]).join('');
  }

  function resolvePreferredControlUrl(serverInfo) {
    if (!isElectron && window.location.protocol.startsWith('http')) {
      return serverInfo?.public_url || window.location.origin || apiBase;
    }
    if (serverInfo?.public_url && !isLoopbackUrl(serverInfo.public_url)) return serverInfo.public_url;
    if (apiBase && !isLoopbackUrl(apiBase)) return apiBase;
    if (serverInfo?.preferred_url && !isLoopbackUrl(serverInfo.preferred_url)) return serverInfo.preferred_url;
    const urls = Array.isArray(serverInfo?.urls) && serverInfo.urls.length ? serverInfo.urls : [apiBase];
    return urls.find(u => !isLoopbackUrl(u)) || serverInfo?.public_url || urls[0] || apiBase;
  }

  function showIssuedCredentials(username, password) {
    const banner = $('issued-cred-banner');
    const pre = $('issued-cred-text');
    const csvBtn = $('download-issued-csv-btn');
    if (!banner || !pre) return;
    const preferredUrl = resolvePreferredControlUrl(currentOverview?.server);
    pre.textContent = `控制端地址：${preferredUrl}\n登录账号：${username}\n登录密码：${password}`;
    lastBatchCsv = '';
    if (csvBtn) csvBtn.hidden = true;
    banner.hidden = false;
  }

  function showBatchCredentials(createdList) {
    const banner = $('issued-cred-banner');
    const pre = $('issued-cred-text');
    const csvBtn = $('download-issued-csv-btn');
    if (!banner || !pre) return;
    const preferredUrl = resolvePreferredControlUrl(currentOverview?.server);
    const lines = createdList.map(item => `${item.user.username}\t${item.password}\t${item.user.display_name}`);
    pre.textContent = `控制端地址：${preferredUrl}\n已批量创建 ${createdList.length} 个账号：\n` + lines.join('\n');
    const csvLines = ['username,password,display_name,server_url', ...createdList.map(item =>
      [item.user.username, item.password, item.user.display_name, preferredUrl]
        .map(v => `"${String(v ?? '').replace(/"/g, '""')}"`)
        .join(','),
    )];
    lastBatchCsv = csvLines.join('\n');
    if (csvBtn) csvBtn.hidden = false;
    banner.hidden = false;
  }

  $('copy-issued-cred-btn')?.addEventListener('click', async () => {
    const text = $('issued-cred-text')?.textContent || '';
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      $('copy-issued-cred-btn').textContent = '已复制';
      setTimeout(() => { $('copy-issued-cred-btn').textContent = '一键复制凭据'; }, 1500);
    } catch { /* ignore */ }
  });
  $('download-issued-csv-btn')?.addEventListener('click', () => {
    if (!lastBatchCsv) return;
    const blob = new Blob([`\ufeff${lastBatchCsv}`], { type: 'text/csv;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `bba-accounts-${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  $('close-issued-cred-btn')?.addEventListener('click', () => { $('issued-cred-banner').hidden = true; });

  function switchTab(tab) {
    activeTab = tab;
    for (const btn of document.querySelectorAll('.admin-nav-item')) {
      btn.classList.toggle('active', btn.dataset.tab === tab);
    }
    for (const panel of document.querySelectorAll('.tab-panel')) {
      panel.hidden = panel.id !== `tab-${tab}`;
    }
    if (tab === 'users') void loadUsers();
    else if (tab === 'sessions') void loadSessions();
    else if (tab === 'devices') void loadDevices();
    else if (tab === 'policy') void loadPolicy();
    else if (tab === 'team') void loadTeamTab();
    else if (tab === 'logs') void loadLogs();
  }

  for (const btn of document.querySelectorAll('.admin-nav-item')) {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  }
  $('goto-change-pwd')?.addEventListener('click', () => switchTab('settings'));

  function stopAutoRefresh() {
    if (autoRefreshTimer) {
      clearInterval(autoRefreshTimer);
      autoRefreshTimer = null;
    }
  }

  function startAutoRefresh() {
    stopAutoRefresh();
    if (!$('auto-refresh-toggle')?.checked || !adminToken) return;
    autoRefreshTimer = setInterval(() => {
      if (!adminToken) return;
      if (activeTab === 'users') void loadUsers();
      else if (activeTab === 'sessions') void loadSessions();
      else if (activeTab === 'devices') void loadDevices();
      else if (activeTab === 'team') void loadTeamTab();
      else if (activeTab === 'logs') void loadLogs();
      else void refreshOverview();
    }, 10000);
  }

  $('auto-refresh-toggle')?.addEventListener('change', () => {
    if ($('auto-refresh-toggle').checked) startAutoRefresh();
    else stopAutoRefresh();
  });

  function setAuthenticated(on) {
    $('admin-login-screen').hidden = on;
    $('admin-workspace').hidden = !on;
    $('admin-logout-btn').hidden = !on;
    if ($('auto-refresh-wrap')) $('auto-refresh-wrap').hidden = !on;
    if (on) {
      if ($('electron-remote-box')) $('electron-remote-box').hidden = true;
      startAutoRefresh();
    } else {
      stopAutoRefresh();
    }
  }

  async function refreshOverview() {
    const data = await api('/api/admin/overview');
    currentOverview = data;
    $('stat-total-users').textContent = String(data.stats.total_users);
    $('stat-enabled-users').textContent = String(data.stats.enabled_users);
    $('stat-online-clients').textContent = String(data.stats.online_clients);
    const pendingDevices = Number(data.stats.pending_devices || 0);
    if ($('stat-pending-devices')) $('stat-pending-devices').textContent = String(pendingDevices);
    if ($('stat-pending-card')) $('stat-pending-card').classList.toggle('highlight', pendingDevices > 0);
    if ($('stat-llm-today')) {
      $('stat-llm-today').textContent = `${data.stats.llm_requests_today || 0} / ${data.stats.llm_tokens_today || 0}`;
    }
    $('stat-failed-logins').textContent = String(data.stats.failed_logins);
    $('default-pwd-warning').hidden = !data.admin?.must_change_password;

    const preferred = resolvePreferredControlUrl(data.server);
    const urls = [...new Set([preferred, ...(data.server?.urls || [])].filter(Boolean))];
    $('server-endpoint-pill').textContent = `服务运行中 · ${preferred}`;
    if ($('dist-server-url') && !$('dist-server-url').value) {
      $('dist-server-url').value = preferred;
    }
    if ($('ctrl-port-input') && data.server?.port) {
      $('ctrl-port-input').value = String(data.server.port);
    }

    const box = $('sidebar-urls');
    if (box) {
      box.replaceChildren();
      for (const u of urls) {
        const chip = document.createElement('div');
        chip.className = 'url-chip';
        const code = document.createElement('code');
        code.textContent = u;
        code.title = u;
        const copyBtn = document.createElement('button');
        copyBtn.type = 'button';
        copyBtn.className = 'ghost-btn sm';
        copyBtn.textContent = '复制';
        copyBtn.addEventListener('click', () => {
          void navigator.clipboard.writeText(u);
          copyBtn.textContent = '已复制';
          setTimeout(() => { copyBtn.textContent = '复制'; }, 1200);
        });
        chip.append(code, copyBtn);
        box.append(chip);
      }
    }
  }

  function renderUsersTable() {
    const tbody = $('users-tbody');
    if (!tbody) return;
    const q = ($('users-search')?.value || '').trim().toLowerCase();
    const list = cachedUsers.filter(u => {
      if (!q) return true;
      return u.username.toLowerCase().includes(q) ||
        (u.display_name || '').toLowerCase().includes(q) ||
        (u.notes || '').toLowerCase().includes(q);
    });
    tbody.replaceChildren();
    if (!list.length) {
      const tr = document.createElement('tr');
      tr.innerHTML = '<td colspan="9" class="muted">暂无匹配的账号</td>';
      tbody.append(tr);
      return;
    }
    for (const u of list) {
      const expired = u.expires_at && Date.parse(u.expires_at) <= Date.now();
      const statusHtml = !u.enabled
        ? '<span class="pill danger">已停用</span>'
        : expired
          ? '<span class="pill warn">已过期</span>'
          : '<span class="pill ok">启用中</span>';
      const usage = u.usage || {};
      const reqLim = u.daily_request_limit > 0 ? `/${u.daily_request_limit}` : '';
      const tokLim = u.daily_token_limit > 0 ? `/${u.daily_token_limit}` : '';
      const usageText = `${usage.today_requests || 0}${reqLim} 次 · ${usage.today_tokens || 0}${tokLim} tok`;
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td><strong>${esc(u.username)}</strong>${u.must_change_password ? '<div><span class="pill warn">需改密</span></div>' : ''}</td>
        <td><div>${esc(u.display_name)}</div><div class="muted">${esc(u.notes || '')}</div></td>
        <td>${u.role === 'admin' ? '<span class="pill neutral">管理员</span>' : '客户端用户'}</td>
        <td>${statusHtml}</td>
        <td>${u.active_sessions || 0} / ${u.max_devices === 0 ? '不限' : u.max_devices}</td>
        <td>${esc(usageText)}</td>
        <td>${u.expires_at ? esc(fmtTime(u.expires_at)) : '永久有效'}</td>
        <td>${esc(fmtTime(u.last_login_at))}</td>
        <td><div class="row-actions"></div></td>
      `;
      const actions = tr.querySelector('.row-actions');
      const addBtn = (label, cls, fn) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = cls;
        b.textContent = label;
        b.addEventListener('click', fn);
        actions.append(b);
      };
      addBtn('编辑', 'ghost-btn sm', () => openEditUserForm(u));
      addBtn('重置密码', 'ghost-btn sm', () => openResetPwdModal(u));
      if (u.username !== currentOverview?.admin?.username) {
        addBtn(u.enabled ? '停用' : '启用', 'ghost-btn sm', () => void toggleUserEnabled(u));
      }
      if ((u.active_sessions || 0) > 0) {
        addBtn('踢下线', 'ghost-btn sm', () => void kickUser(u));
      }
      if (u.username !== currentOverview?.admin?.username) {
        addBtn('删除', 'danger-btn', () => void deleteUser(u));
      }
      tbody.append(tr);
    }
  }

  async function loadUsers() {
    const data = await api('/api/admin/users');
    cachedUsers = data.users || [];
    renderUsersTable();
    await refreshOverview();
  }

  $('users-search')?.addEventListener('input', renderUsersTable);
  $('refresh-users-btn')?.addEventListener('click', () => void loadUsers());

  function toLocalDatetimeInput(iso) {
    if (!iso) return '';
    const d = new Date(iso);
    if (!Number.isFinite(d.getTime())) return '';
    const pad = n => String(n).padStart(2, '0');
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  function openCreateUserForm() {
    $('user-form-title').textContent = '创建新账号';
    $('uf-id').value = '';
    $('uf-username').value = '';
    $('uf-username').disabled = false;
    $('uf-display-name').value = '';
    $('uf-password-row').hidden = false;
    $('uf-password').value = genPassword(12);
    $('uf-password').required = true;
    $('uf-role').value = 'user';
    $('uf-max-devices').value = '1';
    $('uf-daily-req').value = '0';
    $('uf-daily-tok').value = '0';
    $('uf-expires-at').value = '';
    $('uf-notes').value = '';
    $('uf-enabled').checked = true;
    $('uf-must-change-pwd').checked = false;
    $('perm-pentest').checked = true;
    $('perm-browser').checked = true;
    $('perm-ssh').checked = true;
    $('perm-export').checked = true;
    $('perm-custom-model').checked = true;
    $('uf-status').textContent = '';
    $('user-form-card').hidden = false;
  }

  function openEditUserForm(u) {
    $('user-form-title').textContent = `编辑账号 · ${u.username}`;
    $('uf-id').value = u.id;
    $('uf-username').value = u.username;
    $('uf-username').disabled = true;
    $('uf-display-name').value = u.display_name || '';
    $('uf-password-row').hidden = true;
    $('uf-password').value = '';
    $('uf-password').required = false;
    $('uf-role').value = u.role || 'user';
    $('uf-max-devices').value = String(u.max_devices ?? 1);
    $('uf-daily-req').value = String(u.daily_request_limit ?? 0);
    $('uf-daily-tok').value = String(u.daily_token_limit ?? 0);
    $('uf-expires-at').value = toLocalDatetimeInput(u.expires_at);
    $('uf-notes').value = u.notes || '';
    $('uf-enabled').checked = Boolean(u.enabled);
    $('uf-must-change-pwd').checked = Boolean(u.must_change_password);
    const p = u.permissions || {};
    $('perm-pentest').checked = p.pentest !== false;
    $('perm-browser').checked = p.browser !== false;
    $('perm-ssh').checked = p.ssh !== false;
    $('perm-export').checked = p.export !== false;
    $('perm-custom-model').checked = p.custom_model !== false;
    $('uf-status').textContent = '';
    $('user-form-card').hidden = false;
  }

  $('open-create-user-btn')?.addEventListener('click', openCreateUserForm);
  $('cancel-user-form-btn')?.addEventListener('click', () => { $('user-form-card').hidden = true; });
  $('uf-gen-pwd')?.addEventListener('click', () => { $('uf-password').value = genPassword(12); });

  $('user-form')?.addEventListener('submit', async event => {
    event.preventDefault();
    const id = $('uf-id').value.trim();
    const statusEl = $('uf-status');
    statusEl.textContent = '正在保存…';
    const rawExp = $('uf-expires-at').value;
    const payload = {
      username: $('uf-username').value.trim(),
      display_name: $('uf-display-name').value.trim(),
      role: $('uf-role').value,
      max_devices: Number($('uf-max-devices').value || 1),
      daily_request_limit: Number($('uf-daily-req').value || 0),
      daily_token_limit: Number($('uf-daily-tok').value || 0),
      expires_at: rawExp ? new Date(rawExp).toISOString() : null,
      enabled: $('uf-enabled').checked,
      must_change_password: $('uf-must-change-pwd').checked,
      notes: $('uf-notes').value.trim(),
      permissions: {
        pentest: $('perm-pentest').checked,
        browser: $('perm-browser').checked,
        ssh: $('perm-ssh').checked,
        export: $('perm-export').checked,
        custom_model: $('perm-custom-model').checked,
      },
    };
    try {
      if (id) {
        await api(`/api/admin/users/${encodeURIComponent(id)}`, { method: 'PUT', body: payload });
      } else {
        payload.password = $('uf-password').value;
        await api('/api/admin/users', { method: 'POST', body: payload });
        showIssuedCredentials(payload.username, payload.password);
      }
      $('user-form-card').hidden = true;
      await loadUsers();
    } catch (err) {
      statusEl.textContent = err.message || '保存失败';
    }
  });

  // Batch create modal
  $('open-batch-user-btn')?.addEventListener('click', () => {
    $('bu-status').textContent = '';
    $('batch-user-modal').hidden = false;
  });
  $('bu-cancel')?.addEventListener('click', () => { $('batch-user-modal').hidden = true; });
  $('bu-file')?.addEventListener('change', async event => {
    const file = event.target?.files?.[0];
    if (!file) return;
    $('bu-lines').value = await file.text();
  });
  $('bu-form')?.addEventListener('submit', async event => {
    event.preventDefault();
    const raw = $('bu-lines').value || '';
    const mustChange = $('bu-must-change').checked;
    const lines = raw.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
    const items = [];
    for (const line of lines) {
      if (/^username[,;\t]/i.test(line)) continue;
      const parts = line.split(/[,\t]/).map(s => s.trim());
      if (!parts[0]) continue;
      items.push({
        username: parts[0],
        display_name: parts[1] || parts[0],
        password: parts[2] || '',
        max_devices: parts[3] !== undefined && parts[3] !== '' ? Number(parts[3]) : 1,
        notes: parts[4] || '',
        must_change_password: mustChange,
      });
    }
    if (!items.length) {
      $('bu-status').textContent = '请先输入至少一行有效账号';
      return;
    }
    $('bu-status').textContent = `正在创建 ${items.length} 个账号…`;
    try {
      const res = await api('/api/admin/users/batch', { method: 'POST', body: { users: items } });
      if (res.created?.length) showBatchCredentials(res.created);
      if (res.errors?.length) {
        $('bu-status').textContent = `成功 ${res.created?.length || 0} 个，失败 ${res.errors.length} 个：${res.errors[0].username} (${res.errors[0].message})`;
      } else {
        $('batch-user-modal').hidden = true;
      }
      await loadUsers();
    } catch (err) {
      $('bu-status').textContent = err.message || '批量创建失败';
    }
  });

  async function toggleUserEnabled(u) {
    await api(`/api/admin/users/${encodeURIComponent(u.id)}`, {
      method: 'PUT',
      body: { enabled: !u.enabled },
    });
    await loadUsers();
  }

  async function kickUser(u) {
    await api(`/api/admin/users/${encodeURIComponent(u.id)}/kick`, { method: 'POST', body: {} });
    await loadUsers();
  }

  async function deleteUser(u) {
    if (!window.confirm(`确认删除账号「${u.username}」？删除后该账号所有在线终端将立即下线。`)) return;
    await api(`/api/admin/users/${encodeURIComponent(u.id)}`, { method: 'DELETE' });
    await loadUsers();
  }

  function openResetPwdModal(u) {
    $('rp-user-id').value = u.id;
    $('rp-username').textContent = u.username;
    $('rp-password').value = genPassword(12);
    $('rp-kick').checked = true;
    $('rp-must-change').checked = false;
    $('rp-status').textContent = '';
    $('reset-pwd-modal').hidden = false;
  }
  $('rp-cancel')?.addEventListener('click', () => { $('reset-pwd-modal').hidden = true; });
  $('rp-gen')?.addEventListener('click', () => { $('rp-password').value = genPassword(12); });
  $('rp-form')?.addEventListener('submit', async event => {
    event.preventDefault();
    const id = $('rp-user-id').value;
    const username = $('rp-username').textContent;
    const password = $('rp-password').value;
    try {
      await api(`/api/admin/users/${encodeURIComponent(id)}/reset-password`, {
        method: 'POST',
        body: {
          password,
          kickSessions: $('rp-kick').checked,
          mustChangePassword: $('rp-must-change').checked,
        },
      });
      $('reset-pwd-modal').hidden = true;
      showIssuedCredentials(username, password);
      await loadUsers();
    } catch (err) {
      $('rp-status').textContent = err.message || '重置失败';
    }
  });

  async function loadSessions() {
    const data = await api('/api/admin/sessions');
    const tbody = $('sessions-tbody');
    tbody.replaceChildren();
    const sessions = data.sessions || [];
    if (!sessions.length) {
      const tr = document.createElement('tr');
      tr.innerHTML = '<td colspan="7" class="muted">当前没有在线会话</td>';
      tbody.append(tr);
      await refreshOverview();
      return;
    }
    for (const s of sessions) {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td><strong>${esc(s.username)}</strong><div class="muted">${esc(s.display_name || '')}</div></td>
        <td>${s.scope === 'admin' ? '<span class="pill neutral">控制端</span>' : '<span class="pill ok">管理版客户端</span>'}</td>
        <td>${esc(s.device_name || s.device_id)}</td>
        <td>${esc(s.ip || '—')}</td>
        <td>${esc(fmtTime(s.created_at))}</td>
        <td>${esc(fmtTime(s.last_heartbeat_at))}</td>
        <td></td>
      `;
      const isSelfAdmin = s.scope === 'admin' && s.username === currentOverview?.admin?.username;
      if (isSelfAdmin) {
        const tag = document.createElement('span');
        tag.className = 'muted';
        tag.textContent = '当前会话';
        tr.lastElementChild.append(tag);
      } else {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'danger-btn';
        btn.textContent = '强制下线';
        btn.addEventListener('click', async () => {
          await api(`/api/admin/sessions/${encodeURIComponent(s.token_id)}`, { method: 'DELETE' });
          await loadSessions();
        });
        tr.lastElementChild.append(btn);
      }
      tbody.append(tr);
    }
    await refreshOverview();
  }
  $('refresh-sessions-btn')?.addEventListener('click', () => void loadSessions());

  async function loadDevices() {
    const status = encodeURIComponent($('devices-status-filter')?.value || '');
    const data = await api(`/api/admin/devices?status=${status}`);
    const tbody = $('devices-tbody');
    tbody.replaceChildren();
    const devices = data.devices || [];
    if (!devices.length) {
      const tr = document.createElement('tr');
      tr.innerHTML = '<td colspan="7" class="muted">暂无已登记终端设备</td>';
      tbody.append(tr);
      await refreshOverview();
      return;
    }
    for (const d of devices) {
      const statusHtml = d.status === 'pending'
        ? '<span class="pill warn">待审批</span>'
        : d.status === 'revoked'
          ? '<span class="pill danger">已拉黑</span>'
          : '<span class="pill ok">已批准</span>';
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td><strong>${esc(d.username)}</strong></td>
        <td><div>${esc(d.device_name)}</div><div class="muted"><code>${esc(d.device_id)}</code></div></td>
        <td><code>${esc(d.machine_fingerprint || '—')}</code></td>
        <td>${statusHtml}</td>
        <td><div>${esc(d.ip || '—')}</div><div class="muted">${esc(d.app_version || '')}</div></td>
        <td>${esc(fmtTime(d.last_seen_at))}</td>
        <td><div class="row-actions"></div></td>
      `;
      const actions = tr.querySelector('.row-actions');
      const addBtn = (label, cls, fn) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = cls;
        b.textContent = label;
        b.addEventListener('click', fn);
        actions.append(b);
      };
      if (d.status !== 'approved') {
        addBtn('批准准入', 'ghost-btn sm', async () => {
          await api(`/api/admin/devices/${encodeURIComponent(d.device_key)}/approve`, { method: 'POST', body: {} });
          await loadDevices();
        });
      }
      if (d.status !== 'revoked') {
        addBtn('拉黑并下线', 'danger-btn', async () => {
          await api(`/api/admin/devices/${encodeURIComponent(d.device_key)}/revoke`, { method: 'POST', body: {} });
          await loadDevices();
        });
      }
      addBtn('解绑删除', 'ghost-btn sm', async () => {
        await api(`/api/admin/devices/${encodeURIComponent(d.device_key)}`, { method: 'DELETE' });
        await loadDevices();
      });
      tbody.append(tr);
    }
    await refreshOverview();
  }
  $('refresh-devices-btn')?.addEventListener('click', () => void loadDevices());
  $('devices-status-filter')?.addEventListener('change', () => void loadDevices());

  async function loadPolicy() {
    const data = await api('/api/admin/policy');
    const p = data.policy || {};
    clearMainKeyFlag = false;
    clearCereKeyFlag = false;
    clearProbeTokenFlag = false;
    $('pol-announcement').value = p.announcement || '';
    $('pol-heartbeat').value = String(p.heartbeat_interval_sec || 60);
    $('pol-require-online').checked = p.require_online_heartbeat !== false;
    if ($('pol-require-device-approval')) $('pol-require-device-approval').checked = Boolean(p.require_device_approval);
    if ($('pol-min-version')) $('pol-min-version').value = p.min_client_version || '';
    if ($('pol-upgrade-url')) $('pol-upgrade-url').value = p.upgrade_url || '';
    const sp = p.scope_policy || {};
    if ($('pol-scope-allow')) $('pol-scope-allow').value = (sp.allowlist || []).join('\n');
    if ($('pol-scope-deny')) $('pol-scope-deny').value = (sp.denylist || []).join('\n');

    const mm = p.managed_model || {};
    $('pol-mm-enabled').checked = Boolean(mm.enabled);
    if ($('pol-mm-proxy')) $('pol-mm-proxy').checked = mm.proxy_mode !== false;
    $('pol-mm-url').value = mm.base_url || '';
    $('pol-mm-model').value = mm.model || '';
    $('pol-mm-key').value = '';
    $('pol-mm-key-hint').textContent = mm.has_api_key ? `已保存密钥：${mm.api_key_masked}` : '尚未配置全局密钥';
    $('pol-mm-cere-url').value = mm.cerebellum_base_url || '';
    $('pol-mm-cere-model').value = mm.cerebellum_model || '';
    if ($('pol-mm-cere-key')) $('pol-mm-cere-key').value = '';
    if ($('pol-mm-cere-key-hint')) {
      $('pol-mm-cere-key-hint').textContent = mm.has_cerebellum_api_key
        ? `已保存复核密钥：${mm.cerebellum_api_key_masked}`
        : '未单独配置（默认复用主模型密钥）';
    }
    const pn = p.probe_node || {};
    if ($('pol-pn-enabled')) $('pol-pn-enabled').checked = Boolean(pn.enabled);
    if ($('pol-pn-default-url')) $('pol-pn-default-url').value = pn.default_url || '';
    if ($('pol-pn-default-token')) $('pol-pn-default-token').value = '';
    if ($('pol-pn-token-hint')) {
      $('pol-pn-token-hint').textContent = pn.has_default_token
        ? `已保存探针令牌：${pn.default_token_masked}`
        : '尚未配置全局探针令牌';
    }
    if ($('pol-pn-oob-domain')) $('pol-pn-oob-domain').value = pn.shared_oob_domain || '';
    if ($('pol-pn-allow-oob')) $('pol-pn-allow-oob').checked = Boolean(pn.allow_oob);
    if ($('pol-pn-allow-override')) $('pol-pn-allow-override').checked = pn.allow_client_override !== false;
    if ($('pol-pn-nodes')) {
      const nodeLines = (Array.isArray(pn.nodes) ? pn.nodes : []).map(n =>
        [n.url || '', n.name || '', Array.isArray(n.tags) ? n.tags.join(',') : '', n.priority ?? 10].join(' | ')
      );
      $('pol-pn-nodes').value = nodeLines.join('\n');
    }
    if ($('pol-test-result')) $('pol-test-result').hidden = true;
  }

  $('pol-mm-clear-key')?.addEventListener('click', () => {
    clearMainKeyFlag = true;
    $('pol-mm-key').value = '';
    $('pol-mm-key-hint').textContent = '已标记清除，点击保存后生效';
  });
  $('pol-mm-clear-cere-key')?.addEventListener('click', () => {
    clearCereKeyFlag = true;
    if ($('pol-mm-cere-key')) $('pol-mm-cere-key').value = '';
    if ($('pol-mm-cere-key-hint')) $('pol-mm-cere-key-hint').textContent = '已标记清除，点击保存后生效';
  });
  $('pol-pn-clear-token')?.addEventListener('click', () => {
    clearProbeTokenFlag = true;
    if ($('pol-pn-default-token')) $('pol-pn-default-token').value = '';
    if ($('pol-pn-token-hint')) $('pol-pn-token-hint').textContent = '已标记清除，点击保存后生效';
  });

  function parseProbeNodesTextarea() {
    const raw = String($('pol-pn-nodes')?.value || '');
    const out = [];
    for (const line of raw.split(/\r?\n/)) {
      const t = line.trim();
      if (!t || t.startsWith('#')) continue;
      const parts = t.split('|').map(s => s.trim());
      if (!parts[0]) continue;
      out.push({
        url: parts[0],
        name: parts[1] || parts[0],
        tags: parts[2] || '',
        priority: parts[3] ? Number(parts[3]) : (out.length + 1) * 10,
        enabled: true,
      });
    }
    return out;
  }

  $('pol-test-probe-btn')?.addEventListener('click', async () => {
    const box = $('pol-test-result');
    if (!box) return;
    box.className = 'test-result-box';
    box.textContent = '正在测试外置 Docker 探针节点连通性…';
    box.hidden = false;
    try {
      const nodes = parseProbeNodesTextarea();
      const targetUrl = $('pol-pn-default-url')?.value.trim() || (nodes[0] && nodes[0].url) || '';
      const res = await api('/api/admin/policy/test-probe', {
        method: 'POST',
        timeoutMs: 10000,
        body: {
          probe_url: targetUrl,
          probe_token: $('pol-pn-default-token')?.value.trim() || undefined,
        },
      });
      const eng = res.engines
        ? `httpx=${res.engines.httpx?.version || res.engines.httpx?.installed || 'ok'}, nuclei=${res.engines.nuclei?.yaml_count ?? res.engines.nuclei?.version ?? 'ok'}, trivy=${res.engines.trivy?.version || 'ok'}`
        : '';
      box.className = `test-result-box ${res.ok ? 'ok' : 'err'}`;
      box.textContent = res.ok
        ? `✓ 探针连通 (${res.latency_ms}ms) · ${res.probe_url}${eng ? ` · ${eng}` : ''}`
        : `✕ 探针连接失败：${res.error || '未知错误'}`;
    } catch (err) {
      box.className = 'test-result-box err';
      box.textContent = `测试失败：${err.message || '请求出错'}`;
    }
  });

  $('pol-test-model-btn')?.addEventListener('click', async () => {
    const box = $('pol-test-result');
    if (!box) return;
    box.className = 'test-result-box';
    box.textContent = '正在测试模型服务连通性…';
    box.hidden = false;
    try {
      const res = await api('/api/admin/policy/test-model', {
        method: 'POST',
        timeoutMs: 12000,
        body: {
          base_url: $('pol-mm-url').value.trim(),
          model: $('pol-mm-model').value.trim(),
          api_key: $('pol-mm-key').value.trim() || undefined,
          clear_api_key: clearMainKeyFlag,
          cerebellum_base_url: $('pol-mm-cere-url').value.trim(),
          cerebellum_model: $('pol-mm-cere-model').value.trim(),
          cerebellum_api_key: $('pol-mm-cere-key')?.value.trim() || undefined,
          clear_cerebellum_api_key: clearCereKeyFlag,
        },
      });
      const lines = [];
      const m = res.main || {};
      lines.push(m.ok
        ? `✓ 主模型连通 (${m.latency_ms}ms) · 发现 ${m.models?.length || 0} 个模型${m.model_matched === false ? '（警告：未在返回列表中找到所填模型名）' : ''}`
        : `✕ 主模型连接失败：${m.error || '未知错误'}`);
      const c = res.cerebellum || {};
      if (c.configured) {
        lines.push(c.ok
          ? `✓ 复核模型连通 (${c.latency_ms}ms) · 发现 ${c.models?.length || 0} 个模型`
          : `✕ 复核模型连接失败：${c.error || '未知错误'}`);
      }
      box.className = `test-result-box ${res.ok ? 'ok' : 'err'}`;
      box.textContent = lines.join('\n');
    } catch (err) {
      box.className = 'test-result-box err';
      box.textContent = `测试失败：${err.message || '请求出错'}`;
    }
  });

  $('policy-form')?.addEventListener('submit', async event => {
    event.preventDefault();
    const statusEl = $('pol-status');
    statusEl.textContent = '正在保存…';
    try {
      await api('/api/admin/policy', {
        method: 'PUT',
        body: {
          announcement: $('pol-announcement').value.trim(),
          heartbeat_interval_sec: Number($('pol-heartbeat').value || 60),
          require_online_heartbeat: $('pol-require-online').checked,
          require_device_approval: Boolean($('pol-require-device-approval')?.checked),
          min_client_version: $('pol-min-version')?.value.trim() || '',
          upgrade_url: $('pol-upgrade-url')?.value.trim() || '',
          scope_policy: {
            allowlist: $('pol-scope-allow')?.value || '',
            denylist: $('pol-scope-deny')?.value || '',
          },
          managed_model: {
            enabled: $('pol-mm-enabled').checked,
            proxy_mode: Boolean($('pol-mm-proxy')?.checked),
            base_url: $('pol-mm-url').value.trim(),
            model: $('pol-mm-model').value.trim(),
            api_key: $('pol-mm-key').value.trim() || undefined,
            clear_api_key: clearMainKeyFlag,
            cerebellum_base_url: $('pol-mm-cere-url').value.trim(),
            cerebellum_model: $('pol-mm-cere-model').value.trim(),
            cerebellum_api_key: $('pol-mm-cere-key')?.value.trim() || undefined,
            clear_cerebellum_api_key: clearCereKeyFlag,
          },
          probe_node: {
            enabled: Boolean($('pol-pn-enabled')?.checked),
            default_url: $('pol-pn-default-url')?.value.trim() || '',
            default_token: $('pol-pn-default-token')?.value.trim() || undefined,
            clear_default_token: clearProbeTokenFlag,
            shared_oob_domain: $('pol-pn-oob-domain')?.value.trim() || '',
            allow_oob: Boolean($('pol-pn-allow-oob')?.checked),
            allow_client_override: $('pol-pn-allow-override')?.checked !== false,
            nodes: parseProbeNodesTextarea(),
          },
        },
      });
      statusEl.textContent = '策略已保存并生效';
      await loadPolicy();
    } catch (err) {
      statusEl.textContent = err.message || '保存失败';
    }
  });

  function categoryBadge(cat) {
    if (cat === 'activity') return '<span class="pill ok">客户端操作</span>';
    if (cat === 'auth') return '<span class="pill neutral">认证安全</span>';
    return '<span class="pill warn">管理操作</span>';
  }

  async function loadLogs() {
    const q = encodeURIComponent($('logs-search')?.value.trim() || '');
    const ev = encodeURIComponent($('logs-event-filter')?.value || '');
    const cat = encodeURIComponent($('logs-category-filter')?.value || '');
    const data = await api(`/api/admin/logs?category=${cat}&event=${ev}&q=${q}&offset=${logsOffset}&limit=${LOGS_PAGE_SIZE}`);
    const tbody = $('logs-tbody');
    tbody.replaceChildren();
    const logs = data.logs || [];
    const total = Number(data.total ?? logs.length);
    if ($('logs-page-info')) {
      const page = Math.floor(logsOffset / LOGS_PAGE_SIZE) + 1;
      const totalPages = Math.max(1, Math.ceil(total / LOGS_PAGE_SIZE));
      $('logs-page-info').textContent = `第 ${page} / ${totalPages} 页 · 共 ${total} 条`;
    }
    if ($('logs-prev-btn')) $('logs-prev-btn').disabled = logsOffset <= 0;
    if ($('logs-next-btn')) $('logs-next-btn').disabled = logsOffset + logs.length >= total;

    if (!logs.length) {
      const tr = document.createElement('tr');
      tr.innerHTML = '<td colspan="7" class="muted">暂无匹配的审计日志</td>';
      tbody.append(tr);
      return;
    }
    for (const l of logs) {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td>${esc(fmtTime(l.time))}</td>
        <td>${categoryBadge(l.category)}</td>
        <td><code>${esc(l.event)}</code></td>
        <td>${esc(l.actor || l.username)}</td>
        <td>${esc(l.ip || '—')}</td>
        <td>${esc(l.device || '—')}</td>
        <td>${esc(l.detail || '')}</td>
      `;
      tbody.append(tr);
    }
  }
  $('refresh-logs-btn')?.addEventListener('click', () => void loadLogs());
  $('logs-category-filter')?.addEventListener('change', () => { logsOffset = 0; void loadLogs(); });
  $('logs-event-filter')?.addEventListener('change', () => { logsOffset = 0; void loadLogs(); });
  $('logs-search')?.addEventListener('input', () => { logsOffset = 0; void loadLogs(); });
  $('logs-prev-btn')?.addEventListener('click', () => {
    logsOffset = Math.max(0, logsOffset - LOGS_PAGE_SIZE);
    void loadLogs();
  });
  $('logs-next-btn')?.addEventListener('click', () => {
    logsOffset += LOGS_PAGE_SIZE;
    void loadLogs();
  });

  $('export-logs-btn')?.addEventListener('click', async () => {
    const data = await api('/api/admin/logs?limit=500');
    const blob = new Blob([JSON.stringify(data.logs || [], null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `bba-audit-logs-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });

  $('export-logs-csv-btn')?.addEventListener('click', async () => {
    const data = await api('/api/admin/logs?limit=500');
    const rows = data.logs || [];
    const lines = ['time,category,event,actor,username,ip,device,detail', ...rows.map(r =>
      [r.time, r.category || '', r.event, r.actor, r.username, r.ip, r.device, r.detail]
        .map(v => `"${String(v ?? '').replace(/"/g, '""')}"`)
        .join(','),
    )];
    const blob = new Blob([`\ufeff${lines.join('\n')}`], { type: 'text/csv;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `bba-audit-logs-${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });

  $('admin-pwd-form')?.addEventListener('submit', async event => {
    event.preventDefault();
    const statusEl = $('ap-status');
    const oldPwd = $('ap-old').value;
    const newPwd = $('ap-new').value;
    const confirmPwd = $('ap-confirm').value;
    if (newPwd !== confirmPwd) {
      statusEl.textContent = '两次输入的新密码不一致';
      return;
    }
    try {
      await api('/api/admin/change-password', {
        method: 'POST',
        body: { old_password: oldPwd, new_password: newPwd },
      });
      $('ap-old').value = '';
      $('ap-new').value = '';
      $('ap-confirm').value = '';
      statusEl.textContent = '管理员密码已更新';
      await refreshOverview();
    } catch (err) {
      statusEl.textContent = err.message || '修改失败';
    }
  });

  $('ctrl-port-save')?.addEventListener('click', async () => {
    if (!isElectron) return;
    const statusEl = $('ctrl-port-status');
    statusEl.textContent = '正在重启监听…';
    try {
      const port = Number($('ctrl-port-input').value || 8900);
      const info = await ipc('admin-server-restart', { port });
      const urls = Array.isArray(info?.urls) ? info.urls : [];
      apiBase = info?.preferredUrl || urls.find(u => !isLoopbackUrl(u)) || `http://127.0.0.1:${info.port}`;
      if ($('electron-remote-url')) $('electron-remote-url').value = apiBase;
      await ipc('admin-login-prefs-save', {
        serverUrl: apiBase,
        remember: Boolean($('admin-remember')?.checked),
      }).catch(() => {});
      statusEl.textContent = `已开放局域网监听：${apiBase}`;
      await refreshOverview();
    } catch (err) {
      statusEl.textContent = err.message || '重启监听失败';
    }
  });

  $('export-client-config-btn')?.addEventListener('click', async () => {
    const payload = {
      controlServerUrl: ($('dist-server-url')?.value || apiBase).trim().replace(/\/+$/, ''),
      lockServerUrl: Boolean($('dist-lock-url')?.checked),
    };
    if (isElectron) {
      try {
        const res = await ipc('admin-export-client-config', payload);
        $('dist-status').textContent = res?.canceled ? '已取消导出' : `已保存：${res.file_path}`;
      } catch (err) {
        $('dist-status').textContent = err.message || '导出失败';
      }
      return;
    }
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'managed-client-config.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    $('dist-status').textContent = '已下载 managed-client-config.json';
  });

  $('export-backup-btn')?.addEventListener('click', async () => {
    $('backup-status').textContent = '正在生成备份…';
    try {
      const res = await api('/api/admin/backup');
      const blob = new Blob([JSON.stringify(res.backup, null, 2)], { type: 'application/json' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `bba-control-backup-${new Date().toISOString().slice(0, 10)}.json`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      $('backup-status').textContent = '全量备份已下载';
    } catch (err) {
      $('backup-status').textContent = err.message || '备份失败';
    }
  });

  $('restore-backup-btn')?.addEventListener('click', async () => {
    const file = $('restore-backup-file')?.files?.[0];
    if (!file) {
      $('restore-status').textContent = '请先选择备份 JSON 文件';
      return;
    }
    if (!window.confirm('确认从备份文件覆盖当前所有账号、设备、策略与日志数据？操作前会自动保存当前快照。')) return;
    $('restore-status').textContent = '正在恢复…';
    try {
      const parsed = JSON.parse(await file.text());
      const res = await api('/api/admin/restore', { method: 'POST', body: parsed });
      $('restore-status').textContent = `恢复成功（共 ${res.users_count} 个账号）`;
      await loadUsers();
    } catch (err) {
      $('restore-status').textContent = err.message || '恢复失败';
    }
  });

  function setRemoteStatus(text, kind = '') {
    const el = $('electron-remote-status');
    if (!el) return;
    el.textContent = text || '';
    el.classList.remove('ok', 'err');
    if (kind === 'ok') el.classList.add('ok');
    else if (kind === 'err') el.classList.add('err');
  }

  async function pingRemoteServer(urlToTest, { timeoutMs = 4000 } = {}) {
    const target = normalizeServerInput(urlToTest || ($('electron-remote-url')?.value || apiBase));
    if (!target) {
      setRemoteStatus('请填写控制端地址', 'err');
      return false;
    }
    setRemoteStatus(`正在测试连接 ${target}…`);
    try {
      const health = await api('/api/health', { method: 'GET', serverUrl: target, timeoutMs, omitToken: true });
      if (health?.ok) {
        apiBase = target;
        if ($('electron-remote-url')) $('electron-remote-url').value = target;
        setRemoteStatus(`连接正常 · ${target}`, 'ok');
        $('server-endpoint-pill').textContent = `已连接 · ${target}`;
        return true;
      }
      throw new Error('控制端服务无响应');
    } catch (err) {
      setRemoteStatus(err?.message || '连接控制端失败', 'err');
      return false;
    }
  }

  $('electron-remote-btn')?.addEventListener('click', () => {
    const box = $('electron-remote-box');
    if (!box) return;
    box.hidden = !box.hidden;
    if (!box.hidden && $('electron-remote-url')) {
      $('electron-remote-url').value = apiBase;
      $('electron-remote-url').focus();
    }
  });
  $('electron-remote-ping')?.addEventListener('click', () => {
    void pingRemoteServer($('electron-remote-url')?.value);
  });

  async function restoreAdminLoginPrefs() {
    if (isElectron) {
      try {
        const prefs = await ipc('admin-login-prefs-load', {});
        if (prefs?.serverUrl) apiBase = prefs.serverUrl;
        if ($('electron-remote-url') && prefs?.serverUrl) $('electron-remote-url').value = prefs.serverUrl;
        if ($('admin-remember')) $('admin-remember').checked = prefs?.remember !== false;
        if ($('admin-username') && prefs?.username) $('admin-username').value = prefs.username;
        if ($('admin-password')) $('admin-password').value = prefs?.password || '';
        return prefs;
      } catch { /* fall through */ }
    }
    try {
      const raw = JSON.parse(localStorage.getItem('bba.admin.login.v1') || 'null');
      if (raw && typeof raw === 'object') {
        if ($('admin-remember')) $('admin-remember').checked = raw.remember !== false;
        if ($('admin-username') && raw.remember !== false && raw.username) {
          $('admin-username').value = raw.username;
        }
      }
    } catch { /* ignore */ }
    return null;
  }

  $('admin-toggle-password')?.addEventListener('click', () => {
    const input = $('admin-password');
    const btn = $('admin-toggle-password');
    if (!input || !btn) return;
    const shown = input.type === 'password';
    input.type = shown ? 'text' : 'password';
    const openIco = btn.querySelector('.eye-open');
    const offIco = btn.querySelector('.eye-off');
    if (openIco) openIco.hidden = shown;
    if (offIco) offIco.hidden = !shown;
    btn.setAttribute('aria-pressed', String(shown));
    btn.setAttribute('aria-label', shown ? '隐藏密码' : '显示密码');
  });

  $('admin-login-form')?.addEventListener('submit', async event => {
    event.preventDefault();
    const errBox = $('admin-login-error');
    errBox.hidden = true;
    if (isElectron && $('electron-remote-box') && !$('electron-remote-box').hidden) {
      const typed = normalizeServerInput($('electron-remote-url')?.value);
      if (typed) apiBase = typed;
    }
    const username = $('admin-username').value.trim();
    const password = $('admin-password').value;
    const remember = Boolean($('admin-remember')?.checked);
    try {
      const data = await api('/api/auth/login', {
        method: 'POST',
        serverUrl: apiBase,
        omitToken: true,
        body: {
          username,
          password,
          device_name: isElectron ? 'Control-End-Desktop' : 'Control-End-Browser',
          scope: 'admin',
        },
      });
      if (isElectron) {
        await ipc('admin-login-prefs-save', {
          serverUrl: apiBase,
          remember,
          username: remember ? username : '',
          password: remember ? password : '',
        }).catch(() => {});
      } else {
        try {
          localStorage.setItem('bba.admin.login.v1', JSON.stringify({
            remember,
            username: remember ? username : '',
          }));
        } catch { /* ignore */ }
      }
      adminToken = data.token;
      sessionStorage.setItem('bba.admin.token', adminToken);
      if (!remember) $('admin-password').value = '';
      setAuthenticated(true);
      await loadUsers();
    } catch (err) {
      errBox.textContent = err.message || '登录失败';
      errBox.hidden = false;
    }
  });

  $('admin-logout-btn')?.addEventListener('click', async () => {
    try { await api('/api/auth/logout', { method: 'POST', body: {} }); } catch {}
    adminToken = '';
    sessionStorage.removeItem('bba.admin.token');
    await restoreAdminLoginPrefs();
    setAuthenticated(false);
  });

  async function init() {
    const prefs = await restoreAdminLoginPrefs();
    if (isElectron) {
      try {
        const info = await ipc('admin-server-status', {});
        const urls = Array.isArray(info?.urls) ? info.urls : [apiBase];
        const preferred = info?.preferredUrl || urls.find(u => !isLoopbackUrl(u)) || urls[0] || `http://127.0.0.1:${info?.port || 8900}`;
        if (!prefs?.serverUrl) {
          apiBase = preferred;
        }
        if ($('electron-remote-url')) $('electron-remote-url').value = apiBase;
        if (info?.portInUse) {
          $('server-endpoint-pill').textContent = `连接已有控制端 · ${apiBase}`;
          if ($('electron-remote-box')) $('electron-remote-box').hidden = false;
          setRemoteStatus('本机默认端口已被占用，将连接上述地址；如非本机服务请修改后测试', '');
        } else if (info?.running) {
          $('server-endpoint-pill').textContent = `服务就绪 · ${preferred}`;
        } else {
          $('server-endpoint-pill').textContent = `远程控制端 · ${apiBase}`;
          if ($('electron-remote-box')) $('electron-remote-box').hidden = false;
        }
      } catch (err) {
        $('server-endpoint-pill').textContent = `控制端初始化异常：${err.message}`;
      }
    } else {
      $('server-endpoint-pill').textContent = `Web 控制端 · ${apiBase}`;
    }

    if (adminToken) {
      try {
        setAuthenticated(true);
        await loadUsers();
        document.body.dataset.adminReady = '1';
        return;
      } catch {
        adminToken = '';
        sessionStorage.removeItem('bba.admin.token');
      }
    }
    setAuthenticated(false);
    document.body.dataset.adminReady = '1';
  }

  // --- Tab: 集群任务、知识库与 RJ_Model 数据飞轮 ----------------------------------
  async function loadTeamTasks() {
    const tbody = $('team-tasks-tbody');
    if (!tbody) return;
    const data = await api('/api/admin/tasks');
    const tasks = data.tasks || [];
    tbody.replaceChildren();
    if (!tasks.length) {
      const tr = document.createElement('tr');
      tr.innerHTML = '<td colspan="7" class="muted">暂无集群审计任务</td>';
      tbody.append(tr);
      return;
    }
    for (const t of tasks) {
      const tr = document.createElement('tr');
      const stCls = t.status === 'completed' ? 'ok' : (t.status === 'cancelled' || t.status === 'failed' ? 'danger' : 'warn');
      tr.innerHTML = `
        <td><code>${esc(t.id)}</code></td>
        <td>${esc(t.title)}</td>
        <td class="mono">${esc(t.target_url)}</td>
        <td><span class="pill ${stCls}">${esc(t.status)}</span></td>
        <td>${esc(t.assigned_to || '全员')} / ${esc(t.claimed_by || '—')}</td>
        <td>实证 ${Number(t.confirmed_count || 0)} / 线索 ${Number(t.findings_count || 0)}</td>
        <td><div class="row-actions"></div></td>
      `;
      const actions = tr.querySelector('.row-actions');
      if (t.status === 'queued' || t.status === 'in_progress') {
        const cb = document.createElement('button');
        cb.type = 'button';
        cb.className = 'ghost-btn sm';
        cb.textContent = '取消';
        cb.addEventListener('click', async () => {
          await api(`/api/admin/tasks/${encodeURIComponent(t.id)}/cancel`, { method: 'POST', body: {} });
          await loadTeamTasks();
        });
        actions.append(cb);
      }
      const db = document.createElement('button');
      db.type = 'button';
      db.className = 'danger-btn';
      db.textContent = '删除';
      db.addEventListener('click', async () => {
        await api(`/api/admin/tasks/${encodeURIComponent(t.id)}`, { method: 'DELETE' });
        await loadTeamTasks();
      });
      actions.append(db);
      tbody.append(tr);
    }
  }

  async function loadTeamSuppressions() {
    const tbody = $('team-suppressions-tbody');
    if (!tbody) return;
    const data = await api('/api/admin/suppressions');
    const items = data.suppressions || [];
    tbody.replaceChildren();
    if (!items.length) {
      const tr = document.createElement('tr');
      tr.innerHTML = '<td colspan="3" class="muted">暂无误报抑制规则</td>';
      tbody.append(tr);
      return;
    }
    for (const s of items) {
      const tr = document.createElement('tr');
      const conds = [s.cwe, s.file_glob, s.title_contains, s.sink_contains].filter(Boolean).join(' · ') || '自定义';
      tr.innerHTML = `
        <td><strong>${esc(s.name)}</strong><div class="muted">${esc(s.reason || '')}</div></td>
        <td><code>${esc(conds)}</code></td>
        <td><div class="row-actions"></div></td>
      `;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'danger-btn';
      btn.textContent = '删除';
      btn.addEventListener('click', async () => {
        await api(`/api/admin/suppressions/${encodeURIComponent(s.id)}`, { method: 'DELETE' });
        await loadTeamSuppressions();
      });
      tr.querySelector('.row-actions').append(btn);
      tbody.append(tr);
    }
  }

  async function loadTeamKnowledge() {
    const tbody = $('team-knowledge-tbody');
    if (!tbody) return;
    const data = await api('/api/admin/knowledge');
    const items = data.knowledge || [];
    tbody.replaceChildren();
    if (!items.length) {
      const tr = document.createElement('tr');
      tr.innerHTML = '<td colspan="4" class="muted">暂无团队漏洞知识条目</td>';
      tbody.append(tr);
      return;
    }
    for (const k of items) {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td><strong>${esc(k.title)}</strong><div class="muted">${esc(k.pattern || '')}</div></td>
        <td>${esc(k.component || '—')} ${k.cve ? `<code>${esc(k.cve)}</code>` : ''}</td>
        <td>${esc(k.verify_hint || '—')}</td>
        <td><div class="row-actions"></div></td>
      `;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'danger-btn';
      btn.textContent = '删除';
      btn.addEventListener('click', async () => {
        await api(`/api/admin/knowledge/${encodeURIComponent(k.id)}`, { method: 'DELETE' });
        await loadTeamKnowledge();
      });
      tr.querySelector('.row-actions').append(btn);
      tbody.append(tr);
    }
  }

  async function loadTeamFlywheel() {
    const summaryEl = $('fw-stats-summary');
    const tbody = $('team-flywheel-tbody');
    if (!tbody) return;
    const verdict = encodeURIComponent($('fw-verdict-filter')?.value || '');
    const data = await api(`/api/admin/flywheel?verdict=${verdict}&limit=60`);
    const v = data.by_verdict || {};
    if (summaryEl) {
      summaryEl.textContent = `总样本 ${data.total || 0} 条 · 实证 TP=${v.tp || 0} · 硬负样本 FP=${v.fp || 0} · 漏报 FN=${v.fn || 0}`;
    }
    const samples = data.samples || [];
    tbody.replaceChildren();
    if (!samples.length) {
      const tr = document.createElement('tr');
      tr.innerHTML = '<td colspan="6" class="muted">暂无回流飞轮样本</td>';
      tbody.append(tr);
      return;
    }
    for (const s of samples) {
      const sf = s.static_finding || {};
      const tr = document.createElement('tr');
      const vCls = s.verdict === 'tp' ? 'ok' : (s.verdict === 'fp' ? 'warn' : 'danger');
      tr.innerHTML = `
        <td><code>${esc(s.id)}</code></td>
        <td><span class="pill ${vCls}">${esc(String(s.verdict || '').toUpperCase())}</span></td>
        <td>${esc(s.language || 'unknown')}</td>
        <td>${esc(sf.title || '—')}<div class="muted">${esc(sf.file || '')}${sf.line ? `:${sf.line}` : ''}</div></td>
        <td>${esc(s.review_note || (s.dynamic_result && s.dynamic_result.evidence) || '—')}</td>
        <td>${esc(s.submitted_by || s.source || '—')}</td>
      `;
      tbody.append(tr);
    }
  }

  async function loadTeamTab() {
    await Promise.all([
      loadTeamTasks(),
      loadTeamSuppressions(),
      loadTeamKnowledge(),
      loadTeamFlywheel(),
    ]);
  }

  $('refresh-team-btn')?.addEventListener('click', () => void loadTeamTab());
  $('fw-verdict-filter')?.addEventListener('change', () => void loadTeamFlywheel());

  $('team-task-form')?.addEventListener('submit', async (event) => {
    event.preventDefault();
    await api('/api/admin/tasks', {
      method: 'POST',
      body: {
        title: $('task-title').value.trim(),
        target_url: $('task-target-url').value.trim(),
        assigned_to: $('task-assigned-to')?.value.trim() || '',
        authorization_reference: $('task-auth-ref')?.value.trim() || '',
        probe_tag: $('task-probe-tag')?.value.trim() || '',
      },
    });
    $('task-title').value = '';
    $('task-target-url').value = '';
    await loadTeamTasks();
  });

  $('team-sup-form')?.addEventListener('submit', async (event) => {
    event.preventDefault();
    await api('/api/admin/suppressions', {
      method: 'POST',
      body: {
        name: $('sup-name').value.trim(),
        cwe: $('sup-cwe')?.value.trim() || '',
        file_glob: $('sup-file-glob')?.value.trim() || '',
        title_contains: $('sup-title-contains')?.value.trim() || '',
        sink_contains: $('sup-sink-contains')?.value.trim() || '',
        reason: $('sup-reason')?.value.trim() || $('sup-name').value.trim(),
      },
    });
    $('sup-name').value = '';
    if ($('sup-reason')) $('sup-reason').value = '';
    await loadTeamSuppressions();
  });

  $('team-kb-form')?.addEventListener('submit', async (event) => {
    event.preventDefault();
    await api('/api/admin/knowledge', {
      method: 'POST',
      body: {
        title: $('kb-title').value.trim(),
        cve: $('kb-cve')?.value.trim() || '',
        component: $('kb-component')?.value.trim() || '',
        pattern: $('kb-pattern')?.value.trim() || '',
        verify_hint: $('kb-verify-hint')?.value.trim() || '',
      },
    });
    $('kb-title').value = '';
    if ($('kb-pattern')) $('kb-pattern').value = '';
    if ($('kb-verify-hint')) $('kb-verify-hint').value = '';
    await loadTeamKnowledge();
  });

  async function downloadFlywheelExport(format) {
    const res = await fetch(`${apiBase}/api/admin/flywheel/export?format=${encodeURIComponent(format)}&download=1`, {
      headers: { Authorization: `Bearer ${adminToken}` },
    });
    if (!res.ok) throw new Error(`导出失败 HTTP ${res.status}`);
    const blob = await res.blob();
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `rj_model_flywheel_${format}.jsonl`;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  $('fw-export-sft-btn')?.addEventListener('click', () => void downloadFlywheelExport('sft'));
  $('fw-export-dpo-btn')?.addEventListener('click', () => void downloadFlywheelExport('dpo'));

  void init();
})();
