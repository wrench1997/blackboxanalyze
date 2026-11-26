'use strict';
/**
 * Settings UI controller for:
 *   - MCP Servers
 *   - Customizations Token Budget & Skills
 *   - Reverse Engineering Plugins
 *   - SSH Remote Login
 */
(function () {
  const invoke = (method, params = {}) => window.__TAURI__.core.invoke('dsh_request', { method, params });
  const $ = id => document.getElementById(id);

  let summary = null;
  let skillsScopeFilter = 'all';
  let skillsQuery = '';
  let sshQuery = '';
  let consoleTargetAlias = '';

  function esc(str) {
    return String(str ?? '').replace(/[&<>"']/g, ch => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    })[ch]);
  }

  function makeToggle(checked, ariaLabel, onChange) {
    const label = document.createElement('label');
    label.className = 'ext-switch';
    label.title = ariaLabel;
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = Boolean(checked);
    input.setAttribute('aria-label', ariaLabel);
    input.addEventListener('change', () => onChange(input.checked, input));
    const track = document.createElement('span');
    track.className = 'ext-switch-track';
    label.append(input, track);
    return label;
  }

  function updateNavCounts() {
    if (!summary) return;
    const setBadge = (id, count) => {
      const node = $(id);
      if (!node) return;
      node.textContent = String(count);
      node.hidden = count <= 0;
    };
    setBadge('nav-count-mcp', (summary.mcpServers || []).filter(s => s.enabled !== false).length);
    setBadge('nav-count-skills', (summary.skills || []).filter(s => s.enabled !== false).length);
    setBadge('nav-count-re', (summary.rePlugins || []).filter(p => p.enabled !== false).length);
    const sshTotal = (summary.ssh?.configHosts?.length || 0) + (summary.ssh?.customHosts?.length || 0);
    setBadge('nav-count-ssh', sshTotal);
  }

  async function refreshAll() {
    try {
      summary = await invoke('customizations-summary', {});
      updateNavCounts();
      renderBudget();
      renderMcpList();
      renderSkillsList();
      renderRePluginsList();
      renderSshSection();
      renderCustomPrompt();
    } catch (error) {
      console.error('[extensions-settings] load failed:', error);
    }
  }

  /* ==================== Customizations Token Budget ==================== */
  function renderBudget() {
    const b = summary?.budget;
    if (!b) return;
    const textEl = $('custom-budget-text');
    if (textEl) {
      textEl.textContent = `${b.used.toLocaleString()} / ${b.limit.toLocaleString()} tokens (${b.percent}%)`;
    }
    const segSkills = $('budget-seg-skills');
    const segMcp = $('budget-seg-mcp');
    const segRe = $('budget-seg-re');
    const byKey = Object.fromEntries((b.breakdown || []).map(item => [item.key, item]));
    const pct = key => Math.min(100, Number(byKey[key]?.percent || 0));
    if (segSkills) segSkills.style.width = `${pct('skills')}%`;
    if (segMcp) segMcp.style.width = `${pct('mcp')}%`;
    if (segRe) segRe.style.width = `${pct('rePlugins')}%`;

    const legend = $('custom-budget-legend');
    if (legend) {
      legend.replaceChildren();
      for (const item of (b.breakdown || [])) {
        if (item.tokens <= 0 && item.key !== 'skills') continue;
        const span = document.createElement('span');
        span.className = 'budget-legend-item';
        span.innerHTML = `<i class="budget-dot budget-dot-${esc(item.key)}"></i>${esc(item.label)} (${item.tokens.toLocaleString()} tokens) ${item.percent}%`;
        legend.append(span);
      }
    }

    const breakdownEl = $('custom-budget-breakdown');
    if (breakdownEl) {
      breakdownEl.replaceChildren();
      for (const item of (b.breakdown || [])) {
        const row = document.createElement('div');
        row.className = 'budget-breakdown-row';
        row.innerHTML = `<span><i class="budget-dot budget-dot-${esc(item.key)}"></i><strong>${esc(item.label)}</strong> · ${item.count} 项已启用</span><span>${item.tokens.toLocaleString()} tokens (${item.percent}%)</span>`;
        breakdownEl.append(row);
      }
    }
  }

  $('custom-budget-toggle')?.addEventListener('click', () => {
    const box = $('custom-budget-breakdown');
    const btn = $('custom-budget-toggle');
    if (!box || !btn) return;
    box.hidden = !box.hidden;
    btn.textContent = box.hidden ? '查看明细' : '收起明细';
  });

  /* ==================== MCP Servers ==================== */
  const mcpForm = $('mcp-form');
  const mcpTransport = $('mcp-transport');
  const mcpStdioFields = $('mcp-stdio-fields');
  const mcpHttpFields = $('mcp-http-fields');

  function syncMcpTransportFields() {
    const isStdio = !mcpTransport || mcpTransport.value === 'stdio';
    if (mcpStdioFields) mcpStdioFields.hidden = !isStdio;
    if (mcpHttpFields) mcpHttpFields.hidden = isStdio;
  }
  mcpTransport?.addEventListener('change', syncMcpTransportFields);

  function openMcpForm(server = null) {
    if (!mcpForm) return;
    mcpForm.hidden = false;
    $('mcp-edit-id').value = server?.id || '';
    $('mcp-name').value = server?.name || '';
    $('mcp-transport').value = server?.transport || 'stdio';
    $('mcp-command').value = server?.command || '';
    $('mcp-args').value = Array.isArray(server?.args) ? server.args.join(' ') : '';
    $('mcp-url').value = server?.url || '';
    $('mcp-desc').value = server?.description || '';
    $('mcp-form-status').textContent = '';
    syncMcpTransportFields();
    $('mcp-name').focus();
  }

  $('mcp-add-toggle')?.addEventListener('click', () => {
    if (mcpForm && !mcpForm.hidden && !$('mcp-edit-id').value) mcpForm.hidden = true;
    else openMcpForm(null);
  });
  $('mcp-form-cancel')?.addEventListener('click', () => { if (mcpForm) mcpForm.hidden = true; });
  $('mcp-refresh')?.addEventListener('click', () => void refreshAll());

  mcpForm?.addEventListener('submit', async event => {
    event.preventDefault();
    const status = $('mcp-form-status');
    status.textContent = '正在保存…';
    try {
      await invoke('mcp-save', {
        id: $('mcp-edit-id').value || undefined,
        name: $('mcp-name').value.trim(),
        transport: $('mcp-transport').value,
        command: $('mcp-command').value.trim(),
        args: $('mcp-args').value.trim(),
        url: $('mcp-url').value.trim(),
        description: $('mcp-desc').value.trim(),
        enabled: true,
      });
      mcpForm.hidden = true;
      await refreshAll();
    } catch (error) {
      status.textContent = `保存失败：${String(error?.message || error).slice(0, 120)}`;
    }
  });

  function renderMcpList() {
    const list = $('mcp-list');
    const hint = $('mcp-export-hint');
    if (!list) return;
    const servers = summary?.mcpServers || [];
    if (hint && summary?.exportedMcpFile) {
      hint.textContent = `已自动同步启用清单至：${summary.exportedMcpFile}`;
    }
    list.replaceChildren();
    if (!servers.length) {
      const empty = document.createElement('div');
      empty.className = 'settings-card ext-empty-card';
      empty.innerHTML = '<strong>尚未配置 MCP 服务</strong><p class="muted">点击右上角「＋ 添加 MCP」接入文件系统、数据库、浏览器或 IDA/Ghidra MCP 服务。</p>';
      list.append(empty);
      return;
    }
    for (const srv of servers) {
      const card = document.createElement('div');
      card.className = 'settings-card ext-item-card' + (srv.enabled === false ? ' is-disabled' : '');
      const targetText = srv.transport === 'stdio'
        ? `${srv.command} ${(srv.args || []).join(' ')}`.trim()
        : srv.url;

      const head = document.createElement('div');
      head.className = 'ext-item-head';

      const info = document.createElement('div');
      info.className = 'ext-item-info';
      info.innerHTML = `
        <div class="ext-item-title-row">
          <strong>${esc(srv.name)}</strong>
          <span class="ext-badge ext-badge-transport">${esc(srv.transport)}</span>
          <span class="ext-token-tag">~${srv.tokens || 60} tokens</span>
        </div>
        <p class="ext-item-sub"><code>${esc(targetText)}</code></p>
        ${srv.description ? `<p class="ext-item-desc">${esc(srv.description)}</p>` : ''}
      `;

      const controls = document.createElement('div');
      controls.className = 'ext-item-controls';
      const testStatus = document.createElement('span');
      testStatus.className = 'ext-inline-status';

      const testBtn = document.createElement('button');
      testBtn.type = 'button';
      testBtn.className = 'ghost-button ext-btn-sm';
      testBtn.textContent = '测试';
      testBtn.addEventListener('click', async () => {
        testBtn.disabled = true;
        testStatus.textContent = '检测中…';
        testStatus.dataset.tone = 'busy';
        try {
          const res = await invoke('mcp-test', { id: srv.id });
          if (res?.ok) {
            const label = res.serverName ? `${res.serverName} (${res.latencyMs || 0}ms)` : `已连通 (${res.latencyMs || 0}ms)`;
            testStatus.textContent = label;
            testStatus.dataset.tone = 'ok';
          } else {
            testStatus.textContent = res?.error || '连接失败';
            testStatus.dataset.tone = 'error';
          }
        } catch (err) {
          testStatus.textContent = String(err?.message || err).slice(0, 80);
          testStatus.dataset.tone = 'error';
        } finally {
          testBtn.disabled = false;
        }
      });

      const editBtn = document.createElement('button');
      editBtn.type = 'button';
      editBtn.className = 'ghost-button ext-btn-sm';
      editBtn.textContent = '编辑';
      editBtn.addEventListener('click', () => openMcpForm(srv));

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'text-danger-button ext-btn-sm';
      delBtn.textContent = '删除';
      delBtn.addEventListener('click', async () => {
        await invoke('mcp-delete', { id: srv.id });
        await refreshAll();
      });

      const toggle = makeToggle(srv.enabled !== false, `启用 ${srv.name}`, async checked => {
        await invoke('mcp-toggle', { id: srv.id, enabled: checked });
        await refreshAll();
      });

      controls.append(testStatus, testBtn, editBtn, delBtn, toggle);
      head.append(info, controls);
      card.append(head);
      list.append(card);
    }
  }

  /* ==================== Skills ==================== */
  const skillForm = $('skill-form');
  $('skill-add-toggle')?.addEventListener('click', () => {
    if (!skillForm) return;
    skillForm.hidden = !skillForm.hidden;
    if (!skillForm.hidden) {
      $('skill-name').value = '';
      $('skill-desc').value = '';
      $('skill-content').value = '';
      $('skill-form-status').textContent = '';
      $('skill-name').focus();
    }
  });
  $('skill-form-cancel')?.addEventListener('click', () => { if (skillForm) skillForm.hidden = true; });
  $('skills-refresh')?.addEventListener('click', () => void refreshAll());
  $('skill-viewer-close')?.addEventListener('click', () => { const v = $('skill-viewer'); if (v) v.hidden = true; });

  $('skills-search')?.addEventListener('input', event => {
    skillsQuery = event.target.value.trim().toLowerCase();
    renderSkillsList();
  });

  $('skills-scope-filter')?.addEventListener('click', event => {
    const btn = event.target.closest('button[data-scope]');
    if (!btn) return;
    skillsScopeFilter = btn.dataset.scope || 'all';
    for (const node of $('skills-scope-filter').querySelectorAll('button[data-scope]')) {
      node.setAttribute('aria-pressed', String(node === btn));
    }
    renderSkillsList();
  });

  skillForm?.addEventListener('submit', async event => {
    event.preventDefault();
    const status = $('skill-form-status');
    status.textContent = '正在保存…';
    try {
      await invoke('skill-save', {
        name: $('skill-name').value.trim(),
        description: $('skill-desc').value.trim(),
        content: $('skill-content').value,
      });
      skillForm.hidden = true;
      await refreshAll();
    } catch (error) {
      status.textContent = `保存失败：${String(error?.message || error).slice(0, 120)}`;
    }
  });

  function renderSkillsList() {
    const list = $('skills-list');
    const countPill = $('skills-count-pill');
    if (!list) return;
    const all = summary?.skills || [];
    if (countPill) countPill.textContent = String(all.length);
    const filtered = all.filter(s => {
      if (skillsScopeFilter !== 'all' && s.scope !== skillsScopeFilter) return false;
      if (skillsQuery && !`${s.name} ${s.description}`.toLowerCase().includes(skillsQuery)) return false;
      return true;
    });
    list.replaceChildren();
    if (!filtered.length) {
      const empty = document.createElement('div');
      empty.className = 'settings-card ext-empty-card';
      empty.innerHTML = '<strong>没有匹配的 Skill</strong><p class="muted">可以点击「＋ 新建 Skill」创建自定义调查技能，或放宽筛选条件。</p>';
      list.append(empty);
      return;
    }

    const groupCard = document.createElement('div');
    groupCard.className = 'settings-card skills-group-card';
    for (const skill of filtered) {
      const row = document.createElement('div');
      row.className = 'skill-row' + (skill.enabled === false ? ' is-disabled' : '');

      const info = document.createElement('div');
      info.className = 'skill-row-info';
      const scopeClass = skill.scope === 'Builtin'
        ? 'scope-builtin'
        : skill.scope === 'Global'
          ? 'scope-global'
          : skill.scope === 'Workspace'
            ? 'scope-workspace'
            : 'scope-custom';
      const scopeLabel = skill.scope === 'Builtin' ? '内置渗透' : skill.scope;
      info.innerHTML = `
        <div class="ext-item-title-row">
          <strong>${esc(skill.name)}</strong>
          <span class="ext-badge ${scopeClass}">${esc(scopeLabel)}</span>
          <span class="ext-token-tag">${skill.tokens} tokens</span>
        </div>
        <p class="ext-item-desc">${esc(skill.description)}</p>
      `;

      const actions = document.createElement('div');
      actions.className = 'ext-item-controls';

      const viewBtn = document.createElement('button');
      viewBtn.type = 'button';
      viewBtn.className = 'icon-button';
      viewBtn.title = '查看 SKILL.md 内容';
      viewBtn.setAttribute('aria-label', `查看 ${skill.name}`);
      viewBtn.innerHTML = '<svg class="ico" viewBox="0 0 16 16" aria-hidden="true"><rect x="3.5" y="2.2" width="9" height="11.6" rx="1.2"/><path d="M5.6 5.5h4.8M5.6 8h4.8M5.6 10.5h3.2"/></svg>';
      viewBtn.addEventListener('click', async () => {
        try {
          const detail = await invoke('skill-read', { id: skill.id });
          const viewer = $('skill-viewer');
          if (!viewer) return;
          $('skill-viewer-title').textContent = detail.name || skill.name;
          $('skill-viewer-path').textContent = detail.filePath || '';
          $('skill-viewer-body').textContent = detail.content || '';
          viewer.hidden = false;
          viewer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        } catch (err) {
          console.error('[skills] read failed:', err);
        }
      });

      actions.append(viewBtn);
      if (skill.editable) {
        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'text-danger-button ext-btn-sm';
        delBtn.textContent = '删除';
        delBtn.addEventListener('click', async () => {
          await invoke('skill-delete', { id: skill.id });
          await refreshAll();
        });
        actions.append(delBtn);
      }

      const toggle = makeToggle(skill.enabled !== false, `启用 ${skill.name}`, async checked => {
        await invoke('skill-toggle', { id: skill.id, enabled: checked });
        await refreshAll();
      });
      actions.append(toggle);

      row.append(info, actions);
      groupCard.append(row);
    }
    list.append(groupCard);
  }

  /* ==================== Reverse Engineering Plugins ==================== */
  const reForm = $('re-form');
  function openReForm(plugin = null) {
    if (!reForm) return;
    reForm.hidden = false;
    $('re-edit-id').value = plugin?.id || '';
    $('re-name').value = plugin?.name || '';
    $('re-name').disabled = Boolean(plugin?.builtin);
    $('re-category').value = plugin?.category || '反编译';
    $('re-category').disabled = Boolean(plugin?.builtin);
    $('re-endpoint').value = plugin?.endpoint || '';
    $('re-command').value = plugin?.command || '';
    $('re-desc').value = plugin?.description || '';
    $('re-form-status').textContent = '';
    ($('re-name').disabled ? $('re-endpoint') : $('re-name')).focus();
  }

  $('re-add-toggle')?.addEventListener('click', () => {
    if (reForm && !reForm.hidden && !$('re-edit-id').value) reForm.hidden = true;
    else openReForm(null);
  });
  $('re-form-cancel')?.addEventListener('click', () => { if (reForm) reForm.hidden = true; });

  $('re-detect-all')?.addEventListener('click', async event => {
    const btn = event.currentTarget;
    btn.disabled = true;
    const oldText = btn.textContent;
    btn.textContent = '正在检测…';
    try {
      await invoke('re-plugin-detect', {});
      await refreshAll();
    } finally {
      btn.disabled = false;
      btn.textContent = oldText;
    }
  });

  reForm?.addEventListener('submit', async event => {
    event.preventDefault();
    const status = $('re-form-status');
    status.textContent = '正在保存…';
    try {
      await invoke('re-plugin-save', {
        id: $('re-edit-id').value || undefined,
        name: $('re-name').value.trim(),
        category: $('re-category').value,
        endpoint: $('re-endpoint').value.trim(),
        command: $('re-command').value.trim(),
        description: $('re-desc').value.trim(),
        enabled: true,
      });
      reForm.hidden = true;
      await refreshAll();
    } catch (error) {
      status.textContent = `保存失败：${String(error?.message || error).slice(0, 120)}`;
    }
  });

  function statusBadgeForPlugin(lastStatus) {
    if (!lastStatus) return { label: '未检测', tone: 'idle' };
    if (lastStatus.state === 'ready') return { label: '已就绪', tone: 'ok' };
    if (lastStatus.state === 'installed') return { label: '本机已安装', tone: 'warn' };
    if (lastStatus.state === 'unreachable') return { label: '服务未启动', tone: 'error' };
    return { label: '未检测到', tone: 'idle' };
  }

  function renderRePluginsList() {
    const list = $('re-plugins-list');
    if (!list) return;
    const plugins = summary?.rePlugins || [];
    list.replaceChildren();
    for (const plugin of plugins) {
      const card = document.createElement('div');
      card.className = 'settings-card ext-item-card' + (plugin.enabled ? '' : ' is-disabled');
      const badge = statusBadgeForPlugin(plugin.lastStatus);
      const targetStr = plugin.endpoint || plugin.command || '未配置路径或端点';
      const caps = (plugin.capabilities || []).map(c => `<span class="re-cap-pill">${esc(c)}</span>`).join('');

      const head = document.createElement('div');
      head.className = 'ext-item-head';

      const info = document.createElement('div');
      info.className = 'ext-item-info';
      info.innerHTML = `
        <div class="ext-item-title-row">
          <strong>${esc(plugin.name)}</strong>
          <span class="ext-badge ext-badge-re">${esc(plugin.category)}</span>
          <span class="ext-status-pill" data-tone="${badge.tone}">${badge.label}</span>
        </div>
        <p class="ext-item-desc">${esc(plugin.description)}</p>
        <p class="ext-item-sub"><code>${esc(targetStr)}</code>${plugin.lastStatus?.detail ? ` · <span class="muted">${esc(plugin.lastStatus.detail)}</span>` : ''}</p>
        ${caps ? `<div class="re-cap-row">${caps}</div>` : ''}
      `;

      const controls = document.createElement('div');
      controls.className = 'ext-item-controls';

      const detectBtn = document.createElement('button');
      detectBtn.type = 'button';
      detectBtn.className = 'ghost-button ext-btn-sm';
      detectBtn.textContent = '检测';
      detectBtn.addEventListener('click', async () => {
        detectBtn.disabled = true;
        detectBtn.textContent = '检测中…';
        try {
          await invoke('re-plugin-detect', { id: plugin.id });
          await refreshAll();
        } finally {
          detectBtn.disabled = false;
        }
      });

      const cfgBtn = document.createElement('button');
      cfgBtn.type = 'button';
      cfgBtn.className = 'ghost-button ext-btn-sm';
      cfgBtn.textContent = '配置';
      cfgBtn.addEventListener('click', () => openReForm(plugin));

      controls.append(detectBtn, cfgBtn);

      if (plugin.endpoint) {
        const syncMcpBtn = document.createElement('button');
        syncMcpBtn.type = 'button';
        syncMcpBtn.className = 'ghost-button ext-btn-sm';
        syncMcpBtn.textContent = '同步 MCP';
        syncMcpBtn.title = '将该逆向桥接端点注册到 MCP 服务列表';
        syncMcpBtn.addEventListener('click', async () => {
          syncMcpBtn.disabled = true;
          try {
            await invoke('mcp-save', {
              name: plugin.id,
              transport: 'streamable-http',
              url: plugin.endpoint,
              description: `${plugin.name} · ${plugin.description}`,
              enabled: true,
              source: 're-plugin',
            });
            syncMcpBtn.textContent = '已同步';
            await refreshAll();
          } finally {
            setTimeout(() => { syncMcpBtn.disabled = false; syncMcpBtn.textContent = '同步 MCP'; }, 1200);
          }
        });
        controls.append(syncMcpBtn);
      }

      if (!plugin.builtin) {
        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'text-danger-button ext-btn-sm';
        delBtn.textContent = '删除';
        delBtn.addEventListener('click', async () => {
          await invoke('re-plugin-delete', { id: plugin.id });
          await refreshAll();
        });
        controls.append(delBtn);
      }

      const toggle = makeToggle(plugin.enabled, `启用 ${plugin.name}`, async checked => {
        await invoke('re-plugin-toggle', { id: plugin.id, enabled: checked });
        await refreshAll();
      });
      controls.append(toggle);

      head.append(info, controls);
      card.append(head);
      list.append(card);
    }
  }

  /* ==================== SSH Remote Login ==================== */
  const sshForm = $('ssh-form');
  function openSshForm(host = null) {
    if (!sshForm) return;
    sshForm.hidden = false;
    $('ssh-edit-id').value = host?.id || '';
    $('ssh-alias').value = host?.alias || '';
    $('ssh-hostname').value = host?.hostName || '';
    $('ssh-user').value = host?.user || 'root';
    $('ssh-port').value = String(host?.port || 22);
    $('ssh-workdir').value = host?.remoteDir || '';
    $('ssh-identity').value = host?.identityFile || '';
    $('ssh-proxyjump').value = host?.proxyJump || '';
    $('ssh-append-config').checked = false;
    $('ssh-form-status').textContent = '';
    $('ssh-alias').focus();
  }

  $('ssh-add-toggle')?.addEventListener('click', () => {
    if (sshForm && !sshForm.hidden && !$('ssh-edit-id').value) sshForm.hidden = true;
    else openSshForm(null);
  });
  $('ssh-form-cancel')?.addEventListener('click', () => { if (sshForm) sshForm.hidden = true; });
  $('ssh-refresh')?.addEventListener('click', () => void refreshAll());
  $('ssh-search')?.addEventListener('input', event => {
    sshQuery = event.target.value.trim().toLowerCase();
    renderSshSection();
  });

  $('ssh-switch-local')?.addEventListener('click', async () => {
    const activeEnv = await invoke('ssh-env-select', { mode: 'local' });
    window.dispatchEvent(new CustomEvent('bba-ssh-env-changed', { detail: activeEnv }));
    await refreshAll();
  });

  $('ssh-form-test')?.addEventListener('click', async event => {
    const btn = event.currentTarget;
    const status = $('ssh-form-status');
    btn.disabled = true;
    status.textContent = '正在测试 SSH 连接…';
    try {
      const res = await invoke('ssh-test', {
        alias: $('ssh-alias').value.trim() || $('ssh-hostname').value.trim(),
        hostName: $('ssh-hostname').value.trim(),
        user: $('ssh-user').value.trim(),
        port: $('ssh-port').value.trim(),
        identityFile: $('ssh-identity').value.trim(),
        proxyJump: $('ssh-proxyjump').value.trim(),
      });
      status.textContent = res.ok
        ? `连接成功 (${res.latencyMs}ms) · ${res.remoteOs || 'OK'}`
        : `连接失败：${res.error || '请检查私钥或网络'}`;
    } catch (err) {
      status.textContent = `测试失败：${String(err?.message || err).slice(0, 120)}`;
    } finally {
      btn.disabled = false;
    }
  });

  sshForm?.addEventListener('submit', async event => {
    event.preventDefault();
    const status = $('ssh-form-status');
    status.textContent = '正在保存…';
    try {
      await invoke('ssh-host-save', {
        id: $('ssh-edit-id').value || undefined,
        alias: $('ssh-alias').value.trim(),
        hostName: $('ssh-hostname').value.trim(),
        user: $('ssh-user').value.trim(),
        port: $('ssh-port').value.trim(),
        remoteDir: $('ssh-workdir').value.trim(),
        identityFile: $('ssh-identity').value.trim(),
        proxyJump: $('ssh-proxyjump').value.trim(),
        appendToSshConfig: $('ssh-append-config').checked,
      });
      sshForm.hidden = true;
      await refreshAll();
      window.dispatchEvent(new CustomEvent('bba-ssh-hosts-updated'));
    } catch (error) {
      status.textContent = `保存失败：${String(error?.message || error).slice(0, 120)}`;
    }
  });

  $('ssh-console-close')?.addEventListener('click', () => {
    const box = $('ssh-console-card');
    if (box) box.hidden = true;
  });

  $('ssh-console-run')?.addEventListener('click', async event => {
    if (!consoleTargetAlias) return;
    const btn = event.currentTarget;
    const out = $('ssh-console-output');
    const cmd = $('ssh-console-cmd')?.value.trim();
    if (!cmd) return;
    btn.disabled = true;
    out.hidden = false;
    out.textContent = `正在在 ${consoleTargetAlias} 上执行…`;
    try {
      const res = await invoke('ssh-exec', { alias: consoleTargetAlias, command: cmd });
      const parts = [];
      if (res.stdout) parts.push(res.stdout);
      if (res.stderr) parts.push(`[stderr]\n${res.stderr}`);
      if (!parts.length) parts.push(res.ok ? '(无输出)' : `(退出码 ${res.code})`);
      out.textContent = `$ ssh ${consoleTargetAlias} "${cmd}" (${res.latencyMs || 0}ms)\n\n${parts.join('\n')}`;
    } catch (err) {
      out.textContent = `执行失败：${String(err?.message || err)}`;
    } finally {
      btn.disabled = false;
    }
  });

  function renderSshSection() {
    const ssh = summary?.ssh;
    if (!ssh) return;
    const active = ssh.activeEnv || { mode: 'local' };
    const dot = $('ssh-active-dot');
    const title = $('ssh-active-title');
    const sub = $('ssh-active-sub');
    const switchLocal = $('ssh-switch-local');
    if (active.mode === 'ssh' && active.alias) {
      if (dot) dot.dataset.state = 'ssh';
      if (title) title.textContent = `当前执行环境：SSH · ${active.alias}`;
      if (sub) {
        const target = `${active.user ? active.user + '@' : ''}${active.hostName || active.alias}:${active.port || 22}`;
        sub.textContent = `已指向远程主机 ${target}${active.remoteDir ? ` · 目录 ${active.remoteDir}` : ''}。`;
      }
      if (switchLocal) switchLocal.hidden = false;
    } else {
      if (dot) dot.dataset.state = 'local';
      if (title) title.textContent = '当前执行环境：此电脑（本机）';
      if (sub) sub.textContent = '所有命令与调查工具在当前 Windows 主机运行。';
      if (switchLocal) switchLocal.hidden = true;
    }

    const configHint = $('ssh-config-path-hint');
    if (configHint && ssh.configPath) {
      configHint.textContent = `SSH Config 来源：${ssh.configPath}（已解析 ${ssh.configHosts?.length || 0} 台主机，自定义 ${ssh.customHosts?.length || 0} 台）`;
    }

    const allHosts = [
      ...(ssh.configHosts || []),
      ...(ssh.customHosts || []),
    ];
    const countPill = $('ssh-count-pill');
    if (countPill) countPill.textContent = String(allHosts.length);

    const filtered = allHosts.filter(h => {
      if (!sshQuery) return true;
      return `${h.alias} ${h.hostName} ${h.user}`.toLowerCase().includes(sshQuery);
    });

    const list = $('ssh-hosts-list');
    if (!list) return;
    list.replaceChildren();
    if (!filtered.length) {
      const empty = document.createElement('div');
      empty.className = 'settings-card ext-empty-card';
      empty.innerHTML = '<strong>未找到匹配的 SSH 主机</strong><p class="muted">可以点击右上角「＋ 添加 SSH 主机」，或在 ~/.ssh/config 中配置主机。</p>';
      list.append(empty);
      return;
    }

    for (const host of filtered) {
      const isCurrent = active.mode === 'ssh' && active.alias === host.alias;
      const card = document.createElement('div');
      card.className = 'settings-card ext-item-card' + (isCurrent ? ' is-active-ssh' : '');

      const endpoint = `${host.user ? host.user + '@' : ''}${host.hostName}${host.port && host.port !== 22 ? ':' + host.port : ''}`;
      const statusHtml = host.lastStatus
        ? `<span class="ext-status-pill" data-tone="${host.lastStatus.ok ? 'ok' : 'error'}">${host.lastStatus.ok ? `在线 ${host.lastStatus.latencyMs}ms` : '连接失败'}</span>`
        : '';

      const head = document.createElement('div');
      head.className = 'ext-item-head';

      const info = document.createElement('div');
      info.className = 'ext-item-info';
      info.innerHTML = `
        <div class="ext-item-title-row">
          <strong>${esc(host.alias)}</strong>
          <span class="ext-badge ${host.source === 'ssh-config' ? 'scope-global' : 'scope-custom'}">${host.source === 'ssh-config' ? 'SSH Config' : '自定义'}</span>
          ${isCurrent ? '<span class="ext-badge scope-active">当前环境</span>' : ''}
          ${statusHtml}
        </div>
        <p class="ext-item-sub"><code>${esc(endpoint)}</code>${host.identityFile ? ` · 密钥 <code>${esc(host.identityFile)}</code>` : ''}</p>
        ${host.lastStatus?.remoteOs ? `<p class="ext-item-desc">${esc(host.lastStatus.remoteOs)}${host.lastStatus.remotePwd ? ` · ${esc(host.lastStatus.remotePwd)}` : ''}</p>` : ''}
        ${host.lastStatus && !host.lastStatus.ok && host.lastStatus.error ? `<p class="ext-item-desc ext-error-text">${esc(host.lastStatus.error)}</p>` : ''}
      `;

      const controls = document.createElement('div');
      controls.className = 'ext-item-controls';

      const useBtn = document.createElement('button');
      useBtn.type = 'button';
      useBtn.className = (isCurrent ? 'primary-button' : 'ghost-button') + ' ext-btn-sm';
      useBtn.textContent = isCurrent ? '已激活' : '设为当前';
      useBtn.disabled = isCurrent;
      useBtn.addEventListener('click', async () => {
        const nextEnv = await invoke('ssh-env-select', { mode: 'ssh', alias: host.alias, hostId: host.id });
        window.dispatchEvent(new CustomEvent('bba-ssh-env-changed', { detail: nextEnv }));
        await refreshAll();
      });

      const testBtn = document.createElement('button');
      testBtn.type = 'button';
      testBtn.className = 'ghost-button ext-btn-sm';
      testBtn.textContent = '测试连接';
      testBtn.addEventListener('click', async () => {
        testBtn.disabled = true;
        testBtn.textContent = '测试中…';
        try {
          await invoke('ssh-test', { hostId: host.id, alias: host.alias });
          await refreshAll();
        } finally {
          testBtn.disabled = false;
        }
      });

      const cmdBtn = document.createElement('button');
      cmdBtn.type = 'button';
      cmdBtn.className = 'ghost-button ext-btn-sm';
      cmdBtn.textContent = '远程命令';
      cmdBtn.addEventListener('click', () => {
        consoleTargetAlias = host.alias;
        const box = $('ssh-console-card');
        if (!box) return;
        $('ssh-console-target').textContent = host.alias;
        $('ssh-console-output').hidden = true;
        box.hidden = false;
        box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        $('ssh-console-cmd')?.focus();
      });

      const termBtn = document.createElement('button');
      termBtn.type = 'button';
      termBtn.className = 'ghost-button ext-btn-sm';
      termBtn.textContent = '终端登录';
      termBtn.title = '在独立终端窗口启动交互式 SSH 登录（支持密码/2FA）';
      termBtn.addEventListener('click', () => {
        void invoke('ssh-open-terminal', { hostId: host.id, alias: host.alias });
      });

      controls.append(useBtn, testBtn, cmdBtn, termBtn);
      if (host.source === 'custom') {
        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'text-danger-button ext-btn-sm';
        delBtn.textContent = '删除';
        delBtn.addEventListener('click', async () => {
          await invoke('ssh-host-delete', { id: host.id });
          await refreshAll();
          window.dispatchEvent(new CustomEvent('bba-ssh-hosts-updated'));
        });
        controls.append(delBtn);
      }

      head.append(info, controls);
      card.append(head);
      list.append(card);
    }
  }

  /* ==================== Custom Prompt ==================== */
  function renderCustomPrompt() {
    const cp = summary?.customPrompt;
    const toggle = $('custom-prompt-enabled');
    const textarea = $('custom-prompt-content');
    const status = $('custom-prompt-status');
    if (!cp) return;
    if (toggle) toggle.checked = Boolean(cp.enabled);
    if (textarea && document.activeElement !== textarea) {
      textarea.value = cp.content || '';
    }
    if (status) {
      if (cp.enabled && cp.content?.trim()) {
        status.textContent = `已启用 · 约 ${Number(cp.tokens || 0).toLocaleString()} tokens`;
      } else if (cp.content?.trim()) {
        status.textContent = '已保存（当前未启用）';
      } else {
        status.textContent = '';
      }
    }
  }

  async function saveCustomPromptFromUi({ enabledOverride } = {}) {
    const toggle = $('custom-prompt-enabled');
    const textarea = $('custom-prompt-content');
    const status = $('custom-prompt-status');
    const enabled = typeof enabledOverride === 'boolean' ? enabledOverride : Boolean(toggle?.checked);
    const content = textarea ? textarea.value : '';
    if (status) status.textContent = '正在保存…';
    try {
      const saved = await invoke('custom-prompt-save', { enabled, content });
      if (summary) summary.customPrompt = saved;
      renderCustomPrompt();
      if (status) {
        status.textContent = saved.enabled && saved.content?.trim()
          ? `已保存并启用 · 约 ${Number(saved.tokens || 0).toLocaleString()} tokens`
          : '已保存';
      }
      await refreshAll();
    } catch (error) {
      if (status) status.textContent = `保存失败：${String(error?.message || error).slice(0, 120)}`;
    }
  }

  $('custom-prompt-save')?.addEventListener('click', () => void saveCustomPromptFromUi());
  $('custom-prompt-enabled')?.addEventListener('change', event => {
    void saveCustomPromptFromUi({ enabledOverride: Boolean(event.target.checked) });
  });
  $('custom-prompt-clear')?.addEventListener('click', () => {
    const textarea = $('custom-prompt-content');
    if (textarea) textarea.value = '';
    void saveCustomPromptFromUi({ enabledOverride: false });
  });

  window.addEventListener('bba-settings-section', event => {
    const sec = event.detail?.section;
    if (['mcp', 'skills', 're-plugins', 'ssh', 'conversation'].includes(sec)) {
      void refreshAll();
    }
  });
  window.addEventListener('bba-ssh-env-changed', () => { void refreshAll(); });
  window.addEventListener('bba-ssh-hosts-updated', () => { void refreshAll(); });

  // Initial background load so sidebar nav counts are ready immediately.
  setTimeout(() => { void refreshAll(); }, 300);
})();
