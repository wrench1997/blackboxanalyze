'use strict';
/**
 * Composer-adjacent Execution Environment & SSH Host Switcher.
 *
 * Mirrors the clean environment popover:
 *   - This Computer (Runs on this machine)
 *   - Remote (Cloud / SSH remote settings)
 *   - SSH Host >  [Search Hosts... | SSH Config hosts | + Connect to SSH Host...]
 */
(function () {
  const hostBar = document.getElementById('new-session-workspace');
  if (!hostBar) return;

  const invoke = (method, params = {}) => window.__TAURI__.core.invoke('dsh_request', { method, params });
  const el = (tag, cls, html) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (html != null) node.innerHTML = html;
    return node;
  };

  const ICON = {
    computer: '<svg class="env-ico" viewBox="0 0 16 16" aria-hidden="true"><rect x="2" y="3" width="12" height="8" rx="1.5"/><path d="M6 13.5h4M8 11v2.5"/></svg>',
    cloud: '<svg class="env-ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M4.6 12.5a3 3 0 0 1-.3-6 4 4 0 0 1 7.6 1 2.5 2.5 0 0 1-.4 5z"/></svg>',
    terminal: '<svg class="env-ico" viewBox="0 0 16 16" aria-hidden="true"><rect x="2" y="3" width="12" height="10" rx="1.6"/><path d="M4.8 6.4 7 8.2 4.8 10M8.4 10h2.8"/></svg>',
    search: '<svg class="env-ico" viewBox="0 0 16 16" aria-hidden="true"><circle cx="7" cy="7" r="4.2"/><path d="M10.2 10.2 13.5 13.5"/></svg>',
    chevronDown: '<svg class="env-ico env-chev" viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 6.5L8 10l3.5-3.5"/></svg>',
    chevronRight: '<svg class="env-ico env-chev" viewBox="0 0 16 16" aria-hidden="true"><path d="M6.5 4.5 10 8l-3.5 3.5"/></svg>',
    check: '<svg class="env-ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8.5l3 3 6-7"/></svg>',
    plus: '<svg class="env-ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3.2v9.6M3.2 8h9.6"/></svg>',
  };

  let sshData = { configHosts: [], customHosts: [], activeEnv: { mode: 'local' } };
  let searchQuery = '';
  let sshSubOpen = false;

  const wrap = el('div', 'env-picker');
  const pill = el('button', 'env-pill');
  pill.type = 'button';
  pill.id = 'env-picker-pill';
  pill.setAttribute('aria-haspopup', 'menu');
  pill.setAttribute('aria-expanded', 'false');
  const pillIcon = el('span', 'env-pill-ico', ICON.computer);
  const pillLabel = el('span', 'env-pill-label');
  pillLabel.textContent = '此电脑';
  pill.append(pillIcon, pillLabel, el('span', 'env-pill-chev', ICON.chevronDown));

  const menu = el('div', 'env-pop');
  menu.hidden = true;
  menu.setAttribute('role', 'menu');

  const sub = el('div', 'env-subpop');
  sub.hidden = true;
  sub.setAttribute('role', 'menu');

  wrap.append(pill, menu, sub);
  hostBar.classList.add('env-bar');
  hostBar.prepend(wrap);

  function paintPill() {
    const active = sshData.activeEnv || { mode: 'local' };
    if (active.mode === 'ssh' && active.alias) {
      pill.classList.add('is-ssh');
      pillIcon.innerHTML = ICON.terminal;
      pillLabel.textContent = active.alias;
      pill.title = `当前 SSH 远程主机：${active.alias}（点击切换）`;
    } else {
      pill.classList.remove('is-ssh');
      pillIcon.innerHTML = ICON.computer;
      pillLabel.textContent = '此电脑';
      pill.title = '当前运行环境：此电脑（点击切换 SSH 远程主机）';
    }
  }

  async function loadSshHosts() {
    try {
      sshData = await invoke('ssh-hosts-list', {});
      paintPill();
      if (!menu.hidden) renderMenu();
      if (!sub.hidden) renderSubmenu();
    } catch {
      /* keep defaults */
    }
  }

  function closeAll() {
    menu.hidden = true;
    sub.hidden = true;
    sshSubOpen = false;
    pill.setAttribute('aria-expanded', 'false');
  }

  async function selectLocal() {
    closeAll();
    const activeEnv = await invoke('ssh-env-select', { mode: 'local' });
    sshData.activeEnv = activeEnv;
    paintPill();
    window.dispatchEvent(new CustomEvent('bba-ssh-env-changed', { detail: activeEnv }));
  }

  async function selectSshHost(host) {
    closeAll();
    const activeEnv = await invoke('ssh-env-select', {
      mode: 'ssh',
      alias: host.alias,
      hostId: host.id,
    });
    sshData.activeEnv = activeEnv;
    paintPill();
    window.dispatchEvent(new CustomEvent('bba-ssh-env-changed', { detail: activeEnv }));
  }

  function renderSubmenu() {
    sub.replaceChildren();
    const searchWrap = el('div', 'env-sub-search');
    searchWrap.innerHTML = ICON.search;
    const input = document.createElement('input');
    input.type = 'search';
    input.placeholder = 'Search Hosts...';
    input.autocomplete = 'off';
    input.value = searchQuery;
    searchWrap.append(input);

    const list = el('div', 'env-sub-list');
    const foot = el('div', 'env-sub-foot');
    const connectBtn = el('button', 'env-sub-connect', ICON.plus + '<span>连接到 SSH 主机…</span>');
    connectBtn.type = 'button';
    connectBtn.addEventListener('click', () => {
      closeAll();
      if (typeof window.BBAOpenSettings === 'function') {
        window.BBAOpenSettings('ssh');
        const addBtn = document.getElementById('ssh-add-toggle');
        const form = document.getElementById('ssh-form');
        if (form && form.hidden && addBtn) addBtn.click();
      }
    });
    foot.append(connectBtn);
    sub.append(searchWrap, list, foot);

    const renderList = () => {
      list.replaceChildren();
      const q = searchQuery.toLowerCase();
      const activeAlias = sshData.activeEnv?.mode === 'ssh' ? sshData.activeEnv.alias : '';
      const configHosts = (sshData.configHosts || []).filter(h => !q || `${h.alias} ${h.hostName} ${h.user}`.toLowerCase().includes(q));
      const customHosts = (sshData.customHosts || []).filter(h => !q || `${h.alias} ${h.hostName} ${h.user}`.toLowerCase().includes(q));

      const appendGroup = (title, hosts) => {
        if (!hosts.length) return;
        list.append(el('div', 'env-sub-section', title));
        for (const h of hosts) {
          const isActive = activeAlias === h.alias;
          const row = el('button', 'env-sub-row' + (isActive ? ' active' : ''));
          row.type = 'button';
          row.title = `${h.user ? h.user + '@' : ''}${h.hostName}:${h.port || 22}`;
          row.append(el('span', 'env-row-ico', ICON.terminal));
          const label = el('span', 'env-row-label');
          label.textContent = h.alias;
          row.append(label);
          if (isActive) row.append(el('span', 'env-row-check', ICON.check));
          row.addEventListener('click', () => { void selectSshHost(h); });
          list.append(row);
        }
      };

      appendGroup('SSH Config', configHosts);
      appendGroup('自定义主机', customHosts);
      if (!configHosts.length && !customHosts.length) {
        const empty = el('div', 'env-sub-empty');
        empty.textContent = q ? '没有匹配的主机' : '未在 ~/.ssh/config 中发现主机';
        list.append(empty);
      }
    };

    input.addEventListener('input', () => {
      searchQuery = input.value.trim();
      renderList();
    });
    renderList();
    return input;
  }

  function openSubmenu(focusInput = false) {
    sshSubOpen = true;
    const input = renderSubmenu();
    sub.hidden = false;
    const sshTrigger = menu.querySelector('.env-item-ssh');
    if (sshTrigger) sshTrigger.classList.add('open');
    if (focusInput && input) input.focus();
  }

  function renderMenu() {
    menu.replaceChildren();
    const isLocal = !sshData.activeEnv || sshData.activeEnv.mode !== 'ssh';

    const localBtn = el('button', 'env-item' + (isLocal ? ' active' : ''));
    localBtn.type = 'button';
    localBtn.innerHTML = `
      <span class="env-row-ico">${ICON.computer}</span>
      <span class="env-item-copy">
        <strong>此电脑</strong>
        <small>在本机环境中运行</small>
      </span>
      ${isLocal ? `<span class="env-row-check">${ICON.check}</span>` : ''}
    `;
    localBtn.addEventListener('click', () => { void selectLocal(); });
    localBtn.addEventListener('mouseenter', () => {
      if (sshSubOpen) {
        sub.hidden = true;
        sshSubOpen = false;
        menu.querySelector('.env-item-ssh')?.classList.remove('open');
      }
    });

    const remoteBtn = el('button', 'env-item');
    remoteBtn.type = 'button';
    remoteBtn.innerHTML = `
      <span class="env-row-ico">${ICON.cloud}</span>
      <span class="env-item-copy">
        <strong>远程管理</strong>
        <small>配置 SSH 主机与远程工作目录</small>
      </span>
    `;
    remoteBtn.addEventListener('click', () => {
      closeAll();
      window.BBAOpenSettings?.('ssh');
    });

    const sep = el('div', 'env-sep');

    const sshBtn = el('button', 'env-item env-item-ssh' + (!isLocal ? ' active' : ''));
    sshBtn.type = 'button';
    sshBtn.innerHTML = `
      <span class="env-row-ico">${ICON.terminal}</span>
      <span class="env-item-copy">
        <strong>SSH 主机</strong>
      </span>
      <span class="env-row-trail">${ICON.chevronRight}</span>
    `;
    sshBtn.addEventListener('mouseenter', () => openSubmenu(false));
    sshBtn.addEventListener('click', () => openSubmenu(true));

    menu.append(localBtn, remoteBtn, sep, sshBtn);
  }

  pill.addEventListener('click', async () => {
    if (!menu.hidden) { closeAll(); return; }
    searchQuery = '';
    await loadSshHosts();
    renderMenu();
    menu.hidden = false;
    pill.setAttribute('aria-expanded', 'true');
    if (sshData.activeEnv?.mode === 'ssh') openSubmenu(false);
  });

  document.addEventListener('mousedown', event => {
    if (!menu.hidden && !wrap.contains(event.target)) closeAll();
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !menu.hidden) {
      closeAll();
      pill.focus();
    }
  });

  window.addEventListener('bba-ssh-env-changed', event => {
    if (event.detail) sshData.activeEnv = event.detail;
    paintPill();
  });
  window.addEventListener('bba-ssh-hosts-updated', () => { void loadSshHosts(); });

  // Also keep #new-session-workspace visible when the user is on the welcome/composer screen
  window.BBASshPicker = {
    open() { pill.click(); },
    openSshSettings() { window.BBAOpenSettings?.('ssh'); },
  };

  void loadSshHosts();
})();
