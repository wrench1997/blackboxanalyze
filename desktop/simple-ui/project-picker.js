// Project picker + "创建项目" dialog.
// - The new-conversation view shows a project pill above the composer. Its popover lists
//   recent projects, 新建项目 and 无项目; with no project at all it goes straight to the dialog.
// - The sidebar "新建工作区文件夹" button opens the same dialog instead of a bare folder picker.
// The legacy <select id="new-workspace-select"> stays in the DOM as the source of truth, so the
// existing workspace-switching logic in chat.js is untouched.
(() => {
  const panel = document.getElementById('new-session-workspace');
  const select = document.getElementById('new-workspace-select');
  if (!panel || !select) return;

  const ICON = {
    folder: '<svg class="pp-ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M2 4.5A1.5 1.5 0 0 1 3.5 3h2.6l1.4 1.5h5A1.5 1.5 0 0 1 14 6v5.5a1.5 1.5 0 0 1-1.5 1.5h-9A1.5 1.5 0 0 1 2 11.5z"/></svg>',
    computer: '<svg class="pp-ico" viewBox="0 0 16 16" aria-hidden="true"><rect x="2" y="3" width="12" height="8" rx="1.5"/><path d="M6 13.5h4M8 11v2.5"/></svg>',
    cloud: '<svg class="pp-ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M4.6 12.5a3 3 0 0 1-.3-6 4 4 0 0 1 7.6 1 2.5 2.5 0 0 1-.4 5z"/></svg>',
    plus: '<svg class="pp-ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3.2v9.6M3.2 8h9.6"/></svg>',
    none: '<svg class="pp-ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M2 4.5A1.5 1.5 0 0 1 3.5 3h2.6l1.4 1.5h5A1.5 1.5 0 0 1 14 6v5.5a1.5 1.5 0 0 1-1.5 1.5h-9A1.5 1.5 0 0 1 2 11.5zM2.5 13.5l11-11"/></svg>',
    check: '<svg class="pp-ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8.5l3 3 6-7"/></svg>',
    chevron: '<svg class="pp-ico pp-chev" viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 6.5L8 10l3.5-3.5"/></svg>',
    close: '<svg class="pp-ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>',
  };
  const el = (tag, cls, html) => { const n = document.createElement(tag); if (cls) n.className = cls; if (html != null) n.innerHTML = html; return n; };
  const invoke = (method, params = {}) => window.__TAURI__.core.invoke('dsh_request', { method, params });
  const workspaces = () => Array.isArray(select._workspaces) ? select._workspaces : [];

  // ---------- pill + popover ----------
  const pill = el('button', 'pp-pill');
  pill.type = 'button';
  pill.setAttribute('aria-haspopup', 'listbox');
  pill.setAttribute('aria-expanded', 'false');
  const pillLabel = el('span', 'pp-pill-label');
  pill.append(el('span', 'pp-pill-ico', ICON.folder), pillLabel, el('span', 'pp-pill-chev', ICON.chevron));
  const pop = el('div', 'pp-pop'); pop.hidden = true; pop.setAttribute('role', 'listbox');
  panel.classList.add('pp-host');
  panel.prepend(pill, pop);

  function currentWorkspace() { return workspaces().find(w => w.id === select.value) || null; }
  function paintPill() {
    const w = currentWorkspace();
    const text = w ? w.name : (workspaces().length ? '无项目' : '选择项目');
    if (pillLabel.textContent !== text) pillLabel.textContent = text;
  }
  let lastKey = '';
  setInterval(() => {
    const key = `${select.value}|${select.options.length}|${select.disabled}`;
    if (key !== lastKey) { lastKey = key; paintPill(); if (!pop.hidden) renderPop(); }
  }, 250);

  function closePop() { pop.hidden = true; pill.setAttribute('aria-expanded', 'false'); }
  function choose(id) {
    closePop();
    select.value = id || '';
    select.dispatchEvent(new Event('change', { bubbles: true }));
    paintPill();
  }
  function row(icon, text, { active, onClick, trail, muted, disabled } = {}) {
    const b = el('button', 'pp-row' + (active ? ' active' : '') + (muted ? ' muted' : ''));
    b.type = 'button'; b.disabled = !!disabled;
    b.append(el('span', 'pp-row-ico', icon));
    const t = el('span', 'pp-row-text'); t.textContent = text; b.append(t);
    if (trail) b.append(el('span', 'pp-row-trail', trail));
    if (active) b.append(el('span', 'pp-row-check', ICON.check));
    if (onClick) b.addEventListener('click', onClick);
    return b;
  }
  let query = '';
  function renderPop() {
    pop.replaceChildren();
    const search = el('div', 'pp-search');
    const input = el('input'); input.type = 'search'; input.placeholder = '搜索项目'; input.autocomplete = 'off'; input.value = query;
    input.addEventListener('input', () => { query = input.value.trim().toLowerCase(); renderList(); });
    search.append(input);
    const list = el('div', 'pp-list');
    pop.append(search, list);
    const renderList = () => {
      list.replaceChildren();
      const items = workspaces().filter(w => !query || w.name.toLowerCase().includes(query));
      if (items.length) {
        list.append(el('div', 'pp-section', '最近'));
        for (const w of items)
          list.append(row(ICON.folder, w.name, { active: w.id === select.value, muted: w.exists === false,
            onClick: () => choose(w.id) }));
        list.append(el('div', 'pp-sep'));
      }
      list.append(row(ICON.computer, '此电脑', { onClick: () => { closePop(); openDialog('local'); } }));
      list.append(row(ICON.cloud, 'SSH 远程主机', { onClick: () => { closePop(); window.BBAOpenSettings?.('ssh'); } }));
      list.append(el('div', 'pp-sep'));
      list.append(row(ICON.plus, '新建项目', { onClick: () => { closePop(); openDialog('local'); } }));
      list.append(row(ICON.none, '无项目', { active: !select.value, onClick: () => choose('') }));
    };
    renderList();
    return input;
  }
  pill.addEventListener('click', () => {
    if (!pop.hidden) { closePop(); return; }
    query = '';
    const input = renderPop();
    pop.hidden = false; pill.setAttribute('aria-expanded', 'true');
    input.focus();
    if (!workspaces().length) {
      invoke('workspaces-list').then(result => {
        const list = Array.isArray(result?.workspaces) ? result.workspaces : [];
        if (!list.length) return;
        select._workspaces = list;
        select.replaceChildren(new Option('未选择', ''));
        for (const item of list) {
          if (typeof item?.id !== 'string' || typeof item?.name !== 'string') continue;
          const opt = new Option(item.name, item.id);
          opt.disabled = item.exists === false;
          select.add(opt);
        }
        const preferred = result?.current_workspace_id || list.find(w => w.exists !== false)?.id || '';
        if (preferred && !select.value) {
          select.value = preferred;
          select.dispatchEvent(new Event('change', { bubbles: true }));
        }
        paintPill();
        if (!pop.hidden) renderPop();
      }).catch(() => {});
    }
  });
  document.addEventListener('mousedown', event => { if (!pop.hidden && !panel.contains(event.target)) closePop(); });
  document.addEventListener('keydown', event => { if (event.key === 'Escape' && !pop.hidden) { closePop(); pill.focus(); } });

  // ---------- 创建项目 dialog ----------
  let overlay = null;
  function openDialog(tab = 'local') {
    if (overlay) return;
    overlay = el('div', 'pp-overlay');
    const card = el('div', 'pp-dialog'); card.setAttribute('role', 'dialog'); card.setAttribute('aria-modal', 'true'); card.setAttribute('aria-label', '创建项目');
    const head = el('div', 'pp-dialog-head');
    const title = el('strong', null); title.textContent = '创建项目';
    const x = el('button', 'pp-x', ICON.close); x.type = 'button'; x.setAttribute('aria-label', '关闭');
    head.append(title, x);

    const tabs = el('div', 'pp-tabs');
    const tLocal = el('button', 'pp-tab', ICON.computer + '<span>此电脑</span>'); tLocal.type = 'button';
    const tRemote = el('button', 'pp-tab', ICON.cloud + '<span>远程</span>'); tRemote.type = 'button';
    tabs.append(tLocal, tRemote);

    const label = el('div', 'pp-label'); label.textContent = '选择文件夹';
    const body = el('div', 'pp-body');
    const add = el('button', 'pp-add', ICON.plus + '<span>添加文件夹</span>'); add.type = 'button';
    const added = el('div', 'pp-added');
    const note = el('div', 'pp-note'); note.hidden = true;
    const foot = el('div', 'pp-foot');
    const skip = el('button', 'pp-skip'); skip.type = 'button'; skip.textContent = '跳过';
    foot.append(skip);
    body.append(add, added, note);
    card.append(head, tabs, label, body, foot);
    overlay.append(card);
    document.body.append(overlay);

    const setTab = name => {
      const local = name === 'local';
      tLocal.classList.toggle('active', local); tRemote.classList.toggle('active', !local);
      label.hidden = !local; add.hidden = !local; added.hidden = !local;
      note.hidden = local;
      if (!local) {
        note.innerHTML = '支持通过 SSH 远程登录执行调查任务。';
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'pp-skip primary';
        btn.style.marginTop = '10px';
        btn.textContent = '管理 SSH 远程主机';
        btn.addEventListener('click', () => { close(); window.BBAOpenSettings?.('ssh'); });
        note.append(document.createElement('br'), btn);
      }
    };
    setTab(tab);
    tLocal.addEventListener('click', () => setTab('local'));
    tRemote.addEventListener('click', () => setTab('remote'));

    const close = () => { overlay?.remove(); overlay = null; document.removeEventListener('keydown', onKey, true); };
    const onKey = event => { if (event.key === 'Escape') { event.stopPropagation(); close(); } };
    document.addEventListener('keydown', onKey, true);
    x.addEventListener('click', close);
    skip.addEventListener('click', close);
    overlay.addEventListener('mousedown', event => { if (event.target === overlay) close(); });

    add.addEventListener('click', async () => {
      add.disabled = true;
      try {
        const result = await invoke('workspace-create');
        if (result?.canceled) return;
        const workspace = result?.workspace;
        if (!workspace?.id) return;
        const item = el('div', 'pp-added-row', ICON.folder);
        const name = el('span', 'pp-added-name'); name.textContent = workspace.name; item.append(name);
        const tag = el('span', 'pp-added-tag'); tag.textContent = result.duplicate ? '已存在' : '已添加'; item.append(tag);
        item.title = workspace.path || '';
        added.append(item);
        skip.textContent = '完成';
        skip.classList.add('primary');
        window.dispatchEvent(new CustomEvent('bba-tasks-refresh'));
        window.dispatchEvent(new CustomEvent('bba-workspace-selected', { detail: { workspace } }));
      } catch (error) {
        note.hidden = false; note.textContent = `添加失败：${String(error).slice(0, 100)}`;
      } finally { add.disabled = false; }
    });
    add.focus();
  }
  window.BBAProjectDialog = { open: openDialog };

  // Sidebar "+ folder" button: same dialog (capture phase so tasks.js' bare picker never runs).
  document.addEventListener('click', event => {
    const target = event.target instanceof Element ? event.target.closest('#workspace-add') : null;
    if (!target) return;
    event.preventDefault(); event.stopImmediatePropagation();
    openDialog('local');
  }, true);

  paintPill();
})();
