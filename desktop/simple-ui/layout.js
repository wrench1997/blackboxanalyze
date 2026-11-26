'use strict';
// 可缩放调查面板：记住上次宽度，键盘也可调；最小 320px，且始终给对话留出 360px。
const toggle = document.getElementById('surface-toggle');
const surface = document.getElementById('investigation-surface');
const resizer = document.getElementById('surface-resizer');
let preferredWidth = 440;
try {
  const saved = Number(localStorage.getItem('bba.tauri.surfaceWidth'));
  if (Number.isFinite(saved) && saved >= 320) preferredWidth = saved;
} catch { /* private mode */ }

function maximumWidth() {
  const sidebar = document.querySelector('.sidebar').getBoundingClientRect().width;
  return Math.max(320, Math.floor(window.innerWidth - sidebar - 360 - 6));
}

function applyWidth(width) {
  const actualWidth = Math.max(320, Math.min(maximumWidth(), Math.round(width)));
  document.body.style.setProperty('--surface-width', `${actualWidth}px`);
  resizer.setAttribute('aria-valuemax', String(maximumWidth()));
  resizer.setAttribute('aria-valuenow', String(actualWidth));
}

function setOpen(open) {
  surface.hidden = !open;
  resizer.hidden = !open;
  document.body.classList.toggle('surface-open', open);
  toggle.setAttribute('aria-expanded', String(open));
  const label = open ? '收起调查面板' : '打开调查面板';
  toggle.setAttribute('aria-label', label);
  toggle.title = `${label}（Ctrl+Shift+E）`;
  if (open) applyWidth(preferredWidth);
}

toggle.addEventListener('click', () => setOpen(surface.hidden));
resizer.addEventListener('pointerdown', event => {
  if (event.button !== 0) return;
  resizer.setPointerCapture(event.pointerId);
  event.preventDefault();
});
resizer.addEventListener('pointermove', event => {
  if (!resizer.hasPointerCapture(event.pointerId)) return;
  preferredWidth = Math.max(320, Math.min(maximumWidth(), window.innerWidth - event.clientX));
  applyWidth(preferredWidth);
});
function remember() { try { localStorage.setItem('bba.tauri.surfaceWidth', String(preferredWidth)); } catch { /* private mode */ } }
resizer.addEventListener('pointerup', remember);
resizer.addEventListener('keydown', event => {
  if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
  event.preventDefault();
  const actualWidth = Number(resizer.getAttribute('aria-valuenow'));
  preferredWidth = Math.max(320, Math.min(maximumWidth(), actualWidth + (event.key === 'ArrowLeft' ? 20 : -20)));
  applyWidth(preferredWidth); remember();
});
window.addEventListener('resize', () => { if (!surface.hidden) applyWidth(preferredWidth); });

// ---------- 左侧边栏折叠 + 顶部搜索弹窗 ----------
const sidebarToggle = document.getElementById('sidebar-toggle');
function setSidebarCollapsed(collapsed) {
  document.body.classList.toggle('sidebar-collapsed', collapsed);
  if (sidebarToggle) sidebarToggle.setAttribute('aria-expanded', String(!collapsed));
  try { localStorage.setItem('bba.tauri.sidebarCollapsed', collapsed ? '1' : '0'); } catch {}
  if (!surface.hidden) applyWidth(preferredWidth);
}
try {
  if (localStorage.getItem('bba.tauri.sidebarCollapsed') === '1') setSidebarCollapsed(true);
} catch {}
sidebarToggle?.addEventListener('click', () => {
  setSidebarCollapsed(!document.body.classList.contains('sidebar-collapsed'));
});

const searchModal = document.getElementById('search-modal');
const searchInput = document.getElementById('search-modal-input');
const searchList = document.getElementById('search-modal-list');
const titlebarSearch = document.getElementById('titlebar-search');
let searchActive = 0;
let searchEntries = [];

function collectSearchItems() {
  const items = [];
  for (const row of document.querySelectorAll('#conversation-list .task-item, #task-list .task-item')) {
    const label = row.querySelector('.task-title, strong, span')?.textContent?.trim() || row.textContent?.trim() || '';
    if (!label) continue;
    const isTask = Boolean(row.closest('#task-list'));
    items.push({ label, kind: isTask ? '任务' : '对话', el: row });
  }
  return items;
}

function renderSearchModal() {
  if (!searchList) return;
  const q = (searchInput?.value || '').trim().toLowerCase();
  const all = collectSearchItems();
  searchEntries = q ? all.filter(it => it.label.toLowerCase().includes(q)) : all;
  searchActive = Math.min(searchActive, Math.max(0, searchEntries.length - 1));
  searchList.textContent = '';
  searchEntries.slice(0, 30).forEach((entry, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'search-item';
    btn.setAttribute('role', 'option');
    btn.setAttribute('aria-selected', String(idx === searchActive));
    btn.innerHTML = '<svg class="search-item-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><path d="M3 3.5h10v7H6.5L3.5 13v-2.5H3z"/></svg>';
    const title = document.createElement('span');
    title.className = 'search-item-title';
    title.textContent = entry.label;
    const meta = document.createElement('span');
    meta.className = 'search-item-meta';
    meta.textContent = entry.kind;
    btn.append(title, meta);
    btn.addEventListener('mousemove', () => {
      if (searchActive === idx) return;
      searchActive = idx;
      [...searchList.children].forEach((n, i) => n.setAttribute('aria-selected', String(i === searchActive)));
    });
    btn.addEventListener('click', () => {
      closeSearchModal();
      entry.el.click();
    });
    searchList.append(btn);
  });
  if (!searchEntries.length) {
    const empty = document.createElement('p');
    empty.className = 'search-empty';
    empty.textContent = q ? '没有匹配的会话' : '暂无历史会话';
    searchList.append(empty);
  }
}

function openSearchModal() {
  if (!searchModal) return;
  searchModal.hidden = false;
  if (searchInput) searchInput.value = '';
  searchActive = 0;
  renderSearchModal();
  searchInput?.focus();
}

function closeSearchModal() {
  if (!searchModal) return;
  searchModal.hidden = true;
}

titlebarSearch?.addEventListener('click', openSearchModal);
searchModal?.addEventListener('pointerdown', e => { if (e.target === searchModal) closeSearchModal(); });
searchInput?.addEventListener('input', () => { searchActive = 0; renderSearchModal(); });
searchInput?.addEventListener('keydown', e => {
  if (e.key === 'Escape') { e.preventDefault(); closeSearchModal(); }
  else if (e.key === 'ArrowDown' && searchEntries.length) {
    e.preventDefault();
    searchActive = (searchActive + 1) % Math.min(searchEntries.length, 30);
    [...searchList.children].forEach((n, i) => n.setAttribute('aria-selected', String(i === searchActive)));
  } else if (e.key === 'ArrowUp' && searchEntries.length) {
    e.preventDefault();
    const len = Math.min(searchEntries.length, 30);
    searchActive = (searchActive - 1 + len) % len;
    [...searchList.children].forEach((n, i) => n.setAttribute('aria-selected', String(i === searchActive)));
  } else if (e.key === 'Enter' && searchEntries[searchActive]) {
    e.preventDefault();
    const target = searchEntries[searchActive];
    closeSearchModal();
    target.el.click();
  }
});

window.addEventListener('keydown', e => {
  const mod = e.ctrlKey || e.metaKey;
  if (mod && !e.shiftKey && e.key.toLowerCase() === 'b') {
    e.preventDefault();
    setSidebarCollapsed(!document.body.classList.contains('sidebar-collapsed'));
  } else if (mod && e.shiftKey && e.key.toLowerCase() === 'f') {
    e.preventDefault();
    if (searchModal?.hidden) openSearchModal(); else closeSearchModal();
  }
});

window.BBALayout = { setOpen, applyWidth, maximumWidth, setSidebarCollapsed };

// ---------- 自定义权限预设下拉（替代原生 <select>） ----------
(() => {
  const picker = document.getElementById('permission-picker');
  const select = document.getElementById('permission-mode');
  const pill = document.getElementById('permission-pill');
  const label = document.getElementById('permission-pill-label');
  const pop = document.getElementById('permission-pop');
  if (!picker || !select || !pill || !label || !pop) return;

  const DESCS = {
    'read-only': '仅只读查看，不修改文件或执行',
    'workspace-write': '允许在当前工作区内读写',
    'danger-full-access': '完全访问，可执行命令与网络请求',
  };
  const ICONS = {
    'read-only': '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><path d="M1.5 8s2.4-4 6.5-4 6.5 4 6.5 4-2.4 4-6.5 4-6.5-4-6.5-4z"/><circle cx="8" cy="8" r="1.8"/></svg>',
    'workspace-write': '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><rect x="3" y="7" width="10" height="6.5" rx="1.5"/><path d="M5.2 7V5a2.8 2.8 0 0 1 5.6 0v2"/></svg>',
    'danger-full-access': '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><path d="M8 2.2 3.2 4v3.8c0 3 2 5.2 4.8 6 2.8-.8 4.8-3 4.8-6V4L8 2.2Z"/></svg>',
  };

  function syncLabel() {
    const opt = select.options[select.selectedIndex];
    if (opt) label.textContent = opt.textContent;
  }

  function closePop() {
    pop.hidden = true;
    pill.setAttribute('aria-expanded', 'false');
  }

  function renderPop() {
    pop.replaceChildren();
    const head = document.createElement('div');
    head.className = 'perm-pop-head';
    head.textContent = '内核权限';
    pop.append(head);
    for (const opt of select.options) {
      const btn = document.createElement('button');
      btn.type = 'button';
      const active = opt.value === select.value;
      btn.className = 'perm-row' + (active ? ' active' : '');
      btn.setAttribute('role', 'option');
      btn.setAttribute('aria-selected', String(active));
      const ico = document.createElement('span');
      ico.className = 'perm-row-ico';
      ico.innerHTML = ICONS[opt.value] || ICONS['danger-full-access'];
      const main = document.createElement('span');
      main.className = 'perm-row-main';
      const title = document.createElement('span');
      title.className = 'perm-row-title';
      title.textContent = opt.textContent;
      const desc = document.createElement('span');
      desc.className = 'perm-row-desc';
      desc.textContent = DESCS[opt.value] || '';
      main.append(title, desc);
      btn.append(ico, main);
      if (active) {
        const chk = document.createElement('span');
        chk.className = 'perm-row-check';
        chk.innerHTML = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3.5 8.5l3 3 6-7"/></svg>';
        btn.append(chk);
      }
      btn.addEventListener('click', () => {
        if (select.value !== opt.value) {
          select.value = opt.value;
          select.dispatchEvent(new Event('change', { bubbles: true }));
        }
        syncLabel();
        closePop();
      });
      pop.append(btn);
    }
  }

  pill.addEventListener('click', () => {
    if (!pop.hidden) { closePop(); return; }
    renderPop();
    pop.hidden = false;
    pill.setAttribute('aria-expanded', 'true');
  });
  select.addEventListener('change', syncLabel);
  document.addEventListener('mousedown', e => { if (!pop.hidden && !picker.contains(e.target)) closePop(); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && !pop.hidden) { closePop(); pill.focus(); } });
  syncLabel();
})();

// ---------- 外观与字体设置 ----------
(() => {
  const STORAGE_KEY = 'bba.tauri.appearance.v1';
  const DEFAULTS = {
    theme: 'light',
    contrast: 'default',
    fontFamily: "'Google Sans', 'Segoe UI', 'Microsoft YaHei', system-ui, sans-serif",
    fontSize: '14px',
    bg: '',
    fg: '',
    accent: '',
  };
  let prefs = { ...DEFAULTS };
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || 'null');
    if (saved && typeof saved === 'object') prefs = { ...DEFAULTS, ...saved };
  } catch {}

  const themeGroup = document.getElementById('app-theme');
  const contrastGroup = document.getElementById('app-contrast');
  const fontSelect = document.getElementById('app-font-family');
  const sizeSelect = document.getElementById('app-font-size');
  const bgInput = document.getElementById('app-color-bg');
  const fgInput = document.getElementById('app-color-fg');
  const accentInput = document.getElementById('app-color-accent');
  const bgHex = document.getElementById('app-color-bg-hex');
  const fgHex = document.getElementById('app-color-fg-hex');
  const accentHex = document.getElementById('app-color-accent-hex');
  const resetBtn = document.getElementById('app-appearance-reset');

  function resolveTheme(mode) {
    if (mode === 'system') {
      return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    }
    return mode === 'dark' ? 'dark' : 'light';
  }

  function apply() {
    const root = document.documentElement;
    document.body.dataset.theme = resolveTheme(prefs.theme);
    document.body.dataset.contrast = prefs.contrast === 'strong' ? 'strong' : 'default';
    root.style.fontFamily = prefs.fontFamily || DEFAULTS.fontFamily;
    root.style.setProperty('--fs-body', prefs.fontSize || DEFAULTS.fontSize);
    if (prefs.bg) root.style.setProperty('--bg', prefs.bg); else root.style.removeProperty('--bg');
    if (prefs.fg) root.style.setProperty('--text', prefs.fg); else root.style.removeProperty('--text');
    if (prefs.accent) root.style.setProperty('--accent', prefs.accent); else root.style.removeProperty('--accent');

    themeGroup?.querySelectorAll('[role="radio"]').forEach(b => b.setAttribute('aria-checked', String(b.dataset.value === prefs.theme)));
    contrastGroup?.querySelectorAll('[role="radio"]').forEach(b => b.setAttribute('aria-checked', String(b.dataset.value === prefs.contrast)));
    if (fontSelect) { fontSelect.value = prefs.fontFamily; fontSelect.dispatchEvent(new Event('bba-sync')); }
    if (sizeSelect) { sizeSelect.value = prefs.fontSize; sizeSelect.dispatchEvent(new Event('bba-sync')); }
    const isDark = document.body.dataset.theme === 'dark';
    const curBg = prefs.bg || (isDark ? '#0f172a' : '#ffffff');
    const curFg = prefs.fg || (isDark ? '#f1f5f9' : '#0f172a');
    const curAcc = prefs.accent || (isDark ? '#3b82f6' : '#111827');
    if (bgInput) bgInput.value = curBg;
    if (fgInput) fgInput.value = curFg;
    if (accentInput) accentInput.value = curAcc;
    if (bgHex) bgHex.textContent = curBg.toUpperCase();
    if (fgHex) fgHex.textContent = curFg.toUpperCase();
    if (accentHex) accentHex.textContent = curAcc.toUpperCase();
  }

  function save() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs)); } catch {}
    apply();
  }

  themeGroup?.addEventListener('click', e => {
    const btn = e.target.closest('[data-value]');
    if (!btn) return;
    prefs.theme = btn.dataset.value;
    save();
  });
  contrastGroup?.addEventListener('click', e => {
    const btn = e.target.closest('[data-value]');
    if (!btn) return;
    prefs.contrast = btn.dataset.value;
    save();
  });
  fontSelect?.addEventListener('change', () => { prefs.fontFamily = fontSelect.value; save(); });
  sizeSelect?.addEventListener('change', () => { prefs.fontSize = sizeSelect.value; save(); });

  function enhanceSelect(selectEl) {
    if (!selectEl) return;
    selectEl.classList.add('visually-hidden');
    selectEl.tabIndex = -1;
    const wrap = document.createElement('div');
    wrap.className = 'appearance-picker';
    const pill = document.createElement('button');
    pill.type = 'button';
    pill.className = 'appearance-pill';
    pill.setAttribute('aria-haspopup', 'listbox');
    pill.setAttribute('aria-expanded', 'false');
    const lbl = document.createElement('span');
    const chev = document.createElement('span');
    chev.innerHTML = '<svg class="ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M4.5 6.5 8 10l3.5-3.5"/></svg>';
    pill.append(lbl, chev);
    const pop = document.createElement('div');
    pop.className = 'appearance-pop';
    pop.hidden = true;
    pop.setAttribute('role', 'listbox');
    wrap.append(pill, pop);
    selectEl.after(wrap);

    const sync = () => {
      const opt = selectEl.options[selectEl.selectedIndex];
      if (opt) lbl.textContent = opt.textContent;
    };
    const close = () => { pop.hidden = true; pill.setAttribute('aria-expanded', 'false'); };
    const render = () => {
      pop.replaceChildren();
      for (const opt of selectEl.options) {
        const b = document.createElement('button');
        b.type = 'button';
        const active = opt.value === selectEl.value;
        b.className = 'appearance-opt' + (active ? ' active' : '');
        b.setAttribute('role', 'option');
        b.setAttribute('aria-selected', String(active));
        const t = document.createElement('span');
        t.textContent = opt.textContent;
        b.append(t);
        if (active) {
          const chk = document.createElement('span');
          chk.innerHTML = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3.5 8.5l3 3 6-7"/></svg>';
          b.append(chk);
        }
        b.addEventListener('click', () => {
          selectEl.value = opt.value;
          selectEl.dispatchEvent(new Event('change', { bubbles: true }));
          sync();
          close();
        });
        pop.append(b);
      }
    };
    pill.addEventListener('click', () => {
      if (!pop.hidden) { close(); return; }
      render();
      pop.hidden = false;
      pill.setAttribute('aria-expanded', 'true');
    });
    selectEl.addEventListener('change', sync);
    selectEl.addEventListener('bba-sync', sync);
    document.addEventListener('mousedown', e => { if (!pop.hidden && !wrap.contains(e.target)) close(); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && !pop.hidden) { close(); pill.focus(); } });
    sync();
  }

  enhanceSelect(fontSelect);
  enhanceSelect(sizeSelect);
  bgInput?.addEventListener('input', () => { prefs.bg = bgInput.value; save(); });
  fgInput?.addEventListener('input', () => { prefs.fg = fgInput.value; save(); });
  accentInput?.addEventListener('input', () => { prefs.accent = accentInput.value; save(); });
  resetBtn?.addEventListener('click', () => { prefs = { ...DEFAULTS }; save(); });
  window.matchMedia?.('(prefers-color-scheme: dark)').addEventListener('change', () => { if (prefs.theme === 'system') apply(); });
  apply();
})();
