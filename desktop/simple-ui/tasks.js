'use strict';
/**
 * 任务列表与证据视图。证据展示遵循“先边界、后细节”：
 * 判定、生产漏洞、准确率、fresh reset 永远在最上面；哈希和候选放在可展开的专业细节里。
 */
const taskList = document.getElementById('task-list');
const taskStatus = document.getElementById('tasks-status');
const refreshTasks = document.getElementById('tasks-refresh') || { disabled: false, addEventListener() {} };
const recoverTasks = document.getElementById('tasks-recover');
const previousTasks = document.getElementById('tasks-prev');
const nextTasks = document.getElementById('tasks-next');
const taskDetail = document.getElementById('task-detail');
let taskGeneration = 0;
let boundTaskId = null;
let activeConversation = null;
let bindingGeneration = 0;
let bindingQueue = Promise.resolve();
let bindingsPending = 0;
let refreshCurrentBinding = null;
let taskOffset = 0;
let nextTaskOffset = 0;
let listGeneration = 0;
let lastDetail = null;
// Sidebar state that survives a reload: which conversations are pinned, which are archived,
// and any name the reader gave one. Kept in localStorage rather than the task service because
// it is presentation, not evidence -- the ledger stays the source of truth for the task itself.
const SIDEBAR_KEY = 'bba-sidebar-v1';
const pinned = new Set();
const archived = new Set();
const titles = new Map();
const collapsedWorkspaces = new Set();
let showArchived = false;

function loadSidebarState() {
  try {
    const raw = localStorage.getItem(SIDEBAR_KEY);
    if (!raw) return;
    const saved = JSON.parse(raw);
    for (const id of saved.pinned || []) pinned.add(id);
    for (const id of saved.archived || []) archived.add(id);
    for (const id of saved.collapsedWorkspaces || []) collapsedWorkspaces.add(id);
    for (const [id, name] of Object.entries(saved.titles || {})) titles.set(id, name);
  } catch { /* a corrupt record is not worth failing the sidebar over */ }
}

function saveSidebarState() {
  try {
    localStorage.setItem(SIDEBAR_KEY, JSON.stringify({
      pinned: [...pinned], archived: [...archived], titles: Object.fromEntries(titles),
      collapsedWorkspaces: [...collapsedWorkspaces],
    }));
  } catch { /* storage full or disabled: the list still works, it just forgets */ }
}
loadSidebarState();

function paintActiveConversation() {
  for (const row of document.querySelectorAll('.task-row[data-conversation-id]')) {
    const active = Boolean(activeConversation && row.dataset.conversationId === activeConversation.id && row.dataset.conversationKind === activeConversation.kind);
    row.classList.toggle('bound', active);
    const button = row.querySelector('.task-item');
    if (button) { if (active) button.setAttribute('aria-current', 'true'); else button.removeAttribute('aria-current'); }
  }
}
window.addEventListener('bba-binding-cleared', () => {
  boundTaskId = null; bindingGeneration++; refreshCurrentBinding?.();
  if (activeConversation?.kind === 'legacy') activeConversation = null;
  paintActiveConversation();
});
window.addEventListener('bba-task-binding', event => {
  const id = event.detail?.id;
  activeConversation = id ? { kind: 'legacy', id } : null;
  paintActiveConversation();
  // Binding a task is the moment the operator wants to see that task's page. Leaving the
  // panel on whatever tab it was showing meant the browser view was created but never
  // measured -- `syncBounds` only pushes a rectangle while the browser tab is selected,
  // so the native view stayed at 0x0 and the page never painted. The operator saw a blank
  // panel and read it as "the site did not load".
  if (id) {
    // `BBAPanel` is defined by panel.js, which may not have run yet when this fires --
    // an optional-chained call at this instant silently does nothing, which is why the
    // panel stayed on the previous tab and the browser view was never measured.
    // Defer until the panel exists, then select the tab and push the rectangle.
    const openBrowser = (attempt = 0) => {
      if (window.BBAPanel?.open) {
        try { window.BBAPanel.open('browser'); } catch { /* ignore */ }
        setTimeout(() => window.BBABrowser?.syncBounds?.(), 60);
        setTimeout(() => window.BBABrowser?.syncBounds?.(), 400);
        return;
      }
      if (attempt < 40) setTimeout(() => openBrowser(attempt + 1), 50);
    };
    openBrowser();
  }
});
let liveFindings = [];

function severityLabel(severity) {
  switch (String(severity || '').toLowerCase()) {
    case 'critical': return '严重';
    case 'high': return '高危';
    case 'medium': return '中危';
    case 'low': return '低危';
    default: return '提示';
  }
}

function renderLiveFindingsPanel() {
  if (!taskDetail) return;
  let host = taskDetail.querySelector('#live-findings-box');
  if (!liveFindings.length) {
    if (host) host.remove();
    if (!lastDetail && !taskDetail.children.length) {
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      const title = document.createElement('strong'); title.textContent = '暂无证据';
      const description = document.createElement('p'); description.textContent = '当前对话产生证据后，可在这里查看。';
      empty.append(title, description);
      taskDetail.append(empty);
    }
    if (!lastDetail) window.BBAPanel?.setEvidenceBadge('');
    return;
  }
  const empty = taskDetail.querySelector('.empty-state');
  if (empty) empty.remove();
  if (!host) {
    host = document.createElement('section');
    host.id = 'live-findings-box';
    host.className = 'live-findings-box';
    taskDetail.prepend(host);
  }
  host.replaceChildren();
  const head = document.createElement('div');
  head.className = 'live-findings-head';
  const heading = document.createElement('h3');
  heading.textContent = `已验证发现（${liveFindings.length}）`;
  const copyBtn = document.createElement('button');
  copyBtn.type = 'button';
  copyBtn.className = 'ghost-button';
  copyBtn.textContent = '复制发现清单';
  copyBtn.addEventListener('click', () => {
    const md = liveFindings.map((f, i) => [
      `${i + 1}. [${severityLabel(f.severity)}] ${f.title}`,
      f.endpoint || f.target_url ? `   位置：${f.method ? f.method + ' ' : ''}${f.endpoint || f.target_url}` : '',
      f.payload ? `   载荷：${f.payload}` : '',
      f.observed_behavior ? `   实测结果：${f.observed_behavior}` : '',
      f.negative_control ? `   对照校验：${f.negative_control}` : '',
      f.plain_summary ? `   大白话结论：${f.plain_summary}` : '',
    ].filter(Boolean).join('\n')).join('\n\n');
    void copyText(md, copyBtn);
  });
  head.append(heading, copyBtn);
  host.append(head);

  for (const item of liveFindings) {
    const card = document.createElement('article');
    card.className = `live-finding-card severity-${String(item.severity || 'high').toLowerCase()}`;
    const top = document.createElement('div');
    top.className = 'live-finding-top';
    const badge = document.createElement('span');
    badge.className = `live-finding-badge severity-${String(item.severity || 'high').toLowerCase()}`;
    badge.textContent = severityLabel(item.severity);
    const titleEl = document.createElement('strong');
    titleEl.textContent = item.title || '已验证漏洞';
    top.append(badge, titleEl);
    card.append(top);
    if (item.plain_summary) {
      const p = document.createElement('p');
      p.className = 'live-finding-summary';
      p.textContent = item.plain_summary;
      card.append(p);
    }
    const grid = document.createElement('div');
    grid.className = 'detail-grid';
    if (item.endpoint || item.target_url) field(grid, '触发位置', `${item.method ? item.method + ' ' : ''}${item.endpoint || item.target_url}`, { mono: true, wide: true });
    if (item.payload) field(grid, '复现载荷', item.payload, { mono: true, wide: true });
    if (item.observed_behavior) field(grid, '实测表现', item.observed_behavior, { wide: true });
    if (item.negative_control || item.expected_behavior) field(grid, '对照/预期', item.negative_control || item.expected_behavior, { wide: true });
    card.append(grid);
    host.append(card);
  }
  window.BBAPanel?.setEvidenceBadge(String(liveFindings.length));
}

window.addEventListener('bba-finding', event => {
  const f = event.detail;
  if (!f || typeof f !== 'object' || !f.title) return;
  const dup = liveFindings.some(x => x.title === f.title && x.endpoint === f.endpoint && x.payload === f.payload);
  if (!dup) liveFindings.push(f);
  renderLiveFindingsPanel();
});

window.addEventListener('bba-independent-context', event => {
  const id = event.detail?.id;
  activeConversation = id ? { kind: 'independent', id } : null;
  paintActiveConversation();
});
window.addEventListener('bba-conversation-panel-reset', () => {
  taskGeneration++;
  lastDetail = null;
  liveFindings = [];
  taskDetail.replaceChildren();
  const empty = document.createElement('div');
  empty.className = 'empty-state';
  const title = document.createElement('strong'); title.textContent = '暂无证据';
  const description = document.createElement('p'); description.textContent = '当前对话产生证据后，可在这里查看。';
  empty.append(title, description);
  taskDetail.append(empty);
  window.BBAPanel?.setEvidenceBadge('');
});
window.addEventListener('bba-task-service-exited', () => {
  listGeneration++; taskStatus.textContent = '任务服务已退出'; taskList.textContent = '';
  taskGeneration++; lastDetail = null; if (!taskDetail.hidden) taskDetail.textContent = '任务服务已退出，请恢复后重新打开任务。';
  recoverTasks.hidden = false;
  previousTasks.disabled = true; nextTasks.disabled = true; refreshTasks.disabled = false;
});
const laneLabel = lane => ({ source_only: '本地源码（历史）', website_only: '网页调查', joined: '源码 + 网页（历史）' })[lane] || '类型不完整';
const statusLabel = status => ({ created: '已创建', preflight: '预检中', discovering: '观察中', analyzing: '分析中', validating: '验证中', reporting: '生成报告中', paused: '已暂停', waiting_input: '等待输入', completed: '已完成', failed: '失败', cancelled: '已取消', partial: '部分完成' })[status] || status || '状态不完整';
const stateLabel = state => ({ confirmed: '隔离验证 · 不外推', candidate: '候选 · 未确认', negative: '阴性观察 · 不外推', pending: '未评估', incomplete: '记录不完整' })[state] || '未确认';

// Hash keys are machine names; the panel is read by a person.
const hashLabel = key => ({
  served_library_sha256: '库文件 SHA-256',
  served_page_sha256: '页面 SHA-256',
  library_version: '库版本',
  sink: '写入点',
})[key] || key;

// Two tracks, because "this code is unsafe" and "this site is exploitable" are different
// claims and the UI must not merge them into one badge.
const trackHeadlineLabel = headline => ({
  exploitable: '可利用 · 已确认',
  likely_exploitable: '高度可能 · 载荷已执行',
  unsafe_code_not_exploited: '代码有风险 · 站点未证实',
  needs_review: '待复核 · 证据不全',
  nothing_found: '未发现问题',
})[headline] || '未确认';
const trackHeadlineTone = headline => ({
  exploitable: 'danger',
  likely_exploitable: 'danger',
  unsafe_code_not_exploited: 'warn',
  needs_review: 'warn',
  nothing_found: 'ok',
})[headline] || 'incomplete';
const trackVerdictLabel = verdict => ({
  risk_confirmed: '风险已复现',
  risk_suspected: '风险待复核',
  not_a_risk: '未发现风险',
  exploit_confirmed: '可利用已确认',
  exploit_likely: '可利用 · 高度可能',
  exploit_unproven: '可利用未证实',
  not_exploitable: '未观察到可利用',
})[verdict] || verdict || '未确认';
const halfLabel = half => ({ white_box: '白盒（源码）', black_box: '黑盒（实测）' })[half] || half;

// The backend returns language-neutral English for machines. The interface is Chinese, so the
// sentences a person reads are resolved here rather than shown raw.
const trackSummaryLabel = headline => ({
  exploitable: '这个站点可以被利用：页面确实把值送进了 sink，效果也观测到了，负面对照干净。',
  likely_exploitable: '载荷在这个站点上真的执行了，而且没有它不可能出现这个效果，机制已经证明。真实站点没有“修复版”可对照，所以负面对照没做——这是它没被叫作“已确认”的唯一原因。',
  unsafe_code_not_exploited: '这段 JavaScript 里有可复现的危险写法，但没有任何人证明这个站点能通过它被打穿。这是两件事。',
  needs_review: '有东西看着不对，但证据不完整。每条轨道缺的那一半都写出来了。',
  nothing_found: '两条轨道都没有产出发现。',
})[headline] || '';
const trackQuestionLabel = track => ({
  code_risk: '这段 JavaScript 的写法本身危不危险？',
  site_exploitability: '这个站点真的能被利用吗？',
})[track] || '';
const trackMeaningLabel = verdict => ({
  risk_confirmed: '写法在交付的字节里，并且在隔离环境里复现了。这是代码风险，不是“这个站点能被利用”。',
  risk_suspected: '写法存在，但没有复现，或者复现的负面对照没保持干净。当作待复核线索。',
  not_a_risk: '没有找到危险写法，或者守卫盖住了通往 sink 的那条路径。',
  exploit_confirmed: '页面确实到达了 sink，效果也观测到了，同时匹配的负面对照保持干净。',
  exploit_likely: '页面确实到达了 sink，载荷也执行了：没有它不可能出现这个效果。这个目标没有匹配的负面对照，所以机制已证明，影响范围还没有界定。',
  exploit_unproven: '链条缺一段。标出的那一半没有执行，所以这不算任何一边的结论。',
  not_exploitable: '尝试过，效果没有发生。',
})[verdict] || '';

function field(parent, label, value, options = {}) {
  const row = document.createElement('div'); row.className = `detail-field${options.wide ? ' wide' : ''}`;
  const title = document.createElement('span'); title.textContent = label;
  const content = document.createElement('strong'); content.textContent = value || '未提供';
  if (options.mono) content.classList.add('mono');
  row.append(title, content); parent.append(row);
  return content;
}
// Workspaces are folders, and each one can be bound to several targets. A task belongs to the
// workspace that claims its origin; a task nobody claims is 未分组 rather than invented into
// a group. The list is fetched once per render from the desktop, which owns the file.
let workspaces = [];

async function loadWorkspaces() {
  try {
    const result = await window.__TAURI__.core.invoke('dsh_request', { method: 'workspaces-list', params: {} });
    workspaces = Array.isArray(result?.workspaces) ? result.workspaces : [];
  } catch { workspaces = []; }
}

function workspaceOf(task) {
  // A task filed under a workspace belongs there by that filing, whatever its target is.
  // Only an unfiled task falls back to the origin match, and only then to 未分组.
  if (task.workspace_id) {
    const filed = workspaces.find(w => w.id === task.workspace_id);
    if (filed) return filed;
  }
  const origin = String(task.target_origin || '');
  if (!origin) return null;
  let normalized = origin;
  try { normalized = new URL(origin).origin; } catch { /* keep raw */ }
  const owner = workspaces.find(w => Array.isArray(w.targets) && w.targets.includes(normalized));
  return owner || null;
}

// The sidebar shows a name a person can read, not a uuid. Until a task is renamed, the name is
// the target plus a short id so two tasks on the same fixture stay distinguishable.
// Relative age, the way a session list reads: 刚刚 / 5分钟 / 3小时 / 2天 / 11月6日.
function relativeAge(createdAt) {
  const then = Number(createdAt);
  if (!Number.isFinite(then) || then <= 0) return '';
  const seconds = Math.max(0, Math.floor(Date.now() / 1000 - then));
  if (seconds < 60) return '刚刚';
  if (seconds < 3600) return `${Math.floor(seconds / 60)}分钟`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)}小时`;
  if (seconds < 86400 * 30) return `${Math.floor(seconds / 86400)}天`;
  const d = new Date(then * 1000);
  return `${d.getMonth() + 1}月${d.getDate()}日`;
}

function taskTitle(task) {
  const renamed = titles.get(task.id);
  if (renamed) return renamed;
  if (typeof task.title === 'string' && task.title.trim()) return task.title.trim();
  const origin = String(task.target_origin || '');
  try {
    const url = new URL(origin);
    // Loopback: the port is the whole identity. Remote: the host, without the scheme.
    //
    // `www.` is dropped because it carries no information and eats the width the short id
    // needs: fifty rows all reading `www.kongfz.co...` are indistinguishable, which is what
    // the sidebar looked like before this changed.
    const bare = url.hostname.replace(/^www\./, '');
    const where = (url.hostname === '127.0.0.1' || url.hostname === 'localhost')
      ? `本地:${url.port || '80'}`
      : bare;
    // Two conversations on one host are indistinguishable without something else; the short
    // id is that something. Renaming removes it, because a name is better than an id.
    return `${where} · ${task.id.slice(0, 4)}`;
  } catch { return '未命名'; }
}

/**
 * One line that says what this task *is*, under its title.
 *
 * The title already carries the host (`kongfz.com · 98a9`), but a person scanning the
 * sidebar needs the other two facts: is it still running, and does it have a browser
 * session (i.e. a Chromium partition that could hold a login).  Without this the list
 * is a column of hostnames and nobody can tell a live investigation from a dead one.
 */
function taskMeta(task) {
  const bits = [];
  // Only what actually differs between rows belongs here. The old version printed
  // `网页调查 · 已创建 · 有浏览器会话` on every one of fifty rows -- three facts, none of
  // which told them apart, all of which ate the width the title needed.
  //
  // Status stays because a finished task and a live one are different things to open.
  // Lane stays only when it is not the common case, so the usual row is one short line.
  const status = statusLabel(task.status);
  if (status && status !== '已创建') bits.push(status);
  const lane = laneLabel(task.lane_mode);
  if (lane && lane !== '网页调查' && lane !== '类型不完整') bits.push(lane);
  // A website task with no origin has no Chromium partition, which is worth saying because
  // it means no login can exist. The positive case is the default and stays silent.
  if (task.lane_mode !== 'source_only' && !task.target_origin) bits.push('无浏览器会话');
  return bits.join(' · ');
}

// A small anchored menu for one conversation. It is built here rather than reusing the
// command palette: the palette is a search over commands, this is a fixed list of actions on
// one item, and merging them would make both worse.
let openMenu = null;
let openMenuAnchor = null;

function closeTaskMenu() {
  if (!openMenu) return;
  openMenu.remove();
  openMenu = null;
  if (openMenuAnchor) {
    openMenuAnchor.setAttribute('aria-expanded', 'false');
    openMenuAnchor.classList.remove('menu-open');
    openMenuAnchor = null;
  }
  document.removeEventListener('pointerdown', onMenuOutside, true);
  document.removeEventListener('keydown', onMenuKey, true);
}

function onMenuOutside(event) {
  if (openMenu && !openMenu.contains(event.target) && (!openMenuAnchor || !openMenuAnchor.contains(event.target))) {
    closeTaskMenu();
  }
}
function onMenuKey(event) { if (event.key === 'Escape') { event.preventDefault(); closeTaskMenu(); } }

function positionFloatingMenu(menu, anchorEl) {
  document.body.append(menu);
  const box = anchorEl.getBoundingClientRect();
  const size = menu.getBoundingClientRect();
  // Keep it on screen: below the button when there is room, above when there is not.
  const top = box.bottom + 6 + size.height > window.innerHeight
    ? Math.max(8, box.top - size.height - 6)
    : box.bottom + 6;
  menu.style.top = `${Math.round(top)}px`;
  menu.style.left = `${Math.round(Math.min(box.left, window.innerWidth - size.width - 12))}px`;
  openMenu = menu;
  openMenuAnchor = anchorEl;
  anchorEl.setAttribute('aria-expanded', 'true');
  anchorEl.classList.add('menu-open');
  document.addEventListener('pointerdown', onMenuOutside, true);
  document.addEventListener('keydown', onMenuKey, true);
}

function openWorkspaceMenu(anchorEl, workspace) {
  closeTaskMenu();
  const menu = document.createElement('div');
  menu.className = 'task-menu workspace-menu';
  menu.setAttribute('role', 'menu');

  const item = (iconSvg, label, run, options = {}) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'task-menu-item' + (options.danger ? ' danger' : '');
    button.setAttribute('role', 'menuitem');
    const ico = document.createElement('span');
    ico.className = 'menu-ico';
    ico.setAttribute('aria-hidden', 'true');
    ico.innerHTML = iconSvg;
    const name = document.createElement('span');
    name.className = 'menu-label';
    name.textContent = label;
    button.append(ico, name);
    button.addEventListener('click', () => { closeTaskMenu(); run(); });
    menu.append(button);
  };

  item(
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"><rect x="5.5" y="2.5" width="8" height="9.5" rx="1.4"/><path d="M10.5 12v1.2a1.3 1.3 0 0 1-1.3 1.3H3.8a1.3 1.3 0 0 1-1.3-1.3V6a1.3 1.3 0 0 1 1.3-1.3H5.5"/></svg>',
    '复制项目名称',
    () => { copyText(workspace.name || '', null); }
  );
  item(
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"><circle cx="8" cy="8" r="2.2"/><path d="M8 2v1.5M8 12.5V14M2 8h1.5M12.5 8H14M3.75 3.75l1.05 1.05M11.2 11.2l1.05 1.05M12.25 3.75l-1.05 1.05M4.8 11.2 3.75 12.25"/></svg>',
    '项目设置',
    () => { openWorkspaceSettingsDialog(workspace); }
  );
  item(
    '<svg viewBox="0 0 16 16" fill="none"><path d="M2 4.2c0-.66.54-1.2 1.2-1.2h3.1l1.2 1.3h5.3c.66 0 1.2.54 1.2 1.2v6.3c0 .66-.54 1.2-1.2 1.2H3.2c-.66 0-1.2-.54-1.2-1.2V4.2Z" fill="#facc15" stroke="#eab308" stroke-width="0.9"/><path d="M2.2 6h11.6v1.8H2.2z" fill="#38bdf8"/></svg>',
    '在文件管理器中显示',
    () => { void showWorkspaceInExplorer(workspace); }
  );
  item(
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"><path d="M3 4.5h10M6.2 4.5V3.1a.6.6 0 0 1 .6-.6h2.4a.6.6 0 0 1 .6.6v1.4M5 4.5l.6 8.2a1 1 0 0 0 1 .9h2.8a1 1 0 0 0 1-.9l.6-8.2M6.8 7v4.2M9.2 7v4.2"/></svg>',
    '删除项目',
    () => { void deleteWorkspace(workspace); },
    { danger: true }
  );

  positionFloatingMenu(menu, anchorEl);
}

async function showWorkspaceInExplorer(workspace) {
  if (!workspace?.path) return;
  try {
    await window.__TAURI__.core.invoke('dsh_request', {
      method: 'open-file-location', params: { path: workspace.path },
    });
  } catch (error) {
    taskStatus.hidden = false;
    taskStatus.textContent = `无法打开目录：${String(error?.message || error).slice(0, 120)}`;
  }
}

async function deleteWorkspace(workspace) {
  const title = workspace?.name || '工作区';
  if (!window.confirm(`从侧栏删除项目「${title}」？\n\n这只会移除项目分组与绑定配置，不会删除磁盘上的本地文件夹；关联会话将归入「未分组」。`)) return;
  try {
    await window.__TAURI__.core.invoke('dsh_request', {
      method: 'workspace-delete', params: { id: workspace.id },
    });
    collapsedWorkspaces.delete(workspace.id);
    saveSidebarState();
    window.dispatchEvent(new CustomEvent('bba-workspace-deleted', { detail: { id: workspace.id } }));
    await loadTasks(taskOffset);
  } catch (error) {
    window.alert('删除项目失败：' + String(error?.message || error).slice(0, 160));
  }
}

function openWorkspaceSettingsDialog(workspace) {
  if (!workspace?.id) return;
  document.getElementById('ws-settings-overlay')?.remove();

  const overlay = document.createElement('div');
  overlay.id = 'ws-settings-overlay';
  overlay.className = 'pp-overlay';

  const card = document.createElement('div');
  card.className = 'pp-dialog ws-settings-dialog';
  card.setAttribute('role', 'dialog');
  card.setAttribute('aria-modal', 'true');
  card.setAttribute('aria-label', '项目设置');

  const head = document.createElement('div');
  head.className = 'pp-dialog-head';
  const hTitle = document.createElement('strong');
  hTitle.textContent = '项目设置';
  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'pp-x';
  closeBtn.setAttribute('aria-label', '关闭');
  closeBtn.innerHTML = '<svg class="pp-ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>';
  head.append(hTitle, closeBtn);

  const body = document.createElement('div');
  body.className = 'ws-settings-body';

  const nameLabel = document.createElement('label');
  nameLabel.className = 'ws-settings-label';
  nameLabel.textContent = '项目名称';
  const nameInput = document.createElement('input');
  nameInput.type = 'text';
  nameInput.className = 'ws-settings-input';
  nameInput.maxLength = 80;
  nameInput.value = workspace.name || '';
  nameLabel.append(nameInput);

  const pathWrap = document.createElement('div');
  pathWrap.className = 'ws-settings-field';
  const pathTitle = document.createElement('div');
  pathTitle.className = 'ws-settings-label-text';
  pathTitle.textContent = workspace.exists === false ? '项目路径（目录不存在）' : '项目路径';
  const pathRow = document.createElement('div');
  pathRow.className = 'ws-settings-path-row';
  const pathVal = document.createElement('code');
  pathVal.className = 'ws-settings-path';
  pathVal.textContent = workspace.path || '';
  pathVal.title = workspace.path || '';
  const openDirBtn = document.createElement('button');
  openDirBtn.type = 'button';
  openDirBtn.className = 'pp-skip ws-settings-inline-btn';
  openDirBtn.textContent = '打开目录';
  openDirBtn.disabled = workspace.exists === false;
  openDirBtn.addEventListener('click', () => { void showWorkspaceInExplorer(workspace); });
  pathRow.append(pathVal, openDirBtn);
  pathWrap.append(pathTitle, pathRow);

  const targets = Array.isArray(workspace.targets) ? [...workspace.targets] : [];
  const targetsWrap = document.createElement('div');
  targetsWrap.className = 'ws-settings-field';
  const targetsTitle = document.createElement('div');
  targetsTitle.className = 'ws-settings-label-text';
  targetsTitle.textContent = '已绑定目标地址';
  const targetsList = document.createElement('div');
  targetsList.className = 'ws-settings-targets';
  const renderTargets = () => {
    targetsList.replaceChildren();
    if (!targets.length) {
      const empty = document.createElement('div');
      empty.className = 'ws-settings-empty';
      empty.textContent = '暂无绑定目标';
      targetsList.append(empty);
      return;
    }
    targets.forEach((origin, idx) => {
      const chip = document.createElement('span');
      chip.className = 'ws-settings-target-chip';
      const txt = document.createElement('span');
      txt.textContent = origin;
      const rm = document.createElement('button');
      rm.type = 'button';
      rm.setAttribute('aria-label', `移除目标 ${origin}`);
      rm.textContent = '×';
      rm.addEventListener('click', () => { targets.splice(idx, 1); renderTargets(); });
      chip.append(txt, rm);
      targetsList.append(chip);
    });
  };
  renderTargets();

  const targetAddRow = document.createElement('div');
  targetAddRow.className = 'ws-settings-target-add';
  const targetInput = document.createElement('input');
  targetInput.type = 'url';
  targetInput.className = 'ws-settings-input';
  targetInput.placeholder = '例如 http://127.0.0.1:8080';
  const targetAddBtn = document.createElement('button');
  targetAddBtn.type = 'button';
  targetAddBtn.className = 'pp-skip ws-settings-inline-btn';
  targetAddBtn.textContent = '添加';
  targetAddRow.append(targetInput, targetAddBtn);
  targetsWrap.append(targetsTitle, targetsList, targetAddRow);

  const errEl = document.createElement('div');
  errEl.className = 'ws-settings-error';
  errEl.hidden = true;

  const tryAddTarget = () => {
    const raw = targetInput.value.trim();
    if (!raw) return true;
    let parsed;
    try { parsed = new URL(raw); } catch {
      errEl.hidden = false; errEl.textContent = '目标地址无效，请输入完整 URL（如 http://127.0.0.1:8080）';
      return false;
    }
    if (!['http:', 'https:'].includes(parsed.protocol)) {
      errEl.hidden = false; errEl.textContent = '目标地址仅支持 HTTP 或 HTTPS';
      return false;
    }
    errEl.hidden = true;
    if (!targets.includes(parsed.origin)) targets.push(parsed.origin);
    targetInput.value = '';
    renderTargets();
    return true;
  };
  targetAddBtn.addEventListener('click', tryAddTarget);
  targetInput.addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); tryAddTarget(); }
  });

  body.append(nameLabel, pathWrap, targetsWrap, errEl);

  const foot = document.createElement('div');
  foot.className = 'pp-foot ws-settings-foot';
  const cancelBtn = document.createElement('button');
  cancelBtn.type = 'button';
  cancelBtn.className = 'pp-skip';
  cancelBtn.textContent = '取消';
  const saveBtn = document.createElement('button');
  saveBtn.type = 'button';
  saveBtn.className = 'pp-skip primary';
  saveBtn.textContent = '保存';
  foot.append(cancelBtn, saveBtn);

  card.append(head, body, foot);
  overlay.append(card);
  document.body.append(overlay);

  const close = () => {
    overlay.remove();
    document.removeEventListener('keydown', onKey, true);
  };
  const onKey = event => {
    if (event.key === 'Escape') { event.stopPropagation(); close(); }
  };
  document.addEventListener('keydown', onKey, true);
  closeBtn.addEventListener('click', close);
  cancelBtn.addEventListener('click', close);
  overlay.addEventListener('mousedown', event => { if (event.target === overlay) close(); });

  saveBtn.addEventListener('click', async () => {
    const nextName = nameInput.value.trim().slice(0, 80);
    if (!nextName) {
      errEl.hidden = false; errEl.textContent = '项目名称不能为空';
      nameInput.focus();
      return;
    }
    if (!tryAddTarget()) return;
    errEl.hidden = true;
    saveBtn.disabled = true;
    try {
      const res = await window.__TAURI__.core.invoke('dsh_request', {
        method: 'workspace-update',
        params: { id: workspace.id, name: nextName, targets },
      });
      const updated = res?.workspace || { ...workspace, name: nextName, targets };
      window.dispatchEvent(new CustomEvent('bba-workspace-updated', { detail: { workspace: updated } }));
      close();
      await loadTasks(taskOffset);
    } catch (error) {
      errEl.hidden = false;
      errEl.textContent = `保存失败：${String(error?.message || error).slice(0, 120)}`;
    } finally {
      saveBtn.disabled = false;
    }
  });
  nameInput.focus();
  nameInput.select();
}

function openTaskMenu(anchorEl, task) {
  closeTaskMenu();
  const menu = document.createElement('div');
  menu.className = 'task-menu';
  menu.setAttribute('role', 'menu');

  const item = (label, hint, run, options = {}) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'task-menu-item' + (options.danger ? ' danger' : '');
    button.setAttribute('role', 'menuitem');
    const name = document.createElement('span'); name.className = 'menu-label'; name.textContent = label;
    button.append(name);
    if (hint) { const h = document.createElement('span'); h.className = 'menu-hint'; h.textContent = hint; button.append(h); }
    button.addEventListener('click', () => { closeTaskMenu(); run(); });
    menu.append(button);
  };

  item(pinned.has(task.id) ? '取消置顶' : '置顶会话', pinned.has(task.id) ? '' : '排在列表最前', () => {
    if (pinned.has(task.id)) pinned.delete(task.id); else pinned.add(task.id);
    saveSidebarState();
    loadTasks(taskOffset);
  });
  item('重命名', '给这个会话起个名字', () => renameTask(task, anchorEl));
  item(archived.has(task.id) ? '恢复会话' : '归档会话', archived.has(task.id) ? '移回列表' : '从列表里收起，不删除', () => archiveTask(task));
  const isConversation = task.__kind === 'independent';
  item('复制完整对话（供 AI 分析）', '复制含工具轨迹的 Markdown 到剪贴板', async () => {
    try {
      const res = await window.__TAURI__.core.invoke('dsh_request', {
        method: 'conversation-export',
        params: {
          id: task.id,
          kind: isConversation ? 'independent' : 'task',
          title: taskTitle(task),
          mode: 'copy',
        },
      });
      if (!res?.ok) throw new Error(res?.error || 'export_failed');
      taskStatus.hidden = false;
      taskStatus.textContent = res.file_path
        ? `已复制完整对话，并同步到 ${res.file_path}`
        : '已复制完整对话（Markdown）到剪贴板';
    } catch (error) {
      window.alert('导出失败：' + String(error?.message || error).slice(0, 200));
    }
  });
  item('导出对话文件 (.md)', '另存为明文 Markdown / JSON', async () => {
    try {
      const res = await window.__TAURI__.core.invoke('dsh_request', {
        method: 'conversation-export',
        params: {
          id: task.id,
          kind: isConversation ? 'independent' : 'task',
          title: taskTitle(task),
          mode: 'save',
        },
      });
      if (res?.ok && res.file_path) {
        taskStatus.hidden = false;
        taskStatus.textContent = `已导出到 ${res.file_path}`;
      }
    } catch (error) {
      window.alert('导出失败：' + String(error?.message || error).slice(0, 200));
    }
  });
  item('打开可读对话目录', '打开 readable-transcripts 文件夹', async () => {
    try {
      await window.__TAURI__.core.invoke('dsh_request', { method: 'readable-transcripts-open', params: {} });
    } catch (error) {
      window.alert('打开目录失败：' + String(error?.message || error).slice(0, 200));
    }
  });
  item('复制对话 ID', task.id, () => copyText(task.id, null));

  // Permanent delete. Archive only hides the row; this removes the encrypted file, and the
  // operator has to say yes twice because there is no undo.
  //
  // The menu serves both kinds of row: a task (which has a Chromium partition and a record
  // in the audit service) and an independent conversation (a file under conversations-v1).
  // They are deleted through different calls, so the branch is on the row's kind, not on
  // whether some field happens to be present.
  item('永久删除', isConversation ? '从磁盘删除，无法恢复' : '删除任务与浏览器分区', () => {
    if (isConversation) void deleteConversation(task);
    else void deleteTask(task);
  }, { danger: true });

  positionFloatingMenu(menu, anchorEl);
}

function renameTask(task, anchorEl) {
  const row = anchorEl?.closest('.task-row');
  const button = row?.querySelector('.task-item');
  if (!row || !button || row.querySelector('.task-rename-input')) return;
  const input = document.createElement('input');
  input.className = 'task-rename-input'; input.type = 'text'; input.maxLength = 80;
  input.value = taskTitle(task); input.setAttribute('aria-label', '会话名称');
  button.style.display = 'none'; anchorEl.style.display = 'none'; row.append(input);
  let finished = false;
  const finish = save => {
    if (finished) return;
    finished = true;
    const name = input.value.trim().slice(0, 80);
    input.remove(); button.style.display = ''; anchorEl.style.display = '';
    if (save && name && name !== taskTitle(task)) {
      titles.set(task.id, name); saveSidebarState(); void loadTasks(taskOffset);
    } else button.focus();
  };
  input.addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.isComposing) { event.preventDefault(); finish(true); }
    else if (event.key === 'Escape') { event.preventDefault(); finish(false); }
  });
  input.addEventListener('blur', () => finish(true));
  input.focus(); input.select();
}

function archiveTask(task) {
  if (archived.has(task.id)) archived.delete(task.id); else archived.add(task.id);
  saveSidebarState();
  loadTasks(taskOffset);
}

// Permanent delete of an independent conversation: the encrypted file goes away.
//
// Two confirmations, because there is no undo and no trash. The second one names the title,
// so a mis-click on the wrong row is caught before the file is gone.
async function deleteConversation(conversation) {
  const title = taskTitle(conversation);
  if (!window.confirm(`永久删除会话「${title}」？\n\n这会从磁盘删除这条会话的记录，无法恢复。`)) return;
  try {
    const result = await window.__TAURI__.core.invoke('dsh_request', {
      method: 'conversation-delete', params: { id: conversation.id },
    });
    if (result?.state !== 'deleted' && result?.state !== 'missing') {
      throw new Error(result?.state || 'conversation_not_deleted');
    }
    // Drop it from the sidebar's local flags too, or a stale pin/archive entry keeps the id
    // around and the next list() has nothing to attach it to.
    pinned.delete(conversation.id);
    archived.delete(conversation.id);
    titles.delete(conversation.id);
    saveSidebarState();
    window.dispatchEvent(new Event('bba-conversations-changed'));
  } catch (error) {
    window.alert('删除失败：' + String(error?.message || error).slice(0, 200));
  }
}

// Permanent delete of a task: the record and its Chromium partition both go.
//
// Same call the task picker's ✕ makes, so there is one delete path for tasks rather than
// two that could drift.
async function deleteTask(task) {
  const title = taskTitle(task);
  if (!window.confirm(`永久删除任务「${title}」？\n\n`
    + '这会删除任务记录，并清除它的浏览器分区（登录态会一起消失）。\n不可撤销。')) return;
  try {
    await window.__TAURI__.core.invoke('dsh_request', {
      method: 'task-delete', params: { task_id: task.id },
    });
    pinned.delete(task.id);
    archived.delete(task.id);
    titles.delete(task.id);
    saveSidebarState();
    window.dispatchEvent(new Event('bba-binding-cleared'));
    window.dispatchEvent(new Event('bba-conversations-changed'));
    void loadTasks(taskOffset);
  } catch (error) {
    window.alert('删除失败：' + taskError(error));
  }
}

function taskError(error) {
  const code = String(error);
  return ({ task_service_unavailable: '本机任务服务不可用', task_service_exited: '任务服务已退出，可尝试恢复', task_service_closed: '任务服务已关闭，可尝试恢复', task_service_busy: '请先停止运行、断开内核并关闭调查现场', task_service_not_failed: '任务服务没有处于可恢复状态', task_service_cleanup_failed: '旧任务连接未能清理，请重启工作台', task_service_stale_contract: '任务服务版本不兼容，无法读取', task_api_origin_conflict: '任务服务地址与内核服务地址不一致，请检查启动配置', task_api_origin_invalid: '本机任务服务地址无效', task_list_incomplete: '任务列表不完整' })[code] || `读取失败：${code.slice(0, 120)}`;
}

async function loadTasks(offset = 0) {
  if (!window.__TAURI__?.core) { taskStatus.textContent = '桌面桥接不可用'; return; }
  const generation = ++listGeneration;
  // Pure conversation + project sidebar: no legacy "audit task" rows.
  await loadWorkspaces();
  if (generation !== listGeneration) return;
  previousTasks.disabled = true; nextTasks.disabled = true;
  refreshTasks.disabled = true;
  taskStatus.textContent = ''; taskStatus.hidden = true;
  recoverTasks.hidden = true;
  taskList.textContent = '';
  try {
    const groups = new Map();
    if (!searchQuery && !showArchived) {
      for (const workspace of workspaces) groups.set(workspace.id, { workspace });
    }
    groups.set('__ungrouped__', { workspace: null });
    for (const [key, group] of groups) {
      const { workspace: owner } = group;
      const workspace = owner?.name || '未分组';
      const head = document.createElement('div');
      head.className = 'workspace-head';
      head.dataset.workspaceId = key;
      const toggle = document.createElement('button'); toggle.type = 'button'; toggle.className = 'workspace-toggle';
      const list = document.createElement('div'); list.className = 'workspace-items';
      list.dataset.workspaceId = key;
      list.hidden = !searchQuery && !showArchived && collapsedWorkspaces.has(key);
      toggle.setAttribute('aria-expanded', String(!list.hidden));
      toggle.setAttribute('aria-label', `${workspace}，${list.hidden ? '已收起' : '已展开'}`);
      const icon = document.createElement('span'); icon.className = 'workspace-folder'; icon.setAttribute('aria-hidden', 'true');
      icon.innerHTML = '<svg class="ico" viewBox="0 0 16 16"><path d="M2 4.2h4l1.3 1.6H14v6.2a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V4.2Z"/></svg>';
      const name = document.createElement('span'); name.className = 'workspace-name';
      name.textContent = workspace;
      if (owner) toggle.title = `${owner.path}${owner.exists === false ? '（文件夹不存在）' : ''}`;
      toggle.append(icon, name);
      toggle.addEventListener('click', () => {
        if (owner) window.dispatchEvent(new CustomEvent('bba-workspace-selected', { detail: { workspace: owner } }));
        list.hidden = !list.hidden;
        if (list.hidden) collapsedWorkspaces.add(key); else collapsedWorkspaces.delete(key);
        toggle.setAttribute('aria-expanded', String(!list.hidden));
        toggle.setAttribute('aria-label', `${workspace}，${list.hidden ? '已收起' : '已展开'}`);
        saveSidebarState();
      });
      const count = document.createElement('span'); count.className = 'workspace-count';
      count.textContent = '0';
      count.title = '会话数量';
      const add = document.createElement('button');
      add.type = 'button'; add.className = 'workspace-new';
      add.setAttribute('aria-label', `在 ${workspace} 里新建会话`);
      add.title = '新建会话';
      add.innerHTML = '<svg class="ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3.2v9.6M3.2 8h9.6"/></svg>';
      add.addEventListener('click', event => {
        event.stopPropagation();
        window.dispatchEvent(new CustomEvent('bba-new-session', { detail: { workspace: owner || null } }));
      });
      add.hidden = showArchived;
      if (owner) {
        const more = document.createElement('button');
        more.type = 'button'; more.className = 'workspace-more';
        more.setAttribute('aria-label', `${workspace} 项目操作`);
        more.setAttribute('aria-haspopup', 'menu');
        more.setAttribute('aria-expanded', 'false');
        more.title = '项目操作';
        more.innerHTML = '<svg class="ico" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="3.5" r="1.15" fill="currentColor" stroke="none"/><circle cx="8" cy="8" r="1.15" fill="currentColor" stroke="none"/><circle cx="8" cy="12.5" r="1.15" fill="currentColor" stroke="none"/></svg>';
        more.addEventListener('click', event => {
          event.stopPropagation();
          if (openMenu && openMenuAnchor === more) { closeTaskMenu(); return; }
          openWorkspaceMenu(more, owner);
        });
        more.hidden = showArchived;
        head.append(toggle, count, more, add);
      } else {
        head.append(toggle, count, add);
      }
      taskList.append(head, list);
      const empty = document.createElement('div'); empty.className = 'workspace-empty';
      empty.textContent = '暂无会话'; list.append(empty);
    }
  } finally {
    if (generation === listGeneration) {
      refreshTasks.disabled = false;
      paintActiveConversation();
      await loadIndependentConversations();
    }
  }
}
recoverTasks.addEventListener('click', async () => {
  recoverTasks.disabled = true; taskStatus.textContent = '正在恢复任务服务…';
  try {
    await window.__TAURI__.core.invoke('dsh_request', { method: 'task-service-recover', params: {} });
    recoverTasks.hidden = true;
    await loadTasks();
  } catch (error) { taskStatus.textContent = taskError(error); }
  finally { recoverTasks.disabled = false; }
});
previousTasks.addEventListener('click', () => loadTasks(Math.max(0, taskOffset - 50)));
nextTasks.addEventListener('click', () => loadTasks(nextTaskOffset));

function copyText(text, button, okLabel = '已复制') {
  const show = label => { if (button) { const old = button.textContent; button.textContent = label; setTimeout(() => { button.textContent = old; }, 1600); } };
  const done = () => show(okLabel);
  const failed = () => show('复制失败');
  if (navigator.clipboard?.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done, failed));
  } else fallbackCopy(text, done, failed);
}
function fallbackCopy(text, done, failed) {
  const area = document.createElement('textarea'); area.value = text; area.setAttribute('readonly', '');
  area.style.position = 'fixed'; area.style.opacity = '0'; document.body.append(area); area.select();
  try { if (document.execCommand('copy')) done(); else failed(); } catch { failed(); }
  area.remove();
}

function evidenceSummary(task, report) {
  const tracks = report.structured_effect_assessment?.finding_tracks;
  return [
    `任务 ${task.id}`,
    `类型 ${laneLabel(task.lane_mode)} · 状态 ${statusLabel(task.status)}`,
    task.target_origin ? `目标 ${task.target_origin}` : '目标 未提供',
    tracks ? `判定 ${trackHeadlineLabel(tracks.headline)}` : `判定 ${report.badge || stateLabel(report.state)}`,
    tracks ? `代码风险 ${trackVerdictLabel(tracks.tracks.code_risk.verdict)}` : '',
    tracks ? `站点可利用 ${trackVerdictLabel(tracks.tracks.site_exploitability.verdict)}` : '',
    `生产漏洞 ${report.productionFinding || '未确认'}`,
    `模型准确率 ${report.accuracy || '未评估'}`,
    `适用范围 ${report.scope || '未提供'}`,
    `fresh reset ${report.freshReset === true ? '是' : report.freshReset === false ? '否' : '未提供'}`,
    `阴性违例 ${Number.isSafeInteger(report.negativeViolations) ? report.negativeViolations : '未提供'}`,
    `证据数量 ${Number.isSafeInteger(report.evidenceCount) && report.evidenceCount >= 0 ? report.evidenceCount : '未提供'}`,
    report.location ? `定位 ${report.location}` : '',
    report.repository?.selectionSha256 ? `源码快照 SHA-256 ${report.repository.selectionSha256}` : '',
  ].filter(Boolean).join('\n');
}

function renderFindingTracks(parent, tracks) {
  if (!tracks || !tracks.tracks) return null;
  const card = document.createElement('section'); card.className = 'tracks-card';
  const header = document.createElement('div'); header.className = 'tracks-head';
  const title = document.createElement('strong'); title.textContent = '两条判定';
  const badge = document.createElement('span');
  badge.className = `badge badge-${trackHeadlineTone(tracks.headline)}`;
  badge.textContent = trackHeadlineLabel(tracks.headline);
  header.append(title, badge); card.append(header);

  const summary = document.createElement('p'); summary.className = 'tracks-summary';
  summary.textContent = trackSummaryLabel(tracks.headline) || tracks.summary || ''; card.append(summary);

  const grid = document.createElement('div'); grid.className = 'tracks-grid';
  for (const key of ['code_risk', 'site_exploitability']) {
    const track = tracks.tracks[key]; if (!track) continue;
    const row = document.createElement('div'); row.className = 'track-row';
    const name = document.createElement('div'); name.className = 'track-name';
    name.textContent = key === 'code_risk' ? '代码风险' : '站点可利用性';
    const verdict = document.createElement('div'); verdict.className = 'track-verdict';
    verdict.textContent = trackVerdictLabel(track.verdict);
    // A risk is never shown with the same weight as a confirmed exploit.
    verdict.classList.add(track.is_vulnerability_claim ? 'is-claim' : 'is-not-claim');
    const question = document.createElement('div'); question.className = 'track-question';
    question.textContent = trackQuestionLabel(key) || track.question || '';
    row.append(name, verdict, question);

    const meaning = document.createElement('div'); meaning.className = 'track-meaning';
    meaning.textContent = trackMeaningLabel(track.verdict) || '';
    if (meaning.textContent) row.append(meaning);

    const halves = document.createElement('div'); halves.className = 'track-halves';
    for (const half of ['white_box', 'black_box']) {
      const state = (track.halves || {})[half];
      const chip = document.createElement('span');
      chip.className = `half-chip half-${state || 'not_performed'}`;
      chip.textContent = `${halfLabel(half)} ${state === 'observed' ? '已观测' : '未执行'}`;
      halves.append(chip);
    }
    if (track.halves && track.halves.matched_negative_clean === false) {
      const bad = document.createElement('span'); bad.className = 'half-chip half-failed';
      bad.textContent = '负面对照未保持干净'; halves.append(bad);
    }
    row.append(halves);

    // A confirmed finding carries what a reviewer needs to re-run it: the exact input, the
    // steps, and the hashes that bind the claim to bytes. A suspicion carries nothing, and
    // says so -- an empty evidence block is more honest than a plausible-looking one.
    const ev = track.evidence;
    if (ev && ev.state === 'provided') {
      const box = document.createElement('div'); box.className = 'track-evidence';
      const head = document.createElement('div'); head.className = 'evidence-head';
      head.textContent = key === 'site_exploitability' ? '攻击载荷与步骤' : '复现载荷与步骤';
      box.append(head);

      if (ev.payload) {
        const pl = document.createElement('div'); pl.className = 'evidence-payload';
        const label = document.createElement('span'); label.className = 'evidence-label'; label.textContent = '载荷';
        const code = document.createElement('code'); code.textContent = ev.payload;
        pl.append(label, code); box.append(pl);
      }

      if (Array.isArray(ev.steps) && ev.steps.length) {
        const ol = document.createElement('ol'); ol.className = 'evidence-steps';
        for (const step of ev.steps) {
          const li = document.createElement('li'); li.textContent = step; ol.append(li);
        }
        box.append(ol);
      }

      const hashes = ev.hashes || {};
      const keys = Object.keys(hashes);
      if (keys.length) {
        const dl = document.createElement('div'); dl.className = 'evidence-hashes';
        for (const k of keys) {
          const line = document.createElement('div'); line.className = 'evidence-hash';
          const label = document.createElement('span'); label.className = 'evidence-label'; label.textContent = hashLabel(k);
          const val = document.createElement('code'); val.textContent = String(hashes[k]);
          line.append(label, val); dl.append(line);
        }
        box.append(dl);
      }
      row.append(box);
    } else if (ev && ev.state === 'not_provided') {
      const note = document.createElement('div'); note.className = 'track-evidence-empty';
      note.textContent = '未确认，因此没有可复现的载荷。';
      row.append(note);
    }

    if (Array.isArray(track.missing) && track.missing.length) {
      const missing = document.createElement('div'); missing.className = 'track-missing';
      missing.textContent = `缺：${track.missing.map(halfLabel).join('、')}`;
      row.append(missing);
    }
    grid.append(row);
  }
  card.append(grid);

  const note = document.createElement('p'); note.className = 'tracks-note';
  note.textContent = '代码风险不等于站点漏洞。一条轨道只完成一半时，缺的那一半会写出来，不会向上取整。';
  card.append(note);
  parent.append(card);
  return card;
}

function renderBoundary(parent, task, report) {
  const card = document.createElement('section'); card.className = 'boundary-card';
  const header = document.createElement('div'); header.className = 'boundary-head';
  const title = document.createElement('strong'); title.textContent = '证据边界';
  const badge = document.createElement('span'); badge.className = `badge badge-${report.state || 'incomplete'}`; badge.textContent = report.badge || stateLabel(report.state);
  header.append(title, badge); card.append(header);
  const summary = document.createElement('p'); summary.textContent = report.summary || '缺少报告字段，不能判断。'; card.append(summary);
  const grid = document.createElement('div'); grid.className = 'boundary-grid';
  // The shared presentation returns full sentences ("生产漏洞：未确认"); the
  // boundary grid already supplies the label, so show the verdict alone.
  const withoutLabel = (value, label) => typeof value === 'string'
    ? value.replace(new RegExp(`^${label}[：:]\\s*`), '') : value;
  field(grid, '生产漏洞', withoutLabel(report.productionFinding, '生产漏洞') || '未确认');
  field(grid, '模型准确率', withoutLabel(report.accuracy, '模型准确率') || '未评估');
  field(grid, '适用范围', report.scope); field(grid, 'fresh reset', report.freshReset === true ? '是' : report.freshReset === false ? '否' : '未提供');
  field(grid, '阴性违例', Number.isSafeInteger(report.negativeViolations) ? String(report.negativeViolations) : '未提供');
  field(grid, '证据数量', Number.isSafeInteger(report.evidenceCount) && report.evidenceCount >= 0 ? String(report.evidenceCount) : '未提供');
  card.append(grid);
  const note = document.createElement('p'); note.className = 'boundary-note';
  note.textContent = report.state === 'confirmed'
    ? '这是隔离评估中的 typed 正负对照结果，只适用于本次评估；不是生产漏洞结论，也不代表模型准确率。'
    : '候选与静态线索不是漏洞确认；没有同一任务的独立正负对照时，生产漏洞保持未确认。';
  card.append(note);
  parent.append(card);
}

function renderProfessional(parent, report) {
  const details = document.createElement('details'); details.className = 'professional-details';
  const summary = document.createElement('summary'); summary.textContent = '查看专业细节'; details.append(summary);
  const note = document.createElement('p'); note.textContent = '展开查看定位线索、影响与根因边界、证据哈希和覆盖范围。'; details.append(note);
  const grid = document.createElement('div'); grid.className = 'detail-grid';
  field(grid, '影响', report.impact, { wide: true });
  field(grid, '根因', report.rootCause, { wide: true });
  field(grid, '修复边界', report.remediation, { wide: true });
  field(grid, '定位状态', report.location);
  if (report.target) field(grid, '目标来源', report.target, { wide: true });
  details.append(grid);
  if (Array.isArray(report.dataflowDetails) && report.dataflowDetails.length) {
    const heading = document.createElement('h4'); heading.textContent = '静态路径候选'; details.append(heading);
    const explanation = document.createElement('p'); explanation.textContent = '候选仅描述静态线索，不能证明可达性或漏洞。'; details.append(explanation);
    const list = document.createElement('ul'); list.className = 'evidence-list';
    for (const row of report.dataflowDetails) {
      const item = document.createElement('li');
      const text = document.createElement('span'); text.textContent = `${row.summary} · ${row.method}`;
      item.append(text); list.append(item);
    }
    details.append(list);
  }
  if (Array.isArray(report.lanes) && report.lanes.length) {
    const heading = document.createElement('h4'); heading.textContent = '分道证据'; details.append(heading);
    const table = document.createElement('table'); table.className = 'lane-table';
    const head = document.createElement('tr');
    for (const label of ['分道', '期望', '条数']) { const th = document.createElement('th'); th.textContent = label; head.append(th); }
    table.append(head);
    for (const lane of report.lanes) {
      const row = document.createElement('tr');
      for (const value of [lane.label, lane.expected, String(lane.count)]) { const td = document.createElement('td'); td.textContent = value; row.append(td); }
      table.append(row);
    }
    details.append(table);
  }
  if (Array.isArray(report.evidence) && report.evidence.length) {
    const heading = document.createElement('h4'); heading.textContent = '证据引用'; details.append(heading);
    const list = document.createElement('ul'); list.className = 'evidence-list mono-list';
    for (const row of report.evidence) {
      const item = document.createElement('li'); item.textContent = `${row.laneLabel} #${row.replay} · action ${row.actionId} · ${row.evidenceHash}…`;
      list.append(item);
    }
    details.append(list);
  }
  parent.append(details);
  return details;
}

function renderRepository(parent, task, report) {
  if (!['source_only', 'joined'].includes(task.lane_mode)) return;
  const repo = report.repository;
  const evidence = document.createElement('section'); evidence.className = 'report-summary';
  const h = document.createElement('h3'); h.textContent = '本地源码分析（历史记录）'; evidence.append(h);
  if (repo?.state === 'static_candidates') {
    const note = document.createElement('p'); note.textContent = '以下是静态候选，不代表漏洞确认或运行时可达。'; evidence.append(note);
    const grid = document.createElement('div'); grid.className = 'detail-grid';
    field(grid, '已选文件', String(repo.selectedFileCount));
    field(grid, '数据流候选 / 规则候选', `${repo.taintCount} / ${repo.logicCount}`);
    field(grid, '覆盖状态', repo.coverage);
    field(grid, '搜索截断', repo.truncated ? '是' : '否');
    field(grid, '分析阶段省略的候选', String(repo.omittedCount));
    field(grid, '摘要未列出的候选引用', String(repo.omittedRefs));
    const sha = field(grid, '源码快照 SHA-256', repo.selectionSha256, { mono: true, wide: true });
    sha.title = repo.selectionSha256;
    evidence.append(grid);
  } else {
    const note = document.createElement('p'); note.textContent = repo?.state === 'not_observed' ? '尚无源码分析记录。' : '源码分析记录不完整或与任务版本不一致。'; evidence.append(note);
  }
  parent.append(evidence);
}

function renderWebObservations(parent, task, report) {
  if (!['website_only', 'joined'].includes(task.lane_mode)) return;
  const section = document.createElement('section'); section.className = 'report-summary';
  const heading = document.createElement('h3'); heading.textContent = '网页观察记录'; section.append(heading);
  const note = document.createElement('p'); note.textContent = '以下是任务中已有的浏览器观测摘要，不代表漏洞确认，也不包含网站后端源码。'; section.append(note);
  const grid = document.createElement('div'); grid.className = 'detail-grid';
  const source = report.webObservations?.source;
  if (source?.state === 'observed') {
    field(grid, '源码采集次数', String(source.captureCount));
    field(grid, '最近一次已记录脚本 / 已报告遗漏', `${source.scriptCount} / ${source.omittedScriptCount}`);
    field(grid, '最近一次覆盖', ({ partial: '部分覆盖', parsed_main_frame_scripts: '已解析的主框架脚本', unknown: '未知' })[source.coverage] || '未知');
    field(grid, '采集来源', ({ desktop_dom_and_cdp_main_frame_scripts: '桌面浏览器观测',
      container_cdp_dom_and_network_partial: '容器浏览器观测', unknown: '未提供' })[source.collector] || '未提供');
    if (source.coverage === 'partial' || source.coverage === 'unknown')
      field(grid, '覆盖范围说明', '遗漏数量仅统计采集器已报告的项目，不能代表未观察到的全部脚本。');
    if (source.truncated) field(grid, '采集记录', '仅保留最近部分摘要');
  } else field(grid, '网页源码', source?.state === 'not_observed' ? '尚无观测记录' : '记录不完整');
  const http = report.webObservations?.http;
  if (http?.state === 'observed') {
    field(grid, 'HTTP 观测次数', String(http.observationCount));
    if (http.truncated) field(grid, 'HTTP 记录', `摘要包含最近 ${http.includedCount} 条`);
  } else field(grid, 'HTTP 记录', http?.state === 'not_observed' ? '尚无观测记录' : '记录不完整');
  section.append(grid);
  if (source?.state === 'observed' && Array.isArray(source.references) && source.references.length) {
    const title = document.createElement('h4'); title.textContent = '静态语法位置（最多 12 条）'; section.append(title);
    const explanation = document.createElement('p'); explanation.textContent = '位置来自已观察脚本的静态语法分析；不证明数据流或漏洞。脚本以哈希前 12 位区分。'; section.append(explanation);
    const labels = { dom_markup_write: '页面标记写入', dom_text_write: '页面文本写入', prototype_member_write: '原型成员写入',
      dom_markup_call: '页面标记调用', document_markup_call: '文档标记调用', dynamic_code_call: '动态代码调用',
      dynamic_function_constructor: '动态函数构造' };
    const table = document.createElement('table'); table.className = 'lane-table';
    const head = document.createElement('tr');
    for (const label of ['类型', '脚本哈希', '行：列']) { const th = document.createElement('th'); th.textContent = label; head.append(th); }
    table.append(head);
    for (const item of source.references) {
      const row = document.createElement('tr');
      for (const value of [labels[item.category] || '未知', item.sourceHash, `${item.line}：${item.column}`]) {
        const td = document.createElement('td'); td.textContent = value; row.append(td);
      }
      table.append(row);
    }
    section.append(table);
  }
  if (http?.state === 'observed' && Array.isArray(http.rows) && http.rows.length) {
    const title = document.createElement('h4'); title.textContent = '最近 HTTP 记录（最多 12 条）'; section.append(title);
    const explanation = document.createElement('p'); explanation.textContent = '路径以段和脚本类型概括，不展示参数、正文或原始路径。'; section.append(explanation);
    const table = document.createElement('table'); table.className = 'lane-table';
    const head = document.createElement('tr');
    for (const label of ['方法', '状态', '路径概况', '类型']) { const th = document.createElement('th'); th.textContent = label; head.append(th); }
    table.append(head);
    for (const item of http.rows) {
      const row = document.createElement('tr');
      for (const value of [item.method, item.status === null ? '未提供' : String(item.status), item.path, item.type]) {
        const td = document.createElement('td'); td.textContent = value; row.append(td);
      }
      table.append(row);
    }
    section.append(table);
  }
  parent.append(section);
}

// Bind the conversation to a task. Extracted from the button handler so opening a
// conversation can do the same thing: the transcript needs a task id to be saved under, and
// a second click to supply it is a click that silently loses the conversation.
function bindToTask(id, target = '') {
  const generation = bindingGeneration;
  bindingsPending++;
  window.dispatchEvent(new CustomEvent('bba-binding-pending', { detail: { pending: true } }));
  // Binding mutates the desktop's active task and browser scope. Queue it rather than merely
  // hiding late replies: otherwise an older, slower request can leave the backend on that task.
  const operation = bindingQueue.then(async () => {
    if (generation !== bindingGeneration) return false;
    if (boundTaskId === id) return true;
    try {
      const bound = await window.__TAURI__.core.invoke('dsh_request', { method: 'task-bind', params: { id } });
      if (generation !== bindingGeneration || bound?.id !== id) return false;
      boundTaskId = id;
      window.dispatchEvent(new CustomEvent('bba-task-binding', { detail: { id,
        target: target || bound?.target_origin || '' } }));
      if (typeof refreshCurrentBinding === 'function' && refreshCurrentBinding) refreshCurrentBinding();
      return true;
    } catch { return false; }
  });
  bindingQueue = operation.catch(() => false);
  return operation.finally(() => {
    bindingsPending--;
    window.dispatchEvent(new CustomEvent('bba-binding-pending', { detail: { pending: bindingsPending > 0 } }));
  });
}

async function openTask(id, workspace = null) {
  return window.BBAConversation.openLegacy(async () => {
  const bindingResult = await bindToTask(id);
  if (!bindingResult) {
    taskStatus.hidden = false;
    taskStatus.textContent = '未能打开对话，当前内容已保留。请检查连接或等待当前操作结束后重试。';
    return;
  }
  if (workspace) window.dispatchEvent(new CustomEvent('bba-workspace-default', { detail: { workspace } }));
  window.dispatchEvent(new Event('bba-conversation-panel-reset'));
  const generation = ++taskGeneration;
  refreshCurrentBinding = null;
  // Opening a conversation binds it. A conversation without a task has nowhere to keep its
  // transcript, so the old behaviour -- open the detail, then press a second button to bind --
  // meant a reader could talk for an hour and have nothing saved. One click, one binding.
  // Open the browser, not the evidence tab. Binding a task is the moment the operator
  // wants to see that task's page, and `syncBounds` only pushes a rectangle while the
  // browser tab is selected -- so opening evidence here left the native view at 0x0 and
  // the page never painted. Evidence is one click away and stays where it belongs.
  window.BBAPanel?.open('browser');
  setTimeout(() => window.BBABrowser?.syncBounds?.(), 60);
  setTimeout(() => window.BBABrowser?.syncBounds?.(), 400);
  const placeholder = document.getElementById('surface-placeholder');
  if (placeholder) placeholder.hidden = true;
  // 只填内容，不改可见性。
  //
  // 这里原来是 `taskDetail.hidden = false`，直接把证据面板显示出来 —— 而上面刚
  // 调过 `open('browser')`。两个 panel-view 同时可见，浏览器被挤到右边一条，
  // 左边还挂着「对话详情」。哪个视图可见只由 setTab 决定，渲染函数不该抢这个
  // 权力：它连当前是哪个 tab 都不知道。
  taskDetail.textContent = '正在读取任务…';
  window.BBAPanel?.setEvidenceBadge('…');
  try {
    const result = await window.__TAURI__.core.invoke('dsh_request', { method: 'task-detail', params: { id } });
    if (generation !== taskGeneration) return;
    lastDetail = result;
    window.BBAPanel?.setRaw(result, '任务投影');
    taskDetail.textContent = '';
    const title = document.createElement('h2'); title.textContent = '对话详情'; taskDetail.append(title);
    const bindingNotice = document.createElement('p');
    bindingNotice.className = 'task-binding-notice';
    bindingNotice.setAttribute('role', 'status');
    bindingNotice.textContent = '正在打开对话…';
    taskDetail.append(bindingNotice);
    const meta = document.createElement('div'); meta.className = 'detail-grid';
    field(meta, '对话 ID', result.task.id, { mono: true, wide: true });
    field(meta, '类型', laneLabel(result.task.lane_mode));
    field(meta, '状态', statusLabel(result.task.status));
    field(meta, '目标', result.task.target_origin);
    field(meta, '记录', result.task.completeness === 'complete' ? '完整' : '字段不完整');
    taskDetail.append(meta);

    if (result.task.authorizedScope?.state === 'available') {
      const scope = result.task.authorizedScope;
      const heading = document.createElement('h3'); heading.textContent = '已保存的调查范围'; taskDetail.append(heading);
      const scopeNote = document.createElement('p'); scopeNote.className = 'detail-note';
      scopeNote.textContent = '以下是任务保存的范围设置。调查浏览器尚未启用，不能据此认为已执行范围限制。'; taskDetail.append(scopeNote);
      const scopeGrid = document.createElement('div'); scopeGrid.className = 'detail-grid';
      field(scopeGrid, '内网或特殊地址', scope.allowPrivateNetwork ? '已确认允许' : '未允许');
      field(scopeGrid, '请求上限', String(scope.maxRequests));
      field(scopeGrid, '页面深度上限', String(scope.maxDepth));
      field(scopeGrid, '重定向上限', String(scope.maxRedirects));
      field(scopeGrid, '排除路径数量', String(scope.excludedPathCount));
      taskDetail.append(scopeGrid);
    } else if (result.task.authorizedScope?.state === 'incomplete') {
      const scopeNote = document.createElement('p'); scopeNote.className = 'detail-note';
      scopeNote.textContent = '调查范围记录不完整或与目标不一致，请重新核对。'; taskDetail.append(scopeNote);
    }

    const actions = document.createElement('div'); actions.className = 'task-actions';
    const copy = document.createElement('button'); copy.type = 'button'; copy.id = 'copy-evidence'; copy.className = 'ghost-button';
    copy.textContent = '复制证据摘要';
    copy.addEventListener('click', () => copyText(evidenceSummary(result.task, result.report || {}), copy));
    actions.append(copy);
    taskDetail.append(actions);

    // Keep the finding and its boundary in view first. Task identifiers, scope and binding
    // controls remain available together, without pushing the result below the fold.
    const taskInfo = document.createElement('details'); taskInfo.className = 'task-info';
    const taskInfoTitle = document.createElement('summary'); taskInfoTitle.textContent = '对话信息';
    taskInfo.append(taskInfoTitle);
    while (taskDetail.children.length > 2) taskInfo.append(taskDetail.children[2]);
    bindingNotice.remove();

    const report = result.report || { state: 'incomplete', title: '报告不完整', summary: '缺少报告字段，不能判断。' };
    const tracks = report.structured_effect_assessment?.finding_tracks;
    window.BBAPanel?.setEvidenceBadge(tracks ? trackHeadlineLabel(tracks.headline) : (report.badge || stateLabel(report.state)));
    // The two tracks go first: they answer the question the customer asked, and the evidence
    // boundary below is the caveat, not the headline.
    renderFindingTracks(taskDetail, tracks);
    renderBoundary(taskDetail, result.task, report);
    const professional = renderProfessional(taskDetail, report);
    renderWebObservations(professional, result.task, report);
    renderRepository(professional, result.task, report);
    if (report.title) {
      const heading = document.createElement('h3'); heading.className = 'section-heading'; heading.textContent = report.title;
      taskDetail.insertBefore(heading, taskDetail.querySelector('.boundary-card'));
    }
    taskDetail.append(taskInfo);
  } catch (error) {
    if (generation === taskGeneration) {
      taskDetail.textContent = taskError(error);
      window.BBAPanel?.setEvidenceBadge('');
    }
  }
  });
}

refreshTasks.addEventListener('click', () => loadTasks());

// Workspace toolbar: search filters the list in place, view toggles the row density, add
// creates a task. All three are borderless icon buttons, the way the reference app does it.
const workspaceSearch = document.getElementById('workspace-search');
const workspaceView = document.getElementById('workspace-view');
const workspaceArchive = document.getElementById('workspace-archive');
const workspaceAdd = document.getElementById('workspace-add');
const workspaceSearchRow = document.getElementById('workspace-search-row');
const workspaceSearchInput = document.getElementById('workspace-search-input');
let searchQuery = '';
let compactRows = false;

workspaceSearch?.addEventListener('click', () => {
  if (!workspaceSearchRow) return;
  workspaceSearchRow.hidden = !workspaceSearchRow.hidden;
  if (!workspaceSearchRow.hidden) workspaceSearchInput?.focus();
  else { searchQuery = ''; if (workspaceSearchInput) workspaceSearchInput.value = ''; loadTasks(taskOffset); }
});
workspaceSearchInput?.addEventListener('input', () => {
  searchQuery = workspaceSearchInput.value.trim().toLowerCase();
  loadTasks(taskOffset);
});
workspaceView?.addEventListener('click', () => {
  compactRows = !compactRows;
  taskList.classList.toggle('compact', compactRows);
});
workspaceArchive?.addEventListener('click', () => {
  showArchived = !showArchived;
  workspaceArchive.setAttribute('aria-pressed', String(showArchived));
  workspaceArchive.setAttribute('aria-label', showArchived ? '返回当前会话' : '查看已归档会话');
  workspaceArchive.title = showArchived ? '返回当前会话' : '查看已归档会话（仅当前页）';
  loadTasks(taskOffset);
});
// Sidebar nav rows were removed from the markup: three of the four only printed
// "还没有实现" and the fourth duplicated the tools panel. The handler is gone with them
// rather than left to match nothing.

// A task was filed under a workspace elsewhere; re-read so the grouping reflects it.
window.addEventListener('bba-tasks-refresh', () => { void loadTasks(taskOffset); });

workspaceAdd?.addEventListener('click', async () => {
  try {
    const result = await window.__TAURI__.core.invoke('dsh_request', { method: 'workspace-create', params: {} });
    if (result?.canceled) return;
    if (result?.duplicate) { taskStatus.hidden = false; taskStatus.textContent = '这个文件夹已经是工作区了'; return; }
    await loadTasks(taskOffset);
  } catch (error) {
    taskStatus.hidden = false;
    taskStatus.textContent = `新建工作区失败：${String(error).slice(0, 100)}`;
  }
});


async function loadIndependentConversations() {
  const container = document.getElementById('conversation-list');
  if (!container || !window.__TAURI__?.core) return;
  try {
    const result = await window.__TAURI__.core.invoke('dsh_request', { method: 'conversations-list', params: {} });
    if (result?.state !== 'available' || !Array.isArray(result.conversations)) return;
    container.replaceChildren();
    if (result.conversations.length && taskStatus.textContent === '暂无会话') taskStatus.hidden = true;
    document.querySelectorAll('.workspace-items .independent-conversation').forEach(row => row.remove());
    const visible = result.conversations.filter(item => archived.has(item.id) === showArchived &&
      (!searchQuery || taskTitle(item).toLowerCase().includes(searchQuery)));
    visible.sort((a,b) => Number(pinned.has(b.id)) - Number(pinned.has(a.id)) || b.updated_at - a.updated_at);
    if (visible.length && (taskStatus.textContent === '本页没有已归档会话' || taskStatus.textContent === '本页没有匹配的会话')) taskStatus.hidden = true;
    for (const item of visible) {
      const row = document.createElement('div'); row.className = 'task-row independent-conversation';
      row.dataset.conversationId = item.id; row.dataset.conversationKind = 'independent';
      const button = document.createElement('button');
      button.type = 'button'; button.className = 'task-item';
      if (pinned.has(item.id)) button.classList.add('pinned');
      const title = document.createElement('strong'); title.textContent = taskTitle(item);
      const workspace = workspaces.find(entry => entry.id === item.workspace_id);
      button.title = workspace ? `${workspace.name} · ${taskTitle(item)}` : taskTitle(item);
      button.append(title);
      window.BBARowState?.apply(row, item.id);
      button.addEventListener('click', () => window.dispatchEvent(new CustomEvent('bba-open-independent', { detail: { id: item.id } })));
      const more = document.createElement('button');
      more.type = 'button'; more.className = 'task-more'; more.setAttribute('aria-label', '会话操作');
      more.innerHTML = '<svg class="ico" viewBox="0 0 16 16" aria-hidden="true"><circle cx="3.5" cy="8" r="1.1" fill="currentColor" stroke="none"/><circle cx="8" cy="8" r="1.1" fill="currentColor" stroke="none"/><circle cx="12.5" cy="8" r="1.1" fill="currentColor" stroke="none"/></svg>';
      more.addEventListener('click', event => { event.stopPropagation(); openTaskMenu(more, { ...item, __kind: 'independent' }); });
      row.append(button, more);
      const group = [...document.querySelectorAll('.workspace-items')].find(list => list.dataset.workspaceId === (item.workspace_id || '__ungrouped__'))
        || [...document.querySelectorAll('.workspace-items')].find(list => list.dataset.workspaceId === '__ungrouped__');
      if (group) {
        group.querySelector('.workspace-empty')?.remove();
        if (pinned.has(item.id)) group.prepend(row); else group.append(row);
        // The count badge is written when the group is built, from the legacy task list
        // only. Independent conversations are appended afterwards, so a workspace holding
        // 24 of them showed `0` next to 24 visible rows -- the number contradicted the
        // list directly beneath it. Recount from the DOM, which is the only thing that
        // knows both kinds of row.
        const head = group.previousElementSibling;
        const badge = head && head.classList.contains('workspace-head')
          ? head.querySelector('.workspace-count') : null;
        if (badge) {
          const n = group.querySelectorAll('.task-row').length;
          badge.textContent = String(n);
          badge.setAttribute('aria-label', `当前页 ${n} 个会话`);
        }
      }
      else {
        if (workspace) { const label = document.createElement('small'); label.textContent = workspace.name; button.append(label); }
        container.append(row);
      }
    }
    // Hide the ungrouped section if it has no conversations at all.
    const ungroupedList = [...document.querySelectorAll('.workspace-items')].find(l => l.dataset.workspaceId === '__ungrouped__');
    const ungroupedHead = ungroupedList?.previousElementSibling;
    if (ungroupedList && ungroupedHead?.classList.contains('workspace-head')) {
      const hasRows = ungroupedList.querySelectorAll('.task-row').length > 0;
      ungroupedHead.hidden = !hasRows;
      if (!hasRows) ungroupedList.hidden = true;
    }
    if (!visible.length) {
      taskStatus.textContent = showArchived ? '没有已归档会话' : (searchQuery ? '没有匹配的会话' : '');
      taskStatus.hidden = !taskStatus.textContent;
    }
    if (result.unreadable) { const note = document.createElement('div'); note.className = 'sidebar-note'; note.textContent = `${result.unreadable} 条对话无法读取，原记录已保留`; container.append(note); }
    paintActiveConversation();
    window.BBARowState?.repaint();
  } catch { /* Existing task list remains usable when independent storage is unavailable. */ }
}
window.addEventListener('bba-conversations-changed', () => { void loadIndependentConversations(); });

if (window.__TAURI__?.core) { void loadTasks(); }
