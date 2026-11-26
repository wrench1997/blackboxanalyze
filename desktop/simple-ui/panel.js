'use strict';
/**
 * 调查面板的四个视图：概览 / 轨迹 / 证据 / 原始。
 * 视图只决定“显示什么”，不改变任何任务、绑定或审批状态。
 */
(function () {
  const surface = document.getElementById('investigation-surface');
  const tabs = [...document.querySelectorAll('#panel-tabs [data-tab]')];
  const views = {
    // 概览面板的 DOM 还在（对话区空状态用它），但侧栏已经没有对应 tab。
    // 保留这个 key 是为了 setTab('overview') 仍能工作 —— 对话区切到空状态时会调它。
    overview: document.getElementById('surface-placeholder'),
    browser: document.getElementById('browser-panel'),
    trace: document.getElementById('trace-panel'),
    evidence: document.getElementById('task-detail'),
    raw: document.getElementById('raw-panel'),
    file: document.getElementById('file-panel'),
    pdf: document.getElementById('pdf-panel'),
  };
  const context = document.getElementById('panel-context');
  const rawView = document.getElementById('raw-json');
  const rawEmpty = document.getElementById('raw-empty');
  const rawMeta = document.getElementById('raw-meta');
  const traceBadge = document.getElementById('trace-badge');
  const evidenceBadge = document.getElementById('evidence-badge');
  // 默认视图是证据。概览 tab 已从侧栏移除（它和证据说的是同一件事），
  // 留 `current = 'overview'` 会让 setTab 找不到对应按钮，面板打开时是空的。
  let current = 'evidence';
  let rawValue = null;
  let rawLabel = '';

  // A file opened from the transcript. The content comes from the desktop, not from the
  // message: the transcript only carries a path, and showing a cached copy would let the
  // panel disagree with the file on disk.
  const fileTitle = document.getElementById('file-title');
  const fileMeta = document.getElementById('file-meta');
  const fileBody = document.getElementById('file-body');
  const fileEmpty = document.getElementById('file-empty');
  let fileGeneration = 0;

  async function showFile(path) {
    if (!path) return;
    const generation = ++fileGeneration;
    open('file');
    if (fileTitle) fileTitle.textContent = path;
    if (fileMeta) fileMeta.textContent = '正在读取…';
    if (fileEmpty) fileEmpty.hidden = true;
    if (fileBody) { fileBody.hidden = false; fileBody.textContent = ''; }
    try {
      const result = await window.__TAURI__.core.invoke('dsh_request', {
        method: 'read-local-file', params: { path },
      });
      if (generation !== fileGeneration) return;
      const text = String(result?.content ?? '');
      if (fileBody) fileBody.textContent = text;
      if (fileMeta) fileMeta.textContent = `${text.split('\n').length} 行 · ${text.length} 字符`;
    } catch (error) {
      if (generation !== fileGeneration) return;
      if (fileBody) fileBody.hidden = true;
      if (fileEmpty) { fileEmpty.hidden = false; fileEmpty.textContent = `读不到这个文件：${String(error).slice(0, 120)}`; }
      if (fileMeta) fileMeta.textContent = '读取失败';
    }
  }

  window.addEventListener('bba-open-file', event => { void showFile(event.detail?.path); });

  const pdfTitle = document.getElementById('pdf-title');
  const pdfMeta = document.getElementById('pdf-meta');
  const pdfFrame = document.getElementById('pdf-frame');
  const pdfEmpty = document.getElementById('pdf-empty');
  const pdfReveal = document.getElementById('pdf-reveal');
  let pdfGeneration = 0;
  let pdfBlobUrl = '';
  let pdfCurrentPath = '';

  function clearPdfBlob() {
    if (pdfBlobUrl) {
      try { URL.revokeObjectURL(pdfBlobUrl); } catch { /* ignore */ }
      pdfBlobUrl = '';
    }
  }

  async function showPdf(filePath) {
    if (!filePath) return;
    const generation = ++pdfGeneration;
    pdfCurrentPath = filePath;
    open('pdf');
    const shortName = String(filePath).split(/[\\/]/).pop() || filePath;
    if (pdfTitle) pdfTitle.textContent = shortName;
    if (pdfMeta) pdfMeta.textContent = '正在加载报告预览…';
    if (pdfEmpty) pdfEmpty.hidden = true;
    if (pdfReveal) pdfReveal.hidden = false;
    if (pdfFrame) {
      pdfFrame.hidden = true;
      pdfFrame.removeAttribute('srcdoc');
      pdfFrame.removeAttribute('sandbox');
      pdfFrame.src = 'about:blank';
    }
    clearPdfBlob();
    try {
      const result = await window.__TAURI__.core.invoke('dsh_request', {
        method: 'read-pdf-base64', params: { path: filePath },
      });
      if (generation !== pdfGeneration) return;
      pdfCurrentPath = result?.path || filePath;
      if (pdfTitle) pdfTitle.textContent = result?.filename || shortName;
      if (result?.kind === 'html') {
        const kb = Math.max(1, Math.round(Number(result?.size || 0) / 1024));
        if (pdfMeta) pdfMeta.textContent = `${kb} KB · 内置 HTML 报告预览`;
        if (pdfFrame) {
          pdfFrame.setAttribute('sandbox', '');
          pdfFrame.srcdoc = String(result?.html || '');
          pdfFrame.hidden = false;
        }
        return;
      }
      const binStr = atob(String(result?.base64 || ''));
      const bytes = new Uint8Array(binStr.length);
      for (let i = 0; i < binStr.length; i += 1) bytes[i] = binStr.charCodeAt(i);
      const blob = new Blob([bytes], { type: 'application/pdf' });
      pdfBlobUrl = URL.createObjectURL(blob);
      const kb = Math.max(1, Math.round(Number(result?.size || bytes.length) / 1024));
      if (pdfMeta) pdfMeta.textContent = `${kb} KB · 内置 PDF 预览`;
      if (pdfFrame) {
        pdfFrame.src = pdfBlobUrl;
        pdfFrame.hidden = false;
      }
    } catch (error) {
      if (generation !== pdfGeneration) return;
      if (pdfFrame) pdfFrame.hidden = true;
      if (pdfEmpty) {
        pdfEmpty.hidden = false;
        pdfEmpty.textContent = `无法加载 PDF：${String(error).slice(0, 140)}`;
      }
      if (pdfMeta) pdfMeta.textContent = '加载失败';
    }
  }

  pdfReveal?.addEventListener('click', () => {
    if (!pdfCurrentPath) return;
    window.__TAURI__?.core?.invoke('dsh_request', {
      method: 'open-file-location', params: { path: pdfCurrentPath },
    }).catch(() => {});
  });
  window.addEventListener('bba-open-pdf', event => { void showPdf(event.detail?.path); });
  window.addEventListener('bba-open-browser-panel', () => { open('browser'); });
  window.addEventListener('bba-conversation-panel-reset', () => {
    fileGeneration++;
    rawValue = null;
    rawLabel = '';
    renderRaw();
    if (fileTitle) fileTitle.textContent = '';
    if (fileMeta) fileMeta.textContent = '';
    if (fileBody) { fileBody.textContent = ''; fileBody.hidden = true; }
    if (fileEmpty) { fileEmpty.textContent = '从对话中打开文件后，在这里查看。'; fileEmpty.hidden = false; }
    setEvidenceBadge('');
  });

  // Tools follow the conversation: the list is the same config the transcript renders, so a
  // tool that can run here is a tool that appears here. It is not a catalogue of everything
  // the product might do -- that would be a lie the moment a tool is unavailable.
  const toolsList = document.getElementById('tools-list');
  const toolsMeta = document.getElementById('tools-meta');

  function renderTools() {
    if (!toolsList) return;
    const config = window.BBA_UI_CONFIG || {};
    const tools = config.tools || {};
    const names = Object.keys(tools);
    toolsList.textContent = '';
    if (toolsMeta) toolsMeta.textContent = `${names.length} 个已登记的工具 · 实际可用性以连接状态为准`;

    // Group by kind so the list reads as capability, not as an alphabetical dump.
    const groups = new Map();
    for (const name of names) {
      const spec = tools[name] || {};
      const kind = spec.kind || 'tool';
      if (!groups.has(kind)) groups.set(kind, []);
      groups.get(kind).push({ name, spec });
    }
    const order = ['shell', 'read', 'edit', 'think', 'collect', 'control', 'tool'];
    const label = { shell: '运行命令', read: '读文件', edit: '改文件', think: '思考',
      collect: '采集', control: '控制', tool: '其他' };

    for (const kind of order) {
      const items = groups.get(kind);
      if (!items || !items.length) continue;
      const head = document.createElement('div');
      head.className = 'tools-group-head';
      head.textContent = `${label[kind] || kind} · ${items.length}`;
      toolsList.append(head);
      for (const { name, spec } of items) {
        const row = document.createElement('div');
        row.className = 'tools-row';
        const title = document.createElement('strong');
        title.textContent = spec.label || name;
        const id = document.createElement('code');
        id.textContent = name;
        row.append(title, id);
        toolsList.append(row);
      }
    }
  }

  document.getElementById('tools-refresh')?.addEventListener('click', renderTools);
  window.addEventListener('bba-tools-refresh', renderTools);

  const tabScroll = new Map();
  function setTab(tab) {
    if (!views[tab]) return;
    const changed = current !== tab;
    const body = document.querySelector('.panel-body');
    if (changed && body) tabScroll.set(current, body.scrollTop);
    current = tab;
    const focusTab = tabs.some(button => button.dataset.tab === tab) ? tab : tabs[0]?.dataset.tab;
    for (const button of tabs) {
      const selected = button.dataset.tab === tab;
      button.setAttribute('aria-selected', String(selected));
      button.tabIndex = button.dataset.tab === focusTab ? 0 : -1;
    }
    for (const [key, view] of Object.entries(views)) if (view) view.hidden = key !== tab;
    if (tab === 'trace' && window.BBATrace) window.BBATrace.render();
    if (tab === 'raw') renderRaw();
    if (tab === 'tools') renderTools();
    if (changed && body) body.scrollTop = tabScroll.get(tab) || 0;
    try { sessionStorage.setItem('bba.tauri.panel', tab); } catch { /* private mode */ }
  }

  function open(tab = current) {
    if (surface && surface.hidden) document.getElementById('surface-toggle').click();
    // The tool list is derived, not stored: render it each time it is shown so it cannot go
    // stale against the config the transcript is using.
    setTab(tab);
  }

  function close() {
    if (surface && !surface.hidden) document.getElementById('surface-toggle').click();
  }

  function renderRaw() {
    if (!rawView) return;
    if (rawValue === null) {
      rawView.textContent = '';
      rawView.hidden = true;
      if (rawEmpty) rawEmpty.hidden = false;
      if (rawMeta) rawMeta.textContent = '还没有从桥接读取到数据。';
      return;
    }
    let text;
    try { text = JSON.stringify(rawValue, null, 2); } catch { text = '无法序列化该数据。'; }
    if (text.length > 20000) text = text.slice(0, 20000) + '\n…（已截断，复制按钮也只复制屏幕上的内容）';
    rawView.textContent = text;
    rawView.hidden = false;
    if (rawEmpty) rawEmpty.hidden = true;
    if (rawMeta) rawMeta.textContent = `${rawLabel || '当前数据'} · ${text.length} 字符 · 仅来自桥接已投影的字段`;
  }

  function setRaw(value, label) {
    rawValue = value;
    rawLabel = typeof label === 'string' ? label : '';
    if (current === 'raw') renderRaw();
  }

  function setContext(text) {
    const next = text || '新对话';
    if (context && context.textContent !== next) {
      tabScroll.clear();
      const body = document.querySelector('.panel-body');
      if (body) body.scrollTop = 0;
    }
    if (context) context.textContent = next;
  }

  function updateBadges() {
    if (!window.BBATrace) return;
    const counts = window.BBATrace.store.counts();
    for (const badge of [traceBadge, document.getElementById('trace-tab-count')]) {
      if (!badge) continue;
      badge.textContent = String(counts.total);
      badge.hidden = counts.total === 0;
    }
  }

  function setEvidenceBadge(label) {
    if (!evidenceBadge) return;
    evidenceBadge.textContent = label || '';
    evidenceBadge.hidden = !label;
  }

  for (const button of tabs) {
    button.addEventListener('click', () => setTab(button.dataset.tab));
    button.addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      const index = tabs.indexOf(button);
      const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 :
        (index + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
      tabs[next].focus(); setTab(tabs[next].dataset.tab);
    });
  }
  document.getElementById('panel-close')?.addEventListener('click', close);
  document.getElementById('raw-copy')?.addEventListener('click', async () => {
    const button = document.getElementById('raw-copy');
    if (!rawView || rawView.hidden) return;
    try { await navigator.clipboard.writeText(rawView.textContent); button.textContent = '已复制'; }
    catch { button.textContent = '复制失败'; }
    setTimeout(() => { button.textContent = '复制 JSON'; }, 1600);
  });

  try {
    const saved = sessionStorage.getItem('bba.tauri.panel');
    // Only restore a view that still has a tab. `views` also holds panels whose tab was
    // removed (overview, pentest, logic) -- restoring one of those shows a panel with no
    // selected tab, which reads as a blank surface. The tab list is the authority on what
    // the user can actually be looking at.
    const hasTab = tabs.some(button => button.dataset.tab === saved);
    if (saved && views[saved] && hasTab) current = saved;
  } catch { /* private mode */ }

  // Roving focus leaves one Tab stop for the whole tab list; arrows move within it.
  const initialFocusTab = tabs.some(button => button.dataset.tab === current) ? current : tabs[0]?.dataset.tab;
  for (const button of tabs) button.tabIndex = button.dataset.tab === initialFocusTab ? 0 : -1;

  window.BBAPanel = { open, close, setTab, setRaw, setContext, updateBadges, setEvidenceBadge, get current() { return current; } };
  window.addEventListener('DOMContentLoaded', () => { if (window.BBATrace) window.BBATrace.store.subscribe(updateBadges); updateBadges(); });
})();
