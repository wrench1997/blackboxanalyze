'use strict';
/**
 * 对话区顶部的任务选择器。
 *
 * 之前顶部只有一个不可点的 chip，显示 `对话 · 98a9` —— 一串截断的 UUID。
 * 用户看不出这是哪个网站、也切不了任务、更删不掉。这个文件把它变成一个
 * 真能用的控件：显示当前绑定、切换、新建、删除。
 *
 * 四件事，各自独立：
 *   1. 显示当前绑定（网站 + 短 id；未绑定时是「新对话」）
 *   2. 下拉列出最近任务，点一项就绑定
 *   3. 新建任务（本机地址不需要授权依据；外部网站需要）
 *   4. 删除任务（会同时清 Chromium 分区 —— 那是 cookie 所在）
 *
 * 这个文件不自己维护任务列表：它读 tasks.js 已经渲染好的行，避免两份状态打架。
 * 唯一自己发起的请求是新建和删除。
 */
(function () {
  const picker = document.getElementById('task-picker');
  if (!picker) return;

  const els = {
    toggle: document.getElementById('task-picker-toggle'),
    label: document.getElementById('bound-task'),
    menu: document.getElementById('task-picker-menu'),
    search: document.getElementById('task-picker-search'),
    list: document.getElementById('task-picker-list'),
    newBtn: document.getElementById('task-picker-new'),
    form: document.getElementById('new-task-form'),
    url: document.getElementById('new-task-url'),
    auth: document.getElementById('new-task-auth'),
    confirm: document.getElementById('new-task-confirm'),
    hint: document.getElementById('new-task-hint'),
    submit: document.getElementById('new-task-submit'),
    cancel: document.getElementById('new-task-cancel'),
  };

  let boundId = null;
  let busy = false;

  const request = (method, params) =>
    window.__TAURI__.core.invoke('dsh_request', { method, params: params || {} });

  /** 从侧栏已渲染的行里读任务，避免第二份状态。 */
  function readTasks() {
    const rows = Array.from(document.querySelectorAll('.task-row[data-conversation-id]'));
    return rows
      .filter(row => row.dataset.conversationKind === 'legacy')
      .map(row => {
        const strong = row.querySelector('.task-item strong');
        const meta = row.querySelector('.task-meta');
        return {
          id: row.dataset.conversationId,
          title: strong ? strong.textContent : row.dataset.conversationId.slice(0, 8),
          meta: meta ? meta.textContent : '',
        };
      });
  }

  function shortId(id) {
    return String(id || '').slice(0, 4);
  }

  function setLabel(text) {
    if (els.label) els.label.textContent = text;
  }

  /** 当前绑定变了：更新 chip 文案并重画列表。 */
  function setBound(id) {
    boundId = id || null;
    if (!boundId) {
      setLabel('新对话');
      picker.classList.remove('bound');
    } else {
      const task = readTasks().find(t => t.id === boundId);
      setLabel(task ? task.title : shortId(boundId));
      picker.classList.add('bound');
    }
    renderList();
  }

  function renderList() {
    if (!els.list) return;
    const query = String((els.search && els.search.value) || '').trim().toLowerCase();
    const tasks = readTasks().filter(t =>
      !query || t.title.toLowerCase().includes(query) || t.meta.toLowerCase().includes(query));

    els.list.replaceChildren();

    // 「新对话」永远排第一：不绑定任务也是一个合法状态。
    const none = document.createElement('button');
    none.type = 'button';
    none.className = 'task-picker-item' + (boundId ? '' : ' active');
    none.setAttribute('role', 'option');
    none.setAttribute('aria-selected', String(!boundId));
    const noneTitle = document.createElement('strong');
    noneTitle.textContent = '新对话（不绑定任务）';
    const noneMeta = document.createElement('small');
    noneMeta.textContent = '没有浏览器会话，也就没有登录态';
    none.append(noneTitle, noneMeta);
    none.addEventListener('click', () => {
      closeMenu();
      window.dispatchEvent(new Event('bba-binding-cleared'));
      setBound(null);
    });
    els.list.append(none);

    if (!tasks.length) {
      const empty = document.createElement('p');
      empty.className = 'task-picker-empty';
      empty.textContent = query ? '没有匹配的任务' : '还没有任务。用下面的「新建任务」开始。';
      els.list.append(empty);
      return;
    }

    for (const task of tasks) {
      const row = document.createElement('div');
      row.className = 'task-picker-row';

      const item = document.createElement('button');
      item.type = 'button';
      item.className = 'task-picker-item' + (task.id === boundId ? ' active' : '');
      item.setAttribute('role', 'option');
      item.setAttribute('aria-selected', String(task.id === boundId));
      const title = document.createElement('strong');
      title.textContent = task.title;
      const meta = document.createElement('small');
      meta.textContent = task.meta;
      item.append(title, meta);
      item.addEventListener('click', () => {
        closeMenu();
        // 走和侧栏点击同一条路：bindToTask 会处理排队、代际和浏览器作用域。
        window.dispatchEvent(new CustomEvent('bba-task-binding', { detail: { id: task.id } }));
        setBound(task.id);
      });

      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'task-picker-delete';
      del.setAttribute('aria-label', '删除任务');
      del.title = '删除任务（同时清除该任务的浏览器分区）';
      del.textContent = '✕';
      del.addEventListener('click', async (event) => {
        event.stopPropagation();
        if (busy) return;
        const ok = window.confirm(
          `删除任务「${task.title}」？\n\n`
          + '这会删除任务记录，并清除它的浏览器分区（登录态会一起消失）。\n'
          + '不可撤销。');
        if (!ok) return;
        busy = true;
        del.disabled = true;
        try {
          await request('task-delete', { task_id: task.id });
          if (boundId === task.id) {
            window.dispatchEvent(new Event('bba-binding-cleared'));
            setBound(null);
          }
          // 让侧栏重新拉一次列表，删掉的行才会消失。
          window.dispatchEvent(new Event('bba-conversations-changed'));
          const refresh = document.getElementById('tasks-refresh');
          if (refresh) refresh.click();
          renderList();
        } catch (error) {
          const message = String(error && error.message || error);
          window.alert('删除失败：' + message.slice(0, 200));
        } finally {
          busy = false;
          del.disabled = false;
        }
      });

      row.append(item, del);
      els.list.append(row);
    }
  }

  function openMenu() {
    if (!els.menu) return;
    els.menu.hidden = false;
    els.toggle.setAttribute('aria-expanded', 'true');
    renderList();
    if (els.search) { els.search.value = ''; els.search.focus(); }
  }

  function closeMenu() {
    if (!els.menu) return;
    els.menu.hidden = true;
    els.toggle.setAttribute('aria-expanded', 'false');
  }

  // ---------- 新建任务 ----------

  function isLoopback(url) {
    try {
      const h = new URL(url).hostname;
      return h === '127.0.0.1' || h === 'localhost' || h === '::1';
    } catch { return false; }
  }

  function syncFormHint() {
    const url = String(els.url.value || '').trim();
    const loopback = isLoopback(url);
    if (els.hint) {
      els.hint.textContent = loopback
        ? '本机地址不需要授权依据。'
        : '外部网站需要授权依据，且必须勾选确认。';
    }
    if (els.auth) els.auth.disabled = loopback;
    if (els.confirm) els.confirm.disabled = loopback;
  }

  function openForm() {
    closeMenu();
    if (!els.form) return;
    els.form.hidden = false;
    if (els.url) { els.url.value = ''; els.url.focus(); }
    if (els.auth) els.auth.value = '';
    if (els.confirm) els.confirm.checked = false;
    syncFormHint();
  }

  function closeForm() {
    if (els.form) els.form.hidden = true;
  }

  async function submitForm() {
    if (busy) return;
    const url = String(els.url.value || '').trim();
    if (!url) { window.alert('请填写目标网址。'); return; }
    const loopback = isLoopback(url);
    if (!loopback) {
      if (!els.confirm.checked) { window.alert('外部网站需要先勾选确认。'); return; }
      const ref = String(els.auth.value || '').trim();
      if (!ref) { window.alert('外部网站需要填写授权依据。'); return; }
    }
    busy = true;
    els.submit.disabled = true;
    try {
      const method = loopback ? 'task-create-local-website' : 'task-create-authorized-website';
      const params = loopback
        ? { url }
        : { url, confirmed: true, authorizationReference: String(els.auth.value).trim(),
            allowPrivateNetwork: false };
      const created = await request(method, params);
      const id = created && created.id ? created.id : null;
      closeForm();
      if (id) {
        window.dispatchEvent(new CustomEvent('bba-task-binding', { detail: { id } }));
        setBound(id);
      }
      const refresh = document.getElementById('tasks-refresh');
      if (refresh) refresh.click();
    } catch (error) {
      window.alert('创建失败：' + String(error && error.message || error).slice(0, 220));
    } finally {
      busy = false;
      els.submit.disabled = false;
    }
  }

  // ---------- 事件接线 ----------

  if (els.toggle) {
    els.toggle.addEventListener('click', (event) => {
      event.stopPropagation();
      if (els.menu.hidden) openMenu(); else closeMenu();
    });
  }
  if (els.search) els.search.addEventListener('input', renderList);
  if (els.newBtn) els.newBtn.addEventListener('click', openForm);
  if (els.cancel) els.cancel.addEventListener('click', closeForm);
  if (els.submit) els.submit.addEventListener('click', submitForm);
  if (els.url) els.url.addEventListener('input', syncFormHint);

  document.addEventListener('click', (event) => {
    if (!els.menu || els.menu.hidden) return;
    if (picker.contains(event.target)) return;
    closeMenu();
  });
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    if (els.menu && !els.menu.hidden) closeMenu();
    else if (els.form && !els.form.hidden) closeForm();
  });

  // 绑定变化：chat.js 会改 #bound-task 的文案，这里跟着更新状态和列表。
  window.addEventListener('bba-task-binding', (event) => {
    setBound(event.detail && event.detail.id ? event.detail.id : null);
  });
  window.addEventListener('bba-binding-cleared', () => setBound(null));
  // 侧栏重画后，任务列表变了，下拉要跟着变。
  window.addEventListener('bba-conversations-changed', () => {
    if (els.menu && !els.menu.hidden) renderList();
    else if (boundId) setBound(boundId);
  });

  // 初始状态：读一次当前绑定。
  (async () => {
    try {
      const current = await request('task-current', {});
      setBound(current && current.task_id ? current.task_id : null);
    } catch {
      setBound(null);
    }
  })();
})();
