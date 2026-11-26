'use strict';
/**
 * 调查轨迹视图。数据来自 dsh-event（已由桥接裁剪），
 * 这里只负责按时间顺序显示，并且不把结果原文复制到 DOM。
 */
(function () {
  const config = window.BBA_UI_CONFIG;
  const model = window.BBAEventModel;
  const store = new model.TraceStore({ tools: config.tools, limits: config.limits });
  const list = document.getElementById('trace-list');
  const empty = document.getElementById('trace-empty');
  const summary = document.getElementById('trace-summary');
  const filters = [...document.querySelectorAll('#trace-filters [data-filter]')];
  let filter = 'all';

  const kindLabel = { turn: '轮次', tool: '工具', approval: '审批', system: '系统' };
  function statusLabel(row) {
    if (row.kind === 'tool' && row.status === 'running') return '运行中';
    if (row.status === 'pending') return '等待确认';
    if (row.status === 'expired') return '已超时';
    if (row.status === 'error') return '失败';
    if (row.status === 'notice') return '需注意';
    return '';
  }

  function render() {
    if (!list) return;
    const rows = store.list(filter);
    list.textContent = '';
    for (const row of rows) {
      const item = document.createElement('li');
      item.className = `trace-entry trace-${row.kind} trace-status-${row.status}`;
      item.dataset.kind = row.kind;
      const time = document.createElement('time');
      time.className = 'trace-time';
      time.textContent = model.formatClock(row.at);
      const dot = document.createElement('span');
      dot.className = 'trace-dot';
      dot.setAttribute('aria-hidden', 'true');
      const content = document.createElement('div');
      content.className = 'trace-content';
      const head = document.createElement('div');
      head.className = 'trace-head';
      const title = document.createElement('strong');
      title.textContent = row.title;
      const badge = document.createElement('span');
      badge.className = 'trace-badge';
      badge.textContent = [kindLabel[row.kind] || row.kind, statusLabel(row)].filter(Boolean).join(' · ');
      head.append(title, badge);
      content.append(head);
      if (row.detail) {
        const detail = document.createElement('p');
        detail.textContent = row.detail;
        content.append(detail);
      }
      item.append(time, dot, content);
      list.append(item);
    }
    if (empty) empty.hidden = rows.length > 0;
    const counts = store.counts();
    if (summary) summary.textContent = `${counts.total} 条 · 工具 ${counts.tools} · 审批 ${counts.approvals}${counts.errors ? ` · 失败 ${counts.errors}` : ''}`;
    window.BBAPanel?.updateBadges();
  }

  for (const button of filters) {
    button.addEventListener('click', () => {
      filter = button.dataset.filter;
      for (const other of filters) other.setAttribute('aria-pressed', String(other === button));
      render();
    });
  }
  store.subscribe(render);

  window.BBATrace = {
    store,
    render,
    open() { window.BBAPanel?.open('trace'); render(); },
    clear() { store.clear(); render(); },
  };
})();
