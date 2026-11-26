'use strict';
/**
 * 命令入口（Ctrl+K）。每个命令都必须是界面上真实可用的动作：
 * 连接/断开、建任务、刷新、切面板、复制证据摘要。没有占位命令。
 */
(function () {
  const overlay = document.getElementById('command-palette');
  const input = document.getElementById('palette-input');
  const list = document.getElementById('palette-list');
  const registry = [];
  let active = 0;
  let visible = [];

  function register(command) {
    if (!command || typeof command.id !== 'string' || typeof command.run !== 'function') return;
    if (typeof command.title !== 'string' && typeof command.title !== 'function') return;
    if (registry.some(item => item.id === command.id)) return;
    registry.push(command);
  }

  // Titles and hints may be functions so a state-dependent command (connect vs
  // disconnect) never shows a stale label after the kernel state changes.
  const text = value => typeof value === 'function' ? String(value()) : String(value || '');

  function matches(command, query) {
    if (!query) return true;
    // The slash is the gesture, not part of the name: `/model` and `model` both match.
    const needle = query.replace(/^\/+/, '');
    // A query that starts with a slash asks for the slash commands. The list behind `/` is
    // the kernel's own command set, so a local action without a slash does not belong
    // there -- it stays reachable from the palette itself (Ctrl+K with no slash).
    if (query.startsWith('/') && !text(command.slash)) return false;
    if (!needle) return true;
    const haystack = `${text(command.slash)} ${text(command.title)} ${text(command.hint)} ${text(command.keywords)}`.toLowerCase();
    return needle.toLowerCase().split(/\s+/).every(part => haystack.includes(part));
  }

  const ICONS = {
    plan: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><rect x="2.5" y="2.5" width="11" height="11" rx="2"/><path d="M5.5 6h5M5.5 8.5h5M5.5 11h3"/></svg>',
    permission: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="M8 2l5 2v4c0 3.2-2.1 5.2-5 6-2.9-.8-5-2.8-5-6V4l5-2z"/></svg>',
    goal: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="8" cy="8.5" r="5"/><path d="M8 6v2.5l1.8 1.2M6.5 2h3"/></svg>',
    compact: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="M5 4.5L8 7l3-2.5M5 11.5L8 9l3 2.5"/></svg>',
    feedback: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3.5h10v7H6.5L3.5 13v-2.5H3z"/></svg>',
    export: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="M8 10V2.5M5.5 5L8 2.5 10.5 5M3 10.5v2.5h10v-2.5"/></svg>',
    default: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="8" cy="8" r="5.5"/><path d="M8 5.5v5M5.5 8h5"/></svg>',
  };

  function iconFor(command, slash) {
    if (slash && ICONS[slash]) return ICONS[slash];
    return ICONS.default;
  }

  function render() {
    if (!list) return;
    const query = input.value.trim();
    visible = registry.filter(command => matches(command, query)).slice(0, 50);
    active = Math.min(active, Math.max(0, visible.length - 1));
    list.textContent = '';
    visible.forEach((command, index) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'palette-item';
      button.setAttribute('role', 'option');
      button.setAttribute('aria-selected', String(index === active));
      const slash = text(command.slash);
      const icon = document.createElement('span');
      icon.className = 'palette-icon';
      icon.setAttribute('aria-hidden', 'true');
      icon.innerHTML = iconFor(command, slash);
      const title = document.createElement('strong');
      title.textContent = slash || text(command.title);
      const hint = document.createElement('small');
      hint.textContent = slash ? text(command.title) : text(command.hint);
      button.append(icon, title, hint);
      button.addEventListener('mousemove', () => { if (active !== index) { active = index; paint(); } });
      button.addEventListener('click', () => execute(command));
      list.append(button);
    });
    if (!visible.length) {
      const note = document.createElement('p');
      note.className = 'palette-empty';
      note.textContent = '没有匹配的命令';
      list.append(note);
    }
    paint();
  }

  function paint() {
    [...list.children].forEach((node, index) => {
      if (node.classList.contains('palette-item')) node.setAttribute('aria-selected', String(index === active));
    });
  }

  function execute(command) {
    close();
    try { command.run(); } catch { /* the command itself reports its failure in the UI */ }
  }

  function open(initial = '', options = {}) {
    if (!overlay) return;
    overlay.hidden = false;
    // A caller may hand in a prefix (the composer passes `/` when the reader types it), so
    // the list opens already filtered instead of showing everything and losing the keystroke.
    input.value = String(initial || '');
    active = 0;
    render();
    // Anchored mode places the list directly above the composer instead of centring a modal
    // over the app. A slash menu belongs to the input; a dialog that dims the window makes
    // the reader lose the conversation they were typing into.
    if (options.anchor) {
      overlay.classList.add('anchored');
      const box = options.anchor.getBoundingClientRect();
      const host = overlay.offsetParent || document.body;
      const hostBox = host.getBoundingClientRect();
      overlay.style.left = `${box.left - hostBox.left}px`;
      overlay.style.width = `${box.width}px`;
      overlay.style.bottom = `${hostBox.bottom - box.top + 6}px`;
      overlay.style.top = 'auto';
    } else {
      overlay.classList.remove('anchored');
      overlay.style.left = overlay.style.width = overlay.style.bottom = overlay.style.top = '';
    }
    if (!options.keepFocus) input.focus();
  }

  function handleKey(event) {
    if (!overlay || overlay.hidden) return false;
    if (event.key === 'ArrowDown') { event.preventDefault(); if (visible.length) { active = (active + 1) % visible.length; paint(); } return true; }
    if (event.key === 'ArrowUp') { event.preventDefault(); if (visible.length) { active = (active - 1 + visible.length) % visible.length; paint(); } return true; }
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); if (visible[active]) execute(visible[active]); return true; }
    if (event.key === 'Escape') { event.preventDefault(); close(); return true; }
    return false;
  }

  function close() {
    if (!overlay) return;
    overlay.hidden = true;
    // Drop the anchored geometry so the next ⌘K opens as a centred dialog instead of
    // inheriting the composer's position.
    overlay.classList.remove('anchored');
    overlay.style.left = overlay.style.width = overlay.style.bottom = overlay.style.top = '';
  }

  function toggle() {
    if (!overlay) return;
    if (overlay.hidden) {
      window.dispatchEvent(new CustomEvent('bba-palette-open'));
      open();
    } else {
      close();
    }
  }

  input?.addEventListener('input', () => { active = 0; render(); });
  input?.addEventListener('keydown', event => { void handleKey(event); });
  overlay?.addEventListener('pointerdown', event => { if (event.target === overlay) close(); });

  window.addEventListener('keydown', event => {
    const modifier = event.ctrlKey || event.metaKey;
    if (modifier && event.key.toLowerCase() === 'k') { event.preventDefault(); toggle(); return; }
    if (event.key === 'Escape' && overlay && !overlay.hidden) { close(); return; }
    if (!modifier) return;
    if (event.shiftKey && event.key.toLowerCase() === 'e') {
      event.preventDefault();
      const surface = document.getElementById('investigation-surface');
      if (surface && !surface.hidden) window.BBAPanel?.close();
      else window.BBAPanel?.open();
    }
    if (event.shiftKey && event.key.toLowerCase() === 't') { event.preventDefault(); window.BBATrace?.open(); }
  });

  // The command list is dynamic: the kernel decides which commands exist, and it only
  // answers once it is connected. So a command can be registered after the palette was
  // built, and the open list has to be rebuilt to show it.
  function refresh() {
    if (!overlay || overlay.hidden) return;
    render();
  }

  window.BBACommands = {
    register, open, close, refresh, handleKey,
    isOpen: () => Boolean(overlay && !overlay.hidden),
    isAnchored: () => Boolean(overlay && !overlay.hidden && overlay.classList.contains('anchored')),
    get size() { return registry.length; },
  };
  window.addEventListener('DOMContentLoaded', render);
})();
