'use strict';

// Bridge the Tauri UI onto the Electron main process.
//
// The Tauri build's UI (desktop-tauri/ui/*) talks to the backend through
// `window.__TAURI__.core.invoke(command, payload)`. The Electron build exposes
// `window.workbench.call(action, data)` over IPC. Rather than rewrite the UI,
// this shim presents the Tauri surface and forwards to the Electron one.
//
// Two shapes need translating:
//   - `dsh_request` carries { method, params }; Electron has one action per
//     method, so the shim flattens it into `dsh-<method>` with the params as data.
//   - Everything else maps by name.
//
// Anything the Electron side does not implement must fail loudly with a named
// error, not resolve to undefined: a UI that silently receives nothing looks
// broken in a way nobody can diagnose.

(function installTauriShim() {
  if (window.__TAURI__) return; // the real Tauri runtime is present
  const workbench = window.workbench;
  if (!workbench || typeof workbench.call !== 'function') {
    // Without the Electron bridge there is nothing to forward to. Say so once.
    window.__BBA_SHIM_ERROR = 'workbench_bridge_unavailable';
    return;
  }

  // Tauri commands the UI calls, mapped to Electron actions. A command with no
  // mapping is reported as unsupported instead of silently returning nothing.
  const DIRECT = {
    credential_status: 'credential-status',
    credential_save: 'credential-save',
    credential_delete: 'credential-delete',
    browser_open: 'navigate',
    browser_eval: null,
  };

  async function call(action, data) {
    const result = await workbench.call(action, data);
    if (result && result.__workbenchIpcError) {
      const error = new Error(result.message || result.code || 'workbench_call_failed');
      error.code = result.code;
      throw error;
    }
    return result;
  }

  // The Tauri host accepts camelCase fields (sessionId, requestId); the Electron
  // handlers read snake_case (session_id, request_id). Top-level keys only: nested
  // values (model config, patch text) are passed through untouched.
  function snakeCaseKeys(value) {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return value;
    const out = {};
    for (const [key, item] of Object.entries(value)) {
      out[key.replace(/[A-Z]/g, ch => `_${ch.toLowerCase()}`)] = item;
    }
    return out;
  }

  async function invoke(command, payload) {
    const params = payload && typeof payload === 'object' ? payload : {};

    if (command === 'dsh_request') {
      const method = typeof params.method === 'string' ? params.method : '';
      if (!method) throw new Error('dsh_request_method_required');
      // Kernel methods are bare verbs (start/prompt/state/stop/resume/approve) and map
      // to `dsh-*`. Task, isolation and panel methods already carry their full Electron
      // action name, so prefixing them produced `dsh-tasks-list` and every task call
      // failed with "Unsupported action".
      const passthrough = new Set([
        'tasks-list', 'task-detail', 'task-inspect', 'task-create-local-website',
        'task-create-authorized-website', 'task-create-source', 'task-bind', 'task-delete', 'task-repin',
        'task-target-graph', 'task-events-retry', 'task-service-recover',
        'task-current', 'drive-page-probe', 'drive-xss-probe', 'capture-page-source', 'dsh-call', 'read-local-file', 'read-pdf-base64', 'open-file-location', 'pick-context-files', 'pick-context-folder', 'read-clipboard-image', 'capture-browser-context', 'vision-analyze', 'bridge-info',
        'workspaces-list', 'workspace-create', 'workspace-update', 'workspace-delete', 'workspace-bind-target', 'workspace-attach-task',
        'task-chat-history-load', 'task-chat-history-save', 'task-chat-history-clear',
        'conversations-list', 'conversation-load', 'conversation-create', 'conversation-save',
        'conversation-delete', 'conversation-export', 'readable-transcripts-sync', 'readable-transcripts-open',
        'conversation-reset-context',
        'model-connection', 'log-ring', 'window-minimize', 'window-maximize', 'window-close',
        'isolation-status', 'isolation-open', 'isolation-act', 'isolation-close', 'nav-debug',
        'isolation-screenshot', 'browser-proxy-start', 'browser-proxy-close',
        'browser-proxy-state', 'page-capture', 'repository-analyze',
        // The pentest panel's single entry point. Without it the shim prefixes the name to
        // `dsh-pentest-request`, which the main process does not know, and every call comes
        // back `Unsupported action` -- the panel then looks broken rather than refused.
        'pentest-request', 'logic-request', 'pen-test-request',
        // `dsh-state` reports whether the kernel child is alive. Without it in this list the
        // shim rewrites the name to `dsh-dsh-state`, which the main process does not know, and
        // the answer comes back `Unsupported action` -- so a liveness check reads as a broken
        // action rather than as a dead kernel.
        'dsh-state',
        // `audit-call` forwards one request to the audit service. The plugin reaches it
        // through the kernel bridge, but the UI needs it too: the session panel lists
        // browser profiles with it. Without the name here the shim rewrites it to
        // `dsh-audit-call` and every call comes back `Unsupported action`.
        'audit-call',
        // The session panel's two actions. Both are first-class cases in main.cjs; without
        // the names here the shim prefixes them to `dsh-session-profiles` /
        // `dsh-task-session-import`, which the main process does not know.
        'session-profiles', 'task-session-import', 'task-session-observe',
        // 浏览器面板的四个动作。它们都是 main.cjs 里的一等 case，但名字没进这张表，
        // 于是 shim 把它们改写成 `dsh-navigate` / `dsh-reload` / `dsh-bounds`，
        // 主进程不认识，一律回 `Unsupported action`。表现就是：地址栏敲了网址按
        // Enter 没反应、刷新按钮点了不动、webview 尺寸推不过去（页面因此不渲染）。
        'navigate', 'reload', 'bounds', 'back', 'forward',
        'customizations-summary',
        'mcp-save', 'mcp-toggle', 'mcp-delete', 'mcp-test',
        'skills-list', 'skill-toggle', 'skill-read', 'skill-save', 'skill-delete',
        're-plugins-list', 're-plugin-save', 're-plugin-toggle', 're-plugin-delete', 're-plugin-detect',
        'custom-prompt-get', 'custom-prompt-save',
        'ssh-hosts-list', 'ssh-host-save', 'ssh-host-delete', 'ssh-env-select', 'ssh-test', 'ssh-exec', 'ssh-open-terminal',
        'auth-status', 'auth-login', 'auth-logout', 'auth-server-config', 'auth-server-ping', 'auth-change-password',
        'admin-login-prefs-load', 'admin-login-prefs-save',
      ]);
      const action = passthrough.has(method)
        ? method
        : (method === 'approve' ? 'dsh-approval' : `dsh-${method}`);
      return call(action, snakeCaseKeys(params.params ?? {}));
    }

    if (command === 'credential_status') return call('credential-status', snakeCaseKeys(params));
    if (command === 'credential_save') return call('credential-save', snakeCaseKeys(params));
    if (command === 'credential_delete') return call('credential-delete', snakeCaseKeys(params));

    if (command in DIRECT && DIRECT[command]) return call(DIRECT[command], params);

    // Task and panel commands share their names with Electron actions.
    const passthrough = new Set([
      'tasks-list', 'task-detail', 'task-inspect', 'task-create-local-website',
      'task-create-authorized-website', 'task-create-source', 'task-bind', 'task-delete',
      'task-target-graph', 'task-events-retry', 'isolation-status',
      'isolation-open', 'isolation-act', 'isolation-close', 'isolation-screenshot',
      'browser-proxy-start', 'browser-proxy-close', 'browser-proxy-state',
      'page-capture', 'repository-analyze', 'pentest-request', 'logic-request',
    ]);
    if (passthrough.has(command)) return call(command, params);

    const error = new Error(`tauri_command_unsupported:${command}`);
    error.code = 'tauri_command_unsupported';
    throw error;
  }

  function listen(eventName, handler) {
    // The Electron side pushes a single 'workbench-event' stream. Kernel events arrive
    // wrapped as { type: 'dsh', event: <kernel event> }; everything else arrives as
    // { type, data }. The Tauri UI subscribes to 'dsh-event' and expects the kernel
    // event itself as the payload, so unwrap it here.
    if (eventName !== 'dsh-event') return Promise.resolve(() => {});
    workbench.onEvent(value => {
      if (!value || typeof handler !== 'function') return;
      const payload = value.type === 'dsh' ? value.event : value.data;
      if (payload) handler({ payload });
    });
    return Promise.resolve(() => {});
  }

  // The Electron main process creates a <webview> for the task browser and waits
  // for the renderer to confirm it attached (`browser-view-ready`). Without that
  // reply it times out after 8s and the whole app exits. The compact UI has no
  // browser slot, so this shim answers the handshake with an honest "not
  // attached" instead of letting the process die.
  if (typeof workbench.onEvent === 'function') {
    workbench.onEvent(value => {
      if (!value || value.type !== 'browser-view-create') return;
      const generation = value.data?.generation;
      if (!Number.isInteger(generation)) return;
      // No webview element exists in this UI; report that plainly.
      workbench.call('browser-view-ready', { generation, webContentsId: null })
        .catch(() => {});
    });
  }

  window.__TAURI__ = {
    core: { invoke },
    event: { listen },
  };
})();
