'use strict';
/**
 * The host command list: the same slash commands the DSH desktop offers.
 *
 * The kernel registers them into its `commands` service, per agent preset:
 * /compact, /goal, /plan, /permission, /feedback, and (on the web profile) /export.
 * They are not the desktop's own actions -- they run inside the kernel, against the live
 * session, and the kernel's own handlers decide what they do.
 *
 * The desktop cannot call that service directly: the stdio JSON-RPC transport this
 * profile serves exposes seven methods and none of them is a command method. The plugin
 * serves the two calls over loopback instead, and the desktop reaches it through
 * `dsh-commands-list` / `dsh-commands-execute`.
 *
 * So this module does three things and nothing else:
 *   - asks the kernel which commands exist, and keeps that list
 *   - decides whether a typed `/name` is one of them
 *   - runs one and reports the outcome honestly
 *
 * A command the kernel does not offer is not this module's business: the typed text goes
 * to the model as a normal message, which is what the reader meant.
 */
(function () {
  const api = window.__TAURI__;

  // name -> { name, description, input }
  let commands = new Map();
  let loaded = false;
  let loading = null;
  let lastError = '';
  let lastState = 'unloaded';

  const request = (method, params = {}) => api.core.invoke('dsh_request', { method, params });

  function sessionId() {
    // The chat owns the session id; it is the agent id on the kernel side.
    return window.__BBA_SESSION_ID__ || '';
  }

  // The kernel only knows the commands for a session that has an agent, and an agent
  // exists only after the first message. So the list is empty at first and fills in
  // later. `reload` forces a fresh read; `load` reuses an in-flight one.
  async function reload() {
    loading = null;
    return load();
  }

  async function load() {
    if (loading) return loading;
    loading = (async () => {
      try {
        const result = await request('commands-list', { sessionId: sessionId() });
        const list = Array.isArray(result?.commands) ? result.commands : [];
        const next = new Map();
        for (const command of list) {
          if (!command || typeof command.name !== 'string') continue;
          next.set(command.name, {
            name: command.name,
            description: typeof command.description === 'string' ? command.description : '',
            input: command.input && typeof command.input === 'object' ? command.input : null,
          });
        }
        commands = next;
        loaded = true;
        lastError = '';
        lastState = typeof result?.state === 'string' ? result.state : 'available';
      } catch (error) {
        // The kernel may not be connected yet, or the plugin may not have announced its
        // service. The list stays empty and the reason is kept for the notice.
        commands = new Map();
        loaded = false;
        lastError = String(error?.message || error);
        lastState = 'error';
      } finally {
        loading = null;
      }
      return commands;
    })();
    return loading;
  }

  function list() {
    return [...commands.values()];
  }

  function has(name) {
    return commands.has(String(name || ''));
  }

  function get(name) {
    return commands.get(String(name || '')) || null;
  }

  // The name a typed `/foo bar` refers to.
  function nameOf(line) {
    const match = /^\/([a-z][a-z0-9_-]*)(?=$|[\s])/i.exec(String(line || '').trim());
    return match ? match[1] : '';
  }

  function isCommandLine(line) {
    const name = nameOf(line);
    return Boolean(name) && commands.has(name);
  }

  // Run one command. The result is the kernel's own: `{ kind: 'success' | 'error', text }`.
  async function execute(line) {
    const text = String(line || '').trim();
    if (!text.startsWith('/')) return { kind: 'error', text: '命令必须以 / 开头。' };
    try {
      const result = await request('commands-execute', { sessionId: sessionId(), line: text });
      if (result?.result && typeof result.result === 'object') return result.result;
      return { kind: 'error', text: '内核没有返回命令结果。' };
    } catch (error) {
      return { kind: 'error', text: String(error?.message || error).slice(0, 300) };
    }
  }

  window.BBAHostCommands = {
    load, reload, list, has, get, nameOf, isCommandLine, execute,
    get loaded() { return loaded; },
    get error() { return lastError; },
    get state() { return lastState; },
  };
})();
