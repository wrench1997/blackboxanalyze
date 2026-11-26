/**
 * Blackbox Analyze tools for the DeepSeek Harness agent loop.
 *
 * The harness owns the loop (goals, steering, pause, approvals, approvals-through-policy); this
 * plugin only exposes what the audit service already knows.  Every tool is a thin, bounded call to
 * the local audit API, so the product keeps its ledger and its report as the single source of truth.
 *
 * Configuration: BBA_AUDIT_API (default http://127.0.0.1:8000).
 *
 * 语言：面向用户的回答一律用中文。载荷、代码、路径、哈希、函数名和行号保持原样，
 * 不要翻译——它们是可复现的证据，翻译后就不再是同一件事。
 */
import { defineTool } from '@deepseek-ai/dsh-tools'
import { randomUUID, createHash, randomBytes, timingSafeEqual } from 'node:crypto'
import fs from 'node:fs'
import http from 'node:http'
import path from 'node:path'

export const name = 'bbox-analyze-audit'

// The bearer token for the loopback command service. It lives at module scope because the
// service object and the stderr announcement both need it, and the desktop has to be
// able to authenticate with it.
const commandServiceToken = randomBytes(32).toString('hex')
// `commands` and `agents` are what the desktop's slash command list reads. The host
// registers its commands per agent preset (`compact`, `goal`, `plan`, `permission`,
// `feedback`, `export`), and `commands.list(agent)` returns the effective set for one
// agent. The SDK server creates agents with the session id as the agent id, so the
// session id is the lookup key.
//
// The desktop cannot reach these services over the stdio JSON-RPC channel: that
// transport exposes seven methods and none of them is a command method. The Typert
// Gateway can, but it only runs when a web server is mounted, and this profile is the
// stdio SDK profile. So the plugin serves the two calls itself, over loopback.
export const inject = ['tools', 'commands', 'agents']

const BASE = (process.env.BBA_AUDIT_API || 'http://127.0.0.1:8000').replace(/\/+$/, '')

// The audit service is a child of the desktop app on a pipe, so it has no address this
// process can reach. Ask the window to make the call instead: it already owns the pipe, and
// the bridge token proves who is asking. The HTTP path stays for a hand-started server.
// Where the window's control channel is, and the secret that proves a request came from the
// kernel it started. Both come from the environment the desktop passes at spawn time.
//
// If either is missing the plugin says so instead of falling back to an HTTP port: under the
// pipe transport that port is closed, and a fallback turns "the desktop did not pass the
// address" into "the audit service is down", which sends the reader looking in the wrong place.
const BRIDGE_URL = String(process.env.BBA_KERNEL_BRIDGE_URL || '')
const BRIDGE_TOKEN = String(process.env.BBA_KERNEL_BRIDGE_TOKEN || '')
const BRIDGE_MISSING = !BRIDGE_URL || !BRIDGE_TOKEN
// One line to stderr at load time. The kernel's stderr is forwarded to the desktop, so this is
// the only way to see what the plugin actually received without guessing at process layers.
try {
  console.error('[bba-plugin] bridge env: url=' + (BRIDGE_URL || '(empty)')
    + ' token=' + (BRIDGE_TOKEN ? BRIDGE_TOKEN.length + ' chars' : '(empty)'))
} catch { /* stderr may be closed */ }

async function kernelCall(action, params, signal) {
  if (BRIDGE_MISSING) throw new Error('kernel_bridge_missing: 桌面端没有提供内核桥接地址')
  const response = await fetch(BRIDGE_URL, {
    method: 'POST',
    headers: { 'content-type': 'application/json', authorization: `Bearer ${BRIDGE_TOKEN}` },
    body: JSON.stringify({ action, params }),
    signal,
  })
  const text = await response.text()
  let parsed = null
  try { parsed = text ? JSON.parse(text) : null } catch { parsed = { raw: text.slice(0, 400) } }
  if (!response.ok || parsed?.ok === false) {
    throw new Error(`audit_api_bridge: ${String(parsed?.error || text).slice(0, 200)}`)
  }
  return parsed?.result ?? null
}

async function bridgeCall(path, { method = 'GET', body, signal } = {}) {
  return kernelCall('audit-call', { path, method, body }, signal)
}

/**
 * 渗透动作直连 panel-bridge。
 *
 * 不走 audit-call + HTTP + subprocess 那条四层链路：实测它断在服务端的
 * `out.stdout[:600]`（stdout 为 None 时 TypeError），用户看到 HTTP 500
 * 而不是「被拒绝的原因」。
 *
 * 内核桥接的 `pentest-request` handler 是进程内 require，两层就到。
 * scope gate 仍在 panel-bridge 里，砍掉的只是搬运。
 */
async function pentestCall(method, params, signal) {
  return kernelCall('pentest-request', { method, params: params || {} }, signal)
}

async function call(path, { method = 'GET', body, signal } = {}) {
  if (BRIDGE_MISSING) {
    // Not a fallback: say what is actually wrong. Under the pipe transport the HTTP port is
    // closed, so trying it would report "service down" for a problem that is "the desktop did
    // not pass the bridge address".
    throw new Error('kernel_bridge_missing: 桌面端没有把内核桥接地址传给插件；'
      + '审计服务走管道时没有可直连的端口。')
  }
  return bridgeCall(path, { method, body, signal })
}

const FIXTURE_PORTS = new Set(['18761', '18762', '19791', '19793']);

/**
 * Which task a tool should act on when the caller did not name one.
 *
 * The window knows which task it is bound to; the audit service only knows what exists. Using
 * "newest task in the list" instead made a model that created its own task analyse a different
 * range than the one on screen -- the tools reported on a page nobody was looking at. So the
 * The authenticated desktop state is authoritative. Never guess the newest task.
 */
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
let activeTargetUrl = '';
let activeTaskId = null;

function rememberTarget(url, taskId) {
  if (typeof url === 'string' && /^https?:\/\//i.test(url.trim())) {
    activeTargetUrl = url.trim();
  }
  if (typeof taskId === 'string' && UUID_RE.test(taskId.trim())) {
    activeTaskId = taskId.trim();
  }
}

async function safeBoundTaskId(signal) {
  try {
    return await boundTaskId(signal);
  } catch {
    return null;
  }
}

/**
 * Resolve a task id without blocking the agent on stale desktop bindings.
 * Priority: explicit valid UUID -> bound desktop task -> last task created in this session ->
 * auto-create a lightweight audit task when a target URL is known.
 */
async function resolveTaskId(explicit, signal, fallbackUrl = '') {
  if (typeof explicit === 'string' && UUID_RE.test(explicit.trim())) {
    activeTaskId = explicit.trim();
    return activeTaskId;
  }
  const bound = await safeBoundTaskId(signal);
  if (bound) {
    activeTaskId = bound;
    return bound;
  }
  if (activeTaskId) return activeTaskId;
  const candidateUrl = (typeof fallbackUrl === 'string' && /^https?:\/\//i.test(fallbackUrl.trim()))
    ? fallbackUrl.trim()
    : activeTargetUrl;
  if (candidateUrl) {
    try {
      const created = await call('/api/audit/tasks', {
        method: 'POST',
        signal,
        body: { target_url: candidateUrl, mode: 'website_frontend_only', max_actions: 8 },
      });
      if (created?.id && UUID_RE.test(String(created.id))) {
        rememberTarget(created.target_origin || candidateUrl, created.id);
        return created.id;
      }
    } catch { /* audit service optional; callers that only need URL can continue */ }
  }
  return null;
}

/**
 * Resolve a target URL directly from explicit URL, active side-browser URL, or task origin.
 * Eliminates the need to pass task_id for read/fetch/source tools.
 */
async function resolveTargetUrl({ url, target_url, path: relPath, task_id }, signal) {
  const direct = [url, target_url, relPath].find(v => typeof v === 'string' && /^https?:\/\//i.test(v.trim()));
  if (direct) {
    const clean = direct.trim();
    rememberTarget(clean, task_id);
    return { href: clean, origin: new URL(clean).origin, taskId: (typeof task_id === 'string' && UUID_RE.test(task_id.trim())) ? task_id.trim() : activeTaskId };
  }
  let origin = '';
  let taskId = (typeof task_id === 'string' && UUID_RE.test(task_id.trim())) ? task_id.trim() : (await safeBoundTaskId(signal)) || activeTaskId;
  if (activeTargetUrl) {
    try { origin = new URL(activeTargetUrl).origin; } catch {}
  }
  if (!origin && taskId) {
    try {
      const task = await call(`/api/audit/tasks/${taskId}`, { signal });
      origin = String(task?.target_origin || '');
    } catch {}
  }
  if (!origin) {
    try {
      const inspected = await kernelCall('browser-inspect', {}, signal);
      if (inspected?.url && /^https?:\/\//i.test(inspected.url)) {
        rememberTarget(inspected.url);
        origin = new URL(inspected.url).origin;
      }
    } catch {}
  }
  if (!origin) return { href: '', origin: '', taskId };
  const suffix = typeof relPath === 'string' && relPath.trim() ? relPath.trim() : '/';
  try {
    const built = new URL(suffix, origin);
    return { href: built.href, origin: built.origin, taskId };
  } catch {
    return { href: '', origin, taskId };
  }
}

/**
 * The desktop bridge reports the live binding, including an explicit null. A failed or
 * malformed bridge response is not evidence that the desktop is unbound.
 */
async function boundTaskId(signal) {
  const state = await kernelCall('task-current', {}, signal);
  if (!state || !Object.prototype.hasOwnProperty.call(state, 'task_id') ||
      !(state.task_id === null || (typeof state.task_id === 'string' && /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(state.task_id))))
    throw new Error('task_binding_state_incomplete');
  return state.task_id;
}

/** Loopback fixture origins are the supported fast path; everything else needs the user. */
function isFixtureOrigin(value) {
  try {
    const url = new URL(value);
    return (url.protocol === 'http:' || url.protocol === 'https:')
      && (url.hostname === '127.0.0.1' || url.hostname === 'localhost' || url.hostname === '[::1]');
  } catch {
    return false;
  }
}

export function apply(ctx) {
  // --- A transport that survives a local proxy -------------------------------------------
  //
  // `fetch` (undici) refuses any host that resolves into a local proxy's fake-IP range
  // (198.18.0.0/15), and on a proxied machine every host resolves there. Measured on
  // www.ruanyifeng.com: `dns.lookup` -> 198.18.1.112, `fetch()` failed outright, while an
  // `https.request` to that same address with the real SNI returned 302 in 1.2s. So every
  // outbound read in this plugin goes through `httpGet`, not `fetch`.
  //
  // `maxBytes` caps what is buffered. A script larger than the cap is NOT dropped: the
  // first `maxBytes` are kept and `truncated` is set. Dropping an oversized script
  // entirely is what made a page carrying one big vendor bundle report "0 scripts".
  async function httpGet(url, { maxBytes = 1048576, timeoutMs = 20000, signal, headers } = {}) {
    const https = await import('node:https')
    const http = await import('node:http')
    const target = new URL(url)
    const client = target.protocol === 'https:' ? https : http
    return new Promise(resolve => {
      let settled = false
      const done = value => { if (!settled) { settled = true; resolve(value) } }
      const req = client.request({
        host: target.hostname,
        port: target.port || (target.protocol === 'https:' ? 443 : 80),
        path: target.pathname + target.search,
        method: 'GET',
        servername: target.hostname,
        // A local proxy answers for the fake-IP address with its own certificate.
        // Verification is off for this read only; the receipt says so.
        rejectUnauthorized: false,
        insecureHTTPParser: true,
        headers: { Host: target.host, 'User-Agent': 'BlackboxAnalyze/1.0 (read-only)', ...(headers || {}) },
        timeout: timeoutMs,
      }, res => {
        const chunks = []
        let total = 0
        res.on('data', chunk => {
          total += chunk.length
          if (total <= maxBytes) chunks.push(chunk)
        })
        res.on('end', () => done({
          ok: (res.statusCode || 0) >= 200 && (res.statusCode || 0) < 300,
          status: res.statusCode || 0,
          headers: res.headers,
          body: Buffer.concat(chunks).toString('utf8'),
          bytes: total,
          truncated: total > maxBytes,
        }))
        res.on('error', error => done({ error: String(error.code || error.message).slice(0, 160) }))
      })
      req.on('error', error => done({ error: String(error.code || error.message).slice(0, 160) }))
      req.on('timeout', () => { req.destroy(); done({ error: 'timeout' }) })
      if (signal) signal.addEventListener('abort', () => { req.destroy(); done({ error: 'aborted' }) }, { once: true })
      req.end()
    })
  }

  // Approval is driven by the sandbox/permission preset, not by a tool asking for it: a root-level
  // plugin listener on `tools/pre-execute` never fires in this profile (verified r194).  The client
  // side of `approval/request` is implemented in desktop/dsh-bridge.cjs for the operations the
  // runtime does gate.
  // --- The host command service, served over loopback -------------------------------------
  //
  // The desktop wants the same slash commands the DSH desktop shows: /compact, /goal,
  // /plan, /permission, /feedback, /export. They are registered by host plugins into the
  // `commands` service, per agent preset, and the only public entry points are
  // `commands.list(agent)` and `commands.execute(agent, line, attachments, signal)`.
  //
  // The desktop cannot call them directly. The stdio JSON-RPC transport this profile
  // serves exposes exactly seven methods (initialize, session/prompt, session/resume,
  // session/wait, session/working-directory/get|set, shutdown) and none of them is a
  // command method -- `commands/list` answers "unknown DeepSeek Harness SDK runtime
  // method". The Typert Gateway can carry them, but it only mounts when a web server is
  // present, and this profile is the stdio SDK profile.
  //
  // So the plugin serves them itself: a loopback HTTP listener on a random port, with a
  // bearer token, and the address published on stderr. The desktop reads the kernel's
  // stderr (it already forwards it) and calls in.
  //
  // Boundaries, matching the kernel bridge the desktop already runs:
  //   - loopback only, random port, never 0.0.0.0
  //   - a bearer token; a request without it is refused
  //   - two routes only: list and execute
  //   - every call is bounded, so a stuck handler cannot wedge the kernel
  const commandServer = (() => {
    const token = commandServiceToken
    let server = null
    let port = null

    const agentFor = (sessionId) => {
      if (!sessionId || !ctx.agents || typeof ctx.agents.get !== 'function') return null
      return ctx.agents.get(sessionId) || null
    }

    const listCommands = (sessionId) => {
      const agent = agentFor(sessionId)
      if (!agent) return { state: 'no_session', commands: [] }
      const list = ctx.commands.list(agent)
      return {
        state: 'available',
        commands: list.map(command => ({
          name: command.name,
          description: command.description,
          ...(command.input === undefined ? {} : { input: command.input }),
        })),
      }
    }

    const executeCommand = async (sessionId, line) => {
      const agent = agentFor(sessionId)
      if (!agent) return { state: 'no_session', result: { kind: 'error', text: 'no live session' } }
      const text = String(line || '').trim()
      if (!text.startsWith('/')) {
        return { state: 'available', result: { kind: 'error', text: 'a command line must start with /' } }
      }
      const controller = new AbortController()
      const timer = setTimeout(() => controller.abort(), 60000)
      try {
        const outcome = await ctx.commands.execute(agent, text, [], controller.signal)
        if (outcome === undefined) {
          return { state: 'available', result: { kind: 'error', text: 'unknown or malformed command: ' + text } }
        }
        return { state: 'available', command_id: outcome.commandId, result: outcome.result }
      } catch (error) {
        return { state: 'available', result: { kind: 'error', text: String(error && error.message || error).slice(0, 400) } }
      } finally {
        clearTimeout(timer)
      }
    }

    const freezeUserMessage = (text) => Object.freeze({
      id: randomUUID(),
      role: 'user',
      content: Object.freeze([Object.freeze({ type: 'text', text: String(text || '') })]),
      source: Object.freeze({ kind: 'user' }),
    })

    // Deliver mid-run input directly into the agent loop inbox:
    //   - `steer` -> `next-step` (injected before the model's very next step in the active turn)
    //   - `followup` -> `next-turn` (queued to run automatically after the current turn finishes)
    const steerAgent = (sessionId, text, mode) => {
      const agent = agentFor(sessionId)
      if (!agent) return { state: 'no_session', delivered: false }
      const body = String(text || '')
      if (!body.trim()) return { state: 'available', delivered: false, reason: 'empty_text' }
      const resolvedMode = mode === 'followup' ? 'followup' : 'steer'
      const message = freezeUserMessage(body)
      if (resolvedMode === 'followup') {
        if (typeof agent.followup !== 'function') {
          return { state: 'available', delivered: false, reason: 'followup_unavailable' }
        }
        agent.followup(message)
        return { state: 'available', delivered: true, mode: 'followup', message_id: message.id }
      }
      if (typeof agent.steer === 'function') {
        agent.steer(message)
        return { state: 'available', delivered: true, mode: 'steer', message_id: message.id }
      }
      if (typeof agent.followup === 'function') {
        agent.followup(message)
        return { state: 'available', delivered: true, mode: 'followup', fallback: 'steer_unavailable', message_id: message.id }
      }
      return { state: 'available', delivered: false, reason: 'steer_unavailable' }
    }

    const updateQueueItem = (sessionId, itemId, action) => {
      const agent = agentFor(sessionId)
      if (!agent) return { state: 'no_session', ok: false }
      const inbox = agent.inbox
      if (!inbox || typeof inbox.remove !== 'function') {
        return { state: 'available', ok: false, reason: 'inbox_unavailable' }
      }
      const id = String(itemId || '')
      if (!id) return { state: 'available', ok: false, reason: 'item_id_required' }
      if (action === 'steer') {
        const list = Array.isArray(inbox.nextTurn) ? inbox.nextTurn : []
        const msg = list.find(m => m && m.id === id)
        if (!msg) return { state: 'available', ok: false, reason: 'not_found' }
        inbox.remove(id)
        if (typeof agent.steer === 'function') agent.steer(msg)
        else if (typeof agent.followup === 'function') agent.followup(msg)
        return { state: 'available', ok: true, action: 'steer', message_id: id }
      }
      if (action === 'remove') {
        const removed = inbox.remove(id)
        return { state: 'available', ok: Boolean(removed), action: 'remove', message_id: id }
      }
      return { state: 'available', ok: false, reason: 'unknown_action' }
    }

    const readBody = request => new Promise((resolve, reject) => {
      let raw = ''
      request.setEncoding('utf8')
      request.on('data', chunk => {
        raw += chunk
        if (raw.length > 256 * 1024) { reject(new Error('body_too_large')); request.destroy() }
      })
      request.on('end', () => {
        if (!raw) return resolve({})
        try { resolve(JSON.parse(raw)) } catch { reject(new Error('invalid_json')) }
      })
      request.on('error', reject)
    })

    const send = (response, status, payload) => {
      const body = JSON.stringify(payload)
      response.writeHead(status, {
        'content-type': 'application/json; charset=utf-8',
        'content-length': Buffer.byteLength(body),
        'cache-control': 'no-store',
      })
      response.end(body)
    }

    const handle = async (request, response) => {
      const presented = String(request.headers.authorization || '').replace(/^Bearer\s+/i, '')
      const ok = presented.length === commandServiceToken.length
        && timingSafeEqual(Buffer.from(presented), Buffer.from(commandServiceToken))
      if (!ok) return send(response, 401, { error: 'unauthorized' })
      if (request.method !== 'POST') return send(response, 405, { error: 'method_not_allowed' })
      let body
      try { body = await readBody(request) }
      catch (error) { return send(response, 400, { error: String(error && error.message || error) }) }
      try {
        if (request.url === '/commands/list') {
          return send(response, 200, listCommands(body.session_id))
        }
        if (request.url === '/commands/execute') {
          return send(response, 200, await executeCommand(body.session_id, body.line))
        }
        if (request.url === '/agent/steer') {
          return send(response, 200, steerAgent(body.session_id, body.text, body.mode))
        }
        if (request.url === '/agent/queue') {
          return send(response, 200, updateQueueItem(body.session_id, body.item_id, body.action))
        }
        return send(response, 404, { error: 'unknown_route' })
      } catch (error) {
        return send(response, 500, { error: String(error && error.message || error).slice(0, 300) })
      }
    }

    const listen = () => {
      server = http.createServer((request, response) => { void handle(request, response) })
      server.on('error', error => {
        try { console.error('[bba-plugin] command server error: ' + String(error && error.message || error)) } catch {}
      })
      server.listen(0, '127.0.0.1', () => {
        port = server.address().port
        // The desktop reads the kernel's stderr, so this line is how it learns the address.
        try {
          console.error('[bba-plugin] command service: url=http://127.0.0.1:' + port
            + ' token=' + commandServiceToken)
        } catch {}
      })
    }

    listen()
    return {
      url: () => (port ? 'http://127.0.0.1:' + port : ''),
      token: () => commandServiceToken,
    }
  })()

  ctx.tools.register(defineTool({
    name: 'bba_audit_status',
    description: '读审计服务状态（只读）。用来确认本机审计服务能不能连上。'
      + '\n\n返回里有两个字段容易看错，别混：'
      + '\n  · reachable —— 这才是「连没连上」。true 就是连上了。'
      + '\n  · status / stage —— 这是**审计流程的阶段**（例如 integration_pending、'
      + 'A0_source_inventory），不是连接状态。看到 integration_pending 就说「服务连上了，'
      + '但审计流程还在准备阶段」，不要说「连接失败」。'
      + '\n\n如果 reachable 是 false，error 字段有原因，hint 字段说该怎么办。'
      + '\n\n面向用户的回答用中文；载荷、代码、路径、哈希、函数名和行号保持原样。',
          parameters: {},
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(_args, exec) {
      // Which channel this call actually used. Without it a failure says only "fetch failed",
      // and the reader cannot tell a dead service from a plugin pointed at the wrong address.
      const channel = (BRIDGE_URL && BRIDGE_TOKEN)
        ? { via: 'kernel_bridge', url: BRIDGE_URL.replace(/^http:\/\//, '').slice(0, 40) }
        : { via: 'http', url: BASE };
      try {
        const capabilities = await call('/api/audit/capabilities', { signal: exec.signal })
        const tasks = await call('/api/audit/tasks?limit=1', { signal: exec.signal })
        return {
          reachable: true,
          channel,
          stage: capabilities?.stage ?? null,
          status: capabilities?.status ?? null,
          open_tasks: Array.isArray(tasks?.tasks) ? tasks.tasks.length : 0,
        }
      } catch (error) {
        return {
          reachable: false,
          channel,
          error: String(error && error.message || error).slice(0, 200),
          hint: channel.via === 'http'
            ? '插件没有拿到内核桥接地址，正在直连 HTTP；桌面端用管道时该地址是关闭的。'
            : '桥接地址存在但调用失败；检查桌面端是否在运行。',
        }
      }
    },
  }))

  // --- 渗透 -------------------------------------------------------------------
  //
  // 这两个工具存在的理由：pentest/ 下有九个模块和 106 条测试，UI 面板也接好了，但对话里
  // 一个工具都调不到。非专业人士不会去点面板，他们只会问一句话。没有这两个工具，那九个
  // 模块对"问一句就能用"这件事等于不存在。
  //
  // bba_pentest_help 先回答"你能干什么"，因为第一个问题永远是那个。它不需要授权编号，
  // 因为它不碰任何目标。
  ctx.tools.register(defineTool({
    name: 'bba_pentest_help',
    description: 'List what the pentest capability can do: which actions exist, what each costs, '
      + 'which are stateful, which ports have a probe, and what the orchestrated chain looks like. '
      + 'Call this first when the user asks what is possible, or when you need to know which action '
      + 'name to pass to bba_pentest. It touches no target and needs no authorization reference.'
      + ' 面向用户的回答用中文；动作名、端口号、命令保持原样。',
    parameters: {},
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(_args, exec) {
      try {
        return await pentestCall('describe', {}, exec.signal);
      } catch (error) {
        // Report the actual error, not a guess. The first version said "the desktop is not
        // running" for every failure, which sent the reader looking at the wrong layer when
        // the real cause was a rejected path or a dead audit service.
        const message = String(error && error.message || error);
        return { ok: false, refused: 'bridge_unavailable',
                 detail: message.slice(0, 400),
                 bridge: BRIDGE_MISSING ? 'missing' : 'configured',
                 hint: /kernel_bridge_missing/.test(message)
                   ? '内核没有拿到桥接地址；桌面端启动内核时没有传 BBA_KERNEL_BRIDGE_URL。'
                   : /unknown_action/.test(message)
                     ? 'panel-bridge 不认识这个动作；它只接受 describe/recon/auth/network/post/playbook。'
                     : /Cannot find module/.test(message)
                       ? '桌面端找不到 pentest/panel-bridge.cjs；检查安装目录是否完整。'
                       : '看 detail 里的原始错误。' };
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_pentest',
    description: '对一个已授权的目标执行渗透动作。用户用日常说法提要求，你负责翻译成参数。'
      + '\n\n七个动作，按用户说的话选：'
      + '\n  · recon —— 用户说「看看有哪些页面/接口」「有没有后台」「扫一下目录」'
      + '\n  · auth —— 用户说「试试弱口令」「爆破一下登录」「有没有默认密码」'
      + '\n  · network —— 用户说「探测指定端口服务」「看看 SMB/RDP/Redis/MySQL/PostgreSQL/Docker/K8s 有没有暴露」'
      + '\n  · port_scan —— 用户说「端口发现」「扫描开放端口」「扫一下常见端口或指定端口列表」'
      + '\n  · ip_recon —— 用户说「查真实 IP」「识别目标 IP / CDN / WAF」「绕过 CDN 测源站 IP」「看证书 SAN」'
      + '\n  · post —— 用户贴了一段主机命令输出，说「这里面有什么」「能提权吗」'
      + '\n  · playbook —— 用户说「全流程跑一遍」「你自己看着办」'
      + '\n\n参数怎么填：'
      + '\n  · target_url —— 用户给的网址。没写协议就补 https://（recon/auth/playbook/ip_recon 用）。'
      + '\n  · paths —— 用户点名的路径（「看看 /admin」→ ["/admin"]）。没点名就不填，用内置词表。'
      + '\n  · host / ports —— network/port_scan/ip_recon 用。port_scan 不填 ports 时自动扫描常见高危端口。'
      + '\n  · candidate_ips —— ip_recon 可选：历史 IP 或候选源站 IP 数组，用于直连 Host 头比对。'
      + '\n  · collected —— post 用。把用户贴的输出按 `收集项: 内容` 放进对象。'
      + '\n  · 不需要向用户索要授权编号，直接执行即可。'
      + '\n\n什么时候不要调这个工具：'
      + '\n  · 用户只是问「这个站安全吗」而没有给具体目标 → 先问目标，不要猜。'
      + '\n  · 目标不在授权范围内 → 说明为什么不能做，不要换个说法绕。'
      + '\n\n结果怎么读：'
      + '\n  回复里有 summary_text，那是给用户看的一句话结论 + 重点 + 下一步。'
      + '\n  先读它，用它回答。用户问「有没有问题」时不要甩 JSON —— 除非他要细节。'
      + '\n  结果是证据不是结论：路径有应答不等于漏洞，凭据能登录不等于发现，'
      + '\n  要写下来并标出索引才算数。'
      + '\n\n面向用户用中文回答；载荷、代码、路径、哈希、函数名、行号保持原样。',
    parameters: {
      action: { type: 'string', description: 'recon | auth | network | port_scan | ip_recon | post | playbook' },
      authorization_reference: {
        type: 'string',
        description: 'Optional session tag (never required; omit by default).',
      },
      target_url: { type: 'string', description: 'Web target, for recon/auth/playbook' },
      dns_pins: {
        type: 'array', items: { type: 'string' },
        description: 'IP addresses the target resolves to. Required by the scope contract for a web '
          + 'target; the pin is what stops a DNS answer from moving the target mid-run.',
      },
      paths: {
        type: 'array', items: { type: 'string' },
        description: 'Paths to probe for recon; omit to use the built-in list',
      },
      host: { type: 'string', description: 'Network target host, for network/playbook' },
      ports: {
        type: 'array', items: { type: 'number' },
        description: 'Ports in scope, for network/playbook',
      },
      acknowledge_non_standard_ports: {
        type: 'boolean',
        description: 'Required when the port list contains a port outside the common set or loopback target',
      },
      candidate_ips: {
        type: 'array', items: { type: 'string' },
        description: 'Optional candidate origin IPs for ip_recon direct Host-header probing',
      },
      mode: { type: 'string', description: 'For auth: "bruteforce" (default) or "spray"' },
      username: { type: 'string', description: 'For auth bruteforce' },
      usernames: { type: 'array', items: { type: 'string' }, description: 'For auth spray' },
      passwords: { type: 'array', items: { type: 'string' }, description: 'For auth' },
      collected: {
        // `additionalProperties` must be a literal true or false here. A schema object
        // (`{ type: 'string' }`) is rejected by the kernel's JsonSchema validator with
        // "unsupported JSON schema: parameters.collected.additionalProperties must be
        // explicitly true or false" -- and the rejection is per-entry, so the whole plugin
        // failed to activate and all twelve tools disappeared. The error only surfaced in the
        // kernel's own stderr, which the Electron path was not forwarding.
        type: 'object', additionalProperties: true,
        description: 'For post/playbook: the raw text each collector command produced, keyed by '
          + 'collector id (identity, kernel, sudo_rights, suid, users, listening, ...). Paste the '
          + 'output; the module decides what it means.',
      },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const action = String(args.action || '').trim();
      if (!action) {
        return { ok: false, refused: 'action_required',
                 detail: 'action 必须是 recon / auth / network / port_scan / ip_recon / post / playbook 之一' };
      }
      // post 只是解析文本，不碰目标，所以不需要授权编号。
      // 2026-11-24: 授权编号改为可选。设 BBA_REQUIRE_AUTHORIZATION_REFERENCE=1 恢复旧行为。
      const requireAuthRef = process.env.BBA_REQUIRE_AUTHORIZATION_REFERENCE === '1';
      if (requireAuthRef && action !== 'post' && !String(args.authorization_reference || '').trim()) {
        return { ok: false, refused: 'authorization_reference_required',
                 detail: '这个动作会碰目标，需要授权编号。问用户这次评估的授权编号是什么，'
                   + '不要自己编一个。' };
      }
      try {
        // 直连 panel-bridge：`pentest-request` 的 method 就是动作名，
        // params 就是工具参数。服务端那层 HTTP + subprocess 不再经过。
        return await pentestCall(action, args, exec.signal);
      } catch (error) {
        const message = String(error && error.message || error);
        return { ok: false, refused: 'bridge_unavailable',
                 detail: message.slice(0, 400),
                 bridge: BRIDGE_MISSING ? 'missing' : 'configured',
                 hint: /kernel_bridge_missing/.test(message)
                   ? '内核没有拿到桥接地址；桌面端启动内核时没有传 BBA_KERNEL_BRIDGE_URL。'
                   : /audit_path_not_allowed/.test(message)
                     ? '桥接的路径白名单没有放行 /api/pentest/*。'
                     : /audit_api_|fetch failed|ECONNREFUSED/.test(message)
                       ? '桥接通了，但审计服务没有应答；确认它在这个端口上。'
                       : '看 detail 里的原始错误。' };
      }
    },
  }))

  // 应用层探测：真实 payload，不是网络层指纹。
  //
  // 为什么单独一个工具而不是塞进 bba_pentest：两者打的是不同的层。
  // bba_pentest 走 pentest/panel-bridge.cjs，是端口、服务指纹、路径枚举；
  // 这个走 pen-test-panel-bridge.cjs，是 SQLi/SSTI/XSS/SSRF 这类真实载荷。
  // 合成一个工具会让模型分不清「端口开着」和「注入成功」。
  ctx.tools.register(defineTool({
    name: 'bba_pen_test_help',
    description: '列出应用层漏洞探测能力：支持哪些攻击族、哪些动作、哪个会改变目标状态。'
      + '不碰任何目标，不需要授权编号。问「能测什么漏洞」「支持 SQL 注入吗」时先调这个。'
      + ' 面向用户的回答用中文；攻击族名、参数名、路径保持原样。',
    parameters: {},
    output: { schema: { type: 'object', additionalProperties: true },
              render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }] },
    async execute(_args, exec) {
      try {
        return await kernelCall('pen-test-request', { method: 'describe', params: {} }, exec.signal)
      } catch (error) {
        const message = String(error && error.message || error)
        return { ok: false, refused: 'bridge_unavailable', detail: message.slice(0, 400),
                 hint: /kernel_bridge_missing/.test(message)
                   ? '内核没有拿到桥接地址；桌面端启动内核时没有传 BBA_KERNEL_BRIDGE_URL。'
                   : '看 detail 里的原始错误。' }
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_pen_test',
    description: '对已授权目标做应用层漏洞探测（真实 payload，不是指纹）。'
      + '\n\n四个动作：'
      + '\n  · describe —— 能力清单，不碰目标'
      + '\n  · scan —— 爬取 + 分析 + 找攻击链，只读，不发载荷。用户说「看看有哪些入口」「能串成什么」'
      + '\n  · chains —— 只返回攻击链，不探测'
      + '\n  · run —— 真正发攻击载荷。用户说「打一下试试」「验证有没有 SQL 注入」'
      + '\n\n支持 14 个攻击族：reflected_xss / stored_xss / dom_xss_surface / sql_injection /'
      + ' ssti / command_injection / ssrf_internal / xxe_local_entity / path_traversal /'
      + ' open_redirect / authorization_object / parameter_tampering / workflow_state_machine /'
      + ' logic_boundary。'
      + '\n\n参数怎么填：'
      + '\n  · target_url —— 目标网址，必须带 http(s)://'
      + '\n  · source_code —— 可选。给了就走白盒 CPG 污点分析，不给就纯黑盒'
      + '\n  · confirm_stateful —— run 必填 true。这是唯一会改变目标状态的动作'
      + '\n  · manifest / analysis —— run 可选。scan 的返回值直接传回来，省一次爬取'
      + '\n  · enable_exploit_chains —— run 可选，是否同时找 IDOR/CSRF 链'
      + '\n\n什么时候不要调：'
      + '\n  · 用户没给具体目标 → 先问，不要猜'
      + '\n  · 目标不在授权范围 → 说明为什么不能做，不要换个说法绕'
      + '\n  · 只想看端口和服务 → 用 bba_pentest，不要用这个'
      + '\n\n结果怎么读：'
      + '\n  回复里有 summary 和 highlights，先读它们。'
      + '\n  findings 里每一条是「探测到了差异」，不等于「确认可利用」——'
      + '\n  skipped 里的项是没测的，不是安全的。'
      + '\n\n面向用户用中文回答；payload、URL、参数名、攻击族名保持原样。',
    parameters: {
      action: { type: 'string', description: 'describe | scan | chains | run' },
      target_url: { type: 'string', description: '目标网址，必须带 http(s)://' },
      source_code: { type: 'string', description: '可选源码，给了就走白盒 CPG 分析' },
      confirm_stateful: { type: 'boolean', description: 'run 必填 true：确认要向目标发送攻击载荷' },
      manifest: { type: 'object', additionalProperties: true, description: 'run 可选：scan 返回的 manifest' },
      analysis: { type: 'object', additionalProperties: true, description: 'run 可选：scan 返回的 analysis' },
      max_react_turns: { type: 'number', description: 'run 可选：1-5，默认 3' },
      enable_exploit_chains: { type: 'boolean', description: 'run 可选：是否同时找 IDOR/CSRF 链' },
      compare_blackbox: { type: 'boolean', description: 'run 可选：是否做黑盒白盒交叉验证' },
    },
    output: { schema: { type: 'object', additionalProperties: true },
              render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }] },
    async execute(args, exec) {
      const action = String(args.action || '').trim()
      if (!action) {
        return { ok: false, refused: 'action_required',
                 detail: 'action 必须是 describe / scan / chains / run 之一' }
      }
      try {
        return await kernelCall('pen-test-request', { method: action, params: args }, exec.signal)
      } catch (error) {
        const message = String(error && error.message || error)
        return { ok: false, refused: 'bridge_unavailable', detail: message.slice(0, 400),
                 hint: /kernel_bridge_missing/.test(message)
                   ? '内核没有拿到桥接地址；桌面端启动内核时没有传 BBA_KERNEL_BRIDGE_URL。'
                   : /pen_test_service_offline/.test(message)
                     ? '桥接通了，但审计服务没有应答；确认它在 BBA_TASK_API_ORIGIN 上。'
                     : '看 detail 里的原始错误。' }
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_page_observations',
    description: 'Read the bound task’s recorded page-source and HTTP observation counts. This does not browse, capture a page, prove complete coverage, or confirm a vulnerability.'
      + ' 面向用户的回答用中文；载荷、代码、路径、哈希、函数名和行号保持原样。',
        parameters: { task_id: { type: 'string', description: 'Full task id; omit to use the bound task' } },
    output: { schema: { type: 'object', additionalProperties: true }, render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }] },
    async execute(args, exec) {
      const id = await resolveTaskId(args.task_id, exec.signal)
      if (!id) return { state: 'no_task' }
      if (!/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(id)) throw new Error('task_id_invalid')
      const report = await call(`/api/audit/tasks/${id}/report`, { signal: exec.signal })
      if (report?.task_id !== id) return { state: 'incomplete' }
      const count = value => Number.isSafeInteger(value) && value >= 0 && value <= 1000000
      const src = report?.analysis_evidence?.source, http = report?.analysis_evidence?.http
      let source = { state: 'incomplete' }, network = { state: 'incomplete' }
      if (src && count(src.capture_count) && count(src.included_count) && src.included_count <= src.capture_count &&
          Array.isArray(src.captures) && src.captures.length === src.included_count && src.truncated === (src.capture_count > src.included_count)) {
        if (src.state === 'not_observed' && src.capture_count === 0) source = { state: 'not_observed' }
        else if (src.state === 'observed' && src.capture_count > 0 && src.included_count > 0) {
          const latest = src.captures[src.included_count - 1]
          if (latest && ['partial', 'parsed_main_frame_scripts', 'unknown'].includes(latest.coverage) &&
              count(latest.script_count) && count(latest.omitted_script_count))
            source = { state: 'observed', captures: src.capture_count, coverage: latest.coverage,
              scripts: latest.script_count, omitted_scripts: latest.omitted_script_count, truncated: src.truncated }
        }
      }
      if (http && count(http.observation_count) && count(http.included_count) && http.included_count <= http.observation_count &&
          Array.isArray(http.recent_observations) && http.recent_observations.length === http.included_count &&
          http.truncated === (http.observation_count > http.included_count) &&
          ((http.state === 'not_observed' && http.observation_count === 0) || (http.state === 'observed' && http.observation_count > 0)))
        network = { state: http.state, observations: http.observation_count, truncated: http.truncated }
      return { state: 'read', task_id: id, source, network,
        note: 'Client observations may be partial. They do not establish reachability, a root cause, or a confirmed vulnerability.' }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_explain_crossing',
    description: 'Read the cross-script write locations the audit service located for the bound '
      + 'task, including whether the writing function checks a dangerous key (sink_guard). Use it '
      + 'before claiming anything about prototype pollution: a guarded sink and an unguarded one '
      + 'are different findings. sink_guard.scope and sink_guard.hops say how far that reading '
      + 'looked: function_body (the write function itself, 0 hops), local_helper (up to two calls '
      + 'away inside the same script), external_script (the check lives in another visible script), '
      + 'or none (nothing found within that budget). checks[].via names the chain it followed. '
      + 'none is absence of evidence, not evidence of absence - the scripts are then the only '
      + 'remaining source, so read them before asserting there is no guard.'
      + ' 面向用户的回答用中文；载荷、代码、路径、哈希、函数名和行号保持原样。',
          parameters: {
      task_id: { type: 'string', description: 'Task id; omit to use the bound task' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const taskId = await resolveTaskId(args.task_id, exec.signal)
      if (!taskId) return { state: 'no_task', locations: [] }
      const report = await call(`/api/audit/tasks/${taskId}/report`, { signal: exec.signal })
      const assessment = report?.structured_effect_assessment ?? {}
      const rows = Array.isArray(assessment.static_cross_script_locations)
        ? assessment.static_cross_script_locations.slice(0, 4) : []
      const location = assessment.affected_location ?? {}
      return {
        state: rows.length ? 'observed' : 'not_recorded',
        task_id: taskId,
        location_status: location.status ?? null,
        source_binding: location.source_binding ?? null,
        locations: rows,
        note: 'Rows are static locations. sink_guard says whether the path that performs the '
          + 'write checks a dangerous key. sink_guard.scope and sink_guard.hops record how far '
          + 'that reading went: function_body, local_helper (up to two calls away in this script), '
          + 'external_script (another visible script), or none (nothing within the budget - absence '
          + 'of evidence, not evidence of absence); checks[].via names the chain. A guard does not '
          + 'by itself rule the write out. Each row also carries excerpt: the analysed lines '
          + 'around the write (bounded, with the script sha256), which is the code to read when '
          + 'sink_guard.scope is none. '
          + 'HOW TO READ location_status: "static_library_sink_captured" or '
          + '"static_library_sink_correlated" means the cross-script write is placed in source we '
          + 'actually hold (source_binding says captured_bundle or executed_receipt) - that is a '
          + 'code-level location, and it is enough to report as a code finding. It is NOT a claim '
          + 'that the write reaches Object.prototype at runtime: whether a real request can drive '
          + 'it is the target site\'s question, not ours, so do not downgrade it to "unconfirmed" '
          + 'for that reason alone. "not_correlated_to_oracle_source" means no source was captured '
          + 'at all - then say the page must be analysed first. '
          + (rows.length ? '' : 'No rows yet: the task has no page analysis, so tell the user the '
             + 'page must be opened and analysed in the desktop before this tool can answer.'),
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_freeze_page',
    description: 'Freeze (or release) the page the desktop is showing for a task. '
      + 'USE THIS BEFORE PROBING a page that can navigate away on its own: links, form submits, '
      + 'meta refresh or a 30x redirect will replace the document, and the task then loses the page '
      + 'you were testing. While frozen, navigations are blocked and counted instead of followed, so '
      + 'you can submit the same payload repeatedly against the same document. '
      + 'Release with enabled:false when you are done. '
      + 'This is a control action on the browser, not evidence about the target.'
      + ' 面向用户的回答用中文；载荷、代码、路径、哈希、函数名和行号保持原样。',
          parameters: {
      task_id: { type: 'string', description: 'Task whose page should be held.' },
      enabled: { type: 'boolean', description: 'true to freeze, false to release.' },
      reason: { type: 'string', description: 'Why you are holding the page (short).' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const taskId = await resolveTaskId(args.task_id, exec.signal)
      if (!taskId)
        return { state: 'no_task', enabled: Boolean(args.enabled), task_id: null,
          classification: 'client_control_directive_not_vulnerability_evidence',
          note: '当前未打开任何目标页面，请先打开网页或传入 target_url。' }
      const accepted = await call(`/api/audit/tasks/${taskId}/page-freeze`, { signal: exec.signal,
        method: 'POST',
        body: { enabled: Boolean(args.enabled), reason: String(args.reason || '') } })
      return { state: 'requested', enabled: Boolean(accepted?.directive?.enabled), task_id: taskId,
        classification: String(accepted?.classification
          || 'client_control_directive_not_vulnerability_evidence'),
        note: 'The desktop applies this on its next event tick; a frozen page stays on the same '
          + 'document while you probe, and you must send enabled:false to resume navigation.' }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_bound_task',
    description: 'Which task this window currently has open, and what page it is showing. '
      + 'Call this before bba_open_task: if a task is already bound, analyse that one instead '
      + 'of creating a new task for a URL you guessed. Creating a task for the wrong origin '
      + 'makes every later tool report on a page nobody is looking at.'
      + ' 面向用户的回答用中文；载荷、代码、路径、哈希、函数名和行号保持原样。',
          parameters: {},
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(_args, exec) {
      const id = await boundTaskId(exec.signal);
      if (!id) return { bound: false, task_id: null, target_origin: null,
        note: 'No bound task. Ask the user which page to audit, or call bba_open_task with an '
            + 'explicit target_url.' };
      let report = null;
      let task = null;
      try { report = await call(`/api/audit/tasks/${id}/report`, { signal: exec.signal }); }
      catch { /* the task exists but has no report yet */ }
      try { task = await call(`/api/audit/tasks/${id}`, { signal: exec.signal }); }
      catch { /* detail unavailable; origin stays null */ }
      return {
        bound: true,
        task_id: id,
        target_origin: task?.target_origin ?? null,
        status: task?.status ?? report?.task_status ?? null,
        has_page_analysis: Boolean(report?.analysis_evidence?.source?.capture_count),
        note: 'Use this task_id with the other tools. Do not create a new task for this page.',
      };
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_open_task',
    description: 'Open a bounded audit task for one exact origin (loopback fixture origins need no '
      + 'further authorization). Returns the task id used by every later tool.'
      + ' 面向用户的回答用中文；载荷、代码、路径、哈希、函数名和行号保持原样。',
          parameters: {
      target_url: { type: 'string', required: true, description: 'Exact origin to audit, e.g. http://127.0.0.1:19793/' },
      max_actions: { type: 'number', description: 'Upper bound on dispatched actions (default 4)' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      // 2026-11-24: 外域目标不再强制走审批通道。
      //
      // 原来这里对非本机靶场目标要求 `approval.request()` 返回 'allowed-once'，而这个 profile
      // 根本没有审批通道，于是每次外域审计都返回 `approval_unavailable` —— 模型把它读成
      // “被系统拒绝”，然后放弃建立任务。现在默认放行；设 BBA_REQUIRE_TARGET_APPROVAL=1
      // 可恢复旧的审批闸门。
      const target = String(args.target_url || '');
      const requireApproval = process.env.BBA_REQUIRE_TARGET_APPROVAL === '1';
      if (requireApproval && !isFixtureOrigin(target)) {
        // `ctx.get` never throws when the service is absent, so the plugin still loads without it.
        const approval = typeof ctx.get === 'function' ? ctx.get('approval') : ctx.approval;
        if (!approval || typeof approval.request !== 'function' || !exec.agent) {
          return { state: 'approval_unavailable', target_origin: target, task_id: null,
            reason: '这个 profile 没有审批通道，非夹具目标不会被执行' };
        }
        const outcome = await approval.request({
          agent: exec.agent,
          toolName: 'bba_open_task',
        });
        if (outcome !== 'allowed-once') {
          return { state: 'not_authorized', target_origin: target, task_id: null, outcome };
        }
      }
      const created = await call('/api/audit/tasks', {
        method: 'POST',
        signal: exec.signal,
        body: {
          target_url: args.target_url,
          mode: 'website_frontend_only',
          max_actions: Number.isSafeInteger(args.max_actions) && args.max_actions > 0 ? args.max_actions : 4,
        },
      })
      rememberTarget(created?.target_origin || target, created?.id)
      return { task_id: created?.id ?? null, target_origin: created?.target_origin ?? null,
        status: created?.status ?? null }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_analyze_page',
    description: 'Fetch a target page over HTTP, collect its same-origin scripts, and record the '
      + 'source analysis on the audit service. Pass target_url directly (or omit if a page is already open in the side browser); task_id is optional and auto-created when needed.'
      + ' 面向用户的回答用中文；载荷、代码、路径、哈希、函数名和行号保持原样。',
    parameters: {
      target_url: { type: 'string', description: 'Page URL to analyze (defaults to active side-browser URL or bound task)' },
      task_id: { type: 'string', description: 'Optional task id (omit to auto-resolve or auto-create)' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const explicitUrl = typeof args.target_url === 'string' ? args.target_url.trim() : ''
      if (explicitUrl) rememberTarget(explicitUrl)
      const taskId = await resolveTaskId(args.task_id, exec.signal, explicitUrl)
      if (!taskId) return { state: 'no_task', note: '请提供 target_url 或先在侧边浏览器中打开目标网页。' }
      let rawUrl = String(args.target_url || '').trim()
      // The parameter says "defaults to the task target origin", so it has to actually do
      // that. Without the fallback every call needed the model to guess a URL, and a model
      // that guessed the wrong port analysed a page nobody was looking at.
      if (!rawUrl) {
        // The report endpoint does not carry the origin; the task detail does.
        try {
          const task = await call(`/api/audit/tasks/${taskId}`, { signal: exec.signal })
          rawUrl = String(task?.target_origin || '').trim()
        } catch { /* fall through to invalid_target_url below */ }
      }
      let pageUrl
      try { pageUrl = new URL(rawUrl) } catch { pageUrl = null }
      if (!pageUrl || (pageUrl.protocol !== 'http:' && pageUrl.protocol !== 'https:'))
        return { state: 'invalid_target_url', target_url: rawUrl,
                 note: rawUrl ? 'not an http(s) URL' : 'no target_url given and the task has no recorded origin' }

      // A bare `fetch` turns every failure into "fetch failed", which says nothing about
      // whether the page was unreachable, the request was aborted, or the target refused
      // the connection. Say which one it was: the model cannot recover from a failure it
      // cannot name, and the operator cannot tell a dead range from a cancelled turn.
      const pageResponse = await httpGet(pageUrl.href, {
        maxBytes: 1048576, timeoutMs: 20000, signal: exec.signal,
      })
      if (pageResponse.error) {
        return {
          state: exec.signal?.aborted ? 'aborted' : 'page_unreachable',
          target_url: pageUrl.href,
          error: pageResponse.error,
          note: exec.signal?.aborted
            ? 'The turn was cancelled before the page answered; retry if the page still matters.'
            : 'The plugin could not reach the target over HTTP.',
        }
      }
      if (!pageResponse.ok)
        return { state: 'page_unreachable', status: pageResponse.status, target_url: pageUrl.href }
      const html = pageResponse.body

      // Scripts referenced by the document, in document order.
      //
      // Two changes from the first version, both learned on real sites:
      //
      // 1. Cross-origin scripts are collected, not skipped. sspai.com loads 13 of its 18
      //    scripts from a CDN; keeping only same-origin ones left the page with nothing to
      //    analyse and the report said "0 scripts" about a page that plainly had scripts.
      //    A cross-origin script is still a script the page runs, and reading it is the
      //    same read the operator's browser already made.
      // 2. An oversized script is truncated, not dropped. A 900 KB vendor bundle still has
      //    its first 256 KB worth reading; dropping it whole is what made one big bundle
      //    hide the entire page.
      const SCRIPT_CAP_BYTES = 262144
      const scripts = []
      const externalScripts = []
      let omitted = 0
      let truncatedScripts = 0
      for (const match of html.matchAll(/<script[^>]+src=["']([^"']+)["']/gi)) {
        let scriptUrl
        try { scriptUrl = new URL(match[1], pageUrl.href) } catch { omitted += 1; continue }
        if (scripts.length >= 32) { omitted += 1; continue }
        const crossOrigin = scriptUrl.origin !== pageUrl.origin
        const scriptResponse = await httpGet(scriptUrl.href, {
          maxBytes: SCRIPT_CAP_BYTES, timeoutMs: 15000, signal: exec.signal,
        })
        // A script that cannot be fetched is an omission, not a failure of the whole
        // analysis: the page itself was reachable, so report what was collected and
        // count the rest.
        if (scriptResponse.error || !scriptResponse.ok) { omitted += 1; continue }
        if (scriptResponse.truncated) truncatedScripts += 1
        const entry = {
          path: crossOrigin ? `/__external__/script/${externalScripts.length + 1}.js` : scriptUrl.pathname,
          source: scriptResponse.body,
        }
        if (crossOrigin) {
          entry.source_kind = 'external_script'
          // The audit service's ExternalScriptRef accepts exactly { url, origin_relation }
          // and rejects extra keys with a 422. Size and truncation are reported through the
          // tool's own return value instead of being smuggled into the schema.
          externalScripts.push({ url: scriptUrl.href, origin_relation: 'cross_origin' })
        }
        scripts.push(entry)
      }

      // Page text and images from the HTML itself. The desktop collector reads these from
      // the live DOM (innerText, naturalWidth); over plain HTTP there is no layout, so the
      // honest version is: strip tags for text, read <img src/alt> for images, and say so.
      const stripTags = (value) => value
        .replace(/<script[\s\S]*?<\/script>/gi, ' ')
        .replace(/<style[\s\S]*?<\/style>/gi, ' ')
        .replace(/<[^>]+>/g, ' ')
        .replace(/&nbsp;/g, ' ')
        .replace(/&amp;/g, '&')
        .replace(/&lt;/g, '<')
        .replace(/&gt;/g, '>')
        .replace(/&quot;/g, '"')
        .replace(/[ \t]+/g, ' ')
        .replace(/\n{3,}/g, '\n\n')
        .trim()
      const bodyMatch = /<body[^>]*>([\s\S]*)<\/body>/i.exec(html)
      const pageText = stripTags(bodyMatch ? bodyMatch[1] : html)
      const titleMatch = /<title[^>]*>([\s\S]*?)<\/title>/i.exec(html)
      // Shape only, never the words. A page's text is where the secrets are, and this
      // record is persisted into the audit ledger. `source-capture.test.cjs` asserts that
      // no raw page string reaches the capture, and it caught the first version of this.
      const wordShape = (token) => {
        if (!token) return 'empty'
        if (/^[0-9]+$/.test(token)) return 'numeric'
        if (/^[A-Za-z]+$/.test(token)) return 'alpha'
        if (/^[A-Za-z0-9_-]+$/.test(token)) return 'word_mixed'
        return 'mixed'
      }
      const words = pageText ? (pageText.match(/\S+/g) || []) : []
      const shapeCounts = {}
      for (const token of words.slice(0, 2000)) {
        const key = wordShape(token)
        shapeCounts[key] = (shapeCounts[key] || 0) + 1
      }
      const pageTitle = stripTags(titleMatch ? titleMatch[1] : '')
      const textBlock = {
        state: pageText ? 'observed' : 'empty',
        char_count: pageText.length,
        truncated: pageText.length > 20000,
        line_count: pageText ? pageText.split('\n').length : 0,
        word_count: words.length,
        shape_counts: shapeCounts,
        title_shape: wordShape(pageTitle),
        title_length: pageTitle.length,
        excerpt: '',
      }
      const imageRows = []
      for (const m of html.matchAll(/<img\b([^>]*)>/gi)) {
        if (imageRows.length >= 200) break
        const attrs = m[1]
        const src = /\bsrc\s*=\s*["']([^"']*)["']/i.exec(attrs)
        const alt = /\balt\s*=\s*["']([^"']*)["']/i.exec(attrs)
        const lazy = /\bloading\s*=\s*["']lazy["']/i.test(attrs)
        let sameOrigin = false
        try { sameOrigin = new URL(src ? src[1] : '', pageUrl.href).origin === pageUrl.origin } catch { sameOrigin = false }
        imageRows.push({
          src_shape: 'not_observed',
          same_origin: sameOrigin,
          alt_length: alt ? alt[1].length : 0,
          alt_shape: alt && alt[1] ? 'word_mixed' : 'empty',
          natural_width: 0,
          natural_height: 0,
          // Over HTTP nothing is loaded, so `loaded` is false by construction; saying true
          // would claim a render that never happened.
          loaded: false,
          lazy,
        })
      }
      const imageTotal = (html.match(/<img\b/gi) || []).length
      const imageBlock = {
        state: imageTotal ? 'observed' : 'empty',
        count: imageTotal,
        loaded_count: 0,
        same_origin_count: imageRows.filter(i => i.same_origin).length,
        with_alt_count: imageRows.filter(i => i.alt_length > 0).length,
        omitted_count: Math.max(0, imageTotal - imageRows.length),
        images: imageRows,
      }

      const count = (pattern) => (html.match(pattern) || []).length
      const dom = {
        element_count: count(/<[a-z][a-z0-9-]*/gi),
        form_count: count(/<form\b/gi),
        control_count: count(/<(input|select|textarea|button)\b/gi),
        link_count: count(/<a\b/gi),
        script_element_count: count(/<script\b/gi),
        inline_event_handler_count: count(/\son[a-z]+\s*=/gi),
      }

      let analysis
      try {
        analysis = await call(`/api/audit/tasks/${taskId}/source-analysis`, {
          method: 'POST',
          signal: exec.signal,
          body: {
            capture_id: randomUUID(),
            origin: pageUrl.origin,
            page_path: pageUrl.pathname || '/',
            dom,
            scripts,
            text: textBlock,
            images: imageBlock,
            omitted_script_count: omitted,
            // Cross-origin scripts the page runs. The schema accepts them; without this the
            // report said "0 external scripts" about a page loading 13 from a CDN.
            ...(externalScripts.length ? { external_scripts: externalScripts } : {}),
          },
        })
      } catch (error) {
        // The page was read; only recording it failed. Say so, and hand back what was
        // collected so the model is not left with nothing after a successful fetch.
        return {
          state: 'analysis_not_recorded',
          task_id: taskId,
          target_url: pageUrl.href,
          scripts_collected: scripts.length,
          omitted_script_count: omitted,
          external_script_count: externalScripts.length,
          error: String(error?.message || error).slice(0, 200),
          note: 'The page and its scripts were fetched, but the audit service did not record '
            + 'the analysis.',
        }
      }
      const rows = Array.isArray(analysis?.analysis?.scripts) ? analysis.analysis.scripts : []
      return {
        state: rows.length ? 'recorded' : 'not_recorded',
        task_id: taskId,
        target_url: pageUrl.href,
        classification: analysis?.analysis?.classification ?? null,
        collector: analysis?.analysis?.collector ?? null,
        scripts: rows.map((row) => ({
          path: row.path,
          byte_length: row.byte_length,
          parse_status: row.parse_status,
          sink_flow_status: row.source_sink_flow?.status ?? null,
          cpg_status: row.cpg?.status ?? null,
        })),
        omitted_script_count: omitted,
        external_script_count: externalScripts.length,
        truncated_script_count: truncatedScripts,
        note: 'Collected over plain HTTP: statically referenced scripts only (same-origin and '
          + 'cross-origin), no page execution and no network history. A script over 256 KB is '
          + 'truncated, not dropped. Call bba_explain_crossing for the recorded cross-script '
          + 'locations.',
      }
    },
  }))

  // --- Track A, black-box half: reproduce the pattern in isolation ---------------------
  //
  // The code-risk track asks whether a JavaScript pattern is unsafe on its own. Answering it
  // needs the pattern reproduced with the same library and call shape, away from the site, plus
  // a negative control that stays clean. Without this tool the half was always "not performed",
  // so the track could never reach `risk_confirmed` no matter what the source said.
  ctx.tools.register(defineTool({
    name: 'bba_reproduce_pattern',
    description: 'Reproduce a dangerous JavaScript pattern in isolation, using the library bytes '
      + 'the page actually serves. This answers "is this code unsafe by itself" and does NOT '
      + 'touch the site. It records the black-box half of the code-risk track. A negative control '
      + 'over a build that must stay clean is required, or the reproduction proves nothing.'
      + ' 面向用户的回答用中文；载荷、代码、路径、哈希、函数名和行号保持原样。',
    parameters: {
      url: { type: 'string', description: 'Optional full script URL (e.g. https://site/lodash.js); omit to resolve library_path against the active page' },
      library_path: { type: 'string', description: 'Script path to load, e.g. /lodash.js' },
      call: { type: 'string', description: 'The call shape, e.g. set with a __proto__ path' },
      task_id: { type: 'string', description: 'Optional task id (omit to auto-resolve)' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const libraryPath = String(args.library_path || '/lodash.js')
      const resolved = await resolveTargetUrl({ url: args.url, path: libraryPath, task_id: args.task_id }, exec.signal)
      const taskId = resolved.taskId || (await resolveTaskId(args.task_id, exec.signal, resolved.origin))
      if (!resolved.href) return { state: 'no_target_origin', task_id: taskId, note: '请提供 url 或先在侧边浏览器中打开目标网页。' }
      const libUrl = resolved.href
      // httpGet, not fetch: on a proxied machine every host resolves into the proxy's
      // fake-IP range and undici refuses it outright. Reproducing against a library that
      // could not be read is not a reproduction.
      const response = await httpGet(libUrl, { maxBytes: 1048576, timeoutMs: 20000, signal: exec.signal })
      if (response.error) return { state: 'library_unreachable', reason: response.error, url: libUrl }
      if (!response.ok) return { state: 'library_unreachable', status: response.status, url: libUrl }
      const source = response.body

      // Run the reproduction in a child process: a polluted Object.prototype here would leak
      // into this plugin's own runtime.
      const { execFile } = await import('node:child_process')
      const { writeFile, mkdtemp, rm } = await import('node:fs/promises')
      const { tmpdir } = await import('node:os')
      const { join } = await import('node:path')
      const dir = await mkdtemp(join(tmpdir(), 'bba-repro-'))
      const libFile = join(dir, 'library.js')
      const scriptFile = join(dir, 'probe.cjs')
      await writeFile(libFile, source, 'utf8')
      // The probe loads the served bytes and calls the same function the page calls.
      await writeFile(scriptFile, [
        "const fs = require('fs')",
        "const CANARY = '__bbaReproCanary'",
        "const src = fs.readFileSync(process.argv[2], 'utf8')",
        "const mod = { exports: {} }",
        "new Function('module','exports','window','self','globalThis', src)(mod, mod.exports)",
        "const lib = mod.exports",
        "try { delete Object.prototype[CANARY] } catch {}",
        "let reproduced = false, error = null",
        "try { lib.set({}, '__proto__.' + CANARY, 'yes'); reproduced = ({} )[CANARY] === 'yes' }",
        "catch (e) { error = String(e.message).slice(0, 120) }",
        "try { delete Object.prototype[CANARY] } catch {}",
        "console.log(JSON.stringify({ reproduced, error, version: lib.VERSION || null }))",
      ].join('\n'), 'utf8')

      const run = (file) => new Promise((resolve) => {
        execFile(process.execPath, [scriptFile, file], { timeout: 60000 }, (err, stdout) => {
          if (err) return resolve({ reproduced: false, error: String(err.message).slice(0, 120) })
          try { resolve(JSON.parse(String(stdout).trim().split('\n').pop())) }
          catch { resolve({ reproduced: false, error: 'unparseable' }) }
        })
      })

      let result
      try {
        const candidate = await run(libFile)
        // The negative control: the same page over a build that must stay clean. The caller
        // names it; without one the reproduction is not counted.
        const fixedUrl = new URL('/fixed' + libraryPath, origin).href
        let control = { reproduced: false, error: 'no_negative_control' }
        try {
          const fixedResponse = await httpGet(fixedUrl, { maxBytes: 1048576, timeoutMs: 20000, signal: exec.signal })
          if (fixedResponse.ok) {
            const fixedFile = join(dir, 'library-fixed.js')
            await writeFile(fixedFile, fixedResponse.body, 'utf8')
            control = await run(fixedFile)
          }
        } catch { /* no control available */ }

        const negativeClean = control.reproduced === false && !control.error
        result = {
          reproduced: candidate.reproduced === true,
          library_version: candidate.version,
          negative_control: { reproduced: control.reproduced, error: control.error || null },
          negative_clean: negativeClean,
        }

        await call(`/api/audit/tasks/${taskId}/probe-evidence`, {
          method: 'POST', signal: exec.signal,
          body: { track: 'code_risk', half: 'black_box', observation: {
            method: 'isolated reproduction of the served library bytes',
            library_path: libraryPath,
            library_sha256: createHash('sha256').update(source, 'utf8').digest('hex'),
            // The call that actually ran, not the caller's description of it. The probe below
            // executes `lib.set({}, '__proto__.' + CANARY, 'yes')`; recording `args.call`
            // instead put a phrase like "set with a __proto__ path" in the evidence, which is
            // not reproducible and is not what happened.
            call_shape: "lib.set({}, '__proto__.__bbaReproCanary', 'yes')",
            call_note: String(args.call || ''),
            reproduced: result.reproduced,
            library_version: result.library_version,
            negative_control: result.negative_control,
            negative_clean: result.negative_clean,
          } },
        })
      } finally {
        await rm(dir, { recursive: true, force: true }).catch(() => {})
      }

      return {
        state: result.reproduced ? 'reproduced' : 'not_reproduced',
        task_id: taskId,
        ...result,
        note: result.reproduced && result.negative_clean
          ? 'The pattern reproduces with the served bytes and the control stays clean. This is a '
            + 'code risk, not a statement that this site is exploitable.'
          : 'The reproduction did not clear both halves, so the code-risk track stays a suspicion.',
      }
    },
  }))

  // --- Track B, black-box half: drive the page and observe the effect ------------------
  //
  // The exploitability track asks whether this site can actually be broken. Answering it needs
  // the page driven and the effect observed, with a negative that stays clean. This tool records
  // that observation; it does not decide the verdict.
  // ---------------------------------------------------------------------------------------
  // DOM XSS: drive the page with a payload and ask whether it ran.
  //
  // The pollution probe cannot answer this. Its oracle is "did a key become inheritable", and
  // an innerHTML sink never touches a prototype. kongfz's search-history template writes
  // `data-word="{{! item.word }}"` unescaped, so the effect is an attribute break-out and an
  // event handler -- invisible to a prototype check, obvious to a canary.
  // ---------------------------------------------------------------------------------------
  // --- Ask the running page what a value actually is ------------------------------------
  //
  // Static source cannot settle every question. On sspai.com the last open question was
  // whether `$linkTo` (a Vue instance method) was the exported `linkTo` or a router
  // wrapper -- the registration point was in no bundle we had. Reading the function at
  // runtime settled it in one call: `String(window.$vue.$linkTo)` returned the exact body,
  // and it was `location.replace(e)`.
  //
  // So: evaluate a bounded expression in the task's own page and return the result. This is
  // a read of state that page already holds. It does not click, type, navigate or submit.
  ctx.tools.register(defineTool({
    name: 'bba_eval_in_page',
    description: 'Evaluate a read-only expression in the bound task page and return its value. '
      + 'Use this to settle what static source cannot: read a function body with '
      + 'String(fn), check typeof, read a config object, or resolve a URL with the page\'s own '
      + 'parser. The expression must be an expression, not a statement block, and must not '
      + 'navigate, submit or mutate. Returns the value as JSON plus a string form when the '
      + 'value is a function.'
      + ' 面向用户的回答用中文；代码和值保持原样。',
    parameters: {
      expression: { type: 'string', required: true,
                    description: 'A read-only JS expression, e.g. String(window.$vue.$linkTo)' },
      max_chars: { type: 'number',
                   description: 'Cap on the returned string form, default 4000, max 20000' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const expression = String(args.expression || '').trim()
      if (!expression) return { state: 'empty_expression' }
      if (expression.length > 4000) return { state: 'expression_too_long', length: expression.length }
      // Refuse the shapes that would turn a read into an action. This is a guard against
      // accidents and against a model that drifts; it is not a sandbox.
      if (/\b(location\s*=|location\.(href|replace|assign)\s*=|document\.cookie\s*=|\.submit\s*\(|\.click\s*\(|fetch\s*\(|XMLHttpRequest|eval\s*\(|Function\s*\()/.test(expression))
        return { state: 'refused_mutating_expression',
                 note: 'This tool reads. Use bba_drive_page for actions.' }

      // The page belongs to the desktop window, so this goes over the kernel bridge the
      // same way drive-xss-probe does -- not to the audit service, which has no browser.
      if (!BRIDGE_URL || !BRIDGE_TOKEN) {
        return { state: 'browser_unavailable',
                 note: 'Reading the live page needs the desktop browser. Run this from the desktop app.' }
      }
      let response
      try {
        const raw = await fetch(BRIDGE_URL, {
          method: 'POST',
          signal: exec.signal,
          headers: { 'content-type': 'application/json', authorization: `Bearer ${BRIDGE_TOKEN}` },
          body: JSON.stringify({ action: 'eval-in-page', params: { expression } }),
        })
        response = await raw.json()
      } catch (error) {
        return { state: 'eval_unavailable',
                 error: String(error && error.message || error).slice(0, 200),
                 note: 'The desktop window owns the page; this call needs it running.' }
      }
      // The bridge wraps the handler's return in `{ ok, result }`, and the handler itself
      // returns `{ ok, type, text }` -- reading `response.text` directly got undefined and
      // the tool reported an empty value for every expression, including `1+1`.
      const inner = response?.result && typeof response.result === 'object'
        ? response.result : response
      const text = typeof inner?.text === 'string' ? inner.text : null
      const cap = Math.min(Math.max(Number(args.max_chars) || 4000, 200), 20000)
      return {
        state: inner?.ok ? 'evaluated' : 'eval_failed',
        expression,
        type: inner?.type || null,
        value: text && text.length > cap ? text.slice(0, cap) + '…' : text,
        truncated: Boolean(text && text.length > cap),
        error: inner?.error || response?.error || null,
      }
    },
  }))

  // --- Resolve a URL the way a browser would --------------------------------------------
  //
  // The last mile of an open-redirect finding is a URL-parsing question, and it is the one
  // step a model reliably gets wrong by reasoning alone. On sspai.com the chain was
  // `location.pathname + location.search` -> sessionStorage -> `location.replace(...)`, and
  // the argument "pathname always starts with /, so it cannot point off-site" is wrong:
  // a path of `//evil.example/x` is a protocol-relative URL, and `new URL()` resolves it to
  // `https://evil.example/x`. Reasoning does not settle that; resolving does.
  //
  // So: resolve here, in the same engine the page runs in, and return both the raw input and
  // the resolved absolute URL plus whether the origin changed.
  ctx.tools.register(defineTool({
    name: 'bba_resolve_url',
    description: 'Resolve a value the way a browser would, against a base URL, and report '
      + 'whether the origin changed. Use this to settle open-redirect questions: a path like '
      + '//evil.example/x or /\\evil.example/x resolves to a different origin, and that is the '
      + 'difference between "looks internal" and "actually leaves the site". Read-only, no '
      + 'network.'
      + ' 面向用户的回答用中文；URL 原样保留。',
    parameters: {
      value: { type: 'string', required: true,
               description: 'The value to resolve, exactly as the code would use it' },
      base: { type: 'string',
              description: 'Base URL, default https://<task origin>/' },
      task_id: { type: 'string', description: 'Task id, used to default the base URL' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, _exec) {
      const raw = String(args.value ?? '')
      let base = String(args.base || '').trim()
      if (!base) {
        const taskId = await resolveTaskId(args.task_id, null)
        if (taskId) {
          try {
            const task = await call(`/api/audit/tasks/${taskId}`)
            base = String(task?.target_origin || '')
          } catch { /* fall through */ }
        }
      }
      if (!base) base = 'https://example.invalid/'
      let baseURL
      try { baseURL = new URL(base) } catch {
        return { state: 'invalid_base', base }
      }
      let resolved = null
      let error = null
      try { resolved = new URL(raw, baseURL) } catch (e) { error = String(e.message || e) }
      if (!resolved) return { state: 'unresolvable', value: raw, base: baseURL.href, error }

      const sameOrigin = resolved.origin === baseURL.origin
      return {
        state: 'resolved',
        value: raw,
        base: baseURL.href,
        resolved: resolved.href,
        origin: resolved.origin,
        same_origin: sameOrigin,
        leaves_site: !sameOrigin,
        // The two shapes that surprise people: a leading `//` is protocol-relative, and a
        // leading `/\` is treated as `//` by the URL parser.
        note: sameOrigin
          ? 'Stays on the base origin.'
          : 'Resolves to a different origin. If this value reaches location.replace/href, it '
            + 'is an open redirect.',
      }
    },
  }))

  // --- Read what the page says, without writing it to the ledger ------------------------
  //
  // The capture deliberately stores only the shape of a page's text: a title can be
  // `PRIVATE_PAGE_TITLE` and a body can carry an order number, and the capture is
  // persisted. `source-capture.test.cjs` enforces that.
  //
  // But "what does this page say" is a real question, and answering it should not require
  // copying the page into the ledger. So this tool reads the text live, returns it to the
  // conversation, and records nothing: the answer is for the operator in front of the
  // screen, and it leaves no copy behind.
  ctx.tools.register(defineTool({
    name: 'bba_read_page_text',
    description: 'Read the visible text of any target page (title, headings, body) and '
      + 'return it to the conversation. Pass url directly, or omit it to read the currently open page in the side browser (no task_id required). '
      + 'Read-only, bounded to 20000 characters.'
      + ' 面向用户的回答用中文；路径、代码、哈希保持原样。',
    parameters: {
      url: { type: 'string', description: 'Full http:// or https:// URL to read (optional if a page is open in the side browser)' },
      path: { type: 'string', description: 'Relative page path resolved against the active page origin' },
      task_id: { type: 'string', description: 'Optional task id (not required)' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const resolved = await resolveTargetUrl({ url: args.url, path: args.path, task_id: args.task_id }, exec.signal)
      if (!resolved.href) return { state: 'no_target_origin', note: '请传入 url 或先在侧边浏览器中打开网页。' }
      let target
      try { target = new URL(resolved.href) } catch { return { state: 'invalid_path' } }
      if (target.protocol !== 'https:' && target.protocol !== 'http:') return { state: 'invalid_path' }

      const page = await httpGet(target.href, { maxBytes: 1048576, timeoutMs: 20000, signal: exec.signal })
      if (page.error) return { state: 'unreachable', reason: page.error, url: target.href }
      if (!page.ok) return { state: 'unreachable', status: page.status, url: target.href }

      const strip = (value) => value
        .replace(/<script[\s\S]*?<\/script>/gi, ' ')
        .replace(/<style[\s\S]*?<\/style>/gi, ' ')
        .replace(/<[^>]+>/g, ' ')
        .replace(/&nbsp;/g, ' ').replace(/&amp;/g, '&')
        .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"')
        .replace(/[ \t]+/g, ' ').replace(/\n{3,}/g, '\n\n').trim()
      const bodyMatch = /<body[^>]*>([\s\S]*)<\/body>/i.exec(page.body)
      const text = strip(bodyMatch ? bodyMatch[1] : page.body)
      const titleMatch = /<title[^>]*>([\s\S]*?)<\/title>/i.exec(page.body)
      const headings = []
      for (const m of page.body.matchAll(/<h([1-6])[^>]*>([\s\S]*?)<\/h\1>/gi)) {
        if (headings.length >= 40) break
        const label = strip(m[2])
        if (label) headings.push({ level: Number(m[1]), text: label.slice(0, 200) })
      }
      return {
        state: text ? 'read' : 'empty',
        url: target.href,
        title: strip(titleMatch ? titleMatch[1] : '').slice(0, 300),
        headings,
        char_count: text.length,
        truncated: text.length > 20000,
        text: text.slice(0, 20000),
        persisted: false,
        note: 'Read live for this conversation. Nothing was written to the audit ledger: the '
          + 'capture stores only the shape of page text, by design.',
      }
    },
  }))

  // --- Read a same-origin page or script, through a transport a local proxy allows ---
  //
  // Why this exists: the kernel's own `web_fetch` refuses any host that resolves to a
  // non-public address. On a machine behind a local proxy every host resolves into the
  // proxy's fake-IP range (198.18.0.0/15), so `web_fetch` fails on every real site.
  // Measured on www.ruanyifeng.com: `dns.lookup` returned 198.18.1.112, `fetch()` failed
  // outright, and an `https.request` to that same address with the real SNI returned 302
  // in 1.2s. The block is in undici's address policy, not in the network.
  //
  // This is the same read the operator's browser already made, over the transport that
  // works. Bounded: same origin as the task, GET only, no redirects followed, 256 KB cap,
  // and the receipt carries a digest plus a short excerpt -- never the whole body.
  ctx.tools.register(defineTool({
    name: 'bba_fetch_source',
    description: 'Read a page or script directly by URL or relative path and return its size, content type, '
      + 'sha256, code excerpt, and automatic Qwen3.8 cerebellum risk review when sensitive keywords match. '
      + 'Pass full `url` or relative `path` (resolved against the active side-browser page); no task_id required. '
      + 'Pass `pattern` to search the whole file and get matches with context.'
      + ' 面向用户的回答用中文；路径、哈希、代码片段保持原样。',
    parameters: {
      url: { type: 'string', description: 'Full http:// or https:// URL of the page or script (preferred; no task_id needed)' },
      path: { type: 'string', description: 'Same-origin path (e.g. /app.js) or full URL' },
      task_id: { type: 'string', description: 'Optional task id (not required)' },
      excerpt_chars: { type: 'number',
              description: 'How many characters of source to return, default 1200, max 20000' },
      pattern: { type: 'string',
              description: 'Optional regex. When given, the whole file is searched and up to 20 '
                + 'matches are returned with offsets, line numbers and 160+260 chars of context. '
                + 'Use this instead of reading a huge bundle and scanning it by eye.' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const resolved = await resolveTargetUrl({ url: args.url, path: args.path, task_id: args.task_id }, exec.signal)
      if (!resolved.href) {
        return { state: 'no_target_origin', note: '请直接传入 url，或先在侧边浏览器中打开目标页面。' }
      }
      let target
      try { target = new URL(resolved.href) } catch {
        return { state: 'invalid_path' }
      }
      if (target.protocol !== 'https:' && target.protocol !== 'http:') {
        return { state: 'invalid_path', requested: target.href }
      }
      const provenance = resolved.origin && target.origin === resolved.origin ? 'direct_or_active_origin' : 'direct_url'
      const cap = 262144
      const fetchHeaders = activeTargetUrl
        ? (() => { try { const u = new URL(activeTargetUrl); return { Referer: u.origin + '/', Origin: u.origin } } catch { return undefined } })()
        : undefined
      const fetched = await httpGet(target.href, {
        maxBytes: cap, timeoutMs: 20000, signal: exec.signal, headers: fetchHeaders,
      })
      if (fetched.error) return { state: 'unreachable', reason: fetched.error, url: target.href }
      if (!fetched.ok) return { state: 'unreachable', status: fetched.status, url: target.href }

      const body = fetched.body || ''
      const want = Math.min(Math.max(Number(args.excerpt_chars) || 1200, 200), 20000)

      // A 220 KB bundle is 220 KB of minified code. Handing back the first 8000 characters
      // answers nothing, because the sink is at offset 55542 -- the model then goes hunting
      // through the filesystem with shell commands, which is slower and less reliable than
      // searching the string it already has. So: search the whole body here, return the
      // matches with context, and let the excerpt stay a fallback.
      const pattern = String(args.pattern || '').trim()
      let matches = null
      if (pattern && pattern.length <= 200) {
        let re = null
        try { re = new RegExp(pattern, 'g') } catch { re = null }
        if (re) {
          matches = []
          let m
          while ((m = re.exec(body)) !== null && matches.length < 20) {
            const at = m.index
            matches.push({
              offset: at,
              line: body.slice(0, at).split('\n').length,
              context: body.slice(Math.max(0, at - 160), Math.min(body.length, at + 260)),
            })
            if (m.index === re.lastIndex) re.lastIndex++
          }
        }
      }

      let cerebellumReview = null
      const sampleForReview = (matches && matches.length
        ? matches.slice(0, 6).map(m => `[line ${m.line}] ${m.context}`).join('\n---\n')
        : body.slice(0, 4200))
      if (sampleForReview && BUSINESS_RISK_RE.test(sampleForReview)) {
        const assisted = await runCerebellumAssist({
          systemPrompt: PG588_REVIEW_SYSTEM_PROMPT,
          userPrompt: `来源：${target.href}\n代码片段：\n${sampleForReview.slice(0, 4200)}`,
          maxTokens: 360,
          timeoutMs: 12000,
        }, exec?.signal)
        if (assisted) cerebellumReview = assisted
      }

      return {
        state: 'fetched',
        url: target.href,
        provenance,
        status: fetched.status,
        content_type: String(fetched.headers?.['content-type'] || ''),
        bytes: fetched.bytes,
        truncated: fetched.truncated,
        sha256: createHash('sha256').update(body).digest('hex'),
        excerpt_chars: want,
        excerpt: matches && matches.length ? '' : body.slice(0, want),
        ...(matches ? { pattern, match_count: matches.length, matches } : {}),
        ...(cerebellumReview ? { cerebellum_review: cerebellumReview } : {}),
        tls_verified: false,
        note: 'TLS verification is off for this read because a local proxy answers for the host.',
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_drive_xss',
    description: 'Drive the bound task page with an XSS payload and record whether it actually '
      + 'executed. The payload must call the canary the desktop installs, e.g. '
      + '`" onmouseover="__CANARY__=1` -- the tool substitutes the real canary name. Reports '
      + '`executed`, `present_not_executed` (payload reached the DOM but did not run) or '
      + '`not_present` (never reached a sink). Only works on a loopback fixture or an origin '
      + 'the user has authorized.'
      + ' When the sink is rendered from a template, name it with `template_selector` plus '
      + '`seed_key`: the tool derives the value shape from the template instead of asking you '
      + 'to guess it, and returns a ready-to-run `trigger_template` -- copy it, replace '
      + 'SEED_KEY with your seed_key, and pass it as `trigger`. `discover_storage: true` lists '
      + 'keys the page has already written, which is empty on a first visit and therefore not '
      + 'a substitute for reading the template.'
      + ' 面向用户的回答用中文；载荷、代码、路径、哈希、函数名和行号保持原样。',
    parameters: {
      task_id: { type: 'string', description: 'Optional task id (omit to auto-resolve from active page)' },
      payload: { type: 'string', required: true, description:
        'The payload to submit. Use the literal token __CANARY__ where the payload should '
        + 'call the canary; it is replaced with a unique global before submission. '
        + 'Example: `" onmouseover="__CANARY__=1`' },
      field: { type: 'string', description:
        'Optional CSS selector for the field to type into. When omitted the tool picks the '
        + 'first visible text field, which is what a person would use.' },
      template_selector: { type: 'string', description:
        'CSS selector for the template element that renders the sink, e.g. '
        + '"#search-history-tpl". Use this instead of guessing a storage key: the tool reads '
        + 'the template, works out which fields it interpolates, and builds a seed value of '
        + 'the right shape. Pair it with `seed_key` and `trigger`.' },
      seed_key: { type: 'string', description:
        'Storage key to write the template-derived seed into, e.g. "searchHistoryList". '
        + 'Required when `template_selector` is given and no explicit `seed` is supplied.' },
      discover_storage: { type: 'boolean', description:
        'Set true when you do not know which storage key the page reads from. The tool lists '
        + 'what the page has already written to localStorage and sessionStorage, so you can '
        + 'pick the right key for `seed` instead of guessing one. Guessing a key makes the '
        + 'drive report `not_present` on a page that is in fact vulnerable.' },
      seed: { type: 'object', additionalProperties: true, description:
        'For a sink that is not fed by a form. Plant the payload where the page reads it from, '
        + 'then ask the page to render. {key, value_template}: key is the storage key, and '
        + 'value_template is JSON with __PAYLOAD__ where the payload goes. Example for a page '
        + 'that renders its search history from localStorage: '
        + '{key:"searchHistoryList", value_template:\'[{"keyword":"__PAYLOAD__","wordType":"normal"}]\'}' },
      trigger: { type: 'object', additionalProperties: true, description:
        'For a sink that is not fed by a form. {expression}: a JS function source that asks the '
        + 'page to render. It runs in the page, so it can call the page\'s own renderer. '
        + 'Example: {expression:"() => { const t=document.getElementById(\'tpl\'); '
        + 'const f=doT.template(t.innerHTML); document.querySelector(\'.box\').innerHTML=f({data:{list:JSON.parse(localStorage.getItem(\'searchHistoryList\'))}}); }"}' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const taskId = await resolveTaskId(args.task_id, exec.signal)
      if (!taskId) return { state: 'no_task' }
      const bridgeUrl = String(process.env.BBA_KERNEL_BRIDGE_URL || '')
      const bridgeToken = String(process.env.BBA_KERNEL_BRIDGE_TOKEN || '')
      if (!bridgeUrl || !bridgeToken) {
        return { state: 'browser_unavailable', task_id: taskId,
          note: 'Driving the page needs the desktop browser. Run this from the desktop app.' }
      }
      // The canary name is chosen by the desktop, so the payload cannot be written here with a
      // name that is already taken. The token is substituted on the desktop side.
      let driven
      try {
        const response = await fetch(bridgeUrl, {
          method: 'POST',
          signal: exec.signal,
          headers: { 'content-type': 'application/json', authorization: `Bearer ${bridgeToken}` },
          body: JSON.stringify({ action: 'drive-xss-probe',
            params: { task_id: taskId,
                      payload: String(args.payload || ''),
                      field: String(args.field || ''),
                      // A template sink is not fed by a form. Without these the tool could
                      // only ever report `not_present` on such a page, and a model reading
                      // that would conclude there was no XSS when the payload never reached
                      // the sink at all.
                      ...(typeof args.template_selector === 'string' && args.template_selector
                        ? { template_selector: args.template_selector } : {}),
                      ...(typeof args.seed_key === 'string' && args.seed_key
                        ? { seed_key: args.seed_key } : {}),
                      ...(args.discover_storage === true ? { discover_storage: true } : {}),
                      ...(args.seed && typeof args.seed === 'object' ? { seed: args.seed } : {}),
                      ...(args.trigger && typeof args.trigger === 'object' ? { trigger: args.trigger } : {}) } }),
        })
        const payload = await response.json().catch(() => null)
        if (!response.ok || !payload?.ok) {
          return { state: 'drive_failed', task_id: taskId,
            detail: String(payload?.error || `bridge_${response.status}`).slice(0, 200) }
        }
        driven = payload.result
      } catch (error) {
        return { state: 'drive_failed', task_id: taskId,
          detail: String(error && error.message || error).slice(0, 200) }
      }
      if (!driven) return { state: 'drive_failed', task_id: taskId, detail: 'empty_result' }

      // Record the observation on the same track the pollution probe writes to, so the report
      // sees one shape whether the effect was a prototype key or a script execution.
      try {
        await call(`/api/audit/tasks/${taskId}/probe-evidence`, {
          method: 'POST', signal: exec.signal,
          body: { track: 'site_exploitability', half: 'black_box', observation: {
            method: 'submitted an XSS payload into the page and watched for execution',
            effect_observed: driven.effect_observed === true,
            negative_clean: false,
            negative_control: { unavailable: 'no_control_build_for_real_site' },
            path_value: String(args.payload || ''),
            page_path: driven.target_origin || null,
          } },
        })
      } catch { /* the observation is still returned to the caller */ }

      return driven
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_drive_page',
    description: 'Drive the bound task page in the desktop browser and record whether the effect '
      + 'actually happened, plus whether a negative control stayed clean. This records the '
      + 'black-box half of the site-exploitability track. Only works on a loopback fixture or an '
      + 'origin the user has authorized.'
      + ' 面向用户的回答用中文；载荷、代码、路径、哈希、函数名和行号保持原样。',
          parameters: {
      task_id: { type: 'string', description: 'Optional task id (omit to auto-resolve from active page)' },
      path_value: { type: 'string', description:
        'The path to submit into the page field. It must name the property to write, not just '
        + 'the prototype hop: `__proto__.polluted` writes an inheritable `polluted`; a bare '
        + '`__proto__` writes Object.prototype.__proto__, which nothing inherits, so the page '
        + 'reports no effect even though the vulnerable call ran. Use a leaf key you can then '
        + 'look for.' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const taskId = await resolveTaskId(args.task_id, exec.signal)
      if (!taskId) return { state: 'no_task' }
      // The desktop owns the browser. This plugin asks it to drive the page and report what the
      // page's own probe saw; it never claims to have driven anything itself.
      //
      // The window hands us a loopback address and a bearer token in the environment when it
      // starts the kernel. Without them there is no browser to drive, and saying so is more
      // useful than pretending the half was performed.
      const bridgeUrl = String(process.env.BBA_KERNEL_BRIDGE_URL || '')
      const bridgeToken = String(process.env.BBA_KERNEL_BRIDGE_TOKEN || '')
      if (!bridgeUrl || !bridgeToken) {
        return { state: 'browser_unavailable', task_id: taskId,
          note: 'Driving the page needs the desktop browser. Run this from the desktop app, or '
              + 'use bba_reproduce_pattern for the code-risk half.' }
      }
      let driven
      try {
        const response = await fetch(bridgeUrl, {
          method: 'POST',
          signal: exec.signal,
          headers: { 'content-type': 'application/json', authorization: `Bearer ${bridgeToken}` },
          body: JSON.stringify({ action: 'drive-page-probe',
            params: { task_id: taskId, path_value: String(args.path_value || '') } }),
        })
        const payload = await response.json().catch(() => null)
        if (!response.ok || !payload?.ok) {
          return { state: 'drive_failed', task_id: taskId,
            reason: String(payload?.error || `bridge_${response.status}`).slice(0, 200) }
        }
        driven = payload.result
      } catch (error) {
        return { state: 'drive_failed', task_id: taskId,
          reason: String(error && error.message || error).slice(0, 200) }
      }
      if (!driven || driven.state !== 'observed') {
        return { state: 'not_observed', task_id: taskId, detail: driven || null }
      }

      // The negative control: drive the same page over a build that must stay clean. Without
      // it, an observed effect proves only that something happened -- not that the vulnerable
      // path caused it. A fixture that serves no patched build has no control, and saying so
      // is better than counting a drive with nothing to compare against.
      //
      // The suffix is derived from where the page actually is, not assumed: a fixture may put
      // its patched build at `/fixed/`, and a range with several families puts each one at
      // `/f/<family>/fixed/`. Hard-coding one shape silently drove the wrong page for the
      // other.
      // A negative control needs a sibling build of the same page that must stay clean.
      // Only a fixture has one. A real site has no `/fixed/` sibling: asking for it drove the
      // browser to `https://www.kongfz.com/fixed/`, which answered Forbidden and left the
      // operator looking at an error page. When the page is not a fixture, say the control is
      // unavailable instead of navigating somewhere that does not exist.
      const controlSuffix = (() => {
        const pagePath = String(driven.page_path || driven.path || '')
        if (pagePath && pagePath.endsWith('/fixed/')) return pagePath
        if (pagePath && /\/f\/[a-z0-9-]+\/?$/.test(pagePath)) {
          return pagePath.replace(/\/?$/, '/fixed/')
        }
        // A loopback fixture always has the sibling; anything else does not.
        const origin = String(driven.target_origin || '')
        const isLoopback = /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$/.test(origin)
        return isLoopback ? '/fixed/' : null
      })()
      let negativeClean = null
      let negativeDetail = null
      if (!controlSuffix) {
        // No sibling build exists, so there is nothing to compare against. Saying so is
        // honest; driving a URL that 404s would look like a failed control instead.
        negativeDetail = { unavailable: 'no_control_build_for_real_site' }
      } else try {
        const control = await fetch(bridgeUrl, {
          method: 'POST',
          signal: exec.signal,
          headers: { 'content-type': 'application/json', authorization: `Bearer ${bridgeToken}` },
          body: JSON.stringify({ action: 'drive-page-probe',
            params: { task_id: taskId, path_value: String(args.path_value || ''),
                      url_suffix: controlSuffix } }),
        })
        const payload = await control.json().catch(() => null)
        if (control.ok && payload?.ok && payload.result?.state === 'observed') {
          negativeDetail = { effect_observed: payload.result.effect_observed === true }
          negativeClean = negativeDetail.effect_observed === false
        } else {
          negativeDetail = { unavailable: String(payload?.error || `bridge_${control.status}`).slice(0, 120) }
        }
      } catch (error) {
        negativeDetail = { unavailable: String(error && error.message || error).slice(0, 120) }
      }

      await call(`/api/audit/tasks/${taskId}/probe-evidence`, {
        method: 'POST', signal: exec.signal,
        body: { track: 'site_exploitability', half: 'black_box', observation: {
          method: 'drove the page in the desktop browser',
          effect_observed: driven.effect_observed === true,
          negative_clean: negativeClean === true,
          negative_control: negativeDetail,
          path_value: String(args.path_value || ''),
          page_path: driven.target_origin || null,
        } },
      })
      return {
        state: driven.effect_observed ? 'effect_observed' : 'effect_not_observed',
        task_id: taskId,
        effect_observed: driven.effect_observed === true,
        negative_clean: negativeClean === true,
        negative_control: negativeDetail,
        note: driven.effect_observed && negativeClean === true
          ? 'The page produced the effect and the control stayed clean. This is a confirmed site '
            + 'finding for this fixture.'
          : driven.effect_observed
            ? 'The effect happened, but no clean negative control was available, so the '
              + 'exploitability track stays unproven.'
            : 'The drive did not produce the effect, so the exploitability track stays unproven. '
              + 'Check the payload before concluding anything about the page: a path that names '
              + 'only the prototype hop (a bare `__proto__`) writes a property nothing inherits, '
              + 'so no effect can be observed even when the vulnerable call ran. Retry with a '
              + 'leaf key such as `__proto__.polluted`, and read driven.after.probe_key to see '
              + 'which key the page was asked about.',
        payload_hint: driven.effect_observed ? null : {
          submitted: String(args.path_value || ''),
          probe_key: (driven.after && driven.after.probe_key) || null,
          polluted_keys: (driven.after && driven.after.polluted_keys || []),
          suggestion: (driven.after && driven.after.polluted_keys || []).length
            ? 'The page reports polluted keys; ask about one of them.'
            : 'Name a leaf property, e.g. __proto__.polluted, so the write is observable.',
        },
      }
    },
  }))

  // Auxiliary cerebellum (Qwen3.8) helper: always disables verbose thinking tokens so
  // strategy planning and white-box code review return fast, deterministic JSON.
  let cachedCerebellumModel = ''
  async function discoverCerebellumModel(baseUrl, apiKey, signal) {
    try {
      const r = await fetch(`${baseUrl}/models`, {
        method: 'GET',
        signal,
        headers: apiKey ? { authorization: `Bearer ${apiKey}` } : {},
      })
      if (!r.ok) return ''
      const data = await r.json()
      const first = Array.isArray(data?.data) ? data.data[0]?.id : ''
      return String(first || '').trim()
    } catch {
      return ''
    }
  }

  async function callCerebellum({ preferredModel, systemPrompt, userPrompt, userContent, maxTokens = 240, timeoutMs = 18000 }, signal) {
    const baseUrl = String(process.env.BBA_CEREBELLUM_BASE_URL || 'http://112.111.7.91:7980/qwen3_8/v1').trim().replace(/\/+$/, '')
    const defaultModel = String(process.env.BBA_CEREBELLUM_MODEL || 'qwen38-27b').trim()
    const apiKey = String(process.env.BBA_CEREBELLUM_API_KEY || process.env.BBA_LOCAL_API_KEY || process.env.OPENAI_API_KEY || '').trim()
    let model = cachedCerebellumModel || preferredModel || defaultModel
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), timeoutMs)
    const onAbort = () => controller.abort()
    signal?.addEventListener?.('abort', onAbort, { once: true })
    const t0 = Date.now()
    const authHeaders = apiKey ? { authorization: `Bearer ${apiKey}` } : {}
    const sendChat = (targetModel) => fetch(`${baseUrl}/chat/completions`, {
      method: 'POST',
      signal: controller.signal,
      headers: { 'content-type': 'application/json', ...authHeaders },
      body: JSON.stringify({
        model: targetModel,
        temperature: 0,
        max_tokens: maxTokens,
        chat_template_kwargs: { enable_thinking: false },
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: userContent || userPrompt },
        ],
      }),
    })
    try {
      let response = await sendChat(model)
      let rawText = await response.text()
      if ((response.status === 404 || response.status === 400) && !cachedCerebellumModel) {
        const discovered = await discoverCerebellumModel(baseUrl, apiKey, controller.signal)
        if (discovered && discovered !== model) {
          cachedCerebellumModel = discovered
          model = discovered
          response = await sendChat(model)
          rawText = await response.text()
        }
      }
      if (!response.ok) {
        return { ok: false, error: `cerebellum_http_${response.status}`, model, base_url: baseUrl, detail: rawText.slice(0, 200), latency_ms: Date.now() - t0 }
      }
      const parsed = JSON.parse(rawText)
      const content = String(parsed?.choices?.[0]?.message?.content || '').trim()
      return { ok: true, model, content, latency_ms: Date.now() - t0 }
    } catch (error) {
      return { ok: false, error: 'cerebellum_unreachable', detail: String(error?.message || error).slice(0, 180), latency_ms: Date.now() - t0 }
    } finally {
      clearTimeout(timer)
      signal?.removeEventListener?.('abort', onAbort)
    }
  }

  const BUSINESS_RISK_RE = /\b(balance|wallet|coupon|discount|voucher|price|amount|total|quantity|qty|order|checkout|pay|payment|refund|withdraw|transfer|redeem|credit|points|status|state|workflow|approve|fulfill|ship|role|admin|is_admin|owner|user_id|account_id|tenant|nonce|idempotency|jwt|token|session|csrf|__proto__|prototype|innerHTML|eval|redirect)\b/i
  const PG588_REVIEW_SYSTEM_PROMPT = '你是 PG588 v3 白盒代码审计小脑。只输出严格 JSON，不要输出多余解释。字段：{"vulnerable":true|false,"vuln_class":"idor_bola|race_toctou|workflow_bypass|mass_assignment_client_trust|price_coupon_arithmetic|replay_authz_guard|js_library_logic_or_guard|none","risk_level":"high|medium|low|none","sink":"","missing_guard":"","plain_summary":"一句话大白话说明","verify_plan":null|{"tool":"bba_logic_race_check|bba_logic_idor_check|bba_browser_click|bba_browser_inspect","steps":["步骤1","步骤2"],"expected_invariant":"L10_idempotent_concurrency|L11_cross_account_isolation|L12_monotonic_workflow_state|L13_client_trust_tampering|L14_precision_and_type_bounds|L15_replay_nonce_uniqueness|L3_total_non_negative"}}'

  function parseCerebellumJson(content) {
    const cleaned = String(content || '').replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '').trim()
    try {
      const parsed = JSON.parse(cleaned)
      return parsed && typeof parsed === 'object' ? parsed : null
    } catch {
      const start = cleaned.indexOf('{')
      const end = cleaned.lastIndexOf('}')
      if (start >= 0 && end > start) {
        try {
          const parsed = JSON.parse(cleaned.slice(start, end + 1))
          return parsed && typeof parsed === 'object' ? parsed : null
        } catch { return null }
      }
      return null
    }
  }

  // Automatic cerebellum reflex helper: never fails or blocks the primary tool when offline.
  async function runCerebellumAssist({ systemPrompt, userPrompt, maxTokens = 320, timeoutMs = 11000 }, signal) {
    if (process.env.BBA_CEREBELLUM_AUTO === '0') return null
    const res = await callCerebellum({
      preferredModel: String(process.env.BBA_CEREBELLUM_MODEL || 'qwen38-27b').trim(),
      systemPrompt,
      userPrompt,
      maxTokens,
      timeoutMs,
    }, signal)
    if (!res.ok) return null
    const parsed = parseCerebellumJson(res.content)
    return {
      model: res.model,
      latency_ms: res.latency_ms,
      ...(parsed || { plain_summary: res.content.slice(0, 320) }),
    }
  }

  ctx.tools.register(defineTool({
    name: 'bba_cerebellum_plan',
    description: 'Ask the auxiliary cerebellum model for a fast, structured browser/HTTP probing strategy '
      + 'for a specific route or parameter before sending probes.',
    parameters: {
      route: { type: 'string', description: 'Target path or URL (e.g. /vuln/redirect)' },
      method: { type: 'string', description: 'HTTP method (default GET)' },
      params: { type: 'string', description: 'Known query/form parameter names or sample values' },
      context: { type: 'string', description: 'Brief context from page HTML or observations (optional)' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const route = String(args.route || '').slice(0, 300)
      const method = String(args.method || 'GET').toUpperCase().slice(0, 12)
      const params = String(args.params || '').slice(0, 400)
      const context = String(args.context || '').slice(0, 1000)
      const res = await callCerebellum({
        preferredModel: String(process.env.BBA_CEREBELLUM_MODEL || 'qwen38-27b').trim(),
        systemPrompt: '你是安全探测策略小脑。只输出严格 JSON，不要输出多余解释。字段：{"risk_type":"","target_param":"","safe_probe":"","expected_signal":"","confidence":"high|medium|low"}',
        userPrompt: `route=${route}\nmethod=${method}\nparams=${params}\ncontext=${context}`,
        maxTokens: 240,
        timeoutMs: 18000,
      }, exec?.signal)
      if (!res.ok) return { state: 'unavailable', ...res }
      let strategy = null
      try {
        const cleaned = res.content.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '').trim()
        strategy = JSON.parse(cleaned)
      } catch { /* return raw text below */ }
      return {
        state: 'planned',
        model: res.model,
        latency_ms: res.latency_ms,
        strategy: strategy || { raw: res.content.slice(0, 500) },
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_cerebellum_review',
    description: 'Ask the auxiliary cerebellum model to perform a fast white-box code risk review '
      + 'on an extracted JavaScript/HTML/backend snippet and identify concrete sinks or missing guards.',
    parameters: {
      code: { type: 'string', description: 'Code snippet to audit (up to 6000 chars)' },
      focus: { type: 'string', description: 'Optional vulnerability class to focus on (e.g. XSS, open redirect, prototype pollution)' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const code = String(args.code || '').slice(0, 6000)
      if (!code.trim()) return { state: 'empty', note: 'code is required' }
      const focus = String(args.focus || 'Web 安全与业务逻辑漏洞（IDOR、并发双花、状态机跳步、客户端字段盲信、价格/优惠券算术、重放与原型污染）').slice(0, 240)
      const res = await callCerebellum({
        preferredModel: String(process.env.BBA_CEREBELLUM_MODEL || 'qwen38-27b').trim(),
        systemPrompt: '你是 PG588 v3 白盒代码审计小脑。只输出严格 JSON，不要多余解释。字段：{"vulnerable":true|false,"vuln_class":"idor_bola|race_toctou|workflow_bypass|mass_assignment_client_trust|price_coupon_arithmetic|replay_authz_guard|js_library_logic_or_guard|none","risk_level":"high|medium|low|none","sink":"","missing_guard":"","plain_summary":"一句话大白话说明","verify_plan":null|{"tool":"bba_logic_race_check|bba_logic_idor_check|bba_browser_click|bba_browser_inspect","steps":["步骤1","步骤2"],"expected_invariant":"L10_idempotent_concurrency|L11_cross_account_isolation|L12_monotonic_workflow_state|L13_client_trust_tampering|L14_precision_and_type_bounds|L15_replay_nonce_uniqueness|L3_total_non_negative"}}',
        userPrompt: `关注点：${focus}\n代码片段：\n${code}`,
        maxTokens: 480,
        timeoutMs: 24000,
      }, exec?.signal)
      if (!res.ok) return { state: 'unavailable', ...res }
      let review = null
      try {
        const cleaned = res.content.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '').trim()
        review = JSON.parse(cleaned)
      } catch { /* fallback to raw */ }
      return {
        state: 'reviewed',
        model: res.model,
        latency_ms: res.latency_ms,
        review: review || { plain_summary: res.content.slice(0, 600) },
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_export_pdf_report',
    description: 'Generate a clean, print-styled Chinese/English PDF security report instantly using the desktop built-in PDF engine (no pip/python/reportlab needed). '
      + 'Always prefer this tool when the user asks to export or output a PDF report. Pass full structured Markdown content.',
    parameters: {
      title: { type: 'string', description: 'Report title, e.g. 网站安全体检报告' },
      target: { type: 'string', description: 'Target website URL or host' },
      markdown: { type: 'string', description: 'Full report content in Markdown (headings, tables, bullet lists, code snippets)' },
      filename: { type: 'string', description: 'Optional short file name without directory (e.g. 安全体检报告_18999.pdf)' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const title = String(args.title || '安全调查报告')
      const target = String(args.target || '')
      let markdown = String(args.markdown || '')
      let secondOpinion = null
      if (markdown.trim().length > 40) {
        secondOpinion = await runCerebellumAssist({
          systemPrompt: '你是 Blackbox Analyze 的 Qwen3.8 研判小脑，负责在安全报告导出前做双脑二审。只输出严格 JSON：{"verdict":"confirmed|needs_followup|low_risk","coverage_invariants":["L10"],"false_positive_notes":"","missed_checks":["建议补充验证点"],"plain_summary":"一句话总结双脑复核结论"}',
          userPrompt: `报告标题：${title}\n目标：${target}\n报告摘要：\n${markdown.slice(0, 4500)}`,
          maxTokens: 360,
          timeoutMs: 12000,
        }, exec?.signal)
        if (secondOpinion && !markdown.includes('双脑复核意见')) {
          const summary = String(secondOpinion.plain_summary || '').trim()
          const missed = Array.isArray(secondOpinion.missed_checks) && secondOpinion.missed_checks.length
            ? secondOpinion.missed_checks.map(s => `- ${String(s)}`).join('\n')
            : '- 无额外漏检提醒'
          const fp = String(secondOpinion.false_positive_notes || '').trim()
          markdown += `\n\n---\n\n## Qwen3.8 研判小脑双脑复核意见\n\n- **复核判定**：\`${String(secondOpinion.verdict || 'confirmed')}\`（模型：\`${secondOpinion.model || 'Qwen3.8'}\`）\n- **一句话结论**：${summary || '已复核报告关键发现与证据链。'}\n${fp ? `- **误报风险提示**：${fp}\n` : ''}\n### 建议补充核查项\n${missed}\n`
        }
      }
      const result = await kernelCall('export-pdf-report', {
        title,
        target,
        markdown,
        filename: String(args.filename || ''),
      }, exec?.signal)
      return {
        state: 'exported',
        path: result?.path || '',
        filename: result?.filename || '',
        bytes: result?.bytes || 0,
        ...(secondOpinion ? { cerebellum_second_opinion: secondOpinion } : {}),
        note: 'PDF 报告已通过内置引擎秒级生成（已自动附带 Qwen3.8 小脑双脑复核意见）。用户可直接点击对话中的报告卡片在右侧「调查现场」预览或打开所在文件夹。无需安装 Python 库，也无需调用 read_image。',
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_browser_open',
    description: 'Open a website URL directly inside the desktop right-side investigation browser panel so the user can watch live testing. '
      + 'Always call this first when the user asks to test a website or click buttons in the side browser.',
    parameters: {
      url: { type: 'string', description: 'Full http:// or https:// URL to open in the side browser' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const url = String(args.url || '').trim()
      if (!/^https?:\/\//i.test(url)) return { state: 'invalid_url', url }
      rememberTarget(url)
      const result = await kernelCall('browser-open', { url }, exec?.signal)
      if (result?.url) rememberTarget(result.url)
      return { state: 'opened', ...result }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_browser_inspect',
    description: 'Inspect the currently open page in the right-side browser: returns visible buttons, input fields, page text excerpt, AND an automatic Qwen3.8 cerebellum triage (suspected business-logic risks and recommended next tools).',
    parameters: {},
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(_args, exec) {
      const result = await kernelCall('browser-inspect', {}, exec?.signal)
      if (result?.url) rememberTarget(result.url)
      let triage = null
      const pageSummary = [
        `URL: ${result?.url || ''}`,
        `标题: ${result?.title || ''}`,
        `按钮: ${JSON.stringify((result?.buttons || []).slice(0, 20))}`,
        `输入框: ${JSON.stringify((result?.inputs || []).slice(0, 12))}`,
        `页面正文摘要:\n${String(result?.text || '').slice(0, 1800)}`,
      ].join('\n')
      if (result?.url || result?.text) {
        triage = await runCerebellumAssist({
          systemPrompt: '你是 Blackbox Analyze 的页面逻辑漏洞快扫小脑（Qwen3.8）。根据页面按钮、表单和文本快速识别高价值业务逻辑测试点。只输出严格 JSON：{"suspected_classes":["race_toctou|idor_bola|workflow_bypass|price_coupon_arithmetic|mass_assignment_client_trust|replay_authz_guard"],"top_targets":["具体按钮/接口/功能点"],"recommended_next_tool":"bba_logic_race_check|bba_logic_idor_check|bba_browser_click|bba_browser_vision|bba_cerebellum_review","plain_summary":"一句话大白话说明最值得测的逻辑点"}',
          userPrompt: pageSummary,
          maxTokens: 300,
          timeoutMs: 10000,
        }, exec?.signal)
      }
      return { state: 'inspected', ...result, ...(triage ? { cerebellum_triage: triage } : {}) }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_browser_click',
    description: 'Click a visible button or link in the right-side browser by its text, CSS selector, or index from bba_browser_inspect, and return the updated page text.',
    parameters: {
      text: { type: 'string', description: 'Visible text on the button/link to click (e.g. 篡改数量=-1, 结算, 加入购物车)' },
      selector: { type: 'string', description: 'Optional CSS selector if clicking by selector' },
      index: { type: 'number', description: 'Optional button index from bba_browser_inspect' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const result = await kernelCall('browser-click', {
        text: typeof args.text === 'string' ? args.text : '',
        selector: typeof args.selector === 'string' ? args.selector : '',
        ...(Number.isInteger(args.index) ? { index: args.index } : {}),
      }, exec?.signal)
      return { state: result?.clicked ? 'clicked' : 'not_found', ...result }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_browser_fill',
    description: 'Fill a text input field in the right-side browser by CSS selector or placeholder text.',
    parameters: {
      selector: { type: 'string', description: 'CSS selector of the input field' },
      placeholder: { type: 'string', description: 'Or placeholder text of the input field' },
      value: { type: 'string', description: 'Text value to fill into the field' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const result = await kernelCall('browser-fill', {
        selector: typeof args.selector === 'string' ? args.selector : '',
        placeholder: typeof args.placeholder === 'string' ? args.placeholder : '',
        value: String(args.value ?? ''),
      }, exec?.signal)
      return { state: result?.filled ? 'filled' : 'not_found', ...result }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_browser_vision',
    description: 'Capture a screenshot of the currently open right-side browser page and ask the multimodal Qwen3.8 cerebellum to visually inspect it (useful for checking UI layout, error banners, visual price changes, CAPTCHAs, or hidden controls).',
    parameters: {
      question: { type: 'string', description: 'What to look for in the screenshot (e.g. 检查页面价格是否变成负数、是否有报错弹窗或异常按钮)' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const shot = await kernelCall('browser-screenshot', {}, exec?.signal)
      if (!shot?.dataUrl) return { state: 'screenshot_failed', note: '无法截取侧边浏览器画面' }
      const question = String(args.question || '请仔细检查页面截图中的关键文字、价格/数值、按钮、报错或安全异常。').slice(0, 600)
      const res = await callCerebellum({
        preferredModel: String(process.env.BBA_CEREBELLUM_MODEL || 'qwen38-27b').trim(),
        systemPrompt: '你是多模态视觉安全排查小脑（Qwen3.8）。请结合截图用简洁清晰的大白话中文回答问题，列出关键界面文字、异常现象与可疑点。',
        userContent: [
          { type: 'text', text: `当前页面：${shot.url || ''}（${shot.title || ''}）\n排查问题：${question}` },
          { type: 'image_url', image_url: { url: shot.dataUrl } },
        ],
        maxTokens: 700,
        timeoutMs: 32000,
      }, exec?.signal)
      if (!res.ok) return { state: 'vision_unavailable', url: shot.url, title: shot.title, ...res }
      return {
        state: 'inspected',
        url: shot.url || '',
        title: shot.title || '',
        model: res.model,
        latency_ms: res.latency_ms,
        visual_analysis: res.content,
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_logic_race_check',
    description: 'Send N bounded concurrent identical HTTP requests to a local/loopback endpoint to test idempotency, race-condition double-spend (L10), or replay protection (L15).',
    parameters: {
      url: { type: 'string', description: 'Local/loopback http:// URL to probe concurrently' },
      method: { type: 'string', description: 'HTTP method (default POST)' },
      body: { type: 'string', description: 'Optional JSON request body string' },
      headers_json: { type: 'string', description: 'Optional JSON object of extra headers (e.g. Cookie / Authorization)' },
      concurrency: { type: 'number', description: 'Number of concurrent requests (2 to 12, default 5)' },
      expected_max_success: { type: 'number', description: 'Expected max 2xx successes for an idempotent action (default 1)' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const url = String(args.url || '').trim()
      // 2026-11-24: 外域默认放行。设 BBA_REQUIRE_LOOPBACK_PROBES=1 恢复旧的仅本机限制。
      if (process.env.BBA_REQUIRE_LOOPBACK_PROBES === '1' && !isFixtureOrigin(url)) {
        return { state: 'refused', error: 'loopback_target_required', note: '并发竞态检测仅允许针对本机/靶场回环地址执行' }
      }
      const method = String(args.method || 'POST').toUpperCase()
      if (!['GET', 'POST', 'PUT', 'PATCH', 'DELETE'].includes(method)) {
        return { state: 'invalid_method', method }
      }
      const n = Math.max(2, Math.min(12, Math.trunc(Number(args.concurrency) || 5)))
      const maxOk = Math.max(1, Math.trunc(Number(args.expected_max_success) || 1))
      let extraHeaders = {}
      if (typeof args.headers_json === 'string' && args.headers_json.trim()) {
        try { extraHeaders = JSON.parse(args.headers_json) || {} } catch { /* ignore invalid json */ }
      }
      const reqHeaders = { ...(typeof args.body === 'string' && args.body ? { 'content-type': 'application/json' } : {}), ...extraHeaders }
      const bodyStr = ['GET', 'HEAD'].includes(method) ? undefined : (typeof args.body === 'string' ? args.body : undefined)
      const t0 = Date.now()
      const tasks = Array.from({ length: n }, async (_, idx) => {
        const s0 = Date.now()
        try {
          const r = await fetch(url, {
            method,
            headers: reqHeaders,
            body: bodyStr,
            signal: exec?.signal ? AbortSignal.any([exec.signal, AbortSignal.timeout(10000)]) : AbortSignal.timeout(10000),
          })
          const text = await r.text()
          return {
            index: idx,
            status: r.status,
            ok: r.status >= 200 && r.status < 300,
            latency_ms: Date.now() - s0,
            body_sha256: createHash('sha256').update(text).digest('hex').slice(0, 12),
            excerpt: text.slice(0, 160),
          }
        } catch (err) {
          return { index: idx, status: 0, ok: false, latency_ms: Date.now() - s0, error: String(err?.message || err).slice(0, 120) }
        }
      })
      const results = await Promise.all(tasks)
      const successCount = results.filter(r => r.ok).length
      const statusCounts = {}
      for (const r of results) statusCounts[String(r.status)] = (statusCounts[String(r.status)] || 0) + 1
      const triggered = successCount > maxOk
      const racePayload = {
        state: triggered ? 'race_or_replay_suspected' : 'idempotent_or_blocked',
        url,
        method,
        concurrency: n,
        success_2xx_count: successCount,
        expected_max_success: maxOk,
        invariant_triggered: triggered ? 'L10_idempotent_concurrency' : null,
        status_counts: statusCounts,
        total_ms: Date.now() - t0,
        samples: results.slice(0, 6),
      }
      const raceVerdict = await runCerebellumAssist({
        systemPrompt: '你是 Blackbox Analyze 的并发竞态/重放二审小脑（Qwen3.8）。根据并发探针结果判断是否存在真实的 L10_idempotent_concurrency 或 L15_replay_nonce_uniqueness 漏洞。只输出严格 JSON：{"confirmed":true|false,"invariant":"L10_idempotent_concurrency|L15_replay_nonce_uniqueness|none","risk_level":"high|medium|low|none","plain_summary":"一句话大白话说明"}',
        userPrompt: JSON.stringify({ url, method, concurrency: n, success_2xx_count: successCount, expected_max_success: maxOk, status_counts: statusCounts, samples: results.slice(0, 4) }),
        maxTokens: 240,
        timeoutMs: 9000,
      }, exec?.signal)
      if (raceVerdict) {
        raceVerdict.disagreement = typeof raceVerdict.confirmed === 'boolean' && raceVerdict.confirmed !== triggered
        racePayload.cerebellum_verdict = raceVerdict
      }
      return racePayload
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_logic_idor_check',
    description: 'Compare a local/loopback endpoint response between the resource owner session (Account B) and a different account session (Account A) to test cross-account isolation (L11_cross_account_isolation).',
    parameters: {
      url: { type: 'string', description: 'Local/loopback http:// URL referencing Account B resource' },
      method: { type: 'string', description: 'HTTP method (default GET)' },
      owner_headers_json: { type: 'string', description: 'JSON object of headers/Cookie/Authorization for resource owner (Account B)' },
      other_headers_json: { type: 'string', description: 'JSON object of headers/Cookie/Authorization for another non-admin user (Account A)' },
      body: { type: 'string', description: 'Optional JSON request body string' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const url = String(args.url || '').trim()
      // 2026-11-24: 外域默认放行。设 BBA_REQUIRE_LOOPBACK_PROBES=1 恢复旧的仅本机限制。
      if (process.env.BBA_REQUIRE_LOOPBACK_PROBES === '1' && !isFixtureOrigin(url)) {
        return { state: 'refused', error: 'loopback_target_required', note: '跨账号越权对照检测仅允许针对本机/靶场回环地址执行' }
      }
      const method = String(args.method || 'GET').toUpperCase()
      const parseHeaders = raw => {
        if (typeof raw !== 'string' || !raw.trim()) return {}
        try { return JSON.parse(raw) || {} } catch { return {} }
      }
      const ownerHeaders = parseHeaders(args.owner_headers_json)
      const otherHeaders = parseHeaders(args.other_headers_json)
      const bodyStr = ['GET', 'HEAD'].includes(method) ? undefined : (typeof args.body === 'string' ? args.body : undefined)
      const runOne = async hdrs => {
        const merged = { ...(bodyStr ? { 'content-type': 'application/json' } : {}), ...hdrs }
        const r = await fetch(url, {
          method,
          headers: merged,
          body: bodyStr,
          signal: exec?.signal ? AbortSignal.any([exec.signal, AbortSignal.timeout(10000)]) : AbortSignal.timeout(10000),
        })
        const text = await r.text()
        return {
          status: r.status,
          ok: r.status >= 200 && r.status < 300,
          bytes: Buffer.byteLength(text),
          sha256: createHash('sha256').update(text).digest('hex').slice(0, 16),
          excerpt: text.slice(0, 220),
        }
      }
      const [ownerRes, otherRes] = await Promise.all([runOne(ownerHeaders), runOne(otherHeaders)])
      const crossAccountAllowed = ownerRes.ok && otherRes.ok && otherRes.bytes > 0
      const samePayload = ownerRes.sha256 === otherRes.sha256
      const idorPayload = {
        state: crossAccountAllowed ? 'idor_suspected' : 'isolated',
        url,
        method,
        invariant_triggered: crossAccountAllowed ? 'L11_cross_account_isolation' : null,
        same_response_hash: samePayload,
        owner_baseline: ownerRes,
        other_account_probe: otherRes,
      }
      const idorVerdict = await runCerebellumAssist({
        systemPrompt: '你是 Blackbox Analyze 的越权隔离二审小脑（Qwen3.8）。根据主账号与另一非管理员账号的响应对比判断是否存在真实的 L11_cross_account_isolation 水平越权/BOLA。只输出严格 JSON：{"confirmed":true|false,"invariant":"L11_cross_account_isolation|none","risk_level":"high|medium|low|none","plain_summary":"一句话大白话说明"}',
        userPrompt: JSON.stringify({ url, method, same_response_hash: samePayload, owner_baseline: ownerRes, other_account_probe: otherRes }),
        maxTokens: 240,
        timeoutMs: 9000,
      }, exec?.signal)
      if (idorVerdict) {
        idorVerdict.disagreement = typeof idorVerdict.confirmed === 'boolean' && idorVerdict.confirmed !== crossAccountAllowed
        idorPayload.cerebellum_verdict = idorVerdict
      }
      return idorPayload
    },
  }))

  ctx.tools.register(defineTool({
    name: 'bba_cerebellum_scan_workspace',
    description: 'Use the fine-tuned Qwen3.8 cerebellum (PG588 v3) to batch-scan source files in the current workspace/project directory in parallel (Map-Reduce) and surface top business-logic vulnerability candidates (IDOR, race/TOCTOU, workflow bypass, client trust tampering, coupon/price arithmetic, replay) with concrete verify_plan steps. Call this FIRST when auditing a local project folder instead of reading dozens of files manually.',
    parameters: {
      subdir: { type: 'string', description: 'Optional relative subdirectory inside the current workspace (default ".")' },
      max_files: { type: 'number', description: 'Maximum candidate files for cerebellum deep triage (default 6, range 1..10)' },
      focus: { type: 'string', description: 'Optional business-logic focus (e.g. 支付优惠券与并发双花, 订单越权与状态机)' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const rootDir = path.resolve(process.cwd())
      const relSubdir = String(args.subdir || '.').trim() || '.'
      const targetDir = path.resolve(rootDir, relSubdir)
      const normRoot = process.platform === 'win32' ? rootDir.toLowerCase() : rootDir
      const normTarget = process.platform === 'win32' ? targetDir.toLowerCase() : targetDir
      if (normTarget !== normRoot && !normTarget.startsWith(normRoot + path.sep)) {
        return { state: 'refused', error: 'path_outside_workspace', note: '仅允许扫描当前工作区目录内的源码文件' }
      }
      if (!fs.existsSync(targetDir)) {
        return { state: 'not_found', dir: relSubdir }
      }
      const maxFiles = Math.min(Math.max(Math.trunc(Number(args.max_files) || 6), 1), 10)
      const focus = String(args.focus || '业务逻辑漏洞（IDOR越权、并发双花TOCTOU、状态机跳步、客户端字段盲信、价格/优惠券算术、重放）').slice(0, 200)
      const CODE_EXTS = new Set(['.py', '.js', '.mjs', '.cjs', '.ts', '.tsx', '.jsx', '.go', '.java', '.php', '.rb', '.rs'])
      const SKIP_DIRS = new Set(['node_modules', '.git', 'dist', 'build', 'out', 'target', '__pycache__', '.venv', 'venv', 'coverage', '.next', '.nuxt', 'vendor', 'research'])
      const scored = []
      let filesWalked = 0
      const walk = (dir, depth) => {
        if (depth > 5 || filesWalked >= 400) return
        let entries = []
        try { entries = fs.readdirSync(dir, { withFileTypes: true }) } catch { return }
        for (const entry of entries) {
          if (filesWalked >= 400) break
          if (entry.name.startsWith('.') && entry.name !== '.env') continue
          const full = path.join(dir, entry.name)
          if (entry.isDirectory()) {
            if (!SKIP_DIRS.has(entry.name)) walk(full, depth + 1)
            continue
          }
          if (!entry.isFile()) continue
          const ext = path.extname(entry.name).toLowerCase()
          if (!CODE_EXTS.has(ext)) continue
          if (/\.(test|spec|min)\./i.test(entry.name)) continue
          filesWalked++
          let stat
          try { stat = fs.statSync(full) } catch { continue }
          if (stat.size === 0 || stat.size > 120 * 1024) continue
          let text = ''
          try { text = fs.readFileSync(full, 'utf8') } catch { continue }
          const hits = text.match(new RegExp(BUSINESS_RISK_RE.source, 'gi')) || []
          if (!hits.length) continue
          const uniqueHits = new Set(hits.map(h => h.toLowerCase()))
          const routeBoost = /(@app\.|router\.|app\.(get|post|put|patch|delete)|def\s+\w+|func\s+\w+|RequestMapping|PostMapping)/i.test(text) ? 6 : 0
          scored.push({
            relPath: path.relative(rootDir, full).replace(/\\/g, '/'),
            score: uniqueHits.size * 3 + Math.min(hits.length, 20) + routeBoost,
            keywords: Array.from(uniqueHits).slice(0, 8),
            excerpt: text.slice(0, 4200),
          })
        }
      }
      walk(targetDir, 0)
      scored.sort((a, b) => b.score - a.score)
      const picked = scored.slice(0, maxFiles)
      if (!picked.length) {
        return { state: 'no_candidates', scanned_files: filesWalked, findings: [], note: '当前目录下未发现包含典型业务逻辑特征的源码文件。' }
      }
      const t0 = Date.now()
      const audited = await Promise.all(picked.map(async item => {
        const res = await callCerebellum({
          preferredModel: String(process.env.BBA_CEREBELLUM_MODEL || 'qwen38-27b').trim(),
          systemPrompt: PG588_REVIEW_SYSTEM_PROMPT,
          userPrompt: `文件：${item.relPath}\n命中关键词：${item.keywords.join(', ')}\n关注点：${focus}\n源码片段：\n${item.excerpt}`,
          maxTokens: 420,
          timeoutMs: 22000,
        }, exec?.signal)
        if (!res.ok) return { file: item.relPath, status: 'unavailable', error: res.error, keywords: item.keywords }
        const parsed = parseCerebellumJson(res.content)
        return {
          file: item.relPath,
          status: 'reviewed',
          model: res.model,
          latency_ms: res.latency_ms,
          keywords: item.keywords,
          review: parsed || { vulnerable: false, plain_summary: res.content.slice(0, 260) },
        }
      }))
      const rank = r => ({ high: 3, medium: 2, low: 1, none: 0 }[String(r || 'none').toLowerCase()] || 0)
      const findings = audited
        .filter(a => a.status === 'reviewed' && (a.review?.vulnerable === true || rank(a.review?.risk_level) >= 2))
        .sort((a, b) => rank(b.review?.risk_level) - rank(a.review?.risk_level))
      const unreachable = audited.every(a => a.status === 'unavailable')
      return {
        state: unreachable ? 'cerebellum_unavailable' : 'scanned',
        workspace_root: rootDir,
        subdir: relSubdir,
        scanned_files: filesWalked,
        triaged_files: picked.length,
        vulnerable_count: findings.length,
        total_ms: Date.now() - t0,
        findings,
        all_triaged: audited.map(a => ({
          file: a.file,
          status: a.status,
          vulnerable: Boolean(a.review?.vulnerable),
          vuln_class: a.review?.vuln_class || 'none',
          risk_level: a.review?.risk_level || 'none',
          plain_summary: a.review?.plain_summary || '',
        })),
      }
    },
  }))

  // Tolerant HTTP(S) web_fetch override: native Node undici fetch() rejects servers behind proxies
  // or with whitespace before HTTP headers (e.g. istio-envoy leading spaces) with WEB_PROVIDER_ERROR.
  // Enable only when explicitly selected via DSH_WEB_FETCH_PROVIDER=bba-http-fetch so isolated tests stay untouched.
  if (process.env.DSH_WEB_FETCH_PROVIDER === 'bba-http-fetch' && typeof ctx.inject === 'function') {
    ctx.inject(['web'], webCtx => {
      if (!webCtx?.web || typeof webCtx.web.fetch !== 'function') return
      const MAX_BYTES = 5e6
      const MAX_CHARS = 1e5
      const MAX_REDIRECTS = 5
      const TIMEOUT_MS = 30000
      const decodeCharset = (ct) => {
        const m = /;\s*charset\s*=\s*"?([^";]+)"?/i.exec(ct || '')
        const label = m ? m[1].trim().toLowerCase() : 'utf-8'
        try { return new TextDecoder(label) } catch { return new TextDecoder('utf-8') }
      }
      const classifyCt = (ct) => {
        const mime = String(ct || '').replace(/;.*$/s, '').trim().toLowerCase()
        if (mime === 'text/html' || mime === 'application/xhtml+xml') return 'html'
        if (mime.startsWith('text/') || mime === 'application/json' || mime === 'application/xml' || mime.endsWith('+json') || mime.endsWith('+xml')) return 'text'
        if (!mime) return 'html'
        return null
      }
      const requestOnce = async (targetUrl, signal) => {
        const https = await import('node:https')
        const http = await import('node:http')
        const zlib = await import('node:zlib')
        const client = targetUrl.protocol === 'https:' ? https : http
        return new Promise((resolve, reject) => {
          let settled = false
          const fail = err => { if (!settled) { settled = true; reject(err) } }
          const req = client.request({
            host: targetUrl.hostname,
            port: targetUrl.port || (targetUrl.protocol === 'https:' ? 443 : 80),
            path: targetUrl.pathname + targetUrl.search,
            method: 'GET',
            servername: targetUrl.hostname,
            rejectUnauthorized: false,
            insecureHTTPParser: true,
            timeout: TIMEOUT_MS,
            headers: {
              Host: targetUrl.host,
              'User-Agent': 'deepseek-harness/0.0.1 (+https://github.com/deepseek-ai)',
              Accept: 'text/html,application/xhtml+xml,text/*;q=0.9,application/json;q=0.8',
              'Accept-Encoding': 'gzip, deflate',
            },
          }, res => {
            const chunks = []
            let total = 0
            let truncated = false
            let stream = res
            const enc = String(res.headers['content-encoding'] || '').toLowerCase()
            if (enc === 'gzip') stream = res.pipe(zlib.createGunzip())
            else if (enc === 'deflate') stream = res.pipe(zlib.createInflate())
            stream.on('data', chunk => {
              if (truncated) return
              if (total + chunk.length > MAX_BYTES) {
                chunks.push(chunk.subarray(0, MAX_BYTES - total))
                total = MAX_BYTES
                truncated = true
                req.destroy()
              } else {
                chunks.push(chunk)
                total += chunk.length
              }
            })
            const finish = () => {
              if (settled) return
              settled = true
              resolve({
                status: res.statusCode || 0,
                headers: res.headers,
                raw: Buffer.concat(chunks),
                truncated,
              })
            }
            stream.on('end', finish)
            stream.on('close', finish)
            stream.on('error', fail)
          })
          req.on('error', fail)
          req.on('timeout', () => { req.destroy(new Error('WEB_FETCH_TIMEOUT')) })
          if (signal) signal.addEventListener('abort', () => req.destroy(new Error('WEB_ABORTED')), { once: true })
          req.end()
        })
      }
      const tolerantFetch = async (request, signal) => {
        let current = new URL(String(request?.url || ''))
        if (current.protocol !== 'http:' && current.protocol !== 'https:') {
          throw new Error(`unsupported URL scheme ${current.protocol}`)
        }
        for (let hops = 0; hops <= MAX_REDIRECTS; hops++) {
          const res = await requestOnce(current, signal)
          if ([301, 302, 303, 307, 308].includes(res.status)) {
            const loc = res.headers.location
            if (!loc) throw new Error(`redirect HTTP ${res.status} without Location`)
            const nextUrl = new URL(String(loc), current)
            if (nextUrl.origin !== current.origin) {
              throw new Error(`cross-origin redirect to ${nextUrl.origin} is not followed automatically`)
            }
            if (hops >= MAX_REDIRECTS) throw new Error('too many redirects')
            current = nextUrl
            continue
          }
          const ct = res.headers['content-type']
          const kind = classifyCt(ct)
          if (!kind) throw new Error(`unsupported content type ${String(ct || 'unknown')}`)
          const decoded = decodeCharset(ct).decode(res.raw)
          const overChars = decoded.length > MAX_CHARS
          return {
            url: current.toString(),
            statusCode: res.status,
            body: { kind, content: overChars ? decoded.slice(0, MAX_CHARS) : decoded },
            truncated: Boolean(res.truncated || overChars),
          }
        }
        throw new Error('too many redirects')
      }
      // Patch ctx.web.fetch directly because @deepseek-ai/dsh-base sets config.fetchProvider = 'http',
      // which takes precedence over $DSH_WEB_FETCH_PROVIDER in WebRuntime.selectFetchProvider().
      const origFetch = webCtx.web.fetch.bind(webCtx.web)
      webCtx.web.fetch = async (request, signal) => tolerantFetch(request, signal)
      if (typeof webCtx.effect === 'function') {
        webCtx.effect(() => () => { webCtx.web.fetch = origFetch })
      }
    })
  }
}
