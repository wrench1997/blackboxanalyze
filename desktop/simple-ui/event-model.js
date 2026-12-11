'use strict';
/**
 * 事件 → 调查轨迹的纯函数与有界存储。
 *
 * 这里刻意只保留“能复核的事实”：工具名、经过白名单的参数、状态和少量计数。
 * 工具返回的原文、页面内容、模型 token 都不进入轨迹，避免把证据边界外的
 * 数据复制到另一个界面。未登记的工具只显示“已完成”，不展开结果。
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.BBAEventModel = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  const DEFAULT_LIMITS = Object.freeze({
    traceEntries: 200,
    toolArgumentChars: 240,
    toolResultChars: 600,
  });
  const object = value => value && typeof value === 'object' && !Array.isArray(value) ? value : null;
  const clip = (value, max) => typeof value === 'string' ? value.slice(0, max) : '';

  function parseArguments(raw) {
    if (object(raw)) return raw;
    if (typeof raw !== 'string' || !raw.trim()) return null;
    try { const value = JSON.parse(raw); return object(value); } catch { return null; }
  }

  function toolSpec(name, tools) {
    return tools && Object.prototype.hasOwnProperty.call(tools, name) ? tools[name] : null;
  }

  /** 只回显白名单参数；没有登记的工具不回显任何参数。 */
  function safeArguments(name, raw, config = {}) {
    const spec = toolSpec(name, config.tools);
    if (!spec) return '参数已隐藏（非 BBA 工具）';
    const args = parseArguments(raw);
    if (!args) return '';
    const parts = [];
    for (const key of Array.isArray(spec.safeArgs) ? spec.safeArgs : []) {
      if (!Object.prototype.hasOwnProperty.call(args, key)) continue;
      const value = args[key];
      if (key === 'task_id' && typeof value === 'string') parts.push(`任务 ${value.slice(0, 8)}`);
      else if (key === 'enabled' && typeof value === 'boolean') parts.push(value ? '冻结' : '恢复');
      else if (key === 'reason' && typeof value === 'string' && value.trim()) parts.push(`理由 ${clip(value.trim(), 60)}`);
      else if (key === 'target_url' && typeof value === 'string') parts.push(`目标 ${clip(value, 120)}`);
      else if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') parts.push(`${key}=${clip(String(value), 80)}`);
    }
    return parts.join(' · ');
  }

  function resultText(data) {
    if (!object(data)) return '';
    if (typeof data.result === 'string') return data.result;
    const message = object(data.message);
    if (message && Array.isArray(message.content)) {
      return message.content.map(block => object(block) && typeof block.text === 'string' ? block.text : '').join(' ').trim();
    }
    if (typeof data.text === 'string') return data.text;
    if (object(data.result)) return JSON.stringify(data.result);
    return '';
  }

  function resultObject(data) {
    const text = resultText(data);
    if (!text) return null;
    try { return object(JSON.parse(text)); } catch { return null; }
  }

  function toolFailed(data, name, config = {}) {
    if (data && (data.isError === true || data.error || object(data.message)?.isError === true)) return true;
    const spec = toolSpec(name, config.tools);
    if (!spec || spec.kind === 'shell') return false;
    const value = resultObject(data);
    return Boolean(value && ['no_task', 'incomplete', 'invalid_task_id', 'not_authorized', 'approval_unavailable'].includes(value.state));
  }

  /** 结果摘要只挑与证据判断有关的字段；解析失败时只说“已完成”。 */
  // Tool summaries are read by the operator, not by a developer reading a log.
  // They must answer "is there a problem, and what is it" — not echo internal
  // field names like A0_source_inventory, integration_pending or sink_guard.
  // Raw values stay available in the trace panel and the raw view.
  function summarizeToolResult(name, data, config = {}) {
    const spec = toolSpec(name, config.tools);
    if (data && (data.isError === true || data.error || object(data.message)?.isError === true)) {
      // Show the actual reason. The old text was "这次执行未成功；当前没有可展示的错误摘要。"
      // even when `data.error` was right there -- which tells the operator nothing and
      // makes a fixable failure look like a mystery. A tool that fails without a reason
      // is a bug in the tool; a UI that hides the reason it did get is a bug in the UI.
      // `data.error` can be an object, and `String({})` is "[object Object]" -- which is
      // worse than saying nothing. Pull a string out of whatever shape arrived.
      const pick = value => {
        if (typeof value === 'string') return value;
        if (value && typeof value === 'object') {
          for (const key of ['message', 'detail', 'code', 'reason', 'error']) {
            if (typeof value[key] === 'string' && value[key]) return value[key];
          }
        }
        return '';
      };
      const reason = clip(
        (pick(data.error) || pick(data.message?.error) || pick(data.message?.content) ||
         pick(typeof data.message === 'string' ? data.message : '') ||
         pick(data.result?.error) || '').replace(/\s+/g, ' ').trim(), 300);
      return reason ? `未完成：${reason}` : '这次执行未成功，工具没有返回原因。';
    }
    // A tool response only tells us that the call returned. The current DSH event
    // does not reliably expose the process exit code, including for non-zero exits.
    if (spec?.kind === 'shell') return '命令已返回；输出与退出码暂未展示。';
    if (!spec) {
      const fallbackObj = resultObject(data);
      if (fallbackObj) {
        if (typeof fallbackObj.summary_text === 'string' && fallbackObj.summary_text.trim()) {
          return clip(fallbackObj.summary_text.split(/\r?\n/)[0].trim(), 140);
        }
        const keys = Object.keys(fallbackObj).slice(0, 4);
        if (keys.length) return `已返回（${keys.join(', ')}）`;
      }
      return '工具已返回。';
    }
    const value = resultObject(data);
    if (!value) return '工具已返回，但没有可读的结果。';
    const unavailable = {
      no_task: '当前对话没有可用的调查上下文，暂时无法读取结果。',
      incomplete: '结果不完整，暂时无法判断。',
      invalid_task_id: '调查上下文无效，操作没有执行。',
      not_authorized: '未获得授权，操作没有执行。',
      approval_unavailable: '审批通道不可用，操作没有执行。',
    };
    if (Object.prototype.hasOwnProperty.call(unavailable, value.state)) return unavailable[value.state];
    switch (spec.result) {
      case 'audit_status': {
        if (value.reachable !== true && value.reachable !== false) return '审计服务状态不完整，暂时无法判断。';
        return value.reachable ? '审计服务在线。' : '审计服务连接失败。';
      }
      case 'crossing': {
        if (value.state === 'not_recorded') return '尚未记录跨脚本写入位置。';
        if (value.state !== 'observed' || !Array.isArray(value.locations) || !value.locations.length) return '位置记录不完整，暂时无法判断。';
        return `记录到 ${value.locations.length} 处跨脚本写入候选，具体守卫情况需要进一步核对。`;
      }
      case 'freeze':
        return value.state === 'requested' && typeof value.enabled === 'boolean' ? (value.enabled ? '已请求冻结页面，等待浏览器应用。' : '已请求恢复页面，等待浏览器应用。') : '未确认页面状态，请检查浏览器。';
      case 'open_task': {
        const origin = String(value.target_origin ?? '');
        const short = clip(origin.replace(/^https?:\/\//, ''), 80);
        return typeof value.task_id === 'string' && value.task_id ? (short ? `已创建调查记录：${short}` : '已创建调查记录') : '未确认调查记录已创建。';
      }
      case 'bind_task': {
        const origin = String(value.target_origin || value.origin || '');
        const short = clip(origin.replace(/^https?:\/\//, ''), 80);
        if (typeof value.task_id === 'string' && value.task_id)
          return short ? `已绑定：${short}` : '已绑定当前任务。';
        return '绑定未确认。';
      }
      case 'reproduce':
        // 复现结果只有三种诚实状态：跑通、没跑通、没跑。不把「没跑」说成「没漏洞」。
        if (value.state === 'not_recorded' || value.state === 'unavailable')
          return '复现没有执行。';
        if (value.reproduced === true)
          return `复现成功：${clip(String(value.pattern || value.summary || '候选模式'), 80)}`;
        if (value.reproduced === false)
          return `未能复现${value.reason ? '：' + clip(String(value.reason), 120) : '；可能不是真实可利用路径。'}`;
        return '复现工具已返回，结果不完整，暂时无法判断。';
      case 'eval_in_page': {
        if (value.state === 'refused_mutating_expression') return '这个表达式会改页面，已拒绝。';
        if (value.state === 'browser_unavailable') return '需要桌面浏览器才能读运行时值。';
        if (value.state === 'evaluated') {
          const t = clip(String(value.value || ''), 120);
          return `读到 ${value.type || '值'}：${t}`;
        }
        return `读取失败：${clip(String(value.error || '未知原因'), 100)}`;
      }
      case 'resolve_url': {
        if (value.state !== 'resolved') return '无法解析这个值。';
        return value.leaves_site
          ? `解析到 ${clip(String(value.resolved), 100)}，离开本站。`
          : `解析到 ${clip(String(value.resolved), 100)}，仍在站内。`;
      }
      case 'read_page_text': {
        if (value.state === 'out_of_scope') return '读取被拒：只能读任务授权的那一个站点。';
        if (value.state === 'unreachable')
          return `读取失败：${clip(String(value.reason || '网络不可达'), 120)}`;
        if (value.state === 'http_error') {
          const n = Number(value.char_count || 0);
          return `目标返回 HTTP ${Number(value.status || 0)}（已读到 ${n} 字符响应内容）。`;
        }
        if (value.state === 'read') {
          const n = Number(value.char_count || 0);
          const h = Array.isArray(value.headings) ? value.headings.length : 0;
          return `读到 ${n} 字符、${h} 个标题；只给本次对话看，没有写入审计库。`;
        }
        return '页面没有可读文字。';
      }
      case 'fetch_source': {
        if (value.state === 'out_of_scope')
          return '读取被拒：只能读任务授权的那一个站点。';
        if (value.state === 'unreachable')
          return `读取失败：${clip(String(value.reason || '网络不可达'), 120)}`;
        if (value.state === 'fetched' || value.state === 'http_error') {
          const kb = (Number(value.bytes || 0) / 1024).toFixed(1);
          const cut = value.truncated ? '（已截断）' : '';
          const via = value.provenance === 'captured_external_script' ? '（采集记录里的外部脚本）' : '';
          const cr = object(value.cerebellum_review);
          const tail = cr ? ` · ⚡ RJ_Model：${clip(String(cr.plain_summary || cr.vuln_class || '已初筛'), 90)}` : '';
          const prefix = value.state === 'http_error' ? `HTTP ${Number(value.status || 0)} · ` : '';
          if (Number(value.match_count) > 0) {
            return `${prefix}读到 ${kb} KB${via}；搜索 ${clip(String(value.pattern), 40)} 命中 ${value.match_count} 处${tail}`;
          }
          return `${prefix}读到 ${kb} KB${cut}${via}${value.content_type ? '，' + clip(String(value.content_type), 40) : ''}${tail}`;
        }
        return '读取工具已返回，结果不完整。';
      }
      case 'record_finding': {
        if (value.state === 'recorded' || value.state === 'recorded_local') {
          return `已写入「证据」面板${value.persisted_to_ledger ? '与台账' : ''}。`;
        }
        return '未能记录证据，请核对必填字段。';
      }
      case 'cerebellum_plan': {
        if (value.state === 'unavailable') return '策略辅助服务暂不可达，已由主分析引擎继续。';
        const st = object(value.strategy);
        const text = st ? [st.risk_type, st.safe_probe].filter(Boolean).join(' → ') : '';
        return text ? `⚡ 探测策略：${clip(text, 120)}` : '⚡ 已生成探测策略。';
      }
      case 'cerebellum_review': {
        if (value.state === 'unavailable') return '代码复核服务暂不可达，未完成复核。';
        const rv = object(value.review);
        if (!rv) return '⚡ 已完成源码风险复核。';
        const badge = rv.vulnerable ? `命中 ${rv.vuln_class || '风险'}（${rv.risk_level || 'medium'}）` : '未见明显漏洞';
        return `⚡ 源码复核：${badge}${rv.plain_summary ? ' — ' + clip(String(rv.plain_summary), 100) : ''}`;
      }
      case 'cerebellum_scan': {
        if (value.state === 'cerebellum_unavailable') return '代码复核服务暂不可达，未能完成项目快扫。';
        if (value.state === 'no_candidates') return `已扫描 ${Number(value.scanned_files || 0)} 个文件，未发现典型高危热点。`;
        const hit = Number(value.vulnerable_count || 0);
        const triaged = Number(value.triaged_files || 0);
        const walked = Number(value.scanned_files || 0);
        return `⚡ 并发白盒快扫 ${walked} 文件（深审 ${triaged} 个），标出 ${hit} 处风险候选。`;
      }
      case 'browser_inspect': {
        const btns = Array.isArray(value.buttons) ? value.buttons.length : 0;
        const inputs = Array.isArray(value.inputs) ? value.inputs.length : 0;
        const tr = object(value.cerebellum_triage);
        const tail = tr ? ` · ⚡ 风险初筛：${clip(String(tr.plain_summary || (Array.isArray(tr.suspected_classes) ? tr.suspected_classes.join('/') : '已分析')), 100)}` : '';
        return `识别到 ${btns} 个按钮、${inputs} 个输入框${tail}`;
      }
      case 'browser_vision': {
        if (value.state === 'vision_unavailable' || value.state === 'screenshot_failed') return '页面视觉分析未完成（截图或视觉服务暂不可用）。';
        return `⚡ 视觉分析：${clip(String(value.visual_analysis || '已完成截图分析'), 120)}`;
      }
      case 'logic_race': {
        if (value.state === 'refused') return '并发检测被拒：仅允许针对本机/靶场回环地址执行。';
        const ok = Number(value.success_2xx_count || 0);
        const total = Number(value.concurrency || 0);
        const base = value.state === 'race_or_replay_suspected'
          ? `疑似命中并发/重放（${ok}/${total} 次成功）`
          : `并发受控（${ok}/${total} 次成功）`;
        const cv = object(value.cerebellum_verdict);
        if (!cv) return base;
        const diff = cv.disagreement ? ' ⚠️ 结论存在分歧，建议补证' : '';
        return `${base} · ⚡ 复核：${clip(String(cv.plain_summary || (cv.confirmed ? '确认存在风险' : '倾向无风险')), 90)}${diff}`;
      }
      case 'logic_idor': {
        if (value.state === 'refused') return '越权检测被拒：仅允许针对本机/靶场回环地址执行。';
        const base = value.state === 'idor_suspected' ? '疑似命中跨账号越权（L11）' : '跨账号访问已隔离';
        const cv = object(value.cerebellum_verdict);
        if (!cv) return base;
        const diff = cv.disagreement ? ' ⚠️ 结论存在分歧，建议补证' : '';
        return `${base} · ⚡ 复核：${clip(String(cv.plain_summary || (cv.confirmed ? '确认越权' : '倾向隔离')), 90)}${diff}`;
      }
      case 'pdf_report': {
        const name = clip(String(value.filename || '安全调查报告.pdf'), 60);
        const so = object(value.cerebellum_second_opinion);
        const tail = so ? ` · ⚡ 已附复核意见（${clip(String(so.verdict || 'confirmed'), 24)}）` : '';
        return `已生成 ${name}${tail}`;
      }
      case 'web_fetch': {
        // 抓取失败最常见的原因是 DNS 解析到本机代理的 fake-IP 段（198.18.x.x），
        // 被「禁止访问内网/保留地址」的规则拒掉。
        const status = Number(value.status || 0);
        if (value.state === 'blocked' || value.reason === 'non_public_address')
          return '抓取被拒：该域名解析到内网或代理虚拟地址（常见于本机代理的 fake-IP 段）。';
        if (status >= 200 && status < 300)
          return `已抓取 ${Number(value.bytes || 0)} 字节${value.content_type ? '（' + clip(String(value.content_type), 40) + '）' : ''}。`;
        if (status) return `抓取返回 HTTP ${status}。`;
        return '抓取工具已返回，结果不完整。';
      }
      case 'page_analysis':
        return '页面分析工具已返回，请查看具体记录。';
      case 'page_observations': {
        const source = object(value.source), network = object(value.network);
        const parts = [];
        if (source?.state === 'observed') parts.push(`读到 ${Number.isSafeInteger(source.scripts) ? source.scripts : '若干'} 个脚本`);
        else if (source?.state === 'not_observed') parts.push('还没读到页面脚本');
        else parts.push('页面脚本读取不完整');
        if (network?.state === 'observed') parts.push(`记录到 ${Number.isSafeInteger(network.observations) ? network.observations : '若干'} 条网络请求`);
        else if (network?.state === 'not_observed') parts.push('还没记录到网络请求');
        else parts.push('网络记录不完整');
        return `${parts.join('，')}。只覆盖浏览器这一侧`;
      }
      case 'pentest_help': {
        const actions = Array.isArray(value.actions) ? value.actions.length : 0;
        const probes = Array.isArray(value.probes) ? value.probes.length : 0;
        return `支持 ${actions} 类预算动作、${probes} 个端口协议探测。`;
      }
      case 'pentest': {
        if (value.ok === false) {
          return `被拒绝（${value.refused || 'refused'}）：${clip(String(value.detail || ''), 120)}`;
        }
        if (typeof value.summary_text === 'string' && value.summary_text.trim()) {
          return clip(value.summary_text.split(/\r?\n/)[0].trim(), 140);
        }
        if (value.kind) return `已完成 ${value.kind} 执行。`;
        return '渗透动作已返回结果。';
      }
      default: {
        if (typeof value.summary_text === 'string' && value.summary_text.trim()) {
          return clip(value.summary_text.split(/\r?\n/)[0].trim(), 140);
        }
        const keys = Object.keys(value).slice(0, 4);
        return keys.length ? `已返回（${keys.join(', ')}）` : '工具已返回，详细结果暂未展示。';
      }
    }
  }

  function formatClock(value) {
    const date = value instanceof Date ? value : new Date(value);
    if (Number.isNaN(date.getTime())) return '--:--:--';
    return date.toLocaleTimeString('zh-CN', { hour12: false });
  }

  class TraceStore {
    constructor({ limits = {}, tools = {}, now = () => Date.now() } = {}) {
      this.limits = { ...DEFAULT_LIMITS, ...limits };
      this.tools = tools;
      this.now = now;
      this.sessionId = null;
      this.entries = [];
      this.calls = new Map();
      this.nextId = 1;
      this.listeners = new Set();
    }

    subscribe(listener) { this.listeners.add(listener); return () => this.listeners.delete(listener); }
    changed() { for (const listener of this.listeners) { try { listener(this.entries); } catch { /* a view must not break the event stream */ } } }

    begin(sessionId) { this.sessionId = typeof sessionId === 'string' ? sessionId : null; this.calls.clear(); }

    clear() {
      this.entries = [];
      this.calls.clear();
      this.changed();
    }

    add(entry) {
      const row = { id: this.nextId++, at: this.now(), status: 'done', detail: '', ...entry };
      this.entries.push(row);
      while (this.entries.length > this.limits.traceEntries) {
        const removed = this.entries.shift();
        if (removed.callId) this.calls.delete(removed.callId);
      }
      this.changed();
      return row;
    }

    update(entry, patch) {
      if (!entry) return null;
      Object.assign(entry, patch, { updatedAt: this.now() });
      this.changed();
      return entry;
    }

    push(event) {
      const row = object(event);
      if (!row || typeof row.type !== 'string') return null;
      if (typeof row.sessionId === 'string' && this.sessionId && row.sessionId !== this.sessionId) return null;
      const data = object(row.data) || {};
      switch (row.type) {
        case 'turn/start':
          this.begin(row.sessionId || this.sessionId);
          return this.add({ kind: 'turn', title: '开始新一轮调查', detail: '等待模型调用工具或作答' });
        case 'tool/call': {
          const name = clip(String(data.name || '工具'), 120);
          const spec = toolSpec(name, this.tools);
          const callId = clip(String(data.callId || ''), 200);
          const entry = this.add({ kind: 'tool', status: 'running', title: spec ? spec.label : name,
            toolName: name, toolGroup: spec ? spec.group : 'other', callId,
            detail: safeArguments(name, data.arguments, { tools: this.tools }) });
          if (callId) this.calls.set(callId, entry);
          return entry;
        }
        case 'tool/result': {
          const message = object(data.message);
          const callId = clip(String((message && message.toolCallId) || data.callId || ''), 200);
          const entry = callId ? this.calls.get(callId) : null;
          const name = entry ? entry.toolName : clip(String(data.name || ''), 120);
          const summary = summarizeToolResult(name, data, { tools: this.tools });
          const status = toolFailed(data, name, { tools: this.tools }) ? 'error' : 'done';
          if (entry) {
            this.calls.delete(callId);
            return this.update(entry, { status, detail: entry.detail ? `${entry.detail} → ${summary}` : summary });
          }
          return this.add({ kind: 'tool', status, title: name || '工具结果', toolName: name, toolGroup: 'other', detail: summary });
        }
        case 'approval/request': {
          const tool = clip(String((row.params && row.params.toolName) || '工具'), 120);
          return this.add({ kind: 'approval', status: 'pending', requestId: row.requestId,
            title: `等待你确认 · ${tool}`,
            detail: clip(String((row.params && row.params.reason) || '需要一次明确授权'), 200) });
        }
        case 'approval/timeout':
        case 'approval/channel-error': {
          const timeout = row.type === 'approval/timeout';
          const pending = [...this.entries].reverse().find(entry => entry.kind === 'approval' && entry.status === 'pending' &&
            (row.requestId === undefined || entry.requestId === row.requestId));
          if (pending) return this.update(pending, { status: timeout ? 'expired' : 'error',
            title: timeout ? '授权已超时' : '审批通道不可用', detail: timeout ? '未自动允许，操作不会继续。' : '未自动允许，操作不会继续。' });
          return this.add({ kind: 'approval', status: timeout ? 'expired' : 'error',
            title: timeout ? '授权已超时' : '审批通道不可用', detail: '未自动允许，操作不会继续。' });
        }
        case 'turn/end': {
          const reason = clip(String((data.reason && data.reason.kind) || data.reason || 'unknown'), 60);
          return this.add({ kind: 'turn', status: reason === 'completed' ? 'done' : 'notice',
            title: reason === 'completed' ? '本轮完成' : '本轮未正常完成', detail: `结束状态：${reason}` });
        }
        case 'bridge/exit':
        case 'bridge/transport-exit':
          return this.add({ kind: 'system', status: 'error', title: '内核连接中断', detail: '可重新连接后继续；未完成的审批已作废。' });
        case 'task-service/exited':
          return this.add({ kind: 'system', status: 'error', title: '任务服务已退出', detail: '调查工具暂不可用，请重启工作台。' });
        case 'browser-view-closed':
          return this.add({ kind: 'system', title: '调查窗口已关闭', detail: '页面代理随之关闭。' });
        default:
          return null;
      }
    }

    list(filter = 'all') {
      if (filter === 'all') return this.entries.slice();
      if (filter === 'tool') return this.entries.filter(row => row.kind === 'tool');
      if (filter === 'approval') return this.entries.filter(row => row.kind === 'approval');
      if (filter === 'system') return this.entries.filter(row => row.kind === 'system' || row.status === 'error' || row.status === 'notice');
      return this.entries.slice();
    }

    counts() {
      return this.entries.reduce((acc, row) => {
        acc.total += 1;
        if (row.kind === 'tool') acc.tools += 1;
        if (row.kind === 'approval') acc.approvals += 1;
        if (row.status === 'error') acc.errors += 1;
        return acc;
      }, { total: 0, tools: 0, approvals: 0, errors: 0 });
    }
  }

  function formatToolDetailBody(name, data, argsText = '') {
    const parts = [];
    if (argsText && String(argsText).trim()) {
      parts.push(`> 参数: ${String(argsText).trim()}`);
    }
    const obj = resultObject(data);
    if (obj) {
      try {
        const pretty = JSON.stringify(obj, null, 2);
        parts.push(pretty.length > 6000 ? `${pretty.slice(0, 6000)}\n... [已截断，共 ${pretty.length} 字符]` : pretty);
      } catch {
        const raw = resultText(data);
        if (raw) parts.push(raw.slice(0, 6000));
      }
    } else {
      const raw = resultText(data);
      if (raw && raw.trim()) {
        parts.push(raw.length > 6000 ? `${raw.slice(0, 6000)}\n... [已截断]` : raw.trim());
      }
    }
    return parts.join('\n\n');
  }

  return { DEFAULT_LIMITS, parseArguments, safeArguments, summarizeToolResult, formatToolDetailBody, toolFailed, resultText, resultObject, formatClock, TraceStore };
});
