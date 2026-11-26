'use strict';
// View-model for the 登录态 (session) panel.
//
// Pure functions only: no DOM, no IPC, no network.  That keeps the copy — which
// is the part that decides whether a user understands what an import does —
// unit-testable, and keeps renderer.js to a thin assembly step.
//
// The three facts this panel must never blur:
//   1. an imported session changes what the browser can *observe*, not what the
//      investigation may *do* (a real site stays passive read-only);
//   2. a session cookie is not evidence of a vulnerability;
//   3. reading a credential store requires explicit consent, and the app never
//      shows or stores a cookie value.
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.BBASessionImportPanel = api;
})(globalThis, function () {

const MODES = Object.freeze([
  Object.freeze({
    value: 'in_app_login',
    label: '在任务内登录（推荐）',
    hint: '在右侧隔离 Chromium 里自己登录。应用不读取任何凭据，会话只存在于该任务的分区。',
    needsConsent: false,
    needsProfile: false,
  }),
  Object.freeze({
    value: 'browser_profile',
    label: '导入本机浏览器已登录状态',
    hint: '从本机 Chrome / Edge 读取，且只保留该任务 origin 的 cookie；其它域的 cookie 会被丢弃。',
    needsConsent: true,
    needsProfile: true,
    needsJar: false,
  }),
  Object.freeze({
    value: 'cookie_jar',
    label: '粘贴 cookie 列表',
    hint: '手动粘贴该 origin 的 cookie（Cookie 请求头或 JSON 数组均可）。同样只保留匹配 origin 的条目。',
    needsConsent: true,
    needsProfile: false,
    needsJar: true,
  }),
]);

//: Mirrors the intake cap.  Checked here so an over-long paste is refused before
//: it is ever sent, with a message naming the limit.
const MAX_COOKIES = 200;

const BOUNDARY = '登录态只改变「能看到什么」，不改变「能做什么」：真实网站仍是只读被动观测，主动探测仍绑定本地一次性靶场。会话 cookie 本身不是漏洞证据。';

//: Copy for the "the app logs in for you" button.  This exists because the mainline
//: ("log in, then let the model use the session") otherwise always needs a human at
//: the keyboard, and for a disposable local lab that human step is avoidable.
const SIMULATED_LOGIN = Object.freeze({
  label: '在任务内模拟登录（本地靶场）',
  hint: '用操作员预置的本地靶场账号，在右侧隔离 Chromium 里自动填表并提交。只对回环靶场（127.0.0.1 / localhost）可用；真实站点请自己登录或导入浏览器配置。',
  boundary: '模拟登录只是让任务浏览器拿到会话：账号是操作员为本地靶场预置的、不是秘密，值不落库、不进报告、不进模型上下文；会话本身仍不是漏洞证据。',
});

//: Loopback hosts the simulated login is allowed to touch.  Kept in the view-model
//: too so the button can explain itself before any IPC happens.
const SIMULATED_LOGIN_HOSTS = Object.freeze(['127.0.0.1', 'localhost', '[::1]', '::1']);

const AUTH_STATE_LABELS = Object.freeze({
  observed: '已观测到该 origin 的会话 cookie',
  not_observed: '未观测到该 origin 的会话 cookie',
  unknown: '会话状态未知',
});

const ROLE_LABELS = Object.freeze({
  anonymous: '匿名',
  authenticated: '已登录',
  privileged: '可能具备较高权限',
  unknown: '未知',
});

const BUCKET_LABELS = Object.freeze({
  zero: '0 个',
  one: '1 个',
  few: '少量（≤10）',
  many: '较多（>10）',
  absent: '不存在',
  tiny: '很小',
  small: '较小',
  large: '较大',
});

const UNAVAILABLE_LABELS = Object.freeze({
  internal_profile: 'Chromium 内部配置，不可导入',
  cookies_db_missing: '该配置没有 cookie 数据库',
  dpapi_master_key_missing: '该配置缺少 DPAPI 主密钥，无法解密',
});

//: Stable intake/API codes → one sentence a user can act on.  Anything not
//: listed is shown as-is rather than replaced by a vague "出错了".
const ERROR_LABELS = Object.freeze({
  consent_required: '需要先勾选确认，才会读取本机浏览器的登录态。',
  invalid_profile_handle: '浏览器配置标识无效；请重新扫描后再选。',
  unknown_profile_handle: '所选浏览器配置已变化；请重新扫描后再选。',
  unsupported_browser_family: '不支持该浏览器。',
  unsupported_profile_label: '该配置标签不被支持。',
  internal_profile_not_importable: 'Chromium 内部配置不可导入。',
  cookies_db_missing: '该配置没有 cookie 数据库，无法导入。',
  cookies_db_locked_by_browser: '浏览器正在运行并锁定了 cookie 库。请先完全退出该浏览器后重试，或改用「在任务内登录」。',
  cookies_db_unreadable: 'cookie 数据库当前无法读取（可能被浏览器占用）；请关闭浏览器后重试。',
  cookies_schema_unexpected: 'cookie 数据库结构不兼容；没有读取任何 cookie。',
  local_state_missing: '该配置缺少 Local State，取不到解密主密钥。',
  local_state_unreadable: 'Local State 无法解析。',
  local_state_key_not_dpapi: 'Local State 的主密钥不是 DPAPI 形式；没有读取任何 cookie。',
  key_decrypt_failed: '主密钥解密失败（DPAPI 拒绝）；没有读取任何 cookie。',
  cookie_decrypt_failed: '部分 cookie 解密失败；其余 cookie 未受影响。',
  app_bound_encryption_unsupported: '该浏览器使用新版 app-bound 加密，当前无法解密；没有读取任何 cookie。',
  no_cookie_applies_to_origin: '该浏览器配置里没有这个任务 origin 的 cookie；任务仍是未登录状态。',
  cookies_missing: '没有提供 cookie 列表。',
  cookie_count_over_limit: 'cookie 数量超过上限。',
  source_only_task_has_no_session: '仅源码任务没有 Chromium 会话可导入。',
  website_origin_required: '该任务没有网站 origin，无法导入登录态。',
  session_import_failed: '导入失败；没有写入任何 cookie。',
  task_api_offline: '任务 API 未连接；请先启动本机任务服务。',
  task_api_timeout: '任务 API 响应超时；未写入任何 cookie。',
  simulated_login_loopback_origin_only: '模拟登录只用于本地回环靶场（127.0.0.1 / localhost）；真实站点请在任务浏览器里自己登录，或导入浏览器配置。',
  simulated_login_requires_active_task: '任务已暂停；模拟登录需要活动的任务浏览器。',
  simulated_login_requires_unstarted_task: '模拟登录只允许在尚未启动检测的任务上进行。',
  simulated_login_requires_idle_browser: '浏览器正在执行其它动作；请等它结束再模拟登录。',
  simulated_login_credentials_incomplete: '模拟登录凭据配置不完整（需要同时给账号与密码）；没有提交任何表单。',
  simulated_login_credentials_too_long: '模拟登录凭据超长；没有提交任何表单。',
  loopback_task_required: '只能读取当前已绑定任务的登录态；请先绑定该任务的 Chromium。',
  no_login_form: '页面里没有可提交的登录表单（需要同时有密码框与账号框）；没有建立会话。',
  username_not_settable: '无法写入账号框；没有提交表单。',
  password_not_settable: '无法写入密码框；没有提交表单。',
  submit_failed: '提交登录表单失败；没有建立会话。',
  not_submitted: '登录表单未提交；没有建立会话。',
});

/** Describe a failure as `{code, text}` without inventing a cause. */
function describeImportError(value) {
  const raw = value && typeof value === 'object' && typeof value.message === 'string'
    ? value.message
    : typeof value === 'string' ? value : '';
  const code = value && typeof value === 'object' && typeof value.code === 'string'
    ? value.code
    : null;
  if (code && ERROR_LABELS[code]) return { code, text: ERROR_LABELS[code] };
  // The task client folds the HTTP detail code into the message text.  Only a
  // word that maps to a known code is treated as one; anything else stays raw
  // rather than inventing a code out of the last word of the message.
  const embedded = raw.match(/([a-z][a-z0-9_]{3,95})$/);
  const embeddedCode = embedded && ERROR_LABELS[embedded[1]] ? embedded[1] : null;
  if (embeddedCode) return { code: embeddedCode, text: ERROR_LABELS[embeddedCode] };
  return { code: code || null, text: raw || '导入失败；没有写入任何 cookie。' };
}

function initialSessionState() {
  return {
    mode: 'in_app_login',
    consent: false,
    selectedHandle: null,
    //: Raw paste buffer for ``cookie_jar``.  Never leaves the renderer except as
    //: the parsed cookie list, and is deliberately cleared after a successful
    //: import so cookie values do not linger in the DOM.
    jarText: '',
    profiles: { status: 'idle', rows: [], familyAbsent: [], error: null },
    result: null,
    error: null,
    busy: false,
    //: Outcome of the "log in for me" button.  Kept separate from `result`
    //: because that one is about an *import*, and the two mean different things.
    simulated: null,
  };
}

/**
 * Parse a pasted cookie list into intake-shaped entries.
 *
 * Two forms are accepted because that is what people actually have to hand:
 *
 *   - a DevTools ``Cookie`` request header: ``sid=abc; theme=dark``
 *   - a JSON array of ``{name, value, domain?, path?, secure?, httpOnly?}``
 *
 * Only shape is judged here.  Domain scoping and everything security-relevant
 * stay on the server, which re-validates the same list.  Error text never
 * repeats a value, so a bad paste cannot leak a credential into the UI.
 */
function parseCookieJar(text) {
  const raw = typeof text === 'string' ? text.trim() : '';
  if (!raw) return { ok: false, cookies: [], error: '请粘贴该 origin 的 cookie 列表。' };

  let entries = null;
  if (raw.startsWith('[') || raw.startsWith('{')) {
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (error) {
      return { ok: false, cookies: [], error: 'JSON 解析失败；请检查括号与引号。' };
    }
    if (Array.isArray(parsed)) entries = parsed;
    else if (parsed && typeof parsed === 'object'
             && Array.isArray(parsed.cookies)) entries = parsed.cookies;
    else return { ok: false, cookies: [], error: 'JSON 需要一个 cookie 数组（或含 cookies 数组的对象）。' };
  } else {
    entries = [];
    for (const part of raw.split(';')) {
      const piece = part.trim();
      if (!piece) continue;
      const at = piece.indexOf('=');
      if (at <= 0) {
        // Name without '=' is ambiguous, not an empty value.
        return { ok: false, cookies: [],
                 error: `Cookie 头里有无法识别的片段（第 ${entries.length + 1} 段缺少「=」）。` };
      }
      entries.push({ name: piece.slice(0, at).trim(), value: piece.slice(at + 1) });
    }
  }

  if (!entries.length)
    return { ok: false, cookies: [], error: '没有解析到任何 cookie 条目。' };
  if (entries.length > MAX_COOKIES)
    return { ok: false, cookies: [],
             error: `cookie 条目 ${entries.length} 个，超过上限 ${MAX_COOKIES} 个。` };

  const cookies = [];
  for (let index = 0; index < entries.length; index += 1) {
    const entry = entries[index];
    if (!entry || typeof entry !== 'object' || Array.isArray(entry))
      return { ok: false, cookies: [], error: `第 ${index + 1} 个条目不是对象。` };
    const name = typeof entry.name === 'string' ? entry.name.trim() : '';
    if (!name || name.length > 256)
      return { ok: false, cookies: [], error: `第 ${index + 1} 个条目缺少有效 name。` };
    if (typeof entry.value !== 'string' || entry.value.length > 8192)
      return { ok: false, cookies: [], error: `第 ${index + 1} 个条目的 value 必须是字符串。` };
    const cookie = { name, value: entry.value };
    for (const key of ['domain', 'path']) {
      if (typeof entry[key] === 'string' && entry[key]) cookie[key] = entry[key];
    }
    if (typeof entry.secure === 'boolean') cookie.secure = entry.secure;
    if (typeof entry.httpOnly === 'boolean') cookie.httpOnly = entry.httpOnly;
    else if (typeof entry.http_only === 'boolean') cookie.httpOnly = entry.http_only;
    cookies.push(cookie);
  }
  return { ok: true, cookies, error: null };
}

function modeSpec(mode) {
  return MODES.find((row) => row.value === mode) || MODES[0];
}

function bucketLabel(value) {
  if (typeof value !== 'string' || !value) return '未知';
  return BUCKET_LABELS[value] || value;
}

function profileRowLabel(row) {
  if (!row || typeof row !== 'object') return '未命名配置';
  const family = typeof row.family_label === 'string' && row.family_label
    ? row.family_label : String(row.family || '浏览器');
  const label = typeof row.label === 'string' && row.label ? row.label : 'Default';
  const tail = row.importable === true
    ? `${bucketLabel(row.cookies_size_bucket)} cookie 库 · ${row.cookies_last_write === 'today' ? '今天有写入' : '较早写入'}`
    : (UNAVAILABLE_LABELS[row.unavailable_reason] || '不可导入');
  return `${family} · ${label} — ${tail}`;
}

/** Why "导入" is disabled right now, or null when it is allowed. */
function importBlockReason(state) {
  if (!state || typeof state !== 'object') return '状态不可用';
  if (state.busy === true) return '正在处理…';
  const spec = modeSpec(state.mode);
  if (spec.needsProfile) {
    const profiles = state.profiles || {};
    if (profiles.status === 'idle') return '请先扫描本机浏览器配置';
    if (profiles.status === 'loading') return '正在扫描本机浏览器配置…';
    if (profiles.status === 'error') return '扫描失败；可重试';
    const rows = Array.isArray(profiles.rows) ? profiles.rows : [];
    const importable = rows.filter((row) => row && row.importable === true);
    if (!importable.length) return '没有可导入的浏览器配置（需要 cookie 库与 DPAPI 主密钥）';
    if (!state.selectedHandle) return '请选择一个浏览器配置';
    if (!importable.some((row) => row.handle === state.selectedHandle))
      return '所选配置不可导入，请重新选择';
  }
  if (spec.needsJar) {
    const parsed = parseCookieJar(state.jarText);
    if (!parsed.ok) return parsed.error;
  }
  if (spec.needsConsent && state.consent !== true)
    return '导入登录态需要你勾选确认（只读取该任务 origin 的 cookie）';
  return null;
}

/** The one-line "what happened" summary after an import. */
function resultLines(result) {
  if (!result || typeof result !== 'object') return [];
  const lines = [];
  const mode = typeof result.mode === 'string' ? result.mode : '';
  const modeLabel = modeSpec(mode).label;

  if (mode === 'in_app_login') {
    lines.push(`已选择「${modeLabel}」：应用没有读取任何凭据。请在右侧 Chromium 里完成登录，之后页面观测会带上该会话。`);
    return lines;
  }

  const installed = Number.isSafeInteger(result.installed_cookie_count)
    ? result.installed_cookie_count : null;
  const verified = Number.isSafeInteger(result.verified_cookie_count)
    ? result.verified_cookie_count : null;
  if (installed !== null) {
    lines.push(`已向本任务的隔离分区写入 ${installed} 个 cookie` +
      (verified === null ? '' : `，回读校验到 ${verified} 个`));
  }
  if (installed === 0) {
    lines.push('没有 cookie 被写入；该任务仍为未登录状态。');
  } else if (installed !== null && verified !== null && verified < installed) {
    lines.push('回读数量少于写入数量，说明部分 cookie 被 Chromium 拒绝（常见于域/路径不匹配）；请以回读数量为准。');
  }

  const auth = result.auth && typeof result.auth === 'object' ? result.auth : null;
  if (auth) {
    lines.push(`会话判定：${AUTH_STATE_LABELS[auth.auth_state] || '状态未知'}` +
      `；角色分类：${ROLE_LABELS[auth.session_role_class] || '未知'}` +
      `；cookie 数量：${bucketLabel(auth.cookie_count_bucket)}`);
    if (auth.session_role_class === 'privileged')
      lines.push('角色分类只是 cookie 命名的启发式猜测，不证明权限，也不代表已获得任何授权。');
  }
  return lines;
}

/**
 * Whether the "simulate the login for me" button can run right now.
 *
 * Deliberately refuses anything it cannot do honestly: no task, a source-only
 * task, a paused task, a non-loopback origin.  Refusing up front with a reason is
 * better than a button that fails after the click and blames the page.
 */
function simulatedLoginAvailability(input) {
  const state = input && typeof input === 'object' ? input : {};
  const laneMode = typeof state.laneMode === 'string' ? state.laneMode : '';
  const origin = typeof state.origin === 'string' ? state.origin : '';
  let hostname = '';
  if (origin) {
    try {
      hostname = new URL(origin).hostname;
    } catch {
      hostname = '';
    }
  }
  const loopback = SIMULATED_LOGIN_HOSTS.includes(hostname);
  const base = {
    label: SIMULATED_LOGIN.label,
    hint: SIMULATED_LOGIN.hint,
    boundary: SIMULATED_LOGIN.boundary,
    loopbackOrigin: loopback,
  };
  if (!state.hasTask) return { ...base, visible: true, enabled: false, reason: '请先新建或绑定一个网页任务' };
  if (laneMode === 'source_only') return { ...base, visible: false, enabled: false, reason: '仅源码任务没有 Chromium 会话可登录' };
  if (!loopback) {
    return { ...base, visible: true, enabled: false,
      reason: '模拟登录只用于本地回环靶场（127.0.0.1 / localhost）；真实站点请在任务浏览器里自己登录，或导入浏览器配置' };
  }
  if (state.paused === true) return { ...base, visible: true, enabled: false, reason: '任务已暂停；模拟登录需要活动的任务浏览器' };
  if (state.busy === true) return { ...base, visible: true, enabled: false, reason: '正在处理…' };
  return { ...base, visible: true, enabled: true, reason: null };
}

/**
 * What the simulated-login result means, in one honest line each.
 *
 * `login_landed` is only claimed when the partition gained a cookie that was not
 * there before — a submitted form proves a request, not a session.
 */
function simulatedLoginResultLines(result) {
  if (!result || typeof result !== 'object') return [];
  const lines = [];
  if (result.submitted !== true) {
    const reason = ERROR_LABELS[String(result.submit_reason || '')] || '页面里没有可提交的登录表单';
    lines.push(`未提交登录表单：${reason}`);
    lines.push('该任务仍未登录；可以自己在右侧浏览器里登录，或改用导入浏览器配置。');
    return lines;
  }
  const before = Number.isSafeInteger(result.cookies_before) ? result.cookies_before : null;
  const after = Number.isSafeInteger(result.cookies_after) ? result.cookies_after : null;
  const nav = String(result.navigation || '');
  const navText = nav === 'load' ? '同源页面已加载完成'
    : nav === 'failed' ? '同源导航失败'
    : nav === 'timeout' ? '提交后 15 秒内没有等到同源导航完成'
    : '导航结果未知';
  lines.push(`已提交本地靶场登录表单（${navText}）` +
    (before === null || after === null ? '' : `；该 origin 的 cookie 由 ${before} 个变为 ${after} 个`));
  const landed = result.login_landed === true;
  lines.push(landed
    ? '会话已建立：cookie 是 Chromium 自己的请求/响应周期产生的，不是应用写进去的。'
    : '没有观测到新增会话 cookie：可能账号/密码不匹配，或该表单并不是登录入口；任务仍为未登录状态。');
  const imported = Number.isSafeInteger(result.imported_cookie_count) ? result.imported_cookie_count : null;
  if (imported !== null && imported === 0) lines.push('任务记录里仍为未登录。');
  else if (imported !== null) {
    lines.push(`任务记录：该 origin ${imported} 个 cookie；判定 ` +
      `${AUTH_STATE_LABELS[result.auth_state] || '状态未知'}；角色分类 ` +
      `${ROLE_LABELS[result.session_role_class] || '未知'}。`);
  }
  lines.push(SIMULATED_LOGIN.boundary);
  return lines;
}

/** Everything the panel should render, as plain data. */function sessionPanelModel(state) {
  const current = state && typeof state === 'object' ? state : initialSessionState();
  const spec = modeSpec(current.mode);
  const profiles = current.profiles || {};
  const rows = Array.isArray(profiles.rows) ? profiles.rows : [];
  const block = importBlockReason(current);
  const jar = spec.needsJar === true
    ? parseCookieJar(current.jarText)
    : { ok: false, cookies: [], error: null };

  return {
    modes: MODES.map((row) => ({
      value: row.value,
      label: row.label,
      hint: row.hint,
      selected: row.value === spec.value,
      needsConsent: row.needsConsent,
      needsProfile: row.needsProfile,
    })),
    modeHint: spec.hint,
    needsProfile: spec.needsProfile,
    needsConsent: spec.needsConsent,
    needsJar: spec.needsJar === true,
    //: Reported as a count only.  The parsed cookie values stay out of the view
    //: model so nothing downstream can render or log them.
    jarCount: jar.ok ? jar.cookies.length : 0,
    jarError: jar.error,
    profileStatus: typeof profiles.status === 'string' ? profiles.status : 'idle',
    profiles: rows.map((row) => ({
      handle: String(row.handle || ''),
      label: profileRowLabel(row),
      importable: row.importable === true,
      selected: row.handle === current.selectedHandle,
    })),
    importableCount: rows.filter((row) => row && row.importable === true).length,
    familyAbsent: Array.isArray(profiles.familyAbsent) ? profiles.familyAbsent.slice(0, 8) : [],
    canImport: block === null,
    blockReason: block,
    consent: current.consent === true,
    resultLines: resultLines(current.result),
    hasResult: Boolean(current.result),
    error: typeof current.error === 'string' && current.error ? current.error : null,
    profileError: typeof profiles.error === 'string' && profiles.error ? profiles.error : null,
    busy: current.busy === true,
    boundary: BOUNDARY,
    pathDisclosed: false,
    simulatedLines: simulatedLoginResultLines(current.simulated),
    hasSimulated: Boolean(current.simulated),
  };
}

return {
  MODES,
  BOUNDARY,
  AUTH_STATE_LABELS,
  ROLE_LABELS,
  BUCKET_LABELS,
  UNAVAILABLE_LABELS,
  initialSessionState,
  modeSpec,
  bucketLabel,
  profileRowLabel,
  parseCookieJar,
  importBlockReason,
  simulatedLoginAvailability,
  simulatedLoginResultLines,
  SIMULATED_LOGIN,
  SIMULATED_LOGIN_HOSTS,
  resultLines,
  sessionPanelModel,
  ERROR_LABELS,
  describeImportError,
};

});
