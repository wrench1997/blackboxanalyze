'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const {
  BOUNDARY,
  initialSessionState,
  importBlockReason,
  parseCookieJar,
  resultLines,
  sessionPanelModel,
  modeSpec,
  describeImportError,
  simulatedLoginAvailability,
  simulatedLoginResultLines,
  SIMULATED_LOGIN,
} = require('./session-import-panel.js');

function readyProfiles(rows) {
  return { status: 'ready', rows, familyAbsent: [], error: null };
}

test('in-app login needs neither consent nor a profile', () => {
  const state = initialSessionState();
  assert.equal(state.mode, 'in_app_login');
  assert.equal(importBlockReason(state), null);
  assert.equal(modeSpec('in_app_login').needsConsent, false);
});

test('profile import is blocked until a scan, a selection and consent are all present', () => {
  const base = { mode: 'browser_profile', consent: false, selectedHandle: null,
    profiles: { status: 'idle', rows: [], familyAbsent: [], error: null } };

  assert.match(importBlockReason(base), /先扫描/);

  const scanned = { ...base,
    profiles: readyProfiles([{ handle: 'aaaaaaaaaaaaaaaa', importable: true }]) };
  assert.match(importBlockReason(scanned), /选择一个浏览器配置/);

  const selected = { ...scanned, selectedHandle: 'aaaaaaaaaaaaaaaa' };
  assert.match(importBlockReason(selected), /勾选确认/);

  const consented = { ...selected, consent: true };
  assert.equal(importBlockReason(consented), null);
});

test('a busy panel and an empty scan both explain themselves instead of failing silently', () => {
  assert.match(importBlockReason({ ...initialSessionState(), busy: true }), /正在处理/);
  const none = {
    mode: 'browser_profile', consent: true, selectedHandle: 'aaaaaaaaaaaaaaaa',
    profiles: readyProfiles([{ handle: 'aaaaaaaaaaaaaaaa', importable: false,
      unavailable_reason: 'cookies_db_missing' }]),
  };
  assert.match(importBlockReason(none), /没有可导入的浏览器配置/);
});

test('selecting an unimportable profile is refused even if the handle matches', () => {
  const state = {
    mode: 'browser_profile', consent: true, selectedHandle: 'bbbbbbbbbbbbbbbb',
    profiles: readyProfiles([
      { handle: 'aaaaaaaaaaaaaaaa', importable: true },
      { handle: 'bbbbbbbbbbbbbbbb', importable: false, unavailable_reason: 'internal_profile' },
    ]),
  };
  assert.match(importBlockReason(state), /所选配置不可导入/);
});

test('internal profiles are labelled with a reason rather than silently hidden or offered', () => {
  const model = sessionPanelModel({
    mode: 'browser_profile', consent: false, selectedHandle: null,
    profiles: readyProfiles([
      { handle: 'aaaaaaaaaaaaaaaa', importable: true, family_label: 'Google Chrome',
        label: 'Default', cookies_size_bucket: 'small', cookies_last_write: 'today' },
      { handle: 'bbbbbbbbbbbbbbbb', importable: false, family_label: 'Google Chrome',
        label: 'System Profile', unavailable_reason: 'internal_profile' },
    ]),
  });
  assert.equal(model.importableCount, 1);
  assert.match(model.profiles[0].label, /可以导入|cookie 库/);
  assert.match(model.profiles[1].label, /内部配置/);
});

test('in-app login result never claims a cookie was imported', () => {
  const lines = resultLines({ mode: 'in_app_login',
    auth: { auth_state: 'not_observed', session_role_class: 'anonymous',
      cookie_count_bucket: 'zero' } });
  assert.match(lines[0], /没有读取任何凭据/);
  assert.ok(!lines.join(' ').includes('写入'), 'must not claim an install');
});

test('an imported session reports installed and verified counts honestly', () => {
  const lines = resultLines({
    mode: 'browser_profile', installed_cookie_count: 3, verified_cookie_count: 3,
    auth: { auth_state: 'observed', session_role_class: 'authenticated',
      cookie_count_bucket: 'few' },
  });
  assert.match(lines.join(' '), /写入 3 个 cookie/);
  assert.match(lines.join(' '), /回读校验到 3 个/);
  assert.match(lines.join(' '), /已登录/);
  assert.ok(!lines.join(' ').includes('漏洞已确认'));
});

test('a partial install is reported rather than rounded up', () => {
  const lines = resultLines({ mode: 'browser_profile',
    installed_cookie_count: 4, verified_cookie_count: 2,
    auth: { auth_state: 'observed', session_role_class: 'authenticated',
      cookie_count_bucket: 'few' } });
  assert.match(lines.join(' '), /少于写入数量/);
  assert.match(lines.join(' '), /以回读数量为准/);
});

test('a privileged name heuristic is called out as a guess, not a grant', () => {
  const lines = resultLines({ mode: 'browser_profile',
    installed_cookie_count: 1, verified_cookie_count: 1,
    auth: { auth_state: 'observed', session_role_class: 'privileged',
      cookie_count_bucket: 'one' } });
  assert.match(lines.join(' '), /不证明权限/);
});

test('the panel always carries the claim boundary and never a path', () => {
  const model = sessionPanelModel(initialSessionState());
  assert.equal(model.boundary, BOUNDARY);
  assert.match(model.boundary, /不是漏洞证据/);
  assert.match(model.boundary, /只读被动观测/);
  assert.equal(model.pathDisclosed, false);
  assert.ok(!JSON.stringify(model).toLowerCase().includes('appdata'));
});

test('an error string reaches the panel verbatim and does not invent success', () => {
  const model = sessionPanelModel({ ...initialSessionState(), error: 'consent_required' });
  assert.equal(model.error, 'consent_required');
  assert.equal(model.hasResult, false);
  assert.deepEqual(model.resultLines, []);
});

test('known refusal codes get an actionable sentence', () => {
  assert.match(describeImportError({ code: 'consent_required' }).text, /勾选确认/);
  assert.match(describeImportError({ code: 'app_bound_encryption_unsupported' }).text,
    /没有读取任何 cookie/);
  assert.match(describeImportError({ code: 'no_cookie_applies_to_origin' }).text,
    /仍是未登录状态/);
});

test('a locked cookie database tells the user what to do, not just that it failed', () => {
  // This is the common real case: the browser the user just logged into is still
  // running and holds the DB open. "unreadable" would send them hunting for a
  // permissions problem that does not exist.
  const described = describeImportError({ code: 'cookies_db_locked_by_browser' });
  assert.match(described.text, /退出该浏览器/);
  assert.match(described.text, /在任务内登录/);
  assert.notEqual(described.text, describeImportError({ code: 'cookies_db_unreadable' }).text);
});

test('a code folded into the message text is still recognised', () => {
  const described = describeImportError('任务服务 HTTP 400：unknown_profile_handle');
  assert.equal(described.code, 'unknown_profile_handle');
  assert.match(described.text, /重新扫描/);
});

test('an unrecognised failure is passed through instead of being invented into a code', () => {
  const described = describeImportError('weird thing');
  assert.equal(described.code, null);
  assert.equal(described.text, 'weird thing');

  const empty = describeImportError(null);
  assert.equal(empty.code, null);
  assert.match(empty.text, /没有写入任何 cookie/);
});

// ---------------------------------------------------------------------------
// cookie_jar paste mode
// ---------------------------------------------------------------------------

test('the pasted-jar mode is the third option and needs consent but no profile scan', () => {
  const modes = sessionPanelModel(initialSessionState()).modes;
  assert.deepEqual(modes.map((row) => row.value),
    ['in_app_login', 'browser_profile', 'cookie_jar']);
  const jar = modes.find((row) => row.value === 'cookie_jar');
  assert.equal(jar.needsConsent, true);
  assert.equal(jar.needsProfile, false);
  assert.equal(modeSpec('cookie_jar').needsJar, true);
});

test('a DevTools Cookie header is parsed into entries', () => {
  const parsed = parseCookieJar('sid=abc123; theme=dark; empty=');
  assert.equal(parsed.ok, true);
  assert.deepEqual(parsed.cookies, [
    { name: 'sid', value: 'abc123' },
    { name: 'theme', value: 'dark' },
    { name: 'empty', value: '' },
  ]);
});

test('a JSON array is parsed and keeps the optional attributes it was given', () => {
  const parsed = parseCookieJar(JSON.stringify([
    { name: 'sid', value: 'abc', domain: '127.0.0.1', path: '/app',
      secure: true, httpOnly: true },
    { name: 'q', value: 'v' },
  ]));
  assert.equal(parsed.ok, true);
  assert.equal(parsed.cookies.length, 2);
  assert.deepEqual(parsed.cookies[0],
    { name: 'sid', value: 'abc', domain: '127.0.0.1', path: '/app',
      secure: true, httpOnly: true });
  // absent optionals are omitted rather than defaulted here: scoping is the
  // server's decision, and inventing a domain client-side could mislabel it.
  assert.deepEqual(parsed.cookies[1], { name: 'q', value: 'v' });
});

test('a JSON object wrapping a cookies array is accepted', () => {
  const parsed = parseCookieJar('{"cookies":[{"name":"sid","value":"v"}]}');
  assert.equal(parsed.ok, true);
  assert.equal(parsed.cookies.length, 1);
});

test('bad pastes are refused with a specific reason and never echo a value', () => {
  const cases = [
    ['', /请粘贴/],
    ['   ', /请粘贴/],
    ['[{"name":', /JSON 解析失败/],
    ['[1,2]', /不是对象/],
    ['sid=ok; broken', /缺少「=/],
    ['[{"value":"only-value"}]', /缺少有效 name/],
    ['[{"name":"sid","value":42}]', /value 必须是字符串/],
    ['[{"name":"' + 'x'.repeat(300) + '","value":"v"}]', /缺少有效 name/],
  ];
  for (const [text, pattern] of cases) {
    const parsed = parseCookieJar(text);
    assert.equal(parsed.ok, false, `expected refusal for ${JSON.stringify(text)}`);
    assert.match(parsed.error, pattern);
  }

  // A refused parse must not repeat the credential it was given.
  const secret = parseCookieJar('[{"name":"sid","value":"SUPERSECRET"}');
  assert.equal(secret.ok, false);
  assert.doesNotMatch(secret.error, /SUPERSECRET/);
});

test('the paste is capped before it is ever sent', () => {
  const many = Array.from({ length: 201 }, (_, index) => `c${index}=v`).join('; ');
  const parsed = parseCookieJar(many);
  assert.equal(parsed.ok, false);
  assert.match(parsed.error, /201 个.*上限 200 个/);

  const atLimit = Array.from({ length: 200 }, (_, index) => `c${index}=v`).join('; ');
  assert.equal(parseCookieJar(atLimit).ok, true);
});

test('the import button stays disabled until a paste parses and consent is given', () => {
  const base = { mode: 'cookie_jar', consent: false, jarText: '' };

  assert.match(importBlockReason(base), /请粘贴/);

  assert.match(importBlockReason({ ...base, jarText: 'sid=abc' }), /勾选确认/);

  assert.equal(importBlockReason({ ...base, jarText: 'sid=abc', consent: true }), null);

  // an unparseable paste outranks the consent prompt: fixing the paste is the
  // action that matters, and consent alone cannot make the request valid.
  assert.match(importBlockReason({ ...base, jarText: 'broken', consent: true }), /缺少「=/);
});

test('the panel reports a parsed count, never a parsed value', () => {
  const view = sessionPanelModel({ mode: 'cookie_jar', consent: true,
    jarText: 'sid=SUPERSECRET; theme=dark' });
  assert.equal(view.needsJar, true);
  assert.equal(view.jarCount, 2);
  assert.equal(view.jarError, null);
  const serialized = JSON.stringify(view);
  assert.doesNotMatch(serialized, /SUPERSECRET/);
  assert.doesNotMatch(serialized, /dark/);
});

test('a jar import reports what was installed and keeps its boundary', () => {
  const lines = resultLines({
    mode: 'cookie_jar', installed_cookie_count: 2, verified_cookie_count: 2,
    auth: { auth_state: 'observed', session_role_class: 'authenticated',
            cookie_count_bucket: 'few' },
  });
  assert.ok(lines.some((line) => /写入 2 个 cookie/.test(line)));
  assert.ok(lines.some((line) => /回读校验到 2 个/.test(line)));
  assert.ok(lines.some((line) => /会话判定/.test(line)));
});

test('simulated login is offered only for a bound loopback lab task', () => {
  const loopback = simulatedLoginAvailability({
    hasTask: true, laneMode: 'website_only', origin: 'http://127.0.0.1:19793',
  });
  assert.equal(loopback.visible, true);
  assert.equal(loopback.enabled, true);
  assert.equal(loopback.reason, null);
  assert.equal(loopback.loopbackOrigin, true);

  const localhost = simulatedLoginAvailability({
    hasTask: true, laneMode: 'joined', origin: 'http://localhost:8080',
  });
  assert.equal(localhost.enabled, true);

  const unbound = simulatedLoginAvailability({ hasTask: false });
  assert.equal(unbound.visible, true);
  assert.equal(unbound.enabled, false);
  assert.match(unbound.reason, /先新建或绑定/);

  const sourceOnly = simulatedLoginAvailability({
    hasTask: true, laneMode: 'source_only', origin: 'http://127.0.0.1:19793',
  });
  assert.equal(sourceOnly.visible, false);
  assert.equal(sourceOnly.enabled, false);

  const paused = simulatedLoginAvailability({
    hasTask: true, laneMode: 'website_only', origin: 'http://127.0.0.1:19793', paused: true,
  });
  assert.equal(paused.enabled, false);
  assert.match(paused.reason, /已暂停/);

  const busy = simulatedLoginAvailability({
    hasTask: true, laneMode: 'website_only', origin: 'http://127.0.0.1:19793', busy: true,
  });
  assert.equal(busy.enabled, false);
});

test('simulated login refuses a real site and says why', () => {
  for (const origin of ['https://example.com', 'http://10.0.0.5:8080', 'not-a-url', '']) {
    const row = simulatedLoginAvailability({ hasTask: true, laneMode: 'website_only', origin });
    assert.equal(row.enabled, false, origin);
    assert.match(row.reason, /只用于本地回环靶场/, origin);
    assert.equal(row.loopbackOrigin, false, origin);
  }
});

test('a simulated login that did not land is not reported as a session', () => {
  const notSubmitted = simulatedLoginResultLines({
    submitted: false, submit_reason: 'no_login_form',
  });
  assert.ok(notSubmitted.some((line) => /页面里没有可提交的登录表单/.test(line)), notSubmitted.join('|'));
  assert.ok(notSubmitted.some((line) => /仍未登录/.test(line)));

  const noCookie = simulatedLoginResultLines({
    submitted: true, navigation: 'load', cookies_before: 0, cookies_after: 0,
    login_landed: false, imported_cookie_count: 0,
  });
  assert.ok(noCookie.some((line) => /没有观测到新增会话 cookie/.test(line)), noCookie.join('|'));
  assert.ok(!noCookie.some((line) => /会话已建立/.test(line)));
  // The boundary must travel with every outcome, including a failure.
  assert.ok(noCookie.includes(SIMULATED_LOGIN.boundary));

  const landed = simulatedLoginResultLines({
    submitted: true, navigation: 'load', cookies_before: 0, cookies_after: 1,
    login_landed: true, imported_cookie_count: 1,
    auth_state: 'observed', session_role_class: 'authenticated',
  });
  assert.ok(landed.some((line) => /会话已建立/.test(line)));
  assert.ok(landed.some((line) => /cookie 由 0 个变为 1 个/.test(line)));
  assert.ok(landed.some((line) => /角色分类 已登录/.test(line)));

  const timedOut = simulatedLoginResultLines({
    submitted: true, navigation: 'timeout', cookies_before: 0, cookies_after: 1,
    login_landed: true, imported_cookie_count: 1,
    auth_state: 'observed', session_role_class: 'authenticated',
  });
  assert.ok(timedOut.some((line) => /15 秒内没有等到同源导航完成/.test(line)));
  // A slow page must not be reported as a failed login when the session exists.
  assert.ok(timedOut.some((line) => /会话已建立/.test(line)));
});

test('the simulated password never reaches the view model', () => {
  const secret = 'local-only-not-a-secret';
  const view = sessionPanelModel({
    ...initialSessionState(),
    mode: 'in_app_login',
    simulated: { submitted: true, navigation: 'load', cookies_before: 0, cookies_after: 1,
      login_landed: true, imported_cookie_count: 1, auth_state: 'observed',
      session_role_class: 'authenticated' },
  });
  assert.equal(view.hasSimulated, true);
  assert.doesNotMatch(JSON.stringify(view), new RegExp(secret));
  assert.doesNotMatch(JSON.stringify(view), /local-tester/);
});
