const { test } = require('node:test');
const assert = require('node:assert/strict');
const {
  targetURL,
  inScope,
  registrableDomain,
  isLoginProviderURL,
  sameSiteSubresource,
  sameSiteInteractiveRequest,
  shouldAllowBrowserRequest,
  shouldAllowPopupURL,
  sanitizeBrowserUserAgent,
} = require('./policy.cjs');

test('accepts authorized fixture URLs and keeps the exact origin', () => {
  assert.equal(targetURL('http://127.0.0.1:18761/candidate?q=x').pathname, '/candidate');
  assert.equal(targetURL('https://127.0.0.1:19793/secure').origin, 'https://127.0.0.1:19793');
  assert.equal(inScope('http://127.0.0.1:18761/a', 'http://127.0.0.1:18761'), true);
  assert.equal(inScope('https://127.0.0.1:19793/a', 'https://127.0.0.1:19793'), true);
  assert.equal(inScope('http://127.0.0.1:18762/a', 'http://127.0.0.1:18761'), false);
  assert.equal(inScope('https://app.example.test/a', 'https://app.example.test'), true);
  assert.equal(inScope('https://app.example.test.evil/a', 'https://app.example.test'), false);
});

// 2026-11-24: 外部域名现在默认放行（BBA_ALLOW_EXTERNAL_TARGETS 未设为 '0' 时）。
// 这条测试原来断言 `https://example.com` 会被拒绝；那个行为已经被有意改掉了，
// 所以断言反过来：外部域名应当被接受，而协议和凭据这类与授权无关的校验仍然生效。
test('accepts external http(s) targets by default', () => {
  assert.equal(targetURL('https://example.com').origin, 'https://example.com');
  assert.equal(targetURL('https://eu.36kr.com/en/p/1').hostname, 'eu.36kr.com');
  assert.equal(targetURL('http://127.0.0.1:8861/').origin, 'http://127.0.0.1:8861');
});

test('still rejects non-http(s) and credential-bearing URLs', () => {
  for (const u of ['file:///C:/Windows/win.ini', 'ftp://example.com/', 'http://u:p@127.0.0.1:18761/', 'http://u:p@example.com/'])
    assert.throws(() => targetURL(u));
});

// 旧行为保留在一个开关后面：设 BBA_ALLOW_EXTERNAL_TARGETS=0 就回到仅本机靶场。
// 这里用子进程验证，因为 policy.cjs 在 require 时读取环境变量。
test('BBA_ALLOW_EXTERNAL_TARGETS=0 restores the loopback-only rule', () => {
  const { execFileSync } = require('node:child_process');
  const script = `
    const { targetURL } = require(${JSON.stringify(require.resolve('./policy.cjs'))});
    const out = [];
    for (const u of ['https://example.com', 'http://127.0.0.1:8861/', 'http://127.0.0.1:18761/']) {
      try { targetURL(u); out.push('ok'); } catch { out.push('rejected'); }
    }
    process.stdout.write(out.join(','));
  `;
  const result = execFileSync(process.execPath, ['-e', script], {
    env: { ...process.env, BBA_ALLOW_EXTERNAL_TARGETS: '0' }, encoding: 'utf8',
  });
  assert.equal(result, 'rejected,rejected,ok');
});

test('isLoginProviderURL admits WeChat QR / Work WeChat / captcha hosts and rejects spoofs', () => {
  const allowed = [
    'https://mp.weixin.qq.com/cgi-bin/showqrcode?ticket=abc',
    'https://open.weixin.qq.com/connect/qrconnect?appid=wx123',
    'https://lp.open.weixin.qq.com/connect/l/qrconnect?uuid=xyz',
    'https://open.work.weixin.qq.com/wwopen/sso/qrConnect?appid=ww123',
    'https://res.wx.qq.com/connect/zh_CN/htmledition/js/wxLogin.js',
    'https://localhost.weixin.qq.com:4300/connect/qr',
    'https://rescdn.qqmail.com/node/ww/wwopenmng/style/images/independent/WeCom.png',
    'https://static.geetest.com/static/tools/gt.js',
  ];
  for (const url of allowed) {
    assert.equal(isLoginProviderURL(url), true, `expected allowed: ${url}`);
  }
  const rejected = [
    'https://mp.weixin.qq.com.evil.test/cgi-bin/showqrcode',
    'https://evil-weixin.qq.com/login',
    'file:///C:/Windows/win.ini',
    'https://user:pass@mp.weixin.qq.com/cgi-bin/showqrcode',
    'javascript:alert(1)',
  ];
  for (const url of rejected) {
    assert.equal(isLoginProviderURL(url), false, `expected rejected: ${url}`);
  }
});

test('registrableDomain and sameSiteInteractiveRequest handle siblings, ws, http->https, and .com.cn', () => {
  assert.equal(registrableDomain('www.example.com.cn'), 'example.com.cn');
  assert.equal(registrableDomain('other.com.cn'), 'other.com.cn');
  assert.notEqual(registrableDomain('a.com.cn'), registrableDomain('b.com.cn'));

  assert.equal(sameSiteSubresource('https://static.zhihu.com/app.js', 'http://www.zhihu.com', 'GET'), true);
  assert.equal(sameSiteInteractiveRequest('https://api.zhihu.com/login/qr', 'https://www.zhihu.com'), true);
  assert.equal(sameSiteInteractiveRequest('wss://mqtt-web.zhihu.com/mqtt', 'https://www.zhihu.com'), true);
  assert.equal(sameSiteInteractiveRequest('https://b.com.cn/api', 'https://a.com.cn'), false);
  assert.equal(sameSiteInteractiveRequest('http://api.zhihu.com/x', 'https://www.zhihu.com'), false);
});

test('shouldAllowBrowserRequest enforces pause, active command, proxy, loopback, and direct modes', () => {
  assert.deepEqual(
    shouldAllowBrowserRequest({ url: 'https://yiban.io/', scope: 'https://yiban.io', paused: true }),
    { allowed: false, reason: 'paused' },
  );
  assert.deepEqual(
    shouldAllowBrowserRequest({
      url: 'https://mp.weixin.qq.com/cgi-bin/showqrcode?ticket=1',
      scope: 'https://yiban.io',
      hasActiveCommand: true,
      commandRouteAllowed: true,
    }),
    { allowed: false, reason: 'command_route_blocked' },
  );
  assert.deepEqual(
    shouldAllowBrowserRequest({
      url: 'http://127.0.0.1:18761/login',
      scope: 'http://127.0.0.1:18761',
      hasActiveCommand: true,
      commandRouteAllowed: true,
    }),
    { allowed: true, reason: 'active_command' },
  );
  assert.deepEqual(
    shouldAllowBrowserRequest({
      url: 'https://mp.weixin.qq.com/cgi-bin/showqrcode?ticket=1',
      scope: 'https://yiban.io',
      proxyMode: true,
    }),
    { allowed: true, reason: 'login_provider' },
  );
  assert.deepEqual(
    shouldAllowBrowserRequest({
      url: 'https://cdn.example-qr.com/qr.png',
      scope: 'http://127.0.0.1:18761',
      proxyMode: false,
      allowExternalTargets: true,
    }),
    { allowed: false, reason: 'out_of_scope' },
  );
  assert.deepEqual(
    shouldAllowBrowserRequest({
      url: 'https://cdn.example-qr.com/qr.png',
      scope: 'https://yiban.io',
      proxyMode: false,
      allowExternalTargets: true,
    }),
    { allowed: true, reason: 'interactive_external_direct' },
  );
  assert.deepEqual(
    shouldAllowBrowserRequest({
      url: 'file:///C:/Windows/win.ini',
      scope: 'https://yiban.io',
      proxyMode: false,
      allowExternalTargets: true,
    }),
    { allowed: false, reason: 'unsupported_scheme' },
  );
});

test('shouldAllowPopupURL handles blank, OAuth URLs, pause, active command, and unsafe schemes', () => {
  assert.equal(shouldAllowPopupURL({ url: '', scope: 'https://yiban.io' }), true);
  assert.equal(shouldAllowPopupURL({ url: 'about:blank', scope: 'https://yiban.io' }), true);
  assert.equal(
    shouldAllowPopupURL({ url: 'https://open.weixin.qq.com/connect/qrconnect?appid=1', scope: 'http://127.0.0.1:18761', proxyMode: true }),
    true,
  );
  assert.equal(shouldAllowPopupURL({ url: 'https://open.weixin.qq.com/', scope: 'https://yiban.io', paused: true }), false);
  assert.equal(shouldAllowPopupURL({ url: 'https://open.weixin.qq.com/', scope: 'https://yiban.io', hasActiveCommand: true }), false);
  assert.equal(shouldAllowPopupURL({ url: 'javascript:alert(1)', scope: 'https://yiban.io' }), false);
  assert.equal(shouldAllowPopupURL({ url: 'file:///etc/passwd', scope: 'https://yiban.io' }), false);
});

test('sanitizeBrowserUserAgent strips Electron and blackbox-analyze-desktop tokens', () => {
  const raw = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) blackbox-analyze-desktop/0.1.15 Chrome/142.0.0.0 Electron/44.7.2 Safari/537.36';
  assert.equal(
    sanitizeBrowserUserAgent(raw),
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36',
  );
});

test('Alipay and major QR/OAuth providers work even under proxyMode/loopback, and arbitrary QR providers work in direct mode', () => {
  const fallbackProviders = [
    'https://openauth.alipay.com/oauth2/publicAppAuthorize.htm?app_id=1',
    'https://authcenter.alipay.com/login/index.htm',
    'https://qrcode.alipay.com/foo',
    'https://gw.alipayobjects.com/render/p/yuyan/180020010001196791/app.js',
    'https://g.alicdn.com/alilog/mlog/aplus_v2.js',
    'https://ynuf.aliapp.org/service/um.json',
    'https://login.dingtalk.com/oauth2/challenge.htm',
    'https://passport.feishu.cn/suite/passport/page/login/',
    'https://login.taobao.com/member/login.jhtml',
    'https://qrlogin.taobao.com/qrcodelogin/generateQRCode4Login.do',
    'https://passport.jd.com/new/login.aspx',
    'https://qr.m.jd.com/show?appid=133',
    'https://passport.baidu.com/v2/?login',
    'https://passport.bilibili.com/login',
    'https://open.douyin.com/platform/oauth/connect',
  ];
  for (const url of fallbackProviders) {
    assert.equal(isLoginProviderURL(url), true, `expected login provider: ${url}`);
    assert.deepEqual(
      shouldAllowBrowserRequest({ url, scope: 'http://127.0.0.1:18761', proxyMode: true }),
      { allowed: true, reason: 'login_provider' },
    );
  }
  assert.equal(isLoginProviderURL('https://alipay.com.evil.test/login'), false);

  // External direct interactive mode is generic: arbitrary unknown QR/SSO domains are admitted.
  for (const url of ['https://sso.custom-app.example/qr', 'https://qr.unknown-bank.cn/code.png']) {
    assert.deepEqual(
      shouldAllowBrowserRequest({ url, scope: 'https://yiban.io', proxyMode: false, allowExternalTargets: true }),
      { allowed: true, reason: 'interactive_external_direct' },
    );
    assert.equal(
      shouldAllowPopupURL({ url, scope: 'https://yiban.io', proxyMode: false, allowExternalTargets: true }),
      true,
    );
  }
});

test('client-side data: and blob: QR resources are allowed interactively and gated on pause/command', () => {
  assert.deepEqual(
    shouldAllowBrowserRequest({ url: 'data:image/png;base64,abc', scope: 'https://yiban.io' }),
    { allowed: true, reason: 'client_local_resource' },
  );
  assert.deepEqual(
    shouldAllowBrowserRequest({ url: 'blob:https://yiban.io/1234-5678', scope: 'https://yiban.io' }),
    { allowed: true, reason: 'client_local_resource' },
  );
  assert.deepEqual(
    shouldAllowBrowserRequest({ url: 'data:image/png;base64,abc', scope: 'https://yiban.io', paused: true }),
    { allowed: false, reason: 'paused' },
  );
  assert.deepEqual(
    shouldAllowBrowserRequest({
      url: 'data:image/png;base64,abc',
      scope: 'https://yiban.io',
      hasActiveCommand: true,
      commandRouteAllowed: true,
    }),
    { allowed: false, reason: 'command_route_blocked' },
  );
  assert.deepEqual(
    shouldAllowBrowserRequest({ url: 'blob:file:///etc/passwd', scope: 'https://yiban.io' }),
    { allowed: false, reason: 'unsupported_scheme' },
  );
});
