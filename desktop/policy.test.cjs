const { test } = require('node:test');
const assert = require('node:assert/strict');
const { targetURL, inScope } = require('./policy.cjs');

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
