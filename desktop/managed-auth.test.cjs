'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const http = require('node:http');
const editionConfig = require('./edition-config.cjs');
const managedPolicy = require('./managed-policy.cjs');
const managedAuthClient = require('./managed-auth-client.cjs');
const { ManagedControlStore, createManagedControlServer, getLanUrls } = require('./managed-control-server.cjs');

function makeTempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

test('editionConfig resolves CLI, env, edition.json, and defaults cleanly', () => {
  const dir = makeTempDir('bba-ed-cfg-');
  try {
    fs.writeFileSync(path.join(dir, 'edition.json'), JSON.stringify({
      edition: 'managed',
      controlServerUrl: 'http://192.168.1.50:8900',
    }));

    assert.equal(editionConfig.resolveEdition({ argv: ['node', 'main.cjs'], env: {}, rootDir: dir }), 'managed');
    assert.equal(editionConfig.resolveEdition({ argv: ['node', 'main.cjs'], env: { BBA_EDITION: 'personal' }, rootDir: dir }), 'personal');
    assert.equal(editionConfig.resolveEdition({ argv: ['node', 'main.cjs', '--admin-console'], env: { BBA_EDITION: 'personal' }, rootDir: dir }), 'admin');
    assert.equal(editionConfig.resolveEdition({ argv: ['node', 'main.cjs', '--edition=managed'], env: { BBA_EDITION: 'personal' }, rootDir: dir }), 'managed');

    const userDir = path.join(dir, 'userData');
    const prefs0 = editionConfig.loadManagedClientPreferences({ argv: [], env: {}, rootDir: dir, userDataDir: userDir });
    assert.equal(prefs0.serverUrl, 'http://192.168.1.50:8900');

    editionConfig.saveManagedClientPreferences(userDir, {
      controlServerUrl: 'http://10.0.0.5:9000/',
      rememberUsername: true,
      rememberedUsername: 'alice',
    });
    const prefs1 = editionConfig.loadManagedClientPreferences({ argv: [], env: {}, rootDir: dir, userDataDir: userDir });
    assert.equal(prefs1.serverUrl, 'http://10.0.0.5:9000');
    assert.equal(prefs1.rememberedUsername, 'alice');

    const dev1 = editionConfig.getDeviceIdentity(userDir);
    const dev2 = editionConfig.getDeviceIdentity(userDir);
    assert.equal(dev1.deviceId, dev2.deviceId);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('managed control server enforces admin-only account provisioning, device limits, kick, and persistence', async () => {
  const dataDir = makeTempDir('bba-ctrl-store-');
  const server = createManagedControlServer({ host: '127.0.0.1', port: 0, dataDir });
  const info = await server.start();
  const baseUrl = `http://127.0.0.1:${info.port}`;

  try {
    // 1. Health endpoint works and Admin HTML is served
    const health = await managedAuthClient.pingServer(baseUrl);
    assert.equal(health.ok, true);
    assert.equal(health.service, 'bba-managed-control');

    const adminHtmlRes = await fetch(`${baseUrl}/admin`);
    assert.equal(adminHtmlRes.status, 200);
    const adminHtml = await adminHtmlRes.text();
    assert.match(adminHtml, /管理员控制台登录/);

    // 2. Unprovisioned client login fails
    await assert.rejects(
      () => managedAuthClient.login({
        serverUrl: baseUrl,
        username: 'unknown_user',
        password: 'wrong',
        deviceId: 'dev-1',
        deviceName: 'PC-1',
      }),
      err => err.code === 'invalid_credentials',
    );

    // 3. Admin signs in with default credentials
    const adminLoginRes = await fetch(`${baseUrl}/api/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username: 'admin', password: 'Admin@123456', scope: 'admin' }),
    });
    assert.equal(adminLoginRes.status, 200);
    const adminAuth = await adminLoginRes.json();
    assert.equal(adminAuth.ok, true);
    const adminToken = adminAuth.token;

    // 4. Admin creates a managed user with max_devices=1 and ssh=false
    const createRes = await fetch(`${baseUrl}/api/admin/users`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${adminToken}` },
      body: JSON.stringify({
        username: 'sec_op1',
        display_name: '渗透测试员01',
        password: 'OpPassword!99',
        max_devices: 1,
        permissions: { pentest: true, browser: true, ssh: false, export: true, custom_model: false },
      }),
    });
    assert.equal(createRes.status, 201);
    const created = await createRes.json();
    const userId = created.user.id;

    // 5. Normal user cannot log into admin scope
    const forbiddenAdminRes = await fetch(`${baseUrl}/api/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username: 'sec_op1', password: 'OpPassword!99', scope: 'admin' }),
    });
    assert.equal(forbiddenAdminRes.status, 403);

    // 6. Client logs in on dev-1
    const clientLogin1 = await managedAuthClient.login({
      serverUrl: baseUrl,
      username: 'sec_op1',
      password: 'OpPassword!99',
      deviceId: 'dev-1',
      deviceName: 'Workstation-A',
    });
    assert.equal(clientLogin1.ok, true);
    assert.equal(clientLogin1.user.username, 'sec_op1');
    assert.equal(clientLogin1.permissions.ssh, false);
    assert.equal(clientLogin1.permissions.custom_model, false);

    // 7. Second distinct device blocked by max_devices=1
    await assert.rejects(
      () => managedAuthClient.login({
        serverUrl: baseUrl,
        username: 'sec_op1',
        password: 'OpPassword!99',
        deviceId: 'dev-2',
        deviceName: 'Workstation-B',
      }),
      err => err.code === 'device_limit_reached',
    );

    // 8. Same device re-login replaces session cleanly
    const clientLogin1Again = await managedAuthClient.login({
      serverUrl: baseUrl,
      username: 'sec_op1',
      password: 'OpPassword!99',
      deviceId: 'dev-1',
      deviceName: 'Workstation-A',
    });
    assert.equal(clientLogin1Again.ok, true);

    // 9. Heartbeat succeeds before kick
    const hb1 = await managedAuthClient.heartbeat({
      serverUrl: baseUrl,
      token: clientLogin1Again.token,
      deviceId: 'dev-1',
    });
    assert.equal(hb1.ok, true);

    // 10. Admin kicks user sessions -> heartbeat immediately fails with session_revoked
    const kickRes = await fetch(`${baseUrl}/api/admin/users/${encodeURIComponent(userId)}/kick`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${adminToken}` },
    });
    assert.equal(kickRes.status, 200);
    await assert.rejects(
      () => managedAuthClient.heartbeat({
        serverUrl: baseUrl,
        token: clientLogin1Again.token,
        deviceId: 'dev-1',
      }),
      err => err.code === 'session_revoked',
    );

    // 11. Admin disables user -> login rejected with account_disabled
    const disableRes = await fetch(`${baseUrl}/api/admin/users/${encodeURIComponent(userId)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${adminToken}` },
      body: JSON.stringify({ enabled: false }),
    });
    assert.equal(disableRes.status, 200);
    await assert.rejects(
      () => managedAuthClient.login({
        serverUrl: baseUrl,
        username: 'sec_op1',
        password: 'OpPassword!99',
        deviceId: 'dev-1',
        deviceName: 'Workstation-A',
      }),
      err => err.code === 'account_disabled',
    );

    // 12. Admin creates an expired user -> rejected with account_expired
    const expRes = await fetch(`${baseUrl}/api/admin/users`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${adminToken}` },
      body: JSON.stringify({
        username: 'expired_op',
        password: 'OpPassword!99',
        expires_at: new Date(Date.now() - 60000).toISOString(),
      }),
    });
    assert.equal(expRes.status, 201);
    await assert.rejects(
      () => managedAuthClient.login({
        serverUrl: baseUrl,
        username: 'expired_op',
        password: 'OpPassword!99',
        deviceId: 'dev-3',
      }),
      err => err.code === 'account_expired',
    );

    // 13. Policy update including managed model gateway
    const polRes = await fetch(`${baseUrl}/api/admin/policy`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${adminToken}` },
      body: JSON.stringify({
        announcement: '仅限授权测试使用',
        heartbeat_interval_sec: 10,
        managed_model: {
          enabled: true,
          base_url: 'http://127.0.0.1:8861/v1',
          model: 'DeepSeek-V4-Flash-0731',
          api_key: 'sk-managed-test-1234',
        },
      }),
    });
    assert.equal(polRes.status, 200);

    // Re-enable user and login -> receives policy & announcement
    await fetch(`${baseUrl}/api/admin/users/${encodeURIComponent(userId)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${adminToken}` },
      body: JSON.stringify({ enabled: true }),
    });
    const loginWithPolicy = await managedAuthClient.login({
      serverUrl: baseUrl,
      username: 'sec_op1',
      password: 'OpPassword!99',
      deviceId: 'dev-1',
    });
    assert.equal(loginWithPolicy.policy.announcement, '仅限授权测试使用');
    assert.equal(loginWithPolicy.policy.managed_model.enabled, true);
    assert.equal(loginWithPolicy.policy.managed_model.model, 'DeepSeek-V4-Flash-0731');

    // 14. Persistence reload check
    await server.stop();
    const reloadedStore = new ManagedControlStore({ dataDir });
    assert.ok(reloadedStore.data.users.some(u => u.username === 'sec_op1'));
    assert.equal(reloadedStore.data.policy.announcement, '仅限授权测试使用');
    assert.ok(reloadedStore.data.auditLogs.length >= 5);

    // 15. Rate limiting check on fresh server instance
    const server2 = createManagedControlServer({ host: '127.0.0.1', port: 0, dataDir });
    const info2 = await server2.start();
    const baseUrl2 = `http://127.0.0.1:${info2.port}`;
    try {
      for (let i = 0; i < 5; i += 1) {
        await assert.rejects(() => managedAuthClient.login({
          serverUrl: baseUrl2,
          username: 'sec_op1',
          password: `wrong-${i}`,
          deviceId: 'dev-x',
        }), err => err.code === 'invalid_credentials');
      }
      await assert.rejects(() => managedAuthClient.login({
        serverUrl: baseUrl2,
        username: 'sec_op1',
        password: 'OpPassword!99',
        deviceId: 'dev-x',
      }), err => err.code === 'login_rate_limited');
    } finally {
      await server2.stop();
    }
  } finally {
    try { await server.stop(); } catch {}
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});

test('managed control server supports Docker publicUrl and reverse-proxy forwarded IP/proto', async () => {
  const dataDir = makeTempDir('bba-ctrl-pub-');
  const server = createManagedControlServer({
    host: '127.0.0.1',
    port: 0,
    dataDir,
    publicUrl: 'https://ctrl.example.com/',
    trustProxy: true,
    initialAdminPassword: 'CustomDockerPass!2026',
  });
  const info = await server.start();
  const baseUrl = `http://127.0.0.1:${info.port}`;

  try {
    const loginRes = await fetch(`${baseUrl}/api/auth/login`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Forwarded-For': '203.0.113.42, 10.0.0.1',
        'X-Forwarded-Proto': 'https',
      },
      body: JSON.stringify({
        username: 'admin',
        password: 'CustomDockerPass!2026',
        scope: 'admin',
      }),
    });
    assert.equal(loginRes.status, 200);
    const auth = await loginRes.json();
    assert.equal(auth.ok, true);

    const ovRes = await fetch(`${baseUrl}/api/admin/overview`, {
      headers: { Authorization: `Bearer ${auth.token}` },
    });
    assert.equal(ovRes.status, 200);
    const ov = await ovRes.json();
    assert.equal(ov.server.public_url, 'https://ctrl.example.com');
    assert.equal(ov.server.urls[0], 'https://ctrl.example.com');

    const sessRes = await fetch(`${baseUrl}/api/admin/sessions`, {
      headers: { Authorization: `Bearer ${auth.token}` },
    });
    const sess = await sessRes.json();
    assert.equal(sess.sessions[0].ip, '203.0.113.42');
  } finally {
    await server.stop();
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});

test('validControlServerUrl normalizes bare host/ip and rejects unsafe schemes', () => {
  assert.equal(editionConfig.validControlServerUrl('192.168.1.10:8900'), 'http://192.168.1.10:8900');
  assert.equal(editionConfig.validControlServerUrl('  https://auth.example.com/  '), 'https://auth.example.com');
  assert.equal(editionConfig.validControlServerUrl('ftp://192.168.1.10:21'), null);
  assert.equal(editionConfig.validControlServerUrl('javascript:alert(1)'), null);
});

test('managed and admin login preferences encrypt remembered password with safeStorage', () => {
  const dir = makeTempDir('bba-pwd-mem-');
  const mockSafeStorage = {
    isEncryptionAvailable: () => true,
    encryptString: text => Buffer.from(Buffer.from(String(text), 'utf8').toString('base64').split('').reverse().join(''), 'utf8'),
    decryptString: buf => Buffer.from(buf.toString('utf8').split('').reverse().join(''), 'base64').toString('utf8'),
  };
  try {
    editionConfig.saveManagedClientPreferences(dir, {
      controlServerUrl: '192.168.1.20:8900',
      rememberUsername: true,
      rememberedUsername: 'sec_user',
      rememberPassword: true,
      rememberedPassword: 'SuperSecret!2026',
    }, { safeStorage: mockSafeStorage });

    const rawManaged = fs.readFileSync(path.join(dir, 'managed-client-config.json'), 'utf8');
    assert.equal(rawManaged.includes('SuperSecret!2026'), false, 'password must never be stored in plaintext');

    const loaded = editionConfig.loadManagedClientPreferences({ userDataDir: dir, safeStorage: mockSafeStorage });
    assert.equal(loaded.serverUrl, 'http://192.168.1.20:8900');
    assert.equal(loaded.rememberUsername, true);
    assert.equal(loaded.rememberedUsername, 'sec_user');
    assert.equal(loaded.rememberPassword, true);
    assert.equal(loaded.rememberedPassword, 'SuperSecret!2026');

    editionConfig.saveManagedClientPreferences(dir, {
      rememberUsername: false,
      rememberPassword: false,
    }, { safeStorage: mockSafeStorage });
    const cleared = editionConfig.loadManagedClientPreferences({ userDataDir: dir, safeStorage: mockSafeStorage });
    assert.equal(cleared.rememberPassword, false);
    assert.equal(cleared.rememberedUsername, '');
    assert.equal(cleared.rememberedPassword, '');

    editionConfig.saveAdminLoginPreferences(dir, {
      serverUrl: '192.168.166.8:8900',
      remember: true,
      username: 'admin',
      password: 'AdminPass!2026',
    }, { safeStorage: mockSafeStorage });
    const rawAdmin = fs.readFileSync(path.join(dir, 'admin-login-prefs.json'), 'utf8');
    assert.equal(rawAdmin.includes('AdminPass!2026'), false, 'admin password must never be stored in plaintext');

    const adminLoaded = editionConfig.loadAdminLoginPreferences(dir, { safeStorage: mockSafeStorage });
    assert.equal(adminLoaded.serverUrl, 'http://192.168.166.8:8900');
    assert.equal(adminLoaded.rememberPassword, true);
    assert.equal(adminLoaded.rememberedUsername, 'admin');
    assert.equal(adminLoaded.rememberedPassword, 'AdminPass!2026');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('getLanUrls ranks physical LAN IPv4 ahead of virtual NICs and filters Clash/Meta 198.18.x', () => {
  const urls = getLanUrls(8900, {
    Meta: [{ address: '198.18.0.1', family: 'IPv4', internal: false, mac: '00:00:00:00:00:00' }],
    'Loopback Pseudo-Interface 1': [{ address: '127.0.0.1', family: 'IPv4', internal: true, mac: '00:00:00:00:00:00' }],
    'vEthernet (Default Switch)': [{ address: '172.17.160.1', family: 'IPv4', internal: false, mac: '00:15:5d:10:e8:72' }],
    'vEthernet (WSL (Hyper-V firewall))': [{ address: '192.168.192.1', family: 'IPv4', internal: false, mac: '00:15:5d:b2:83:ec' }],
    '以太网 2': [{ address: '192.168.166.8', family: 'IPv4', internal: false, mac: '80:fa:5b:25:61:ac' }],
  });
  assert.equal(urls[0], 'http://192.168.166.8:8900');
  assert.equal(urls.some(u => u.includes('198.18.0.1')), false);
  assert.equal(urls[urls.length - 1], 'http://127.0.0.1:8900');
});

test('control server answers CORS preflight and sets Access-Control-Allow-Origin', async () => {
  const dataDir = makeTempDir('bba-ctrl-cors-');
  const server = createManagedControlServer({ host: '127.0.0.1', port: 0, dataDir });
  const info = await server.start();
  const baseUrl = `http://127.0.0.1:${info.port}`;
  try {
    const optRes = await fetch(`${baseUrl}/api/health`, { method: 'OPTIONS' });
    assert.equal(optRes.status, 204);
    assert.equal(optRes.headers.get('access-control-allow-origin'), '*');
    const healthRes = await fetch(`${baseUrl}/api/health`);
    assert.equal(healthRes.status, 200);
    assert.equal(healthRes.headers.get('access-control-allow-origin'), '*');
  } finally {
    await server.stop();
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});

test('desktop simple-ui removes user-facing brain/public-net jargon and exposes beginner login layout', () => {
  const uiDir = path.join(__dirname, 'simple-ui');
  const indexHtml = fs.readFileSync(path.join(uiDir, 'index.html'), 'utf8');
  const loginHtml = fs.readFileSync(path.join(uiDir, 'login.html'), 'utf8');
  const adminHtml = fs.readFileSync(path.join(uiDir, 'admin.html'), 'utf8');
  const configJs = fs.readFileSync(path.join(uiDir, 'config.js'), 'utf8');
  const stateJs = fs.readFileSync(path.join(uiDir, 'state.js'), 'utf8');
  const eventModelJs = fs.readFileSync(path.join(uiDir, 'event-model.js'), 'utf8');

  const combined = [indexHtml, adminHtml, configJs, stateJs, eventModelJs].join('\n');
  for (const forbidden of ['公网网关', '推理大脑', '研判小脑', '双脑二审', '双脑分歧', 'gateway-ip']) {
    assert.equal(combined.includes(forbidden), false, `unexpected jargon left in UI: ${forbidden}`);
  }
  assert.equal(loginHtml.includes('server-config-box'), false, 'login.html must not hide server URL behind a toggle box');
  assert.equal(loginHtml.includes('login-hero'), true, 'login.html should preserve the clean dark left brand panel');
  assert.equal(loginHtml.includes('当前程序为管理版受控终端'), false, 'login-hero must not render verbose explanation paragraphs');
  assert.equal(loginHtml.includes('填写验证地址'), false, 'login.html must stay minimal without step-by-step instructional prose');
  assert.equal(adminHtml.includes('Admin@123456'), false, 'admin.html must not display default admin password hints on the login form');
  assert.equal(adminHtml.includes('admin-server-url'), false, 'B/S admin.html uses window.location.origin directly');
  assert.match(loginHtml, /for="server-url-input">验证地址<\/label>/);
  assert.match(loginHtml, /记住密码/);
  assert.match(adminHtml, /id="admin-remember"/);
});

test('managedPolicy compares semver and evaluates allowlist/denylist target scopes accurately', () => {
  assert.equal(managedPolicy.compareSemver('0.1.15', '0.1.14'), 1);
  assert.equal(managedPolicy.compareSemver('v1.2.0', '1.2.0'), 0);
  assert.equal(managedPolicy.compareSemver('0.1.9', '0.1.15'), -1);
  assert.equal(managedPolicy.compareSemver('bad', '0.1.15'), null);

  const policy = {
    allowlist: ['*.corp.example.com', '10.20.0.0/16', 'https://uat.partner.io/api'],
    denylist: ['prod.corp.example.com', '10.20.99.5'],
  };
  assert.equal(managedPolicy.evaluateTargetScope('https://app.corp.example.com/login', policy).allowed, true);
  assert.equal(managedPolicy.evaluateTargetScope('http://10.20.1.8:8080/v1', policy).allowed, true);
  assert.equal(managedPolicy.evaluateTargetScope('https://uat.partner.io/api/v2', policy).allowed, true);

  // Denylist takes precedence over allowlist
  const deniedHost = managedPolicy.evaluateTargetScope('https://prod.corp.example.com', policy);
  assert.equal(deniedHost.allowed, false);
  assert.equal(deniedHost.reason, 'target_in_denylist');

  const deniedIp = managedPolicy.evaluateTargetScope('10.20.99.5:443', policy);
  assert.equal(deniedIp.allowed, false);
  assert.equal(deniedIp.reason, 'target_in_denylist');

  const notInAllow = managedPolicy.evaluateTargetScope('https://evil.other.com', policy);
  assert.equal(notInAllow.allowed, false);
  assert.equal(notInAllow.reason, 'target_not_in_allowlist');
});

test('editionConfig locks packaged managed/admin editions and locked serverUrl against CLI/env bypass', () => {
  const dir = makeTempDir('bba-ed-lock-');
  try {
    fs.writeFileSync(path.join(dir, 'edition.json'), JSON.stringify({
      edition: 'managed',
      controlServerUrl: 'http://10.1.1.1:8900',
    }));
    fs.writeFileSync(path.join(dir, 'managed-client-config.json'), JSON.stringify({
      controlServerUrl: 'https://ctrl.locked.example',
      lockServerUrl: true,
    }));

    assert.equal(
      editionConfig.resolveEdition({
        argv: ['Blackbox.exe', '--edition=personal'],
        env: { BBA_EDITION: 'personal' },
        rootDir: dir,
        isPackaged: true,
      }),
      'managed',
    );

    const prefs = editionConfig.loadManagedClientPreferences({
      argv: ['Blackbox.exe', '--control-server=http://127.0.0.1:9999'],
      env: { BBA_CONTROL_SERVER_URL: 'http://127.0.0.1:8888' },
      rootDir: dir,
      isPackaged: true,
    });
    assert.equal(prefs.serverLocked, true);
    assert.equal(prefs.serverUrl, 'https://ctrl.locked.example');

    const fp1 = editionConfig.computeMachineFingerprint();
    const fp2 = editionConfig.computeMachineFingerprint();
    assert.match(fp1, /^[0-9a-f]{24}$/);
    assert.equal(fp1, fp2);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('control server backs up corrupt store instead of wiping silently and supports backup/restore', async () => {
  const dataDir = makeTempDir('bba-ctrl-corrupt-');
  try {
    fs.writeFileSync(path.join(dataDir, 'control-store.json'), '{not-valid-json', 'utf8');
    const store = new ManagedControlStore({ dataDir });
    const files = fs.readdirSync(dataDir);
    assert.ok(files.some(f => f.startsWith('control-store.corrupt.') && f.endsWith('.json')));
    assert.ok(store.data.auditLogs.some(l => l.event === 'store_corrupt_backed_up'));

    const admin = store.data.users.find(u => u.role === 'admin');
    store.createUser(admin, { username: 'restorable_op', password: 'Restorable!99' });
    const snap = store.exportBackup();
    assert.equal(snap.schema, 'bba-managed-control-backup-v1');

    // Delete user then restore from backup
    const u = store.data.users.find(x => x.username === 'restorable_op');
    store.deleteUser(admin, u.id);
    assert.equal(store.data.users.some(x => x.username === 'restorable_op'), false);

    const restored = store.restoreBackup(admin, snap);
    assert.equal(restored.ok, true);
    assert.ok(store.data.users.some(x => x.username === 'restorable_op'));
    store.dispose();
  } finally {
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});

test('control server enforces per-IP brute-force limit and configurable CORS allowlist', async () => {
  const dataDir = makeTempDir('bba-ctrl-sec-');
  const server = createManagedControlServer({
    host: '127.0.0.1',
    port: 0,
    dataDir,
    corsOrigins: 'https://console.example.com',
  });
  const info = await server.start();
  const baseUrl = `http://127.0.0.1:${info.port}`;
  try {
    // CORS checks
    const allowedRes = await fetch(`${baseUrl}/api/health`, {
      headers: { Origin: 'https://console.example.com' },
    });
    assert.equal(allowedRes.headers.get('access-control-allow-origin'), 'https://console.example.com');

    const deniedRes = await fetch(`${baseUrl}/api/health`, {
      headers: { Origin: 'https://evil.example.com' },
    });
    assert.equal(deniedRes.headers.get('access-control-allow-origin'), null);

    // 20 failed attempts across distinct usernames from the same IP triggers IP-level lock
    for (let i = 0; i < 20; i += 1) {
      await assert.rejects(() => managedAuthClient.login({
        serverUrl: baseUrl,
        username: `spray_user_${i}`,
        password: 'bad-password',
        deviceId: 'dev-spray',
      }), err => err.code === 'invalid_credentials');
    }
    await assert.rejects(() => managedAuthClient.login({
      serverUrl: baseUrl,
      username: 'fresh_victim_user',
      password: 'bad-password',
      deviceId: 'dev-spray',
    }), err => err.code === 'login_rate_limited');
  } finally {
    await server.stop();
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});

test('control server supports device approval, revoke, SSE instant kick, version gate, forced password change, batch users, audit logs, and LLM proxy with quota', async () => {
  const dataDir = makeTempDir('bba-ctrl-full-');

  // Spin up mock upstream OpenAI server (supports /models and /chat/completions JSON + SSE)
  const upstreamCalls = [];
  const upstreamServer = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const rawBody = Buffer.concat(chunks).toString('utf8');
    upstreamCalls.push({ url: req.url, auth: req.headers.authorization || '', body: rawBody });

    if (req.url === '/v1/models') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ data: [{ id: 'mock-deepseek-v4' }] }));
      return;
    }
    if (req.url === '/v1/chat/completions') {
      let parsed = {};
      try { parsed = JSON.parse(rawBody || '{}'); } catch {}
      if (parsed.stream) {
        res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' });
        res.write('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n');
        res.write('data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n\n');
        res.write('data: [DONE]\n\n');
        res.end();
        return;
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({
        id: 'chatcmpl-1',
        choices: [{ message: { role: 'assistant', content: 'ok' } }],
        usage: { prompt_tokens: 20, completion_tokens: 30, total_tokens: 50 },
      }));
      return;
    }
    res.writeHead(404);
    res.end('{}');
  });
  await new Promise(resolve => upstreamServer.listen(0, '127.0.0.1', resolve));
  const upstreamPort = upstreamServer.address().port;

  const server = createManagedControlServer({ host: '127.0.0.1', port: 0, dataDir });
  const info = await server.start();
  const baseUrl = `http://127.0.0.1:${info.port}`;

  try {
    // Admin login
    const adminRes = await fetch(`${baseUrl}/api/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username: 'admin', password: 'Admin@123456', scope: 'admin' }),
    });
    const adminToken = (await adminRes.json()).token;

    // Default heartbeat is 60s
    const health = await managedAuthClient.pingServer(baseUrl);
    assert.equal(health.heartbeat_interval_sec, 60);

    // Update policy: device approval, min client version, scope, proxy managed model
    const polUpdate = await fetch(`${baseUrl}/api/admin/policy`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${adminToken}` },
      body: JSON.stringify({
        heartbeat_interval_sec: 300,
        require_device_approval: true,
        min_client_version: '0.1.15',
        upgrade_url: 'https://dl.example.com/setup.exe',
        scope_policy: { allowlist: ['*.lab.local'], denylist: ['forbidden.lab.local'] },
        managed_model: {
          enabled: true,
          proxy_mode: true,
          base_url: `http://127.0.0.1:${upstreamPort}/v1`,
          model: 'mock-deepseek-v4',
          api_key: 'sk-super-secret-server-only',
        },
      }),
    });
    assert.equal(polUpdate.status, 200);

    // Test upstream connectivity endpoint
    const testModelRes = await fetch(`${baseUrl}/api/admin/policy/test-model`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${adminToken}` },
      body: JSON.stringify({}),
    });
    const testModelJson = await testModelRes.json();
    assert.equal(testModelJson.ok, true);
    assert.equal(testModelJson.main.model_matched, true);

    // Batch create users with must_change_password & daily limits
    const batchRes = await fetch(`${baseUrl}/api/admin/users/batch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${adminToken}` },
      body: JSON.stringify({
        users: [
          {
            username: 'batch_op1',
            display_name: '批量测试1',
            password: 'InitPass@123',
            daily_request_limit: 2,
            daily_token_limit: 1000,
            must_change_password: true,
          },
          { username: 'batch_op2', display_name: '批量测试2' },
        ],
      }),
    });
    assert.equal(batchRes.status, 201);
    const batchData = await batchRes.json();
    assert.equal(batchData.created.length, 2);
    const op1Id = batchData.created[0].user.id;

    // Outdated client version rejected (426)
    await assert.rejects(
      () => managedAuthClient.login({
        serverUrl: baseUrl,
        username: 'batch_op1',
        password: 'InitPass@123',
        deviceId: 'dev-batch-1',
        appVersion: '0.1.10',
      }),
      err => err.code === 'client_version_outdated' && err.status === 426,
    );

    // Device pending approval (403)
    await assert.rejects(
      () => managedAuthClient.login({
        serverUrl: baseUrl,
        username: 'batch_op1',
        password: 'InitPass@123',
        deviceId: 'dev-batch-1',
        deviceName: 'Lab-Box-01',
        machineFingerprint: '00112233445566778899aabb',
        appVersion: '0.1.15',
      }),
      err => err.code === 'device_pending_approval',
    );

    // Approve pending device
    const devListRes = await fetch(`${baseUrl}/api/admin/devices?status=pending`, {
      headers: { Authorization: `Bearer ${adminToken}` },
    });
    const devList = await devListRes.json();
    assert.equal(devList.devices.length, 1);
    const devKey = devList.devices[0].device_key;
    const appRes = await fetch(`${baseUrl}/api/admin/devices/${encodeURIComponent(devKey)}/approve`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${adminToken}` },
    });
    assert.equal(appRes.status, 200);

    // Approved login succeeds & never leaks real upstream api_key!
    const loginOk = await managedAuthClient.login({
      serverUrl: baseUrl,
      username: 'batch_op1',
      password: 'InitPass@123',
      deviceId: 'dev-batch-1',
      deviceName: 'Lab-Box-01',
      appVersion: '0.1.15',
    });
    assert.equal(loginOk.ok, true);
    assert.equal(loginOk.user.must_change_password, true);
    assert.equal(loginOk.policy.managed_model.proxy_mode, true);
    assert.equal(loginOk.policy.managed_model.base_url, '/api/llm/v1');
    assert.equal(loginOk.policy.managed_model.api_key, '');
    assert.equal(JSON.stringify(loginOk).includes('sk-super-secret-server-only'), false);

    // Self-service password change clears must_change_password
    const chgRes = await managedAuthClient.changePassword({
      serverUrl: baseUrl,
      token: loginOk.token,
      oldPassword: 'InitPass@123',
      newPassword: 'NewStrongPass@456',
    });
    assert.equal(chgRes.ok, true);
    assert.equal(chgRes.user.must_change_password, false);

    // LLM Proxy non-stream JSON + stream SSE + quota enforcement
    const llmRes1 = await fetch(`${baseUrl}/api/llm/v1/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${loginOk.token}` },
      body: JSON.stringify({ model: 'mock-deepseek-v4', messages: [{ role: 'user', content: 'hi' }] }),
    });
    assert.equal(llmRes1.status, 200);
    assert.equal(upstreamCalls[1].auth, 'Bearer sk-super-secret-server-only');

    const llmRes2 = await fetch(`${baseUrl}/api/llm/v1/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${loginOk.token}` },
      body: JSON.stringify({ model: 'mock-deepseek-v4', stream: true, messages: [{ role: 'user', content: 'hi' }] }),
    });
    assert.equal(llmRes2.status, 200);
    const sseText = await llmRes2.text();
    assert.match(sseText, /"total_tokens":15/);

    // 3rd request hits daily_request_limit=2 -> 429 quota_exceeded
    const llmRes3 = await fetch(`${baseUrl}/api/llm/v1/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${loginOk.token}` },
      body: JSON.stringify({ model: 'mock-deepseek-v4', messages: [{ role: 'user', content: 'over' }] }),
    });
    assert.equal(llmRes3.status, 429);
    const llm3Json = await llmRes3.json();
    assert.equal(llm3Json.code, 'quota_exceeded');

    // Usage totals tracked on user (2 requests, 65 tokens)
    const usersRes = await fetch(`${baseUrl}/api/admin/users`, {
      headers: { Authorization: `Bearer ${adminToken}` },
    });
    const usersJson = await usersRes.json();
    const updatedOp1 = usersJson.users.find(u => u.id === op1Id);
    assert.equal(updatedOp1.usage.today_requests, 2);
    assert.equal(updatedOp1.usage.today_tokens, 65);

    // Client audit upload & paginated logs query
    const auditUpload = await managedAuthClient.reportClientAudit({
      serverUrl: baseUrl,
      token: loginOk.token,
      events: [
        { event: 'client_task_created', detail: 'https://app.lab.local' },
        { event: 'client_finding_recorded', detail: '[high] SQLi' },
      ],
    });
    assert.equal(auditUpload.accepted, 2);
    const logsRes = await fetch(`${baseUrl}/api/admin/logs?category=activity&limit=1&offset=0`, {
      headers: { Authorization: `Bearer ${adminToken}` },
    });
    const logsJson = await logsRes.json();
    assert.equal(logsJson.total, 2);
    assert.equal(logsJson.logs.length, 1);

    // Sliding token renewal when session expiresAt is < 6h away
    const sessObj = server.store.data.sessions.find(s => s.userId === op1Id && s.scope === 'client');
    sessObj.expiresAt = new Date(Date.now() + 2 * 3600 * 1000).toISOString();
    const hbRenew = await managedAuthClient.heartbeat({
      serverUrl: baseUrl,
      token: loginOk.token,
      deviceId: 'dev-batch-1',
    });
    assert.ok(hbRenew.refreshed_token);

    // SSE instant kick & device revoke
    const sseAbort = new AbortController();
    const sseRes = await fetch(`${baseUrl}/api/auth/events`, {
      headers: { Authorization: `Bearer ${hbRenew.refreshed_token}` },
      signal: sseAbort.signal,
    });
    assert.equal(sseRes.status, 200);
    const reader = sseRes.body.getReader();
    const dec = new TextDecoder();
    let sseBuf = '';
    const readUntil = async needle => {
      const dl = Date.now() + 3000;
      while (Date.now() < dl) {
        if (sseBuf.includes(needle)) return true;
        const { done, value } = await reader.read();
        if (done) break;
        sseBuf += dec.decode(value, { stream: true });
        if (sseBuf.includes(needle)) return true;
      }
      return false;
    };
    assert.equal(await readUntil('event: connected'), true);

    // Revoking device pushes session_revoked immediately over SSE and blocks future logins & LLM proxy
    const revRes = await fetch(`${baseUrl}/api/admin/devices/${encodeURIComponent(devKey)}/revoke`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${adminToken}` },
    });
    assert.equal(revRes.status, 200);
    assert.equal(await readUntil('event: session_revoked'), true);
    sseAbort.abort();

    const llmAfterRevoke = await fetch(`${baseUrl}/api/llm/v1/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${hbRenew.refreshed_token}` },
      body: JSON.stringify({ model: 'mock-deepseek-v4', messages: [{ role: 'user', content: 'after' }] }),
    });
    assert.equal(llmAfterRevoke.status, 401);

    await assert.rejects(
      () => managedAuthClient.login({
        serverUrl: baseUrl,
        username: 'batch_op1',
        password: 'NewStrongPass@456',
        deviceId: 'dev-batch-1',
        appVersion: '0.1.15',
      }),
      err => err.code === 'device_revoked',
    );
  } finally {
    await server.stop();
    await new Promise(resolve => upstreamServer.close(resolve));
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});
