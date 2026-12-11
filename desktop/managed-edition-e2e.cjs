'use strict';

/**
 * End-to-end verification of:
 *   1. Admin Control Console Electron mode (`--edition=admin`) -> starts control server,
 *      renders admin.html, logs in as admin, creates a client user via UI.
 *   2. Managed Client Electron mode (`--edition=managed`) -> opens login.html (NOT index.html),
 *      rejects unauthenticated workbench IPC calls, rejects wrong passwords, accepts admin-issued
 *      credentials, transitions to index.html with managed badge, and redirects back to login.html
 *      when admin kicks the active session!
 *   3. Personal Edition Electron mode (`--edition=personal`) -> opens index.html directly
 *      with no login gate and shows "个人版".
 */

const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const fs = require('node:fs');
const net = require('node:net');
const os = require('node:os');
const path = require('node:path');

const electronBin = require('electron');

function freePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
    srv.on('error', reject);
  });
}

async function waitForCdpTarget(port, urlMatch, timeoutMs = 25000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json/list`);
      if (res.ok) {
        const list = await res.json();
        const page = list.find(t => t.type === 'page' && (!urlMatch || String(t.url || '').includes(urlMatch)));
        if (page && page.webSocketDebuggerUrl) return page;
      }
    } catch {}
    await new Promise(r => setTimeout(r, 200));
  }
  throw new Error(`CDP target not found on port ${port} matching ${urlMatch}`);
}

class CdpClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
  }
  async connect() {
    this.ws = new WebSocket(this.wsUrl);
    await new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve, { once: true });
      this.ws.addEventListener('error', reject, { once: true });
    });
    this.ws.addEventListener('message', ev => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || 'cdp_error'));
        else resolve(msg.result);
      }
    });
  }
  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async eval(expression) {
    const res = await this.send('Runtime.evaluate', {
      expression: `(async () => { return (${expression}); })()`,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res?.exceptionDetails) {
      throw new Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text || 'eval_error');
    }
    return res?.result?.value;
  }
  close() {
    try { this.ws?.close(); } catch {}
  }
}

function launchElectron(edition, args, env) {
  if (process.env.BBA_E2E_PACKAGED === '1') {
    const exeMap = {
      admin: path.join(__dirname, 'dist', 'admin', 'win-unpacked', 'Blackbox Analyze 控制端.exe'),
      managed: path.join(__dirname, 'dist', 'managed', 'win-unpacked', 'Blackbox Analyze 管理版.exe'),
      personal: path.join(__dirname, 'dist', 'personal', 'win-unpacked', 'Blackbox Analyze 个人版.exe'),
    };
    const exePath = exeMap[edition];
    if (!fs.existsSync(exePath)) throw new Error(`missing_packaged_exe:${exePath}`);
    const filteredArgs = args.filter(a => !a.startsWith('--edition='));
    return spawn(exePath, filteredArgs, {
      cwd: path.dirname(exePath),
      env: { ...process.env, ...env, ELECTRON_NO_ATTACH_CONSOLE: '1' },
      stdio: 'ignore',
      windowsHide: true,
    });
  }
  return spawn(electronBin, ['.', ...args], {
    cwd: __dirname,
    env: { ...process.env, ...env, ELECTRON_NO_ATTACH_CONSOLE: '1' },
    stdio: 'ignore',
    windowsHide: true,
  });
}

async function stopChild(child) {
  if (!child || child.exitCode !== null) return;
  child.kill('SIGTERM');
  await new Promise(resolve => {
    const t = setTimeout(() => {
      try { child.kill('SIGKILL'); } catch {}
      resolve();
    }, 3000);
    child.once('exit', () => { clearTimeout(t); resolve(); });
  });
}

async function main() {
  const workRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-ed-e2e-'));
  const adminUserData = path.join(workRoot, 'admin-ud');
  const managedUserData = path.join(workRoot, 'managed-ud');
  const personalUserData = path.join(workRoot, 'personal-ud');
  const controlDataDir = path.join(workRoot, 'ctrl-data');

  let adminProc = null;
  let managedProc = null;
  let personalProc = null;

  try {
    const adminCdpPort = await freePort();
    const controlPort = await freePort();
    const controlUrl = `http://127.0.0.1:${controlPort}`;

    // 1. Launch Admin Control Console EXE mode
    adminProc = launchElectron(
      'admin',
      ['--edition=admin', `--remote-debugging-port=${adminCdpPort}`],
      {
        BBA_USER_DATA_DIR: adminUserData,
        BBA_CONTROL_PORT: String(controlPort),
        BBA_CONTROL_HOST: '127.0.0.1',
        BBA_CONTROL_DATA_DIR: controlDataDir,
      },
    );

    const adminPage = await waitForCdpTarget(adminCdpPort, 'admin.html');
    const adminCdp = new CdpClient(adminPage.webSocketDebuggerUrl);
    await adminCdp.connect();
    await adminCdp.send('Runtime.enable');

    for (let i = 0; i < 40; i += 1) {
      const ready = await adminCdp.eval('document.readyState === "complete" && document.body?.dataset?.adminReady === "1"').catch(() => false);
      if (ready) break;
      await new Promise(r => setTimeout(r, 150));
    }

    // Wait for admin login form & sign in via real DOM
    const adminTitle = await adminCdp.eval('document.title');
    assert.match(adminTitle, /管理版控制端/);

    await adminCdp.eval(`(() => {
      document.getElementById('admin-username').value = 'admin';
      document.getElementById('admin-password').value = 'Admin@123456';
      document.getElementById('admin-login-form').requestSubmit();
      return true;
    })()`);

    // Wait until admin workspace becomes visible
    for (let i = 0; i < 40; i += 1) {
      const vis = await adminCdp.eval('!document.getElementById("admin-workspace").hidden');
      if (vis) break;
      await new Promise(r => setTimeout(r, 150));
    }
    const wsVisible = await adminCdp.eval('!document.getElementById("admin-workspace").hidden');
    if (!wsVisible) {
      const errMsg = await adminCdp.eval('document.getElementById("admin-login-error")?.textContent || ""');
      const pill = await adminCdp.eval('document.getElementById("server-endpoint-pill")?.textContent || ""');
      throw new Error(`admin workspace remained hidden (pill=${pill}, err=${errMsg})`);
    }

    // Create a client user with forced first-login password change via the Admin Console UI
    await adminCdp.eval(`(() => {
      document.getElementById('open-create-user-btn').click();
      document.getElementById('uf-username').value = 'e2e_client';
      document.getElementById('uf-display-name').value = 'E2E 测试员';
      document.getElementById('uf-password').value = 'ClientPass@2026';
      document.getElementById('uf-must-change-pwd').checked = true;
      document.getElementById('user-form').requestSubmit();
      return true;
    })()`);

    for (let i = 0; i < 40; i += 1) {
      const credShown = await adminCdp.eval('!document.getElementById("issued-cred-banner").hidden');
      if (credShown) break;
      await new Promise(r => setTimeout(r, 150));
    }
    const issuedText = await adminCdp.eval('document.getElementById("issued-cred-text").textContent');
    assert.match(issuedText, /e2e_client/);
    assert.match(issuedText, /ClientPass@2026/);

    // Set a long heartbeat (120s) to prove SSE real-time push kicks the client immediately without frequent polling
    await adminCdp.eval(`(async () => {
      document.querySelector('[data-tab="policy"]').click();
      await new Promise(r => setTimeout(r, 250));
      document.getElementById('pol-heartbeat').value = '120';
      document.getElementById('policy-form').requestSubmit();
      return true;
    })()`);
    await new Promise(r => setTimeout(r, 400));

    // 2. Launch Managed Client EXE mode -> MUST open on login.html
    const managedCdpPort = await freePort();
    managedProc = launchElectron(
      'managed',
      ['--edition=managed', `--remote-debugging-port=${managedCdpPort}`],
      {
        BBA_USER_DATA_DIR: managedUserData,
        BBA_CONTROL_SERVER_URL: controlUrl,
        BBA_SIMPLE_UI: '1',
      },
    );

    const loginPage = await waitForCdpTarget(managedCdpPort, 'login.html');
    const managedCdp = new CdpClient(loginPage.webSocketDebuggerUrl);
    await managedCdp.connect();
    await managedCdp.send('Runtime.enable');
    for (let i = 0; i < 40; i += 1) {
      const ready = await managedCdp.eval('document.readyState === "complete" && Boolean(document.getElementById("login-form"))').catch(() => false);
      if (ready) break;
      await new Promise(r => setTimeout(r, 150));
    }

    // Verify unauthenticated privileged IPC call is blocked!
    const blockedReply = await managedCdp.eval(`window.workbench.call('tasks-list', {})`);
    assert.equal(blockedReply.__workbenchIpcError, true);
    assert.equal(blockedReply.code, 'auth_required');

    // Verify wrong password is rejected
    await managedCdp.eval(`(() => {
      document.getElementById('login-username').value = 'e2e_client';
      document.getElementById('login-password').value = 'WrongPass!';
      document.getElementById('login-form').requestSubmit();
      return true;
    })()`);
    for (let i = 0; i < 30; i += 1) {
      const errVis = await managedCdp.eval('!document.getElementById("login-error").hidden');
      if (errVis) break;
      await new Promise(r => setTimeout(r, 150));
    }
    const loginErrText = await managedCdp.eval('document.getElementById("login-error").textContent');
    assert.match(loginErrText, /账号或密码错误/);

    // Login with admin-issued credentials -> stops at forced password change form first!
    await managedCdp.eval(`(() => {
      document.getElementById('login-username').value = 'e2e_client';
      document.getElementById('login-password').value = 'ClientPass@2026';
      document.getElementById('login-form').requestSubmit();
      return true;
    })()`);
    for (let i = 0; i < 30; i += 1) {
      const fpVis = await managedCdp.eval('!document.getElementById("force-pwd-form").hidden');
      if (fpVis) break;
      await new Promise(r => setTimeout(r, 150));
    }
    assert.equal(await managedCdp.eval('!document.getElementById("force-pwd-form").hidden'), true);

    // Privileged IPC remains blocked until initial password is changed
    const stillBlockedReply = await managedCdp.eval(`window.workbench.call('tasks-list', {})`);
    assert.equal(stillBlockedReply.__workbenchIpcError, true);
    assert.equal(stillBlockedReply.code, 'password_change_required');

    // Complete forced password change -> transitions to index.html!
    await managedCdp.eval(`(() => {
      document.getElementById('fp-new-password').value = 'UpdatedPass@2026';
      document.getElementById('fp-confirm-password').value = 'UpdatedPass@2026';
      document.getElementById('force-pwd-form').requestSubmit();
      return true;
    })()`);
    managedCdp.close();

    const wbPage = await waitForCdpTarget(managedCdpPort, 'simple-ui/index.html', 25000);
    const wbCdp = new CdpClient(wbPage.webSocketDebuggerUrl);
    await wbCdp.connect();
    await wbCdp.send('Runtime.enable');
    for (let i = 0; i < 40; i += 1) {
      const ready = await wbCdp.eval('document.readyState === "complete" && Boolean(document.getElementById("edition-badge-pill"))').catch(() => false);
      if (ready) break;
      await new Promise(r => setTimeout(r, 150));
    }

    for (let i = 0; i < 30; i += 1) {
      const badge = await wbCdp.eval('document.getElementById("edition-badge-pill")?.textContent || ""');
      if (badge.includes('e2e_client')) break;
      await new Promise(r => setTimeout(r, 150));
    }
    const badgeText = await wbCdp.eval('document.getElementById("edition-badge-pill").textContent');
    assert.match(badgeText, /管理版 · e2e_client/);

    // Admin kicks active client session from Admin Console -> client must redirect back to login.html!
    await adminCdp.eval(`(async () => {
      document.querySelector('[data-tab="sessions"]').click();
      await new Promise(r => setTimeout(r, 400));
      const row = [...document.querySelectorAll('#sessions-tbody tr')].find(r => r.textContent.includes('e2e_client'));
      const kickBtn = row ? [...row.querySelectorAll('button')].find(b => b.textContent.includes('强制下线')) : null;
      if (!kickBtn) throw new Error('no_client_kick_button');
      kickBtn.click();
      return true;
    })()`);
    wbCdp.close();

    const reloginPage = await waitForCdpTarget(managedCdpPort, 'login.html', 20000);
    const reloginCdp = new CdpClient(reloginPage.webSocketDebuggerUrl);
    await reloginCdp.connect();
    await reloginCdp.send('Runtime.enable');
    for (let i = 0; i < 40; i += 1) {
      const ready = await reloginCdp.eval('document.readyState === "complete" && Boolean(document.getElementById("login-notice"))').catch(() => false);
      if (ready) break;
      await new Promise(r => setTimeout(r, 150));
    }
    for (let i = 0; i < 20; i += 1) {
      const noticeVis = await reloginCdp.eval('!document.getElementById("login-notice").hidden');
      if (noticeVis) break;
      await new Promise(r => setTimeout(r, 150));
    }
    const noticeText = await reloginCdp.eval('document.getElementById("login-notice").textContent');
    assert.match(noticeText, /强制下线/);

    reloginCdp.close();
    adminCdp.close();

    // 3. Launch Personal Edition EXE mode -> opens directly into index.html with NO login gate
    const personalCdpPort = await freePort();
    personalProc = launchElectron(
      'personal',
      ['--edition=personal', `--remote-debugging-port=${personalCdpPort}`],
      {
        BBA_USER_DATA_DIR: personalUserData,
        BBA_SIMPLE_UI: '1',
      },
    );
    const personalPage = await waitForCdpTarget(personalCdpPort, 'simple-ui/index.html', 25000);
    const personalCdp = new CdpClient(personalPage.webSocketDebuggerUrl);
    await personalCdp.connect();
    await personalCdp.send('Runtime.enable');
    for (let i = 0; i < 40; i += 1) {
      const ready = await personalCdp.eval('document.readyState === "complete" && Boolean(document.getElementById("edition-badge-pill"))').catch(() => false);
      if (ready) break;
      await new Promise(r => setTimeout(r, 150));
    }
    for (let i = 0; i < 20; i += 1) {
      const badge = await personalCdp.eval('document.getElementById("edition-badge-pill")?.textContent || ""');
      if (badge.includes('个人版')) break;
      await new Promise(r => setTimeout(r, 150));
    }
    const personalBadge = await personalCdp.eval('document.getElementById("edition-badge-pill").textContent');
    assert.equal(personalBadge, '个人版');

    // Verify Settings modal opens and closes cleanly via #settings-close and #titlebar-back
    await personalCdp.eval(`(() => {
      document.getElementById('settings-gear').click();
      return true;
    })()`);
    assert.equal(await personalCdp.eval('!document.getElementById("settings-page").hidden'), true);
    assert.equal(await personalCdp.eval('!document.getElementById("titlebar-back").disabled'), true);
    await personalCdp.eval(`(() => {
      document.getElementById('settings-close').click();
      return true;
    })()`);
    assert.equal(await personalCdp.eval('document.getElementById("settings-page").hidden'), true);
    assert.equal(await personalCdp.eval('document.activeElement?.id'), 'prompt');

    await personalCdp.eval(`(() => {
      document.getElementById('settings-gear').click();
      document.getElementById('titlebar-back').click();
      return true;
    })()`);
    assert.equal(await personalCdp.eval('document.getElementById("settings-page").hidden'), true);

    personalCdp.close();

    console.log(JSON.stringify({
      status: 'passed',
      verified: [
        'admin_console_exe_starts_server_and_creates_user_with_force_pwd_change',
        'managed_exe_opens_login_page_and_blocks_unauthenticated_ipc',
        'managed_exe_rejects_wrong_password_enforces_first_login_password_change_and_unlocks',
        'admin_kick_forces_managed_exe_back_to_login_page_immediately_via_sse',
        'personal_exe_opens_workbench_directly',
      ],
    }, null, 2));
  } finally {
    await Promise.all([stopChild(adminProc), stopChild(managedProc), stopChild(personalProc)]);
    try { fs.rmSync(workRoot, { recursive: true, force: true }); } catch {}
  }
}

main().catch(err => {
  console.error('MANAGED_E2E_FAILED:', err?.stack || err);
  process.exit(1);
});
