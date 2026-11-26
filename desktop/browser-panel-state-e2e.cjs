'use strict';
// Isolated renderer/webview and a synthetic loopback page; no user browser or target.
const { app, BrowserWindow, ipcMain } = require('electron');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');
const assert = require('node:assert/strict');
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-browser-panel-'));
app.setPath('userData', path.join(root, 'user-data'));

app.whenReady().then(async () => {
  const server = http.createServer((_req, res) => { res.writeHead(200, { 'content-type': 'text/html' }); res.end('<title>fixture</title><p>Local fixture</p>'); });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  let win;
  try {
    ipcMain.handle('workbench', async (_event, action) => {
      if (action === 'browser-view-ready' || action === 'bounds') return { ok: true };
      if (action === 'workspaces-list') return { workspaces: [] };
      if (action === 'tasks-list') return { tasks: [], next_offset: 0 };
      if (action === 'conversations-list') return { state: 'available', conversations: [] };
      if (action === 'isolation-status') return { cleanup_failed: false, supported: false };
      throw Error('fixture_unavailable');
    });
    win = new BrowserWindow({ show: false, webPreferences: { contextIsolation: true, sandbox: true, webviewTag: true, preload: path.join(__dirname, 'preload.cjs') } });
    await win.loadFile(path.join(__dirname, 'simple-ui', 'index.html'));
    const js = code => win.webContents.executeJavaScript(code);
    assert.equal(await js(`document.querySelector('#browser-reload').disabled`), true);
    win.webContents.send('workbench-event', { type: 'browser-view-create', data: { partition: `bba-fixture-${Date.now()}`, generation: 1 } });
    const deadline = Date.now() + 15000;
    while (!(await js(`Boolean(document.querySelector('#target-webview')?.getWebContentsId?.())`).catch(() => false))) {
      assert.ok(Date.now() < deadline, 'webview did not become ready');
      await new Promise(resolve => setTimeout(resolve, 50));
    }
    await js(`document.querySelector('#target-webview').loadURL(${JSON.stringify(`http://127.0.0.1:${server.address().port}/`)})`);
    while (!(await js(`!document.querySelector('#browser-reload').disabled`))) {
      assert.ok(Date.now() < deadline, 'navigation state did not update');
      await new Promise(resolve => setTimeout(resolve, 50));
    }
    assert.equal(await js(`document.querySelector('#browser-analyze').disabled`), false);
    assert.equal(await js(`document.querySelector('#browser-empty').hidden`), true);
    win.webContents.send('workbench-event', { type: 'browser-view-remove', data: { generation: 1 } });
    while (!(await js(`document.querySelector('#browser-reload').disabled`))) {
      assert.ok(Date.now() < deadline, 'removal state did not update');
      await new Promise(resolve => setTimeout(resolve, 50));
    }
    assert.equal(await js(`document.querySelector('#browser-analyze').disabled`), true);
    assert.equal(await js(`document.querySelector('#browser-empty').hidden`), false);
    fs.writeFileSync(path.join(root, 'result.json'), JSON.stringify({ status: 'passed', initial: true, navigated: true, removed: true }));
    console.log(`browser panel state verification passed: ${root}`);
  } finally {
    if (win && !win.isDestroyed()) win.destroy();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
  app.quit();
}).catch(error => { console.error(error); app.exit(1); });
