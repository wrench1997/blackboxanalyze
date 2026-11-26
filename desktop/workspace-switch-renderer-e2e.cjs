'use strict';
// Electron renderer with real preload; the main-process requests are isolated fixtures.
const { app, BrowserWindow, ipcMain } = require('electron');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const os = require('node:os');
app.setPath('userData', fs.mkdtempSync(path.join(os.tmpdir(), 'bba-workspace-electron-')));

app.whenReady().then(async () => {
  let running = true, failStart = false, firstState = true;
  const calls = [];
  ipcMain.handle('workbench', async (_event, action, data) => {
    calls.push({ action, workspace: data?.workspace_id });
    if (action === 'dsh-state') {
      if (firstState) { firstState = false; await new Promise(resolve => setTimeout(resolve, 200)); }
      return { running };
    }
    if (action === 'dsh-stop') { running = false; return { stopped: true }; }
    if (action === 'dsh-start') {
      if (failStart) throw Error('workspace_directory_unavailable');
      running = true;
      return { workspace_id: data.workspace_id, model: 'fixture' };
    }
    if (action === 'workspaces-list') return { workspaces: [
      { id: 'a', name: '甲', exists: true }, { id: 'b', name: '乙', exists: true },
    ] };
    if (action === 'tasks-list') return { tasks: [], next_offset: null };
    if (action === 'isolation-status') return {};
    throw Error('fixture_unavailable');
  });
  const win = new BrowserWindow({ show: false, webPreferences: {
    contextIsolation: true, sandbox: true, preload: path.join(__dirname, 'preload.cjs'),
  } });
  await win.loadFile(path.join(__dirname, 'simple-ui', 'index.html'));
  await win.webContents.executeJavaScript(`new Promise(r => setTimeout(r, 20))`);
  await win.webContents.executeJavaScript(`window.dispatchEvent(new CustomEvent('bba-new-session', {detail:{workspace:{id:'missing',name:'已移除'}}}))`);
  await win.webContents.executeJavaScript(`new Promise(r => setTimeout(r, 350))`);
  const missing = await win.webContents.executeJavaScript(`({disabled:document.querySelector('#send').disabled,hint:document.querySelector('#new-workspace-hint').textContent})`);
  assert.equal(missing.disabled, true);
  assert.match(missing.hint, /工作区不可用/);
  await win.webContents.executeJavaScript(`document.querySelector('#prompt').value='unsent draft';window.dispatchEvent(new CustomEvent('bba-new-session', {detail:{workspace:{id:'a',name:'甲'}}}))`);
  await win.webContents.executeJavaScript(`new Promise(r => setTimeout(r, 350))`);
  const success = await win.webContents.executeJavaScript(`({disabled:document.querySelector('#send').disabled,hint:document.querySelector('#new-workspace-hint').textContent,draft:document.querySelector('#prompt').value})`);
  assert.equal(success.disabled, false);
  assert.match(success.hint, /已切换/);
  assert.equal(success.draft, 'unsent draft');
  assert.ok(calls.some(c => c.action === 'dsh-start' && c.workspace === 'a'));
  failStart = true;
  await win.webContents.executeJavaScript(`document.querySelector('#prompt').value='fixture draft';const select=document.querySelector('#new-workspace-select');select.value='b';select.dispatchEvent(new Event('change'))`);
  await win.webContents.executeJavaScript(`new Promise(r => setTimeout(r, 100))`);
  const failure = await win.webContents.executeJavaScript(`({disabled:document.querySelector('#send').disabled,draft:document.querySelector('#prompt').value,hint:document.querySelector('#new-workspace-hint').textContent})`);
  assert.equal(failure.disabled, true);
  assert.equal(failure.draft, 'fixture draft');
  assert.match(failure.hint, /切换失败：工作区文件夹不可用/);
  const stopCount = calls.filter(c => c.action === 'dsh-stop').length;
  await win.webContents.executeJavaScript(`window.dispatchEvent(new CustomEvent('bba-binding-pending',{detail:{pending:true}}));window.dispatchEvent(new CustomEvent('bba-new-session',{detail:{workspace:{id:'a',name:'甲'}}}))`);
  await win.webContents.executeJavaScript(`new Promise(r => setTimeout(r, 100))`);
  assert.equal(calls.filter(c => c.action === 'dsh-stop').length, stopCount);
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('#prompt').value`), 'fixture draft');
  assert.equal(await win.webContents.executeJavaScript(`!!document.querySelector('#intro')`), true);
  console.log('workspace renderer fixture: success and failure passed');
  win.destroy(); app.quit();
}).catch(error => { console.error(error); app.exit(1); });
