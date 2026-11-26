'use strict';
// Render synthetic data in an isolated, hidden window for layout review.
const { app, BrowserWindow, ipcMain } = require('electron');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-ui-visual-'));
app.setPath('userData', path.join(root, 'user-data'));
app.whenReady().then(async () => {
  ipcMain.handle('workbench', async (_event, kind) => {
    if (kind === 'workspaces-list') return { current_workspace_id: 'fixture', workspaces: [{ id: 'fixture', name: '示例工作区', path: root, exists: true }] };
    if (kind === 'tasks-list') return { tasks: [{ id: '18e1a3bd-9dca-4eb9-9f3c-8c449b4c7701', title: '示例对话', workspace_id: 'fixture', lane_mode: 'source_only', status: 'created' }], next_offset: 1 };
    if (kind === 'task-bind') return { id: '18e1a3bd-9dca-4eb9-9f3c-8c449b4c7701' };
    if (kind === 'task-chat-history-load') return { state: 'available', turns: [] };
    if (kind === 'task-detail') return { task: { id: '18e1a3bd-9dca-4eb9-9f3c-8c449b4c7701', lane_mode: 'source_only', status: 'created' }, report: { state: 'incomplete', summary: '示例证据尚不完整。', structured_effect_assessment: { finding_tracks: { headline: 'needs_review', tracks: { code_risk: { verdict: 'risk_suspected', halves: { white_box: 'observed', black_box: 'not_performed' } }, site_exploitability: { verdict: 'exploit_unproven', halves: { white_box: 'not_performed', black_box: 'not_performed' } } } } } } };
    if (kind === 'conversations-list') return { state: 'available', conversations: [] };
    if (kind === 'isolation-status') return { cleanup_failed: false, supported: false };
    if (kind === 'dsh-state') return { running: true };
    if (kind === 'dsh-stop') return { stopped: true };
    if (kind === 'dsh-start') return { workspace_id: 'fixture' };
    throw Error(`fixture_unavailable:${kind}`);
  });
  const win = new BrowserWindow({ show: false, width: 1440, height: 900, webPreferences: { contextIsolation: true, sandbox: true, preload: path.join(__dirname, 'preload.cjs') } });
  await win.loadFile(path.join(__dirname, 'simple-ui', 'index.html'));
  await win.webContents.executeJavaScript(`document.querySelector('#sidebar-new-session').click();new Promise(r=>setTimeout(r,500))`);
  fs.writeFileSync(path.join(root, 'new-session.png'), (await win.webContents.capturePage()).toPNG());
  await win.webContents.executeJavaScript(`document.querySelector('#surface-toggle').click();new Promise(r=>setTimeout(r,100))`);
  fs.writeFileSync(path.join(root, 'workspace.png'), (await win.webContents.capturePage()).toPNG());
  await win.webContents.executeJavaScript(`(async()=>{const panel=document.querySelector('#task-detail');panel.textContent='';renderFindingTracks(panel,{headline:'needs_review',tracks:{code_risk:{verdict:'risk_suspected',halves:{white_box:'observed',black_box:'not_performed'}},site_exploitability:{verdict:'exploit_unproven',halves:{white_box:'not_performed',black_box:'not_performed'}}}});renderBoundary(panel,{}, {state:'incomplete',summary:'示例证据尚不完整。'});window.BBAPanel.open('evidence');await new Promise(r=>setTimeout(r,300))})()`);
  fs.writeFileSync(path.join(root, 'evidence.png'), (await win.webContents.capturePage()).toPNG());
  console.log(root);
  win.destroy(); app.quit();
}).catch(error => { console.error(error); app.exit(1); });
