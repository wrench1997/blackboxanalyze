'use strict';
// Isolated Electron + real preload and safeStorage; no user database is opened.
const { app, BrowserWindow, ipcMain, safeStorage } = require('electron');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const assert = require('node:assert/strict');
const { ConversationStore } = require('./conversation-store.cjs');
app.setPath('userData', fs.mkdtempSync(path.join(os.tmpdir(), 'bba-conversation-electron-')));

app.whenReady().then(async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-conversation-preload-'));
  const store = new ConversationStore(root, safeStorage);
  let failConversationSave = false;
  let legacyBindCalls = 0;
  let allowLegacyBind = false;
  let startedWorkspace = null;
  ipcMain.handle('workbench', async (_event, kind, data) => {
    if (kind === 'conversation-create') return store.create(data.workspace_id, data.turns);
    if (kind === 'conversation-load') return store.load(data.id);
    if (kind === 'conversation-save') {
      if (failConversationSave) throw Error('fixture_save_failed');
      return store.update(data.id, data.turns);
    }
    if (kind === 'conversations-list') return store.list();
    if (kind === 'tasks-list') return { tasks: [{ id: '18e1a3bd-9dca-4eb9-9f3c-8c449b4c7701',
      title: 'fixture legacy', workspace_id: 'fixture-workspace', status: 'created', lane_mode: 'source_only' }], next_offset: 1 };
    if (kind === 'workspaces-list') return { current_workspace_id: 'fixture-workspace', workspaces: [{ id: 'fixture-workspace', name: '示例', path: root, exists: true }, { id: 'fixture-other', name: '另一个', path: root, exists: true }] };
    if (kind === 'dsh-state') return { running: true };
    if (kind === 'dsh-stop') return { stopped: true };
    if (kind === 'dsh-start') { startedWorkspace = data.workspace_id; return { workspace_id: data.workspace_id }; }
    if (kind === 'task-bind') { legacyBindCalls++; if (!allowLegacyBind) throw Error('fixture_bind_failed'); return { id: data.id }; }
    if (kind === 'task-chat-history-load') return { state: 'available', turns: [{ role: 'user', content: 'legacy history' }] };
    if (kind === 'task-detail') return { task: { id: data.id, lane_mode: 'source_only', status: 'created' }, report: { state: 'incomplete' } };
    if (kind === 'read-local-file') {
      await new Promise(resolve => setTimeout(resolve, 200));
      return { content: 'old delayed file' };
    }
    if (kind === 'dsh-prompt') {
      const emit = event => win.webContents.send('workbench-event', { type: 'dsh', event: { sessionId: data.session_id, ...event } });
      setTimeout(() => { emit({ type: 'turn/start' }); emit({ type: 'tool/call', data: { name: 'bba_page_observations', callId: 'fixture-call', arguments: '{}' } }); emit({ type: 'tool/result', data: { callId: 'fixture-call', message: { isError: true, toolCallId: 'fixture-call' } } }); emit({ type: 'assistant/message', data: { message: { content: [{ type: 'text', text: 'fixture answer' }] } } }); emit({ type: 'turn/end', data: { reason: { kind: 'completed' } } }); }, 30);
      return { queued: true };
    }
    throw Error('fixture_unavailable');
  });
  const win = new BrowserWindow({ show: false, webPreferences: { contextIsolation: true, sandbox: true,
    preload: path.join(__dirname, 'preload.cjs') } });
  win.webContents.on('console-message', (_event, _level, message) => { if (message.includes('Uncaught')) console.error(message); });
  await win.loadFile(path.join(__dirname, 'simple-ui', 'index.html'));
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('#browser-reload').disabled`), true);
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('#browser-analyze').disabled`), true);
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('#browser-empty').textContent`), /导入暂不可用/);
  const result = await win.webContents.executeJavaScript(`(async()=>{
    const call=(method,params={})=>window.__TAURI__.core.invoke('dsh_request',{method,params});
    const created=await call('conversation-create',{workspaceId:'fixture-workspace',turns:[{role:'user',content:'fixture first'}]});
    await call('conversation-save',{id:created.id,turns:[{role:'user',content:'fixture revised'}]});
    const loaded=await call('conversation-load',{id:created.id});
    const list=await call('conversations-list');
    return {id:created.id,state:loaded.state,text:loaded.turns[0].content,workspace:loaded.workspace_id,title:list.conversations[0].title};
  })()`);
  assert.equal(result.state, 'available');
  assert.equal(result.text, 'fixture revised');
  assert.equal(result.workspace, 'fixture-workspace');
  assert.equal(result.title, 'fixture revised');
  assert.doesNotMatch(fs.readFileSync(store.file(result.id), 'utf8'), /fixture revised/);
  await win.webContents.executeJavaScript(`window.dispatchEvent(new Event('bba-conversations-changed'));new Promise(r=>setTimeout(r,100))`);
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('.workspace-items[data-workspace-id="fixture-workspace"]').innerText`), /fixture revised/);
  await win.webContents.executeJavaScript(`document.querySelector('#sidebar-new-session').click();new Promise(r=>setTimeout(r,100))`);
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('#new-workspace-select').value`), 'fixture-workspace');
  assert.equal(startedWorkspace, 'fixture-workspace');
  await win.webContents.executeJavaScript(`[...document.querySelectorAll('.workspace-toggle')].find(b=>b.textContent.includes('另一个')).click();new Promise(r=>setTimeout(r,200))`);
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('#new-workspace-select').value`), 'fixture-other');
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('#intro-title').textContent`), /另一个/);
  assert.equal(startedWorkspace, 'fixture-other');
  await win.webContents.executeJavaScript(`[...document.querySelectorAll('.workspace-toggle')].find(b=>b.textContent.includes('示例')).click();new Promise(r=>setTimeout(r,200))`);
  assert.equal(startedWorkspace, 'fixture-workspace');
  await win.webContents.executeJavaScript(`[...document.querySelectorAll('.workspace-toggle')].find(b=>b.textContent.includes('示例')).click();new Promise(r=>setTimeout(r,100))`);
  await win.webContents.executeJavaScript(`document.querySelector('#prompt').value='fixture user';document.querySelector('#composer').requestSubmit()`);
  await win.webContents.executeJavaScript(`new Promise(r=>setTimeout(r,350))`);
  const saved = await store.list();
  const uiConversation = saved.conversations.find(item => item.title === 'fixture user');
  assert.ok(uiConversation, 'submitted conversation was saved');
  assert.equal(uiConversation.workspace_id, 'fixture-workspace');
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('.independent-conversation .task-item[aria-current="true"] strong')?.textContent`), 'fixture user');
  assert.equal((await store.load(uiConversation.id)).turns.at(-1).content, 'fixture answer');
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('.turn-title').textContent`), /有步骤未完成/);
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('#onboard-task em').textContent`), '已打开');
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('#panel-context').textContent`), `对话 ${uiConversation.id.slice(0, 8)}`);
  await win.webContents.executeJavaScript(`window.BBAPanel.setRaw({previous:'old fixture'},'旧数据');document.querySelector('#task-detail').textContent='旧证据';window.BBAPanel.setEvidenceBadge('旧状态');window.dispatchEvent(new CustomEvent('bba-open-file',{detail:{path:'fixture'}}))`);
  await win.webContents.executeJavaScript(`document.querySelector('#sidebar-new-session').click();new Promise(r=>setTimeout(r,50))`);
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('#panel-context').textContent`), '新对话');
  assert.equal(await win.webContents.executeJavaScript(`document.querySelectorAll('.task-item[aria-current="true"]').length`), 0);
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('#task-detail').textContent`), /暂无证据/);
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('#evidence-badge').hidden`), true);
  await win.webContents.executeJavaScript(`window.BBAPanel.setTab('raw')`);
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('#raw-empty').hidden`), false);
  await win.webContents.executeJavaScript(`new Promise(r=>setTimeout(r,250))`);
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('#file-body').textContent`), '');
  await win.webContents.executeJavaScript(`[...document.querySelectorAll('.independent-conversation .task-item')].find(b=>b.querySelector('strong')?.textContent==='fixture user').click();new Promise(r=>setTimeout(r,150))`);
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('#transcript').innerText`), /fixture answer/);
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('.turn-title').textContent`), /有步骤未完成/);
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('.independent-conversation .task-item[aria-current="true"] strong')?.textContent`), 'fixture user');
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('#panel-context').textContent`), `对话 ${uiConversation.id.slice(0, 8)}`);
  failConversationSave = true;
  await win.webContents.executeJavaScript(`document.querySelector('.workspace-items .task-row:not(.independent-conversation) .task-item').click();new Promise(r=>setTimeout(r,150))`);
  assert.equal(legacyBindCalls, 0, 'failed save must not switch backend context');
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('#transcript').innerText`), /fixture answer/);
  failConversationSave = false;
  await win.webContents.executeJavaScript(`document.querySelector('.workspace-items .task-row:not(.independent-conversation) .task-item').click();new Promise(r=>setTimeout(r,150))`);
  assert.equal(legacyBindCalls, 1);
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('.independent-conversation .task-item[aria-current="true"] strong')?.textContent`), 'fixture user');
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('#transcript').innerText`), /fixture answer/);
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('#tasks-status').textContent`), /当前内容已保留/);
  failConversationSave = true;
  await win.webContents.executeJavaScript(`document.querySelector('#sidebar-new-session').click();new Promise(r=>setTimeout(r,150))`);
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('#transcript').innerText`), /fixture answer/);
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('#history-status').textContent`), /未能保存/);
  const openMenu = `(()=>{const row=[...document.querySelectorAll('.independent-conversation')].find(r=>r.querySelector('strong')?.textContent==='fixture revised');row.querySelector('.task-more').click()})()`;
  const choose = label => `([...document.querySelectorAll('.task-menu-item')].find(b=>b.textContent.includes(${JSON.stringify(label)}))).click()`;
  await win.webContents.executeJavaScript(openMenu);
  await win.webContents.executeJavaScript(choose('置顶会话'));
  await win.webContents.executeJavaScript(`new Promise(r=>setTimeout(r,150))`);
  assert.equal(await win.webContents.executeJavaScript(`JSON.parse(localStorage.getItem('bba-sidebar-v1')).pinned.includes(${JSON.stringify(result.id)})`), true);
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('.workspace-items[data-workspace-id="fixture-workspace"]').firstElementChild.innerText`), /fixture revised/);
  await win.webContents.executeJavaScript(openMenu);
  await win.webContents.executeJavaScript(choose('归档会话'));
  await win.webContents.executeJavaScript(`new Promise(r=>setTimeout(r,150))`);
  assert.equal(await win.webContents.executeJavaScript(`[...document.querySelectorAll('.independent-conversation strong')].some(e=>e.textContent==='fixture revised')`), false);
  assert.equal((await store.load(result.id)).state, 'available');
  await win.webContents.executeJavaScript(`document.querySelector('#workspace-archive').click();new Promise(r=>setTimeout(r,150))`);
  assert.equal(await win.webContents.executeJavaScript(`[...document.querySelectorAll('.independent-conversation strong')].some(e=>e.textContent==='fixture revised')`), true);
  await win.webContents.executeJavaScript(openMenu);
  await win.webContents.executeJavaScript(choose('恢复会话'));
  await win.webContents.executeJavaScript(`new Promise(r=>setTimeout(r,150))`);
  assert.equal(await win.webContents.executeJavaScript(`JSON.parse(localStorage.getItem('bba-sidebar-v1')).archived.includes(${JSON.stringify(result.id)})`), false);
  await win.webContents.executeJavaScript(`document.querySelector('#workspace-archive').click();new Promise(r=>setTimeout(r,150))`);
  await win.webContents.executeJavaScript(openMenu);
  await win.webContents.executeJavaScript(choose('重命名'));
  await win.webContents.executeJavaScript(`(()=>{const i=document.querySelector('.task-rename-input');i.value='renamed fixture';i.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}))})()`);
  await win.webContents.executeJavaScript(`new Promise(r=>setTimeout(r,150))`);
  assert.equal(await win.webContents.executeJavaScript(`JSON.parse(localStorage.getItem('bba-sidebar-v1')).titles[${JSON.stringify(result.id)}]`), 'renamed fixture');
  failConversationSave = false;
  allowLegacyBind = true;
  await win.webContents.executeJavaScript(`document.querySelector('.workspace-items .task-row:not(.independent-conversation) .task-item').click();new Promise(r=>setTimeout(r,200))`);
  assert.equal(legacyBindCalls, 2);
  assert.equal(await win.webContents.executeJavaScript(`document.querySelector('.task-row:not(.independent-conversation) .task-item[aria-current="true"] strong')?.textContent`), 'fixture legacy');
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('#panel-context').textContent`), /18e1a3bd/);
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('#transcript').textContent`), /legacy history/);
  assert.match(await win.webContents.executeJavaScript(`document.querySelector('#task-detail').textContent`), /对话详情/);
  await win.webContents.executeJavaScript(`(()=>{const row=[...document.querySelectorAll('.independent-conversation')].find(r=>r.querySelector('strong')?.textContent==='renamed fixture');row.querySelector('.task-more').click()})()`);
  await win.webContents.executeJavaScript(choose('重命名'));
  await win.webContents.executeJavaScript(`(()=>{const i=document.querySelector('.task-rename-input');i.value='discarded';i.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}))})()`);
  assert.equal(await win.webContents.executeJavaScript(`JSON.parse(localStorage.getItem('bba-sidebar-v1')).titles[${JSON.stringify(result.id)}]`), 'renamed fixture');
  fs.writeFileSync(path.join(root, 'result.json'), JSON.stringify({ status: 'passed', id: result.id }));
  console.log(`conversation preload verification passed: ${root}`);
  win.destroy(); app.quit();
}).catch(error => { console.error(error); app.exit(1); });
