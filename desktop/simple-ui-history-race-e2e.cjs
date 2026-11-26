'use strict';
// Run with Electron, not Node. The task service is a fixture; preload, IPC, UI and
// Windows safeStorage are real. Each run retains its unique temporary evidence directory.
const { app, BrowserWindow, ipcMain, safeStorage } = require('electron');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { TaskChatHistoryStore } = require('./task-chat-history.cjs');
const taskA = '18e1a3bd-9dca-4eb9-9f3c-8c449b4c7701';
const taskB = '2e4a9d84-f75a-47bc-a6a5-a5f2d25d6342';
const taskC = '3e4a9d84-f75a-47bc-a6a5-a5f2d25d6342';
const taskD = '4e4a9d84-f75a-47bc-a6a5-a5f2d25d6342';

app.whenReady().then(async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'bba-history-race-'));
  const store = new TaskChatHistoryStore(root, safeStorage);
  await store.save(taskA, [{ role: 'user', content: 'fixture-history-A' }]);
  await store.save(taskB, [{ role: 'user', content: 'fixture-history-B' }]);
  await store.save(taskC, [{ role: 'user', content: 'fixture-history-C' }]);
  await store.save(taskD, [{ role: 'assistant', content: 'fixture interrupted', steps: [
    { kind: 'shell', label: '运行命令', detail: '', command: 'fixture', path: '', failed: false, status: 'missing' },
  ] }]);
  let writesToC = 0;
  let filingCalls = 0;
  let kernelRunning = false;
  let failContextReset = true;
  ipcMain.handle('workbench', async (_event, kind, data) => {
    if (kind === 'task-chat-history-load') {
      if (data.task_id === taskC) return { state: 'corrupt', turns: [], pending_prompt: null };
      if (data.task_id === taskA) await new Promise(resolve => setTimeout(resolve, 250));
      return store.load(data.task_id);
    }
    if (kind === 'task-chat-history-save') {
      if (data.task_id === taskC) writesToC++;
      if (data.task_id === taskB && data.turns.at(-1)?.content === 'fixture-order-one') {
        await new Promise(resolve => setTimeout(resolve, 150));
      }
      if (data.task_id === taskA && data.turns.some(turn => turn.content.includes('fixture-unsaved-A'))) {
        return { state: 'secure_storage_unavailable' };
      }
      return store.save(data.task_id, data.turns);
    }
    if (kind === 'tasks-list') return { tasks: [], next_offset: null };
    if (kind === 'workspaces-list') return { workspaces: [{ id: 'fixture-workspace', name: '示例工作区' }] };
    if (kind === 'workspace-attach-task') { filingCalls++; return { attached: true }; }
    if (kind === 'isolation-status') return { cleanup_failed: false };
    if (kind === 'dsh-state') return { running: kernelRunning };
    if (kind === 'dsh-stop') { kernelRunning = false; return { stopped: true }; }
    if (kind === 'dsh-start') { kernelRunning = true; return { workspace_id: data?.workspace_id ?? null, model: 'fixture' }; }
    if (kind === 'conversation-load') return { state: 'available', id: data.id, workspace_id: null,
      turns: [{ role: 'user', content: 'fixture independent conversation' }] };
    if (kind === 'conversation-save') return { state: 'saved' };
    if (kind === 'conversation-reset-context') {
      if (failContextReset) { failContextReset = false; throw Error('fixture_reset_failed'); }
      kernelRunning = false; return { reset: true };
    }
    throw new Error(`fixture_unavailable:${kind}`);
  });
  const window = new BrowserWindow({ show: false, width: 1100, height: 720,
    webPreferences: { contextIsolation: true, sandbox: true, preload: path.join(__dirname, 'preload.cjs') } });
  await window.loadFile(path.join(__dirname, 'simple-ui', 'index.html'));
  const result = await window.webContents.executeJavaScript(`(async () => {
    const first = switchToTask(${JSON.stringify(taskA)});
    await new Promise(resolve => setTimeout(resolve, 20));
    const loading = { disabled: document.querySelector('#send').disabled,
      message: document.querySelector('#history-status').textContent };
    const second = switchToTask(${JSON.stringify(taskB)});
    await Promise.all([first, second]);
    const header = document.querySelector('#bound-task').textContent;
    const fast = document.querySelector('#transcript').innerText;
    await switchToTask(${JSON.stringify(taskA)});
    const restoredA = document.querySelector('#transcript').innerText;
    document.querySelector('#prompt').value = 'draft-for-A';
    await switchToTask(${JSON.stringify(taskB)});
    const restoredB = document.querySelector('#transcript').innerText;
    addMessage('你', 'fixture-order-one', 'user-message');
    const saveOne = persistTranscript(${JSON.stringify(taskB)});
    addMessage('助手', 'fixture-order-two', 'assistant-message');
    const saveTwo = persistTranscript(${JSON.stringify(taskB)});
    await Promise.all([saveOne, saveTwo]);
    const initialDraftB = document.querySelector('#prompt').value;
    document.querySelector('#prompt').value = 'draft-for-B';
    await switchToTask(${JSON.stringify(taskA)});
    const restoredDraftA = document.querySelector('#prompt').value;
    await switchToTask(${JSON.stringify(taskB)});
    const restoredDraftB = document.querySelector('#prompt').value;
    await switchToTask(${JSON.stringify(taskA)});
    addMessage('你', 'fixture-unsaved-A', 'user-message');
    await switchToTask(${JSON.stringify(taskB)});
    const otherTaskWarning = document.querySelector('#history-status').textContent;
    await switchToTask(${JSON.stringify(taskA)});
    const unsavedA = document.querySelector('#transcript').innerText;
    const unsavedWarning = document.querySelector('#history-status').textContent;
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: {
      writeText: async text => { window.fixtureClipboard = text; }
    } });
    const copyButton = document.querySelector('#copy-unsaved');
    const copyVisible = !copyButton.hidden;
    copyButton.click();
    await new Promise(resolve => setTimeout(resolve, 0));
    const copied = window.fixtureClipboard;
    const copyFeedback = copyButton.textContent;
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: {
      writeText: async () => { throw new Error('fixture_clipboard_denied'); }
    } });
    copyButton.click();
    await new Promise(resolve => setTimeout(resolve, 0));
    const copyFailure = copyButton.textContent;
    await switchToTask(${JSON.stringify(taskB)});
    const otherCopyHidden = copyButton.hidden;
    document.querySelector('#sidebar-new-session').click();
    await new Promise(resolve => setTimeout(resolve, 100));
    const blockedNewSession = document.querySelector('#transcript').innerText;
    await switchToTask(${JSON.stringify(taskC)});
    const loadWarning = document.querySelector('#history-status').textContent;
    addMessage('你', 'fixture-unsaved-message', 'user-message');
    await switchToTask(${JSON.stringify(taskB)});
    document.querySelector('#sidebar-new-session').click();
    await new Promise(resolve => setTimeout(resolve, 200));
    const newSessionAfterReset = { id: chatTaskId, intro: !!document.querySelector('#intro') };
    await switchToTask(${JSON.stringify(taskB)});
    window.dispatchEvent(new CustomEvent('bba-open-independent',{detail:{id:'fixture-independent'}}));
    await new Promise(resolve => setTimeout(resolve, 250));
    const openedIndependent = { id: chatTaskId, text: document.querySelector('#transcript').innerText };
    await switchToTask(null);
    window.dispatchEvent(new CustomEvent('bba-new-session', { detail: {
      workspace: { id: 'fixture-workspace', name: '示例工作区' }
    } }));
    await new Promise(resolve => setTimeout(resolve, 20));
    const chosenWorkspace = document.querySelector('#new-workspace-select').value;
    await switchToTask(${JSON.stringify(taskD)});
    const missingStatus = document.querySelector('.turn-step .step-status')?.textContent;
    await persistTranscript(${JSON.stringify(taskD)});
    await switchToTask(${JSON.stringify(taskB)});
    return { header, fast, restoredA, restoredB, initialDraftB, restoredDraftA, restoredDraftB,
      otherTaskWarning, unsavedA, unsavedWarning, copyVisible, copied, copyFeedback, copyFailure, otherCopyHidden, chosenWorkspace,
      blockedNewSession, loadWarning, loading, missingStatus, newSessionAfterReset, openedIndependent };
  })()`);
  assert.match(result.header, /2e4a9d84/);
  assert.equal(result.loading.disabled, true);
  assert.match(result.loading.message, /正在读取/);
  assert.match(result.fast, /fixture-history-B/);
  assert.doesNotMatch(result.fast, /fixture-history-A/);
  assert.match(result.restoredA, /fixture-history-A/);
  assert.match(result.restoredB, /fixture-history-B/);
  assert.equal(result.initialDraftB, '');
  assert.equal(result.restoredDraftA, 'draft-for-A');
  assert.equal(result.restoredDraftB, 'draft-for-B');
  assert.match(result.otherTaskWarning, /其他任务有未保存/);
  assert.match(result.unsavedA, /fixture-unsaved-A/);
  assert.match(result.unsavedWarning, /尚未保存/);
  assert.equal(result.copyVisible, true);
  assert.match(result.copied, /fixture-unsaved-A/);
  assert.doesNotMatch(result.copied, /fixture-history-B/);
  assert.equal(result.copyFeedback, '已复制');
  assert.match(result.copyFailure, /复制失败/);
  assert.equal(result.otherCopyHidden, true);
  assert.equal(result.chosenWorkspace, 'fixture-workspace');
  assert.equal(result.missingStatus, '未收到结果');
  assert.equal(result.newSessionAfterReset.id, null);
  assert.equal(result.newSessionAfterReset.intro, true);
  assert.equal(result.openedIndependent.id, null);
  assert.match(result.openedIndependent.text, /fixture independent conversation/);
  assert.equal((await store.load(taskD)).turns[0].steps[0].status, 'missing');
  assert.equal(filingCalls, 0, 'opening an existing task must not move it to the selected workspace');
  assert.match(result.blockedNewSession, /未新建会话/);
  assert.match(result.loadWarning, /不会自动保存/);
  assert.equal(writesToC, 0);
  assert.equal((await store.load(taskC)).turns[0].content, 'fixture-history-C');
  assert.equal((await store.load(taskA)).turns[0].content, 'fixture-history-A');
  assert.equal((await store.load(taskB)).turns.at(-1).content, 'fixture-order-two');
  assert.doesNotMatch(fs.readFileSync(store.file(taskA), 'utf8'), /fixture-history-A/);
  fs.writeFileSync(path.join(root, 'result.json'), JSON.stringify({ status: 'passed', ...result }, null, 2));
  console.log(`History race verification passed; evidence: ${root}`);
  app.quit();
}).catch(error => { console.error(error); app.exit(1); });
