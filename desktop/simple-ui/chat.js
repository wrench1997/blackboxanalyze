'use strict';
/**
 * 对话主流程：连接、发送、审批、工具卡、流式文字和轨迹。
 * 业务判断（证据是否成立）不在这里，这里只负责把内核事件如实呈现。
 */
const config = window.BBA_UI_CONFIG;
const model = window.BBAEventModel;
const api = window.__TAURI__;
// The kernel connects automatically; there is no connect button any more.
const connect = { disabled: false, textContent: '', addEventListener(){}, click(){} };
const state = document.getElementById('dsh-state');
const composerState = document.getElementById('composer-state');
const form = document.getElementById('composer');
const prompt = document.getElementById('prompt');
const send = document.getElementById('send');
const stopTurn = document.getElementById('stop-turn');
const transcript = document.getElementById('transcript');
const intro = document.getElementById('intro');
const jumpLatest = document.getElementById('jump-latest');
let followTranscript = true;
// The composer grows with the text instead of making the reader scroll a two-line box.
// This lives outside the bridge-connected branch on purpose: the field must behave the
// same whether or not a kernel is attached, and the first version was nested inside
// `else { ... }`, so with no bridge it never ran and the box stayed 50px forever.
// Height is reset to auto first so the measurement reflects the content, not the last
// height we set -- otherwise the field only ever grows and never shrinks back.
const PROMPT_MAX_HEIGHT = 168;
function autoGrowPrompt() {
  prompt.style.height = 'auto';
  const next = Math.min(prompt.scrollHeight, PROMPT_MAX_HEIGHT);
  prompt.style.height = next + 'px';
  prompt.style.overflowY = prompt.scrollHeight > PROMPT_MAX_HEIGHT ? 'auto' : 'hidden';
}
prompt.addEventListener('input', autoGrowPrompt);
autoGrowPrompt();
function updateTranscriptPosition() {
  if (followTranscript) transcript.scrollTop = transcript.scrollHeight;
  if (jumpLatest) jumpLatest.hidden = followTranscript || transcript.scrollHeight <= transcript.clientHeight;
}
function followLatest() { followTranscript = true; updateTranscriptPosition(); }
transcript.addEventListener('scroll', () => {
  followTranscript = transcript.scrollHeight - transcript.clientHeight - transcript.scrollTop <= 48;
  if (jumpLatest) jumpLatest.hidden = followTranscript;
});
jumpLatest?.addEventListener('click', followLatest);
const stopRun = document.getElementById('stop-run');
const boundTask = document.getElementById('bound-task');
const trace = window.BBATrace ? window.BBATrace.store : null;
let connected = false;
let busy = false;
let lastConnectError = '';
let runGeneration = 0;
// True between "the user stopped waiting" and the abandoned turn's own turn/end. Events
// that arrive in that window belong to work nobody is watching any more.
let abandonedTurn = false;
let assistantText = '';
let streamCard = null;
let turnGroup = null;
let turnHadOutput = false;
const approvals = new Map();
const userQuestions = new Map();
const toolNames = new Map();
const toolCards = new Map();
let sessionId = `tauri-${crypto.randomUUID()}`;
// The host command module needs the same session id: on the kernel side the session id
// IS the agent id, and `commands.list(agent)` / `commands.execute(agent, ...)` are
// addressed by it. Kept in one place so the two cannot drift.
window.__BBA_SESSION_ID__ = sessionId;
let savedConnection = null;
let activeConnection = null;
let resolvedModel = '';
let kernelWorkspaceId = null;
// Set while a start request is in flight, so a late exit from the previous kernel
// cannot be mistaken for the current one dying.
let connecting = null;
let permissionFacts = {};
const permissionSummary = document.getElementById('permission-summary');
const permissionObserved = document.getElementById('permission-observed');
const permissionMode = document.getElementById('permission-mode');
// The kernel reads its preset from DSH_PERMISSION_MODE at start, so the chosen mode has
// to travel with the start request; changing it later needs a reconnect.
function startRequest(base) {
  const mode = permissionMode && permissionMode.value;
  const agentMode = readAgentMode();
  // 小脑配置：ds-only 不下发；dual / rj-only 下发 RJ 地址与模型。
  // 函数在模式段定义之前声明，但只在运行时被调用，届时模式段已执行完毕。
  let cerebellum = {};
  const cere = typeof effectiveCerebellum === 'function' ? effectiveCerebellum() : null;
  if (cere && cere.baseUrl) {
    cerebellum = {
      cerebellum_base_url: cere.baseUrl,
      ...(cere.model ? { cerebellum_model: cere.model } : {}),
    };
  }
  return { ...(base || {}), ...cerebellum, agent_mode: agentMode,
    ...(mode ? { permission_mode: mode } : {}),
    ...(kernelWorkspaceId && !chatTaskId && !taskSwitchTarget ? { workspace_id: kernelWorkspaceId } : {}) };
}

function renderPermissionFacts() {
  const modes = { 'workspace-write': '工作区内修改', 'danger-full-access': '完全访问', 'read-only': '只读' };
  const approvals = { ask: '需要时询问', never: '不询问' };
  // The dropdown is the control; the kernel's report is what confirms it took effect.
  // They can disagree for one turn after a switch, so the label says which is which.
  if (permissionMode) permissionMode.dataset.mode = permissionMode.value;
  if (typeof permissionFacts.preset !== 'string' || !permissionFacts.preset ||
      !Object.hasOwn(modes, permissionFacts.mode) || !Object.hasOwn(approvals, permissionFacts.policy)) {
    if (permissionSummary) permissionSummary.textContent = '权限';
    if (permissionObserved) permissionObserved.textContent = '等待内核报告完整的会话权限状态。';
    return;
  }
  permissionSummary.textContent = '权限';
  permissionObserved.textContent = `内核已报告：${modes[permissionFacts.mode]}；审批：${approvals[permissionFacts.policy]}。`;
}

function shortId(id) { return typeof id === 'string' && id ? id.slice(0, 8) : ''; }
// Which row is running right now. The strip at the top already says 处理中, but the
// operator is looking at the list: the row that is working should say so there, and it
// should stop saying so the moment the turn ends.
function paintRunningRow() {
  // Which row is running is also data: the row may not exist yet (a fresh conversation
  // has no row), and it may be rebuilt while the turn runs.
  const id = chatTaskId || independentSession?.id || null;
  for (const [key, state] of [...rowStates]) {
    if (state === 'running' && key !== id) rowStates.delete(key);
  }
  if (id) {
    if (busy) rowStates.set(id, 'running');
    else if (rowStates.get(id) === 'running') rowStates.delete(id);
  }
  repaintRowStates();
}

function setBusy(value) {
  busy = value;
  paintRunningRow();
  syncComposerSendHint();
  window.dispatchEvent(new CustomEvent('bba-busy', { detail: { busy } }));
}
const COMPACT_KEY = 'bba.tauri.compact.v1';
const COMPACT_CHOICES = [50, 60, 70, 80, 90];
const COMPACT_DEFAULT = 90;
const STEER_MODE_KEY = 'bba.tauri.steerMode.v1';
const STEER_MODE_CHOICES = ['steer', 'followup'];
const STEER_MODE_DEFAULT = 'steer';
const backgroundBusySessions = new Map();
let queuedFollowups = [];
let queueCollapsed = false;
const queueDock = document.getElementById('queue-dock');
let activeGoal = null;
let goalEditing = false;
let goalActionBusy = false;
const goalDock = document.getElementById('goal-dock');
let modelContextWindow = null;
let observedUsageTokens = 0;
let autoCompactTriggeredAtTurn = -1;
let autoCompactInFlight = false;
let turnCounter = 0;

function resetSession() {
  sessionId = `tauri-${crypto.randomUUID()}`;
  window.__BBA_SESSION_ID__ = sessionId;
  permissionFacts = {}; renderPermissionFacts();
  assistantText = '';
  streamCard = null;
  turnGroup = null;
  turnHadOutput = false;
  queuedFollowups = [];
  if (typeof renderQueueDock === 'function') renderQueueDock();
  activeGoal = null;
  goalEditing = false;
  goalActionBusy = false;
  if (typeof renderGoalDock === 'function') renderGoalDock();
  observedUsageTokens = 0;
  autoCompactTriggeredAtTurn = -1;
  autoCompactInFlight = false;
  if (typeof updateContextMeter === 'function') updateContextMeter();
  toolNames.clear();
  toolCards.clear();
  if (trace) trace.begin(sessionId);
}
resetSession();

// Declared before the new-session handler uses them: a `let` further down is in the temporal
// dead zone until its line runs, and the handler would throw on the first click.
let chatTaskId = null;   // tasks.js owns the binding; this is the transcript's copy
let transcriptMessages = [];   // { role, content } for the bound task, in order
let renderedTaskId = null;
let taskSwitchGeneration = 0;
let taskSwitchTarget = null;
let historyWritable = false;
let historyLoading = false;
let taskBindingPending = false;
let conversationSwitchPending = false;
let independentSession = { id: null, queue: Promise.resolve(), workspaceId: null };
// Drafts are scoped to the conversation currently shown, and live only in memory.
// They are not persisted with the task history or silently submitted.
const taskDrafts = new Map();
let draftTaskId = null;
// Keep unsaved turns in this window if secure storage or the task service fails.
const unsavedTranscripts = new Map();
const historySaves = new Map();
const historyStatus = document.getElementById('history-status');
const copyUnsaved = document.getElementById('copy-unsaved');
function showHistoryStatus(message) {
  if (!historyStatus) return;
  historyStatus.textContent = message;
  historyStatus.hidden = !message;
  if (copyUnsaved) {
    copyUnsaved.hidden = !chatTaskId || !unsavedTranscripts.has(chatTaskId);
    copyUnsaved.textContent = '复制未保存的对话';
  }
}
copyUnsaved?.addEventListener('click', async () => {
  if (!chatTaskId || !unsavedTranscripts.has(chatTaskId)) return;
  const turns = renderedTaskId === chatTaskId ? transcriptSnapshot() : unsavedTranscripts.get(chatTaskId).turns;
  if (!turns.length) return;
  const text = [`任务 ${chatTaskId} · 未保存的对话`, ...turns.map(turn => {
    const steps = (turn.steps || []).map(step => [step.label, step.command, step.detail].filter(Boolean).join('\n')).join('\n');
    return [`【${turn.role === 'user' ? '你' : '助手'}】`, steps, turn.content].filter(Boolean).join('\n');
  })].join('\n\n');
  try {
    if (!navigator.clipboard?.writeText) throw new Error('clipboard_unavailable');
    await navigator.clipboard.writeText(text);
    copyUnsaved.textContent = '已复制';
  } catch { copyUnsaved.textContent = '复制失败，请手动选择对话内容'; }
});
let selectedWorkspace = null;
let selectedWorkspaceAvailable = true;
let workspaceSelectionGeneration = 0;
const newWorkspacePanel = document.getElementById('new-session-workspace');
const newWorkspaceSelect = document.getElementById('new-workspace-select');
const introTitle = document.getElementById('intro-title');
const workspaceHint = document.getElementById('new-workspace-hint');
window.addEventListener('bba-workspace-selected', event => {
  const workspace = event.detail?.workspace;
  if (!workspace?.id) return;
  if (document.body.classList.contains('new-session-view')) void prepareNewWorkspace(workspace);
  else selectedWorkspace = workspace;
});
window.addEventListener('bba-workspace-default', event => {
  if (event.detail?.workspace?.id) {
    selectedWorkspace = event.detail.workspace;
    if (document.body.classList.contains('new-session-view') && !newWorkspaceSelect?._workspaces?.length) {
      void prepareNewWorkspace(selectedWorkspace);
    }
  }
});
window.addEventListener('bba-workspace-updated', event => {
  const workspace = event.detail?.workspace;
  if (!workspace?.id) return;
  if (selectedWorkspace?.id === workspace.id) {
    if (document.body.classList.contains('new-session-view')) void prepareNewWorkspace(workspace);
    else selectedWorkspace = workspace;
  }
});
window.addEventListener('bba-workspace-deleted', event => {
  const deletedId = event.detail?.id;
  if (!deletedId) return;
  if (selectedWorkspace?.id === deletedId) {
    selectedWorkspace = null;
    if (document.body.classList.contains('new-session-view')) void prepareNewWorkspace(null);
    else status(state.textContent, connected);
  }
});
if (document.body.classList.contains('new-session-view')) void prepareNewWorkspace(selectedWorkspace);
function paintNewWorkspace(workspace) {
  selectedWorkspace = workspace || null;
  if (introTitle) introTitle.textContent = workspace ? `在 ${workspace.name} 开始新会话` : '开始新会话';
  status(state.textContent, connected);
}
async function prepareNewWorkspace(workspace) {
  const generation = ++workspaceSelectionGeneration;
  paintNewWorkspace(workspace);
  if (!newWorkspaceSelect) return;
  newWorkspaceSelect.disabled = true;
  try {
    const result = await request('workspaces-list');
    if (generation !== workspaceSelectionGeneration) return;
    const list = Array.isArray(result?.workspaces) ? result.workspaces : [];
    newWorkspaceSelect.replaceChildren(new Option('未选择', ''));
    for (const item of list) {
      if (typeof item?.id !== 'string' || typeof item?.name !== 'string') continue;
      const option = new Option(item.name, item.id);
      option.disabled = item.exists === false;
      newWorkspaceSelect.add(option);
    }
    const requestedId = workspace?.id || result?.current_workspace_id;
    const matches = list.filter(item => item.id === requestedId && item.exists !== false);
    const selected = matches.length === 1 ? matches[0] : null;
    newWorkspaceSelect.value = selected?.id || '';
    selectedWorkspaceAvailable = !workspace || Boolean(selected);
    paintNewWorkspace(selected || workspace || null);
    if (!selectedWorkspaceAvailable && workspaceHint)
      workspaceHint.textContent = '所选工作区不可用，请重新选择一个有效工作区。';
    newWorkspaceSelect._workspaces = list;
    newWorkspaceSelect.disabled = false;
    if (selected) void applyNewWorkspace(selected);
  } catch {
    if (generation !== workspaceSelectionGeneration) return;
    newWorkspaceSelect.replaceChildren(new Option('无法读取工作区', ''));
    newWorkspaceSelect.disabled = true;
    selectedWorkspaceAvailable = !workspace;
    paintNewWorkspace(workspace || null);
    if (workspaceHint) workspaceHint.textContent = '无法读取工作区，请检查连接后重试。';
  }
}
newWorkspaceSelect?.addEventListener('change', () => {
  const workspace = (newWorkspaceSelect._workspaces || []).find(item => item.id === newWorkspaceSelect.value);
  selectedWorkspaceAvailable = true;
  paintNewWorkspace(workspace || null);
  if (workspace) void applyNewWorkspace(workspace);
});

async function applyNewWorkspace(workspace) {
  if (connecting) {
    if (workspaceHint) workspaceHint.textContent = '正在等待内核连接，然后切换工作区…';
    await connecting.catch(() => {});
    if (selectedWorkspace?.id === workspace?.id)
      return applyNewWorkspace(workspace);
    return;
  }
  if (!workspace?.id || chatTaskId || taskSwitchTarget || taskBindingPending || busy) {
    if (workspaceHint) workspaceHint.textContent = '当前无法切换工作区，请等待当前操作完成后重试。';
    return;
  }
  const targetSession = independentSession;
  if (connected && kernelWorkspaceId === workspace.id) {
    if (independentSession === targetSession && !targetSession.id && selectedWorkspace?.id === workspace.id)
      targetSession.workspaceId = workspace.id;
    return;
  }
  // When the kernel is already connected, switch the session's working directory in-process
  // via `session/working-directory/set` instead of killing and respawning `dsh.exe`.
  if (connected && workspace.path) {
    try {
      await request('dsh-call', { method: 'session/working-directory/set', params: { sessionId, path: workspace.path } });
      kernelWorkspaceId = workspace.id;
      if (independentSession === targetSession && !targetSession.id && selectedWorkspace?.id === workspace.id)
        targetSession.workspaceId = workspace.id;
      if (workspaceHint) workspaceHint.textContent = '已切换内核运行目录；不会自动移动已有任务。';
      status('内核已连接', true);
      return;
    } catch { /* fall back to process restart below if kernel call fails */ }
  }
  newWorkspaceSelect.disabled = true;
  if (workspaceHint) workspaceHint.textContent = '正在切换工作区…';
  connecting = (async () => {
    status('正在切换工作区', false);
    await request('stop');
    const selected = savedConnection ? { ...savedConnection } : null;
    const started = await request('start', { ...startRequest(selected), workspace_id: workspace.id });
    if (started?.workspace_id !== workspace.id || !(await request('state'))?.running)
      throw new Error('workspace_start_not_confirmed');
    kernelWorkspaceId = workspace.id;
    if (independentSession === targetSession && !targetSession.id && selectedWorkspace?.id === workspace.id)
      targetSession.workspaceId = workspace.id;
    activeConnection = selected;
    applyStartedContextWindow(started);
    status('内核已连接', true, started?.model);
    if (workspaceHint) workspaceHint.textContent = '已切换内核运行目录；不会自动移动已有任务。';
  })();
  try { await connecting; }
  catch (error) {
    kernelWorkspaceId = null;
    status('工作区切换失败', false);
    newWorkspaceSelect.value = '';
    paintNewWorkspace(null);
    const code = String(error);
    const reason = code.includes('workspace_directory_unavailable') ? '工作区文件夹不可用' :
      code.includes('workspace_not_found_or_ambiguous') ? '工作区不存在或登记重复' :
      code.includes('workspace_task_binding_active') ? '调查任务仍在绑定或切换' :
      code.includes('dsh_stop_unconfirmed') ? '旧内核尚未确认退出' :
      '内核未能连接';
    if (workspaceHint) workspaceHint.textContent = `切换失败：${reason}。输入已保留，请检查后重新选择。`;
  } finally { connecting = null; newWorkspaceSelect.disabled = false; }
}

async function resetLegacyConversation() {
  if (chatTaskId) {
    const previous = chatTaskId;
    const generation = taskSwitchGeneration;
    const switching = (async () => {
      historyLoading = true; status('正在切换对话', false);
      if (renderedTaskId === previous && transcriptSnapshot().length && !(await persistTranscript(previous)))
        throw new Error('conversation_save_failed');
      if (generation !== taskSwitchGeneration || taskBindingPending) throw new Error('conversation_context_changed');
      const result = await request('conversation-reset-context');
      if (!result?.reset) throw new Error('conversation_context_unconfirmed');
    })();
    connecting = switching;
    try { await switching; }
    catch {
      historyLoading = false;
      const actual = await request('state').catch(() => null);
      status(actual?.running ? '内核已连接' : '内核未连接', Boolean(actual?.running));
      connecting = null;
      return false;
    }
    connecting = null;
    historyLoading = false;
    renderedTaskId = null; // The transcript was saved before the context reset.
    clearBinding();
    await switchToTask(null);
    status('内核未连接', false);
    closeAllApprovals('对话已切换，审批未完成。');
  }
  return true;
}

window.addEventListener('bba-new-session', async event => {
  if (busy) {
    addMessage('未新建', '这一轮还在跑，等它结束再开新会话。', 'notice-message');
    return;
  }
  if ((taskSwitchTarget && taskSwitchTarget !== chatTaskId) || historyLoading || taskBindingPending || conversationSwitchPending || (connecting && chatTaskId)) {
    addMessage('未新建会话', '当前对话暂时无法安全切换，原内容已保留。', 'notice-message');
    return;
  }
  conversationSwitchPending = true; status(state.textContent, connected);
  try {
  const generation = taskSwitchGeneration;
  const workspace = event.detail && Object.prototype.hasOwnProperty.call(event.detail, 'workspace')
    ? event.detail.workspace : selectedWorkspace;
  if (!chatTaskId && !(await persistIndependentConversation())) {
    addMessage('未新建会话', '当前对话尚未保存，原内容已保留；请检查本机存储后重试。', 'notice-message');
    return;
  }
  if (generation !== taskSwitchGeneration || taskBindingPending) {
    addMessage('未新建会话', '对话状态已变化，请重试；原内容已保留。', 'notice-message');
    return;
  }
  if (!(await resetLegacyConversation())) {
    addMessage('未新建会话', '切换未完成，原对话和输入已保留。请检查当前操作后重试。', 'notice-message');
    return;
  }
  taskSwitchGeneration++;
  taskSwitchTarget = null;
  historyLoading = false;
  resetSession();
  independentSession = { id: null, queue: Promise.resolve(), workspaceId: null };
  window.dispatchEvent(new Event('bba-conversation-panel-reset'));
  window.dispatchEvent(new CustomEvent('bba-independent-context', { detail: { id: null } }));
  transcript.replaceChildren(intro);
  document.body.classList.add('new-session-view');
  if (newWorkspacePanel) newWorkspacePanel.hidden = false;
  void prepareNewWorkspace(workspace);
  followLatest();
  transcriptMessages = [];
  chatTaskId = null;
  renderedTaskId = null;
  historyWritable = false;
  showHistoryStatus('');
  if (intro) intro.hidden = false;
  // Keep an unsent draft when opening a new conversation; selecting a workspace
  // should not silently discard text the user has already typed.
  draftTaskId = null;
  prompt.focus();
  status(connected ? '内核已连接' : '内核未连接');
  if (!connected && !connecting) void connectKernel();
  } finally { conversationSwitchPending = false; status(state.textContent, connected); }
});

/* ---------- 侧栏任务绑定 ---------- */
// Each task keeps its own conversation. The transcript on screen belongs to the bound
// task: switching tasks saves what is there and restores the target task's history, so
// two investigations never share one scrollback.

function transcriptSnapshot() {
  // The whole transcript, in order: what was asked, every step that ran while answering it,
  // and the answer. The old version kept only the question and the answer, which meant a
  // reloaded conversation could not show how the answer was reached.
  const turns = [];
  let pendingSteps = null;
  const flushPendingSteps = () => {
    if (!pendingSteps) return;
    turns.push({ role: 'assistant', content: '', header: pendingSteps.header,
      meta: pendingSteps.meta, steps: pendingSteps.steps });
    pendingSteps = null;
  };
  for (const node of transcript.children) {
    if (node.classList.contains('chat-message')) {
      if (node.classList.contains('notice-message') || node.classList.contains('approval-message') || node.classList.contains('question-card') || node.classList.contains('streaming-message')) continue;
      const label = node.querySelector('.message-head > strong, strong')?.textContent || '';
      const body = typeof node.dataset.raw === 'string'
        ? node.dataset.raw
        : (node.querySelector('.message-body')?.textContent || node.querySelector('p')?.textContent || '');
      if (!body) continue;
      const role = label === '你' ? 'user' : 'assistant';
      // A tool group waiting for its assistant turn lands here. A user turn never takes it.
      if (role === 'user') flushPendingSteps();
      const attach = role === 'assistant' && pendingSteps;
      turns.push({ role, content: body,
        header: attach ? pendingSteps.header : '',
        meta: attach ? pendingSteps.meta : '',
        steps: attach ? pendingSteps.steps : [] });
      if (attach) pendingSteps = null;
      continue;
    }
    if (node.classList.contains('turn-group')) {
      // Two tool groups separated by a transient card (e.g. resolved question) must both survive.
      flushPendingSteps();
      // A tool group is the assistant's work, so it belongs to the assistant turn that
      // follows it. Attaching it to the preceding user turn would read as though the person
      // ran the commands.
      const steps = [...node.querySelectorAll('.turn-step')].map(row => ({
        kind: (row.className.match(/step-(\w+)/) || [])[1] || 'tool',
        label: row.querySelector('.step-name')?.textContent || '',
        detail: row.querySelector('.step-out')?.textContent || '',
        command: row.querySelector('.step-command')?.textContent || '',
        path: row.querySelector('.step-file')?.textContent || '',
        failed: row.classList.contains('step-failed'),
        status: ({ '已返回': 'returned', '未收到结果': 'missing', '进行中': 'missing', '等待回答': 'missing', '已接收': 'received' })[row.querySelector('.step-status')?.textContent] || undefined,
      }));
      if (!steps.length) continue;
      const header = node.querySelector('.turn-title')?.textContent || '';
      const meta = node.querySelector('.turn-meta')?.textContent || '';
      // Held until the assistant turn arrives; if none does, it becomes its own turn so the
      // work is never dropped.
      pendingSteps = { header, meta, steps };
      continue;
    }
  }
  // Work that never got an answer still has to survive: it is real, and dropping it would
  // make the record claim less happened than did.
  flushPendingSteps();
  return turns;
}

async function persistTranscript(taskId) {
  if (!taskId) return;
  const turns = transcriptSnapshot();
  if (!turns.length) return;
  const writable = historyWritable;
  const previous = historySaves.get(taskId) || Promise.resolve();
  const saving = previous.then(async () => {
    try {
      if (!writable) throw new Error('history_not_writable');
      const result = await request('task-chat-history-save', { task_id: taskId, turns });
      if (result?.state !== 'saved') throw new Error('history_not_saved');
      unsavedTranscripts.delete(taskId);
      if (chatTaskId === taskId && copyUnsaved) copyUnsaved.hidden = true;
      return true;
    } catch {
      unsavedTranscripts.set(taskId, { turns, writable });
      if (chatTaskId === taskId) showHistoryStatus('对话未能保存到本机；暂时保留在当前窗口，关闭后会丢失。');
      return false;
    }
  });
  historySaves.set(taskId, saving);
  try { return await saving; }
  finally { if (historySaves.get(taskId) === saving) historySaves.delete(taskId); }
}

function persistIndependentConversation() {
  if (chatTaskId || !independentSession) return Promise.resolve(true);
  const session = independentSession, turns = transcriptSnapshot();
  if (!turns.length) return Promise.resolve(true);
  session.queue = session.queue.then(async () => {
    const result = session.id
      ? await request('conversation-save', { id: session.id, turns })
      : await request('conversation-create', { workspace_id: session.workspaceId, turns });
    if (result?.state !== (session.id ? 'saved' : 'created')) throw new Error('conversation_not_saved');
    if (!session.id) session.id = result.id;
    if (independentSession === session) window.dispatchEvent(new CustomEvent('bba-independent-context', { detail: { id: session.id } }));
    window.dispatchEvent(new Event('bba-conversations-changed'));
    paintRunningRow();
    setTimeout(() => paintRunningRow(), 80);
    return true;
  }).catch(() => {
    if (independentSession === session) showHistoryStatus('对话未能保存，仅保留在当前窗口。');
    return false;
  });
  return session.queue;
}

// A historical conversation still requires a backend context switch. Save the independent
// transcript first and hold the same switch lock used by the other conversation entries.
// A legacy (task-bound) conversation opened during a turn is queued too.
//
// The independent path already did this, but this one only wrote "正在切换" and
// returned -- the click was dropped. From the operator's side that is the same
// button in the same list, so a switch that silently does nothing while the
// other one waits its turn reads as "switching sessions is broken". The queued
// callback is kept whole because opening a task is a closure over its id and
// workspace, not something that can be rebuilt from an id later.
const pendingLegacyOpen = { open: null };

window.BBAConversation = {
  async openLegacy(open) {
    if (busy || historyLoading || taskBindingPending || conversationSwitchPending || connecting ||
        (taskSwitchTarget && taskSwitchTarget !== chatTaskId)) {
      // A click during a turn is a request, not an error: remember it and let the
      // turn finish. Only the last click wins, matching the independent path.
      if (busy && typeof open === 'function') {
        pendingLegacyOpen.open = open;
        showHistoryStatus('正在切换；当前操作结束后打开。');
        return;
      }
      showHistoryStatus('正在切换；当前操作结束后打开。');
      return;
    }
    conversationSwitchPending = true;
    status(state.textContent, connected);
    try {
      if (!chatTaskId && !(await persistIndependentConversation())) {
        showHistoryStatus('当前对话未能保存，已保留在窗口中，请检查本机存储后重试。');
        return;
      }
      await open();
    } finally {
      conversationSwitchPending = false;
      status(state.textContent, connected);
    }
  },
};

// A switch that arrives while a turn is running is queued, not refused.
//
// The old path put a notice in the transcript ("未打开对话 / 请等待当前操作结束后再打开"),
// which had two problems: it told the operator to wait without saying what for, and
// because it was a transcript message it stayed there after the switch -- four clicks
// left four identical notices stacked above the conversation. The row itself is the
// right place to say "queued": it is where the click happened, it disappears with the
// row, and it can show progress instead of an instruction.
const pendingConversationOpen = { id: null, row: null };

// Row state lives in data, not on the element.
//
// The first version wrote `data-switch-state` onto the row and nothing else. Any list
// rebuild -- a task refresh, a workspace expand, a conversation save -- replaced every
// row, and the marker vanished with the element it was written on. So the operator
// clicked, saw 排队中, looked away, and it was gone.
//
// The map below is the truth; `applyRowState` paints it onto whatever rows exist now.
// Both row builders call it, so a rebuilt row comes back with its state already on it.
const rowStates = new Map();   // id -> 'pending' | 'running'

function applyRowState(row, id) {
  if (!row) return;
  const state = rowStates.get(id) || '';
  const button = row.querySelector('.task-item');
  const meta = row.querySelector('.task-meta');
  if (state === 'pending') {
    row.dataset.switchState = 'pending';
    if (button) button.setAttribute('aria-busy', 'true');
    if (meta) {
      if (!meta.dataset.original) meta.dataset.original = meta.textContent;
      meta.textContent = '排队中 · 当前操作结束后打开';
    }
  } else if (state === 'running') {
    row.dataset.runState = 'running';
    if (button) button.removeAttribute('aria-busy');
    if (meta && meta.dataset.original) { meta.textContent = meta.dataset.original; delete meta.dataset.original; }
  } else {
    delete row.dataset.switchState;
    delete row.dataset.runState;
    if (button) button.removeAttribute('aria-busy');
    if (meta && meta.dataset.original) { meta.textContent = meta.dataset.original; delete meta.dataset.original; }
  }
}

// Repaint every row that exists now. Called after a list rebuild.
function repaintRowStates() {
  for (const row of document.querySelectorAll('.task-row[data-conversation-id]')) {
    applyRowState(row, row.dataset.conversationId);
  }
}

function markConversationRow(id, state) {
  if (!id) return null;
  if (state) rowStates.set(id, state); else rowStates.delete(id);
  const row = [...document.querySelectorAll('.task-row[data-conversation-id]')]
    .find(item => item.dataset.conversationId === id);
  applyRowState(row, id);
  return row || null;
}

// The list builders call this through the event below; keeping the map here means a
// rebuild cannot lose a state, only repaint it.
window.BBARowState = { apply: applyRowState, repaint: repaintRowStates, get: id => rowStates.get(id) || '' };

function clearPendingConversationOpen() {
  if (pendingConversationOpen.id) markConversationRow(pendingConversationOpen.id, '');
  pendingConversationOpen.id = null;
  pendingConversationOpen.row = null;
}

// When the turn ends, open whatever the operator asked for while it was running.
window.addEventListener('bba-busy', event => {
  if (event.detail?.busy) return;
  // A queued task-bound open runs first: it is the click that carries a workspace
  // and a binding, and running it also clears the pending row marker.
  if (pendingLegacyOpen.open) {
    const open = pendingLegacyOpen.open;
    pendingLegacyOpen.open = null;
    // Deferred one tick so the busy=false state has propagated to every listener
    // before openLegacy re-checks its own guards.
    setTimeout(() => { void open(); }, 0);
    return;
  }
  if (!pendingConversationOpen.id) return;
  const id = pendingConversationOpen.id;
  clearPendingConversationOpen();
  window.dispatchEvent(new CustomEvent('bba-open-independent', { detail: { id } }));
});

window.addEventListener('bba-open-independent', async event => {
  const id = event.detail?.id;
  if (!id || (taskSwitchTarget && taskSwitchTarget !== chatTaskId) || historyLoading || taskBindingPending || conversationSwitchPending) {
    if (id && !conversationSwitchPending) {
      pendingConversationOpen.id = id;
      pendingConversationOpen.row = markConversationRow(id, 'pending');
    }
    return;
  }
  if (!chatTaskId && independentSession.id === id) return;
  conversationSwitchPending = true; historyLoading = true;
  let previousContextReset = false;
  const generation = taskSwitchGeneration;
  try {
    // If the outgoing conversation is actively running a turn, park its kernel session in
    // backgroundBusySessions instead of blocking conversation switching.
    if (busy && !chatTaskId) {
      if (assistantText.trim()) { addMessage('助手', assistantText.trim()); assistantText = ''; }
      finishToolGroup(true);
      finishStream();
      backgroundBusySessions.set(sessionId, { convId: independentSession.id || null });
      setBusy(false);
    }
    if (!chatTaskId && !(await persistIndependentConversation())) throw new Error('conversation_save_failed');
    const record = await request('conversation-load', { id });
    if (record?.state !== 'available') throw new Error('conversation_unavailable');
    let workspace = null;
    if (record.workspace_id) {
      const list = await request('workspaces-list');
      workspace = list?.workspaces?.find(item => item.id === record.workspace_id && item.exists !== false) || null;
    }
    if (generation !== taskSwitchGeneration || taskBindingPending) throw new Error('conversation_context_changed');
    if (chatTaskId) {
      if (!(await resetLegacyConversation())) throw new Error('conversation_context_unconfirmed');
      previousContextReset = true;
    }
    resetSession();
    independentSession = { id, queue: Promise.resolve(), workspaceId: record.workspace_id || null };
    window.dispatchEvent(new Event('bba-conversation-panel-reset'));
    window.dispatchEvent(new CustomEvent('bba-independent-context', { detail: { id } }));
    document.body.classList.remove('new-session-view');
    if (newWorkspacePanel) newWorkspacePanel.hidden = true;
    renderHistory(record.turns);
    showHistoryStatus('');
    clearPendingConversationOpen();
    if (workspace) paintNewWorkspace(workspace);
    // Sync kernel workspace or connection in the background so switching chats is instant (<20ms).
    void (async () => {
      try {
        if (workspace) await applyNewWorkspace(workspace);
        else if (!connected && !connecting) await connectKernel({ silent: true });
      } catch { /* status bar shows connection state */ }
    })();
  } catch {
    showHistoryStatus(previousContextReset
      ? '无法打开对话；上一条对话已保存，可从左侧重新打开。'
      : '无法打开对话，请检查工作区和本机存储；当前内容已保留。');
  }
  finally {
    conversationSwitchPending = false; historyLoading = false;
    status(connected ? '内核已连接' : state.textContent, connected);
  }
});

function renderHistory(turns) {
  transcript.textContent = '';
  for (const turn of turns) {
    // Steps first, then the words: that is the order they happened in, and it is how the
    // live transcript reads.
    if (Array.isArray(turn.steps) && turn.steps.length) {
      turnGroup = null;
      for (const step of turn.steps) {
        const row = addToolStep(step.kind, step.label, step.detail,
          { command: step.command, path: step.path, historical: true });
        if (step.failed) { row.classList.add('step-failed'); row.querySelector('.step-status').textContent = '未完成'; }
        else if (step.status) row.querySelector('.step-status').textContent = ({ returned: '已返回', missing: '未收到结果', received: '已接收' })[step.status] || '';
      }
      const restoredGroup = turnGroup;
      finishToolGroup();
      if (turn.header) restoredGroup.title.textContent = turn.header;
      if (turn.meta) restoredGroup.meta.textContent = turn.meta;
    }
    if (!turn.content) continue;
    const isUser = turn.role === 'user';
    const card = buildMessageCard(isUser ? '你' : '助手', turn.content, isUser ? 'user-message' : 'assistant-message');
    transcript.append(card);
  }
  followLatest();
  if (typeof updateContextMeter === 'function') updateContextMeter();
}

async function switchToTask(id) {
  const previous = chatTaskId;
  if (previous === id && taskSwitchTarget === id) return;
  const generation = ++taskSwitchGeneration;
  taskSwitchTarget = id;
  taskDrafts.set(draftTaskId, prompt.value);
  draftTaskId = id;
  prompt.value = taskDrafts.get(id) || '';
  // A previous request may still be loading: the visible transcript then belongs to an
  // older task, and must never be saved under the task that has not finished rendering.
  if (previous && renderedTaskId === previous) await persistTranscript(previous);
  if (generation !== taskSwitchGeneration) return;
  chatTaskId = id;
  workspaceSelectionGeneration++;
  document.body.classList.remove('new-session-view');
  if (newWorkspacePanel) newWorkspacePanel.hidden = true;
  renderedTaskId = null;
  historyWritable = false;
  historyLoading = Boolean(id);
  showHistoryStatus('');
  // Selecting an existing task must never refile it merely because the new-session screen
  // had another workspace selected. Task creation has no reviewed filing receipt yet.
  // The chip used to read `对话 · 98a9` — a truncated UUID, which tells nobody which
  // site they are looking at. The host is the identity a person actually holds.
  const chipLabel = id ? `${hostOfTask(id)} · ${shortId(id)}` : '新对话';
  boundTask.textContent = chipLabel;
  window.BBAPanel?.setContext(chipLabel);
  resetSession();
  transcriptMessages = [];
  transcript.textContent = '';
  if (!id) { status(state.textContent, connected); return; }
  showHistoryStatus('正在读取此任务的本机对话记录…');
  status(state.textContent, connected);
  let restored = 0;
  try {
    const cached = unsavedTranscripts.get(id);
    const history = cached ? { state: 'unsaved_in_memory', ...cached } :
      await request('task-chat-history-load', { task_id: id });
    if (generation !== taskSwitchGeneration) return;
    if ((history?.state === 'available' || history?.state === 'unsaved_in_memory') && Array.isArray(history.turns)) {
      historyWritable = history.state === 'available' || history.writable === true;
      showHistoryStatus(history.state === 'unsaved_in_memory'
        ? '此对话尚未保存，仅保留在当前窗口；关闭后会丢失。' : '');
      transcriptMessages = history.turns;
      renderHistory(history.turns);
      restored = history.turns.length;
    } else if (history?.state === 'missing') {
      historyWritable = true;
      showHistoryStatus('');
      transcript.textContent = '';
    } else {
      transcript.textContent = '';
      showHistoryStatus('无法读取此任务的本机对话记录。本轮不会自动保存，已有记录不会被覆盖。');
    }
  } catch {
    if (generation !== taskSwitchGeneration) return;
    transcript.textContent = '';
    showHistoryStatus('无法读取此任务的本机对话记录。本轮不会自动保存，已有记录不会被覆盖。');
  }
  if (generation !== taskSwitchGeneration) return;
  renderedTaskId = id;
  historyLoading = false;
  status(state.textContent, connected);
  if (!restored && historyWritable) {
    addMessage('新会话', `任务 ${shortId(id)} 的对话从这里开始。`, 'notice-message');
  }
  if (unsavedTranscripts.size && !unsavedTranscripts.has(id)) {
    const existing = historyStatus?.hidden ? '' : (historyStatus?.textContent || '');
    showHistoryStatus(`${existing}${existing ? ' ' : ''}其他任务有未保存的对话，仅保留在当前窗口；关闭后会丢失。`);
  }
}

window.addEventListener('bba-task-binding', event => {
  kernelWorkspaceId = null;
  void switchToTask(event.detail?.id || null);
});
window.addEventListener('bba-binding-pending', event => {
  taskBindingPending = Boolean(event.detail?.pending);
  const notice = document.getElementById('binding-status');
  if (notice) notice.hidden = !taskBindingPending;
  status(state.textContent, connected);
});
/**
 * Host for a task id, from the list already loaded in the sidebar.
 *
 * The chat layer does not fetch tasks itself; it reads the one the sidebar has, and
 * falls back to the short id when the task is not in the current page of the list.
 */
function hostOfTask(id) {
  try {
    const rows = document.querySelectorAll('.task-row[data-conversation-id]');
    for (const row of rows) {
      if (row.dataset.conversationId !== id) continue;
      const strong = row.querySelector('.task-item strong');
      if (!strong) break;
      // taskTitle renders `host · abcd`; take the host part.
      const text = strong.textContent || '';
      const cut = text.lastIndexOf(' · ');
      return cut > 0 ? text.slice(0, cut) : text;
    }
  } catch { /* fall through to the id */ }
  return shortId(id);
}

function clearBinding() {
  boundTask.textContent = '新对话';
  window.dispatchEvent(new Event('bba-binding-cleared'));
  window.BBAPanel?.setContext('新对话');
}

/* ---------- 模型连接设置 ---------- */
// Model settings live in the right-hand panel, opened from the sidebar gear.
// 设置是独立整页，不是右侧面板的一个 tab。侧栏 300px 装不下会继续长的设置项，
// 而且「打开设置」和「看证据」是两件事，不该抢同一块地方。
const settingsPage = document.getElementById('settings-page');
const settings = settingsPage;   // 旧名字保留：下面还有几处引用它

const titlebarBackBtn = document.getElementById('titlebar-back');
let titlebarBackPrevDisabled = titlebarBackBtn ? titlebarBackBtn.disabled : true;

function openSettings(section = 'model') {
  if (!settingsPage) return;
  if (settingsPage.hidden && titlebarBackBtn) {
    titlebarBackPrevDisabled = titlebarBackBtn.disabled;
    titlebarBackBtn.disabled = false;
    titlebarBackBtn.title = '返回对话 (Esc)';
  }
  settingsPage.hidden = false;
  selectSettingsSection(section);
  // 焦点落到第一个可编辑项，键盘用户不用再 Tab 一圈。
  const first = settingsPage.querySelector('.settings-section:not([hidden]) input');
  if (first) first.focus();
}

function closeSettings() {
  if (!settingsPage || settingsPage.hidden) return;
  settingsPage.hidden = true;
  if (titlebarBackBtn) {
    titlebarBackBtn.disabled = titlebarBackPrevDisabled;
    titlebarBackBtn.title = '后退';
  }
  if (prompt && !prompt.disabled) prompt.focus();
  else document.getElementById('settings-gear')?.focus();
}

function selectSettingsSection(section) {
  if (!settingsPage) return;
  const resolved = section === 'plugins' ? 're-plugins' : section;
  for (const button of settingsPage.querySelectorAll('.settings-nav-item')) {
    const active = button.dataset.section === resolved;
    button.setAttribute('aria-current', String(active));
    if (active) {
      const adv = button.closest('details.settings-nav-advanced');
      if (adv) adv.open = true;
    }
  }
  for (const view of settingsPage.querySelectorAll('.settings-section')) {
    view.hidden = view.dataset.section !== resolved;
  }
  settingsPage.querySelector('.settings-scroll').scrollTop = 0;
  window.dispatchEvent(new CustomEvent('bba-settings-section', { detail: { section: resolved } }));
}
window.BBAOpenSettings = openSettings;
// Frameless window controls. The title bar is the drag handle; these three are the
// only way to minimize, maximize or close, so they must always work.
for (const [id, action] of [['win-min', 'window-minimize'], ['win-max', 'window-maximize'], ['win-close', 'window-close']]) {
  document.getElementById(id)?.addEventListener('click', () => {
    window.__TAURI__.core.invoke('dsh_request', { method: action, params: {} }).catch(() => {});
  });
}

const settingsGear = document.getElementById('settings-gear');
if (settingsGear) settingsGear.addEventListener('click', () => openSettings('model'));

const rlhfStudioBtn = document.getElementById('rlhf-studio-btn');
const rlhfStudioStatus = document.getElementById('rlhf-studio-status');
if (rlhfStudioBtn) {
  rlhfStudioBtn.addEventListener('click', async () => {
    rlhfStudioBtn.textContent = '启动中...';
    rlhfStudioBtn.disabled = true;
    if (rlhfStudioStatus) rlhfStudioStatus.textContent = '正在启动内嵌 RLHF 训练服务并打开窗口…';
    try {
      const res = await window.workbench?.call?.('rlhf-open-studio');
      if (res?.__workbenchIpcError || !res?.ok) {
        throw new Error(res?.message || '打开训练台失败');
      }
      if (rlhfStudioStatus) rlhfStudioStatus.textContent = `已打开训练台：${res.url || 'http://127.0.0.1:8870/rlhf'}`;
    } catch (err) {
      console.error('Failed to open RLHF studio:', err);
      if (rlhfStudioStatus) rlhfStudioStatus.textContent = `启动失败：${err?.message || err}`;
    } finally {
      rlhfStudioBtn.disabled = false;
      rlhfStudioBtn.textContent = '打开 RLHF 训练台';
    }
  });
}

if (settingsPage) {
  document.getElementById('settings-close')?.addEventListener('click', closeSettings);
document.getElementById('settings-back-btn')?.addEventListener('click', closeSettings);
  titlebarBackBtn?.addEventListener('click', () => {
    if (!settingsPage.hidden) closeSettings();
  });
  settingsPage.addEventListener('pointerdown', event => {
    if (event.target === settingsPage) closeSettings();
  });
  settingsPage.addEventListener('click', event => {
    const item = event.target.closest('.settings-nav-item');
    if (item && item.dataset.section) selectSettingsSection(item.dataset.section);
  });
  // Esc 或 Alt+← 返回对话。只在设置页打开时拦截，否则会和命令面板抢键。
  document.addEventListener('keydown', event => {
    if (!settingsPage.hidden && (event.key === 'Escape' || (event.altKey && event.key === 'ArrowLeft'))) {
      event.preventDefault();
      closeSettings();
    }
  });
}

const modelUrl = document.getElementById('model-url');
const modelName = document.getElementById('model-name');
const modelNameCustom = document.getElementById('model-name-custom');
const settingsStatus = document.getElementById('settings-status');
const modelKey = document.getElementById('model-key');
const keyStatus = document.getElementById('key-status');
const modelOptions = document.getElementById('model-options');
let keyStatusGeneration = 0;
let modelProbeGeneration = 0;

const CUSTOM_MODEL_SENTINEL = '__custom__';

function createModelSelector(selectEl, customEl, defaults = []) {
  let knownModels = [...new Set(defaults.map(v => String(v || '').trim()).filter(Boolean))];
  const render = preferred => {
    if (!selectEl) return;
    if (selectEl.tagName !== 'SELECT') {
      if (typeof preferred === 'string') selectEl.value = preferred;
      return;
    }
    const target = typeof preferred === 'string' ? preferred.trim() : getValue();
    const items = [...knownModels];
    if (target && !items.includes(target)) items.unshift(target);
    selectEl.textContent = '';
    for (const id of items) {
      const opt = document.createElement('option');
      opt.value = id;
      opt.textContent = id;
      selectEl.append(opt);
    }
    const customOpt = document.createElement('option');
    customOpt.value = CUSTOM_MODEL_SENTINEL;
    customOpt.textContent = '手动输入其他模型…';
    selectEl.append(customOpt);
    if (target && items.includes(target)) {
      selectEl.value = target;
      if (customEl) customEl.hidden = true;
    } else if (items.length) {
      selectEl.value = items[0];
      if (customEl) customEl.hidden = true;
    } else {
      selectEl.value = CUSTOM_MODEL_SENTINEL;
      if (customEl) customEl.hidden = false;
    }
  };
  const getValue = () => {
    if (!selectEl) return '';
    if (selectEl.tagName !== 'SELECT') return String(selectEl.value || '').trim();
    if (selectEl.value === CUSTOM_MODEL_SENTINEL) return String(customEl?.value || '').trim();
    return String(selectEl.value || '').trim();
  };
  const setValue = value => {
    const clean = String(value || '').trim();
    if (customEl && clean) customEl.value = clean;
    render(clean);
  };
  const setOptions = models => {
    const current = getValue();
    const list = [...new Set((Array.isArray(models) ? models : []).map(v => String(v || '').trim()).filter(Boolean))];
    if (list.length) knownModels = list;
    const next = list.includes(current) ? current : (list[0] || current);
    render(next);
  };
  if (selectEl && selectEl.tagName === 'SELECT') {
    selectEl.addEventListener('change', () => {
      const isCustom = selectEl.value === CUSTOM_MODEL_SENTINEL;
      if (customEl) {
        customEl.hidden = !isCustom;
        if (isCustom) customEl.focus();
      }
    });
    render(defaults[0] || '');
  }
  return { getValue, setValue, setOptions };
}

// 小脑配置的 localStorage 键。模式逻辑（下方 agent-mode 段）与保存逻辑共用，
// 必须在任何引用之前定义，否则 const 暂时性死区会直接抛错。
const CEREBELLUM_KEY = 'bba.tauri.cerebellum.v1';

const mainModelSelector = createModelSelector(modelName, modelNameCustom, [
  config.dualBrain?.brain?.defaultName || 'DeepSeek-V4-Flash-0731',
]);

/* ---------- 智能体模式：仅 DS / DS+RJ 双脑 / 仅 RJ ---------- */
// 模式决定启动内核时用哪个模型当主脑、小脑工具指向谁：
// - ds-only：只有主脑 DS，小脑工具不可用；
// - dual：DS 主脑 + RJ 小脑（默认，与旧行为一致）；
// - rj-only：RJ_Model 直接当主脑跑对话，小脑工具也指向同一个 RJ，
//   用来单独观察 RJ 的训练效果，不被 DS 的推理掩盖。
const AGENT_MODE_KEY = 'bba.agentMode.v1';
const AGENT_MODES = ['ds-only', 'dual', 'rj-only'];
const AGENT_MODE_HINTS = {
  'ds-only': '仅 DeepSeek：主脑单独工作，代码复核小脑不启用。',
  dual: '双脑：DeepSeek 主导对话，RJ_Model 做代码复核小脑。',
  'rj-only': '仅 RJ_Model：RJ 直接跑对话（主脑），小脑工具也指向同一个 RJ，适合单独看小脑训练效果。',
};
const cerebellumUrlEl = document.getElementById('cerebellum-url');
const cerebellumNameEl = document.getElementById('cerebellum-name');
const cerebellumNameCustomEl = document.getElementById('cerebellum-name-custom');
const cerebellumKeyEl = document.getElementById('cerebellum-key');
const cerebellumOptionsEl = document.getElementById('cerebellum-options');
const cerebellumStatusEl = document.getElementById('cerebellum-status');
const cerebellumFieldsEl = document.getElementById('cerebellum-fields');
const agentModeHintEl = document.getElementById('agent-mode-hint');
const cerebellumSelector = createModelSelector(cerebellumNameEl, cerebellumNameCustomEl, [
  config.dualBrain?.cerebellum?.defaultName || 'RJ_Model',
]);

function readAgentMode() {
  try {
    const raw = JSON.parse(localStorage.getItem(AGENT_MODE_KEY) || 'null');
    return AGENT_MODES.includes(raw?.mode) ? raw.mode : 'dual';
  } catch { return 'dual'; }
}

function readCerebellumConfig() {
  try {
    const raw = JSON.parse(localStorage.getItem(CEREBELLUM_KEY) || 'null');
    return {
      baseUrl: typeof raw?.baseUrl === 'string' ? raw.baseUrl.trim() : '',
      model: typeof raw?.model === 'string' ? raw.model.trim() : '',
    };
  } catch { return { baseUrl: '', model: '' }; }
}

function paintAgentMode(mode) {
  const group = document.getElementById('agent-mode');
  if (group) {
    group.querySelectorAll('button[data-value]').forEach(btn => {
      btn.setAttribute('aria-checked', btn.dataset.value === mode ? 'true' : 'false');
    });
  }
  if (agentModeHintEl) agentModeHintEl.textContent = AGENT_MODE_HINTS[mode] || AGENT_MODE_HINTS.dual;
  // DS-only 时小脑字段整体禁用；其余两种模式都要能编辑 RJ 配置。
  if (cerebellumFieldsEl) {
    cerebellumFieldsEl.querySelectorAll('input, select, button').forEach(el => { el.disabled = mode === 'ds-only'; });
    cerebellumFieldsEl.style.opacity = mode === 'ds-only' ? '0.55' : '';
  }
  // 通知标题区双脑徽标刷新（state.js 读 agentMode 决定显示哪个模型名）。
  window.BBAWorkbench?.setAgentMode?.(mode);
}

function saveAgentMode(mode) {
  const next = AGENT_MODES.includes(mode) ? mode : 'dual';
  try { localStorage.setItem(AGENT_MODE_KEY, JSON.stringify({ mode: next })); } catch { /* 本次会话有效 */ }
  paintAgentMode(next);
  return next;
}

// 当前模式下启动内核要用的主脑连接：rj-only 时用 RJ 配置顶上主脑。
function effectiveMainConnection() {
  const mode = readAgentMode();
  if (mode === 'rj-only') {
    const cere = readCerebellumConfig();
    if (cere.baseUrl) return { baseUrl: cere.baseUrl, model: cere.model || cerebellumSelector.getValue() };
  }
  return savedConnection;
}

// 当前模式下小脑是否启用、指向哪里。ds-only 返回 null（不下发）。
function effectiveCerebellum() {
  const mode = readAgentMode();
  if (mode === 'ds-only') return null;
  const cere = readCerebellumConfig();
  const baseUrl = cere.baseUrl || (cerebellumUrlEl ? cerebellumUrlEl.value.trim() : '');
  const model = cere.model || cerebellumSelector.getValue();
  if (!baseUrl) return null;
  return { baseUrl, model };
}

{
  const group = document.getElementById('agent-mode');
  if (group) {
    group.addEventListener('click', event => {
      const button = event.target.closest('button[data-value]');
      if (!button) return;
      saveAgentMode(String(button.dataset.value || ''));
      settingsStatus.textContent = '智能体模式已切换，保存设置后生效。';
    });
    group.addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      const buttons = [...group.querySelectorAll('button[data-value]')];
      const index = buttons.findIndex(b => b.getAttribute('aria-checked') === 'true');
      const next = event.key === 'ArrowRight'
        ? Math.min(buttons.length - 1, index + 1) : Math.max(0, index - 1);
      if (next === index) return;
      event.preventDefault();
      buttons[next].focus();
      saveAgentMode(String(buttons[next].dataset.value || ''));
    });
  }
  // RJ 字段初始化为已保存的小脑配置；没有则按主脑网关地址推导一次（旧行为）。
  const cere = readCerebellumConfig();
  if (cerebellumUrlEl && cere.baseUrl) cerebellumUrlEl.value = cere.baseUrl;
  if (cere.model) cerebellumSelector.setValue(cere.model);
  document.getElementById('cerebellum-detect')?.addEventListener('click', () => {
    void probeProviderModels({
      urlEl: cerebellumUrlEl, keyEl: cerebellumKeyEl, optionsEl: cerebellumOptionsEl,
      selector: cerebellumSelector, buttonEl: document.getElementById('cerebellum-detect'),
    });
  });
  cerebellumUrlEl?.addEventListener('change', () => {
    void probeProviderModels({
      urlEl: cerebellumUrlEl, keyEl: cerebellumKeyEl, optionsEl: cerebellumOptionsEl,
      selector: cerebellumSelector, buttonEl: document.getElementById('cerebellum-detect'), quiet: true,
    });
  });
  paintAgentMode(readAgentMode());
}

function invalidateAddressResults() {
  keyStatusGeneration++;
  modelProbeGeneration++;
  modelOptions.textContent = '';
  modelOptions.hidden = true;
  keyStatus.textContent = '地址已更改，请确认此地址的密钥状态。';
}

try {
  const saved = JSON.parse(localStorage.getItem('bba.tauri.connection.v1') || 'null');
  if (saved && typeof saved.baseUrl === 'string' && typeof saved.model === 'string') {
    savedConnection = saved; modelUrl.value = saved.baseUrl; mainModelSelector.setValue(saved.model);
    settingsStatus.textContent = '已保存，启动时自动连接';
    window.BBAWorkbench && (window.BBAWorkbench.state.model = saved.model);
  }
} catch { settingsStatus.textContent = '无法读取已保存的设置'; }

// A connection saved by an earlier session (or by the Tauri build) lives in the
// Windows Credential Manager, not in this page's localStorage. Ask the main
// process for it so a configured machine reconnects on launch instead of making
// the operator click 连接内核 every time.
async function adoptSavedConnection() {
  try {
    const found = await window.__TAURI__.core.invoke('dsh_request', { method: 'model-connection', params: {} });
    if (found?.managed && typeof found.baseUrl === 'string') {
      savedConnection = { baseUrl: found.baseUrl, model: found.model || '' };
      modelUrl.value = found.baseUrl;
      if (found.model) mainModelSelector.setValue(found.model);
      settingsStatus.textContent = found.proxy_mode !== false
        ? '已由控制端统一代理托管模型服务'
        : '已由控制端统一下发模型服务';
      if (found.model) window.BBAWorkbench && (window.BBAWorkbench.state.model = found.model);
      return;
    }
    if (savedConnection) return;
    if (!found?.saved || typeof found.baseUrl !== 'string') return;
    savedConnection = { baseUrl: found.baseUrl, model: found.model || '' };
    modelUrl.value = found.baseUrl;
    if (found.model) mainModelSelector.setValue(found.model);
    settingsStatus.textContent = '已保存，启动时自动连接';
    if (found.model) window.BBAWorkbench && (window.BBAWorkbench.state.model = found.model);
    void probeProviderModels({
      urlEl: modelUrl,
      keyEl: modelKey,
      optionsEl: modelOptions,
      selector: mainModelSelector,
      buttonEl: document.getElementById('model-detect'),
      quiet: true,
    });
  } catch { /* no saved connection: the operator still configures one by hand */ }
}

window.addEventListener('bba-managed-model-updated', event => {
  const mm = event?.detail;
  if (!mm || !mm.enabled || !mm.model) return;
  const resolvedUrl = mm.resolved_base_url || mm.base_url || '';
  if (!resolvedUrl) return;
  savedConnection = { baseUrl: resolvedUrl, model: mm.model };
  modelUrl.value = resolvedUrl;
  mainModelSelector.setValue(mm.model);
  settingsStatus.textContent = mm.proxy_mode !== false
    ? '已由控制端统一代理托管模型服务'
    : '已由控制端统一下发模型服务';
  if (window.BBAWorkbench) window.BBAWorkbench.state.model = mm.model;
});

const presetRow = document.getElementById('model-presets');
if (presetRow) {
  for (const preset of config.presets || []) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'chip-button preset-card';
    button.dataset.role = preset.role || 'brain';
    button.title = preset.baseUrl;
    const titleEl = document.createElement('span');
    titleEl.className = 'preset-title';
    titleEl.textContent = preset.label;
    button.append(titleEl);
    if (preset.note) {
      const noteEl = document.createElement('small');
      noteEl.className = 'preset-note';
      noteEl.textContent = preset.note;
      button.append(noteEl);
    }
    button.addEventListener('click', () => {
      modelUrl.value = preset.baseUrl;
      if (preset.model) mainModelSelector.setValue(preset.model);
      invalidateAddressResults();
      modelName.focus();
      void refreshKeyStatus();
      void probeProviderModels({
        urlEl: modelUrl,
        keyEl: modelKey,
        optionsEl: modelOptions,
        selector: mainModelSelector,
        buttonEl: document.getElementById('model-detect'),
        quiet: true,
      });
    });
    presetRow.append(button);
  }
}

/* ---------- 代码复核 / 视觉引擎内部配置（向后兼容） ---------- */
// CEREBELLUM_KEY 已在上方模式段前统一定义，这里不再重复声明。

function normalizeModelBaseUrl(raw) {
  const trimmed = String(raw || '').trim();
  if (!trimmed) return '';
  return /^[a-z][a-z0-9+.-]*:/i.test(trimmed) ? trimmed : `http://${trimmed}`;
}

async function probeProviderModels({ urlEl, keyEl, optionsEl, selector, buttonEl, quiet = false, autoSelectFirst = false }) {
  if (!urlEl || !optionsEl) return { models: [], selected: '', error: 'missing_elements' };
  const generation = ++modelProbeGeneration;
  const rawInput = urlEl.value.trim();
  const baseUrl = normalizeModelBaseUrl(rawInput);
  if (!baseUrl) {
    if (!quiet) {
      optionsEl.hidden = false;
      optionsEl.dataset.state = 'error';
      optionsEl.textContent = '请先填写服务地址。';
    }
    return { models: [], selected: '', error: 'empty_url' };
  }
  if (!quiet) {
    optionsEl.hidden = false;
    optionsEl.textContent = '正在获取模型列表…';
    optionsEl.dataset.state = 'busy';
  }
  if (buttonEl) buttonEl.disabled = true;
  try {
    const apiKey = keyEl ? keyEl.value.trim() : '';
    const result = await request('provider-models', { baseUrl, ...(apiKey ? { apiKey } : {}) });
    if (generation !== modelProbeGeneration || urlEl.value.trim() !== rawInput) return { models: [], selected: '', error: 'stale' };
    const models = Array.isArray(result?.models) ? result.models : [];
    if (!models.length) {
      if (!quiet) {
        optionsEl.dataset.state = 'empty';
        optionsEl.textContent = '接口未返回模型；可在下拉框选择「手动输入其他模型…」。';
      }
      return { models: [], selected: selector.getValue() || '', error: 'empty_models' };
    }
    selector.setOptions(models);
    if (autoSelectFirst && models[0]) {
      selector.setValue(models[0]);
    }
    const selected = selector.getValue() || models[0] || '';
    optionsEl.hidden = false;
    optionsEl.dataset.state = 'empty';
    optionsEl.textContent = `已从服务端加载 ${models.length} 个模型到下拉框。`;
    return { models, selected, error: null };
  } catch (error) {
    if (generation === modelProbeGeneration && urlEl.value.trim() === rawInput) {
      if (!quiet) {
        optionsEl.hidden = false;
        optionsEl.dataset.state = 'error';
        optionsEl.textContent = probeMessage(error);
      }
    }
    return { models: [], selected: selector.getValue() || '', error: error?.message || 'probe_failed' };
  } finally {
    if (buttonEl) buttonEl.disabled = false;
  }
}

async function refreshKeyStatus() {
  const generation = ++keyStatusGeneration;
  const baseUrl = normalizeModelBaseUrl(modelUrl.value);
  if (!baseUrl || !api?.core) { keyStatus.textContent = '填写服务地址后可保存密钥。'; return; }
  try {
    const res = await api.core.invoke('credential_status', { baseUrl });
    const exists = Boolean(typeof res === 'object' && res !== null ? res.saved : res);
    if (generation === keyStatusGeneration) keyStatus.textContent = exists ? '此地址已保存密钥；修改后重新连接生效。' : '此地址尚未保存密钥；也可使用启动环境中的密钥。';
  } catch { if (generation === keyStatusGeneration) keyStatus.textContent = '无法读取密钥状态，请检查服务地址。'; }
}
modelUrl.addEventListener('input', invalidateAddressResults);
modelUrl.addEventListener('change', () => {
  void refreshKeyStatus();
  void probeProviderModels({
    urlEl: modelUrl,
    keyEl: modelKey,
    optionsEl: modelOptions,
    selector: mainModelSelector,
    buttonEl: document.getElementById('model-detect'),
    quiet: true,
  });
});
document.getElementById('key-save')?.addEventListener('click', async event => {
  const button = event.currentTarget, baseUrl = normalizeModelBaseUrl(modelUrl.value), secret = modelKey.value;
  button.disabled = true;
  try {
    await api.core.invoke('credential_save', { baseUrl, secret });
    if (modelKey.value === secret) modelKey.value = '';
    if (normalizeModelBaseUrl(modelUrl.value) === baseUrl) await refreshKeyStatus();
  } catch { if (normalizeModelBaseUrl(modelUrl.value) === baseUrl) keyStatus.textContent = '保存失败，请检查服务地址和密钥。'; }
  finally { button.disabled = false; }
});
document.getElementById('key-delete')?.addEventListener('click', async event => {
  const button = event.currentTarget, baseUrl = normalizeModelBaseUrl(modelUrl.value), secret = modelKey.value;
  button.disabled = true;
  try {
    await api.core.invoke('credential_delete', { baseUrl });
    if (normalizeModelBaseUrl(modelUrl.value) === baseUrl) {
      if (modelKey.value === secret) modelKey.value = '';
      await refreshKeyStatus();
    }
  } catch { if (normalizeModelBaseUrl(modelUrl.value) === baseUrl) keyStatus.textContent = '删除失败，请检查服务地址。'; }
  finally { button.disabled = false; }
});
if (savedConnection) void refreshKeyStatus();

function probeMessage(error) {
  const raw = (error && typeof error === 'object')
    ? (error.code || error.message || String(error))
    : String(error || '');
  const code = String(raw || '')
    .replace(/^Error invoking remote method ['"][^'"]+['"]:\s*(?:Error:\s*)?/i, '')
    .replace(/^Error:\s*/i, '')
    .trim();
  return ({
    model_probe_loopback_only: '检测只支持本机回环地址（127.0.0.1 / localhost）。',
    model_probe_unreachable: '连不上该地址；请确认模型服务已启动。',
    model_probe_auth_error: '接口鉴权失败（401/403）；请填写或更新有效的 API 密钥后再刷新模型。',
    model_probe_http_error: '服务返回了错误状态；请检查地址、/v1 前缀或 API 密钥是否正确。',
    model_probe_invalid_response: '返回内容不是 OpenAI 兼容的模型列表。',
    model_probe_response_too_large: '模型列表过大，已拒绝读取。',
    model_probe_parameters_invalid: '请先填写服务地址。',
    base_url_invalid: '服务地址无效；不能包含用户名、查询参数或片段。',
    permission_denied: '管理员已限制修改模型接口配置。',
  })[code] || `检测未完成：${code.slice(0, 120)}`;
}
// 检测本机可用模型。
//
// 这段逻辑原来绑在 `#model-probe` 上，而那个 id 在页面里从来不存在 —— 所以「检测
// 模型」这个功能一直是死的，按钮都没有。现在按钮是 `#model-detect`，结果渲染成
// 可点的列表：点一行就填进模型名，不用手抄。
document.getElementById('model-detect')?.addEventListener('click', event => {
  void probeProviderModels({
    urlEl: modelUrl,
    keyEl: modelKey,
    optionsEl: modelOptions,
    selector: mainModelSelector,
    buttonEl: event.currentTarget,
  });
});

if (savedConnection?.baseUrl) {
  void probeProviderModels({
    urlEl: modelUrl,
    keyEl: modelKey,
    optionsEl: modelOptions,
    selector: mainModelSelector,
    buttonEl: document.getElementById('model-detect'),
    quiet: true,
  });
}

/* ---------- 长对话压缩阈值 ---------- */
// 存在 localStorage 而不是后端：这是每台设备的使用偏好，不是任务属性。
// 键名带版本号，和连接配置一致，将来改结构不会读到旧值。
// (COMPACT_KEY / COMPACT_CHOICES / COMPACT_DEFAULT declared near top of file before resetSession)

function readCompactAtPercent() {
  try {
    const raw = JSON.parse(localStorage.getItem(COMPACT_KEY) || 'null');
    const value = Number(raw?.compactAtPercent);
    return COMPACT_CHOICES.includes(value) ? value : COMPACT_DEFAULT;
  } catch { return COMPACT_DEFAULT; }
}

function paintCompactChoice(value) {
  const group = document.getElementById('compact-at-percent');
  if (!group) return;
  for (const button of group.querySelectorAll('button[data-value]')) {
    button.setAttribute('aria-checked', String(Number(button.dataset.value) === value));
  }
  const status = document.getElementById('compact-status');
  if (status) status.textContent = `当前：${value}% —— 用到窗口的 ${value}% 时开始摘要较早的消息。`;
}

function saveCompactAtPercent(value) {
  try { localStorage.setItem(COMPACT_KEY, JSON.stringify({ compactAtPercent: value })); }
  catch { /* private mode: the choice lasts this session only */ }
  paintCompactChoice(value);
}

{
  const group = document.getElementById('compact-at-percent');
  if (group) {
    group.addEventListener('click', event => {
      const button = event.target.closest('button[data-value]');
      if (!button) return;
      const value = Number(button.dataset.value);
      if (COMPACT_CHOICES.includes(value)) saveCompactAtPercent(value);
    });
    // 键盘：左右方向键在选项间移动，和原生 radiogroup 一致。
    group.addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      const buttons = [...group.querySelectorAll('button[data-value]')];
      const index = buttons.findIndex(b => b.getAttribute('aria-checked') === 'true');
      const next = event.key === 'ArrowRight'
        ? Math.min(buttons.length - 1, index + 1) : Math.max(0, index - 1);
      if (next === index) return;
      event.preventDefault();
      buttons[next].focus();
      saveCompactAtPercent(Number(buttons[next].dataset.value));
    });
    paintCompactChoice(readCompactAtPercent());
  }
}

function readSteerMode() {
  try {
    const raw = JSON.parse(localStorage.getItem(STEER_MODE_KEY) || 'null');
    const value = typeof raw?.steerMode === 'string' ? raw.steerMode : '';
    return STEER_MODE_CHOICES.includes(value) ? value : STEER_MODE_DEFAULT;
  } catch { return STEER_MODE_DEFAULT; }
}

function paintSteerMode(value) {
  const group = document.getElementById('steer-mode');
  if (!group) return;
  for (const button of group.querySelectorAll('button[data-value]')) {
    button.setAttribute('aria-checked', String(button.dataset.value === value));
  }
  const statusEl = document.getElementById('steer-mode-status');
  if (statusEl) {
    statusEl.textContent = value === 'followup'
      ? '当前：排队 (followup) —— 运行中发送的消息会进入队列，本轮完整结束后自动接续回复。'
      : '当前：引导 (steer) —— 运行中发送的消息会在当前轮下一步立刻被模型读取并调整方向。';
  }
}

function syncComposerSendHint() {
  if (!send) return;
  const workspacePending = document.body.classList.contains('new-session-view') &&
    selectedWorkspace && !selectedWorkspaceAvailable;
  const hasDraft = Boolean((prompt?.value || '').trim() || (typeof pendingAttachments !== 'undefined' && Array.isArray(pendingAttachments) && pendingAttachments.length));
  const showStop = busy && !hasDraft;
  if (stopTurn) stopTurn.hidden = !showStop;
  send.hidden = showStop;
  send.disabled = historyLoading || taskBindingPending || conversationSwitchPending || Boolean(workspacePending);
  if (taskBindingPending) send.title = '正在切换对话';
  else if (historyLoading) send.title = '正在读取对话';
  else if (workspacePending) send.title = '所选工作区目录不可用，请重新选择';
  else if (busy) {
    send.title = readSteerMode() === 'followup'
      ? '加入下一轮排队（followup：本轮结束后接续）'
      : '发送中途引导（steer：当前轮下一步立刻读取）';
  } else {
    send.title = '';
  }
}

function saveSteerMode(value) {
  const next = STEER_MODE_CHOICES.includes(value) ? value : STEER_MODE_DEFAULT;
  try { localStorage.setItem(STEER_MODE_KEY, JSON.stringify({ steerMode: next })); }
  catch { /* private mode: the choice lasts this session only */ }
  paintSteerMode(next);
  syncComposerSendHint();
}

{
  const group = document.getElementById('steer-mode');
  if (group) {
    group.addEventListener('click', event => {
      const button = event.target.closest('button[data-value]');
      if (!button) return;
      const value = String(button.dataset.value || '');
      if (STEER_MODE_CHOICES.includes(value)) saveSteerMode(value);
    });
    group.addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      const buttons = [...group.querySelectorAll('button[data-value]')];
      const index = buttons.findIndex(b => b.getAttribute('aria-checked') === 'true');
      const next = event.key === 'ArrowRight'
        ? Math.min(buttons.length - 1, index + 1) : Math.max(0, index - 1);
      if (next === index) return;
      event.preventDefault();
      buttons[next].focus();
      saveSteerMode(String(buttons[next].dataset.value || ''));
    });
    paintSteerMode(readSteerMode());
  }
}

document.getElementById('settings-save').addEventListener('click', async event => {
  const button = event.currentTarget;
  button.disabled = true;
  try {
    const rawInput = modelUrl.value.trim();
    const inputUrl = rawInput && !/^[a-z][a-z0-9+.-]*:/i.test(rawInput) ? `http://${rawInput}` : rawInput;
    const url = new URL(inputUrl);
    const modelId = mainModelSelector.getValue();
    if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash || !modelId || modelId.length > 200) throw new Error('invalid');
    const value = { baseUrl: url.href.replace(/\/$/, ''), model: modelId };
    modelUrl.value = value.baseUrl;
    // 小脑配置：设置页里填了就用填的；没填且主脑是网关 /deepseek/v1 时按旧规则推导。
    const agentMode = readAgentMode();
    const cereModelId = cerebellumSelector.getValue();
    let cereUrl = '';
    let cereModel = cereModelId;
    if (agentMode !== 'ds-only') {
      const rawCere = cerebellumUrlEl ? cerebellumUrlEl.value.trim() : '';
      const cereInput = rawCere && !/^[a-z][a-z0-9+.-]*:/i.test(rawCere) ? `http://${rawCere}` : rawCere;
      if (cereInput) {
        const cereParsed = new URL(cereInput);
        if (!['http:', 'https:'].includes(cereParsed.protocol) || cereParsed.username || cereParsed.password || cereParsed.search || cereParsed.hash || !cereModelId || cereModelId.length > 200) throw new Error('invalid_cerebellum');
        cereUrl = cereParsed.href.replace(/\/$/, '');
        if (cerebellumUrlEl) cerebellumUrlEl.value = cereUrl;
      } else {
        const matchGateway = value.baseUrl.match(/^(https?:\/\/[^/]+)\/deepseek\/v1$/i);
        if (matchGateway) {
          cereUrl = `${matchGateway[1]}/RJ_Model/v1`;
          cereModel = config.dualBrain?.cerebellum?.defaultName || 'RJ_Model';
          if (cerebellumUrlEl) cerebellumUrlEl.value = cereUrl;
          cerebellumSelector.setValue(cereModel);
        }
      }
      if (agentMode === 'rj-only' && !cereUrl) throw new Error('invalid_cerebellum');
      if (cereUrl) {
        try { localStorage.setItem(CEREBELLUM_KEY, JSON.stringify({ baseUrl: cereUrl, model: cereModel })); }
        catch { /* ignore storage quota */ }
      }
    }
    // RJ 密钥：填了就存到 RJ 地址的凭据条目；与主脑同地址时主脑密钥会自动复用。
    const cereSecret = cerebellumKeyEl ? cerebellumKeyEl.value : '';
    if (cereSecret && cereUrl) {
      if (!api?.core) throw new Error('credential_save_failed');
      await api.core.invoke('credential_save', { baseUrl: cereUrl, secret: cereSecret });
      if (cerebellumKeyEl && cerebellumKeyEl.value === cereSecret) cerebellumKeyEl.value = '';
    }
    const secret = modelKey.value;
    if (secret) {
      if (!api?.core) throw new Error('credential_save_failed');
      await api.core.invoke('credential_save', { baseUrl: value.baseUrl, secret });
      const keyChanged = modelKey.value !== secret;
      if (!keyChanged) modelKey.value = '';
      if (keyChanged || modelUrl.value.trim() !== value.baseUrl || mainModelSelector.getValue() !== modelId) {
        settingsStatus.textContent = '密钥已保存到原地址；设置已更改，请重新保存。';
        return;
      }
    }
    mainModelSelector.setValue(modelId);
    localStorage.setItem('bba.tauri.connection.v1', JSON.stringify(value));
    savedConnection = value;
    if (!connected) {
      const eff = effectiveMainConnection();
      window.BBAWorkbench?.setConnection(false, eff ? eff.model : modelId);
      if (cereModel) window.BBAWorkbench?.setCerebellum?.(cereModel, agentMode === 'ds-only' ? 'disabled' : 'configured');
    }
    // 保存后停留在设置页，只提示结果；返回工作台由左下角按钮或右上角 × 完成。
    void refreshKeyStatus();
    if (connected) {
      // The kernel reads the provider config once at start. Saving without
      // restarting leaves the old endpoint in force while the UI claims the new
      // one is saved, so the next turn fails with a transport error against a
      // stale address. Restart it here instead of asking the user to.
      settingsStatus.textContent = '保存成功，正在用新配置重连…';
      await reconnectWithNewSettings(effectiveMainConnection() || value);
    } else {
      settingsStatus.textContent = '保存成功';
    }
  } catch (error) {
    settingsStatus.textContent = error.message === 'invalid_cerebellum'
      ? '请填写有效的 RJ 服务地址和模型名称，地址中不能包含密钥；仅 RJ_Model 模式下 RJ 地址必填。'
      : error.message === 'invalid' || error instanceof TypeError
        ? '请填写有效的服务地址和模型名称，地址中不能包含密钥。'
        : '保存未完成，请检查密钥或本机凭据管理器后重试。';
  } finally { button.disabled = false; }
});

/* ---------- 对话状态 ---------- */
function status(text, ready = connected, model = null) {
  connected = ready;
  if (!ready) activeConnection = null;
  if (typeof model === 'string' && model) resolvedModel = model;
  state.textContent = text;
  composerState.textContent = `DeepSeek Harness · ${text}`;
  // The composer is never disabled.
  //
  // It used to be `prompt.disabled = busy`, so the moment a turn started the input
  // went dead: the operator could not type the next question while watching the
  // current one run, and had to wait for the whole turn before writing anything.
  // That is the wrong trade -- typing ahead is how people actually work.
  // Only *sending* is gated (see the submit handler); the field itself stays live
  // and keeps whatever was typed.
  prompt.disabled = false;
  prompt.readOnly = false;
  syncComposerSendHint();
  stopRun.hidden = !ready || !busy;
  const headerReconnect = document.getElementById('header-reconnect');
  if (headerReconnect) {
    headerReconnect.hidden = ready || Boolean(connecting) || !api?.core;
    headerReconnect.disabled = Boolean(connecting);
  }
  const pending = ready && savedConnection && activeConnection &&
    (savedConnection.baseUrl !== activeConnection.baseUrl || savedConnection.model !== activeConnection.model);
  window.BBAWorkbench?.setConnection(ready, ready ? (activeConnection?.model || resolvedModel || '') : savedConnection?.model || modelName.value.trim() || '', text);
}

function buildMessageCard(label, text, kind = '') {
  const raw = String(text ?? '');
  const card = document.createElement('div');
  card.className = `chat-message ${kind}`.trim();
  card.dataset.raw = raw;

  const head = document.createElement('div');
  head.className = 'message-head';
  const title = document.createElement('strong');
  title.textContent = label;
  head.append(title);

  const isAssistant = !kind || kind.includes('assistant-message');
  const isUser = kind.includes('user-message');
  const isNotice = kind.includes('notice-message');
  const isStreaming = kind.includes('streaming-message');
  if (isNotice) {
    const isErrorNotice = kind.includes('notice-error') || /未连接|失败|中断|退出|不可用|未正常完成|暂不能|未新建/.test(String(label || ''));
    card.classList.add(isErrorNotice ? 'notice-error' : 'notice-info');
    const icon = document.createElement('span');
    icon.className = 'notice-icon';
    icon.setAttribute('aria-hidden', 'true');
    icon.innerHTML = isErrorNotice
      ? '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="8" cy="8" r="6"/><path d="M8 5v3.5M8 11h.01"/></svg>'
      : '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="8" cy="8" r="6"/><path d="M8 7.4v3.4M8 5.2h.01"/></svg>';
    head.prepend(icon);
  }

  // Assistant replies render as Markdown; user prompts and system notices stay plain text
  // so code snippets, URLs, or asterisks typed by the operator are never mangled.
  const body = document.createElement('div');
  body.className = 'message-body';
  const isPlain = isNotice || isUser || kind.includes('approval-message') || kind.includes('question-card') || !window.BBAMarkdown;
  if (isPlain) {
    body.classList.add('plain-text');
    body.textContent = raw;
  } else if (raw) {
    window.BBAMarkdown.render(body, raw);
  }
  card.append(head, body);

  if (isNotice && String(label || '').includes('模型未连接')) {
    const actions = document.createElement('div');
    actions.className = 'notice-actions';
    const settingsBtn = document.createElement('button');
    settingsBtn.type = 'button';
    settingsBtn.className = 'notice-action-btn primary';
    settingsBtn.textContent = '打开模型设置';
    settingsBtn.addEventListener('click', () => { openSettings('model'); });
    const retryBtn = document.createElement('button');
    retryBtn.type = 'button';
    retryBtn.className = 'notice-action-btn';
    retryBtn.textContent = '重试连接';
    retryBtn.addEventListener('click', async () => {
      retryBtn.disabled = true;
      retryBtn.textContent = '正在连接…';
      try {
        await connectKernel({ silent: true });
        if (connected) {
          card.classList.remove('notice-error');
          card.classList.add('notice-info');
          title.textContent = '模型已连接';
          body.textContent = '已重新连接模型内核，现在可以直接发送消息。';
          actions.remove();
        } else {
          retryBtn.textContent = '重试连接';
          if (lastConnectError) body.textContent = formatNotConnectedDetail(lastConnectError);
        }
      } finally {
        retryBtn.disabled = false;
      }
    });
    actions.append(settingsBtn, retryBtn);
    card.append(actions);
  }

  // Detect any generated/referenced local PDF or HTML report paths in assistant replies
  // and attach a clickable preview card so the user can open it directly in the right sidebar.
  if (isAssistant && !isStreaming && raw) {
    const reportMatches = raw.match(/(?:[A-Za-z]:[\\/][^\s`"'<>|*?，。；、）)】\]]+?\.(?:pdf|html?))/gi) || [];
    const seen = new Set();
    for (const rawPath of reportMatches) {
      const cleaned = rawPath.replace(/[.,;:!?。，；：）】\]]+$/, '');
      if (!cleaned || seen.has(cleaned)) continue;
      seen.add(cleaned);
      const isHtml = /\.html?$/i.test(cleaned);
      const fileName = cleaned.split(/[\\/]/).pop() || cleaned;
      const pdfCard = document.createElement('div');
      pdfCard.className = 'pdf-card';
      const info = document.createElement('div');
      info.className = 'pdf-card-info';
      const badge = document.createElement('span');
      badge.className = isHtml ? 'pdf-card-badge html-badge' : 'pdf-card-badge';
      badge.textContent = isHtml ? 'HTML' : 'PDF';
      const meta = document.createElement('div');
      meta.className = 'pdf-card-meta';
      const nameEl = document.createElement('strong');
      nameEl.textContent = fileName;
      const pathEl = document.createElement('small');
      pathEl.textContent = cleaned;
      meta.append(nameEl, pathEl);
      info.append(badge, meta);
      const actions = document.createElement('div');
      actions.className = 'pdf-card-actions';
      const previewBtn = document.createElement('button');
      previewBtn.type = 'button';
      previewBtn.className = 'pdf-preview-btn';
      previewBtn.textContent = '在右侧预览';
      previewBtn.addEventListener('click', () => {
        window.dispatchEvent(new CustomEvent('bba-open-pdf', { detail: { path: cleaned } }));
      });
      const openBtn = document.createElement('button');
      openBtn.type = 'button';
      openBtn.className = 'ghost-button';
      openBtn.textContent = '打开位置';
      openBtn.addEventListener('click', () => {
        window.__TAURI__?.core?.invoke('dsh_request', {
          method: 'open-file-location', params: { path: cleaned },
        }).catch(() => {});
      });
      actions.append(previewBtn, openBtn);
      pdfCard.append(info, actions);
      card.append(pdfCard);
    }
  }

  // 底部无边框纯图标复制按钮：AI 回复放左下角，用户消息放右下角
  if ((isAssistant || isUser) && !isStreaming && raw.trim()) {
    const foot = document.createElement('div');
    foot.className = 'message-foot';
    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'message-copy-btn';
    copyBtn.setAttribute('aria-label', isUser ? '复制提问' : '复制回复');
    copyBtn.title = '复制';
    const copySvg = '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="5.5" y="2.5" width="8" height="9.5" rx="1.5"/><path d="M10.5 12v1.2a1.3 1.3 0 0 1-1.3 1.3H3.8a1.3 1.3 0 0 1-1.3-1.3V6a1.3 1.3 0 0 1 1.3-1.3H5.5"/></svg>';
    const checkSvg = '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.2 8.5l3 3.1 6.6-6.8"/></svg>';
    copyBtn.innerHTML = copySvg;
    copyBtn.addEventListener('click', async () => {
      try {
        if (!navigator.clipboard?.writeText) throw new Error('no_clipboard');
        await navigator.clipboard.writeText(card.dataset.raw || raw);
        copyBtn.innerHTML = checkSvg;
        copyBtn.classList.add('copied');
      } catch { /* ignore */ }
      setTimeout(() => {
        copyBtn.innerHTML = copySvg;
        copyBtn.classList.remove('copied');
      }, 1500);
    });
    foot.append(copyBtn);
    if (isUser) {
      const undoFromCard = () => {
        if (busy) {
          addMessage('暂不能撤回', '当前这一轮还在运行，先点停止后再撤回。', 'notice-message');
          return;
        }
        const text = (card.dataset.raw || raw || '').trim();
        if (!text) return;
        while (card.nextSibling) card.nextSibling.remove();
        card.remove();
        observedUsageTokens = 0;
        if (typeof updateContextMeter === 'function') updateContextMeter();
        prompt.value = text;
        autoGrowPrompt();
        if (!chatTaskId) void persistIndependentConversation();
        prompt.focus();
      };

      const undoBtn = document.createElement('button');
      undoBtn.type = 'button';
      undoBtn.className = 'message-copy-btn message-undo-btn';
      undoBtn.setAttribute('aria-label', '撤回到此处');
      undoBtn.title = '撤回到此处编辑';
      undoBtn.innerHTML = '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6.2 4.2 3.2 7l3 2.8"/><path d="M3.5 7h6.3a3.2 3.2 0 0 1 0 6.4H7.2"/></svg>';
      undoBtn.addEventListener('click', () => undoFromCard());

      foot.append(undoBtn);
    }
    card.append(foot);
  }
  return card;
}

function addMessage(label, text, kind = '') {
  if (kind !== 'notice-message') {
    document.body.classList.remove('new-session-view');
    if (newWorkspacePanel) newWorkspacePanel.hidden = true;
    document.getElementById('intro')?.remove();
  }
  const card = buildMessageCard(label, text, kind);
  transcript.append(card);
  updateTranscriptPosition();
  if (typeof updateContextMeter === 'function') updateContextMeter();
  return card;
}

// A tool call reads as one line: a status dot, the tool name, and a one-line hint. The
// arguments and the result live behind a disclosure, because a run of six tool calls should
// be scannable at a glance and only open when something looks wrong.
// One turn's tool calls fold into a single group, the way the DSH desktop shows them: a
// header line (what kind of work, how long), and inside, a compact timeline of steps.
// Per-call bordered cards turned a six-step run into six boxes, which is noise: the reader
// wants "what happened this turn", then detail only on demand.
// (`turnGroup` itself is declared near `streamCard` so `resetSession()` at load avoids TDZ.)

// Machine words in config (collect/control) become the labels a person reads.
const STEP_KIND_LABEL = {
  think: '思考', shell: '运行命令', read: '读取', edit: '编辑', tool: '工具',
  collect: '采集', control: '控制', other: '工具',
};

function beginToolGroup() {
  if (turnGroup) return turnGroup;
  document.getElementById('intro')?.remove();
  const root = document.createElement('details');
  root.className = 'turn-group turn-running';
  root.open = false;
  const head = document.createElement('summary');
  const dot = document.createElement('span'); dot.className = 'turn-dot';
  const title = document.createElement('span'); title.className = 'turn-title';
  title.textContent = '正在执行…';
  const meta = document.createElement('span'); meta.className = 'turn-meta';
  head.append(dot, title, meta);
  root.append(head);
  const list = document.createElement('div'); list.className = 'turn-steps';
  root.append(list);
  transcript.append(root);
  updateTranscriptPosition();
  turnGroup = { root, list, title, meta, startedAt: Date.now(), kinds: new Set(), steps: 0, records: [] };
  const currentGroup = turnGroup;
  currentGroup.timer = setInterval(() => {
    if (!currentGroup.root.isConnected || turnGroup !== currentGroup) { clearInterval(currentGroup.timer); return; }
    refreshTurnHeader(currentGroup);
  }, 1000);
  return turnGroup;
}

function refreshTurnHeader(group) {
  if (!group) return;
  // The header summarises the turn the way a person would: how many steps, and what kind of
  // work dominated. Listing every kind produced "执行了思考、运行命令、读取、编辑、工具", which
  // is a table of contents, not a summary.
  const parts = [];
  if (group.kinds.has('shell')) parts.push('命令');
  if (group.kinds.has('edit')) parts.push('改文件');
  if (group.kinds.has('read')) parts.push('读文件');
  if (group.kinds.has('think')) parts.push('思考');
  if (group.kinds.has('collect') || group.kinds.has('tool') || group.kinds.has('control')) parts.push('调查');
  const summary = parts.length ? parts.join('、') : '处理';
  const running = group.root.classList.contains('turn-running');
  const state = running ? '正在执行' :
    group.incomplete ? '已停止' : group.list.querySelector('.step-failed') ? '有步骤未完成 · ' :
    group.kinds.has('shell') ? '已结束' : '已完成';
  group.title.textContent = running && group.activeLabel
    ? `正在执行 ${group.activeLabel} · 第 ${group.steps} 步`
    : `${state}${summary} · ${group.steps} 步`;
  const seconds = Math.max(1, Math.round((Date.now() - group.startedAt) / 1000));
  const elapsed = seconds >= 60 ? `${Math.floor(seconds / 60)}分${seconds % 60}秒` : `${seconds}秒`;
  group.meta.textContent = running ? elapsed : `用时 ${elapsed}`;
}

// A step renders by kind, not by tool name: thinking is a quiet line, a shell command is a
// terminal block, a file read is a row you can open, an edit is a diff. One renderer per
// kind keeps the transcript honest about what actually happened.
function addToolStep(kind, label, detail, meta = {}) {
  const group = beginToolGroup();
  if (label) group.activeLabel = label;
  const row = document.createElement('details');
  row.className = `turn-step step-${kind || 'tool'}`;

  const head = document.createElement('summary');
  head.className = 'step-head';
  const k = document.createElement('span'); k.className = 'step-kind';
  k.textContent = STEP_KIND_LABEL[kind] || kind || '工具';
  const name = document.createElement('span'); name.className = 'step-name'; name.textContent = label;
  if (label === k.textContent) name.hidden = true;
  head.append(k, name);

  if (kind === 'read' && meta.path) {
    // A file row is a button: clicking it shows the file in the side panel.
    const open = document.createElement('button');
    open.type = 'button'; open.className = 'step-file';
    open.textContent = meta.path;
    open.title = '在侧边栏查看';
    open.addEventListener('click', () => window.dispatchEvent(new CustomEvent('bba-open-file', { detail: { path: meta.path } })));
    head.append(open);
  }
  const state = document.createElement('span'); state.className = 'step-status'; state.textContent = meta.historical ? '' : meta.received ? '已接收' : '进行中';
  head.append(state);
  row.append(head);
  if (detail) row.dataset.argsSummary = detail;
  const out = document.createElement('div'); out.className = 'step-out'; out.textContent = detail || '暂无可展示的摘要';
  row.append(out);

  // The body is what makes each kind different.
  if (kind === 'shell' && meta.command) {
    // Not `step-shell`: the row already carries `step-${kind}`, so that name would style
    // the whole row as a code block (blue panel, border, padding) while a tool row stays a
    // plain line. The command body needs its own name.
    const pre = document.createElement('pre'); pre.className = 'step-command';
    pre.textContent = meta.command;
    row.append(pre);
  }
  if (kind === 'edit' && (meta.added || meta.removed)) {
    const diff = document.createElement('div'); diff.className = 'step-diff';
    const add = document.createElement('span'); add.className = 'diff-add'; add.textContent = `+${meta.added || 0}`;
    const del = document.createElement('span'); del.className = 'diff-del'; del.textContent = `-${meta.removed || 0}`;
    diff.append(add, del); row.append(diff);
  }

  group.list.append(row);
  if (group.root.open) group.list.scrollTop = group.list.scrollHeight;
  group.steps += 1;
  group.kinds.add(kind);
  // Recorded as it renders, not scraped from the DOM later: the DOM loses what a step was,
  // and a reloaded conversation has to show the same steps the live one did.
  group.records.push({
    kind: kind || 'tool', label: label || '', detail: detail || '',
    command: meta.command || '', path: meta.path || '',
    added: Number(meta.added || 0), removed: Number(meta.removed || 0),
    failed: false,
  });
  row._group = group;
  row.dataset.stepIndex = String(group.records.length - 1);
  turnHadOutput = true;
  refreshTurnHeader(group);
  updateTranscriptPosition();
  return row;
}

function renderFilesChangedCard(group) {
  const edited = new Map();
  for (const r of group.records || []) {
    if (r.kind !== 'edit' || !r.path) continue;
    const prev = edited.get(r.path) || { path: r.path, added: 0, removed: 0 };
    prev.added += Number(r.added || 0);
    prev.removed += Number(r.removed || 0);
    edited.set(r.path, prev);
  }
  if (!edited.size) return;
  const files = Array.from(edited.values());
  const totalAdd = files.reduce((s, f) => s + f.added, 0);
  const totalDel = files.reduce((s, f) => s + f.removed, 0);

  const card = document.createElement('details');
  card.className = 'turn-files-card';
  card.open = true;
  const head = document.createElement('summary');
  head.className = 'turn-files-head';
  const count = document.createElement('span');
  count.textContent = `${files.length} 个文件已修改`;
  head.append(count);
  if (totalAdd) {
    const a = document.createElement('span'); a.className = 'diff-add'; a.textContent = `+${totalAdd}`;
    head.append(a);
  }
  if (totalDel) {
    const d = document.createElement('span'); d.className = 'diff-del'; d.textContent = `-${totalDel}`;
    head.append(d);
  }
  const chev = document.createElement('span'); chev.className = 'turn-files-chev'; chev.textContent = '›';
  head.append(chev);

  const list = document.createElement('div');
  list.className = 'turn-files-list';
  for (const f of files) {
    const norm = String(f.path).replace(/\\/g, '/');
    const idx = norm.lastIndexOf('/');
    const base = idx >= 0 ? norm.slice(idx + 1) : norm;
    const dir = idx > 0 ? norm.slice(0, idx) : '';
    const row = document.createElement('button');
    row.type = 'button'; row.className = 'turn-file-row';
    row.title = norm;
    row.addEventListener('click', () => window.dispatchEvent(new CustomEvent('bba-open-file', { detail: { path: f.path } })));
    const nameEl = document.createElement('span'); nameEl.className = 'turn-file-name'; nameEl.textContent = base;
    const dirEl = document.createElement('span'); dirEl.className = 'turn-file-dir'; dirEl.textContent = dir;
    const diff = document.createElement('span'); diff.className = 'turn-file-diff';
    if (f.added) { const a = document.createElement('span'); a.className = 'diff-add'; a.textContent = `+${f.added}`; diff.append(a); }
    if (f.removed) { const d = document.createElement('span'); d.className = 'diff-del'; d.textContent = `-${f.removed}`; diff.append(d); }
    row.append(nameEl, dirEl, diff);
    list.append(row);
  }
  card.append(head, list);
  group.root.after(card);
}

function finishToolGroup(incomplete = false, options = {}) {
  if (!turnGroup) return;
  const group = turnGroup;
  group.incomplete = incomplete;
  clearInterval(group.timer);
  const keepPendingLabel = typeof options?.keepPendingLabel === 'string' ? options.keepPendingLabel : '';
  for (const status of group.list.querySelectorAll('.step-status')) {
    if (status.textContent === '进行中') status.textContent = keepPendingLabel || '未收到结果';
  }
  group.root.classList.remove('turn-running');
  group.root.classList.add('turn-done');
  refreshTurnHeader(group);
  renderFilesChangedCard(group);
  if (group.steps === 0) group.root.remove();
  turnGroup = null;
}

function removeMessage(card) { card?.remove(); }
function updateStream(text) {
  if (!streamCard) {
    streamCard = addMessage('助手', '', 'assistant-message streaming-message');
  }
  streamCard.dataset.raw = String(text ?? '');
  const body = streamCard.querySelector('.message-body');
  if (!body) return;
  body.textContent = '';
  if (!text) {
    const placeholder = document.createElement('p');
    placeholder.className = 'stream-placeholder';
    placeholder.textContent = '正在思考与生成…';
    body.append(placeholder);
  } else if (window.BBAMarkdown) {
    window.BBAMarkdown.render(body, text);
  } else {
    body.textContent = text;
  }
  updateTranscriptPosition();
}
function finishStream() {
  removeMessage(streamCard);
  streamCard = null;
}
function flushAssistantSegment() {
  const text = assistantText.trim();
  const placeholder = streamCard;
  streamCard = null;
  assistantText = '';
  if (!text) {
    removeMessage(placeholder);
    return null;
  }
  turnHadOutput = true;
  const card = buildMessageCard('助手', text, 'assistant-message');
  if (placeholder && placeholder.isConnected) {
    placeholder.replaceWith(card);
  } else {
    document.body.classList.remove('new-session-view');
    if (newWorkspacePanel) newWorkspacePanel.hidden = true;
    document.getElementById('intro')?.remove();
    transcript.append(card);
  }
  updateTranscriptPosition();
  if (typeof updateContextMeter === 'function') updateContextMeter();
  return card;
}

async function request(method, params = {}) { return api.core.invoke('dsh_request', { method, params }); }
function describeError(error) {
  const value = String(error);
  const known = {
    dsh_model_not_configured: '还没有配置模型。请展开「模型连接设置」填写服务地址与模型名称。',
    dsh_bridge_unavailable: '找不到内核运行时或桥接文件。',
    dsh_unbound_plugin_unreviewed: '当前内核插件的任务隔离版本未通过验证；请先绑定调查任务，或更新插件后再开始无任务会话。',
    dsh_packaging_unavailable: '当前构建尚未包含内核运行时。',
    dsh_bridge_exited: '内核连接已中断，请重新连接。',
    dsh_stop_failed: '无法停止内核进程；请检查运行状态后重试。',
    dsh_stop_unconfirmed: '尚未确认内核进程退出；请检查运行状态。',
    dsh_stop_pid_unavailable: '无法确定内核进程，请检查运行状态。',
    dsh_start_cleanup_failed: '内核启动未完成，且无法确认进程已停止；请检查运行状态。',
    task_api_origin_conflict: '任务服务地址与内核服务地址不一致，请检查启动配置。',
    task_api_origin_invalid: '本机任务服务地址无效，请检查启动配置。',
  };
  return known[value] || value.slice(0, 220);
}
function closeApproval(id, message) {
  const actions = approvals.get(id);
  if (!actions) return;
  approvals.delete(id);
  actions.textContent = message;
}
function collapseQuestionCard(card, summaryText, tone = 'done') {
  if (!card) return;
  card.classList.add('question-resolved');
  card.classList.toggle('is-muted', tone === 'muted');
  card.classList.toggle('is-error', tone === 'error');
  card.textContent = '';
  const row = document.createElement('div');
  row.className = 'question-resolved-row';
  const icon = document.createElement('span');
  icon.className = 'question-resolved-icon';
  icon.setAttribute('aria-hidden', 'true');
  icon.innerHTML = tone === 'done'
    ? '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3.2 8.4l3 3.1 6.6-6.8"/></svg>'
    : '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="8" cy="8" r="5.5"/><path d="M5.8 8h4.4"/></svg>';
  const text = document.createElement('span');
  text.className = 'question-resolved-text';
  text.textContent = summaryText;
  row.append(icon, text);
  card.append(row);
  updateTranscriptPosition();
}
function closeAllUserQuestions(message) {
  for (const [id, entry] of userQuestions.entries()) {
    userQuestions.delete(id);
    if (entry?.card) collapseQuestionCard(entry.card, message, 'muted');
  }
}
function closeAllApprovals(message) {
  for (const id of approvals.keys()) closeApproval(id, message);
  closeAllUserQuestions(message);
}
function approvalCard(event) {
  const requestId = event.requestId;
  if ((typeof requestId !== 'string' && !Number.isSafeInteger(requestId)) || approvals.has(requestId)) return;
  const tool = String(event.params?.toolName || '工具');
  const reason = String(event.params?.reason || '需要一次明确授权');
  const card = addMessage('需要你确认', `${tool}\n${reason}`, 'approval-message');
  const actions = document.createElement('div'); actions.className = 'approval-actions';
  approvals.set(requestId, actions);
  for (const [label, outcome] of [['拒绝', 'rejected'], ['允许一次', 'allowed-once']]) {
    const button = document.createElement('button'); button.type = 'button'; button.textContent = label;
    button.addEventListener('click', async () => {
      for (const item of actions.children) item.disabled = true;
      try { await request('approve', { requestId, outcome }); closeApproval(requestId, outcome === 'rejected' ? '已拒绝' : '已允许一次'); }
      catch (error) { closeApproval(requestId, `未能答复：${String(error).slice(0, 180)}`); }
    }); actions.append(button);
  }
  card.append(actions);
}

function userQuestionCard(event) {
  const requestId = event.requestId;
  if ((typeof requestId !== 'string' && !Number.isSafeInteger(requestId)) || userQuestions.has(requestId)) return;
  const questions = Array.isArray(event.params?.questions) ? event.params.questions : [];
  if (!questions.length) return;
  const card = addMessage('需要你确认', '', 'question-card');
  const head = card.querySelector('.message-head');
  if (head) {
    head.className = 'question-card-head';
    head.textContent = '';
    const badge = document.createElement('span');
    badge.className = 'question-badge';
    badge.innerHTML = '<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="8" cy="8" r="6"/><path d="M6.3 6.2a1.8 1.8 0 0 1 3.4.7c0 1.1-1.7 1.4-1.7 2.4"/><circle cx="8" cy="11.6" r=".5" fill="currentColor" stroke="none"/></svg>';
    const titleEl = document.createElement('strong');
    titleEl.textContent = '需要你确认';
    const hasMulti = questions.some(q => Boolean(q.multiSelect || q.multi_select));
    const typeTag = document.createElement('span');
    typeTag.className = 'question-type-tag';
    typeTag.textContent = hasMulti ? '可多选' : '选择一项或补充说明';
    head.append(badge, titleEl, typeTag);
  }
  const body = card.querySelector('.message-body');
  if (body) {
    body.className = 'question-body';
    body.textContent = '';
  }

  const selections = questions.map(q => ({
    id: String(q.id || ''),
    multi: Boolean(q.multiSelect || q.multi_select),
    selected: new Set(),
    customInput: null,
  }));

  const hint = document.createElement('div');
  hint.className = 'question-hint';
  hint.hidden = true;

  let submitBtn = null;
  let skipBtn = null;
  const setControlsDisabled = disabled => {
    for (const el of card.querySelectorAll('button, input')) el.disabled = disabled;
  };

  for (let i = 0; i < questions.length; i++) {
    const q = questions[i];
    const stateItem = selections[i];
    const block = document.createElement('div');
    block.className = 'question-block';
    if (q.header) {
      const hdr = document.createElement('span');
      hdr.className = 'question-block-header';
      hdr.textContent = String(q.header);
      block.append(hdr);
    }
    const qText = document.createElement('div');
    qText.className = 'question-block-text';
    qText.textContent = String(q.question || '');
    block.append(qText);

    const opts = Array.isArray(q.options) ? q.options : [];
    if (opts.length) {
      const optBox = document.createElement('div');
      optBox.className = 'question-options';
      for (const opt of opts) {
        const label = typeof opt === 'string' ? opt : String(opt?.label || opt?.title || '');
        if (!label) continue;
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'question-option';
        btn.setAttribute('aria-pressed', 'false');
        const check = document.createElement('span');
        check.className = 'question-option-check';
        check.setAttribute('aria-hidden', 'true');
        check.innerHTML = '<svg viewBox="0 0 14 14" width="11" height="11" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2.5 7.4l3 3 6-6.2"/></svg>';
        const textWrap = document.createElement('span');
        textWrap.className = 'question-option-main';
        const labelEl = document.createElement('span');
        labelEl.className = 'question-option-label';
        labelEl.textContent = label;
        textWrap.append(labelEl);
        if (opt?.description) {
          const descEl = document.createElement('span');
          descEl.className = 'question-option-desc';
          descEl.textContent = String(opt.description);
          textWrap.append(descEl);
        }
        btn.append(check, textWrap);
        btn.addEventListener('click', () => {
          hint.hidden = true;
          if (stateItem.multi) {
            if (stateItem.selected.has(label)) stateItem.selected.delete(label);
            else stateItem.selected.add(label);
            btn.setAttribute('aria-pressed', String(stateItem.selected.has(label)));
          } else {
            const was = stateItem.selected.has(label);
            stateItem.selected.clear();
            if (!was) stateItem.selected.add(label);
            for (const sib of optBox.querySelectorAll('.question-option')) {
              sib.setAttribute('aria-pressed', String(sib === btn && stateItem.selected.has(label)));
            }
          }
        });
        optBox.append(btn);
      }
      block.append(optBox);
    }

    const custom = document.createElement('input');
    custom.type = 'text';
    custom.className = 'question-custom';
    custom.placeholder = '输入回答或补充说明（可选，按 Enter 提交）';
    custom.addEventListener('input', () => { hint.hidden = true; });
    custom.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.isComposing) {
        e.preventDefault();
        submitBtn?.click();
      }
    });
    stateItem.customInput = custom;
    block.append(custom);
    body?.append(block);
  }

  const actions = document.createElement('div');
  actions.className = 'question-actions';
  userQuestions.set(requestId, { card, actions });

  submitBtn = document.createElement('button');
  submitBtn.type = 'button';
  submitBtn.className = 'question-btn-submit';
  submitBtn.textContent = '提交回答';
  submitBtn.addEventListener('click', async () => {
    const answers = selections.map(s => {
      const customText = String(s.customInput?.value || '').trim();
      return {
        id: s.id,
        selected: [...s.selected],
        ...(customText ? { custom: customText } : {}),
      };
    });
    const hasAny = answers.some(a => a.selected.length > 0 || Boolean(a.custom));
    if (!hasAny) {
      hint.textContent = '请先选择一个选项或输入回答；若不想作答请点「跳过」。';
      hint.hidden = false;
      selections[0]?.customInput?.focus();
      return;
    }
    hint.hidden = true;
    setControlsDisabled(true);
    submitBtn.textContent = '提交中…';
    try {
      await request('question-answer', { requestId, answers });
      userQuestions.delete(requestId);
      const summaryParts = answers
        .map(a => [...a.selected, ...(a.custom ? [a.custom] : [])].join('、'))
        .filter(Boolean);
      const summary = summaryParts.join('；');
      collapseQuestionCard(card, summary ? `已提交回答：${summary}` : '已提交回答', 'done');
      if (busy && !streamCard && !turnGroup) updateStream('');
    } catch (error) {
      const msg = describeError(error?.message || error);
      if (/question_request_unknown|dsh_not_started/i.test(String(error?.message || error))) {
        userQuestions.delete(requestId);
        collapseQuestionCard(card, `提问已失效：${msg}`, 'error');
      } else {
        setControlsDisabled(false);
        submitBtn.textContent = '提交回答';
        hint.textContent = `提交失败：${msg}`;
        hint.hidden = false;
      }
    }
  });

  skipBtn = document.createElement('button');
  skipBtn.type = 'button';
  skipBtn.className = 'question-btn-skip';
  skipBtn.textContent = '跳过';
  skipBtn.addEventListener('click', async () => {
    hint.hidden = true;
    setControlsDisabled(true);
    skipBtn.textContent = '跳过中…';
    try {
      await request('question-answer', { requestId, cancelled: true });
      userQuestions.delete(requestId);
      collapseQuestionCard(card, '已跳过此问题', 'muted');
      if (busy && !streamCard && !turnGroup) updateStream('');
    } catch (error) {
      const msg = describeError(error?.message || error);
      if (/question_request_unknown|dsh_not_started/i.test(String(error?.message || error))) {
        userQuestions.delete(requestId);
        collapseQuestionCard(card, `提问已失效：${msg}`, 'error');
      } else {
        setControlsDisabled(false);
        skipBtn.textContent = '跳过';
        hint.textContent = `跳过失败：${msg}`;
        hint.hidden = false;
      }
    }
  });

  actions.append(skipBtn, submitBtn);
  card.append(hint, actions);
  updateTranscriptPosition();
}

let lastTurnError = '';

function applyStartedContextWindow(started) {
  const w = Number(started?.context_window || 0);
  modelContextWindow = Number.isFinite(w) && w > 0 ? w : null;
  updateContextMeter();
}

function estimateTranscriptTokens() {
  if (observedUsageTokens > 0) return observedUsageTokens;
  let chars = (assistantText || '').length;
  for (const m of transcriptSnapshot()) {
    chars += (m.content || m.text || '').length;
    if (Array.isArray(m.steps)) {
      for (const s of m.steps) chars += (s.detail || '').length + (s.command || '').length + (s.label || '').length;
    }
  }
  return Math.max(0, Math.round(chars / 1.8));
}

function formatCompactTokens(n) {
  const val = Number(n || 0);
  if (val >= 1000000) return `${(val / 1000000).toFixed(2).replace(/\.?0+$/, '')}M`;
  if (val >= 10000) return `${Math.round(val / 1000)}k`;
  if (val >= 1000) return `${(val / 1000).toFixed(1).replace(/\.0$/, '')}k`;
  return val === 0 ? '0k' : `${(val / 1000).toFixed(1)}k`;
}

function formatContextMax(n) {
  if (!n || n <= 0) return '';
  if (n >= 1000000) return `${(n / 1000000).toFixed(2).replace(/\.?0+$/, '')}M`;
  if (n % 1024 === 0 && n <= 131072) return `${Math.round(n / 1024)}k`;
  return formatCompactTokens(n);
}

function updateContextMeter(extraLabel = '') {
  const meter = document.getElementById('context-meter');
  const tipEl = document.getElementById('context-meter-tip');
  const ringEl = document.getElementById('context-ring-fill');
  if (!meter) return;
  const tokens = estimateTranscriptTokens();
  const threshold = typeof readCompactAtPercent === 'function' ? readCompactAtPercent() : 90;
  const maxWin = Number(modelContextWindow) > 0 ? Number(modelContextWindow) : 0;
  const pct = maxWin ? Math.min(100, Math.round((tokens / maxWin) * 100)) : 0;
  const visualPct = maxWin ? Math.max(tokens > 0 ? 4 : 0, pct) : (tokens > 0 ? Math.min(100, Math.max(6, Math.round((tokens / 131072) * 100))) : 0);
  meter.hidden = false;
  const level = maxWin ? (pct >= threshold ? 'high' : pct >= 75 ? 'warn' : 'ok') : 'ok';
  meter.dataset.level = level;
  if (ringEl) {
    ringEl.style.strokeDashoffset = String(Math.max(0, 100 - visualPct));
  }
  let tipText = '';
  if (extraLabel) {
    tipText = extraLabel;
  } else if (!maxWin) {
    tipText = `当前上下文 ${formatCompactTokens(tokens)}`;
  } else if (pct >= threshold) {
    tipText = `上下文 ${formatCompactTokens(tokens)} / ${formatContextMax(maxWin)} (${pct}%) · 超过 ${threshold}% 将自动压缩`;
  } else {
    tipText = `上下文 ${formatCompactTokens(tokens)} / ${formatContextMax(maxWin)} (${pct}%) · 达 ${threshold}% 自动压缩`;
  }
  meter.setAttribute('aria-label', tipText);
  if (tipEl) tipEl.textContent = tipText;
}

async function maybeAutoCompactContext() {
  const maxWin = Number(modelContextWindow) > 0 ? Number(modelContextWindow) : 0;
  if (!maxWin) {
    updateContextMeter();
    return;
  }
  const threshold = typeof readCompactAtPercent === 'function' ? readCompactAtPercent() : 90;
  const tokens = estimateTranscriptTokens();
  const pct = Math.round((tokens / maxWin) * 100);
  updateContextMeter();
  if (pct < threshold || autoCompactInFlight || !connected || !sessionId) return;
  if (autoCompactTriggeredAtTurn === turnCounter) return;
  autoCompactTriggeredAtTurn = turnCounter;
  autoCompactInFlight = true;
  updateContextMeter(`${formatCompactTokens(tokens)} / ${formatContextMax(maxWin)} · 正在压缩…`);
  try {
    const res = await request('dsh-command-execute', { session_id: sessionId, line: '/compact' });
    if (res?.state === 'available' && res?.result?.kind !== 'error') {
      observedUsageTokens = Math.round(tokens * 0.35);
      updateContextMeter('已自动压缩');
      addMessage('上下文管理', `当前上下文占用已达 ${pct}%（超过 ${threshold}% 阈值），已自动执行 /compact 压缩历史上下文。`, 'notice-message');
    } else {
      updateContextMeter(`${formatCompactTokens(tokens)} / ${formatContextMax(maxWin)} · 建议压缩`);
    }
  } catch {
    updateContextMeter(`${formatCompactTokens(tokens)} / ${formatContextMax(maxWin)} · 自动压缩`);
  } finally {
    autoCompactInFlight = false;
  }
}

function extractErrorText(obj, depth = 0) {
  if (!obj || depth > 3) return '';
  if (typeof obj === 'string') return obj.trim();
  if (typeof obj !== 'object') return '';
  for (const key of ['message', 'detail', 'error_description', 'text', 'reason', 'error', 'cause', 'code']) {
    if (!Object.prototype.hasOwnProperty.call(obj, key)) continue;
    const val = obj[key];
    if (key === 'reason' && val && typeof val === 'object') {
      const inner = extractErrorText(val, depth + 1);
      if (inner) return inner;
      continue;
    }
    if (typeof val === 'string' && val.trim() && val.trim() !== 'error') return val.trim();
    if (val && typeof val === 'object') {
      const inner = extractErrorText(val, depth + 1);
      if (inner) return inner;
    }
  }
  const rest = Object.fromEntries(Object.entries(obj).filter(([k, v]) => k !== 'kind' && v !== undefined && v !== null && v !== ''));
  if (Object.keys(rest).length) {
    try { return JSON.stringify(rest).slice(0, 320); } catch {}
  }
  return '';
}

function hintForTurnError(detail) {
  const s = String(detail || '').toLowerCase();
  if (!s) return '（内核未附带详细报错，常见原因：模型 API 超时/断流、上游限流或上下文过长，可直接重试或在设置中检查模型地址）';
  if (/401|403|unauthorized|invalid.*key|auth/.test(s)) return '（建议检查设置中的模型 API Key 是否有效）';
  if (/404|not found|model.*not.*exist/.test(s)) return '（模型名或接口路径返回 404，请检查设置中的模型地址与名称）';
  if (/429|rate.?limit|quota|too many/.test(s)) return '（触发了上游接口限流或配额不足，请稍后重试）';
  if (/context|token|too long|maximum/.test(s)) return '（当前对话上下文超长，建议点左上角「新会话」继续）';
  if (/timeout|timed out|etimedout|econnreset|econnrefused|fetch failed|socket|network/.test(s)) return '（网络连接或模型响应超时，请检查网络/代理后重试）';
  if (/500|502|503|504|overloaded|bad gateway/.test(s)) return '（模型服务端临时故障或过载，稍后重试即可）';
  return '';
}

function handleEvent(event) {
  if (!event || typeof event !== 'object') return;
  if (['permission/preset', 'sandbox/mode', 'approval/policy'].includes(event.type)) {
    if (event.sessionId !== sessionId) return;
    if (event.type === 'permission/preset') permissionFacts = { preset: event.data?.preset };
    else if (event.type === 'sandbox/mode') permissionFacts.mode = event.data?.mode;
    else permissionFacts.policy = event.data?.policy;
    renderPermissionFacts();
    return;
  }
  if (event.type === 'goal/change') {
    if (typeof event.sessionId === 'string' && event.sessionId !== sessionId) return;
    const change = event.data || {};
    if (change.operation === 'clear' || change.goal?.phase === 'complete') {
      activeGoal = null;
      goalEditing = false;
    } else if (change.goal && typeof change.goal === 'object') {
      const prevAct = activeGoal?.id === change.goal.id ? activeGoal.activation : undefined;
      activeGoal = {
        id: change.goal.id || activeGoal?.id || '',
        objective: String(change.goal.objective || activeGoal?.objective || ''),
        phase: String(change.goal.phase || 'active'),
        roundsStarted: Number.isFinite(change.roundsStarted) ? change.roundsStarted : (activeGoal?.roundsStarted || 0),
        maxGoalRounds: Number.isFinite(change.goal.maxGoalRounds) ? change.goal.maxGoalRounds : (activeGoal?.maxGoalRounds || 256),
        activation: change.goal.phase === 'paused' ? 'disarmed' : (prevAct || (change.goal.phase === 'active' ? 'armed' : undefined)),
        blockedReason: change.goal.blockedReason?.message || '',
      };
      if (change.operation === 'edit') goalEditing = false;
    }
    if (typeof renderGoalDock === 'function') renderGoalDock();
    return;
  }
  if (event.type === 'goal/activation-changed') {
    if (typeof event.sessionId === 'string' && event.sessionId !== sessionId) return;
    const change = event.data || {};
    const goalInfo = change.goal || {};
    if (activeGoal && (!goalInfo.id || goalInfo.id === activeGoal.id) && typeof goalInfo.activation === 'string') {
      activeGoal.activation = goalInfo.activation;
      if (typeof renderGoalDock === 'function') renderGoalDock();
    }
    return;
  }
  if (typeof event.sessionId === 'string' && event.sessionId !== sessionId &&
      ['turn/start', 'assistant/message', 'tool/call', 'tool/result', 'turn/end'].includes(event.type)) {
    if (event.type === 'turn/end') {
      const bg = backgroundBusySessions.get(event.sessionId);
      if (bg?.convId) {
        rowStates.delete(bg.convId);
        repaintRowStates();
      }
      backgroundBusySessions.delete(event.sessionId);
    }
    return;
  }
  // A turn the user stopped waiting on must not keep writing into the transcript. The
  // generation counter is bumped by the stop button; events that arrive after it belong to
  // the abandoned turn and are dropped here rather than redrawing a conversation the reader
  // has already moved past.
  if (abandonedTurn && ['assistant/message', 'tool/call', 'tool/result', 'turn/end'].includes(event.type)) {
    if (event.type === 'turn/end') abandonedTurn = false;
    return;
  }
  if (event.type === 'bba-finding') {
    if (event.finding && typeof event.finding === 'object') {
      window.dispatchEvent(new CustomEvent('bba-finding', { detail: event.finding }));
    }
    return;
  }
  if (trace) trace.push(event);
  if (event.type === 'task-service/exited') {
    clearBinding();
    window.dispatchEvent(new Event('bba-task-service-exited'));
    addMessage('任务服务已退出', '调查工具暂不可用；请先断开内核，再在任务栏恢复任务服务。', 'notice-message');
  } else if (event.type === 'bridge/exit' || event.type === 'bridge/transport-exit') {
    // A preset switch stops the old kernel and starts a new one; the old process's exit
    // arrives after the new one is already up. Treating it as the current kernel dying
    // flipped the UI to "已退出" while a healthy kernel was running.
    if (connecting || !connected) return;
    finishToolGroup(true);
    flushAssistantSegment();
    // Preserve the bound task context across an unexpected disconnect so the operator
    // does not lose their place after reconnecting.
    resetSession();
    closeAllApprovals('内核已退出，审批未完成。');
    setBusy(false);
    status('内核已退出', false);
    if (!window.__bbaAutoReconnectTried) {
      window.__bbaAutoReconnectTried = true;
      status('正在自动重连…', false);
      setTimeout(() => {
        if (!connected && !connecting) {
          void connectKernel().then(() => {
            if (connected) {
              window.__bbaAutoReconnectTried = false;
              addMessage('已自动重连', '内核连接已恢复，当前任务上下文已保留。', 'notice-message');
            }
          });
        }
      }, 1500);
    } else {
      addMessage('连接中断', '内核进程已退出，可点击顶栏「重新连接」恢复。', 'notice-message');
    }
  } else if (event.type === 'bridge/stderr') {
    const line = String(event.text || event.line || event.data || '').trim();
    if (line && !line.startsWith('[bba-plugin]')) lastTurnError = line.slice(0, 400);
  } else if (/error$/i.test(String(event.type || ''))) {
    const msg = extractErrorText(event.data || event);
    if (msg) lastTurnError = msg.slice(0, 400);
  } else if (event.type === 'turn/start') {
    // A new turn starts a new group; the previous one is already closed by its turn/end.
    turnGroup = null;
    turnHadOutput = false;
    turnCounter++;
    if (activeGoal && event.data?.source?.kind === 'goal' && Number.isFinite(event.data?.source?.round)) {
      activeGoal.roundsStarted = event.data.source.round;
      if (typeof renderGoalDock === 'function') renderGoalDock();
    }
    lastTurnError = '';
    assistantText = ''; setBusy(true); status('处理中'); updateStream('');
    updateContextMeter();
  } else if (event.type === 'assistant/message') {
    const u = event.data?.usage || event.data?.message?.usage;
    if (u && (Number(u.input_tokens || u.prompt_tokens) > 0)) {
      observedUsageTokens = Number(u.input_tokens || u.prompt_tokens || 0) + Number(u.output_tokens || u.completion_tokens || 0);
    }
    updateContextMeter();
    const blocks = Array.isArray(event.data?.message?.content) ? event.data.message.content : [];
    if (blocks.some(block => block?.type === 'reasoning')) {
      flushAssistantSegment();
      // The event establishes that reasoning occurred. Its raw contents can carry sensitive
      // source or wire data, so they are not copied into the UI history or trace.
      addToolStep('think', '思考', '已收到思考事件，正文未展示。', { received: true });
    }
    let textChunk = '';
    for (const block of blocks) if (block?.type === 'text' && typeof block.text === 'string') textChunk += block.text;
    if (textChunk) {
      if (turnGroup && (assistantText + textChunk).trim()) finishToolGroup();
      assistantText += textChunk;
      if (assistantText.length > config.limits.assistantChars) assistantText = assistantText.slice(0, config.limits.assistantChars);
      updateStream(assistantText);
    }
  } else if (event.type === 'tool/call') {
    flushAssistantSegment();
    const name = String(event.data?.name || '工具');
    const spec = config.tools[name];
    const label = spec ? spec.label : name;
    const detail = model.safeArguments(name, event.data?.arguments, config);
    const callId = String(event.data?.callId || '');
    const args = model.parseArguments(event.data?.arguments) || {};
    // The kind decides the component; the arguments fill it. A shell command needs its
    // command line, a read needs its path, an edit needs its counts.
    const lineCount = v => (typeof v === 'string' && v.length) ? v.split(/\r?\n/).length : 0;
    const added = Number.isFinite(Number(args.added)) ? Number(args.added)
      : lineCount(args.new_string ?? args.content ?? args.Replacement ?? args.replacement);
    const removed = Number.isFinite(Number(args.removed)) ? Number(args.removed)
      : lineCount(args.old_string ?? args.Target ?? args.target);
    const row = addToolStep(spec?.kind || 'tool', label, detail, {
      path: args.path || args.file_path || args.filePath || args.Path || '',
      command: spec?.kind === 'shell' ? (args.command || args.cmd || '') : '',
      added, removed,
    });
    if (callId) { toolNames.set(callId, name); toolCards.set(callId, row); }
  } else if (event.type === 'tool/result') {
    const callId = String(event.data?.message?.toolCallId || event.data?.callId || '');
    const name = toolNames.get(callId) || String(event.data?.name || '工具');
    const spec = config.tools[name];
    const summary = model.summarizeToolResult(name, event.data, config);
    const row = toolCards.get(callId);
    if (row) {
      const out = row.querySelector('.step-out');
      if (out) out.textContent = (spec?.kind === 'shell' && summary === '命令已返回；输出与退出码暂未展示。') ? '' : (summary || '');
      if (typeof model.formatToolDetailBody === 'function') {
        const detailBody = model.formatToolDetailBody(name, event.data, row.dataset.argsSummary || '');
        if (detailBody) {
          let pre = row.querySelector('.step-detail-pre');
          if (!pre) {
            pre = document.createElement('pre');
            pre.className = 'step-detail-pre';
            row.append(pre);
          }
          pre.textContent = detailBody;
        }
      }
      const failed = model.toolFailed(event.data, name, config);
      const status = row.querySelector('.step-status');
      if (status) status.textContent = failed ? '未完成' : '已返回';
      if (failed) {
        row.classList.add('step-failed');
        row.open = true;
        refreshTurnHeader(row._group || turnGroup);
      }
    } else {
      // The call event can be absent after reconnect or when an event was missed.
      // A result-only row has already returned; it must not appear to be running.
      const resultRow = addToolStep(spec?.kind || 'tool', spec ? spec.label : name, summary, {});
      const failed = model.toolFailed(event.data, name, config);
      resultRow.querySelector('.step-status').textContent = failed ? '未完成' : '已返回';
      if (failed) {
        resultRow.classList.add('step-failed');
        resultRow.open = true;
        refreshTurnHeader(resultRow._group || turnGroup);
      }
    }
    toolCards.delete(callId); toolNames.delete(callId);
    if (!chatTaskId) void persistIndependentConversation();
  } else if (event.type === 'turn/end') {
    if (!connected) return;
    setBusy(false); status('内核已连接');
    const reason = String(event.data?.reason?.kind || 'unknown');
    finishToolGroup(reason !== 'completed');
    flushAssistantSegment();
    if (reason !== 'completed') {
      const detail = extractErrorText(event.data?.reason) || extractErrorText(event.data) || lastTurnError;
      const hint = hintForTurnError(detail);
      const body = detail
        ? `结束状态：${reason}\n原因：${detail.slice(0, 360)}${hint ? '\n' + hint : ''}`
        : `结束状态：${reason}\n${hint}`;
      addMessage('本轮未正常完成', body, 'notice-message');
    }
    else if (!turnHadOutput) addMessage('助手', '本轮已结束，未返回文字。');
    if (queuedFollowups.length) {
      const nextItem = queuedFollowups.shift();
      if (typeof renderQueueDock === 'function') renderQueueDock();
      if (nextItem) {
        const promoted = addMessage('你', nextItem.text, 'user-message');
        if (typeof renderUserAttachments === 'function') renderUserAttachments(promoted, nextItem.attached || []);
      }
    }
    const u = event.data?.usage;
    if (u && (Number(u.input_tokens || u.prompt_tokens) > 0)) {
      observedUsageTokens = Number(u.input_tokens || u.prompt_tokens || 0) + Number(u.output_tokens || u.completion_tokens || 0);
    }
    assistantText = '';
    if (chatTaskId) void persistTranscript(chatTaskId);
    else void persistIndependentConversation();
    void maybeAutoCompactContext();
  } else if (event.type === 'approval/request') {
    approvalCard(event);
  } else if (event.type === 'user-question/ask') {
    flushAssistantSegment();
    finishToolGroup(false, { keepPendingLabel: '等待回答' });
    userQuestionCard(event);
  } else if (event.type === 'user-question.cancelled') {
    closeAllUserQuestions('问题已取消或超时。');
  } else if (event.type === 'approval/timeout' || event.type === 'approval/channel-error') {
    if (event.type === 'approval/timeout') closeApproval(event.requestId, '请求已超时，未自动允许。');
    else closeAllApprovals('审批通道不可用，未自动允许。');
    addMessage('审批状态', event.type === 'approval/timeout' ? '请求已超时，未自动允许。' : '审批通道不可用。', 'notice-message');
  }
}

// Restart the kernel so a newly saved provider config takes effect. The kernel
// reads the provider patch once at start; without this the old endpoint stays in
// force and the next turn fails with a transport error against a stale address.
async function reconnectWithNewSettings(selected) {
  connect.disabled = true;
  try {
    await request('stop').catch(() => null);
    clearBinding(); resetSession(); closeAllApprovals('内核已重连，审批未完成。'); setBusy(false);
    status('正在连接', false);
    const started = await request('start', startRequest(selected));
    const actual = await request('state');
    if (!actual?.running) throw new Error('dsh_bridge_exited');
    activeConnection = selected;
    applyStartedContextWindow(started);
    status('内核已连接', true, started?.model);
    settingsStatus.textContent = '保存成功，已用新配置重连';
  } catch (error) {
    status('连接失败', false);
    settingsStatus.textContent = '重连失败：' + describeError(error);
  } finally { connect.disabled = false; }
}

// Initial starts can use the main process's fallback directory without a workspace ID.
// File the first conversation only when that actual directory has one registered match.
async function adoptInitialWorkspace(started) {
  if (chatTaskId || independentSession.id || transcriptSnapshot().length ||
      document.body.classList.contains('new-session-view') || typeof started?.workspace_path !== 'string') return;
  const session = independentSession;
  try {
    const result = await request('workspaces-list');
    const key = value => {
      const raw = String(value || '');
      return /^[a-z]:[\\/]/i.test(raw) || raw.startsWith('\\\\')
        ? raw.replace(/\//g, '\\').replace(/\\+$/, '').toLowerCase()
        : raw.replace(/\/+$/, '');
    };
    const matches = (Array.isArray(result?.workspaces) ? result.workspaces : [])
      .filter(item => item?.exists !== false && typeof item?.id === 'string' && key(item.path) === key(started.workspace_path));
    if (matches.length !== 1 || independentSession !== session || session.id || chatTaskId ||
        transcriptSnapshot().length || document.body.classList.contains('new-session-view')) return;
    session.workspaceId = matches[0].id;
    kernelWorkspaceId = matches[0].id;
    if (!selectedWorkspace) selectedWorkspace = matches[0];
  } catch { /* No verified match: keep the conversation ungrouped. */ }
}

function formatNotConnectedDetail(reason) {
  const text = String(reason || '').trim();
  if (!text) return '当前模型未连接，请前往左下角「设置 → 模型」检查服务地址与密钥后再试。';
  if (text.includes('dsh_start_timeout')) return '内核冷启动超时（dsh_start_timeout），请点击「重试连接」后再试。';
  if (text.includes('dsh_already_started')) return '内核正在初始化或已在后台就绪，请点击「重试连接」同步连接状态。';
  return `当前模型未连接（${text}）。请前往左下角「设置 → 模型」检查服务地址与密钥后再试。`;
}

async function waitForInFlightKernelStart(maxWaitMs = 95000) {
  const deadline = Date.now() + maxWaitMs;
  while (Date.now() < deadline) {
    const st = await request('state').catch(() => null);
    if (st?.running) return { state: st, adopted: true };
    if (!st?.starting) return { state: st, adopted: false };
    await new Promise(resolve => setTimeout(resolve, 350));
  }
  return { state: await request('state').catch(() => null), adopted: false };
}

async function adoptRunningKernelState(kernelState, selected, started = null) {
  if (started) applyStartedContextWindow(started);
  await adoptInitialWorkspace(started || kernelState);
  activeConnection = selected;
  window.__bbaAutoReconnectTried = false;
  status('内核已连接', true, started?.model);
  window.dispatchEvent(new CustomEvent('bba-kernel-ready'));
}

// The kernel is started for the operator, never by a button. `connectKernel` is
// idempotent: it adopts a kernel that is already running instead of asking for a
// second one, so a page reload or a task switch cannot produce dsh_already_started.
async function connectKernel({ silent = false } = {}) {
  if (connected) return;
  if (connecting) return connecting;
  lastConnectError = '';
  connecting = (async () => {
    status('正在连接', false);
    const selected = savedConnection ? { ...savedConnection } : null;
    let existing = await request('state').catch(() => null);
    if (existing?.starting && !existing?.running) {
      existing = (await waitForInFlightKernelStart(95000)).state;
    }
    if (existing?.running) {
      await adoptRunningKernelState(existing, selected);
      return;
    }
    let started;
    try {
      started = await request('start', startRequest(selected));
    } catch (startError) {
      if (String(startError?.message || startError).includes('dsh_already_started')) {
        const waited = await waitForInFlightKernelStart(95000);
        if (waited.state?.running) {
          await adoptRunningKernelState(waited.state, selected);
          return;
        }
      }
      throw startError;
    }
    const actual = await request('state');
    if (!actual?.running) throw new Error(actual?.last_error || 'dsh_bridge_exited');
    await adoptRunningKernelState(actual, selected, started);
  })();
  try { await connecting; }
  catch (error) {
    connecting = null;
    const st = await request('state').catch(() => null);
    const reason = st?.last_error || error?.message || error;
    lastConnectError = describeError(reason);
    status('模型未连接', false);
    if (!silent) addMessage('模型未连接', lastConnectError, 'notice-message');
  }
  finally {
    connecting = null;
    if (connected && !busy && pendingConversationOpen.id) {
      const pendingId = pendingConversationOpen.id;
      clearPendingConversationOpen();
      window.dispatchEvent(new CustomEvent('bba-open-independent', { detail: { id: pendingId } }));
    }
  }
}

// The kernel reads its preset once, at start. Changing the dropdown therefore has to
// restart it; doing that here means the operator never has to know that.
if (permissionMode) {
  // This runtime reads its preset once, at start, and exposes no method to change it on a
  // live session (verified: `command/run` and `session/command` are not SDK methods, and a
  // `/permission` prompt is not intercepted). Applying a new preset therefore means a new
  // kernel process. The swap is made invisible: `connecting` suppresses the old process's
  // exit event, the transcript and task binding are left alone, and the status never leaves
  // "connected" except for one short "正在应用权限" line.
  permissionMode.addEventListener('change', async () => {
    permissionMode.dataset.mode = permissionMode.value;
    if (!connected) return;
    if (connecting) return;
    connecting = (async () => {
      status('正在应用权限', false);
      await request('stop').catch(() => null);
      // dsh-stop acknowledges before the process is gone; wait for the slot to clear so the
      // new start cannot race a kernel that is still shutting down.
      for (let i = 0; i < 40; i += 1) {
        const s = await request('state').catch(() => null);
        if (!s?.running) break;
        await new Promise((r) => setTimeout(r, 250));
      }
      const selected = savedConnection ? { ...savedConnection } : null;
      const started = await request('start', startRequest(selected));
      const actual = await request('state');
      if (!actual?.running) throw new Error('dsh_bridge_exited');
      activeConnection = selected;
      status('内核已连接', true, started?.model);
    })();
    try { await connecting; }
    catch (error) {
      // The old process may already have been stopped. Do not enable sending or
      // claim that the requested permissions took effect after a failed restart.
      status('权限切换失败，请重新连接', false);
      addMessage('权限切换失败', `${describeError(error)}。请重新连接后再发送。`, 'notice-message');
    }
    finally {
    connecting = null;
    if (connected && !busy && pendingConversationOpen.id) {
      const pendingId = pendingConversationOpen.id;
      clearPendingConversationOpen();
      window.dispatchEvent(new CustomEvent('bba-open-independent', { detail: { id: pendingId } }));
    }
  }
  });
}

async function disconnectKernel() {
  if (!connected) return;
  await request('stop').catch(() => null);
  clearBinding(); resetSession();
  closeAllApprovals('内核已断开，审批未完成。');
  setBusy(false); status('尚未连接', false);
}

if (!api?.core || !api?.event) {
  status('桌面桥接不可用', false); connect.disabled = true;
} else {
  connect.disabled = true;
  api.event.listen('dsh-event', event => handleEvent(event.payload))
    .then(async () => {
      connect.disabled = false;
      await adoptSavedConnection();
      // Auto-connect silently on launch; if unavailable, prompt inside the conversation when sending.
      void connectKernel({ silent: true });
    })
    .catch(() => { status('事件通道不可用', false); connect.disabled = true; });
}
// Everything below this point is UI wiring that does not need a kernel: the starter
// questions, the command palette, the panel and trace tabs, the new-session button.
// It used to live inside the `else` branch above, so with no bridge the whole interface
// went dead -- the starter buttons did nothing and the palette never opened. A missing
// kernel should cost you the kernel, not the window.
{
  stopRun.addEventListener('click', async () => {
    if (!connected || !busy) return;
    stopRun.disabled = true;
    runGeneration++;
    try {
      await request('stop');
      finishToolGroup(true);
      setBusy(false); clearBinding(); resetSession(); closeAllApprovals('内核已停止，审批未完成。');
      status('内核已停止', false);
      addMessage('已停止运行', '内核进程已停止；重新连接后可开始新一轮对话。', 'notice-message');
    } catch (error) { addMessage('停止失败', describeError(error), 'notice-message'); }
    finally { stopRun.disabled = false; }
  });
  const contextChipsEl = document.getElementById('context-chips');
  const addContextBtn = document.getElementById('add-context-btn');
  const contextMenu = document.getElementById('context-menu');
  const contextSubpicker = document.getElementById('context-subpicker');
  let pendingAttachments = [];

  function closeContextPopovers() {
    if (contextMenu) contextMenu.hidden = true;
    if (contextSubpicker) contextSubpicker.hidden = true;
    if (addContextBtn) addContextBtn.setAttribute('aria-expanded', 'false');
  }

  function addAttachments(items) {
    if (!Array.isArray(items) || !items.length) return;
    for (const item of items) {
      if (!item || typeof item !== 'object') continue;
      if (pendingAttachments.length >= 8) break;
      pendingAttachments.push({ ...item, id: crypto.randomUUID() });
    }
    renderContextChips();
  }

  function renderContextChips() {
    if (!contextChipsEl) return;
    contextChipsEl.replaceChildren();
    contextChipsEl.hidden = pendingAttachments.length === 0;
    syncComposerSendHint();
    for (const item of pendingAttachments) {
      const thumbSrc = (item.kind === 'image' && item.dataUrl)
        ? item.dataUrl
        : (item.kind === 'browser' && item.screenshotDataUrl ? item.screenshotDataUrl : '');
      if (thumbSrc) {
        const card = document.createElement('div');
        card.className = 'context-thumb-card';
        card.title = `${item.name || item.title || '图片'}（发送时由 RJ_Model 多模态排查）`;
        const img = document.createElement('img');
        img.src = thumbSrc;
        img.alt = item.name || item.title || '图片预览';
        const rm = document.createElement('button');
        rm.type = 'button';
        rm.className = 'context-chip-remove';
        rm.setAttribute('aria-label', '移除图片');
        rm.textContent = '×';
        rm.addEventListener('click', () => {
          pendingAttachments = pendingAttachments.filter(x => x.id !== item.id);
          renderContextChips();
        });
        card.append(img, rm);
        contextChipsEl.append(card);
        continue;
      }
      const chip = document.createElement('span');
      chip.className = 'context-chip';
      const label = document.createElement('span');
      label.className = 'context-chip-label';
      if (item.kind === 'folder') label.textContent = `📁 ${item.name} (${item.fileCount || 0})`;
      else if (item.kind === 'browser') label.textContent = `🌐 ${item.title || item.url}`;
      else label.textContent = `📎 ${item.name || '文件'}`;
      chip.append(label);
      const rm = document.createElement('button');
      rm.type = 'button';
      rm.className = 'context-chip-remove';
      rm.setAttribute('aria-label', '移除上下文');
      rm.textContent = '×';
      rm.addEventListener('click', () => {
        pendingAttachments = pendingAttachments.filter(x => x.id !== item.id);
        renderContextChips();
      });
      chip.append(rm);
      contextChipsEl.append(chip);
    }
  }

  async function attachFilesFromDialog() {
    closeContextPopovers();
    try {
      const res = await request('pick-context-files');
      if (!res?.canceled && Array.isArray(res?.items) && res.items.length) {
        addAttachments(res.items);
        prompt.focus();
      }
    } catch (error) {
      addMessage('无法添加文件', describeError(error), 'notice-message');
    }
  }

  async function attachFolderFromDialog() {
    closeContextPopovers();
    try {
      const res = await request('pick-context-folder');
      if (!res?.canceled && res?.item) {
        addAttachments([res.item]);
        prompt.focus();
      }
    } catch (error) {
      addMessage('无法添加文件夹', describeError(error), 'notice-message');
    }
  }

  async function attachCurrentBrowser() {
    closeContextPopovers();
    try {
      const res = await request('capture-browser-context');
      if (res?.ok && res?.item) {
        pendingAttachments = pendingAttachments.filter(x => x.kind !== 'browser');
        addAttachments([res.item]);
        prompt.focus();
        return true;
      }
      addMessage('浏览器上下文', res?.error || '侧边浏览器当前没有打开网页，请先在右侧浏览器输入网址。', 'notice-message');
      return false;
    } catch (error) {
      addMessage('无法读取浏览器页面', describeError(error), 'notice-message');
      return false;
    }
  }

  function openSubpicker(titleText, options) {
    if (!contextSubpicker) return;
    if (contextMenu) contextMenu.hidden = true;
    contextSubpicker.replaceChildren();
    const head = document.createElement('div');
    head.className = 'context-popover-title';
    head.textContent = titleText;
    contextSubpicker.append(head);
    for (const opt of options) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'context-popover-item';
      const strong = document.createElement('strong');
      strong.textContent = opt.title;
      btn.append(strong);
      if (opt.desc) {
        const small = document.createElement('small');
        small.textContent = opt.desc;
        btn.append(small);
      }
      btn.addEventListener('click', () => {
        closeContextPopovers();
        void opt.run();
      });
      contextSubpicker.append(btn);
    }
    contextSubpicker.hidden = false;
  }

  function openMentionsSubpicker() {
    const items = [
      {
        title: '@当前浏览器页面（含画面截图）',
        desc: '把右侧浏览器正在看的网页文字、按钮和截图一并交给 AI 排查',
        run: () => attachCurrentBrowser(),
      },
      {
        title: '@选择本地文件或截图',
        desc: '支持图片、代码、日志和文档',
        run: () => attachFilesFromDialog(),
      },
      {
        title: '@选择项目文件夹',
        desc: '扫描目录结构用于白盒代码审计与架构排查',
        run: () => attachFolderFromDialog(),
      },
    ];
    if (selectedWorkspace?.name) {
      items.push({
        title: `@当前工作区：${selectedWorkspace.name}`,
        desc: selectedWorkspace.path || '在提问中引用当前工作区',
        run: () => {
          prompt.value = `${prompt.value}${prompt.value && !/\s$/.test(prompt.value) ? ' ' : ''}@工作区(${selectedWorkspace.name}) `;
          autoGrowPrompt();
          prompt.focus();
        },
      });
    }
    if (chatTaskId) {
      items.push({
        title: `@当前绑定任务：${shortId(chatTaskId)}`,
        desc: '直接针对当前已绑定的扫描任务追问',
        run: () => {
          prompt.value = `${prompt.value}${prompt.value && !/\s$/.test(prompt.value) ? ' ' : ''}@任务(${shortId(chatTaskId)}) `;
          autoGrowPrompt();
          prompt.focus();
        },
      });
    }
    openSubpicker('引用上下文 (@)', items);
  }

  function openActionsSubpicker() {
    openSubpicker('快捷操作 (/)', [
      {
        title: '全面网站体检 + 导出 PDF',
        desc: '自动打开侧边浏览器检查安全风险，并生成大白话 PDF 报告',
        run: () => {
          prompt.value = '帮我用侧边浏览器打开这个网站，全面检查有没有明显的安全漏洞、配置问题或异常按钮，用大白话告诉我，并顺手生成一份 PDF 体检报告：';
          autoGrowPrompt();
          prompt.focus();
        },
      },
      {
        title: '逻辑漏洞靶场按钮实测',
        desc: '让 DeepSeek 在侧边浏览器里真点按钮测优惠券叠加与负数价格',
        run: () => {
          prompt.value = '帮我用侧边浏览器打开 http://127.0.0.1:8862/logic-lab，直接点里面的按钮试试能不能乱叠优惠券或者把价格搞成负数，用大白话告诉我有没有毛病';
          autoGrowPrompt();
          prompt.focus();
        },
      },
      {
        title: '页面截图视觉排查',
        desc: '截取当前侧边浏览器画面（或附加图片），智能识别页面异常与安全风险',
        run: async () => {
          await attachCurrentBrowser();
          if (!prompt.value.trim()) {
            prompt.value = '帮我视觉排查下这个页面截图里的文字、按钮、报错或潜在安全风险，用大白话说明。';
            autoGrowPrompt();
          }
          prompt.focus();
        },
      },
      {
        title: '白盒代码风险复核',
        desc: '选择代码文件或文件夹，快速定位危险写法与权限绕过',
        run: async () => {
          await attachFilesFromDialog();
          if (!prompt.value.trim()) {
            prompt.value = '帮我复核一下附加文件里的安全风险、注入点或业务逻辑漏洞，用大白话指出具体位置和修复建议。';
            autoGrowPrompt();
          }
          prompt.focus();
        },
      },
      {
        title: '全部斜杠命令面板 (/)',
        desc: '打开内核支持的全部快捷命令与界面动作',
        run: () => {
          void registerHostCommands();
          window.BBACommands?.open?.('/', { anchor: form });
        },
      },
    ]);
  }

  addContextBtn?.addEventListener('click', event => {
    event.stopPropagation();
    if (!contextMenu) return;
    const willOpen = contextMenu.hidden;
    closeContextPopovers();
    if (willOpen) {
      contextMenu.hidden = false;
      addContextBtn.setAttribute('aria-expanded', 'true');
    }
  });

  contextMenu?.addEventListener('click', event => {
    const btn = event.target.closest('[data-context-action]');
    if (!btn) return;
    const actionName = btn.getAttribute('data-context-action');
    if (actionName === 'files') void attachFilesFromDialog();
    else if (actionName === 'folder') void attachFolderFromDialog();
    else if (actionName === 'mentions') openMentionsSubpicker();
    else if (actionName === 'actions') openActionsSubpicker();
    else if (actionName === 'browser') void attachCurrentBrowser();
  });

  document.addEventListener('click', event => {
    if (!contextMenu?.hidden || !contextSubpicker?.hidden) {
      if (!form.contains(event.target)) closeContextPopovers();
    }
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && (!contextMenu?.hidden || !contextSubpicker?.hidden)) {
      closeContextPopovers();
      prompt.focus();
    }
  });

  function readFileAsAttachment(file) {
    return new Promise(resolve => {
      if (!file) return resolve(null);
      const isImg = /^image\/(png|jpeg|webp|gif)$/i.test(file.type || '');
      if (isImg) {
        if (file.size > 8 * 1024 * 1024) return resolve(null);
        const reader = new FileReader();
        reader.onload = () => resolve({
          kind: 'image',
          name: file.name || `粘贴截图_${Date.now().toString().slice(-4)}.png`,
          size: file.size,
          mime: file.type || 'image/png',
          dataUrl: String(reader.result || ''),
        });
        reader.onerror = () => resolve(null);
        reader.readAsDataURL(file);
        return;
      }
      const reader = new FileReader();
      reader.onload = () => resolve({
        kind: 'file',
        name: file.name || '文件',
        path: file.path || file.name || '',
        size: file.size,
        excerpt: String(reader.result || '').slice(0, 32 * 1024),
        truncated: file.size > 32 * 1024,
      });
      reader.onerror = () => resolve(null);
      reader.readAsText(file.slice(0, 32 * 1024));
    });
  }

  async function handleImagePaste(event) {
    const items = [...(event.clipboardData?.items || [])];
    const imageItems = items.filter(it => it.kind === 'file' && /^image\//i.test(it.type || ''));
    if (imageItems.length) {
      event.preventDefault();
      const added = [];
      for (const it of imageItems.slice(0, 4)) {
        const f = it.getAsFile();
        const att = await readFileAsAttachment(f);
        if (att) added.push(att);
      }
      addAttachments(added);
      return;
    }
    const plain = event.clipboardData?.getData?.('text/plain') || '';
    if (!plain) {
      try {
        const res = await request('read-clipboard-image');
        if (res?.ok && res?.item) {
          event.preventDefault();
          addAttachments([res.item]);
        }
      } catch { /* clipboard has no image */ }
    }
  }
  prompt.addEventListener('paste', handleImagePaste);
  document.addEventListener('paste', event => {
    if (event.target === prompt) return;
    if (event.target && ['INPUT', 'TEXTAREA'].includes(event.target.tagName)) return;
    void handleImagePaste(event);
  });

  form.addEventListener('dragover', event => {
    event.preventDefault();
    form.classList.add('drag-over');
  });
  form.addEventListener('dragleave', () => form.classList.remove('drag-over'));
  form.addEventListener('drop', async event => {
    event.preventDefault();
    form.classList.remove('drag-over');
    const files = [...(event.dataTransfer?.files || [])].slice(0, 6);
    if (!files.length) return;
    const added = [];
    for (const f of files) {
      const att = await readFileAsAttachment(f);
      if (att) added.push(att);
    }
    addAttachments(added);
  });

  function readCerebellumSaved() {
    try {
      const raw = JSON.parse(localStorage.getItem('bba.tauri.cerebellum.v1') || 'null');
      return {
        cerebellum_base_url: typeof raw?.baseUrl === 'string' && raw.baseUrl.trim() ? raw.baseUrl.trim() : '',
        cerebellum_model: typeof raw?.model === 'string' && raw.model.trim() ? raw.model.trim() : '',
      };
    } catch { return { cerebellum_base_url: '', cerebellum_model: '' }; }
  }

  function flushMidTurnOutputBeforeSteer() {
    if (assistantText.trim()) {
      addMessage('助手', assistantText.trim());
      assistantText = '';
      finishStream();
    } else if (streamCard) {
      finishStream();
    }
    if (turnGroup && toolCards.size === 0) finishToolGroup(false);
  }

  function renderQueueDock() {
    if (!queueDock) return;
    if (!queuedFollowups.length) {
      queueDock.hidden = true;
      queueDock.replaceChildren();
      return;
    }
    queueDock.hidden = false;
    const head = document.createElement('div');
    head.className = 'queue-dock-head';
    head.setAttribute('role', 'button');
    head.setAttribute('aria-expanded', String(!queueCollapsed));
    const title = document.createElement('span');
    title.className = 'queue-dock-title';
    title.textContent = '排队消息';
    const count = document.createElement('span');
    count.className = 'queue-dock-count';
    count.textContent = String(queuedFollowups.length);
    const hint = document.createElement('span');
    hint.className = 'queue-dock-hint';
    hint.textContent = '本轮完成后自动发送';
    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'queue-dock-toggle';
    toggle.setAttribute('aria-label', queueCollapsed ? '展开排队消息' : '收起排队消息');
    toggle.innerHTML = queueCollapsed
      ? '<svg class="ico" viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 9.5 8 6l3.5 3.5"/></svg>'
      : '<svg class="ico" viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 6.5 8 10l3.5-3.5"/></svg>';
    head.addEventListener('click', () => { queueCollapsed = !queueCollapsed; renderQueueDock(); });
    head.append(title, count, hint, toggle);

    const nodes = [head];
    if (!queueCollapsed) {
      const list = document.createElement('ul');
      list.className = 'queue-dock-list';
      for (const item of queuedFollowups) {
        const row = document.createElement('li');
        row.className = 'queue-dock-row';
        const textSpan = document.createElement('span');
        textSpan.className = 'queue-dock-text';
        textSpan.textContent = item.text;
        row.append(textSpan);
        if (item.attached?.length) {
          const tag = document.createElement('span');
          tag.className = 'queue-dock-tag';
          tag.textContent = `${item.attached.length} 附件`;
          row.append(tag);
        }
        if (item.sending) {
          const tag = document.createElement('span');
          tag.className = 'queue-dock-tag';
          tag.textContent = '排队写入…';
          row.append(tag);
        }
        const actions = document.createElement('div');
        actions.className = 'queue-dock-actions';

        const steerBtn = document.createElement('button');
        steerBtn.type = 'button';
        steerBtn.className = 'queue-dock-btn';
        steerBtn.title = '立即引导（当前轮下一步生效）';
        steerBtn.setAttribute('aria-label', '立即引导');
        steerBtn.disabled = Boolean(item.sending);
        steerBtn.innerHTML = '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M3 8h9.5M8.8 4.2 12.6 8l-3.8 3.8"/></svg>';
        steerBtn.addEventListener('click', async () => {
          queuedFollowups = queuedFollowups.filter(q => q.id !== item.id);
          renderQueueDock();
          flushMidTurnOutputBeforeSteer();
          const card = addMessage('你', item.text, 'user-message');
          renderUserAttachments(card, item.attached || []);
          try {
            if (item.messageId) {
              const res = await request('queue-action', { sessionId, itemId: item.messageId, action: 'steer' });
              if (!res?.ok) await request('steer', { sessionId, text: item.finalPrompt, mode: 'steer' });
            } else {
              await request('steer', { sessionId, text: item.finalPrompt, mode: 'steer' });
            }
          } catch (err) {
            addMessage('立即引导失败', describeError(err), 'notice-message');
          }
        });

        const editBtn = document.createElement('button');
        editBtn.type = 'button';
        editBtn.className = 'queue-dock-btn';
        editBtn.title = '撤回输入框编辑';
        editBtn.setAttribute('aria-label', '编辑');
        editBtn.disabled = Boolean(item.sending);
        editBtn.innerHTML = '<svg viewBox="0 0 16 16" width="13.5" height="13.5" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"><path d="M11.6 2.6a1.4 1.4 0 0 1 2 2L5.5 12.7l-3 .8.8-3 8.3-7.9Z"/></svg>';
        editBtn.addEventListener('click', () => {
          queuedFollowups = queuedFollowups.filter(q => q.id !== item.id);
          renderQueueDock();
          if (item.messageId) {
            void request('queue-action', { sessionId, itemId: item.messageId, action: 'remove' }).catch(() => {});
          }
          prompt.value = item.text;
          if (item.attached?.length) {
            pendingAttachments = [...item.attached, ...pendingAttachments].slice(0, 8);
            renderContextChips();
          }
          autoGrowPrompt();
          prompt.focus();
        });

        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'queue-dock-btn danger';
        delBtn.title = '移除';
        delBtn.setAttribute('aria-label', '移除');
        delBtn.disabled = Boolean(item.sending);
        delBtn.innerHTML = '<svg viewBox="0 0 16 16" width="13.5" height="13.5" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"><path d="M3.2 4.5h9.6M6.2 2.7h3.6M5.5 4.5v8.2a1 1 0 0 0 1 1h3a1 1 0 0 0 1-1V4.5"/></svg>';
        delBtn.addEventListener('click', () => {
          queuedFollowups = queuedFollowups.filter(q => q.id !== item.id);
          renderQueueDock();
          if (item.messageId) {
            void request('queue-action', { sessionId, itemId: item.messageId, action: 'remove' }).catch(() => {});
          }
        });

        actions.append(steerBtn, editBtn, delBtn);
        row.append(actions);
        list.append(row);
      }
      nodes.push(list);
    }
    queueDock.replaceChildren(...nodes);
  }
  window.renderQueueDock = renderQueueDock;

  function renderUserAttachments(userMsgEl, attached) {
    if (!attached.length || !userMsgEl) return;
    const box = document.createElement('div');
    box.className = 'user-attachments';
    for (const item of attached) {
      if (item.kind === 'image' && item.dataUrl) {
        const img = document.createElement('img');
        img.className = 'user-attachment-img';
        img.src = item.dataUrl;
        img.alt = item.name || '图片';
        box.append(img);
      } else if (item.kind === 'browser' && item.screenshotDataUrl) {
        const img = document.createElement('img');
        img.className = 'user-attachment-img';
        img.src = item.screenshotDataUrl;
        img.alt = item.title || '浏览器截图';
        box.append(img);
      } else {
        const pill = document.createElement('span');
        pill.className = 'user-attachment-pill';
        pill.textContent = item.kind === 'folder'
          ? `📁 ${item.name}`
          : (item.kind === 'browser' ? `🌐 ${item.title || item.url}` : `📎 ${item.name}`);
        box.append(pill);
      }
    }
    const bodyEl = userMsgEl.querySelector('.message-body');
    if (bodyEl) bodyEl.append(box);
  }
  window.renderUserAttachments = renderUserAttachments;

  async function buildFinalPromptWithAttachments(attached, text, isStale) {
    const contextBlocks = [];
    const visionImages = [];
    for (const item of attached) {
      if (item.kind === 'image' && item.dataUrl) {
        visionImages.push({ name: item.name, dataUrl: item.dataUrl });
      } else if (item.kind === 'file') {
        contextBlocks.push(`[附加文件: ${item.path || item.name}]\n${String(item.excerpt || '').slice(0, 12000)}${item.truncated ? '\n...(已截断)' : ''}`);
      } else if (item.kind === 'folder') {
        contextBlocks.push(`[附加文件夹: ${item.path} (${item.fileCount || 0} 个文件)]\n${item.treeSummary || ''}`);
      } else if (item.kind === 'browser') {
        if (item.screenshotDataUrl) visionImages.push({ name: item.title || item.url, dataUrl: item.screenshotDataUrl });
        const btns = Array.isArray(item.buttons) && item.buttons.length ? `可见按钮：${item.buttons.join(' / ')}` : '';
        const ins = Array.isArray(item.inputs) && item.inputs.length ? `输入框：${item.inputs.join(' / ')}` : '';
        contextBlocks.push(`[附加侧边浏览器页面]\nURL: ${item.url}\n标题: ${item.title}\n${btns}\n${ins}\n页面文字节选:\n${String(item.textExcerpt || '').slice(0, 2200)}`);
      }
    }
    if (visionImages.length && readAgentMode() !== 'ds-only') {
      status('页面视觉分析中');
      const cere = readCerebellumSaved();
      const vRes = await request('vision-analyze', {
        prompt: text,
        images: visionImages,
        ...(cere.cerebellum_base_url ? { cerebellum_base_url: cere.cerebellum_base_url } : {}),
        ...(cere.cerebellum_model ? { cerebellum_model: cere.cerebellum_model } : {}),
      }).catch(err => ({ ok: false, error: describeError(err) }));
      if (isStale()) return null;
      if (vRes?.ok && vRes?.analysis) {
        contextBlocks.unshift(`[页面视觉识别结果 · ${vRes.latency_ms || 0}ms]\n${vRes.analysis}`);
      } else {
        contextBlocks.unshift(`[页面视觉识别提示]\n用户附带了 ${visionImages.length} 张图片，但视觉识别服务暂不可用（${vRes?.error || '未连接'}）。请先结合其余上下文回答。`);
      }
    }
    const needsCodeCerebellum = readAgentMode() !== 'ds-only' && /(源码|代码|审计|逆向|反编译|框架|插件|cve|白盒|项目|漏洞)/i.test(text);
    if (needsCodeCerebellum) {
      contextBlocks.push('[白盒审计协作提示] 若本次涉及本地源码审计、开源框架/插件 CVE 排查或反编译代码分析，请优先调用 `bba_cerebellum_scan_workspace`（并发全库快扫 + 跨文件校验函数内联 + 自动匹配 41 万+ 离线 CVE）或 `bba_cerebellum_review`（单段源码复核）完成初筛，再结合结果做深入调用链追踪与实测验证。');
    }
    return contextBlocks.length
      ? `${text}\n\n---\n以下为用户附加的上下文信息：\n\n${contextBlocks.join('\n\n')}`
      : text;
  }

  form.addEventListener('submit', async event => {
    event.preventDefault();
    closeContextPopovers();
    const rawText = prompt.value.trim();
    const attached = pendingAttachments.slice();
    const text = rawText || (attached.length ? '请帮我排查附件里的内容，用大白话说明有没有问题。' : '');
    if (!text || historyLoading || taskBindingPending || conversationSwitchPending) return;
    if (document.body.classList.contains('new-session-view') && selectedWorkspace && !selectedWorkspaceAvailable) {
      addMessage('工作区不可用', '所选工作区目录不可用，请先在上方选择一个有效的工作区文件夹。', 'notice-message');
      return;
    }
    // Mid-turn send: `steer` injects directly into transcript & next step; `followup` docks in `#queue-dock`.
    if (busy) {
      if (!attached.length && window.BBAHostCommands?.isCommandLine?.(text)) {
        addMessage('当前轮正在运行', '斜杠命令需等待本轮结束或先点击停止后再执行。', 'notice-message');
        return;
      }
      const steerMode = readSteerMode();
      const generation = runGeneration;
      followTranscript = true;
      prompt.value = '';
      autoGrowPrompt();
      pendingAttachments = [];
      renderContextChips();

      if (steerMode === 'followup') {
        const item = { id: crypto.randomUUID(), messageId: '', text, finalPrompt: text, attached, sending: true };
        queuedFollowups.push(item);
        renderQueueDock();
        try {
          const finalPrompt = await buildFinalPromptWithAttachments(attached, text, () => generation !== runGeneration);
          if (finalPrompt === null) {
            queuedFollowups = queuedFollowups.filter(q => q.id !== item.id);
            renderQueueDock();
            return;
          }
          item.finalPrompt = finalPrompt;
          const steerRes = await request('steer', { sessionId, text: finalPrompt, mode: 'followup' });
          item.messageId = steerRes?.message_id || steerRes?.messageId || '';
          item.sending = false;
          renderQueueDock();
          status('处理中');
        } catch (error) {
          queuedFollowups = queuedFollowups.filter(q => q.id !== item.id);
          renderQueueDock();
          if (generation !== runGeneration) return;
          prompt.value = rawText;
          pendingAttachments = attached;
          renderContextChips();
          addMessage('加入队列失败', describeError(error), 'notice-message');
        }
        return;
      }

      flushMidTurnOutputBeforeSteer();
      const userMsgEl = addMessage('你', text, 'user-message');
      renderUserAttachments(userMsgEl, attached);
      try {
        const finalPrompt = await buildFinalPromptWithAttachments(attached, text, () => generation !== runGeneration);
        if (finalPrompt === null) return;
        status('处理中');
        await request('steer', { sessionId, text: finalPrompt, mode: 'steer' });
        if (!chatTaskId) void persistIndependentConversation();
      } catch (error) {
        if (userMsgEl) userMsgEl.remove();
        if (generation !== runGeneration) return;
        status(busy ? '处理中' : (connected ? '内核已连接' : '内核已退出'), connected);
        prompt.value = rawText;
        pendingAttachments = attached;
        renderContextChips();
        addMessage('引导发送失败', describeError(error), 'notice-message');
      }
      return;
    }

    // A host command the kernel offers runs inside the kernel, against this session, and
    // never reaches the model.
    if (!attached.length && window.BBAHostCommands?.isCommandLine?.(text)) {
      if (!connected) {
        await connectKernel({ silent: true });
        if (!connected) {
          addMessage('模型未连接', formatNotConnectedDetail(lastConnectError), 'notice-message');
          prompt.focus();
          return;
        }
      }
      addMessage('你', text, 'user-message');
      prompt.value = '';
      setBusy(true); status('执行命令');
      try {
        const result = await window.BBAHostCommands.execute(text);
        presentHostCommandOutcome(text, result);
      } catch (error) {
        addMessage('命令失败', describeError(error), 'notice-message');
      } finally {
        setBusy(false); status(connected ? '内核已连接' : '内核已退出', connected);
      }
      return;
    }

    const generation = ++runGeneration;
    abandonedTurn = false;
    followTranscript = true;
    prompt.value = '';
    autoGrowPrompt();
    pendingAttachments = [];
    renderContextChips();
    const userMsgEl = addMessage('你', text, 'user-message');
    renderUserAttachments(userMsgEl, attached);
    setBusy(true);
    try {
      if (!connected) {
        status('正在连接内核…', false);
        await connectKernel({ silent: true });
        if (generation !== runGeneration) return;
        if (!connected) {
          throw new Error('dsh_not_connected');
        }
      }
      if (selectedWorkspace && selectedWorkspace.path && kernelWorkspaceId !== selectedWorkspace.id && !chatTaskId) {
        try {
          await request('dsh-call', { method: 'session/working-directory/set', params: { sessionId, path: selectedWorkspace.path } });
          kernelWorkspaceId = selectedWorkspace.id;
        } catch { /* proceed with existing working directory if session dir call unavailable */ }
      }
      const finalPrompt = await buildFinalPromptWithAttachments(attached, text, () => generation !== runGeneration);
      if (finalPrompt === null) return;
      status('处理中');
      await request('prompt', { sessionId, text: finalPrompt });
      void registerHostCommands();
      if (generation === runGeneration && !chatTaskId) void persistIndependentConversation();
    }
    catch (error) {
      if (generation !== runGeneration) return;
      const notConnected = String(error?.message || error) === 'dsh_not_connected';
      setBusy(false); status(connected ? '内核已连接' : (notConnected ? '模型未连接' : '内核已退出'), connected);
      if (notConnected) {
        userMsgEl?.remove();
        addMessage('模型未连接', formatNotConnectedDetail(lastConnectError), 'notice-message');
      } else {
        addMessage('发送失败', describeError(error), 'notice-message');
      }
      prompt.value = rawText;
      pendingAttachments = attached;
      renderContextChips();
    }
  });
  prompt.addEventListener('keydown', event => {
    if (window.BBACommands?.isAnchored?.() && window.BBACommands.handleKey(event)) return;
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); form.requestSubmit(); }
  });
  // Typing `/` at the start of an empty composer opens the command list above the
  // composer while keeping `/` in the field so Backspace can delete it and dismiss the menu.
  prompt.addEventListener('input', () => {
    syncComposerSendHint();
    const value = prompt.value;
    if (/^\/[^\s]*$/.test(value) && window.BBACommands?.open) {
      if (!window.BBACommands.isAnchored?.()) void registerHostCommands();
      window.BBACommands.open(value, { anchor: form, keepFocus: true });
      return;
    }
    if (window.BBACommands?.isAnchored?.()) window.BBACommands.close();
    if (value === '@') {
      prompt.value = '';
      openMentionsSubpicker();
    }
  });

  stopTurn.addEventListener('click', async () => {
    if (!busy) return;
    const stopGen = ++runGeneration;
    abandonedTurn = true;
    queuedFollowups = [];
    renderQueueDock();
    setBusy(false);
    finishToolGroup(true);
    flushAssistantSegment();
    if (!chatTaskId) void persistIndependentConversation();
    closeAllApprovals('本轮输出已停止，审批已取消。');
    status('正在停止内核输出…', connected);
    const res = await request('cancel', { sessionId }).catch(() => null);
    if (stopGen !== runGeneration) return;
    if (res?.method === 'process_stop') {
      connected = false;
      status('内核已停止', false);
      addMessage('已停止输出', '已终止当前内核进程并停止生成；发送下一条消息时会自动重新连接。', 'notice-message');
      return;
    }
    abandonedTurn = false;
    status(connected ? '已停止输出' : '内核已停止', connected);
    addMessage(
      '已停止输出',
      res?.cancelled
        ? '已通知内核立即中止本轮推理与工具执行，当前生成已停止；你可以直接继续提问。'
        : '已请求中止当前轮次；若内核仍未响应，请发送新消息或重连内核。',
      'notice-message',
    );
  });

  /* ---------- 对话页入口 ---------- */
  for (const button of document.querySelectorAll('[data-starter]')) {
    button.addEventListener('click', () => {
      const starter = config.starters[Number(button.dataset.starter)];
      if (!starter) return;
      prompt.value = starter.text; autoGrowPrompt(); prompt.focus();
      prompt.setSelectionRange(prompt.value.length, prompt.value.length);
    });
  }
  document.getElementById('header-reconnect')?.addEventListener('click', () => {
    if (!connected && !connecting) void connectKernel();
  });
  document.getElementById('dual-brain-pill')?.addEventListener('click', () => openSettings('model'));
  document.getElementById('composer-brain-pill')?.addEventListener('click', () => openSettings('model'));
  document.getElementById('tab-trace')?.addEventListener('click', () => window.BBATrace.open());
  document.getElementById('command-button')?.addEventListener('click', () => {
    // The kernel's command set can change (a reconnect, a new preset), so the list is
    // read again before the palette shows it.
    void registerHostCommands();
    window.BBACommands.open();
  });
  const openWebsiteTask = () => { window.dispatchEvent(new CustomEvent('bba-new-session')); };
  document.getElementById('sidebar-new-session').addEventListener('click', openWebsiteTask);
  document.getElementById('quick-trace').addEventListener('click', () => window.BBATrace.open());
  document.getElementById('quick-raw').addEventListener('click', () => window.BBAPanel.open('raw'));

  const convTraceBtn = document.getElementById('conv-trace-btn');
  const convOverviewMenu = document.getElementById('conv-overview-menu');
  if (convTraceBtn && convOverviewMenu) {
    const closeOverviewMenu = () => {
      convOverviewMenu.hidden = true;
      convTraceBtn.setAttribute('aria-expanded', 'false');
    };
    const syncOverviewCounts = () => {
      const evBadgeText = document.getElementById('evidence-badge')?.textContent?.trim();
      const evCountEl = document.getElementById('overview-evidence-count');
      if (evCountEl) {
        const hasCount = Boolean(evBadgeText && evBadgeText !== '0');
        evCountEl.hidden = !hasCount;
        evCountEl.textContent = evBadgeText || '0';
      }
      const taskCount = document.querySelectorAll('#task-list .task-item').length;
      const tasksEl = document.getElementById('overview-tasks-count');
      if (tasksEl) tasksEl.textContent = String(taskCount);
      const goalDock = document.getElementById('goal-dock');
      const goalsEl = document.getElementById('overview-goals-count');
      if (goalsEl) goalsEl.textContent = goalDock && !goalDock.hidden ? '1' : '0';
    };
    convTraceBtn.addEventListener('click', event => {
      event.stopPropagation();
      const willOpen = convOverviewMenu.hidden;
      if (willOpen) syncOverviewCounts();
      convOverviewMenu.hidden = !willOpen;
      convTraceBtn.setAttribute('aria-expanded', String(willOpen));
    });
    convOverviewMenu.addEventListener('click', event => {
      const item = event.target.closest('[data-overview-action]');
      if (!item) return;
      const action = item.dataset.overviewAction;
      closeOverviewMenu();
      if (action === 'evidence') window.BBAPanel?.open?.('evidence');
      else if (action === 'trace') window.BBATrace ? window.BBATrace.open() : window.BBAPanel?.open?.('trace');
      else if (action === 'browser') window.BBAPanel?.open?.('browser');
      else if (action === 'raw') window.BBAPanel?.open?.('raw');
      else if (action === 'plugins') openSettings('plugins');
      else if (action === 'tasks') window.BBAPanel?.open?.('evidence');
      else if (action === 'goals') {
        const goalDock = document.getElementById('goal-dock');
        if (goalDock && !goalDock.hidden) {
          goalDock.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        } else if (prompt) {
          prompt.value = '/goal ';
          autoGrowPrompt();
          prompt.focus();
        }
      }
    });
    document.addEventListener('click', event => {
      if (!convOverviewMenu.hidden && !convOverviewMenu.contains(event.target) && !convTraceBtn.contains(event.target)) {
        closeOverviewMenu();
      }
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && !convOverviewMenu.hidden) closeOverviewMenu();
    });
  }

  const convMoreBtn = document.getElementById('conv-more-btn');
  const convMoreMenu = document.getElementById('conv-more-menu');
  if (convMoreBtn && convMoreMenu) {
    const closeConvMenu = () => {
      convMoreMenu.hidden = true;
      convMoreBtn.setAttribute('aria-expanded', 'false');
    };
    convMoreBtn.addEventListener('click', event => {
      event.stopPropagation();
      const willOpen = convMoreMenu.hidden;
      convMoreMenu.hidden = !willOpen;
      convMoreBtn.setAttribute('aria-expanded', String(willOpen));
    });
    convMoreMenu.addEventListener('click', event => {
      const item = event.target.closest('[data-conv-action]');
      if (!item) return;
      const action = item.dataset.convAction;
      closeConvMenu();
      if (action === 'new-session') openWebsiteTask();
      else if (action === 'evidence') window.BBAPanel?.open?.('evidence');
      else if (action === 'browser') window.BBAPanel?.open?.('browser');
      else if (action === 'export') {
        void exportCurrentConversation('save').catch(err => addMessage('导出失败', describeError(err), 'notice-message'));
      } else if (action === 'open-transcripts') {
        void openReadableTranscriptsDir().catch(err => addMessage('打开目录失败', describeError(err), 'notice-message'));
      } else if (action === 'settings') {
        openSettings('model');
      }
    });
    document.addEventListener('click', event => {
      if (!convMoreMenu.hidden && !convMoreMenu.contains(event.target) && !convMoreBtn.contains(event.target)) {
        closeConvMenu();
      }
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && !convMoreMenu.hidden) closeConvMenu();
    });
  }
}

/* ---------- 命令入口：内核提供的命令 ---------- */
// The slash list is the kernel's own command set: /compact, /goal, /plan, /permission,
// /feedback, and whatever else the host plugins register for this session's preset.
//
// It used to be six hand-written local actions (connect/stop/new/tasks/trace/model).
// Those were the desktop's own buttons wearing a command's name, and they drifted from
// what the kernel could actually do -- /permission was refused with "此版本不能通过
// /permission 切换内核权限" while the kernel had the command all along.
//
// The list is dynamic: the kernel decides it, per session, and it only exists once the
// session has an agent -- and an agent exists only after the first message. So the list
// is read when the kernel is ready, again after the first message, and again whenever
// the palette opens.
//
// A command that takes an argument (the kernel says so with an input hint) is listed
// with that hint, and picking it puts the token in the composer so the reader can type
// the argument. A command with no argument runs when it is picked.
const COMMAND_HINT_LABEL = {
  compact: '压缩较早的对话历史',
  goal: '设置或查看本轮目标',
  plan: '进入或退出计划模式',
  permission: '切换权限预设（沙箱模式与审批策略）',
  feedback: '记录对本次会话的反馈',
  export: '导出本次会话日志',
};
// Standard DSH commands shown when the kernel is connected but no message has created a
// session agent yet (`no_session`). Once the first message creates an agent, live kernel
// metadata replaces the placeholder hints seamlessly via `BBAHostCommands.get(name)`.
const DEFAULT_HOST_COMMANDS = [
  { name: 'plan', input: { hint: '[on|off]' } },
  { name: 'permission', input: { hint: '[<preset>]' } },
  { name: 'goal', input: { hint: '[<objective>]' } },
  { name: 'compact', input: null },
  { name: 'feedback', input: { hint: '[<text>]' } },
  { name: 'export', input: null },
];
const registeredHostCommands = new Set();

function ensureHostCommandRegistered(spec) {
  const name = spec.name;
  if (registeredHostCommands.has(name)) return;
  registeredHostCommands.add(name);
  window.BBACommands.register({
    id: 'host.' + name,
    slash: name,
    title: () => {
      const live = window.BBAHostCommands?.get(name);
      return COMMAND_HINT_LABEL[name] || live?.description || name;
    },
    hint: () => {
      const live = window.BBAHostCommands?.get(name);
      if (!live) return '发送首条消息建立会话后可用';
      const needsArgument = Boolean(live.input && live.input.hint);
      return needsArgument
        ? `需要参数：${live.input.hint}`
        : (live.description || '内核命令');
    },
    run: () => {
      const live = window.BBAHostCommands?.get(name);
      if (!live) {
        const needsArg = Boolean(spec.input && spec.input.hint);
        prompt.value = '/' + name + (needsArg ? ' ' : '');
        prompt.focus();
        prompt.setSelectionRange(prompt.value.length, prompt.value.length);
        return;
      }
      const needsArgument = Boolean(live.input && live.input.hint);
      if (!needsArgument) {
        if (prompt.value.startsWith('/')) prompt.value = '';
        void runHostCommand('/' + name);
        return;
      }
      prompt.value = '/' + name + ' ';
      prompt.focus();
      prompt.setSelectionRange(prompt.value.length, prompt.value.length);
    },
  });
}

async function registerHostCommands() {
  for (const command of DEFAULT_HOST_COMMANDS) {
    ensureHostCommandRegistered(command);
  }
  window.BBACommands.refresh();
  const host = window.BBAHostCommands;
  if (!host) return;
  await host.reload();
  for (const command of host.list()) {
    ensureHostCommandRegistered(command);
  }
  window.BBACommands.refresh();
}
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', () => {
    for (const command of DEFAULT_HOST_COMMANDS) ensureHostCommandRegistered(command);
  });
} else {
  for (const command of DEFAULT_HOST_COMMANDS) ensureHostCommandRegistered(command);
}

function goalPhaseLabel(goal) {
  if (!goal) return '';
  if (goal.phase === 'paused') return '已暂停';
  if (goal.phase === 'blocked') return '已阻塞';
  if (goal.activation === 'disarmed') return '已停用';
  return '进行中';
}

function applyGoalTextFallback(line, text) {
  const raw = String(text || '');
  const trimmed = String(line || '').trim().toLowerCase();
  if (/goal cleared|no active goal/i.test(raw) || /^\/goal\s+clear\b/i.test(trimmed)) {
    activeGoal = null;
    goalEditing = false;
    renderGoalDock();
    return;
  }
  const objMatch = /^Objective:\s*(.+)$/im.exec(raw);
  const statusMatch = /^Status:\s*([a-z]+)/im.exec(raw);
  const roundsMatch = /^Rounds:\s*(\d+)\s*\/\s*(\d+)/im.exec(raw);
  const actMatch = /^Activation:\s*([a-z]+)/im.exec(raw);
  if (!objMatch && !statusMatch) return;
  const phase = statusMatch ? statusMatch[1].toLowerCase() : (activeGoal?.phase || 'active');
  if (phase === 'complete') {
    activeGoal = null;
    goalEditing = false;
    renderGoalDock();
    return;
  }
  activeGoal = {
    id: activeGoal?.id || 'goal-local',
    objective: objMatch ? objMatch[1].trim() : (activeGoal?.objective || ''),
    phase,
    roundsStarted: roundsMatch ? Number(roundsMatch[1]) : (activeGoal?.roundsStarted || 0),
    maxGoalRounds: roundsMatch ? Number(roundsMatch[2]) : (activeGoal?.maxGoalRounds || 256),
    activation: actMatch ? actMatch[1].toLowerCase() : (activeGoal?.activation || 'armed'),
    blockedReason: activeGoal?.blockedReason || '',
  };
  renderGoalDock();
}

async function runGoalCommandAction(cmdLine) {
  if (goalActionBusy || !window.BBAHostCommands) return;
  goalActionBusy = true;
  renderGoalDock();
  try {
    const result = await window.BBAHostCommands.execute(cmdLine);
    if (result?.kind === 'success') {
      applyGoalTextFallback(cmdLine, result?.text || '');
    } else {
      addMessage('目标操作失败', String(result?.text || '命令执行失败。'), 'notice-message');
    }
  } catch (error) {
    addMessage('目标操作失败', describeError(error), 'notice-message');
  } finally {
    goalActionBusy = false;
    renderGoalDock();
  }
}

function renderGoalDock() {
  if (!goalDock) return;
  if (!activeGoal || activeGoal.phase === 'complete' || !activeGoal.objective) {
    goalDock.hidden = true;
    goalDock.replaceChildren();
    return;
  }
  goalDock.hidden = false;
  const bar = document.createElement('div');
  bar.className = 'goal-dock-bar';
  bar.title = activeGoal.blockedReason || activeGoal.objective;

  const glyph = document.createElement('span');
  glyph.className = 'goal-dock-glyph';
  glyph.setAttribute('aria-hidden', 'true');
  glyph.innerHTML = '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.45"><circle cx="8" cy="8" r="6"/><circle cx="8" cy="8" r="2.6"/><circle cx="8" cy="8" r="0.8" fill="currentColor" stroke="none"/></svg>';

  const phase = document.createElement('span');
  phase.className = 'goal-dock-phase';
  phase.dataset.phase = activeGoal.phase === 'active' && activeGoal.activation === 'disarmed' ? 'disarmed' : activeGoal.phase;
  phase.textContent = goalPhaseLabel(activeGoal);

  if (goalEditing) {
    const input = document.createElement('input');
    input.type = 'text';
    input.className = 'goal-dock-edit-input';
    input.value = activeGoal.objective;
    input.setAttribute('aria-label', '编辑目标');
    input.disabled = goalActionBusy;

    const actions = document.createElement('div');
    actions.className = 'goal-dock-actions';
    const saveBtn = document.createElement('button');
    saveBtn.type = 'button';
    saveBtn.className = 'goal-dock-btn';
    saveBtn.title = '保存目标';
    saveBtn.setAttribute('aria-label', '保存目标');
    saveBtn.disabled = goalActionBusy;
    saveBtn.innerHTML = '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3.5 8.5 6.5 11.5 12.5 4.5"/></svg>';
    const commitEdit = () => {
      const nextObj = input.value.trim();
      if (!nextObj) return;
      goalEditing = false;
      void runGoalCommandAction(`/goal edit ${nextObj}`);
    };
    saveBtn.addEventListener('click', commitEdit);

    const cancelBtn = document.createElement('button');
    cancelBtn.type = 'button';
    cancelBtn.className = 'goal-dock-btn';
    cancelBtn.title = '取消编辑';
    cancelBtn.setAttribute('aria-label', '取消编辑');
    cancelBtn.disabled = goalActionBusy;
    cancelBtn.innerHTML = '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4.2 4.2l7.6 7.6M11.8 4.2l-7.6 7.6"/></svg>';
    cancelBtn.addEventListener('click', () => { goalEditing = false; renderGoalDock(); });

    input.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); commitEdit(); }
      else if (e.key === 'Escape') { e.preventDefault(); goalEditing = false; renderGoalDock(); }
    });
    actions.append(saveBtn, cancelBtn);
    bar.append(glyph, phase, input, actions);
    goalDock.replaceChildren(bar);
    setTimeout(() => { input.focus(); input.setSelectionRange(input.value.length, input.value.length); }, 0);
    return;
  }

  const objSpan = document.createElement('span');
  objSpan.className = 'goal-dock-objective';
  objSpan.textContent = activeGoal.objective;
  objSpan.title = activeGoal.objective;

  const roundsSpan = document.createElement('span');
  roundsSpan.className = 'goal-dock-rounds';
  roundsSpan.textContent = `${activeGoal.roundsStarted || 0}/${activeGoal.maxGoalRounds || 256}`;

  const actions = document.createElement('div');
  actions.className = 'goal-dock-actions';

  const editBtn = document.createElement('button');
  editBtn.type = 'button';
  editBtn.className = 'goal-dock-btn';
  editBtn.title = '编辑目标';
  editBtn.setAttribute('aria-label', '编辑目标');
  editBtn.disabled = goalActionBusy;
  editBtn.innerHTML = '<svg viewBox="0 0 16 16" width="13.5" height="13.5" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"><path d="M11.3 2.7a1.5 1.5 0 0 1 2.1 2.1L5.8 12.4 3 13l.6-2.8 7.7-7.5Z"/></svg>';
  editBtn.addEventListener('click', () => { goalEditing = true; renderGoalDock(); });

  const needResume = activeGoal.phase !== 'active' || activeGoal.activation === 'disarmed';
  const toggleBtn = document.createElement('button');
  toggleBtn.type = 'button';
  toggleBtn.className = 'goal-dock-btn';
  toggleBtn.title = needResume ? '恢复目标' : '暂停目标';
  toggleBtn.setAttribute('aria-label', needResume ? '恢复目标' : '暂停目标');
  toggleBtn.disabled = goalActionBusy;
  toggleBtn.innerHTML = needResume
    ? '<svg viewBox="0 0 16 16" width="13.5" height="13.5" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"><path d="M5 3.6 12.2 8 5 12.4V3.6Z"/></svg>'
    : '<svg viewBox="0 0 16 16" width="13.5" height="13.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M5.6 3.8v8.4M10.4 3.8v8.4"/></svg>';
  toggleBtn.addEventListener('click', () => {
    void runGoalCommandAction(needResume ? '/goal resume' : '/goal pause');
  });

  const clearBtn = document.createElement('button');
  clearBtn.type = 'button';
  clearBtn.className = 'goal-dock-btn';
  clearBtn.title = '清除目标';
  clearBtn.setAttribute('aria-label', '清除目标');
  clearBtn.disabled = goalActionBusy;
  clearBtn.innerHTML = '<svg viewBox="0 0 16 16" width="13.5" height="13.5" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"><path d="M3.2 4.5h9.6M6.2 2.7h3.6M5.5 4.5v8.2a1 1 0 0 0 1 1h3a1 1 0 0 0 1-1V4.5"/></svg>';
  clearBtn.addEventListener('click', () => {
    void runGoalCommandAction('/goal clear');
  });

  actions.append(editBtn, toggleBtn, clearBtn);
  bar.append(glyph, phase, objSpan, roundsSpan, actions);
  goalDock.replaceChildren(bar);
}
window.renderGoalDock = renderGoalDock;

function presentHostCommandOutcome(line, result) {
  const ok = result?.kind === 'success';
  const rawText = String(result?.text || (ok ? '命令已执行，内核没有给出说明。' : '内核没有返回说明。'));
  const cmdName = window.BBAHostCommands?.nameOf?.(line) || '';
  if (cmdName === 'goal') {
    if (!ok) {
      addMessage('目标设置失败', rawText, 'notice-message');
      return;
    }
    applyGoalTextFallback(line, rawText);
    if (/no active goal/i.test(rawText) && !activeGoal) {
      addMessage('当前未设置目标', '输入 /goal <目标描述> 即可在输入框上方开启持久化目标。', 'notice-message');
    }
    return;
  }
  addMessage(ok ? '命令完成' : '命令失败', rawText, 'notice-message');
}

async function runHostCommand(line) {
  const host = window.BBAHostCommands;
  if (!host) return;
  addMessage('你', line, 'user-message');
  setBusy(true); status('执行命令');
  try {
    const result = await host.execute(line);
    presentHostCommandOutcome(line, result);
  } catch (error) {
    addMessage('命令失败', describeError(error), 'notice-message');
  } finally {
    setBusy(false); status(connected ? '内核已连接' : '内核已退出', connected);
  }
}

// The kernel is up: ask it what it offers. `connectKernel` dispatches this once the
// connection is confirmed, so the list is never guessed before the kernel can answer.
window.addEventListener('bba-kernel-ready', () => { void registerHostCommands(); });
window.addEventListener('bba-palette-open', () => { void registerHostCommands(); });

async function exportCurrentConversation(mode = 'copy') {
  const turns = transcriptSnapshot();
  const isTask = Boolean(chatTaskId);
  const id = isTask ? chatTaskId : (independentSession?.id || '');
  if (!turns.length && !id) {
    addMessage('提示', '当前对话还没有可导出的内容；你也可以点击「打开目录」查看历史对话归档。', 'notice-message');
    return null;
  }
  const result = await request('conversation-export', {
    id,
    kind: isTask ? 'task' : 'independent',
    turns,
    workspace_id: independentSession?.workspaceId || selectedWorkspace?.id || null,
    workspace_path: selectedWorkspace?.path || null,
    mode,
  });
  if (result?.canceled) return result;
  const where = result?.file_path ? `\n明文路径：${result.file_path}` : (result?.dir ? `\n归档目录：${result.dir}` : '');
  const label = mode === 'copy' ? '已复制当前完整对话（Markdown）到剪贴板，可直接粘贴给其他 AI 分析。' : `已导出对话记录到：\n${result?.file_path || ''}`;
  addMessage('对话导出完成', `${label}${where}`, 'notice-message');
  return result;
}

async function openReadableTranscriptsDir() {
  const res = await request('readable-transcripts-open', {});
  if (res?.dir) {
    addMessage('可读对话目录', `已同步 ${res.synced ?? 0} 条记录并打开目录：\n${res.dir}\n最新对话入口：${res.latest_path || '(暂无)'}`, 'notice-message');
  }
  return res;
}

(function registerTranscriptActions() {
  if (window.BBACommands?.register) {
    window.BBACommands.register({
      id: 'local.transcript',
      slash: 'transcript',
      title: '复制并导出当前完整对话（供其他 AI 分析）',
      hint: '生成明文 Markdown + 打开 readable-transcripts 归档路径',
      run: () => { void exportCurrentConversation('copy').catch(err => addMessage('导出失败', describeError(err), 'notice-message')); },
    });
    window.BBACommands.refresh?.();
  }
  for (const id of ['export-conversation-btn', 'overview-export-conversation']) {
    document.getElementById(id)?.addEventListener('click', () => {
      void exportCurrentConversation(id === 'overview-export-conversation' ? 'save' : 'copy')
        .catch(err => addMessage('导出失败', describeError(err), 'notice-message'));
    });
  }
  for (const id of ['open-transcripts-btn', 'overview-open-transcripts']) {
    document.getElementById(id)?.addEventListener('click', () => {
      void openReadableTranscriptsDir()
        .catch(err => addMessage('打开目录失败', describeError(err), 'notice-message'));
    });
  }
})();

// ---------- 左侧圆点对话导航 + 悬浮预览卡片 ----------
(function setupTurnMinimap() {
  const nav = document.getElementById('turn-minimap');
  const preview = document.getElementById('turn-minimap-preview');
  if (!nav || !preview || !transcript) return;
  let entries = [];
  let hideTimer = null;

  function collectEntries() {
    const nodes = [...transcript.children];
    const list = [];
    for (let i = 0; i < nodes.length; i++) {
      const el = nodes[i];
      if (!el.classList.contains('user-message')) continue;
      if (!el.dataset.turnTime) {
        const d = new Date();
        el.dataset.turnTime = `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
      }
      const userText = (el.dataset.raw || el.querySelector('.message-body')?.textContent || '').trim();
      let assistantText = '';
      for (let j = i + 1; j < nodes.length; j++) {
        if (nodes[j].classList.contains('user-message')) break;
        if (nodes[j].classList.contains('assistant-message') && !nodes[j].classList.contains('streaming-message')) {
          assistantText = (nodes[j].dataset.raw || nodes[j].querySelector('.message-body')?.textContent || '').trim();
        }
      }
      list.push({ el, userText, assistantText, time: el.dataset.turnTime });
    }
    return list;
  }

  function showPreview(dot, item, index, total) {
    clearTimeout(hideTimer);
    preview.textContent = '';
    const titleEl = document.createElement('div');
    titleEl.className = 'turn-minimap-preview-title';
    titleEl.textContent = item.userText || '对话消息';
    const bodyEl = document.createElement('div');
    bodyEl.className = 'turn-minimap-preview-body';
    bodyEl.textContent = item.assistantText || '等待回复…';
    const footEl = document.createElement('div');
    footEl.className = 'turn-minimap-preview-foot';
    const countEl = document.createElement('span');
    countEl.textContent = `${index + 1} of ${total}`;
    const timeEl = document.createElement('span');
    timeEl.textContent = item.time || '';
    footEl.append(countEl, timeEl);
    preview.append(titleEl, bodyEl, footEl);
    preview.hidden = false;

    const convRect = nav.parentElement.getBoundingClientRect();
    const dotRect = dot.getBoundingClientRect();
    const cardH = preview.offsetHeight || 110;
    const rawTop = dotRect.top - convRect.top - cardH / 2 + 3;
    const clampedTop = Math.max(58, Math.min(rawTop, convRect.height - cardH - 96));
    preview.style.top = `${Math.round(clampedTop)}px`;
  }

  function hidePreview() {
    clearTimeout(hideTimer);
    hideTimer = setTimeout(() => { preview.hidden = true; }, 90);
  }

  function updateActiveDot() {
    if (!entries.length) return;
    const tRect = transcript.getBoundingClientRect();
    let activeIdx = entries.length - 1;
    for (let i = 0; i < entries.length; i++) {
      const r = entries[i].el.getBoundingClientRect();
      if (r.top <= tRect.top + 140) activeIdx = i;
    }
    const dots = nav.querySelectorAll('.turn-minimap-dot');
    dots.forEach((d, idx) => d.classList.toggle('active', idx === activeIdx));
  }

  function rebuild() {
    entries = collectEntries();
    nav.textContent = '';
    if (entries.length < 1) {
      nav.hidden = true;
      preview.hidden = true;
      return;
    }
    nav.hidden = false;
    const total = entries.length;
    entries.forEach((item, idx) => {
      const dot = document.createElement('button');
      dot.type = 'button';
      dot.className = 'turn-minimap-dot';
      dot.setAttribute('aria-label', `跳转到第 ${idx + 1} 轮对话`);
      dot.addEventListener('mouseenter', () => showPreview(dot, item, idx, total));
      dot.addEventListener('focus', () => showPreview(dot, item, idx, total));
      dot.addEventListener('mouseleave', hidePreview);
      dot.addEventListener('blur', hidePreview);
      dot.addEventListener('click', () => {
        preview.hidden = true;
        item.el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
      nav.append(dot);
    });
    updateActiveDot();
  }

  const mo = new MutationObserver(() => rebuild());
  mo.observe(transcript, { childList: true });
  transcript.addEventListener('scroll', updateActiveDot, { passive: true });
  rebuild();
})();

// ---------- Docker 探针设置（个人版） ----------
// The probe address used to live only in a JSON file the user had to find by hand.
// The kernel reads BBA_PROBE_URL at spawn time, so a saved change needs a restart;
// the status line says so instead of implying the running session already switched.
(() => {
  const urlInput = document.getElementById('probe-url');
  const tokenInput = document.getElementById('probe-token');
  const oobInput = document.getElementById('probe-oob-domain');
  const saveBtn = document.getElementById('probe-save');
  const testBtn = document.getElementById('probe-test');
  const statusEl = document.getElementById('probe-status');
  const resultEl = document.getElementById('probe-test-result');
  if (!urlInput || !saveBtn) return;

  const setStatus = (text, isError = false) => {
    if (!statusEl) return;
    statusEl.textContent = text || '';
    statusEl.style.color = isError ? 'var(--danger, #d9534f)' : '';
  };

  async function loadProbeConfig() {
    try {
      const res = await window.workbench?.call?.('probe-config-get');
      if (res?.__workbenchIpcError) throw new Error(res.message || '读取探针配置失败');
      if (!res) return;
      urlInput.value = res.probe_url || '';
      tokenInput.value = res.probe_token || '';
      oobInput.value = res.shared_oob_domain || '';
      setStatus(res.exists ? `已从 ${res.path} 读取` : '尚未保存，当前使用默认地址 http://127.0.0.1:8910');
    } catch (err) {
      setStatus(`读取失败：${err?.message || err}`, true);
    }
  }

  saveBtn.addEventListener('click', async () => {
    saveBtn.disabled = true;
    setStatus('正在保存…');
    try {
      const res = await window.workbench?.call?.('probe-config-save', {
        probe_url: urlInput.value.trim(),
        probe_token: tokenInput.value.trim(),
        shared_oob_domain: oobInput.value.trim(),
      });
      if (res?.__workbenchIpcError) throw new Error(res.message || '保存失败');
      setStatus(res?.restart_required
        ? '已保存。重启应用后生效（内核在启动时读取探针地址）。'
        : '已保存。');
    } catch (err) {
      setStatus(`保存失败：${err?.message || err}`, true);
    } finally {
      saveBtn.disabled = false;
    }
  });

  testBtn?.addEventListener('click', async () => {
    testBtn.disabled = true;
    if (resultEl) { resultEl.hidden = false; resultEl.textContent = '正在测试探针连通性…'; }
    try {
      const res = await window.workbench?.call?.('probe-test', {
        probe_url: urlInput.value.trim(),
        probe_token: tokenInput.value.trim(),
      });
      if (res?.__workbenchIpcError) throw new Error(res.message || '测试失败');
      if (!resultEl) return;
      if (res?.ok) {
        const engines = Array.isArray(res.engines) && res.engines.length ? res.engines.join('、') : '未报告';
        resultEl.textContent = `✓ 探针可达 (${res.latency_ms}ms) · ${res.probe_url} · ${res.service || 'probe'} ${res.version || ''} · 引擎：${engines}`;
        resultEl.style.color = 'var(--ok, #3c9d5d)';
      } else {
        resultEl.textContent = `✕ 探针不可达：${res?.error || '未知错误'}（${res?.probe_url || ''}）`;
        resultEl.style.color = 'var(--danger, #d9534f)';
      }
    } catch (err) {
      if (resultEl) {
        resultEl.textContent = `✕ 测试失败：${err?.message || err}`;
        resultEl.style.color = 'var(--danger, #d9534f)';
      }
    } finally {
      testBtn.disabled = false;
    }
  });

  window.addEventListener('bba-settings-section', event => {
    if (event.detail?.section === 'probe') void loadProbeConfig();
  });
})();

// ---------- 自动更新（管理版 / 控制端） ----------
// The updater runs in the main process; this panel only reflects its state and
// offers the two actions a person actually needs: check now, and restart to
// install once a build has been downloaded.
(() => {
  const card = document.getElementById('update-card');
  const stateText = document.getElementById('update-state-text');
  const progressWrap = document.getElementById('update-progress-wrap');
  const progressBar = document.getElementById('update-progress-bar');
  const checkBtn = document.getElementById('update-check-btn');
  const installBtn = document.getElementById('update-install-btn');
  if (!card || !stateText) return;

  let pollTimer = null;

  const PHASE_TEXT = {
    idle: '等待检查更新…',
    checking: '正在检查更新…',
    available: '发现新版本，正在下载…',
    downloading: '正在下载更新…',
    downloaded: '更新已下载，重启后自动安装。',
    'up-to-date': '已是最新版本。',
    error: '检查更新失败。',
    disabled: '当前版本不支持自动更新。',
  };

  function render(state) {
    if (!state) return;
    // Personal builds have no feed; hide the whole card rather than showing a
    // permanently disabled control.
    if (!state.supported && state.phase === 'disabled' && state.error !== 'not_packaged') {
      card.hidden = true;
      return;
    }
    card.hidden = false;

    let text = PHASE_TEXT[state.phase] || '未知状态';
    if (state.phase === 'available' && state.available_version) {
      text = `发现新版本 v${state.available_version}，正在下载…`;
    }
    if (state.phase === 'downloaded' && state.available_version) {
      text = `v${state.available_version} 已下载，重启后自动安装。`;
    }
    if (state.phase === 'up-to-date' && state.current_version) {
      text = `已是最新版本（v${state.current_version}）。`;
    }
    if (state.phase === 'error' && state.error) {
      text = `检查更新失败：${state.error}`;
    }
    if (state.phase === 'disabled' && state.error === 'not_packaged') {
      text = '开发模式不检查更新。';
    }
    stateText.textContent = text;

    const showProgress = state.phase === 'downloading' || state.phase === 'available';
    progressWrap.hidden = !showProgress;
    if (showProgress) {
      const pct = Number.isFinite(state.progress_percent) ? state.progress_percent : 0;
      progressBar.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    }

    installBtn.hidden = state.phase !== 'downloaded';
    checkBtn.disabled = state.phase === 'checking' || state.phase === 'downloading';
  }

  async function refresh() {
    try {
      const state = await window.workbench?.call?.('update-status');
      if (state?.__workbenchIpcError) return;
      render(state);
    } catch { /* a status read must never surface an error dialog */ }
  }

  function startPolling() {
    if (pollTimer) return;
    // Download progress only exists in the main process, so poll while the
    // panel is open. 2s is fast enough to look live without busy-looping.
    pollTimer = setInterval(() => { void refresh(); }, 2000);
  }

  function stopPolling() {
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  }

  checkBtn?.addEventListener('click', async () => {
    checkBtn.disabled = true;
    stateText.textContent = '正在检查更新…';
    try {
      const state = await window.workbench?.call?.('update-check');
      if (state?.__workbenchIpcError) throw new Error(state.message || '检查失败');
      render(state);
    } catch (err) {
      stateText.textContent = `检查更新失败：${err?.message || err}`;
    } finally {
      checkBtn.disabled = false;
    }
  });

  installBtn?.addEventListener('click', async () => {
    installBtn.disabled = true;
    try {
      const res = await window.workbench?.call?.('update-install');
      if (res?.__workbenchIpcError || !res?.ok) {
        throw new Error(res?.error || res?.message || '安装失败');
      }
      stateText.textContent = '正在重启并安装更新…';
    } catch (err) {
      stateText.textContent = `安装失败：${err?.message || err}`;
      installBtn.disabled = false;
    }
  });

  window.addEventListener('bba-settings-section', event => {
    if (event.detail?.section === 'account') {
      void refresh();
      startPolling();
    } else {
      stopPolling();
    }
  });

  void refresh();
})();
