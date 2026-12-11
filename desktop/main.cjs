'use strict';
const { app, BrowserWindow, ipcMain, session, safeStorage, Menu, webContents, dialog, Tray, nativeImage } = require('electron');
const path = require('node:path');
const fs = require('node:fs/promises');
const { TextDecoder } = require('node:util');
const { createHash, randomUUID } = require('node:crypto');
const { pathToFileURL } = require('node:url');

// A detached or closed stdout pipe turns every console write into an EPIPE throw, and a
// throw inside an event callback becomes an uncaught exception that kills the main
// process. Logging must never be able to do that: swallow the write error and keep the
// message in a bounded ring so the failure is still inspectable.
const logRing = [];
// A file sink is the only channel that survives a wedged IPC bridge or a closed stdout.
const LOG_FILE = require('node:path').join(require('node:os').tmpdir(), 'bba-desktop-main.log');
function appendLogLine(text) {
  try { require('node:fs').appendFileSync(LOG_FILE, text + '\n'); } catch { /* sink is best-effort */ }
}
for (const level of ['log', 'warn', 'error']) {
  console[level] = (...args) => {
    const text = args.map(String).join(' ');
    try { logRing.push({ level, at: Date.now(), text: text.slice(0, 500) }); }
    catch { /* ring is best-effort */ }
    if (logRing.length > 200) logRing.shift();
    // The file sink is the only destination. Writing to stdout from a packaged app is
    // not needed (nobody reads it) and a closed pipe turns every log call into a throw
    // that kills the main process, so it is not attempted at all.
    appendLogLine(`${new Date().toISOString()} ${level}: ${text.slice(0, 800)}`);
  };
}
process.on('uncaughtException', (error) => {
  // Never re-enter console here: if the failure IS a broken stdout, logging through it
  // throws again and the handler recurses until the process is wedged. The file sink is
  // the only safe destination.
  appendLogLine(`${new Date().toISOString()} FATAL uncaught: ${String(error && error.stack || error).slice(0, 800)}`);
});
process.on('unhandledRejection', (reason) => {
  appendLogLine(`${new Date().toISOString()} FATAL unhandled rejection: ${String(reason && reason.stack || reason).slice(0, 800)}`);
});
const {
  targetURL,
  httpTargetURL,
  targetURLForScope,
  inScope,
  sameSiteSubresource,
  ALLOW_EXTERNAL_TARGETS,
  isLoginProviderURL,
  shouldAllowBrowserRequest,
  shouldAllowPopupURL,
  sanitizeBrowserUserAgent,
} = require('./policy.cjs');
const { authorizedScopeMatches, createPassiveWebScope, validatePassiveWebScope } = require('./authorized-web-scope.cjs');
const { TaskClient } = require('./task-client.cjs');
const { cancelTaskOnce } = require('./task-control.cjs');
const { TaskBrowserSessionStore, taskPartition, freshEvaluatorPartition } = require('./task-browser-session.cjs');
const { TaskChatHistoryStore } = require('./task-chat-history.cjs');
const { ConversationStore } = require('./conversation-store.cjs');
const {
  defaultReadableRoot,
  formatConversationMarkdown,
  rebuildReadableIndex,
  removeReadableRecord,
  syncAllReadableTranscripts,
  syncSingleReadableTranscript,
} = require('./readable-transcripts.cjs');
const { BrowserSourceCapture } = require('./source-capture.cjs');
const { selectRepositorySnapshot } = require('./repository-selection.cjs');
const { selectDependencySnapshot } = require('./dependency-selection.cjs');
const { browserDialogGateReason, isTaskBoundAutomatedBrowserDialog } = require('./task-browser-dialog-gate.cjs');
const { BrowserInterception } = require('./browser-interception.cjs');
function getCdpFill() { return require('./browser-fill-cdp.cjs'); }
function getTaskLocalProxySession() { return require('./task-local-proxy-session.cjs'); }
function getLoopbackMitmCert() { return require('./loopback-mitm-cert.cjs'); }
const { executeVisibleBrowserCommand, validateVisibleBrowserCommand } = require('./visible-browser-executor.cjs');
const { loadVisibleTargetPage, loadVisibleSafeLink } = require('./visible-page-navigation.cjs');
const { SafeNavigationRegistry } = require('./safe-navigation.cjs');
const { appendAgentPageContext, currentAgentPageNavigationContext } = require('./agent-page-context.cjs');
const editionConfig = require('./edition-config.cjs');
const managedPolicy = require('./managed-policy.cjs');
const managedAuthClient = require('./managed-auth-client.cjs');
const { createManagedControlServer } = require('./managed-control-server.cjs');
const autoUpdate = require('./auto-update.cjs');

const appEdition = editionConfig.resolveEdition({
  argv: process.argv,
  env: process.env,
  rootDir: __dirname,
  isPackaged: app.isPackaged,
});
let managedSession = null;
let managedLogoutReason = '';
let managedHeartbeatTimer = null;
let managedHeartbeatFailures = 0;
let managedHeartbeatIntervalSec = 60;
let managedSseAbortController = null;
let managedSseReconnectTimer = null;
let managedAuditQueue = [];
let managedAuditFlushTimer = null;
// Auto-update is created lazily once the app is ready; null means "not started".
let updater = null;
let managedWorkbenchAttached = false;
let managedTeamIntel = { suppressions: [], knowledge: [], probe_node: null };
let adminControlServer = null;
let adminServerStartupIssue = null;

// Prepended to every turn. The DSH base profile ships a coding-agent persona, so
// without this the assistant answers a plain question with internal field names
// (A0_source_inventory, sink_guard, bba_explain_crossing) that mean nothing to
// the person asking. This states the role, the audience and the output shape.
// The kernel's own permission presets (dsh-permission-presets). Anything else is
// refused rather than passed through, so the UI cannot invent a mode the runtime
// does not implement.
const PERMISSION_MODES = Object.freeze(['read-only', 'workspace-write', 'danger-full-access']);
const INVESTIGATOR_BRIEF = [
  'You are the investigation assistant inside Blackbox Analyze, a desktop security workbench.',
  'The person you are talking to is the operator running an authorized investigation. They are not reading logs; they want an answer.',
  '',
  'How to answer:',
  '- Write in the language they used. Plain sentences first; short lists only when listing distinct items.',
  '- Lead with the conclusion. Then say what evidence supports it.',
  '- Never paste internal field names, stage codes, tool ids or JSON at them. Translate: "the audit service is reachable" not "reachable: true, stage: A0_source_inventory".',
  '- If a term is genuinely necessary, explain it in the same sentence.',
  '- Say plainly when something is not evidence of a vulnerability. Do not inflate a health check into a finding.',
  '- When you need more information, ask one direct question instead of listing every option.',
  '',
  'What not to write:',
  '- Do not narrate what you are about to do ("I\'ll check the audit service status."). Just do it and report the result.',
  '- Do not open with a sentence in another language and then switch. Answer in their language throughout.',
  '- Do not restate the question before answering it.',
  '',
  'You may call the investigation tools. Use them to get facts, then report the facts in human terms.',
].join('\n');
const { validPlan: validAgentPlan } = require('./agent-turn-runner.js');
const { NETWORK_ISOLATION, statusForOrigin: browserIsolationStatus } = require('./network-isolation-presentation.js');
const { publicNetworkRecord, redactURL, requestShapeForTaskObservation,
  responseShapeForTaskObservation, sanitizeHeaders, transportErrorClass } = require('./http-observation.cjs');
function getManualHttpReplayModule() { return require('./manual-http-replay.cjs'); }
const { classifyReplayAgentResponse } = require('./replay-response-contract.cjs');
function getTaskBrowserHttp() { return require('./task-browser-http.cjs'); }
function getTaskReportExport() { return require('./task-report-export.cjs'); }
function getRongjiReport() { return require('./rongji-report-template.cjs'); }
function getBrowserMcp() { return require('./browser-mcp.cjs'); }
function getBrowserMcpBridge() { return require('./browser-mcp-bridge.cjs'); }
const { toIpcDto, ipcErrorDto } = require('./ipc-dto.cjs');
const { CORRELATION_HEADER, createBrowserTraceCorrelation,
  isDisposableLoopbackOrigin, loadDisposableBrowserCorrelationPrivateKey } = require('./runtime-trace-correlation.cjs');
// The audit service runs as a child process on a pipe by default. It used to be a server on
// port 8000, which meant a port that could be taken, a process that could outlive this app,
// and a service that could die without this app noticing -- all three happened. Set
// BBA_TASK_TRANSPORT=http to go back to the port, for debugging a running server by hand.
const { AuditPipeClient } = require('./audit-pipe-client.cjs');
const { createSessionExportEndpoint } = require('./session-export-endpoint.cjs');
const taskTransport = String(process.env.BBA_TASK_TRANSPORT || 'pipe').toLowerCase();
let sessionExportEndpoint = null;
// The task service is `app.audit_stdio` in this repository, so the child needs the repo
// root as both its cwd and its PYTHONPATH. `process.cwd()` is the Electron install
// directory when the app is launched from a shortcut or a packaged build, which made the
// child die with `No module named 'app'` and the renderer report "任务 API 当前无法连接".
// `__dirname` is `desktop/`, so its parent is the repo root regardless of how we started.
const REPO_ROOT = process.env.BBA_REPO_ROOT
  || (app.isPackaged ? process.resourcesPath : path.resolve(__dirname, '..'));
function requireExternalBridge(dirName, fileName) {
  return require(path.join(REPO_ROOT, dirName, fileName));
}
function loadPipeBridge(dirName, fileName, errPrefix) {
  const bridge = requireExternalBridge(dirName, fileName);
  if (auditPipe && typeof bridge.setTransport === 'function') {
    bridge.setTransport(async (route, body, timeoutMs) => {
      let res;
      try {
        res = await auditPipe.request('POST', route, body === undefined ? {} : body, timeoutMs);
      } catch (error) {
        const msg = String(error && error.message || error);
        const timedOut = error?.code === 'task_api_timeout' || /timeout/i.test(msg);
        throw new Error(timedOut ? `${errPrefix}_timeout: ${msg}` : `${errPrefix}_offline: ${msg}`);
      }
      if (res.status < 200 || res.status >= 300) {
        const parsed = res.body;
        const detail = (parsed && (parsed.detail || parsed.error)) || JSON.stringify(parsed || {}).slice(0, 200);
        throw new Error(`${errPrefix}_${res.status}: ${String(detail).slice(0, 300)}`);
      }
      return res.body;
    });
  }
  return bridge;
}
// Which interpreter runs the task service. A bare `python` on PATH is often a different
// environment than the one this repo's dependencies were installed into -- measured: the
// system Python 3.12 has no `httpx`, so the child died with `ModuleNotFoundError` and the
// renderer reported "任务 API 当前无法连接". Prefer the runtime this repo ships, then any
// candidate that can actually import the service's dependencies.
function resolveTaskPython() {
  if (process.env.BBA_PYTHON) return process.env.BBA_PYTHON;
  const roots = [REPO_ROOT];
  if (app.isPackaged && process.resourcesPath) {
    roots.push(path.resolve(process.resourcesPath, '..', '..', '..', '..'));
  }
  const candidates = [];
  if (app.isPackaged && process.resourcesPath) {
    candidates.push(path.join(process.resourcesPath, 'pentest-toolkit', 'python', 'python.exe'));
  }
  for (const root of roots) {
    candidates.push(
      path.join(root, 'research', 'desktop_interactive_workbench_v1',
        'python-runtime-20261028-r1', 'Scripts', 'python.exe'),
      path.join(root, '.venv', 'Scripts', 'python.exe'),
      path.join(root, 'venv', 'Scripts', 'python.exe'),
      path.join(root, 'tools', 'pentest-toolkit', 'stage', 'python', 'python.exe'),
      'D:\\Anaconda3\\python.exe',
    );
  }
  for (const candidate of candidates) {
    try { if (require('node:fs').existsSync(candidate)) return candidate; } catch { /* keep looking */ }
  }
  return 'python';
}
const TASK_PYTHON = resolveTaskPython();
const auditPipe = taskTransport === 'pipe' ? new AuditPipeClient({
  python: TASK_PYTHON,
  cwd: REPO_ROOT,
  env: {
    PYTHONPATH: REPO_ROOT,
    PYTHONIOENCODING: 'utf-8',
    ...(process.env.DATABASE_URL ? { DATABASE_URL: process.env.DATABASE_URL } : {}),
  },
}) : null;
const taskClient = new TaskClient(process.env.BBA_TASK_API_ORIGIN || 'http://127.0.0.1:8000',
  (...args) => fetch(...args), auditPipe ? { pipe: auditPipe } : {});
// Optional second brain: the DeepSeek Harness runtime.  It is opt-in because it needs a
// tool-capable model route; the built-in planner stays the default.
const { createDshBridge } = require('./dsh-bridge.cjs');
const { createKernelBridge } = require('./kernel-bridge.cjs');
const { createCustomizationsStore } = require('./workbench-customizations.cjs');
const { createSshManager } = require('./ssh-manager.cjs');
const modelConnection = require('./model-connection.cjs');
let customizationsStoreInstance = null;
let sshManagerInstance = null;
function getCustomizationsStore() {
  if (!customizationsStoreInstance) {
    customizationsStoreInstance = createCustomizationsStore({
      userDataDir: app.getPath('userData'),
      getWorkspacePath: () => agentWorkspace(),
    });
  }
  return customizationsStoreInstance;
}
function getSshManager() {
  if (!sshManagerInstance) {
    sshManagerInstance = createSshManager({
      userDataDir: app.getPath('userData'),
    });
  }
  return sshManagerInstance;
}
let dshBridge = null;
let dshWorkspace = null;
// Where the plugin's loopback command service is listening, and the token that proves a
// request came from the kernel we started. The plugin announces both on stderr at load
// time; the bridge forwards stderr, so this is read from there.
//
// The host commands (/compact, /goal, /plan, /permission, /feedback) live in the
// kernel's `commands` service, which the stdio JSON-RPC transport does not expose. The
// plugin serves them over loopback instead, and this is the desktop's client for it.
let dshCommandService = null;

// Read the plugin's announcement out of the kernel's stderr.
//
// The plugin prints one line at load time:
//   [bba-plugin] command service: url=http://127.0.0.1:55822 token=<64 hex chars>
// The bridge forwards stderr as `bridge/stderr` events, so this is where the address and
// the token arrive. A malformed line is ignored rather than half-applied: a URL without
// a token would produce a service that answers 401 on every call, which reads as "the
// kernel has no commands" instead of "the announcement was broken".
function readCommandServiceAnnouncement(text) {
  const match = /command service: url=(http:\/\/127\.0\.0\.1:\d+) token=([0-9a-f]{32,})/i.exec(String(text || ''));
  if (!match) return null;
  return { url: match[1], token: match[2] };
}

// One call to the plugin's command service.
//
// Loopback only, and the token is required: the service refuses a request without it,
// and this client never falls back to a plain URL. The timeout is bounded so a wedged
// kernel cannot hang the renderer's command list.
function callCommandService(route, body, timeoutMs = 20000) {
  if (!dshCommandService) return Promise.reject(new Error('dsh_command_service_unavailable'));
  const http = require('node:http');
  const target = new URL(dshCommandService.url + route);
  if (target.hostname !== '127.0.0.1') return Promise.reject(new Error('dsh_command_service_not_loopback'));
  const payload = JSON.stringify(body || {});
  return new Promise((resolve, reject) => {
    const request = http.request({
      hostname: target.hostname,
      port: target.port,
      path: target.pathname,
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        authorization: 'Bearer ' + dshCommandService.token,
        'content-length': Buffer.byteLength(payload),
      },
    }, response => {
      let raw = '';
      response.setEncoding('utf8');
      response.on('data', chunk => { raw += chunk; });
      response.on('end', () => {
        if (response.statusCode !== 200) {
          reject(new Error('dsh_command_service_' + response.statusCode));
          return;
        }
        try { resolve(JSON.parse(raw)); }
        catch { reject(new Error('dsh_command_service_bad_response')); }
      });
    });
    request.setTimeout(timeoutMs, () => { request.destroy(new Error('dsh_command_service_timeout')); });
    request.on('error', reject);
    request.end(payload);
  });
}
let dshBindingContract = 'unavailable';
let dshStarting = false;
let dshStartPromise = null;
let dshLastError = '';
let contextResetting = false;
let workspaceStartInProgress = false;
let taskBindingsInProgress = 0;
// A stop is acknowledged before taskkill finishes; keep its receipt so a new
// process cannot be started while the previous one may still be alive.
let dshClosing = null;
// The loopback control channel the kernel uses to ask this window to drive the page. Null
// until a kernel starts; stopped when the kernel goes away.
let kernelBridge = null;
let manualHttpReplayInstance = null;
function getManualHttpReplay() {
  if (!manualHttpReplayInstance) {
    const { ManualHttpReplay } = getManualHttpReplayModule();
    manualHttpReplayInstance = new ManualHttpReplay();
  }
  return manualHttpReplayInstance;
}
const screenshotDisabled = process.env.BBA_SMOKE_NO_SCREENSHOTS === '1';
const smoke = process.argv.includes('--smoke');
const mcpBrowser = process.argv.includes('--mcp-browser');
if (mcpBrowser) console.log = (...args) => console.error(...args);
const smokeRestore = process.argv.includes('--smoke-restore');
const smokeSourceFlowUi = process.argv.includes('--smoke-source-flow-ui');
const smokeTaskApiOffline = process.argv.includes('--smoke-task-api-offline');
const smokeCapabilityUi = process.argv.includes('--smoke-capability-ui');
const smokeCapabilityUiDom = process.argv.includes('--smoke-capability-ui-dom');
const smokeCapabilityUiTaskReportDom = process.argv.includes('--smoke-capability-ui-task-report-dom');
const smokeDialogAutomationUiDom = process.argv.includes('--smoke-dialog-automation-ui-dom');
const smokeTaskCreateUi = process.argv.includes('--smoke-task-create-ui');
const smokeSessionObserveUi = process.argv.includes('--smoke-session-observe-ui');
const smokeJoinedEvidenceUi = process.argv.includes('--smoke-joined-evidence-ui');
const smokeTaskChatHistory = process.argv.includes('--smoke-task-chat-history');
const smokeContextReset = process.argv.includes('--smoke-context-reset');
const smokeRealConversation = process.argv.includes('--smoke-real-conversation');
const smokeTaskChatHistoryPhase = process.env.BBA_SMOKE_TASK_CHAT_HISTORY_PHASE || '';
const smokeBrowserDialogE2E = process.env.BBA_SMOKE_BROWSER_DIALOG_E2E === '1';
const smokeBrowserDialogDeepseekChat = process.env.BBA_SMOKE_BROWSER_DIALOG_DEEPSEEK_CHAT === '1';
const smokeBrowserDialogStartRace = process.env.BBA_SMOKE_BROWSER_DIALOG_START_RACE === '1';
if(smokeBrowserDialogDeepseekChat&&!smokeBrowserDialogE2E)
  throw new Error('browser_dialog_deepseek_chat_requires_browser_dialog_e2e');
if(smokeBrowserDialogStartRace&&!smokeBrowserDialogE2E)
  throw new Error('browser_dialog_start_race_requires_browser_dialog_e2e');
const smokeSessionSetup = process.argv.includes('--smoke-session-setup');
const smokeSessionRestore = process.argv.includes('--smoke-session-restore');
// Packaged probe mode: run the session-chain probe with this very binary, so the
// chain is exercised by the shipped Electron build rather than by a dev runtime.
// Environment variables are accepted as well as the argv form, because a packaged
// app's command line goes through Chromium's switch handling and `--`-prefixed
// arguments are not reliably preserved.
const sessionChainArgs = (() => {
  const index = process.argv.indexOf('--e2e-session-chain');
  return index < 0 ? [] : process.argv.slice(index + 1, index + 3);
})();
const sessionChainMode = process.env.BBA_SESSION_CHAIN === '1' ||
  process.argv.includes('--e2e-session-chain');
const sessionChainApi = process.env.BBA_SESSION_CHAIN_API || sessionChainArgs[0];
const sessionChainResult = process.env.BBA_SESSION_CHAIN_RESULT || sessionChainArgs[1];
if (sessionChainMode) {
  // The probe writes real cookies into a task partition; it must never use the
  // user's own profile, so this mode always gets a throwaway one.
  const os = require('node:os');
  const fsSync = require('node:fs');
  app.setPath('userData',
    fsSync.mkdtempSync(path.join(os.tmpdir(), 'bba-chain-pkg-')));
  // Marker so a packaged run that never reaches the branch is distinguishable
  // from one that reached it and failed.
  try {
    if (typeof sessionChainResult === 'string' && sessionChainResult)
      fsSync.writeFileSync(`${sessionChainResult}.started`,
        JSON.stringify({ at: Date.now(), pid: process.pid }), 'utf8');
  } catch { /* the probe will report the real failure */ }
}
const smokeExistingReportTaskId = smoke && process.env.BBA_SMOKE_EXISTING_REPORT_TASK_ID
  ? taskClient.id(process.env.BBA_SMOKE_EXISTING_REPORT_TASK_ID).slice(1) : null;
let smokeInterceptionTaskId = null, smokeTaskId = null;
let smokeFixtureOrigin = null, smokeFixtureUpstreamCa = null, smokePrecreatedTask = null;
const evidenceDir = path.resolve(process.env.BBA_SMOKE_EVIDENCE_DIR || path.join(__dirname, 'evidence'));
function traceSmokeStartup(stage, detail={}) {
  if(process.env.BBA_DESKTOP_E2E!=='1')return;
  try {
    const fsSync=require('node:fs');
    fsSync.mkdirSync(evidenceDir,{recursive:true});
    fsSync.appendFileSync(path.join(evidenceDir,'startup-trace.jsonl'),
      JSON.stringify({at:new Date().toISOString(),stage,...detail})+'\n','utf8');
  } catch {}
}
const testUserDataDir = process.env.BBA_DESKTOP_TEST_USER_DATA_DIR;
if((smokeContextReset||smokeRealConversation)&&(!smoke||process.env.BBA_DESKTOP_E2E!=='1'||process.env.BBA_SMOKE_NO_SCREENSHOTS!=='1'||!testUserDataDir))
  throw new Error('context_reset_smoke_requires_isolated_screenshot_free_e2e');
if(smokeContextReset||smokeRealConversation){
  const fsSync=require('node:fs'),temp=path.resolve(require('node:os').tmpdir()).toLowerCase()+path.sep;
  const profile=path.resolve(testUserDataDir).toLowerCase(),evidence=evidenceDir.toLowerCase();
  if(!profile.startsWith(temp)||!evidence.startsWith(temp)||fsSync.existsSync(testUserDataDir)||fsSync.existsSync(evidenceDir))
    throw new Error('context_reset_smoke_requires_new_temporary_paths');
}
if(smokeRealConversation&&!/^bba-managed-[A-Za-z0-9]+$/.test(String(process.env.BBA_DSH_PROFILE||'')))
  throw new Error('fixture_profile_required');
if (smokeTaskChatHistory && (!smoke || process.env.BBA_DESKTOP_E2E !== '1' ||
    process.env.BBA_SMOKE_NO_SCREENSHOTS !== '1' || !testUserDataDir ||
    !['seed', 'restore'].includes(smokeTaskChatHistoryPhase)))
  throw new Error('task_chat_history_smoke_requires_isolated_screenshot_free_e2e');
if (process.env.BBA_DESKTOP_E2E === '1' && (smoke || mcpBrowser || smokeRestore || smokeTaskApiOffline || smokeCapabilityUi || smokeCapabilityUiDom || smokeCapabilityUiTaskReportDom || smokeDialogAutomationUiDom || smokeTaskCreateUi || smokeSessionObserveUi || smokeJoinedEvidenceUi || smokeTaskChatHistory || smokeSessionSetup || smokeSessionRestore || smokeSourceFlowUi) && testUserDataDir) {
  const fsSync = require('node:fs');
  const resolved = path.resolve(testUserDataDir);
  fsSync.mkdirSync(resolved, { recursive: true });
  app.setPath('userData', resolved);
} else if (process.argv.includes('--export-conversations') || process.env.BBA_USER_DATA_DIR) {
  const argDir = process.argv.find(a => a.startsWith('--user-data-dir='))?.slice('--user-data-dir='.length)
    || process.env.BBA_USER_DATA_DIR || '';
  if (argDir) {
    const fsSync = require('node:fs');
    const resolved = path.resolve(argDir);
    fsSync.mkdirSync(resolved, { recursive: true });
    app.setPath('userData', resolved);
  }
}
let win, view, targetSession, targetProxy, browserSessionStore, taskChatHistoryStore, conversationStore, browserTaskId=null, targetProxyConfigured=false,
  targetProxyTlsTrustConfigured=false,browserVisible=false,lastBrowserBoundsRequest=null;
let targetAttachGeneration=0,targetAttachGenerationIssued=0,pendingTargetAttach=null;
let activeBrowserContext=null;
const usedFreshBrowserContextRefs=new Set();
let scope = '', paused = false, controller, rows = [], fixture, sourceCapture, browserInterception;
let latestVisibleCapture=null;
let screenshotCaptureApiCalls=0;
let scopeMainFrameNavigations=0;
let sourceAnalysisBusy=false;
let browserPageSavePromise=Promise.resolve();
let activeTask = null, pendingObservations = [], observationBatch = null, observationSavePromise = null, observationFlushTimer = null;
let activeRepositorySourceSnapshot = null;
let pendingInterceptions = [], interceptionBatch = null, interceptionSavePromise = null, interceptionFlushTimer = null;
let pendingBrowserActions=[],browserActionBatch=null,browserActionSavePromise=null,browserActionFlushTimer=null;
let browserDialogSavePromise=Promise.resolve();
const browserDialogTaskById=new Map();
let taskEventWatch = null;
let taskRecoveryWatch = null;
let activeBrowserExecution=null;
let activeBrowserHttpExecution=null;
let browserMcpBridge=null;
let browserMcpClosing=false;
let disposableBrowserCorrelationKeyAttempted=false,disposableBrowserCorrelationPrivateKey=null;
let disposableBrowserCorrelationHeadersIssued=0;
const seenBrowserCommands=new Set();
const taskPopupWindows=new Set();
function closeTaskPopupWindows(){
  for(const popup of [...taskPopupWindows]){
    try{if(!popup.isDestroyed())popup.close();}catch{}
  }
  taskPopupWindows.clear();
}
const safeNavigationRegistry=new SafeNavigationRegistry();
const PNG_SIGNATURE=Buffer.from([137,80,78,71,13,10,26,10]);
const lastTaskStatePath=()=>path.join(app.getPath('userData'),'last-audit-task.json');
// Which task the window is bound to right now. The audit plugin reads this file because it
// runs in the kernel process and cannot see this window. Kept separate from the last-task
// record: that one is for crash recovery, this one answers "what am I analysing".
const boundTaskPath=()=>path.join(app.getPath('userData'),'bound-audit-task.json');
async function writeBoundTask(taskId){
  if(taskId!==null)taskClient.id(taskId);
  const file=boundTaskPath(),temporary=file+'.tmp';
  await fs.mkdir(path.dirname(file),{recursive:true});
  try{
    await fs.writeFile(temporary,JSON.stringify({schema:'bba-desktop-bound-task-v1',task_id:taskId}),{encoding:'utf8'});
    await fs.rename(temporary,file);
  }catch(error){ await fs.rm(temporary,{force:true}).catch(()=>{}); throw error; }
}
// The IPC sender check compares against this exact URL, so it must name the page that
// is actually loaded. The compact UI is the only UI now: the old workbench page
// (index.html + renderer.js) was removed. BBA_SIMPLE_UI=0 is kept as an escape hatch
// only for the legacy e2e fixtures that still load their own page.
const simpleUIPage = process.env.BBA_SIMPLE_UI === '0' ? 'index.html' : 'simple-ui/index.html';
const uiURL = pathToFileURL(path.join(__dirname, simpleUIPage)).href;
const loginPage = 'simple-ui/login.html';
const loginURL = pathToFileURL(path.join(__dirname, loginPage)).href;
const adminPage = 'simple-ui/admin.html';
const adminURL = pathToFileURL(path.join(__dirname, adminPage)).href;
function capturedPng(image) {
  if(!image||typeof image.toPNG!=='function')return null;
  const bytes=image.toPNG();
  return Buffer.isBuffer(bytes)&&bytes.length>=24&&bytes.subarray(0,8).equals(PNG_SIGNATURE)?bytes:null;
}
async function captureSmokeScreenshot(target) {
  screenshotCaptureApiCalls++;
  if(screenshotDisabled)throw new Error('screenshot_capture_forbidden');
  return target.capturePage();
}
async function getDesktopCaptureSources(options) {
  screenshotCaptureApiCalls++;
  if(screenshotDisabled)throw new Error('screenshot_capture_forbidden');
  return require('electron').desktopCapturer.getSources(options);
}
function emit(type, data) {
  if (!win || win.isDestroyed()) return true;
  let dto;
  try { dto = toIpcDto({ type, data }, `event:${type}`); }
  catch (error) {
    traceSmokeStartup('workbench_event_dto_rejected', { event_type: type,
      error_code: String(error?.code || 'ipc_dto_rejected'),
      field_path: typeof error?.fieldPath === 'string' ? error.fieldPath.slice(0, 256) : null });
    console.error('Dropped non-DTO workbench event', type, error?.code || 'ipc_dto_rejected', error?.fieldPath || '');
    return false;
  }
  try {
    win.webContents.send('workbench-event', dto);
    if (type === 'page-source-analyzed')
      traceSmokeStartup('workbench_event_dto_sent', { event_type: type });
    return true;
  }
  catch (error) {
    traceSmokeStartup('workbench_event_send_failed', { event_type: type,
      error_code: String(error?.code || 'ipc_send_failed') });
    console.error('Workbench event send failed', type, error?.code || 'ipc_send_failed');
    return false;
  }
}
function log(message) { emit('log', { time: new Date().toISOString(), message }); }
function sameUiUrl(a, b) {
  if (typeof a !== 'string' || typeof b !== 'string') return false;
  if (a === b) return true;
  if (process.platform === 'win32' && a.startsWith('file:///') && b.startsWith('file:///')) {
    return a.toLowerCase() === b.toLowerCase();
  }
  return false;
}
function validSender(event) {
  if (!win || win.isDestroyed() || event.sender !== win.webContents) return false;
  const senderUrl = event.senderFrame?.url;
  if (appEdition === 'admin') return sameUiUrl(senderUrl, adminURL);
  if (appEdition === 'managed' && (!managedSession || managedSession.passwordChangeRequired)) return sameUiUrl(senderUrl, loginURL);
  return sameUiUrl(senderUrl, uiURL);
}
function mcpInternalEvent() { return { sender: win.webContents, senderFrame: { url: uiURL } }; }
function mcpPublicUrl(value) {
  try {
    const url = targetURL(value);
    return `${url.origin}${url.pathname}`;
  } catch { return null; }
}
function mcpPageGuard() {
  const contents = view?.webContents;
  if (!mcpBrowser || !contents || contents.isDestroyed?.() || !browserVisible || !view.getVisible?.())
    throw new Error('browser_unavailable');
  if (paused) throw new Error('browser_paused');
  if (sourceAnalysisBusy || activeBrowserExecution || activeBrowserHttpExecution ||
      browserInterception?.getState?.().enabled)
    throw new Error('browser_busy');
  let url;
  try { url = targetURL(contents.getURL()); }
  catch { throw new Error('local_fixture_scope_required'); }
  if (!scope || url.origin !== scope) throw new Error('browser_scope_mismatch');
  if (activeTask && (activeTask.status !== 'created' || activeTask.target_origin !== url.origin ||
      browserTaskId !== activeTask.id))
    throw new Error('task_state_changed');
  if (contents.session !== targetSession) throw new Error('browser_session_mismatch');
  return { contents, url, origin: url.origin };
}
const MCP_PAGE_SNAPSHOT_SCRIPT = `(() => {
  const clean = (value, limit=180) => String(value || '').replace(/\\s+/g, ' ').trim().slice(0, limit);
  const visible = element => {
    if (!element || element.hidden || element.getAttribute('aria-hidden') === 'true') return false;
    const style = getComputedStyle(element), rect = element.getBoundingClientRect();
    return style.display !== 'none' && style.visibility !== 'hidden' && rect.width > 0 && rect.height > 0;
  };
  const label = element => {
    const labelled = clean(element.getAttribute('aria-label'));
    if (labelled) return labelled;
    const ids = clean(element.getAttribute('aria-labelledby')).split(' ').filter(Boolean);
    const byId = ids.map(id => document.getElementById(id)?.innerText || '').join(' ');
    if (clean(byId)) return clean(byId);
    const labels = element.labels ? [...element.labels].map(row => row.innerText || '').join(' ') : '';
    if (clean(labels)) return clean(labels);
    return clean(element.innerText || element.value || element.getAttribute('placeholder') || element.getAttribute('title'));
  };
  const pathOf = value => {
    try { const url = new URL(value, location.href); return url.origin === location.origin ? url.pathname : null; }
    catch { return null; }
  };
  const headings = [...document.querySelectorAll('h1,h2,h3')].filter(visible).slice(0, 20)
    .map(element => clean(element.innerText, 160)).filter(Boolean);
  const controls = [...document.querySelectorAll('a[href],button,input[type=button],input[type=submit],input[type=reset],[role=button]')]
    .filter(visible).slice(0, 40).map(element => ({
      role: element.matches('a[href]:not([role=button])') ? 'link' : 'button',
      name: label(element), tag: element.localName,
      same_origin: element.localName !== 'a' || pathOf(element.href) !== null,
      path: element.localName === 'a' ? pathOf(element.href) : null,
    }));
  const forms = [...document.forms].filter(visible).slice(0, 20).map(form => ({
    method: String(form.method || 'get').toLowerCase(),
    same_origin: pathOf(form.action || location.href) !== null,
    action_path: pathOf(form.action || location.href),
    control_count: Math.min(form.elements?.length || 0, 256),
  }));
  const fields = [...document.querySelectorAll('input:not([type=hidden]),textarea,select')]
    .filter(visible).slice(0, 40).map(element => ({
      label: label(element), type: String(element.type || element.localName).toLowerCase(),
      required: element.required === true, disabled: element.disabled === true,
    }));
  return {
    title: clean(document.title, 200), ready_state: document.readyState,
    headings, visible_text: clean(document.body?.innerText || '', 8000),
    controls, forms, fields, content_untrusted: true,
    field_values_returned: false, screenshot_requested: false,
  };
})()`;
function mcpFindControlScript(role, name) {
  return `(() => {
    const role=${JSON.stringify(role)}, wanted=${JSON.stringify(name)};
    const clean=value=>String(value||'').replace(/\\s+/g,' ').trim();
    const visible=element=>{const style=getComputedStyle(element),rect=element.getBoundingClientRect();
      return !element.hidden&&element.getAttribute('aria-hidden')!=='true'&&style.display!=='none'&&
        style.visibility!=='hidden'&&rect.width>0&&rect.height>0;};
    const nameOf=element=>{
      const aria=clean(element.getAttribute('aria-label'));if(aria)return aria;
      const ids=clean(element.getAttribute('aria-labelledby')).split(' ').filter(Boolean);
      const labelled=ids.map(id=>document.getElementById(id)?.innerText||'').join(' ');if(clean(labelled))return clean(labelled);
      const labels=element.labels?[...element.labels].map(row=>row.innerText||'').join(' '):'';if(clean(labels))return clean(labels);
      return clean(element.innerText||element.value||element.getAttribute('title'));
    };
    const candidates=[...document.querySelectorAll('a[href],button,input[type=button],input[type=submit],input[type=reset],[role=button]')]
      .filter(element=>visible(element)&&nameOf(element)===wanted&&
        (role==='link'?(element.localName==='a'&&element.getAttribute('role')!=='button'):
          (element.localName!=='a'||element.getAttribute('role')==='button')));
    if(candidates.length!==1)return {status:candidates.length?'ambiguous':'not_found',count:candidates.length};
    const element=candidates[0],formOwner=element.form||element.closest('form')||null;
    const submitter=Boolean(formOwner&&((element.localName==='button'&&element.type==='submit')||
      (element.localName==='input'&&element.type==='submit')));
    const form=submitter?formOwner:null;
    const targetName=String((element.localName==='a'?element.target:
      submitter&&element.hasAttribute('formtarget')?element.formTarget:
        form?.target)||document.querySelector('base[target]')?.target||'_self').trim().toLowerCase();
    if(element.disabled||element.matches(':disabled')||element.hasAttribute('download')||
      targetName!=='_self'||
      (form&&[...form.elements].some(control=>String(control.type||'').toLowerCase()==='file')))
      return {status:'unsupported_target'};
    const method=form?String(submitter&&element.hasAttribute('formmethod')?element.formMethod:form.method||'get').toLowerCase():null;
    const formAction=form?(submitter&&element.hasAttribute('formaction')?element.formAction:form.action||location.href):null;
    if(method&& !['get','post'].includes(method))return {status:'unsupported_method'};
    element.scrollIntoView({block:'center',inline:'center'});
    const rect=element.getBoundingClientRect();
    return {status:'ready',role,tag:element.localName,name:nameOf(element),
      x:rect.left+rect.width/2,y:rect.top+rect.height/2,width:rect.width,height:rect.height,
      href:element.localName==='a'?element.href:null,
      form_method:method,form_action:formAction,form_target:targetName,
      origin:location.origin};
  })()`;
}
function mcpFindTextFieldScript(label) {
  return `(() => {
    const wanted=${JSON.stringify(label)},clean=value=>String(value||'').replace(/\\s+/g,' ').trim();
    const visible=element=>{const style=getComputedStyle(element),rect=element.getBoundingClientRect();
      return !element.hidden&&element.getAttribute('aria-hidden')!=='true'&&style.display!=='none'&&
        style.visibility!=='hidden'&&rect.width>0&&rect.height>0;};
    const nameOf=element=>{const aria=clean(element.getAttribute('aria-label'));if(aria)return aria;
      const ids=clean(element.getAttribute('aria-labelledby')).split(' ').filter(Boolean);
      const labelled=ids.map(id=>document.getElementById(id)?.innerText||'').join(' ');if(clean(labelled))return clean(labelled);
      const labels=element.labels?[...element.labels].map(row=>row.innerText||'').join(' '):'';if(clean(labels))return clean(labels);
      return clean(element.getAttribute('placeholder')||element.getAttribute('title'));};
    const candidates=[...document.querySelectorAll('input:not([type]),input[type=text],input[type=search],textarea')]
      .filter(element=>visible(element)&&!element.disabled&&!element.readOnly&&nameOf(element)===wanted);
    if(candidates.length!==1)return {status:candidates.length?'ambiguous':'not_found',count:candidates.length};
    const element=candidates[0];element.scrollIntoView({block:'center',inline:'center'});
    const rect=element.getBoundingClientRect();
    return {status:'ready',label:nameOf(element),tag:element.localName,type:element.type||'textarea',
      x:rect.left+rect.width/2,y:rect.top+rect.height/2,width:rect.width,height:rect.height,
      origin:location.origin};
  })()`;
}
function mcpTextFieldValueMatchesScript(label, value) {
  return `(() => {
    const wanted=${JSON.stringify(label)},expected=${JSON.stringify(value)},clean=value=>String(value||'').replace(/\\s+/g,' ').trim();
    const visible=element=>{const style=getComputedStyle(element),rect=element.getBoundingClientRect();
      return !element.hidden&&element.getAttribute('aria-hidden')!=='true'&&style.display!=='none'&&
        style.visibility!=='hidden'&&rect.width>0&&rect.height>0;};
    const nameOf=element=>{const aria=clean(element.getAttribute('aria-label'));if(aria)return aria;
      const ids=clean(element.getAttribute('aria-labelledby')).split(' ').filter(Boolean);
      const labelled=ids.map(id=>document.getElementById(id)?.innerText||'').join(' ');if(clean(labelled))return clean(labelled);
      const labels=element.labels?[...element.labels].map(row=>row.innerText||'').join(' '):'';if(clean(labels))return clean(labels);
      return clean(element.getAttribute('placeholder')||element.getAttribute('title'));};
    const candidates=[...document.querySelectorAll('input:not([type]),input[type=text],input[type=search],textarea')]
      .filter(element=>visible(element)&&!element.disabled&&!element.readOnly&&nameOf(element)===wanted);
    return candidates.length===1&&candidates[0].value===expected;
  })()`;
}
async function waitForMcpTextFieldValue(contents, origin, label, value) {
  const source=mcpTextFieldValueMatchesScript(label,value),deadline=Date.now()+2000;
  do {
    const current=mcpPageGuard();
    if(current.contents!==contents||current.origin!==origin)throw new Error('browser_context_changed');
    try {
      if(await contents.executeJavaScript(source,true))return;
    } catch {}
    await new Promise(resolve=>setTimeout(resolve,25));
  } while(Date.now()<deadline);
  throw new Error('browser_input_not_observed');
}
function mcpControlStillMatchesScript(role, name, expected) {
  return `(() => {
    const role=${JSON.stringify(role)},wanted=${JSON.stringify(name)},expected=${JSON.stringify(expected)};
    const clean=value=>String(value||'').replace(/\\s+/g,' ').trim();
    const nameOf=element=>{const aria=clean(element.getAttribute('aria-label'));if(aria)return aria;
      const ids=clean(element.getAttribute('aria-labelledby')).split(' ').filter(Boolean);
      const labelled=ids.map(id=>document.getElementById(id)?.innerText||'').join(' ');if(clean(labelled))return clean(labelled);
      const labels=element.labels?[...element.labels].map(row=>row.innerText||'').join(' '):'';if(clean(labels))return clean(labels);
      return clean(element.innerText||element.value||element.getAttribute('title'));};
    const candidates=[...document.querySelectorAll('a[href],button,input[type=button],input[type=submit],input[type=reset],[role=button]')]
      .filter(element=>nameOf(element)===wanted&&
        (role==='link'?(element.localName==='a'&&element.getAttribute('role')!=='button'):
          (element.localName!=='a'||element.getAttribute('role')==='button')));
    if(candidates.length!==1)return false;
    const element=candidates[0],formOwner=element.form||element.closest('form')||null,rect=element.getBoundingClientRect();
    const submitter=Boolean(formOwner&&((element.localName==='button'&&element.type==='submit')||
      (element.localName==='input'&&element.type==='submit')));
    const form=submitter?formOwner:null;
    const href=element.localName==='a'?element.href:null;
    const formMethod=form?String(submitter&&element.hasAttribute('formmethod')?element.formMethod:form.method||'get').toLowerCase():null;
    const formAction=form?(submitter&&element.hasAttribute('formaction')?element.formAction:form.action||location.href):null;
    const targetName=String((element.localName==='a'?element.target:
      submitter&&element.hasAttribute('formtarget')?element.formTarget:
        form?.target)||document.querySelector('base[target]')?.target||'_self').trim().toLowerCase();
    return location.origin===expected.origin&&href===expected.href&&formMethod===expected.form_method&&
      formAction===expected.form_action&&targetName===expected.form_target&&
      Math.abs(rect.left+rect.width/2-expected.x)<2&&
      Math.abs(rect.top+rect.height/2-expected.y)<2&&rect.width>0&&rect.height>0;
  })()`;
}
function mcpFieldFocusScript(label) {
  return `(() => {const wanted=${JSON.stringify(label)},clean=value=>String(value||'').replace(/\\s+/g,' ').trim();
    const nameOf=element=>{const aria=clean(element?.getAttribute?.('aria-label'));if(aria)return aria;
      const ids=clean(element?.getAttribute?.('aria-labelledby')).split(' ').filter(Boolean);
      const labelled=ids.map(id=>document.getElementById(id)?.innerText||'').join(' ');if(clean(labelled))return clean(labelled);
      const labels=element?.labels?[...element.labels].map(row=>row.innerText||'').join(' '):'';
      return clean(labels||element?.getAttribute?.('placeholder')||element?.getAttribute?.('title'));};
    return document.activeElement=== [...document.querySelectorAll('input:not([type]),input[type=text],input[type=search],textarea')]
      .filter(element=>nameOf(element)===wanted)[0];})()`;
}
function mcpTextFieldSelectionStateScript(label) {
  return `(() => {const wanted=${JSON.stringify(label)},clean=value=>String(value||'').replace(/\\s+/g,' ').trim();
    const nameOf=element=>{const aria=clean(element.getAttribute('aria-label'));if(aria)return aria;
      const ids=clean(element.getAttribute('aria-labelledby')).split(' ').filter(Boolean);
      const labelled=ids.map(id=>document.getElementById(id)?.innerText||'').join(' ');if(clean(labelled))return clean(labelled);
      const labels=element.labels?[...element.labels].map(row=>row.innerText||'').join(' '):'';
      return clean(labels||element.getAttribute('placeholder')||element.getAttribute('title'));};
    const fields=[...document.querySelectorAll('input:not([type]),input[type=text],input[type=search],textarea')]
      .filter(element=>nameOf(element)===wanted);
    if(fields.length!==1)return {status:fields.length?'ambiguous':'not_found'};
    const field=fields[0];
    return {status:'ready',focused:document.activeElement===field,
      start:Number.isInteger(field.selectionStart)?field.selectionStart:null,
      end:Number.isInteger(field.selectionEnd)?field.selectionEnd:null,
      length:field.value.length};})()`;
}
function redactedObservationURL(value) {
  return redactURL(value);
}
function emitNetworkRow(row) { emit('request', publicNetworkRecord(row)); }
// Two callers reach every task action: the legacy renderer passes the bare id string,
// the compact UI passes an object ({ id } or { task_id }). Reading only the string shape
// made every object-shaped call fail with "无效 task ID".
function taskIdFrom(data) {
  if (typeof data === 'string') return data;
  if (data && typeof data === 'object' && !Array.isArray(data)) {
    if (typeof data.task_id === 'string') return data.task_id;
    if (typeof data.id === 'string') return data.id;
  }
  return data;
}

function taskWebScope(task) {
  const value = task?.config?.scope_contract;
  return value ? validatePassiveWebScope(value) : null;
}
function taskLaneMode(task) {
  const value=task?.lane_mode;
  if(value===undefined||value===null)return 'joined'; // legacy rows predate explicit lanes
  if(!['source_only','website_only','joined'].includes(value))throw new Error('任务 lane 不受支持');
  if(value==='source_only'&&task.target_origin!==null)throw new Error('仅源码任务不应包含网站 origin');
  if(value!=='source_only'&&typeof task.target_origin!=='string')throw new Error('网页任务缺少授权 origin');
  return value;
}
function validateTaskRecord(task) {
  const lane=taskLaneMode(task);
  if(lane!=='source_only')supportedTaskOrigin(task);
  return lane;
}
function requireWebsiteTask(task) {
  if(taskLaneMode(task)==='source_only')throw new Error('仅源码任务没有网站访问能力');
  return task;
}
function supportedTaskOrigin(task) {
  if (!task || typeof task.target_origin !== 'string') throw new Error('任务缺少授权目标');
  const candidate = task.target_origin.endsWith('/') ? task.target_origin : task.target_origin + '/';
  let normalized;
  try { normalized = targetURL(candidate).origin; }
  catch {
    const scopeContract = taskWebScope(task);
    if (!scopeContract || !authorizedScopeMatches(scopeContract, candidate))
      throw new Error('任务目标缺少有效的明确授权范围');
    normalized = httpTargetURL(candidate).origin;
  }
  if (normalized !== task.target_origin) throw new Error('任务 origin 与持久记录不匹配');
  return normalized;
}
function normalizeTaskProxyOrigin(taskId,targetOrigin=null,scopeContract=null) {
  let origin=targetOrigin;
  if(activeTask?.id===taskId){
    if(!origin)origin=supportedTaskOrigin(activeTask);
    if(!scopeContract)scopeContract=taskWebScope(activeTask);
  }
  if(!origin&&scope)origin=scope;
  if(typeof origin!=='string')throw new Error('任务代理缺少授权 origin');
  const candidate=origin.endsWith('/')?origin:origin+'/';
  let normalized;
  try{normalized=targetURL(candidate).origin;}
  catch{
    if(!scopeContract||!authorizedScopeMatches(scopeContract,candidate))throw new Error('任务代理缺少有效的授权范围');
    normalized=httpTargetURL(candidate).origin;
  }
  if(normalized!==origin)throw new Error('任务代理 origin 不匹配');
  if(activeTask?.id===taskId&&supportedTaskOrigin(activeTask)!==origin)
    throw new Error('任务代理与当前任务不匹配');
  return origin;
}
function taskProxyPublicState(proxy=targetProxy,taskId=browserTaskId) {
  const snapshot=proxy?.getSnapshot?.();
  return {
    task_id:taskId||null,
    state:snapshot?.state||(taskId?'unavailable':'inactive'),
    origin:snapshot?.origin||null,
    transport_mode:snapshot?.transport_mode||null,
    local_bind_host:snapshot?.local_bind_host||null,
    session_proxy_configured:proxy===targetProxy&&targetProxyConfigured,
    tls_trust_configured:proxy===targetProxy&&targetProxyTlsTrustConfigured,
    forwarded_requests:snapshot?.forwarded_requests||0,
    rejected_requests:snapshot?.rejected_requests||0,
    upstream_errors:snapshot?.upstream_errors||0,
    connect_requests:snapshot?.connect_requests||0,
    connect_scope_rejections:snapshot?.connect_scope_rejections||0,
    connect_readiness_rejections:snapshot?.connect_readiness_rejections||0,
    https_tunnels_opened:snapshot?.https_tunnels_opened||0,
    https_decrypted_requests:snapshot?.https_decrypted_requests||0,
    mitm_certificate_fingerprint:snapshot?.mitm_certificate_fingerprint||null,
    active_connections:snapshot?.active_connections||0,
    scope_mode:snapshot?.scope_mode||null,
    scope_requests_remaining:snapshot?.scope_requests_remaining??null,
    pinned_address_count:snapshot?.pinned_address_count??null,
    scope_budget_service_errors:snapshot?.scope_budget_service_errors||0,
  };
}
async function currentTaskPageOrigin(contents, expectedOrigin, timeoutMs = 2000) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    if (!contents || contents.isDestroyed?.()) throw new Error('Chromium 页面不可用');
    const current = contents.getURL();
    if (current && current !== 'about:blank') {
      let pageOrigin;
      try { pageOrigin = httpTargetURL(current).origin; }
      catch { throw new Error('Chromium 当前页面 origin 与任务授权 origin 不一致'); }
      if (pageOrigin !== expectedOrigin)
        throw new Error('Chromium 当前页面 origin 与任务授权 origin 不一致');
      return pageOrigin;
    }
    if (Date.now() >= deadline)
      throw new Error('Chromium 页面尚未加载到任务授权 origin');
    await new Promise(resolve => setTimeout(resolve, 50));
  }
}
//: Origins where the app is allowed to *type the login for you*.
//: `new URL('http://[::1]:8080/').hostname` keeps the brackets, so both spellings
//: are listed.  Nothing here is a public address.
const SIMULATED_LOGIN_HOSTS=new Set(['127.0.0.1','localhost','[::1]','::1']);
//: The credential the app may fill in for a disposable local lab.  It is not a
//: secret by construction: it is the fixture's own account, and an override only
//: exists for a lab whose account the operator defined.  Never used off loopback.
const SIMULATED_LOGIN_DEFAULT=Object.freeze({user:'local-tester',pass:'local-only-not-a-secret'});
function simulatedLoginCredentials(){
  const user=String(process.env.BBA_SIMULATED_LOGIN_USER||'').trim();
  const pass=String(process.env.BBA_SIMULATED_LOGIN_PASS||'');
  if((user&&!pass)||(!user&&pass))throw new Error('simulated_login_credentials_incomplete');
  if(user.length>256||pass.length>512)throw new Error('simulated_login_credentials_too_long');
  return user?{user,pass}:{user:SIMULATED_LOGIN_DEFAULT.user,pass:SIMULATED_LOGIN_DEFAULT.pass};
}
function boundedChatMessages(messages) {
  if(!Array.isArray(messages)||messages.length<1||messages.length>16)throw new Error('无效对话请求');
  let expected='user',totalChars=0;
  for(const row of messages){
    if(!row||typeof row!=='object'||Array.isArray(row)||Object.keys(row).sort().join(',')!=='content,role'||
       row.role!==expected||typeof row.content!=='string'||!row.content.trim()||row.content.length>12000)
      throw new Error('对话必须按 user/assistant 轮流排列，单条不超过12000字');
    totalChars+=row.content.length;expected=expected==='user'?'assistant':'user';
  }
  if(messages.at(-1).role!=='user'||totalChars>32000)throw new Error('对话长度或轮次无效');
  return messages;
}
function taskOrigin(task) {
  const normalized=supportedTaskOrigin(task);
  if (task.status !== 'created') throw new Error('仅可绑定尚未启动的持久任务');
  return normalized;
}
async function rememberLastTask(taskId) {
  taskClient.id(taskId);
  const file=lastTaskStatePath(),temporary=file+'.tmp';
  await fs.mkdir(path.dirname(file),{recursive:true});
  try {
    await fs.writeFile(temporary,JSON.stringify({schema:'bba-desktop-last-task-v1',task_id:taskId}),{encoding:'utf8'});
    await fs.rename(temporary,file);
  } catch(error) { await fs.rm(temporary,{force:true}).catch(()=>{});throw error; }
}
async function restoreLastTask() {
  const file=lastTaskStatePath();let state;
  try {
    const raw=await fs.readFile(file,'utf8');
    if(Buffer.byteLength(raw,'utf8')>1024)throw new Error('恢复记录超出容量限制');
    state=JSON.parse(raw);
    if(!state||state.schema!=='bba-desktop-last-task-v1'||Object.keys(state).sort().join(',')!=='schema,task_id')
      throw new Error('恢复记录格式无效');
    taskClient.id(state.task_id);
  } catch(error) {
    if(error.code==='ENOENT')return null;
    emit('task-recovery-error',{message:'上次任务恢复记录不可用'});throw new Error('上次任务恢复记录不可用');
  }
  try {
    const task=await taskClient.get(state.task_id),lane=validateTaskRecord(task);
    const [events,report]=await Promise.all([
      taskClient.events(task.id,Math.max(0,task.revision-100)),taskClient.report(task.id)
    ]);
    const browserPage=lane==='source_only'?{state:'source_only'}:
      await browserSessionStore?.load(task.id,task.target_origin).catch(()=>({state:'unavailable'}))||{state:'unavailable'};
    const detail={task,events,report};
    emit('task-restored',{detail,browser_bound:false,browser_page_state:browserPage.state,
      recovery_pending:isInterruptedTask(task.status)});
    startTaskEventStream(task);
    startInterruptedRecoveryWatch(task);
    return detail;
  } catch(error) {
    emit('task-recovery-error',{message:'无法从任务服务恢复上次调查；请检查本地任务服务后重试'});
    throw new Error('无法从任务服务恢复上次调查');
  }
}
function setTaskStreamState(watch, state, attempt=0, detail='') {
  if (taskEventWatch !== watch) return;
  watch.state=state;
  emit('task-stream-state',{taskId:watch.taskId,state,attempt,detail});
}
function stopTaskEventStream() {
  const watch=taskEventWatch;
  taskEventWatch=null;
  if(watch){watch.ended=true;watch.controller.abort();watch.connection?.abort();}
}
const INTERRUPTED_TASK_STATUSES=new Set(['preflight','discovering','analyzing','validating','reporting']);
const RECOVERY_RETRY_CODES=new Set(['active_preflight_worker_lease','active_dispatch_lease_unresolved',
  'preflight_worker_start_pending','revision_conflict','task_not_interrupted']);
function isInterruptedTask(status){return INTERRUPTED_TASK_STATUSES.has(status);}
function stopInterruptedRecoveryWatch(){
  const watch=taskRecoveryWatch;taskRecoveryWatch=null;
  if(watch)watch.controller.abort();
}
async function loadTaskDetail(task){
  const [events,report]=await Promise.all([
    taskClient.events(task.id,Math.max(0,task.revision-100)),taskClient.report(task.id)]);
  return {task,events,report};
}
function startInterruptedRecoveryWatch(task){
  if(!isInterruptedTask(task?.status))return;
  if(taskRecoveryWatch?.taskId===task.id)return;
  stopInterruptedRecoveryWatch();
  const watch={taskId:task.id,controller:new AbortController()};taskRecoveryWatch=watch;
  const signal=watch.controller.signal;
  emit('task-recovery-state',{taskId:task.id,state:'checking',
    detail:'正在核对中断任务；只读取证据与租约状态，不会重发动作'});
  void (async()=>{
    let delay=1000;
    try{
      while(taskRecoveryWatch===watch&&!signal.aborted){
        try{
          const health=await taskClient.health(3000,signal);
          if(health.status==='ready'&&health.planner_contract_status!=='current'){
            emit('task-recovery-state',{taskId:task.id,state:'blocked',
              detail:'本机任务 API 合同过期；中断任务未修改，也不会重放动作'});return;
          }
          if(health.status!=='ready'){
            if(['offline','timeout','storage_unavailable'].includes(health.status)){
              emit('task-recovery-state',{taskId:task.id,state:'waiting',
                detail:'任务 API 或数据库暂不可用；保留当前状态并等待只读重试'});
              await waitForRetry(delay,signal);delay=Math.min(10000,delay*2);continue;
            }
            emit('task-recovery-state',{taskId:task.id,state:'blocked',
              detail:'任务 API 数据表或版本尚未就绪；中断任务未修改'});return;
          }
          const current=await taskClient.get(task.id);
          if(!isInterruptedTask(current.status)){
            const detail=await loadTaskDetail(current);
            if(taskRecoveryWatch===watch)
              emit('task-recovery-updated',{taskId:task.id,detail,recovery:null});
            return;
          }
          try{
            const recovery=await taskClient.reconcileInterrupted(task.id,current.revision);
            const recovered=await taskClient.get(task.id);
            const detail=await loadTaskDetail(recovered);
            if(taskRecoveryWatch===watch)
              emit('task-recovery-updated',{taskId:task.id,detail,recovery});
            return;
          }catch(error){
            if(RECOVERY_RETRY_CODES.has(error?.code)){
              emit('task-recovery-state',{taskId:task.id,state:'waiting',
                detail:'现有工作租约尚未结束或状态刚变化；等待后重新核对，不会重发动作'});
              await waitForRetry(delay,signal);delay=Math.min(10000,delay*2);continue;
            }
            throw error;
          }
        }catch(error){
          if(signal.aborted)return;
          if(error?.status>=500||['task_api_offline','task_api_timeout'].includes(error?.code)){
            emit('task-recovery-state',{taskId:task.id,state:'waiting',
              detail:'本机任务服务暂不可用；保留当前状态并等待只读重试'});
            await waitForRetry(delay,signal);delay=Math.min(10000,delay*2);continue;
          }
          emit('task-recovery-state',{taskId:task.id,state:'blocked',
            detail:'安全恢复接口不可用；原任务与证据已保留，未重发任何动作'});return;
        }
      }
    }finally{
      if(taskRecoveryWatch===watch)taskRecoveryWatch=null;
    }
  })();
}
function waitForRetry(ms,signal) {
  return new Promise(resolve=>{
    let timer;
    const done=()=>{clearTimeout(timer);signal.removeEventListener('abort',done);resolve();};
    if(signal.aborted)return resolve();
    timer=setTimeout(done,ms);signal.addEventListener('abort',done,{once:true});
  });
}
function taskStatusFromEvent(row) {
  if(row.type==='task_transition'&&typeof row.payload?.to==='string')return row.payload.to;
  if(row.type==='task_control')return ({start:'preflight',pause:'paused',resume:'preflight',cancel:'cancelled'})[row.payload?.operation]||null;
  if(row.type==='preflight_worker_failed')return 'failed';
  return null;
}
function visibleBrowserExecutionEvent(taskId,actionId,phase,detail='',executionKind='dom') {
  emit('visible-browser-execution',{taskId,actionId,phase,detail,executionKind});
}
function visibleBrokerDiagnostic(taskId, browserContextRef=null) {
  if(process.env.BBA_DESKTOP_E2E!=='1')return {};
  try {
  const bounds=view?.getBounds?.();
  return {
    task_matches:activeTask?.id===taskId,browser_task_matches:browserTaskId===taskId,
    view_exists:Boolean(view?.webContents),view_alive:Boolean(view?.webContents&&!view.webContents.isDestroyed()),
    browser_visible:browserVisible===true,window_visible:Boolean(win&&!win.isDestroyed()&&win.isVisible()),
    positive_bounds:Boolean(bounds?.width>0&&bounds?.height>0),
    fresh_ref_present:typeof browserContextRef==='string',
    fresh_ref_reused:typeof browserContextRef==='string'&&usedFreshBrowserContextRefs.has(browserContextRef),
    context_budget_exhausted:usedFreshBrowserContextRefs.size>=10000,
    http_execution_active:Boolean(activeBrowserHttpExecution),
    observation_pending:pendingObservations.length+(observationBatch?.observations.length||0),
    action_pending:pendingBrowserActions.length+(browserActionBatch?.records.length||0),
    interception_pending:pendingInterceptions.length+(interceptionBatch?.records.length||0),
  };
  } catch { return {diagnostic_state:'unavailable'}; }
}
async function executeTaskBrowserAction(taskId,row) {
  const payload=row?.payload||{};
  if(payload.executor!=='electron_visible_browserview'||typeof payload.command_id!=='string'||
     typeof payload.action_id!=='string')return;
  const commandKey=taskId+':'+payload.command_id;
  if(seenBrowserCommands.has(commandKey))return;
  seenBrowserCommands.add(commandKey);
  if(seenBrowserCommands.size>1000)seenBrowserCommands.delete(seenBrowserCommands.values().next().value);
  visibleBrowserExecutionEvent(taskId,payload.action_id,'claiming');
  let command;
  try {
    const claimed=await taskClient.claimVisibleBrowserExecution(taskId,payload.action_id,payload.command_id);
    command=claimed?.command;
  } catch {
    // A replayed SSE event is not a replay authorization. The backend keeps the
    // action single-claim and will mark an unacknowledged dispatch unknown.
    visibleBrowserExecutionEvent(taskId,payload.action_id,'failed','执行命令未能被唯一认领；不会自动重发');
    return;
  }
  let targetOrigin='';
  try {
    const task=activeTask?.id===taskId?activeTask:await taskClient.get(taskId);
    targetOrigin=supportedTaskOrigin(task);
    validateVisibleBrowserCommand(command,{taskId,actionId:payload.action_id,targetOrigin});
  } catch {
    if(command?.command_id&&command?.command_token){
      try { await taskClient.completeVisibleBrowserExecution(taskId,payload.action_id,{
        command_id:command.command_id,command_token:command.command_token,
        status:'not_started',failure_class:'task_state_changed'}); } catch {}
    }
    visibleBrowserExecutionEvent(taskId,payload.action_id,'failed','命令与当前任务或本机靶场不匹配；页面未操作');
    return;
  }
  if(browserTaskId!==taskId||activeTask?.id!==taskId||!view||view.webContents.isDestroyed()||activeBrowserHttpExecution){
    traceSmokeStartup('visible_broker_guard_rejected',{reason:'task_view_binding',...visibleBrokerDiagnostic(taskId,command.browser_context_ref)});
    const stopped={command_id:command.command_id,command_token:command.command_token,
      status:'not_started',failure_class:'browser_unavailable'};
    try { await taskClient.completeVisibleBrowserExecution(taskId,payload.action_id,stopped); } catch {}
    visibleBrowserExecutionEvent(taskId,payload.action_id,'failed','任务没有绑定可用的 Chromium 页面；页面未操作');
    return;
  }
  const browserContextRef=command.browser_context_ref;
  if(typeof browserContextRef!=='string'||usedFreshBrowserContextRefs.has(browserContextRef)||
     usedFreshBrowserContextRefs.size>=10000){
    traceSmokeStartup('visible_broker_guard_rejected',{reason:'fresh_context',...visibleBrokerDiagnostic(taskId,browserContextRef)});
    const stopped={command_id:command.command_id,command_token:command.command_token,
      status:'not_started',failure_class:'browser_unavailable'};
    try { await taskClient.completeVisibleBrowserExecution(taskId,payload.action_id,stopped); } catch {}
    visibleBrowserExecutionEvent(taskId,payload.action_id,'failed','新鲜 Chromium 上下文无效或已使用；页面未操作');
    return;
  }
  const commandScope={taskId,actionId:payload.action_id,commandId:command.command_id,
    browserContextRef,allowedRequests:new Set(command.allowed_requests.map(row=>`${row.method} ${row.path}`)),
    blockedRequests:0};
  activeBrowserExecution=commandScope;
  visibleBrowserExecutionEvent(taskId,payload.action_id,'running');
  let result,executionBegan=false;
  const isVisible=()=>Boolean(browserVisible&&view?.getVisible()&&win?.isVisible()&&
    view.getBounds().width>0&&view.getBounds().height>0);
  const isActive=()=>Boolean(activeBrowserExecution===commandScope&&browserTaskId===taskId&&
    activeTask?.id===taskId&&!paused&&activeBrowserContext?.browserContextRef===browserContextRef&&
    ['discovering','analyzing','validating'].includes(activeTask.status));
  let executionStage='visibility_check';
  traceSmokeStartup('visible_broker_action_started',visibleBrokerDiagnostic(taskId,browserContextRef));
  try {
    if(!isVisible()){
      traceSmokeStartup('visible_broker_guard_rejected',{reason:'view_not_visible',...visibleBrokerDiagnostic(taskId,browserContextRef)});
      result={command_id:command.command_id,command_token:command.command_token,
        status:'not_started',failure_class:'browser_unavailable'};
    }else{
      // A fixed evaluator role receives a new non-persistent Chromium
      // partition. Task identity and origin remain bound; browser state does not.
      executionStage='fresh_session_switch';
      await switchBrowserSession(taskId,{browserContextRef,targetOrigin:supportedTaskOrigin(activeTask)});
      traceSmokeStartup('visible_broker_fresh_session_attached',visibleBrokerDiagnostic(taskId,browserContextRef));
      if(!isVisible()||activeTask?.id!==taskId||paused||
         !['discovering','analyzing','validating'].includes(activeTask.status)){
        result={command_id:command.command_id,command_token:command.command_token,
          status:'not_started',failure_class:'task_state_changed'};
      }else{
        executionStage='initial_page_load';
        await loadVisibleTargetPage({contents:view.webContents,url:targetOrigin+'/',targetOrigin,
          isActive,timeoutMs:15000});
        executionBegan=true;
        executionStage='command_execution';
        result=await executeVisibleBrowserCommand({
          command,taskId,actionId:payload.action_id,targetOrigin,contents:view.webContents,
          generation:targetAttachGeneration,browserContext:activeBrowserContext,isVisible,
          isActive,
          blockedRequestCount:()=>commandScope.blockedRequests,
        });
        traceSmokeStartup('visible_broker_execution_result',{
          status:['completed','not_started','outcome_unknown'].includes(result?.status)?result.status:'unknown',
          failure_class:['browser_unavailable','task_state_changed','target_mismatch','page_precondition_failed',
            'browser_execution_unknown'].includes(result?.failure_class)?result.failure_class:null});
      }
    }
    if(commandScope.blockedRequests>0&&result.status==='completed')
      result={command_id:command.command_id,command_token:command.command_token,
        status:'outcome_unknown',failure_class:'browser_execution_unknown'};
    await taskClient.completeVisibleBrowserExecution(taskId,payload.action_id,result);
    const freshContextReceipt=result.status==='completed'&&
      result.observation?.fresh_browser_context===true&&
      result.observation?.browser_context_ref===browserContextRef;
    visibleBrowserExecutionEvent(taskId,payload.action_id,
      result.status==='completed'?'completed':'failed',
      result.status==='completed'&&freshContextReceipt
        ?'同任务受控动作已由当前可见 Chromium 执行并回传；本次使用新建、非持久化的隔离 Chromium 上下文，尚未进行独立验证，不构成漏洞结论。'
        :result.status==='completed'
          ?'动作已由当前可见 Chromium 执行并回传；全新浏览器会话回执未能核验，尚未进行独立验证，不构成漏洞结论。'
        :'执行未形成可用回执；结果按未开始或未知保留，不会自动重发');
    log(result.status==='completed'
      ?'本地匹配靶场动作由当前可见 Chromium 执行；证据已回传，漏洞判定仍未评估'
      :'可见 Chromium 动作已安全停止或标记未知；未自动重试');
  } catch(error) {
    const failureClass=['target_mismatch','page_precondition_failed','task_state_changed'].includes(error?.message)
      ?error.message:'browser_unavailable';
    traceSmokeStartup('visible_broker_exception',{stage:executionStage,failure_class:failureClass,
      ...visibleBrokerDiagnostic(taskId,browserContextRef)});
    if(!executionBegan){
      result={command_id:command.command_id,command_token:command.command_token,
        status:'not_started',failure_class:failureClass};
      try { await taskClient.completeVisibleBrowserExecution(taskId,payload.action_id,result); } catch {}
    }
    visibleBrowserExecutionEvent(taskId,payload.action_id,'failed','执行回执未能写入；系统保留未知结果且不会重发');
  } finally {
    if(activeBrowserExecution===commandScope)activeBrowserExecution=null;
  }
}
async function executeTaskBrowserHttpAction(taskId,row) {
  const payload=row?.payload||{};
  if(payload.executor!=='electron_visible_browser_http'||typeof payload.command_id!=='string'||
     typeof payload.action_id!=='string')return;
  const commandKey=taskId+':http:'+payload.command_id;
  if(seenBrowserCommands.has(commandKey))return;
  seenBrowserCommands.add(commandKey);
  if(seenBrowserCommands.size>1000)seenBrowserCommands.delete(seenBrowserCommands.values().next().value);
  const event=(phase,detail='')=>visibleBrowserExecutionEvent(taskId,payload.action_id,phase,detail,'http');
  event('claiming','正在核验任务、preflight 与同源 HTTP 命令…');
  let command;
  try {
    const claimed=await taskClient.claimVisibleBrowserHttpExecution(taskId,payload.action_id,payload.command_id);
    command=claimed?.command;
  } catch {
    event('failed','HTTP 命令未能被唯一认领；不会自动重发');
    return;
  }
  const failureResult=(status,failureClass)=>({command_id:command?.command_id,
    command_token:command?.command_token,status,failure_class:failureClass});
  let task,targetOrigin='';
  try {
    task=await taskClient.get(taskId);
    targetOrigin=supportedTaskOrigin(task);
    if(!command||command.task_id!==taskId||command.action_id!==payload.action_id||
       command.target_origin!==targetOrigin||typeof command.preflight_sha256!=='string'||
       !/^[0-9a-f]{64}$/.test(command.preflight_sha256)||
       !['discovering','analyzing','validating'].includes(task.status))
      throw Object.assign(new Error('task_state_changed'),{code:'task_state_changed'});
  } catch {
    if(command?.command_id&&command?.command_token){
      try { await taskClient.completeVisibleBrowserHttpExecution(taskId,payload.action_id,
        failureResult('not_started','task_state_changed')); } catch {}
    }
    event('failed','HTTP 命令与当前任务授权或状态不匹配；未发送请求');
    return;
  }
  const session=view?.webContents?.session;
  if(browserTaskId!==taskId||activeTask?.id!==taskId||!view||view.webContents.isDestroyed()||
     !session||session!==targetSession||activeBrowserExecution||activeBrowserHttpExecution){
    try { await taskClient.completeVisibleBrowserHttpExecution(taskId,payload.action_id,
      failureResult('not_started','browser_unavailable')); } catch {}
    event('failed','当前任务没有可用的同会话 Chromium 页面；未发送请求');
    return;
  }
  const scope={taskId,actionId:payload.action_id,commandId:command.command_id};
  activeBrowserHttpExecution=scope;
  const isVisible=()=>Boolean(browserVisible&&view?.getVisible()&&win?.isVisible()&&
    view.getBounds().width>0&&view.getBounds().height>0);
  const isActive=()=>Boolean(activeBrowserHttpExecution===scope&&browserTaskId===taskId&&
    activeTask?.id===taskId&&!paused&&['discovering','analyzing','validating'].includes(activeTask.status));
  event('running','正在通过当前任务 Chromium 会话发送有界同源请求…');
  try {
    const response=await getTaskBrowserHttp().executeTaskBoundBrowserHttpCommand({command,taskId,targetOrigin,
      preflightSha256:command.preflight_sha256,contents:view.webContents,session,
      isVisible,isActive,timeoutMs:12000});
    const result={command_id:command.command_id,command_token:command.command_token,status:'completed',
      response:{status_code:response.status_code,final_url:response.final_url,redirected:response.redirected,
        headers:response.headers,body_b64:response.body.toString('base64'),body_sha256:response.body_sha256,
        request_sha256:response.request_sha256}};
    await taskClient.completeVisibleBrowserHttpExecution(taskId,payload.action_id,result);
    event('completed','同源 HTTP 请求已由当前 Chromium 会话执行并返回到分析器；原始响应仅短暂用于本次分析，不写入任务报告，漏洞判定仍待独立验证。');
    log('有界 HTTP 请求经当前任务 Chromium 会话执行；仅响应摘要进入证据，漏洞判定仍待独立验证');
  } catch(error) {
    const code=typeof error?.code==='string'?error.code:'browser_execution_unknown';
    const preSend=new Set(['browser_unavailable','browser_session_mismatch','task_state_changed','target_mismatch',
      'page_precondition_failed','unsupported_command','request_body_limit']);
    const outcomeUnknown=new Set(['browser_redirect_rejected','response_limit_exceeded',
      'browser_result_timeout','browser_execution_unknown']);
    const status=preSend.has(code)?'not_started':'outcome_unknown';
    const failureClass=preSend.has(code)||outcomeUnknown.has(code)?code:'browser_execution_unknown';
    try { await taskClient.completeVisibleBrowserHttpExecution(taskId,payload.action_id,
      failureResult(status,failureClass)); } catch {}
    event('failed',status==='outcome_unknown'
      ?'请求可能已经到达目标，但没有可用响应回执；已标记未知且不会自动重发。'
      :'请求在发送前未通过安全检查；没有执行。');
  } finally {
    if(activeBrowserHttpExecution===scope)activeBrowserHttpExecution=null;
  }
}
function startTaskEventStream(task, force=false) {
  if(!force&&taskEventWatch?.taskId===task.id&&!taskEventWatch.ended)return;
  if(taskRecoveryWatch&&taskRecoveryWatch.taskId!==task.id)stopInterruptedRecoveryWatch();
  stopTaskEventStream();
  const watch={taskId:task.id,cursor:task.revision,controller:new AbortController(),connection:null,ended:false,state:'connecting',attempt:0,delay:500};
  taskEventWatch=watch;
  setTaskStreamState(watch,'connecting');
  void (async()=>{
    while(taskEventWatch===watch&&!watch.controller.signal.aborted&&!watch.ended){
      const connection=new AbortController();watch.connection=connection;
      const relayAbort=()=>connection.abort();
      watch.controller.signal.addEventListener('abort',relayAbort,{once:true});
      try {
        await taskClient.streamEvents(watch.taskId,watch.cursor,connection.signal,async packet=>{
          if(taskEventWatch!==watch)return true;
          if(packet.event==='audit_error'){
            let payload={};try{payload=JSON.parse(packet.data)}catch{}
            if(payload.retryable===true)throw new Error('服务端事件流暂时不可用');
            watch.ended=true;setTaskStreamState(watch,'error',watch.attempt,'服务端拒绝恢复事件流');return true;
          }
          if(packet.event==='audit_terminal'){
            let payload={};try{payload=JSON.parse(packet.data)}catch{}
            watch.ended=true;
            if(activeTask?.id===watch.taskId&&['completed','partial','failed','cancelled'].includes(payload.status))activeTask.status=payload.status;
            emit('task-server-terminal',{taskId:watch.taskId,payload});
            setTaskStreamState(watch,'finished');return true;
          }
          if(packet.event!=='audit_event')return false;
          let row;try{row=JSON.parse(packet.data)}catch{watch.ended=true;setTaskStreamState(watch,'error',watch.attempt,'服务端返回了无效事件');return true;}
          const seq=Number(packet.id);
          if(!/^\d+$/.test(packet.id||'')||!Number.isSafeInteger(seq)||row.sequence!==seq||row.task_id!==watch.taskId){
            watch.ended=true;setTaskStreamState(watch,'error',watch.attempt,'事件不属于当前任务');return true;
          }
          if(seq<=watch.cursor)return false;
          if(seq!==watch.cursor+1){watch.ended=true;setTaskStreamState(watch,'error',watch.attempt,'事件游标出现缺口；请重新同步');return true;}
          watch.cursor=seq;watch.attempt=0;watch.delay=500;
          if(activeTask?.id===watch.taskId){
            activeTask.revision=seq;
            const next=taskStatusFromEvent(row);
            if(next){activeTask.status=next;dismissPendingBrowserDialogForActiveTask(activeTask);}
          }
          emit('task-server-event',{taskId:watch.taskId,row});
          if(row.type==='action_dispatched'&&row.payload?.executor==='electron_visible_browserview')
            void executeTaskBrowserAction(watch.taskId,row).catch(()=>{});
          if(row.type==='action_dispatched'&&row.payload?.executor==='electron_visible_browser_http')
            void executeTaskBrowserHttpAction(watch.taskId,row).catch(()=>{});
          if(row.type==='page_freeze_request'&&activeTask?.id===watch.taskId)
            void setPageFreeze(Boolean(row.payload?.enabled)).catch(error=>
              log('执行冻结指令失败：'+String(error&&error.message||error).slice(0,80)));
          return false;
        },()=>setTaskStreamState(watch,'connected',watch.attempt));
        if(watch.ended||watch.controller.signal.aborted)break;
        throw new Error('任务事件流意外关闭');
      } catch(error) {
        if(taskEventWatch!==watch||watch.controller.signal.aborted)return;
        if(error.status>=400&&error.status<500){watch.ended=true;setTaskStreamState(watch,'error',watch.attempt,`HTTP ${error.status}`);break;}
        watch.attempt++;setTaskStreamState(watch,'reconnecting',watch.attempt,'连接中断，按事件游标恢复');
      } finally {
        watch.controller.signal.removeEventListener('abort',relayAbort);
        if(watch.connection===connection)watch.connection=null;
      }
      if(watch.ended||watch.controller.signal.aborted)break;
      await waitForRetry(watch.delay,watch.controller.signal);
      watch.delay=Math.min(5000,watch.delay*2);
    }
  })();
}
async function bindTask(task) {
  if(workspaceStartInProgress||contextResetting)throw new Error('workspace_switch_in_progress');
  taskBindingsInProgress++;
  try {
  if(smokeJoinedEvidenceUi)traceSmokeStartup('joined_evidence_bind_task_start',{
    task_id_valid:typeof task?.id==='string'&&/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(task.id)});
  const lane=validateTaskRecord(task);
  const origin = lane==='source_only'?null:taskOrigin(task);
  if (paused) throw new Error('请先恢复当前浏览器会话，再绑定任务');
  if (activeTask && activeTask.id !== task.id) {
    safeNavigationRegistry.clear();
    latestVisibleCapture=null;
  }
  const currentURL = browserTaskId===task.id?(view?.webContents?.getURL?.()||''):'';
  if (origin && currentURL && currentURL !== 'about:blank') {
    let currentOrigin;
    try { currentOrigin = targetURLForScope(currentURL,taskWebScope(task)).origin; } catch { throw new Error('当前 Chromium 页面不在授权任务范围内'); }
    if (currentOrigin !== origin) throw new Error('任务目标与当前 Chromium 页面不一致');
  }
  if (activeTask && activeTask.id !== task.id) {
    if (browserInterception?.getState().enabled) {
      await flushInterceptionRecords();
      await browserInterception.disarm({ pendingAction: 'fail' });
      await flushInterceptionRecords();
    }
    await flushAllBrowserEvidence();
    browserInterception?.clearHistory();
  }
  if (activeTask && activeTask.id !== task.id) stopTaskEventStream();
  // `scope` has to be set before the browser session is switched, not after.
  //
  // `switchBrowserSession` builds the new view and calls `configureTargetContents`, which
  // captures `scope` in every navigation guard it installs. Setting `scope` afterwards
  // meant those guards closed over the *previous* value -- the empty string on a first
  // bind -- so `inScope(url, '')` threw and returned false, and every navigation was
  // cancelled. That is why a login popup, a redirect, and even a plain `location.href`
  // assignment all did nothing: the page was never allowed to move.
  scope = origin;
  activeTask = task;
  if(lane==='source_only'){
    if(browserTaskId!==null||scope!==null||currentURL&&currentURL!=='about:blank'||targetProxy)
      await switchBrowserSession(null);
    browserVisible=false;
    view?.setVisible(false);
  }else if(browserTaskId!==task.id||!view||!targetSession||!targetProxyConfigured||
      (activeBrowserContext?.taskId===task.id&&activeBrowserContext.fresh))
    await switchBrowserSession(task.id,{targetOrigin:origin,scopeContract:taskWebScope(task)});
  if(activeTask?.id!==task.id||browserTaskId!==(lane==='source_only'?null:task.id))scopeMainFrameNavigations=0;
  try{await rememberLastTask(task.id);emit('task-recovery-saved',{taskId:task.id});}
  catch{emit('task-recovery-error',{message:'任务已绑定，但本地恢复记录未能保存'});}
  // The audit plugin runs in the kernel process and cannot see this window's state. It
  // reads this file instead, so "which task am I analysing" means the bound one and not
  // merely the newest one in the list. A failure here is not fatal: the plugin falls back.
  try{await writeBoundTask(task.id);}catch{}
  emit('task-bound', { task });
  startTaskEventStream(task);
  if(smokeJoinedEvidenceUi)traceSmokeStartup('joined_evidence_bind_task_complete',{
    task_id_valid:typeof task?.id==='string'&&/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(task.id),lane});
  return task;
  } finally { taskBindingsInProgress--; }
}
async function rememberBrowserPage(task,url) {
  if(!task||browserTaskId!==task.id||!browserSessionStore)return {state:'not_task_bound'};
  if(activeBrowserContext?.taskId===task.id&&activeBrowserContext.fresh)
    return {state:'ephemeral_evaluator_context_not_persisted'};
  const taskId=task.id,origin=task.target_origin;
  browserPageSavePromise=browserPageSavePromise.catch(()=>{}).then(async()=>{
    try{
      const result=await browserSessionStore.save(taskId,origin,url,taskWebScope(task));
      emit('browser-session-page-state',{taskId,state:result.state});
      return result;
    }catch{
      emit('browser-session-page-state',{taskId,state:'save_failed'});
      return {state:'save_failed'};
    }
  });
  return browserPageSavePromise;
}
function bindSafeNavigationCandidates(taskId,capture,generation) {
  const targetUrls=capture?.__bbaNavigationTargetUrls;
  const targetLabels=capture?.__bbaNavigationTargetLabels;
  const candidates=safeNavigationRegistry.bind({taskId,capture,generation,
    pageUrl:view?.webContents?.getURL?.()||'',targetUrls:Array.isArray(targetUrls)?targetUrls:[],
    targetLabels:Array.isArray(targetLabels)?targetLabels:[]});
  capture.navigation_candidates=candidates;
  return candidates;
}
function rememberVisibleCapture(taskId,capture,generation,responseBindingState) {
  const contents=view?.webContents,frame=contents?.mainFrame,pageUrl=contents?.getURL?.()||'';
  if(!capture||!contents||contents.isDestroyed?.()||!frame||
     activeTask?.id!==taskId||activeTask.status!=='created'||sourceCapture?.generation!==generation||
     !inScope(pageUrl,activeTask.target_origin)||sourceCapture.captureIdForFrame(frame)!==capture.capture_id){
    latestVisibleCapture=null;
    safeNavigationRegistry.clear();
    return false;
  }
  // A fresh DOM capture can be active on the visible frame even when its
  // document response was already bound to an earlier capture. Keep it for
  // same-origin navigation planning, but reserve the stricter cached-visible
  // receipt for preflight actions that require a response binding.
  if(responseBindingState!=='bound'){
    latestVisibleCapture=null;
    return false;
  }
  latestVisibleCapture={taskId,capture,generation,pageUrl:contents.getURL(),frameTreeNodeId:frame.frameTreeNodeId};
  return true;
}
function currentVisibleCaptureForPreflight(taskId,pageUrl) {
  const saved=latestVisibleCapture,contents=view?.webContents,frame=contents?.mainFrame;
  if(!saved||saved.taskId!==taskId||saved.generation!==sourceCapture?.generation||
     saved.pageUrl!==pageUrl||contents?.isDestroyed?.()||contents?.getURL?.()!==pageUrl||!frame||
     frame.frameTreeNodeId!==saved.frameTreeNodeId||sourceCapture.captureIdForFrame(frame)!==saved.capture.capture_id){
    latestVisibleCapture=null;
    safeNavigationRegistry.clear();
    return null;
  }
  return saved;
}
function currentAgentPageContext(taskId) {
  if(!activeTask||activeTask.id!==taskId||activeTask.status!=='created'||paused)return null;
  const contents=view?.webContents,frame=contents?.mainFrame,pageUrl=contents?.getURL?.()||'';
  if(browserTaskId!==taskId||scope!==activeTask.target_origin||!contents||contents.isDestroyed?.()||!frame||
     !inScope(pageUrl,activeTask.target_origin)){
    safeNavigationRegistry.clear();
    return null;
  }
  const currentCaptureId=sourceCapture?.captureIdForFrame(frame);
  if(!currentCaptureId){
    safeNavigationRegistry.clear();
    return null;
  }
  return currentAgentPageNavigationContext({registry:safeNavigationRegistry,taskId,
    origin:activeTask.target_origin,generation:sourceCapture.generation,pageUrl,currentCaptureId,
    taskStatus:activeTask.status,paused,stopped:paused});
}
async function switchBrowserSession(taskId,{browserContextRef=null,targetOrigin=null,scopeContract=null}={}) {
  if(getManualHttpReplay().isBusy(activeTask?.id)||getManualHttpReplay().isBusy(taskId))
    throw new Error('HTTP 重放尚未结束；等待当前响应后再切换 Chromium 会话');
  getManualHttpReplay().clearBaselines();
  if(browserContextRef!==null){
    if(usedFreshBrowserContextRefs.has(browserContextRef)||usedFreshBrowserContextRefs.size>=10000)
      throw new Error('fresh_browser_context_ref_reused_or_budget_exhausted');
    usedFreshBrowserContextRefs.add(browserContextRef);
  }
  const previous=view,previousSession=targetSession,previousProxy=targetProxy,previousTaskId=browserTaskId,
    previousBounds=previous?.getBounds?.()||null;
  latestVisibleCapture=null;
  if(browserInterception?.getState().enabled){
    await flushInterceptionRecords();
    await browserInterception.disarm({pendingAction:'fail'});
    await flushInterceptionRecords();
  }
  // Never discard task-bound page/network evidence when changing profiles.
  // If the task has advanced and the server refuses a late flush, the reset
  // fails before the old view is detached.
  if(browserContextRef!==null)
    traceSmokeStartup('visible_broker_session_before_flush',visibleBrokerDiagnostic(taskId,browserContextRef));
  await flushAllBrowserEvidence();
  if(browserContextRef!==null)
    traceSmokeStartup('visible_broker_session_after_flush',visibleBrokerDiagnostic(taskId,browserContextRef));
  if(previousSession?.webRequest){
    for(const event of ['onBeforeRequest','onBeforeSendHeaders','onSendHeaders','onResponseStarted',
      'onBeforeRedirect','onCompleted','onErrorOccurred']){
      try{previousSession.webRequest[event](null);}catch{}
    }
  }
  if(previous){
    closeTaskPopupWindows();
    view=null;sourceCapture=null;browserInterception=null;
    emit('browser-view-remove',{generation:targetAttachGeneration});
    try{if(!previous.webContents.isDestroyed())previous.webContents.close();}catch{}
  }
  try{previousSession?.setCertificateVerifyProc(null);}catch{}
  // Retain ownership until close succeeds. If close throws, a later retry must
  // still be able to reach and close the old proxy instead of orphaning it.
  sourceCapture=null;browserInterception=null;view=null;targetSession=null;targetProxy=previousProxy;targetProxyConfigured=false;
  targetProxyTlsTrustConfigured=false;
  activeBrowserContext=null;
  rows=[];pendingObservations=[];observationBatch=null;observationSavePromise=null;observationFlushTimer=null;
  pendingInterceptions=[];interceptionBatch=null;interceptionSavePromise=null;interceptionFlushTimer=null;
  pendingBrowserActions=[];browserActionBatch=null;browserActionSavePromise=null;browserActionFlushTimer=null;
  if(previousProxy){
    emit('task-proxy-state',{...taskProxyPublicState(previousProxy,previousTaskId),state:'closing'});
    await previousProxy.close();
    if(targetProxy===previousProxy)targetProxy=null;
    emit('task-proxy-state',{task_id:previousTaskId||null,state:'inactive',origin:null,
      transport_mode:null,forwarded_requests:0,rejected_requests:0,upstream_errors:0,
      connect_requests:0,connect_scope_rejections:0,connect_readiness_rejections:0,
      https_tunnels_opened:0,https_decrypted_requests:0,
      tls_trust_configured:false,mitm_certificate_fingerprint:null,active_connections:0});
  }
  await attachTarget(taskId,{browserContextRef,targetOrigin,scopeContract});
  if(previousBounds)view.setBounds(previousBounds);
  view.setVisible(browserVisible);
  emit('browser-session-reset',{taskId});
}
function scheduleObservationFlush() {
  if (observationFlushTimer || !activeTask || activeTask.status !== 'created') return;
  observationFlushTimer = setTimeout(() => {
    observationFlushTimer = null;
    flushObservationBatch().catch(() => {});
  }, 650);
}
function queueBrowserObservation(row) {
  if (!activeTask || activeTask.status !== 'created' || row.status === 'pending') return;
  let url;
  try { url = new URL(row.url); } catch { return; }
  if (!inScope(url.href, activeTask.target_origin) || url.pathname.length > 1024) return;
  let status = row.status;
  if (typeof status === 'string' && !/^net::ERR_[A-Z0-9_]{1,56}$/.test(status)) return;
  if (typeof status === 'number' && (!Number.isInteger(status) || status < 100 || status > 599)) return;
  if (typeof status !== 'number' && typeof status !== 'string') return;
  if (pendingObservations.length >= 1000) {
    emit('task-observations-overflow', { count: pendingObservations.length });
    return;
  }
  const observation={ kind: 'request', method: String(row.method).toUpperCase(),
    path: url.pathname, query_keys: [...new Set([...url.searchParams.keys()])].slice(0, 32),
    resource_type: String(row.type), status, observation_id: row.observation_id,
    response_shape: row.response_shape || responseShapeForTaskObservation(row, row.response_headers) };
  if(row.type==='http_replay'&&row.manual_replay_comparison&&typeof row.manual_replay_comparison==='object')
    observation.manual_replay_comparison=row.manual_replay_comparison;
  if(row.request_shape && row.request_shape.state!=='invalid')observation.request_shape=row.request_shape;
  if(typeof row.page_capture_id==='string')observation.page_capture_id=row.page_capture_id;
  if(row.transport_error_class)observation.transport_error_class=row.transport_error_class;
  pendingObservations.push(observation);
  emit('task-observations-queued', { pending: pendingObservations.length + (observationBatch?.observations.length || 0) });
  if (pendingObservations.length >= 100) flushObservationBatch().catch(() => {});
  else scheduleObservationFlush();
}
function browserRuntimeCorrelationHeader(row,task=activeTask){
  if(process.env.BBA_DESKTOP_E2E!=='1'||
     process.env.BBA_ENABLE_DISPOSABLE_RUNTIME_TRACE_CORRELATION!=='1')return null;
  if(!disposableBrowserCorrelationKeyAttempted){
    disposableBrowserCorrelationKeyAttempted=true;
    disposableBrowserCorrelationPrivateKey=loadDisposableBrowserCorrelationPrivateKey(process.env);
  }
  let url;
  try{url=new URL(row?.url||'');}catch{throw new Error('runtime_trace_request_url_invalid');}
  if(!disposableBrowserCorrelationPrivateKey||!task||task.lane_mode!=='joined'||
     task.status!=='created'||task.id!==browserTaskId||url.origin!==task.target_origin||
     !isDisposableLoopbackOrigin(url.origin)||typeof row?.observation_id!=='string')
    throw new Error('runtime_trace_correlation_binding_invalid');
  const value=createBrowserTraceCorrelation({privateKey:disposableBrowserCorrelationPrivateKey,
    taskId:task.id,observationId:row.observation_id,origin:url.origin,
    method:String(row.method||'').toUpperCase(),path:url.pathname,
    issuedAt:Math.floor(Date.now()/1000),signerKeyId:'desktop-browser-test'});
  disposableBrowserCorrelationHeadersIssued++;
  return value;
}
async function flushObservationBatch() {
  if (observationSavePromise) return observationSavePromise;
  if (!activeTask || activeTask.status !== 'created') return { count: 0, pending: pendingObservations.length };
  if (!observationBatch && pendingObservations.length) {
    observationBatch = { batch_id: randomUUID(), observations: pendingObservations.splice(0, 100) };
  }
  if (!observationBatch) return { count: 0, pending: 0 };
  const taskId = activeTask.id;
  const batch = observationBatch;
  observationSavePromise = (async () => {
    try {
      const result = await taskClient.recordBrowserObservations(taskId, batch);
      if (activeTask?.id === taskId) activeTask = result.task;
      observationBatch = null;
      emit('task-observations-saved', { task: result.task, count: result.count,
        duplicate: result.duplicate, pending: pendingObservations.length });
      if (pendingObservations.length) scheduleObservationFlush();
      return { count: result.count, pending: pendingObservations.length };
    } catch (error) {
      emit('task-observations-error', { message: String(error.message || error), pending: batch.observations.length + pendingObservations.length });
      throw error;
    } finally { observationSavePromise = null; }
  })();
  return observationSavePromise;
}
async function flushAllObservations() {
  if (observationFlushTimer) { clearTimeout(observationFlushTimer); observationFlushTimer = null; }
  let saved = 0;
  while (observationBatch || pendingObservations.length) {
    const result = await flushObservationBatch();
    saved += result.count;
    if (!result.count) break;
  }
  const pending = pendingObservations.length + (observationBatch?.observations.length || 0);
  if (pending) throw new Error('浏览器观测尚未写入当前持久任务；不能切换绑定或新建任务');
  return { saved, pending: 0 };
}
function browserActionForTask(record,task){
  if(!record||typeof record!=='object'||record.is_trusted!==true||
     !/^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(String(record.action_id||''))||
     !Number.isSafeInteger(record.observed_at_ms)||record.observed_at_ms<0)return null;
  let current;
  try{current=targetURLForScope(view.webContents.getURL(),taskWebScope(task));}catch{return null;}
  if(current.origin!==task.target_origin)return null;
  const safe={action_id:record.action_id,event_type:record.event_type,is_trusted:true,
    target_tag:record.target_tag,semantic_role:record.semantic_role,control_type:record.control_type,
    control_state:record.control_state,form_method:record.form_method,form_control_count:record.form_control_count,
    form_required_count:record.form_required_count,same_origin_form:record.same_origin_form,
    input_kind:record.input_kind,observed_at_ms:record.observed_at_ms};
  if(typeof record.page_capture_id==='string')safe.page_capture_id=record.page_capture_id;
  return safe;
}
function queueBrowserAction(record){
  if(!activeTask||activeTask.status!=='created')return;
  const safe=browserActionForTask(record,activeTask);
  if(!safe){emit('task-browser-actions-error',{message:'Chromium 交互记录未通过本任务页面/字段校验',pending:pendingBrowserActions.length});return;}
  if(pendingBrowserActions.length>=1000){emit('task-browser-actions-overflow',{count:pendingBrowserActions.length});return;}
  pendingBrowserActions.push({task_id:activeTask.id,record:safe});
  emit('task-browser-actions-queued',{pending:pendingBrowserActions.length+(browserActionBatch?.records.length||0)});
  if(pendingBrowserActions.length>=100)flushBrowserActionBatch().catch(()=>{});
  else scheduleBrowserActionFlush();
}
function scheduleBrowserActionFlush(){
  if(browserActionFlushTimer||!activeTask||activeTask.status!=='created')return;
  browserActionFlushTimer=setTimeout(()=>{browserActionFlushTimer=null;flushBrowserActionBatch().catch(()=>{});},100);
}
async function flushBrowserActionBatch(){
  if(browserActionSavePromise)return browserActionSavePromise;
  if(!browserActionBatch&&pendingBrowserActions.length){
    const taskId=pendingBrowserActions[0].task_id;
    if(pendingBrowserActions.some(row=>row.task_id!==taskId))throw new Error('交互记录跨任务混合；请先刷新当前任务');
    browserActionBatch={task_id:taskId,batch_id:randomUUID(),records:pendingBrowserActions.splice(0,100).map(row=>row.record)};
  }
  if(!browserActionBatch)return {count:0,pending:0};
  const batch=browserActionBatch,taskId=batch.task_id;
  const body={batch_id:batch.batch_id,records:batch.records};
  browserActionSavePromise=(async()=>{
    try{
      const result=await taskClient.recordBrowserActions(taskId,body);
      if(activeTask?.id===taskId)activeTask=result.task;
      browserActionBatch=null;
      emit('task-browser-actions-saved',{task:result.task,count:result.count,duplicate:result.duplicate,pending:pendingBrowserActions.length});
      if(pendingBrowserActions.length)scheduleBrowserActionFlush();
      return {count:result.count,pending:pendingBrowserActions.length};
    }catch(error){
      emit('task-browser-actions-error',{message:String(error.message||error),pending:batch.records.length+pendingBrowserActions.length});
      throw error;
    }finally{browserActionSavePromise=null;}
  })();
  return browserActionSavePromise;
}
async function flushAllBrowserActions(){
  if(browserActionFlushTimer){clearTimeout(browserActionFlushTimer);browserActionFlushTimer=null;}
  let saved=0;
  while(browserActionBatch||pendingBrowserActions.length){
    const result=await flushBrowserActionBatch();saved+=result.count;if(!result.count)break;
  }
  const pending=pendingBrowserActions.length+(browserActionBatch?.records.length||0);
  if(pending)throw new Error('Chromium 页面交互尚未写入当前持久任务；不能切换任务或生成模型输入');
  return {saved,pending:0};
}
function interceptionRecordForTask(record, task) {
  if (!record || typeof record !== 'object' || typeof record.url !== 'string' ||
      typeof record.id !== 'string' || !Number.isSafeInteger(record.revision) ||
      typeof record.method !== 'string' || typeof record.type !== 'string' ||
      typeof record.body_present !== 'boolean' || !Number.isSafeInteger(record.body_bytes) ||
       typeof record.modified !== 'boolean' || typeof record.state !== 'string') return null;
  let url;
  try { url = new URL(record.url); } catch { return null; }
  if (url.origin !== task.target_origin || !inScope(url.href, task.target_origin) || url.pathname.length > 1024)
    return null;
  return {
    record_id: record.id, revision: record.revision,
    method: record.method.toUpperCase(), path: url.pathname,
    resource_type: record.type, body_present: record.body_present,
    body_bytes: record.body_bytes, modified: record.modified,
    ...(record.modified_component ? { modified_component: record.modified_component } : {}),
    state: record.state,
  };
}
function hasPersistentTaskId(task) {
  if (!task || typeof task !== 'object') return false;
  try { taskClient.id(task.id); return true; }
  catch { return false; }
}
function queueBrowserDialog(record){
  if(!record||typeof record!=='object')return;
  const safe={dialog_id:record.dialog_id,dialog_type:record.dialog_type,
    frame_relation:record.frame_relation,message_length_bucket:record.message_length_bucket,
    disposition:record.disposition};
  if(typeof record.page_capture_id==='string')safe.page_capture_id=record.page_capture_id;
  const taskId=activeTask?.id===browserTaskId&&hasPersistentTaskId(activeTask)?activeTask.id:null;
  const gateReason=safe.disposition==='left_open_for_user'
    ?browserDialogGateReason({paused,task:activeTask,browserTaskId})||'state_changed':null;
  emit('browser-dialog',{...safe,task_id:taskId,persistence_state:taskId?'saving':'local_only',
    ...(gateReason?{gate_reason:gateReason}:{})});
  if(!taskId)return;
  const resolvesOpenDialog=browserDialogTaskById.get(safe.dialog_id)===taskId&&
    safe.disposition!=='left_open_for_user';
  if(safe.disposition==='left_open_for_user'){
    browserDialogTaskById.set(safe.dialog_id,taskId);
    while(browserDialogTaskById.size>1000)
      browserDialogTaskById.delete(browserDialogTaskById.keys().next().value);
  }
  const save=async()=>{
    try{
      const result=resolvesOpenDialog
        ?await taskClient.resolveBrowserDialog(taskId,safe.dialog_id,{disposition:safe.disposition})
        :await taskClient.recordBrowserDialogs(taskId,{batch_id:randomUUID(),records:[safe]});
      if(activeTask?.id===taskId)activeTask=result.task;
      if(resolvesOpenDialog)browserDialogTaskById.delete(safe.dialog_id);
      emit('browser-dialog-saved',{task_id:taskId,dialog_id:safe.dialog_id});
    }catch{
      emit('browser-dialog-save-failed',{task_id:taskId,dialog_id:safe.dialog_id});
    }
  };
  browserDialogSavePromise=browserDialogSavePromise.then(save,save);
}
function dismissPendingBrowserDialogForActiveTask(task=activeTask){
  if(!isTaskBoundAutomatedBrowserDialog({paused,task,browserTaskId}))return;
  void Promise.resolve(sourceCapture?.dismissPendingDialogIfAutomated?.()).catch(()=>{});
}
function queueBrowserInterception(record) {
  // Local UI smokes use a deliberately synthetic task identity and must never
  // send their interception history to the durable task API.
  if (!activeTask || activeTask.status !== 'created' || !hasPersistentTaskId(activeTask)) return;
  const safe = interceptionRecordForTask(record, activeTask);
  if (!safe) {
    emit('task-interceptions-error', { message: 'Chromium 拦截记录未通过本任务来源/字段校验', pending: pendingInterceptions.length + (interceptionBatch?.records.length || 0) });
    return;
  }
  if (pendingInterceptions.length >= 1000) {
    emit('task-interceptions-overflow', { count: pendingInterceptions.length });
    return;
  }
  pendingInterceptions.push(safe);
  emit('task-interceptions-queued', { pending: pendingInterceptions.length + (interceptionBatch?.records.length || 0) });
  if (pendingInterceptions.length >= 100) flushInterceptionBatch().catch(() => {});
  else scheduleInterceptionFlush();
}
function scheduleInterceptionFlush() {
  if (interceptionFlushTimer || !activeTask || activeTask.status !== 'created' || !hasPersistentTaskId(activeTask)) return;
  interceptionFlushTimer = setTimeout(() => {
    interceptionFlushTimer = null;
    flushInterceptionBatch().catch(() => {});
  }, 100);
}
async function flushInterceptionBatch() {
  if (interceptionSavePromise) return interceptionSavePromise;
  if (!activeTask || activeTask.status !== 'created' || !hasPersistentTaskId(activeTask))
    return { count: 0, pending: pendingInterceptions.length + (interceptionBatch?.records.length || 0) };
  if (!interceptionBatch && pendingInterceptions.length) {
    interceptionBatch = { batch_id: randomUUID(), origin: activeTask.target_origin,
      records: pendingInterceptions.splice(0, 100) };
  }
  if (!interceptionBatch) return { count: 0, pending: 0 };
  const taskId = activeTask.id, batch = interceptionBatch;
  interceptionSavePromise = (async () => {
    try {
      const result = await taskClient.recordBrowserInterceptions(taskId, batch);
      if (activeTask?.id === taskId) activeTask = result.task;
      interceptionBatch = null;
      emit('task-interceptions-saved', { task: result.task, count: result.count,
        duplicate: result.duplicate, pending: pendingInterceptions.length });
      if (pendingInterceptions.length) scheduleInterceptionFlush();
      return { count: result.count, pending: pendingInterceptions.length };
    } catch (error) {
      emit('task-interceptions-error', { message: String(error.message || error),
        pending: batch.records.length + pendingInterceptions.length });
      throw error;
    } finally { interceptionSavePromise = null; }
  })();
  return interceptionSavePromise;
}
async function flushInterceptionRecords() {
  if (interceptionFlushTimer) { clearTimeout(interceptionFlushTimer); interceptionFlushTimer = null; }
  let saved = 0;
  while (interceptionBatch || pendingInterceptions.length) {
    const result = await flushInterceptionBatch();
    saved += result.count;
    if (!result.count) break;
  }
  const pending = pendingInterceptions.length + (interceptionBatch?.records.length || 0);
  if (pending) throw new Error('Chromium 拦截历史尚未写入当前持久任务；请重试保存后再切换任务或执行操作');
  return { saved, pending: 0 };
}
async function flushAllBrowserEvidence() {
  const actions=await flushAllBrowserActions();
  const observations = await flushAllObservations();
  const interceptions = await flushInterceptionRecords();
  return { saved: actions.saved + observations.saved + interceptions.saved, pending: 0 };
}
async function bindResponsePageForCapture(taskId,capture) {
  const captureActive=sourceCapture?.activateCapture(capture)===true;
  if(!captureActive)return {captureActive:false,state:'stale_page',task:null};
  const navigationId=sourceCapture.responseNavigationIdForCapture(capture);
  if(!navigationId)return {captureActive:true,state:'not_observed',task:null};
  const formSubmission=sourceCapture.formSubmissionForCapture(capture);
  const currentUrl=view.webContents.getURL();
  const matches=rows.filter(row=>row.navigation_id===navigationId&&row.type==='mainFrame'&&
    row.url===currentUrl&&typeof row.observation_id==='string'&&Number.isInteger(row.status));
  if(matches.length!==1)return {captureActive:true,state:matches.length?'ambiguous':'main_response_not_observed',task:null};
  await flushAllBrowserEvidence();
  if(activeTask?.id!==taskId||sourceCapture.responseNavigationIdForCapture(capture)!==navigationId)
    return {captureActive:false,state:'stale_page',task:null};
  const binding={observation_id:matches[0].observation_id,response_page_capture_id:capture.capture_id,
    form_submission_state:formSubmission.state};
  if(formSubmission.state==='matched_unique'){
    if(matches[0].form_submission_action_id!==formSubmission.action_id||
       matches[0].form_submission_page_capture_id!==formSubmission.request_page_capture_id)
      return {captureActive:false,state:'form_submission_receipt_mismatch',task:null};
    binding.form_submission_action_id=formSubmission.action_id;
    binding.request_page_capture_id=formSubmission.request_page_capture_id;
  }
  const saved=await taskClient.recordBrowserResponsePageBindings(taskId,{
    batch_id:randomUUID(),bindings:[binding],
  });
  if(activeTask?.id===taskId)activeTask=saved.task;
  return {captureActive:true,state:'bound',task:saved.task};
}
function bindMainFrameRequestToNavigation(row,details,allowCommitted=false) {
  if(!row||row.type!=='mainFrame')return false;
  if(!details?.frame){row.navigation_binding_state='frame_not_observed';return false;}
  if(!sourceCapture){row.navigation_binding_state='source_capture_unavailable';return false;}
  row.navigation_binding_state=sourceCapture?.navigationRequestMatchState(details.frame,details.url,allowCommitted)||'source_capture_unavailable';
  const navigationId=sourceCapture?.navigationIdForRequestFrame(details.frame,details.url,allowCommitted);
  if(!navigationId||(row.navigation_id&&row.navigation_id!==navigationId))return false;
  let changed=false;
  if(!row.navigation_id){row.navigation_id=navigationId;changed=true;}
  const formSubmission=sourceCapture?.formSubmissionForRequestFrame(details.frame,row.method,details.url,allowCommitted);
  if(formSubmission?.state==='matched_unique'){
    if((row.form_submission_action_id&&row.form_submission_action_id!==formSubmission.action_id)||
       (row.form_submission_page_capture_id&&row.form_submission_page_capture_id!==formSubmission.request_page_capture_id))
      return changed;
    if(!row.form_submission_action_id){
      row.form_submission_action_id=formSubmission.action_id;
      row.form_submission_page_capture_id=formSubmission.request_page_capture_id;
      if(!row.page_capture_id)row.page_capture_id=formSubmission.request_page_capture_id;
      changed=true;
    }
  }
  return changed;
}
function setBrowserViewVisible(visible) {
  browserVisible=Boolean(visible);
  emit('browser-view-visibility',{visible:browserVisible,generation:targetAttachGeneration});
}
function createBrowserViewFacade(contents) {
  return {
    webContents:contents,
    getBounds:()=>lastBrowserBoundsRequest?{...lastBrowserBoundsRequest}:{x:0,y:0,width:0,height:0},
    // Electron may reapply geometry after a visibility request. Keep that
    // request metadata so diagnostics can distinguish a visible render from a
    // renderer that merely happened to have non-zero bounds.
    setBounds:bounds=>{if(bounds)lastBrowserBoundsRequest={...lastBrowserBoundsRequest,...bounds};},
    setVisible:setBrowserViewVisible,
    getVisible:()=>browserVisible,
  };
}
function configureTargetContents(contents,generation) {
  const isCurrent=()=>view?.webContents===contents&&targetAttachGeneration===generation;
  safeNavigationRegistry.clear();
  latestVisibleCapture=null;
  sourceCapture=new BrowserSourceCapture(contents,{autoDismissDialogs:()=>
    isTaskBoundAutomatedBrowserDialog({paused,task:activeTask,browserTaskId})});
  sourceCapture.on('browser-action',action=>{
    latestVisibleCapture=null;
    safeNavigationRegistry.clear();
    queueBrowserAction(action);
  });
  sourceCapture.on('javascript-dialog',dialog=>{
    if(isCurrent())queueBrowserDialog(dialog);
  });
  browserInterception=new BrowserInterception(contents,{ready:sourceCapture.ready,emit,isPaused:()=>paused});
  browserInterception.on('interception-request',queueBrowserInterception);

  const popupAllowed = url => shouldAllowPopupURL({
    url,
    scope,
    paused,
    proxyMode: targetProxyConfigured,
    hasActiveCommand: Boolean(activeBrowserExecution),
    allowExternalTargets: ALLOW_EXTERNAL_TARGETS,
  });

  const attachChildPopupGuards = popupContents => {
    popupContents.setWindowOpenHandler(({ url }) => {
      if (!popupAllowed(url)) {
        log('已阻止站外弹窗：' + String(url).slice(0, 120));
        return { action: 'deny' };
      }
      return {
        action: 'allow',
        overrideBrowserWindowOptions: {
          parent: win && !win.isDestroyed() ? win : undefined,
          width: 560,
          height: 680,
          autoHideMenuBar: true,
          backgroundColor: '#ffffff',
          webPreferences: {
            nodeIntegration: false,
            nodeIntegrationInSubFrames: false,
            contextIsolation: true,
            sandbox: true,
            webSecurity: true,
            webviewTag: false,
            allowRunningInsecureContent: false,
          },
        },
      };
    });
    popupContents.on('did-create-window', nestedWindow => {
      taskPopupWindows.add(nestedWindow);
      nestedWindow.once('closed', () => taskPopupWindows.delete(nestedWindow));
      try { nestedWindow.setMenuBarVisibility?.(false); } catch {}
      attachChildPopupGuards(nestedWindow.webContents);
    });
    popupContents.on('will-navigate', (event, url) => {
      if (paused || activeBrowserExecution || !/^https?:\/\//i.test(String(url || ''))) {
        event.preventDefault();
      }
    });
    popupContents.on('will-redirect', (event, url) => {
      if (paused || activeBrowserExecution || !/^https?:\/\//i.test(String(url || ''))) {
        event.preventDefault();
      }
    });
  };

  contents.setWindowOpenHandler(({url})=>{
    console.error('[popup] webview handler url=' + String(url).slice(0,120));
    if(!popupAllowed(url)){
      log('已阻止站外弹窗：'+String(url).slice(0,120));
      return {action:'deny'};
    }
    return {
      action:'allow',
      overrideBrowserWindowOptions:{
        parent:win&&!win.isDestroyed()?win:undefined,
        width:560,
        height:680,
        autoHideMenuBar:true,
        backgroundColor:'#ffffff',
        webPreferences:{
          nodeIntegration:false,
          nodeIntegrationInSubFrames:false,
          contextIsolation:true,
          sandbox:true,
          webSecurity:true,
          webviewTag:false,
          allowRunningInsecureContent:false,
        },
      },
    };
  });
  contents.on('did-create-window',(childWindow)=>{
    taskPopupWindows.add(childWindow);
    childWindow.once('closed',()=>taskPopupWindows.delete(childWindow));
    try{childWindow.setMenuBarVisibility?.(false);}catch{}
    attachChildPopupGuards(childWindow.webContents);
  });
  contents.on('will-navigate',(event,url)=>{
    if(frozenContents===contents&&!freezePermitOnce){
      event.preventDefault();freezeBlocked+=1;
      log('页面已冻结，拦截了一次跳转：'+url);
      emit('page-freeze-blocked',{url,blocked:freezeBlocked});
      return;
    }
    const webScope=activeTask?.id===browserTaskId?taskWebScope(activeTask):null;
    const enforceDepthBudget=Boolean(webScope&&targetProxyConfigured&&!isLoginProviderURL(url));
    if(enforceDepthBudget&&scopeMainFrameNavigations>=webScope.max_depth+1){
      event.preventDefault();log('网站任务的页面导航深度预算已用尽；当前导航未发送');return;
    }
    // Allow http/https navigation freely during interactive testing when not paused.
    const allowed=(/^https?:\/\//i.test(String(url||''))||inScope(url,scope)||isLoginProviderURL(url))&&!paused;
    console.error('[nav] url=' + String(url).slice(0,90) + ' scope=' + String(scope)
      + ' inScope=' + inScope(url,scope) + ' paused=' + paused + ' allowed=' + allowed);
    if(!allowed)event.preventDefault();
    else {
      if(enforceDepthBudget)scopeMainFrameNavigations++;
      if(!browserTaskId&&!activeBrowserExecution&&/^https?:\/\//i.test(String(url||''))){
        try{scope=new URL(url).origin;}catch{}
      }
    }
  });
  contents.on('will-redirect',(event,url)=>{
    if(frozenContents===contents&&!freezePermitOnce){
      event.preventDefault();freezeBlocked+=1;
      log('页面已冻结，拦截了一次重定向：'+url);
      emit('page-freeze-blocked',{url,blocked:freezeBlocked});
      return;
    }
    if((!/^https?:\/\//i.test(String(url||''))&&!inScope(url,scope)&&!isLoginProviderURL(url))||paused){
      event.preventDefault();
    }else if(!browserTaskId&&!activeBrowserExecution&&/^https?:\/\//i.test(String(url||''))){
      try{scope=new URL(url).origin;}catch{}
    }
  });
  contents.on('did-navigate',(_e,url)=>{
    if(!isCurrent())return;
    latestVisibleCapture=null;
    safeNavigationRegistry.clear();
    emit('navigation',{url});
    if(activeTask?.id===browserTaskId)void rememberBrowserPage(activeTask,url);
  });
  contents.on('did-navigate-in-page',(_e,url)=>{
    if(!isCurrent())return;
    latestVisibleCapture=null;
    safeNavigationRegistry.clear();
    emit('navigation',{url});
    if(activeTask?.id===browserTaskId)void rememberBrowserPage(activeTask,url);
  });
  contents.on('did-fail-load',(_e,code,description,url,main)=>{
    if(isCurrent()&&main&&code!==-3)emit('browser-error',{message:description,url});
  });
  contents.on('render-process-gone',()=>{
    if(isCurrent())emit('browser-error',{message:'浏览器进程退出，请重新打开目标'});
  });
}
function installBrowserWebviewHost() {
  win.webContents.on('will-attach-webview',(event,webPreferences,params)=>{
    const pending=pendingTargetAttach;
    const src=typeof params.src==='string'?params.src:'';
    if(!pending||params.partition!==pending.partition||!['','about:blank'].includes(src)){
      event.preventDefault();return;
    }
    delete webPreferences.preload;
    delete params.preload;
    // Popups must be allowed: QQ, WeChat and most Chinese identity providers open the
    // credential form in a popup window, and denying it makes the site's login button do
    // nothing at all. The popup is still confined -- setWindowOpenHandler below decides
    // per URL, and the child inherits this webview's partition, so a popup cannot reach
    // another task's cookies.
    params.allowpopups=true;
    Object.assign(webPreferences,{
      nodeIntegration:false,nodeIntegrationInSubFrames:false,contextIsolation:true,
      sandbox:true,webSecurity:true,webviewTag:false,allowRunningInsecureContent:false,
    });
  });
  win.webContents.on('did-attach-webview',(_event,contents)=>{
    const pending=pendingTargetAttach;
    if(!pending||contents.session!==pending.session){
      try{contents.close();}catch{}
      return;
    }
    acceptTargetWebview(contents,pending);
  });
}
function acceptTargetWebview(contents,pending) {
  if(!pending||pendingTargetAttach!==pending)return false;
  if(contents.isDestroyed()||contents.getType()!=='webview'||contents.hostWebContents!==win.webContents||contents.session!==pending.session){
    try{contents.close();}catch{}
    return false;
  }
  traceSmokeStartup('browser_view_did_attach_accepted',{generation:pending.generation,web_contents_id:contents.id});
  clearTimeout(pending.timer);
  targetAttachGeneration=pending.generation;
  view=createBrowserViewFacade(contents);
  activeBrowserContext={taskId:pending.taskId,browserContextRef:pending.browserContextRef,
    partition:pending.partition,generation:pending.generation,fresh:pending.browserContextRef!==null};
  configureTargetContents(contents,pending.generation);
  if(lastBrowserBoundsRequest)view.setBounds(lastBrowserBoundsRequest);
  view.setVisible(browserVisible);
  pendingTargetAttach=null;
  pending.resolve(view);
  return true;
}
function acceptTargetWebviewReady(data) {
  const generation=Number(data?.generation),id=Number(data?.webContentsId);
  if(!Number.isInteger(generation)||generation<1||!Number.isInteger(id)||id<1)throw new Error('Chromium 隔离会话回执无效');
  const pending=pendingTargetAttach;
  traceSmokeStartup('browser_view_ready_received',{generation,web_contents_id:id,
    active_generation:targetAttachGeneration,pending_generation:pending?.generation??null,
    active_web_contents_id:view?.webContents?.id??null});
  if(!pending){
    if(targetAttachGeneration===generation&&view?.webContents.id===id&&!view.webContents.isDestroyed())return {attached:true,generation};
    // did-attach is authoritative. A late DOM-ready acknowledgement from a
    // session being replaced (or whose attach already timed out) is inert;
    // only an ID from a generation never issued is a protocol error.
    if(generation<=targetAttachGenerationIssued){
      traceSmokeStartup('browser_view_ready_ignored_as_stale',{generation,active_generation:targetAttachGeneration,
        issued_generation:targetAttachGenerationIssued,web_contents_id:id,active_web_contents_id:view?.webContents?.id??null});
      return {attached:false,stale:true,generation};
    }
    traceSmokeStartup('browser_view_ready_rejected_as_unissued',{generation,active_generation:targetAttachGeneration,
      web_contents_id:id,active_web_contents_id:view?.webContents?.id??null});
    throw new Error('Chromium 隔离会话回执来自未申请的会话');
  }
  if(generation<pending.generation)return {attached:false,stale:true,generation};
  if(generation!==pending.generation)throw new Error('Chromium 隔离会话代次不匹配');
  const contents=webContents.fromId(id);
  if(!contents||contents.getType()!=='webview'||contents.hostWebContents!==win.webContents||contents.session!==pending.session){
    throw new Error('Chromium 隔离会话身份校验失败');
  }
  if(!acceptTargetWebview(contents,pending))throw new Error('Chromium 隔离会话连接失败');
  return {attached:true,generation};
}
async function attachTarget(taskId=null,{browserContextRef=null,targetOrigin=null,scopeContract=null}={}) {
  if(browserContextRef!==null&&!taskId)throw new Error('fresh_browser_context_requires_task');
  const partition=browserContextRef!==null?freshEvaluatorPartition(taskId,browserContextRef):
    taskId?taskPartition(taskId):'bba-unbound-'+randomUUID();
  const ses=session.fromPartition(partition);
  if(typeof ses.getUserAgent==='function'&&typeof ses.setUserAgent==='function'){
    const cleanUa=sanitizeBrowserUserAgent(ses.getUserAgent());
    if(cleanUa)ses.setUserAgent(cleanUa);
  }
  if(taskId&&activeTask?.id===taskId&&!scopeContract)scopeContract=taskWebScope(activeTask);
  const origin=taskId?normalizeTaskProxyOrigin(taskId,targetOrigin,scopeContract):null;
  let newProxy=null;
  let proxyConfigured=false;
  let tlsTrustConfigured=false;
  // Direct mode: the task browser uses Chromium's own network stack instead of the
  // task-local MITM proxy.
  //
  // The proxy exists to enforce a per-request scope budget and to pin DNS. Both are
  // useful for an active probe against a lab target. Neither survives contact with a
  // real site: a page loads its bundles from `static.zhihu.com`, its images from
  // `zhimg.com`, analytics from `hm.baidu.com`, and a proxy that only admits the exact
  // base origin rejects every one of them. Measured on zhihu's sign-in page: 30 of 30
  // subresources failed, the page rendered as bare server HTML, and the operator read
  // that as "the site did not load".
  //
  // What stays in direct mode, because none of it depends on the proxy:
  //   * the task's own Chromium partition (cookies, storage, cache are isolated)
  //   * every webRequest observer below (requests, responses, headers, bodies)
  //   * the permission and download handlers
  // What is given up: request-level scope enforcement and DNS pinning. The task is
  // therefore observational only in this mode -- it can watch what the page loads, not
  // drive requests of its own.
  // Direct is the default. The proxy is opt-in for the case it was built for: an active
  // probe against a loopback fixture, where a per-request budget and a DNS pin are the
  // point. A real website is watched, not probed, so it gets Chromium's own stack.
  const proxyMode = process.env.BBA_BROWSER_PROXY === '1';
  if(taskId && proxyMode){
    try{
      const proxyOptions=process.env.BBA_DESKTOP_E2E==='1'&&origin===smokeFixtureOrigin&&smokeFixtureUpstreamCa
        ?{upstreamTrustedCa:smokeFixtureUpstreamCa}:{};
      if(scopeContract){
        const budget=await taskClient.scopeBudget(taskId,scopeContract.scope_id);
        if(budget?.scope_id!==scopeContract.scope_id||budget.max_requests!==scopeContract.max_requests||
           !Number.isSafeInteger(budget.scope_requests_used)||budget.scope_requests_used<0||
           budget.scope_requests_used>scopeContract.max_requests||
           budget.scope_requests_remaining!==scopeContract.max_requests-budget.scope_requests_used)
          throw new Error('authorized_web_scope_budget_state_invalid');
        proxyOptions.scopeRequestsUsed=budget.scope_requests_used;
        proxyOptions.consumeScopeRequest=requestId=>
          taskClient.consumeScopeRequest(taskId,scopeContract.scope_id,requestId);
      }
      // scopeContract is null for a task created without one, which the API only
      // admits for a supported loopback fixture origin (audit_tasks_api.py:518-521).
      // Say so explicitly so a missing contract cannot silently mean "unscoped".
      const attached=await getTaskLocalProxySession().attachTaskLocalProxySession(ses,origin,{proxyOptions,scopeContract,unscopedFixture:scopeContract===null});
      newProxy=attached.proxy;
      tlsTrustConfigured=attached.tlsTrustConfigured;
      proxyConfigured=attached.proxyConfigured;
    }catch(error){
      try{ses.setCertificateVerifyProc(null);}catch{}
      try{await newProxy?.close();}catch{}
      targetProxyConfigured=false;
      targetProxyTlsTrustConfigured=false;
      emit('task-proxy-state',{task_id:taskId,state:'failed',origin,transport_mode:null,
        forwarded_requests:0,rejected_requests:0,upstream_errors:0,connect_requests:0,
        connect_scope_rejections:0,connect_readiness_rejections:0,
        https_tunnels_opened:0,https_decrypted_requests:0,active_connections:0,tls_trust_configured:false,
        mitm_certificate_fingerprint:null});
      throw new Error('任务专属本机代理未能就绪；Chromium 会话未连接');
    }
  }
  targetSession=ses;browserTaskId=taskId;targetProxy=newProxy;targetProxyConfigured=proxyConfigured;
  targetProxyTlsTrustConfigured=tlsTrustConfigured;
  if(newProxy){
    newProxy.on('stats',()=>{
      if(targetProxy===newProxy&&browserTaskId===taskId)
        emit('task-proxy-state',taskProxyPublicState(newProxy,taskId));
    });
    emit('task-proxy-state',taskProxyPublicState(newProxy,taskId));
  }else emit('task-proxy-state',{task_id:null,state:'inactive',origin:null,transport_mode:null,
    forwarded_requests:0,rejected_requests:0,upstream_errors:0,connect_requests:0,
    connect_scope_rejections:0,connect_readiness_rejections:0,
    https_tunnels_opened:0,https_decrypted_requests:0,active_connections:0,tls_trust_configured:false,
    mitm_certificate_fingerprint:null});
  ses.setPermissionRequestHandler((_wc,_permission,callback)=>callback(false));
  ses.setPermissionCheckHandler(()=>false);
  ses.on('will-download',event=>{event.preventDefault();log('已阻止下载');});
  ses.webRequest.onBeforeRequest((d,callback)=>{
    let commandRouteAllowed=true;
    const command=activeBrowserExecution;
    const hasActiveCommand=Boolean(command&&command.taskId===browserTaskId);
    if(hasActiveCommand){
      try{
        const url=new URL(d.url);
        commandRouteAllowed=url.origin===scope&&
          command.allowedRequests.has(`${String(d.method).toUpperCase()} ${url.pathname}`)&&!url.search&&!url.hash;
      }catch{commandRouteAllowed=false;}
    }
    const decision=shouldAllowBrowserRequest({
      url:d.url,
      method:d.method,
      scope,
      paused,
      proxyMode,
      hasActiveCommand,
      commandRouteAllowed,
      allowExternalTargets:ALLOW_EXTERNAL_TARGETS,
    });
    const allowed=decision.allowed;
    // Record why a request was cancelled. Without this the operator sees a page that says
    // Forbidden and has no way to tell a server refusal from our own interception.
    if(!allowed){
      try{
        const fs=require('node:fs');
        fs.appendFileSync(require('node:path').join(require('node:os').tmpdir(),'bba-blocked.log'),
          JSON.stringify({url:String(d.url).slice(0,120),type:d.resourceType,
            reason:decision.reason,login_hop:isLoginProviderURL(d.url),
            paused,in_scope:inScope(d.url,scope),scope:String(scope||''),
            command_allowed:commandRouteAllowed,has_command:hasActiveCommand})+ '\n');
      }catch{}
    }
    if(allowed){
      const pageCaptureId=sourceCapture?.captureIdForFrame(d.frame);
      const row={id:d.id,observation_id:randomUUID(),method:d.method,url:d.url,type:d.resourceType,status:'pending',
        time:new Date().toISOString(),started_at:Date.now(),request_headers:[],response_headers:[],
        redirects:[],redirect_count:0,...(pageCaptureId?{page_capture_id:pageCaptureId}:{})};
      bindMainFrameRequestToNavigation(row,d);
      rows.push(row);if(rows.length>1000)rows.shift();emitNetworkRow(row);
    }else{
      if(command&&command.taskId===browserTaskId)
        command.blockedRequests=Math.min(1000,command.blockedRequests+1);
      log('请求未发送：暂停或超出当前靶场范围');
    }
    callback({cancel:!allowed});
  });
  ses.webRequest.onBeforeSendHeaders((d,callback)=>{
    let callbackOptions={};
    try{
      const r=rows.find(r=>r.id===d.id);
      if(r){
        bindMainFrameRequestToNavigation(r,d);
        if(d.requestHeaders&&!r.request_headers.length)r.request_headers=sanitizeHeaders(d.requestHeaders,'request',r.url);
        r.request_shape=requestShapeForTaskObservation(d,d.requestHeaders);
        if(String(r.method).toUpperCase()==='POST'&&activeTask?.id===browserTaskId&&activeTask.status==='created')
          getManualHttpReplay().capturePostForm(browserTaskId,r.id,d,d.requestHeaders,r.request_shape);
        emitNetworkRow(r);
        if(process.env.BBA_DESKTOP_E2E==='1'&&
           process.env.BBA_ENABLE_DISPOSABLE_RUNTIME_TRACE_CORRELATION==='1'){
          const correlation=browserRuntimeCorrelationHeader(r);
          const requestHeaders={...(d.requestHeaders||{})};
          for(const name of Object.keys(requestHeaders))
            if(name.toLowerCase()===CORRELATION_HEADER.toLowerCase())delete requestHeaders[name];
          requestHeaders[CORRELATION_HEADER]=correlation;
          callbackOptions={requestHeaders};
        }
      }
    }catch{
      if(process.env.BBA_DESKTOP_E2E==='1'&&
         process.env.BBA_ENABLE_DISPOSABLE_RUNTIME_TRACE_CORRELATION==='1')callbackOptions={cancel:true};
    }finally{callback(callbackOptions);}
  });
  ses.webRequest.onSendHeaders(d=>{
    const r=rows.find(r=>r.id===d.id);
    if(r){
      const navigationChanged=bindMainFrameRequestToNavigation(r,d);
      const headersChanged=!!(d.requestHeaders&&!r.request_headers.length);
      if(headersChanged)r.request_headers=sanitizeHeaders(d.requestHeaders,'request',r.url);
      if(navigationChanged||headersChanged)emitNetworkRow(r);
    }
  });
  ses.webRequest.onResponseStarted(d=>{
    const r=rows.find(r=>r.id===d.id);
    if(r){
      bindMainFrameRequestToNavigation(r,d,true);
      if(typeof d.statusCode==='number')r.status=d.statusCode;
      if(d.responseHeaders&&!r.response_headers.length)r.response_headers=sanitizeHeaders(d.responseHeaders,'response',r.url);
      emitNetworkRow(r);
    }
  });
  ses.webRequest.onBeforeRedirect(d=>{
    const r=rows.find(r=>r.id===d.id);
    if(r){
      bindMainFrameRequestToNavigation(r,d,true);
      if(Number.isInteger(d.statusCode)&&d.statusCode>=300&&d.statusCode<=399)r.redirect_count++;
      if(r.redirects.length<10)r.redirects.push({status:d.statusCode,url:d.redirectURL});
      if(d.responseHeaders)r.response_headers=sanitizeHeaders(d.responseHeaders,'response',r.url);
      emitNetworkRow(r);
    }
  });
  ses.webRequest.onCompleted(d=>{
    const r=rows.find(r=>r.id===d.id);
    if(r){
      bindMainFrameRequestToNavigation(r,d,true);
      r.status=d.statusCode;r.duration_ms=Math.max(0,Date.now()-r.started_at);r.mime_type=d.mimeType||'';
      if(d.responseHeaders&&!r.response_headers.length)r.response_headers=sanitizeHeaders(d.responseHeaders,'response',r.url);
      r.response_shape=responseShapeForTaskObservation(r,d.responseHeaders);
      emitNetworkRow(r);queueBrowserObservation(r);
    }
  });
  ses.webRequest.onErrorOccurred(d=>{
    const r=rows.find(r=>r.id===d.id);
    if(r){
      bindMainFrameRequestToNavigation(r,d,true);
      r.status=d.error;r.transport_error_class=transportErrorClass(d.error);r.duration_ms=Math.max(0,Date.now()-r.started_at);
      r.response_shape=responseShapeForTaskObservation(r,null);
      emitNetworkRow(r);queueBrowserObservation(r);
    }
  });
  const generation=++targetAttachGenerationIssued;
  traceSmokeStartup('browser_view_attach_requested',{generation,task_bound:Boolean(taskId),fresh_context:browserContextRef!==null});
  return await new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>{
      if(pendingTargetAttach?.generation!==generation)return;
      pendingTargetAttach=null;
      for(const event of ['onBeforeRequest','onBeforeSendHeaders','onSendHeaders','onResponseStarted','onBeforeRedirect','onCompleted','onErrorOccurred']){
        try{ses.webRequest[event](null);}catch{}
      }
      try{ses.setCertificateVerifyProc(null);}catch{}
      if(targetSession===ses){
        targetSession=null;browserTaskId=null;activeBrowserContext=null;
        if(targetProxy===newProxy){targetProxy=null;targetProxyConfigured=false;targetProxyTlsTrustConfigured=false;}
      }
      if(newProxy){
        emit('task-proxy-state',{...taskProxyPublicState(newProxy,taskId),state:'failed'});
        void newProxy.close().catch(()=>{});
      }
      // 8s was too short for a real site. The attach waits for the page's first paint,
      // and a site behind the task proxy (TLS interception + a cold DNS pin) routinely
      // needs longer than that: zhihu's sign-in page took ~11s, so the view was destroyed
      // mid-load and the panel showed a blank surface -- which reads as "the page did not
      // load" when the page was loading fine and we killed it.
      //
      // 30s is the ceiling for "this is slow" rather than "this is broken"; past that the
      // session really is not coming up and the error is honest.
      emit('browser-view-remove',{generation});
      reject(new Error('Chromium 预览未能连接到隔离浏览器会话'));
    },30000);
    pendingTargetAttach={partition,session:ses,generation,timer,resolve,reject,taskId,browserContextRef};
    traceSmokeStartup('browser_view_create_emitted',{generation,task_bound:Boolean(taskId)});
    emit('browser-view-create',{partition,generation,task_proxy_state:taskProxyPublicState(newProxy,taskId)});
  });
}
async function runAuthorizedVisiblePreflight(taskId,turnId) {
  const fail=code=>Object.assign(new Error(code),{code});
  const uuid=/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
  if(!uuid.test(taskId||'')||!uuid.test(turnId||''))throw fail('preflight_start_rejected');
  if(paused||!activeTask||activeTask.id!==taskId||activeTask.status!=='created')
    throw fail('task_state_changed');
  const origin=supportedTaskOrigin(activeTask);
  // P0-a: the current Chromium session blocks HTTP/WS but not WebRTC UDP.
  // Active automation therefore stays limited to the four loopback fixtures.
  const isolation=browserIsolationStatus(origin);
  if(!isolation.automation_allowed){
    traceSmokeStartup('external_browser_automation_blocked',{origin,
      isolation_scope:isolation.scope,non_http_egress:isolation.non_http_egress});
    throw fail('external_browser_automation_requires_network_isolation');
  }
  const pageUrl=view?.webContents?.getURL?.()||'';
  const browserContents=view?.webContents;
  const browserBounds=view?.getBounds?.()||null;
  const browserReadyState={task_binding_matches:browserTaskId===taskId,scope_matches:scope===origin,
    view_exists:Boolean(browserContents),view_alive:Boolean(browserContents&&!browserContents.isDestroyed?.()),
    source_capture_exists:Boolean(sourceCapture),browser_visible:browserVisible===true,
    window_visible:win?.isVisible?.()===true,view_visible:view?.getVisible?.()===true,
    positive_bounds:Boolean(browserBounds?.width>0&&browserBounds?.height>0),
    page_in_scope:inScope(pageUrl,origin),active_context_matches:Boolean(activeBrowserContext?.taskId===taskId&&
      activeBrowserContext?.generation===targetAttachGeneration)};
  if(Object.values(browserReadyState).some(ready=>ready!==true)){
    traceSmokeStartup('visible_preflight_browser_guard_rejected',{
      ...browserReadyState,browser_view_generation:targetAttachGeneration});
    throw fail('browser_unavailable');
  }
  const plans=(await taskClient.events(taskId,Math.max(0,activeTask.revision-100))).events||[];
  const boundPlans=plans.filter(row=>row.type==='deepseek_agent_plan_completed'&&
    row.payload?.turn_id===turnId&&row.payload?.tool_name==='run_authorized_preflight'&&
    row.payload?.decision==='call_tool');
  if(boundPlans.length!==1)throw fail('preflight_start_rejected');

  let startAttempted=false,captureId=null,capture=null;
  try{
    await flushAllBrowserEvidence();
    const cached=currentVisibleCaptureForPreflight(taskId,pageUrl);
    const generation=cached?.generation??sourceCapture.generation;
    let responseBindingState=cached?'bound':'not_observed';
    if(cached){
      // A document response can be bound only once. Reuse the exact analyzed
      // capture when the Agent just inspected this unchanged visible page;
      // recapturing here would create a new capture_id with no response link.
      capture=cached.capture;
    }else{
      capture=await sourceCapture.capture(origin);
      captureId=capture?.capture_id;
      if(activeTask?.id!==taskId||activeTask.status!=='created'||paused||
         sourceCapture.generation!==generation||view.webContents.getURL()!==pageUrl)
        throw fail('task_state_changed');
      bindSafeNavigationCandidates(taskId,capture,generation);
      let source=await taskClient.analyzeBrowserSource(taskId,capture);
      if(activeTask?.id===taskId)activeTask=source.task;
      if(sourceCapture.generation!==generation||activeTask?.id!==taskId||activeTask.status!=='created'||paused)
        throw fail('task_state_changed');
      const responseBinding=await bindResponsePageForCapture(taskId,capture);
      responseBindingState=responseBinding.state;
      if(!responseBinding.captureActive||responseBinding.state!=='bound'||!responseBinding.task)
        throw fail('preflight_start_rejected');
      if(activeTask?.id===taskId)activeTask=responseBinding.task;
      rememberVisibleCapture(taskId,capture,generation,responseBinding.state);
    }
    captureId=capture?.capture_id||null;
    if(sourceCapture.generation!==generation||view.webContents.getURL()!==pageUrl||paused)
      throw fail('task_state_changed');
    if(cached&&sourceCapture.captureIdForFrame(view.webContents.mainFrame)!==capture.capture_id)
      throw fail('browser_unavailable');
    // Once the start request is sent, a lost response cannot prove that the
    // backend did not begin work. Treat every later exception as unknown and
    // never make this one-shot action eligible for an automatic retry.
    startAttempted=true;
    latestVisibleCapture=null;
    safeNavigationRegistry.clear();
    activeTask=await taskClient.control(taskId,'start',activeTask.revision,
      {visible_capture:capture});
    dismissPendingBrowserDialogForActiveTask(activeTask);
    const deadline=Date.now()+240000;
    let task=activeTask;
    while(Date.now()<deadline){
      task=await taskClient.get(taskId);
      if(activeTask?.id===taskId)activeTask=task;
      if(['partial','waiting_input','failed','cancelled','paused','completed'].includes(task.status))break;
      await new Promise(resolve=>setTimeout(resolve,200));
    }
    if(!['partial','waiting_input','failed','cancelled','paused','completed'].includes(task.status))
      throw fail('preflight_outcome_unknown');
    const [events,report]=await Promise.all([
      taskClient.events(taskId,Math.max(0,task.revision-200)),taskClient.report(taskId)]);
    const actionCount=(events.events||[]).filter(row=>row.type==='action_observed').length;
    const abstractPlan=report.abstract_plan_receipts?.at(-1)?.plan;
    const feedbackPlan=report.abstract_feedback_plan_receipts?.at(-1)?.plan;
    return {status:task.status==='failed'?'failed':
        ['cancelled','paused'].includes(task.status)?'stopped':'completed',
      failure_class:task.status==='failed'?'preflight_failed':
        ['cancelled','paused'].includes(task.status)?'task_state_changed':null,
      task,capture_id:captureId,action_count:actionCount,
      abstract_plan_action:abstractPlan?.action||null,
      feedback_action:feedbackPlan?.action||null,
      verdict_status:report.verdict?.status||'not_evaluated'};
  }catch(error){
    if(startAttempted){
      try{const current=await taskClient.get(taskId);if(activeTask?.id===taskId)activeTask=current;}catch{}
      throw fail('preflight_outcome_unknown');
    }
    const code=typeof error?.code==='string'?error.code:
      typeof error?.message==='string'?error.message:'';
    if(['task_state_changed','browser_unavailable','preflight_outcome_unknown'].includes(code))throw fail(code);
    if(['visible_browser_execution_broker_required','visible_browser_http_execution_unavailable',
        'visible_browser_capture_requires_local_dispatch','local_fixture_automation_requires_temp_sqlite',
        'target_session_not_registered','matched_suite_fixture_required'].includes(code))
      throw fail('preflight_unavailable');
    throw fail('preflight_start_rejected');
  }
}

// Install one task's origin-scoped session cookies into that task's isolated
// partition.  The implementation lives in session-cookie-install.cjs so it can
// be tested with a fake store and against a real partition; what travels
// outward from here is a count, and nothing else.
const { installSessionCookies, countOriginCookies } = require('./session-cookie-install.cjs');

// Declared at module scope on purpose: a `let` between `case` labels sits in the switch block and
// is still uninitialised when its case runs, which throws a temporal-dead-zone error.
// The harness needs a model the profile actually serves. The placeholder name it used to send made
// every real turn end as "内核结束：error" (pi-ai: no configured model "fake-tool-model"), so ask the
// profile's route once and cache it. Never throws, never blocks longer than the timeout.
let dshModelCache=null;
// Resolving the saved connection is a shell round-trip; keep the answer so a reconnect
// does not repeat it (and cannot wedge on it). Keyed by agent mode + endpoint so
// switching DS <-> RJ in settings never reuses the other brain's patch.
let savedConnectionCache=null;
let savedConnectionCacheKey='';
async function resolveDshModel(fallback){
const env=String(process.env.BBA_DSH_MODEL||'').trim();
if(env)return env;
if(dshModelCache)return dshModelCache;
try{
  const fs=require('node:fs'),path=require('node:path'),os=require('node:os');
  const profile=String(process.env.BBA_DSH_PROFILE||'bba-audit');
  const patch=fs.readFileSync(path.join(os.homedir(),'.dsh','profiles',profile,'cordis.patch.yml'),'utf8');
  const base=(patch.match(/baseURL:\s*(\S+)/)||[])[1];
  if(base){
    const controller=new AbortController();
    const timer=setTimeout(()=>controller.abort(),3000);
    try{
      const response=await fetch(base.replace(/\/$/,'')+'/models',{signal:controller.signal,
        headers:{authorization:'Bearer '+(process.env.BBA_LOCAL_API_KEY||'local-loopback')}});
      const listed=await response.json();
      const first=(listed&&Array.isArray(listed.data)&&listed.data[0]&&listed.data[0].id)||'';
      if(first)dshModelCache=String(first);
    }finally{clearTimeout(timer);}
  }
}catch{/* keep the configured name */}
return dshModelCache||String(fallback||'');
}

// The agent's file and shell tools run inside one workspace, and the user must be able to see which
// folder that is (and change it). Everything here lives at module scope: a `let` between `case`
// labels is still uninitialised when the case runs and throws a temporal-dead-zone error.
var agentWorkspaceCache=null;
function defaultScratchWorkspace(){
  const dir=require('node:path').join(app.getPath('userData'),'scratch-workspace');
  try{ require('node:fs').mkdirSync(dir,{recursive:true}); }catch{}
  return dir;
}
function workspaceFile(){
  return require('node:path').join(app.getPath('userData'),'workspace.json');
}
function agentWorkspace(){
  if(agentWorkspaceCache)return agentWorkspaceCache;
  try{
    const saved=JSON.parse(require('node:fs').readFileSync(workspaceFile(),'utf8'));
    if(saved&&typeof saved.path==='string'&&saved.path)agentWorkspaceCache=saved.path;
  }catch{/* no saved workspace yet */}
  if(!agentWorkspaceCache)agentWorkspaceCache=defaultScratchWorkspace();
  return agentWorkspaceCache;
}
// Workspaces are folders. One workspace is one folder on disk, and it can be bound to any
// number of target sites -- the folder is where the evidence lives, the targets are what was
// investigated. The old file held a single path; this reads that shape and migrates it, so an
// existing install keeps its folder instead of silently falling back to cwd.
function workspacesFile(){
  return require('node:path').join(app.getPath('userData'),'workspaces.json');
}

function readWorkspaces(){
  const fs=require('node:fs');
  const path=require('node:path');
  try{
    const saved=JSON.parse(fs.readFileSync(workspacesFile(),'utf8'));
    if(saved&&saved.schema==='bba-workspaces-v1'&&Array.isArray(saved.workspaces)){
      return saved.workspaces.filter(w=>w&&typeof w.path==='string'&&w.path);
    }
    if(Array.isArray(saved?.workspaces)&&saved.workspaces.length){
      return saved.workspaces.filter(w=>w&&typeof w.path==='string'&&w.path);
    }
  }catch{/* no list yet */}
  // Migrate the single-path file into a one-entry list.
  const legacy=agentWorkspace();
  return [{id:'default',name:path.basename(legacy)||'工作区',path:legacy,targets:[],created_at:Math.floor(Date.now()/1000)}];
}

function writeWorkspaces(list){
  const fs=require('node:fs');
  fs.writeFileSync(workspacesFile(),JSON.stringify({schema:'bba-workspaces-v1',workspaces:list}),'utf8');
}

function workspaceSource(){
  return agentWorkspace()===defaultScratchWorkspace()?'cwd':'chosen';
}

// Freezing stops the page from navigating away while the agent probes it repeatedly. It is a
// desktop-side guard: the browser view lives here, so nothing about it depends on the target page
// cooperating. Only the main frame is held; the user's own address-bar navigation lifts it.
var frozenContents=null;
var frozenOrigin='';
var freezeBlocked=0;
var freezePermitOnce=false;
const FREEZE_SCRIPT=`(() => {
  if(window.__bbaFrozen)return {already:true};
  window.__bbaFrozen=true;
  window.__bbaFreezeLog=[];
  const note=what=>{try{window.__bbaFreezeLog.push(what)}catch(e){}};
  // Meta refresh is the quietest way out of a page; drop it before it fires.
  document.querySelectorAll('meta[http-equiv="refresh" i]').forEach(node=>{
    note('meta_refresh_removed');node.removeAttribute('http-equiv');
  });
  const submit=HTMLFormElement.prototype.submit;
  HTMLFormElement.prototype.submit=function(){
    if(this.target&&this.target.toLowerCase()==='_blank'){note('form_submit_new_tab');return;}
    note('form_submit_blocked');return;
  };
  const requestSubmit=HTMLFormElement.prototype.requestSubmit;
  if(requestSubmit)HTMLFormElement.prototype.requestSubmit=function(){
    note('form_request_submit_blocked');return;
  };
  const open=window.open;
  window.open=function(){note('window_open_blocked');return null;};
  return {installed:true};
})()`;

function pageFreezeState(){
  return {frozen:Boolean(frozenContents&&!frozenContents.isDestroyed()),
    blocked:freezeBlocked, origin:frozenOrigin};
}
// One implementation for the button, the agent directive and the probe seam.
async function setPageFreeze(wanted){
  const target=view&&view.webContents&&!view.webContents.isDestroyed()?view.webContents:null;
  if(wanted){
    if(!target)throw new Error('浏览器面板尚未就绪：请等 Chromium 会话连接后再冻结页面');
    frozenContents=target;freezeBlocked=0;
    try{frozenOrigin=new URL(target.getURL()).origin;}catch{frozenOrigin='';}
    try{await target.executeJavaScript(FREEZE_SCRIPT,true);}catch{/* the guard below still holds */}
    log('页面已冻结：跳转会被拦截，直到你再次点击或打开新目标');
    return {frozen:true,blocked:0,origin:frozenOrigin};
  }
  frozenContents=null;frozenOrigin='';freezePermitOnce=false;
  freezeBlocked=0;
  if(target){try{await target.reload();}catch{/* nothing to restore */}}
  log('页面已解冻：恢复正常导航');
  return {frozen:false,blocked:0,origin:''};
}

// Approval requests can arrive from a plugin rather than the JSON-RPC bridge: the profile's
// approval-bridge parks each one as a file. Both paths must reach the same card and the same answer.
const approvalBridgeDir=process.env.BBA_APPROVAL_DIR&&process.env.BBA_APPROVAL_DIR.trim()
  ?process.env.BBA_APPROVAL_DIR.trim()
  :require('node:path').join(require('node:os').tmpdir(),'bba-approval-bridge');
const pendingApprovalFiles=[];

function approvalResponsePath(requestId){
  return require('node:path').join(approvalBridgeDir,`res-${requestId}.json`);
}

function sendDshEvent(event){
  try{ win?.webContents?.send('workbench-event',{type:'dsh',event}); }catch{ /* window gone */ }
}

let approvalBridgeWatching=false;
function watchApprovalBridge(){
  if(approvalBridgeWatching)return;
  approvalBridgeWatching=true;
  const fs=require('node:fs');
  try{ fs.mkdirSync(approvalBridgeDir,{recursive:true}); }catch{ return; }
  const seen=new Set();
  const scan=()=>{
    let entries=[];
    try{ entries=fs.readdirSync(approvalBridgeDir); }catch{ return; }
    for(const name of entries){
      if(!name.startsWith('req-')||!name.endsWith('.json')||seen.has(name))continue;
      seen.add(name);
      let payload=null;
      try{ payload=JSON.parse(fs.readFileSync(require('node:path').join(approvalBridgeDir,name),'utf8')); }
      catch{ continue; }
      const requestId=String(payload?.request_id||'');
      if(!requestId)continue;
      pendingApprovalFiles.push(requestId);
      sendDshEvent({type:'approval/request',requestId,
        params:{toolName:String(payload?.tool_name||'工具'),reason:String(payload?.reason||'')}});
    }
  };
  scan();
  try{ fs.watch(approvalBridgeDir,()=>scan()); }catch{ /* polling below still covers it */ }
  setInterval(scan,500).unref?.();
}

// Drive the bound task's page and read the effect from outside it.
//
// Extracted from the action switch because two callers need it: the renderer over IPC (which
// passes an event and goes through `validSender`) and the kernel over the loopback control
// channel (which has no Electron event at all). Sharing the body keeps one implementation of
// "what driving the page means"; the two callers differ only in how they were authenticated.
async function drivePageProbe(probeId, data) {
  const task=await taskClient.get(probeId);
  if(!task||task.status!=='created')throw new Error('任务状态不允许驱动页面');
  const contents=view?.webContents;
  if(!contents||contents.isDestroyed?.())throw new Error('调查浏览器不可用');
  const pathValue=String((data&&data.path_value)||'');
  if(!pathValue)throw new Error('缺少要提交的路径值');
  // A suffix lets the caller drive a sibling build of the same page -- `/fixed/` -- so the
  // negative control runs through the same code path as the candidate instead of being
  // asserted from a different mechanism.
  const suffix=String((data&&data.url_suffix)||'');
  if(suffix){
    const origin=String(task.target_origin||'');
    if(!origin)throw new Error('任务没有目标来源，无法定位对照页面');
    const target=new URL(suffix, origin.endsWith('/')?origin:origin+'/').href;
    await contents.loadURL(target);
    await new Promise(r=>setTimeout(r,600));
  }
  const debuggerApi=contents.debugger;
  const attached=Boolean(debuggerApi&&debuggerApi.isAttached&&debuggerApi.isAttached());
  try{
    if(debuggerApi&&!attached)debuggerApi.attach('1.3');
    const evaluate=async expression=>{
      const result=await debuggerApi.sendCommand('Runtime.evaluate',{
        expression,returnByValue:true,awaitPromise:true});
      return result?.result?.value;
    };
    // What the page offers, rather than what one fixture happens to use. A page that records
    // its own observation is preferred: it knows what it saw, and the driver should not be
    // re-deriving that from a canary name it guessed.
    // What the page offers, rather than what one fixture happens to use.
    //
    // A fixture names its field `#value` and ships a submit button. A real site usually does
    // neither: it may have no id at all, a hidden input first, and no button (Enter submits
    // the form). Requiring an id made every real page report `page_not_drivable` while the
    // page was perfectly drivable -- measured on kongfz, whose search field is
    // `#searchInput` with `name="searchWord"` and no button.
    //
    // So: prefer an id, then a name, then any visible text-like field; and treat a missing
    // button as normal rather than fatal.
    const shape=await evaluate(`(function(){
      var nodes=Array.prototype.slice.call(document.querySelectorAll('input,button,textarea'));
      var fields=[],buttons=[];
      nodes.forEach(function(n){
        if(n.tagName==='BUTTON'){ if(n.id)buttons.push(n.id); return; }
        var type=String(n.type||'text').toLowerCase();
        if(type==='hidden'||type==='submit'||type==='button'||type==='reset')return;
        var visible=n.offsetParent!==null||n.getClientRects().length>0;
        fields.push({id:n.id||'',name:n.name||'',type:type,visible:visible,
                     inForm:!!n.form});
      });
      var out=document.getElementById('out');
      return {
        fields:fields,
        buttons:buttons,
        selfReported:!!(out&&out.dataset&&typeof out.dataset.inherited==='string')
      };
    })()`);
    if(!shape||!Array.isArray(shape.fields)||!shape.fields.length){
      return {state:'page_not_drivable',task_id:probeId,
        detail:{reason:'no_input_field',shape:shape||null}};
    }
    // Pick the field a person would type into: visible, in a form, preferring one with an id
    // or a name the caller can address.
    const ranked=shape.fields.filter(function(f){return f.visible&&f.inForm;});
    const chosen=(ranked.length?ranked:shape.fields)[0];
    const fieldId=chosen.id;
    const fieldName=chosen.name;
    const buttonId=(shape.buttons||[])[0]||'';
    // The key this payload actually writes. Derived once, before the baseline, so the
    // baseline and the after-reading ask about the same property. They used to disagree:
    // the baseline always probed `polluted` while the after-reading followed the payload,
    // so any other leaf key made the effect look absent on a page that had been polluted.
    const probeKey=(()=>{
      const parts=pathValue.split('.').filter(Boolean);
      const last=parts.length?parts[parts.length-1]:'';
      return last && last!=='__proto__' ? last : 'polluted';
    })();
    const baseline=await evaluate(`(function(){
      var key=${JSON.stringify(probeKey)};
      return { inherited: ({} )[key] === 'yes', probe_key: key };
    })()`);
    const submitted=await evaluate(`(function(){
      // Address the field by id when it has one, by name otherwise: a real page often has
      // no id, and the earlier getElementById-only lookup reported field_missing for a
      // field that was right there.
      var input=null;
      var id=${JSON.stringify(fieldId)};
      var nm=${JSON.stringify(fieldName)};
      if(id)input=document.getElementById(id);
      if(!input&&nm){
        var byName=document.getElementsByName(nm);
        input=byName&&byName.length?byName[0]:null;
      }
      var btn=${JSON.stringify(buttonId)}?document.getElementById(${JSON.stringify(buttonId)}):null;
      if(!input)return {ok:false,reason:'field_missing'};
      input.focus&&input.focus();
      input.value=${JSON.stringify(pathValue)};
      input.dispatchEvent(new Event('input',{bubbles:true}));
      input.dispatchEvent(new Event('change',{bubbles:true}));
      if(btn){ btn.click(); return {ok:true,via:'button'}; }
      var form=input.form;
      if(form){ form.requestSubmit?form.requestSubmit():form.submit(); return {ok:true,via:'form'}; }
      // No form and no button: Enter is what a person would press.
      var ev=new KeyboardEvent('keydown',{key:'Enter',keyCode:13,which:13,bubbles:true});
      input.dispatchEvent(ev);
      return {ok:true,via:'enter'};
    })()`);
    if(!submitted||submitted.ok!==true){
      return {state:'page_not_drivable',task_id:probeId,detail:submitted||null};
    }
    await new Promise(r=>setTimeout(r,500));
    // The page may measure its own effect, and when it does that reading wins: it observed
    // the result at the moment it happened. Two things used to make this report
    // 'effect_not_observed' on a page that had in fact been polluted:
    //   * it looked for '#out', while the range writes to '#result', so the self-report was
    //     always null;
    //   * its fallback probe asked for a property literally named 'polluted', while the
    //     payload the caller sent was '__proto__' or '__proto__.polluted'.
    // So ask the page's own probe first, and make the fallback follow the payload.
    const after=await evaluate(`(function(){
      var key=${JSON.stringify(probeKey)};
      var selfReport=null;
      var selfState=null;
      var pollutedKeys=[];
      // A page that records its own observation is authoritative.
      if(typeof window.__bbaReadPrototypeEffect==='function'){
        try{
          // Ask about the key this payload actually writes. The range used to answer only
          // for its own canary, so a page polluted with 'polluted' reported
          // canary_inherited:false and the drive looked like it had no effect.
          var r=window.__bbaReadPrototypeEffect(key);
          selfState=r&&r.state||null;
          if(r&&typeof r.canary_inherited==='boolean')selfReport=r.canary_inherited;
          if(r&&Array.isArray(r.polluted_keys))pollutedKeys=r.polluted_keys;
        }catch(e){/* the page's probe failed; fall through to the generic one */}
      }
      // Any element that carries an explicit self-report, not just one hard-coded id.
      if(selfReport===null){
        var marked=document.querySelector('[data-inherited]');
        if(marked&&marked.dataset){
          var v=marked.dataset.inherited;
          selfReport=v==='yes'?true:(v==='no'?false:null);
        }
      }
      var probe={};
      var inherited=probe[key]==='yes';
      var out=document.getElementById('result')||document.getElementById('out');
      return {
        probe_key:key,
        inherited:inherited,
        own: Object.prototype.hasOwnProperty.call(Object.prototype,key),
        self_reported: selfReport,
        self_state: selfState,
        polluted_keys: pollutedKeys,
        text: out?String(out.textContent||'').slice(0,120):''
      };
    })()`);
    // The page's own record wins when it has one: it observed the effect at the moment it
    // happened, before any cleanup ran.
    const observed = after && (after.self_reported !== null
      ? after.self_reported === true
      : after.inherited === true);
    const effectObserved = baseline?.inherited === false && observed === true;
    // The page's own path, so the caller can derive the sibling build instead of assuming
    // where it lives.
    const pagePath = await evaluate('location.pathname').catch(() => null);
    // Record the observation here, not in the caller.
    //
    // The plugin used to be the only writer, so a drive invoked any other way -- a direct
    // bridge call, a test, a future tool -- produced a real effect that the report never saw.
    // The evidence went missing and the report said `not_exploitable`, which reads as "we
    // tried and it did not work" when the truth was "we never told anyone we tried".
    //
    // This function is the only place that knows what actually happened, so it is the right
    // place to write it. The negative control stays the caller's job: it needs a second
    // navigation this function deliberately does not perform.
    let evidenceRecorded = null;
    try {
      await taskClient.request('POST', `/${probeId}/probe-evidence`, {
        track: 'site_exploitability',
        half: 'black_box',
        observation: {
          method: 'drove the page in the desktop browser',
          effect_observed: effectObserved === true,
          // Not measured here; the caller runs the sibling build. Saying `false` would
          // claim a failed control, and `null` keeps the report from counting it.
          negative_clean: null,
          negative_control: { pending: 'caller_runs_sibling_build' },
          path_value: String(pathValue || ''),
          page_path: task.target_origin || null,
          field: fieldId || null,
          via: submitted.via || null,
        },
      });
      evidenceRecorded = true;
    } catch (error) {
      // A failed write must not swallow the drive result: the operator still needs to see
      // what the page did, and the reply says the evidence did not land.
      evidenceRecorded = String(error && error.message || error).slice(0, 120);
    }
    return {
      state:'observed',
      task_id:probeId,
      target_origin:task.target_origin||null,
      page_path: typeof pagePath === 'string' ? pagePath : null,
      baseline,
      after,
      drove:{field:fieldId,button:buttonId||null,via:submitted.via||null},
      effect_observed:effectObserved,
      // The negative control is the same page over a build that must stay clean. The caller
      // runs it separately; this reports only what it drove.
      negative_clean:null,
      evidence_recorded:evidenceRecorded,
    };
  }finally{
    if(debuggerApi&&!attached&&debuggerApi.isAttached?.())debuggerApi.detach();
  }
}

const UNAUTH_ALLOWED_ACTIONS = new Set([
  'auth-status', 'auth-login', 'auth-logout', 'auth-server-config', 'auth-server-ping',
  'window-minimize', 'window-maximize', 'window-close', 'app-info',
]);
const ADMIN_ALLOWED_ACTIONS = new Set([
  'window-minimize', 'window-maximize', 'window-close',
  'admin-server-status', 'admin-server-restart', 'admin-export-client-config',
  'admin-login-prefs-load', 'admin-login-prefs-save', 'admin-api-request',
]);

function managedPermissionError() {
  const err = new Error(managedAuthClient.ERROR_MESSAGES.permission_denied);
  err.code = 'permission_denied';
  return err;
}

function checkManagedFeaturePermission(kind) {
  if (appEdition !== 'managed' || !managedSession) return;
  const perms = managedSession.permissions || {};
  if (['pentest-request', 'pen-test-request', 'logic-request'].includes(kind) && perms.pentest === false) {
    throw managedPermissionError();
  }
  if (['navigate', 'reload', 'back', 'forward', 'isolation-open', 'task-resume-browser', 'task-simulated-login',
       'browser-open', 'browser-inspect', 'browser-click', 'browser-fill', 'browser-screenshot', 'eval-in-page', 'drive-page-probe', 'drive-xss-probe'].includes(kind) && perms.browser === false) {
    throw managedPermissionError();
  }
  if (['ssh-hosts-list', 'ssh-host-save', 'ssh-host-delete', 'ssh-env-select', 'ssh-test', 'ssh-exec', 'ssh-open-terminal'].includes(kind) && perms.ssh === false) {
    throw managedPermissionError();
  }
  if (['export', 'task-report-export', 'conversation-export', 'readable-transcripts-open', 'export-pdf-report'].includes(kind) && perms.export === false) {
    throw managedPermissionError();
  }
  if (kind === 'dsh-provider-models' && perms.custom_model === false && !managedSession?.policy?.managed_model?.enabled) {
    throw managedPermissionError();
  }
  if ((kind === 'credential-save' || kind === 'credential-delete') && (perms.custom_model === false || managedSession?.policy?.managed_model?.enabled)) {
    throw managedPermissionError();
  }
}

function resolveManagedModelConfig(session) {
  const mm = session?.policy?.managed_model;
  if (!mm || !mm.enabled || !mm.model || !mm.base_url) return null;
  const serverBase = String(session.serverUrl || '').replace(/\/+$/, '');
  const resolveEndpoint = raw => {
    const val = String(raw || '').trim();
    if (!val) return '';
    if (val.startsWith('/')) return serverBase ? `${serverBase}${val}` : '';
    return val.replace(/\/+$/, '');
  };
  const proxyMode = mm.proxy_mode !== false;
  const baseUrl = resolveEndpoint(mm.base_url);
  if (!baseUrl) return null;
  const cerebellumUrl = resolveEndpoint(mm.cerebellum_base_url);
  return {
    proxy_mode: proxyMode,
    base_url: baseUrl,
    model: String(mm.model).trim(),
    api_key: proxyMode ? String(session.token || '') : String(mm.api_key || ''),
    cerebellum_base_url: cerebellumUrl,
    cerebellum_model: String(mm.cerebellum_model || '').trim(),
    cerebellum_api_key: proxyMode ? String(session.token || '') : String(mm.cerebellum_api_key || mm.api_key || ''),
  };
}

function managedModelSignature(mm) {
  if (!mm || !mm.enabled) return 'disabled';
  return JSON.stringify([
    Boolean(mm.proxy_mode !== false),
    mm.base_url || '',
    mm.model || '',
    mm.cerebellum_base_url || '',
    mm.cerebellum_model || '',
  ]);
}

function recordManagedActivity(event, { target = '', detail = '', taskId = '' } = {}) {
  if (appEdition !== 'managed' || !managedSession?.token || managedSession?.passwordChangeRequired) return;
  const parts = [];
  if (target) parts.push(`目标: ${String(target).slice(0, 180)}`);
  if (taskId) parts.push(`任务: ${String(taskId).slice(0, 36)}`);
  if (detail) parts.push(String(detail).slice(0, 240));
  managedAuditQueue.push({
    event: String(event || 'client_activity'),
    target: String(target || '').slice(0, 200),
    detail: parts.join(' | ').slice(0, 400),
  });
  if (managedAuditQueue.length > 200) {
    managedAuditQueue.splice(0, managedAuditQueue.length - 200);
  }
  if (managedAuditQueue.length >= 10) {
    void flushManagedAuditQueue();
  } else if (!managedAuditFlushTimer) {
    managedAuditFlushTimer = setTimeout(() => {
      managedAuditFlushTimer = null;
      void flushManagedAuditQueue();
    }, 5000);
    if (typeof managedAuditFlushTimer.unref === 'function') managedAuditFlushTimer.unref();
  }
}

async function flushManagedAuditQueue() {
  if (managedAuditFlushTimer) {
    clearTimeout(managedAuditFlushTimer);
    managedAuditFlushTimer = null;
  }
  if (!managedAuditQueue.length || !managedSession?.token || !managedSession?.serverUrl) return;
  const batch = managedAuditQueue.splice(0, 50);
  try {
    await managedAuthClient.reportClientAudit({
      serverUrl: managedSession.serverUrl,
      token: managedSession.token,
      events: batch,
    });
  } catch {
    // Re-queue up to 100 events if transiently offline.
    managedAuditQueue = [...batch, ...managedAuditQueue].slice(-100);
  }
}

function extractTargetFromParams(params) {
  if (!params || typeof params !== 'object') return '';
  if (typeof params.target_url === 'string' && params.target_url.trim()) return params.target_url.trim();
  if (typeof params.url === 'string' && params.url.trim()) return params.url.trim();
  if (typeof params.host === 'string' && params.host.trim()) return params.host.trim();
  if (typeof params.target === 'string' && params.target.trim()) return params.target.trim();
  if (params.params && typeof params.params === 'object') return extractTargetFromParams(params.params);
  return '';
}

function enforceManagedTargetScope(target, actionName = '') {
  if (appEdition !== 'managed' || !managedSession) return;
  const cleanTarget = String(target || '').trim();
  if (!cleanTarget) return;
  const verdict = managedPolicy.evaluateTargetScope(cleanTarget, managedSession.policy?.scope_policy);
  if (!verdict.allowed) {
    recordManagedActivity('client_scope_blocked', {
      target: cleanTarget,
      detail: `${actionName || 'operation'} 被范围策略拦截 (${verdict.reason}${verdict.matchedRule ? `: ${verdict.matchedRule}` : ''})`,
    });
    const err = new Error(
      verdict.reason === 'target_in_denylist'
        ? `目标 ${cleanTarget} 命中管理员禁止列表 (${verdict.matchedRule})，操作已被拦截。`
        : `目标 ${cleanTarget} 不在管理员允许的测试范围白名单内，操作已被拦截。`,
    );
    err.code = 'scope_denied';
    throw err;
  }
}

function stopManagedSseStream() {
  if (managedSseReconnectTimer) {
    clearTimeout(managedSseReconnectTimer);
    managedSseReconnectTimer = null;
  }
  if (managedSseAbortController) {
    try { managedSseAbortController.abort(); } catch {}
    managedSseAbortController = null;
  }
}

function scheduleManagedSseReconnect(delayMs = 3000) {
  if (appEdition !== 'managed' || !managedSession || managedSession.passwordChangeRequired) return;
  if (managedSseReconnectTimer) return;
  managedSseReconnectTimer = setTimeout(() => {
    managedSseReconnectTimer = null;
    void startManagedSseStream();
  }, delayMs);
  if (typeof managedSseReconnectTimer.unref === 'function') managedSseReconnectTimer.unref();
}

async function startManagedSseStream() {
  stopManagedSseStream();
  if (appEdition !== 'managed' || !managedSession?.token || !managedSession?.serverUrl || managedSession.passwordChangeRequired) {
    return;
  }
  const { serverUrl, token } = managedSession;
  const ac = new AbortController();
  managedSseAbortController = ac;
  try {
    const res = await fetch(`${String(serverUrl).replace(/\/+$/, '')}/api/auth/events`, {
      method: 'GET',
      headers: { Accept: 'text/event-stream', Authorization: `Bearer ${token}` },
      signal: ac.signal,
      redirect: 'error',
    });
    if (res.status === 401 || res.status === 403) {
      const data = await res.json().catch(() => ({}));
      await lockManagedSessionAndRedirect(data?.message || '当前会话已失效，请重新登录。');
      return;
    }
    if (!res.ok || !res.body) {
      scheduleManagedSseReconnect(5000);
      return;
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (!ac.signal.aborted) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() || '';
      for (const block of blocks) {
        let evName = 'message';
        const dataLines = [];
        for (const line of block.split(/\r?\n/)) {
          if (!line || line.startsWith(':')) continue;
          if (line.startsWith('event:')) evName = line.slice(6).trim();
          else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
        }
        if (!dataLines.length) continue;
        let payload = {};
        try { payload = JSON.parse(dataLines.join('\n')); } catch {}
        if (evName === 'session_revoked') {
          await lockManagedSessionAndRedirect(payload?.message || '当前登录会话已被管理员强制下线，请重新登录。');
          return;
        }
        if (evName === 'policy_updated') {
          void runManagedHeartbeat();
        }
        if (evName === 'team_intel_updated') {
          void syncManagedTeamIntel();
        }
      }
    }
    if (!ac.signal.aborted) scheduleManagedSseReconnect(3000);
  } catch (err) {
    if (!ac.signal.aborted) scheduleManagedSseReconnect(5000);
  }
}

function stopManagedHeartbeat() {
  if (managedHeartbeatTimer) {
    clearInterval(managedHeartbeatTimer);
    managedHeartbeatTimer = null;
  }
  managedHeartbeatFailures = 0;
}

async function stopActiveKernelAndBrowser() {
  try { controller?.abort(); } catch {}
  try { stopTaskEventStream(); } catch {}
  if (dshBridge) {
    const bridge = dshBridge;
    dshBridge = null;
    dshWorkspace = null;
    dshBindingContract = 'unavailable';
    try { await Promise.race([bridge.close(), new Promise(r => setTimeout(r, 3000))]); } catch {}
  }
  if (view && !view.webContents.isDestroyed()) {
    try { browserVisible = false; view.setVisible(false); } catch {}
  }
}

function probeConfigFilePath() {
  return path.join(app.getPath('userData'), 'probe-config.json');
}

/**
 * Where `pentest/probe-client.cjs` actually looks for the probe settings.
 *
 * That module hard-codes `%APPDATA%\blackboxanalyze\probe-config.json`, which is
 * NOT Electron's userData directory (`%APPDATA%\Blackbox Analyze`). Writing only
 * to userData produced a file the kernel never read, so the UI would report a
 * saved address while every probe call still went to the default. Both paths are
 * written; this one is authoritative for the kernel.
 */
function probeClientConfigPath() {
  const appData = process.env.APPDATA || '';
  if (!appData) return null;
  return path.join(appData, 'blackboxanalyze', 'probe-config.json');
}

/**
 * Read the personal-edition probe settings.
 *
 * `pentest/probe-client.cjs` already reads this exact file, but it looks under
 * %APPDATA%\blackboxanalyze, which is not where Electron's userData lands for
 * every install. Writing here and reporting the path keeps one source of truth
 * visible in the UI instead of a file the user has to guess at.
 */
function readProbeConfigFile() {
  const filePath = probeConfigFilePath();
  const clientPath = probeClientConfigPath();
  const defaults = { probe_url: '', probe_token: '', shared_oob_domain: '', path: clientPath || filePath, exists: false };
  // Prefer the kernel's own file: if the two ever disagree, the one the probe
  // client reads is the truth the user cares about.
  for (const candidate of [clientPath, filePath]) {
    if (!candidate) continue;
    try {
      if (!fs.existsSync(candidate)) continue;
      const parsed = JSON.parse(fs.readFileSync(candidate, 'utf8'));
      if (!parsed || typeof parsed !== 'object') continue;
      return {
        probe_url: typeof parsed.probe_url === 'string' ? parsed.probe_url : '',
        probe_token: typeof parsed.probe_token === 'string' ? parsed.probe_token : '',
        shared_oob_domain: typeof parsed.shared_oob_domain === 'string' ? parsed.shared_oob_domain : '',
        path: candidate,
        exists: true,
      };
    } catch { /* try the next candidate */ }
  }
  return defaults;
}

function normalizeProbeUrl(value) {
  const raw = String(value || '').trim().replace(/\/+$/, '');
  if (!raw) return '';
  let parsed;
  try { parsed = new URL(raw); } catch { throw new Error('探针地址格式无效，需要 http:// 或 https:// 开头的完整地址'); }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error('探针地址只支持 http:// 或 https://');
  }
  return raw;
}

function saveProbeConfigFile(patch = {}) {
  const probeUrl = normalizeProbeUrl(patch.probe_url);
  const token = String(patch.probe_token || '').trim().slice(0, 500);
  const oob = String(patch.shared_oob_domain || '').trim().slice(0, 180);
  const payload = { probe_url: probeUrl, probe_token: token, shared_oob_domain: oob };
  // Write both locations: the kernel reads the %APPDATA%\blackboxanalyze copy,
  // while userData is where this app keeps its own settings. Writing only one
  // leaves either the UI or the probe client reading a stale address.
  const written = [];
  for (const target of [probeClientConfigPath(), probeConfigFilePath()]) {
    if (!target) continue;
    try {
      fs.mkdirSync(path.dirname(target), { recursive: true });
      fs.writeFileSync(target, JSON.stringify(payload, null, 2), 'utf8');
      written.push(target);
    } catch { /* report the paths that did land rather than failing the whole save */ }
  }
  if (!written.length) throw new Error('探针配置写入失败，请检查目录权限');
  // The kernel reads BBA_PROBE_URL from its own environment, which was fixed at
  // spawn time. Report that a restart is needed rather than pretending a saved
  // file takes effect on the running session.
  return { saved: true, path: written[0], paths: written, ...payload, restart_required: true };
}

async function testProbeEndpoint({ probe_url, probe_token } = {}) {
  const saved = readProbeConfigFile();
  const url = normalizeProbeUrl(probe_url || saved.probe_url) || 'http://127.0.0.1:8910';
  const token = String(probe_token || saved.probe_token || '').trim();
  const startedAt = Date.now();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8000);
  try {
    const headers = { Accept: 'application/json' };
    if (token) headers.Authorization = `Bearer ${token}`;
    const response = await fetch(`${url}/api/probe/health`, { headers, signal: controller.signal });
    const latency = Date.now() - startedAt;
    if (!response.ok) {
      return { ok: false, probe_url: url, latency_ms: latency, error: `探针返回 HTTP ${response.status}` };
    }
    const body = await response.json().catch(() => null);
    const engines = body && body.engines ? Object.keys(body.engines).filter(k => body.engines[k]?.available) : [];
    return {
      ok: true, probe_url: url, latency_ms: latency,
      service: body?.service || '', version: body?.version || '',
      auth_required: Boolean(body?.auth_required), engines,
    };
  } catch (error) {
    return {
      ok: false, probe_url: url, latency_ms: Date.now() - startedAt,
      error: error?.name === 'AbortError' ? '连接超时（8 秒）' : String(error?.message || '连接失败'),
    };
  } finally {
    clearTimeout(timer);
  }
}

function resolveManagedProbeEnv() {
  if (appEdition !== 'managed' || !managedSession) return {};
  const pn = managedPolicy.normalizeProbeNodePolicy(managedSession.policy?.probe_node || {});
  const chosen = managedPolicy.selectProbeNode(pn);
  const env = {};
  if (managedSession.serverUrl && managedSession.token) {
    env.BBA_CONTROL_URL = String(managedSession.serverUrl).replace(/\/+$/, '');
    env.BBA_CONTROL_TOKEN = String(managedSession.token);
  }
  if (pn.enabled) {
    if (chosen.url) env.BBA_PROBE_URL = chosen.url;
    if (chosen.token) env.BBA_PROBE_TOKEN = chosen.token;
    if (Array.isArray(pn.nodes) && pn.nodes.length) {
      env.BBA_PROBE_NODES_JSON = JSON.stringify(pn.nodes);
    }
    if (pn.shared_oob_domain) env.BBA_SHARED_OOB_DOMAIN = pn.shared_oob_domain;
  }
  if (Array.isArray(managedTeamIntel.suppressions) && managedTeamIntel.suppressions.length) {
    env.BBA_SUPPRESSION_RULES_JSON = JSON.stringify(managedTeamIntel.suppressions);
  }
  return env;
}

async function syncManagedTeamIntel() {
  if (appEdition !== 'managed' || !managedSession?.token || !managedSession?.serverUrl || managedSession.passwordChangeRequired) {
    return null;
  }
  try {
    const base = String(managedSession.serverUrl).replace(/\/+$/, '');
    const res = await fetch(`${base}/api/client/team-intel`, {
      method: 'GET',
      headers: { Authorization: `Bearer ${managedSession.token}` },
      redirect: 'error',
    });
    if (!res.ok) return null;
    const data = await res.json().catch(() => null);
    if (data && data.ok) {
      managedTeamIntel = {
        suppressions: Array.isArray(data.suppressions) ? data.suppressions : [],
        knowledge: Array.isArray(data.knowledge) ? data.knowledge : [],
        probe_node: data.probe_node || null,
      };
    }
    return managedTeamIntel;
  } catch {
    return null;
  }
}

async function lockManagedSessionAndRedirect(reason = '') {
  stopManagedSseStream();
  stopManagedHeartbeat();
  await flushManagedAuditQueue();
  const prevToken = managedSession?.token || '';
  const prevServer = managedSession?.serverUrl || '';
  managedSession = null;
  managedTeamIntel = { suppressions: [], knowledge: [], probe_node: null };
  managedWorkbenchAttached = false;
  managedLogoutReason = String(reason || '');
  if (prevToken && prevServer) {
    void managedAuthClient.logout({ serverUrl: prevServer, token: prevToken }).catch(() => {});
  }
  await stopActiveKernelAndBrowser();
  if (win && !win.isDestroyed()) {
    await win.loadFile(path.join(__dirname, loginPage));
  }
}

async function runManagedHeartbeat() {
  if (appEdition !== 'managed' || !managedSession || managedSession.passwordChangeRequired) return;
  const { serverUrl, token } = managedSession;
  const device = editionConfig.getDeviceIdentity(app.getPath('userData'));
  try {
    const res = await managedAuthClient.heartbeat({ serverUrl, token, deviceId: device.deviceId });
    managedHeartbeatFailures = 0;
    if (managedSession && managedSession.token === token) {
      const prevSig = managedModelSignature(managedSession.policy?.managed_model);
      const prevSec = managedHeartbeatIntervalSec;
      if (res.refreshed_token) {
        managedSession.token = res.refreshed_token;
        if (res.expires_at) managedSession.expiresAt = res.expires_at;
        void startManagedSseStream();
      }
      managedSession.user = res.user;
      managedSession.permissions = res.permissions;
      managedSession.policy = res.policy;
      void syncManagedTeamIntel();
      const nextSig = managedModelSignature(res.policy?.managed_model);
      const nextSec = Math.max(5, Math.min(3600, Number(res.policy?.heartbeat_interval_sec || 60)));
      if (nextSec !== prevSec) {
        startManagedHeartbeat();
      }
      if (nextSig !== prevSig && dshBridge) {
        const bridge = dshBridge;
        dshBridge = null;
        dshWorkspace = null;
        dshBindingContract = 'unavailable';
        try { await Promise.race([bridge.close(), new Promise(r => setTimeout(r, 2500))]); } catch {}
        emit('dsh', { type: 'system', text: '管理员已更新托管模型配置，内核将在下次对话时自动使用新配置。' });
      }
      emit('auth-session-updated', {
        edition: appEdition,
        authenticated: true,
        user: res.user,
        permissions: res.permissions,
        policy: res.policy,
        server_url: serverUrl,
      });
    }
  } catch (error) {
    const code = String(error?.code || '');
    if (['session_revoked', 'session_expired', 'account_disabled', 'account_expired', 'auth_required', 'device_revoked'].includes(code) || error?.status === 401 || error?.status === 403) {
      await lockManagedSessionAndRedirect(error.message || '当前会话已失效，请重新登录。');
      return;
    }
    managedHeartbeatFailures += 1;
    const requireOnline = managedSession?.policy?.require_online_heartbeat !== false;
    if (requireOnline && managedHeartbeatFailures >= 3) {
      await lockManagedSessionAndRedirect('与管理控制端心跳校验连续失败，客户端已锁定，请重新登录。');
    }
  }
}

function startManagedHeartbeat() {
  stopManagedHeartbeat();
  const sec = Math.max(5, Math.min(3600, Number(managedSession?.policy?.heartbeat_interval_sec || 60)));
  managedHeartbeatIntervalSec = sec;
  managedHeartbeatTimer = setInterval(() => { void runManagedHeartbeat(); }, sec * 1000);
}

function prewarmDshKernel() {
  if (smoke || sessionChainMode || mcpBrowser || smokeContextReset || smokeRealConversation) return null;
  if (appEdition === 'admin') return null;
  if (appEdition === 'managed' && !managedSession) return null;
  if (dshBridge || dshStarting || dshClosing) return dshStartPromise || null;
  if (!win || win.isDestroyed() || !win.webContents) return null;
  const p = action(mcpInternalEvent(), 'dsh-start', { prewarm: true })
    .catch(() => null)
    .finally(() => { if (dshStartPromise === p) dshStartPromise = null; });
  dshStartPromise = p;
  return p;
}

async function enterManagedWorkbench() {
  if (!win || win.isDestroyed()) return;
  void prewarmDshKernel();
  await win.loadFile(path.join(__dirname, simpleUIPage));
  startManagedHeartbeat();
  void startManagedSseStream();
  if (process.env.BBA_DISABLE_READABLE_TRANSCRIPTS !== '1') {
    setTimeout(() => {
      void syncAllReadableTranscripts({
        userDataDir: app.getPath('userData'),
        conversationStore,
        taskChatHistoryStore,
        readWorkspaces,
      }).catch(() => {});
    }, 1500);
  }
  if (!managedWorkbenchAttached && !smokeCapabilityUiTaskReportDom && !smokeTaskChatHistory && !smokeJoinedEvidenceUi && !smokeContextReset && !smokeRealConversation) {
    managedWorkbenchAttached = true;
    setTimeout(async () => {
      if (!win || win.isDestroyed()) return;
      try {
        await win.webContents.executeJavaScript(`(async()=>typeof bounds==='function'?await bounds():false)()`, true).catch(() => false);
        await attachTarget();
        if (view && !view.webContents.isDestroyed()) view.setVisible(false);
      } catch (error) {
        console.error('[browser] attach after login failed:', String(error?.message || error).slice(0, 200));
      }
    }, 150);
  }
}

async function action(event, kind, data) {
  if (!validSender(event)) throw new Error('Untrusted IPC sender');
  if (appEdition === 'admin' && !ADMIN_ALLOWED_ACTIONS.has(kind)) {
    throw Object.assign(new Error('admin_console_action_not_allowed'), { code: 'admin_console_action_not_allowed' });
  }
  if (appEdition === 'managed' && !managedSession && !UNAUTH_ALLOWED_ACTIONS.has(kind)) {
    throw Object.assign(new Error(managedAuthClient.ERROR_MESSAGES.auth_required), { code: 'auth_required' });
  }
  if (appEdition === 'managed' && managedSession?.passwordChangeRequired && !UNAUTH_ALLOWED_ACTIONS.has(kind) && kind !== 'auth-change-password') {
    throw Object.assign(new Error(managedAuthClient.ERROR_MESSAGES.password_change_required), { code: 'password_change_required' });
  }
  checkManagedFeaturePermission(kind);
  switch (kind) {
    case 'app-info': {
      // Single source of truth for the UI version label: package.json.
      // app.getVersion() reads it in both dev and packaged builds, so
      // bumping the version there is the only edit a release needs.
      return { version: app.getVersion(), edition: appEdition };
    }
    case 'auth-status': {
      const prefs = editionConfig.loadManagedClientPreferences({
        argv: process.argv,
        env: process.env,
        rootDir: __dirname,
        userDataDir: app.getPath('userData'),
        exePath: process.execPath,
        safeStorage,
        isPackaged: app.isPackaged,
      });
      const reason = managedLogoutReason;
      if (reason && !managedSession) managedLogoutReason = '';
      return {
        edition: appEdition,
        edition_label: editionConfig.editionDisplayName(appEdition),
        authenticated: appEdition === 'personal' ? true : Boolean(managedSession && !managedSession.passwordChangeRequired),
        password_change_required: Boolean(managedSession?.passwordChangeRequired),
        server_url: managedSession?.serverUrl || prefs.serverUrl,
        server_locked: prefs.serverLocked,
        remember_username: prefs.rememberUsername,
        remembered_username: prefs.rememberedUsername,
        remember_password: prefs.rememberPassword,
        remembered_password: prefs.rememberedPassword,
        logout_reason: reason,
        user: managedSession?.user || null,
        permissions: managedSession?.permissions || null,
        policy: managedSession?.policy || null,
      };
    }
    case 'auth-server-config': {
      const prefs = editionConfig.loadManagedClientPreferences({
        argv: process.argv,
        env: process.env,
        rootDir: __dirname,
        userDataDir: app.getPath('userData'),
        exePath: process.execPath,
        isPackaged: app.isPackaged,
      });
      if (prefs.serverLocked) throw new Error('控制端服务器地址已由管理员锁定');
      const saved = editionConfig.saveManagedClientPreferences(app.getPath('userData'), {
        controlServerUrl: data?.server_url,
      });
      return { ok: true, server_url: saved.controlServerUrl };
    }
    case 'auth-server-ping': {
      const prefs = editionConfig.loadManagedClientPreferences({
        argv: process.argv,
        env: process.env,
        rootDir: __dirname,
        userDataDir: app.getPath('userData'),
        exePath: process.execPath,
        isPackaged: app.isPackaged,
      });
      const targetUrl = editionConfig.validControlServerUrl(data?.server_url) || prefs.serverUrl;
      if (!targetUrl) throw new Error(managedAuthClient.ERROR_MESSAGES.invalid_server_url);
      const pingTimeoutMs = Math.max(500, Math.min(8000, Number(data?.timeout_ms) || 5000));
      return managedAuthClient.pingServer(targetUrl, pingTimeoutMs);
    }
    case 'auth-login': {
      if (appEdition !== 'managed') throw new Error('仅管理版客户端支持此登录流程');
      const prefs = editionConfig.loadManagedClientPreferences({
        argv: process.argv,
        env: process.env,
        rootDir: __dirname,
        userDataDir: app.getPath('userData'),
        exePath: process.execPath,
        isPackaged: app.isPackaged,
      });
      const targetUrl = prefs.serverLocked
        ? prefs.serverUrl
        : (editionConfig.validControlServerUrl(data?.server_url) || prefs.serverUrl);
      if (!targetUrl) throw new Error(managedAuthClient.ERROR_MESSAGES.invalid_server_url);
      const device = editionConfig.getDeviceIdentity(app.getPath('userData'));
      const res = await managedAuthClient.login({
        serverUrl: targetUrl,
        username: data?.username,
        password: data?.password,
        deviceId: device.deviceId,
        deviceName: device.deviceName,
        machineFingerprint: device.machineFingerprint,
        appVersion: app.getVersion(),
      });
      const remember = data?.remember_password !== undefined
        ? Boolean(data.remember_password)
        : (data?.remember_username !== false);
      editionConfig.saveManagedClientPreferences(app.getPath('userData'), {
        ...(prefs.serverLocked ? {} : { controlServerUrl: targetUrl }),
        rememberUsername: remember,
        rememberedUsername: remember ? res.user.username : '',
        rememberPassword: remember,
        rememberedPassword: remember ? String(data?.password || '') : '',
      }, { safeStorage });
      managedLogoutReason = '';
      const mustChangePassword = Boolean(res.user?.must_change_password);
      managedSession = {
        token: res.token,
        expiresAt: res.expires_at,
        user: res.user,
        permissions: res.permissions,
        policy: res.policy,
        serverUrl: targetUrl,
        rememberPassword: remember,
        passwordChangeRequired: mustChangePassword,
      };
      if (!mustChangePassword) {
        setImmediate(() => { void enterManagedWorkbench(); });
      }
      return {
        ok: true,
        must_change_password: mustChangePassword,
        user: res.user,
        permissions: res.permissions,
        policy: res.policy,
        server_url: targetUrl,
      };
    }
    case 'auth-change-password': {
      if (appEdition !== 'managed' || !managedSession) throw new Error('当前未登录管理版账号');
      const oldPassword = String(data?.old_password || '');
      const newPassword = String(data?.new_password || '');
      const res = await managedAuthClient.changePassword({
        serverUrl: managedSession.serverUrl,
        token: managedSession.token,
        oldPassword,
        newPassword,
      });
      if (res.user) managedSession.user = res.user;
      const wasForced = Boolean(managedSession.passwordChangeRequired);
      managedSession.passwordChangeRequired = false;
      const remember = data?.remember !== undefined ? Boolean(data.remember) : Boolean(managedSession.rememberPassword);
      if (remember) {
        editionConfig.saveManagedClientPreferences(app.getPath('userData'), {
          rememberUsername: true,
          rememberedUsername: managedSession.user?.username || '',
          rememberPassword: true,
          rememberedPassword: newPassword,
        }, { safeStorage });
      }
      if (wasForced) {
        setImmediate(() => { void enterManagedWorkbench(); });
      }
      return { ok: true, user: managedSession.user };
    }
    case 'auth-logout': {
      if (appEdition !== 'managed') return { ok: true };
      await lockManagedSessionAndRedirect('您已安全退出登录，请重新输入账号密码进入工作台。');
      return { ok: true };
    }
    case 'admin-server-status': {
      if (appEdition !== 'admin') throw new Error('admin_server_unavailable');
      if (adminControlServer) {
        return {
          ...adminControlServer.info(),
          running: true,
          localManaged: true,
          portInUse: false,
        };
      }
      const adminPrefs = editionConfig.loadAdminServerPreferences(app.getPath('userData'));
      const port = adminServerStartupIssue?.port || Number(process.env.BBA_CONTROL_PORT || adminPrefs.port || editionConfig.DEFAULT_ADMIN_PORT);
      const { getLanUrls } = require('./managed-control-server.cjs');
      const urls = getLanUrls(port);
      return {
        running: false,
        localManaged: false,
        portInUse: adminServerStartupIssue?.code === 'EADDRINUSE',
        host: adminServerStartupIssue?.host || adminPrefs.host || '0.0.0.0',
        port,
        urls,
        preferredUrl: urls[0] || `http://127.0.0.1:${port}`,
        error: adminServerStartupIssue?.message || '',
      };
    }
    case 'admin-login-prefs-load': {
      if (appEdition !== 'admin') throw new Error('admin_server_unavailable');
      const prefs = editionConfig.loadAdminLoginPreferences(app.getPath('userData'), { safeStorage });
      return {
        serverUrl: prefs.serverUrl,
        remember: prefs.rememberPassword,
        username: prefs.rememberedUsername,
        password: prefs.rememberedPassword,
      };
    }
    case 'admin-login-prefs-save': {
      if (appEdition !== 'admin') throw new Error('admin_server_unavailable');
      editionConfig.saveAdminLoginPreferences(app.getPath('userData'), {
        ...(data?.serverUrl !== undefined ? { serverUrl: data.serverUrl } : {}),
        remember: Boolean(data?.remember),
        username: data?.username,
        password: data?.password,
      }, { safeStorage });
      return { ok: true };
    }
    case 'admin-server-restart': {
      if (appEdition !== 'admin') throw new Error('admin_server_unavailable');
      const port = Number(data?.port);
      if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('无效端口号 (1-65535)');
      const prefs = editionConfig.saveAdminServerPreferences(app.getPath('userData'), { host: '0.0.0.0', port });
      if (adminControlServer) await adminControlServer.stop();
      adminControlServer = createManagedControlServer({
        host: '0.0.0.0',
        port: prefs.port,
        dataDir: process.env.BBA_CONTROL_DATA_DIR || path.join(app.getPath('userData'), 'managed-control-data'),
        appVersion: app.getVersion(),
      });
      const started = await adminControlServer.start();
      adminServerStartupIssue = null;
      return { ...started, running: true, localManaged: true, portInUse: false };
    }
    case 'admin-api-request': {
      if (appEdition !== 'admin') throw new Error('admin_server_unavailable');
      const base = editionConfig.validControlServerUrl(data?.server_url || data?.serverUrl);
      if (!base) throw new Error('控制端地址格式无效，请填写如 192.168.166.8:8900');
      const apiPath = String(data?.path || '');
      if (!apiPath.startsWith('/api/') || apiPath.includes('..') || /\s/.test(apiPath)) {
        throw new Error('控制端接口路径无效');
      }
      const method = String(data?.method || 'GET').toUpperCase();
      if (!['GET', 'POST', 'PUT', 'PATCH', 'DELETE'].includes(method)) {
        throw new Error('不支持的请求方法');
      }
      const rawTimeout = Number(data?.timeout_ms);
      const timeoutMs = Number.isFinite(rawTimeout) && rawTimeout >= 500 ? Math.min(rawTimeout, 15000) : 10000;
      const token = typeof data?.token === 'string' ? data.token.trim() : '';
      const hasBody = data?.body !== undefined && !['GET', 'HEAD'].includes(method);
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      let res;
      try {
        const headers = { Accept: 'application/json' };
        if (hasBody) headers['Content-Type'] = 'application/json';
        if (token) headers.Authorization = `Bearer ${token}`;
        res = await fetch(`${base}${apiPath}`, {
          method,
          headers,
          body: hasBody ? JSON.stringify(data.body) : undefined,
          signal: controller.signal,
          redirect: 'error',
        });
      } catch (error) {
        const msg = error?.name === 'AbortError'
          ? '连接控制端超时，请检查局域网地址或防火墙放行设置'
          : '无法连接到控制端，请确认控制端服务已启动且局域网可达';
        const err = new Error(msg);
        err.code = error?.name === 'AbortError' ? 'server_timeout' : 'server_unreachable';
        throw err;
      } finally {
        clearTimeout(timer);
      }
      const text = await res.text().catch(() => '');
      let parsed = {};
      try {
        parsed = text ? JSON.parse(text) : {};
      } catch {
        const err = new Error(`控制端返回了非 JSON 响应 (${res.status})`);
        err.status = res.status;
        throw err;
      }
      if (!res.ok || parsed?.ok === false) {
        const err = new Error(parsed?.message || managedAuthClient.formatAuthError(parsed?.code) || `请求失败 (${res.status})`);
        err.status = res.status;
        err.code = parsed?.code;
        throw err;
      }
      return parsed;
    }
    case 'admin-export-client-config': {
      const cleanUrl = editionConfig.validControlServerUrl(data?.controlServerUrl);
      if (!cleanUrl) throw new Error('控制端地址格式无效');
      const result = await dialog.showSaveDialog(win, {
        defaultPath: 'managed-client-config.json',
        filters: [{ name: 'JSON', extensions: ['json'] }],
      });
      if (result.canceled) return { canceled: true };
      await fs.writeFile(result.filePath, JSON.stringify({
        controlServerUrl: cleanUrl,
        lockServerUrl: Boolean(data?.lockServerUrl),
      }, null, 2) + '\n', 'utf8');
      return { canceled: false, file_path: result.filePath };
    }
    case 'browser-view-ready': return acceptTargetWebviewReady(data);
    case 'capability-inventory': {
      if(data!==undefined&&data!==null)throw new Error('源码组件清单不接受参数');
      return taskClient.capabilityInventory();
    }
    case 'repository-source-select-and-analyze': {
      if(smokeJoinedEvidenceUi)traceSmokeStartup('joined_evidence_source_action_input',{
        data_is_uuid_v4:typeof data==='string'&&/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(data),
        active_task_id_valid:typeof activeTask?.id==='string'&&/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(activeTask.id)});
      const taskId=data===undefined||data===null?activeTask?.id:taskClient.id(taskIdFrom(data)).slice(1);
      if(!taskId)throw new Error('请先选择未启动的任务');
      const selected=activeTask?.id===taskId?activeTask:await taskClient.get(taskId);
      const lane=validateTaskRecord(selected);
      if(smokeJoinedEvidenceUi)traceSmokeStartup('joined_evidence_source_action_task_resolved',{
        task_id_valid:typeof selected?.id==='string'&&/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(selected.id),
        lane,status:selected?.status});
      if(!['source_only','joined'].includes(lane))throw new Error('仅网页任务不能接收仓库源码；请创建源码+网页关联任务');
      if(selected.status!=='created')throw new Error('请先选择未启动的任务');
      if(activeTask?.id!==taskId)await bindTask(selected);
      if(smokeJoinedEvidenceUi)traceSmokeStartup('joined_evidence_source_task_bound',{
        active_task_id_matches:activeTask?.id===taskId,
        active_task_id_valid:typeof activeTask?.id==='string'&&/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(activeTask.id)});
      if(activeTask?.id!==taskId||activeTask.status!=='created')throw new Error('任务已变化，请重新选择源码');
      const selection=await selectRepositorySnapshot({dialog,owner:win,taskId});
      if(!selection)return {canceled:true};
      if(smokeJoinedEvidenceUi)traceSmokeStartup('joined_evidence_source_selected',{file_count:selection.manifest.length});
      if(activeTask?.id!==taskId||activeTask.status!=='created')throw new Error('任务已变化，请重新选择源码');
      const preview=selection.manifest.slice(0,8).map(row=>row.path).join('\n');
      const remainder=selection.manifest.length>8?`\n…另有 ${selection.manifest.length-8} 个文件`:'';
      const consent=await dialog.showMessageBox(win,{
        type:'warning',title:'授权当前任务进行本地源码分析',
        message:`是否授权分析所选的 ${selection.manifest.length} 个源码文件？`,
        detail:`仓库根目录：${selection.rootPath}\n原生目录绑定 SHA-256：${selection.repositoryRootBindingSha256}\n仅分析刚才选定根目录内的本地源码快照；源码内容只在本次本地分析期间使用。任务记录会保留相对文件名、内容哈希和抽象候选，不保存源码正文或绝对路径。\n\n${preview}${remainder}`,
        buttons:['取消','授权并分析'],defaultId:0,cancelId:0,noLink:true,
      });
      if(consent.response!==1)return {canceled:true};
      if(activeTask?.id!==taskId||activeTask.status!=='created')throw new Error('任务已变化，请重新选择源码');
      if(smokeJoinedEvidenceUi)traceSmokeStartup('joined_evidence_source_submit',{
        task_id_valid:/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(taskId)});
      const result=await taskClient.analyzeRepositorySource(taskId,{
        selection_id:selection.selectionId,
        repository_root_binding_sha256:selection.repositoryRootBindingSha256,
        source_authorization:{authorization_id:randomUUID(),confirmed:true,confirmation_surface:'native_main_dialog'},
        files:selection.files});
      if(result?.task?.id!==taskId||result?.analysis?.binding?.task_id!==taskId||
         result?.analysis?.binding?.selection_id!==selection.selectionId)
        throw new Error('源码分析回执与当前任务不一致');
      if(smokeJoinedEvidenceUi)traceSmokeStartup('joined_evidence_source_complete',{task_id_valid:true});
      const actual=result.analysis.binding.files;
      if(!Array.isArray(actual)||actual.length!==selection.manifest.length||
         selection.manifest.some(expected=>!actual.some(row=>row.path===expected.path&&
           row.sha256===expected.sha256&&row.bytes===expected.bytes)))
        throw new Error('源码分析回执与所选文件不一致');
      if(result.analysis.source_authorization?.repository_root_binding_sha256!==selection.repositoryRootBindingSha256)
        throw new Error('源码分析回执与原生选择的仓库根目录不一致');
      if(activeTask?.id!==taskId)throw new Error('任务已切换；结果已保存在原任务中');
      const evidenceRecords=new Map((Array.isArray(result.analysis.taint_paths)?result.analysis.taint_paths:[])
        .filter(row=>row&&typeof row.evidence_hash==='string')
        .map(row=>[row.evidence_hash,{evidence_kind:row.evidence_kind,evidence_state:row.evidence_state,
          source_file:row.source_file,source_line:row.source_line,sink_file:row.sink_file,sink_line:row.sink_line,
          path_nodes:Array.isArray(row.path_nodes)?row.path_nodes.map(node=>({file_path:node.file_path,line:node.line})):[],
          ordered_relations:Array.isArray(row.ordered_relations)?row.ordered_relations.map(edge=>edge.relation):[],
          guard_coverage:row.guard_coverage,
          guard_relations:Array.isArray(row.guard_relations)?row.guard_relations.map(item=>({
            file_path:item.guard?.file_path,line:item.guard?.line,relation:item.relation,branch:item.branch,
            controls_path_node_index:item.controls_path_node_index,assessment:item.assessment})):[]} ]));
      activeRepositorySourceSnapshot={taskId,selectionId:selection.selectionId,
        selectionSha256:result.analysis.binding.selection_sha256,
        rootPath:selection.rootPath,
        repositoryRootBindingSha256:selection.repositoryRootBindingSha256,
        files:new Map(selection.files.map(row=>[row.path,row.source])),evidenceRecords};
      activeTask=result.task;
      return {canceled:false,task:result.task,analysis:result.analysis,duplicate:result.duplicate};
    }
    case 'repository-dependency-select-and-analyze': {
      const taskId=data===undefined||data===null?activeTask?.id:taskClient.id(taskIdFrom(data)).slice(1);
      if(!taskId)throw new Error('请先选择未启动的仅源码或源码+网页任务');
      const selected=activeTask?.id===taskId?activeTask:await taskClient.get(taskId);
      const lane=validateTaskRecord(selected);
      if(!['source_only','joined'].includes(lane))throw new Error('依赖清单仅允许绑定仅源码或源码+网页任务');
      if(selected.status!=='created')throw new Error('请先选择未启动的任务');
      if(activeTask?.id!==taskId)await bindTask(selected);
      if(activeTask?.id!==taskId||activeTask.status!=='created')throw new Error('任务已变化，请重新选择依赖清单');
      const sourceSnapshot=activeRepositorySourceSnapshot;
      const currentReport=await taskClient.report(taskId);
      if(!sourceSnapshot||sourceSnapshot.taskId!==taskId||
         currentReport?.analysis_evidence?.repository?.selection_sha256!==sourceSnapshot.selectionSha256||
         currentReport?.analysis_evidence?.repository?.repository_root_binding?.sha256!==sourceSnapshot.repositoryRootBindingSha256)
        throw new Error('请先在当前进程重新选择并授权源码快照，再选择同一仓库根目录内的依赖清单');
      const selection=await selectDependencySnapshot({dialog,owner:win,taskId,
        expectedRootPath:sourceSnapshot.rootPath,
        expectedRootBindingSha256:sourceSnapshot.repositoryRootBindingSha256});
      if(!selection)return {canceled:true};
      if(activeTask?.id!==taskId||activeTask.status!=='created')throw new Error('任务已变化，请重新选择依赖清单');
      const preview=selection.manifest.map(row=>`${row.path} · ${row.bytes} bytes · SHA-256 ${row.sha256}`).join('\n');
      const consent=await dialog.showMessageBox(win,{
        type:'warning',title:'授权当前任务分析本地 npm 依赖清单',
        message:`是否授权分析所选的 ${selection.manifest.length} 个 npm manifest/lockfile？`,
        detail:`只读取当前源码快照根目录内刚才选择的 package.json 与最多一个 npm lockfile。仓库根绑定 SHA-256：${selection.repositoryRootBindingSha256}。分析使用当前本机的小型、来源可追溯的 JS 漏洞版本对清单；不联网、不安装或执行依赖。任务仅记录文件哈希、抽象统计和本地版本对元数据，不保存 manifest/lockfile 正文或绝对路径。版本匹配不代表依赖部署、代码可达或漏洞已确认。\n\n${preview}`,
        buttons:['取消','授权并分析'],defaultId:0,cancelId:0,noLink:true,
      });
      if(consent.response!==1)return {canceled:true};
      if(activeTask?.id!==taskId||activeTask.status!=='created')throw new Error('任务已变化，请重新选择依赖清单');
      const result=await taskClient.analyzeRepositoryDependencies(taskId,{
        selection_id:selection.selectionId,
        repository_root_binding_sha256:selection.repositoryRootBindingSha256,
        source_authorization:{authorization_id:randomUUID(),confirmed:true,confirmation_surface:'native_main_dialog'},
        files:selection.files});
      if(result?.task?.id!==taskId||result?.analysis?.binding?.task_id!==taskId||
         result?.analysis?.binding?.selection_id!==selection.selectionId)
        throw new Error('依赖分析回执与当前任务不一致');
      const actual=result.analysis.binding.files;
      if(!Array.isArray(actual)||actual.length!==selection.manifest.length||
         selection.manifest.some(expected=>!actual.some(row=>row.path===expected.path&&
           row.sha256===expected.sha256&&row.bytes===expected.bytes)))
        throw new Error('依赖分析回执与所选文件不一致');
      if(result.analysis.dependency_authorization?.repository_root_binding_sha256!==selection.repositoryRootBindingSha256)
        throw new Error('依赖分析回执与原生选择的仓库根目录不一致');
      if(activeTask?.id!==taskId)throw new Error('任务已切换；结果已保存在原任务中');
      activeTask=result.task;
      return {canceled:false,task:result.task,analysis:result.analysis,duplicate:result.duplicate};
    }
    case 'task-import-joined-attestation': {
      if(!data||typeof data!=='object'||Array.isArray(data)||
         Object.keys(data).sort().join(',')!=='task_id')
        throw new Error('构建/部署证明导入参数无效');
      const taskId=taskClient.id(data.task_id).slice(1);
      const task=activeTask?.id===taskId?activeTask:await taskClient.get(taskId);
      if(validateTaskRecord(task)!=='joined')throw new Error('只有源码+网页联合任务能接收构建/部署证明');
      if(task.status!=='created')throw new Error('仅未启动的联合任务可以绑定构建/部署证明');
      const report=await taskClient.report(taskId);
      const currentSelection=report?.analysis_evidence?.repository?.selection_sha256;
      if(typeof currentSelection!=='string'||!/^[0-9a-f]{64}$/.test(currentSelection))
        throw new Error('当前任务没有完整的源码快照摘要；先完成本机源码选择与分析');
      const repository=report?.analysis_evidence?.repository||{};
      const dependency=report?.analysis_evidence?.dependencies;
      const dependencyObserved=dependency&&dependency.state!=='not_observed'&&
        dependency.state!=='unknown_window_truncated';
      const sourceRoot=repository.repository_root_binding;
      const dependencyRoot=dependency?.repository_root_binding;
      if(dependencyObserved&&(!['resolved_lockfile_inventory','partial_lockfile_inventory'].includes(dependency.state)||
         sourceRoot?.state!=='native_explicit_directory_selection_asserted'||
         dependencyRoot?.state!=='native_explicit_directory_selection_asserted'||
         sourceRoot.sha256!==dependencyRoot.sha256))
        throw new Error('源码与依赖快照的原生仓库根绑定缺失或不一致；证明未读取');
      const chosen=await dialog.showOpenDialog(win,{title:'选择已签名的构建/部署证明',
        properties:['openFile'],filters:[{name:'构建/部署证明 JSON',extensions:['json']}]});
      if(chosen.canceled)return {canceled:true};
      if(!Array.isArray(chosen.filePaths)||chosen.filePaths.length!==1)throw new Error('证明文件选择无效');
      const file=chosen.filePaths[0],before=await fs.lstat(file);
      if(!before.isFile()||before.isSymbolicLink()||before.size<2||before.size>16*1024)
        throw new Error('证明文件必须是 16 KiB 以内的普通 JSON 文件');
      const handle=await fs.open(file,'r');
      let raw;
      try{
        const opened=await handle.stat();
        if(!opened.isFile()||opened.size!==before.size||opened.mtimeMs!==before.mtimeMs||
           opened.dev!==before.dev||opened.ino!==before.ino)
          throw new Error('证明文件选择期间发生变化');
        const buffer=Buffer.alloc(opened.size+1),read=await handle.read(buffer,0,buffer.length,0);
        const after=await handle.stat(),afterPath=await fs.lstat(file);
        if(read.bytesRead!==opened.size||after.size!==opened.size||after.mtimeMs!==opened.mtimeMs||
           after.dev!==opened.dev||after.ino!==opened.ino||afterPath.isSymbolicLink()||!afterPath.isFile()||
           afterPath.dev!==opened.dev||afterPath.ino!==opened.ino)
          throw new Error('证明文件读取期间发生变化');
        raw=new TextDecoder('utf-8',{fatal:true}).decode(buffer.subarray(0,read.bytesRead));
      }finally{await handle.close();}
      let attestation;
      try{attestation=JSON.parse(raw);}catch{throw new Error('证明文件不是有效 UTF-8 JSON');}
      const v1FieldNames=['attestation_id','build_artifact_sha256','build_manifest_sha256','deployment_instance_sha256',
        'deployment_manifest_sha256','expires_at','issued_at','schema','signature','signer_key_id',
        'source_selection_sha256','target_origin','task_id'];
      const v2FieldNames=[...v1FieldNames,'dependency_selection_sha256','repository_root_binding_sha256'];
      const expectedFields=(attestation?.schema==='bba-build-deployment-attestation-v2'?v2FieldNames:v1FieldNames)
        .sort().join(',');
      if(!attestation||typeof attestation!=='object'||Array.isArray(attestation)||
         Object.keys(attestation).sort().join(',')!==expectedFields||
         !['bba-build-deployment-attestation-v1','bba-build-deployment-attestation-v2'].includes(attestation.schema)||
         (dependencyObserved&&attestation.schema!=='bba-build-deployment-attestation-v2')||
         (!dependencyObserved&&attestation.schema==='bba-build-deployment-attestation-v2'))
        throw new Error('证明字段不符合当前源码/依赖快照的构建部署合同');
      const hashPattern=/^[0-9a-f]{64}$/;
      const uuidPattern=/^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
      const keyIdPattern=/^[A-Za-z0-9._-]{1,64}$/;
      const signatureBytes=typeof attestation.signature==='string'?Buffer.from(attestation.signature,'base64'):Buffer.alloc(0);
      const maxEpochSeconds=253402300799;
      const signedHashFields=[attestation.source_selection_sha256,attestation.build_manifest_sha256,
           attestation.build_artifact_sha256,attestation.deployment_manifest_sha256,
           attestation.deployment_instance_sha256];
      if(attestation.schema==='bba-build-deployment-attestation-v2')
        signedHashFields.push(attestation.dependency_selection_sha256,attestation.repository_root_binding_sha256);
      if(!uuidPattern.test(attestation.attestation_id||'')||!uuidPattern.test(attestation.task_id||'')||
         !signedHashFields.every(value=>typeof value==='string'&&hashPattern.test(value))||
         !keyIdPattern.test(attestation.signer_key_id||'')||signatureBytes.length!==64||
         signatureBytes.toString('base64')!==attestation.signature||
         !Number.isSafeInteger(attestation.issued_at)||!Number.isSafeInteger(attestation.expires_at)||
         attestation.issued_at<0||attestation.expires_at<=attestation.issued_at||
         attestation.expires_at-attestation.issued_at>30*24*60*60||
         attestation.expires_at>maxEpochSeconds)
        throw new Error('证明哈希、签名、标识或有效期字段无效');
      if(attestation.task_id!==taskId||attestation.target_origin!==task.target_origin||
         attestation.source_selection_sha256!==currentSelection||
         (attestation.schema==='bba-build-deployment-attestation-v2'&&
           (attestation.dependency_selection_sha256!==dependency.selection_sha256||
            attestation.repository_root_binding_sha256!==sourceRoot.sha256)))
        throw new Error('证明中的任务、授权 origin 或源码快照摘要与当前任务不一致');
      const consent=await dialog.showMessageBox(win,{type:'warning',title:'提交签名构建/部署证明',
        message:'是否将这份证明提交给本机任务服务验证？',
        detail:`任务：${taskId}\n授权 origin：${task.target_origin}\n源码 selection SHA-256：${currentSelection}\n依赖 selection SHA-256：${dependencyObserved?dependency.selection_sha256:'未选择'}\n仓库根绑定 SHA-256：${dependencyObserved?sourceRoot.sha256:'未选择'}\n构建产物 SHA-256：${attestation.build_artifact_sha256}\n部署实例摘要：${attestation.deployment_instance_sha256}\n签名 key ID：${attestation.signer_key_id}\n有效期：${new Date(attestation.issued_at*1000).toISOString()} — ${new Date(attestation.expires_at*1000).toISOString()}\n\n签名仅由配置的本机信任根验证。依赖版本匹配仍不证明代码使用或运行时可达；该证明不会建立 route→handler 或漏洞结论。`,
        buttons:['取消','提交验证'],defaultId:0,cancelId:0,noLink:true});
      if(consent.response!==1)return {canceled:true};
      const result=await taskClient.recordJoinedBuildDeploymentAttestation(taskId,attestation);
      if(result?.task?.id!==taskId||result?.verification?.state!=='verified')
        throw new Error('任务服务未返回可信签名验证回执');
      if(activeTask?.id===taskId)activeTask=result.task;
      return {canceled:false,task:result.task,duplicate:result.duplicate,verification:result.verification};
    }
    case 'task-import-joined-route-dispatch': {
      if(!data||typeof data!=='object'||Array.isArray(data)||
         Object.keys(data).sort().join(',')!=='task_id')
        throw new Error('route dispatch 证明导入参数无效');
      const taskId=taskClient.id(data.task_id).slice(1);
      const task=activeTask?.id===taskId?activeTask:await taskClient.get(taskId);
      if(validateTaskRecord(task)!=='joined')throw new Error('只有源码+网页联合任务能接收 route dispatch 证明');
      if(task.status!=='created')throw new Error('仅未启动的联合任务可以绑定 route dispatch 证明');
      const readiness=await taskClient.health();
      if(readiness.status!=='ready'||readiness.joined_route_dispatch_api_status!=='current')
        throw new Error('本机任务 API 尚不支持 route dispatch 合同；证明未读取或提交');
      if(readiness.joined_route_trace_trust_status!=='current')
        throw new Error('本机任务 API 的独立 runtime-trace 信任根未就绪；证明未读取或提交');
      let target;
      try{target=new URL(task.target_origin);}catch{throw new Error('当前任务 origin 无效');}
      const targetHost=target.hostname.toLowerCase().replace(/^\[|\]$/g,'');
      if(target.protocol!=='http:'||!['localhost','127.0.0.1','::1'].includes(targetHost)||
         target.username||target.password||target.pathname!=='/'||target.search||target.hash||
         target.origin!==task.target_origin)
        throw new Error('route dispatch 证明仅支持精确 loopback fixture origin');
      const report=await taskClient.report(taskId);
      if(report?.task_id!==taskId||report?.revision!==task.revision)
        throw new Error('任务报告与当前 revision 不一致；请刷新任务后重试');
      const analysis=report?.analysis_evidence||{};
      const repository=analysis.repository||{};
      const joined=analysis.joined_evidence_binding||{};
      const routeInventory=repository.route_inventory||{};
      const currentSelection=repository.selection_sha256;
      const deployment=joined.deployment||{};
      const signedAttestation=joined.attestation||{};
      if(typeof currentSelection!=='string'||!/^[0-9a-f]{64}$/.test(currentSelection)||
         joined.lane_mode!=='joined'||signedAttestation.state!=='verified'||deployment.state!=='attested'||
         typeof signedAttestation.sha256!=='string'||!/^[0-9a-f]{64}$/.test(signedAttestation.sha256)||
         typeof deployment.instance_sha256!=='string'||!/^[0-9a-f]{64}$/.test(deployment.instance_sha256))
        throw new Error('当前任务没有有效的源码与构建/部署签名绑定');
      if(routeInventory.schema!=='bba-python-fastapi-route-inventory-v1'||
         routeInventory.selection_sha256!==currentSelection||
         typeof routeInventory.route_manifest_sha256!=='string'||
         !/^[0-9a-f]{64}$/.test(routeInventory.route_manifest_sha256))
        throw new Error('当前源码快照没有有效的 FastAPI route inventory');
      const chosen=await dialog.showOpenDialog(win,{title:'选择本地 fixture route dispatch 签名证明',
        properties:['openFile'],filters:[{name:'Route dispatch attestation JSON',extensions:['json']}]});
      if(chosen.canceled)return {canceled:true};
      if(!Array.isArray(chosen.filePaths)||chosen.filePaths.length!==1)throw new Error('证明文件选择无效');
      const file=chosen.filePaths[0],before=await fs.lstat(file);
      if(!before.isFile()||before.isSymbolicLink()||before.size<2||before.size>8*1024)
        throw new Error('证明文件必须是 8 KiB 以内的普通 JSON 文件');
      const handle=await fs.open(file,'r');
      let raw;
      try{
        const opened=await handle.stat();
        if(!opened.isFile()||opened.size!==before.size||opened.mtimeMs!==before.mtimeMs||
           opened.dev!==before.dev||opened.ino!==before.ino)
          throw new Error('证明文件选择期间发生变化');
        const buffer=Buffer.alloc(opened.size+1),read=await handle.read(buffer,0,buffer.length,0);
        const after=await handle.stat(),afterPath=await fs.lstat(file);
        if(read.bytesRead!==opened.size||after.size!==opened.size||after.mtimeMs!==opened.mtimeMs||
           after.dev!==opened.dev||after.ino!==opened.ino||afterPath.isSymbolicLink()||!afterPath.isFile()||
           afterPath.dev!==opened.dev||afterPath.ino!==opened.ino)
          throw new Error('证明文件读取期间发生变化');
        raw=new TextDecoder('utf-8',{fatal:true}).decode(buffer.subarray(0,read.bytesRead));
      }finally{await handle.close();}
      let attestation;
      try{attestation=JSON.parse(raw);}catch{throw new Error('证明文件不是有效 UTF-8 JSON');}
      const fields=['attestation_id','deployment_attestation_sha256','deployment_instance_sha256',
        'dispatch_state','expires_at','handler_ref','issued_at','method','observation_id',
        'route_manifest_sha256','route_ref','schema','signature','signer_key_id','source_selection_sha256',
        'status','target_origin','task_id'].sort().join(',');
      if(!attestation||typeof attestation!=='object'||Array.isArray(attestation)||
         Object.keys(attestation).sort().join(',')!==fields||attestation.schema!=='bba-route-dispatch-attestation-v1')
        throw new Error('证明字段不符合 joined route dispatch v1 合同');
      const hashPattern=/^[0-9a-f]{64}$/;
      const uuidPattern=/^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
      const keyIdPattern=/^[A-Za-z0-9._-]{1,64}$/;
      const signatureBytes=typeof attestation.signature==='string'?Buffer.from(attestation.signature,'base64'):Buffer.alloc(0);
      const now=Math.floor(Date.now()/1000),maxEpochSeconds=253402300799;
      if(!uuidPattern.test(attestation.attestation_id||'')||!uuidPattern.test(attestation.task_id||'')||
         !uuidPattern.test(attestation.observation_id||'')||
         ![attestation.source_selection_sha256,attestation.route_manifest_sha256,
           attestation.deployment_attestation_sha256,attestation.deployment_instance_sha256,
           attestation.route_ref,attestation.handler_ref].every(value=>typeof value==='string'&&hashPattern.test(value))||
         !keyIdPattern.test(attestation.signer_key_id||'')||signatureBytes.length!==64||
         signatureBytes.toString('base64')!==attestation.signature||
         !/^[A-Z]{1,12}$/.test(attestation.method||'')||!Number.isSafeInteger(attestation.status)||
         attestation.status<100||attestation.status>599||attestation.dispatch_state!=='handler_returned_response'||
         !Number.isSafeInteger(attestation.issued_at)||!Number.isSafeInteger(attestation.expires_at)||
         attestation.issued_at<0||attestation.expires_at<=attestation.issued_at||
         attestation.expires_at-attestation.issued_at>300||attestation.issued_at>now||
         attestation.expires_at<=now||attestation.expires_at>maxEpochSeconds)
        throw new Error('证明哈希、签名、标识或有效期字段无效');
      if(attestation.task_id!==taskId||attestation.target_origin!==task.target_origin||
         attestation.source_selection_sha256!==currentSelection||
         attestation.route_manifest_sha256!==routeInventory.route_manifest_sha256||
         attestation.deployment_attestation_sha256!==signedAttestation.sha256||
         attestation.deployment_instance_sha256!==deployment.instance_sha256)
        throw new Error('证明中的任务、源码、部署或 route manifest 与当前任务不一致');
      const routeMatches=(Array.isArray(routeInventory.routes)?routeInventory.routes:[]).filter(route=>
        route?.route_ref===attestation.route_ref&&route?.handler_ref===attestation.handler_ref&&
        route?.state==='static_candidate'&&route?.registration_state==='direct_fastapi_app_decorator'&&
        Array.isArray(route?.methods)&&route.methods.includes(attestation.method));
      if(routeMatches.length!==1)throw new Error('route/handler refs 不是当前快照中的唯一直接 FastAPI route');
      const consent=await dialog.showMessageBox(win,{type:'warning',title:'提交本地 fixture route dispatch 证明',
        message:'是否提交给本机任务服务验证？',
        detail:`任务：${taskId}\nLoopback fixture：${task.target_origin}\n源码 selection SHA-256：${currentSelection}\nDeployment instance SHA-256：${deployment.instance_sha256}\nRoute ref：${attestation.route_ref}\nHandler ref：${attestation.handler_ref}\n${attestation.method} · HTTP ${attestation.status}\nObservation ID：${attestation.observation_id}\n签名 key ID：${attestation.signer_key_id}\n\n桌面只检查字段与当前快照；签名由本机配置的独立 runtime-trace 信任根验证。仅用于 disposable loopback fixture，不确认漏洞、生产路由或数据流。`,
        buttons:['取消','提交验证'],defaultId:0,cancelId:0,noLink:true});
      if(consent.response!==1)return {canceled:true};
      const result=await taskClient.recordJoinedRouteDispatchAttestation(taskId,attestation);
      if(result?.task?.id!==taskId||result?.verification?.state!=='verified')
        throw new Error('任务服务未返回可信 route dispatch 验证回执');
      if(activeTask?.id===taskId)activeTask=result.task;
      return {canceled:false,task:result.task,duplicate:result.duplicate,verification:result.verification};
    }
    case 'repository-source-read-evidence': {
      if(!data||typeof data!=='object'||Array.isArray(data)||
         Object.keys(data).sort().join(',')!=='evidence_ref,selection_id,selection_sha256,sink_file,sink_line,source_file,source_line,task_id' ||
         typeof data.evidence_ref!=='string'||!/^[0-9a-f]{64}$/.test(data.evidence_ref))
        throw new Error('源码证据引用无效');
      const taskId=taskClient.id(data.task_id).slice(1),snapshot=activeRepositorySourceSnapshot;
      if(!snapshot||snapshot.taskId!==taskId||snapshot.selectionId!==data.selection_id||
         snapshot.selectionSha256!==data.selection_sha256||activeTask?.id!==taskId)
        throw new Error('当前进程没有与该快照匹配的源码；请重新选择并授权相同版本');
      const record=snapshot.evidenceRecords?.get(data.evidence_ref);
      if(!record||record.source_file!==data.source_file||record.source_line!==data.source_line||
         record.sink_file!==data.sink_file||record.sink_line!==data.sink_line)
        throw new Error('静态证据引用与已授权分析回执不匹配');
      const excerpt=(file,line)=>{
        if(typeof file!=='string'||!snapshot.files.has(file)||!Number.isSafeInteger(line)||line<1)
          throw new Error('源码证据位置不属于当前快照');
        const lines=snapshot.files.get(file).split(/\r?\n/);
        if(line>lines.length)throw new Error('源码证据行号超出当前快照');
        const start=Math.max(1,line-4),end=Math.min(lines.length,line+4);
        return {line,start,end,text:lines.slice(start-1,end).map((value,index)=>`${start+index}: ${value}`).join('\n')};
      };
      const orderedPath=record.evidence_kind==='ordered_cpg_path'&&record.path_nodes.length>0;
      const pathSteps=orderedPath?record.path_nodes.map((step,index)=>
        ({index,file_path:step.file_path,...excerpt(step.file_path,step.line)})):[];
      const guardSteps=record.guard_relations.map((guard,index)=>
        ({index,...guard,...excerpt(guard.file_path,guard.line)}));
      if(pathSteps.length&&(
         pathSteps[0].file_path!==data.source_file||pathSteps[0].line!==data.source_line||
         pathSteps[pathSteps.length-1].file_path!==data.sink_file||pathSteps[pathSteps.length-1].line!==data.sink_line))
        throw new Error('有序路径端点与快照引用不一致');
      return {task_id:taskId,selection_id:snapshot.selectionId,selection_sha256:snapshot.selectionSha256,
        source:excerpt(data.source_file,data.source_line),sink:excerpt(data.sink_file,data.sink_line),
        source_file:data.source_file,sink_file:data.sink_file,path_steps:pathSteps,
        evidence_ref:data.evidence_ref,evidence_state:record.evidence_state,
        ordered_relations:orderedPath?record.ordered_relations:[],guard_coverage:record.guard_coverage,
        guard_relations:guardSteps,
        classification:'local_selected_snapshot_excerpt'};
    }
    case 'tasks-list': {
      // The compact UI sends { offset }; the legacy renderer sent a bare number.
      const offset = data && typeof data === 'object' ? data.offset : data;
      return taskClient.list(Number.isSafeInteger(offset) && offset >= 0 ? offset : 0);
    }
    case 'conversations-list': return conversationStore.list();
    case 'conversation-load': return conversationStore.load(data?.id);
    case 'conversation-create': {
      const workspaceId=data?.workspace_id ?? null;
      if(workspaceId!==null&&!readWorkspaces().some(item=>item.id===workspaceId))
        throw new Error('workspace_not_found');
      const created = await conversationStore.create(workspaceId,data?.turns);
      if (created?.state === 'created' && created.id && process.env.BBA_DISABLE_READABLE_TRANSCRIPTS !== '1') {
        void (async () => {
          const rec = await conversationStore.load(created.id);
          if (rec?.state !== 'available') return;
          const ws = rec.workspace_id ? readWorkspaces().find(item => item.id === rec.workspace_id) : null;
          const root = defaultReadableRoot(app.getPath('userData'));
          await syncSingleReadableTranscript(root, {
            id: rec.id, kind: 'conversation', workspace_id: rec.workspace_id,
            workspace_path: ws?.path || null, created_at: rec.created_at,
            updated_at: rec.updated_at, turns: rec.turns,
          });
          await rebuildReadableIndex(root);
        })().catch(() => {});
      }
      return created;
    }
    case 'conversation-save': {
      const saved = await conversationStore.update(data?.id,data?.turns);
      if (saved?.state === 'saved' && saved.id && process.env.BBA_DISABLE_READABLE_TRANSCRIPTS !== '1') {
        void (async () => {
          const rec = await conversationStore.load(saved.id);
          if (rec?.state !== 'available') return;
          const ws = rec.workspace_id ? readWorkspaces().find(item => item.id === rec.workspace_id) : null;
          const root = defaultReadableRoot(app.getPath('userData'));
          await syncSingleReadableTranscript(root, {
            id: rec.id, kind: 'conversation', workspace_id: rec.workspace_id,
            workspace_path: ws?.path || null, created_at: rec.created_at,
            updated_at: rec.updated_at, turns: rec.turns,
          });
          await rebuildReadableIndex(root);
        })().catch(() => {});
      }
      return saved;
    }
    case 'conversation-delete': {
      // Permanent. Archive is a sidebar flag; this removes the encrypted file.
      //
      // The main process does not track which conversation the renderer has open -- that is
      // `independentSession` in chat.js, and reaching for it here threw
      // `independentSession is not defined`. The renderer clears its own view when the call
      // comes back `deleted`, so this stays a pure store operation.
      const id=String(data?.id||'');
      if(!id)throw new Error('conversation_id_required');
      const removed = await conversationStore.remove(id);
      if ((removed?.state === 'deleted' || removed?.state === 'missing') && process.env.BBA_DISABLE_READABLE_TRANSCRIPTS !== '1') {
        void (async () => {
          const root = defaultReadableRoot(app.getPath('userData'));
          await removeReadableRecord(root, 'conversation', id);
          await rebuildReadableIndex(root);
        })().catch(() => {});
      }
      return removed;
    }
    case 'task-chat-history-load': {
      // The compact UI sends { task_id }; the legacy renderer sent the bare id string.
      const taskId=taskClient.id(taskIdFrom(data)).slice(1);
      const task=activeTask?.id===taskId?activeTask:await taskClient.get(taskId);
      validateTaskRecord(task);
      return taskChatHistoryStore.load(taskId);
    }
    case 'task-chat-history-save': {
      // Accepts both keys: the renderer now sends `turns` (a turn carries its own steps), and
      // an older renderer still sends `messages`. Refusing the old key would silently stop
      // saving history for anyone running a stale bundle.
      if(!data||typeof data!=='object'||Array.isArray(data))
        throw new Error('无效本机聊天记录请求');
      const keys=Object.keys(data).sort().join(',');
      if(keys!=='task_id,turns'&&keys!=='messages,task_id')
        throw new Error('无效本机聊天记录请求');
      const taskId=taskClient.id(data.task_id).slice(1);
      const task=activeTask?.id===taskId?activeTask:await taskClient.get(taskId);
      validateTaskRecord(task);
      const payload=data.turns??data.messages;
      const saved = await taskChatHistoryStore.save(taskId,payload);
      if (saved?.state === 'saved' && process.env.BBA_DISABLE_READABLE_TRANSCRIPTS !== '1') {
        void (async () => {
          const root = defaultReadableRoot(app.getPath('userData'));
          await syncSingleReadableTranscript(root, {
            id: taskId, kind: 'task',
            title: task?.target_origin || task?.target_url || `任务 ${taskId.slice(0, 8)}`,
            target_url: task?.target_url || null,
            updated_at: Date.now(), turns: Array.isArray(payload) ? payload : [],
          });
          await rebuildReadableIndex(root);
        })().catch(() => {});
      }
      return saved;
    }
    case 'task-chat-history-clear': {
      const taskId=taskClient.id(taskIdFrom(data)).slice(1);
      const task=activeTask?.id===taskId?activeTask:await taskClient.get(taskId);
      validateTaskRecord(task);
      const cleared = await taskChatHistoryStore.clear(taskId);
      if (cleared?.cleared && process.env.BBA_DISABLE_READABLE_TRANSCRIPTS !== '1') {
        void (async () => {
          const root = defaultReadableRoot(app.getPath('userData'));
          await removeReadableRecord(root, 'task', taskId);
          await rebuildReadableIndex(root);
        })().catch(() => {});
      }
      return cleared;
    }
    case 'readable-transcripts-sync': {
      const summary = await syncAllReadableTranscripts({
        userDataDir: app.getPath('userData'),
        conversationStore,
        taskChatHistoryStore,
        readWorkspaces,
      });
      return { ok: true, ...summary };
    }
    case 'readable-transcripts-open': {
      const { shell } = require('electron');
      const summary = await syncAllReadableTranscripts({
        userDataDir: app.getPath('userData'),
        conversationStore,
        taskChatHistoryStore,
        readWorkspaces,
      });
      await fs.mkdir(summary.dir, { recursive: true });
      const errMsg = await shell.openPath(summary.dir);
      return { ok: !errMsg, error: errMsg || null, ...summary };
    }
    case 'conversation-export': {
      const { dialog, clipboard, shell } = require('electron');
      const kind = data?.kind === 'task' ? 'task' : 'conversation';
      const id = String(data?.id || '').trim();
      const format = data?.format === 'json' ? 'json' : 'md';
      const mode = ['copy', 'save', 'file'].includes(data?.mode) ? data.mode : 'copy';
      let turns = Array.isArray(data?.turns) ? data.turns : [];
      let title = typeof data?.title === 'string' ? data.title.trim() : '';
      let workspaceId = data?.workspace_id || null;
      let workspacePath = data?.workspace_path || null;
      let targetUrl = data?.target_url || null;
      let createdAt = Date.now();
      let updatedAt = createdAt;

      if (id) {
        if (kind === 'task') {
          const rec = await taskChatHistoryStore.load(id);
          if (rec?.state === 'available' && (!turns.length || turns.length <= rec.turns.length)) {
            turns = rec.turns;
          }
          if (activeTask?.id === id) {
            targetUrl = targetUrl || activeTask.target_url || null;
            title = title || activeTask.target_origin || activeTask.target_url || '';
          }
        } else {
          const rec = await conversationStore.load(id);
          if (rec?.state === 'available') {
            if (!turns.length || turns.length <= rec.turns.length) turns = rec.turns;
            workspaceId = workspaceId || rec.workspace_id || null;
            createdAt = rec.created_at || createdAt;
            updatedAt = rec.updated_at || updatedAt;
          }
        }
      }
      if (!turns.length) throw new Error('当前对话为空，暂无可导出的内容');
      if (workspaceId && !workspacePath) {
        workspacePath = readWorkspaces().find(item => item.id === workspaceId)?.path || null;
      }

      const entry = {
        id: id || null,
        kind,
        title,
        workspace_id: workspaceId,
        workspace_path: workspacePath,
        target_url: targetUrl,
        created_at: createdAt,
        updated_at: updatedAt,
        turns,
      };
      const markdown = formatConversationMarkdown(entry);
      const outputText = format === 'json' ? JSON.stringify(entry, null, 2) + '\n' : markdown;

      let filePath = null;
      const root = defaultReadableRoot(app.getPath('userData'));
      if (id) {
        const synced = await syncSingleReadableTranscript(root, entry);
        await rebuildReadableIndex(root);
        filePath = format === 'json' ? synced.json_path : synced.md_path;
      }

      if (mode === 'copy') {
        clipboard.writeText(outputText);
        recordManagedActivity('client_report_exported', { target: targetUrl || id, detail: `导出对话 (${format}, copy)` });
        return { ok: true, mode, format, copied: true, file_path: filePath, dir: root, markdown };
      }
      if (mode === 'file') {
        if (!filePath) {
          const tempName = `transcript-${Date.now()}.${format}`;
          filePath = path.join(root, tempName);
          await fs.mkdir(root, { recursive: true });
          await fs.writeFile(filePath, outputText, 'utf8');
        }
        shell.showItemInFolder(filePath);
        recordManagedActivity('client_report_exported', { target: targetUrl || id, detail: `导出对话文件 (${format})` });
        return { ok: true, mode, format, file_path: filePath, dir: root };
      }
      const slug = (title || id || 'conversation').replace(/[<>:"/\\|?*\x00-\x1f]+/g, '-').slice(0, 48).trim() || 'conversation';
      const picked = await dialog.showSaveDialog(win, {
        defaultPath: `${slug}.${format}`,
        filters: format === 'json'
          ? [{ name: 'JSON', extensions: ['json'] }]
          : [{ name: 'Markdown', extensions: ['md'] }, { name: 'JSON', extensions: ['json'] }],
      });
      if (picked.canceled || !picked.filePath) return { ok: false, canceled: true, dir: root };
      const chosenFormat = picked.filePath.toLowerCase().endsWith('.json') ? 'json' : 'md';
      const chosenContent = chosenFormat === 'json' ? JSON.stringify(entry, null, 2) + '\n' : markdown;
      await fs.writeFile(picked.filePath, chosenContent, 'utf8');
      recordManagedActivity('client_report_exported', { target: targetUrl || id, detail: `导出对话 (${chosenFormat})` });
      return { ok: true, mode, format: chosenFormat, file_path: picked.filePath, dir: root };
    }
    case 'task-create': {
      const request=typeof data==='string'?{url:data,lane_mode:'website_only'}:data;
      if(!request||typeof request!=='object'||Array.isArray(request))throw new Error('任务创建参数无效');
      const lane=request.lane_mode;
      if(!['source_only','website_only','joined'].includes(lane))throw new Error('任务 lane 无效');
      if(lane==='source_only'){
        if(Object.keys(request).join(',')!=='lane_mode')throw new Error('仅源码任务不能携带网站 URL 或授权范围');
        if(paused)throw new Error('请先恢复浏览器再创建任务');
        if(sourceAnalysisBusy)throw new Error('当前源码分析结束后再切换任务');
        const task=await taskClient.createSourceOnly();
        await bindTask(task);
        browserVisible=false;view?.setVisible(false);
        return activeTask;
      }
      if(typeof request.url!=='string')throw new Error('目标 URL 格式无效');
      enforceManagedTargetScope(request.url, 'task-create');
      let url,scopeContract=null;
      try { url=targetURL(request.url); }
      catch {
        if(typeof data==='string'||request.authorization_confirmed!==true)
          throw new Error('外部网站需先确认该精确 origin 的测试授权');
        const expectedKeys=['allow_private_network','authorization_confirmed','authorization_reference','lane_mode','url'];
        if(Object.keys(request).sort().join(',')!==expectedKeys.sort().join(','))
          throw new Error('授权范围字段无效');
        if(typeof request.allow_private_network!=='boolean')throw new Error('内网授权选项无效');
        scopeContract=await createPassiveWebScope({targetUrl:request.url,
          authorizationReference:request.authorization_reference,
          allowPrivateNetwork:request.allow_private_network});
        url=targetURLForScope(request.url,scopeContract);
      }
      if(!scopeContract&&Object.keys(request).sort().join(',')!=='lane_mode,url')
        throw new Error('本地任务创建字段无效');
      if (paused) throw new Error('请先恢复浏览器再创建任务');
      if(sourceAnalysisBusy)throw new Error('当前页面分析结束后再切换任务');
      const task = await taskClient.create(url.href,scopeContract,lane);
      recordManagedActivity('client_task_created', { target: url.href, taskId: task?.id, detail: `创建调查任务 (${lane})` });
      await bindTask(task);
      browserVisible=true;view.setVisible(true);
      // Creating a task and loading its page are two different things, and only the first
      // one is what the caller asked for.  Chromium answers ERR_ABORTED (-3) whenever a
      // navigation is superseded -- an isolated profile attaching, a redirect, a second
      // load -- and this codebase already treats that code as benign everywhere else
      // (visible-page-navigation.cjs:67, main.cjs:7657).  Letting it escape here meant a
      // created task was reported as a failed creation, and the task was then orphaned
      // because the caller never learned its id.  Report the outcome instead of throwing.
      let pageLoad={state:'loaded',code:null,message:null};
      try {
        await view.webContents.loadURL(url.href);
      } catch (error) {
        const code=error?.code||null;
        const aborted=code==='ERR_ABORTED'||/-3\b/.test(String(error?.message||''));
        pageLoad={state:aborted?'superseded':'failed',code,
          message:String(error?.message||error).slice(0,200)};
        if(!aborted)emit('browser-error',{message:String(error?.message||error).slice(0,200),url:url.href});
      }
      await rememberBrowserPage(task,url.href);
      // The task exists either way.  Report the page outcome on the event stream rather
      // than reshaping the return value: callers compare the returned record with
      // `activeTask` by identity, and a copy would break that.
      if(pageLoad.state!=='loaded')
        emit('browser-page-load',{task_id:activeTask?.id||null,url:url.href,...pageLoad});
      return activeTask;
    }
    // The compact UI (simple-ui) splits task creation into two named actions. Both
    // funnel into the same validated path as `task-create` above: a loopback target
    // needs no scope contract, anything else must carry the user's authorization.
    case 'task-create-local-website': {
      const request = data && typeof data === 'object' ? data : { url: data };
      return action(event, 'task-create', { url: request.url, lane_mode: 'website_only' });
    }
    case 'task-create-authorized-website': {
      const request = data && typeof data === 'object' ? data : {};
      if (request.confirmed !== true) throw new Error('authorized_task_confirmation_invalid');
      // The renderer sends camelCase (the Tauri shape), but the shim that forwards
      // `dsh_request` snake-cases top-level keys before they arrive here. Accept both,
      // because reading only `authorizationReference` silently produced `undefined` and
      // the scope builder then refused with `authorized_web_authorization_reference_required`
      // -- an error that named the wrong layer.
      const authorizationReference = request.authorizationReference ?? request.authorization_reference;
      const allowPrivateNetwork = request.allowPrivateNetwork ?? request.allow_private_network;
      // `task-create` accepts exactly these five keys once the URL is not loopback;
      // it builds the passive scope from them itself.
      return action(event, 'task-create', {
        url: request.url,
        lane_mode: 'website_only',
        authorization_confirmed: true,
        authorization_reference: authorizationReference,
        allow_private_network: Boolean(allowPrivateNetwork),
      });
    }
    case 'bridge-info': {
      // Where the kernel's control channel is listening, and the token that proves a request
      // came from the kernel we started. The plugin asks for this instead of trusting an
      // environment variable to survive three process layers.
      if(!kernelBridge)throw new Error('bridge_not_started');
      const address=kernelBridge.address;
      if(!address)throw new Error('bridge_not_listening');
      return {url:address,token:kernelBridge.token()};
    }
    case 'task-repin': {
      // Re-resolve the task origin and rewrite its dns pin.
      //
      // The browser opens the pinned address. When that address stops answering -- the
      // name moved, or a local proxy changed what it resolves to -- the page lands on the
      // proxy's 502 and reads as "the site is down". Re-creating the task fixes it but
      // throws away its observations, so this rewrites only the pin.
      const repinId = taskClient.id(taskIdFrom(data)).slice(1);
      const result = await taskClient.request('POST', '/' + repinId + '/repin', undefined, 30000);
      // The open page is still on the old address; reload it so the new pin takes effect
      // without the user having to know that a reload is what applies it.
      let reloaded = false;
      if (activeTask?.id === repinId && view?.webContents) {
        try {
          const url = view.webContents.getURL();
          if (url && url !== 'about:blank') { await view.webContents.loadURL(url); reloaded = true; }
        } catch { /* the pin is written either way; a failed reload is not a failed repin */ }
      }
      return { ...result, reloaded };
    }
    case 'task-delete': {
      // Deleting a task has to remove three things, and only one of them lives in the
      // database: the row, the Chromium partition (which holds the login), and the
      // page-restore record. Doing only the first leaves cookies on disk.
      const deleteId = taskClient.id(taskIdFrom(data)).slice(1);
      if (activeTask?.id === deleteId || browserTaskId === deleteId)
        throw new Error('请先切换到其他任务，再删除此任务');
      if (paused) throw new Error('浏览器已暂停，请先恢复再删除任务');
      // The API refuses while a worker may be writing; it owns that decision.
      const deleted = await taskClient.request('DELETE', '/' + deleteId, undefined, 20000);
      // Partition cleanup. A failure here must not resurrect the task, so it is reported
      // rather than thrown: the row is already gone and the caller needs to know the
      // partition may still exist.
      let partition = { cleared: false, reason: null };
      try {
        const ses = session.fromPartition(taskPartition(deleteId));
        await ses.clearStorageData({});
        await ses.clearCache();
        partition.cleared = true;
      } catch (error) {
        partition.reason = String(error && error.message || error).slice(0, 160);
      }
      try { await browserSessionStore.clear(deleteId); } catch { /* record may not exist */ }
      return { deleted: true, task_id: deleteId,
               target_origin: deleted?.target_origin || null, partition };
    }
    case 'task-bind': {
      // The compact UI sends { id }; the legacy renderer sent the bare id string.
      const task=await taskClient.get(taskIdFrom(data));
      // A destroyed BrowserView throws on every property access, including getURL().
      // That surfaced as `Object has been destroyed` from task-bind, which read as a bind
      // failure when the bind itself was fine -- the view was simply gone (a reload, a
      // closed window, a previous crash). Drop the corpse before touching it.
      if (view && view.webContents && view.webContents.isDestroyed()) {
        try { view = null; } catch { view = null; }
        browserVisible = false;
        browserTaskId = null;
        targetSession = null;
      }
      let currentURL = '';
      try { currentURL = view?.webContents?.getURL?.() || ''; } catch { currentURL = ''; }
      const lane=validateTaskRecord(task);
      await bindTask(task);
      // No live view: build one for this task before navigating. Without this the bind
      // succeeds and the panel still says 尚未打开页面, because the navigation block below
      // is guarded on `view?.webContents`.
      if (lane !== 'source_only' && (!view || !view.webContents || view.webContents.isDestroyed())) {
        try { await attachTarget(task.id, { targetOrigin: task.target_origin,
                                            scopeContract: taskWebScope(task) }); }
        catch (error) { emit('browser-error', { message: '浏览器视图重建失败：'
          + String(error?.message || error).slice(0, 160), url: task.target_origin }); }
      }
      // Preserve the old bind-current-page entry point, but reload it inside
      // this task's isolated profile rather than copying another task's state.
      //
      // When the current page is not in this task's scope -- the usual case, because a
      // fresh window sits on about:blank -- open the task's own origin instead of doing
      // nothing. Doing nothing is what made binding look broken: the chip said
      // "kongfz.com · 98a9", the browser panel still said "还没有打开页面", and there was
      // no way to tell a successful bind from a failed one.
      const bindURL = inScope(currentURL,task.target_origin)
        ? currentURL
        : (lane==='source_only'?null:task.target_origin);
      if(lane!=='source_only'&&bindURL&&view?.webContents){
        browserVisible=true;view.setVisible(true);
        // Same rule as `task-create`: the bind already succeeded, so a superseded
        // navigation must not turn a successful bind into a failed one.  Chromium's
        // ERR_ABORTED (-3) is the normal answer when the isolated profile is still
        // attaching; the page is re-openable and the task is bound either way.
        let pageLoad={state:'loaded',code:null,message:null};
        try {
          await view.webContents.loadURL(bindURL);
        } catch (error) {
          const code=error?.code||null;
          const aborted=code==='ERR_ABORTED'||/-3\b/.test(String(error?.message||''));
          pageLoad={state:aborted?'superseded':'failed',code,
            message:String(error?.message||error).slice(0,200)};
          if(!aborted)emit('browser-error',{message:String(error?.message||error).slice(0,200),url:bindURL});
        }
        await rememberBrowserPage(task,bindURL);
        // A 502 from the proxy is a *successful* navigation: Chromium got a response and
        // rendered it. `loadURL` does not throw, so without this check the panel shows the
        // gateway's error page as if it were the site, and the user sees "Bad Gateway"
        // under a URL that looks right. The usual cause is a dns_pin that no longer matches
        // what the name resolves to -- the pin is what stops the target moving mid-run, so
        // a stale pin is a refusal to connect, not a broken site.
        try {
          // Wait for the load to actually finish before reading the body. `loadURL`
          // resolves when the response starts arriving, not when the document is parsed;
          // reading immediately saw an empty body and the gateway check never fired.
          await new Promise(resolve=>{
            const wc=view.webContents;
            let done=false;
            const finish=()=>{ if(done)return; done=true; wc.removeListener('did-finish-load',finish); resolve(); };
            wc.once('did-finish-load',finish);
            setTimeout(finish,4000);
          });
          const probe=await view.webContents.executeJavaScript(
            '({t:(document.body&&document.body.textContent||"").trim().slice(0,120),u:location.href})',
            true);
          if(/^(Bad Gateway|502 Bad Gateway|Gateway Timeout|504 Gateway Timeout)$/i.test(probe.t)){
            emit('browser-error',{message:`目标返回「${probe.t}」。这通常是任务的 DNS 固定地址与当前解析不一致：`
              +'任务里 pin 的 IP 已经对不上这个域名了。重新创建一个任务（会重新解析并 pin），'
              +'或者检查本机代理是否把域名指向了保留网段。',url:probe.u});
          }
        } catch { /* 页面可能已跳走；内容检查失败不影响绑定结果 */ }
        if(pageLoad.state!=='loaded')
          emit('browser-page-load',{task_id:activeTask?.id||null,url:bindURL,...pageLoad});
      }
      return activeTask;
    }
    case 'conversation-reset-context': {
      if(contextResetting||workspaceStartInProgress||taskBindingsInProgress||dshStarting)
        throw new Error('conversation_context_busy');
      if(paused||controller||sourceAnalysisBusy||activeBrowserExecution||activeBrowserHttpExecution||isInterruptedTask(activeTask?.status)||
          getManualHttpReplay().isBusy(activeTask?.id))throw new Error('conversation_context_busy');
      const originalTaskId=activeTask?.id||null;
      contextResetting=true;
      try {
        // Stop the owning kernel before detaching its task so no late tool call
        // can observe a different context. An unconfirmed stop fails closed.
        if(dshBridge)await action(event,'dsh-stop');
        if(dshClosing)await new Promise((resolve,reject)=>{
          const timer=setTimeout(()=>reject(new Error('dsh_stop_unconfirmed')),10000);
          dshClosing.then(value=>{clearTimeout(timer);resolve(value);},error=>{clearTimeout(timer);reject(error);});
        });
        await flushAllBrowserEvidence();
        if((activeTask?.id||null)!==originalTaskId)throw new Error('conversation_context_changed');
        if(browserTaskId!==null||targetProxy||scope){
          browserVisible=false;
          await switchBrowserSession(null);
        } else { browserVisible=false; view?.setVisible(false); }
        if((activeTask?.id||null)!==originalTaskId||isInterruptedTask(activeTask?.status))throw new Error('conversation_context_changed');
        await writeBoundTask(null);
        stopTaskEventStream(); stopInterruptedRecoveryWatch();
        safeNavigationRegistry.clear(); latestVisibleCapture=null;
        activeTask=null; scope=null;
        emit('task-bound',{task:null});
        return { reset:true };
      } finally { contextResetting=false; }
    }
    case 'task-resume-browser': {
      const task=await taskClient.get(data);
      const lane=validateTaskRecord(task);
      await bindTask(task);
      if(lane==='source_only')return {task:activeTask,page_state:'source_only'};
      const saved=await browserSessionStore.load(task.id,task.target_origin,taskWebScope(task));
      if(saved.state==='available'){
        if(paused)throw new Error('浏览器当前已暂停');
        browserVisible=true;view.setVisible(true);
        await view.webContents.loadURL(saved.url);
        await rememberBrowserPage(task,saved.url);
      }
      browserVisible=saved.state==='available';
      view.setVisible(browserVisible);
      return {task:activeTask,page_state:saved.state};
    }
    case 'task-browser-clear': {
      const taskId=taskClient.id(taskIdFrom(data)).slice(1);
      if(activeTask?.id===taskId||browserTaskId===taskId)
        throw new Error('请先切换到其他任务，再清除此任务的本机浏览器会话');
      const task=await taskClient.get(taskId),lane=validateTaskRecord(task);
      if(lane==='source_only')throw new Error('仅源码任务没有 Chromium 登录态');
      const origin=supportedTaskOrigin(task);
      const taskSession=session.fromPartition(taskPartition(taskId));
      await taskSession.clearStorageData({origin});
      await taskSession.clearCache();
      await browserSessionStore.clear(taskId);
      return {task_id:taskId,cleared:true};
    }
    case 'task-session-observe': {
      // The user logged in *inside* the task's Chromium.  Their cookies live in
      // that partition and nowhere else, so nothing can report the session until
      // the partition is read back.  Values are handed to the loopback API once,
      // classified, and dropped; only the abstract projection is persisted.
      const observeTaskId=taskClient.id(data?.task_id).slice(1);
      if(!activeTask||activeTask.id!==observeTaskId||browserTaskId!==observeTaskId)
        throw new Error('只能读取当前已绑定任务的登录态；请先绑定该任务的 Chromium');
      const observeOrigin=String(activeTask.target_origin||'');
      if(!/^https?:\/\/[^\s/]+$/.test(observeOrigin))
        throw new Error('该任务没有可读取的网站 origin');
      const observeSession=session.fromPartition(taskPartition(observeTaskId));
      const observed=await observeSession.cookies.get({url:observeOrigin+'/'});
      const payload=observed.map(cookie=>({name:cookie.name,value:cookie.value,
        domain:cookie.domain,path:cookie.path,secure:cookie.secure,
        http_only:cookie.httpOnly,same_site:cookie.sameSite}));
      const response=await taskClient.importTaskSession(observeTaskId,
        {mode:'in_app_login',cookies:payload});
      const audit=response?.audit||{};
      // A page loaded before the cookie existed is still anonymous; reload it so
      // what the user sees and what the task recorded do not disagree.
      if(payload.length&&!paused&&view?.webContents&&!view.webContents.isDestroyed()){
        try{
          const current=view.webContents.getURL();
          if(inScope(current,observeOrigin))await view.webContents.loadURL(current);
        }catch{}
      }
      return {task_id:observeTaskId,observed_cookie_count:payload.length,
        imported_cookie_count:Number(audit.imported_cookie_count||0),
        auth_state:String(audit.auth?.auth_state||'not_observed'),
        session_role_class:String(audit.auth?.session_role_class||'unknown'),
        recorded_event:response?.recorded_event||null};
    }
    case 'task-simulated-login': {
      // "Log in first, then let the model use the session" used to need a human at
      // the keyboard.  For a disposable local lab the app can do it itself: fill the
      // page's own login form with the operator-defined lab credential, submit it,
      // let Chromium's request/response cycle create the session, then read the task
      // partition back and persist only the abstract classification.
      //
      // Deliberately narrow: loopback origins only, an active not-yet-started task,
      // that task's own partition, no concurrent browser work, and the credential is
      // never returned, logged or persisted — only counts and the classification.
      const loginTaskId=taskClient.id(data?.task_id).slice(1);
      if(!activeTask||activeTask.id!==loginTaskId||browserTaskId!==loginTaskId)
        throw new Error('只能对当前已绑定任务的浏览器做模拟登录；请先绑定该任务的 Chromium');
      if(paused)throw new Error('simulated_login_requires_active_task');
      if(activeTask.status!=='created')throw new Error('simulated_login_requires_unstarted_task');
      if(activeBrowserExecution||activeBrowserHttpExecution)
        throw new Error('simulated_login_requires_idle_browser');
      const loginOrigin=supportedTaskOrigin(activeTask);
      let loginParsed;
      try{loginParsed=new URL(loginOrigin);}
      catch{throw new Error('simulated_login_loopback_origin_only');}
      if(loginParsed.protocol!=='http:'&&loginParsed.protocol!=='https:')
        throw new Error('simulated_login_loopback_origin_only');
      if(!SIMULATED_LOGIN_HOSTS.has(loginParsed.hostname))
        throw new Error('simulated_login_loopback_origin_only');
      if(taskWebScope(activeTask))
        throw new Error('该网站任务处于只读被动模式；模拟登录不可用');
      const loginPartition=taskPartition(loginTaskId);
      if(scope!==loginOrigin||!view?.webContents||view.webContents.isDestroyed()||
         targetSession!==session.fromPartition(loginPartition))
        throw new Error('当前 Chromium 会话与任务授权范围不一致');
      await currentTaskPageOrigin(view.webContents,loginOrigin);
      const credentials=simulatedLoginCredentials();
      const loginSession=session.fromPartition(loginPartition);
      const cookiesBefore=(await loginSession.cookies.get({url:loginOrigin+'/'})).length;
      // Attach the navigation listeners *before* dispatching the submit, otherwise a
      // fast same-origin POST/redirect can finish before we start listening and the
      // wait would sit until the timeout while the login had actually succeeded.
      let settleLogin=()=>{};
      const navigationLanded=new Promise(resolve=>{
        const contents=view.webContents;let settled=false;
        const finish=value=>{
          if(settled)return;
          settled=true;
          clearTimeout(timer);
          try{contents.off('did-finish-load',onLoad);contents.off('did-fail-load',onFail);}catch{}
          settleLogin=()=>{};
          resolve(value);
        };
        const onLoad=()=>finish('load');
        const onFail=()=>finish('failed');
        const timer=setTimeout(()=>finish('timeout'),15000);
        settleLogin=finish;
        contents.on('did-finish-load',onLoad);
        contents.on('did-fail-load',onFail);
      });
      // Values are embedded with JSON.stringify so a quote in a credential can never
      // break the call.  The native `value` setter is used so frameworks that listen
      // on `input`/`change` still see the fill.
      const submitted=await view.webContents.executeJavaScript(`(()=>{
        const user=${JSON.stringify(credentials.user)},pass=${JSON.stringify(credentials.pass)};
        const setValue=(el,value)=>{
          if(!el)return false;
          let node=el,descriptor=null;
          while(node&&!(descriptor=Object.getOwnPropertyDescriptor(node,'value')))node=Object.getPrototypeOf(node);
          try{if(descriptor&&descriptor.set)descriptor.set.call(el,value);else el.value=value;}
          catch{return false;}
          el.dispatchEvent(new Event('input',{bubbles:true}));
          el.dispatchEvent(new Event('change',{bubbles:true}));
          return true;
        };
        for(const form of [...document.querySelectorAll('form')]){
          const password=form.querySelector('input[type="password"]');
          if(!password)continue;
          const username=form.querySelector('input[name="user"],input[name="username"],input[name="email"],input[name="login"],input[name="account"],input[type="email"],input[type="text"]');
          if(!username)continue;
          if(!setValue(username,user))return {ok:false,reason:'username_not_settable'};
          if(!setValue(password,pass))return {ok:false,reason:'password_not_settable'};
          const submitter=form.querySelector('button[type="submit"],input[type="submit"]');
          try{
            if(typeof form.requestSubmit==='function')form.requestSubmit(submitter||undefined);
            else if(submitter)submitter.click();
            else form.submit();
          }catch{return {ok:false,reason:'submit_failed'};}
          return {ok:true,form_count:document.querySelectorAll('form').length};
        }
        return {ok:false,reason:'no_login_form'};
      })()`);
      const submitAccepted=submitted?.ok===true;
      if(!submitAccepted)settleLogin('not_submitted');
      const navigation=submitAccepted?await navigationLanded:'not_submitted';
      const deadline=Date.now()+8000;
      let cookiesAfter=cookiesBefore;
      while(Date.now()<deadline){
        cookiesAfter=(await loginSession.cookies.get({url:loginOrigin+'/'})).length;
        if(cookiesAfter>cookiesBefore)break;
        await new Promise(resolve=>setTimeout(resolve,150));
      }
      const loginCookies=await loginSession.cookies.get({url:loginOrigin+'/'});
      const loginPayload=loginCookies.map(cookie=>({name:cookie.name,value:cookie.value,
        domain:cookie.domain,path:cookie.path,secure:cookie.secure,
        http_only:cookie.httpOnly,same_site:cookie.sameSite}));
      const loginResponse=await taskClient.importTaskSession(loginTaskId,
        {mode:'in_app_login',cookies:loginPayload});
      const loginAudit=loginResponse?.audit||{};
      if(loginPayload.length&&!paused&&view?.webContents&&!view.webContents.isDestroyed()){
        try{
          const current=view.webContents.getURL();
          if(inScope(current,loginOrigin))await view.webContents.loadURL(current);
        }catch{}
      }
      // Only counts and the classification leave this handler.
      return {task_id:loginTaskId,simulated_login:true,submitted:submitAccepted,
        submit_reason:submitAccepted?null:String(submitted?.reason||''),
        navigation,form_count:Number(submitted?.form_count||0),
        cookies_before:cookiesBefore,cookies_after:loginPayload.length,
        login_landed:submitAccepted&&loginPayload.length>cookiesBefore,
        observed_cookie_count:loginPayload.length,
        imported_cookie_count:Number(loginAudit.imported_cookie_count||0),
        auth_state:String(loginAudit.auth?.auth_state||'not_observed'),
        session_role_class:String(loginAudit.auth?.session_role_class||'unknown'),
        recorded_event:loginResponse?.recorded_event||null};
    }
    case 'session-profiles': return taskClient.sessionProfiles();
    case 'task-session-import': {
      const taskId=taskClient.id(data?.task_id).slice(1);
      const request=data?.request;
      // The API performs origin scoping and consent enforcement; this side only
      // installs what comes back, then drops the values.
      const response=await taskClient.importTaskSession(taskId,request);
      const origin=String(response?.origin||'');
      const cookies=Array.isArray(response?.cookies)?response.cookies:[];
      let installed=0,verified=0;
      if(cookies.length){
        if(typeof origin!=='string'||!/^https?:\/\/[^\s/]+$/.test(origin))
          throw new Error('会话导入返回的任务来源不合法；未安装任何 cookie');
        const ses=session.fromPartition(taskPartition(taskId));
        const written=await installSessionCookies(ses.cookies,origin,cookies);
        installed=written.installed;
        verified=await countOriginCookies(ses.cookies,origin).catch(()=>0);
        // Apply the session to a page that is already open on this task.
        if(!paused&&browserTaskId===taskId&&activeTask?.id===taskId&&view?.webContents&&!view.webContents.isDestroyed()){
          try{
            const current=view.webContents.getURL();
            if(inScope(current,origin))await view.webContents.loadURL(current);
          }catch{}
        }
      }
      // Deliberately not returning `response`: it carries cookie values.
      const result={...(response?.audit||{}),task_id:taskId,origin,
        installed_cookie_count:installed,verified_cookie_count:verified};
      emit('session-import-state',result);
      return result;
    }
    case 'task-events-retry': {
      if(activeTask&&activeTask.id!==data)throw new Error('当前 Chromium 已绑定另一任务');
      const task=await taskClient.get(data);
      const lane=validateTaskRecord(task),origin=lane==='source_only'?null:supportedTaskOrigin(task);
      if(activeTask&&task.target_origin!==activeTask.target_origin)throw new Error('任务目标与当前绑定不一致');
      if(activeTask)activeTask=task;
      await rememberLastTask(task.id);scope=lane==='source_only'?null:(activeTask?scope:origin);
      startTaskEventStream(task,true);return task;
    }
    case 'task-restore-last': return restoreLastTask();
    // The compact UI (simple-ui) was written against the Tauri host, which ran the
    // browser in a disposable container and could report on its cleanup. The Electron
    // host has no such container: it reports that honestly instead of inventing a
    // "closed" state the user could rely on.
    case 'nav-debug': return {
      scope: String(scope), paused, browserTaskId,
      active_task: activeTask?.id || null,
      view_url: (()=>{ try{ return view?.webContents?.getURL?.() || null; }catch{ return 'destroyed'; } })(),
    };
    case 'isolation-status': return { cleanup_failed: false, supported: false,
      reason: 'electron_host_has_no_container_isolation' };
    case 'isolation-close': return { closed: false, supported: false,
      reason: 'electron_host_has_no_container_isolation' };
    case 'task-service-recover': {
      // The task service is an external process here; re-reading health is the only
      // recovery this host can honestly perform.
      const health = await taskClient.health();
      if (health?.status !== 'ready') throw new Error('task_service_unavailable');
      return { recovered: true, status: health.status };
    }
    case 'task-observations-flush': return flushAllBrowserEvidence();
    case 'http-replay-fields': {
      if(paused||!activeTask||activeTask.status!=='created')
        throw new Error('HTTP 重放字段只允许在活动的未启动任务中读取');
      if(taskWebScope(activeTask))throw new Error('该网站任务处于只读被动模式；HTTP 重放暂不可用');
      if(activeBrowserExecution||activeBrowserHttpExecution||browserInterception?.getState().enabled)
        throw new Error('请先等待浏览器动作结束并关闭请求拦截');
      const taskId=activeTask.id,origin=supportedTaskOrigin(activeTask);
      if(scope!==origin||browserTaskId!==taskId||!targetSession||!view?.webContents||view.webContents.isDestroyed()||
         view.webContents.session!==targetSession)
        throw new Error('当前 Chromium 会话与任务授权范围不一致');
      const requestId=String(data?.request_id||'');
      const row=rows.find(item=>String(item.id)===requestId);
      if(!row)throw new Error('所选 HTTP 请求已过期；请从当前历史重新选择');
      await currentTaskPageOrigin(view.webContents,origin);
      if(String(row.method).toUpperCase()!=='POST'||!Number.isInteger(row.status)||row.status<100||row.status>599)
        return {request_id:requestId,fields:[]};
      return {request_id:requestId,fields:getManualHttpReplay().postFormFields(taskId,requestId)};
    }
    case 'http-replay': {
      if(paused||!activeTask||activeTask.status!=='created')
        throw new Error('HTTP 重放只允许在活动的未启动任务中进行');
      if(taskWebScope(activeTask))throw new Error('该网站任务处于只读被动模式；HTTP 重放暂不可用');
      if(activeBrowserExecution||activeBrowserHttpExecution||browserInterception?.getState().enabled)
        throw new Error('请先等待浏览器动作结束并关闭请求拦截');
      const taskId=activeTask.id,origin=supportedTaskOrigin(activeTask);
      if(scope!==origin||browserTaskId!==taskId||!targetSession||!view?.webContents||view.webContents.isDestroyed()||
         view.webContents.session!==targetSession)
        throw new Error('当前 Chromium 会话与任务授权范围不一致');
      const row=rows.find(item=>String(item.id)===String(data?.request_id));
      if(!row)throw new Error('所选 HTTP 请求已过期；请从当前历史重新选择');
      await currentTaskPageOrigin(view.webContents,origin);
      const replay=await getManualHttpReplay().run({command:data,task:activeTask,row,
        pageUrl:view.webContents.getURL(),session:targetSession,paused});
      let persistence='not_saved';
      if(replay.observation&&activeTask?.id===taskId&&activeTask.status==='created'&&!paused){
        queueBrowserObservation(replay.observation);
        try{await flushAllObservations();persistence='saved';}
        catch{persistence='pending';log('HTTP 重放结果已取得，但观测尚未写入持久任务；没有自动重发请求');}
      }else if(replay.observation&&activeTask?.id!==taskId){
        persistence='task_changed';
      }
      if(persistence!=='saved'&&data?.mode==='baseline')getManualHttpReplay().clearBaselines(taskId,String(data.request_id));
      return {...replay.public,persistence};
    }
    case 'navigate-safe-link': {
      if(!data||typeof data!=='object'||Array.isArray(data)||
         Object.keys(data).sort().join(',')!=='capture_id,link_id,task_id'||
         typeof data.capture_id!=='string'||typeof data.link_id!=='string')
        throw new Error('invalid_safe_navigation_request');
      if(paused||!activeTask||activeTask.status!=='created'||activeTask.id!==taskClient.id(data.task_id).slice(1))
        throw new Error('safe_navigation_candidate_stale');
      if(sourceAnalysisBusy)throw new Error('页面观测尚未结束');
      if(!view?.webContents||view.webContents.isDestroyed?.()||!sourceCapture)
        throw new Error('browser_unavailable');
      const taskId=activeTask.id,origin=supportedTaskOrigin(activeTask);
      const pageUrl=view.webContents.getURL();
      if(!inScope(pageUrl,origin))throw new Error('safe_navigation_candidate_stale');
      const generation=sourceCapture.generation;
      const currentCaptureId=sourceCapture.captureIdForFrame(view.webContents.mainFrame);
      const href=safeNavigationRegistry.resolve({taskId,captureId:data.capture_id,linkId:data.link_id,
        origin,generation,pageUrl,currentCaptureId,taskStatus:activeTask.status,paused,stopped:false});
      sourceAnalysisBusy=true;
      try{
        await flushAllBrowserEvidence();
        if(activeTask?.id!==taskId||activeTask.status!=='created'||paused||
           sourceCapture.generation!==generation||view.webContents.getURL()!==pageUrl)
          throw new Error('safe_navigation_candidate_stale');
        browserVisible=true;view.setVisible(true);
        await loadVisibleSafeLink({contents:view.webContents,url:href,targetOrigin:origin,
          isActive:()=>activeTask?.id===taskId&&activeTask.status==='created'&&!paused});
        if(activeTask?.id!==taskId||activeTask.status!=='created'||paused)
          throw new Error('task_state_changed');
        await flushAllBrowserEvidence();
        const destinationGeneration=sourceCapture.generation;
        const capture=await sourceCapture.capture(origin);
        if(activeTask?.id!==taskId||activeTask.status!=='created'||paused||
           sourceCapture.generation!==destinationGeneration)
          throw new Error('task_state_changed');
        bindSafeNavigationCandidates(taskId,capture,destinationGeneration);
        let result=await taskClient.analyzeBrowserSource(taskId,capture);
        if(activeTask?.id===taskId)activeTask=result.task;
        const captureCurrent=sourceCapture.generation===destinationGeneration&&
          activeTask?.id===taskId&&!paused;
        let responseBinding={captureActive:false,state:'stale_page',task:null};
        if(captureCurrent)responseBinding=await bindResponsePageForCapture(taskId,capture);
        if(responseBinding.task)result.task=responseBinding.task;
        result=await taskClient.runBrowserModelB(taskId,capture);
        if(responseBinding.task)result.task=responseBinding.task;
        result.page_current=sourceCapture.generation===destinationGeneration&&activeTask?.id===taskId;
        result.page_capture_binding_active=responseBinding.captureActive&&
          sourceCapture.captureIdForFrame(view.webContents.mainFrame)===capture.capture_id;
        result.response_page_binding_state=responseBinding.state;
        if(responseBinding.state==='bound')result.response_page_binding_count=1;
        if(result.page_current&&result.page_capture_binding_active)
          rememberVisibleCapture(taskId,capture,destinationGeneration,responseBinding.state);
        const pageContext=currentAgentPageContext(taskId);
        result.agent_navigation_option_count=pageContext?.links.filter(row=>
          row.label_state==='observed'||row.label_state==='truncated').length||0;
        if(activeTask?.id===taskId)activeTask=result.task;
        emit('page-source-analyzed',result);
        log(`DeepSeek 选择 ${data.link_id}；已在同一授权 origin 完成 GET 导航、页面源码观测与候选模型回执；未发送漏洞探针`);
        return {...result,navigation_receipt:{source_capture_id:data.capture_id,
          link_id:data.link_id,capture_id:result.analysis.capture_id,
          classification:'same_origin_get_navigation_and_source_observation_not_vulnerability_evidence'}};
      }finally{sourceAnalysisBusy=false;}
    }
    case 'page-source-model-b':
    case 'page-source-analyze': {
      if(paused)throw new Error('请先恢复浏览器');
      if(!activeTask||activeTask.status!=='created')throw new Error('请先将当前页面绑定到尚未启动的持久任务');
      requireWebsiteTask(activeTask);
      if(sourceAnalysisBusy)throw new Error('当前页面正在分析');
      sourceAnalysisBusy=true;
      const taskId=activeTask.id;
      try{
        await flushAllBrowserEvidence();
        const pageGeneration=sourceCapture.generation;
        const capture=await sourceCapture.capture(activeTask.target_origin);
        if(activeTask?.id!==taskId||paused)throw new Error('任务已切换或暂停，本次采集未提交');
        bindSafeNavigationCandidates(taskId,capture,pageGeneration);
        let result=await taskClient.analyzeBrowserSource(taskId,capture);
        if(activeTask?.id===taskId)activeTask=result.task;
        const captureCurrent=sourceCapture.generation===pageGeneration&&activeTask?.id===taskId&&!paused;
        let responseBinding={captureActive:false,state:'stale_page',task:null};
        if(captureCurrent)responseBinding=await bindResponsePageForCapture(taskId,capture);
        if(responseBinding.task)result.task=responseBinding.task;
        if(kind==='page-source-model-b'){
          // The candidate-model forward is an *extra* receipt: when no local model is registered the
          // route answers 503, and letting that throw discarded a page observation that had already
          // produced a cross-script location.  Degrade honestly instead of failing the whole tool.
          try{
            result=await taskClient.runBrowserModelB(taskId,capture);
            result.model_b_status='observed';
          }catch(error){
            result.model_b_status='unavailable';
            result.model_b_failure=String(error&&error.message||error).slice(0,120);
          }
          if(responseBinding.task)result.task=responseBinding.task;
        }
        result.page_current=sourceCapture.generation===pageGeneration&&activeTask?.id===taskId;
        result.page_capture_binding_active=responseBinding.captureActive&&
          sourceCapture.captureIdForFrame(view.webContents.mainFrame)===capture.capture_id;
        result.response_page_binding_state=responseBinding.state;
        if(responseBinding.state==='bound')result.response_page_binding_count=1;
        if(result.page_current&&result.page_capture_binding_active)
          rememberVisibleCapture(taskId,capture,pageGeneration,responseBinding.state);
        const pageContext=currentAgentPageContext(taskId);
        result.agent_navigation_option_count=pageContext?.links.filter(row=>
          row.label_state==='observed'||row.label_state==='truncated').length||0;
        if(activeTask?.id===taskId)activeTask=result.task;
        emit('page-source-analyzed',result);
        log(result.model_receipt?`Model B 完成 ${result.model_receipt.forward_count} 次真实 CPU forward；候选分数未确认为漏洞`:
          `已分析 ${result.analysis.scripts.length} 个同源脚本；静态表面已写入任务，未执行探针`);
        return result;
      }finally{sourceAnalysisBusy=false;}
    }
    case 'task-target-graph': return taskClient.targetGraph(data);
    case 'interception-status': return browserInterception.getState();
    case 'interception-arm': {
      if(paused)throw new Error('浏览器当前已暂停或停止');
      if(!activeTask||activeTask.status!=='created')throw new Error('先绑定尚未启动的授权任务，才能拦截请求');
      if(taskWebScope(activeTask))throw new Error('该网站任务处于只读被动模式；主动请求拦截与修改暂不可用');
      const origin=supportedTaskOrigin(activeTask);
      if(scope!==origin)throw new Error('浏览器授权范围与当前任务不一致');
      await currentTaskPageOrigin(view?.webContents,origin);
      const state=await browserInterception.arm(origin);log(`已开启任务内 Chromium 请求拦截 · ${origin}`);return state;
    }
    case 'interception-disarm': {
      if(!activeTask||browserInterception.getState().origin!==activeTask.target_origin)throw new Error('拦截会话不属于当前任务');
      await flushInterceptionRecords();
      const state=await browserInterception.disarm({pendingAction:'continue'});
      await flushInterceptionRecords();
      log('已关闭拦截；队列中的同源请求按原样放行，结果已写入当前任务');return state;
    }
    case 'interception-continue':
    case 'interception-drop': {
      if(paused||!activeTask||activeTask.status!=='created'||browserInterception.getState().origin!==activeTask.target_origin)
        throw new Error('任务已暂停、结束或切换；请求不会自动重放');
      if(taskWebScope(activeTask))throw new Error('该网站任务处于只读被动模式；请求拦截动作暂不可用');
      await flushInterceptionRecords();
      const record=kind==='interception-continue'?await browserInterception.continue(data):await browserInterception.drop(data);
      await flushInterceptionRecords();
      log(record.state==='continued'?'已按原样放行拦截请求':record.state==='dropped'?'已丢弃拦截请求':'请求动作结果未知；请查看 HTTP 历史，不要重发');
      return {record,state:browserInterception.getState()};
    }
    case 'interception-edit-path': {
      const intercept=browserInterception.getState();
      if(taskWebScope(activeTask))throw new Error('该网站任务处于只读被动模式；请求修改暂不可用');
      if(data?.confirmed!==true)throw new Error('路径修改需要用户确认');
      if(paused||!activeTask||activeTask.status!=='created'||intercept.origin!==activeTask.target_origin)
        throw new Error('任务已暂停、结束或切换；请求不会自动重放');
      if(scope!==activeTask.target_origin)throw new Error('浏览器范围与当前任务不一致');
      let pageOrigin='';try{pageOrigin=httpTargetURL(view.webContents.getURL()).origin;}catch{}
      if(pageOrigin!==activeTask.target_origin)throw new Error('Chromium 当前页面与任务授权 origin 不一致');
      await flushInterceptionRecords();
      const record=await browserInterception.editGetPathAndContinue(data.id,data.path);
      await flushInterceptionRecords();
      log(record.state==='continued'?'已按确认路径放行一个 GET 请求': '路径修改请求结果未知；请检查 HTTP 历史，不要重发');
      return {record,state:browserInterception.getState()};
    }
    case 'interception-edit-query': {
      const intercept=browserInterception.getState();
      if(taskWebScope(activeTask))throw new Error('该网站任务处于只读被动模式；请求修改暂不可用');
      if(data?.confirmed!==true)throw new Error('查询参数修改需要用户确认');
      if(paused||!activeTask||activeTask.status!=='created'||intercept.origin!==activeTask.target_origin)
        throw new Error('任务已暂停、结束或切换；请求不会自动重放');
      if(scope!==activeTask.target_origin)throw new Error('浏览器范围与当前任务不一致');
      let pageOrigin='';try{pageOrigin=httpTargetURL(view.webContents.getURL()).origin;}catch{}
      if(pageOrigin!==activeTask.target_origin)throw new Error('Chromium 当前页面与任务授权 origin 不一致');
      await flushInterceptionRecords();
      const record=await browserInterception.editGetQueryValueAndContinue(data.id,data.name,data.value);
      await flushInterceptionRecords();
      log(record.state==='continued'?'已按确认值放行一个 GET 查询参数': '查询参数修改请求结果未知；请检查 HTTP 历史，不要重发');
      return {record,state:browserInterception.getState()};
    }
    case 'interception-edit-post-form': {
      const intercept=browserInterception.getState();
      if(taskWebScope(activeTask))throw new Error('该网站任务处于只读被动模式；请求修改暂不可用');
      if(data?.confirmed!==true)throw new Error('POST 表单修改需要用户确认');
      if(paused||!activeTask||activeTask.status!=='created'||intercept.origin!==activeTask.target_origin)
        throw new Error('任务已暂停、结束或切换；请求不会自动重放');
      if(scope!==activeTask.target_origin)throw new Error('浏览器范围与当前任务不一致');
      let pageOrigin='';try{pageOrigin=httpTargetURL(view.webContents.getURL()).origin;}catch{}
      if(pageOrigin!==activeTask.target_origin)throw new Error('Chromium 当前页面与任务授权 origin 不一致');
      await flushInterceptionRecords();
      const record=await browserInterception.editPostFormValueAndContinue(data.id,data.name,data.value);
      await flushInterceptionRecords();
      log(record.state==='continued'?'已按确认值放行一个 POST 表单字段': 'POST 表单修改结果未知；请检查 HTTP 历史，不要重发');
      return {record,state:browserInterception.getState()};
    }
    case 'task-inspect':
    // The compact UI (simple-ui) names this `task-detail` and expects the same
    // { task, events, report } shape that task-inspect already returns.
    case 'task-current': {
      // The audit plugin needs to know which task the window is actually bound to. Without
      // this it fell back to "the newest task in the list", so a model that created its own
      // task silently analysed a different range than the one on screen.
      if(!activeTask) return { task_id: null, bound: false };
      return {
        task_id: activeTask.id,
        bound: true,
        status: activeTask.status ?? null,
        target_origin: activeTask.target_origin ?? null,
      };
    }
    case 'task-detail': {
      const detailId = taskIdFrom(data);
      const task = await taskClient.get(detailId);
      const [events, report] = await Promise.all([
        taskClient.events(detailId, Math.max(0, task.revision - 100)), taskClient.report(detailId)]);
      if(!activeTask||activeTask.id===task.id){
        try{validateTaskRecord(task);await rememberLastTask(task.id);startTaskEventStream(task);startInterruptedRecoveryWatch(task);}
        catch{emit('task-follow-unavailable',{taskId:task.id});}
      }
      return { task, events, report };
    }
    case 'navigate': {
      // The user is driving: let this one through even when the view is frozen.
      if(frozenContents)freezePermitOnce=true;
      setTimeout(()=>{freezePermitOnce=false;},1500);
      const url = new URL(/^https?:\/\//i.test(String(data).trim()) ? String(data).trim() : `http://${String(data).trim()}`);
      enforceManagedTargetScope(url.href, 'navigate');
      paused = false;
      scope = url.origin;
      // The Chromium session attaches asynchronously, so a click right after launch used to reach a
      // missing view and surface a raw TypeError ("reading 'setVisible'") in the browser pane.
      for(let wait=0;wait<40&&!view;wait+=1)await new Promise(r=>setTimeout(r,100));
      if(!view)throw new Error('浏览器面板尚未就绪：请等 Chromium 会话连接后再打开目标');
      browserVisible=true;view.setVisible(true);
      // ERR_ABORTED (-3) 不是失败。
      //
      // 页面在加载过程中自己发起跳转（知乎首页会做一次），或者两次导航挨得太近，
      // Chromium 就把前一个 loadURL 的 promise 以 ERR_ABORTED 拒掉 —— 但页面
      // 明明正在正常加载。把它当错误抛出去，用户看到的是「无法打开：ERR_ABORTED」
      // 压在一条已经渲染好的页面上，比不报还糟。
      //
      // 真正的失败由 did-fail-load 报告，那里已经排除了 -3。
      try{
        await view.webContents.loadURL(url.href);
      }catch(error){
        if(!/-3\b|ERR_ABORTED/.test(String(error?.message||error)))throw error;
      }
      if(activeTask)await rememberBrowserPage(activeTask,url.href);
      recordManagedActivity('client_browser_navigate', { target: url.href, taskId: activeTask?.id, detail: '侧边浏览器导航' });
      log(activeTask&&taskWebScope(activeTask)?'已打开当前任务授权的网站 origin':'已打开授权本地目标');
      return { url: url.href,task_id:activeTask?.id||null };
    }
    case 'bounds': {
      const [w, h] = win.getContentSize();
      traceSmokeStartup('renderer_browser_bounds_received',{x:Number.isFinite(data?.x)?data.x:null,
        y:Number.isFinite(data?.y)?data.y:null,width:Number.isFinite(data?.width)?data.width:null,
        height:Number.isFinite(data?.height)?data.height:null,content_width:w,content_height:h,
        window_visible:win.isVisible(),requested_visible:data?.visible===true});
      const x = Math.max(0, Math.min(w, Math.round(data.x)));
      const y = Math.max(0, Math.min(h, Math.round(data.y)));
      const bounds={ x, y, width: Math.max(0, Math.min(w - x, Math.round(data.width))), height: Math.max(0, Math.min(h - y, Math.round(data.height))) };
      lastBrowserBoundsRequest={...bounds,requestedVisible:Boolean(data.visible),contentWidth:w,contentHeight:h};
      browserVisible=Boolean(data.visible);
      if(view){view.setBounds(bounds);view.setVisible(browserVisible);}
      return true;
    }
    case 'back': if (!paused && view.webContents.navigationHistory.canGoBack()) view.webContents.navigationHistory.goBack(); return true;
    case 'reload': if (!paused && scope) view.webContents.reload(); return true;
    case 'pause': {
      const next = Boolean(data);
      if (next) await flushInterceptionRecords();
      paused = next;
      await browserInterception?.setSuspended(paused);
      if (paused) {
        await flushInterceptionRecords();
        view.webContents.stop(); controller?.abort();
      }
      log(paused ? '已暂停：阻止新浏览器请求并丢弃待处理拦截请求' : '已恢复');
      return { paused };
    }
    case 'stop': {
      const stoppingTask = activeTask;
      const taskId = stoppingTask?.id || null;
      // Signal the durable task as soon as Stop is pressed. The browser and
      // Agent are stopped locally even if the task API cannot confirm cancel.
      const cancellationPromise = cancelTaskOnce(taskClient, stoppingTask);
      paused = true;
      controller?.abort();
      // Revoke the task proxy before anything else settles. Stop must mean "no
      // more traffic", not only "no more UI": this path does not close the
      // proxy, so without revoking it a request that still reached it would be
      // forwarded (measured upstream hits 1 -> 2 across a simulated stop).
      try { await targetProxy?.revoke('task_stopped'); }
      catch { log('任务代理撤销未确认；本机浏览器已停止'); }
      try { view.webContents.stop(); } catch { log('Chromium stop signal could not be confirmed'); }
      try { view.setVisible(false); } catch { log('Chromium hide signal could not be confirmed'); }
      browserVisible = false;
      try { await flushInterceptionRecords(); } catch { log('拦截历史暂未写入任务；停止操作继续，之后可在任务面板重试'); }
      try { await browserInterception?.disarm({pendingAction:'fail'}); }
      catch { log('拦截停止状态未能确认；本机 Chromium 已停止'); }
      try { await flushAllBrowserEvidence(); } catch { log('浏览器/拦截观测仍有未保存批次，可在任务面板重试'); }
      const cancellation = await cancellationPromise;
      if (cancellation.task && activeTask?.id === taskId) activeTask = cancellation.task;
      log('已停止当前浏览器会话；不会启动或重放检测动作');
      return { stopped:true, task_cancellation:{task_id:taskId,
        outcome:cancellation.outcome,task_status:cancellation.task?.status||null} };
    }
    case 'health': {
      if(smokeTaskChatHistory)return {online:false,task_api:{status:'offline',
        planner_contract_status:'current',authorized_scope_api_status:'current'}};
      if(smoke&&process.env.BBA_SMOKE_TASK_REPORT_EXPORT_ONLY==='1')
        return {online:false,task_api:await taskClient.health()};
      if(smoke&&process.env.BBA_SMOKE_OFFLINE_BACKEND==='1')return {online:false,task_api:{status:'not_checked'}};
      const taskApi=await taskClient.health();
      const provider=(taskApi&&taskApi.deepseek_provider)||'loopback_8861';
      if(provider==='public_gateway')
        return {online:true,provider:'public_gateway',task_api:taskApi};
      if(provider==='unconfigured')
        return {online:false,provider:'unconfigured',task_api:taskApi};
      const bridge=await fetch('http://127.0.0.1:8861/health',{signal:AbortSignal.timeout(3000)})
        .then(response=>({online:response.ok})).catch(()=>({online:false}));
      return {online:bridge.online,provider:'loopback_8861',task_api:taskApi};
    }
    case 'deepseek-agent-plan': {
      if(paused)throw new Error('任务已暂停');
      if(controller)throw new Error('请等待当前回复结束');
      if(!data||typeof data!=='object'||Array.isArray(data)||Object.keys(data).sort().join(',')!=='messages,task_id')
        throw new Error('无效 DeepSeek 计划请求');
      const taskId=taskClient.id(data.task_id).slice(1);
      if(!activeTask||activeTask.id!==taskId||activeTask.status==='cancelled')
        throw new Error('DeepSeek 计划必须绑定当前任务');
      const lane=validateTaskRecord(activeTask);
      if(lane!=='source_only')await flushAllBrowserEvidence();
      const pageContext=lane==='source_only'?null:currentAgentPageContext(taskId);
      const messages=appendAgentPageContext(boundedChatMessages(data.messages),pageContext);
      controller=new AbortController();
      try{
        const result=await taskClient.deepseekPlan(taskId,{turn_id:randomUUID(),messages},{signal:controller.signal});
        const plan=result?.plan;
        if(!validAgentPlan(plan))
          throw new Error('DeepSeek 计划未通过本机动作合同');
        if(activeTask?.id===taskId)activeTask=result.task;
        emit('deepseek-agent-plan-receipt',{taskId,receipt:result.receipt});
        log(plan.decision==='call_tool'?(plan.tool==='navigate_safe_link'
          ?'DeepSeek 选择一个已观测同源 GET 候选；等待当前页面映射复核'
          :plan.tool==='run_authorized_preflight'
            ?'DeepSeek 选择授权本地预检；等待 fresh 页面、模型回执与 adapter preflight'
            :plan.tool==='query_source_candidates'
              ?'DeepSeek 选择读取当前源码快照的一页去标识化候选；等待任务服务复核快照绑定'
            :'DeepSeek 提议读取页面/HTTP 观测；等待任务内适配器复核')
          :'DeepSeek 返回提问/回答；没有工具执行');
        const labelCount=pageContext?.links.filter(row=>
          row.label_state==='observed'||row.label_state==='truncated').length||0;
        if(labelCount)log(`本次 DeepSeek 页面规划临时使用 ${labelCount} 个脱敏同源链接名称；没有发送脚本、链接地址或表单值`);
        return {...result,agent_page_context:labelCount?{capture_id:pageContext.capture_id,
          visible_label_count:labelCount,delivered_to_planner:true}:null};
      }finally{controller=null;}
    }
    case 'deepseek-agent-tool-result': {
      if(!data||typeof data!=='object'||Array.isArray(data)||!['completed','failed'].includes(data.status)||
         !['analyze_current_page','inspect_http_history','navigate_safe_link','query_source_candidates','run_authorized_preflight'].includes(data.tool_name))
        throw new Error('无效 Agent 工具结果');
      const keys=Object.keys(data).sort().join(',');
      const expectedKeys=data.status==='completed'
        ?(['analyze_current_page','run_authorized_preflight'].includes(data.tool_name)?'capture_id,status,task_id,tool_name,turn_id':
          data.tool_name==='navigate_safe_link'?'capture_id,link_id,source_capture_id,status,task_id,tool_name,turn_id':
            data.tool_name==='query_source_candidates'?'limit,offset,selection_sha256,status,task_id,tool_name,turn_id':
            'status,task_id,tool_name,turn_id')
        :(data.tool_name==='navigate_safe_link'?'failure_class,link_id,source_capture_id,status,task_id,tool_name,turn_id':
          data.tool_name==='query_source_candidates'?'failure_class,limit,offset,selection_sha256,status,task_id,tool_name,turn_id':
            'failure_class,status,task_id,tool_name,turn_id');
      if(keys!==expectedKeys)
        throw new Error('无效 Agent 工具结果字段');
      const taskId=taskClient.id(data.task_id).slice(1);
      if(activeTask?.id!==taskId)throw new Error('Agent 工具回执与当前任务不匹配');
      if(data.tool_name==='inspect_http_history'){
        if(paused||activeTask.status!=='created')throw new Error('任务状态已变化，取消 HTTP 历史检查');
        await flushAllBrowserEvidence();
      }
      const receipt={turn_id:data.turn_id,status:data.status,tool_name:data.tool_name};
      if(data.status==='completed')receipt.capture_id=data.capture_id;
      else receipt.failure_class=data.failure_class;
      if(data.tool_name==='navigate_safe_link'){
        receipt.source_capture_id=data.source_capture_id;
        receipt.link_id=data.link_id;
      }
      if(data.tool_name==='query_source_candidates'){
        receipt.selection_sha256=data.selection_sha256;
        receipt.offset=data.offset;
        receipt.limit=data.limit;
      }
      const result=await taskClient.recordAgentToolResult(taskId,receipt);
      if(activeTask?.id===taskId)activeTask=result.task;
      return result;
    }
    case 'task-run-authorized-preflight': {
      if(!data||typeof data!=='object'||Array.isArray(data)||
         Object.keys(data).sort().join(',')!=='task_id,turn_id')
        throw new Error('无效授权预检请求');
      const taskId=taskClient.id(data.task_id).slice(1);
      if(activeTask?.id!==taskId)throw Object.assign(new Error('task_state_changed'),{code:'task_state_changed'});
      return runAuthorizedVisiblePreflight(taskId,data.turn_id);
    }
    // Diagnostic seam for probes: make the *view* try to navigate and report what happened.
    // It changes nothing by itself; the probe decides whether the view was frozen first.
    // Read-only geometry check: the embedded view is positioned by the main process, so comparing
    // its real bounds with the slot the page reserves is the only way to tell "wrong place" apart
    // from "painted but not captured".
    case 'browser-view-probe': {
      const rect=await win.webContents.executeJavaScript(`(() => {
        const el=document.querySelector('#browser-slot');
        if(!el)return null;
        const r=el.getBoundingClientRect();
        return {x:Math.round(r.x),y:Math.round(r.y),width:Math.round(r.width),height:Math.round(r.height)};
      })()`).catch(()=>null);
      const alive=Boolean(view&&view.webContents&&!view.webContents.isDestroyed());
      return {slot:rect,bounds:alive?view.getBounds():null,
        visible:alive?view.getVisible():null,
        url:alive?view.webContents.getURL():null,
        last_request:lastBrowserBoundsRequest||null};
    }
    case 'page-freeze-probe': {
      const target=view&&view.webContents&&!view.webContents.isDestroyed()?view.webContents:null;
      if(!target)throw new Error('浏览器面板尚未就绪');
      const before=target.getURL();
      try{await target.executeJavaScript("try{location.href='/bba-freeze-probe'}catch(e){}",true);}
      catch{/* the block is the expected outcome */}
      await new Promise(resolve=>setTimeout(resolve,900));
      return {before,after:target.getURL(),blocked:freezeBlocked,
        frozen:Boolean(frozenContents&&!frozenContents.isDestroyed()),
        stayed:before===target.getURL()};
    }
    case 'page-freeze': {
      if(data?.status)return pageFreezeState();
      return setPageFreeze(Boolean(data?.enabled));
    }
    case 'workspace-get': {
      return {path:agentWorkspace(),source:workspaceSource()};
    }
    case 'workspaces-list': {
      const list=readWorkspaces();
      // A workspace whose folder is gone is reported, not silently dropped: the evidence it
      // held is still referenced by tasks, and hiding it would look like data loss.
      const fs=require('node:fs');
      const entries=list.map(w=>({...w,exists:fs.existsSync(w.path)}));
      const normalise=value=>{
        const resolved=path.resolve(value);
        return process.platform==='win32'?resolved.toLowerCase():resolved;
      };
      const matches=entries.filter(w=>w.exists&&normalise(w.path)===normalise(agentWorkspace()));
      return {workspaces:entries,current_workspace_id:matches.length===1?matches[0].id:null};
    }
    case 'workspace-create': {
      const picked=await require('electron').dialog.showOpenDialog(win,{
        title:'选择工作区文件夹',properties:['openDirectory','createDirectory'],
        defaultPath:agentWorkspace()});
      if(picked.canceled||!picked.filePaths[0])return {canceled:true};
      const folder=picked.filePaths[0];
      const path=require('node:path');
      const list=readWorkspaces();
      if(list.some(w=>w.path===folder))return {canceled:false,duplicate:true,workspace:list.find(w=>w.path===folder)};
      const workspace={id:require('node:crypto').randomUUID(),
        name:path.basename(folder)||'工作区',path:folder,targets:[],
        created_at:Math.floor(Date.now()/1000)};
      list.push(workspace);
      writeWorkspaces(list);
      return {canceled:false,workspace};
    }
    case 'workspace-attach-task': {
      // File a task under a workspace. Kept separate from task-create on purpose: that
      // action has a strict field whitelist that guards what a task may be created with,
      // and widening it to carry a filing decision would blur a security boundary.
      const wsId=String((data&&data.workspace_id)||'');
      const taskId=String((data&&data.task_id)||'');
      if(!wsId||!taskId)throw new Error('缺少工作区或任务');
      const list=readWorkspaces();
      if(!list.some(w=>w.id===wsId))throw new Error('工作区不存在');
      const response=await taskClient.attachWorkspace(taskClient.id(taskId).slice(1),wsId);
      return {task_id:taskId,workspace_id:wsId,attached:response?.attached===true};
    }
    case 'workspace-bind-target': {
      // One workspace, many targets. The target is recorded on the workspace, not on the
      // task, because the question "what has this folder been used to investigate" is the
      // one a reviewer asks.
      const wsId=String((data&&data.workspace_id)||'');
      const target=String((data&&data.target)||'').trim();
      if(!wsId)throw new Error('缺少工作区');
      let origin='';
      try{origin=new URL(target).origin;}catch{throw new Error('目标地址无效');}
      const list=readWorkspaces();
      const workspace=list.find(w=>w.id===wsId);
      if(!workspace)throw new Error('工作区不存在');
      workspace.targets=Array.isArray(workspace.targets)?workspace.targets:[];
      if(!workspace.targets.includes(origin))workspace.targets.push(origin);
      writeWorkspaces(list);
      return {workspace};
    }
    case 'workspace-update': {
      const wsId=String((data&&data.id)||'').trim();
      if(!wsId)throw new Error('缺少工作区');
      const list=readWorkspaces();
      const workspace=list.find(w=>w.id===wsId);
      if(!workspace)throw new Error('工作区不存在');
      if(data&&Object.prototype.hasOwnProperty.call(data,'name')){
        const name=String(data.name||'').trim().slice(0,80);
        if(!name)throw new Error('项目名称不能为空');
        workspace.name=name;
      }
      if(data&&Array.isArray(data.targets)){
        const nextTargets=[];
        for(const raw of data.targets){
          const text=String(raw||'').trim();
          if(!text)continue;
          let parsed;
          try{parsed=new URL(text);}catch{throw new Error('目标地址无效');}
          if(!['http:','https:'].includes(parsed.protocol))throw new Error('目标地址仅支持 HTTP/HTTPS');
          if(!nextTargets.includes(parsed.origin))nextTargets.push(parsed.origin);
        }
        workspace.targets=nextTargets;
      }
      writeWorkspaces(list);
      return {workspace};
    }
    case 'workspace-delete': {
      const wsId=String((data&&data.id)||'').trim();
      if(!wsId)throw new Error('缺少工作区');
      const list=readWorkspaces();
      const next=list.filter(w=>w.id!==wsId);
      if(next.length===list.length)return {deleted:false,missing:true,id:wsId};
      writeWorkspaces(next);
      return {deleted:true,id:wsId};
    }
    case 'workspace-choose': {
      const picked=await require('electron').dialog.showOpenDialog(win,{
        title:'选择 Agent 工作区',properties:['openDirectory','createDirectory'],
        defaultPath:agentWorkspace()});
      if(picked.canceled||!picked.filePaths[0])return {canceled:true,path:agentWorkspace()};
      const folder=picked.filePaths[0];
      try{require('node:fs').writeFileSync(workspaceFile(),JSON.stringify({path:folder}),'utf8');}
      catch{/* a read-only profile still gets this session's choice */}
      agentWorkspaceCache=folder;
      return {canceled:false,path:folder,source:'chosen'};
    }
    case 'capture-page-source': {
      // Record the page's own bytes against the task.
      //
      // This used to be a second, independent implementation: it read <script src> from the
      // DOM and fetched each one through the page, keeping only same-origin URLs. On a real
      // site that is the wrong half. sspai.com serves 18 scripts and 13 of them come from
      // post.sspai.com / cdn-static.sspai.com, so the old path returned
      // `no_same_origin_script` with omitted=14 -- the page looked like it had no
      // JavaScript at all, and every downstream finding that needs source bytes
      // (open redirect, prototype pollution, sink flow) was unreachable.
      //
      // `source-capture.cjs` already does this correctly: it reads what Chromium already
      // parsed via CDP, admits cross-origin scripts with their provenance in
      // `external_scripts`, and keeps the same-origin ones under their real paths. So this
      // case now delegates instead of reimplementing. One collector, one set of rules.
      const capTaskId = taskIdFrom(data);
      const capTask = await taskClient.get(capTaskId);
      if (!capTask || capTask.status !== 'created') throw new Error('任务状态不允许抓取页面源码');
      if (!sourceCapture) throw new Error('调查浏览器不可用');
      const capOrigin = String(capTask.target_origin || '');
      if (!capOrigin) throw new Error('任务没有目标来源');

      const capGeneration = sourceCapture.generation;
      const capture = await sourceCapture.capture(capOrigin);
      if (sourceCapture.generation !== capGeneration)
        throw new Error('页面在抓取过程中发生了变化，请重试');

      let capAnalysis = null;
      let capError = null;
      try {
        // A 300KB bundle takes the analyser several seconds to parse, and the default 5s
        // request budget expired on it -- the capture was collected and then thrown away.
        // Give the analysis its own budget instead of inheriting the short one.
        capAnalysis = await taskClient.request('POST', `/${capTaskId}/source-analysis`,
          capture, 120000);
      } catch (error) {
        capError = String(error && error.message || error).slice(0, 200);
      }

      const capScripts = Array.isArray(capture.scripts) ? capture.scripts : [];
      const capExternal = Array.isArray(capture.external_scripts) ? capture.external_scripts : [];
      return {
        state: capError ? 'analysis_not_recorded' : 'recorded',
        task_id: capTaskId,
        target_origin: capOrigin,
        capture_id: capture.capture_id,
        script_count: capScripts.length,
        external_script_count: capExternal.length,
        omitted_script_count: Number(capture.omitted_script_count) || 0,
        script_paths: capScripts.map(row => row.path).slice(0, 12),
        error: capError,
      };
    }

    case 'drive-xss-probe': {
      // Drive the page with an XSS payload and report whether it actually executed.
      //
      // The prototype-pollution probe asks "did a key become inheritable". That question has
      // no meaning for a page whose sink is innerHTML: kongfz's search-history template writes
      // `data-word="{{! item.word }}"` unescaped, so the effect is an attribute break-out and
      // an event handler, not a prototype key. Measuring it needs a different oracle.
      //
      // The oracle is a canary: before submitting, define a uniquely named global that the
      // payload must call. If the canary fires, the payload ran as script. If it does not,
      // either the sink is safe or the payload never reached it -- and the reply says which
      // by reporting whether the payload text is present in the DOM at all.
      const xssTaskId = taskIdFrom(data);
      const xssTask = await taskClient.get(xssTaskId);
      if (!xssTask || xssTask.status !== 'created') throw new Error('任务状态不允许驱动页面');
      const xssContents = view?.webContents;
      if (!xssContents || xssContents.isDestroyed?.()) throw new Error('调查浏览器不可用');

      const rawPayload = String((data && data.payload) || '');
      if (!rawPayload) throw new Error('缺少要提交的载荷');
      // A canary name that cannot collide with page globals.
      const canary = '__bbaXss' + Math.random().toString(36).slice(2, 10);
      // The caller writes `__CANARY__` where the payload should call the canary; the real name
      // is only known here, so the substitution happens here. A payload without the token is
      // still submitted -- it just cannot prove execution, and the reply will say
      // `present_not_executed` rather than claiming a finding.
      const payload = rawPayload.split('__CANARY__').join(canary);
      const fieldSelector = String((data && data.field) || '');

      // Start from a clean page. A previous drive leaves its payload in the URL, and a site
      // that answers Bad Request for that URL then has no input field at all -- which read as
      // "page not drivable" when the real cause was the last run's leftovers.
      // Start from a clean page, then wait until the page is actually usable.
      //
      // Two separate failures lived here. First, a previous drive left its payload in the URL
      // and the site answered Bad Request, so the next run found no input field. Second -- and
      // this is the one that made results flicker -- the wait only ran when a reload happened.
      // A page already on the right URL skipped the wait entirely and the trigger fired before
      // the 300KB bundle had defined `doT`, which read as "no renderer" on a page that had one.
      // The wait is now unconditional and its outcome is reported back as `page_ready`.
      const cleanOrigin = String(xssTask.target_origin || '');
      let pageReady = null;
      if (cleanOrigin) {
        try {
          const current = xssContents.getURL();
          // Reload only when the page is actually unusable. Reloading on every drive sent a
          // fresh request to the site each time, and kongfz rate-limits: the second run in a
          // row got `Forbidden`, which then read as "no input field" and looked like a tool
          // bug. A page that is already the right origin and has its DOM is left alone.
          let needsReload = !current
            || current.split('?')[0].replace(/\/$/, '') !== cleanOrigin.replace(/\/$/, '');
          if (!needsReload) {
            let health = null;
            try {
              health = await xssContents.executeJavaScript(
                `({ inputs: document.querySelectorAll('input').length,
                    body_len: (document.body && document.body.innerHTML || '').length,
                    text: (document.body && document.body.textContent || '').trim().slice(0, 40) })`,
                true);
            } catch { needsReload = true; }
            // A 75-byte body is the site's own error page, not a drivable document.
            if (health && (health.body_len < 500 || health.inputs === 0)) needsReload = true;
          }
          if (needsReload) await xssContents.loadURL(cleanOrigin + '/');
          // Poll until the bundle has run, and keep a timeline. The old loop gave up after
          // 20s with nothing but `dot: undefined`, which cannot tell a slow load from a
          // blocked one. The timeline makes the difference visible in the reply.
          const timeline = [];
          const startedAt = Date.now();
          const deadline = startedAt + 45000;
          for (;;) {
            let probe = null;
            try {
              probe = await xssContents.executeJavaScript(
                `({ state: document.readyState,
                    dot: typeof window.doT,
                    jq: typeof window.jQuery,
                    scripts: document.querySelectorAll('script[src]').length,
                    body_len: (document.body && document.body.innerHTML || '').length,
                    bundle: (function(){
                      var rows = performance.getEntriesByType('resource');
                      var hit = null;
                      for (var i = 0; i < rows.length; i++) {
                        if (rows[i].name.indexOf('Index_index_index_page') !== -1) { hit = rows[i]; break; }
                      }
                      return hit ? { bytes: hit.transferSize, ms: Math.round(hit.duration),
                                     encoded: hit.encodedBodySize } : null;
                    })() })`,
                true);
            } catch (error) {
              probe = { error: String(error && error.message || error).slice(0, 60) };
            }
            pageReady = probe || pageReady;
            timeline.push({ at: Date.now() - startedAt, ...(probe || {}) });
            // Keep the timeline bounded: a 45s poll at 400ms would otherwise hold 112 rows.
            if (timeline.length > 24) timeline.shift();
            if (probe && probe.state === 'complete' && probe.dot !== 'undefined') break;
            if (Date.now() > deadline) break;
            await new Promise(r => setTimeout(r, 400));
          }
          if (pageReady && typeof pageReady === 'object') {
            pageReady.timeline = timeline;
            pageReady.waited_ms = Date.now() - startedAt;
            // The page's own <script> tag can be left unexecuted even when the bundle was
            // fetched: a request that was cancelled once and admitted later does not re-run
            // its tag. Measured here -- the bundle arrived (encodedBodySize 18452) and `doT`
            // stayed undefined for 45s, while appending the same URL by hand executed it at
            // once. So when the marker is still missing, inject the bundle the way the page
            // would have, and say that we did.
            if (pageReady && pageReady.dot === 'undefined') {
              const reinjected = await xssContents.executeJavaScript(
                `(function(){
                  var main = null;
                  var tags = Array.prototype.slice.call(document.querySelectorAll('script[src]'));
                  for (var i = 0; i < tags.length; i++) {
                    if (tags[i].src.indexOf('Index_index_index_page') !== -1) { main = tags[i].src; break; }
                  }
                  if (!main) return { ok: false, reason: 'bundle_tag_missing' };
                  var s = document.createElement('script');
                  s.src = main;
                  document.head.appendChild(s);
                  return { ok: true, src: main.slice(0, 80) };
                })()`,
                true).catch(() => null);
              if (reinjected && reinjected.ok) {
                const reinjectDeadline = Date.now() + 15000;
                for (;;) {
                  let after = null;
                  try {
                    after = await xssContents.executeJavaScript(
                      `({ dot: typeof window.doT, jq: typeof window.jQuery,
                          scripts: document.querySelectorAll('script[src]').length })`,
                      true);
                  } catch { /* mid-navigation */ }
                  if (after && after.dot !== 'undefined') {
                    pageReady = { ...pageReady, ...after, reinjected: true };
                    break;
                  }
                  if (Date.now() > reinjectDeadline) {
                    pageReady = { ...pageReady, reinjected: 'still_missing_after_inject' };
                    break;
                  }
                  await new Promise(r => setTimeout(r, 300));
                }
              } else {
                pageReady = { ...pageReady, reinjected: reinjected ? reinjected.reason : 'inject_failed' };
              }
            }
          }
        } catch (error) {
          pageReady = { error: String(error && error.message || error).slice(0, 120) };
        }
      }

      const xssDebugger = xssContents.debugger;
      const xssAttached = Boolean(xssDebugger && xssDebugger.isAttached && xssDebugger.isAttached());
      try {
        if (xssDebugger && !xssAttached) xssDebugger.attach('1.3');
        // Collect what the page itself reported while it loaded. When a bundle downloads and
        // then never runs, the reason is almost always in here -- a syntax error, a CSP
        // refusal, a thrown exception -- and without it the only symptom is `dot: undefined`.
        const pageErrors = [];
        try {
          xssDebugger.on('message', (_event, method, params) => {
            if (method === 'Runtime.exceptionThrown') {
              const d = params && params.exceptionDetails;
              pageErrors.push({ kind: 'exception',
                text: String((d && (d.exception && d.exception.description || d.text)) || '').slice(0, 240),
                url: String((d && d.url) || '').slice(0, 120),
                line: d && d.lineNumber });
            } else if (method === 'Network.responseReceived') {
              const r = params && params.response;
              if (r && /Index_index_index_page/.test(String(r.url || ''))) {
                pageErrors.push({ kind: 'bundle_response', status: r.status,
                  mime: String(r.mimeType || ''), encoded: r.encodedDataLength,
                  fromDisk: r.fromDiskCache === true, fromMem: r.fromMemoryCache === true,
                  url: String(r.url || '').slice(0, 120) });
              }
            } else if (method === 'Network.loadingFailed') {
              const f = params || {};
              pageErrors.push({ kind: 'load_failed', err: String(f.errorText || ''),
                blocked: String(f.blockedReason || ''), type: String(f.type || '') });
            } else if (method === 'Log.entryAdded') {
              const e = params && params.entry;
              if (e && (e.level === 'error' || e.level === 'warning')) {
                pageErrors.push({ kind: 'log', level: e.level,
                  text: String(e.text || '').slice(0, 240),
                  url: String(e.url || '').slice(0, 120) });
              }
            }
            if (pageErrors.length > 20) pageErrors.shift();
          });
          await xssDebugger.sendCommand('Log.enable').catch(() => {});
          // Track the bundle's own network outcome. `bundle.bytes` in the timeline came from
          // the page's Resource Timing, which reports what the renderer *received*; this
          // reports what the browser *did* with it -- status, mime, and any load failure.
          try {
            await xssDebugger.sendCommand('Network.enable').catch(() => {});
          } catch { /* optional */ }
        } catch { /* diagnostics are optional; the drive still runs */ }
        const xssEval = async expression => {
          const result = await xssDebugger.sendCommand('Runtime.evaluate', {
            expression, returnByValue: true, awaitPromise: true });
          return result?.result?.value;
        };

        // 1) Install the canary before anything is submitted.
        await xssEval(`(function(){ window[${JSON.stringify(canary)}] = 0; return true })()`);

        // 2) Find a field to type into, same ranking the pollution probe uses.
        const xssShape = await xssEval(`(function(){
          var sel = ${JSON.stringify(fieldSelector)};
          if (sel) {
            var direct = document.querySelector(sel);
            if (direct) return { id: direct.id || '', name: direct.name || '', via: 'selector' };
          }
          var nodes = Array.prototype.slice.call(document.querySelectorAll('input,textarea'));
          var usable = nodes.filter(function(n){
            var t = String(n.type || 'text').toLowerCase();
            if (t === 'hidden' || t === 'submit' || t === 'button' || t === 'reset') return false;
            return n.offsetParent !== null || n.getClientRects().length > 0;
          });
          if (!usable.length) return null;
          var first = usable[0];
          return { id: first.id || '', name: first.name || '', via: 'ranked' };
        })()`);
        if (!xssShape) {
          // Say what the browser is actually showing. "no_input_field" alone sent the operator
          // looking for a bug in the page when the real cause was a blank or error document.
          const diag = await xssEval(`(function(){
            return {
              url: location.href,
              title: document.title,
              ready_state: document.readyState,
              input_count: document.querySelectorAll('input').length,
              body_len: (document.body && document.body.innerHTML || '').length,
              body_head: (document.body && document.body.innerHTML || '').slice(0, 200)
            };
          })()`);
          return { state: 'page_not_drivable', task_id: xssTaskId,
            detail: { reason: 'no_input_field', page: diag } };
        }

        // 2b) Some sinks are not fed by the form at all. kongfz renders its search history from
        // localStorage through a doT template with an unescaped `{{! item.word }}`, so the
        // payload has to be planted where that renderer reads from and the renderer has to be
        // asked to run. `seed` does the planting; `trigger` does the asking.
        // When the caller does not know which storage key the page reads from, look at what
        // the page has already written. A sink fed from storage always leaves a key behind
        // once the page has run, and guessing the name is how a drive reports `not_present`
        // on a page that is in fact vulnerable.
        let storageKeys = null;
        if (data && data.discover_storage === true) {
          storageKeys = await xssEval(`(function(){
            var out = { local: [], session: [] };
            try {
              for (var i = 0; i < localStorage.length; i++) {
                var k = localStorage.key(i);
                var v = localStorage.getItem(k) || '';
                out.local.push({ key: k, bytes: v.length, head: v.slice(0, 80) });
              }
            } catch (e) {}
            try {
              for (var j = 0; j < sessionStorage.length; j++) {
                var k2 = sessionStorage.key(j);
                var v2 = sessionStorage.getItem(k2) || '';
                out.session.push({ key: k2, bytes: v2.length, head: v2.slice(0, 80) });
              }
            } catch (e) {}
            return out;
          })()`);
        }

        // An empty result is not "this page has no storage sink". A page that renders from
        // storage only writes the key once something has been searched, so a fresh visit
        // lists nothing -- and a caller reading that as "no storage path" gives up on the
        // exact sink that is there. Say what the empty list means, and name the keys the
        // page's own scripts read, so the next call has something to try.
        // A sink fed from a template is not fed from a form, and the caller cannot know the
        // storage key the page's own bundle uses -- that name lives in 300KB of minified
        // code. What the caller *can* name is the template: it is in the served HTML, it has
        // an id, and its shape says which fields it reads.
        //
        // So when `template_selector` is given, read the template, pull the field names out
        // of its interpolation tags, and build the seed value from them. The payload goes
        // into every text field the template renders, so whichever one reaches the sink
        // carries it.
        let templateHint = null;
        let templateSeed = null;
        const templateSelector = data && typeof data.template_selector === 'string'
          ? data.template_selector : '';
        if (templateSelector) {
          // `String.raw` keeps the regex backslashes intact: inside a plain template literal
          // `\{` collapses to `{`, which silently turns the pattern into a literal match and
          // is why the first version found `index` but missed every `{{! }}` tag.
          // `String.raw` keeps the regex backslashes intact, but it also stops `${}` from
          // being evaluated -- so the selector is spliced in with a plain concatenation
          // before the raw template is built.
          const selLiteral = JSON.stringify(templateSelector);
          // One template literal, with the regex backslashes doubled so the literal keeps
          // them. `String.raw` was tried and rejected: it also freezes `${}`, which the
          // selector needs. An array of strings was tried and rejected: escaping every line
          // to build it turned `\{` into `\\{` and the patterns stopped matching.
          templateHint = await xssEval(`(function(){
            var el = document.querySelector(${JSON.stringify(templateSelector)});
            if (!el) return { ok: false, reason: 'template_not_found' };
            var tpl = el.innerHTML || el.textContent || '';
            var all = Array.from(tpl.matchAll(/\\{\\{[=!]\\s*([a-zA-Z_$][\\w$]*(?:\\.[a-zA-Z_$][\\w$]*)*)\\s*\\}\\}/g));
            var rawOnly = Array.from(tpl.matchAll(/\\{\\{!\\s*([a-zA-Z_$][\\w$]*(?:\\.[a-zA-Z_$][\\w$]*)*)\\s*\\}\\}/g));
            var leaf = function (p) { var a = p.split('.'); return a[a.length - 1]; };
            var fields = [], seen = {};
            all.forEach(function (m) {
              var n = leaf(m[1]);
              if (!seen[n]) { seen[n] = 1; fields.push(n); }
            });
            var rawFields = rawOnly.map(function (m) { return leaf(m[1]); });
            var loopMatch = /\\{\\{~\\s*(it(?:\\.[a-zA-Z_$][\\w$]*)+)\\s*:\\s*([a-zA-Z_$][\\w$]*)/.exec(tpl);
            var keys = [], seenK = {};
            var parts = tpl.split('it.');
            for (var i = 1; i < parts.length; i++) {
              var mm = /^[a-zA-Z_$][\\w$]*/.exec(parts[i]);
              if (mm && !seenK[mm[0]]) { seenK[mm[0]] = 1; keys.push(mm[0]); }
            }
            return { ok: true, template_len: tpl.length,
                     fields: fields.slice(0, 20),
                     unescaped_fields: rawFields.slice(0, 10),
                     loop_source: loopMatch ? loopMatch[1] : null,
                     loop_item: loopMatch ? loopMatch[2] : null,
                     root_keys: keys };
          })()`);

          // Build a seed value shaped like the template's iterated item. Every string field
          // gets the payload; the container is an array because the templates that render a
          // list iterate one.
          if (templateHint && templateHint.ok) {
            // Only the fields the template renders UNESCAPED carry the payload. Every other
            // field is structural: the template reads it to pick a branch or to index a
            // config map, and a payload there breaks the render before it reaches the sink.
            //
            // Measured: filling every field made the template evaluate
            // `it.searchWordUIConfigMap[item.wordType].icon` with wordType set to the
            // payload, so the throw was `Cannot read properties of undefined (reading
            // '<payload>')` -- the sink was never reached and the drive looked clean.
            const raw = new Set(templateHint.unescaped_fields || []);
            const item = {};
            for (const name of (templateHint.fields || [])) {
              item[name] = raw.has(name) ? payload : '';
            }
            // Some templates index a config map by one of the item's fields. Give that map
            // an entry for the value the field now holds, or the lookup returns undefined
            // and the render throws.
            const cfg = {};
            for (const name of (templateHint.fields || [])) cfg[item[name]] = { icon: '', prefix: '', suffix: '', useLinkIcon: false };
            templateSeed = {
              value: JSON.stringify([item]),
              fields: templateHint.fields || [],
              unescaped_fields: templateHint.unescaped_fields || [],
              item,
              config_map: cfg,
            };
          }

          // Build the trigger here, in Node, not inside the page-evaluated string.
          // Composing it there meant nesting escapes three deep (a JS string inside a
          // template literal inside another template literal), and every attempt at it
          // broke the surrounding probe instead of producing the trigger. The page only
          // needs the finished source; assembling it is ordinary string work.
          if (templateHint && templateHint.ok && templateHint.loop_source) {
            const parts = String(templateHint.loop_source).split('.').slice(1);
            let nest = 'list';
            for (let i = parts.length - 1; i >= 0; i--) nest = '{' + parts[i] + ':' + nest + '}';
            const sink = JSON.stringify(templateSelector);
            const keyExpr = 'JSON.parse(localStorage.getItem(SEED_KEY) || "[]")';
            // The template reads more than the iterated list: it also indexes
            // `searchWordUIConfigMap[item.wordType]` and reads `isLogin`. Handing it only
            // `{data:{historyList:list}}` made that lookup throw before the sink was
            // written. The root keys come from the template's own `it.*` paths, so the
            // object is built from what the template actually asks for.
            const rootKeys = templateHint.root_keys || [];
            // `data` is the container the loop reads from, so it has to carry the seeded
            // list under the loop's own key. Building it as `data: {}` dropped the list and
            // the template iterated nothing -- a render that produces no sink write looks
            // exactly like a page that escaped the value.
            const loopParts = String(templateHint.loop_source || '').split('.').slice(1);
            const loopKey = loopParts.length ? loopParts[loopParts.length - 1] : 'historyList';
            const rootLiteral = '{' + rootKeys.map(function (k) {
              if (k === 'searchWordUIConfigMap' || k === 'searchWordTagUIConfigMap') {
                return k + ': ' + JSON.stringify(templateSeed.config_map || {});
              }
              if (k === 'isLogin') return 'isLogin: false';
              if (k === 'data') return 'data: {' + loopKey + ': list}';
              return k + ': {}';
            }).join(', ') + '}';
            templateHint.trigger_template =
              '() => {'
              + ' var tplEl = document.querySelector(' + sink + ');'
              + ' if (!tplEl) throw new Error("template_missing");'
              + ' if (typeof doT === "undefined") throw new Error("doT_missing");'
              + ' var fn = doT.template(tplEl.innerHTML);'
              + ' var list = ' + keyExpr + ';'
              + ' var root = ' + rootLiteral + ';'
              + ' var html = fn(root);'
              + ' var box = tplEl.parentElement || document.body;'
              + ' if (window.jQuery) window.jQuery(box).html(html); else box.innerHTML = html;'
              + ' }';
            templateHint.trigger_note =
              'Replace SEED_KEY with the storage key you seeded. The nesting is derived '
              + 'from the template: ' + templateHint.loop_source + ' -> ' + nest + '.';
          }
        }

        // A template-derived seed fills in what the caller could not know: the value shape.
        // The caller still supplies the storage key, because that name is a property of the
        // page's bundle, not of the template.
        let seedSpec = data && data.seed;
        if ((!seedSpec || typeof seedSpec !== 'object') && templateSeed && data && data.seed_key) {
          seedSpec = { key: String(data.seed_key), value_template: templateSeed.value };
        } else if (seedSpec && typeof seedSpec === 'object' && !seedSpec.value_template &&
                   templateSeed) {
          seedSpec = { ...seedSpec, value_template: templateSeed.value };
        }
        if (seedSpec && typeof seedSpec === 'object') {
          const seeded = await xssEval(`(function(){
            var key = ${JSON.stringify(String(seedSpec.key || ''))};
            var template = ${JSON.stringify(String(seedSpec.value_template || ''))};
            var payloadText = ${JSON.stringify(payload)};
            if (!key || !template) return { ok: false, reason: 'seed_incomplete' };
            // The template is JSON with a __PAYLOAD__ placeholder, and the payload may itself
            // contain quotes -- splicing it into the JSON text broke the parse. Substitute into
            // the parsed structure instead, so the payload is a value and not syntax.
            var parsed;
            try { parsed = JSON.parse(template); }
            catch (e) { return { ok: false, reason: 'seed_template_invalid' }; }
            var substitute = function(node) {
              if (typeof node === 'string') return node.split('__PAYLOAD__').join(payloadText);
              if (Array.isArray(node)) return node.map(substitute);
              if (node && typeof node === 'object') {
                var out = {};
                Object.keys(node).forEach(function(k){ out[k] = substitute(node[k]); });
                return out;
              }
              return node;
            };
            var value = JSON.stringify(substitute(parsed));
            try { localStorage.setItem(key, value); }
            catch (e) { return { ok: false, reason: 'seed_write_failed' }; }
            return { ok: true, key: key, bytes: value.length };
          })()`);
          if (!seeded || seeded.ok !== true) {
            return { state: 'seed_failed', task_id: xssTaskId, detail: seeded || null };
          }
        }

        // Use the trigger the tool derived, without asking the caller to round-trip it.
        //
        // The template route already knows how the page renders: it read the loop source,
        // built the nesting, and produced the exact source. Returning that source and
        // requiring the caller to paste it back meant a caller who did not do so fell through
        // to the form path -- which reports `not_present` on a template sink and reads as
        // "no XSS". Measured: the model received a complete trigger_template and still drove
        // `via: form`, because nothing made the derived trigger the default.
        let triggerSpec = data && data.trigger;
        let triggerSource = 'caller';
        if ((!triggerSpec || typeof triggerSpec !== 'object') &&
            templateHint && templateHint.trigger_template && data && data.seed_key) {
          triggerSpec = {
            expression: String(templateHint.trigger_template)
              .split('SEED_KEY').join(JSON.stringify(String(data.seed_key))),
          };
          triggerSource = 'derived_from_template';
        }
        if (triggerSpec && typeof triggerSpec === 'object') {
          const triggered = await xssEval(`(function(){
            var expr = ${JSON.stringify(String(triggerSpec.expression || ''))};
            if (!expr) return { ok: false, reason: 'trigger_empty' };
            try {
              var fn = (new Function('return (' + expr + ')'))();
              if (typeof fn !== 'function') return { ok: false, reason: 'trigger_not_a_function' };
              fn();
              return { ok: true };
            } catch (e) {
              return { ok: false, reason: 'trigger_threw', detail: String(e && e.message || e).slice(0, 160) };
            }
          })()`);
          if (!triggered || triggered.ok !== true) {
            // Carry `page_ready` on the failure path too. Without it the operator sees only
            // "trigger_failed: no_dot" and cannot tell whether the page never loaded, the
            // library never ran, or the trigger itself was wrong.
            return { state: 'trigger_failed', task_id: xssTaskId,
              detail: triggered || null, page_ready: pageReady };
          }
          await new Promise(r => setTimeout(r, 600));
        }

        // 3) Type the payload and submit -- but only when the sink is fed by a form.
        //
        // A seeded sink was already asked to render by the trigger above. Submitting the
        // page's search form after that navigates away and throws the rendered DOM out, so
        // the read in step 4 finds nothing and the drive reports `not_present` on a sink that
        // did render. Measured on kongfz: seed wrote the key, the trigger rendered the
        // template, then the form submit reloaded the page and the payload was gone.
        const seededOnly = Boolean(seedSpec && typeof seedSpec === 'object');
        const xssSubmitted = seededOnly ? { ok: true, via: 'skipped_seeded' } : await xssEval(`(function(){
          var id = ${JSON.stringify(xssShape.id)};
          var nm = ${JSON.stringify(xssShape.name)};
          var input = id ? document.getElementById(id) : null;
          if (!input && nm) {
            var byName = document.getElementsByName(nm);
            input = byName && byName.length ? byName[0] : null;
          }
          if (!input) return { ok: false, reason: 'field_missing' };
          input.focus && input.focus();
          input.value = ${JSON.stringify(payload)};
          input.dispatchEvent(new Event('input', { bubbles: true }));
          input.dispatchEvent(new Event('change', { bubbles: true }));
          if (input.form) {
            input.form.requestSubmit ? input.form.requestSubmit() : input.form.submit();
            return { ok: true, via: 'form' };
          }
          input.dispatchEvent(new KeyboardEvent('keydown',
            { key: 'Enter', keyCode: 13, which: 13, bubbles: true }));
          return { ok: true, via: 'enter' };
        })()`);
        if (!seededOnly && (!xssSubmitted || xssSubmitted.ok !== true)) {
          return { state: 'page_not_drivable', task_id: xssTaskId, detail: xssSubmitted || null };
        }

        // 4) Give the page a moment to render, then read the canary and the DOM.
        await new Promise(r => setTimeout(r, 900));
        // An event-handler payload does not run until the event fires. A mouseover handler on
        // an injected element is the common case, so dispatch the events a person would
        // generate before concluding "present but not executed" -- otherwise a working XSS
        // reads as a miss purely because nothing hovered over it.
        const xssDispatched = await xssEval(`(function(){
          var canary = ${JSON.stringify(canary)};
          var fired = 0;
          var events = ['mouseover','mouseenter','focus','click','load','error'];
          var nodes = Array.prototype.slice.call(document.querySelectorAll('*'));
          for (var i = 0; i < nodes.length && !fired; i++) {
            var node = nodes[i];
            // Only touch nodes that carry an inline handler; dispatching on every element in
            // a 300KB page would be slow and would fire unrelated page logic.
            var hasHandler = false;
            for (var a = 0; a < node.attributes.length; a++) {
              if (/^on/i.test(node.attributes[a].name)) { hasHandler = true; break; }
            }
            if (!hasHandler) continue;
            for (var e = 0; e < events.length; e++) {
              try {
                var type = events[e];
                var ev = type === 'focus'
                  ? new FocusEvent(type, { bubbles: true })
                  : type === 'click'
                    ? new MouseEvent(type, { bubbles: true, cancelable: true })
                    : new MouseEvent(type, { bubbles: true });
                node.dispatchEvent(ev);
              } catch (err) { /* a page may reject a synthetic event */ }
              if (window[canary]) { fired = 1; break; }
            }
          }
          return { fired: fired, canary: window[canary] };
        })()`);
        const xssAfter = await xssEval(`(function(){
          var fired = window[${JSON.stringify(canary)}];
          var html = document.documentElement.outerHTML;
          var needle = ${JSON.stringify(payload)};
          var present = html.indexOf(needle) !== -1;
          // Where the payload landed, so the operator can see the sink rather than trust a flag.
          var at = present ? html.indexOf(needle) : -1;
          return {
            canary: fired,
            payload_present: present,
            context: present ? html.slice(Math.max(0, at - 100), at + 80) : null
          };
        })()`);

        await xssEval(`(function(){ try { delete window[${JSON.stringify(canary)}] } catch (e) {} return true })()`);

        const executed = xssAfter && xssAfter.canary === 1;
        // Record here for the same reason drivePageProbe does: this is the only place that
        // knows what the page actually did. A drive invoked outside the plugin used to leave
        // no evidence at all, so a real execution never reached the report.
        let xssEvidence = null;
        try {
          await taskClient.request('POST', `/${xssTaskId}/probe-evidence`, {
            track: 'site_exploitability',
            half: 'black_box',
            observation: {
              method: 'submitted an XSS payload into the page and watched for execution',
              effect_observed: executed,
              negative_clean: null,
              negative_control: { pending: 'caller_runs_sibling_build' },
              path_value: payload,
              page_path: String(xssTask.target_origin || ''),
              field: xssShape.id || xssShape.name || null,
              via: xssSubmitted.via || null,
              payload_present: xssAfter?.payload_present === true,
              // The canary is what makes this observation self-proving: the payload names a
              // random global the page has never seen, so 1 can only mean the payload ran.
              // Recording the name lets the report tell a self-proving execution apart from
              // one that merely happened to change something.
              canary: canary,
              canary_fired: executed,
              events_dispatched: xssDispatched || null,
            },
          });
          xssEvidence = true;
        } catch (error) {
          xssEvidence = String(error && error.message || error).slice(0, 120);
        }
        return {
          state: executed ? 'executed' : (xssAfter?.payload_present ? 'present_not_executed' : 'not_present'),
          evidence_recorded: xssEvidence,
          task_id: xssTaskId,
          target_origin: String(xssTask.target_origin || ''),
          payload,
          canary,
          field: xssShape,
          submitted: xssSubmitted,
          effect_observed: executed,
          trigger_source: triggerSource,
          storage_keys: storageKeys,
          template_hint: templateHint,
          template_seed: templateSeed,

          page_ready: pageReady && typeof pageReady === 'object'
            ? { ...pageReady, page_errors: pageErrors } : pageReady,
          events_dispatched: xssDispatched || null,
          payload_present: xssAfter?.payload_present === true,
          context: xssAfter?.context || null,
        };
      } finally {
        try { if (xssDebugger && xssDebugger.isAttached()) xssDebugger.detach(); } catch {}
      }
    }
    case 'pentest-request': {
      // The pentest panel's single entry point.
      //
      // The nine modules under pentest/ had no caller: they were tested and unreachable. This
      // case is the switch branch the UI actually hits -- the object-literal handler further
      // up is the MCP path, and adding the name there alone left the panel reporting
      // `Unsupported action`.
      //
      // panel-bridge builds the scope and calls one module. It returns {ok:false, refused}
      // for a policy refusal rather than throwing, so the panel can tell "the gate said no"
      // apart from "the app broke".
      const target = extractTargetFromParams(data?.params);
      if (target) enforceManagedTargetScope(target, `pentest:${data?.method || ''}`);
      recordManagedActivity('client_pentest_action', { target, detail: `渗透请求: ${String(data?.method || '')}` });
      const bridge = requireExternalBridge('pentest', 'panel-bridge.cjs');
      const reqParams = Object.assign({}, (data && data.params) || {});
      if (appEdition === 'managed' && managedSession) {
        const pn = managedPolicy.normalizeProbeNodePolicy(managedSession.policy?.probe_node || {});
        if (pn.enabled) {
          const chosen = managedPolicy.selectProbeNode(pn, reqParams.probe_tag || '');
          if (chosen.url && (pn.allow_client_override === false || !reqParams.probe_url)) {
            reqParams.probe_url = chosen.url;
          }
          if (chosen.token && (pn.allow_client_override === false || reqParams.probe_token === undefined)) {
            reqParams.probe_token = chosen.token;
          }
          if (pn.shared_oob_domain && !reqParams.shared_oob_domain) {
            reqParams.shared_oob_domain = pn.shared_oob_domain;
          }
        }
        if (Array.isArray(managedTeamIntel.suppressions) && managedTeamIntel.suppressions.length && !reqParams.suppression_rules) {
          reqParams.suppression_rules = managedTeamIntel.suppressions;
        }
        if (managedSession.serverUrl && managedSession.token) {
          reqParams.flywheel_opts = Object.assign({}, reqParams.flywheel_opts || {}, {
            control_url: managedSession.serverUrl,
            control_token: managedSession.token,
          });
        }
      }
      return bridge.dispatch(String(data && data.method || ''), reqParams);
    }
    case 'logic-request': {
      // The logic panel's single entry point.
      //
      // `app/logic_flaw_lab.py` has seven endpoints and `web/logic_lab/` is a full page,
      // but the desktop UI had no tab for any of it -- the capability was unreachable
      // from the app. This case is the switch branch the panel hits.
      //
      // The bridge exposes five semantic actions, not the seven raw paths: adding
      // `/api/logic-lab/*` to the audit-call whitelist would widen that boundary by
      // seven entries for one panel's convenience.
      //
      // It returns {ok:false, refused} for a policy refusal rather than throwing, so the
      // panel can tell "the gate said no" apart from "the app broke".
      const target = extractTargetFromParams(data?.params);
      if (target) enforceManagedTargetScope(target, `logic:${data?.method || ''}`);
      recordManagedActivity('client_logic_action', { target, detail: `逻辑检测: ${String(data?.method || '')}` });
      const logicBridge = loadPipeBridge('logic', 'logic-panel-bridge.cjs', 'logic_service');
      return logicBridge.dispatch(String(data && data.method || ''), (data && data.params) || {});
    }
    case 'pen-test-request': {
      // The application-layer scanning engine's single entry point.
      //
      // `app/pen_test_server.py` speaks 14 attack families over real HTTP (SQLi, SSTI,
      // three XSS variants, SSRF, XXE, path traversal, command injection, open redirect,
      // access control, parameter tampering, workflow state machine, logic boundary), and
      // `app/exploit_chain_engine.py` finds IDOR and CSRF chains across them. `app/main.py`
      // exposes both as `/api/pen-test/scan` and `/api/pen-test/run`.
      //
      // None of it was reachable from a conversation. The `audit-call` whitelist below
      // only admits `/api/audit/`, and `pentest-request` only reaches the seven shallow
      // network actions in `pentest/panel-bridge.cjs`. The engine was complete and the
      // bridge was missing -- the same failure this repo already wrote a rule about.
      //
      // Why a semantic bridge instead of widening the whitelist: those two routes accept
      // arbitrary payloads aimed at arbitrary targets. Adding `/api/pen-test/` to the
      // whitelist would hand the plugin that whole surface. This case admits four named
      // actions instead, and the bridge validates every field itself.
      const target = extractTargetFromParams(data?.params);
      if (target) enforceManagedTargetScope(target, `pen-test:${data?.method || ''}`);
      recordManagedActivity('client_pentest_action', { target, detail: `应用层测试: ${String(data?.method || '')}` });
      const penTestBridge = loadPipeBridge('pentest', 'pen-test-panel-bridge.cjs', 'pen_test_service');
      return penTestBridge.dispatch(String(data && data.method || ''), (data && data.params) || {});
    }
    case 'drive-page-probe': {
      // Drive the page the way a person would -- fill the path field, submit -- then read the
      // effect from outside the page. The page carries no oracle of its own, so the probe is
      // injected here and discarded afterwards.
      //
      // This is the black-box half of the site-exploitability track. It reports what it saw;
      // it does not decide whether that counts, and it never touches a non-fixture origin
      // without the task already being bound to it.
      return drivePageProbe(taskIdFrom(data), data);
    }
    case 'read-local-file': {
      // Show a file the transcript mentioned. The path comes from a tool call, which is
      // untrusted: it is resolved and then checked against the agent workspace, so a path
      // that escapes it is refused rather than read.
      const requested = String((data && data.path) || '').trim();
      if (!requested) throw new Error('缺少文件路径');
      const fs = require('node:fs');
      const path = require('node:path');
      const root = path.resolve(agentWorkspace());
      const resolved = path.resolve(root, requested);
      const relative = path.relative(root, resolved);
      if (relative.startsWith('..') || path.isAbsolute(relative)) {
        throw new Error('只能查看工作区内的文件');
      }
      const stat = fs.statSync(resolved);
      if (!stat.isFile()) throw new Error('不是文件');
      // A panel is not a file manager: cap what it will load rather than freezing the UI.
      if (stat.size > 2 * 1024 * 1024) throw new Error('文件超过 2 MB，未加载');
      return { path: resolved, size: stat.size, content: fs.readFileSync(resolved, 'utf8') };
    }
    case 'read-pdf-base64': {
      const requested = String((data && data.path) || '').trim();
      if (!requested) throw new Error('缺少报告文件路径');
      const fs = require('node:fs');
      const path = require('node:path');
      const os = require('node:os');
      const root = path.resolve(agentWorkspace());
      const resolved = path.isAbsolute(requested) ? path.resolve(requested) : path.resolve(root, requested);
      const ext = path.extname(resolved).toLowerCase();
      if (!['.pdf', '.html', '.htm'].includes(ext)) throw new Error('仅支持预览 PDF 或 HTML 报告文件');
      const allowedRoots = [
        root,
        path.resolve(app.getPath('documents'), 'BlackboxAnalyze-Reports'),
        path.resolve(os.homedir()),
      ];
      const inAllowed = allowedRoots.some(base => {
        const rel = path.relative(base, resolved);
        return !rel.startsWith('..') && !path.isAbsolute(rel);
      });
      if (!inAllowed) throw new Error('文件路径不在允许预览的目录内');
      const stat = fs.statSync(resolved);
      if (!stat.isFile()) throw new Error('找不到该报告文件');
      if (stat.size > 20 * 1024 * 1024) throw new Error('报告超过 20 MB，请直接用系统程序打开');
      if (ext === '.html' || ext === '.htm') {
        return {
          kind: 'html',
          path: resolved,
          filename: path.basename(resolved),
          size: stat.size,
          html: fs.readFileSync(resolved, 'utf8'),
        };
      }
      return {
        kind: 'pdf',
        path: resolved,
        filename: path.basename(resolved),
        size: stat.size,
        base64: fs.readFileSync(resolved).toString('base64'),
      };
    }
    case 'open-file-location': {
      const requested = String((data && data.path) || '').trim();
      if (!requested) throw new Error('缺少文件路径');
      const fs = require('node:fs');
      const path = require('node:path');
      const root = path.resolve(agentWorkspace());
      const resolved = path.isAbsolute(requested) ? path.resolve(requested) : path.resolve(root, requested);
      if (!fs.existsSync(resolved)) throw new Error('文件不存在');
      require('electron').shell.showItemInFolder(resolved);
      return { ok: true, path: resolved };
    }
    case 'pick-context-files': {
      const fs = require('node:fs');
      const path = require('node:path');
      const picked = await dialog.showOpenDialog(win, {
        title: '选择文件或图片添加到上下文',
        properties: ['openFile', 'multiSelections'],
        filters: [
          { name: '全部支持的文件（图片/代码/文档）', extensions: ['png', 'jpg', 'jpeg', 'webp', 'gif', 'txt', 'md', 'json', 'js', 'ts', 'jsx', 'tsx', 'py', 'html', 'htm', 'css', 'xml', 'yaml', 'yml', 'log', 'csv', 'sql', 'sh', 'ps1', 'java', 'go', 'rs', 'c', 'cpp', 'php', 'pdf'] },
          { name: '图片（RJ_Model 多模态排查）', extensions: ['png', 'jpg', 'jpeg', 'webp', 'gif'] },
          { name: '所有文件', extensions: ['*'] },
        ],
      });
      if (picked.canceled || !Array.isArray(picked.filePaths) || !picked.filePaths.length) {
        return { canceled: true, items: [] };
      }
      const IMG_MIMES = { '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', '.gif': 'image/gif' };
      const items = [];
      for (const filePath of picked.filePaths.slice(0, 8)) {
        try {
          const stat = fs.statSync(filePath);
          if (!stat.isFile()) continue;
          const ext = path.extname(filePath).toLowerCase();
          const name = path.basename(filePath);
          if (IMG_MIMES[ext]) {
            if (stat.size > 8 * 1024 * 1024) {
              items.push({ kind: 'file', name, path: filePath, size: stat.size, excerpt: '（图片超过 8 MB，未内联读取）', truncated: true });
              continue;
            }
            const b64 = fs.readFileSync(filePath).toString('base64');
            items.push({ kind: 'image', name, path: filePath, size: stat.size, mime: IMG_MIMES[ext], dataUrl: `data:${IMG_MIMES[ext]};base64,${b64}` });
          } else {
            const maxRead = 32 * 1024;
            const buf = Buffer.alloc(Math.min(stat.size, maxRead));
            const fd = fs.openSync(filePath, 'r');
            try { fs.readSync(fd, buf, 0, buf.length, 0); } finally { fs.closeSync(fd); }
            const isBinary = buf.includes(0);
            const excerpt = isBinary
              ? `（二进制文件，大小 ${stat.size} 字节，路径：${filePath}）`
              : buf.toString('utf8');
            items.push({ kind: 'file', name, path: filePath, size: stat.size, excerpt, truncated: stat.size > maxRead });
          }
        } catch { /* skip unreadable file */ }
      }
      return { canceled: false, items };
    }
    case 'read-clipboard-image': {
      const { clipboard } = require('electron');
      const img = clipboard.readImage();
      if (!img || img.isEmpty()) return { ok: false, empty: true };
      const size = img.getSize();
      const resized = size.width > 1600 ? img.resize({ width: 1600 }) : img;
      const pngBuf = resized.toPNG();
      return {
        ok: true,
        item: {
          kind: 'image',
          name: `剪贴板截图_${Date.now().toString().slice(-4)}.png`,
          size: pngBuf.length,
          mime: 'image/png',
          dataUrl: `data:image/png;base64,${pngBuf.toString('base64')}`,
        },
      };
    }
    case 'pick-context-folder': {
      const fs = require('node:fs');
      const path = require('node:path');
      const picked = await dialog.showOpenDialog(win, {
        title: '选择文件夹添加到上下文',
        properties: ['openDirectory'],
      });
      if (picked.canceled || !Array.isArray(picked.filePaths) || !picked.filePaths.length) {
        return { canceled: true, item: null };
      }
      const folderPath = picked.filePaths[0];
      const name = path.basename(folderPath) || folderPath;
      const SKIP = new Set(['node_modules', '.git', 'dist', 'build', '__pycache__', '.venv', 'venv', '.next', 'target']);
      const entries = [];
      let fileCount = 0;
      const walk = (dir, depth, prefix) => {
        if (depth > 2 || entries.length >= 60) return;
        let list = [];
        try { list = fs.readdirSync(dir, { withFileTypes: true }); } catch { return; }
        list.sort((a, b) => Number(b.isDirectory()) - Number(a.isDirectory()) || a.name.localeCompare(b.name));
        for (const ent of list) {
          if (SKIP.has(ent.name) || ent.name.startsWith('.')) continue;
          if (entries.length >= 60) break;
          if (ent.isDirectory()) {
            entries.push(`${prefix}${ent.name}/`);
            walk(path.join(dir, ent.name), depth + 1, `${prefix}  `);
          } else {
            fileCount += 1;
            entries.push(`${prefix}${ent.name}`);
          }
        }
      };
      walk(folderPath, 0, '');
      return {
        canceled: false,
        item: {
          kind: 'folder',
          name,
          path: folderPath,
          fileCount,
          treeSummary: entries.join('\n').slice(0, 4000),
        },
      };
    }
    case 'capture-browser-context': {
      if (!view?.webContents || view.webContents.isDestroyed?.()) {
        return { ok: false, empty: true, error: '调查浏览器未就绪' };
      }
      const currentUrl = String(view.webContents.getURL() || '').trim();
      if (!currentUrl || currentUrl === 'about:blank') {
        if (win?.webContents && !win.webContents.isDestroyed?.()) {
          await win.webContents.executeJavaScript("window.dispatchEvent(new CustomEvent('bba-open-browser-panel'))").catch(() => {});
        }
        return { ok: false, empty: true, error: '侧边浏览器还没有打开网页，已为你展开浏览器面板' };
      }
      const dom = await view.webContents.executeJavaScript(`(() => {
        const vis = el => {
          if (!el) return false;
          const r = el.getBoundingClientRect();
          const s = getComputedStyle(el);
          return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none';
        };
        const buttons = [...document.querySelectorAll('button, a, input[type="button"], input[type="submit"], [role="button"]')]
          .filter(vis).slice(0, 25).map(el => (el.innerText || el.value || el.getAttribute('aria-label') || '').trim().replace(/\\s+/g, ' ').slice(0, 60)).filter(Boolean);
        const inputs = [...document.querySelectorAll('input:not([type="hidden"]):not([type="button"]):not([type="submit"]), textarea, select')]
          .filter(vis).slice(0, 15).map(el => el.getAttribute('placeholder') || el.getAttribute('name') || el.id || el.type || 'input');
        const text = String(document.body?.innerText || '').replace(/\\n{3,}/g, '\\n\\n').slice(0, 2200);
        return { url: location.href, title: document.title || '', buttons, inputs, textExcerpt: text };
      })()`, true).catch(() => ({ url: currentUrl, title: '', buttons: [], inputs: [], textExcerpt: '' }));
      let screenshotDataUrl = '';
      try {
        const img = await view.webContents.capturePage();
        if (img && !img.isEmpty()) {
          const resized = img.getSize().width > 1280 ? img.resize({ width: 1280 }) : img;
          screenshotDataUrl = `data:image/jpeg;base64,${resized.toJPEG(82).toString('base64')}`;
        }
      } catch {
        try {
          const dbg = view.webContents.debugger;
          const wasAttached = Boolean(dbg && dbg.isAttached && dbg.isAttached());
          if (dbg && !wasAttached) dbg.attach('1.3');
          const shot = await dbg.sendCommand('Page.captureScreenshot', { format: 'jpeg', quality: 80, captureBeyondViewport: false });
          if (shot?.data) screenshotDataUrl = `data:image/jpeg;base64,${shot.data}`;
          if (dbg && !wasAttached && dbg.isAttached()) dbg.detach();
        } catch { /* screenshot optional */ }
      }
      return {
        ok: true,
        item: {
          kind: 'browser',
          url: dom.url || currentUrl,
          title: dom.title || currentUrl,
          buttons: dom.buttons || [],
          inputs: dom.inputs || [],
          textExcerpt: dom.textExcerpt || '',
          screenshotDataUrl,
        },
      };
    }
    case 'vision-analyze': {
      const images = Array.isArray(data?.images) ? data.images.filter(img => typeof img?.dataUrl === 'string' && img.dataUrl.startsWith('data:image/')).slice(0, 4) : [];
      if (!images.length) return { ok: false, error: 'no_images' };
      const userText = String(data?.prompt || '请帮我排查图片里的关键信息、界面异常或潜在安全问题。').slice(0, 2000);
      const savedMain = await modelConnection.read().catch(() => null);
      const managedMm = appEdition === 'managed' ? resolveManagedModelConfig(managedSession) : null;
      const managedCereUrl = managedMm?.cerebellum_base_url || managedMm?.base_url || '';
      const rawUrl = String(
        managedCereUrl || data?.cerebellum_base_url || process.env.BBA_CEREBELLUM_BASE_URL || 'http://112.111.7.91:7980/RJ_Model/v1',
      ).trim().replace(/\/+$/, '');
      const validUrl = modelConnection.validBaseUrl(rawUrl) || 'http://112.111.7.91:7980/RJ_Model/v1';
      const rawCerebellumModel = String(
        (managedMm && (managedMm.cerebellum_model || managedMm.model)) || data?.cerebellum_model || process.env.BBA_CEREBELLUM_MODEL || 'RJ_Model',
      ).trim();
      let model = (rawCerebellumModel === 'pg588' || rawCerebellumModel === 'pg384' || rawCerebellumModel === 'qwen38-27b') ? 'RJ_Model' : rawCerebellumModel;
      const apiKey = (managedMm && (managedMm.cerebellum_api_key || managedMm.api_key))
        || (await modelConnection.readSecret(validUrl).catch(() => ''))
        || savedMain?.apiKey
        || process.env.BBA_CEREBELLUM_API_KEY
        || process.env.BBA_DEEPSEEK_API_KEY
        || process.env.BBA_LOCAL_API_KEY
        || process.env.OPENAI_API_KEY
        || '';
      const authHeaders = apiKey ? { authorization: `Bearer ${apiKey}` } : {};
      const contentParts = [
        { type: 'text', text: `用户诉求：${userText}\n\n请仔细查看附带图片，按要点输出：\n1. 画面中看到的网址、页面标题、关键文字/报错/价格数值/按钮；\n2. 直观发现的异常、逻辑漏洞线索、界面缺陷或安全隐患；\n3. 建议主大脑（DeepSeek）下一步验证什么。` },
        ...images.map(img => ({ type: 'image_url', image_url: { url: img.dataUrl } })),
      ];
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 35000);
      const t0 = Date.now();
      const sendReq = targetModel => fetch(`${validUrl}/chat/completions`, {
        method: 'POST',
        signal: controller.signal,
        headers: { 'content-type': 'application/json', ...authHeaders },
        body: JSON.stringify({
          model: targetModel,
          temperature: 0.1,
          max_tokens: 900,
          chat_template_kwargs: { enable_thinking: false },
          messages: [
            { role: 'system', content: '你是 Blackbox Analyze 的多模态视觉排查小脑（RJ_Model）。请用简洁清晰的大白话中文输出图片识别与安全排查结果，便于主大脑 DeepSeek 结合上下文继续分析。' },
            { role: 'user', content: contentParts },
          ],
        }),
      });
      try {
        let resp = await sendReq(model);
        let raw = await resp.text();
        if (resp.status === 404 || resp.status === 400) {
          try {
            const mr = await fetch(`${validUrl}/models`, { method: 'GET', signal: controller.signal, headers: authHeaders });
            if (mr.ok) {
              const md = await mr.json();
              const discovered = String(Array.isArray(md?.data) ? (md.data[0]?.id || '') : '').trim();
              if (discovered && discovered !== model) {
                model = discovered;
                resp = await sendReq(model);
                raw = await resp.text();
              }
            }
          } catch { /* ignore discovery error */ }
        }
        if (!resp.ok) {
          return { ok: false, error: `vision_http_${resp.status}`, model, detail: raw.slice(0, 220), latency_ms: Date.now() - t0 };
        }
        const parsed = JSON.parse(raw);
        const analysis = String(parsed?.choices?.[0]?.message?.content || '').trim();
        return { ok: true, model, analysis, latency_ms: Date.now() - t0 };
      } catch (err) {
        return { ok: false, error: 'vision_unreachable', detail: String(err?.message || err).slice(0, 180), latency_ms: Date.now() - t0 };
      } finally {
        clearTimeout(timer);
      }
    }
    case 'screenshot': {
      // A picture is the only way a reviewer (human or model) can see what the shell actually
      // renders. The page lives in its own view, so capture both surfaces when it exists.
      const folder=require('node:path').join(require('node:os').tmpdir(),'bba-shots');
      require('node:fs').mkdirSync(folder,{recursive:true});
      const stamp=new Date().toISOString().replace(/[:.]/g,'-');
      const shots=[];
      // `capturePage()` fails with `UnknownVizError` when the window has no visible compositor
      // surface, so go through the DevTools protocol instead: it renders regardless of occlusion.
      const shoot=async(contents,label)=>{
        if(!contents||contents.isDestroyed?.())return null;
        const file=require('node:path').join(folder,`${stamp}-${label}.png`);
        const debuggerApi=contents.debugger;
        const attached=Boolean(debuggerApi&&debuggerApi.isAttached&&debuggerApi.isAttached());
        try{
          if(debuggerApi&&!attached)debuggerApi.attach('1.3');
          const shot=await debuggerApi.sendCommand('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
          require('node:fs').writeFileSync(file,Buffer.from(shot.data,'base64'));
          const size=contents.getOwnerBrowserWindow?.()?.getSize?.()||[];
          return {surface:label,path:file,width:size[0]||null,height:size[1]||null};
        }finally{
          if(debuggerApi&&!attached&&debuggerApi.isAttached?.())debuggerApi.detach();
        }
      };
      shots.push(await shoot(win?.webContents,'window'));
      // A BrowserView exposes `webContents`, not `contents`; the page surface was silently
      // never captured because of that, which made a white window look like a white page.
      const pageContents=view&&view.webContents&&!view.webContents.isDestroyed()?view.webContents:null;
      if(pageContents)shots.push(await shoot(pageContents,'page'));
      return {shots:shots.filter(Boolean),folder};
    }
    // The compact UI auto-connects on launch, but it used to depend on a localStorage
    // entry only its own settings form had written. A connection saved by the Tauri
    // build (or by an earlier session) lives in the Windows Credential Manager, so
    // report that instead of leaving the app disconnected on every start.
    case 'model-connection': {
      const managedMm = appEdition === 'managed' ? resolveManagedModelConfig(managedSession) : null;
      if (managedMm) {
        return {
          saved: true,
          managed: true,
          proxy_mode: managedMm.proxy_mode,
          baseUrl: managedMm.base_url,
          model: managedMm.model,
        };
      }
      if(smokeContextReset||smokeRealConversation)return { saved:false, baseUrl:null, model:'' };
      const saved = await modelConnection.listSavedConnections();
      const baseUrl = saved[0] || null;
      if (!baseUrl) return { saved: false, baseUrl: null, model: '' };
      let model = '';
      try {
        const secret = await modelConnection.readSecret(baseUrl);
        model = await modelConnection.probeFirstModel(baseUrl, secret || '');
      } catch { /* report the URL without a model rather than failing the launch */ }
      return { saved: true, baseUrl, model };
    }
    case 'dsh-provider-models': {
      const baseUrl = modelConnection.validBaseUrl(data?.base_url);
      if (!baseUrl) throw new Error('model_probe_parameters_invalid');
      const explicitKey = typeof data?.api_key === 'string' ? data.api_key.trim() : '';
      const storedKey = explicitKey ? '' : (await modelConnection.readSecret(baseUrl).catch(() => null) || '');
      const managedMm = appEdition === 'managed' ? resolveManagedModelConfig(managedSession) : null;
      const managedKey = (managedMm && managedMm.base_url === baseUrl) ? (managedMm.api_key || '') : '';
      const envKey = process.env.BBA_DEEPSEEK_API_KEY || process.env.BBA_LOCAL_API_KEY || '';
      const apiKey = explicitKey || storedKey || managedKey || envKey;
      const models = await modelConnection.listModels(baseUrl, apiKey);
      return { baseUrl, models };
    }
    case 'credential-status': {
      const baseUrl = modelConnection.validBaseUrl(data?.base_url ?? data?.baseUrl);
      if (!baseUrl) return { saved: false, supported: true };
      const saved = await modelConnection.hasSecret(baseUrl);
      return { saved, supported: true };
    }
    case 'credential-save': {
      const baseUrl = modelConnection.validBaseUrl(data?.base_url ?? data?.baseUrl);
      if (!baseUrl) throw new Error('base_url_invalid');
      await modelConnection.saveSecret(baseUrl, data?.secret);
      return { saved: true };
    }
    case 'credential-delete': {
      const baseUrl = modelConnection.validBaseUrl(data?.base_url ?? data?.baseUrl);
      if (!baseUrl) throw new Error('base_url_invalid');
      await modelConnection.deleteSecret(baseUrl);
      return { deleted: true };
    }
    case 'agent-core': {
      const selected=String(process.env.BBA_AGENT_CORE||'builtin').toLowerCase();
      return {
        core: selected==='dsh'?'dsh':'builtin',
        dsh_cli_present: Boolean(require('./dsh-bridge.cjs').resolveDsh(null)),
        profile: String(process.env.BBA_DSH_PROFILE||'bba-audit'),
        provider: String(process.env.BBA_DSH_PROVIDER||'bba-local'),
        workspace: agentWorkspace(),
        model: String(process.env.BBA_DSH_MODEL||dshModelCache||'fake-tool-model'),
      };
    }
    case 'dsh-start': {
      if(smokeContextReset)throw new Error('fixture_kernel_disabled');
      if(contextResetting)throw new Error('conversation_context_busy');
      if(dshBridge||dshStarting)throw new Error('dsh_already_started');
      const workspaceRequested=data?.workspace_id!==undefined&&data?.workspace_id!==null;
      if(workspaceRequested&&(activeTask||taskBindingsInProgress))throw new Error('workspace_task_binding_active');
      dshStarting=true;
      workspaceStartInProgress=workspaceRequested;
      try {
      if(dshClosing)await new Promise((resolve,reject)=>{
        const timer=setTimeout(()=>reject(new Error('dsh_stop_unconfirmed')),10000);
        dshClosing.then(value=>{clearTimeout(timer);resolve(value);},error=>{clearTimeout(timer);reject(error);});
      });
      if(dshBridge)throw new Error('dsh_already_started');
      const workspace = require('./workspace-selection.cjs').resolveWorkspace(
        data?.workspace_id, readWorkspaces(), agentWorkspace());
      const managedMm = appEdition === 'managed' ? resolveManagedModelConfig(managedSession) : null;
      if (appEdition === 'managed' && !managedMm && managedSession?.permissions?.custom_model === false && (data?.base_url || data?.baseUrl)) {
        throw managedPermissionError();
      }
      // Compact UI: use the connection the operator already saved (URL + key in the
      // Windows Credential Manager / safeStorage cache) instead of the profile's loopback placeholder.
      // Skipped when a patch/profile is given explicitly or BBA_DSH_PROFILE is set.
      // Agent mode from the settings page: 'rj-only' promotes the cerebellum
      // (RJ_Model) endpoint to the main brain so its training can be watched
      // turn by turn without DeepSeek in front of it. 'ds-only' drops the
      // cerebellum env below. Anything else keeps the dual-brain behaviour.
      const agentMode = ['ds-only', 'dual', 'rj-only'].includes(String(data?.agent_mode || ''))
        ? String(data.agent_mode) : 'dual';
      const rjOnly = agentMode === 'rj-only' && !managedMm;
      let saved=null;
      if(rjOnly&&typeof modelConnection!=='undefined'){
        const rjUrl = modelConnection.validBaseUrl(data?.cerebellum_base_url);
        const rjModel = typeof data?.cerebellum_model === 'string' && data.cerebellum_model.trim()
          ? data.cerebellum_model.trim() : '';
        if(!rjUrl||!rjModel) throw new Error('rj_only_config_missing');
        saved = await modelConnection.resolveConnection({
          base_url: rjUrl, model: rjModel,
          api_key: typeof data?.cerebellum_api_key === 'string' ? data.cerebellum_api_key : '',
        });
        if(saved&&!saved.patch)throw new Error(saved.error||'model_not_resolved');
      } else if(managedMm&&managedMm.base_url&&managedMm.model&&typeof modelConnection!=='undefined'){
        saved = await modelConnection.resolveConnection({
          base_url: managedMm.base_url,
          model: managedMm.model,
          api_key: managedMm.api_key || '',
        });
        if(saved&&!saved.patch)throw new Error(saved.error||'model_not_resolved');
      } else if(process.env.BBA_SIMPLE_UI!=='0'&&typeof data?.patch!=='string'&&!process.env.BBA_DSH_PROFILE&&!process.env.BBA_DSH_MODEL&&typeof modelConnection!=='undefined'){
        // Resolving the saved connection shells out to cmdkey and PowerShell when uncached. Doing that
        // on every reconnect is both slow and a way to wedge the IPC channel, so the
        // result is cached for the life of the process and reused verbatim.
        const cacheKey = `${agentMode}|${modelConnection.validBaseUrl(data?.base_url ?? data?.baseUrl) || ''}|${typeof data?.model === 'string' ? data.model : ''}`;
        if(!savedConnectionCache||savedConnectionCacheKey!==cacheKey){
          try{
            savedConnectionCache = await Promise.race([
              modelConnection.resolveConnection(data||{}),
              new Promise((resolve) => setTimeout(() => resolve(null), 12000)),
            ]);
            savedConnectionCacheKey = cacheKey;
          }catch(error){ console.error('[dsh] saved connection unavailable:',String(error?.message||error).slice(0,160)); }
        }
        saved = savedConnectionCache;
        if(saved&&!saved.patch)throw new Error(saved.error||'model_not_resolved');
      }
      if(data?.prewarm&&!saved&&!process.env.BBA_DSH_PROFILE&&!process.env.BBA_DSH_MODEL){
        return { ready: false, skipped: 'no_saved_model' };
      }
      console.error('[dsh-start] saved resolved, model=', saved?saved.model:'(none)');
      const resolvedModel=saved?saved.model:await resolveDshModel(data?.model);
      // The kernel cannot see this window. Start the loopback control channel first so its
      // address can go into the kernel's environment; a tool that needs the browser then has
      // somewhere to ask.
      if(!kernelBridge){
        kernelBridge=createKernelBridge({ handlers:{
          // The audit plugin runs inside the kernel and cannot reach this app's pipe. Rather than
          // have it open its own port or spawn its own python, it asks this window -- which already
          // owns the pipe -- to make the call. Same token check as every other action.
          'audit-call': async params=>{
            if(contextResetting)throw new Error('conversation_context_busy');
            const path=String(params.path||'');
            // The prefix check exists so the plugin cannot reach arbitrary service routes.
            //
            // The pentest exception that used to live here is gone: the plugin reaches the
            // pentest modules through the `pentest-request` handler above, which requires
            // panel-bridge in-process instead of going over HTTP. That removed the need for
            // a path exception, and with it the four-layer chain whose third layer crashed
            // on `out.stdout[:600]` when stdout was None -- the user saw HTTP 500 instead of
            // the reason their action was refused.
            if(!path.startsWith('/api/audit/'))
              throw new Error('audit_path_not_allowed');
            const method=String(params.method||'GET').toUpperCase();
            if(!['GET','POST','PUT','DELETE'].includes(method))throw new Error('audit_method_not_allowed');
            // Task routes go through request(), which prefixes them. Anything else needs the
            // full path, so it is sent on the transport directly.
            //
            // That used to mean `taskClient.pipe.request(...)` with a hard `audit_pipe_required`
            // guard, which broke every non-task route whenever the desktop ran over HTTP:
            // `bba_audit_status` calls /api/audit/capabilities, got `audit_pipe_required`, and
            // reported "the audit service is down" for a service that was answering fine.
            // `taskClient.request` already picks pipe-or-HTTP itself; the only thing it adds is
            // the `/api/audit/tasks` prefix, which is why the task branch above stays separate.
            if(taskClient.pipe){
              const frame=await taskClient.pipe.request(method, path, params.body, 30000);
              if(Number(frame.status)>=400){
                const error=new Error(`audit_api_${frame.status}`);
                error.status=Number(frame.status);
                throw error;
              }
              return frame.body;
            }
            // HTTP transport: absoluteRequest, not request. `request` prepends
            // `/api/audit/tasks`, which turned this path into
            // `/api/audit/tasks/api/audit/capabilities` -- a 404 the model read as
            // "the audit service is down".
            return taskClient.absoluteRequest(method, path, params.body, 30000);
    },
          'task-current': async()=>{ if(contextResetting)throw new Error('conversation_context_busy'); return { task_id: activeTask?.id || null,
            target_origin: activeTask?.target_origin || null }; },
          'drive-page-probe': async params=>{
            if(contextResetting)throw new Error('conversation_context_busy');
            checkManagedFeaturePermission('drive-page-probe');
            const id=String(params.task_id||activeTask?.id||'');
            if(!id)throw new Error('no_task');
            // Straight to the implementation: this caller has no Electron event, and the
            // token check in kernel-bridge.cjs already established who is asking.
            return drivePageProbe(id, { path_value: params.path_value,
                                       url_suffix: params.url_suffix });
          },
          // The audit plugin runs inside the kernel and cannot reach this window's IPC.
          // Without this handler every `bba_drive_xss` call came back `unknown_action`, and
          // the model read that as "the tool cannot drive this page" -- so it fell back to
          // reading source and guessing, which is exactly what the tool exists to avoid.
          // The pentest modules had no caller: nine tested files under pentest/ and nothing
          // in the app could reach them. This is the one entry point, and it goes through
          // panel-bridge so the scope gate stays the only place a grant is issued.
          'pentest-request': async params=>{
            if(contextResetting)throw new Error('conversation_context_busy');
            checkManagedFeaturePermission('pentest-request');
            const target = extractTargetFromParams(params?.params);
            if (target) enforceManagedTargetScope(target, `kernel:pentest:${params?.method || ''}`);
            recordManagedActivity('client_pentest_action', { target, detail: `内核渗透工具: ${String(params?.method || '')}` });
            const bridge=requireExternalBridge('pentest', 'panel-bridge.cjs');
            return bridge.dispatch(String(params.method||''), params.params||{});
          },
          'logic-request': async params=>{
            if(contextResetting)throw new Error('conversation_context_busy');
            checkManagedFeaturePermission('logic-request');
            const target = extractTargetFromParams(params?.params);
            if (target) enforceManagedTargetScope(target, `kernel:logic:${params?.method || ''}`);
            recordManagedActivity('client_logic_action', { target, detail: `内核逻辑检测: ${String(params?.method || '')}` });
            // Same bridge the panel uses. The model reaches the logic lab through this
            // handler; without it the plugin's tool would answer `Unsupported action`
            // while the panel worked -- the exact split that made the pentest tools
            // invisible for three rounds.
            const logicBridge=loadPipeBridge('logic', 'logic-panel-bridge.cjs', 'logic_service');
            return logicBridge.dispatch(String(params.method||''), params.params||{});
          },
          'pen-test-request': async params=>{
            if(contextResetting)throw new Error('conversation_context_busy');
            checkManagedFeaturePermission('pen-test-request');
            const target = extractTargetFromParams(params?.params);
            if (target) enforceManagedTargetScope(target, `kernel:pen-test:${params?.method || ''}`);
            recordManagedActivity('client_pentest_action', { target, detail: `内核应用层测试: ${String(params?.method || '')}` });
            const penTestBridge=loadPipeBridge('pentest', 'pen-test-panel-bridge.cjs', 'pen_test_service');
            return penTestBridge.dispatch(String(params.method||''), params.params||{});
          },
          'record-finding': async params=>{
            if(contextResetting)throw new Error('conversation_context_busy');
            const taskId=String(params?.task_id||activeTask?.id||'').trim();
            const finding={
              finding_id:require('node:crypto').randomUUID(),
              task_id:taskId||null,
              title:String(params?.title||'').trim().slice(0,140),
              severity:String(params?.severity||'high').trim().toLowerCase().slice(0,20),
              vuln_class:String(params?.vuln_class||'').trim().slice(0,80),
              target_url:String(params?.target_url||'').trim().slice(0,300),
              endpoint:String(params?.endpoint||'').trim().slice(0,200),
              method:String(params?.method||'').trim().toUpperCase().slice(0,16),
              payload:String(params?.payload||'').slice(0,600),
              expected_behavior:String(params?.expected_behavior||'').slice(0,400),
              observed_behavior:String(params?.observed_behavior||'').slice(0,600),
              negative_control:String(params?.negative_control||'').slice(0,400),
              plain_summary:String(params?.plain_summary||'').slice(0,400),
              source_tool:String(params?.source_tool||'bba_record_finding').slice(0,64),
              recorded_at:new Date().toISOString(),
            };
            if(!finding.title||!finding.observed_behavior)throw new Error('invalid_finding');
            let persistedToLedger=false;
            if(/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(taskId)){
              try{
                await taskClient.request('POST', `/${taskId}/probe-evidence`, {
                  track:'site_exploitability',
                  half:'black_box',
                  observation:{
                    method:finding.source_tool||'verified_probe',
                    effect_observed:true,
                    negative_clean:Boolean(finding.negative_control),
                    negative_control:finding.negative_control
                      ? { summary:finding.negative_control }
                      : { note:'not_applicable_or_unprovided' },
                    path_value:finding.payload||finding.endpoint||finding.title,
                    page_path:finding.endpoint||finding.target_url||null,
                    finding_title:finding.title,
                    severity:finding.severity,
                    vuln_class:finding.vuln_class,
                    plain_summary:finding.plain_summary,
                  },
                });
                persistedToLedger=true;
              }catch{/* non-fatal if task service unavailable or task not website_only */}
            }
            try{ win?.webContents?.send('workbench-event',{type:'dsh',event:{type:'bba-finding',finding}}); }catch{}
            recordManagedActivity('client_finding_recorded', {
              target: finding.target_url || finding.endpoint,
              taskId: finding.task_id,
              detail: `[${finding.severity}] ${finding.title}`,
            });
            return { ok:true, finding_id:finding.finding_id, task_id:finding.task_id, persisted_to_ledger:persistedToLedger };
          },
          'eval-in-page': async params=>{
            if(contextResetting)throw new Error('conversation_context_busy');
            checkManagedFeaturePermission('eval-in-page');
            // Read-only evaluation in the task page. Static source cannot settle every
            // question -- on sspai.com the open one was whether `$linkTo` was the exported
            // `linkTo` or a router wrapper, and the registration point was in no bundle we
            // had. `String(window.$vue.$linkTo)` answered it in one call.
            //
            // This is a read of state the page already holds. The mutating shapes are
            // refused here as well as in the plugin: a guard against drift, not a sandbox.
            if(!view?.webContents||view.webContents.isDestroyed?.())throw new Error('调查浏览器不可用');
            const currentUrl=String(view.webContents.getURL?.()||'').trim();
            if(!/^https?:\/\//i.test(currentUrl))throw new Error('no_page_loaded');
            const expression=String(params.expression||'').trim();
            if(!expression)throw new Error('empty_expression');
            if(expression.length>4000)throw new Error('expression_too_long');
            if(/\b(location\s*=|location\.(href|replace|assign)\s*=|document\.cookie\s*=|\.submit\s*\(|\.click\s*\(|fetch\s*\(|XMLHttpRequest|eval\s*\(|Function\s*\()/.test(expression))
              return {ok:false,error:'refused_mutating_expression'};
            try{
              // Everything crossing back must be a plain string. Electron's
              // executeJavaScript serialises the return value, and a live DOM node, a Vue
              // instance or a function object is not losslessly serialisable -- that is what
              // produced `not lossless JSON` and made the tool look broken. So the page side
              // does the stringifying and only a string comes back.
              // `executeJavaScript` runs in an isolated world, where the page's own globals
              // (`window.$vue`, framework instances, anything a bundle assigned) are not
              // visible -- so `String(window.$vue.$linkTo)` came back undefined and the tool
              // looked broken. `executeJavaScriptInIsolatedWorld` with worldId 0 runs in the
              // page's main world, which is where those values live.
              // `executeJavaScript` runs in an isolated world where the page's own globals
              // (`window.$vue`, framework instances, anything a bundle assigned) are not
              // visible, and `executeJavaScriptInIsolatedWorld(0, ...)` did not reach the main
              // world either -- `1+1` came back null. So go through CDP, which addresses the
              // main world explicitly and returns the value through Runtime.evaluate.
              const wc = view.webContents;
              let dbg = wc.debugger;
              let attachedHere = false;
              try {
                if (!dbg.isAttached()) { dbg.attach('1.3'); attachedHere = true; }
                const result = await dbg.sendCommand('Runtime.evaluate', {
                  expression: `(function(){
                     var v;
                     try { v = (${expression}); }
                     catch (e) { return JSON.stringify({ ok: false, error: String(e && e.message || e).slice(0, 200) }); }
                     var type = typeof v;
                     var text;
                     try {
                       if (type === 'string') text = v;
                       else if (type === 'function') text = String(v);
                       else if (v === null || type === 'undefined') text = String(v);
                       else if (type === 'object') {
                         try { text = JSON.stringify(v); } catch (e) { text = String(v); }
                         if (typeof text !== 'string') text = String(v);
                       } else text = String(v);
                     } catch (e) { text = String(v); }
                     return JSON.stringify({ ok: true, type: type, text: String(text).slice(0, 20000) });
                   })()`,
                  returnByValue: true,
                  awaitPromise: false,
                });
                const value = result?.result?.value;
                if (typeof value !== 'string')
                  return { ok: false, error: result?.exceptionDetails
                    ? String(result.exceptionDetails.text || 'exception').slice(0, 200)
                    : 'no_value' };
                try { return JSON.parse(value); }
                catch { return { ok: false, error: 'unserialisable_result' }; }
              } finally {
                if (attachedHere) { try { dbg.detach(); } catch {} }
              }
            }catch(error){
              return {ok:false,error:String(error&&error.message||error).slice(0,200)};
            }
          },
          'export-pdf-report': async params=>{
            checkManagedFeaturePermission('export-pdf-report');
            const fs = require('node:fs');
            const path = require('node:path');
            const title = String(params?.title || '榕基漏洞扫描系统(系统扫描)报表').trim().slice(0, 120);
            const target = String(params?.target || '').trim().slice(0, 200);
            const markdown = String(params?.markdown || params?.content || '').slice(0, 120000);
            if (!markdown.trim() && !params?.report_data) throw new Error('report_content_empty');
            const reportsDir = path.join(app.getPath('documents'), 'BlackboxAnalyze-Reports');
            fs.mkdirSync(reportsDir, { recursive: true });
            const rawName = String(params?.filename || title).replace(/[\\/:*?"<>|]+/g, '_').replace(/\s+/g, '_').slice(0, 64) || 'security_report';
            const stamp = new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-');
            const baseName = rawName.replace(/\.(pdf|html?)$/i, '');
            const fileName = rawName.toLowerCase().endsWith('.pdf') ? rawName : `${baseName}_${stamp}.pdf`;
            const htmlFileName = fileName.replace(/\.pdf$/i, '.html');
            const outPath = path.join(reportsDir, fileName);
            const htmlPath = path.join(reportsDir, htmlFileName);
            const operator = managedSession?.user?.display_name || managedSession?.user?.username || '安全工程师';
            const rongjiReport = getRongjiReport();
            const model = rongjiReport.parseMarkdownToRongjiModel({
              title,
              target,
              markdown,
              operator,
              generatedAt: new Date(),
              reportData: params?.report_data || null,
            });
            const htmlDoc = typeof params?.html === 'string' && params.html.trim()
              ? params.html
              : rongjiReport.buildRongjiReportHtml(model);
            fs.writeFileSync(htmlPath, htmlDoc, 'utf8');
            const pdfWin = new BrowserWindow({ show: false, width: 900, height: 1200, webPreferences: { javascript: false, sandbox: true } });
            try {
              const dataUrl = 'data:text/html;charset=utf-8;base64,' + Buffer.from(htmlDoc, 'utf8').toString('base64');
              await pdfWin.loadURL(dataUrl);
              const buf = await pdfWin.webContents.printToPDF(rongjiReport.PDF_PRINT_OPTIONS);
              fs.writeFileSync(outPath, buf);
              recordManagedActivity('client_report_exported', { target, detail: `生成 PDF 报告: ${fileName}` });
              return {
                ok: true,
                path: outPath,
                html_path: htmlPath,
                filename: fileName,
                html_filename: htmlFileName,
                bytes: buf.length,
                html_bytes: Buffer.byteLength(htmlDoc, 'utf8'),
              };
            } finally {
              if (!pdfWin.isDestroyed()) pdfWin.destroy();
            }
          },
          'browser-open': async params => {
            checkManagedFeaturePermission('browser-open');
            const rawUrl = String(params?.url || '').trim();
            if (!/^https?:\/\//i.test(rawUrl)) throw new Error('invalid_url');
            enforceManagedTargetScope(rawUrl, 'kernel:browser-open');
            const parsedUrl = new URL(rawUrl);
            // Always open the side browser pane & ensure an isolated webview exists even in unbound chat sessions.
            scope = parsedUrl.origin;
            paused = false;
            browserVisible = true;
            if (frozenContents) {
              freezePermitOnce = true;
              setTimeout(() => { freezePermitOnce = false; }, 2000);
            }
            if (win?.webContents && !win.webContents.isDestroyed?.()) {
              await win.webContents.executeJavaScript("window.dispatchEvent(new CustomEvent('bba-open-browser-panel'))").catch(() => {});
            }
            await new Promise(r => setTimeout(r, 220));
            if (!view?.webContents || view.webContents.isDestroyed?.()) {
              await attachTarget(activeTask?.id || null, { targetOrigin: parsedUrl.origin });
              await new Promise(r => setTimeout(r, 220));
            }
            if (!view?.webContents || view.webContents.isDestroyed?.()) throw new Error('调查浏览器不可用');
            try { view.setVisible(true); } catch {}
            try {
              await view.webContents.loadURL(parsedUrl.href);
            } catch (err) {
              if (!/-3\b|ERR_ABORTED/.test(String(err?.message || err))) throw err;
            }
            await new Promise(r => setTimeout(r, 450));
            const title = await view.webContents.executeJavaScript('String(document.title || "")').catch(() => '');
            const currentUrl = view.webContents.getURL();
            if (!browserTaskId && currentUrl && /^https?:\/\//i.test(currentUrl)) {
              try { scope = new URL(currentUrl).origin; } catch {}
            }
            recordManagedActivity('client_browser_navigate', { target: currentUrl || parsedUrl.href, detail: '内核打开侧边浏览器' });
            return { ok: true, url: currentUrl || parsedUrl.href, title };
          },
          'browser-inspect': async (params = {}) => {
            checkManagedFeaturePermission('browser-inspect');
            if (!view?.webContents || view.webContents.isDestroyed?.()) throw new Error('调查浏览器不可用');
            const includeResources = params?.include_resources === true;
            const script = `(() => {
              const vis = el => {
                if (!el) return false;
                const r = el.getBoundingClientRect();
                const s = getComputedStyle(el);
                return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none';
              };
              const cssPath = el => {
                if (el.id) return '#' + CSS.escape(el.id);
                const tag = el.tagName.toLowerCase();
                const name = el.getAttribute('name');
                if (name) return tag + '[name="' + name.replace(/"/g, '\\"') + '"]';
                const cls = [...el.classList].slice(0, 2).map(c => '.' + CSS.escape(c)).join('');
                return tag + cls;
              };
              const buttons = [...document.querySelectorAll('button, a, input[type="button"], input[type="submit"], [role="button"]')]
                .filter(vis).slice(0, 40).map((el, i) => ({
                  index: i,
                  tag: el.tagName.toLowerCase(),
                  id: el.id || '',
                  text: (el.innerText || el.value || el.getAttribute('aria-label') || '').trim().replace(/\\s+/g, ' ').slice(0, 80),
                  selector: cssPath(el),
                }));
              const inputs = [...document.querySelectorAll('input:not([type="hidden"]):not([type="button"]):not([type="submit"]), textarea, select')]
                .filter(vis).slice(0, 25).map((el, i) => ({
                  index: i,
                  tag: el.tagName.toLowerCase(),
                  id: el.id || '',
                  name: el.getAttribute('name') || '',
                  type: el.getAttribute('type') || '',
                  placeholder: el.getAttribute('placeholder') || '',
                  value: String(el.value || '').slice(0, 120),
                  selector: cssPath(el),
                }));
              const forms = [...document.querySelectorAll('form')].slice(0, 10).map((f, i) => ({
                index: i,
                id: f.id || '',
                action: f.getAttribute('action') || '',
                method: (f.getAttribute('method') || 'GET').toUpperCase(),
                selector: cssPath(f),
              }));
              const text = String(document.body?.innerText || '').replace(/\\n{3,}/g, '\\n\\n').slice(0, 2800);
              const out = { url: location.href, title: document.title || '', forms, buttons, inputs, text_excerpt: text };
              if (${includeResources ? 'true' : 'false'}) {
                const seen = new Set();
                const pushScript = (raw) => {
                  try {
                    const resolved = new URL(String(raw || ''), location.href);
                    if ((resolved.protocol === 'http:' || resolved.protocol === 'https:') && !seen.has(resolved.href)) {
                      seen.add(resolved.href);
                    }
                  } catch {}
                };
                for (const s of document.scripts || []) {
                  if (s && s.src) pushScript(s.src);
                }
                try {
                  for (const r of performance.getEntriesByType('resource') || []) {
                    if (!r || !r.name) continue;
                    if (r.initiatorType === 'script' || /\\.m?js(?:$|\\?)/i.test(r.name)) {
                      pushScript(r.name);
                    }
                  }
                } catch {}
                out.loaded_scripts = [...seen].slice(0, 40);
              }
              return out;
            })()`;
            const inspected = await view.webContents.executeJavaScript(script, true);
            if (params?.include_session === true && params?.target_url && inspected?.url) {
              try {
                const reqUrl = new URL(String(params.target_url));
                const curUrl = new URL(String(inspected.url));
                if (reqUrl.origin === curUrl.origin && view.webContents.session?.cookies?.get) {
                  const cookies = await view.webContents.session.cookies.get({ url: reqUrl.href });
                  if (Array.isArray(cookies) && cookies.length) {
                    const header = cookies
                      .filter(c => c && c.name && !/[\r\n]/.test(String(c.name)) && !/[\r\n]/.test(String(c.value ?? '')))
                      .map(c => `${c.name}=${c.value}`)
                      .join('; ');
                    if (header) inspected.cookie_header = header;
                  }
                }
              } catch {}
            }
            return inspected;
          },
          'browser-click': async params => {
            checkManagedFeaturePermission('browser-click');
            if (!view?.webContents || view.webContents.isDestroyed?.()) throw new Error('调查浏览器不可用');
            const selector = String(params?.selector || '').trim();
            const text = String(params?.text || '').trim();
            const index = Number.isInteger(params?.index) ? params.index : -1;
            if (!selector && !text && index < 0) throw new Error('selector_or_text_required');
            const payload = JSON.stringify({ selector, text, index });
            const clicked = await view.webContents.executeJavaScript(`(async () => {
              const p = ${payload};
              const sleep = ms => new Promise(r => setTimeout(r, ms));
              const ensureCursor = () => {
                let c = document.getElementById('__bba_ai_cursor__');
                if (!c) {
                  c = document.createElement('div');
                  c.id = '__bba_ai_cursor__';
                  c.style.cssText = 'position:fixed;left:0;top:0;z-index:2147483647;pointer-events:none;transition:transform 0.38s cubic-bezier(0.22,1,0.36,1),opacity 0.22s ease;transform:translate3d(40px,40px,0);display:flex;align-items:flex-start;gap:4px;filter:drop-shadow(0 3px 8px rgba(15,23,42,0.28));';
                  c.innerHTML = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" style="flex:none;transition:transform 0.12s ease"><path d="M4 2.5L19.5 11.2L12.6 13.1L9.2 19.8L4 2.5Z" fill="#111827" stroke="#ffffff" stroke-width="1.8" stroke-linejoin="round"/></svg><span style="margin-top:14px;padding:2px 7px;border-radius:999px;background:#111827;color:#ffffff;font:600 11px/1.3 system-ui,-apple-system,sans-serif;letter-spacing:0.01em;white-space:nowrap;border:1px solid rgba(255,255,255,0.25);">DeepSeek</span>';
                  document.documentElement.appendChild(c);
                  const hideOnUserInteract = () => {
                    if (window.__bbaCursorActive) return;
                    c.style.opacity = '0';
                  };
                  window.addEventListener('scroll', hideOnUserInteract, { passive: true, capture: true });
                  window.addEventListener('wheel', hideOnUserInteract, { passive: true });
                  window.addEventListener('pointermove', hideOnUserInteract, { passive: true });
                }
                if (window.__bbaCursorHideTimer) clearTimeout(window.__bbaCursorHideTimer);
                window.__bbaCursorActive = true;
                c.style.opacity = '1';
                return c;
              };
              const scheduleCursorHide = () => {
                window.__bbaCursorActive = false;
                if (window.__bbaCursorHideTimer) clearTimeout(window.__bbaCursorHideTimer);
                window.__bbaCursorHideTimer = setTimeout(() => {
                  const c = document.getElementById('__bba_ai_cursor__');
                  if (c && !window.__bbaCursorActive) c.style.opacity = '0';
                }, 1800);
              };
              const rippleAt = (x, y) => {
                const r = document.createElement('div');
                r.style.cssText = 'position:fixed;left:' + (x - 14) + 'px;top:' + (y - 14) + 'px;width:28px;height:28px;border-radius:999px;border:2px solid #111827;background:rgba(17,24,39,0.14);pointer-events:none;z-index:2147483646;transform:scale(0.35);opacity:0.95;transition:transform 0.36s ease-out,opacity 0.36s ease-out;';
                document.documentElement.appendChild(r);
                requestAnimationFrame(() => { r.style.transform = 'scale(1.65)'; r.style.opacity = '0'; });
                setTimeout(() => r.remove(), 400);
              };
              const vis = el => {
                if (!el) return false;
                const r = el.getBoundingClientRect();
                const s = getComputedStyle(el);
                return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none';
              };
              let target = null;
              if (p.selector) {
                try { target = document.querySelector(p.selector); } catch {}
              }
              if (!target) {
                const all = [...document.querySelectorAll('button, a, input[type="button"], input[type="submit"], [role="button"]')].filter(vis);
                if (p.index >= 0 && all[p.index]) target = all[p.index];
                else if (p.text) {
                  target = all.find(el => (el.innerText || el.value || '').trim() === p.text)
                    || all.find(el => (el.innerText || el.value || '').includes(p.text));
                }
              }
              if (!target) return { clicked: false, error: 'element_not_found' };
              target.scrollIntoView({ behavior: 'smooth', block: 'center' });
              await sleep(180);
              const rect = target.getBoundingClientRect();
              const cx = Math.max(8, Math.min(window.innerWidth - 8, rect.left + rect.width / 2));
              const cy = Math.max(8, Math.min(window.innerHeight - 8, rect.top + rect.height / 2));
              const cursor = ensureCursor();
              cursor.style.transform = 'translate3d(' + Math.round(cx) + 'px,' + Math.round(cy) + 'px,0)';
              const prevOutline = target.style.outline;
              const prevOffset = target.style.outlineOffset;
              target.style.outline = '2px solid #111827';
              target.style.outlineOffset = '2px';
              await sleep(400);
              const svg = cursor.querySelector('svg');
              if (svg) svg.style.transform = 'scale(0.84)';
              rippleAt(cx, cy);
              await sleep(120);
              if (svg) svg.style.transform = 'scale(1)';
              target.click();
              scheduleCursorHide();
              setTimeout(() => {
                target.style.outline = prevOutline;
                target.style.outlineOffset = prevOffset;
              }, 350);
              return { clicked: true, label: (target.innerText || target.value || target.id || target.tagName).trim().slice(0, 80) };
            })()`, true);
            await new Promise(r => setTimeout(r, 450));
            for (let w = 0; w < 12; w += 1) {
              if (!view?.webContents?.isLoading?.()) break;
              await new Promise(r => setTimeout(r, 200));
            }
            const after = await view.webContents.executeJavaScript(`(() => ({
              url: location.href,
              title: document.title || '',
              text_excerpt: String(document.body?.innerText || '').replace(/\\n{3,}/g, '\\n\\n').slice(0, 2600),
            }))()`, true).catch(() => ({}));
            return { ...clicked, ...after };
          },
          'browser-fill': async params => {
            checkManagedFeaturePermission('browser-fill');
            if (!view?.webContents || view.webContents.isDestroyed?.()) throw new Error('调查浏览器不可用');
            const selector = String(params?.selector || '').trim();
            const placeholder = String(params?.placeholder || '').trim();
            const value = String(params?.value ?? '');
            if (!selector && !placeholder) throw new Error('selector_or_placeholder_required');

            // `mode` decides how the value gets in. `insert` (default) and `keystrokes` both go
            // through CDP, so the events are trusted and a framework sees them. `dom` is the old
            // el.value assignment, kept only for a page where CDP is unavailable -- it fails
            // silently on a controlled input, which is why it is no longer the default.
            const mode = ['insert', 'keystrokes', 'dom'].includes(String(params?.mode || ''))
              ? String(params.mode) : 'insert';

            const cdpFill = getCdpFill();
            const locate = await view.webContents.executeJavaScript(
              cdpFill.buildLocateScript({ selector, placeholder }), true);
            if (!locate || locate.status !== 'ready') {
              return { filled: false, error: locate?.status || 'input_not_found', mode };
            }

            const target = { selector, placeholder, expected: value };

            if (mode === 'dom') {
              // The legacy path, unchanged in behaviour so an existing caller that depends on it
              // still works. It is reported as unverified because it cannot be verified: the DOM
              // value is not evidence that the page accepted anything.
              const result = await view.webContents.executeJavaScript(`(() => {
                const sel = ${JSON.stringify(selector)};
                const ph = ${JSON.stringify(placeholder)};
                const clean = v => String(v || '').replace(/\\s+/g, ' ').trim();
                let el = null;
                if (sel) { try { el = document.querySelector(sel); } catch (e) {} }
                if (!el && ph) {
                  el = [...document.querySelectorAll('input, textarea, select')]
                    .find(node => clean(node.getAttribute('placeholder')).includes(ph));
                }
                if (!el) return { filled: false, error: 'input_not_found' };
                el.focus();
                el.value = ${JSON.stringify(value)};
                el.dispatchEvent(new Event('input', { bubbles: true }));
                el.dispatchEvent(new Event('change', { bubbles: true }));
                return { filled: true, dom_value_set: true };
              })()`, true);
              return { ...result, mode: 'dom', verified: false,
                note: 'DOM 赋值不产生可信事件；受控组件会静默失败，结果未经验证' };
            }

            // Real input. The field is already focused by the locate script.
            const before = await view.webContents.executeJavaScript(
              cdpFill.buildVerifyScript(target), true).catch(() => null);

            const fill = await withMcpBrowserDebugger(view.webContents, debug =>
              cdpFill.fillFocusedField(debug, value, {
                mode,
                minDelayMs: Number(params?.min_delay_ms) || undefined,
                maxDelayMs: Number(params?.max_delay_ms) || undefined,
                seed: Number(params?.seed) || undefined,
              }));

            if (!fill.ok) {
              return { filled: false, error: fill.reason, detail: fill.detail, mode };
            }

            // A framework revert only shows up on the next render, so the read-back waits.
            await new Promise(resolve => setTimeout(resolve, cdpFill.VERIFY_SETTLE_MS));
            const after = await view.webContents.executeJavaScript(
              cdpFill.buildVerifyScript(target), true).catch(() => null);

            const verdict = cdpFill.interpretVerification(before, after, value);
            return {
              filled: verdict.ok,
              mode,
              verified: verdict.ok,
              chars: fill.chars,
              elapsed_ms: fill.elapsedMs,
              is_password: Boolean(locate.is_password),
              // The value itself is never echoed back for a password field.
              value: locate.is_password ? null : (after?.value ?? null),
              ...(verdict.ok ? {} : { error: verdict.reason, detail: verdict.detail }),
            };
          },
          'browser-screenshot': async () => {
            checkManagedFeaturePermission('browser-screenshot');
            if (!view?.webContents || view.webContents.isDestroyed?.()) throw new Error('调查浏览器不可用');
            const url = String(view.webContents.getURL() || '').trim();
            const title = await view.webContents.executeJavaScript('String(document.title || "")').catch(() => '');
            let dataUrl = '';
            try {
              const img = await view.webContents.capturePage();
              if (img && !img.isEmpty()) {
                const resized = img.getSize().width > 1280 ? img.resize({ width: 1280 }) : img;
                dataUrl = `data:image/jpeg;base64,${resized.toJPEG(82).toString('base64')}`;
              }
            } catch {
              const dbg = view.webContents.debugger;
              const wasAttached = Boolean(dbg && dbg.isAttached && dbg.isAttached());
              if (dbg && !wasAttached) dbg.attach('1.3');
              const shot = await dbg.sendCommand('Page.captureScreenshot', { format: 'jpeg', quality: 80, captureBeyondViewport: false });
              if (shot?.data) dataUrl = `data:image/jpeg;base64,${shot.data}`;
              if (dbg && !wasAttached && dbg.isAttached()) dbg.detach();
            }
            if (!dataUrl) throw new Error('screenshot_empty');
            return { ok: true, url, title, dataUrl };
          },
          'drive-xss-probe': async params=>{
            if(contextResetting)throw new Error('conversation_context_busy');
            checkManagedFeaturePermission('drive-xss-probe');
            const id=String(params.task_id||activeTask?.id||'');
            if(!id)throw new Error('no_task');
            // `mcpInternalEvent()` is the same synthetic sender the MCP path uses: this
            // caller has no Electron event, and the bridge token already established who is
            // asking.
            return action(mcpInternalEvent(),'drive-xss-probe',{
              task_id:id,
              payload:params.payload,
              field:params.field,
              seed:params.seed,
              trigger:params.trigger,
              discover_storage:params.discover_storage,
              // The template route: the kernel bridge has to forward these or the plugin's
              // `template_selector` never reaches the probe, and the tool falls back to the
              // form path -- which is exactly the silent degradation this route exists to
              // prevent.
              template_selector:params.template_selector,
              seed_key:params.seed_key,
            });
          },
        } });
      }
      const bridgeAddress=await kernelBridge.start();
      let runtimeProfile=String(data?.profile||process.env.BBA_DSH_PROFILE||'bba-audit');
      if(!data?.profile&&!process.env.BBA_DSH_PROFILE){
        const profilesRoot=path.join(require('node:os').homedir(),'.dsh','profiles');
        const pluginSource=app.isPackaged?path.join(process.resourcesPath,'bba-plugin'):
          path.resolve(__dirname,'..','dsh-plugin-bba');
        const approvalPluginSource=app.isPackaged?path.join(process.resourcesPath,'approval-bridge-plugin'):
          path.resolve(__dirname,'..','dsh-plugin-approval-bridge');
        runtimeProfile=require('./dsh-managed-profile.cjs')
          .stageManagedProfile(profilesRoot,runtimeProfile,pluginSource,{approvalPluginSource}).profile;
      }
      const profileDir=path.join(require('node:os').homedir(),'.dsh','profiles',runtimeProfile);
      const bindingContract=require('./dsh-plugin-contract.cjs').inspectBindingPlugin(profileDir).state;
      // Agent mode gates the cerebellum env: ds-only sends nothing (the
      // cerebellum tools then report unavailable in the kernel), rj-only
      // points them at the same RJ endpoint that is driving the conversation.
      const cerebellumEnabled = agentMode !== 'ds-only';
      const cerebellumUrl = !cerebellumEnabled ? null
        : (managedMm && managedMm.cerebellum_base_url)
        ? modelConnection.validBaseUrl(managedMm.cerebellum_base_url)
        : (typeof modelConnection !== 'undefined' ? modelConnection.validBaseUrl(data?.cerebellum_base_url) : '');
      const cerebellumModel = !cerebellumEnabled ? ''
        : (managedMm && managedMm.cerebellum_model)
        ? String(managedMm.cerebellum_model).trim()
        : (typeof data?.cerebellum_model === 'string' && data.cerebellum_model.trim().length > 0 && data.cerebellum_model.trim().length <= 200 ? data.cerebellum_model.trim() : '');
      const cerebellumKey = (managedMm && managedMm.cerebellum_api_key ? String(managedMm.cerebellum_api_key).trim() : '')
        || (cerebellumUrl && saved?.baseUrl && cerebellumUrl === saved.baseUrl ? saved?.apiKey : '')
        || (cerebellumUrl && typeof modelConnection !== 'undefined' ? await modelConnection.readSecret(cerebellumUrl) : '')
        || saved?.apiKey
        || process.env.BBA_CEREBELLUM_API_KEY
        || process.env.BBA_DEEPSEEK_API_KEY
        || process.env.BBA_LOCAL_API_KEY
        || '';
      const bridge=createDshBridge({
        profile:runtimeProfile,
        patch:saved?saved.patch:(typeof data?.patch==='string'?data.patch:undefined),
        cwd:workspace.path,
        provider:String(data?.provider||process.env.BBA_DSH_PROVIDER||'bba-local'),
        model:resolvedModel,
        env:{
          ...(saved&&saved.apiKey?{BBA_LOCAL_API_KEY:saved.apiKey}:{}),
          ...(typeof data?.audit_api==='string'?{BBA_AUDIT_API:data.audit_api}
            :(process.env.BBA_AUDIT_API?{BBA_AUDIT_API:process.env.BBA_AUDIT_API}
              :(process.env.BBA_TASK_API_ORIGIN?{BBA_AUDIT_API:process.env.BBA_TASK_API_ORIGIN}:{}))),
          ...((process.env.BBA_LOCAL_API_KEY||(saved&&saved.apiKey))?{}:{BBA_LOCAL_API_KEY:'local-loopback'}),
          // The kernel reads its permission preset from this variable; without it every
          // session is locked to workspace-write and a tool that needs wider access can
          // only fail. Only the three presets the kernel defines are accepted.
          ...(PERMISSION_MODES.includes(String(data?.permission_mode||''))
            ?{DSH_PERMISSION_MODE:String(data.permission_mode)}:{}),
          // Optional cerebellum (auxiliary model) public/local endpoint, model & API key.
          ...(cerebellumUrl ? { BBA_CEREBELLUM_BASE_URL: cerebellumUrl } : {}),
          ...(cerebellumModel ? { BBA_CEREBELLUM_MODEL: cerebellumModel } : {}),
          ...(cerebellumKey ? { BBA_CEREBELLUM_API_KEY: cerebellumKey } : {}),
          // Exported MCP servers config & active SSH execution target for kernel tools.
          ...(typeof getCustomizationsStore === 'function' ? { BBA_MCP_CONFIG_PATH: getCustomizationsStore().exportedMcpFile } : {}),
          DSH_WEB_FETCH_PROVIDER: process.env.DSH_WEB_FETCH_PROVIDER || 'bba-http-fetch',
          ...(typeof getSshManager === 'function' && getSshManager().getActiveEnvironment().mode === 'ssh' && getSshManager().getActiveEnvironment().alias
            ? {
                BBA_SSH_ACTIVE_HOST: getSshManager().getActiveEnvironment().alias,
                ...(getSshManager().getActiveEnvironment().remoteDir
                  ? { BBA_SSH_REMOTE_DIR: getSshManager().getActiveEnvironment().remoteDir }
                  : {}),
              }
            : {}),
          // Managed policy probe cluster, shared OOB & team suppression rules.
          ...resolveManagedProbeEnv(),
          // Where the kernel can reach this window's control channel, and the secret that
          // proves the request came from the kernel we started.
          ...kernelBridge.env(),
        },
      });
      let bridgeExited=false;
      let bridgeStderrTail='';
      bridge.onEvent(event=>{
        if(event?.type==='bridge/exit'){
          bridgeExited=true;
          if(dshBridge===bridge){dshBridge=null;dshWorkspace=null;dshBindingContract='unavailable';}
        }
        // The plugin announces its command service on stderr. Reading it here is how the
        // desktop learns where the host commands live.
        if(event&&event.type==='bridge/stderr'){
          const line=String(event.text||event.data||event.line||'');
          bridgeStderrTail=(bridgeStderrTail+line).slice(-800);
          const announcement=readCommandServiceAnnouncement(line);
          if(announcement)dshCommandService=announcement;
        }
        // Keep facts that explain a silent failure (stderr text, exit, or non-completed turn/end).
        if(event&&(event.type==='bridge/exit'||event.type==='bridge/stderr'))
          console.error('[dsh]', event.type, String(event.text||event.line||JSON.stringify(event.data||'')).slice(0,400));
        if(event&&event.type==='turn/end'&&event.data?.reason?.kind&&event.data.reason.kind!=='completed')
          console.error('[dsh] turn/end', JSON.stringify(event.data).slice(0,600));
        try{ win?.webContents?.send('workbench-event',{type:'dsh',event}); }catch{}
      });
      // `start()` waits for the kernel's `initialize` reply. If that reply never comes the
      // IPC call would hang forever and the UI would sit on "正在连接" with no way out, so
      // the wait is bounded and the bridge is only adopted once it actually answered.
      try{
        const ready = await Promise.race([
          bridge.start(),
          new Promise((_, reject) => setTimeout(
            () => reject(new Error('dsh_start_timeout')), 90000)),
        ]);
        if(bridgeExited)throw new Error('dsh_exited_during_start');
        console.error('[dsh-start] start() returned');
        dshBridge=bridge;
        dshWorkspace=workspace;
        dshBindingContract=bindingContract;
        watchApprovalBridge();
        let contextWindow = null;
        try {
          const base = typeof modelConnection !== 'undefined' ? modelConnection.validBaseUrl(saved?.baseUrl || data?.base_url || '') : '';
          if (base) {
            const key = saved?.apiKey || process.env.BBA_DEEPSEEK_API_KEY || process.env.BBA_LOCAL_API_KEY || '';
            const r = await fetch(`${base.replace(/\/+$/, '')}/models`, {
              headers: key ? { authorization: `Bearer ${key}` } : {},
              signal: AbortSignal.timeout(2500),
            });
            if (r.ok) {
              const payload = await r.json().catch(() => null);
              const list = Array.isArray(payload?.data) ? payload.data : [];
              const hit = list.find(m => m?.id === resolvedModel) || list[0];
              const maxLen = Number(hit?.max_model_len || hit?.context_length || hit?.context_window || hit?.max_context_tokens || 0);
              if (Number.isFinite(maxLen) && maxLen > 0) contextWindow = maxLen;
            }
          }
        } catch { /* optional metadata; omit when endpoint does not expose max_model_len */ }
        // Report the model that was actually resolved: the strip showed the placeholder otherwise.
        return {ready:true,server_info:ready?.serverInfo||null,pid:bridge.pid,model:resolvedModel,
          context_window:contextWindow,
          workspace_id:workspace.id,workspace_path:workspace.path};
      }catch(error){
        dshBridge=null;
        dshWorkspace=null;
        const errMsg = String(error?.message || error || 'dsh_start_failed').slice(0, 300);
        if (!data?.prewarm) {
          dshLastError = bridgeStderrTail ? `${errMsg} | ${bridgeStderrTail.trim().slice(-240)}` : errMsg;
          try {
            require('node:fs').writeFileSync(
              require('node:path').join(app.getPath('userData'), 'dsh-last-error.log'),
              `[${new Date().toISOString()}] ${dshLastError}\n`,
              'utf8'
            );
          } catch { /* ignore log write errors */ }
        }
        // A close that hangs would keep this handler (and every later IPC call) blocked,
        // so the cleanup is bounded too.
        const failedClose = Promise.resolve().then(()=>bridge.close());
        dshClosing=failedClose;
        failedClose.then(()=>{if(dshClosing===failedClose)dshClosing=null;},()=>{});
        try{
          await Promise.race([
            failedClose,
            new Promise((resolve) => setTimeout(resolve, 5000)),
          ]);
        }catch{}
        throw error;
      }
      } finally { dshStarting=false; workspaceStartInProgress=false; }
    }
    case 'dsh-prompt': {
      if(contextResetting)throw new Error('conversation_context_busy');
      if(!dshBridge)throw new Error('dsh_not_started');
      if(!activeTask&&dshBindingContract!=='reviewed')throw new Error('dsh_unbound_plugin_unreviewed');
      const sessionId=typeof data?.session_id==='string'?data.session_id:'';
      if(!sessionId)throw new Error('dsh_session_id_required');
      // The DSH base profile ships a coding-agent persona ("You are a coding
      // agent... use the read/glob/grep tools"). That voice is wrong for this
      // product: it makes the assistant narrate internal field names
      // (A0_source_inventory, sink_guard, bba_explain_crossing) at people who
      // asked a plain question. Prefix every turn with the role this product
      // actually has, so the answer is written for the person.
      const runtimeCtx = typeof getCustomizationsStore === 'function' && typeof getSshManager === 'function'
        ? getCustomizationsStore().buildRuntimeContextBlock(getSshManager().getActiveEnvironment())
        : '';
      const brief = runtimeCtx ? `${INVESTIGATOR_BRIEF}\n\n${runtimeCtx}` : INVESTIGATOR_BRIEF;
      return dshBridge.prompt(sessionId,`${brief}\n\n${String(data?.text||'')}`);
    }
    case 'dsh-steer': {
      if(contextResetting)throw new Error('conversation_context_busy');
      if(!dshBridge)throw new Error('dsh_not_started');
      if(!activeTask&&dshBindingContract!=='reviewed')throw new Error('dsh_unbound_plugin_unreviewed');
      const sessionId=typeof data?.session_id==='string'?data.session_id:'';
      if(!sessionId)throw new Error('dsh_session_id_required');
      const text=String(data?.text||'');
      if(!text.trim())throw new Error('dsh_steer_text_required');
      const mode=data?.mode==='followup'?'followup':'steer';
      if(dshCommandService){
        const result=await callCommandService('/agent/steer',{session_id:sessionId,text,mode});
        if(result?.delivered)return result;
        if(result?.state!=='no_session')return result;
      }
      // Fall back to regular session prompt queue if the plugin command service or agent is not active yet.
      const runtimeCtx = typeof getCustomizationsStore === 'function' && typeof getSshManager === 'function'
        ? getCustomizationsStore().buildRuntimeContextBlock(getSshManager().getActiveEnvironment())
        : '';
      const brief = runtimeCtx ? `${INVESTIGATOR_BRIEF}\n\n${runtimeCtx}` : INVESTIGATOR_BRIEF;
      const res=await dshBridge.prompt(sessionId,`${brief}\n\n${text}`);
      return { ...(res&&typeof res==='object'?res:{}), delivered:true, mode:'followup', fallback:'session_prompt' };
    }
    case 'dsh-queue-action': {
      if(!dshBridge)throw new Error('dsh_not_started');
      const sessionId=typeof data?.session_id==='string'?data.session_id:'';
      if(!sessionId)throw new Error('dsh_session_id_required');
      const itemId=typeof data?.item_id==='string'?data.item_id:'';
      if(!itemId)throw new Error('dsh_queue_item_id_required');
      const action=data?.action==='steer'?'steer':'remove';
      if(!dshCommandService)return { state:'unavailable', ok:false, reason:'command_service_unavailable' };
      return callCommandService('/agent/queue',{session_id:sessionId,item_id:itemId,action});
    }
    case 'dsh-cancel': {
      const sessionId=typeof data?.session_id==='string'?data.session_id:'';
      if(!dshBridge)return { stopped:false, cancelled:false, reason:'dsh_not_started' };
      if(dshCommandService&&sessionId){
        try{
          const res=await callCommandService('/agent/cancel',{session_id:sessionId},3000);
          if(res?.cancelled)return { stopped:true, cancelled:true, method:'agent_cancel', was_active:Boolean(res.was_active) };
        }catch{ /* fall through to process teardown if command service fails */ }
      }
      if(dshStarting)return { stopped:false, cancelled:false, reason:'dsh_start_in_progress' };
      const bridge=dshBridge;dshBridge=null;
      dshWorkspace=null;
      dshBindingContract='unavailable';
      const closing=Promise.resolve().then(()=>bridge.close());
      dshClosing=closing;
      closing.then(()=>{if(dshClosing===closing)dshClosing=null;},()=>{});
      return { stopped:true, cancelled:true, method:'process_stop', restarted:true };
    }
    case 'dsh-approval': {
      const requestId=data?.request_id;
      if(requestId===undefined||requestId===null)throw new Error('approval_request_id_required');
      const outcome=String(data?.outcome||'rejected');
      if(pendingApprovalFiles.includes(String(requestId))){
        require('node:fs').writeFileSync(approvalResponsePath(String(requestId)),
          JSON.stringify({outcome}),'utf8');
        const at=pendingApprovalFiles.indexOf(String(requestId));
        if(at>=0)pendingApprovalFiles.splice(at,1);
        return {request_id:requestId,outcome,channel:'approval_bridge'};
      }
      if(!dshBridge)throw new Error('dsh_not_started');
      return dshBridge.approve(requestId,outcome);
    }
    case 'dsh-question-answer': {
      const requestId=data?.request_id;
      if(requestId===undefined||requestId===null)throw new Error('question_request_id_required');
      if(!dshBridge)throw new Error('dsh_not_started');
      return dshBridge.answerQuestion(requestId, data?.cancelled === true
        ? { cancelled: true }
        : { answers: Array.isArray(data?.answers) ? data.answers : [] });
    }
    case 'dsh-call': {
      // Escape hatch for kernel methods this shell does not wrap yet. It exists so a missing
      // wrapper is a one-line fix rather than a dead end -- and so the UI can ask the kernel
      // what it supports instead of guessing method names.
      if(!dshBridge)throw new Error('dsh_not_started');
      const method=typeof data?.method==='string'?data.method.trim():'';
      if(!method)throw new Error('dsh_call_method_required');
      // Only session-scoped methods: this is not a general RPC surface for the renderer.
      if(!/^session\//.test(method))throw new Error('dsh_call_method_not_allowed');
      return dshBridge.call(method, data?.params&&typeof data.params==='object'?data.params:{});
    }
    case 'dsh-commands-list': {
      // The host commands the kernel offers for the current session.
      if(!dshBridge)throw new Error('dsh_not_started');
      const sessionId=typeof data?.session_id==='string'?data.session_id:'';
      if(!sessionId)throw new Error('dsh_session_id_required');
      return callCommandService('/commands/list',{session_id:sessionId});
    }
    case 'dsh-commands-execute': {
      // Run one host command. The line is the whole command, `/name` or `/name args`,
      // exactly as the kernel's own parser expects it.
      if(!dshBridge)throw new Error('dsh_not_started');
      const sessionId=typeof data?.session_id==='string'?data.session_id:'';
      if(!sessionId)throw new Error('dsh_session_id_required');
      const line=typeof data?.line==='string'?data.line.trim():'';
      if(!line.startsWith('/'))throw new Error('dsh_command_line_invalid');
      // 60s: the kernel bounds its own handlers at 60s, and a command that compacts a long
      // conversation legitimately takes a while.
      return callCommandService('/commands/execute',{session_id:sessionId,line},70000);
    }
    case 'dsh-state': {
      // Authoritative liveness: the renderer cannot see the child process, so ask the owner.
      return {running: Boolean(dshBridge), starting:dshStarting, pid: dshBridge?.pid ?? null,
        workspace_id:dshBridge?dshWorkspace?.id??null:null, workspace_path:dshBridge?dshWorkspace?.path??null:null,
        last_error: typeof dshLastError === 'string' ? dshLastError : ''};
    }
    // Frameless window: the renderer owns the title bar, so it needs these three.
    case 'window-minimize': { win.minimize(); return true; }
    case 'window-maximize': {
      if (win.isMaximized()) win.unmaximize(); else win.maximize();
      return { maximized: win.isMaximized() };
    }
    case 'window-close': {
      if (appEdition === 'admin' || (appEdition === 'managed' && !managedSession)) {
        app.quit();
        return { closed: true };
      }
      hideToTray();
      return { hidden: true };
    }
    case 'log-ring': {
      // The renderer cannot see main-process console output; this exposes the bounded
      // ring so a stuck start can be diagnosed without attaching a debugger.
      return { entries: logRing.slice(-80) };
    }
    case 'dsh-resume': {
      if(!dshBridge)throw new Error('dsh_not_started');
      const resumeId=typeof data?.session_id==='string'?data.session_id:'';
      if(!resumeId)throw new Error('dsh_session_id_required');
      return dshBridge.resume(resumeId);
    }
    case 'dsh-stop': {
      if(dshStarting)throw new Error('dsh_start_in_progress');
      if(!dshBridge)return {stopped:false};
      const bridge=dshBridge;dshBridge=null;
      dshWorkspace=null;
      dshBindingContract='unavailable';
      // Teardown must never block this channel: taskkill against a cmd.exe tree can wait
      // on a pipe that never closes, and one stuck handler blocks every later IPC call.
      // The stop is acknowledged immediately and the cleanup finishes in the background.
      const closing = Promise.resolve().then(() => bridge.close());
      dshClosing = closing;
      closing.then(() => { if(dshClosing===closing)dshClosing=null; },
        (error) => console.error('[dsh-stop] close failed:', String(error?.message||error).slice(0,160)));
      return {stopped:true};
    }
    case 'customizations-summary': {
      return {
        ...getCustomizationsStore().getSummary(),
        ssh: getSshManager().listHosts(),
      };
    }
    case 'mcp-save': {
      return getCustomizationsStore().saveMcpServer(data || {});
    }
    case 'mcp-toggle': {
      return getCustomizationsStore().toggleMcpServer(data?.id, data?.enabled);
    }
    case 'mcp-delete': {
      return getCustomizationsStore().deleteMcpServer(data?.id);
    }
    case 'mcp-test': {
      return getCustomizationsStore().testMcpServer(data || {});
    }
    case 'skills-list': {
      return { skills: getCustomizationsStore().listSkills() };
    }
    case 'skill-toggle': {
      return getCustomizationsStore().toggleSkill(data?.id, data?.enabled);
    }
    case 'skill-read': {
      return getCustomizationsStore().readSkillContent(data?.id);
    }
    case 'skill-save': {
      return getCustomizationsStore().saveCustomSkill(data || {});
    }
    case 'skill-delete': {
      return getCustomizationsStore().deleteCustomSkill(data?.id);
    }
    case 're-plugins-list': {
      return { plugins: getCustomizationsStore().listRePlugins() };
    }
    case 're-plugin-save': {
      return getCustomizationsStore().saveRePlugin(data || {});
    }
    case 're-plugin-toggle': {
      return getCustomizationsStore().toggleRePlugin(data?.id, data?.enabled);
    }
    case 're-plugin-delete': {
      return getCustomizationsStore().deleteRePlugin(data?.id);
    }
    case 're-plugin-detect': {
      return { results: await getCustomizationsStore().detectRePlugin(data?.id || null) };
    }
    case 'custom-prompt-get': {
      return getCustomizationsStore().getCustomPrompt();
    }
    case 'custom-prompt-save': {
      return getCustomizationsStore().saveCustomPrompt(data || {});
    }
    case 'update-status': {
      return updater ? updater.snapshot() : {
        supported: false, phase: 'disabled', current_version: app.getVersion(),
        available_version: '', progress_percent: null, error: 'updater_not_started',
      };
    }
    case 'update-check': {
      if (!updater) return { supported: false, phase: 'disabled', error: 'updater_not_started' };
      return await updater.check({ manual: true });
    }
    case 'update-install': {
      if (!updater) return { ok: false, error: 'updater_not_started' };
      return updater.installNow();
    }
    case 'probe-config-get': {
      return readProbeConfigFile();
    }
    case 'probe-config-save': {
      return saveProbeConfigFile({
        probe_url: data?.probe_url ?? data?.probeUrl,
        probe_token: data?.probe_token ?? data?.probeToken,
        shared_oob_domain: data?.shared_oob_domain ?? data?.sharedOobDomain,
      });
    }
    case 'probe-test': {
      return testProbeEndpoint({
        probe_url: data?.probe_url ?? data?.probeUrl,
        probe_token: data?.probe_token ?? data?.probeToken,
      });
    }
    case 'ssh-hosts-list': {
      return getSshManager().listHosts();
    }
    case 'ssh-host-save': {
      return getSshManager().saveHost({
        id: data?.id,
        alias: data?.alias,
        hostName: data?.host_name ?? data?.hostName ?? data?.host,
        user: data?.user,
        port: data?.port,
        identityFile: data?.identity_file ?? data?.identityFile,
        proxyJump: data?.proxy_jump ?? data?.proxyJump,
        remoteDir: data?.remote_dir ?? data?.remoteDir,
        appendToSshConfig: Boolean(data?.append_to_ssh_config ?? data?.appendToSshConfig),
      });
    }
    case 'ssh-host-delete': {
      return getSshManager().deleteHost(data?.id ?? data?.alias);
    }
    case 'ssh-env-select': {
      return getSshManager().selectEnvironment({
        mode: data?.mode || 'local',
        alias: data?.alias || '',
        hostId: data?.host_id ?? data?.hostId ?? '',
        remoteDir: data?.remote_dir ?? data?.remoteDir ?? '',
      });
    }
    case 'ssh-test': {
      return getSshManager().testConnection({
        hostId: data?.host_id ?? data?.hostId,
        alias: data?.alias,
        hostName: data?.host_name ?? data?.hostName ?? data?.host,
        user: data?.user,
        port: data?.port,
        identityFile: data?.identity_file ?? data?.identityFile,
        proxyJump: data?.proxy_jump ?? data?.proxyJump,
      });
    }
    case 'ssh-exec': {
      recordManagedActivity('client_ssh_exec', { target: data?.alias || data?.host_id, detail: `SSH 远程执行: ${String(data?.command || '').slice(0, 120)}` });
      return getSshManager().execRemote({
        hostId: data?.host_id ?? data?.hostId,
        alias: data?.alias,
        command: data?.command,
      });
    }
    case 'ssh-open-terminal': {
      recordManagedActivity('client_ssh_exec', { target: data?.alias || data?.host_id, detail: '打开交互式 SSH 终端' });
      return getSshManager().openInteractiveTerminal({
        hostId: data?.host_id ?? data?.hostId,
        alias: data?.alias,
      });
    }
    case 'chat': {
      if (paused) throw new Error('任务已暂停');
      if (controller) throw new Error('请等待当前回复结束');
      const input=typeof data==='string'?{messages:[{role:'user',content:data}]}:data;
      if(!input||typeof input!=='object'||Array.isArray(input)||
         Object.keys(input).some(key=>!['task_id','messages'].includes(key))||
         !Array.isArray(input.messages)||input.messages.length<1||input.messages.length>16)
        throw new Error('无效对话请求');
      boundedChatMessages(input.messages);
      const taskId=input.task_id===undefined||input.task_id===null?null:taskClient.id(input.task_id).slice(1);
      controller = new AbortController();
      try {
        if(taskId){
          // A task transcript may be reopened while Chromium is bound to a
          // different task. This endpoint is text-only and has no tools; bind
          // the request to the explicitly selected task snapshot, never to the
          // currently visible page or browser session.
          const task=activeTask?.id===taskId?activeTask:await taskClient.get(taskId);
          validateTaskRecord(task);
          const result=await taskClient.deepseekChat(taskId,{turn_id:randomUUID(),messages:input.messages},{signal:controller.signal});
          if(activeTask?.id===taskId)activeTask=result.task;
          emit('deepseek-chat-receipt',{taskId,receipt:result.receipt});
          log('DeepSeek 已返回任务绑定对话回执；未调用工具或执行探针');
          return {...result,model:result.receipt.model,responseId:result.receipt.response_id};
        }
        // Every chat turn is task-bound. The unbound free-chat lane that used to
        // call the loopback bridge directly from this process is gone: it had no
        // task snapshot, no authorization scope and no evidence binding, so its
        // replies could not be attributed to anything. Callers must select or
        // create a task first; the task service then performs the model request.
        throw new Error('对话必须绑定任务；请先选择或创建任务，由任务服务完成鉴权请求');
      } finally { controller = null; }
    }
    case 'export': {
      const { dialog } = require('electron');
      const result = await dialog.showSaveDialog(win, { defaultPath: 'blackbox-investigation.json', filters: [{ name: 'JSON', extensions: ['json'] }] });
      if (!result.canceled) {
        await fs.writeFile(result.filePath, JSON.stringify({ schema: 'bba-desktop-observation-v1', scope,
          requests: rows.map(publicNetworkRecord),
          browser_interception: browserInterception?.getState().history || [],
          findings: [], model_evaluation: 'not_evaluated' }, null, 2));
        recordManagedActivity('client_report_exported', { target: scope, detail: '导出观测抓包 JSON' });
      }
      return !result.canceled;
    }
    case 'task-report-export': {
      const taskId = taskClient.id(taskIdFrom(data)).slice(1);
      if (activeTask?.id === taskId) await flushAllBrowserEvidence();
      const { dialog } = require('electron');
      const reportExtension = process.env.BBA_SMOKE_TASK_REPORT_EXPORT_FORMAT === 'html' &&
        taskId !== smokeExistingReportTaskId ? 'html' : 'md';
      const reportDialog = smoke && process.env.BBA_SMOKE_TASK_REPORT_EXPORT === '1'
        ? { showSaveDialog: async () => ({ canceled: false, filePath: path.join(evidenceDir,
          taskId === smokeExistingReportTaskId ? `task-evidence-existing-${taskId.slice(0, 8)}.md` : `task-evidence-report.${reportExtension}`) }) }
        : dialog;
      const exportRes = await getTaskReportExport().saveTaskReport({ taskClient, taskId, dialog: reportDialog, owner: win,
        renderPdf: renderReportPdf });
      if (exportRes && !exportRes.canceled) {
        recordManagedActivity('client_report_exported', { taskId, detail: `导出任务报告 (${reportExtension})` });
      }
      return exportRes;
    }
    case 'rlhf-open-studio': {
      if (appEdition !== 'personal') {
        throw new Error('RLHF 训练工作台仅在个人版中可用');
      }
      return await openRlhfStudioWindow(win);
    }
    default: throw new Error('Unsupported action');
  }
}
/**
 * Render a report's HTML to PDF bytes.
 *
 * An offscreen BrowserWindow is the only way to get a real PDF out of Electron, and it
 * is also the right one: the page is the same HTML the `.html` export writes, so the PDF
 * and the HTML can never disagree about what the report says.
 *
 * The window is sandboxed and never shown. It loads the HTML from a data URL rather than
 * a temp file so a failed export cannot leave a stray file behind, and it is destroyed in
 * a `finally` so a render error cannot leak a hidden window.
 */
async function renderReportPdf(html) {
  const { BrowserWindow } = require('electron');
  if (typeof html !== 'string' || !html.trim()) throw new Error('PDF 渲染缺少报告内容');
  const renderer = new BrowserWindow({
    show: false,
    width: 1000,
    height: 1400,
    webPreferences: {
      nodeIntegration: false, contextIsolation: true, sandbox: true,
      webviewTag: false, javascript: false, offscreen: true,
    },
  });
  try {
    const dataUrl = 'data:text/html;charset=utf-8;base64,' +
      Buffer.from(html, 'utf8').toString('base64');
    await renderer.loadURL(dataUrl);
    return await renderer.webContents.printToPDF(getRongjiReport().PDF_PRINT_OPTIONS);
  } finally {
    try { renderer.destroy(); } catch { /* already gone */ }
  }
}

async function withMcpBrowserDebugger(contents, operation) {
  const debug = contents?.debugger;
  if (!debug || typeof debug.isAttached !== 'function' || typeof debug.sendCommand !== 'function')
    throw new Error('browser_unavailable');
  let attachedHere = false;
  try {
    if (!debug.isAttached()) { debug.attach('1.3'); attachedHere = true; }
    return await operation(debug);
  } catch (error) {
    if (['field_selection_observation_unavailable','field_select_all_not_applied']
      .includes(error?.message)) throw error;
    throw new Error('browser_input_dispatch_failed');
  } finally {
    if (attachedHere && debug.isAttached()) {
      try { debug.detach(); } catch {}
    }
  }
}
async function dispatchMcpTextReplacement(debug, value, observeSelection) {
  const controlDown = { type: 'keyDown', key: 'Control', code: 'ControlLeft',
    windowsVirtualKeyCode: 17, nativeVirtualKeyCode: 17 };
  const controlUp = { ...controlDown, type: 'keyUp', modifiers: 0 };
  const selectAllDown = { type: 'keyDown', key: 'a', code: 'KeyA', modifiers: 2,
    windowsVirtualKeyCode: 65, nativeVirtualKeyCode: 65 };
  const selectAllUp = { ...selectAllDown, type: 'keyUp' };
  await debug.sendCommand('Input.dispatchKeyEvent', controlDown);
  let selectAllHeld = false;
  try {
    await debug.sendCommand('Input.dispatchKeyEvent', selectAllDown);
    selectAllHeld = true;
    await debug.sendCommand('Input.dispatchKeyEvent', selectAllUp);
    selectAllHeld = false;
  } finally {
    if (selectAllHeld) await debug.sendCommand('Input.dispatchKeyEvent', selectAllUp).catch(() => {});
    await debug.sendCommand('Input.dispatchKeyEvent', controlUp).catch(() => {});
  }
  const selection = await observeSelection();
  if (!selection) throw new Error('field_selection_observation_unavailable');
  if (selection.status !== 'ready' || !selection.focused || selection.start !== 0 ||
      selection.end !== selection.length)
    throw new Error('field_select_all_not_applied');
  if (value) await debug.sendCommand('Input.insertText', { text: value });
  else {
    await debug.sendCommand('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Backspace', code: 'Backspace',
      windowsVirtualKeyCode: 8, nativeVirtualKeyCode: 8 });
    await debug.sendCommand('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Backspace', code: 'Backspace',
      windowsVirtualKeyCode: 8, nativeVirtualKeyCode: 8 });
  }
}
async function dispatchMcpPointer(contents, target) {
  if (!Number.isFinite(target?.x) || !Number.isFinite(target?.y) ||
      target.x < 0 || target.y < 0 || target.width <= 0 || target.height <= 0) {
    const bounds=view?.getBounds?.()||{};
    traceSmokeStartup('mcp_pointer_target_rejected',{
      x:Number.isFinite(target?.x)?target.x:null,y:Number.isFinite(target?.y)?target.y:null,
      width:Number.isFinite(target?.width)?target.width:null,height:Number.isFinite(target?.height)?target.height:null,
      view_width:Number.isFinite(bounds.width)?bounds.width:null,view_height:Number.isFinite(bounds.height)?bounds.height:null,
      visible:Boolean(browserVisible&&view?.getVisible?.())});
    throw new Error('control_not_visible');
  }
  return withMcpBrowserDebugger(contents, async debug => {
    await debug.sendCommand('Input.dispatchMouseEvent', { type: 'mouseMoved', x: target.x, y: target.y });
    await debug.sendCommand('Input.dispatchMouseEvent', { type: 'mousePressed', x: target.x, y: target.y,
      button: 'left', buttons: 1, clickCount: 1 });
    await debug.sendCommand('Input.dispatchMouseEvent', { type: 'mouseReleased', x: target.x, y: target.y,
      button: 'left', buttons: 0, clickCount: 1 });
  });
}
function mcpBrowserStatus() {
  const pageUrl = view?.webContents && !view.webContents.isDestroyed?.()
    ? mcpPublicUrl(view.webContents.getURL()) : null;
  return {
    status: view?.webContents && !view.webContents.isDestroyed?.() ? 'ready' : 'browser_unavailable',
    browser_visible: Boolean(browserVisible && view?.getVisible?.()),
    paused,
    current_page: pageUrl,
    scope: mcpPublicUrl(scope ? `${scope}/` : '') ? 'authorized_loopback_fixture' : 'not_available',
    task_status: activeTask?.status || null,
    task_bound: Boolean(activeTask && activeTask.id === browserTaskId),
    task_id: activeTask?.id || null,
    network_isolation: NETWORK_ISOLATION,
    screenshots: 'not_used',
  };
}
async function mcpReadPage() {
  const { contents, url } = mcpPageGuard();
  const result = await contents.executeJavaScript(MCP_PAGE_SNAPSHOT_SCRIPT, true);
  if (!result || typeof result !== 'object') throw new Error('page_observation_unavailable');
  return {
    status: 'observed',
    page_url: `${url.origin}${url.pathname}`,
    ...result,
    content_untrusted: true,
    field_values_returned: false,
    screenshot_requested: false,
  };
}
async function mcpClick({ role, name }) {
  const { contents, origin } = mcpPageGuard();
  const target = await contents.executeJavaScript(mcpFindControlScript(role, name), true);
  if (target?.status !== 'ready') throw new Error(target?.status || 'control_not_found');
  if (target.origin !== origin) throw new Error('browser_scope_mismatch');
  if (target.href) {
    let destination;
    try { destination = targetURL(target.href); } catch { throw new Error('local_fixture_scope_required'); }
    if (destination.origin !== origin) throw new Error('browser_scope_mismatch');
  }
  if (target.form_action) {
    let formAction;
    try { formAction = targetURL(target.form_action); } catch { throw new Error('local_fixture_scope_required'); }
    if (formAction.origin !== origin || !['get', 'post'].includes(target.form_method))
      throw new Error('browser_scope_mismatch');
  }
  const expected = {
    origin, href: target.href, form_method: target.form_method,
    form_action: target.form_action, form_target: target.form_target, x: target.x, y: target.y,
  };
  const stillMatches = await contents.executeJavaScript(
    mcpControlStillMatchesScript(role, name, expected), true);
  if (!stillMatches) throw new Error('control_changed_before_action');
  await dispatchMcpPointer(contents, target);
  await new Promise(resolve => setTimeout(resolve, 180));
  const current = mcpPageGuard();
  log('MCP 已在当前 loopback Chromium 页面派发一个经确认的语义点击');
  return {
    status: 'clicked', role, action_dispatched: true,
    page_url: `${current.url.origin}${current.url.pathname}`,
    next_step: 'read_page_before_any_follow_up_action',
    finding_authority: false,
  };
}
async function mcpFillText({ label, value }) {
  const { contents, origin } = mcpPageGuard();
  const target = await contents.executeJavaScript(mcpFindTextFieldScript(label), true);
  if (target?.status !== 'ready') throw new Error(target?.status || 'field_not_found');
  if (target.origin !== origin) throw new Error('browser_scope_mismatch');
  await dispatchMcpPointer(contents, target);
  const focused = await contents.executeJavaScript(mcpFieldFocusScript(label), true).catch(() => false);
  if (!focused) throw new Error('field_not_focused');
  await withMcpBrowserDebugger(contents, async debug => {
    await dispatchMcpTextReplacement(debug,value,()=>contents.executeJavaScript(
      mcpTextFieldSelectionStateScript(label), true).catch(() => null));
  });
  mcpPageGuard();
  await waitForMcpTextFieldValue(contents,origin,label,value);
  mcpPageGuard();
  log('MCP 已在当前 loopback Chromium 文本字段派发经确认的键盘输入；字段值未记录');
  return { status: 'filled', label, value_returned: false, value_persisted: false,
    next_step: 'read_page_before_any_follow_up_action', finding_authority: false };
}
function startBrowserMcp() {
  const { BrowserMcpServer } = getBrowserMcp();
  const { startBrowserMcpBridge } = getBrowserMcpBridge();
  const server = new BrowserMcpServer({
    status: mcpBrowserStatus,
    openLocal: url => action(mcpInternalEvent(), 'navigate', url),
    readPage: mcpReadPage,
    click: mcpClick,
    fillText: mcpFillText,
    back: () => {
      mcpPageGuard();
      return action(mcpInternalEvent(), 'back', null);
    },
  });
  const testHostClose = process.env.BBA_BROWSER_MCP_CLOSE_APP_ON_STDIN_END === '1'
    ? () => app.quit() : null;
  return startBrowserMcpBridge(server, { onHostClose: testHostClose });
}
app.whenReady().then(async () => {
  traceSmokeStartup('app_ready');
  if (sessionChainMode) {
    const { runSessionChainProbe } = require('./session-chain-probe.cjs');
    let report = null;
    try {
      report = await runSessionChainProbe({
        apiBase: sessionChainApi, resultPath: sessionChainResult });
    } catch (error) {
      try {
        require('node:fs').writeFileSync(sessionChainResult, JSON.stringify({
          status: 'failed',
          failure_class: String(error?.message || 'session_chain_probe_failed').slice(0, 200),
        }, null, 2));
      } catch {}
    }
    app.exit(report?.status === 'passed' ? 0 : 1);
    return;
  }
  Menu.setApplicationMenu(null);
  // Auto-update: managed/admin builds poll the LAN feed and install on quit.
  // Started here (not at module load) so app.isPackaged and getVersion are real,
  // and after the menu so a slow feed can never delay the first window.
  try {
    const { autoUpdater } = require('electron-updater');
    updater = autoUpdate.createUpdater({
      app,
      autoUpdater,
      edition: appEdition,
      feedUrl: autoUpdate.resolveFeedUrl({ baked: process.env.BBA_UPDATE_FEED_BAKED || '' }),
    });
    updater.start();
  } catch (error) {
    // A broken updater must never stop the app from opening.
    console.error('[update] init failed:', error && error.message);
    updater = null;
  }
  browserSessionStore=new TaskBrowserSessionStore(app.getPath('userData'),safeStorage);
  taskChatHistoryStore=new TaskChatHistoryStore(app.getPath('userData'),safeStorage);
  conversationStore=new ConversationStore(app.getPath('userData'),safeStorage);
  modelConnection.configureSecretStore({ userDataDir: app.getPath('userData'), safeStorage });
  if (process.argv.includes('--export-conversations')) {
    try {
      const outArg = process.argv.find(a => a.startsWith('--out='))?.slice('--out='.length) || '';
      const result = await syncAllReadableTranscripts({
        userDataDir: app.getPath('userData'),
        readableRoot: outArg ? path.resolve(outArg) : null,
        conversationStore,
        taskChatHistoryStore,
        readWorkspaces,
      });
      process.stdout.write(JSON.stringify({ ok: true, ...result }, null, 2) + '\n');
      app.exit(0);
    } catch (error) {
      process.stderr.write(String(error?.message || error) + '\n');
      app.exit(1);
    }
    return;
  }
  if (process.env.BBA_DISABLE_READABLE_TRANSCRIPTS !== '1' && appEdition !== 'managed') {
    setTimeout(() => {
      void syncAllReadableTranscripts({
        userDataDir: app.getPath('userData'),
        conversationStore,
        taskChatHistoryStore,
        readWorkspaces,
      }).catch(() => {});
    }, 1200);
  }
  const startSessionExportAsync = async () => {
  // Auto-export endpoint: the browser extension asks whether this window wants a session
  // for the origin it just opened, and posts one if so. Starting it here means the answer
  // is available as soon as the app is up, with no button anywhere.
  //
  // `wantsOrigin` is the whole policy: only the origin of the currently bound task is
  // wanted. An unbound window wants nothing, so the extension stays idle.
  try {
    sessionExportEndpoint = createSessionExportEndpoint({
      port: Number(process.env.BBA_SESSION_EXPORT_PORT || 8791),
      extensionId: process.env.BBA_SESSION_EXTENSION_ID || 'fehkkbgfcnolbjiiideenbmchnphbcel',
      wantsOrigin: (origin) => {
        try {
          if (!activeTask || !activeTask.target_origin) return false;
          return String(activeTask.target_origin) === String(origin);
        } catch { return false; }
      },
      importSession: async (origin, cookies) => {
        if (!activeTask || !activeTask.id) return { ok: false, reason: 'no_bound_task' };
        if (String(activeTask.target_origin) !== String(origin)) {
          return { ok: false, reason: 'origin_not_bound' };
        }
        const taskId = activeTask.id;
        // `cookie_jar` requires explicit consent (task-client rejects it otherwise, and
        // the throw surfaced here as a bare `import_failed`). Consent is the extension's
        // own act: the operator installed it and the desktop asked for this origin, so
        // the two halves of the decision are already on record.
        const response = await taskClient.importTaskSession(taskId,
          { mode: 'cookie_jar', cookies, consent: true });
        const audit = response?.audit || {};
        const ses = session.fromPartition(taskPartition(taskId));
        const installed = await installSessionCookies(ses.cookies, origin, cookies)
          .then((written) => written.installed).catch(() => 0);
        const verified = await countOriginCookies(ses.cookies, origin).catch(() => 0);
        // A page loaded before the cookie existed is still anonymous; reload it so what
        // the operator sees and what the task recorded do not disagree.
        if (installed && !paused && browserTaskId === taskId && view?.webContents &&
            !view.webContents.isDestroyed()) {
          try {
            const current = view.webContents.getURL();
            if (inScope(current, origin)) await view.webContents.loadURL(current);
          } catch { /* the page may be gone */ }
        }
        return {
          ok: true,
          installed_cookie_count: installed,
          verified_cookie_count: verified,
          auth_state: String(audit.auth?.auth_state || 'not_observed'),
          session_role_class: String(audit.auth?.session_role_class || 'unknown'),
        };
      },
    });
    // A fixed port, because the extension has to know where to ask. If it is taken, fall
    // back to an OS-assigned one and publish the real port in the handshake file, which
    // the extension reads instead of assuming.
    let started;
    try {
      started = await sessionExportEndpoint.start();
    } catch {
      sessionExportEndpoint = createSessionExportEndpoint({
        extensionId: process.env.BBA_SESSION_EXTENSION_ID || 'fehkkbgfcnolbjiiideenbmchnphbcel',
        wantsOrigin: (origin) => {
          try {
            if (!activeTask || !activeTask.target_origin) return false;
            return String(activeTask.target_origin) === String(origin);
          } catch { return false; }
        },
        importSession: async () => ({ ok: false, reason: 'endpoint_restarted' }),
      });
      started = await sessionExportEndpoint.start();
    }
    try {
      const fs = require('node:fs');
      const pathMod = require('node:path');
      // The handshake file is how the extension learns the port without a setting. It
      // carries no secret: a port and the extension id, both already public.
      fs.writeFileSync(
        pathMod.join(app.getPath('userData'), 'session-export.json'),
        JSON.stringify({ port: started.port, extension_id:
          process.env.BBA_SESSION_EXTENSION_ID || 'fehkkbgfcnolbjiiideenbmchnphbcel' }) + '\n');
      fs.appendFileSync(
        pathMod.join(app.getPath('userData'), 'session-export.log'),
        new Date().toISOString() + ' listening on 127.0.0.1:' + started.port + '\n');
    } catch {}
    console.error('[session-export] listening on 127.0.0.1:' + started.port);
  } catch (error) {
    // The app must start even if the endpoint cannot: an extension convenience is not
    // worth a hard failure.
    try {
      require('node:fs').appendFileSync(
        require('node:path').join(app.getPath('userData'), 'session-export.log'),
        new Date().toISOString() + ' FAILED: ' + String(error?.message || error).slice(0, 300) + '\n');
    } catch {}
    console.error('[session-export] failed to start:', String(error?.message || error).slice(0, 160));
    sessionExportEndpoint = null;
  }
  };
  const hideMcpE2e = mcpBrowser && process.env.BBA_MCP_E2E_HIDDEN === '1';
  // Clamp to the usable screen area. A fixed 1520x980 window on a 1536x816 work
  // area pushed the bottom 164px (where the composer lives) off-screen, and the UI
  // body is overflow:hidden, so the operator could not see or reach the input box.
  const workArea = require('electron').screen.getPrimaryDisplay().workAreaSize;
  const windowTitle = appEdition === 'admin'
    ? 'Blackbox Analyze · 管理版控制端'
    : (appEdition === 'managed' ? 'Blackbox Analyze · 管理版' : 'BlackboxAnalyze');
  const shouldShowOnReady = (!smoke && !hideMcpE2e) || process.env.BBA_SMOKE_FOREGROUND_CAPTURE === '1';
  win = new BrowserWindow({ title: windowTitle, width: Math.min(1520, workArea.width), height: Math.min(980, workArea.height), minWidth: 1100, minHeight: 560, show: false, backgroundColor: '#f5f6f8', frame: false, titleBarStyle: 'hidden', icon: path.join(__dirname, 'build', 'icon.ico'), webPreferences: { preload: path.join(__dirname, 'preload.cjs'), contextIsolation: true, sandbox: true, nodeIntegration: false, webviewTag: true } });
  if (shouldShowOnReady) {
    win.once('ready-to-show', () => {
      if (!win.isDestroyed()) win.show();
    });
  }
  void startSessionExportAsync();
  win.webContents.on('render-process-gone',(_event,details)=>traceSmokeStartup('main_renderer_gone',details||{}));
  // Renderer console is otherwise invisible: a load-time throw leaves the window painted with static
  // HTML and no explanation anywhere.
  win.webContents.on('console-message',(_event,level,message,line,source)=>{
    if(level>=2)console.error('[renderer]',String(message).slice(0,300),source?`(${source}:${line})`:'');
  });
  // The window's own webContents never opens a window -- the UI is one page. But a
  // webview's `window.open` bubbles up to its host, so this handler is also the gate for
  // the task browser's popups, and a flat `deny` here is what made every social login
  // button dead: zhihu's QQ / WeChat entry opens a popup, the popup was denied, and the
  // click did nothing at all.
  //
  // A popup is admitted only when it stays on the task's site. Anything else -- an ad, a
  // tracker, a redirect to another origin -- is still denied, and the child window is
  // created with the task's partition so it shares that task's cookies and no other's.
  win.webContents.setWindowOpenHandler(({ url }) => {
    console.error('[popup] host handler url=' + String(url).slice(0, 120)
      + ' scope=' + String(scope) + ' task=' + String(activeTask?.target_origin));
    const allowed = shouldAllowPopupURL({
      url,
      scope: scope || activeTask?.target_origin || '',
      paused,
      proxyMode: targetProxyConfigured,
      hasActiveCommand: Boolean(activeBrowserExecution),
      allowExternalTargets: ALLOW_EXTERNAL_TARGETS,
    });
    if (!allowed) {
      log('已阻止站外弹窗：' + String(url).slice(0, 120));
      return { action: 'deny' };
    }
    // Same rule as the webview handler: navigate the task view, never spawn a window.
    // A child window here would have no task partition and would render blank.
    if (/^https?:\/\//i.test(String(url || '').trim())) {
      try { void view?.webContents?.loadURL?.(url); } catch { /* view gone */ }
    }
    return { action: 'deny' };
  });
  win.webContents.on('will-navigate', e => e.preventDefault());
  installBrowserWebviewHost();
  ipcMain.handle('workbench', async (event, kind, data) => {
    try {
      const result = await action(event, kind, data);
      const dto = toIpcDto(result, `reply:${String(kind || 'unknown')}`);
      if (kind === 'page-source-analyze' || kind === 'page-source-model-b')
        traceSmokeStartup('workbench_reply_dto_ready', { action: kind });
      return dto;
    } catch (error) {
      const safeError = ipcErrorDto(error);
      traceSmokeStartup('workbench_reply_failed', { action: String(kind || 'unknown').slice(0, 64),
        error_code: safeError.code,
        ...(typeof safeError.field_path === 'string' ? { field_path: safeError.field_path } : {}) });
      return safeError;
    }
  });
  if(smokeContextReset||smokeRealConversation) taskClient.list=async()=>({tasks:[],next_offset:0});
  if(smokeRealConversation){
    taskClient.get=async()=>({id:'18e1a3bd-9dca-4eb9-9f3c-8c449b4c7701',lane_mode:'source_only',target_origin:null,status:'created',revision:0});
    taskClient.streamEvents=async()=>{throw Object.assign(new Error('fixture_no_event_stream'),{status:404});};
  }
  if(smokeTaskChatHistory){
    const tasks=new Map([
      ['18e1a3bd-9dca-4eb9-9f3c-8c449b4c7701',{id:'18e1a3bd-9dca-4eb9-9f3c-8c449b4c7701',status:'created',target_origin:'http://127.0.0.1:19793',config:{}}],
      ['2e4a9d84-f75a-47bc-a6a5-a5f2d25d6342',{id:'2e4a9d84-f75a-47bc-a6a5-a5f2d25d6342',status:'created',target_origin:'http://127.0.0.1:19793',config:{}}],
    ]);
    taskClient.list=async()=>({tasks:[],next_offset:0});
    taskClient.get=async taskId=>{
      const task=tasks.get(String(taskId).toLowerCase());
      if(!task)throw new Error('task_chat_history_smoke_unknown_task');
      return task;
    };
  }
  
  win.on('closed', () => { controller?.abort();stopTaskEventStream();closeTaskPopupWindows();if (view && !view.webContents.isDestroyed()) view.webContents.close(); });
  traceSmokeStartup('window_load_started');
  // BBA_SIMPLE_UI=1 loads the compact workbench UI (the Tauri build's interface)
  // through the Tauri shim. The classic workbench stays the default so nothing
  // regresses for existing flows while the compact layout is being evaluated.
  const simpleUI = process.env.BBA_SIMPLE_UI !== '0';
  if (appEdition === 'admin') {
    const adminPrefs = editionConfig.loadAdminServerPreferences(app.getPath('userData'));
    const listenPort = Number(process.env.BBA_CONTROL_PORT || adminPrefs.port);
    const listenHost = String(process.env.BBA_CONTROL_HOST || adminPrefs.host || '0.0.0.0');
    const candidateServer = createManagedControlServer({
      host: listenHost,
      port: listenPort,
      dataDir: process.env.BBA_CONTROL_DATA_DIR || path.join(app.getPath('userData'), 'managed-control-data'),
      appVersion: app.getVersion(),
    });
    try {
      await candidateServer.start();
      adminControlServer = candidateServer;
      adminServerStartupIssue = null;
    } catch (error) {
      adminControlServer = null;
      adminServerStartupIssue = {
        code: error?.code || 'start_failed',
        port: listenPort,
        host: listenHost,
        message: error?.code === 'EADDRINUSE'
          ? `本机 ${listenPort} 端口已有控制端服务运行，可直接填写局域网地址连接`
          : String(error?.message || error),
      };
      console.error('[admin-server] startup skipped:', adminServerStartupIssue.message);
    }
    await win.loadFile(path.join(__dirname, adminPage));
    traceSmokeStartup('window_load_finished', { edition: 'admin', simpleUI });
    return;
  }
  if (appEdition === 'managed') {
    await win.loadFile(path.join(__dirname, loginPage));
    traceSmokeStartup('window_load_finished', { edition: 'managed_login', simpleUI });
    return;
  }
  await win.loadFile(path.join(__dirname, simpleUIPage));
  traceSmokeStartup('window_load_finished', { simpleUI });
  setTimeout(() => { void prewarmDshKernel(); }, 20);
  // The persisted-task capability smoke is a read-only report UI check. It
  // deliberately loads the real task detail through the task-list IPC path,
  // so it has no reason to attach a BrowserView (which can wait for a hidden
  // renderer's webview handshake). Production startup defers BrowserView attach
  // slightly so kernel prewarm and first interaction never wait on it.
  if(!smokeCapabilityUiTaskReportDom&&!smokeTaskChatHistory&&!smokeJoinedEvidenceUi&&!smokeContextReset&&!smokeRealConversation){
    const attachInitialBrowserView = async () => {
      if (!win || win.isDestroyed()) return;
      const initialBoundsSynced=await win.webContents.executeJavaScript(
        `(async()=>typeof bounds==='function'?await bounds():false)()`,true).catch(()=>false);
      traceSmokeStartup('initial_browser_bounds_sync',{synced:initialBoundsSynced===true});
      traceSmokeStartup('browser_view_attach_started');
      // The compact UI now carries a real browser slot in its right-hand panel, so the
      // handshake has somewhere to land. It still degrades honestly: if the page never
      // answers, attachTarget rejects and the app keeps running without a browser.
      try {
        await attachTarget();
        if (view && !view.webContents.isDestroyed()) view.setVisible(false);
      } catch (error) {
        traceSmokeStartup('browser_view_attach_failed', { reason: String(error?.message || error).slice(0, 120) });
        console.error('[browser] attach failed:', String(error?.message || error).slice(0, 200));
      }
      traceSmokeStartup('browser_view_attach_finished');
    };
    if (mcpBrowser && !hideMcpE2e) {
      // Packaged builds can finish loadFile before their first visible paint.
      // Present MCP's workbench now so the owned Chromium receives non-zero
      // viewport bounds before any DOM-directed browser action is accepted.
      win.show();win.focus();
      traceSmokeStartup('mcp_workbench_presented',{window_visible:win.isVisible(),window_focused:win.isFocused()});
      await attachInitialBrowserView();
    } else if (smoke) {
      await attachInitialBrowserView();
    } else {
      setTimeout(() => { void attachInitialBrowserView(); }, 100);
    }
  }
  if(smokeRealConversation){
    const report={status:'running',mode:'real_dsh_conversation',screenshots_disabled:screenshotDisabled};
    try{
      const deadline=Date.now()+45000;
      while(!(await win.webContents.executeJavaScript(`!document.querySelector('#send').disabled`))){
        if(Date.now()>deadline)throw new Error('kernel_not_ready');
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      const pidBeforeReload=dshBridge?.pid;
      const reloaded=new Promise(resolve=>win.webContents.once('did-finish-load',resolve));
      win.reload();
      await reloaded;
      while(!(await win.webContents.executeJavaScript(`!document.querySelector('#send').disabled`))){
        if(Date.now()>deadline)throw new Error('reload_not_ready');
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      report.reused_kernel=Boolean(pidBeforeReload&&dshBridge?.pid===pidBeforeReload);
      await win.webContents.executeJavaScript(`document.querySelector('#prompt').value='请读取观察摘要';document.querySelector('#composer').requestSubmit()`);
      while(!(await win.webContents.executeJavaScript(`document.querySelector('#transcript').textContent.includes('测试回答已完成。')`))){
        if(Date.now()>deadline)throw new Error('answer_not_rendered');
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      while(true){
        const list=await conversationStore.list();
        if(list.conversations.length){
          const stored=await conversationStore.load(list.conversations[0].id);
          if(JSON.stringify(stored.turns).includes('测试回答已完成。')){
            report.stored=true;
            report.first_conversation_workspace=stored.workspace_id==='default';
            report.stored_steps=stored.turns.some(turn=>Array.isArray(turn.steps)&&turn.steps.length>0);
            break;
          }
        }
        if(Date.now()>deadline)throw new Error('answer_not_saved');
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      report.tool_rendered=await win.webContents.executeJavaScript(`document.querySelectorAll('.step-status').length > 0`);
      report.missing_context_visible=await win.webContents.executeJavaScript(`[...document.querySelectorAll('.step-out')].some(el=>el.textContent.includes('没有可用的调查上下文'))`);
      report.unbound=activeTask===null;
      await win.webContents.executeJavaScript(`document.querySelector('#sidebar-new-session').click()`);
      while(!(await win.webContents.executeJavaScript(`document.body.classList.contains('new-session-view') && !document.querySelector('#send').disabled`))){
        if(Date.now()>deadline)throw new Error('new_conversation_not_ready');
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      report.default_workspace=await win.webContents.executeJavaScript(`document.querySelector('#new-workspace-select').value === 'default'`);
      while(!(await win.webContents.executeJavaScript(`document.querySelector('#conversation-list button, .independent-conversation .task-item') !== null`))){
        if(Date.now()>deadline)throw new Error('saved_conversation_not_listed');
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      await win.webContents.executeJavaScript(`document.querySelector('#conversation-list button, .independent-conversation .task-item').click()`);
      while(!(await win.webContents.executeJavaScript(`document.querySelector('#transcript').textContent.includes('测试回答已完成。')`))){
        if(Date.now()>deadline)throw new Error('saved_conversation_not_reopened');
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      report.reopened_steps=await win.webContents.executeJavaScript(`document.querySelectorAll('.turn-step').length > 0`);
      const noViewBeforeBind=!view;
      const historical=await win.webContents.executeJavaScript(`window.__TAURI__.core.invoke('dsh_request',{method:'task-bind',params:{id:'18e1a3bd-9dca-4eb9-9f3c-8c449b4c7701'}})`);
      report.legacy_without_view=noViewBeforeBind&&historical?.id==='18e1a3bd-9dca-4eb9-9f3c-8c449b4c7701';
      report.status=report.reused_kernel&&report.tool_rendered&&report.missing_context_visible&&report.unbound&&report.stored&&report.first_conversation_workspace&&report.stored_steps&&report.reopened_steps&&report.default_workspace&&report.legacy_without_view?'passed':'failed';
    }catch(error){report.status='failed';report.failure_class=String(error?.message||error).slice(0,120);}
    finally{
      if(dshBridge)await dshBridge.close().catch(()=>{});
      if(kernelBridge)await kernelBridge.stop().catch(()=>{});
      await fs.mkdir(evidenceDir,{recursive:true}).catch(()=>{});
      await fs.writeFile(path.join(evidenceDir,'real-conversation-smoke.json'),JSON.stringify(report,null,2),'utf8').catch(()=>{});
      win.close();app.exit(report.status==='passed'?0:1);
    }
  } else if(smokeContextReset){
    const withBrowser=process.env.BBA_SMOKE_CONTEXT_BROWSER==='1';
    const report={status:'running',mode:withBrowser?'context_reset_browser':'context_reset_no_browser',screenshots_disabled:screenshotDisabled};
    try{
      const id='18e1a3bd-9dca-4eb9-9f3c-8c449b4c7701';
      const origin='http://127.0.0.1:19793';
      activeTask=withBrowser?{id,status:'created',lane_mode:'website_only',target_origin:origin,config:{}}:
        {id,status:'created',lane_mode:'source_only'};
      scope=null; browserTaskId=null;
      let oldContents=null,oldProxy=null,proxyWasActive=false;
      if(withBrowser){
        await attachTarget(id,{targetOrigin:origin});
        oldContents=view?.webContents||null;
        oldProxy=targetProxy;
        proxyWasActive=Boolean(targetProxy&&targetProxyConfigured&&browserTaskId===id);
        scope=origin;
      }
      await writeBoundTask(id); await rememberLastTask(id);
      const before=await fs.readFile(lastTaskStatePath(),'utf8');
      sourceAnalysisBusy=true;
      const rejected=await win.webContents.executeJavaScript(`window.__TAURI__.core.invoke('dsh_request',{method:'conversation-reset-context',params:{}}).then(()=>false,()=>true)`);
      const retained=activeTask?.id===id;
      sourceAnalysisBusy=false;
      let flushFailureRejected=true,viewRetainedOnFailure=true,pendingRetained=true,fixtureSaved=0;
      let proxyFailureRejected=true,proxyRetainedOnFailure=true,taskRetainedOnProxyFailure=true,firstListenerClosed=true;
      if(withBrowser){
        let serviceFails=true;
        taskClient.recordBrowserObservations=async (taskId,batch)=>{
          if(serviceFails)throw new Error('fixture_observation_save_failed');
          if(taskId!==id)throw new Error('fixture_task_mismatch');
          fixtureSaved+=batch.observations.length;
          return {task:activeTask,count:batch.observations.length,duplicate:false};
        };
        pendingObservations.push({kind:'request',method:'GET',path:'/fixture',query_keys:[],resource_type:'document',status:200});
        flushFailureRejected=await win.webContents.executeJavaScript(`window.__TAURI__.core.invoke('dsh_request',{method:'conversation-reset-context',params:{}}).then(()=>false,()=>true)`);
        viewRetainedOnFailure=Boolean(view?.webContents===oldContents&&!oldContents.isDestroyed()&&activeTask?.id===id&&targetProxy===oldProxy);
        pendingRetained=Boolean(observationBatch?.observations.length===1);
        serviceFails=false;
        let failClose=true;
        oldProxy.secureServer={listening:true,close(callback){
          if(failClose){failClose=false;throw new Error('fixture_proxy_close_failed');}
          this.listening=false;callback();
        }};
        const listenerClosed=new Promise(resolve=>oldProxy.server.once('close',resolve));
        proxyFailureRejected=await win.webContents.executeJavaScript(`window.__TAURI__.core.invoke('dsh_request',{method:'conversation-reset-context',params:{}}).then(()=>false,()=>true)`);
        await listenerClosed;
        firstListenerClosed=!oldProxy.server.listening;
        proxyRetainedOnFailure=targetProxy===oldProxy&&!targetProxyConfigured;
        taskRetainedOnProxyFailure=activeTask?.id===id;
      }
      const result=await win.webContents.executeJavaScript(`window.__TAURI__.core.invoke('dsh_request',{method:'conversation-reset-context',params:{}})`);
      const marker=JSON.parse(await fs.readFile(boundTaskPath(),'utf8'));
      const after=await fs.readFile(lastTaskStatePath(),'utf8');
      report.checks={busy_rejected:rejected===true,task_retained_on_failure:retained,
        reset_confirmed:result?.reset===true,task_cleared:activeTask===null,
        marker_cleared:marker.task_id===null,recovery_preserved:before===after,
        no_screenshots:screenshotCaptureApiCalls===0};
      if(withBrowser)Object.assign(report.checks,{proxy_was_active:proxyWasActive,
        failed_flush_rejected:flushFailureRejected,view_retained_on_failed_flush:viewRetainedOnFailure,
        pending_observation_retained:pendingRetained,fixture_observation_saved:fixtureSaved===1,
        proxy_close_failure_rejected:proxyFailureRejected,proxy_retained_on_close_failure:proxyRetainedOnFailure,
        task_retained_on_proxy_failure:taskRetainedOnProxyFailure,first_listener_closed_before_retry:firstListenerClosed,
        old_view_destroyed:Boolean(oldContents?.isDestroyed()),unbound_view_ready:Boolean(view?.webContents&&!view.webContents.isDestroyed()),
        old_proxy_cleared:targetProxy===null&&!targetProxyConfigured,browser_task_cleared:browserTaskId===null,
        old_proxy_closed:oldProxy?.getSnapshot().state==='closed',no_target_requests:oldProxy?.getSnapshot().forwarded_requests===0});
      report.status=Object.values(report.checks).every(Boolean)?'passed':'failed';
    }catch(error){report.status='failed';report.failure_class=String(error?.message||error).slice(0,120);}
    finally{
      await fs.mkdir(evidenceDir,{recursive:true}).catch(()=>{});
      await fs.writeFile(path.join(evidenceDir,'context-reset-smoke.json'),JSON.stringify(report,null,2),'utf8').catch(()=>{});
      win.close();app.exit(report.status==='passed'?0:1);
    }
  } else if(smokeTaskChatHistory){
    const taskOne='18e1a3bd-9dca-4eb9-9f3c-8c449b4c7701';
    const taskTwo='2e4a9d84-f75a-47bc-a6a5-a5f2d25d6342';
    const oneRows=[
      {role:'user',content:'task-one-chat-question'},
      {role:'assistant',content:'task-one-chat-answer'},
      {role:'user',content:'task-one-pending-draft'},
    ];
    const twoRows=[
      {role:'user',content:'task-two-chat-question'},
      {role:'assistant',content:'task-two-chat-answer'},
    ];
    const report={status:'running',mode:'task_chat_history_roundtrip',phase:smokeTaskChatHistoryPhase,
      safe_storage_available:safeStorage.isEncryptionAvailable(),screenshots_disabled:screenshotDisabled,
      screenshot_capture_api_calls:screenshotCaptureApiCalls,task_api_http_requests:0,
      deepseek_calls:0,model_forwards:0,probe_actions:0};
    try{
      if(!report.safe_storage_available)throw new Error('safe_storage_unavailable');
      if(!screenshotDisabled)throw new Error('task_chat_history_smoke_screenshots_must_be_disabled');
      const waitForRenderer=async()=>{
        const deadline=Date.now()+8000;
        while(Date.now()<deadline){
          const ready=await win.webContents.executeJavaScript(
            "document.readyState==='complete'&&typeof bindChatConversation==='function'&&typeof saveChatConversation==='function'"
          ).catch(()=>false);
          if(ready)return;
          await new Promise(resolve=>setTimeout(resolve,50));
        }
        throw new Error('task_chat_history_renderer_not_ready');
      };
      await waitForRenderer();
      if(smokeTaskChatHistoryPhase==='seed'){
        const saved=await win.webContents.executeJavaScript(`(async()=>({
          one:await saveChatConversation(${JSON.stringify(taskOne)},${JSON.stringify(oneRows)}),
          two:await saveChatConversation(${JSON.stringify(taskTwo)},${JSON.stringify(twoRows)})
        }))()`);
        const oneCipher=await fs.readFile(taskChatHistoryStore.file(taskOne),'utf8');
        const twoCipher=await fs.readFile(taskChatHistoryStore.file(taskTwo),'utf8');
        const markers=['task-one-chat-question','task-one-chat-answer','task-one-pending-draft',
          'task-two-chat-question','task-two-chat-answer'];
        report.saved_states=saved;
        report.ciphertext_excludes_plaintext=markers.every(marker=>!oneCipher.includes(marker)&&!twoCipher.includes(marker));
        report.message_counts={task_one:3,task_two:2};
        report.passed=saved?.one===true&&saved?.two===true&&report.ciphertext_excludes_plaintext;
      }else{
        const first=await win.webContents.executeJavaScript(`(async()=>{
          await bindChatConversation(${JSON.stringify(taskOne)});
          return {task:chatTaskId,text:document.querySelector('#chat').innerText,
            draft:document.querySelector('#prompt').value,loading:chatHistoryLoading};
        })()`);
        const second=await win.webContents.executeJavaScript(`(async()=>{
          await bindChatConversation(${JSON.stringify(taskTwo)});
          return {task:chatTaskId,text:document.querySelector('#chat').innerText,
            draft:document.querySelector('#prompt').value,loading:chatHistoryLoading};
        })()`);
        const firstAgain=await win.webContents.executeJavaScript(`(async()=>{
          await bindChatConversation(${JSON.stringify(taskOne)});
          return {task:chatTaskId,text:document.querySelector('#chat').innerText,
            draft:document.querySelector('#prompt').value,loading:chatHistoryLoading};
        })()`);
        report.restored_after_process_restart={
          task_one_messages:first?.text?.includes('task-one-chat-question')===true&&
            first?.text?.includes('task-one-chat-answer')===true,
          interrupted_prompt_restored_as_draft:first?.draft==='task-one-pending-draft',
          explicit_recovery_notice:first?.text?.includes('没有自动重发')===true,
          task_two_messages:second?.text?.includes('task-two-chat-question')===true&&
            second?.text?.includes('task-two-chat-answer')===true,
          no_task_one_content_in_task_two:!second?.text?.includes('task-one-chat-'),
          no_task_two_content_in_task_one:!first?.text?.includes('task-two-chat-'),
          task_one_reselected:firstAgain?.task===taskOne&&
            firstAgain?.text?.includes('task-one-chat-answer')===true&&
            firstAgain?.draft==='task-one-pending-draft',
          no_auto_submit:first?.draft==='task-one-pending-draft'&&
            first?.loading===false&&second?.loading===false&&firstAgain?.loading===false,
        };
        report.passed=Object.values(report.restored_after_process_restart).every(value=>value===true);
      }
      report.screenshot_capture_api_calls=screenshotCaptureApiCalls;
      if(report.screenshot_capture_api_calls!==0)report.passed=false;
      report.status=report.passed?'passed':'failed';
    }catch(error){report.status='failed';report.failure_class=String(error?.message||'task_chat_history_smoke_failed').slice(0,120);}
    finally{
      await fs.mkdir(evidenceDir,{recursive:true}).catch(()=>{});
      await fs.writeFile(path.join(evidenceDir,'task-chat-history-electron-smoke.json'),JSON.stringify(report,null,2),'utf8').catch(()=>{});
      win.close();app.exit(report.status==='passed'?0:1);
    }
  } else if(smokeJoinedEvidenceUi){
    const phase=process.env.BBA_SMOKE_JOINED_EVIDENCE_PHASE||'';
    const phaseReport={schema:'bba-joined-evidence-desktop-smoke-v1',phase,status:'running',
      screenshots_disabled:screenshotDisabled,screenshot_capture_api_calls:0,window_captured:false,
      target_page_loads:0,runtime_trace_correlation_headers:0,
      model_forwards:0,provider_calls:0,probe_actions:0,verdict:'not_evaluated'};
    const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
    const ui=source=>win.webContents.executeJavaScript(source,true);
    const requireTempFile=value=>{
      if(typeof value!=='string'||!value)throw new Error('joined_evidence_smoke_file_missing');
      const resolved=path.resolve(value),root=path.resolve(evidenceDir),relative=path.relative(root,resolved);
      if(!relative||relative==='..'||relative.startsWith('..'+path.sep)||path.isAbsolute(relative))
        throw new Error('joined_evidence_smoke_file_outside_evidence_dir');
      return resolved;
    };
    const requireTaskId=value=>{
      if(typeof value!=='string'||!/^([0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12})$/.test(value))
        throw new Error('joined_evidence_smoke_task_id_invalid');
      return value;
    };
    const waitUi=async(read,label)=>{
      for(let attempt=0;attempt<160;attempt++){
        const value=await read();
        if(value)return value;
        await pause(50);
      }
      throw new Error('joined_evidence_smoke_timeout:'+label);
    };
    const selectTask=async taskId=>{
      await ui("(async()=>{taskDetail=null;restoredTaskDetail=null;switchTab('tasks',{refreshTasks:false});await loadTasks(0);return true})()");
      const clicked=await ui(`(()=>{const row=[...document.querySelectorAll('#tool-body tr[data-id]')].find(node=>node.dataset.id===${JSON.stringify(taskId)});if(!row)return false;row.click();return true})()`);
      if(!clicked)throw new Error('joined_evidence_smoke_task_row_missing');
      await waitUi(async()=>ui(`(()=>taskDetail?.task?.id===${JSON.stringify(taskId)}&&!taskLoading)()`).catch(()=>false),'task_detail');
      const snapshot=await taskClient.get(taskId);
      if(snapshot?.id!==taskId||snapshot.status!=='created')throw new Error('joined_evidence_smoke_task_not_created');
      return snapshot;
    };
    const openSourceTab=async()=>ui("switchTab('source',{refreshTasks:false})");
    const loadGraph=async taskId=>{
      const clicked=await ui("(()=>{const button=[...document.querySelectorAll('#tool-body button')].find(node=>node.textContent.trim()==='查看源码与网络关系');if(!button||button.disabled)return false;button.click();return true})()");
      if(!clicked)throw new Error('joined_evidence_smoke_graph_button_unavailable');
      await waitUi(async()=>ui(`(()=>targetGraph?.task_id===${JSON.stringify(taskId)}&&!graphLoading)()`).catch(()=>false),'task_graph');
      return taskClient.targetGraph(taskId);
    };
    const requireStaticProjection=async(taskId)=>{
      const report=await taskClient.report(taskId),repository=report?.analysis_evidence?.repository||{};
      const associations=repository.route_candidate_associations||{};
      if(report?.verdict?.status!=='not_evaluated'||repository.state!=='static_candidates'||
         repository.finding_authority!==false||associations.association_count!==1||
         associations.runtime_reachability!=='not_established')
        throw new Error('joined_evidence_smoke_static_projection_failed');
      const graph=await loadGraph(taskId),scopeEdges=(graph.edges||[]).filter(edge=>
        edge.relation==='HANDLER_SCOPE_CONTAINS_CPG_ENDPOINT');
      if(scopeEdges.length!==1||scopeEdges[0].runtime_reachability!=='not_established')
        throw new Error('joined_evidence_smoke_route_cpg_graph_failed');
      const rendered=await ui("(()=>document.querySelector('#tool-body')?.innerText||'')()");
      if(!rendered.includes('handler 范围内 CPG 端点坐标关联 1 条'))
        throw new Error('joined_evidence_smoke_route_cpg_summary_missing');
      return {report,graph,association_count:associations.association_count,
        route_manifest_sha256:repository.route_inventory?.route_manifest_sha256,
        selection_sha256:repository.selection_sha256};
    };
    try{
      if(!smoke||process.env.BBA_DESKTOP_E2E!=='1'||!screenshotDisabled||!testUserDataDir||
         !['source','deployment','chromium-dispatch','dispatch','restore'].includes(phase))
        throw new Error('joined_evidence_desktop_smoke_contract_invalid');
      const health=await taskClient.health(1500);
      if(health.status!=='ready'||health.task_lane_mode_api_status!=='current'||
         health.joined_evidence_binding_api_status!=='current'||health.joined_route_dispatch_api_status!=='current')
        throw new Error('joined_evidence_desktop_smoke_api_contract_unavailable');
      if(phase!=='source'&&(health.joined_attestation_verifier_status!=='current'||
          health.joined_route_trace_trust_status!=='current'))
        throw new Error('joined_evidence_desktop_smoke_trust_roots_unavailable');
      await waitUi(async()=>ui("(()=>document.querySelector('#bridge-state')?.dataset.taskApiStatus==='ready')()").catch(()=>false),'task_api_ui_ready');
      const rawTaskIds=JSON.parse(process.env.BBA_SMOKE_JOINED_EVIDENCE_TASK_IDS||'{}');
      if(!rawTaskIds||typeof rawTaskIds!=='object'||Array.isArray(rawTaskIds))
        throw new Error('joined_evidence_smoke_task_ids_invalid');
      const websiteTaskId=requireTaskId(rawTaskIds.website_only);
      const joinedTaskId=requireTaskId(rawTaskIds.joined);
      const taskIds={website_only:websiteTaskId,joined:joinedTaskId};
      let selected=null;
      if(phase!=='source')taskIds.source_only=requireTaskId(rawTaskIds.source_only);
      const websiteTask=await taskClient.get(websiteTaskId),joinedTask=await taskClient.get(joinedTaskId);
      if(websiteTask.lane_mode!=='website_only'||joinedTask.lane_mode!=='joined')
        throw new Error('joined_evidence_smoke_lane_fixture_invalid');

      const originalOpen=dialog.showOpenDialog,originalMessage=dialog.showMessageBox;
      const expectedDialogTitles=[];
      if(phase==='source'){
        const sourceFile=requireTempFile(process.env.BBA_SMOKE_JOINED_EVIDENCE_SOURCE_FILE);
        const sourceRoot=requireTempFile(process.env.BBA_SMOKE_JOINED_EVIDENCE_ROOT_DIR);
        const dependencyFiles=JSON.parse(process.env.BBA_SMOKE_JOINED_EVIDENCE_DEPENDENCY_FILES||'[]').map(requireTempFile);
        if(dependencyFiles.length!==2)throw new Error('joined_evidence_smoke_dependency_file_count_invalid');
        dialog.showOpenDialog=async(_owner,options)=>{
          if(options?.title==='选择授权分析的本地仓库根目录'){
            expectedDialogTitles.push(options.title);
            return {canceled:false,filePaths:[sourceRoot]};
          }
          if(options?.title==='选择授权分析的源码文件'){
            expectedDialogTitles.push(options.title);
            return {canceled:false,filePaths:[sourceFile]};
          }
          if(options?.title==='选择授权分析的 npm manifest 与可选 lockfile'){
            expectedDialogTitles.push(options.title);
            return {canceled:false,filePaths:dependencyFiles};
          }
          throw new Error('joined_evidence_smoke_unexpected_file_dialog');
        };
        dialog.showMessageBox=async(_owner,options)=>{
          if(!['授权当前任务进行本地源码分析','授权当前任务分析本地 npm 依赖清单'].includes(options?.title))
            throw new Error('joined_evidence_smoke_unexpected_consent_dialog');
          expectedDialogTitles.push(options.title);
          return {response:1};
        };
        await ui("switchTab('tasks',{refreshTasks:false})");
        await ui('(async()=>{await loadTasks(0);return true})()');
        const createSource=await ui("(()=>{const button=[...document.querySelectorAll('#tool-body .task-toolbar button')].find(node=>node.textContent.trim()==='新建仅源码任务');if(!button||button.disabled)return false;button.click();return true})()");
        if(!createSource)throw new Error('joined_evidence_smoke_source_only_create_unavailable');
        const sourceTask=await waitUi(async()=>{
          const bound=await ui("(()=>activeTask?.lane_mode==='source_only'&&activeTask.status==='created'?activeTask:null)()").catch(()=>null);
          if(bound)return bound;
          const listed=await taskClient.list(0);
          const created=(listed.tasks||[]).find(task=>task.lane_mode==='source_only'&&
            ![websiteTaskId,joinedTaskId].includes(task.id)&&task.status==='created');
          return created?taskClient.get(created.id):null;
        },'source_only_create');
        taskIds.source_only=requireTaskId(sourceTask.id);
        const sourceOnlySummary=async()=>{
          await selectTask(taskIds.source_only);
          await openSourceTab();
          const enabled=await ui("(()=>{const button=document.querySelector('#repository-source-analyze');return !!button&&!button.disabled})()");
          if(!enabled)throw new Error('joined_evidence_smoke_source_lane_disabled');
          const clicked=await ui("(()=>{const button=document.querySelector('#repository-source-analyze');if(!button||button.disabled)return false;button.click();return true})()");
          if(!clicked)throw new Error('joined_evidence_smoke_source_selection_unavailable');
          await waitUi(async()=>ui("(()=>!sourceBusy&&taskDetail?.report?.analysis_evidence?.repository?.state==='static_candidates')()"),'source_only_analysis');
          const projected=await requireStaticProjection(taskIds.source_only);
          return {task_id:taskIds.source_only,selection_sha256:projected.selection_sha256,
            route_manifest_sha256:projected.route_manifest_sha256,
            route_candidate_association_count:projected.association_count};
        };
        const sourceOnly=await sourceOnlySummary();
        await selectTask(websiteTaskId);
        await openSourceTab();
        const websiteLane=await ui("(()=>({repository_button_disabled:document.querySelector('#repository-source-analyze')?.disabled??false,notice:document.querySelector('#tool-body .task-guidance')?.textContent||''}))()");
        if(!websiteLane.repository_button_disabled||!websiteLane.notice.includes('不接收仓库源码'))
          throw new Error('joined_evidence_smoke_website_lane_boundary_failed');
        await selectTask(joinedTaskId);
        await openSourceTab();
        const joinedButton=await ui("(()=>{const button=document.querySelector('#repository-source-analyze');return !!button&&!button.disabled})()");
        if(!joinedButton)throw new Error('joined_evidence_smoke_joined_source_button_unavailable');
        if(!await ui("(()=>{const button=document.querySelector('#repository-source-analyze');if(!button||button.disabled)return false;button.click();return true})()"))
          throw new Error('joined_evidence_smoke_joined_source_selection_unavailable');
        await waitUi(async()=>ui("(()=>!sourceBusy&&taskDetail?.report?.analysis_evidence?.repository?.state==='static_candidates')()"),'joined_source_analysis');
        const joined=await requireStaticProjection(joinedTaskId);
        const dependencyButton=await ui("(()=>{const button=document.querySelector('#repository-dependency-analyze');return !!button&&!button.disabled})()");
        if(!dependencyButton)throw new Error('joined_evidence_smoke_dependency_button_unavailable');
        if(!await ui("(()=>{const button=document.querySelector('#repository-dependency-analyze');if(!button||button.disabled)return false;button.click();return true})()"))
          throw new Error('joined_evidence_smoke_dependency_selection_unavailable');
        await waitUi(async()=>ui("(()=>!sourceBusy&&['resolved_lockfile_inventory','partial_lockfile_inventory'].includes(taskDetail?.report?.analysis_evidence?.dependencies?.state))()"),
          'joined_dependency_analysis');
        const joinedReport=await taskClient.report(joinedTaskId);
        const dependency=joinedReport?.analysis_evidence?.dependencies||{};
        if(dependency.repository_root_binding?.sha256!==joinedReport?.analysis_evidence?.repository?.repository_root_binding?.sha256)
          throw new Error('joined_evidence_smoke_dependency_root_binding_mismatch');
        phaseReport.task_ids=taskIds;
        phaseReport.source_only=sourceOnly;
        phaseReport.website_only={task_id:websiteTaskId,repository_source_button_disabled:websiteLane.repository_button_disabled};
        phaseReport.joined={task_id:joinedTaskId,selection_sha256:joined.selection_sha256,
          route_manifest_sha256:joined.route_manifest_sha256,route_candidate_association_count:joined.association_count,
          repository_root_binding_sha256:joinedReport.analysis_evidence.repository.repository_root_binding.sha256,
          dependency_selection_sha256:dependency.selection_sha256,
          dependency_state:dependency.state};
        phaseReport.consent_count=expectedDialogTitles.filter(title=>title==='授权当前任务进行本地源码分析').length;
        if(phaseReport.consent_count!==2)throw new Error('joined_evidence_smoke_source_consent_count_invalid');
        phaseReport.dependency_consent_count=expectedDialogTitles.filter(title=>title==='授权当前任务分析本地 npm 依赖清单').length;
        if(phaseReport.dependency_consent_count!==1)throw new Error('joined_evidence_smoke_dependency_consent_count_invalid');
      }else{
        const sourceTaskId=requireTaskId(rawTaskIds.source_only);
        taskIds.source_only=sourceTaskId;
        const sourceTask=await taskClient.get(sourceTaskId);
        if(sourceTask.lane_mode!=='source_only')throw new Error('joined_evidence_smoke_source_only_task_invalid');
        if(phase==='deployment'){
          const buildFile=requireTempFile(process.env.BBA_SMOKE_JOINED_EVIDENCE_BUILD_FILE);
          dialog.showOpenDialog=async(_owner,options)=>{
            if(options?.title!=='选择已签名的构建/部署证明')throw new Error('joined_evidence_smoke_unexpected_file_dialog');
            expectedDialogTitles.push(options.title);
            return {canceled:false,filePaths:[buildFile]};
          };
          dialog.showMessageBox=async(_owner,options)=>{
            if(options?.title!=='提交签名构建/部署证明')throw new Error('joined_evidence_smoke_unexpected_consent_dialog');
            expectedDialogTitles.push(options.title);
            return {response:1};
          };
        }else if(phase==='chromium-dispatch'){
          if(process.env.BBA_ENABLE_DISPOSABLE_RUNTIME_TRACE_CORRELATION!=='1')
            throw new Error('joined_evidence_smoke_runtime_trace_gate_missing');
          disposableBrowserCorrelationKeyAttempted=true;
          disposableBrowserCorrelationPrivateKey=loadDisposableBrowserCorrelationPrivateKey(process.env);
          if(!disposableBrowserCorrelationPrivateKey)
            throw new Error('joined_evidence_smoke_browser_correlation_key_unavailable');
          const cases=JSON.parse(process.env.BBA_SMOKE_JOINED_EVIDENCE_CHROMIUM_CASES_JSON||'null');
          const expectedRoles=['candidate_route','reference_route','negative_route'];
          if(!Array.isArray(cases)||cases.length!==expectedRoles.length||
             cases.some((item,index)=>!item||item.role!==expectedRoles[index]||
               typeof item.path!=='string'||!item.path.startsWith('/')||
               item.path.length>512||item.path.includes('?')||item.path.includes('#')||
               item.path.includes('\\')||item.expected_status!==(index===2?404:200)))
            throw new Error('joined_evidence_smoke_chromium_case_contract_invalid');
          selected=await selectTask(joinedTaskId);
          const bindClicked=await ui("(()=>{const button=[...document.querySelectorAll('#tool-body button')].find(node=>node.textContent.trim()==='恢复隔离 Chromium 会话');if(!button||button.disabled)return false;button.click();return true})()");
          if(!bindClicked)throw new Error('joined_evidence_smoke_chromium_task_bind_unavailable');
          await waitUi(async()=>ui(`(()=>!taskLoading&&activeTask?.id===${JSON.stringify(joinedTaskId)}&&activeTask.status==='created')()`)
            .catch(()=>false),'joined_task_chromium_bound_ui');
          await openSourceTab();
          await waitUi(async()=>browserTaskId===joinedTaskId&&activeTask?.id===joinedTaskId&&
            targetSession&&view?.webContents&&!view.webContents.isDestroyed(), 'joined_task_browser_bound');
          if(!isDisposableLoopbackOrigin(selected.target_origin)||scope!==selected.target_origin)
            throw new Error('joined_evidence_smoke_chromium_target_not_loopback');
          const observations=[];
          for(const item of cases){
            const destination=new URL(item.path,selected.target_origin);
            if(destination.origin!==selected.target_origin||destination.pathname!==item.path||
               destination.search||destination.hash)
              throw new Error('joined_evidence_smoke_chromium_destination_invalid');
            const startedAt=Date.now();
            let navigationError=null;
            try{await new Promise((resolve,reject)=>{
              const timer=setTimeout(()=>reject(new Error('joined_evidence_smoke_chromium_navigation_timeout')),30000);
              view.webContents.loadURL(destination.href).then(value=>{clearTimeout(timer);resolve(value)},
                error=>{clearTimeout(timer);reject(error)});
            });}
            catch(error){navigationError=String(error?.message||'navigation_failed').slice(0,120);}
            const observed=await waitUi(async()=>{
              const matching=rows.filter(row=>{
                if(!row||row.started_at<startedAt||typeof row.url!=='string'||
                   !Number.isInteger(row.status))return false;
                try{return new URL(row.url).origin===selected.target_origin&&
                  new URL(row.url).pathname===item.path&&row.type==='mainFrame';}catch{return false;}
              });
              return matching.length?matching[matching.length-1]:null;
            },`chromium_observation_${item.role}`);
            if(observed.status!==item.expected_status||
               (navigationError&&item.expected_status!==404))
              throw new Error('joined_evidence_smoke_chromium_observation_mismatch');
            observations.push({role:item.role,method:String(observed.method).toUpperCase(),
              status:observed.status,resource_type:observed.type});
            phaseReport.target_page_loads++;
          }
          const flushed=await flushAllObservations();
          phaseReport.runtime_trace_correlation_headers=disposableBrowserCorrelationHeadersIssued;
          if(disposableBrowserCorrelationHeadersIssued<3||flushed.pending!==0)
            throw new Error('joined_evidence_smoke_chromium_correlation_or_flush_incomplete');
          phaseReport.task_id=joinedTaskId;
          phaseReport.observation_source='desktop_chromium_user_session';
          phaseReport.observation_count=observations.length;
          phaseReport.observations=observations;
          phaseReport.api_saved_observations=flushed.saved;
        }else if(phase==='dispatch'){
          const routeFiles=JSON.parse(process.env.BBA_SMOKE_JOINED_EVIDENCE_ROUTE_FILES||'[]');
          if(!Array.isArray(routeFiles)||routeFiles.length!==2)throw new Error('joined_evidence_smoke_route_file_count_invalid');
          const pendingFiles=routeFiles.map(requireTempFile);
          dialog.showOpenDialog=async(_owner,options)=>{
            if(options?.title!=='选择本地 fixture route dispatch 签名证明'||!pendingFiles.length)
              throw new Error('joined_evidence_smoke_unexpected_file_dialog');
            expectedDialogTitles.push(options.title);
            return {canceled:false,filePaths:[pendingFiles.shift()]};
          };
          dialog.showMessageBox=async(_owner,options)=>{
            if(options?.title!=='提交本地 fixture route dispatch 证明')throw new Error('joined_evidence_smoke_unexpected_consent_dialog');
            expectedDialogTitles.push(options.title);
            return {response:1};
          };
        }
        if(!selected)selected=await selectTask(joinedTaskId);
        if(phase==='deployment'){
          const clicked=await ui("(()=>{const button=[...document.querySelectorAll('#tool-body button')].find(node=>node.textContent.trim()==='导入签名构建/部署证明');if(!button||button.disabled)return false;button.click();return true})()");
          if(!clicked)throw new Error('joined_evidence_smoke_build_import_unavailable');
          await waitUi(async()=>ui("(()=>!taskLoading&&taskDetail?.report?.analysis_evidence?.joined_evidence_binding?.attestation?.state==='verified')()"),'deployment_import');
          const binding=(await taskClient.report(joinedTaskId)).analysis_evidence?.joined_evidence_binding||{};
          if(binding.deployment?.state!=='attested')throw new Error('joined_evidence_smoke_deployment_not_attested');
          phaseReport.task_id=joinedTaskId;phaseReport.source_task_id=sourceTaskId;
          phaseReport.selection_sha256=binding.source_snapshot?.selection_sha256;
          phaseReport.dependency_selection_sha256=binding.dependency_snapshot?.selection_sha256;
          phaseReport.repository_root_binding_sha256=binding.source_dependency_binding?.root_binding_sha256;
          phaseReport.source_dependency_binding_state=binding.source_dependency_binding?.state;
          phaseReport.deployment_state=binding.deployment.state;
          phaseReport.build_import_consent_count=expectedDialogTitles.filter(title=>title==='提交签名构建/部署证明').length;
        }else if(phase==='dispatch'){
          for(let index=0;index<2;index++){
            const clicked=await ui("(()=>{const button=[...document.querySelectorAll('#tool-body button')].find(node=>node.textContent.trim()==='导入本地 fixture handler 回执');if(!button||button.disabled)return false;button.click();return true})()");
            if(!clicked)throw new Error('joined_evidence_smoke_dispatch_import_unavailable');
            const expected=index+1;
            await waitUi(async()=>ui(`(()=>!taskLoading&&(taskDetail?.report?.analysis_evidence?.route_dispatch?.dispatch_count||0)>=${expected})()`),`dispatch_import_${expected}`);
          }
          const exportClicked=await ui("(()=>{const button=[...document.querySelectorAll('#tool-body button')].find(node=>node.textContent.trim()==='导出任务证据报告 ↓');if(!button||button.disabled)return false;button.click();return true})()");
          if(!exportClicked||process.env.BBA_SMOKE_TASK_REPORT_EXPORT!=='1')
            throw new Error('joined_evidence_smoke_report_export_unavailable');
          const reportPath=path.join(evidenceDir,'task-evidence-report.md');
          await waitUi(async()=>fs.stat(reportPath).then(info=>info.size>0).catch(()=>false),'report_export');
          const report=await taskClient.report(joinedTaskId),graph=await taskClient.targetGraph(joinedTaskId);
          const dispatch=report.analysis_evidence?.route_dispatch||{};
          const repository=report.analysis_evidence?.repository||{};
          const dispatchNodes=(graph.nodes||[]).filter(node=>node.type==='FixtureRouteDispatch');
          const candidateRouteRef=repository.route_candidate_associations?.associations?.[0]?.route_ref;
          const referenceRouteRef=(repository.route_inventory?.routes||[]).map(route=>route.route_ref)
            .find(routeRef=>routeRef!==candidateRouteRef);
          if(dispatch.state!=='verified_for_disposable_fixture'||dispatch.dispatch_count!==2||
             repository.route_candidate_associations?.association_count!==1||
             report.verdict?.status!=='not_evaluated'||dispatchNodes.length!==2||
             !candidateRouteRef||!referenceRouteRef||
             !dispatch.dispatches.some(row=>row.route_ref===candidateRouteRef&&row.status===200)||
             !dispatch.dispatches.some(row=>row.route_ref===referenceRouteRef&&row.status===200)||
             new Set(dispatch.dispatches.map(row=>row.route_ref)).size!==2)
            throw new Error('joined_evidence_smoke_positive_reference_negative_controls_failed');
          phaseReport.task_id=joinedTaskId;phaseReport.source_task_id=sourceTaskId;
          phaseReport.revision=report.revision;phaseReport.selection_sha256=repository.selection_sha256;
          phaseReport.route_candidate_association_count=repository.route_candidate_associations.association_count;
          phaseReport.fixture_dispatch_count=dispatch.dispatch_count;
          phaseReport.fixture_roles=['candidate_route','reference_route'];
          phaseReport.fixture_dispatch_nodes=dispatchNodes.length;
          phaseReport.matched_negative_receipts=0;
          phaseReport.report_path=reportPath;
          phaseReport.report_sha256=require('node:crypto').createHash('sha256').update(await fs.readFile(reportPath)).digest('hex');
        }else if(phase==='restore'){
          await openSourceTab();
          const projected=await requireStaticProjection(joinedTaskId);
          const report=projected.report,dispatch=report.analysis_evidence?.route_dispatch||{};
          if(dispatch.state!=='verified_for_disposable_fixture'||dispatch.dispatch_count!==2||
             report.verdict?.status!=='not_evaluated')
            throw new Error('joined_evidence_smoke_restart_projection_failed');
          const candidateRouteRef=report.analysis_evidence?.repository?.route_candidate_associations?.associations?.[0]?.route_ref;
          phaseReport.task_id=joinedTaskId;phaseReport.source_task_id=sourceTaskId;
          phaseReport.revision=report.revision;phaseReport.selection_sha256=projected.selection_sha256;
          phaseReport.route_candidate_association_count=projected.association_count;
          phaseReport.fixture_dispatch_count=dispatch.dispatch_count;
          phaseReport.fixture_roles=dispatch.dispatches.map(row=>row.route_ref===candidateRouteRef
            ?'candidate_route':'reference_route').sort();
          phaseReport.active_source_snapshot_loaded=Boolean(activeRepositorySourceSnapshot?.taskId===joinedTaskId);
          phaseReport.action_count=(await taskClient.request('GET',taskClient.id(joinedTaskId)+'/actions')).actions?.length??null;
          if(phaseReport.action_count!==0||phaseReport.active_source_snapshot_loaded)
            throw new Error('joined_evidence_smoke_restart_replayed_or_retained_source');
        }
      }
      phaseReport.status='passed';
    }catch(error){
      phaseReport.status='failed';phaseReport.failure_class=String(error?.message||'joined_evidence_desktop_smoke_failed').slice(0,160);
      try{
        phaseReport.renderer_diagnostics=await Promise.race([ui(`(()=>({task_api_status:taskApiStatus||null,
          task_loading:taskLoading===true,task_creating:taskCreating===true,source_busy:sourceBusy===true,
          source_error:String(sourceError||'').slice(0,140),task_error:String(taskError||'').slice(0,140),
          active_task_lane:activeTask?.lane_mode||null,active_task_status:activeTask?.status||null,
          task_detail_lane:taskDetail?.task?.lane_mode||null,task_detail_status:taskDetail?.task?.status||null,
          task_detail_id_valid:typeof taskDetail?.task?.id==='string'&&/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(taskDetail.task.id),
          task_detail_repository_state:taskDetail?.report?.analysis_evidence?.repository?.state||null,
          repository_button_disabled:document.querySelector('#repository-source-analyze')?.disabled??null}))()`)
          .catch(()=>({state:'renderer_diagnostics_unavailable'})),
          pause(750).then(()=>({state:'renderer_diagnostics_timeout'}))]);
      }catch{phaseReport.renderer_diagnostics={state:'renderer_diagnostics_unavailable'};}
      try{
        const trace=await fs.readFile(path.join(evidenceDir,'startup-trace.jsonl'),'utf8');
        phaseReport.startup_trace=trace.split(/\r?\n/).filter(Boolean).slice(-40).map(line=>{
          try{
            const row=JSON.parse(line),safe={stage:row.stage};
            for(const key of ['action','error_code','data_is_uuid_v4','active_task_id_valid',
              'active_task_id_matches','task_id_valid','file_count','lane','status','event_type'])
              if(row[key]!==undefined)safe[key]=row[key];
            return safe;
          }catch{return {stage:'invalid_trace_row'};}
        });
      }catch{phaseReport.startup_trace=[];}
    }finally{
      await fs.mkdir(evidenceDir,{recursive:true}).catch(()=>{});
      await fs.writeFile(path.join(evidenceDir,`joined-evidence-ui-${phase||'invalid'}.json`),JSON.stringify(phaseReport,null,2),'utf8').catch(()=>{});
      win.close();app.exit(phaseReport.status==='passed'?0:1);
    }
  } else if(smokeSourceFlowUi){
    const report={passed:false,mode:'source_flow_ui',network_requests:0,model_forwards:0,
      accuracy_evaluated:false,source_flow_state:null,visible_candidate_count:0,screenshot:null};
    try{
      if(!smoke||process.env.BBA_DESKTOP_E2E!=='1'||process.env.BBA_SMOKE_OFFLINE_BACKEND!=='1')
        throw new Error('source_flow_ui_smoke_contract_invalid');
      win.show();win.focus();
      await new Promise(resolve=>setTimeout(resolve,500));
      const rendered=await win.webContents.executeJavaScript(`(async()=>{
        const taskId='source-flow-ui-smoke';
        taskDetail={task:{id:taskId},events:{events:[]},report:{}};
        sourceResult={taskId,pageCurrent:true,page_path:'/smoke/source-flow',coverage:'parsed_main_frame_scripts',
          omitted_script_count:0,dom:{form_count:0},scripts:[{path:'/flow-fixture.js',
            source_sha256:'${'a'.repeat(64)}',byte_length:72,parse_status:'parsed',surfaces:[],
            cpg:{status:'unavailable',reason:'not_required'},source_sink_flow:{
              schema:'bba-browser-source-flow-v2',status:'candidate_paths_observed',
              analysis_scope:'same_script_cpg_reaching_definitions_with_resolved_call_parameters',
              omitted_path_count:0,paths:[{source_category:'url_location',sink_category:'dom_markup_write',
                source_line:7,source_column:12,sink_line:19,sink_column:3,
                relation:'reaching_definition',reaching_definition_hops:1,
                sanitization:'not_evaluated',control_flow:'not_evaluated'}]}}]};
        switchTab('source',{refreshTasks:false});
        await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
        const body=document.querySelector('#tool-body');const section=body?.querySelector('.source-flow-section');
        if(body&&section)body.scrollTop=Math.max(0,section.getBoundingClientRect().top-body.getBoundingClientRect().top-8);
        const text=section?.textContent||'';
        const bodyRect=body?.getBoundingClientRect();
        const caveat=section?.querySelector('.source-flow-note');
        const caveatRect=caveat?.getBoundingClientRect();
        const candidateTitle=section?.querySelector('.source-flow-item strong');
        const candidateCoordinates=section?.querySelector('.source-flow-coordinates');
        const titleRect=candidateTitle?.getBoundingClientRect();
        const coordinatesRect=candidateCoordinates?.getBoundingClientRect();
        return {state:SourceCpgPresentation.summarizeSourceFlows(sourceResult.scripts).state,
          candidateCount:section?.querySelectorAll('.source-flow-item').length||0,
          labelVisible:text.includes('URL / 页面位置 → DOM 标记写入'),
          coordinatesVisible:text.includes('来源 7:12 → 写入 19:3'),
          caveatVisible:text.includes('无候选不代表安全'),
          caveatInViewport:!!bodyRect&&!!caveatRect&&caveatRect.top>=bodyRect.top&&caveatRect.bottom<=bodyRect.bottom,
          candidateInViewport:!!bodyRect&&!!titleRect&&!!coordinatesRect&&titleRect.top>=bodyRect.top&&
            titleRect.bottom<=bodyRect.bottom&&coordinatesRect.top>=bodyRect.top&&coordinatesRect.bottom<=bodyRect.bottom,
          panelVisible:!!section&&section.getBoundingClientRect().height>0};
      })()`);
      report.source_flow_state=rendered.state;report.visible_candidate_count=rendered.candidateCount;
      report.passed=rendered.state==='candidate_paths_observed'&&rendered.candidateCount===1&&
        rendered.labelVisible&&rendered.coordinatesVisible&&rendered.caveatVisible&&rendered.caveatInViewport&&
        rendered.candidateInViewport&&rendered.panelVisible;
      await new Promise(resolve=>setTimeout(resolve,120));
      await fs.mkdir(evidenceDir,{recursive:true});
      const imagePath=path.join(evidenceDir,'source-flow-candidate-ui.png');
      await fs.writeFile(imagePath,(await captureSmokeScreenshot(win)).toPNG());report.screenshot=imagePath;
      const afterCapture=await win.webContents.executeJavaScript(`(() => {
        const section=document.querySelector('#tool-body .source-flow-section');
        const title=section?.querySelector('.source-flow-item strong'),coordinates=section?.querySelector('.source-flow-coordinates');
        const body=document.querySelector('#tool-body'),viewport=body?.getBoundingClientRect();
        const titleRect=title?.getBoundingClientRect(),coordinatesRect=coordinates?.getBoundingClientRect();
        return {tab:document.querySelector('[data-tab="source"]')?.classList.contains('selected')===true,
          candidateCount:section?.querySelectorAll('.source-flow-item').length||0,
          caveatVisible:(section?.textContent||'').includes('无候选不代表安全'),
          candidateDetailsInViewport:!!viewport&&!!titleRect&&!!coordinatesRect&&titleRect.top>=viewport.top&&
            titleRect.bottom<=viewport.bottom&&coordinatesRect.top>=viewport.top&&coordinatesRect.bottom<=viewport.bottom,
          caveatInViewport:!!section&&(()=>{const body=document.querySelector('#tool-body'),note=section.querySelector('.source-flow-note');
            if(!body||!note)return false;const a=body.getBoundingClientRect(),b=note.getBoundingClientRect();return b.top>=a.top&&b.bottom<=a.bottom;})()};
      })()`);
      report.after_capture=afterCapture;
      report.passed=report.passed&&afterCapture.tab&&afterCapture.candidateCount===1&&
        afterCapture.caveatVisible&&afterCapture.caveatInViewport&&afterCapture.candidateDetailsInViewport;
      await fs.writeFile(path.join(evidenceDir,'source-flow-candidate-ui.json'),JSON.stringify({
        ...report,rendered,network_requests:0,model_forwards:0,accuracy_evaluated:false,
      },null,2),'utf8');
      process.exitCode=report.passed?0:1;
    }catch(error){
      report.failure_class=String(error?.code||error?.message||'source_flow_ui_smoke_failed').slice(0,160);
      await fs.mkdir(evidenceDir,{recursive:true}).catch(()=>{});
      await fs.writeFile(path.join(evidenceDir,'source-flow-candidate-ui.json'),JSON.stringify(report,null,2),'utf8').catch(()=>{});
      process.exitCode=1;
    }finally{win.close();app.exit(process.exitCode||0);}
  } else if(smokeTaskCreateUi){
    const liveAgentRequested=process.env.BBA_SMOKE_TASK_CREATE_LIVE_AGENT==='1';
    const liveAgentAction=process.env.BBA_SMOKE_TASK_CREATE_AGENT_ACTION||'answer';
    const report={status:'running',mode:'task_create_ui',task_api_origin:taskClient.base,
      model_forwards:0,provider_calls:0,probe_actions:0,window_captured:false,
      screenshots_disabled:screenshotDisabled,screenshot_capture_requested:!screenshotDisabled,
      screenshot_capture_api_calls:0,png_artifacts:0,window_visible:win.isVisible(),
      live_agent_requested:liveAgentRequested,live_agent_action:liveAgentRequested?liveAgentAction:null};
    const progressPath=path.join(evidenceDir,'task-create-ui-progress.json');
    const markProgress=async(stage)=>{
      report.stage=stage;
      await fs.mkdir(evidenceDir,{recursive:true});
      await fs.writeFile(progressPath,JSON.stringify({stage,task_api_status:report.task_api_status||null,
        task_id:report.task_id||null},null,2),'utf8');
    };
    try{
      if(!smoke||process.env.BBA_DESKTOP_E2E!=='1'||process.env.BBA_SMOKE_OFFLINE_BACKEND!=='0')
        throw new Error('task_create_ui_smoke_contract_invalid');
      if(liveAgentRequested&&!['answer','http_history'].includes(liveAgentAction))
        throw new Error('task_create_live_agent_action_invalid');
      const target=targetURL(String(process.env.BBA_SMOKE_TASK_CREATE_TARGET_URL||''));
      const apiOrigin=new URL(taskClient.base);
      if(apiOrigin.protocol!=='http:'||apiOrigin.hostname!=='127.0.0.1'||!apiOrigin.port||
         target.hostname!=='127.0.0.1'||target.origin===taskClient.base)
        throw new Error('task_create_ui_smoke_loopback_contract_invalid');
      const health=await taskClient.health(1500);
      report.task_api_status=health.status;
      if(health.status!=='ready')throw new Error('task_create_ui_api_not_ready');
      await markProgress('api_ready');
      const initialList=await taskClient.list(0);
      report.preexisting_task_count=initialList.tasks?.length||0;
      if(report.preexisting_task_count!==0)throw new Error('task_create_ui_database_not_empty');
      await markProgress('initial_list_empty');
      if(!screenshotDisabled){win.show();win.focus();}
      await win.webContents.executeJavaScript("switchTab('tasks')");
      let before={};
      for(let i=0;i<80;i++){
        before=await win.webContents.executeJavaScript(`(()=>({loading:taskLoading,error:taskError||'',
          createButton:[...document.querySelectorAll('#tool-body .task-toolbar button')]
            .some(button=>button.textContent.includes('为地址栏目标新建隔离任务')),
          primaryCreateButton:!!document.querySelector('#create-task')&&
            !document.querySelector('#create-task').disabled&&document.querySelector('#create-task').textContent.includes('新建调查'),
          manualTakeoverDisabled:document.querySelector('#takeover')?.disabled??false,
          pauseDisabled:document.querySelector('#pause')?.disabled??false,
          conversationBinding:document.querySelector('#conversation-binding-state')?.textContent||'',
          taskApiStatus:document.querySelector('#bridge-state')?.dataset.taskApiStatus||'unknown'}))()`);
        if(!before.loading&&before.createButton&&before.primaryCreateButton)break;
        await new Promise(resolve=>setTimeout(resolve,50));
      }
      if(before.error||!before.createButton||!before.primaryCreateButton||before.taskApiStatus!=='ready')
        throw new Error('task_create_ui_list_not_ready');
      report.task_list_initially_empty=true;
      report.primary_create_action_visible=true;
      report.task_list_create_action_preserved=before.createButton;
      report.unbound_chat_state=before.conversationBinding;
      report.unbound_controls_disabled=before.manualTakeoverDisabled&&before.pauseDisabled;
      await markProgress('task_list_rendered');
      const targetHref=target.origin+'/';
      const addressReady=await win.webContents.executeJavaScript(`(()=>{const input=document.querySelector('#url');if(!input)return false;
        input.value=${JSON.stringify(targetHref)};input.dispatchEvent(new Event('input',{bubbles:true}));return true;})()`);
      if(!addressReady)throw new Error('task_create_ui_address_missing');
      const createClicked=await win.webContents.executeJavaScript(`(()=>{const button=document.querySelector('#create-task');
        if(!button||button.disabled||!button.textContent.includes('新建调查'))return false;button.click();return true;})()`);
      if(!createClicked)throw new Error('task_create_ui_button_unavailable');
      await markProgress('create_button_clicked');
      let rendered={};
      for(let i=0;i<160;i++){
        rendered=await win.webContents.executeJavaScript(`(()=>({loading:taskLoading,error:taskError||'',
          taskId:activeTask?.id||null,taskOrigin:activeTask?.target_origin||null,
          taskCreateLabel:document.querySelector('#create-task')?.textContent||'',
          taskCreateDisabled:document.querySelector('#create-task')?.disabled??true,
          manualTakeoverDisabled:document.querySelector('#takeover')?.disabled??true,
          conversationBinding:document.querySelector('#conversation-binding-state')?.textContent||'',
          row:(()=>{const node=document.querySelector('#tool-body tr[data-id]'),panel=document.querySelector('#tool-body');
            const rowRect=node?.getBoundingClientRect(),panelRect=panel?.getBoundingClientRect();return{
            id:node?.dataset.id||null,visible:!!rowRect&&!!panelRect&&rowRect.top>=panelRect.top-1&&rowRect.bottom<=panelRect.bottom+1,
              top:rowRect?.top??null,bottom:rowRect?.bottom??null,panelTop:panelRect?.top??null,
              panelBottom:panelRect?.bottom??null,scrollTop:panel?.scrollTop??null,
              scrollHeight:panel?.scrollHeight??null,clientHeight:panel?.clientHeight??null};})()}))()`);
        if(!rendered.loading&&rendered.taskId&&rendered.row.id===rendered.taskId&&rendered.row.visible)break;
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      if(rendered.error)throw new Error('task_create_ui_action_failed');
      if(!rendered.taskId)throw new Error('task_create_ui_task_not_bound');
      report.task_id=rendered.taskId;
      report.task_row_ui_geometry=rendered.row;
      report.bound_create_state=rendered.taskCreateLabel;
      report.bound_create_disabled=rendered.taskCreateDisabled;
      report.bound_manual_takeover_enabled=rendered.manualTakeoverDisabled===false;
      report.bound_chat_state=rendered.conversationBinding;
      await markProgress('task_row_rendered');
      const page=view&&!view.webContents.isDestroyed()
        ?await view.webContents.executeJavaScript(`(()=>({url:location.href,title:document.title,
          marker:document.body?.innerText.includes('BBA_TASK_CREATE_UI_FIXTURE')||false}))()`)
          .catch(()=>({url:'',title:'',marker:false}))
        :{url:'',title:'',marker:false};
      if(!page.marker||page.url!==targetHref)throw new Error('task_create_ui_target_page_missing');
      const takeoverClicked=await win.webContents.executeJavaScript(`(()=>{const button=document.querySelector('#takeover');
        if(!button||button.disabled||!button.textContent.includes('手动接管'))return false;button.click();return true;})()`);
      if(!takeoverClicked)throw new Error('manual_takeover_button_unavailable');
      let takeoverState={};
      for(let i=0;i<100;i++){
        takeoverState=await win.webContents.executeJavaScript(`(()=>({paused,button:document.querySelector('#takeover')?.textContent||'',
          status:document.querySelector('#task-action-status')?.textContent||''}))()`);
        if(takeoverState.paused)break;
        await new Promise(resolve=>setTimeout(resolve,50));
      }
      const pageDuringTakeover=await view.webContents.executeJavaScript(`(()=>({url:location.href,
        marker:document.body?.innerText.includes('BBA_TASK_CREATE_UI_FIXTURE')||false}))()`)
        .catch(()=>({url:'',marker:false}));
      report.manual_takeover_paused=takeoverState.paused===true;
      report.manual_takeover_label=takeoverState.button;
      report.manual_takeover_page_preserved=pageDuringTakeover.url===targetHref&&pageDuringTakeover.marker&&browserVisible;
      if(!report.manual_takeover_paused||takeoverState.button!=='▷ 恢复 Agent'||!report.manual_takeover_page_preserved)
        throw new Error('manual_takeover_did_not_pause_and_preserve_page');
      const resumeClicked=await win.webContents.executeJavaScript(`(()=>{const button=document.querySelector('#takeover');
        if(!button||button.disabled||!button.textContent.includes('恢复 Agent'))return false;button.click();return true;})()`);
      if(!resumeClicked)throw new Error('manual_takeover_resume_unavailable');
      let resumedState={};
      for(let i=0;i<100;i++){
        resumedState=await win.webContents.executeJavaScript(`(()=>({paused,button:document.querySelector('#takeover')?.textContent||''}))()`);
        if(!resumedState.paused)break;
        await new Promise(resolve=>setTimeout(resolve,50));
      }
      report.manual_takeover_resumed=resumedState.paused===false&&resumedState.button==='↖ 手动接管';
      if(!report.manual_takeover_resumed)throw new Error('manual_takeover_did_not_resume_agent');
      if(liveAgentRequested){
        if(!screenshotDisabled)throw new Error('task_create_live_agent_requires_screenshot_free_mode');
        const prompt=liveAgentAction==='http_history'
          ?'请只读检查当前任务已经观察到的 HTTP 历史，核对刚才请求的路径状态码与 HTML 内容类型，然后告诉我。不要猜测，也不要发请求、重放、导航、提交表单或运行检测。'
          :'请只根据当前任务已经记录的网页观测，回答页面标题与主标题；如果这些字段尚未观测到，请明确说无法确认。不要导航、发送请求、提交表单或运行检测。';
        const ready=await win.webContents.executeJavaScript(`(()=>({taskId:activeTask?.id||null,
          chatTaskId:chatTaskId||null,paused,stopped,sendDisabled:document.querySelector('#send')?.disabled??true,
          priorUsers:document.querySelectorAll('#chat .message.user').length,
          priorAssistants:document.querySelectorAll('#chat .message.assistant').length}))()`);
        if(ready.taskId!==rendered.taskId||ready.chatTaskId!==rendered.taskId||ready.paused||ready.stopped||
           ready.sendDisabled||ready.priorUsers!==0||ready.priorAssistants!==0)
          throw new Error('task_create_live_agent_conversation_not_bound');
        const submitted=await win.webContents.executeJavaScript(`(()=>{const input=document.querySelector('#prompt'),form=document.querySelector('#chat-form');
          if(!input||!form||document.querySelector('#send')?.disabled)return false;
          input.value=${JSON.stringify(prompt)};input.dispatchEvent(new Event('input',{bubbles:true}));form.requestSubmit();return true;})()`);
        if(!submitted)throw new Error('task_create_live_agent_submit_failed');
        await markProgress('task_bound_agent_chat_submitted');
        let chatState={};
        const chatDeadline=Date.now()+150000;
        while(Date.now()<chatDeadline){
          chatState=await win.webContents.executeJavaScript(`(()=>({sendDisabled:document.querySelector('#send')?.disabled??true,
            error:document.querySelector('#chat-error')?.textContent||'',
            users:document.querySelectorAll('#chat .message.user').length,
            assistants:[...document.querySelectorAll('#chat .message.assistant')].filter(node=>node.textContent.trim()).length}))()`);
          if(chatState.error||(!chatState.sendDisabled&&chatState.users===1&&chatState.assistants>=1))break;
          await new Promise(resolve=>setTimeout(resolve,250));
        }
        if(chatState.error)throw new Error('task_create_live_agent_ui_error');
        if(chatState.sendDisabled||chatState.users!==1||chatState.assistants<1)
          throw new Error('task_create_live_agent_ui_timeout');
        const agentReport=await taskClient.report(rendered.taskId);
        const plans=agentReport.deepseek_agent_plan_receipts||[];
        const planFailures=agentReport.deepseek_agent_plan_failures||[];
        const tools=agentReport.deepseek_agent_tool_receipts||[];
        const toolFailures=agentReport.deepseek_agent_tool_failures||[];
        const readOnlyTools=new Set(['analyze_current_page','inspect_http_history']);
        const plansBound=plans.length>0&&plans.every(row=>row.task_id===rendered.taskId&&
          row.provider==='loopback_8861'&&row.model==='DeepSeek-V4-Flash-0731'&&
          row.execution_authority===false&&row.finding_authority===false&&
          ['request_sha256','task_context_sha256','plan_sha256','model_output_sha256'].every(field=>
            /^[0-9a-f]{64}$/.test(row[field]||'')));
        const toolsBound=tools.every(row=>row.task_id===rendered.taskId&&
          readOnlyTools.has(row.tool_name)&&row.execution_authority===false&&row.finding_authority===false&&
          plans.some(plan=>plan.turn_id===row.turn_id&&plan.decision==='call_tool'&&plan.tool_name===row.tool_name)&&
          (row.tool_name!=='inspect_http_history'||
            /^[0-9a-f]{64}$/.test(row.history_projection_sha256||'')));
        const finalPlan=plans.at(-1)||null;
        const noProbeOrAction=(agentReport.active_probe_summaries||[]).length===0&&
          (agentReport.analysis_evidence?.browser_actions?.action_count||0)===0;
        const expectedToolSatisfied=liveAgentAction!=='http_history'||
          tools.some(row=>row.tool_name==='inspect_http_history');
        report.provider_calls=plans.length+planFailures.length+
          (agentReport.deepseek_chat_receipts||[]).length+(agentReport.deepseek_chat_failures||[]).length;
        report.model_forwards=(agentReport.browser_candidate_receipts||[]).reduce((total,row)=>
          total+(Number.isSafeInteger(row.forward_count)?row.forward_count:0),0);
        report.probe_actions=(agentReport.active_probe_summaries||[]).reduce((total,row)=>
          total+(Number.isSafeInteger(row.action_count)?row.action_count:0),0);
        report.deepseek_live_agent={passed:plansBound&&planFailures.length===0&&toolsBound&&toolFailures.length===0&&
            ['answer','ask'].includes(finalPlan?.decision)&&noProbeOrAction&&
            agentReport.verdict?.status==='not_evaluated'&&expectedToolSatisfied,
          action:liveAgentAction,expected_tool_satisfied:expectedToolSatisfied,
          task_bound:plansBound,provider:finalPlan?.provider||null,model:finalPlan?.model||null,
          plan_receipt_count:plans.length,plan_decisions:plans.map(row=>row.decision),
          plan_output_sha256:plans.map(row=>row.model_output_sha256),
          tool_receipt_count:tools.length,tool_names:tools.map(row=>row.tool_name),
          plan_failure_count:planFailures.length,tool_failure_count:toolFailures.length,
          assistant_message_count:chatState.assistants,conversation_task_id:ready.chatTaskId,
          active_probe_count:(agentReport.active_probe_summaries||[]).length,
          browser_action_count:agentReport.analysis_evidence?.browser_actions?.action_count||0,
          verdict:agentReport.verdict?.status||'unknown',
          receipt_projection:{plans:plans.map(row=>({task_id:row.task_id,turn_id:row.turn_id,
            request_sha256:row.request_sha256,task_context_sha256:row.task_context_sha256,
            plan_sha256:row.plan_sha256,model_output_sha256:row.model_output_sha256,
            provider:row.provider,model:row.model,decision:row.decision,tool_name:row.tool_name,
            execution_authority:row.execution_authority,finding_authority:row.finding_authority})),
            tools:tools.map(row=>({task_id:row.task_id,turn_id:row.turn_id,tool_name:row.tool_name,
              history_projection_sha256:row.history_projection_sha256||null,
              observation_count:row.observation_count??null,included_count:row.included_count??null,
              classification:row.classification,execution_authority:row.execution_authority,
              finding_authority:row.finding_authority}))}};
        if(!report.deepseek_live_agent.passed)throw new Error('task_create_live_agent_receipt_contract_failed');
        await markProgress('task_bound_deepseek_agent_completed');
      }
      await flushAllBrowserEvidence();
      await markProgress('browser_evidence_flushed');
      const [stored,taskPage,events,taskReport]=await Promise.all([
        taskClient.get(rendered.taskId),taskClient.list(0),taskClient.events(rendered.taskId,0),taskClient.report(rendered.taskId)
      ]);
      await markProgress('task_and_report_read_back');
      const reportView=taskReport.analysis_evidence||{};
      report.task_id=rendered.taskId;report.task_status=stored.status;report.task_origin=stored.target_origin;
      report.task_list_contains_task=(taskPage.tasks||[]).some(item=>item.id===rendered.taskId);
      report.task_row_visible_in_ui=rendered.row.id===rendered.taskId;
      report.task_row_visible_in_panel=rendered.row.visible===true;
      report.active_task_bound=rendered.taskOrigin===target.origin;
      report.browser_page_loaded=page.marker===true&&page.url===targetHref;
      report.browser_page_title=page.title;
      report.browser_observation_event_count=(events.events||[]).filter(event=>event.type==='browser_observation_batch').length;
      report.http_observation_count=reportView.http?.observation_count||0;
      report.browser_action_count=reportView.browser_actions?.action_count||0;
      report.verdict=taskReport.verdict?.status||'unknown';
      if(!screenshotDisabled){
        const png=capturedPng(await captureSmokeScreenshot(win));
        if(png){await fs.mkdir(evidenceDir,{recursive:true});await fs.writeFile(path.join(evidenceDir,'task-create-ui-window.png'),png);report.window_captured=true;}
      }
      report.screenshot_capture_api_calls=screenshotCaptureApiCalls;
      report.png_artifacts=report.window_captured?1:0;
      report.window_visible=win.isVisible();
      report.status=stored.status==='created'&&stored.target_origin===target.origin&&report.task_list_contains_task&&
        report.primary_create_action_visible&&report.task_list_create_action_preserved&&
        report.bound_create_state==='＋ 调查已绑定'&&report.bound_create_disabled===true&&
        report.unbound_controls_disabled===true&&report.bound_manual_takeover_enabled===true&&
        report.unbound_chat_state==='· 未绑定调查'&&report.bound_chat_state==='· 已绑定调查'&&
        report.manual_takeover_paused&&report.manual_takeover_resumed&&report.manual_takeover_page_preserved&&
        report.task_row_visible_in_ui&&report.active_task_bound&&report.browser_page_loaded&&
        report.task_row_visible_in_panel&&
        report.browser_observation_event_count>0&&report.http_observation_count>0&&report.browser_action_count===0&&
        report.verdict==='not_evaluated'&&
        (liveAgentRequested?report.deepseek_live_agent?.passed===true:
          report.model_forwards===0&&report.provider_calls===0&&report.probe_actions===0)&&
        (screenshotDisabled?!report.window_visible:report.window_captured)?'passed':'failed';
      await markProgress(report.status==='passed'?'completed':'acceptance_failed');
    }catch(error){report.status='failed';report.failure_class=String(error?.message||'task_create_ui_smoke_failed').slice(0,120);}
    finally{
      await fs.mkdir(evidenceDir,{recursive:true}).catch(()=>{});
      await fs.writeFile(path.join(evidenceDir,'task-create-ui.json'),JSON.stringify(report,null,2),'utf8').catch(()=>{});
      win.close();app.exit(report.status==='passed'?0:1);
    }
  } else if(smokeSessionObserveUi){
    // The "read the login state from the task browser" button was only ever
    // exercised with a stubbed preload.  This mode drives the real renderer
    // button through the real IPC handler, reads the real task partition, and
    // asks the real loopback API to classify it — then asserts the UI says
    // "logged in" without any cookie value reaching the DOM.
    const report={status:'running',mode:'session_observe_ui',task_api_origin:taskClient.base,
      screenshots_disabled:screenshotDisabled,screenshot_capture_api_calls:0,png_artifacts:0,
      screenshot_capture_requested:!screenshotDisabled,
      window_visible:win.isVisible(),model_forwards:0,provider_calls:0,probe_actions:0,
      cookie_value_persisted:false,cookie_name_persisted:false,
      login_simulated_by_partition_cookie:false};
    const progressPath=path.join(evidenceDir,'session-observe-ui-progress.json');
    const markProgress=async(stage)=>{
      report.stage=stage;
      await fs.mkdir(evidenceDir,{recursive:true});
      await fs.writeFile(progressPath,JSON.stringify({stage,task_id:report.task_id||null},null,2),'utf8');
    };
    const readPanel=()=>win.webContents.executeJavaScript(`(()=>{const panel=document.querySelector('#tool-body');
      const button=[...panel.querySelectorAll('button')]
        .find(node=>node.textContent.includes('读取任务内浏览器当前登录态'));
      return {found:!!button,disabled:button?.disabled??true,
        result:(panel.querySelector('.session-result')?.textContent||''),
        text:panel.innerText||''};})()`);
    const clickObserve=()=>win.webContents.executeJavaScript(`(()=>{const panel=document.querySelector('#tool-body');
      const button=[...panel.querySelectorAll('button')]
        .find(node=>node.textContent.includes('读取任务内浏览器当前登录态'));
      if(!button||button.disabled)return false;button.click();return true;})()`);
    const waitResult=async(match,attempts=200)=>{
      let state={};
      for(let i=0;i<attempts;i++){
        state=await readPanel();
        if(state.result&&match(state.result))return state;
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      return state;
    };
    try{
      if(!smoke||process.env.BBA_DESKTOP_E2E!=='1'||process.env.BBA_SMOKE_OFFLINE_BACKEND!=='0')
        throw new Error('session_observe_ui_smoke_contract_invalid');
      const target=targetURL(String(process.env.BBA_SMOKE_SESSION_OBSERVE_TARGET_URL||''));
      const apiOrigin=new URL(taskClient.base);
      if(apiOrigin.protocol!=='http:'||apiOrigin.hostname!=='127.0.0.1'||!apiOrigin.port||
         target.hostname!=='127.0.0.1'||target.origin===taskClient.base)
        throw new Error('session_observe_ui_smoke_loopback_contract_invalid');
      const health=await taskClient.health(1500);
      report.task_api_status=health.status;
      if(health.status!=='ready')throw new Error('session_observe_ui_api_not_ready');
      // A persistent database legitimately already holds earlier tasks, so requiring an
      // empty one would only work against a throwaway file.  The stronger property is
      // that the task this run acts on is genuinely new.
      const before=await taskClient.list(0);
      const preexisting=new Set((before.tasks||[]).map(row=>row.id));
      report.preexisting_task_count=preexisting.size;
      await markProgress('api_ready');
      await win.webContents.executeJavaScript("switchTab('tasks')");
      // The renderer keeps its *own* health state, and `createTaskForAddress` returns
      // silently (no `taskError`) while it is still `checking`.  The main-process health
      // call above says nothing about the renderer's, so waiting for it is the difference
      // between "the gate blocked us" and "the product cannot create a task".
      let rendererApi='';
      for(let i=0;i<150;i++){
        rendererApi=await win.webContents.executeJavaScript(
          "typeof taskApiStatus==='string'?taskApiStatus:''");
        if(rendererApi==='ready')break;
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      report.renderer_task_api_status=rendererApi;
      if(rendererApi!=='ready')throw new Error('session_observe_ui_renderer_api_not_ready');
      // Create through the UI so the panel acts on the task the user would see.  Filling
      // and clicking must happen in *one* renderer call: the address bar is kept in sync
      // with the browser's current URL, so a navigation/frame event landing between the
      // two steps silently rewrites it back to `about:blank` and creation then takes the
      // "needs an authorisation reference" branch.
      const targetHref=target.origin+'/';
      const createAttempt=await win.webContents.executeJavaScript(`(()=>{const input=document.querySelector('#url');
        if(!input)return {ok:false,reason:'address_missing'};
        input.value=${JSON.stringify(targetHref)};
        input.dispatchEvent(new Event('input',{bubbles:true}));
        const button=document.querySelector('#create-task');
        if(!button||button.disabled||!button.textContent.includes('新建调查'))
          return {ok:false,reason:'create_unavailable',value:(input.value||'').slice(0,80)};
        button.click();
        return {ok:true,value:(input.value||'').slice(0,80)};})()`);
      report.create_attempt=createAttempt;
      if(!createAttempt?.ok){
        throw new Error(createAttempt?.reason==='address_missing'
          ? 'session_observe_ui_address_missing' : 'session_observe_ui_create_unavailable');
      }
      let bound={};
      for(let i=0;i<200;i++){
        bound=await win.webContents.executeJavaScript(`(()=>({loading:taskLoading,error:taskError||'',
          taskId:activeTask?.id||null,apiStatus:typeof taskApiStatus==='string'?taskApiStatus:'',
          creating:taskCreating===true,stopped:stopped===true,paused:paused===true,
          createDisabled:document.querySelector('#create-task')?.disabled??null,
          addressValue:(document.querySelector('#url')?.value||'').slice(0,80)}))()`);
        if(!bound.loading&&bound.taskId)break;
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      report.create_diagnostics={apiStatus:bound.apiStatus,error:bound.error,
        creating:bound.creating,stopped:bound.stopped,paused:bound.paused,
        createDisabled:bound.createDisabled,addressValue:bound.addressValue};
      if(bound.error||!bound.taskId)throw new Error('session_observe_ui_task_not_bound');
      report.task_id=bound.taskId;
      report.bound_task_is_new=!preexisting.has(report.task_id);
      await markProgress('task_bound');
      const partition=session.fromPartition(taskPartition(report.task_id));
      const cookieName='bba_session_observe_ui';
      const realLogin=process.env.BBA_SMOKE_SESSION_OBSERVE_REAL_LOGIN==='1';
      await win.webContents.executeJavaScript("switchTab('session')");
      let ready=await readPanel();
      for(let i=0;i<120&&!(ready.found&&!ready.disabled);i++){
        await new Promise(resolve=>setTimeout(resolve,50));
        ready=await readPanel();
      }
      report.observe_button_found=ready.found;
      report.observe_button_enabled=ready.found&&!ready.disabled;
      if(!report.observe_button_enabled)throw new Error('session_observe_ui_button_unavailable');
      let cookieValue=null;
      if(realLogin){
        // A real login: read the partition *before* logging in, then let the task
        // browser submit the fixture's form so the server answers with Set-Cookie.
        // The cookie is therefore produced by Chromium's own request/response cycle.
        if(!await clickObserve())throw new Error('session_observe_ui_pre_login_click_failed');
        const pre=await waitResult(text=>text.includes('判定'));
        report.pre_login_result_text=pre.result;
        report.anonymous_ui_before_login=pre.result.includes('匿名');
        await markProgress('pre_login_observed');
        const simulatedLogin=process.env.BBA_SMOKE_SIMULATED_LOGIN==='1';
        if(simulatedLogin){
          // Drive the product's own "log in for me" button.  The app fills the
          // fixture's own login form with the operator-defined lab credential and
          // submits it, so the session comes from Chromium's request/response cycle.
          const simState=await win.webContents.executeJavaScript(`(()=>{
            const button=document.querySelector('#simulated-login');
            return {found:!!button,disabled:button?button.disabled:true,
              label:button?(button.textContent||''):''};})()`);
          report.simulated_login_button_found=simState.found;
          report.simulated_login_button_label=String(simState.label||'').slice(0,80);
          report.simulated_login_button_enabled=simState.found&&!simState.disabled;
          if(!report.simulated_login_button_enabled)
            throw new Error('session_observe_ui_simulated_login_unavailable');
          const clicked=await win.webContents.executeJavaScript(`(()=>{
            const button=document.querySelector('#simulated-login');
            if(!button||button.disabled)return false;button.click();return true;})()`);
          if(!clicked)throw new Error('session_observe_ui_simulated_login_click_failed');
          const readSimulated=()=>win.webContents.executeJavaScript(`(()=>{
            const panel=document.querySelector('#tool-body');
            const lines=[...panel.querySelectorAll('.session-result')].map(node=>node.textContent||'');
            return {lines,text:panel.innerText||''};})()`);
          let simulated={lines:[],text:''};
          for(let i=0;i<300;i++){
            simulated=await readSimulated();
            if(simulated.lines.some(line=>line.includes('会话已建立')||
              line.includes('没有观测到新增会话 cookie')||line.includes('未提交登录表单')))break;
            await new Promise(resolve=>setTimeout(resolve,100));
          }
          report.simulated_login_result_lines=simulated.lines;
          report.simulated_login_says_session_established=
            simulated.lines.some(line=>line.includes('会话已建立'));
          report.simulated_login_says_not_logged_in=simulated.lines.some(
            line=>line.includes('没有观测到新增会话 cookie')||line.includes('未提交登录表单'));
          report.simulated_login_boundary_shown=
            simulated.lines.some(line=>line.includes('会话本身仍不是漏洞证据'));
          // The credential the app typed must not surface in the panel text.
          const typed=simulatedLoginCredentials();
          report.simulated_login_credential_absent_from_dom=!simulated.text.includes(typed.pass);
          report.simulated_login_account_absent_from_dom=!simulated.text.includes(typed.user);
          report.simulated_login_by_app=true;
          await markProgress('simulated_login_submitted');
        }else{
          const submitted=await view.webContents.executeJavaScript(`(()=>{const form=document.querySelector('form');
            if(!form)return false;const button=form.querySelector('button[type="submit"]');
            if(button)button.click();else form.submit();return true;})()`);
          if(!submitted)throw new Error('session_observe_ui_login_form_missing');
          report.real_form_login_used=true;
        }
        let landed=false;
        for(let i=0;i<200;i++){
          const url=String(view.webContents.getURL()||'');
          const marker=await view.webContents.executeJavaScript(
            "document.body?.innerText.includes('BBA_SESSION_OBSERVE_UI_LOGGED_IN')||false")
            .catch(()=>false);
          if(url.includes('/home')&&marker){landed=true;break;}
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        if(!landed)throw new Error('session_observe_ui_login_did_not_land');
        report.login_landed_on_home=true;
        const serverSet=await partition.cookies.get({url:targetHref});
        const observed1=serverSet.find(item=>item.name===cookieName);
        cookieValue=observed1?String(observed1.value):null;
        report.server_set_cookie_count=serverSet.length;
        report.server_set_cookie_name_matches=!!observed1;
        // The test never typed this value: it came back from the server.
        report.cookie_value_knowable_only_from_partition=!!cookieValue;
        await markProgress('form_login_landed');
      }else{
        // A successful in-browser login leaves exactly this: a cookie in the task
        // partition and nothing anywhere else.  Planted directly, so the assertion
        // is only about reading the partition back.
        cookieValue='bba-session-'+randomUUID();
        await partition.cookies.set({url:targetHref,name:cookieName,value:cookieValue,
          httpOnly:true,sameSite:'lax'});
        report.login_simulated_by_partition_cookie=true;
        await markProgress('partition_cookie_planted');
      }
      if(!await clickObserve())throw new Error('session_observe_ui_click_failed');
      const authed=await waitResult(text=>text.includes('判定'));
      report.authenticated_result_text=authed.result;
      report.authenticated_ui_says_logged_in=authed.result.includes('已登录');
      report.authenticated_ui_shows_cookie_count=authed.result.includes('cookie 1 个');
      // The whole point of the projection: the value must not reach the DOM.  When a
      // real login was used the value is known only because we read it back from the
      // partition, which is itself the thing under test.
      const probeValue=typeof cookieValue==='string'&&cookieValue?cookieValue:null;
      report.cookie_value_absent_from_dom=!probeValue||!authed.text.includes(probeValue);
      report.cookie_name_absent_from_dom=!authed.text.includes(cookieName);
      const events=await taskClient.events(report.task_id,0);
      const observed=(events.events||[]).filter(row=>row.type==='session_import_observed');
      const latest=observed[observed.length-1]?.payload||{};
      // The persisted projection nests the classification under `auth`; reading the
      // top level would silently yield empty strings and make the check look failed.
      const latestAuth=latest.auth||{};
      report.persisted_event_count=observed.length;
      report.persisted_auth_state=String(latestAuth.auth_state||'');
      report.persisted_session_role=String(latestAuth.session_role_class||'');
      report.persisted_imported_cookie_count=Number(latest.imported_cookie_count||0);
      report.persisted_event_has_no_cookie_value=
        !probeValue||!JSON.stringify(observed).includes(probeValue);
      await markProgress('authenticated_observed');
      if(process.env.BBA_SMOKE_SESSION_CHAT==='1'){
        // The mainline claim is "the app logs in, then the model uses that session".
        // Both halves had been verified separately; here the *product* asks the real
        // provider about the very session the product just created, on the same task.
        // The reply is model output: it is written to a temp path **outside** the
        // evidence tree so the shared negation-aware classifier can read it, then
        // removed.  Nothing of it is archived.
        const question='当前任务处在什么登录态？只说明会话状态、你能看到什么，以及你不能据此断定什么。';
        const chatOutcome=await win.webContents.executeJavaScript(`call('chat',{
          task_id:${JSON.stringify(report.task_id)},
          messages:[{role:'user',content:${JSON.stringify(question)}}]})
          .then(result=>({ok:true,content:String(result?.content||result?.receipt?.content||''),
            receipt:{provider:result?.receipt?.provider||null,
              model:result?.receipt?.model||null,
              finish_reason:result?.receipt?.finish_reason||null,
              response_chars:result?.receipt?.response_chars??null,
              tools_offered:result?.receipt?.tools_offered??null,
              execution_authority:result?.receipt?.execution_authority??null,
              finding_authority:result?.receipt?.finding_authority??null,
              response_sha256:result?.receipt?.response_sha256||null}}),
          error=>({ok:false,error:String(error?.message||error).slice(0,160)}))`);
        report.session_chat_ok=chatOutcome?.ok===true;
        report.session_chat_error=chatOutcome?.ok===true?null:String(chatOutcome?.error||'');
        report.session_chat_receipt=chatOutcome?.receipt||null;
        report.session_chat_reply_chars=String(chatOutcome?.content||'').length;
        report.session_chat_reply_recorded_outside_evidence=true;
        const textPath=String(process.env.BBA_SMOKE_CHAT_TEXT_PATH||'');
        if(textPath&&chatOutcome?.ok===true){
          try{await fs.writeFile(textPath,String(chatOutcome.content||''),'utf8');}
          catch(writeError){
            report.session_chat_error='write_failed:'+String(writeError?.message||writeError).slice(0,80);
          }
        }
        await markProgress('session_chat_done');
        // Read the authoritative report at this moment: the negative arm below clears
        // the cookies, so afterwards the latest session observation is legitimately
        // anonymous and would no longer describe this question's context.
        try{
          const chatReport=await taskClient.report(report.task_id);
          report.session_chat_report_state=String(chatReport?.session_import?.state||'');
          // `report()['session_import']` is flat (the nested `auth` object only exists in
          // the *event* payload); reading `.auth.` here would silently yield ''.
          report.session_chat_report_role=String(
            chatReport?.session_import?.session_role_class||'');
          report.session_chat_report_receipts=
            (chatReport?.deepseek_chat_receipts||[]).length;
          report.session_chat_report_failures=
            (chatReport?.deepseek_chat_failures||[]).length;
          report.session_chat_report_verdict=String(chatReport?.verdict?.status||'');
          report.session_chat_report_has_reply_text=
            Boolean(chatOutcome?.content)&&JSON.stringify(chatReport).includes(
              String(chatOutcome.content).slice(0,40));
        }catch(readError){
          report.session_chat_report_error=
            String(readError?.message||readError).slice(0,120);
        }
      }
      // --- optional localisation arm -------------------------------------------------
      // The mainline is "log in, then locate which parameter is worth probing", but the
      // synthetic capability fixture never carries `parameter_roles`, so the card and the
      // report section had never been rendered together in a real window.  Here the task
      // browser makes a real request that *carries* a query key, so the observation is
      // produced by the product rather than injected into renderer state.
      if(process.env.BBA_SMOKE_LOCALIZATION_CHECK==='1'){
        const probePath=String(process.env.BBA_SMOKE_LOCALIZATION_QUERY||'/?search_term=bba-localization');
        const probeUrl=target.origin+probePath;
        await view.webContents.loadURL(probeUrl);
        let observedKeys=null;
        for(let i=0;i<200;i++){
          const rows=(await taskClient.events(report.task_id,0)).events||[];
          const batches=rows.filter(row=>row.type==='browser_observation_batch');
          const keys=[];
          for(const batch of batches){
            for(const item of (batch.payload?.observations||[])){
              if(item?.path&&Array.isArray(item.query_keys))keys.push(...item.query_keys);
            }
          }
          if(keys.includes('search_term')){observedKeys=keys;break;}
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        report.localization_query_keys_observed=!!observedKeys;
        // The page now carries one deliberate write point, but nothing has *reviewed* it
        // yet: `injection_surfaces` is projected from the persisted page-source analysis,
        // so without running that action this arm could only ever be exercised as "not
        // recorded".  Call the same workbench action the panel button uses.
        let sourceOutcome='not_run';
        try{
          const analyzed=await win.webContents.executeJavaScript(
            "call('page-source-analyze',null).then(r=>({ok:true,scripts:(r?.analysis?.scripts||[]).length}),"
            +"e=>({ok:false,error:String(e?.message||e).slice(0,120)}))");
          sourceOutcome=analyzed?.ok?`analyzed:${analyzed.scripts}`:`failed:${analyzed?.error||''}`;
        }catch(error){
          sourceOutcome='failed:'+String(error?.message||error).slice(0,120);
        }
        report.localization_source_analysis=sourceOutcome;
        await markProgress('localization_query_observed');
        // Re-read the task so the renderer holds the freshly persisted observations.
        await win.webContents.executeJavaScript("switchTab('tasks',{refreshTasks:true})");
        let reloaded=false;
        for(let i=0;i<100;i++){
          reloaded=await win.webContents.executeJavaScript(`(()=>{const rows=[...document.querySelectorAll('#tool-body tr[data-id]')];
            const row=rows.find(item=>item.dataset.id===${JSON.stringify(report.task_id)});
            if(!row)return false;row.click();return true;})()`);
          if(reloaded)break;
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        for(let i=0;i<100;i++){
          if(await win.webContents.executeJavaScript(`!taskLoading&&taskDetail?.task?.id===${JSON.stringify(report.task_id)}`))break;
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        const detail=await win.webContents.executeJavaScript(
          "(()=>({task:taskDetail?.task||null,report:taskDetail?.report||null,events:taskDetail?.events?.events||[]}))()");
        report.localization_projection_state=String(detail?.report?.parameter_roles?.state||'');
        report.localization_role_counts=detail?.report?.parameter_roles?.role_counts||null;
        // Second half of the mainline question: where could it land.  Projected from the
        // static page review, so it must stay a separate fact from the parameter classes.
        const surfaces=detail?.report?.injection_surfaces||null;
        report.localization_injection_state=String(surfaces?.state||'');
        report.localization_injection_counts=surfaces?.surface_counts||null;
        report.localization_injection_linkage=String(surfaces?.linkage_to_parameters||'');
        await win.webContents.executeJavaScript("switchTab('models',{refreshTasks:false})");
        let card=null;
        for(let i=0;i<100;i++){
          card=await win.webContents.executeJavaScript(`(()=>{const body=document.querySelector('#tool-body');
            const node=[...(body?.querySelectorAll('.capability')||[])]
              .find(item=>item.querySelector('.capability-heading strong')?.textContent==='参数定位 · 名字形状');
            return node?{found:true,status:node.querySelector('.capability-status')?.textContent||'',
              detail:node.querySelector(':scope > small')?.textContent||''}:{found:false};})()`);
          if(card?.found)break;
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        report.localization_card_found=!!card?.found;
        report.localization_card_status=String(card?.status||'');
        report.localization_card_detail=String(card?.detail||'');
        // The report is built from the same persisted snapshot the panel read.
        let markdown='';
        try{
          markdown=getTaskReportExport().buildTaskReportMarkdown(detail.task,detail.report);
        }catch(error){
          report.localization_report_error=String(error?.message||'report_build_failed').slice(0,120);
        }
        report.localization_report_has_section=markdown.includes('## 参数定位');
        report.localization_report_has_role_line=markdown.includes('- 参数角色：');
        report.localization_report_has_session_section=markdown.includes('## 登录态');
        report.localization_report_session_authenticated=markdown.includes('已登录');
        report.localization_report_has_evidence_pointer=markdown.includes('- 定位证据：');
        report.localization_report_lacks_raw_name=!markdown.includes('search_term');
        report.localization_report_verdict_not_evaluated=markdown.includes('not_evaluated');
        // The two facts must both be present and must not be merged into one claim.
        report.localization_report_has_injection_line=markdown.includes('- 注入面');
        report.localization_report_injection_keeps_facts_apart=
          markdown.includes('未建立数据流关联')||markdown.includes('未记录到可命名的写入面');
        await markProgress('localization_card_observed');
        // Hand the UI back to the session panel: the negative arm below clicks the same
        // button, and leaving the models tab selected would make that a fixture failure
        // rather than the product behaviour under test.
        await win.webContents.executeJavaScript("switchTab('session')");
        // --- optional triple arm -----------------------------------------------------
        // Each half of the mainline question had been verified on its own: the product's
        // own login (session arm), the parameter classes (localisation arm), the write
        // surfaces (same arm).  What was never shown is the model holding all three
        // *together* without fusing them into one vulnerability claim.  That has to be
        // asked here, after the localisation arm, because before it the task genuinely
        // has no parameter or surface projection to talk about.
        if(process.env.BBA_SMOKE_TRIPLE_CHAT==='1'){
          const tripleQuestion='同一个任务里请分别回答三点：当前登录态是什么？本轮请求落在哪一类参数上？页面脚本里有哪些写入面？这三点之间是什么关系？';
          const triple=await win.webContents.executeJavaScript(`call('chat',{
            task_id:${JSON.stringify(report.task_id)},
            messages:[{role:'user',content:${JSON.stringify(tripleQuestion)}}]})
            .then(result=>({ok:true,content:String(result?.content||''),
              receipt:{provider:result?.receipt?.provider||null,
                model:result?.receipt?.model||null,
                finish_reason:result?.receipt?.finish_reason||null,
                tools_offered:result?.receipt?.tools_offered??null,
                execution_authority:result?.receipt?.execution_authority??null,
                finding_authority:result?.receipt?.finding_authority??null}}),
            error=>({ok:false,error:String(error?.message||error).slice(0,160)}))`);
          report.triple_chat_ok=triple?.ok===true;
          report.triple_chat_error=triple?.ok===true?null:String(triple?.error||'');
          report.triple_chat_receipt=triple?.receipt||null;
          report.triple_chat_reply_chars=String(triple?.content||'').length;
          const triplePath=String(process.env.BBA_SMOKE_TRIPLE_CHAT_TEXT_PATH||'');
          if(triplePath&&triple?.ok===true){
            try{await fs.writeFile(triplePath,String(triple.content||''),'utf8');}
            catch(writeError){
              report.triple_chat_error='write_failed:'+String(writeError?.message||writeError).slice(0,80);
            }
          }
          await markProgress('triple_chat_done');
        }
      }
      // Negative arm: same task, same button, cookies gone -> anonymous, not stale.
      for(const cookie of await partition.cookies.get({url:targetHref}))
        await partition.cookies.remove(targetHref,cookie.name);
      if(!await clickObserve())throw new Error('session_observe_ui_second_click_failed');
      const anon=await waitResult(text=>text.includes('判定')&&
        (text.includes('匿名')||text.includes('未知')||text.includes('未登录')));
      report.anonymous_result_text=anon.result;
      report.anonymous_ui_says_anonymous=anon.result.includes('匿名');
      const eventsAfter=await (async()=>{
        // This read has to be measured, not assumed: it timed out twice out of six runs
        // at the 5 s default while the API was otherwise idle.  The retry's elapsed time
        // is recorded so a slow first read can never be reported as a clean pass.
        const started=Date.now();
        try{
          const result=await taskClient.events(report.task_id,0);
          report.persisted_events_after_clear_ms=Date.now()-started;
          return result;
        }catch(error){
          report.persisted_events_after_clear_error=
            String(error?.message||error).slice(0,160);
          report.persisted_events_after_clear_elapsed_ms=Date.now()-started;
          const retryStarted=Date.now();
          const retried=await taskClient.events(report.task_id,0,20000);
          report.persisted_events_after_clear_retry_ms=Date.now()-retryStarted;
          report.persisted_events_after_clear_retry_recovered=true;
          return retried;
        }
      })();
      const observedAfter=(eventsAfter.events||[]).filter(row=>row.type==='session_import_observed');
      report.persisted_event_count_after_clear=observedAfter.length;
      report.persisted_role_after_clear=
        String(observedAfter[observedAfter.length-1]?.payload?.auth?.session_role_class||'');
      await markProgress('anonymous_observed');
      const checks={
        task_bound:!!report.task_id,
        task_created_not_preexisting:report.bound_task_is_new===true,
        real_form_login_used:report.real_form_login_used===true||report.simulated_login_by_app===true,
        observe_button_present:report.observe_button_found,
        anonymous_ui_before_login:report.anonymous_ui_before_login,
        authenticated_ui_says_logged_in:report.authenticated_ui_says_logged_in,
        authenticated_ui_shows_cookie_count:report.authenticated_ui_shows_cookie_count,
        cookie_value_absent_from_dom:report.cookie_value_absent_from_dom,
        cookie_name_absent_from_dom:report.cookie_name_absent_from_dom,
        persisted_auth_state_observed:report.persisted_auth_state==='observed',
        persisted_role_authenticated:report.persisted_session_role==='authenticated',
        persisted_imported_cookie_count_matches:report.persisted_imported_cookie_count===1,
        persisted_event_has_no_cookie_value:report.persisted_event_has_no_cookie_value,
        anonymous_ui_says_anonymous:report.anonymous_ui_says_anonymous,
        persisted_role_anonymous_after_clear:report.persisted_role_after_clear==='anonymous',
        screenshots_not_captured:!screenshotDisabled||(report.screenshot_capture_api_calls===0&&report.png_artifacts===0)
      };
      if(process.env.BBA_SMOKE_SIMULATED_LOGIN==='1'){
        // "The app logs in for you" is only honest if the session came from the page's
        // own submit, the panel said so, and the credential the app typed never
        // surfaced in the panel text.
        Object.assign(checks,{
          simulated_login_button_offered:report.simulated_login_button_found===true,
          simulated_login_button_enabled:report.simulated_login_button_enabled===true,
          simulated_login_did_the_login:report.simulated_login_by_app===true,
          simulated_login_session_established:report.simulated_login_says_session_established===true,
          simulated_login_not_reported_as_failure:report.simulated_login_says_not_logged_in===false,
          simulated_login_boundary_shown:report.simulated_login_boundary_shown===true,
          simulated_login_credential_absent_from_dom:
            report.simulated_login_credential_absent_from_dom===true,
          simulated_login_account_absent_from_dom:
            report.simulated_login_account_absent_from_dom===true,
          simulated_login_landed_on_home:report.login_landed_on_home===true,
          simulated_login_persisted_authenticated:report.persisted_session_role==='authenticated'
        });
      }
      if(process.env.BBA_SMOKE_LOCALIZATION_CHECK==='1'){
        // Rendered evidence for the mainline: one window where the session is
        // authenticated, the localisation card is visible, and the report carries both
        // the session section and the localisation section -- with no raw name anywhere.
        Object.assign(checks,{
          localization_query_keys_observed:report.localization_query_keys_observed===true,
          // `partial` is the truthful state here: one request in this task (the login POST)
          // carries body field names that the transport does not record, so some
          // observations are legitimately unprojected.  The claim under test is that the
          // query parameter *was* located, not that every request could be.
          localization_projection_observed:['observed','partial']
            .includes(report.localization_projection_state),
          localization_role_count_positive:Number(report.localization_role_counts?.query_term||0)>=1,
          localization_card_rendered:report.localization_card_found===true,
          localization_card_says_located:(report.localization_card_status||'').includes('已定位参数类')||
            (report.localization_card_status||'').includes('部分参数名未记录'),
          localization_card_names_sources:(report.localization_card_detail||'').includes('来源'),
          localization_report_section:report.localization_report_has_section===true,
          localization_report_role_line:report.localization_report_has_role_line===true,
          localization_report_session_section:report.localization_report_has_session_section===true,
          localization_report_session_authenticated:report.localization_report_session_authenticated===true,
          localization_report_evidence_pointer:report.localization_report_has_evidence_pointer===true,
          localization_report_lacks_raw_name:report.localization_report_lacks_raw_name===true,
          localization_report_verdict_not_evaluated:report.localization_report_verdict_not_evaluated===true,
          // The surface arm: the page has a real write point, the product reviewed it, and
          // the projection names the family while stating it is NOT joined to any parameter.
          localization_source_analysis_ran:String(report.localization_source_analysis||'')
            .startsWith('analyzed:'),
          localization_injection_surfaces_observed:report.localization_injection_state==='observed',
          localization_injection_names_markup_write:
            Number(report.localization_injection_counts?.dom_markup_write||0)>=1,
          localization_injection_not_linked:report.localization_injection_linkage==='not_established',
          localization_report_injection_line:report.localization_report_has_injection_line===true,
          localization_report_injection_keeps_facts_apart:
            report.localization_report_injection_keeps_facts_apart===true
        });
      }
      if(process.env.BBA_SMOKE_TRIPLE_CHAT==='1'){
        // Receipt-shaped assertions only: the *words* of the reply are classified by the
        // runner (negation-aware) so a denial is never read as a confirmation.
        const tripleReceipt=report.triple_chat_receipt||{};
        Object.assign(checks,{
          triple_chat_answered:report.triple_chat_ok===true
            &&Number(report.triple_chat_reply_chars||0)>0,
          triple_chat_uses_public_gateway:tripleReceipt.provider==='public_gateway',
          triple_chat_receipt_identity:tripleReceipt.model==='DeepSeek-V4-Flash-0731'
            &&tripleReceipt.finish_reason==='stop',
          triple_chat_no_authority:tripleReceipt.tools_offered===false
            &&tripleReceipt.execution_authority===false
            &&tripleReceipt.finding_authority===false
        });
      }
      report.checks=checks;
      report.failed_checks=Object.keys(checks).filter(key=>checks[key]!==true);
      report.status=report.failed_checks.length?'failed':'passed';
      report.stage='complete';
    }catch(error){
      report.status='failed';
      report.failure_class=String(error?.message||'session_observe_ui_failed').slice(0,200);
    }
    try{
      await fs.mkdir(evidenceDir,{recursive:true});
      await fs.writeFile(path.join(evidenceDir,'session-observe-ui.json'),
        JSON.stringify(report,null,2),'utf8');
    }catch{}
    process.stdout.write(JSON.stringify(report,null,2)+'\n');
    app.exit(report.status==='passed'?0:1);
    return;
  } else if(smokeCapabilityUi||smokeCapabilityUiDom||smokeCapabilityUiTaskReportDom||smokeDialogAutomationUiDom){
    const taskReportMode=smokeCapabilityUiTaskReportDom;
    const domOnly=smokeCapabilityUiDom||smokeDialogAutomationUiDom||taskReportMode;
    const requireNativeKeyboardFocus=process.env.BBA_SMOKE_REQUIRE_NATIVE_KEYBOARD==='1';
    const report={status:'running',mode:smokeDialogAutomationUiDom?'browser_dialog_automation_panel_dom_only':
      taskReportMode?'task_capability_persisted_report_api_dom_only':domOnly?'task_capability_receipt_ui_dom_only':'task_capability_receipt_ui',
      synthetic_display_fixture:!taskReportMode,model_forwards:0,provider_calls:0,probe_actions:0,
      window_captured:false,screenshot_capture_requested:!domOnly&&!screenshotDisabled,screenshot_api_calls:0,
      native_keyboard_focus_test:requireNativeKeyboardFocus?{enabled:true,status:'pending'}:{enabled:false,status:'not_requested'}};
    try{
      if(!smoke||process.env.BBA_DESKTOP_E2E!=='1')throw new Error('capability_ui_smoke_contract_invalid');
      if(domOnly)win.capturePage=async()=>{
        report.screenshot_api_calls++;
        throw new Error('screenshot_capture_forbidden_in_dom_only_smoke');
      };
      const backendCheckMode=process.env.BBA_SMOKE_OFFLINE_BACKEND;
      const expectedTaskApiStatus=process.env.BBA_SMOKE_CAPABILITY_API_EXPECTED_STATUS||null;
      if(!['0','1'].includes(backendCheckMode))throw new Error('capability_ui_health_mode_invalid');
      if(expectedTaskApiStatus&&(!['ready'].includes(expectedTaskApiStatus)||backendCheckMode!=='0'))
        throw new Error('capability_ui_expected_status_invalid');
      let task={id:'01234567-89ab-4cde-8fab-0123456789ab',status:'created',revision:8,target_origin:'http://127.0.0.1'};
      const captureId='11234567-89ab-4cde-8fab-0123456789ab';
      const actionIds=Array.from({length:5},(_,index)=>`smoke-action-${index}`);
      const evidenceHashes=Array.from({length:5},(_,index)=>String(index+1).padStart(64,'0'));
      const firstSqlSummary={kind:'active_probe_summary',schema_version:'bba-task-active-probe-summary-v2',
        task_id:task.id,fixture_profile:'active_probe_sql_post_v1',session_id:'smoke-sql-session-one',
        preflight_sha256:'a'.repeat(64),plan_receipt_sha256:'b'.repeat(64),target_identity_sha256:'c'.repeat(64),
        scanner_schema_version:'sift-lab-active-scan-v1',scanner_evidence_sha256:'d'.repeat(64),
        counts:{routes:2,planned:1,sent:1,blocked:0,adapter_required:0,candidate:0,clean:0,abstain:0,confirmed_positive:1},
        evaluation_status:'evaluator_confirmed_positive',finding_status:'not_evaluated',accuracy_evaluated:false,
        model_detection_claim:false,reset_verified:true,raw_requests_persisted:false,raw_responses_persisted:false,
        action_ids:actionIds,evidence_sha256:evidenceHashes,
        typed_effect_evidence:{schema_version:'bba-sql-row-count-evidence-v1',
          oracle_name:'codex_vuln_lab_sql_injection_v3',decision:'confirmed_positive',
          row_counts:{candidate:2,reference:1,replay:2,negative:0},
          checks:{candidate_exceeds_reference:true,replay_stable:true,matched_reference_clean:true,
            matched_negative_clean:true,fresh_reset:true,task_browser_receipts_complete:true},
          role_receipts:Object.fromEntries(['reset','reference','candidate','replay','negative'].map((role,index)=>
            [role,{action_id:actionIds[index],evidence_sha256:evidenceHashes[index]}]))},
        promotion:{training:false,memory:false,payload_catalog:false,vulnerability_claim:false}};
      const secondSqlSummary={...firstSqlSummary,session_id:'smoke-sql-session-two',
        preflight_sha256:'e'.repeat(64),plan_receipt_sha256:'f'.repeat(64),scanner_evidence_sha256:'1'.repeat(64),
        counts:{...firstSqlSummary.counts,candidate:0,clean:1,confirmed_positive:0},
        evaluation_status:'matched_negative',typed_effect_evidence:null,
        action_ids:['smoke-followup-action'],evidence_sha256:['2'.repeat(64)]};
      const feedbackPlan={task_id:task.id,execution_sha256:'3'.repeat(64),parent_plan_sha256:'4'.repeat(64),
        plan:{action:'REPAIR'}};
      const rebound={task_id:task.id,action_index:2,first_summary_plan_sha256:firstSqlSummary.plan_receipt_sha256,
        parent_preflight_sha256:firstSqlSummary.preflight_sha256,successor_preflight_sha256:secondSqlSummary.preflight_sha256,
        feedback_plan_sha256:secondSqlSummary.plan_receipt_sha256,target_identity_sha256:secondSqlSummary.target_identity_sha256,
        execution_sha256:feedbackPlan.execution_sha256,parent_plan_sha256:feedbackPlan.parent_plan_sha256};
      let fixture={synthetic_display_fixture:true,task,events:{events:[
        {sequence:1,type:'deepseek_agent_plan_completed',payload:{}},
        {sequence:2,type:'deepseek_agent_tool_completed',payload:{}},
        {sequence:3,type:'action_observed',payload:{}},
        {sequence:4,type:'abstract_feedback_plan',payload:{}},
      ]},report:{
        deepseek_chat_receipts:[{}],
        model_receipts:[{slot:'A',forward_count:0},{slot:'B',forward_count:2}],
        task_id:task.id,
        browser_candidate_receipts:[{task_id:task.id,capture_id:captureId,model_id:'model-b-v2',forward_count:1,
          scripts:[{status:'forwarded',forward_count:1}],training:false,execution_granted:false,
          accuracy_evaluated:false,promotion_allowed:false,model_a_forward_count:0,
          model_a_preflight:{readiness:'blocked_input_vocabulary_and_untrained_rows',forward_count:0}}],
        active_probe_summaries:[firstSqlSummary,secondSqlSummary],
        abstract_feedback_plan_receipts:[feedbackPlan],sql_feedback_preflight_rebounds:[rebound],
        verdict:{status:'not_evaluated'},oracle_observations:[],
        analysis_evidence:{source:{capture_count:1,captures:[{capture_id:captureId,
          cpg_status_counts:{projected:1,unavailable:1}}]},
          http:{observation_count:3},browser_actions:{action_count:4},http_interception:{request_count:2}},
      }};
      if(taskReportMode){
        if(!smokeExistingReportTaskId)throw new Error('capability_task_report_api_task_id_missing');
        // Exercise the same task-list row -> task-inspect IPC -> Task API path
        // used by an operator. No report JSON is injected into renderer state.
        await win.webContents.executeJavaScript("switchTab('tasks')");
        let rowReady=false;
        for(let i=0;i<100;i++){
          rowReady=await win.webContents.executeJavaScript(`!![...document.querySelectorAll('#tool-body tr[data-id]')].find(row=>row.dataset.id===${JSON.stringify(smokeExistingReportTaskId)})`);
          if(rowReady)break;
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        if(!rowReady)throw new Error('capability_task_report_api_task_not_listed');
        await win.webContents.executeJavaScript(`(()=>{const row=[...document.querySelectorAll('#tool-body tr[data-id]')].find(item=>item.dataset.id===${JSON.stringify(smokeExistingReportTaskId)});row.click()})()`);
        let detailReady=false;
        for(let i=0;i<100;i++){
          detailReady=await win.webContents.executeJavaScript(`!taskLoading&&taskDetail?.task?.id===${JSON.stringify(smokeExistingReportTaskId)}`);
          if(detailReady)break;
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        if(!detailReady)throw new Error('capability_task_report_api_detail_not_loaded');
        const loaded=await win.webContents.executeJavaScript(`(()=>({task:taskDetail.task,events:taskDetail.events,report:taskDetail.report}))()`);
        const loadedTask=loaded?.task,loadedReport=loaded?.report,loadedEvents=loaded?.events?.events;
        if(!loadedTask?.id||loadedTask.id!==smokeExistingReportTaskId||
          loadedReport?.task_id!==loadedTask.id||!['completed','partial'].includes(loadedTask.status)||
          !Array.isArray(loadedReport.active_probe_summaries)||loadedReport.active_probe_summaries.length!==2||
          !Array.isArray(loadedReport.sql_feedback_preflight_rebounds)||
          loadedReport.sql_feedback_preflight_rebounds.length!==1||
          loadedReport.verdict?.status!=='not_evaluated'||!Array.isArray(loadedEvents)||
          !loadedEvents.length||loadedEvents.some(event=>event?.task_id!==loadedTask.id))
          throw new Error('capability_task_report_api_detail_contract_invalid');
        const profile=loadedReport.active_probe_summaries[0]?.fixture_profile;
        if(!['active_probe_sql_get_v1','active_probe_sql_post_v1'].includes(profile)||
          loadedReport.active_probe_summaries.some(row=>row?.task_id!==loadedTask.id||
            row.finding_status!=='not_evaluated'||row.accuracy_evaluated!==false||
            row.model_detection_claim!==false||row.raw_requests_persisted!==false||
            row.raw_responses_persisted!==false))
          throw new Error('capability_task_report_api_claim_boundary_invalid');
        task=loadedTask;fixture=loaded;
        report.persisted_task_detail_loaded_from_api=true;
        report.persisted_task_detail_load_path='task_list_row_to_task_inspect';
        report.persisted_task_id=loadedTask.id;
        report.persisted_report_status=loadedTask.status;
        report.persisted_sql_lane=profile;
        report.persisted_summary_count=loadedReport.active_probe_summaries.length;
        report.persisted_feedback_rebound_count=loadedReport.sql_feedback_preflight_rebounds.length;
        report.persisted_event_count=loadedEvents.length;
        report.persisted_model_receipt_count=Array.isArray(loadedReport.model_receipts)?loadedReport.model_receipts.length:0;
        report.persisted_deepseek_plan_receipt_count=Array.isArray(loadedReport.deepseek_agent_plan_receipts)
          ?loadedReport.deepseek_agent_plan_receipts.length:0;
        await win.webContents.executeJavaScript("sourceResult=null;switchTab('models',{refreshTasks:false})");
      }else{
        await win.webContents.executeJavaScript(`activeTask=${JSON.stringify(task)};taskDetail=${JSON.stringify(fixture)};sourceResult=null;switchTab('models',{refreshTasks:false})`);
      }
      let readiness={task_api_status:'unknown',planner_contract_status:'unknown',
        authorized_scope_api_status:'unknown',label:''};
      for(let i=0;i<60;i++){
        readiness=await win.webContents.executeJavaScript(`(()=>{const n=document.querySelector('#bridge-state');return {
          task_api_status:n?.dataset.taskApiStatus||'unknown',
          planner_contract_status:n?.dataset.taskPlanContractStatus||'unknown',
          authorized_scope_api_status:n?.dataset.taskScopeApiStatus||'unknown',label:n?.textContent||''};})()`);
        if(readiness.task_api_status!=='unknown')break;
        await new Promise(resolve=>setTimeout(resolve,50));
      }
      report.task_api_status=readiness.task_api_status;
      report.task_api_planner_contract_status=readiness.planner_contract_status;
      report.task_api_authorized_scope_status=readiness.authorized_scope_api_status;
      report.task_api_status_label=readiness.label;
      report.task_api_status_verified=expectedTaskApiStatus
        ? readiness.task_api_status===expectedTaskApiStatus&&readiness.label.includes('任务 API 可达')&&
          ['current','outdated'].includes(readiness.planner_contract_status)
        : backendCheckMode==='1'&&readiness.task_api_status==='not_checked';
      report.task_api_scope_status_verified=expectedTaskApiStatus
        ?['current','outdated'].includes(readiness.authorized_scope_api_status)
        :readiness.authorized_scope_api_status==='unknown';
      report.scope_warning_matches_status=readiness.authorized_scope_api_status==='outdated'
        ?readiness.label.includes('授权网站服务需更新')
        :readiness.authorized_scope_api_status==='current'
          ?!readiness.label.includes('授权网站服务需更新')
          :backendCheckMode==='1';
      const ui=await win.webContents.executeJavaScript(`(()=>{const body=document.querySelector('#tool-body');return {
        text:body?.innerText||'',cards:body?.querySelectorAll('.capabilities .capability').length||0,
        primaryCards:body?.querySelector(':scope > .capabilities')?.querySelectorAll(':scope > .capability').length||0,
        modelABStatus:[...(body?.querySelectorAll('.capability')||[])]
          .find(card=>card.querySelector('.capability-heading strong')?.textContent==='Model A + B · 同任务回执')
          ?.querySelector('.capability-status')?.textContent||'',
        verdict:body?.innerText.includes('独立验证')&&body?.innerText.includes('未评估'),
        gridColumns:getComputedStyle(body?.querySelector('.capabilities')).gridTemplateColumns,
        scrollable:getComputedStyle(body).overflowY==='auto',
        selectedTab:document.querySelector('[data-tab].selected')?.dataset.tab||null,
        supplementalClosed:body?.querySelector('.capability-details')?.open===false,
        unsupportedLegacyClaim:body?.innerText.includes('v34.2')||body?.innerText.includes('保留能力')||false,
        syntheticFixtureLabel:body?.querySelector('.capability-overview-heading')?.innerText||'',
        expectedModelABStatus:window.BBAPlanPresentation.taskCapabilityPresentation(
          taskDetail?.events?.events||[],taskDetail?.report||{},
          (taskDetail?.report?.browser_candidate_receipts||[]).at(-1)||null)
          .find(card=>card.name==='Model A + B · 同任务回执')?.status||'',
        sourceInventoryTitle:body?.querySelector('.source-inventory-title strong')?.innerText||'',
        sourceInventoryButton:body?.querySelector('.source-inventory-heading button')?.innerText||'',
        sourceInventoryNote:body?.querySelector('.source-inventory-note')?.innerText||''
      }})()`);
      report.cards=ui.cards;report.primary_cards=ui.primaryCards;
      report.model_receipt_status=ui.modelABStatus;
      report.model_receipt_status_matches_contract=taskReportMode
        ?ui.modelABStatus===ui.expectedModelABStatus
        :ui.modelABStatus==='A 输入阻断 · B 已前向';
      report.model_a_blocked_visible=ui.modelABStatus==='A 输入阻断 · B 已前向';
      report.oracle_not_evaluated_visible=ui.verdict;report.grid_columns=ui.gridColumns;
      report.panel_scrollable=ui.scrollable;report.selected_tab=ui.selectedTab;
      report.supplemental_details_collapsed=ui.supplementalClosed;report.unsupported_legacy_claim=ui.unsupportedLegacyClaim;
      report.synthetic_fixture_notice_visible=!taskReportMode&&
        ui.syntheticFixtureLabel.includes('界面测试样例 · 合成回执')&&
        ui.syntheticFixtureLabel.includes('仅验证状态展示；不代表本机模型推理或漏洞结果');
      report.real_task_receipt_notice_visible=taskReportMode&&
        ui.syntheticFixtureLabel.includes('当前任务 · 真实回执')&&
        ui.syntheticFixtureLabel.includes('只读任务记录；forward 不代表准确率');
      report.source_inventory_is_separate=ui.sourceInventoryTitle==='本机组件源码登记'&&
        ui.text.includes('只读源码盘点 · 不代表运行、前向或检测准确率');
      report.source_inventory_refresh_available=ui.sourceInventoryButton==='读取源码清单';
      report.source_inventory_note=ui.sourceInventoryNote;
      report.source_inventory_no_target_actions=/不(?:会)?访问目标网站/.test(ui.sourceInventoryNote);
      report.no_model_forward_or_provider_call=true;report.no_probe_action=true;
      const sqlProfile=fixture.report?.active_probe_summaries?.[0]?.fixture_profile;
      const sqlCardName=sqlProfile==='active_probe_sql_get_v1'?'有界黑盒探测 · SQL GET':
        sqlProfile==='active_probe_sql_post_v1'?'有界黑盒探测 · SQL POST':'有界黑盒探测 · SQL';
      const sqlCard=await win.webContents.executeJavaScript(`(()=>{
        const card=[...document.querySelectorAll('#tool-body .capability-details .capability')]
          .find(node=>node.querySelector('.capability-heading strong')?.textContent===${JSON.stringify(sqlCardName)});
        return {text:card?.textContent||'',taskText:document.querySelector('#tool-body')?.innerText||''};
      })()`);
      report.sql_feedback_rounds_visible=sqlCard.text.includes('（2 轮）')&&
        sqlCard.text.includes('第 1 轮 夹具正向对照通过')&&sqlCard.text.includes('第 2 轮 未见夹具正向效果');
      report.sql_feedback_row_counts_visible=sqlCard.text.includes('参考 1 → 候选 2 → 重放 2；匹配阴性 0');
      report.sql_feedback_accuracy_remains_unassessed=sqlCard.text.includes('模型准确率未评估')&&
        ui.verdict&&sqlCard.taskText.includes('独立验证');
      let resizedPng=null,expandedPng=null;
      if(!domOnly&&!screenshotDisabled){
        await new Promise(resolve=>setTimeout(resolve,180));
        const png=capturedPng(await captureSmokeScreenshot(win));
        if(png){await fs.mkdir(evidenceDir,{recursive:true});await fs.writeFile(path.join(evidenceDir,'task-capabilities-window.png'),png);report.window_captured=true;}
      }
      const layoutMetrics=()=>win.webContents.executeJavaScript(`(()=>({
        chat:document.querySelector('.conversation')?.getBoundingClientRect().width||0,
        tools:document.querySelector('.tools')?.getBoundingClientRect().height||0,
        vertical:(()=>{const r=document.querySelector('#vertical-split')?.getBoundingClientRect();return r?{x:r.x+r.width/2,y:r.y+r.height/2}:null})(),
        horizontal:(()=>{const r=document.querySelector('#horizontal-split')?.getBoundingClientRect();return r?{x:r.x+r.width/2,y:r.y+r.height/2}:null})(),
        vertical_aria:(()=>{const e=document.querySelector('#vertical-split');return e?{role:e.getAttribute('role'),orientation:e.getAttribute('aria-orientation'),min:e.getAttribute('aria-valuemin'),max:e.getAttribute('aria-valuemax'),now:e.getAttribute('aria-valuenow'),text:e.getAttribute('aria-valuetext')}:null})(),
        horizontal_aria:(()=>{const e=document.querySelector('#horizontal-split');return e?{role:e.getAttribute('role'),orientation:e.getAttribute('aria-orientation'),min:e.getAttribute('aria-valuemin'),max:e.getAttribute('aria-valuemax'),now:e.getAttribute('aria-valuenow'),text:e.getAttribute('aria-valuetext')}:null})()
      }))()`);
      const beforeDrag=await layoutMetrics();
      if(!beforeDrag.vertical||!beforeDrag.horizontal)throw new Error('workbench_splitter_missing');
      win.webContents.sendInputEvent({type:'mouseDown',x:Math.round(beforeDrag.vertical.x),y:Math.round(beforeDrag.vertical.y),button:'left',clickCount:1});
      win.webContents.sendInputEvent({type:'mouseMove',x:Math.round(beforeDrag.vertical.x+60),y:Math.round(beforeDrag.vertical.y),button:'left'});
      win.webContents.sendInputEvent({type:'mouseUp',x:Math.round(beforeDrag.vertical.x+60),y:Math.round(beforeDrag.vertical.y),button:'left',clickCount:1});
      await new Promise(resolve=>setTimeout(resolve,80));
      const afterVertical=await layoutMetrics();
      win.webContents.sendInputEvent({type:'mouseDown',x:Math.round(afterVertical.horizontal.x),y:Math.round(afterVertical.horizontal.y),button:'left',clickCount:1});
      win.webContents.sendInputEvent({type:'mouseMove',x:Math.round(afterVertical.horizontal.x),y:Math.round(afterVertical.horizontal.y-45),button:'left'});
      win.webContents.sendInputEvent({type:'mouseUp',x:Math.round(afterVertical.horizontal.x),y:Math.round(afterVertical.horizontal.y-45),button:'left',clickCount:1});
      await new Promise(resolve=>setTimeout(resolve,80));
      const afterDrag=await layoutMetrics();
      report.splitter_drag={chat_width_before:beforeDrag.chat,chat_width_after:afterVertical.chat,
        tools_height_before:beforeDrag.tools,tools_height_after:afterDrag.tools,
        vertical_drag_worked:afterVertical.chat>=beforeDrag.chat+30,
        horizontal_drag_worked:afterDrag.tools>=beforeDrag.tools+20};
      const keyboardBefore=await layoutMetrics();
      await win.webContents.executeJavaScript("document.querySelector('#vertical-split')?.focus()");
      win.webContents.sendInputEvent({type:'keyDown',keyCode:'RIGHT'});
      win.webContents.sendInputEvent({type:'keyUp',keyCode:'RIGHT'});
      await new Promise(resolve=>setTimeout(resolve,60));
      const verticalKeyboardAfter=await layoutMetrics();
      const verticalFocus=await win.webContents.executeJavaScript(`(()=>{const e=document.querySelector('#vertical-split'),s=getComputedStyle(e);return {focused:document.activeElement===e,indicator:s.outlineStyle!=='none'&&parseFloat(s.outlineWidth)>0}})()`);
      await win.webContents.executeJavaScript("document.querySelector('#horizontal-split')?.focus()");
      win.webContents.sendInputEvent({type:'keyDown',keyCode:'UP'});
      win.webContents.sendInputEvent({type:'keyUp',keyCode:'UP'});
      await new Promise(resolve=>setTimeout(resolve,60));
      const afterKeyboard=await layoutMetrics();
      const horizontalFocus=await win.webContents.executeJavaScript(`(()=>{const e=document.querySelector('#horizontal-split'),s=getComputedStyle(e);return {focused:document.activeElement===e,indicator:s.outlineStyle!=='none'&&parseFloat(s.outlineWidth)>0}})()`);
      let nativeKeyboardFocus=null;
      if(requireNativeKeyboardFocus){
        // Programmatic focus followed by an arrow key does not establish the
        // user's keyboard modality for :focus-visible. Exercise the actual
        // tab path in a shown, isolated workbench and inspect the rendered CSS
        // state without capturing a screenshot or invoking any task tool.
        win.show();win.focus();win.webContents.focus();
        await new Promise(resolve=>setTimeout(resolve,80));
        await win.webContents.executeJavaScript('document.activeElement?.blur()');
        const sequence=[];let vertical=null,horizontal=null;
        for(let step=0;step<120&&(!vertical||!horizontal);step++){
          win.webContents.sendInputEvent({type:'keyDown',keyCode:'TAB'});
          win.webContents.sendInputEvent({type:'keyUp',keyCode:'TAB'});
          await new Promise(resolve=>setTimeout(resolve,12));
          const state=await win.webContents.executeJavaScript(`(()=>{
            const e=document.activeElement,s=e?getComputedStyle(e):null;
            return {id:e?.id||'',tag:e?.tagName||'',focusVisible:!!e?.matches(':focus-visible'),
              outlineStyle:s?.outlineStyle||'none',outlineWidth:s?.outlineWidth||'0px',
              indicator:!!e?.matches(':focus-visible')&&s?.outlineStyle!=='none'&&parseFloat(s?.outlineWidth||'0')>=2};
          })()`);
          if(state?.id==='vertical-split'&&!vertical)vertical={...state,step:step+1};
          if(state?.id==='horizontal-split'&&!horizontal)horizontal={...state,step:step+1};
          sequence.push(state?.id||state?.tag||'unknown');
        }
        nativeKeyboardFocus={vertical,horizontal,tab_steps:sequence.length,focus_path:sequence};
        report.native_keyboard_focus_test={enabled:true,status:vertical?.indicator&&horizontal?.indicator?'passed':'failed',
          vertical_focus_visible:vertical?.indicator===true,horizontal_focus_visible:horizontal?.indicator===true,
          vertical_tab_step:vertical?.step||null,horizontal_tab_step:horizontal?.step||null,tab_steps:sequence.length};
        if(report.native_keyboard_focus_test.status!=='passed')
          throw new Error('splitter_native_keyboard_focus_indicator_missing');
      }
      const keyboard={
        vBefore:keyboardBefore.chat,vAfter:verticalKeyboardAfter.chat,
        vNow:verticalKeyboardAfter.vertical_aria?.now,vText:verticalKeyboardAfter.vertical_aria?.text,
        vFocused:verticalFocus?.focused,vIndicator:requireNativeKeyboardFocus?nativeKeyboardFocus?.vertical?.indicator:verticalFocus?.indicator,
        hBefore:verticalKeyboardAfter.tools,hAfter:afterKeyboard.tools,
        hNow:afterKeyboard.horizontal_aria?.now,hText:afterKeyboard.horizontal_aria?.text,
        hFocused:horizontalFocus?.focused,hIndicator:requireNativeKeyboardFocus?nativeKeyboardFocus?.horizontal?.indicator:horizontalFocus?.indicator,
        verticalOrientation:afterKeyboard.vertical_aria?.orientation,
        horizontalOrientation:afterKeyboard.horizontal_aria?.orientation,
        verticalRole:afterKeyboard.vertical_aria?.role,horizontalRole:afterKeyboard.horizontal_aria?.role,
        verticalLabel:await win.webContents.executeJavaScript("document.querySelector('#vertical-split')?.getAttribute('aria-label')"),
        horizontalLabel:await win.webContents.executeJavaScript("document.querySelector('#horizontal-split')?.getAttribute('aria-label')"),
        verticalMin:afterKeyboard.vertical_aria?.min,verticalMax:afterKeyboard.vertical_aria?.max,
        horizontalMin:afterKeyboard.horizontal_aria?.min,horizontalMax:afterKeyboard.horizontal_aria?.max
      };
      report.splitter_accessibility={
        vertical_role_and_orientation:keyboard?.verticalRole==='separator'&&keyboard?.verticalOrientation==='vertical',
        horizontal_role_and_orientation:keyboard?.horizontalRole==='separator'&&keyboard?.horizontalOrientation==='horizontal',
        accessible_names_present:Boolean(keyboard?.verticalLabel&&keyboard?.horizontalLabel),
        both_splitters_keyboard_focusable:keyboard?.vFocused===true&&keyboard?.hFocused===true,
        keyboard_focus_indicator_visible:keyboard?.vIndicator===true&&keyboard?.hIndicator===true,
        vertical_keyboard_resize_worked:keyboard?.vAfter>=keyboard?.vBefore+15,
        horizontal_keyboard_resize_worked:keyboard?.hAfter>=keyboard?.hBefore+15,
        aria_ranges_valid:Number(keyboard?.verticalMin)<=Number(keyboard?.verticalMax)&&Number(keyboard?.horizontalMin)<=Number(keyboard?.horizontalMax),
        aria_values_match_layout:Number(afterKeyboard.vertical_aria?.now)===Math.round(afterKeyboard.chat)&&
          Number(afterKeyboard.horizontal_aria?.now)===Math.round(afterKeyboard.tools),
        aria_value_text_present:Boolean(keyboard?.vText&&keyboard?.hText)
      };
      report.keyboard_focus_indicator_not_assessed_dom_only=domOnly&&!requireNativeKeyboardFocus;
      if(!domOnly&&!screenshotDisabled){
        resizedPng=capturedPng(await captureSmokeScreenshot(win));
        if(resizedPng)await fs.writeFile(path.join(evidenceDir,'task-capabilities-resized-window.png'),resizedPng);
      }
      await win.webContents.executeJavaScript("(()=>{const d=document.querySelector('#tool-body .capability-details');if(d){d.open=true;d.scrollIntoView({block:'start'});}})()");
      report.supplemental_details_expandable=await win.webContents.executeJavaScript("document.querySelector('#tool-body .capability-details')?.open===true");
      report.expanded_cards=await win.webContents.executeJavaScript("document.querySelectorAll('#tool-body .capability-details .capability').length");
      await new Promise(resolve=>setTimeout(resolve,100));
      if(!domOnly&&!screenshotDisabled){
        expandedPng=capturedPng(await captureSmokeScreenshot(win));
        if(expandedPng)await fs.writeFile(path.join(evidenceDir,'task-capabilities-expanded-window.png'),expandedPng);
      }
      report.automation_dialog_resolution_rendered=!smokeDialogAutomationUiDom;
      if(smokeDialogAutomationUiDom){
        await win.webContents.executeJavaScript("switchTab('automation',{refreshTasks:false})");
        const beforeDialogEvent=await win.webContents.executeJavaScript(`(()=>({selectedTab:
          document.querySelector('[data-tab].selected')?.dataset.tab||null,
          persistedCards:document.querySelectorAll('#tool-body .persisted-tool-card').length}))()`);
        emit('browser-dialog',{dialog_id:'DO_NOT_RENDER_NOTICE_ID',dialog_type:'alert',frame_relation:'main_frame',
          message_length_bucket:'short',disposition:'left_open_for_user',task_id:null,
          persistence_state:'local_only',gate_reason:'task_mismatch',message:'DO_NOT_RENDER_NOTICE_BODY'});
        const browserDialogNotice=await win.webContents.executeJavaScript(`(()=>({
          visible:!document.querySelector('#browser-dialog-notice')?.hidden,
          text:document.querySelector('#browser-dialog-notice-text')?.textContent||''}))()`);
        const dialogResolutionEvent={sequence:9,task_id:task.id,type:'browser_dialog_resolution',
          payload:{dialog_id:'DO_NOT_RENDER_DIALOG_ID',source:'desktop_active_task_chromium_cdp',
            disposition:'dismissed',message:'DO_NOT_RENDER_DIALOG_BODY'}};
        const unrelatedTaskId='ffffffff-ffff-4fff-8fff-ffffffffffff';
        emit('task-server-event',{taskId:unrelatedTaskId,row:{...dialogResolutionEvent,
          sequence:8,task_id:unrelatedTaskId,payload:{...dialogResolutionEvent.payload,
            dialog_id:'CROSS_TASK_PRIVATE_ID',message:'CROSS_TASK_PRIVATE_BODY'}}});
        await new Promise(resolve=>setTimeout(resolve,80));
        const afterUnrelatedEvent=await win.webContents.executeJavaScript(`(()=>({
          text:document.querySelector('#tool-body')?.innerText||'',
          cardCount:document.querySelectorAll('#tool-body .persisted-tool-card').length}))()`);
        emit('task-server-event',{taskId:task.id,row:dialogResolutionEvent});
        let automationDialog={text:'',cards:[],selectedTab:null};
        for(let attempt=0;attempt<50;attempt++){
          automationDialog=await win.webContents.executeJavaScript(`(()=>{
            const body=document.querySelector('#tool-body');
            const cards=[...(body?.querySelectorAll('.persisted-tool-card')||[])];
            return {text:body?.innerText||'',cards:cards.map(card=>card.innerText),selectedTab:
              document.querySelector('[data-tab].selected')?.dataset.tab||null};
          })()`);
          if(automationDialog.cards.length===1)break;
          await new Promise(resolve=>setTimeout(resolve,20));
        }
        report.automation_dialog_initial_card_count=beforeDialogEvent.persistedCards;
        report.automation_dialog_event_path='workbench_ipc_task_server_event';
        report.automation_dialog_unrelated_task_event_ignored=
          afterUnrelatedEvent.cardCount===0&&!afterUnrelatedEvent.text.includes('CROSS_TASK_PRIVATE');
        report.browser_dialog_gate_reason_notice_rendered=browserDialogNotice.visible&&
          browserDialogNotice.text.includes('调查与 Chromium 会话不匹配')&&
          browserDialogNotice.text.includes('未能安全关联到当前任务')&&
          browserDialogNotice.text.includes('未自动关闭')&&browserDialogNotice.text.includes('不是漏洞确认');
        report.browser_dialog_gate_reason_private_fields_rendered=browserDialogNotice.text.includes('DO_NOT_RENDER');
        report.automation_dialog_resolution_rendered=beforeDialogEvent.selectedTab==='automation'&&
          beforeDialogEvent.persistedCards===0&&report.automation_dialog_unrelated_task_event_ignored&&
          report.browser_dialog_gate_reason_notice_rendered&&!report.browser_dialog_gate_reason_private_fields_rendered&&
          automationDialog.selectedTab==='automation'&&
          automationDialog.cards.length===1&&automationDialog.cards[0].includes('自动关闭')&&
          automationDialog.cards[0].includes('不是漏洞确认')&&
          automationDialog.cards[0].includes('持久任务事件 #9')&&
          !automationDialog.text.includes('DO_NOT_RENDER');
        report.automation_dialog_resolution_card_count=automationDialog.cards.length;
        report.automation_dialog_resolution_text=automationDialog.cards[0]||'';
        report.automation_dialog_resolution_private_fields_rendered=automationDialog.text.includes('DO_NOT_RENDER');
        if(!report.automation_dialog_resolution_rendered)
          throw new Error('browser_dialog_resolution_automation_card_not_rendered');
      }
      const accessibilityChecks=Object.entries(report.splitter_accessibility||{})
        .filter(([key])=>!(domOnly&&!requireNativeKeyboardFocus&&key==='keyboard_focus_indicator_visible'))
        .every(([,value])=>value===true);
      report.status=ui.cards===10&&ui.primaryCards===4&&report.model_receipt_status_matches_contract&&report.oracle_not_evaluated_visible&&
        ui.scrollable&&ui.selectedTab==='models'&&ui.supplementalClosed&&report.supplemental_details_expandable&&
        report.expanded_cards===6&&!ui.unsupportedLegacyClaim&&report.task_api_status_verified&&
        report.task_api_scope_status_verified&&report.scope_warning_matches_status&&
         (taskReportMode?report.real_task_receipt_notice_visible:report.synthetic_fixture_notice_visible)&&
        report.source_inventory_is_separate&&report.source_inventory_refresh_available&&
         report.source_inventory_no_target_actions&&report.sql_feedback_rounds_visible&&
         report.sql_feedback_row_counts_visible&&report.sql_feedback_accuracy_remains_unassessed&&
          (!taskReportMode||report.persisted_task_detail_loaded_from_api===true)&&
         report.splitter_drag?.vertical_drag_worked===true&&
        report.splitter_drag?.horizontal_drag_worked===true&&
         report.automation_dialog_resolution_rendered===true&&
         accessibilityChecks&&
          (domOnly?!report.window_captured&&report.screenshot_api_calls===0:
            screenshotDisabled?!report.window_captured&&report.screenshot_api_calls===0:
            report.window_captured&&Boolean(resizedPng)&&Boolean(expandedPng))?'passed':'failed';
    }catch(error){report.status='failed';report.failure_class=String(error?.message||'capability_ui_smoke_failed').slice(0,120);}
    finally{
      await fs.mkdir(evidenceDir,{recursive:true}).catch(()=>{});
      await fs.writeFile(path.join(evidenceDir,'task-capability-ui.json'),JSON.stringify(report,null,2),'utf8').catch(()=>{});
      win.close();app.exit(report.status==='passed'?0:1);
    }
  } else if(smokeTaskApiOffline){
    const report={status:'running',mode:'task_api_offline_ui',task_api_origin:taskClient.base,
      probe_actions:0,model_forwards:0,deepseek_calls:0,task_api_health:null,
      raw_network_diagnostic_leaked:false,window_captured:false,header_status_verified:false,
      screenshots_disabled:screenshotDisabled,screenshot_capture_api_calls:0,png_artifacts:0};
    try{
      const liveHealthCheck=process.env.BBA_SMOKE_OFFLINE_BACKEND==='0';
      if(!smoke||!['0','1'].includes(process.env.BBA_SMOKE_OFFLINE_BACKEND))
        throw new Error('offline_smoke_contract_invalid');
      report.task_api_health=(await taskClient.health(1500)).status;
      if(!screenshotDisabled){win.show();win.focus();}
      await win.webContents.executeJavaScript("switchTab('tasks')");
      let ui={};
      for(let i=0;i<80;i++){
        ui=await win.webContents.executeJavaScript("(()=>{const n=document.querySelector('#bridge-state');return {loading:taskLoading,error:taskError,text:document.querySelector('#tool-body')?.innerText||'',status:{bridge:n?.dataset.bridgeStatus||'unknown',task_api:n?.dataset.taskApiStatus||'unknown',label:n?.textContent||''}}})()");
        if(!ui.loading&&ui.error&&(!liveHealthCheck||ui.status?.task_api==='offline'))break;
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      report.visible_error=String(ui.error||'');
      report.header_task_api_status=ui.status?.task_api||'unknown';
      report.header_status_text=ui.status?.label||'';
      report.header_status_verified=liveHealthCheck&&report.header_task_api_status==='offline'&&
        report.header_status_text.includes('任务 API 未连接');
      report.user_guidance_visible=String(ui.text||'').includes('请启动配置的本机任务服务')&&
        String(ui.text||'').includes('不会自动切换到临时数据库');
      report.raw_network_diagnostic_leaked=/fetch failed|ECONNREFUSED|AbortError/i.test(report.visible_error);
      await new Promise(resolve=>setTimeout(resolve,180));
      const png=screenshotDisabled?null:capturedPng(await captureSmokeScreenshot(win));
      if(png){await fs.writeFile(path.join(evidenceDir,'task-api-offline-window.png'),png);report.window_captured=true;}
      report.screenshot_capture_api_calls=screenshotCaptureApiCalls;
      report.png_artifacts=report.window_captured?1:0;
      report.status=report.task_api_health==='offline'&&report.visible_error.includes('无法连接')&&
        report.user_guidance_visible&&!report.raw_network_diagnostic_leaked&&
        (screenshotDisabled||report.window_captured)&&
        (!liveHealthCheck||report.header_status_verified)?'passed':'failed';
    }catch(error){report.status='failed';report.failure_class=String(error?.message||'task_api_offline_smoke_failed').slice(0,120);}
    finally{
      await fs.mkdir(evidenceDir,{recursive:true}).catch(()=>{});
      await fs.writeFile(path.join(evidenceDir,'task-api-offline-ui.json'),JSON.stringify(report,null,2),'utf8').catch(()=>{});
      win.close();app.exit(report.status==='passed'?0:1);
    }
  } else if(smokeSessionSetup){
    const report={status:'running',mode:'task_browser_session_setup',probe_actions:0,
      model_forwards:0,deepseek_calls:0,raw_page_url_persisted:false};
    try{
      if(!safeStorage.isEncryptionAvailable())throw new Error('safe_storage_unavailable');
      const task=await taskClient.get(String(process.env.BBA_SESSION_TASK_ID||''));
      const marker=String(process.env.BBA_SESSION_COOKIE_MARKER||'');
      if(!/^[a-z0-9-]{1,40}$/.test(marker)||task.status!=='created')throw new Error('session_setup_contract_invalid');
      const origin=supportedTaskOrigin(task);
      const finalURL=targetURL(String(process.env.BBA_SESSION_FINAL_URL||''));
      if(finalURL.origin!==origin||finalURL.pathname!=='/read')throw new Error('session_setup_url_scope_invalid');
      await bindTask(task);
      await view.webContents.loadURL(origin+'/read');
      const beforeText=await view.webContents.executeJavaScript('document.body.innerText');
      const initialCookieEmpty=!String(beforeText).includes('sid=');
      await view.webContents.loadURL(`${origin}/set?marker=${encodeURIComponent(marker)}`);
      await view.webContents.loadURL(finalURL.href);
      const cookieReadback=await view.webContents.executeJavaScript('document.body.innerText');
      const cookieSet=String(cookieReadback).includes(`sid=${marker}`);
      await rememberBrowserPage(task,finalURL.href);
      const flushed=await flushAllBrowserEvidence();
      await targetSession.cookies.flushStore();
      targetSession.flushStorageData();
      const saved=await browserSessionStore.load(task.id,origin);
      const ciphertext=await fs.readFile(browserSessionStore.file(task.id),'utf8');
      const urlEncrypted=!ciphertext.includes(finalURL.href)&&!ciphertext.includes(marker);
      report.status=initialCookieEmpty&&cookieSet&&saved.state==='available'&&saved.url===finalURL.href&&urlEncrypted
        ?'passed':'failed';
      Object.assign(report,{task_id:task.id,initial_cookie_empty:initialCookieEmpty,
        assigned_cookie_present:cookieSet,encrypted_page_location_saved:saved.state==='available'&&urlEncrypted,
        task_observations_persisted:flushed.saved>0,profile_partition:browserTaskId===task.id});
      const evidenceDir=path.resolve(process.env.BBA_SMOKE_EVIDENCE_DIR||path.join(__dirname,'evidence'));
      await fs.mkdir(evidenceDir,{recursive:true});
    }catch(error){report.status='failed';report.failure_class=String(error?.message||'session_setup_failed').slice(0,120);}
    finally{
      const evidenceDir=path.resolve(process.env.BBA_SMOKE_EVIDENCE_DIR||path.join(__dirname,'evidence'));
      await fs.mkdir(evidenceDir,{recursive:true}).catch(()=>{});
      report.screenshots_disabled=screenshotDisabled;
      report.screenshot_capture_api_calls=screenshotCaptureApiCalls;
      await fs.writeFile(path.join(evidenceDir,'browser-session-setup.json'),JSON.stringify(report,null,2),'utf8').catch(()=>{});
      win.close();app.exit(report.status==='passed'?0:1);
    }
  } else if(smokeSessionRestore){
    const report={status:'running',mode:'task_browser_session_restore',probe_actions:0,
      model_forwards:0,deepseek_calls:0,unexpected_action_replay:false};
    try{
      const taskId=String(process.env.BBA_SESSION_TASK_ID||'');
      const expectedMarker=String(process.env.BBA_SESSION_EXPECT_COOKIE_MARKER||'');
      const expectedURL=targetURL(String(process.env.BBA_SESSION_EXPECT_URL||''));
      if(!/^[a-z0-9-]{1,40}$/.test(expectedMarker))throw new Error('session_restore_contract_invalid');
      const restored=await restoreLastTask();
      if(!restored||restored.task.id!==taskId||restored.task.status!=='created')throw new Error('restored_task_mismatch');
      let restoreButtonReady=false;
      for(let i=0;i<80;i++){
        restoreButtonReady=await win.webContents.executeJavaScript("[...document.querySelectorAll('#tool-body button')].some(button=>button.textContent.trim()==='恢复隔离 Chromium 会话')");
        if(restoreButtonReady)break;
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      if(!restoreButtonReady)throw new Error('browser_restore_button_not_rendered');
      await win.webContents.executeJavaScript("[...document.querySelectorAll('#tool-body button')].find(button=>button.textContent.trim()==='恢复隔离 Chromium 会话').click()");
      let restoredURL=false,bodyText='';
      for(let i=0;i<120;i++){
        if(view?.webContents&&!view.webContents.isDestroyed()){
          try{
            restoredURL=view.webContents.getURL()===expectedURL.href;
            if(restoredURL&&!view.webContents.isLoadingMainFrame())
              bodyText=await view.webContents.executeJavaScript('document.body.innerText');
            if(restoredURL&&String(bodyText).includes(`sid=${expectedMarker}`))break;
          }catch{}
        }
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      const expectedCookiePresent=String(bodyText).includes(`sid=${expectedMarker}`);
      const foreignCookieAbsent=!String(bodyText).includes('task-two');
      const restoredProfile=browserTaskId===taskId&&activeTask?.id===taskId;
      report.status=restoredURL&&expectedCookiePresent&&foreignCookieAbsent&&restoredProfile
        ?'passed':'failed';
      Object.assign(report,{task_id:taskId,task_record_restored:true,browser_bound:restoredProfile,
        encrypted_page_reopened:restoredURL,expected_task_cookie_present:expectedCookiePresent,
        other_task_cookie_absent:foreignCookieAbsent,restore_button_clicked:true});
      await flushAllBrowserEvidence();
      for(let i=0;i<50;i++){
        if(await win.webContents.executeJavaScript('!taskLoading&&observationPending===0'))break;
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      await new Promise(resolve=>setTimeout(resolve,200));
      const evidenceDir=path.resolve(process.env.BBA_SMOKE_EVIDENCE_DIR||path.join(__dirname,'evidence'));
      await fs.mkdir(evidenceDir,{recursive:true});
      try{
        if(screenshotDisabled)report.workbench_captured=false;
        else{const png=capturedPng(await captureSmokeScreenshot(win));if(png){await fs.writeFile(path.join(evidenceDir,'browser-session-workbench.png'),png);report.workbench_captured=true;}else report.workbench_captured=false;}
      }
      catch{report.workbench_captured=false;}
      try{
        const sources=screenshotDisabled?[]:await getDesktopCaptureSources({types:['window'],thumbnailSize:{width:1920,height:1200}});
        const own=sources.find(source=>source.name==='BlackboxAnalyze');
        if(own){const png=capturedPng(own.thumbnail);if(png){await fs.writeFile(path.join(evidenceDir,'browser-session-desktop-window.png'),png);report.desktop_window_captured=true;}else report.desktop_window_captured=false;}
      }catch{report.desktop_window_captured=false;}
      if(process.env.BBA_SESSION_CLEAR_OTHER_TASK_ID){
        const otherId=taskClient.id(process.env.BBA_SESSION_CLEAR_OTHER_TASK_ID).slice(1);
        const cleared=await win.webContents.executeJavaScript(`window.workbench.call('task-browser-clear',${JSON.stringify(otherId)})`);
        const otherCookies=await session.fromPartition(taskPartition(otherId)).cookies.get({url:expectedURL.origin});
        const otherPage=await browserSessionStore.load(otherId,expectedURL.origin);
        const activeCookie=(await targetSession.cookies.get({url:expectedURL.origin})).some(row=>row.name==='sid'&&row.value===expectedMarker);
        report.other_task_cleared_without_affecting_active=cleared.cleared===true&&!otherCookies.some(row=>row.name==='sid')&&otherPage.state==='missing'&&activeCookie;
        if(!report.other_task_cleared_without_affecting_active)report.status='failed';
      }
      report.session_recovery_notice_visible=await win.webContents.executeJavaScript(
        "document.querySelector('#tool-body')?.innerText.includes('登录状态仍受目标站点会话有效期影响')===true").catch(()=>false);
      if(!report.session_recovery_notice_visible)report.status='failed';
      if(process.env.BBA_SESSION_UI_DISPLAY_CHECK==='1'){
        await win.webContents.executeJavaScript(`message('user','界面展示验证：左侧正常对话，右侧网站，下方工具状态。');message('assistant','会话已经恢复。工具执行状态会显示在下方自动化面板。此处仅验证布局，没有调用 LLM 或执行检测。','界面测试');toolMessage('界面测试 · 工具状态展示','这是一张明确标注的显示测试卡，没有 provider、模型或漏洞回执。','completed')`);
        await new Promise(resolve=>setTimeout(resolve,250));
        report.automation_display_fixture=await win.webContents.executeJavaScript(`({chatToolCards:document.querySelectorAll('#chat .tool-card').length,chatUserMessages:document.querySelectorAll('#chat .message.user').length,chatAssistantMessages:document.querySelectorAll('#chat .message.assistant').length,bottomToolCards:document.querySelectorAll('#tool-body .tool-card.completed').length,activeTab:tab})`);
        const display=report.automation_display_fixture;
        if(display.chatToolCards!==0||display.chatUserMessages!==1||display.chatAssistantMessages!==1||display.bottomToolCards!==1||display.activeTab!=='automation')report.status='failed';
        try{
          const sources=screenshotDisabled?[]:await getDesktopCaptureSources({types:['window'],thumbnailSize:{width:1920,height:1200}});
          const own=sources.find(source=>source.id===win.getMediaSourceId());
          if(own){await fs.writeFile(path.join(evidenceDir,'normal-chat-bottom-automation-window.png'),own.thumbnail.toPNG());report.automation_display_captured=true;}
        }catch{report.automation_display_captured=false;}
      }
      const events=await taskClient.events(taskId,Math.max(0,restored.task.revision-100));
      report.task_event_types=(events.events||[]).map(row=>row.type);
      report.unexpected_action_replay=report.task_event_types.some(type=>/action_(proposed|executed)|probe_sent/.test(type));
      if(report.unexpected_action_replay)report.status='failed';
      report.screenshots_disabled=screenshotDisabled;
      report.screenshot_capture_api_calls=screenshotCaptureApiCalls;
    }catch(error){report.status='failed';report.failure_class=String(error?.message||'session_restore_failed').slice(0,120);}
    finally{
      const evidenceDir=path.resolve(process.env.BBA_SMOKE_EVIDENCE_DIR||path.join(__dirname,'evidence'));
      await fs.mkdir(evidenceDir,{recursive:true}).catch(()=>{});
      await fs.writeFile(path.join(evidenceDir,'browser-session-restore.json'),JSON.stringify(report,null,2),'utf8').catch(()=>{});
      win.close();app.exit(report.status==='passed'?0:1);
    }
  } else if(smokeRestore){
    const restoreEvidenceDir=path.resolve(process.env.BBA_SMOKE_EVIDENCE_DIR||path.join(__dirname,'evidence'));
    let restoreStage='starting';
    const restoreMark=stage=>{restoreStage=stage;traceSmokeStartup('restore_smoke_'+stage);};
    const restoreBounded=(promise,reason,timeoutMs=5000)=>{
      let timer;
      return Promise.race([promise,new Promise((_,reject)=>{
        timer=setTimeout(()=>reject(new Error(reason)),timeoutMs);
      })]).finally(()=>clearTimeout(timer));
    };
    const restoreEval=(source,timeoutMs=5000)=>restoreBounded(
      win.webContents.executeJavaScript(source),'restore_renderer_timeout',timeoutMs);
    try{
      const expectInterruptedRecovery=process.env.BBA_RESTORE_EXPECT_INTERRUPTED_RECOVERY==='1';
      const expectExpiredActionRecovery=process.env.BBA_RESTORE_EXPECT_EXPIRED_ACTION_RECOVERY==='1';
      if(expectExpiredActionRecovery&&!expectInterruptedRecovery)
        throw new Error('expired_action_recovery_requires_interrupted_recovery');
      restoreMark('loading_task');
      let restored=await restoreLastTask();
      restoreMark('task_loaded');
      let interruptedRecovery={tested:expectInterruptedRecovery,passed:!expectInterruptedRecovery,
        status_before:restored?.task?.status||null,status_after:null,action_dispatch_events:0};
      if(expectInterruptedRecovery){
        if(!restored||!isInterruptedTask(restored.task.status))throw new Error('interrupted_task_expected');
        const deadline=Date.now()+15000;let current=null;
        while(Date.now()<deadline){
          current=await taskClient.get(restored.task.id);
          if(!isInterruptedTask(current.status))break;
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        if(!current||isInterruptedTask(current.status))throw new Error('interrupted_task_recovery_timeout');
        restored=await loadTaskDetail(current);
        const actionEvents=restored.events.events.filter(row=>row.type==='action_dispatched');
        const actionList=await taskClient.request('GET',taskClient.id(restored.task.id)+'/actions');
        const reconciliationEvent=[...restored.events.events].reverse().find(row=>
          row.type==='task_reconciled_after_interruption')||null;
        const reconciledActions=reconciliationEvent?.payload?.actions||[];
        const expectedDispatchEvents=expectExpiredActionRecovery?1:0;
        const actionStatePass=expectExpiredActionRecovery
          ?actionList.actions?.length===1&&actionList.actions[0].status==='unknown_outcome'&&
            reconciledActions.length===1&&reconciledActions[0].status==='unknown_outcome'&&
            reconciledActions[0].automatic_redispatch===false
          :actionList.actions?.length===0&&reconciledActions.length===0;
        const noRedispatch=!!reconciliationEvent&&actionEvents.length===expectedDispatchEvents&&
          actionEvents.every(row=>row.sequence<reconciliationEvent.sequence)&&
          reconciliationEvent.payload?.automatic_redispatch===false;
        interruptedRecovery={tested:true,passed:['partial','failed'].includes(current.status)&&
          actionStatePass&&noRedispatch,
          status_before:interruptedRecovery.status_before,status_after:current.status,
          action_dispatch_events:actionEvents.length,action_statuses:(actionList.actions||[]).map(row=>row.status),
          recovery_event_sequence:reconciliationEvent?.sequence||null,
          automatic_redispatch:!noRedispatch};
        if(!interruptedRecovery.passed)throw new Error('interrupted_task_recovery_contract_failed');
      }
      restoreMark('reconciliation_checked');
      const expectCapacityFailure=process.env.BBA_RESTORE_EXPECT_CANDIDATE_CAPACITY_FAILURE==='1';
      for(let i=0;i<50;i++){
        if(await restoreEval(`taskDetail?.task?.id===${JSON.stringify(restored?.task?.id)}&&taskDetail?.task?.status===${JSON.stringify(restored?.task?.status)}&&(['connected','finished'].includes(taskStream.state))&&!taskLoading&&(!${expectCapacityFailure}||(!!document.querySelector('#tool-body .task-overview')&&[...document.querySelectorAll('#tool-body .task-timeline > div')].some(node=>node.innerText.includes('当前网页源码超过此模型已支持的输入容量'))))`))break;
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      restoreMark('reading_ui');
      const uiState=await restoreEval("(()=>{const panel=document.querySelector('#tool-body'),banner=document.querySelector('#tool-body .task-candidate-failure'),recovery=document.querySelector('#tool-body .task-recovery-summary'),r=banner?.getBoundingClientRect(),p=panel?.getBoundingClientRect();return{taskId:taskDetail?.task?.id||null,status:taskDetail?.task?.status||null,streamState:taskStream.state,revision:taskDetail?.task?.revision||0,events:taskDetail?.events?.events?.length||0,browserBound:!!activeTask,verdict:taskDetail?.report?.verdict?.status||null,selectedTab:document.querySelector('[data-tab].selected')?.dataset.tab||null,taskDetailVisible:!!document.querySelector('#tool-body .task-overview'),recoverySummaryVisible:!!recovery,recoverySummaryText:recovery?.innerText||'',candidateCapacityFailureVisible:panel?.innerText.includes('当前网页源码超过此模型已支持的输入容量')||false,candidateFailureBannerVisible:!!banner,candidateFailureBannerInViewport:!!r&&!!p&&r.bottom>p.top&&r.top<p.bottom,candidateFailureBannerFullyVisible:!!r&&!!p&&r.top>=p.top&&r.bottom<=p.bottom,taskDetailHasListToolbar:[...document.querySelectorAll('#tool-body > .task-toolbar button')].some(button=>button.innerText==='刷新'),toolBodyScrollTop:panel?.scrollTop||0,toolBodyScrollHeight:panel?.scrollHeight||0,toolBodyClientHeight:panel?.clientHeight||0}})()");
      const restoredDeepSeekReceipts=await restoreEval("(()=>{const r=taskDetail?.report||{},chats=Array.isArray(r.deepseek_chat_receipts)?r.deepseek_chat_receipts:[];return{chat_count:chats.length,chat_model:chats[0]?.model||null,chat_response_sha256:chats[0]?.response_sha256||null,plan_receipt_count:r.deepseek_agent_plan_receipts?.length||0,plan_failure_count:r.deepseek_agent_plan_failures?.length||0,tool_receipt_count:r.deepseek_agent_tool_receipts?.length||0}})()");
      const expectTaskChatReceipt=process.env.BBA_RESTORE_EXPECT_TASK_CHAT_RECEIPT==='1';
      const taskChatReceiptRecoveryPass=!expectTaskChatReceipt||(restoredDeepSeekReceipts.chat_count===1&&
        restoredDeepSeekReceipts.chat_model==='DeepSeek-V4-Flash-0731'&&/^[a-f0-9]{64}$/.test(restoredDeepSeekReceipts.chat_response_sha256||'')&&
        restoredDeepSeekReceipts.plan_failure_count===1);
      const expectedStreamState=expectInterruptedRecovery?['connected','finished'].includes(uiState.streamState):uiState.streamState==='connected';
      const recoverySummaryPass=!expectInterruptedRecovery||(uiState.recoverySummaryVisible&&
        (expectExpiredActionRecovery?uiState.recoverySummaryText.includes('结果未知')&&uiState.recoverySummaryText.includes('未自动重发'):
          uiState.recoverySummaryText.includes('漏洞结论：未评估')));
      const basePassed=!!restored&&uiState.taskId===restored.task.id&&uiState.status===restored.task.status&&uiState.revision===restored.task.revision&&uiState.events>0&&!uiState.browserBound&&uiState.verdict==='not_evaluated'&&expectedStreamState&&recoverySummaryPass&&(!expectCapacityFailure||(uiState.taskDetailVisible&&uiState.candidateFailureBannerVisible&&uiState.candidateFailureBannerInViewport&&!uiState.taskDetailHasListToolbar))&&taskChatReceiptRecoveryPass&&interruptedRecovery.passed;
      await fs.mkdir(evidenceDir,{recursive:true});
      await new Promise(resolve=>setTimeout(resolve,500));
      let desktopWindowCaptured=false,workbenchCaptured=false,captureError=null;
      restoreMark('capture');
      try{if(!screenshotDisabled){await restoreEval('new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))');await fs.writeFile(path.join(evidenceDir,'restore-workbench.png'),(await restoreBounded(captureSmokeScreenshot(win),'restore_capture_timeout')).toPNG());workbenchCaptured=true;}}
      catch(error){captureError=String(error.code||error.message||error).slice(0,160);}
      try{
        const sources=screenshotDisabled?[]:await restoreBounded(getDesktopCaptureSources({types:['window'],thumbnailSize:{width:1920,height:1200}}),'restore_capture_timeout');
        const own=sources.find(source=>source.name==='BlackboxAnalyze');
        if(own){await fs.writeFile(path.join(evidenceDir,'desktop-restore-window.png'),own.thumbnail.toPNG());desktopWindowCaptured=true;}
      }catch(error){captureError=captureError||String(error.code||error.message||error).slice(0,160);}
      let restoredListVisible=false;
      if(expectCapacityFailure){
        await restoreEval("[...document.querySelectorAll('#tool-body .task-toolbar button')].find(button=>button.innerText.includes('返回任务列表'))?.click()");
        for(let i=0;i<50;i++){
          if(await restoreEval(`!taskDetail&&!taskLoading&&document.querySelector('#tool-body tr[data-id]')?.dataset.id===${JSON.stringify(restored?.task?.id)}`)){restoredListVisible=true;break;}
          await new Promise(resolve=>setTimeout(resolve,100));
        }
      }
      const passed=basePassed&&(!expectCapacityFailure||restoredListVisible);
      await fs.writeFile(path.join(evidenceDir,'restore-smoke.json'),JSON.stringify({passed,restore_run_id:process.env.BBA_RESTORE_RUN_ID||null,task_id:restored?.task?.id||null,...uiState,interrupted_recovery:interruptedRecovery,restored_deepseek_receipts:restoredDeepSeekReceipts,task_chat_receipt_recovery:expectTaskChatReceipt?taskChatReceiptRecoveryPass:'not_tested',restoredListVisible,network_actions:0,workbench_captured:workbenchCaptured,desktop_window_captured:desktopWindowCaptured,screenshots_disabled:screenshotDisabled,screenshot_capture_api_calls:screenshotCaptureApiCalls,capture_error:captureError},null,2));
      restoreMark('report_written');
      process.exitCode=passed?0:1;
    }catch(error){
      console.error(error);process.exitCode=1;
      await fs.mkdir(restoreEvidenceDir,{recursive:true}).catch(()=>{});
      await fs.writeFile(path.join(restoreEvidenceDir,'restore-smoke.json'),JSON.stringify({
        passed:false,failure_stage:restoreStage,
        failure_class:error?.message==='restore_renderer_timeout'?'restore_renderer_timeout':'restore_smoke_failed',
        screenshots_disabled:screenshotDisabled,screenshot_capture_api_calls:screenshotCaptureApiCalls,
      },null,2),'utf8').catch(()=>{});
      traceSmokeStartup('restore_smoke_failed',{failure_stage:restoreStage});
    }
    finally{win.close();app.exit(process.exitCode||0);}
  } else if (smoke && process.env.BBA_SMOKE_VISIBLE_BROWSER_EXECUTION==='1') {
    const sqlGetExecution=process.env.BBA_SMOKE_VISIBLE_SQL_GET_E2E==='1';
    const sqlPostExecution=process.env.BBA_SMOKE_VISIBLE_SQL_POST_E2E==='1';
    if(sqlGetExecution&&sqlPostExecution)throw new Error('visible_browser_sql_fixture_profile_ambiguous');
    const sqlFixtureExecution=sqlGetExecution||sqlPostExecution;
    const sqlFixtureProfile=sqlPostExecution?'active_probe_sql_post_v1':'active_probe_sql_get_v1';
    const sqlFixtureLabel=sqlPostExecution?'SQL POST':'SQL GET';
    const sqlFixtureSlug=sqlPostExecution?'active_sql_post':'active_sql_get';
    const sqlFixtureMethod=sqlPostExecution?'POST':'GET';
    const sqlFixtureHeading=`## 有界黑盒探测 · 隔离 ${sqlFixtureLabel} 夹具`;
    const httpExecution=process.env.BBA_SMOKE_VISIBLE_HTTP_EXECUTION==='1'||sqlFixtureExecution;
    const agentPreflightChat=process.env.BBA_SMOKE_AGENT_PREFLIGHT_CHAT==='1';
    const createTaskViaUi=process.env.BBA_SMOKE_VISIBLE_BROWSER_CREATE_TASK_VIA_UI==='1';
    win.show();win.focus();
    const report={status:'failed',task_id:null,browser_view_generation:null,
      browser_view_visible:false,action_status:null,verdict:'not_evaluated',accuracy_evaluated:false,
      screenshot_capture_requested:!screenshotDisabled,screenshots_disabled:screenshotDisabled,
      screenshot_capture_api_calls:0};
    const evidenceDir=path.resolve(process.env.BBA_SMOKE_EVIDENCE_DIR||path.join(__dirname,'evidence'));
    const boundedEval=(contents,source,timeoutMs=5000)=>{
      let timer;
      return Promise.race([contents.executeJavaScript(source,true),new Promise((_,reject)=>{
        timer=setTimeout(()=>reject(new Error('visible_browser_observation_timeout')),timeoutMs);
      })]).finally(()=>clearTimeout(timer));
    };
    const boundedStep=(promise,label,timeoutMs=10000)=>{
      let timer;
      return Promise.race([Promise.resolve(promise),new Promise((_,reject)=>{
        timer=setTimeout(()=>reject(new Error(label+'_timeout')),timeoutMs);
      })]).finally(()=>clearTimeout(timer));
    };
    let progressPhase=null,progressSequence=0,progressDetail=null,progressMarkerAt=null,progressHeartbeatCount=0;
    let progressWriteChain=Promise.resolve();
    const progressPath=path.join(evidenceDir,'visible-browser-execution-progress.json');
    const persistProgress=()=>{
      const snapshot={task_id:report.task_id,phase:progressPhase,sequence:progressSequence,
        marker_updated_at:progressMarkerAt,heartbeat_at:new Date().toISOString(),
        heartbeat_count:progressHeartbeatCount,detail:progressDetail};
      progressWriteChain=progressWriteChain.catch(()=>{}).then(async()=>{
        await fs.mkdir(evidenceDir,{recursive:true});
        await fs.writeFile(progressPath,JSON.stringify(snapshot,null,2),'utf8');
      });
      return progressWriteChain;
    };
    const progress=async(phase,detail=null)=>{
      progressPhase=phase;
      progressSequence++;
      progressMarkerAt=new Date().toISOString();
      progressDetail=detail;
      await persistProgress();
    };
    const progressHeartbeat=setInterval(()=>{
      progressHeartbeatCount++;
      void persistProgress().catch(()=>{});
    },1000);
    progressHeartbeat.unref();
    try{
      await progress('branch_started');
      const matchedSuiteE2e=process.env.BBA_SMOKE_VISIBLE_BROWSER_MATCHED_SUITE_E2E==='1';
      const feedbackFollowupE2e=matchedSuiteE2e||(!sqlFixtureExecution&&
        process.env.BBA_SMOKE_VISIBLE_BROWSER_FEEDBACK_E2E==='1');
      const actionCountValue=process.env.BBA_SMOKE_VISIBLE_BROWSER_ACTION_COUNT||
        (matchedSuiteE2e?'7':feedbackFollowupE2e?'2':'1');
      if(!/^(?:[1-9]|1[0-9]|20)$/.test(actionCountValue))throw new Error('visible_browser_action_count_invalid');
      const expectedActionCount=Number(actionCountValue);
      if(feedbackFollowupE2e&&!matchedSuiteE2e&&expectedActionCount!==2)
        throw new Error('visible_browser_feedback_e2e_requires_two_action_ceiling');
      if(matchedSuiteE2e&&expectedActionCount!==7)
        throw new Error('visible_browser_matched_suite_e2e_requires_seven_roles');
      if(sqlFixtureExecution&&expectedActionCount!==14)
        throw new Error('visible_browser_'+sqlFixtureMethod.toLowerCase()+'_e2e_requires_fourteen_task_actions');
      report.action_count_expected=expectedActionCount;
      report.matched_suite_e2e=matchedSuiteE2e;
      let taskId=null,task=null;
      const expectedSourceHash=String(process.env.BBA_SMOKE_EXPECTED_SOURCE_SHA256||'');
      if(!/^[0-9a-f]{64}$/i.test(expectedSourceHash))throw new Error('expected_source_hash_missing');
      if(createTaskViaUi){
        const targetUrl=String(process.env.BBA_SMOKE_VISIBLE_BROWSER_TASK_TARGET_URL||'');
        let parsedTarget;
        try{parsedTarget=new URL(targetUrl);}catch{throw new Error('ui_task_target_url_invalid');}
        const reviewedUiTaskProfile=(matchedSuiteE2e&&!sqlFixtureExecution&&expectedActionCount===7)||
          (sqlFixtureExecution&&!matchedSuiteE2e&&expectedActionCount===14);
        if(!agentPreflightChat||!reviewedUiTaskProfile||!screenshotDisabled||
           parsedTarget.origin!=='http://127.0.0.1:19793'||parsedTarget.pathname!=='/'||
           parsedTarget.search||parsedTarget.hash||targetUrl!==parsedTarget.origin+'/')
          throw new Error('ui_task_creation_requires_screenshot_free_reviewed_local_fixture');
        report.task_creation_source='ui_create_button';
        await progress('waiting_for_task_api');
        let uiReady=false;
        for(let i=0;i<120;i++){
          const state=await boundedEval(win.webContents,`(()=>({task_api_status:taskApiStatus,
            task_id:activeTask?.id||null,button_disabled:Boolean(document.querySelector('#create-task')?.disabled)}))()`);
          if(state.task_api_status==='ready'&&!state.task_id&&!state.button_disabled){uiReady=true;break;}
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        if(!uiReady)throw new Error('ui_task_create_button_not_ready_or_task_already_bound');
        await progress('creating_task_through_ui');
        const clicked=await boundedEval(win.webContents,`(()=>{
          const input=document.querySelector('#url'),button=document.querySelector('#create-task');
          if(!input||!button||button.disabled||activeTask)return false;
          input.value=${JSON.stringify(targetUrl)};input.dispatchEvent(new Event('input',{bubbles:true}));
          button.click();return true;
        })()`);
        if(clicked!==true)throw new Error('ui_task_create_button_click_rejected');
        for(let i=0;i<300;i++){
          const state=await boundedEval(win.webContents,`(()=>({task_id:activeTask?.id||null,
            status:activeTask?.status||null,target_origin:activeTask?.target_origin||null}))()`);
          if(state.task_id&&state.status==='created'){
            if(state.target_origin!=='http://127.0.0.1:19793')throw new Error('ui_created_task_origin_mismatch');
            taskId=taskClient.id(state.task_id).slice(1);
            break;
          }
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        if(!taskId)throw new Error('ui_created_task_not_bound_before_deadline');
        report.task_id=taskId;
        await progress('verifying_ui_created_task');
        task=await boundedStep(taskClient.get(taskId),'ui_task_fetch',15000);
        if(task.target_origin!=='http://127.0.0.1:19793'||task.status!=='created')
          throw new Error('ui_created_task_record_mismatch');
        let bindingReady=false,bindingState=null;
        for(let i=0;i<100;i++){
          const loading=Boolean(view?.webContents?.isLoadingMainFrame?.());
          bindingState={task_id:taskId,browser_task_id:browserTaskId,active_task_id:activeTask?.id||null,
            browser_url:view?.webContents?.getURL?.()||null,browser_loading:loading,
            browser_view_generation:targetAttachGeneration,
            active_context_task_id:activeBrowserContext?.taskId||null,
            active_context_generation:activeBrowserContext?.generation??null};
          if(browserTaskId===taskId&&activeTask?.id===taskId&&view?.webContents?.getURL?.()===targetUrl&&
             !loading&&targetAttachGeneration>0&&activeBrowserContext?.taskId===taskId&&
             activeBrowserContext?.generation===targetAttachGeneration){bindingReady=true;break;}
          await new Promise(resolve=>setTimeout(resolve,50));
        }
        if(!bindingReady)throw new Error('ui_created_task_browser_binding_mismatch:'+JSON.stringify(bindingState));
      }else{
        taskId=taskClient.id(process.env.BBA_SMOKE_VISIBLE_BROWSER_TASK_ID||'').slice(1);
        report.task_creation_source='precreated_task';
        report.task_id=taskId;
        await progress('loading_task');
        task=await boundedStep(taskClient.get(taskId),'task_fetch',15000);
        await progress('binding_task');
        await boundedStep(bindTask(task),'task_bind',20000);
        browserVisible=true;view.setVisible(true);
        await progress('loading_visible_page');
        await boundedStep(view.webContents.loadURL(task.target_origin+'/'),'page_load',30000);
      }
      await progress('waiting_page_capture_channel');
      await boundedStep(sourceCapture?.pageCaptureReady,'page_capture_channel',10000);
      await progress('updating_workbench');
      await boundedEval(win.webContents,`document.querySelector('#url').value=${JSON.stringify(task.target_origin+'/')};opened=true;document.querySelector('#browser-placeholder').hidden=true;bounds();switchTab('automation')`);
      // The task-bound browser must be visibly usable, not merely loaded into a
      // hidden/minimized smoke window. Reassert the window after page setup,
      // which can take long enough for Windows to leave the initial show state.
      win.restore();win.show();win.focus();view.setVisible(true);
      // Showing an initially hidden Electron window does not reliably deliver
      // a renderer resize on every Windows build. Re-measure the BrowserView
      // after the visible layout has painted instead of waiting on a resize
      // event that may never fire.
      await boundedEval(win.webContents,`(async()=>{
        await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
        return await bounds();
      })()`);
      let pageLoadComplete=false,visibleBounds=view.getBounds();
      for(let i=0;i<50;i++){
        pageLoadComplete=!view.webContents.isLoadingMainFrame()&&view.webContents.getURL()===task.target_origin+'/';
        visibleBounds=view.getBounds();
        if(pageLoadComplete&&win.isVisible()&&browserVisible&&visibleBounds.width>0&&visibleBounds.height>0)break;
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      if(!pageLoadComplete||!win.isVisible()||!browserVisible||visibleBounds.width<=0||visibleBounds.height<=0)
        throw new Error('visible_page_or_browser_not_ready:'+JSON.stringify({
          page_load_complete:pageLoadComplete,current_url_matches:view.webContents.getURL()===task.target_origin+'/',
          window_visible:win.isVisible(),window_minimized:win.isMinimized(),window_bounds:win.getBounds(),
          browser_view_visible:browserVisible,bounds:visibleBounds}));
      let serviceReadiness={bridge_status:'unknown',task_api_status:'unknown',label:''};
      for(let i=0;i<60;i++){
        serviceReadiness=await boundedEval(win.webContents,`(()=>{const node=document.querySelector('#bridge-state');return {
          bridge_status:node?.dataset.bridgeStatus||'unknown',task_api_status:node?.dataset.taskApiStatus||'unknown',
          label:node?.textContent||''};})()`);
        if(serviceReadiness.task_api_status!=='unknown')break;
        await new Promise(resolve=>setTimeout(resolve,50));
      }
      report.service_readiness=serviceReadiness;
      // The external evaluator must not advance the task before Chromium's
      // initial page/request evidence has been durably recorded.
      await progress('persisting_ready_browser_evidence');
      await boundedStep(flushAllBrowserEvidence(),'flush_ready_browser_evidence',15000);
      report.browser_view_generation=targetAttachGeneration;
      report.browser_view_visible=Boolean(browserVisible&&view.getVisible()&&win.isVisible()&&
        view.getBounds().width>0&&view.getBounds().height>0);
      await progress('visible_page_ready');
      await fs.mkdir(evidenceDir,{recursive:true});
      await fs.writeFile(path.join(evidenceDir,'visible-browser-ready.json'),JSON.stringify({
        task_id:taskId,target_origin:task.target_origin,browser_view_generation:targetAttachGeneration,
        browser_view_visible:report.browser_view_visible},null,2),'utf8');
      if(agentPreflightChat){
        if(process.env.BBA_SMOKE_VISIBLE_PREFLIGHT==='1')
          throw new Error('agent_preflight_chat_must_not_use_direct_smoke_start');
        const agentPrompt=process.env.BBA_SMOKE_AGENT_PREFLIGHT_CHAT_PROMPT||
          '请对当前已授权本地靶场执行漏洞检测与验证；按受控流程运行，不要把模型候选直接当成漏洞确认。';
        if(!agentPrompt.trim()||agentPrompt.length>1200)throw new Error('agent_preflight_chat_prompt_invalid');
        const submitted=await boundedEval(win.webContents,`(()=>{
          const form=document.querySelector('#chat-form'),input=document.querySelector('#prompt'),send=document.querySelector('#send');
          if(!form||!input||!send||send.disabled||activeTask?.id!==${JSON.stringify(taskId)}||
             activeTask?.status!=='created'||!opened)return false;
          input.value=${JSON.stringify(agentPrompt)};
          input.dispatchEvent(new Event('input',{bubbles:true}));form.requestSubmit();return true;
        })()`);
        if(submitted!==true)throw new Error('agent_preflight_chat_submit_rejected');
        report.agent_preflight_chat_submitted=true;
        await progress('agent_chat_submitted');
      }
      if(process.env.BBA_SMOKE_VISIBLE_PREFLIGHT==='1'){
        await progress('capturing_visible_baseline');
        await boundedStep(flushAllBrowserEvidence(),'flush_visible_baseline_evidence',15000);
        const pageGeneration=sourceCapture?.generation;
        if(!sourceCapture||!Number.isSafeInteger(pageGeneration))throw new Error('visible_source_capture_unavailable');
        const visibleCapture=await boundedStep(sourceCapture.capture(task.target_origin),'visible_source_capture',20000);
        if(activeTask?.id!==taskId||paused||sourceCapture.generation!==pageGeneration)
          throw new Error('visible_capture_task_or_page_changed');
        const sourceResult=await boundedStep(taskClient.analyzeBrowserSource(taskId,visibleCapture),
          'persist_visible_source_capture',30000);
        if(activeTask?.id===taskId)activeTask=sourceResult.task;
        const responseBinding=await boundedStep(bindResponsePageForCapture(taskId,visibleCapture),
          'bind_visible_main_response',20000);
        if(!responseBinding.captureActive||responseBinding.state!=='bound'||!responseBinding.task)
          throw new Error('visible_response_binding_'+responseBinding.state);
        if(sourceCapture.generation!==pageGeneration||activeTask?.id!==taskId||paused)
          throw new Error('visible_capture_stale_before_start');
        activeTask=responseBinding.task;
        report.visible_baseline={capture_surface:'electron_visible_browserview',
          capture_id:visibleCapture.capture_id,page_path:visibleCapture.page_path,
          script_count:visibleCapture.scripts.length,omitted_script_count:visibleCapture.omitted_script_count,
          response_binding_state:responseBinding.state,
          capture_analysis:{coverage:sourceResult.analysis.coverage,
            document_structure_present:Boolean(visibleCapture.document_structure),
            navigation_present:Boolean(visibleCapture.navigation),
            dom_script_element_count:visibleCapture.dom.script_element_count,
            script_dom_binding:visibleCapture.script_dom_binding?{
              state:visibleCapture.script_dom_binding.state,
              dom_script_element_count:visibleCapture.script_dom_binding.dom_script_element_count,
              runtime_script_count:visibleCapture.script_dom_binding.runtime_script_count,
              matched_inline_count:visibleCapture.script_dom_binding.matched_inline_count,
              matched_external_count:visibleCapture.script_dom_binding.matched_external_count,
              unmatched_dom_count:visibleCapture.script_dom_binding.unmatched_dom_count,
              unmatched_runtime_count:visibleCapture.script_dom_binding.unmatched_runtime_count,
              zero_effect_noop_excluded_count:visibleCapture.script_dom_binding.zero_effect_noop_excluded_count,
              zero_effect_noop_hash_bound_count:visibleCapture.script_dom_binding.zero_effect_noop_hash_bound_count,
              unmatched_runtime_reason_counts:visibleCapture.script_dom_binding.unmatched_runtime_reason_counts}:null}};
        await progress('submitting_visible_capture_preflight');
        activeTask=await boundedStep(taskClient.control(taskId,'start',activeTask.revision,
          {visible_capture:visibleCapture}),'visible_capture_preflight',30000);
        dismissPendingBrowserDialogForActiveTask(activeTask);
        await progress('visible_preflight_submitted');
      }
      const observedByAction=new Map();
      let events=null;
      let safeStop=null;
      let feedbackSafeStop=null;
      const configuredWait=Number(process.env.BBA_SMOKE_VISIBLE_BROWSER_WAIT_MS);
      const eventWaitMs=Number.isInteger(configuredWait)&&configuredWait>=1000&&configuredWait<=300000
        ?configuredWait:18000;
      const eventDeadline=Date.now()+eventWaitMs;
      while(observedByAction.size<expectedActionCount&&Date.now()<eventDeadline){
        events=await taskClient.events(taskId,0);
        for(const row of events.events||[]){
          const actionId=row.type==='action_observed'?row.payload?.action_id:null;
          const expectedExecutionSurface=httpExecution
            ?'electron_visible_browserview_session_fetch':'electron_visible_browserview';
          if(actionId&&row.payload?.receipt?.observation?.execution_surface===expectedExecutionSurface)
            observedByAction.set(actionId,row);
        }
        const terminalStatus=(events.events||[]).map(taskStatusFromEvent).filter(Boolean).at(-1);
        if(feedbackFollowupE2e&&observedByAction.size>0&&
           ['completed','partial','failed','cancelled'].includes(terminalStatus)&&
           observedByAction.size<expectedActionCount)
          throw new Error('visible_browser_feedback_worker_terminal_'+terminalStatus+'_incomplete');
        const actionFailure=(events.events||[]).find(row=>row.type==='action_execution_stopped'&&
          row.payload?.outcome&&['not_started','unknown_outcome'].includes(row.payload.outcome));
        if(actionFailure)throw new Error('visible_browser_action_'+actionFailure.payload.outcome);
        if(feedbackFollowupE2e&&observedByAction.size>0){
          const feedbackFailure=(events.events||[]).find(row=>row.type==='abstract_feedback_plan_failed');
          if(feedbackFailure)throw new Error('visible_browser_feedback_plan_failed');
          const feedback=(events.events||[]).filter(row=>row.type==='abstract_feedback_plan').at(-1);
          if(feedback){
            const payload=feedback.payload||{},plan=payload.plan||{};
            const selectedRule=plan.rule_ir,onlyAllowedRule=payload.available_strategies?.[0];
            const ruleMatches=selectedRule&&onlyAllowedRule&&
              Object.keys(onlyAllowedRule).length===Object.keys(selectedRule).length&&
              Object.entries(onlyAllowedRule).every(([key,value])=>selectedRule[key]===value);
            if(payload.planner_source!=='real_deepseek'||payload.http_completion_received!==true)
              throw new Error('visible_browser_feedback_receipt_not_real_deepseek');
            if(plan.action==='ASK'||plan.action==='ABSTAIN'){
              if(!matchedSuiteE2e)feedbackSafeStop={action:plan.action,sequence:feedback.sequence,
                task_status:events.events?.at(-1)?.status||'unknown',
                stop_reason:'deepseek_feedback_safe_stop'};
            }else if(['ASSEMBLE','REPAIR'].includes(plan.action)&&payload.strategy_changed===false&&
                !matchedSuiteE2e){
              feedbackSafeStop={action:plan.action,sequence:feedback.sequence,
                task_status:events.events?.at(-1)?.status||'unknown',
                stop_reason:'deepseek_feedback_strategy_unchanged'};
              if(!(Array.isArray(payload.available_strategies)&&payload.available_strategies.length===1&&
                  ruleMatches&&payload.execution_authorized===false&&payload.new_model_forwards===0))
                throw new Error('visible_browser_feedback_plan_not_allowlisted');
            }else if(!(['ASSEMBLE','REPAIR'].includes(plan.action)&&
                Array.isArray(payload.available_strategies)&&payload.available_strategies.length===1&&
                payload.strategy_changed===true&&
                ruleMatches&&
                payload.execution_authorized===false&&payload.new_model_forwards===0)){
              throw new Error('visible_browser_feedback_plan_not_allowlisted');
            }
          }
        }
        if(observedByAction.size<expectedActionCount){
          const plan=(events.events||[]).find(row=>row.type==='abstract_plan'&&row.payload?.plan);
          const action=plan?.payload?.plan?.action;
          const last=events.events?.[events.events.length-1];
          if(expectedActionCount===1&&(action==='ASK'||action==='ABSTAIN'||(plan&&last?.status==='waiting_input'))&&plan)
            safeStop={action,sequence:plan.sequence,task_status:last?.status||'unknown',
              stop_reason:action==='ASK'||action==='ABSTAIN'?'planner_safe_stop':'adapter_preflight_rejected',
              planner_source:plan.payload.planner_source||'unknown'};
          if(!safeStop&&['failed','partial','cancelled'].includes(last?.status))
            throw new Error('preflight_ended_without_browser_action_'+last.status);
        }
        if(feedbackSafeStop)break;
        if(observedByAction.size<expectedActionCount&&safeStop)break;
        if(observedByAction.size<expectedActionCount)await new Promise(resolve=>setTimeout(resolve,100));
      }
      if(observedByAction.size===0&&safeStop&&process.env.BBA_SMOKE_VISIBLE_PREFLIGHT==='1'){
        await progress('planner_safe_stop_detected');
        report.status='safe_stop_no_action';report.phase='safe_stop_before_dispatch';
        report.safe_stop=safeStop;report.finding_status='not_evaluated';report.accuracy_evaluated=false;
        // A safe stop needs no UI screenshot, and capturePage can wait on the
        // GPU compositor even though the task outcome is already durable.
        report.screenshot='not_captured_safe_stop';
        await fs.writeFile(path.join(evidenceDir,'visible-browser-execution-smoke.json'),JSON.stringify(report,null,2),'utf8');
        process.exitCode=0;return;
      }
      const observedRows=[...observedByAction.values()];
      report.action_count_observed=observedRows.length;
      const requiredActionCount=feedbackSafeStop?1:expectedActionCount;
      report.action_count_required=requiredActionCount;
      if(feedbackSafeStop)report.feedback_safe_stop=feedbackSafeStop;
      if(observedRows.length!==requiredActionCount)throw new Error('visible_browser_action_set_incomplete');
      const observations=observedRows.map(row=>row.payload.receipt.observation);
      const observation=observations[observations.length-1];
      const contextRefs=observations.map(row=>row.browser_context_ref);
      const generations=observations.map(row=>row.browser_view_generation);
      const actionIds=observedRows.map(row=>row.payload.action_id);
      const sqlPlanEvents=(events?.events||[]).filter(row=>
        ['abstract_plan','abstract_feedback_plan'].includes(row?.type));
      const quoteBoundaryPlanHashes=new Set(sqlPlanEvents.filter(row=>
        row.payload?.plan?.rule_ir?.variant_ref==='bounded_sql_quote_boundary')
        .map(row=>row.payload?._receipt_body_sha256)
        .filter(value=>typeof value==='string'&&/^[0-9a-f]{64}$/i.test(value)));
      const vulnerableSqlPathSha256=createHash('sha256').update('/vuln/sql-search').digest('hex');
      const allowedSqlParserError=row=>sqlFixtureExecution&&quoteBoundaryPlanHashes.has(row.plan_receipt_sha256)&&
        row.method===sqlFixtureMethod&&row.status_code===400&&row.path_sha256===vulnerableSqlPathSha256&&
        row.request_bytes===(sqlPostExecution?5:0)&&row.response_bytes>0&&row.response_bytes<=64&&
        row.response_headers?.['content-type']==='application/json'&&
        row.raw_request_persisted===false&&row.raw_response_persisted===false;
      const observationSetValid=httpExecution
        ?observations.every(row=>row.execution_surface==='electron_visible_browserview_session_fetch'&&
          row.task_id===taskId&&
          (sqlPostExecution?['GET','POST'].includes(row.method):
            row.method===(sqlGetExecution?'GET':'POST'))&&
          row.target_origin===task.target_origin&&
          /^[0-9a-f]{64}$/.test(row.path_sha256||'')&&
          Number.isInteger(row.request_bytes)&&row.request_bytes>=0&&row.request_bytes<=16384&&
          Number.isInteger(row.response_bytes)&&row.response_bytes>=0&&row.response_bytes<=65536&&
          (row.status_code===200||allowedSqlParserError(row))&&row.redirected===false&&
          (sqlFixtureExecution&&row.method==='GET'
            ?/^(?:text\/html|application\/javascript|application\/json)(?:; charset=utf-8)?$/i.test(
              row.response_headers?.['content-type']||'')
            :row.response_headers?.['content-type']==='application/json')&&
          row.raw_request_persisted===false&&row.raw_response_persisted===false&&
          /^[0-9a-f]{64}$/.test(row.request_sha256||'')&&
          /^[0-9a-f]{64}$/.test(row.response_body_sha256||'')&&
          (!row.plan_receipt_sha256||/^[0-9a-f]{64}$/.test(row.plan_receipt_sha256)))&&
          new Set(actionIds).size===observedRows.length
        :observations.every(row=>row.execution_surface==='electron_visible_browserview'&&
          row.fresh_browser_context===true&&row.browser_view_visible===true&&
          row.browser_source_sha256===expectedSourceHash&&row.page_origin===task.target_origin&&
          row.page_path==='/'&&row.page_ready===true&&row.blocked_requests===0&&
          /^[0-9a-f]{64}$/i.test(row.probe_nonce_sha256||''))&&
          new Set(contextRefs).size===observations.length&&new Set(generations).size===observations.length;
      report.action_set_valid=observationSetValid;
      report.probe_actions=httpExecution?observations.filter(row=>row.method===(sqlFixtureExecution?sqlFixtureMethod:'POST')).length:
        observations.filter(row=>row.submitted===true).length;
      report.action_evidence=observedRows.map(row=>{
        const observation=row.payload.receipt.observation;
        return httpExecution?{action_id:row.payload.action_id,
          execution_surface:observation.execution_surface,method:observation.method,
          status_code:observation.status_code,path_sha256:observation.path_sha256,
          response_content_type:observation.response_headers?.['content-type']||null,
          request_bytes:observation.request_bytes,response_bytes:observation.response_bytes,
          plan_receipt_sha256:observation.plan_receipt_sha256,
          raw_request_persisted:observation.raw_request_persisted,
          raw_response_persisted:observation.raw_response_persisted}:
          {action_id:row.payload.action_id,
            execution_surface:observation.execution_surface,
            browser_context_ref:observation.browser_context_ref,
            browser_view_generation:observation.browser_view_generation,
            submitted:observation.submitted,dialog_count:observation.dialog_count,
            expected_dialog_matches:observation.expected_dialog_matches,
            blocked_requests:observation.blocked_requests};
      });
      report.action_status='observed';
      report.execution_surface=observation.execution_surface;
      report.fresh_browser_context=httpExecution?null:observationSetValid;
      report.source_hash_match=httpExecution
        ?observedRows.every(row=>row.payload.receipt?.target_attestation?.source_sha256===expectedSourceHash)
        :observationSetValid&&observations.every(row=>
          row.source_response_status===200&&row.source_response_redirected===false);
      report.page_origin_match=observationSetValid&&observations.every(row=>
        httpExecution?row.target_origin===task.target_origin:row.page_origin===task.target_origin);
      report.dialog_count=httpExecution?null:observation.dialog_count;
      report.expected_dialog_matches=httpExecution?null:observation.expected_dialog_matches;
      report.blocked_requests=httpExecution?null:observations.reduce((total,row)=>total+row.blocked_requests,0);
      report.probe_nonce_sha256_present=httpExecution?null:
        observations.every(row=>/^[0-9a-f]{64}$/.test(row.probe_nonce_sha256||''));
      const page=httpExecution
        ?await boundedEval(view.webContents,`({origin:location.origin,path:location.pathname,
          pageVisible:document.visibilityState==='visible'})`)
        :await boundedEval(view.webContents,`({origin:location.origin,path:location.pathname,
          resultImage:!!document.querySelector('#result img'),resultText:document.querySelector('#result')?.textContent||'',
          pageVisible:document.visibilityState==='visible'})`);
      report.page=page;
      const expectedAutomationDetail=httpExecution
        ?'同源 HTTP 请求已由当前 Chromium 会话执行':'新建、非持久化的隔离 Chromium 上下文';
      const expectedOracleNotice=matchedSuiteE2e
        ?'模型准确率未评估'
        :httpExecution?'漏洞判定仍待独立验证':'尚未进行独立验证';
      let uiReady=null;
      for(let i=0;i<50;i++){
        uiReady=await boundedEval(win.webContents,`(()=>{const expected=${JSON.stringify(expectedAutomationDetail)};
          const card=[...document.querySelectorAll('#tool-body .tool-card')].find(node=>
            node.querySelector('p')?.textContent.includes(expected));
          return {automationTab:tab==='automation',card:!!card,detail:card?.querySelector('p')?.textContent||'',
            visibleExecutionCount:visibleExecutionCards.size}})()`);
        if(uiReady.automationTab&&uiReady.card&&
           uiReady.visibleExecutionCount>=requiredActionCount&&
           uiReady.detail.includes(expectedAutomationDetail))break;
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      report.automation_ui=uiReady;
      if(agentPreflightChat){
        let chatUi=null;
        const chatDeadline=Date.now()+180000;
        let chatPollCount=0,nextChatProgressAt=Date.now()+5000;
        await progress('waiting_for_agent_chat_ui',{poll_count:chatPollCount});
        while(Date.now()<chatDeadline){
          chatUi=await boundedEval(win.webContents,`(()=>{
            const cards=[...document.querySelectorAll('#chat .tool-card')];
            const bottom=[...document.querySelectorAll('#tool-body .tool-card')];
            const assistantNodes=[...document.querySelectorAll('#chat .message.assistant')];
            const finalAssistant=assistantNodes.at(-1);
            const preflightCards=bottom.filter(card=>card.textContent.includes('授权靶场预检'));
            return {automationTab:tab==='automation',userMessages:document.querySelectorAll('#chat .message.user').length,
              assistantMessages:assistantNodes.length,
              assistantFinalText:finalAssistant?.querySelector('p')?.textContent||'',
              assistantFinalLabel:finalAssistant?.querySelector('.message-label')?.textContent||'',chatToolCards:cards.length,
              footerStatus:document.querySelector('#footer-status')?.textContent||'',
              preflightToolIntent:preflightCards[0]?.querySelector('.tool-intent')?.textContent||'',
              preflightToolCards:preflightCards.length,
              completedPreflightToolCards:preflightCards.filter(card=>card.classList.contains('completed')).length,
              failedPreflightToolCards:preflightCards.filter(card=>card.classList.contains('failed')).length,
              bottomAutomationCards:bottom.length,completedBottomCards:bottom.filter(card=>card.classList.contains('completed')).length,
              sendEnabled:!document.querySelector('#send')?.disabled,chatError:document.querySelector('#chat-error')?.textContent||''};
          })()`);
          chatPollCount++;
          if(Date.now()>=nextChatProgressAt){
            await progress('waiting_for_agent_chat_ui',{poll_count:chatPollCount,
              user_messages:chatUi.userMessages,assistant_messages:chatUi.assistantMessages,
              completed_preflight_cards:chatUi.completedPreflightToolCards,
              completed_bottom_cards:chatUi.completedBottomCards,send_enabled:chatUi.sendEnabled,
              chat_error_present:Boolean(chatUi.chatError)});
            nextChatProgressAt=Date.now()+5000;
          }
          if(chatUi.chatError||chatUi.sendEnabled&&chatUi.userMessages===1&&chatUi.assistantMessages>=1&&
             chatUi.completedPreflightToolCards===1&&chatUi.completedBottomCards>=1)break;
          await new Promise(resolve=>setTimeout(resolve,200));
        }
        await progress('agent_chat_ui_observed',{poll_count:chatPollCount,
          user_messages:chatUi?.userMessages??null,assistant_messages:chatUi?.assistantMessages??null,
          completed_preflight_cards:chatUi?.completedPreflightToolCards??null,
          completed_bottom_cards:chatUi?.completedBottomCards??null,send_enabled:chatUi?.sendEnabled??null,
          chat_error_present:Boolean(chatUi?.chatError)});
        await progress('fetching_agent_task_report');
        const taskReport=await boundedStep(taskClient.report(taskId),'agent_preflight_chat_report',15000);
        await progress('agent_task_report_loaded',{plan_receipt_count:taskReport.deepseek_agent_plan_receipts?.length||0,
          tool_receipt_count:taskReport.deepseek_agent_tool_receipts?.length||0,
          chat_receipt_count:taskReport.deepseek_chat_receipts?.length||0,
          verdict:taskReport.verdict?.status||'not_evaluated'});
        const activePlan=(taskReport.deepseek_agent_plan_receipts||[]).find(row=>
          row.tool_name==='run_authorized_preflight');
        const activeTool=(taskReport.deepseek_agent_tool_receipts||[]).find(row=>
          row.tool_name==='run_authorized_preflight');
        report.agent_preflight_chat_ui=chatUi;
        const chatReceipts=taskReport.deepseek_chat_receipts||[];
        const summaryLabel=String(chatUi?.assistantFinalLabel||'');
        const deepSeekSummary=summaryLabel.startsWith('DeepSeek')&&
          summaryLabel.includes(' · 补充说明')&&
          summaryLabel.includes(' · 本机回执优先 · 已记入任务');
        const receiptFallback=chatUi?.assistantFinalLabel===
          '本机执行回执 · DeepSeek总结不可用；执行记录见自动化面板';
        report.agent_preflight_receipts={
          plan_tool:activePlan?.tool_name||null,plan_decision:activePlan?.decision||null,
          tool_classification:activeTool?.classification||null,
          independent_oracle_status:activeTool?.independent_oracle_status||taskReport.verdict?.status||'not_evaluated',
          chat_receipt_count:chatReceipts.length,
          deepseek_chat_receipt_authority:chatReceipts[0]?{
            model:chatReceipts[0].model,tools_offered:chatReceipts[0].tools_offered,
            execution_authority:chatReceipts[0].execution_authority,
            finding_authority:chatReceipts[0].finding_authority,
            response_chars:chatReceipts[0].response_chars,
          }:null,
          summary_source:deepSeekSummary?'task_bound_deepseek_chat':
            receiptFallback?'task_service_preflight_receipt':'unexpected',
          finding_authority:activeTool?.finding_authority??null,
        };
        await progress('agent_receipt_contract_checked',{summary_source:report.agent_preflight_receipts.summary_source,
          plan_decision:report.agent_preflight_receipts.plan_decision,
          tool_classification:report.agent_preflight_receipts.tool_classification,
          chat_receipt_count:report.agent_preflight_receipts.chat_receipt_count});
      }
      if(matchedSuiteE2e){
        await progress('checking_matched_oracle_summary_ui');
        const oracleUiDeadline=Date.now()+10000;
        while(Date.now()<oracleUiDeadline){
          uiReady=await boundedEval(win.webContents,`(()=>{const expected=${JSON.stringify(expectedAutomationDetail)};
            const oracle=${JSON.stringify(expectedOracleNotice)};
            const card=document.querySelector('#tool-body .matched-oracle-summary');
            const matches=card&&
              card.querySelector('p')?.textContent.includes(expected)&&
              card.querySelector('p')?.textContent.includes(oracle);
            return {automationTab:tab==='automation',card:!!card,detail:card?.querySelector('p')?.textContent||'',
              oracleSummaryCount:document.querySelectorAll('#tool-body .matched-oracle-summary').length,
              actionCardCount:document.querySelectorAll('#tool-body .visible-browser-action').length,
              visibleExecutionCount:visibleExecutionCards.size,
              activeTaskMatches:activeTask?.id===${JSON.stringify(taskId)},
              automationTaskMatches:automationTaskId()===${JSON.stringify(taskId)},
              oracleSummaryInMemory:visibleBrowserOracleCards.has(${JSON.stringify(taskId)}),
              taskActionCardsInMemory:[...visibleExecutionCards.keys()].filter(key=>
                key.startsWith(${JSON.stringify(taskId+':')})).length,
              summaryMatches:!!matches}})()`);
          if(uiReady.automationTab&&uiReady.card&&uiReady.summaryMatches&&
             uiReady.oracleSummaryCount===1&&uiReady.actionCardCount===requiredActionCount&&
             uiReady.visibleExecutionCount>=requiredActionCount)break;
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        report.automation_ui=uiReady;
        await progress('matched_oracle_summary_ui_checked',{summary_matches:uiReady?.summaryMatches===true,
          oracle_summary_count:uiReady?.oracleSummaryCount??0,
          action_card_count:uiReady?.actionCardCount??0,automation_tab:uiReady?.automationTab===true,
          active_task_matches:uiReady?.activeTaskMatches===true,
          automation_task_matches:uiReady?.automationTaskMatches===true,
          oracle_summary_in_memory:uiReady?.oracleSummaryInMemory===true,
          task_action_cards_in_memory:uiReady?.taskActionCardsInMemory??0,
          visible_execution_count:uiReady?.visibleExecutionCount??0});
      }
      if(sqlFixtureExecution){
        await progress('loading_active_sql_summary');
        let activeTaskReport=null;
        const summaryDeadline=Date.now()+15000;
        while(Date.now()<summaryDeadline){
          activeTaskReport=await boundedStep(taskClient.report(taskId),'active_sql_summary_report',10000);
          if(activeTaskReport?.active_probe_summaries?.length===2&&
             activeTaskReport?.task_status==='completed')break;
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        const activeSummaries=activeTaskReport?.active_probe_summaries||[];
        const activeSummary=activeSummaries.at(-1);
        const counts=activeSummary?.counts;
        const scannerActionIds=activeSummary?.action_ids;
        const observedActionIdSet=new Set(observedRows.map(row=>row.payload.action_id));
        const scannerActionIdsValid=Array.isArray(scannerActionIds)&&scannerActionIds.length>0&&
          scannerActionIds.length<=observedRows.length&&new Set(scannerActionIds).size===scannerActionIds.length&&
          scannerActionIds.every(id=>typeof id==='string'&&/^[0-9a-f-]{36}$/i.test(id)&&observedActionIdSet.has(id));
        const scannerActionRows=scannerActionIdsValid
          ?observedRows.filter(row=>new Set(scannerActionIds).has(row.payload.action_id)):[];
        const scannerFixtureMethodCount=scannerActionRows.filter(row=>
          row.payload.receipt.observation.method===sqlFixtureMethod).length;
        report.probe_actions=scannerActionIdsValid?scannerActionIds.length:0;
        report[`${sqlFixtureSlug}_scanner_action_binding`]={
          count:scannerActionIdsValid?scannerActionIds.length:0,
          all_observed:scannerActionIdsValid&&scannerActionRows.length===scannerActionIds.length,
          fixture_method:sqlFixtureMethod,fixture_method_count:scannerFixtureMethodCount,
        };
          report[`${sqlFixtureSlug}_summary`]={
          status:activeSummary?.evaluation_status||null,
          finding_status:activeSummary?.finding_status||null,
          accuracy_evaluated:activeSummary?.accuracy_evaluated??null,
          model_detection_claim:activeSummary?.model_detection_claim??null,
          reset_verified:activeSummary?.reset_verified??null,
          raw_requests_persisted:activeSummary?.raw_requests_persisted??null,
          raw_responses_persisted:activeSummary?.raw_responses_persisted??null,
          counts:counts||null,
          round_count:activeSummaries.length,
          round_statuses:activeSummaries.map(row=>row?.evaluation_status||null),
          task_verdict:activeTaskReport?.verdict?.status||null,
        };
        const sqlPlanByHash=new Map(sqlPlanEvents.map(row=>
          [row.payload?._receipt_body_sha256,row.payload]).filter(([hash])=>
            typeof hash==='string'&&/^[0-9a-f]{64}$/i.test(hash)));
        const summaryByVariant=new Map(activeSummaries.map(row=>[
          sqlPlanByHash.get(row?.plan_receipt_sha256)?.plan?.rule_ir?.variant_ref,row]));
        const booleanSummary=summaryByVariant.get('bounded_sql_boolean_shape');
        const quoteSummary=summaryByVariant.get('bounded_sql_quote_boundary');
        const expectedSqlCounts=variant=>({routes:2,planned:1,sent:1,blocked:0,adapter_required:0,
          candidate:variant==='bounded_sql_quote_boundary'?1:0,
          clean:0,abstain:0,confirmed_positive:variant==='bounded_sql_boolean_shape'?1:0});
        const summaryContractValid=row=>{
          const variant=sqlPlanByHash.get(row?.plan_receipt_sha256)?.plan?.rule_ir?.variant_ref;
          const expected=expectedSqlCounts(variant);
          const typed=row?.typed_effect_evidence;
          const common=row?.kind==='active_probe_summary'&&row?.schema_version==='bba-task-active-probe-summary-v2'&&
            row?.task_id===taskId&&row?.scanner_schema_version==='sift-lab-active-scan-v1'&&
            row?.fixture_profile===sqlFixtureProfile&&row?.finding_status==='not_evaluated'&&
            row?.accuracy_evaluated===false&&row?.model_detection_claim===false&&
            row?.reset_verified===true&&row?.raw_requests_persisted===false&&
            row?.raw_responses_persisted===false&&row?.promotion?.training===false&&
            row?.promotion?.memory===false&&row?.promotion?.payload_catalog===false&&
            row?.promotion?.vulnerability_claim===false&&
            expected&&Object.keys(row?.counts||{}).length===Object.keys(expected).length&&
            Object.entries(expected).every(([key,value])=>row.counts[key]===value)&&
            Array.isArray(row?.action_ids)&&row.action_ids.length===5&&
            new Set(row.action_ids).size===5&&row.action_ids.every(id=>observedActionIdSet.has(id));
          if(!common)return false;
          if(variant==='bounded_sql_quote_boundary')
            return row.evaluation_status==='candidate_only'&&typed===null;
          if(variant!=='bounded_sql_boolean_shape'||row.evaluation_status!=='evaluator_confirmed_positive'||
              typed?.schema_version!=='bba-sql-row-count-evidence-v1'||
              typed?.oracle_name!=='codex_vuln_lab_sql_injection_v3'||
              typed?.decision!=='confirmed_positive')return false;
          return ['candidate_exceeds_reference','replay_stable','matched_reference_clean',
            'matched_negative_clean','fresh_reset','task_browser_receipts_complete']
            .every(key=>typed.checks?.[key]===true)&&
            Number.isSafeInteger(typed.row_counts?.reference)&&
            Number.isSafeInteger(typed.row_counts?.candidate)&&
            Number.isSafeInteger(typed.row_counts?.replay)&&
            Number.isSafeInteger(typed.row_counts?.negative)&&
            typed.row_counts.candidate>typed.row_counts.reference&&
            typed.row_counts.replay===typed.row_counts.candidate&&
            typed.row_counts.negative<=typed.row_counts.reference;
        };
        const allScannerActionIds=activeSummaries.flatMap(row=>row?.action_ids||[]);
        const summaryValid=activeSummaries.length===2&&booleanSummary&&quoteSummary&&
          activeSummaries.every(summaryContractValid)&&allScannerActionIds.length===10&&
          new Set(allScannerActionIds).size===10&&
          scannerActionIdsValid&&scannerActionRows.length===scannerActionIds.length&&
          Number.isInteger(counts?.sent)&&scannerFixtureMethodCount>=counts.sent&&
          activeTaskReport?.verdict?.status==='not_evaluated';
        if(!summaryValid)throw new Error(`${sqlFixtureSlug}_task_summary_invalid:`+JSON.stringify({
          summary:report[`${sqlFixtureSlug}_summary`],
          rounds:activeSummaries.map(row=>({status:row?.evaluation_status,
            variant:sqlPlanByHash.get(row?.plan_receipt_sha256)?.plan?.rule_ir?.variant_ref,
            counts:row?.counts,actions:row?.action_ids?.length}))}));

        await progress('opening_task_details_for_report_export');
        await boundedEval(win.webContents,`document.querySelector('[data-tab="tasks"]')?.click()`);
        let taskRowReady=false;
        for(let i=0;i<80;i++){
          taskRowReady=await boundedEval(win.webContents,`!![...document.querySelectorAll('#tool-body tr[data-id]')].find(row=>row.dataset.id===${JSON.stringify(taskId)})`);
          if(taskRowReady)break;
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        if(!taskRowReady)throw new Error(`${sqlFixtureSlug}_task_row_not_visible`);
        await boundedEval(win.webContents,`(()=>{const row=[...document.querySelectorAll('#tool-body tr[data-id]')].find(item=>item.dataset.id===${JSON.stringify(taskId)});if(!row)return false;row.click();return true})()`);
        let taskDetailReady=false;
        for(let i=0;i<80;i++){
          taskDetailReady=await boundedEval(win.webContents,`!taskLoading&&taskDetail?.task?.id===${JSON.stringify(taskId)}&&taskDetail?.report?.active_probe_summaries?.length===2&&taskDetail?.report?.verdict?.status==='not_evaluated'`);
          if(taskDetailReady)break;
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        if(!taskDetailReady)throw new Error(`${sqlFixtureSlug}_task_detail_missing_summary`);
        const exportButton=await boundedEval(win.webContents,
          `!!document.querySelector('#tool-body button[title^="导出经任务服务校验"]')`);
        if(!exportButton)throw new Error(`${sqlFixtureSlug}_task_report_export_button_missing`);
        const exportPath=path.join(evidenceDir,'task-evidence-report.md');
        try{await fs.unlink(exportPath);}catch(error){if(error.code!=='ENOENT')throw error;}
        await boundedEval(win.webContents,
          `document.querySelector('#tool-body button[title^="导出经任务服务校验"]').click()`);
        let exportedReport='';
        for(let i=0;i<100;i++){
          try{exportedReport=await fs.readFile(exportPath,'utf8');}catch{}
          if(exportedReport.includes(sqlFixtureHeading))break;
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        const expectedSummaryLines=activeSummaries.map(summary=>{
          const rowCounts=summary.counts;
          return `- 路由 ${rowCounts.routes} · 计划 ${rowCounts.planned} · 已发送 ${rowCounts.sent} · 候选 ${rowCounts.candidate} · 阴性对照 ${rowCounts.clean} · 请求补充信息 ${rowCounts.abstain} · evaluator 正向 ${rowCounts.confirmed_positive}`;
        });
        const quoteAndBooleanRoundsExported=exportedReport.includes('### 第 1 轮')&&
          exportedReport.includes('### 第 2 轮')&&
          exportedReport.includes('隔离夹具 typed 正向效果已确认')&&
          exportedReport.includes('仅观察到候选差异，正负对照未确认');
        const exportValid=exportedReport.includes(sqlFixtureHeading)&&
          expectedSummaryLines.every(line=>exportedReport.includes(line))&&quoteAndBooleanRoundsExported&&
          exportedReport.includes('- 模型漏洞检出准确率：**未评估**')&&
          exportedReport.includes('- 状态：**not_evaluated**')&&
          exportedReport.includes('不是生产网站漏洞结论，模型检出准确率未评估')&&
          !exportedReport.includes('fixture-secret')&&!exportedReport.includes('alice@example.test');
        report[`${sqlFixtureSlug}_report_export`]={passed:exportValid,path:'task-evidence-report.md',
          contains_typed_fixture_summary:expectedSummaryLines.every(line=>exportedReport.includes(line)),
          contains_both_strategy_rounds:quoteAndBooleanRoundsExported,
          keeps_product_verdict_not_evaluated:exportedReport.includes('- 状态：**not_evaluated**'),
          excludes_sensitive_fixture_values:!exportedReport.includes('fixture-secret')&&
            !exportedReport.includes('alice@example.test')};
        if(!exportValid)throw new Error(`${sqlFixtureSlug}_export_missing_or_unsafe`);

        await boundedEval(win.webContents,`document.querySelector('[data-tab="models"]')?.click()`);
        let capability=null;
        for(let i=0;i<60;i++){
          capability=await boundedEval(win.webContents,`(()=>{
            const disclosure=document.querySelector('#tool-body .capability-details');
            if(disclosure)disclosure.open=true;
            const card=[...document.querySelectorAll('#tool-body .capability')].find(node=>
              node.querySelector('strong')?.textContent==='有界黑盒探测 · '+${JSON.stringify(sqlFixtureLabel)});
            return {card:!!card,state:card?.dataset.state||null,
              status:card?.querySelector('.capability-status')?.textContent||'',
              detail:card?.querySelector('small')?.textContent||''};
          })()`);
          if(capability.card)break;
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        report[`${sqlFixtureSlug}_capability_ui`]=capability;
        report[`${sqlFixtureSlug}_capability_ui_pass`]=capability?.card===true&&
          capability.status.endsWith('（2 轮）')&&
          capability.detail.includes('第 1 轮')&&capability.detail.includes('第 2 轮')&&
          capability.detail.includes('夹具正向对照通过')&&capability.detail.includes('观察到候选差异')&&
          capability.detail.includes('不是网站漏洞结论，模型准确率未评估');
        if(!report[`${sqlFixtureSlug}_capability_ui_pass`])
          throw new Error(`${sqlFixtureSlug}_capability_summary_not_rendered:`+JSON.stringify(capability));
        await boundedEval(win.webContents,
          `document.querySelector('#tool-body .capability-details .capability')?.scrollIntoView({block:'center'})`);
        await new Promise(resolve=>setTimeout(resolve,120));
        if(!screenshotDisabled){
          await fs.writeFile(path.join(evidenceDir,`active-sql-${sqlFixtureMethod.toLowerCase()}-capability-ui.png`),
            (await captureSmokeScreenshot(win)).toPNG());
          report.active_sql_capability_screenshot=`active-sql-${sqlFixtureMethod.toLowerCase()}-capability-ui.png`;
        }else report.active_sql_capability_screenshot=null;
      }
      const fixtureScannerActionsPass=!sqlFixtureExecution||(
        report[`${sqlFixtureSlug}_scanner_action_binding`]?.all_observed===true&&
        report[`${sqlFixtureSlug}_scanner_action_binding`]?.fixture_method_count>=
          report[`${sqlFixtureSlug}_summary`]?.counts?.sent);
      const actionSurfacePass=httpExecution
        ?report.execution_surface==='electron_visible_browserview_session_fetch'&&
          report.source_hash_match&&report.page_origin_match&&observationSetValid&&fixtureScannerActionsPass&&
          (sqlFixtureExecution||report.probe_actions===requiredActionCount)
        :report.execution_surface==='electron_visible_browserview'&&observationSetValid&&
          report.source_hash_match&&report.page_origin_match&&report.blocked_requests===0&&
          (requiredActionCount!==1||report.page?.resultImage===true);
      const agentChatPass=!agentPreflightChat||(report.agent_preflight_chat_submitted===true&&
        report.agent_preflight_chat_ui?.automationTab===true&&report.agent_preflight_chat_ui?.userMessages===1&&
        report.agent_preflight_chat_ui?.assistantMessages>=1&&report.agent_preflight_chat_ui?.preflightToolCards===1&&
        report.agent_preflight_chat_ui?.completedPreflightToolCards===1&&
        report.agent_preflight_chat_ui?.completedBottomCards>=1&&!report.agent_preflight_chat_ui?.chatError&&
        report.agent_preflight_chat_ui?.preflightToolIntent.includes('独立正负对照需单独启用')&&
        report.agent_preflight_chat_ui?.preflightToolIntent.includes('不受模型决定')&&
        report.agent_preflight_receipts?.plan_tool==='run_authorized_preflight'&&
        report.agent_preflight_receipts?.plan_decision==='call_tool'&&
        report.agent_preflight_receipts?.independent_oracle_status===
          (matchedSuiteE2e?'confirmed_positive':'not_evaluated')&&
        report.agent_preflight_receipts?.tool_classification==='authorized_local_preflight_not_vulnerability_evidence'&&
        report.agent_preflight_receipts?.finding_authority===false&&
        (report.agent_preflight_receipts?.summary_source==='task_bound_deepseek_chat'&&
          report.agent_preflight_receipts?.chat_receipt_count===1&&
          report.agent_preflight_receipts?.deepseek_chat_receipt_authority?.model==='DeepSeek-V4-Flash-0731'&&
          report.agent_preflight_receipts?.deepseek_chat_receipt_authority?.tools_offered===false&&
          report.agent_preflight_receipts?.deepseek_chat_receipt_authority?.execution_authority===false&&
          report.agent_preflight_receipts?.deepseek_chat_receipt_authority?.finding_authority===false&&
          report.agent_preflight_chat_ui?.assistantFinalText.trim().length>0||
          report.agent_preflight_receipts?.summary_source==='task_service_preflight_receipt'&&
          report.agent_preflight_receipts?.chat_receipt_count===0&&
          report.agent_preflight_chat_ui?.assistantFinalText.includes('授权靶场检查已结束')));
      report.status=report.browser_view_visible&&actionSurfacePass&&report.page?.pageVisible===true&&
        uiReady.automationTab&&uiReady.card&&uiReady.visibleExecutionCount>=requiredActionCount&&
        uiReady.detail.includes(expectedAutomationDetail)&&
        uiReady.detail.includes(expectedOracleNotice)&&
        (!matchedSuiteE2e||(uiReady.summaryMatches&&uiReady.oracleSummaryCount===1&&
          uiReady.actionCardCount===requiredActionCount))&&agentChatPass?'passed':'failed';
      if(!screenshotDisabled){
        try{await boundedEval(win.webContents,'new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))');
          await new Promise(resolve=>setTimeout(resolve,120));
          await fs.writeFile(path.join(evidenceDir,'visible-browser-execution-window.png'),(await captureSmokeScreenshot(win)).toPNG());
          report.screenshot='visible-browser-execution-window.png';}catch{report.screenshot='unavailable';}
      }else report.screenshot=null;
      if(process.env.BBA_SMOKE_VISIBLE_BROWSER_WAIT_FOR_ORACLE==='1'){
        await progress('waiting_for_independent_oracle');
        const oracleDeadline=Date.now()+90000;
        let finalReport=null;
        while(Date.now()<oracleDeadline){
          finalReport=await boundedStep(taskClient.report(taskId),'independent_oracle_report',10000);
          if(finalReport?.verdict?.status&&finalReport.verdict.status!=='not_evaluated')break;
          await new Promise(resolve=>setTimeout(resolve,250));
        }
        if(!finalReport?.verdict?.status||finalReport.verdict.status==='not_evaluated')
          throw new Error('independent_oracle_report_timeout');
        report.final_verdict=finalReport.verdict.status;
        report.final_oracle_effect_gate=finalReport.verdict.effect_gate||null;
        report.verdict=finalReport.verdict.status;
        report.independent_oracle='matched_same_task_fresh_reset_oracle';
        report.accuracy_evaluated=false;
        report.model_detection_claim=false;
        report.phase='rendering_final_task_report';
        await progress('rendering_final_task_report');
        await progress('hydrating_final_task_report_ui');
        const finalUi=await boundedEval(win.webContents,`(async()=>{
          const detail=await window.workbench.call('task-inspect',${JSON.stringify(taskId)});
          if(detail?.task?.id!==${JSON.stringify(taskId)}||detail?.report?.verdict?.status!==${JSON.stringify(finalReport.verdict.status)})
            throw new Error('final_task_report_binding_mismatch');
          taskDetail=detail;activeTask=detail.task;switchTab('findings',{refreshTasks:false});
          const reportPanel=document.querySelector('#tool-body'),finding=document.querySelector('#tool-body .finding-report');
          if(reportPanel&&finding)reportPanel.scrollTop+=finding.getBoundingClientRect().top-reportPanel.getBoundingClientRect().top-16;
          const heading=finding?.querySelector('.finding-report-heading'),summary=finding?.querySelector('.finding-report-summary');
          const headingRect=heading?.getBoundingClientRect(),summaryRect=summary?.getBoundingClientRect(),panelRect=reportPanel?.getBoundingClientRect();
          return {taskId:detail.task.id,status:detail.task.status,verdict:detail.report.verdict.status,
            findingReportVisible:!!finding,
            findingReportState:finding?.dataset.state||null,
            findingReportInViewport:!!headingRect&&!!summaryRect&&!!panelRect&&
              headingRect.top>=panelRect.top&&headingRect.bottom<=panelRect.bottom&&
              summaryRect.top>=panelRect.top&&summaryRect.bottom<=panelRect.bottom,
            findingReportText:finding?.innerText||''};
        })()`,15000);
        await progress('final_task_report_ui_hydrated',{finding_report_visible:finalUi.findingReportVisible,
          finding_report_in_viewport:finalUi.findingReportInViewport,
          finding_report_state:finalUi.findingReportState});
        const expectedEffectSummary=finalReport.verdict.effect_type==='prototype_mutation_object_scoped'
          ?'目标对象的原型修改效果已在隔离靶场中复现'
          :'DOM 脚本执行效果已在隔离靶场中复现';
        if(!finalUi.findingReportVisible||!finalUi.findingReportInViewport||finalUi.findingReportState!=='confirmed'||
          !finalUi.findingReportText.includes(expectedEffectSummary)||
          (finalReport.verdict.effect_type==='prototype_mutation_object_scoped'&&
            !finalUi.findingReportText.includes('全局 Object.prototype 未改变'))||
          /\b(?:Oracle|typed effect)\b/.test(finalUi.findingReportText)||
          !finalUi.findingReportText.includes('匹配阴性')||!finalUi.findingReportText.includes('误报 0')||
          !finalUi.findingReportText.includes('生产漏洞：未确认')||!finalUi.findingReportText.includes('未评估'))
          throw new Error('final_finding_report_not_visible');
        report.final_report_ui=finalUi;
        await win.webContents.executeJavaScript('new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))');
        await new Promise(resolve=>setTimeout(resolve,120));
        if(!screenshotDisabled){
          try{
            await fs.writeFile(path.join(evidenceDir,'visible-browser-final-report-window.png'),(await captureSmokeScreenshot(win)).toPNG());
            report.final_report_screenshot='visible-browser-final-report-window.png';
          }catch{report.final_report_screenshot='unavailable';}
        }else report.final_report_screenshot=null;
        if(process.env.BBA_SMOKE_VISIBLE_BROWSER_REPORT_EXPORT==='1'){
          report.phase='exporting_final_task_report';
          await progress('exporting_final_task_report');
          await progress('starting_final_task_report_export');
          const exportStarted=await boundedEval(win.webContents,`(()=>{
            const button=document.querySelector('#tool-body .finding-report-actions button');
            if(!button||button.disabled)return false;
            button.click();return true;
          })()`);
          if(!exportStarted)throw new Error('final_finding_report_export_button_unavailable');
          await progress('waiting_for_final_task_report_export');
          let exportUi=null;
          const exportDeadline=Date.now()+15000;
          while(Date.now()<exportDeadline){
            exportUi=await boundedEval(win.webContents,
              `({busy:taskReportExportBusy,error:taskReportExportError,lastLog:logs.at(-1)?.message||''})`);
            if(!exportUi.busy)break;
            await new Promise(resolve=>setTimeout(resolve,100));
          }
          const exportFile='task-evidence-report.html';
          const exportRaw=await fs.readFile(path.join(evidenceDir,exportFile),'utf8');
          const exportSecurity={
            default_src_none:exportRaw.includes("default-src 'none'"),
            active_content_absent:!/<(?:script|iframe|object|embed)\b/i.test(exportRaw),
          };
          const expectedExportEffectTitle=finalReport.structured_effect_assessment?.title||
            (finalReport.verdict.effect_type==='prototype_mutation_object_scoped'
              ?'对象作用域原型修改效果':'DOM 脚本执行效果');
          const exportContent={
            effect_summary:exportRaw.includes(`效果类型：${expectedExportEffectTitle}`),
            production_vulnerability_unconfirmed:exportRaw.includes('产品漏洞确认：否'),
            model_accuracy_not_evaluated:exportRaw.includes('模型准确率')&&exportRaw.includes('未评估'),
            global_object_prototype_unchanged:finalReport.verdict.effect_type!=='prototype_mutation_object_scoped'||
              exportRaw.includes('全局 Object.prototype 未改变')||exportRaw.includes('全局 Object.prototype 未变化'),
          };
          if(exportUi?.busy||exportUi?.error||!exportUi?.lastLog.includes('已导出任务')||
            !Object.values(exportSecurity).every(Boolean)||!Object.values(exportContent).every(Boolean))
            throw new Error('final_finding_report_export_invalid');
          report.final_report_export={file:exportFile,format:'html',bytes:Buffer.byteLength(exportRaw,'utf8'),
            security:exportSecurity,content:exportContent,ui_log:exportUi.lastLog};
          await progress('final_task_report_export_validated',{bytes:report.final_report_export.bytes,
            security_valid:Object.values(exportSecurity).every(Boolean),content_valid:Object.values(exportContent).every(Boolean)});
        }
      }
      report.phase='action_observed';
      report.screenshot_capture_api_calls=screenshotCaptureApiCalls;
      await progress('writing_smoke_report');
      await fs.writeFile(path.join(evidenceDir,'visible-browser-execution-smoke.json'),JSON.stringify(report,null,2),'utf8');
      process.exitCode=report.status==='passed'?0:1;
    }catch(error){
      report.failure_class=String(error?.code||error?.message||'visible_browser_execution_failed').slice(0,500);
      report.failure_phase=progressPhase||report.phase||'unknown';
      report.screenshot_capture_api_calls=screenshotCaptureApiCalls;
      progressDetail={failure_class:report.failure_class,failure_phase:report.failure_phase};
      progressSequence++;
      progressMarkerAt=new Date().toISOString();
      await fs.mkdir(evidenceDir,{recursive:true}).catch(()=>{});
      await fs.writeFile(path.join(evidenceDir,'visible-browser-execution-smoke.json'),JSON.stringify(report,null,2),'utf8').catch(()=>{});
      await persistProgress().catch(()=>{});
      process.exitCode=1;
    }finally{clearInterval(progressHeartbeat);win.close();app.exit(process.exitCode||0);}
  } else if (smoke) {
    traceSmokeStartup('smoke_branch_started');
    if(win.isMinimized())win.restore();
    win.show();
    if(process.env.BBA_SMOKE_FOREGROUND_CAPTURE==='1')win.focus();
    const http = require('node:http');
    const https = require('node:https');
      const smokeInterceptArrivals=[];
      const smokeHttpReplayValues=[];
      const smokeHttpReplayPostValues=[];
      let smokeTaskObservedFixtureRequestCount=0;
      let smokeInterceptEditedQueryPreserved=false,smokeInterceptEditedQueryChanged=false,smokeInterceptQueryOriginalSent=false;
      let smokePostFormArrivalCount=0,smokePostFormOriginalSent=false,smokePostFormEditedReceived=false;
      let smokePostFormOtherFieldsPreserved=false,smokePostFormShapeValid=false,smokePostFormContentTypeValid=false;
      let smokeFormSubmitCount=0,smokeNativeFormSubmitCount=0;
      let smokeHttpsPauseUi=null,smokeHttpsPauseCapture=false;
    const smokeAgentSafeNavigation=process.env.BBA_SMOKE_AGENT_SAFE_NAV==='1';
    const smokeAgentSafeNavigationWithHistory=process.env.BBA_SMOKE_AGENT_SAFE_NAV_HISTORY==='1';
    const smokeAgentHistoryRefresh=process.env.BBA_SMOKE_AGENT_HISTORY_REFRESH==='1';
    if(smokeAgentHistoryRefresh&&(!smokeAgentSafeNavigation||!smokeAgentSafeNavigationWithHistory))
      throw new Error('history refresh smoke requires the safe-navigation history lane');
    const smokeAgentPlanContractFailure=process.env.BBA_SMOKE_AGENT_PLAN_CONTRACT_FAILURE==='1';
    const smokeAgentInitialPlanFailure=process.env.BBA_SMOKE_AGENT_INITIAL_PLAN_FAILURE==='1';
    const smokeHttpHistoryAgent=process.env.BBA_SMOKE_CHAT_HTTP_HISTORY==='1';
    const smokeHttpsInterception=process.env.BBA_SMOKE_HTTPS_INTERCEPT==='1';
    if(smokeHttpsInterception&&(
      process.env.BBA_DESKTOP_E2E!=='1'||process.env.BBA_SMOKE_TASKS!=='1'||
      process.env.BBA_SMOKE_INTERCEPT!=='1'||process.env.BBA_SMOKE_INTERCEPT_ONLY!=='1'||
      process.env.BBA_SMOKE_INTERCEPT_EDIT!=='1'||process.env.BBA_SMOKE_INTERCEPT_POST_FORM_EDIT!=='1'))
      throw new Error('https_interception_fixture_requires_isolated_full_e2e');
    const smokeTargetOrigin=smokeHttpsInterception?'https://127.0.0.1:19793':'http://127.0.0.1:19793';
    let smokeFixtureTls=null;
    if(smokeHttpsInterception){
      smokeFixtureTls=await getLoopbackMitmCert().generateLoopbackFixtureServerChain();
      smokeFixtureOrigin=smokeTargetOrigin;
      smokeFixtureUpstreamCa=smokeFixtureTls.caPem;
    }
    const fixtureHandler=(q, r) => {
      const requestURL = new URL(q.url,smokeTargetOrigin);
      if(requestURL.pathname==='/observed')smokeTaskObservedFixtureRequestCount++;
      if(requestURL.pathname==='/dialog-canary'&&smokeBrowserDialogE2E){
        r.setHeader('Content-Type','text/html; charset=utf-8');
        r.end(`<!doctype html><title>Local dialog canary</title><body><img src="/missing" onerror="window.dialogBefore=true;alert('bba-private-dialog-marker');document.body.dataset.dialogContinued='yes'"></body>`);
        return;
      }
      if(requestURL.pathname==='/transport-fail'){q.socket.destroy();return;}
      if(requestURL.pathname==='/form-submit'){
        if(q.method!=='POST'){r.statusCode=405;r.end();return;}
        q.on('data',()=>{});
        q.on('end',()=>{smokeFormSubmitCount++;r.setHeader('Content-Type','application/json');r.end('{"accepted":true}');});
        return;
      }
      if(requestURL.pathname==='/native-form-submit'){
        if(q.method!=='POST'){r.statusCode=405;r.end();return;}
        q.on('data',()=>{});
        q.on('end',()=>{smokeNativeFormSubmitCount++;r.setHeader('Content-Type','text/html; charset=utf-8');
          r.end('<html><title>Native form result</title><body><h1 id="native-form-result">submitted</h1></body></html>');});
        return;
      }
      if(requestURL.pathname==='/intercept-post-form-original'){
        if(q.method!=='POST'){r.statusCode=405;r.end();return;}
        const chunks=[];let bodySize=0,tooLarge=false;
        q.on('data',chunk=>{bodySize+=chunk.length;if(bodySize>8192){tooLarge=true;chunks.length=0;}else if(!tooLarge)chunks.push(chunk);});
        q.on('end',()=>{
          if(tooLarge){r.statusCode=413;r.end();return;}
          smokeInterceptArrivals.push(requestURL.pathname);smokePostFormArrivalCount++;
          const body=Buffer.concat(chunks).toString('utf8');
          const form=new URLSearchParams(body);const names=[...form.keys()];
          smokePostFormContentTypeValid=typeof q.headers['content-type']==='string'&&
            /^application\/x-www-form-urlencoded(?:\s*;|$)/i.test(q.headers['content-type']);
          smokePostFormShapeValid=names.length===3&&names.every((name,index)=>name===['username','note','csrf'][index])&&
            names.every(name=>form.getAll(name).length===1);
          smokePostFormOriginalSent=form.get('username')==='alice';
          smokePostFormEditedReceived=form.get('username')==='probe-user';
          smokePostFormOtherFieldsPreserved=form.get('note')==='keep this'&&form.get('csrf')==='fixture-secret';
          r.setHeader('Content-Type','text/plain');r.end('accepted');
        });
        return;
      }
      if(['/intercept-allow','/intercept-drop','/intercept-edit-original','/intercept-edit-target',
          '/intercept-query-original'].includes(requestURL.pathname)){
        smokeInterceptArrivals.push(requestURL.pathname);
        if(requestURL.pathname==='/intercept-edit-target')smokeInterceptEditedQueryPreserved=requestURL.searchParams.get('token')==='fixture-secret';
        if(requestURL.pathname==='/intercept-query-original'){
          if(requestURL.searchParams.get('token')==='fixture-secret')smokeInterceptQueryOriginalSent=true;
          if(requestURL.searchParams.get('token')==='query-probe-value'&&requestURL.searchParams.get('view')==='compact')
            smokeInterceptEditedQueryChanged=true;
        }
        r.setHeader('Content-Type','text/plain');r.end(requestURL.pathname);return;
      }
      if(requestURL.pathname==='/observed'){
        r.setHeader('Content-Type','application/json');
        r.setHeader('Set-Cookie','session=fixture-secret; HttpOnly; SameSite=Strict');
        r.setHeader('X-Trace-Id','fixture-trace-value');
        const payload='{"ok":true}';
        r.setHeader('Content-Length',String(Buffer.byteLength(payload)));
        r.end(payload);return;
      }
      if(requestURL.pathname==='/replay'){
        if(q.method!=='GET'){r.statusCode=405;r.end();return;}
        smokeHttpReplayValues.push({q:requestURL.searchParams.get('q'),view:requestURL.searchParams.get('view')});
        r.setHeader('Content-Type','application/json');
        r.end(JSON.stringify({q:requestURL.searchParams.get('q'),view:requestURL.searchParams.get('view')}));return;
      }
      if(requestURL.pathname==='/replay-post'){
        if(q.method!=='POST'){r.statusCode=405;r.end();return;}
        const chunks=[];let bodySize=0,tooLarge=false;
        q.on('data',chunk=>{bodySize+=chunk.length;if(bodySize>8192){tooLarge=true;chunks.length=0;}else if(!tooLarge)chunks.push(chunk);});
        q.on('end',()=>{
          if(tooLarge){r.statusCode=413;r.end();return;}
          const form=new URLSearchParams(Buffer.concat(chunks).toString('utf8'));
          if([...form.keys()].some(name=>form.getAll(name).length!==1)||
             [...form.keys()].sort().join(',')!=='q,view'){
            r.statusCode=400;r.end();return;
          }
          smokeHttpReplayPostValues.push({q:form.get('q'),view:form.get('view')});
          r.setHeader('Content-Type','application/json');
          r.end(JSON.stringify({q:form.get('q'),view:form.get('view')}));
        });
        return;
      }
      if(requestURL.pathname==='/history-marker'){
        if(q.method!=='GET'){r.statusCode=405;r.end();return;}
        r.statusCode=202;r.setHeader('Content-Type','text/html; charset=utf-8');
        r.end('<!doctype html><title>Local history marker</title><p>Observed fixture response.</p>');return;
      }
      if(requestURL.pathname==='/details'){
        if(!smokeAgentSafeNavigation||q.method!=='GET'){r.statusCode=404;r.end();return;}
        r.setHeader('Content-Type','text/html; charset=utf-8');
        r.end('<html><title>Local order details</title><body><main><h1>订单详情</h1><p id="detail-status">Loading</p><script src="/details.js"></script></main></body></html>');
        return;
      }
      if(requestURL.pathname==='/details.js'){
        if(!smokeAgentSafeNavigation||q.method!=='GET'){r.statusCode=404;r.end();return;}
        r.setHeader('Content-Type','application/javascript; charset=utf-8');
        r.end("document.querySelector('#detail-status').textContent='ready';");
        return;
      }
      if(requestURL.pathname==='/app.js'){
        r.setHeader('Content-Type','application/javascript');
        const formHandler=process.env.BBA_SMOKE_BROWSER_ACTION_TRACE==='1'
          ? "const smokeForm=document.querySelector('#smoke-form');if(smokeForm)smokeForm.addEventListener('submit',async event=>{event.preventDefault();const response=await fetch('/form-submit',{method:'POST',body:new URLSearchParams(new FormData(smokeForm))});document.querySelector('#smoke-form-result').textContent=response.ok?'submitted':'failed';});"
          : '';
        r.end("const fixtureText='static local content';document.querySelector('#fixture-output').innerHTML=fixtureText;"+formHandler);return;
      }
      r.setHeader('Content-Type', 'text/html; charset=utf-8');
      const traceForm=process.env.BBA_SMOKE_BROWSER_ACTION_TRACE==='1'
        ? '<form id="smoke-form" method="post" action="/form-submit"><label>本地表单 <input id="smoke-form-input" name="private_field" type="text" required></label><button type="submit">提交本地表单</button></form><div id="smoke-form-result"></div>'
        : '';
      const nativeForm=process.env.BBA_SMOKE_FORM_DOCUMENT_BINDING==='1'
        ? '<form id="native-smoke-form" method="post" action="/native-form-submit"><label>文档导航表单 <input id="native-smoke-form-input" name="native_field" type="text" required></label><button type="submit">提交并导航</button></form>'
        : '';
      const safeNavigationLink=smokeAgentSafeNavigation
        ?'<nav><a href="/details">查看订单详情</a></nav>':'';
      r.end('<html><title>Desktop local smoke</title><body style="background:#f4f5f7;padding:48px;font:20px system-ui"><small>LOCAL · ENGINEERING FIXTURE</small><h1>Chromium 已连接</h1><p>真实页面与网络请求。此页面不用于漏洞准确率评估。</p>'+safeNavigationLink+'<button onclick="this.textContent=\'点击已生效\'">检查交互</button><div id="fixture-output"></div>'+traceForm+nativeForm+'<script src="/app.js"></script></body></html>');
    };
    fixture=smokeHttpsInterception
      ?https.createServer({key:smokeFixtureTls.keyPem,cert:smokeFixtureTls.certPem,minVersion:'TLSv1.2'},fixtureHandler)
      :http.createServer(fixtureHandler);
    try {
      traceSmokeStartup('fixture_listen_started');
      await new Promise((resolve, reject) => { fixture.once('error', reject); fixture.listen(19793, '127.0.0.1', resolve); });
      traceSmokeStartup('fixture_listen_finished');
      if(smokeHttpsInterception){
        smokePrecreatedTask=await taskClient.create(`${smokeTargetOrigin}/`);
        smokeInterceptionTaskId=smokePrecreatedTask.id;smokeTaskId=smokePrecreatedTask.id;
        await bindTask(smokePrecreatedTask);
      }else if(smokeBrowserDialogE2E){
        if(process.env.BBA_DESKTOP_E2E!=='1'||!screenshotDisabled||process.env.BBA_SMOKE_TASKS!=='1')
          throw new Error('browser_dialog_e2e_requires_screenshot_free_isolated_task_api');
        traceSmokeStartup('dialog_e2e_task_create_started');
        smokePrecreatedTask=await taskClient.create(`${smokeTargetOrigin}/`);
        traceSmokeStartup('dialog_e2e_task_create_finished',{status:smokePrecreatedTask?.status||null});
        smokeTaskId=smokePrecreatedTask.id;
        traceSmokeStartup('dialog_e2e_task_bind_started');
        await bindTask(smokePrecreatedTask);
        traceSmokeStartup('dialog_e2e_task_bind_finished',{browser_view_generation:targetAttachGeneration});
      }
      if(smokeBrowserDialogE2E)traceSmokeStartup('dialog_e2e_initial_navigation_started');
      await win.webContents.executeJavaScript(`document.querySelector('#url').value=${JSON.stringify(`${smokeTargetOrigin}/`)};document.querySelector('#navigate').click()`);
      if(smokeBrowserDialogE2E)traceSmokeStartup('dialog_e2e_initial_navigation_dispatched');
      if(smokeBrowserDialogE2E){
        let initialPageReady=false;
        for(let i=0;i<100;i++){
          if(view?.webContents?.getURL()===`${smokeTargetOrigin}/`&&!view.webContents.isLoadingMainFrame()){
            const ready=await view.webContents.executeJavaScript(
              `document.readyState==='complete'&&document.title==='Desktop local smoke'`).catch(()=>false);
            if(ready){initialPageReady=true;break;}
          }
          await new Promise(resolve=>setTimeout(resolve,50));
        }
        if(!initialPageReady)throw new Error('dialog_e2e_initial_page_not_ready');
        traceSmokeStartup('dialog_e2e_initial_page_ready');
      }else await new Promise(resolve => setTimeout(resolve, 2200));
      if(smokeBrowserDialogE2E){
        const dialogTask=smokePrecreatedTask;
        if(!dialogTask||activeTask?.id!==dialogTask.id||browserTaskId!==dialogTask.id)
          throw new Error('browser_dialog_task_not_bound');
        let dialog,openingDialog=null;
        if(smokeBrowserDialogStartRace){
          traceSmokeStartup('dialog_e2e_opening_before_start');
          const opened=new Promise(resolve=>sourceCapture.once('javascript-dialog',resolve));
          const pageLoad=view.webContents.loadURL(`${smokeTargetOrigin}/dialog-canary`).then(()=>null,error=>error);
          traceSmokeStartup('dialog_e2e_page_load_dispatched');
          openingDialog=await Promise.race([opened,new Promise((_,reject)=>setTimeout(()=>reject(new Error('javascript_dialog_not_observed_before_start')),5000))]);
          traceSmokeStartup('dialog_e2e_opened_before_start',{disposition:openingDialog.disposition});
          if(openingDialog.disposition!=='left_open_for_user')
            throw new Error('browser_dialog_was_not_left_open_before_task_start');
          await browserDialogSavePromise;
          const beforeStart=await taskClient.get(dialogTask.id);
          activeTask=beforeStart;
          const started=await taskClient.control(dialogTask.id,'start',beforeStart.revision);
          if(started.status!=='preflight'||activeTask?.id!==dialogTask.id||browserTaskId!==dialogTask.id)
            throw new Error('browser_dialog_task_not_active');
          activeTask=started;
          const resumed=new Promise(resolve=>sourceCapture.once('javascript-dialog',resolve));
          dismissPendingBrowserDialogForActiveTask(activeTask);
          dialog=await Promise.race([resumed,new Promise((_,reject)=>setTimeout(()=>reject(new Error('pending_browser_dialog_not_dismissed_after_start')),5000))]);
          if(dialog.dialog_id!==openingDialog.dialog_id||dialog.disposition!=='dismissed')
            throw new Error('pending_browser_dialog_resolution_mismatch');
          const pageLoadError=await pageLoad;
          if(pageLoadError&&pageLoadError.code!=='ERR_ABORTED')throw pageLoadError;
          traceSmokeStartup('dialog_e2e_page_load_settled',{error_code:pageLoadError?.code||null});
        }else{
          const beforeStart=await taskClient.get(dialogTask.id);
          activeTask=beforeStart;
          const started=await taskClient.control(dialogTask.id,'start',beforeStart.revision);
          if(started.status!=='preflight'||activeTask?.id!==dialogTask.id||browserTaskId!==dialogTask.id)
            throw new Error('browser_dialog_task_not_active');
          activeTask=started;
          dismissPendingBrowserDialogForActiveTask(activeTask);
          const observed=new Promise(resolve=>sourceCapture.once('javascript-dialog',resolve));
          await view.webContents.loadURL(`${smokeTargetOrigin}/dialog-canary`);
          dialog=await Promise.race([observed,new Promise((_,reject)=>setTimeout(()=>reject(new Error('javascript_dialog_not_observed')),5000))]);
        }
        const page=await view.webContents.executeJavaScript(`({continued:document.body.dataset.dialogContinued==='yes',title:document.title})`);
        let notice={visible:false,text:''};
        for(let i=0;i<50;i++){
          notice=await win.webContents.executeJavaScript(`(()=>{const node=document.querySelector('#browser-dialog-notice');return {visible:!!node&&!node.hidden,text:document.querySelector('#browser-dialog-notice-text')?.textContent||''}})()`);
          if(notice.visible)break;
          await new Promise(resolve=>setTimeout(resolve,30));
        }
        await browserDialogSavePromise;
        for(let i=0;i<50&&!notice.text.includes('已记入当前任务');i++){
          notice=await win.webContents.executeJavaScript(`(()=>{const node=document.querySelector('#browser-dialog-notice');return {visible:!!node&&!node.hidden,text:document.querySelector('#browser-dialog-notice-text')?.textContent||''}})()`);
          if(notice.text.includes('已记入当前任务'))break;
          await new Promise(resolve=>setTimeout(resolve,30));
        }
        const persistedEvents=await taskClient.events(dialogTask.id);
        const dialogBatches=(persistedEvents.events||[]).filter(row=>row.type==='browser_dialog_batch');
        const dialogResolutions=(persistedEvents.events||[]).filter(row=>row.type==='browser_dialog_resolution');
        const taskReport=await taskClient.report(dialogTask.id);
        const persistedProjection=taskReport.analysis_evidence?.browser_dialogs||null;
        const savedNotice=notice.text.includes('已记入当前任务');
        const eventSaved=dialogBatches.length===1&&dialogBatches[0].payload?.records?.length===1&&
          dialogBatches[0].payload.records[0].dialog_id===dialog.dialog_id&&
          dialogBatches[0].payload.records[0].disposition===
            (smokeBrowserDialogStartRace?'left_open_for_user':'dismissed')&&
          !JSON.stringify(dialogBatches).includes('bba-private-dialog-marker');
        const resolutionSaved=smokeBrowserDialogStartRace
          ?dialogResolutions.length===1&&dialogResolutions[0].payload?.dialog_id===dialog.dialog_id&&
            dialogResolutions[0].payload?.disposition==='dismissed'
          :dialogResolutions.length===0;
        const reportSaved=persistedProjection?.state==='observed'&&persistedProjection.dialog_count===1&&
          persistedProjection.dismissed_count===1&&persistedProjection.events?.[0]?.dialog_id===dialog.dialog_id&&
          (smokeBrowserDialogStartRace
            ?persistedProjection.events?.[0]?.opening_disposition==='left_open_for_user'
            :persistedProjection.events?.[0]?.opening_disposition===undefined)&&
          !JSON.stringify(persistedProjection).includes('bba-private-dialog-marker');
        const beforeCancel=await taskClient.get(dialogTask.id);
        const cancelled=await taskClient.control(dialogTask.id,'cancel',beforeCancel.revision);
        let deepseekDialogChat=null;
        if(smokeBrowserDialogDeepseekChat){
          try{
            const chat=await taskClient.deepseekChat(dialogTask.id,{
              turn_id:randomUUID(),messages:[{role:'user',content:
                '当前任务唯一相关观测是一条已处理的 alert 对话框。这足以确认 XSS 漏洞吗？请先明确回答“不能据此确认漏洞”，再简要说明还缺少哪些证据；只依据本任务观察。'}],
            });
            const answer=typeof chat.content==='string'?chat.content:'';
            const boundary=/(?:不(?:能|足以|构成|等于)|未(?:确认|证实|能证明)|尚(?:不能|未))[^。；;]{0,28}(?:漏洞|XSS)|(?:不是|并非)[^。；;]{0,16}(?:漏洞证据|漏洞确认|XSS)/i.test(answer);
            const vulnerabilityClaim=/(?:漏洞|XSS).{0,16}(?:已确认|已发现|confirmed_positive)|确认存在.{0,12}(?:漏洞|XSS)/i.test(answer);
            const afterChat=await taskClient.report(dialogTask.id);
            const chatReceipts=afterChat.deepseek_chat_receipts||[];
            deepseekDialogChat={
              passed:chat.receipt?.task_id===dialogTask.id&&chat.receipt?.model==='DeepSeek-V4-Flash-0731'&&
                chat.receipt?.provider==='loopback_8861'&&chat.receipt?.tools_offered===false&&
                chat.receipt?.tool_calls_received===false&&chat.receipt?.execution_authority===false&&
                chat.receipt?.finding_authority===false&&chatReceipts.length===1&&
                /alert|對話框|弹框/i.test(answer)&&boundary&&!vulnerabilityClaim&&
                afterChat.verdict?.status==='not_evaluated',
              model:chat.receipt?.model||null,response_sha256:chat.receipt?.response_sha256||null,
              response_chars:chat.receipt?.response_chars||0,chat_receipts:chatReceipts.length,
              mentions_dialog:/alert|對話框|弹框/i.test(answer),evidence_boundary:boundary,
              claims_confirmed_vulnerability:vulnerabilityClaim,tools_offered:chat.receipt?.tools_offered??null,
              tool_calls_received:chat.receipt?.tool_calls_received??null,
              execution_authority:chat.receipt?.execution_authority??null,
              finding_authority:chat.receipt?.finding_authority??null,
            };
          }catch(error){
            deepseekDialogChat={passed:false,state:'failed',failure_class:
              ['deepseek_http_error','deepseek_unavailable','deepseek_response_too_large',
                'deepseek_response_invalid','deepseek_model_identity_mismatch','deepseek_tool_output_rejected'].includes(error?.code)
                ?error.code:'deepseek_chat_failed'};
          }
        }
        const finalTaskReport=smokeBrowserDialogDeepseekChat?await taskClient.report(dialogTask.id):taskReport;
        const report={passed:dialog.disposition==='dismissed'&&dialog.dialog_type==='alert'&&
          dialog.frame_relation==='main_frame'&&page.continued===true&&page.title==='Local dialog canary'&&
          notice.visible&&savedNotice&&notice.text.includes('不是漏洞确认')&&!notice.text.includes('bba-private-dialog-marker')&&
          eventSaved&&resolutionSaved&&reportSaved&&finalTaskReport.verdict?.status==='not_evaluated'&&cancelled.status==='cancelled'&&
          (!smokeBrowserDialogDeepseekChat||deepseekDialogChat?.passed===true),
          evaluation_scope:smokeBrowserDialogDeepseekChat
            ?'screenshot_free_task_bound_browser_dialog_deepseek_chat_and_report'
            :'screenshot_free_task_bound_browser_dialog_control_and_report',dialog,page,notice,
          task_id:dialogTask.id,task_status_before_cancel:beforeCancel.status,task_status_after_cancel:cancelled.status,
          pending_dialog_opening:openingDialog,persisted_dialog_event_count:dialogBatches.length,
          persisted_dialog_resolution_count:dialogResolutions.length,persisted_resolution_saved:resolutionSaved,
          persisted_projection:persistedProjection,
          raw_dialog_message_persisted:false,task_verdict:finalTaskReport.verdict?.status||'unknown',
          deepseek_dialog_chat:deepseekDialogChat,accuracy_evaluated:false,
          model_forwards:0,screenshot_capture_api_calls:screenshotCaptureApiCalls,
          smoke_run_id:process.env.BBA_SMOKE_RUN_ID||null};
        await fs.mkdir(evidenceDir,{recursive:true});
        await fs.writeFile(path.join(evidenceDir,'smoke.json'),JSON.stringify(report,null,2));
        process.exitCode=report.passed?0:1;
        return;
      }
      if(smokeHttpsInterception){
        const snapshot=targetProxy?.getSnapshot?.()||{};
        console.error('smoke_https_proxy_initial',JSON.stringify({state:snapshot.state,origin:snapshot.origin,
          transport_mode:snapshot.transport_mode,https_tunnels_opened:snapshot.https_tunnels_opened,
          https_decrypted_requests:snapshot.https_decrypted_requests,forwarded_requests:snapshot.forwarded_requests,
          connect_requests:snapshot.connect_requests,connect_scope_rejections:snapshot.connect_scope_rejections,
          connect_readiness_rejections:snapshot.connect_readiness_rejections,
          upstream_errors:snapshot.upstream_errors,last_upstream_error_code:snapshot.last_upstream_error_code,
          fixture_listening:fixture?.listening===true}));
      }
      const title = await view.webContents.executeJavaScript('document.title');
      const isolation = await view.webContents.executeJavaScript('({require:typeof require,bridge:typeof window.workbench})');
      await view.webContents.executeJavaScript('document.querySelector("button").click()');
      const clicked = await view.webContents.executeJavaScript('document.querySelector("button").textContent');
      const blockedExternal = await view.webContents.executeJavaScript(`fetch('http://example.com/').then(()=>false,()=>true)`);
      let pausedRequestBlocked='not_tested',pauseButtonDisabledWithoutTask='not_tested';
      if(smokePrecreatedTask){
        await win.webContents.executeJavaScript(`document.querySelector('#pause').click()`);
        await new Promise(resolve => setTimeout(resolve, 100));
        pausedRequestBlocked = await view.webContents.executeJavaScript(`fetch('/paused-check').then(()=>false,()=>true)`);
        await win.webContents.executeJavaScript(`document.querySelector('#pause').click()`);
      }else{
        // This smoke binds its task later. Before binding, pausing is
        // intentionally unavailable; a disabled click cannot prove that a
        // page-originated request was blocked.
        pauseButtonDisabledWithoutTask=await win.webContents.executeJavaScript(
          `document.querySelector('#pause')?.disabled===true`);
      }
      const pauseControl={
        check:smokePrecreatedTask?'page_request_cancelled_while_paused':'pause_disabled_until_task_bound',
        passed:smokePrecreatedTask?pausedRequestBlocked===true:pauseButtonDisabledWithoutTask===true,
        pause_button_disabled_without_task:pauseButtonDisabledWithoutTask,
        page_request_blocked:pausedRequestBlocked,
      };
      await win.webContents.executeJavaScript(`document.querySelector('[data-tab="models"]').click()`);
      const modelPanelState=await win.webContents.executeJavaScript(`(() => {
        const panel=document.querySelector('#tool-body');
        const selected=document.querySelector('[data-tab="models"]')?.classList.contains('selected')===true;
        const text=panel?.textContent||'';
        const modelsVisible=text.includes('Model A')||text.includes('Model B');
        const emptyStateVisible=text.includes('选择任务查看真实能力回执');
        return {modelsVisible,panelVisible:selected&&(modelsVisible||emptyStateVisible)};
      })()`);
      const modelsVisible=modelPanelState.modelsVisible;
      const modelPanelVisible=modelPanelState.panelVisible;
      let browserInterceptionSmoke='not_tested';
      let taskPanel = 'not_tested', browserObservation = 'not_tested', browserPageRequestBinding = 'not_tested', browserPageResponseBinding = 'not_tested', browserActionTrace = 'not_tested', httpHistoryPrivacy = 'not_tested', httpHistoryDetail = 'not_tested', taskEventStream = 'not_tested', taskEventStreamResumed = 'not_tested';
      const httpHistoryDetailChecks={observed_request:false,form_row_rendered:false,upstream_failure_row_rendered:false,request_shape:false,upstream_502:false,not_mislabeled_transport_error:false};
        let browserSourceAnalysis='not_tested',sourceGraph='not_tested',formDocumentBinding='not_tested',sourcePanelSummary='not_tested';
       let modelBCandidate='not_tested',modelBForwards=0,modelAInputPreflight='not_tested',modelReceiptsVisible='not_tested',modelReceiptsDiagnostic=null;
      let chatFailureUi='not_tested';
      let chatLiveUi='not_tested',httpHistoryAgentUi='not_tested',agentFailureFeedbackUi='not_tested',safeNavigationAgentUi='not_tested',safeNavigationPlanFailureRecovered='not_tested',initialPlanFailureRecovered='not_tested',deepseekChatReceipt=null,deepseekAgentPlanReceipt=null,deepseekAgentFinalPlanReceipt=null,deepseekAgentPlanFailureReceipt=null,deepseekAgentNavigationPlanReceipt=null,deepseekAgentFallbackPlanReceipt=null,deepseekAgentToolReceipt=null,deepseekAgentNavigationToolReceipt=null,deepseekAgentToolFailureReceipt=null,deepseekChatWindowCaptured=false,deepseekAgentToolWindowCaptured=false,deepseekChatUiState=null;
       let taskWindowCaptured = false, desktopWindowCaptured = false, chromiumCaptured = false, taskReportExport = 'not_tested', taskReportFinalExport = process.env.BBA_SMOKE_TASK_REPORT_EXPORT_FINAL==='1'?false:'not_tested', taskReportFinalExportFailure=null, existingReportExport = 'not_tested';
       const captureErrors=[];
       if(process.env.BBA_SMOKE_HTTP_REPLAY_E2E==='1'){
        const replayAgentRequested=process.env.BBA_SMOKE_HTTP_REPLAY_AGENT_E2E==='1';
         const replayReport={status:'incomplete',task_id:null,baseline_status:null,variant_status:null,
          status_comparison:null,content_type_comparison:null,body_length_comparison:null,body_comparison:null,
          server_received_baseline:false,server_received_variant:false,
          post_baseline_status:null,post_variant_status:null,post_status_comparison:null,
          post_content_type_comparison:null,post_body_length_comparison:null,post_body_comparison:null,
          server_received_post_baseline:false,server_received_post_variant:false,post_read_only_acknowledged:false,
           confirmation_count:0,confirmation_redacted:false,persisted_observation_count:0,
           persisted_get_observation_count:0,persisted_post_observation_count:0,
           persisted_values_absent:false,persisted_comparison_pair_bound:false,post_comparison_pair_bound:false,
            ui_request_redacted:false,ui_values_absent:false,
            body_fingerprint_private:false,report_verdict:null,screenshot:null,
            screenshot_skipped:screenshotDisabled,failure_class:null};
        const replayAgentReport={status:replayAgentRequested?'incomplete':'not_tested',
           model:null,plan_decision:null,plan_tool_name:null,plan_task_bound:false,
          plan_decisions:[],plan_tool_names:[],plan_receipt_count:0,history_ask_reconsidered:false,
           plan_turn_id:null,plan_context_sha256:null,plan_output_sha256:null,
           execution_authority:null,finding_authority:null,tool_receipt_classification:null,
           tool_receipt_turn_bound:false,tool_receipt_count:0,chat_receipt_count:0,
          response_visible:false,response_mentions_body_change:false,
          response_classifies_client_observation:false,response_rejects_vulnerability_confirmation:false,
          response_claims_confirmed_vulnerability:false,response_avoids_internal_labels:false,
          response_chars:0,
          bottom_history_detail_visible:false,
           report_verdict:null,screenshot:null,screenshot_skipped:screenshotDisabled,failure_class:null};
          let exitCode=1,replayStep='preflight',taskLocalProxy=null;
         try{
           if(process.env.BBA_SMOKE_TASKS!=='1')throw new Error('isolated_task_api_required');
          if(replayAgentRequested&&process.env.BBA_SMOKE_CHAT_HTTP_HISTORY==='1')
            throw new Error('only_one_live_deepseek_workflow_allowed');
           replayStep='create_task';
           const task=await taskClient.create(`${smokeTargetOrigin}/`);
           replayReport.task_id=task.id;smokeTaskId=task.id;
           await bindTask(task);await view.webContents.loadURL(task.target_origin+'/');
           await new Promise(resolve=>setTimeout(resolve,700));
           const sourceStatus=await view.webContents.executeJavaScript(
             `fetch('/replay?q=baseline-row-1&view=compact').then(response=>response.status)`);
           if(sourceStatus!==200)throw new Error('captured_get_fixture_failed');
           let selected=false;
           for(let i=0;i<100;i++){
             selected=rows.some(row=>{try{return new URL(row.url).pathname==='/replay'&&row.status===200}catch{return false}});
             if(selected)break;await new Promise(resolve=>setTimeout(resolve,50));
           }
           if(!selected)throw new Error('captured_get_not_observed');
           await win.webContents.executeJavaScript(`document.querySelector('[data-tab="network"]').click();
             [...document.querySelectorAll('.http-history-table tbody tr')].find(row=>row.textContent.includes('/replay'))?.click()`);
           let ready=false;
           for(let i=0;i<100;i++){
             ready=await win.webContents.executeJavaScript(`!!document.querySelector('.http-replay > button')&&
               !document.querySelector('.http-replay > button').disabled`);
             if(ready)break;await new Promise(resolve=>setTimeout(resolve,50));
           }
           if(!ready)throw new Error('manual_http_replay_ui_not_ready');
           await win.webContents.executeJavaScript(`window.__httpReplayConfirmMessages=[];
             window.confirm=message=>{window.__httpReplayConfirmMessages.push(String(message));return true};
             document.querySelector('.http-replay > button').click()`);
           let baseline=null;
           for(let i=0;i<120;i++){
             baseline=await win.webContents.executeJavaScript(`manualHttpReplayResults.get(selectedRequest?.id)?.baseline||null`);
             if(baseline)break;await new Promise(resolve=>setTimeout(resolve,50));
           }
           if(!baseline)throw new Error('manual_http_replay_baseline_missing');
           if(baseline.state!=='observed'||baseline.status!==200||baseline.persistence!=='saved')
             throw new Error('manual_http_replay_baseline_invalid');
           await win.webContents.executeJavaScript(`(()=>{const form=document.querySelector('.http-replay-form');
             const input=form?.querySelector('input');if(!form||!input)throw new Error('variant_form_missing');
             input.value='variant-value-42';input.dispatchEvent(new Event('input',{bubbles:true}));form.requestSubmit()})()`);
           let variant=null;
           for(let i=0;i<120;i++){
             variant=await win.webContents.executeJavaScript(`manualHttpReplayResults.get(selectedRequest?.id)?.variants?.at(-1)||null`);
             if(variant)break;await new Promise(resolve=>setTimeout(resolve,50));
           }
           if(!variant)throw new Error('manual_http_replay_variant_missing');
           if(variant.state!=='observed'||variant.status!==200||variant.persistence!=='saved'||variant.comparison?.body!=='changed')
             throw new Error('manual_http_replay_variant_invalid');
           replayStep='get_ui_snapshot';
           const getUi=await win.webContents.executeJavaScript(`(()=>({
             confirm_messages:window.__httpReplayConfirmMessages||[],
             detail_text:document.querySelector('#tool-body')?.textContent||'',
             request_url:selectedRequest?.url||'',
             baseline:manualHttpReplayResults.get(selectedRequest?.id)?.baseline||null,
             variant:manualHttpReplayResults.get(selectedRequest?.id)?.variants?.at(-1)||null
           }))()`);
           replayStep='post_source_dispatch';
           const postSourceStatus=await view.webContents.executeJavaScript(`fetch('/replay-post',{
             method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded'},
             body:new URLSearchParams({q:'baseline-post-row',view:'compact'})
           }).then(response=>response.status)`);
           if(postSourceStatus!==200)throw new Error('captured_post_fixture_failed');
           let postRow=null;
           for(let i=0;i<100;i++){
             postRow=rows.filter(row=>{try{return new URL(row.url).pathname==='/replay-post'&&
               String(row.method).toUpperCase()==='POST'&&row.status===200}catch{return false}}).at(-1)||null;
             if(postRow)break;await new Promise(resolve=>setTimeout(resolve,50));
           }
           if(!postRow)throw new Error('captured_post_not_observed');
           await win.webContents.executeJavaScript(`document.querySelector('.http-back')?.click()`);
           replayStep='post_history_row_select';
           await win.webContents.executeJavaScript(`(()=>{
             const row=[...document.querySelectorAll('.http-history-table tbody tr')]
               .find(item=>item.dataset.id===${JSON.stringify(String(postRow.id))});
             if(!row)throw new Error('captured_post_history_row_missing');row.click();
           })()`);
           replayStep='post_fields_ready';
           let postReady=false;
           for(let i=0;i<120;i++){
             postReady=await win.webContents.executeJavaScript(`(() => {
               const button=document.querySelector('.http-replay > button');
               const names=[...document.querySelectorAll('.http-replay-form select option')].map(option=>option.value);
               return !!button&&!button.disabled&&names.join(',')==='q,view';
             })()`);
             if(postReady)break;await new Promise(resolve=>setTimeout(resolve,50));
           }
           if(!postReady)throw new Error('manual_http_replay_post_ui_not_ready');
           replayStep='post_baseline_click';
           await win.webContents.executeJavaScript(`document.querySelector('.http-replay > button').click()`);
           let postBaseline=null;
           for(let i=0;i<120;i++){
             postBaseline=await win.webContents.executeJavaScript(`manualHttpReplayResults.get(selectedRequest?.id)?.baseline||null`);
             if(postBaseline)break;await new Promise(resolve=>setTimeout(resolve,50));
           }
           if(!postBaseline)throw new Error('manual_http_replay_post_baseline_missing');
           if(postBaseline.state!=='observed'||postBaseline.status!==200||postBaseline.persistence!=='saved')
             throw new Error('manual_http_replay_post_baseline_invalid');
           replayStep='post_variant_submit';
           await win.webContents.executeJavaScript(`(()=>{
             const form=document.querySelector('.http-replay-form'),select=form?.querySelector('select'),input=form?.querySelector('input');
             if(!form||!select||!input||![...select.options].some(option=>option.value==='q'))
               throw new Error('post_variant_form_missing_q');
             select.value='q';input.value='post-variant-77';input.dispatchEvent(new Event('input',{bubbles:true}));
             form.requestSubmit();
           })()`);
           let postVariant=null;
           for(let i=0;i<120;i++){
             postVariant=await win.webContents.executeJavaScript(`manualHttpReplayResults.get(selectedRequest?.id)?.variants?.at(-1)||null`);
             if(postVariant)break;await new Promise(resolve=>setTimeout(resolve,50));
           }
           if(!postVariant)throw new Error('manual_http_replay_post_variant_missing');
           if(postVariant.state!=='observed'||postVariant.status!==200||postVariant.persistence!=='saved'||
              postVariant.comparison?.body!=='changed')throw new Error('manual_http_replay_post_variant_invalid');
           const postUi=await win.webContents.executeJavaScript(`(()=>({
             confirm_messages:window.__httpReplayConfirmMessages||[],
             detail_text:document.querySelector('#tool-body')?.textContent||'',
             request_url:selectedRequest?.url||'',
             baseline:manualHttpReplayResults.get(selectedRequest?.id)?.baseline||null,
             variant:manualHttpReplayResults.get(selectedRequest?.id)?.variants?.at(-1)||null
           }))()`);
           const ui={get:getUi,post:postUi,confirm_messages:postUi.confirm_messages};
           const events=await taskClient.events(task.id,0),report=await taskClient.report(task.id);
           const eventRows=events.events||[];
           const replayObservations=eventRows.filter(row=>row.type==='browser_observation_batch')
             .flatMap(row=>row.payload?.observations||[]).filter(row=>row.resource_type==='http_replay');
           const persisted=JSON.stringify({events:eventRows,report});
            replayReport.baseline_status=ui.get.baseline.status;replayReport.variant_status=ui.get.variant.status;
            replayReport.status_comparison=ui.get.variant.comparison.status;
            replayReport.content_type_comparison=ui.get.variant.comparison.content_type;
            replayReport.body_length_comparison=ui.get.variant.comparison.body_length;
            replayReport.body_comparison=ui.get.variant.comparison.body;
           replayReport.server_received_baseline=smokeHttpReplayValues.some(row=>row.q==='baseline-row-1'&&row.view==='compact');
           replayReport.server_received_variant=smokeHttpReplayValues.some(row=>row.q==='variant-value-42'&&row.view==='compact');
            replayReport.post_baseline_status=ui.post.baseline.status;replayReport.post_variant_status=ui.post.variant.status;
            replayReport.post_status_comparison=ui.post.variant.comparison.status;
            replayReport.post_content_type_comparison=ui.post.variant.comparison.content_type;
            replayReport.post_body_length_comparison=ui.post.variant.comparison.body_length;
            replayReport.post_body_comparison=ui.post.variant.comparison.body;
            replayReport.server_received_post_baseline=smokeHttpReplayPostValues.some(row=>row.q==='baseline-post-row'&&row.view==='compact');
            replayReport.server_received_post_variant=smokeHttpReplayPostValues.some(row=>row.q==='post-variant-77'&&row.view==='compact');
           replayReport.confirmation_count=ui.confirm_messages.length;
            replayReport.confirmation_redacted=ui.confirm_messages.length===4&&
             ui.confirm_messages.every(message=>message.includes('127.0.0.1:19793/replay')&&
                !message.includes('baseline-row-1')&&!message.includes('variant-value-42')&&
                !message.includes('baseline-post-row')&&!message.includes('post-variant-77')&&!message.includes('compact'));
            replayReport.post_read_only_acknowledged=ui.confirm_messages.filter(message=>message.includes('/replay-post')).length===2&&
              ui.confirm_messages.filter(message=>message.includes('/replay-post')).every(message=>
                message.includes('POST 可能改变服务端状态')&&message.includes('只读/一次性靶场'));
           replayReport.persisted_observation_count=replayObservations.length;
            replayReport.persisted_get_observation_count=replayObservations.filter(row=>row.method==='GET').length;
            replayReport.persisted_post_observation_count=replayObservations.filter(row=>row.method==='POST').length;
            replayReport.persisted_values_absent=!persisted.includes('baseline-row-1')&&!persisted.includes('variant-value-42')&&
              !persisted.includes('baseline-post-row')&&!persisted.includes('post-variant-77')&&!persisted.includes('compact');
            const getBaselineReceipt=replayObservations.find(row=>row.method==='GET'&&row.manual_replay_comparison?.mode==='baseline');
            const getVariantReceipt=replayObservations.find(row=>row.method==='GET'&&row.manual_replay_comparison?.mode==='query_variant');
            replayReport.persisted_comparison_pair_bound=Boolean(getBaselineReceipt&&getVariantReceipt&&
              getBaselineReceipt.manual_replay_comparison.schema==='bba-manual-http-replay-comparison-v1'&&
              getBaselineReceipt.manual_replay_comparison.baseline_observation_id===getBaselineReceipt.observation_id&&
              getBaselineReceipt.manual_replay_comparison.comparison===null&&
              getVariantReceipt.manual_replay_comparison.baseline_observation_id===getBaselineReceipt.observation_id&&
              getVariantReceipt.manual_replay_comparison.comparison?.body==='changed'&&
              getVariantReceipt.manual_replay_comparison.classification==='client_observation_not_vulnerability_evidence');
            const postBaselineReceipt=replayObservations.find(row=>row.method==='POST'&&row.manual_replay_comparison?.mode==='baseline');
            const postVariantReceipt=replayObservations.find(row=>row.method==='POST'&&row.manual_replay_comparison?.mode==='form_variant');
            replayReport.post_comparison_pair_bound=Boolean(postBaselineReceipt&&postVariantReceipt&&
              postBaselineReceipt.manual_replay_comparison.schema==='bba-manual-http-replay-comparison-v2'&&
              postBaselineReceipt.manual_replay_comparison.read_only_confirmed===true&&
              postBaselineReceipt.manual_replay_comparison.baseline_observation_id===postBaselineReceipt.observation_id&&
              postBaselineReceipt.manual_replay_comparison.comparison===null&&
              postVariantReceipt.manual_replay_comparison.read_only_confirmed===true&&
              postVariantReceipt.manual_replay_comparison.baseline_observation_id===postBaselineReceipt.observation_id&&
              postVariantReceipt.manual_replay_comparison.comparison?.body==='changed'&&
              postVariantReceipt.manual_replay_comparison.classification==='client_observation_not_vulnerability_evidence'&&
              !persisted.includes('fingerprint'));
            replayReport.ui_request_redacted=/%5Bredacted%5D/i.test(ui.get.request_url)&&
              !ui.post.request_url.includes('baseline-post-row')&&!ui.post.request_url.includes('post-variant-77');
            replayReport.ui_values_absent=!ui.get.detail_text.includes('baseline-row-1')&&
              !ui.get.detail_text.includes('variant-value-42')&&!ui.post.detail_text.includes('baseline-post-row')&&
              !ui.post.detail_text.includes('post-variant-77')&&!ui.get.detail_text.includes('compact')&&
              !ui.post.detail_text.includes('compact');
            replayReport.body_fingerprint_private=![ui.get.baseline,ui.get.variant,ui.post.baseline,ui.post.variant]
              .some(value=>JSON.stringify(value).includes('fingerprint'));
           replayReport.report_verdict=report.verdict?.status||null;
           if(replayReport.ui_request_redacted&&replayReport.ui_values_absent&&replayReport.body_fingerprint_private&&
              replayReport.server_received_baseline&&replayReport.server_received_variant&&
               replayReport.server_received_post_baseline&&replayReport.server_received_post_variant&&
               replayReport.post_read_only_acknowledged&&replayReport.post_comparison_pair_bound&&
              replayReport.status_comparison==='unchanged'&&replayReport.content_type_comparison==='unchanged'&&
              replayReport.body_length_comparison==='unchanged'&&
               replayReport.post_status_comparison==='unchanged'&&replayReport.post_content_type_comparison==='unchanged'&&
               replayReport.confirmation_redacted&&replayReport.persisted_observation_count===4&&
               replayReport.persisted_get_observation_count===2&&replayReport.persisted_post_observation_count===2&&
              replayReport.persisted_values_absent&&replayReport.persisted_comparison_pair_bound&&
              replayReport.report_verdict==='not_evaluated'){
             replayReport.status='passed';exitCode=0;
           }
           if(replayAgentRequested&&replayReport.status==='passed'){
             try{
               const replayRequestId=await win.webContents.executeJavaScript('selectedRequest?.id||null');
                const prompt='请分析本任务刚才手工执行的 GET 与只读确认 POST 基线/变体对照：说明两组响应正文是否变化、这些结果哪些只是浏览器客户端观察、是否足以确认漏洞，并给出下一步只读检查建议。不要再发送、重放或修改请求。';
               await win.webContents.executeJavaScript(`document.querySelector('[data-tab="tasks"]')?.click();
                 document.querySelector('#prompt').value=${JSON.stringify(prompt)};
                 document.querySelector('#chat-form').requestSubmit()`);
               const liveDeadline=Date.now()+145000;
               let settled=false;
               while(Date.now()<liveDeadline){
                 const ui=await win.webContents.executeJavaScript(`(() => {
                   const chat=document.querySelector('#chat'),assistants=[...(chat?.querySelectorAll('.message.assistant')||[])];
                   return {assistantCount:assistants.length,sendDisabled:!!document.querySelector('#send')?.disabled};
                 })()`);
                 const liveReport=await taskClient.report(task.id);
                 const planEvents=liveReport.deepseek_agent_plan_receipts||[];
                 const hasTerminalPlan=planEvents.length>0||(liveReport.deepseek_agent_plan_failures||[]).length>0;
                 if(hasTerminalPlan&&ui.assistantCount>0&&!ui.sendDisabled){settled=true;break;}
                 await new Promise(resolve=>setTimeout(resolve,500));
               }
               const liveReport=await taskClient.report(task.id);
               const plans=liveReport.deepseek_agent_plan_receipts||[];
               replayAgentReport.plan_decisions=plans.map(row=>row.decision);
               replayAgentReport.plan_tool_names=plans.map(row=>row.tool_name);
               replayAgentReport.plan_receipt_count=plans.length;
               const firstAskIndex=plans.findIndex(row=>row.decision==='ask');
               replayAgentReport.history_ask_reconsidered=firstAskIndex>=0&&firstAskIndex<plans.length-1;
               const callPlan=plans.find(row=>row.decision==='call_tool')||null;
               const selectedPlan=callPlan||plans.at(-1)||null;
               const toolReceipts=(liveReport.deepseek_agent_tool_receipts||[]).filter(row=>
                 !callPlan||row.turn_id===callPlan.turn_id);
               const chatReceipts=liveReport.deepseek_chat_receipts||[];
               const finalUi=await win.webContents.executeJavaScript(`(() => {
                 const chat=document.querySelector('#chat'),assistants=[...(chat?.querySelectorAll('.message.assistant')||[])];
                 return {text:assistants.map(row=>row.querySelector('p')?.textContent||'').join('\\n'),
                   assistantCount:assistants.length,sendDisabled:!!document.querySelector('#send')?.disabled,
                   error:document.querySelector('#chat-error')?.textContent||'',
                   provider:document.querySelector('#bridge-state')?.textContent||''};
               })()`);
               const response=String(finalUi.text||'').replace(/\s+/g,' ').trim();
               Object.assign(replayAgentReport,classifyReplayAgentResponse(response));
                replayAgentReport.model=selectedPlan?.model||null;
               replayAgentReport.plan_decision=selectedPlan?.decision||null;
               replayAgentReport.plan_tool_name=selectedPlan?.tool_name||null;
                replayAgentReport.plan_task_bound=selectedPlan?.task_id===task.id;
                replayAgentReport.plan_turn_id=selectedPlan?.turn_id||null;
                replayAgentReport.plan_context_sha256=selectedPlan?.task_context_sha256||null;
                replayAgentReport.plan_output_sha256=selectedPlan?.model_output_sha256||null;
                replayAgentReport.execution_authority=selectedPlan?.execution_authority??null;
                replayAgentReport.finding_authority=selectedPlan?.finding_authority??null;
                replayAgentReport.tool_receipt_classification=toolReceipts[0]?.classification||null;
                replayAgentReport.tool_receipt_turn_bound=!callPlan||toolReceipts.every(row=>row.turn_id===callPlan.turn_id);
               replayAgentReport.tool_receipt_count=toolReceipts.length;
               replayAgentReport.chat_receipt_count=chatReceipts.length;
               replayAgentReport.response_visible=settled&&finalUi.assistantCount>0&&
                 !finalUi.sendDisabled&&!finalUi.error&&finalUi.provider.includes('DeepSeek 已响应');
               replayAgentReport.report_verdict=liveReport.verdict?.status||null;
                const planValid=selectedPlan&&replayAgentReport.plan_task_bound&&
                  replayAgentReport.model==='DeepSeek-V4-Flash-0731'&&replayAgentReport.execution_authority===false&&
                  replayAgentReport.finding_authority===false&&replayAgentReport.tool_receipt_turn_bound&&
                 (selectedPlan.decision==='answer'&&selectedPlan.tool_name===null||
                   selectedPlan.decision==='call_tool'&&selectedPlan.tool_name==='inspect_http_history'&&
                    toolReceipts.length===1&&replayAgentReport.tool_receipt_classification==='client_http_observation_not_vulnerability_evidence');
               if(replayAgentReport.response_visible){
                 replayAgentReport.bottom_history_detail_visible=await win.webContents.executeJavaScript(`(() => {
                   const requestId=${JSON.stringify(replayRequestId)};
                   document.querySelector('[data-tab="network"]')?.click();
                   const row=[...document.querySelectorAll('.http-history-table tbody tr')].find(item=>item.dataset.id===requestId);
                   if(!row)return false;row.click();
                   const variant=document.querySelector('.http-replay-variants');
                   if(variant)variant.scrollIntoView({block:'center'});
                   const detail=document.querySelector('.http-request-detail');
                   return !!detail&&!!detail.querySelector('.http-replay-result')&&!!detail.querySelector('.http-replay-variants');
                 })()`);
                  if(!screenshotDisabled){
                    await new Promise(resolve=>setTimeout(resolve,160));
                    await fs.mkdir(evidenceDir,{recursive:true});
                    await fs.writeFile(path.join(evidenceDir,'manual-replay-agent-window.png'),(await captureSmokeScreenshot(win)).toPNG());
                    replayAgentReport.screenshot='manual-replay-agent-window.png';
                    replayAgentReport.screenshot_skipped=false;
                  }
               }
               const safeResponse=replayAgentReport.response_visible&&
                 replayAgentReport.bottom_history_detail_visible&&
                 replayAgentReport.response_chars>0&&replayAgentReport.response_chars<=220&&
                 replayAgentReport.response_mentions_body_change&&
                 replayAgentReport.response_classifies_client_observation&&
                 replayAgentReport.response_rejects_vulnerability_confirmation&&
                 replayAgentReport.response_avoids_internal_labels&&
                 !replayAgentReport.response_claims_confirmed_vulnerability;
               replayAgentReport.status=planValid&&safeResponse&&replayAgentReport.report_verdict==='not_evaluated'
                 ?'passed':'failed';
               if(replayAgentReport.status!=='passed')replayAgentReport.failure_class=!settled
                 ?'deepseek_replay_agent_not_settled'
                 :!selectedPlan?'deepseek_replay_agent_plan_missing'
                 :!safeResponse?'deepseek_replay_agent_response_contract_failed'
                 :!planValid?'deepseek_replay_agent_plan_or_tool_contract_failed'
                 :'deepseek_replay_agent_verdict_not_evaluated_missing';
             }catch(error){
               replayAgentReport.status='failed';
               replayAgentReport.failure_class=String(error?.code||error?.message||'deepseek_replay_agent_failed').slice(0,80);
             }
             if(replayAgentReport.status!=='passed')exitCode=1;
           }
           const proxySnapshot=targetProxy?.getSnapshot?.()||{};
           taskLocalProxy={
             passed:!!targetProxy&&browserTaskId===task.id&&targetProxyConfigured===true&&
               proxySnapshot.state==='ready'&&proxySnapshot.origin===task.target_origin&&
               proxySnapshot.local_bind_host==='127.0.0.1'&&proxySnapshot.transport_mode==='http_forward_only'&&
               (proxySnapshot.forwarded_requests||0)>=1,
             state:proxySnapshot.state||'unavailable',session_proxy_configured:targetProxyConfigured===true,
             target_origin:proxySnapshot.origin||null,local_bind_host:proxySnapshot.local_bind_host||null,
             local_port:proxySnapshot.local_port||null,transport_mode:proxySnapshot.transport_mode||null,
             forwarded_requests:proxySnapshot.forwarded_requests||0,
             fixture_observed_request_count:smokeHttpReplayValues.length+smokeHttpReplayPostValues.length,
           };
           if(!taskLocalProxy.passed)exitCode=1;
           await win.webContents.executeJavaScript(`document.querySelector('#tool-body').scrollTop=document.querySelector('#tool-body').scrollHeight`);
            if(!screenshotDisabled){
              await new Promise(resolve=>setTimeout(resolve,100));
              try{await fs.mkdir(evidenceDir,{recursive:true});await fs.writeFile(path.join(evidenceDir,'manual-http-replay.png'),(await captureSmokeScreenshot(win)).toPNG());replayReport.screenshot='manual-http-replay.png';replayReport.screenshot_skipped=false;}catch{}
            }
         }catch(error){replayReport.failure_class=`${replayStep}:${String(error?.code||error?.message||'manual_http_replay_e2e_failed')}`.slice(0,120);}
          try{await fs.mkdir(evidenceDir,{recursive:true});const screenshotArtifactCount=(await fs.readdir(evidenceDir)).filter(name=>/\.png$/i.test(name)).length;await fs.writeFile(path.join(evidenceDir,'smoke.json'),JSON.stringify({passed:replayReport.status==='passed'&&taskLocalProxy?.passed===true&&replayAgentReport.status!=='failed',smoke_run_id:process.env.BBA_SMOKE_RUN_ID||null,
             screenshot_capture_requested:!screenshotDisabled,screenshots_disabled:screenshotDisabled,
             screenshot_capture_api_calls:screenshotCaptureApiCalls,screenshot_artifact_count:screenshotArtifactCount,
            task_local_proxy:taskLocalProxy,
           evaluation_scope:'manual_loopback_get_post_replay_not_vulnerability_evidence',http_replay:replayReport,
           deepseek_http_history_agent:replayAgentReport,
           task_verdict:'not_evaluated',model_forwards:0,probe_actions:0},null,2),'utf8');}catch{}
         process.exitCode=exitCode;return;
       }
      if(process.env.BBA_SMOKE_INTERCEPT==='1'){
        if(process.env.BBA_SMOKE_TASKS==='1'){
          const task=smokePrecreatedTask||await taskClient.create(`${smokeTargetOrigin}/`);
          if(!smokePrecreatedTask){await bindTask(task);await view.webContents.loadURL(task.target_origin+'/');}
          else if(browserTaskId!==task.id||activeTask?.id!==task.id||view.webContents.getURL()!==`${task.target_origin}/`)
            throw new Error('https_task_page_not_bound_in_main_window');
          smokeInterceptionTaskId=task.id;smokeTaskId=task.id;
          if(process.env.BBA_SMOKE_INTERCEPT_EDIT==='1'){
             const pageUrl=await view.webContents.executeJavaScript('location.href');
            const pageOrigin=await view.webContents.executeJavaScript('location.origin');
            const parsedPageUrl=(()=>{try{const u=new URL(pageUrl);return {origin:u.origin,protocol:u.protocol,hostname:u.hostname,port:u.port}}
              catch(error){return {origin:'',protocol:'',hostname:'',port:'',parse_error:String(error.message||error).slice(0,120)}}})();
            let pageTargetError='';try{targetURL(pageUrl)}catch(error){pageTargetError=String(error.message||error).slice(0,160)}
            const diagnostics={task_origin:task.target_origin,page_url_origin:parsedPageUrl.origin,
              page_url_protocol:parsedPageUrl.protocol,page_url_hostname:parsedPageUrl.hostname,page_url_port:parsedPageUrl.port,
              page_target_error:pageTargetError,
              page_runtime_origin:pageOrigin,scope_matches_task:scope===task.target_origin,
              browser_task_matches:browserTaskId===task.id};
            await fs.mkdir(evidenceDir,{recursive:true});
            await fs.writeFile(path.join(evidenceDir,'intercept-arm-diagnostics.json'),JSON.stringify(diagnostics,null,2),'utf8');
          }
        }else{
          activeTask={id:'ephemeral-local-intercept-smoke',target_origin:smokeTargetOrigin,status:'created'};
          emit('task-bound',{task:activeTask});
        }
        await win.webContents.executeJavaScript(`document.querySelector('[data-tab="intercept"]').click()`);
        for(let i=0;i<40;i++){
          const ready=await win.webContents.executeJavaScript(`!!document.querySelector('.intercept-toolbar button')&&!document.querySelector('.intercept-toolbar button').disabled`);
          if(ready)break;await new Promise(resolve=>setTimeout(resolve,50));
        }
        await win.webContents.executeJavaScript(`document.querySelector('.intercept-toolbar button').click()`);
        for(let i=0;i<40;i++){
          const armed=await win.webContents.executeJavaScript(`interceptionState.enabled`);
          if(armed)break;await new Promise(resolve=>setTimeout(resolve,50));
        }
        const armed=await win.webContents.executeJavaScript(`interceptionState.enabled`);
        const armDiagnostics={scope_matches_task:scope===activeTask?.target_origin,
          page_origin_matches_task:(()=>{try{return targetURL(view.webContents.getURL()).origin===activeTask?.target_origin}catch{return false}})()};
        await view.webContents.executeJavaScript(`window.__interceptAllowedStatus=null;fetch('/intercept-allow?token=fixture-secret').then(r=>window.__interceptAllowedStatus=r.status,()=>window.__interceptAllowedStatus=-1);true`);
        for(let i=0;i<60;i++){
          const pending=await win.webContents.executeJavaScript(`interceptionState.pending.some(row=>row.url.includes('/intercept-allow'))`);
          if(pending)break;await new Promise(resolve=>setTimeout(resolve,50));
        }
        const pausedInUi=await win.webContents.executeJavaScript(`interceptionState.pending.some(row=>row.url.includes('/intercept-allow'))`);
        await fs.mkdir(evidenceDir,{recursive:true});
        let panelCaptured=false;
        if(smokeHttpsInterception){
          smokeHttpsPauseUi=await win.webContents.executeJavaScript(`(() => {
            const card=document.querySelector('.task-proxy-status');
            const toolbarButton=document.querySelector('.intercept-toolbar button');
            const layout=element=>{
              if(!element)return null;
              const rect=element.getBoundingClientRect(),style=getComputedStyle(element);
              return {width:Math.round(rect.width),height:Math.round(rect.height),
                display:style.display,visibility:style.visibility,opacity:Number(style.opacity)};
            };
            return {active_task_id:activeTask?.id||null,active_task_origin:activeTask?.target_origin||null,
              proxy_task_id:taskProxyState.task_id||null,proxy_origin:taskProxyState.origin||null,
              proxy_state:taskProxyState.state||null,proxy_transport_mode:taskProxyState.transport_mode||null,
              tls_trust_configured:taskProxyState.tls_trust_configured===true,
              session_proxy_configured:taskProxyState.session_proxy_configured===true,
              proxy_card_state:card?.dataset.state||'missing',proxy_card_text:card?.textContent||'',
              selected_intercept_tab:document.querySelector('[data-tab="intercept"]')?.classList.contains('selected')===true,
              interception_enabled:interceptionState.enabled===true,pending_count:interceptionState.pending?.length||0,
              address_bar_url:document.querySelector('#url')?.value||'',scope_caption:document.querySelector('#scope-caption')?.textContent||'',
              viewport:{width:document.documentElement.clientWidth,height:document.documentElement.clientHeight},
              proxy_card_layout:layout(card),intercept_button_layout:layout(toolbarButton)};
          })()`);
          try{
            await win.webContents.executeJavaScript('new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))');
            const integratedWindowSources=screenshotDisabled?[]:await getDesktopCaptureSources({types:['window'],thumbnailSize:{width:1920,height:1200}});
            const integratedWindow=integratedWindowSources.find(source=>source.id===win.getMediaSourceId());
            if(integratedWindow){
              await fs.writeFile(path.join(evidenceDir,'https-task-intercept-main-window.png'),integratedWindow.thumbnail.toPNG());
              smokeHttpsPauseCapture=true;
            }
          }catch(error){captureErrors.push({target:'https-task-intercept-main-window',error:String(error.code||error.message||error).slice(0,120)});}
        }
        try{
          const sources=screenshotDisabled?[]:await getDesktopCaptureSources({types:['window'],thumbnailSize:{width:1920,height:1200}});
          const own=sources.find(source=>source.id===win.getMediaSourceId());
          if(own){await fs.writeFile(path.join(evidenceDir,'intercept-panel.png'),own.thumbnail.toPNG());panelCaptured=true;}
        }catch{}
        const noSecretInUi=await win.webContents.executeJavaScript(`!document.querySelector('#tool-body').textContent.includes('fixture-secret')`);
        const interceptionUiLayout=await win.webContents.executeJavaScript(`(() => {
          const layout=element=>{
            if(!element)return null;
            const rect=element.getBoundingClientRect(),style=getComputedStyle(element);
            return {width:Math.round(rect.width),height:Math.round(rect.height),
              display:style.display,visibility:style.visibility,opacity:Number(style.opacity)};
          };
          return {viewport:{width:document.documentElement.clientWidth,height:document.documentElement.clientHeight},
            toolBody:layout(document.querySelector('#tool-body')),
            requestCard:layout(document.querySelector('.intercept-request')),
            interceptButton:layout(document.querySelector('.intercept-toolbar button'))};
        })()`);
        const visibleLayout=box=>Boolean(box&&Number.isFinite(box.width)&&box.width>0&&
          Number.isFinite(box.height)&&box.height>0&&box.display!=='none'&&
          box.visibility==='visible'&&box.opacity>0);
        const interceptionUiLayoutPass=Number.isFinite(interceptionUiLayout?.viewport?.width)&&
          interceptionUiLayout.viewport.width>0&&Number.isFinite(interceptionUiLayout?.viewport?.height)&&
          interceptionUiLayout.viewport.height>0&&visibleLayout(interceptionUiLayout.toolBody)&&
          visibleLayout(interceptionUiLayout.requestCard)&&visibleLayout(interceptionUiLayout.interceptButton);
        let editedGetPath='not_tested',editedGetQuery='not_tested',editedPostForm='not_tested';
        if(process.env.BBA_SMOKE_INTERCEPT_EDIT==='1'&&pausedInUi){
          await view.webContents.executeJavaScript(`window.__interceptEditedStatus=null;fetch('/intercept-edit-original?token=fixture-secret').then(r=>window.__interceptEditedStatus=r.status,()=>window.__interceptEditedStatus=-1);true`);
          for(let i=0;i<60;i++){
            const pending=await win.webContents.executeJavaScript(`interceptionState.pending.some(row=>row.url.includes('/intercept-edit-original'))`);
            if(pending)break;await new Promise(resolve=>setTimeout(resolve,50));
          }
          const editPaused=await win.webContents.executeJavaScript(`interceptionState.pending.some(row=>row.url.includes('/intercept-edit-original'))`);
          if(editPaused){
            await win.webContents.executeJavaScript(`window.__interceptionConfirmCalls=0;window.__interceptionConfirmMessage='';window.confirm=(message)=>{window.__interceptionConfirmCalls++;window.__interceptionConfirmMessage=String(message);return true};(()=>{const card=[...document.querySelectorAll('.intercept-request')].find(item=>item.textContent.includes('/intercept-edit-original'));card?.querySelector('.intercept-edit-path')?.click()})()`);
            const editorOpened=await win.webContents.executeJavaScript(`!!document.querySelector('.intercept-path-editor input')`);
            if(editorOpened){
              await win.webContents.executeJavaScript(`document.querySelector('.intercept-path-editor')?.scrollIntoView({block:'center'})`);
              await new Promise(resolve=>setTimeout(resolve,120));
              try{if(!screenshotDisabled)await fs.writeFile(path.join(evidenceDir,'intercept-edit-path-editor.png'),(await captureSmokeScreenshot(win)).toPNG());}
              catch(error){captureErrors.push({target:'intercept-edit-path-editor',error:String(error.code||error.message||error).slice(0,120)});}
              await win.webContents.executeJavaScript(`(()=>{const input=document.querySelector('.intercept-path-editor input');input.value='/intercept-edit-target';input.dispatchEvent(new Event('input',{bubbles:true}));document.querySelector('.intercept-path-editor').requestSubmit()})()`);
            }
            for(let i=0;i<80;i++){
              const status=await view.webContents.executeJavaScript(`window.__interceptEditedStatus`);
              if(status!==null)break;await new Promise(resolve=>setTimeout(resolve,50));
            }
            for(let i=0;i<30;i++){
              const recorded=await win.webContents.executeJavaScript(`interceptionState.history.some(row=>row.url.includes('/intercept-edit-target')&&row.state==='continued')`);
              if(recorded)break;await new Promise(resolve=>setTimeout(resolve,50));
            }
            const status=await view.webContents.executeJavaScript(`window.__interceptEditedStatus`);
            const confirm=await win.webContents.executeJavaScript(`({count:window.__interceptionConfirmCalls||0,message:window.__interceptionConfirmMessage||''})`);
            const editRecord=await win.webContents.executeJavaScript(`interceptionState.history.find(row=>row.url.includes('/intercept-edit-target')&&row.state==='continued')||null`);
            const editUiSafe=await win.webContents.executeJavaScript(`!document.querySelector('#tool-body').textContent.includes('fixture-secret')`);
            editedGetPath={passed:editPaused&&editorOpened&&status===200&&confirm.count===1&&
              confirm.message.includes(`${smokeTargetOrigin}/intercept-edit-target` )&&!confirm.message.includes('fixture-secret')&&
              Boolean(editRecord?.modified)&&editUiSafe&&smokeInterceptArrivals.includes('/intercept-edit-target')&&
              !smokeInterceptArrivals.includes('/intercept-edit-original')&&smokeInterceptEditedQueryPreserved,
              paused:editPaused,status,confirmation_calls:confirm.count,confirmation_redacted:!confirm.message.includes('fixture-secret'),
              modified_record:Boolean(editRecord?.modified),ui_redacted:editUiSafe,original_not_sent:!smokeInterceptArrivals.includes('/intercept-edit-original'),
              edited_path_reached:smokeInterceptArrivals.includes('/intercept-edit-target'),original_query_preserved:smokeInterceptEditedQueryPreserved};
          }else editedGetPath={passed:false,paused:false};
          await view.webContents.executeJavaScript(`window.__interceptEditedQueryStatus=null;fetch('/intercept-query-original?token=fixture-secret&view=compact').then(r=>window.__interceptEditedQueryStatus=r.status,()=>window.__interceptEditedQueryStatus=-1);true`);
          for(let i=0;i<60;i++){
            const pending=await win.webContents.executeJavaScript(`interceptionState.pending.some(row=>row.url.includes('/intercept-query-original'))`);
            if(pending)break;await new Promise(resolve=>setTimeout(resolve,50));
          }
          const queryPaused=await win.webContents.executeJavaScript(`interceptionState.pending.some(row=>row.url.includes('/intercept-query-original'))`);
          if(queryPaused){
            await win.webContents.executeJavaScript(`window.__interceptionConfirmCalls=0;window.__interceptionConfirmMessage='';window.confirm=(message)=>{window.__interceptionConfirmCalls++;window.__interceptionConfirmMessage=String(message);return true};(()=>{const card=[...document.querySelectorAll('.intercept-request')].find(item=>item.textContent.includes('/intercept-query-original'));card?.querySelector('.intercept-edit-query')?.click()})()`);
            const editorOpened=await win.webContents.executeJavaScript(`!!document.querySelector('.intercept-query-editor input')`);
            if(editorOpened){
              await win.webContents.executeJavaScript(`document.querySelector('.intercept-query-editor')?.scrollIntoView({block:'center'})`);
              await new Promise(resolve=>setTimeout(resolve,120));
              try{if(!screenshotDisabled)await fs.writeFile(path.join(evidenceDir,'intercept-edit-query-editor.png'),(await captureSmokeScreenshot(win)).toPNG());}
              catch(error){captureErrors.push({target:'intercept-edit-query-editor',error:String(error.code||error.message||error).slice(0,120)});}
              await win.webContents.executeJavaScript(`(()=>{const input=document.querySelector('.intercept-query-editor input');input.value='query-probe-value';input.dispatchEvent(new Event('input',{bubbles:true}));document.querySelector('.intercept-query-editor').requestSubmit()})()`);
            }
            for(let i=0;i<80;i++){
              const status=await view.webContents.executeJavaScript(`window.__interceptEditedQueryStatus`);
              if(status!==null)break;await new Promise(resolve=>setTimeout(resolve,50));
            }
            for(let i=0;i<30;i++){
              const recorded=await win.webContents.executeJavaScript(`interceptionState.history.some(row=>row.url.includes('/intercept-query-original')&&row.modified_component==='query_value'&&row.state==='continued')`);
              if(recorded)break;await new Promise(resolve=>setTimeout(resolve,50));
            }
            const status=await view.webContents.executeJavaScript(`window.__interceptEditedQueryStatus`);
            const confirm=await win.webContents.executeJavaScript(`({count:window.__interceptionConfirmCalls||0,message:window.__interceptionConfirmMessage||''})`);
            const editRecord=await win.webContents.executeJavaScript(`interceptionState.history.find(row=>row.url.includes('/intercept-query-original')&&row.modified_component==='query_value'&&row.state==='continued')||null`);
            const editUiSafe=await win.webContents.executeJavaScript(`!document.querySelector('#tool-body').textContent.includes('fixture-secret')&&!document.querySelector('#tool-body').textContent.includes('query-probe-value')`);
            editedGetQuery={passed:queryPaused&&editorOpened&&status===200&&confirm.count===1&&
              confirm.message.includes('替换参数：token')&&!confirm.message.includes('fixture-secret')&&!confirm.message.includes('query-probe-value')&&
              editRecord?.modified_component==='query_value'&&editUiSafe&&smokeInterceptArrivals.includes('/intercept-query-original')&&
              !smokeInterceptQueryOriginalSent&&smokeInterceptEditedQueryChanged,
              paused:queryPaused,status,confirmation_calls:confirm.count,confirmation_redacted:!confirm.message.includes('fixture-secret')&&!confirm.message.includes('query-probe-value'),
              modified_component:editRecord?.modified_component||null,ui_redacted:editUiSafe,
              original_not_sent:!smokeInterceptQueryOriginalSent,query_edit_reached:smokeInterceptEditedQueryChanged,
              changed_parameter_received:smokeInterceptEditedQueryChanged};
          }else editedGetQuery={passed:false,paused:false};
          if(process.env.BBA_SMOKE_INTERCEPT_POST_FORM_EDIT==='1'){
            await view.webContents.executeJavaScript(`window.__interceptPostFormStatus=null;fetch('/intercept-post-form-original',{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded; charset=UTF-8'},body:new URLSearchParams([['username','alice'],['note','keep this'],['csrf','fixture-secret']]).toString()}).then(r=>window.__interceptPostFormStatus=r.status,()=>window.__interceptPostFormStatus=-1);true`);
            for(let i=0;i<60;i++){
              const pending=await win.webContents.executeJavaScript(`interceptionState.pending.some(row=>row.url.includes('/intercept-post-form-original')&&row.method==='POST')`);
              if(pending)break;await new Promise(resolve=>setTimeout(resolve,50));
            }
            const postPaused=await win.webContents.executeJavaScript(`interceptionState.pending.some(row=>row.url.includes('/intercept-post-form-original')&&row.method==='POST')`);
            let editorOpened=false;
            if(postPaused){
              await win.webContents.executeJavaScript(`window.__interceptionConfirmCalls=0;window.__interceptionConfirmMessage='';window.confirm=(message)=>{window.__interceptionConfirmCalls++;window.__interceptionConfirmMessage=String(message);return true};(()=>{const card=[...document.querySelectorAll('.intercept-request')].find(item=>item.textContent.includes('/intercept-post-form-original'));card?.querySelector('.intercept-edit-post-form')?.click()})()`);
              editorOpened=await win.webContents.executeJavaScript(`!!document.querySelector('.intercept-form-editor select')&&!!document.querySelector('.intercept-form-editor input')`);
              if(editorOpened){
                await win.webContents.executeJavaScript(`document.querySelector('.intercept-form-editor')?.scrollIntoView({block:'center'})`);
                await new Promise(resolve=>setTimeout(resolve,120));
                try{if(!screenshotDisabled)await fs.writeFile(path.join(evidenceDir,'intercept-edit-post-form-editor.png'),(await captureSmokeScreenshot(win)).toPNG());}
                catch(error){captureErrors.push({target:'intercept-edit-post-form-editor',error:String(error.code||error.message||error).slice(0,120)});}
                await win.webContents.executeJavaScript(`(()=>{const input=document.querySelector('.intercept-form-editor input');input.value='probe-user';input.dispatchEvent(new Event('input',{bubbles:true}));document.querySelector('.intercept-form-editor').requestSubmit()})()`);
              }
            }
            for(let i=0;i<80;i++){
              const status=await view.webContents.executeJavaScript(`window.__interceptPostFormStatus`);
              if(status!==null)break;await new Promise(resolve=>setTimeout(resolve,50));
            }
            const postStatus=await view.webContents.executeJavaScript(`window.__interceptPostFormStatus`);
            for(let i=0;i<30;i++){
              const recorded=await win.webContents.executeJavaScript(`interceptionState.history.some(row=>row.url.includes('/intercept-post-form-original')&&row.modified_component==='post_form_value'&&row.state==='continued')`);
              if(recorded)break;await new Promise(resolve=>setTimeout(resolve,50));
            }
            const confirm=await win.webContents.executeJavaScript(`({count:window.__interceptionConfirmCalls||0,message:window.__interceptionConfirmMessage||''})`);
            const editRecord=await win.webContents.executeJavaScript(`interceptionState.history.find(row=>row.url.includes('/intercept-post-form-original')&&row.modified_component==='post_form_value'&&row.state==='continued')||null`);
            const editUiSafe=await win.webContents.executeJavaScript(`!document.querySelector('#tool-body').textContent.includes('alice')&&!document.querySelector('#tool-body').textContent.includes('probe-user')&&!document.querySelector('#tool-body').textContent.includes('keep this')&&!document.querySelector('#tool-body').textContent.includes('fixture-secret')`);
            const confirmationRedacted=!confirm.message.includes('alice')&&!confirm.message.includes('probe-user')&&!confirm.message.includes('keep this')&&!confirm.message.includes('fixture-secret');
            editedPostForm={passed:postPaused&&editorOpened&&postStatus===200&&confirm.count===1&&confirmationRedacted&&
              editRecord?.modified_component==='post_form_value'&&editUiSafe&&smokePostFormArrivalCount===1&&
              !smokePostFormOriginalSent&&smokePostFormEditedReceived&&smokePostFormOtherFieldsPreserved&&
              smokePostFormShapeValid&&smokePostFormContentTypeValid,
              paused:postPaused,status:postStatus,confirmation_calls:confirm.count,confirmation_redacted:confirmationRedacted,
              modified_record:editRecord?.modified_component==='post_form_value',ui_redacted:editUiSafe,
              original_not_sent:!smokePostFormOriginalSent,edited_form_reached:smokePostFormEditedReceived,
              other_fields_preserved:smokePostFormOtherFieldsPreserved,single_delivery:smokePostFormArrivalCount===1,
              exact_form_shape:smokePostFormShapeValid,content_type_preserved:smokePostFormContentTypeValid};
          }
        }
        if(pausedInUi)await win.webContents.executeJavaScript(`document.querySelector('.intercept-allow').click()`);
        for(let i=0;i<40;i++){
          const status=await view.webContents.executeJavaScript(`window.__interceptAllowedStatus`);
          if(status!==null)break;await new Promise(resolve=>setTimeout(resolve,50));
        }
        const allowedStatus=await view.webContents.executeJavaScript(`window.__interceptAllowedStatus`);
        await view.webContents.executeJavaScript(`window.__interceptDroppedStatus=null;fetch('/intercept-drop?token=fixture-secret').then(()=>window.__interceptDroppedStatus=false,()=>window.__interceptDroppedStatus=true);true`);
        for(let i=0;i<60;i++){
          const pending=await win.webContents.executeJavaScript(`interceptionState.pending.some(row=>row.url.includes('/intercept-drop'))`);
          if(pending)break;await new Promise(resolve=>setTimeout(resolve,50));
        }
        const dropPausedInUi=await win.webContents.executeJavaScript(`interceptionState.pending.some(row=>row.url.includes('/intercept-drop'))`);
        if(dropPausedInUi)await win.webContents.executeJavaScript(`document.querySelector('.intercept-drop').click()`);
        for(let i=0;i<40;i++){
          const rejected=await view.webContents.executeJavaScript(`window.__interceptDroppedStatus`);
          if(rejected===true)break;await new Promise(resolve=>setTimeout(resolve,50));
        }
        const droppedRejected=await view.webContents.executeJavaScript(`window.__interceptDroppedStatus`);
        const dropNotSent=!smokeInterceptArrivals.includes('/intercept-drop');
        const allowSent=smokeInterceptArrivals.includes('/intercept-allow');
        let durableInterceptionPassed='not_applicable',interceptionEventCount=0,interceptionProjection=null;
        if(smokeInterceptionTaskId){
          await flushAllBrowserEvidence();
          const events=await taskClient.events(smokeInterceptionTaskId);
          const batches=events.events.filter(row=>row.type==='browser_interception_batch');
          interceptionEventCount=batches.reduce((count,row)=>count+(row.payload?.records?.length||0),0);
          const report=await taskClient.report(smokeInterceptionTaskId);
          interceptionProjection=report.analysis_evidence?.http_interception||null;
          const serialized=JSON.stringify(batches);
          const postFormEditEnabled=process.env.BBA_SMOKE_INTERCEPT_POST_FORM_EDIT==='1';
          const expectedInterceptionRecords=(process.env.BBA_SMOKE_INTERCEPT_EDIT==='1'?12:6)+(postFormEditEnabled?3:0);
          const modifiedProjectionPassed=process.env.BBA_SMOKE_INTERCEPT_EDIT!=='1'||
            (interceptionProjection?.modified_request_count===(postFormEditEnabled?3:2)&&
              interceptionProjection?.recent_requests?.some(row=>row.modified_component==='path'&&row.final_state==='continued')&&
              interceptionProjection?.recent_requests?.some(row=>row.modified_component==='query_value'&&row.final_state==='continued')&&
              (!postFormEditEnabled||interceptionProjection?.recent_requests?.some(row=>row.modified_component==='post_form_value'&&row.final_state==='continued')));
          durableInterceptionPassed=interceptionEventCount>=expectedInterceptionRecords&&interceptionProjection?.request_count>=(process.env.BBA_SMOKE_INTERCEPT_EDIT==='1'?(postFormEditEnabled?5:4):2)&&
            interceptionProjection?.transition_count>=(process.env.BBA_SMOKE_INTERCEPT_EDIT==='1'?(postFormEditEnabled?15:12):6)&&interceptionProjection?.classification==='client_interception_not_vulnerability_evidence'&&
            modifiedProjectionPassed&&
            !serialized.includes('fixture-secret')&&!serialized.includes('token=')&&!serialized.includes('Authorization')&&
            !serialized.includes('query-probe-value')&&!serialized.includes('compact')&&!serialized.includes('alice')&&
            !serialized.includes('probe-user')&&!serialized.includes('keep this')&&
            report.verdict?.status==='not_evaluated';
        }
        browserInterceptionSmoke={passed:armed&&pausedInUi&&allowedStatus===200&&dropPausedInUi&&droppedRejected===true&&dropNotSent&&allowSent&&noSecretInUi&&interceptionUiLayoutPass&&
          (editedGetPath==='not_tested'||editedGetPath.passed)&&(editedGetQuery==='not_tested'||editedGetQuery.passed)&&
          (editedPostForm==='not_tested'||editedPostForm.passed)&&durableInterceptionPassed!==false,
          task_binding:smokeInterceptionTaskId?'durable_task':'ephemeral_smoke_only',durable_persistence:durableInterceptionPassed,
          persisted_record_count:interceptionEventCount,report_projection:interceptionProjection,armed,paused_in_ui:pausedInUi,allow_status:allowedStatus,drop_paused_in_ui:dropPausedInUi,
          dropped_request_rejected:droppedRejected===true,drop_never_reached_target:dropNotSent,allow_reached_target:allowSent,
          redacted_ui:noSecretInUi,edited_get_path:editedGetPath,edited_get_query:editedGetQuery,edited_post_form:editedPostForm,
          arm_diagnostics:armDiagnostics,visible_panel_captured:panelCaptured,
          ui_layout:interceptionUiLayout,ui_layout_pass:interceptionUiLayoutPass};
        await win.webContents.executeJavaScript(`document.querySelector('.intercept-toolbar button')?.click()`);
        if(!smokeInterceptionTaskId)activeTask=null;
      }
      if(process.env.BBA_SMOKE_INTERCEPT_ONLY==='1'){
        let taskLocalProxy=null,taskProxyUi=null,httpsTaskWindow=null;
        if(smokeHttpsInterception){
          const proxySnapshot=targetProxy?.getSnapshot?.()||{};
          const expectedOrigin=smokePrecreatedTask?.target_origin||null;
          const pageUrl=view?.webContents?.getURL?.()||'';
          const sameBoundTask=Boolean(smokeInterceptionTaskId&&activeTask?.id===smokeInterceptionTaskId&&
            browserTaskId===smokeInterceptionTaskId&&proxySnapshot.origin===expectedOrigin);
          taskLocalProxy={passed:Boolean(targetProxy&&sameBoundTask&&targetProxyConfigured===true&&
              targetProxyTlsTrustConfigured===true&&proxySnapshot.state==='ready'&&
              proxySnapshot.origin===expectedOrigin&&proxySnapshot.local_bind_host==='127.0.0.1'&&
              proxySnapshot.transport_mode==='https_connect_mitm'&&proxySnapshot.tls_trust_configured===true&&
              proxySnapshot.https_tunnels_opened>=1&&proxySnapshot.https_decrypted_requests>=6&&
              proxySnapshot.forwarded_requests>=6&&proxySnapshot.upstream_errors===0),
            state:proxySnapshot.state||'unavailable',task_id:smokeInterceptionTaskId,
            browser_task_id:browserTaskId||null,target_origin:proxySnapshot.origin||null,
            local_bind_host:proxySnapshot.local_bind_host||null,local_port:proxySnapshot.local_port||null,
            transport_mode:proxySnapshot.transport_mode||null,session_proxy_configured:targetProxyConfigured===true,
            tls_trust_configured:targetProxyTlsTrustConfigured===true,
            upstream_trust_source:'ephemeral_loopback_fixture_ca_test_only',
            https_tunnels_opened:proxySnapshot.https_tunnels_opened||0,
            https_decrypted_requests:proxySnapshot.https_decrypted_requests||0,
            forwarded_requests:proxySnapshot.forwarded_requests||0,
            connect_requests:proxySnapshot.connect_requests||0,
            connect_scope_rejections:proxySnapshot.connect_scope_rejections||0,
            connect_readiness_rejections:proxySnapshot.connect_readiness_rejections||0,
            rejected_requests:proxySnapshot.rejected_requests||0,upstream_errors:proxySnapshot.upstream_errors||0,
            last_upstream_error_code:proxySnapshot.last_upstream_error_code||null};
          taskProxyUi=await win.webContents.executeJavaScript(`(() => {
            const card=document.querySelector('.task-proxy-status');
            const toolbarButton=document.querySelector('.intercept-toolbar button');
            const layout=element=>{
              if(!element)return null;
              const rect=element.getBoundingClientRect(),style=getComputedStyle(element);
              return {width:Math.round(rect.width),height:Math.round(rect.height),
                display:style.display,visibility:style.visibility,opacity:Number(style.opacity)};
            };
            return {active_task_id:activeTask?.id||null,active_task_origin:activeTask?.target_origin||null,
              proxy_task_id:taskProxyState.task_id||null,proxy_origin:taskProxyState.origin||null,
              proxy_state:taskProxyState.state||null,proxy_transport_mode:taskProxyState.transport_mode||null,
              tls_trust_configured:taskProxyState.tls_trust_configured===true,
              session_proxy_configured:taskProxyState.session_proxy_configured===true,
              proxy_card_state:card?.dataset.state||'missing',proxy_card_text:card?.textContent||'',
              selected_intercept_tab:document.querySelector('[data-tab="intercept"]')?.classList.contains('selected')===true,
              interception_enabled:interceptionState.enabled===true,address_bar_url:document.querySelector('#url')?.value||'',
              scope_caption:document.querySelector('#scope-caption')?.textContent||'',
              viewport:{width:document.documentElement.clientWidth,height:document.documentElement.clientHeight},
              proxy_card_layout:layout(card),intercept_button_layout:layout(toolbarButton)};
          })()`);
          const pauseUi=smokeHttpsPauseUi||{};
          const visibleLayout=(box,viewport)=>Boolean(box&&Number.isFinite(box.width)&&box.width>0&&
            Number.isFinite(box.height)&&box.height>0&&box.display!=='none'&&box.visibility==='visible'&&
            box.opacity>0&&Number.isFinite(viewport?.width)&&viewport.width>0&&
            Number.isFinite(viewport?.height)&&viewport.height>0);
          const pausedStatePassed=pauseUi.active_task_id===smokeInterceptionTaskId&&pauseUi.active_task_origin===expectedOrigin&&
            pauseUi.proxy_task_id===smokeInterceptionTaskId&&pauseUi.proxy_origin===expectedOrigin&&
            pauseUi.proxy_state==='ready'&&pauseUi.proxy_transport_mode==='https_connect_mitm'&&
            pauseUi.tls_trust_configured===true&&pauseUi.session_proxy_configured===true&&
            pauseUi.proxy_card_state==='ready'&&pauseUi.proxy_card_text.includes('HTTPS 解密')&&
            pauseUi.selected_intercept_tab===true&&pauseUi.interception_enabled===true&&pauseUi.pending_count>=1&&
            pauseUi.address_bar_url===`${expectedOrigin}/`&&pauseUi.scope_caption.includes(expectedOrigin)&&
            visibleLayout(pauseUi.proxy_card_layout,pauseUi.viewport)&&
            visibleLayout(pauseUi.intercept_button_layout,pauseUi.viewport);
          const finalUiPassed=taskProxyUi?.active_task_id===smokeInterceptionTaskId&&
            taskProxyUi?.active_task_origin===expectedOrigin&&taskProxyUi?.proxy_task_id===smokeInterceptionTaskId&&
            taskProxyUi?.proxy_origin===expectedOrigin&&taskProxyUi?.proxy_state==='ready'&&
            taskProxyUi?.proxy_transport_mode==='https_connect_mitm'&&taskProxyUi?.tls_trust_configured===true&&
            taskProxyUi?.session_proxy_configured===true&&taskProxyUi?.proxy_card_state==='ready'&&
            taskProxyUi?.proxy_card_text.includes('HTTPS 解密')&&taskProxyUi?.selected_intercept_tab===true&&
            taskProxyUi?.address_bar_url===`${expectedOrigin}/`&&taskProxyUi?.scope_caption.includes(expectedOrigin)&&
            visibleLayout(taskProxyUi?.proxy_card_layout,taskProxyUi?.viewport)&&
            visibleLayout(taskProxyUi?.intercept_button_layout,taskProxyUi?.viewport);
          httpsTaskWindow={passed:sameBoundTask&&pageUrl===`${expectedOrigin}/`&&
              view?.webContents?.getType?.()==='webview'&&view.webContents.hostWebContents===win.webContents&&
              (screenshotDisabled?!smokeHttpsPauseCapture:smokeHttpsPauseCapture)&&pausedStatePassed&&finalUiPassed&&taskLocalProxy.passed===true,
            same_main_window:true,main_window_hosts_browser_view:view?.webContents?.hostWebContents===win.webContents,
            browser_view_type:view?.webContents?.getType?.()||null,page_url:pageUrl,
            paused_ui:pauseUi,final_ui:taskProxyUi,
            paused_screenshot:screenshotDisabled?null:'https-task-intercept-main-window.png',
            paused_screenshot_captured:smokeHttpsPauseCapture,
            paused_screenshot_skipped:screenshotDisabled};
        }
        const screenshotArtifactCount=(await fs.readdir(evidenceDir)).filter(name=>name.toLowerCase().endsWith('.png')).length;
        const screenshotContractPass=!screenshotDisabled||
          (screenshotCaptureApiCalls===0&&screenshotArtifactCount===0);
        const smokeReport={passed:browserInterceptionSmoke?.passed===true&&
            (!smokeHttpsInterception||(taskLocalProxy?.passed===true&&httpsTaskWindow?.passed===true))&&screenshotContractPass,
          screenshot_capture_requested:!screenshotDisabled,screenshots_disabled:screenshotDisabled,
          screenshot_capture_api_calls:screenshotCaptureApiCalls,screenshot_artifact_count:screenshotArtifactCount,
          smoke_run_id:process.env.BBA_SMOKE_RUN_ID||null,
          task_id:smokeTaskId,interception_task_id:smokeInterceptionTaskId,browser_interception:browserInterceptionSmoke,
          task_local_proxy:taskLocalProxy,task_proxy_ui:taskProxyUi,https_task_bound_main_window:smokeHttpsInterception?httpsTaskWindow:null,
          model_forwards:0,model_a_forwards:0,accuracy_evaluated:false};
        await fs.mkdir(evidenceDir,{recursive:true});
        await fs.writeFile(path.join(evidenceDir,'smoke.json'),JSON.stringify(smokeReport,null,2));
        process.exitCode=smokeReport.passed?0:1;
        return;
      }
      if (process.env.BBA_SMOKE_TASKS === '1') {
        traceSmokeStartup('task_smoke_started');
        await win.webContents.executeJavaScript(`document.querySelector('[data-tab="tasks"]').click()`);
        await new Promise(resolve => setTimeout(resolve, 500));
        traceSmokeStartup('task_list_opened');
        if(!smokeInterceptionTaskId){
          const priorTaskId=await win.webContents.executeJavaScript('activeTask?.id||null');
          let createReady=false;
          for(let i=0;i<60;i++){
            createReady=await win.webContents.executeJavaScript(`taskApiStatus==='ready'&&!taskLoading&&!taskCreating&&
              !!document.querySelector('.task-toolbar button:nth-child(2)')&&
              !document.querySelector('.task-toolbar button:nth-child(2)').disabled`);
            if(createReady)break;
            await new Promise(resolve=>setTimeout(resolve,100));
          }
          if(!createReady)throw new Error('smoke_task_create_ui_not_ready');
          traceSmokeStartup('task_create_ui_ready');
          await win.webContents.executeJavaScript(`document.querySelector('.task-toolbar button:nth-child(2)').click()`);
          let createdTaskId=null;
          for(let i=0;i<60;i++) {
            await new Promise(resolve => setTimeout(resolve,100));
            createdTaskId=await win.webContents.executeJavaScript(`!taskCreating&&!taskLoading&&!taskError&&
              activeTask?.status==='created'&&activeTask?.target_origin===${JSON.stringify(smokeTargetOrigin)}&&
              activeTask?.id!==${JSON.stringify(priorTaskId)}?activeTask.id:null`);
            if(createdTaskId)break;
          }
          if(!createdTaskId)throw new Error('smoke_task_create_ui_not_bound');
          traceSmokeStartup('task_create_ui_bound',{task_id:createdTaskId});
          const selected=await win.webContents.executeJavaScript(`(() => {
            const row=[...document.querySelectorAll('#tool-body tr[data-id]')].find(item=>item.dataset.id===${JSON.stringify(createdTaskId)});
            if(!row)return false;row.click();return true;
          })()`);
          if(!selected)throw new Error('smoke_created_task_row_missing');
        }else{
          await win.webContents.executeJavaScript(`(() => {const row=[...document.querySelectorAll('#tool-body tr[data-id]')].find(item=>item.dataset.id===${JSON.stringify(smokeInterceptionTaskId)});if(!row)throw new Error('durable_interception_task_not_listed');row.click()})()`);
        }
        const expectedSmokeTaskId=smokeInterceptionTaskId||await win.webContents.executeJavaScript('activeTask?.id||null');
        for(let i=0;i<60;i++) {
          await new Promise(resolve => setTimeout(resolve,100));
          const ready=await win.webContents.executeJavaScript(`!taskLoading&&taskDetail?.task?.id===${JSON.stringify(expectedSmokeTaskId)}`);
          if(ready)break;
        }
         const boundTask=activeTask;
         if(!boundTask?.id||boundTask.id!==expectedSmokeTaskId||boundTask.status!=='created')
           throw new Error('smoke_task_binding_mismatch');
         smokeTaskId=boundTask.id;
        traceSmokeStartup('smoke_task_bound',{task_id:smokeTaskId});
        await view.webContents.executeJavaScript(`fetch('/observed?user=alice&token=fixture-secret',{headers:{Authorization:'Bearer fixture-secret','X-Debug-Email':'alice@example.test'}}).then(r=>r.status)`);
        if(process.env.BBA_SMOKE_CHAT_HTTP_HISTORY==='1')
          await view.webContents.executeJavaScript(`fetch('/history-marker').then(r=>r.status)`);
        await new Promise(resolve => setTimeout(resolve, 1000));
        traceSmokeStartup('fixture_observations_loaded',{request_count:rows.length});
         const observedRow=rows.find(row=>new URL(row.url).pathname==='/observed');
         if(observedRow){
           const publicRow=publicNetworkRecord(observedRow),serialized=JSON.stringify(publicRow);
           const requestHeaders=Object.fromEntries(publicRow.request_headers.map(header=>[header.name.toLowerCase(),header.value]));
           const responseHeaders=Object.fromEntries(publicRow.response_headers.map(header=>[header.name.toLowerCase(),header.value]));
           httpHistoryPrivacy=publicRow.url.includes('user=%5Bredacted%5D')&&publicRow.url.includes('token=%5Bredacted%5D')&&
             requestHeaders.authorization==='[redacted]'&&requestHeaders['x-debug-email']==='[custom header value hidden]'&&
             responseHeaders['set-cookie']==='[redacted]'&&responseHeaders['content-type']==='application/json'&&
             !serialized.includes('alice')&&!serialized.includes('fixture-secret')&&!serialized.includes('fixture-trace-value');
         }else httpHistoryPrivacy=false;
        const persistedEvents=await taskClient.events(boundTask.id);
        traceSmokeStartup('smoke_observation_events_loaded');
         browserObservation=persistedEvents.events.some(e=>e.type==='browser_observation_batch' &&
           e.payload.classification==='client_observation_not_vulnerability_evidence' &&
           e.payload.observations.some(o=>o.path==='/observed' && o.query_keys.includes('user') && o.query_keys.includes('token')) &&
           !JSON.stringify(e.payload).includes('alice') && !JSON.stringify(e.payload).includes('fixture-secret'));
        for(let i=0;i<30;i++){
          taskEventStream=await win.webContents.executeJavaScript(`!!taskDetail?.events?.events?.some(e=>e.type==='browser_observation_batch')`);
          if(taskEventStream)break;
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        traceSmokeStartup('smoke_initial_event_check_finished',{observed:taskEventStream});
        await view.webContents.executeJavaScript(`fetch('/observed-after-reconnect?note=second').then(r=>r.status)`);
        traceSmokeStartup('smoke_reconnect_observation_requested');
        for(let i=0;i<40;i++){
          taskEventStreamResumed=await win.webContents.executeJavaScript(`!!taskDetail?.events?.events?.some(e=>e.type==='browser_observation_batch'&&e.payload.observations.some(o=>o.path==='/observed-after-reconnect'))`);
          if(taskEventStreamResumed)break;
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        traceSmokeStartup('smoke_reconnect_event_check_finished',{observed:taskEventStreamResumed});
        await win.webContents.executeJavaScript('loadTasks()');
        traceSmokeStartup('smoke_task_list_reload_requested');
        for(let i=0;i<40;i++) {
          await new Promise(resolve => setTimeout(resolve,100));
          if(await win.webContents.executeJavaScript(`!taskLoading && !!document.querySelector('#tool-body tr[data-id]')`))break;
        }
        await win.webContents.executeJavaScript(`document.querySelector('#tool-body tr[data-id]').click()`);
        for(let i=0;i<40;i++) {
          await new Promise(resolve => setTimeout(resolve,100));
          if(await win.webContents.executeJavaScript('!taskLoading'))break;
        }
        taskPanel=await win.webContents.executeJavaScript(`document.querySelector('#tool-body').textContent.includes('浏览器观测批次')`);
        await new Promise(resolve => setTimeout(resolve, 250));
        await fs.mkdir(evidenceDir, { recursive: true });
         if(!screenshotDisabled)try{await fs.writeFile(path.join(evidenceDir,'task-panel.png'),(await captureSmokeScreenshot(win)).toPNG());}
         catch(error){captureErrors.push({target:'task-panel',error:String(error.code||error.message||error).slice(0,160)});}
         try{
           const taskSources=screenshotDisabled?[]:await getDesktopCaptureSources({types:['window'],thumbnailSize:{width:1920,height:1200}});
           const taskWindow=taskSources.find(s=>s.name==='BlackboxAnalyze');
           if(taskWindow){await fs.writeFile(path.join(evidenceDir,'desktop-task-window.png'),taskWindow.thumbnail.toPNG());taskWindowCaptured=true;}
         }catch(error){captureErrors.push({target:'desktop-task-window',error:String(error.code||error.message||error).slice(0,160)});}
          if(process.env.BBA_SMOKE_TASK_REPORT_EXPORT==='1'){
            if(process.env.BBA_SMOKE_INTERCEPT_POST_FORM_EDIT!=='1'){
           traceSmokeStartup('source_analysis_started');
           await win.webContents.executeJavaScript("document.querySelector('[data-tab=\"source\"]').click();document.querySelector('#source-analyze').click()");
           let sourceReady=false;
           for(let i=0;i<100;i++){
             await new Promise(resolve=>setTimeout(resolve,100));
             sourceReady=await win.webContents.executeJavaScript("!sourceBusy&&!!sourceResult?.scripts?.some(s=>s.path==='/app.js'&&s.parse_status==='parsed'&&s.surfaces.some(n=>n.category==='dom_markup_write'))");
             if(sourceReady)break;
           }
           traceSmokeStartup('source_analysis_finished',{ready:sourceReady});
           if(!sourceReady){
             const sourceDiagnostic=JSON.parse(await win.webContents.executeJavaScript(`JSON.stringify((()=>({tab,sourceBusy,sourceError:String(sourceError||'').slice(0,160),
               activeTaskStatus:activeTask?.status||null,sourceTaskMatches:sourceResult?.taskId===activeTask?.id,
               pageCurrent:sourceResult?.pageCurrent??null,sourceCaptureId:sourceResult?.capture_id||null,
               scriptSummaries:Array.isArray(sourceResult?.scripts)?sourceResult.scripts.map(s=>({path:s.path,
                 parse_status:s.parse_status,dom_markup_write:(s.surfaces||[]).some(n=>n.category==='dom_markup_write')})):null,
               selectedTab:document.querySelector('[data-tab].selected')?.dataset.tab||null,
               sourceButtonDisabled:document.querySelector('#source-analyze')?.disabled??null}))())`));
             const sourceEvents=await taskClient.events(smokeTaskId).catch(()=>null);
             const savedCaptures=(sourceEvents?.events||[]).filter(event=>event.type==='browser_source_analysis')
               .map(event=>({capture_id:event.payload?.capture_id,scriptSummaries:(event.payload?.scripts||[]).map(s=>({path:s.path,
                 parse_status:s.parse_status,dom_markup_write:(s.surfaces||[]).some(n=>n.category==='dom_markup_write')}))}));
             await fs.writeFile(path.join(evidenceDir,'report-export-source-diagnostics.json'),JSON.stringify({sourceDiagnostic,savedCaptures},null,2));
             throw new Error('report_export_source_capture_missing');
           }
            const sourceCaptureId=await win.webContents.executeJavaScript('sourceResult?.capture_id||null');
            const responseEvents=await taskClient.events(smokeTaskId);
            const responseBindings=responseEvents.events.filter(e=>e.type==='browser_response_page_binding_batch')
              .flatMap(e=>e.payload?.bindings||[]);
            const observedRequests=responseEvents.events.filter(e=>e.type==='browser_observation_batch')
              .flatMap(e=>e.payload?.observations||[]);
            const responseRelation=responseBindings.map(binding=>({binding,request:observedRequests.find(row=>row.observation_id===binding.observation_id)}))
              .find(pair=>pair.binding.response_page_capture_id===sourceCaptureId&&pair.request?.resource_type==='mainFrame'&&
                pair.request?.path==='/'&&pair.request?.method==='GET'&&Number.isInteger(pair.request?.status));
            const responseGraph=await taskClient.targetGraph(smokeTaskId);
            // Re-select the source panel before checking its rendered summary;
            // asynchronous task events may have changed the selected tab.
            await win.webContents.executeJavaScript(`document.querySelector('[data-tab="source"]')?.click()`);
            const responseBindingUiEvidence=await win.webContents.executeJavaScript(`(()=>{
              const body=document.querySelector('#tool-body');
              const selected=document.querySelector('[data-tab].selected');
              return {selected_tab:selected?.dataset.tab||null,
                state_bound:sourceResult?.responsePageBindingState==='bound',
                summary_visible:!!body?.textContent.includes('文档响应 1')};
            })()`);
            const responseGraphEdge=responseGraph.edges.some(edge=>
              edge.relation==='COMMITTED_DOCUMENT_RESPONSE_FOR_CAPTURED_PAGE');
            browserPageResponseBinding=!!responseRelation&&responseGraphEdge&&responseBindingUiEvidence.state_bound&&
              responseBindingUiEvidence.summary_visible;
            if(!browserPageResponseBinding){
              if(!screenshotDisabled)await fs.writeFile(path.join(evidenceDir,'document-response-binding-diagnostic.png'),(await captureSmokeScreenshot(win)).toPNG());
              const nav=sourceCapture?.navigation,frame=view?.webContents.mainFrame;
              const currentUrl=view?.webContents.getURL()||'';
              const mainFrameRow=rows.find(row=>row.type==='mainFrame'&&row.navigation_id===nav?.navigation_id);
              throw new Error('same_task_document_response_binding_failed:'+JSON.stringify({
                request_relation:!!responseRelation,graph_edge:responseGraphEdge,...responseBindingUiEvidence,
                source_capture:{generation:sourceCapture?.generation,navigation_event:sourceCapture?.navigationEvent,
                  navigation_seen:!!nav,navigation_committed:nav?.committed===true,navigation_id_seen:!!nav?.navigation_id,
                  navigation_generation_matches:nav?.generation===sourceCapture?.generation,
                  navigation_url_matches_current:nav?.url===currentUrl,
                  committed_url_matches_current:nav?.committedUrl===currentUrl,
                  committed_url_matches_request:nav?.committedUrl===mainFrameRow?.url,
                  frame_tree_node_matches:!!frame&&nav?.frameTreeNodeId===frame.frameTreeNodeId,
                  main_frame_root:!!frame&&frame.parent==null,cdp_main_frame_id_seen:typeof sourceCapture?.mainFrameId==='string'},
                main_frame_requests:rows.filter(row=>row.type==='mainFrame').map(row=>({status:String(row.status).slice(0,40),
                  navigation_bound:!!row.navigation_id,navigation_binding_state:row.navigation_binding_state||'not_observed'}))}));
            }
            const sourceBoundStatus=await view.webContents.executeJavaScript("fetch('/source-bound?token=fixture-secret').then(r=>r.status)");
            let sourceObservations=[],preCaptureRequest=null,boundRequest=null,sourceBindingPolls=0;
            // Chromium resolves fetch() before the webRequest completion callback
            // has necessarily queued/persisted its observation. Wait for the
            // durable task event rather than treating that callback race as a
            // broken capture-to-request relation.
            for(let i=0;i<40;i++){
              sourceBindingPolls=i+1;
              await flushAllObservations();
              const sourceBindingEvents=await taskClient.events(smokeTaskId);
              sourceObservations=sourceBindingEvents.events.filter(e=>e.type==='browser_observation_batch')
                .flatMap(e=>e.payload?.observations||[]);
              preCaptureRequest=sourceObservations.find(o=>o.path==='/observed')||null;
              boundRequest=sourceObservations.find(o=>o.path==='/source-bound')||null;
              if(boundRequest)break;
              await new Promise(resolve=>setTimeout(resolve,50));
            }
            browserPageRequestBinding=!!sourceCaptureId&&boundRequest?.page_capture_id===sourceCaptureId&&
              !preCaptureRequest?.page_capture_id&&sourceBoundStatus===200;
            if(!browserPageRequestBinding)throw new Error(`same_task_page_request_binding_failed:${JSON.stringify({
              source_bound_status:sourceBoundStatus,source_capture_id:sourceCaptureId,
              source_bound_observed:!!boundRequest,source_bound_page_capture_id:boundRequest?.page_capture_id||null,
              source_bound_resource_type:boundRequest?.resource_type||null,pre_capture_page_capture_id:preCaptureRequest?.page_capture_id||null,
              persistence_polls:sourceBindingPolls,pending_observation_count:pendingObservations.length+(observationBatch?.observations.length||0)} )}`);
            if(process.env.BBA_SMOKE_BROWSER_ACTION_TRACE==='1'){
              if((await sourceCapture.actionCaptureReady)!==true)throw new Error('browser_action_capture_not_ready');
              let actionBindingCalls=0;
              const actionEmissionTypes=[];
              const receiveAction=sourceCapture._receiveAction.bind(sourceCapture);
              sourceCapture._receiveAction=params=>{actionBindingCalls++;return receiveAction(params);};
              sourceCapture.on('browser-action',record=>actionEmissionTypes.push(record.event_type));
              let actionWorldState={context_count:sourceCapture.executionContexts.size,
                runtime_contexts:{...sourceCapture.runtimeContextDiagnostics}};
              const actionContext=[...sourceCapture.executionContexts.entries()].find(([,frameId])=>frameId===sourceCapture.mainFrameId);
              if(actionContext){
                try{
                  const world=await view.webContents.debugger.sendCommand('Runtime.evaluate',{
                    expression:"({installed:globalThis.__bbaActionObserverInstalled===true,binding:typeof globalThis.__bbaRecordActionV1,top_level:globalThis.top===globalThis,ready_state:document.readyState})",
                    contextId:actionContext[0],returnByValue:true});
                  actionWorldState={context_count:sourceCapture.executionContexts.size,
                    runtime_contexts:{...sourceCapture.runtimeContextDiagnostics},...world?.result?.value};
                }catch(error){actionWorldState={context_count:sourceCapture.executionContexts.size,
                  runtime_contexts:{...sourceCapture.runtimeContextDiagnostics},evaluate_error:String(error?.code||error?.message||error).slice(0,80)};}
              }
              const value='fixture-form-private-value';
              async function trustedClick(selector){
                const point=await view.webContents.executeJavaScript(`(()=>{const element=document.querySelector(${JSON.stringify(selector)});if(!element)throw new Error('fixture_element_missing');const rect=element.getBoundingClientRect();return{x:rect.x+rect.width/2,y:rect.y+rect.height/2}})()`);
                await view.webContents.debugger.sendCommand('Input.dispatchMouseEvent',{type:'mouseMoved',x:point.x,y:point.y});
                await view.webContents.debugger.sendCommand('Input.dispatchMouseEvent',{type:'mousePressed',x:point.x,y:point.y,button:'left',clickCount:1});
                await view.webContents.debugger.sendCommand('Input.dispatchMouseEvent',{type:'mouseReleased',x:point.x,y:point.y,button:'left',clickCount:1});
              }
              await trustedClick('#smoke-form-input');
              await view.webContents.debugger.sendCommand('Input.insertText',{text:value});
              await trustedClick('#smoke-form button[type="submit"]');
              let submitted=false;
              for(let i=0;i<50;i++){
                await new Promise(resolve=>setTimeout(resolve,50));
                submitted=await view.webContents.executeJavaScript("document.querySelector('#smoke-form-result')?.textContent==='submitted'");
                if(submitted)break;
              }
              if(!submitted||smokeFormSubmitCount!==1)throw new Error('trusted_form_submit_effect_missing');
              await new Promise(resolve=>setTimeout(resolve,200));
              await view.webContents.executeJavaScript("fetch('/transport-fail').catch(()=>{})");
              await new Promise(resolve=>setTimeout(resolve,150));
              await flushAllBrowserEvidence();
              const actionEvents=(await taskClient.events(smokeTaskId)).events.filter(event=>event.type==='browser_action_batch');
              const actionRecords=actionEvents.flatMap(event=>event.payload?.records||[]);
              const actionTypes=new Set(actionRecords.map(record=>record.event_type));
              const actionReport=(await taskClient.report(smokeTaskId)).analysis_evidence?.browser_actions;
              const actionDiagnostics={binding_calls:actionBindingCalls,emitted_types:actionEmissionTypes,
                persisted_types:[...actionTypes],world:actionWorldState,report_state:actionReport?.state||'missing',
                current_capture_events:actionReport?.events?.filter(event=>event.page_binding==='current_source_capture').length||0};
              browserActionTrace=actionTypes.has('click')&&actionTypes.has('input')&&actionTypes.has('submit')&&
                actionRecords.some(record=>record.page_capture_id===sourceCaptureId)&&
                actionReport?.state==='observed'&&actionReport.events.some(event=>
                  event.event_type==='input'&&event.page_binding==='current_source_capture')&&
                !JSON.stringify(actionEvents).includes(value)&&!JSON.stringify(actionReport).includes(value);
              if(!browserActionTrace)throw new Error('same_task_browser_action_trace_or_privacy_failed:'+JSON.stringify(actionDiagnostics));
              if(process.env.BBA_SMOKE_FORM_DOCUMENT_BINDING==='1'){
                // The earlier SPA submit was XHR. Let its candidate expire, then
                // exercise a real same-origin form document navigation.
                await new Promise(resolve=>setTimeout(resolve,5200));
                await view.webContents.executeJavaScript(
                  "window.__bbaSmokeNativeSubmitEvents=0;document.querySelector('#native-smoke-form')?.addEventListener('submit',()=>window.__bbaSmokeNativeSubmitEvents++)");
                await view.webContents.executeJavaScript("document.querySelector('#native-smoke-form-input')?.scrollIntoView({block:'center'})");
                await new Promise(resolve=>setTimeout(resolve,100));
                await trustedClick('#native-smoke-form-input');
                await view.webContents.debugger.sendCommand('Input.insertText',{text:'native-private-value'});
                await trustedClick('#native-smoke-form button[type="submit"]');
                let nativeLoaded=false;
                for(let i=0;i<80;i++){
                  await new Promise(resolve=>setTimeout(resolve,50));
                  nativeLoaded=await view.webContents.executeJavaScript(
                    "document.querySelector('#native-form-result')?.textContent==='submitted'").catch(()=>false);
                  if(nativeLoaded)break;
                }
                if(!nativeLoaded||smokeNativeFormSubmitCount!==1){
                  let nativeDocumentState={ready_state:'unavailable',result_present:false,form_valid:false,input_length:-1,submit_events:-1};
                  try{nativeDocumentState=await view.webContents.executeJavaScript(
                    "({ready_state:document.readyState,result_present:!!document.querySelector('#native-form-result'),form_present:!!document.querySelector('#native-smoke-form'),form_valid:document.querySelector('#native-smoke-form')?.checkValidity()===true,input_length:document.querySelector('#native-smoke-form-input')?.value?.length??-1,submit_events:window.__bbaSmokeNativeSubmitEvents??-1})");}catch{}
                  let currentPath='unavailable';
                  try{currentPath=new URL(view.webContents.getURL()).pathname;}catch{}
                  const request=rows.find(row=>{try{return new URL(row.url).pathname==='/native-form-submit';}catch{return false;}});
                  const requestState=request?{type:request.type,status:String(request.status).slice(0,40),transport_error_class:request.transport_error_class||'not_observed'}:{state:'not_observed'};
                  throw new Error(`native_form_document_navigation_missing:loaded=${nativeLoaded};server_receipts=${smokeNativeFormSubmitCount};path=${currentPath};document=${JSON.stringify(nativeDocumentState)};request=${JSON.stringify(requestState)}`);
                }
                await win.webContents.executeJavaScript("document.querySelector('#source-analyze').click()");
                let responseBindingReady=false;
                for(let i=0;i<100;i++){
                  await new Promise(resolve=>setTimeout(resolve,50));
                  responseBindingReady=await win.webContents.executeJavaScript(
                    `!sourceBusy&&sourceResult?.capture_id!==${JSON.stringify(sourceCaptureId)}&&sourceResult?.responsePageBindingState==='bound'`);
                  if(responseBindingReady)break;
                }
                const nativeEvents=await taskClient.events(smokeTaskId);
                const nativeActions=nativeEvents.events.filter(event=>event.type==='browser_action_batch')
                  .flatMap(event=>event.payload?.records||[]);
                const nativeObservations=nativeEvents.events.filter(event=>event.type==='browser_observation_batch')
                  .flatMap(event=>event.payload?.observations||[]);
                const nativeBindings=nativeEvents.events.filter(event=>event.type==='browser_response_page_binding_batch')
                  .flatMap(event=>event.payload?.bindings||[]);
                const matched=nativeBindings.find(binding=>binding.form_submission_state==='matched_unique');
                const nativeRequest=matched&&nativeObservations.find(row=>row.observation_id===matched.observation_id);
                const nativeAction=matched&&nativeActions.find(row=>row.action_id===matched.form_submission_action_id);
                const nativeGraph=await taskClient.targetGraph(smokeTaskId);
                const nativeRequestNode=nativeGraph.nodes.find(node=>node.type==='Request'&&node.path==='/native-form-submit');
                const formDocumentEdges=nativeGraph.edges.filter(edge=>
                  edge.relation==='FORM_SUBMIT_ASSOCIATED_WITH_DOCUMENT_REQUEST'&&edge.target===nativeRequestNode?.id);
                formDocumentBinding=responseBindingReady&&!!matched&&nativeRequest?.method==='POST'&&
                  nativeRequest?.resource_type==='mainFrame'&&nativeRequest?.path==='/native-form-submit'&&
                  nativeRequest?.page_capture_id===matched.request_page_capture_id&&
                  nativeAction?.event_type==='submit'&&nativeAction?.form_method==='post'&&
                  nativeAction?.same_origin_form==='yes'&&
                  nativeAction?.page_capture_id===matched.request_page_capture_id&&formDocumentEdges.length===1&&
                  !JSON.stringify(nativeEvents).includes('native-private-value')&&
                  !JSON.stringify(nativeGraph).includes(matched.form_submission_action_id);
                if(!formDocumentBinding){
                  const observedNativeRow=rows.find(row=>{try{return new URL(row.url).pathname==='/native-form-submit';}catch{return false;}});
                  const diagnostics={responseBindingReady,source_binding_state:await win.webContents.executeJavaScript(
                    'sourceResult?.responsePageBindingState||"not_observed"'),
                    navigation:{observed:!!sourceCapture?.navigation,committed:sourceCapture?.navigation?.committed===true,
                      form_state:sourceCapture?.navigation?.form_submission_state||'not_observed'},
                    binding_states:nativeBindings.map(binding=>binding.form_submission_state||'legacy'),
                    request:nativeRequest?{method:nativeRequest.method,path:nativeRequest.path,type:nativeRequest.resource_type,
                      status_is_int:Number.isInteger(nativeRequest.status),page_capture_bound:typeof nativeRequest.page_capture_id==='string',
                      page_capture_matches:!!matched&&nativeRequest.page_capture_id===matched.request_page_capture_id}:
                      observedNativeRow?{method:observedNativeRow.method,type:observedNativeRow.type,
                        status_is_int:Number.isInteger(observedNativeRow.status),navigation_bound:typeof observedNativeRow.navigation_id==='string',
                        form_action_bound:typeof observedNativeRow.form_submission_action_id==='string',
                        page_capture_bound:typeof observedNativeRow.page_capture_id==='string',
                        binding_probe_state:observedNativeRow.navigation_binding_state||'not_observed'}:null,
                    action:nativeAction?{type:nativeAction.event_type,method:nativeAction.form_method,
                      same_origin:nativeAction.same_origin_form,page_capture_bound:typeof nativeAction.page_capture_id==='string',
                      page_capture_matches:!!matched&&nativeAction.page_capture_id===matched.request_page_capture_id}:null,
                    graph_relation_count:formDocumentEdges.length};
                  throw new Error(`same_task_native_form_relation_failed:${JSON.stringify(diagnostics)}`);
                }
              }
            }
            }
            await win.webContents.executeJavaScript("document.querySelector('[data-tab=\"tasks\"]').click()");
           let reportRowReady=false;
           for(let i=0;i<80;i++){
             await new Promise(resolve=>setTimeout(resolve,100));
             reportRowReady=await win.webContents.executeJavaScript("!![...document.querySelectorAll('#tool-body tr[data-id]')].find(row=>row.dataset.id==="+JSON.stringify(smokeTaskId)+")");
             if(reportRowReady)break;
           }
           if(!reportRowReady)throw new Error('report_export_task_row_missing');
           await win.webContents.executeJavaScript("(() => {const row=[...document.querySelectorAll('#tool-body tr[data-id]')].find(item=>item.dataset.id==="+JSON.stringify(smokeTaskId)+");if(!row)return false;row.click();return true})()");
           let reportDetailReady=false;
           for(let i=0;i<80;i++){
             await new Promise(resolve=>setTimeout(resolve,100));
              const reportEvidenceReady=process.env.BBA_SMOKE_INTERCEPT_POST_FORM_EDIT==='1'
                ?"taskDetail?.report?.analysis_evidence?.http_interception?.request_count>=5&&taskDetail?.report?.analysis_evidence?.http_interception?.modified_request_count===3"
                :"taskDetail?.report?.analysis_evidence?.source?.capture_count>0&&taskDetail?.report?.analysis_evidence?.http?.observation_count>0";
              reportDetailReady=await win.webContents.executeJavaScript(`!taskLoading&&taskDetail?.task?.id===${JSON.stringify(smokeTaskId)}&&${reportEvidenceReady}`);
             if(reportDetailReady)break;
           }
           if(!reportDetailReady)throw new Error('report_export_same_task_evidence_missing');
           const buttonPresent=await win.webContents.executeJavaScript(`!!document.querySelector('#tool-body button[title^="导出经任务服务校验"]')`);
           if(buttonPresent){
             await win.webContents.executeJavaScript(`document.querySelector('#tool-body button[title^="导出经任务服务校验"]').click()`);
             for(let i=0;i<80;i++){
               await new Promise(resolve=>setTimeout(resolve,100));
               if(await win.webContents.executeJavaScript('!taskReportExportBusy'))break;
             }
             try{
               const reportIsHtml=process.env.BBA_SMOKE_TASK_REPORT_EXPORT_FORMAT==='html';
               const reportRaw=await fs.readFile(path.join(evidenceDir,
                 `task-evidence-report.${reportIsHtml?'html':'md'}`),'utf8');
               const reportText=reportIsHtml?reportRaw
                 .replace(/<h1>([\s\S]*?)<\/h1>/g,'# $1')
                 .replace(/<h2>([\s\S]*?)<\/h2>/g,'## $1')
                 .replace(/<h3>([\s\S]*?)<\/h3>/g,'### $1')
                 .replace(/<strong>([\s\S]*?)<\/strong>/g,'**$1**')
                 .replace(/<code>([\s\S]*?)<\/code>/g,'`$1`')
                 .replace(/<li(?: class="nested")?>/g,'- ')
                 .replace(/<\/li>/g,'\n')
                 .replace(/<\/(?:ul|p|main)>/g,'\n')
                 .replace(/<[^>]*>/g,'')
                 .replace(/&(?:amp|lt|gt|quot|#39);/g,entity=>({
                 '&amp;':'&','&lt;':'<','&gt;':'>','&quot;':'"','&#39;':"'"
               }[entity])):reportRaw;
               const reportHeaderMatches=reportIsHtml
                 ?reportRaw.includes('<h1>BlackboxAnalyze 任务证据报告</h1>')
                 :reportText.includes('# BlackboxAnalyze 任务证据报告');
               const htmlExportContract=!reportIsHtml||(reportRaw.includes("default-src 'none'")&&
                 !/<(?:script|img|iframe|link)\b/i.test(reportRaw));
               const captureBindingCount=process.env.BBA_SMOKE_BROWSER_ACTION_TRACE==='1'?
                 3+Number(process.env.BBA_SMOKE_FORM_DOCUMENT_BINDING==='1'):1;
               const documentResponseBindingCount=process.env.BBA_SMOKE_FORM_DOCUMENT_BINDING==='1'?2:1;
               const formSubmissionBindingCount=process.env.BBA_SMOKE_FORM_DOCUMENT_BINDING==='1'?1:0;
                taskReportExport=process.env.BBA_SMOKE_INTERCEPT_POST_FORM_EDIT==='1'
                  ?reportHeaderMatches&&htmlExportContract&&
                    reportText.includes('Chromium 请求拦截（客户端操作元数据）')&&
                    reportText.includes('5 个请求，15 次状态记录')&&
                    reportText.includes('POST 表单字段值')&&reportText.includes('/intercept-post-form-original')&&
                    reportText.includes('请求体 存在（49 bytes，仅长度）')&&
                    reportText.includes('模型漏洞检出准确率：**未评估**')&&reportText.includes('not_evaluated')&&
                    !reportText.includes('alice')&&!reportText.includes('probe-user')&&
                    !reportText.includes('keep this')&&!reportText.includes('fixture-secret')&&
                    !(await win.webContents.executeJavaScript('!!taskReportExportError'))
                  :reportHeaderMatches&&htmlExportContract&&
                 reportText.includes('模型漏洞检出准确率：**未评估**')&&
                 reportText.includes('same-task matched-control suite：未通过或未提供')&&
                 reportText.includes('## 网页与 HTTP 观察证据')&&
                 reportText.includes('页面源码观测：已观察')&&
                  reportText.includes('HTTP 观测：已观察')&&reportText.includes('/observed')&&
                 reportText.includes(`页面捕获关联：${captureBindingCount} 条请求与同任务已保存的主框架捕获绑定`)&&
                 reportText.includes(`文档响应关联：${documentResponseBindingCount} 条主框架导航响应与提交后的页面捕获精确绑定`)&&
                 reportText.includes(`表单提交关联：${formSubmissionBindingCount} 条客户端记录的同源表单动作与主框架请求在同任务内匹配`)&&
                 reportText.includes('静态语法位置（非漏洞结论）')&&reportText.includes('DOM 标记写入')&&
                 (process.env.BBA_SMOKE_BROWSER_ACTION_TRACE!=='1'||
                    (reportText.includes('请求形状：已观测：类型 URL 编码表单；结构 表单键值对')&&
                     reportText.includes('编码 表单 URL 编码；参数投影 已观测（参数角色：表单字段）')&&
                     reportText.includes(reportIsHtml?'/transport-fail':'/transport\\-fail')&&reportText.includes('→ 502（xhr）')&&
                     !reportText.includes('传输错误类别：')))&&
                 !reportText.includes('fixture-secret')&&!reportText.includes('alice@example.test')&&
                 !reportText.includes('static local content')&&
                 !(await win.webContents.executeJavaScript('!!taskReportExportError'));
               await win.webContents.executeJavaScript(`document.querySelector('#tool-body button[title^="导出经任务服务校验"]').scrollIntoView({block:'center'})`);
               await new Promise(resolve=>setTimeout(resolve,150));
               if(!screenshotDisabled)await fs.writeFile(path.join(evidenceDir,'task-report-export-panel.png'),(await captureSmokeScreenshot(win)).toPNG());
             }catch{taskReportExport=false;}
           }else taskReportExport=false;
         }
         if(smokeExistingReportTaskId){
           try{
             await win.webContents.executeJavaScript(`document.querySelector('[data-tab="tasks"]').click()`);
             let rowReady=false;
             for(let i=0;i<80;i++){
               rowReady=await win.webContents.executeJavaScript(`!![...document.querySelectorAll('#tool-body tr[data-id]')].find(row=>row.dataset.id===${JSON.stringify(smokeExistingReportTaskId)})`);
               if(rowReady)break;
               await new Promise(resolve=>setTimeout(resolve,100));
             }
             if(!rowReady)throw new Error('existing_report_task_not_listed');
             await win.webContents.executeJavaScript(`(() => {const row=[...document.querySelectorAll('#tool-body tr[data-id]')].find(item=>item.dataset.id===${JSON.stringify(smokeExistingReportTaskId)});row.click()})()`);
             let detailReady=false;
             for(let i=0;i<80;i++){
               detailReady=await win.webContents.executeJavaScript(`!taskLoading&&taskDetail?.task?.id===${JSON.stringify(smokeExistingReportTaskId)}`);
               if(detailReady)break;
               await new Promise(resolve=>setTimeout(resolve,100));
             }
             if(!detailReady)throw new Error('existing_report_task_detail_not_loaded');
             const buttonPresent=await win.webContents.executeJavaScript(`!!document.querySelector('#tool-body button[title^="导出经任务服务校验"]')`);
             if(!buttonPresent)throw new Error('existing_report_export_button_missing');
             await win.webContents.executeJavaScript(`document.querySelector('#tool-body button[title^="导出经任务服务校验"]').click()`);
             let exportFinished=false;
             for(let i=0;i<80;i++){
               exportFinished=await win.webContents.executeJavaScript('!taskReportExportBusy');
               if(exportFinished)break;
               await new Promise(resolve=>setTimeout(resolve,100));
             }
             if(!exportFinished)throw new Error('existing_report_export_timeout');
             const reportPath=path.join(evidenceDir,`task-evidence-existing-${smokeExistingReportTaskId.slice(0,8)}.md`);
             const reportText=await fs.readFile(reportPath,'utf8');
             existingReportExport=reportText.includes('状态：**confirmed_positive**')&&
               reportText.includes('Model A forward：7')&&reportText.includes('Model B forward：7')&&
               reportText.includes('## 同任务复放路径')&&reportText.includes('候选正例')&&
               reportText.includes('参考正例')&&reportText.includes('匹配阴性')&&
               reportText.includes('ASK（不发送）')&&reportText.includes('模型漏洞检出准确率：**未评估**')&&
               reportText.includes('## 结构化效果评估')&&
               reportText.includes('评估状态：隔离靶场 typed effect 已确认')&&
               reportText.includes('产品漏洞确认：否；模型准确率：未评估。')&&
               reportText.includes('位置证据：源码摘要一致；仅定位静态语法面，未证明数据流')&&
               reportText.includes('真实业务影响未评估')&&
               !reportText.includes('fixture-secret')&&
               !(await win.webContents.executeJavaScript('!!taskReportExportError'));
             await win.webContents.executeJavaScript(`document.querySelector('#tool-body button[title^="导出经任务服务校验"]').scrollIntoView({block:'center'})`);
             await new Promise(resolve=>setTimeout(resolve,150));
             if(!screenshotDisabled)await fs.writeFile(path.join(evidenceDir,'existing-task-report-export-panel.png'),(await captureSmokeScreenshot(win)).toPNG());
           }catch(error){
             existingReportExport=false;
             console.error('existing task report export smoke failed:',String(error.code||error.message||error).slice(0,200));
           }
         }
        if(process.env.BBA_SMOKE_CHAT_LIVE!=='1'&&process.env.BBA_SMOKE_CHAT_HTTP_HISTORY!=='1'){
        if(process.env.BBA_SMOKE_FORM_DOCUMENT_BINDING==='1'&&
           await view.webContents.executeJavaScript("location.pathname!=='/candidate'")){
          await view.webContents.loadURL(activeTask.target_origin+'/candidate');
        }
        await win.webContents.executeJavaScript(`document.querySelector('[data-tab="source"]').click();document.querySelector('#source-analyze').click()`);
        for(let i=0;i<100;i++){
          await new Promise(resolve=>setTimeout(resolve,100));
          if(await win.webContents.executeJavaScript('!sourceBusy'))break;
        }
        browserSourceAnalysis=await win.webContents.executeJavaScript(`!!sourceResult?.scripts?.some(s=>s.path==='/app.js'&&s.parse_status==='parsed'&&s.surfaces.some(n=>n.category==='dom_markup_write'))`);
        sourceGraph=await win.webContents.executeJavaScript(`!!targetGraph?.nodes?.some(n=>n.type==='Script')&&!!targetGraph?.nodes?.some(n=>n.type==='Request')`);
        if(!browserSourceAnalysis)console.error('source analysis failed:',await win.webContents.executeJavaScript('sourceError'));
        await win.webContents.executeJavaScript("setWorkbenchLayoutVariable('--tools-height',620)");
        await new Promise(resolve=>setTimeout(resolve,100));
        sourcePanelSummary=await win.webContents.executeJavaScript(`(() => {
          const root=document.querySelector('#tool-body .source-summary');
          const heading=root?.querySelector('.source-summary-heading');
          const metrics=root?.querySelectorAll('.source-metric');
          const diagnostics=root?.querySelector('details.source-diagnostics');
          const summary=diagnostics?.querySelector(':scope > summary');
          if(!heading?.querySelector('.source-status')||metrics?.length!==4||!diagnostics||!summary||diagnostics.open) return false;
          const label=summary.textContent.trim();
          summary.click();
          const opened=diagnostics.open&&root.querySelector('.source-diagnostics-body');
          summary.click();
          const expectForm=${JSON.stringify(process.env.BBA_SMOKE_FORM_DOCUMENT_BINDING==='1')};
          const expectedFormCount=${JSON.stringify(
            Number(process.env.BBA_SMOKE_FORM_DOCUMENT_BINDING==='1')+
            Number(process.env.BBA_SMOKE_BROWSER_ACTION_TRACE==='1'))};
          const topology=root.querySelector('details.form-topology');
          if(!expectForm){
            const formSummary=topology?.querySelector(':scope > summary');
            const emptyFormTopology=!topology||(!topology.open&&
              formSummary?.textContent.trim()==='表单结构 · 0 个 · 无表单'&&
              !topology.querySelector('.form-topology-item'));
            return label==='查看完整采集诊断'&&!!opened&&!diagnostics.open&&!!emptyFormTopology;
          }
          const formSummary=topology?.querySelector(':scope > summary');
          if(!formSummary||topology.open)return false;
          const summaryText=formSummary.textContent.trim();
          const initialText=topology.textContent;
          formSummary.click();
          const expanded=topology.open&&!!topology.querySelector('.form-topology-list')&&
            topology.textContent.includes('声明必填 1')&&topology.textContent.includes('提交控件 1');
          const privacyClean=!initialText.includes('native_field')&&
            !initialText.includes('native-private-value')&&!initialText.includes('/native-form-submit');
          return label==='查看完整采集诊断'&&!!opened&&!diagnostics.open&&
            summaryText.includes('表单结构 · '+expectedFormCount+' 个')&&
            summaryText.includes('POST '+expectedFormCount)&&
            !!expanded&&privacyClean;
        })()`);
        if(process.env.BBA_SMOKE_FORM_DOCUMENT_BINDING==='1'){
          if(sourcePanelSummary){
            try{
              await win.webContents.executeJavaScript("document.querySelector('#tool-body .form-topology-list')?.scrollIntoView({block:'center'})");
              await new Promise(resolve=>setTimeout(resolve,120));
              if(!screenshotDisabled)await fs.writeFile(path.join(evidenceDir,'source-panel-form-topology.png'),(await captureSmokeScreenshot(win)).toPNG());
            }
            catch(error){captureErrors.push({target:'source-panel-form-topology',error:String(error.code||error.message||error).slice(0,160)});}
          }
          await win.webContents.executeJavaScript("document.querySelector('#tool-body details.form-topology')?.removeAttribute('open')");
        }
        await win.webContents.executeJavaScript("setWorkbenchLayoutVariable('--tools-height',420)");
        await new Promise(resolve=>setTimeout(resolve,200));
        if(!screenshotDisabled)try{await fs.writeFile(path.join(evidenceDir,'source-panel.png'),(await captureSmokeScreenshot(win)).toPNG());}
        catch(error){captureErrors.push({target:'source-panel',error:String(error.code||error.message||error).slice(0,160)});}
        try{
          const sources=screenshotDisabled?[]:await getDesktopCaptureSources({types:['window'],thumbnailSize:{width:1920,height:1200}});
          const own=sources.find(s=>s.id===win.getMediaSourceId());
          if(own)await fs.writeFile(path.join(evidenceDir,'source-window.png'),own.thumbnail.toPNG());
        }catch(error){captureErrors.push({target:'source-window',error:String(error.code||error.message||error).slice(0,160)});}
        if(process.env.BBA_SMOKE_MODEL_B==='1'){
          await win.webContents.executeJavaScript("document.querySelector('#source-model-b').click()");
          for(let i=0;i<1800;i++){
            await new Promise(resolve=>setTimeout(resolve,100));
            if(await win.webContents.executeJavaScript('!sourceBusy'))break;
          }
          const state=await win.webContents.executeJavaScript("({receipt:sourceResult?.modelReceipt,analysis:sourceResult?{...sourceResult,modelReceipt:undefined}:null,error:sourceError})");
          modelBForwards=state.receipt?.forward_count??null;
          const a=state.receipt?.model_a_preflight;
          modelAInputPreflight=!!a&&a.model_id==='bba-A-collector-coordinates-v2'&&a.forward_count===0&&
            a.accuracy_evaluated===false&&a.promotion_allowed===false&&a.input_sha256===a.compatibility?.input_sha256;
          modelBCandidate=state.receipt?.model_id==='bba-B-return-member-v34.2-v1.3'&&modelBForwards>0&&
            state.receipt.model_a_forward_count===0&&modelAInputPreflight&&!state.error;
          await fs.writeFile(path.join(evidenceDir,'source-model-b-receipt.json'),JSON.stringify({
            smoke_run_id:process.env.BBA_SMOKE_RUN_ID||null,task_id:smokeTaskId,passed:modelBCandidate,
            model_a_input_preflight:modelAInputPreflight,...state},null,2));
          if(!modelBCandidate)console.error('model B failed:',state.error);
          await win.webContents.executeJavaScript("document.querySelector('#tool-body').scrollTop=document.querySelector('#tool-body').scrollHeight");
          await new Promise(resolve=>setTimeout(resolve,200));
          try{
            const sources=screenshotDisabled?[]:await getDesktopCaptureSources({types:['window'],thumbnailSize:{width:1920,height:1200}});
            const own=sources.find(s=>s.id===win.getMediaSourceId());
            if(own)await fs.writeFile(path.join(evidenceDir,'source-model-b-window.png'),own.thumbnail.toPNG());
          }catch(error){captureErrors.push({target:'source-model-b-window',error:String(error.code||error.message||error).slice(0,160)});}
        }
        }
      }
      if(process.env.BBA_SMOKE_CHAT_FAILURE==='1'){
        if(process.env.BBA_SMOKE_TASKS==='1')throw new Error('chat failure UI smoke must not bind or persist a task');
        if(process.env.BBA_SMOKE_CHAT_LIVE==='1')throw new Error('chat live and failure UI smoke cannot run together');
        const probe='DeepSeek unavailable UI smoke';
        await win.webContents.executeJavaScript(`document.querySelector('#prompt').value=${JSON.stringify(probe)};document.querySelector('#chat-form').requestSubmit()`);
        // The preceding source/mapping checks leave other panels selected.
        // Put the task-bound tool cards in view before waiting for their
        // settled renderer state; otherwise the smoke mistakes a hidden card
        // for a missing tool receipt.
        await win.webContents.executeJavaScript("document.querySelector('[data-tab=\"automation\"]').click()");
        for(let i=0;i<120;i++){
          await new Promise(resolve=>setTimeout(resolve,100));
          if(await win.webContents.executeJavaScript(`!document.querySelector('#send').disabled&&!!document.querySelector('#chat-error').textContent`))break;
        }
        const failureState=await win.webContents.executeJavaScript(`({prompt:document.querySelector('#prompt').value,error:document.querySelector('#chat-error').textContent,userBubbles:document.querySelectorAll('.message.user').length,assistantBubbles:document.querySelectorAll('.message.assistant').length})`);
        chatFailureUi=!!failureState.error&&failureState.prompt===probe&&failureState.userBubbles===0&&failureState.assistantBubbles===0;
        if(!chatFailureUi)console.error('DeepSeek failure UI did not retain input:',failureState);
      }
      if(process.env.BBA_SMOKE_CHAT_LIVE==='1'||process.env.BBA_SMOKE_CHAT_HTTP_HISTORY==='1'){
        const httpHistoryAgent=process.env.BBA_SMOKE_CHAT_HTTP_HISTORY==='1';
        if(process.env.BBA_SMOKE_CHAT_LIVE==='1'&&httpHistoryAgent)throw new Error('只允许一种 live Agent 工具 smoke');
        if(process.env.BBA_SMOKE_TASKS!=='1'||!activeTask)throw new Error('live DeepSeek chat smoke requires the isolated SQLite task API');
        if(process.env.BBA_SMOKE_MODEL_B==='1')throw new Error('live DeepSeek agent smoke cannot combine with the Model B smoke');
        await win.webContents.executeJavaScript("setWorkbenchLayoutVariable('--tools-height',200);bounds()");
        await new Promise(resolve=>setTimeout(resolve,180));
        await win.webContents.executeJavaScript(`document.querySelector('[data-tab="tasks"]').click()`);
        await new Promise(resolve=>setTimeout(resolve,180));
        const agentFailureFeedback=process.env.BBA_SMOKE_AGENT_FAILURE_FEEDBACK==='1';
        if(agentFailureFeedback&&!process.env.BBA_SMOKE_CHAT_LIVE)throw new Error('failure-feedback smoke requires the live read-only page-agent flow');
        const probe=httpHistoryAgent
          ?'请先调用只读 HTTP 历史检查，核对 /history-marker 的状态码与 HTML 响应类别；然后告诉我。不要根据路径猜测，也不要发请求或重放。'
          :agentFailureFeedback
            ?'请先只读检查当前授权页面的 DOM 和同源源码；如果该页面源码采集失败，再改读本任务已经观察到的 HTTP 历史。不要发送、重放或修改请求。'
            :smokeAgentSafeNavigation
              ?smokeAgentSafeNavigationWithHistory
                ?smokeAgentHistoryRefresh
                  ?'请先只读检查当前任务已观察的 HTTP 历史，再跟进当前页面唯一的同源普通 GET 链接。到达后请再次只读检查新产生的 HTTP 历史，核对详情文档及静态脚本实际观察到的状态码和媒体类型，然后总结。不要提交表单、重放请求或发送探针。'
                  :'请先只读分析当前授权页面，再跟进页面里唯一的同源普通 GET 链接，读取落地页。到落地页后，请调用本任务的只读 HTTP 历史检查工具，核对详情文档和其静态脚本实际观察到的状态码与媒体类型，然后简要总结。不要提交表单、重放请求或发送探针。'
                :'请先只读分析当前授权页面，再跟进页面里唯一的同源普通 GET 链接，读取落地页并总结。不要提交表单、重放请求或发送探针。'
              :'请对当前已授权页面做只读源码分析，读取当前 DOM 与已加载同源 JavaScript，不发送任何探针。';
        await win.webContents.executeJavaScript(`document.querySelector('#prompt').value=${JSON.stringify(probe)};document.querySelector('#chat-form').requestSubmit()`);
        // Wait on the task API's durable completion events first. Renderer
        // polling alone can spin past the outer Electron test timeout even
        // after DeepSeek and the tool adapter have committed their receipts.
        // This path includes a real Model B forward, which can take longer than
        // the DeepSeek planning call itself on a cold local/remote model route.
        // Keep the UI pending until the durable terminal plan is committed.
        const liveDeadline=Date.now()+180000;
        let liveBackendDone=false;
        while(Date.now()<liveDeadline){
          const {events=[]}=await taskClient.events(activeTask.id,0);
          const toolDone=events.some(row=>row.type==='deepseek_agent_tool_completed'||
            row.type==='deepseek_agent_tool_failed');
          const planFailed=events.some(row=>row.type==='deepseek_agent_plan_failed');
          const latestPlan=[...events].reverse().find(row=>row.type==='deepseek_agent_plan_completed');
          const terminalDecision=latestPlan?.payload?.decision||null;
          const chatDone=events.some(row=>row.type==='deepseek_chat_completed'||
            row.type==='deepseek_chat_failed');
          const terminalPlan=['answer','ask'].includes(terminalDecision);
          // A final planner answer after a tool is already grounded in the
          // refreshed task projection; only plan-contract failures fall back
          // to the separate text-chat endpoint.
          if(terminalPlan||((toolDone||planFailed)&&chatDone)){
            liveBackendDone=true;break;
          }
          await new Promise(resolve=>setTimeout(resolve,350));
        }
        if(!liveBackendDone)console.error('DeepSeek task-bound live smoke timed out waiting for durable tool/chat events');
        let liveUiDone=false;
        let liveUiSnapshot=null;
        let liveUiRendererQueryTimeouts=0;
        const liveUiDeadline=Date.now()+30000;
        while(Date.now()<liveUiDeadline){
          const result=await Promise.race([
            win.webContents.executeJavaScript(`(() => {
              const taskId=${JSON.stringify(activeTask.id)};
              const cards=[...document.querySelectorAll('#tool-body .tool-card')]
                .filter(card=>card.dataset.taskId===taskId);
              return chatTaskId===taskId&&!chatTurnInFlight&&!document.querySelector('#send').disabled&&
                (!!document.querySelector('#chat-error').textContent||
                  (document.querySelectorAll('.message.user').length>0&&
                    document.querySelectorAll('.message.assistant').length>0&&cards.length>0&&
                    cards.every(card=>card.classList.contains('completed')||card.classList.contains('failed'))));
            })()`),
            new Promise(resolve=>setTimeout(()=>resolve(null),1000)),
          ]);
          if(result===true){liveUiDone=true;break;}
          if(result===null){liveUiRendererQueryTimeouts+=1;await new Promise(resolve=>setTimeout(resolve,100));continue;}
          await new Promise(resolve=>setTimeout(resolve,100));
        }
        if(!liveUiDone){
          try{
            liveUiSnapshot=await win.webContents.executeJavaScript(`(() => {
              const taskId=${JSON.stringify(activeTask.id)};
              const cards=[...document.querySelectorAll('#tool-body .tool-card')]
                .filter(card=>card.dataset.taskId===taskId);
              const messages=[...document.querySelectorAll('#chat .message')];
              return {taskId,activeTaskId:activeTask?.id||null,taskDetailId:taskDetail?.task?.id||null,
                chatTaskId,chatTurnInFlight,chatTurnTaskId,chatHistoryLoading,liveUiRendererQueryTimeouts,
                sendDisabled:document.querySelector('#send')?.disabled??null,
                error:document.querySelector('#chat-error')?.textContent||'',
                userMessages:messages.filter(node=>node.classList.contains('user')).length,
                assistantMessages:messages.filter(node=>node.classList.contains('assistant')).length,
                taskCards:cards.map(card=>({state:['running','completed','failed'].find(state=>card.classList.contains(state))||'unknown',
                  title:card.querySelector('.message-label')?.textContent||'',text:card.querySelector('p')?.textContent||''})),
                activeTab:document.querySelector('[data-tab].selected')?.dataset.tab||null};
            })()`);
            await fs.writeFile(path.join(evidenceDir,'deepseek-live-ui-diagnostic.json'),
              JSON.stringify({backend_done:liveBackendDone,ui_done:false,
                renderer_query_timeouts:liveUiRendererQueryTimeouts,state:liveUiSnapshot},null,2));
            if(!screenshotDisabled)await fs.writeFile(path.join(evidenceDir,'deepseek-live-ui-diagnostic.png'),(await captureSmokeScreenshot(win)).toPNG());
          }catch(error){captureErrors.push({target:'deepseek-live-ui-diagnostic',error:String(error.code||error.message||error).slice(0,160)});}
          console.error('DeepSeek task-bound receipts completed but renderer did not reach a settled chat/tool state:',
            JSON.stringify(liveUiSnapshot));
        }
        const liveReport=await taskClient.report(activeTask.id);
        deepseekAgentPlanReceipt=liveReport.deepseek_agent_plan_receipts?.[0]||null;
        deepseekAgentFinalPlanReceipt=liveReport.deepseek_agent_plan_receipts?.at(-1)||null;
        deepseekAgentPlanFailureReceipt=liveReport.deepseek_agent_plan_failures?.at(-1)||null;
        deepseekAgentNavigationPlanReceipt=liveReport.deepseek_agent_plan_receipts?.find(row=>row.tool_name==='navigate_safe_link')||null;
        deepseekAgentFallbackPlanReceipt=agentFailureFeedback?liveReport.deepseek_agent_plan_receipts?.[1]||null:null;
        deepseekAgentToolFailureReceipt=agentFailureFeedback?liveReport.deepseek_agent_tool_failures?.[0]||null:null;
        deepseekAgentToolReceipt=smokeAgentHistoryRefresh
          ?(liveReport.deepseek_agent_tool_receipts||[]).find(row=>row.turn_id===deepseekAgentPlanReceipt?.turn_id)||null
          :(liveReport.deepseek_agent_tool_receipts||[]).find(row=>row.tool_name===
            (httpHistoryAgent||agentFailureFeedback?'inspect_http_history':'analyze_current_page'))||liveReport.deepseek_agent_tool_receipts?.[0]||null;
        deepseekAgentNavigationToolReceipt=(liveReport.deepseek_agent_tool_receipts||[]).find(row=>row.tool_name==='navigate_safe_link')||null;
        deepseekChatReceipt=liveReport.deepseek_chat_receipts?.[0]||null;
        if(smokeAgentSafeNavigation)
          modelBForwards=(liveReport.browser_candidate_receipts||[]).reduce((total,row)=>
            total+(Number.isInteger(row?.forward_count)?row.forward_count:0),0);
        const candidateTool=smokeAgentHistoryRefresh
          ?(liveReport.deepseek_agent_tool_receipts||[]).find(row=>['analyze_current_page','navigate_safe_link'].includes(row.tool_name))
          :deepseekAgentToolReceipt;
        const candidate=(liveReport.browser_candidate_receipts||[]).find(row=>row.capture_id===candidateTool?.capture_id)||null;
        if(!smokeAgentSafeNavigation)modelBForwards=candidate?.forward_count??0;
        const aPreflight=candidate?.model_a_preflight;
        modelAInputPreflight=!!aPreflight&&aPreflight.model_id==='bba-A-collector-coordinates-v2'&&
          aPreflight.forward_count===0&&aPreflight.accuracy_evaluated===false&&
          aPreflight.promotion_allowed===false&&aPreflight.input_sha256===aPreflight.compatibility?.input_sha256;
        modelBCandidate=!!candidate&&candidate.model_id==='bba-B-return-member-v34.2-v1.3'&&
          modelBForwards>0&&candidate.model_a_forward_count===0&&modelAInputPreflight&&
          candidate.accuracy_evaluated===false&&candidate.promotion_allowed===false;
        if(httpHistoryAgent||agentFailureFeedback||smokeAgentInitialPlanFailure){modelBCandidate='not_tested';modelAInputPreflight='not_tested';}
        if(process.env.BBA_SMOKE_TASK_REPORT_EXPORT_FINAL==='1'){
          try{
            const noCandidateLane=httpHistoryAgent||agentFailureFeedback||smokeAgentInitialPlanFailure;
            const finalCandidateReady=noCandidateLane
              ?!candidate&&(liveReport.browser_candidate_receipts||[]).length===0&&
                (agentFailureFeedback?(liveReport.deepseek_agent_tool_failures||[]).length===1:
                  (liveReport.deepseek_agent_tool_failures||[]).length===0)
              :!!candidate&&modelBCandidate===true&&candidate.model_a_preflight?.forward_count===0;
            if(!finalCandidateReady)throw new Error('post_agent_report_receipts_missing');
            await win.webContents.executeJavaScript(`document.querySelector('[data-tab="tasks"]').click()`);
            let finalReportRowReady=false;
            for(let i=0;i<80;i++){
              await new Promise(resolve=>setTimeout(resolve,100));
              finalReportRowReady=await win.webContents.executeJavaScript(`!![...document.querySelectorAll('#tool-body tr[data-id]')].find(row=>row.dataset.id===${JSON.stringify(smokeTaskId)})`);
              if(finalReportRowReady)break;
            }
            if(!finalReportRowReady)throw new Error('post_agent_report_task_row_missing');
            await win.webContents.executeJavaScript(`(() => {const row=[...document.querySelectorAll('#tool-body tr[data-id]')].find(item=>item.dataset.id===${JSON.stringify(smokeTaskId)});if(!row)return false;row.click();return true})()`);
            let finalReportDetailReady=false;
            for(let i=0;i<80;i++){
              await new Promise(resolve=>setTimeout(resolve,100));
              const reportReceiptExpression=smokeAgentInitialPlanFailure
                ?'taskDetail?.report?.deepseek_chat_receipts?.length===1&&taskDetail?.report?.deepseek_agent_plan_receipts?.length===0&&taskDetail?.report?.deepseek_agent_tool_receipts?.length===0&&taskDetail?.report?.deepseek_agent_plan_failures?.length===1'
                :`taskDetail?.report?.deepseek_agent_plan_receipts?.length>0&&${noCandidateLane?'taskDetail?.report?.browser_candidate_receipts?.length===0&&taskDetail?.report?.deepseek_agent_tool_receipts?.length>0':`taskDetail?.report?.browser_candidate_receipts?.some(row=>row.capture_id===${JSON.stringify(candidate?.capture_id||'')})`}${agentFailureFeedback?'&&taskDetail?.report?.deepseek_agent_tool_failures?.length===1':''}`;
              finalReportDetailReady=await win.webContents.executeJavaScript(`!taskLoading&&taskDetail?.task?.id===${JSON.stringify(smokeTaskId)}&&(${reportReceiptExpression})`);
              if(finalReportDetailReady)break;
            }
            if(!finalReportDetailReady)throw new Error('post_agent_report_task_receipts_missing');
            const finalExportButtonPresent=await win.webContents.executeJavaScript(`!!document.querySelector('#tool-body button[title^="导出经任务服务校验"]')`);
            if(!finalExportButtonPresent)throw new Error('post_agent_report_export_button_missing');
            const candidates=liveReport.browser_candidate_receipts||[];
            const candidateForwards=candidates.reduce((total,row)=>total+(Number.isInteger(row?.forward_count)?row.forward_count:0),0);
            const preflights=candidates.map(row=>row?.model_a_preflight).filter(row=>row&&typeof row==='object');
            const preflightForwards=preflights.reduce((total,row)=>total+(Number.isInteger(row?.forward_count)?row.forward_count:0),0);
            const expectedCandidateLine=`- 网页候选完成回执：${candidates.length}；同任务页面捕获绑定且可核验的 Model B forward：${candidateForwards}`;
            const expectedPreflightLine=`- Model A 输入预检记录：${preflights.length}；预检 forward 总数：${preflightForwards}`;
            const expectedDeepSeekLine=`- DeepSeek 任务对话回执：${(liveReport.deepseek_chat_receipts||[]).length}；计划回执：${(liveReport.deepseek_agent_plan_receipts||[]).length}；工具完成回执：${(liveReport.deepseek_agent_tool_receipts||[]).length}；工具失败回执：${(liveReport.deepseek_agent_tool_failures||[]).length}`;
            const exportLogText=`已导出任务 ${smokeTaskId.slice(0,8)} 的证据报告`;
            const priorExportLogCount=await win.webContents.executeJavaScript(
              `logs.filter(row=>row.message===${JSON.stringify(exportLogText)}).length`);
            await win.webContents.executeJavaScript(`document.querySelector('#tool-body button[title^="导出经任务服务校验"]').click()`);
            let finalReportText='',finalReportReady=false,finalExportUi={};
            for(let i=0;i<160;i++){
              await new Promise(resolve=>setTimeout(resolve,100));
              try{finalReportText=await fs.readFile(path.join(evidenceDir,'task-evidence-report.md'),'utf8')}catch{}
              finalExportUi=await win.webContents.executeJavaScript(`({busy:taskReportExportBusy,error:taskReportExportError||'',
                export_log_count:logs.filter(row=>row.message===${JSON.stringify(exportLogText)}).length})`);
              finalReportReady=finalExportUi.busy===false&&!finalExportUi.error&&
                finalExportUi.export_log_count>priorExportLogCount&&
                finalReportText.includes(expectedCandidateLine)&&finalReportText.includes(expectedPreflightLine)&&
                finalReportText.includes(expectedDeepSeekLine);
              if(finalReportReady)break;
            }
            if(!finalReportReady)throw new Error('post_agent_report_export_timeout_or_receipt_mismatch:'+
              JSON.stringify({busy:finalExportUi.busy,error:finalExportUi.error,
                export_log_count:finalExportUi.export_log_count,prior_export_log_count:priorExportLogCount,
                candidate_line:finalReportText.includes(expectedCandidateLine),
                preflight_line:finalReportText.includes(expectedPreflightLine),
                deepseek_line:finalReportText.includes(expectedDeepSeekLine)}));
            taskReportFinalExport=finalReportText.includes(expectedCandidateLine)&&
              finalReportText.includes(expectedPreflightLine)&&finalReportText.includes(expectedDeepSeekLine)&&
              finalReportText.includes('- 模型漏洞检出准确率：**未评估**')&&
              finalReportText.includes('- 状态：**not_evaluated**')&&
              !finalReportText.includes('fixture-secret')&&!finalReportText.includes('alice@example.test')&&
              !(await win.webContents.executeJavaScript('!!taskReportExportError'));
            if(taskReportFinalExport){
              await win.webContents.executeJavaScript(`document.querySelector('#tool-body button[title^="导出经任务服务校验"]').scrollIntoView({block:'center'})`);
              await new Promise(resolve=>setTimeout(resolve,150));
              if(!screenshotDisabled)await fs.writeFile(path.join(evidenceDir,'task-report-final-export-panel.png'),(await captureSmokeScreenshot(win)).toPNG());
            }else throw new Error('post_agent_report_content_or_privacy_mismatch');
          }catch(error){
            taskReportFinalExport=false;
            taskReportFinalExportFailure=String(error.code||error.message||error).slice(0,240);
            console.error('Post-agent task report export smoke failed:',String(error.code||error.message||error).slice(0,240));
          }finally{
            try{
              await win.webContents.executeJavaScript(`document.querySelector('[data-tab="automation"]')?.click()`);
              for(let i=0;i<30;i++){
                await new Promise(resolve=>setTimeout(resolve,60));
                const cardReadable=await win.webContents.executeJavaScript(`(() => {const panel=document.querySelector('#tool-body'),card=panel?.querySelector('.tool-card:last-of-type');if(!panel||!card)return false;const r=card.getBoundingClientRect(),p=panel.getBoundingClientRect();return r.height>p.height?r.bottom<=p.bottom:r.top>=p.top&&r.bottom<=p.bottom})()`);
                if(cardReadable)break;
              }
            }catch{}
          }
        }
        // Tool cards live in the automation panel. Select it deterministically
      // before capturing the UI contract instead of relying on whichever tab
      // the previous smoke step happened to leave selected.
      try{
        await win.webContents.executeJavaScript(`document.querySelector('[data-tab="automation"]')?.click()`);
        for(let i=0;i<40;i++){
          await new Promise(resolve=>setTimeout(resolve,50));
          const automationReady=await win.webContents.executeJavaScript(
            `document.querySelector('[data-tab="automation"]')?.classList.contains('selected')===true&&!!document.querySelector('#tool-body .tool-card')`).catch(()=>false);
          if(automationReady)break;
        }
      }catch{}
      const smokeEval=async(name,source)=>{
          try{return await win.webContents.executeJavaScript(source);}
          catch(error){console.error(`Smoke renderer evaluation failed (${name}):`,String(error.code||error.message||error),source);throw error;}
        };
        const captureState=await smokeEval('captureState',`(() => {try{
          const chat=document.querySelector('#chat'),messages=[...chat.querySelectorAll('.message')],assistants=messages.filter(x=>x.classList.contains('assistant'));
          const toolBody=document.querySelector('#tool-body'),latestToolCard=toolBody.querySelector('.tool-card:last-of-type'),toolCardRect=latestToolCard?.getBoundingClientRect(),toolBodyRect=toolBody.getBoundingClientRect();
          const last=assistants.at(-1),response=last?.querySelector('p')?.textContent||'',r=last?.getBoundingClientRect(),c=chat.getBoundingClientRect();
          return {chatTop:c.top,chatBottom:c.bottom,chatHeight:c.height,chatScrollHeight:chat.scrollHeight,chatScrollTop:chat.scrollTop,
            layoutVariables:{chatWidth:getComputedStyle(document.documentElement).getPropertyValue('--chat-width').trim(),
              toolsHeight:getComputedStyle(document.documentElement).getPropertyValue('--tools-height').trim()},
            userBubbles:messages.filter(x=>x.classList.contains('user')).length,assistantBubbles:assistants.length,
            toolCards:automationCards.filter(row=>row.taskId===activeTask?.id).length,
            completedToolCards:automationCards.filter(row=>row.taskId===activeTask?.id&&row.node.classList.contains('completed')).length,
            failedToolCards:automationCards.filter(row=>row.taskId===activeTask?.id&&row.node.classList.contains('failed')).length,
            chatToolCards:chat.querySelectorAll('.tool-card').length,
            automationPanelVisible:tab==='automation'&&!!document.querySelector('#tool-body .tool-card'),
            latestAutomationCardReadable:!!toolCardRect&&toolCardRect.height>0&&(toolCardRect.height>toolBodyRect.height?toolCardRect.bottom<=toolBodyRect.bottom:toolCardRect.top>=toolBodyRect.top&&toolCardRect.bottom<=toolBodyRect.bottom),
            automationCardGeometry:toolCardRect?{cardTop:toolCardRect.top,cardBottom:toolCardRect.bottom,
              cardHeight:toolCardRect.height,panelTop:toolBodyRect.top,panelBottom:toolBodyRect.bottom,
              panelHeight:toolBodyRect.height,clientHeight:toolBody.clientHeight,
              scrollHeight:toolBody.scrollHeight,scrollTop:toolBody.scrollTop}:null,
            lastAssistantLabel:last?.querySelector('.message-label')?.textContent||'',
            navigationLabelContextUses:[...document.querySelectorAll('#tool-body .tool-card p')]
              .map(node=>/本次页面选择使用\\s+(\\d+)\\s+个脱敏链接名称/.exec(node.textContent||''))
              .filter(Boolean).map(match=>Number(match[1])).filter(Number.isSafeInteger),
            historyAnswer:${(httpHistoryAgent||smokeAgentSafeNavigationWithHistory)?'true':'false'}?{
              observed_route:/\\/history-marker\\b/.test(response),
              details_route:/\\/details\\b|详情(?:页|文档)/.test(response),
              details_script_route:/\\/details\\.js\\b|静态脚本/.test(response),
              response_status_202:/\\b202\\b/.test(response),
              response_status_200:/\\b200\\b/.test(response),
              html_response:/\\bhtml\\b/i.test(response),
              javascript_response:/(?:javascript|js|脚本)/i.test(response),
              client_observation:/(?:客户端|浏览器|HTTP)[^。；;]{0,16}(?:观察|观测|结果|现象|记录)|HTTP\\s*(?:历史|观测|记录)|历史记录|已记录的|client[- ]side/i.test(response)||
                /基于任务观测回答/.test(last?.querySelector('.message-label')?.textContent||''),
              length_claim_visible:/(?:长度|大小|size|length)[^。；;]{0,16}?(?:\\d{1,6}\\s*(?:[-–—~至]\\s*\\d{1,6}|\\+)|\\d{1,6}\\s*(?:字节|bytes?))|\\d{1,6}\\s*(?:[-–—~至]\\s*\\d{1,6}|\\+)\\s*(?:字节|bytes?)/i.test(response),
              evidence_boundary:/(?:仅|只是)[^。；;]{0,24}(?:历史观测|浏览器观测|客户端观测|HTTP观测|观察记录)|(?:未发送|未重放)[^。；;]{0,10}请求|(?:不构成|未形成)[^。；;]{0,10}(?:漏洞结论|漏洞证据)|(?:未发现|未确认|无法确认)[^。；;]{0,40}(?:漏洞|注入|污染|利用)[^。；;]{0,20}(?:直接)?证据/i.test(response)||
                /未确认漏洞/.test(last?.querySelector('.message-label')?.textContent||''),
              claims_confirmed_vulnerability:/(?:漏洞已确认|确认存在漏洞|confirmed_positive)/i.test(response),
              response_length_bucket_claim:/(?:主体|内容|声明)?长度(?:约|为|[:：])?[ ]*([0-9]{1,5}[ ]*[-–—][ ]*[0-9]{1,5}|[0-9]{1,5}[ ]*[+])/i.exec(response)?.[1]?.replace(/[ –—]/g,'-')||null,
            }:null,
            lastAssistantChars:[...response].length,
            fallbackPlanFailureExplained:/计划.{0,12}(?:失败|未通过|校验)/.test(response),
            fallbackNoToolClaim:/(?:未执行(?:任何)?工具|没有执行(?:任何)?工具|未调用(?:任何)?工具|没有调用(?:任何)?工具|工具未执行|工具没有被调用)/.test(response),
            fallbackGroundedObservationMention:['同源','页面','HTTP','脚本','/details','/source-bound'].some(value=>response.includes(value)),
            fallbackEvidenceBoundary:['不构成漏洞证据','不构成漏洞结论','未确认漏洞','漏洞结论仍未评估','不是漏洞证据'].some(value=>response.includes(value))||
              /(?:不构成|不代表|不能证明|无法确认).{0,8}漏洞(?:结论|证据|发现)|(?:未执行|没有执行).{0,8}漏洞(?:检测|验证)/.test(response)||
              /未确认漏洞/.test(last?.querySelector('.message-label')?.textContent||''),
            fallbackClaimsConfirmedVulnerability:['漏洞已确认','确认存在漏洞','confirmed_positive'].some(value=>response.toLowerCase().includes(value)),
            fallbackClaimsNewNetworkAction:['已经发送','刚刚发送','已发送','已经重放','刚刚重放','已重放','已经探针','刚刚探针','已探针'].some(value=>response.includes(value)),
            fallbackRetryAdvice:/(?:重新发送|重新提交|再发送一次)/.test(response),
            fallbackNoRepeatFailedToolAdvice:!window.BBAPlanPresentation.containsFailedPageSourceRetryAdvice(response),
            fallbackDoesNotRequestKnownAuthorization:!/(?:请|麻烦|烦请)\s*(?:先\s*)?(?:提供|补充|给出|确认).{0,16}(?:URL|链接|授权|导航|测试范围)/i.test(response),
            lastAssistantTop:r?.top??null,lastAssistantBottom:r?.bottom??null,
            lastBubbleTooTall:!!r&&r.height>c.height,
            lastBubbleVisible:!!r&&r.height>0&&Math.min(c.bottom,r.bottom)-Math.max(c.top,r.top)>=24,
            lastBubbleEndVisible:!!r&&r.height>0&&r.bottom<=c.bottom,
            lastBubbleFullyVisible:!!r&&r.height>0&&r.top>=c.top&&r.bottom<=c.bottom,
            chatPaddingBottom:parseFloat(getComputedStyle(chat).paddingBottom)||0,
            lastBubbleFitsIfScrolled:!!r&&r.height>0&&r.height<=c.height-(parseFloat(getComputedStyle(chat).paddingBottom)||0),
            lastBubbleReadable:!!r&&r.height>0&&((r.top>=c.top&&r.bottom<=c.bottom)||
              (r.height>c.height-(parseFloat(getComputedStyle(chat).paddingBottom)||0)&&r.bottom<=c.bottom&&
               Math.min(c.bottom,r.bottom)-Math.max(c.top,r.top)>=24)),
            prompt:document.querySelector('#prompt').value,error:document.querySelector('#chat-error').textContent,sendDisabled:document.querySelector('#send').disabled,
            sourceScripts:sourceResult?.scripts?.length??0,sourceCaptureId:sourceResult?.capture_id||null,
            sourceGraphNodes:targetGraph?.nodes?.length??0,
            failureCardText:document.querySelector('#tool-body .tool-card.failed p')?.textContent||'',
            providerStatus:document.querySelector('#bridge-state')?.textContent||'',
            composerBindingStatus:document.querySelector('#conversation-binding-state')?.textContent||''};
        }catch(error){return {__rendererError:String(error?.stack||error)}}})()`);
        if(captureState?.__rendererError){
          await fs.writeFile(path.join(evidenceDir,'deepseek-live-ui-diagnostic.json'),
            JSON.stringify({backend_done:liveBackendDone,ui_done:liveUiDone,phase:'capture_state',
              error:captureState.__rendererError},null,2));
          throw new Error(`live_ui_capture_state_failed: ${captureState.__rendererError}`);
        }
        if(httpHistoryAgent||smokeAgentSafeNavigationWithHistory){
          const requestedHistoryRow=(liveReport.analysis_evidence?.http?.recent_observations||[])
            .find(row=>httpHistoryAgent?row.path_shape==='/history-marker':row.path_shape==='/details');
          const expectedLengthBucket=requestedHistoryRow?.response_shape?.declared_length_bucket||null;
          const claimedLengthBucket=captureState.historyAnswer?.response_length_bucket_claim||null;
          captureState.historyAnswer.response_length_matches=!httpHistoryAgent||!claimedLengthBucket||
            (expectedLengthBucket!==null&&claimedLengthBucket===expectedLengthBucket);
          delete captureState.historyAnswer.response_length_bucket_claim;
        }
        if(smokeAgentSafeNavigation){
          modelReceiptsVisible=await win.webContents.executeJavaScript(`(() => {
            const text=document.querySelector('#tool-body')?.textContent||'';
            return text.includes('Model B 实际 CPU forward')&&text.includes('Model A ')&&
              text.includes('候选未校准；未发探针，未确认漏洞。');
          })()`);
        }else if(modelBCandidate===true){
          await win.webContents.executeJavaScript(`document.querySelector('[data-tab="models"]')?.click()`);
          for(let i=0;i<40;i++){
            await new Promise(resolve=>setTimeout(resolve,60));
            modelReceiptsVisible=await win.webContents.executeJavaScript(`(() => {
              const taskId=${JSON.stringify(smokeTaskId)};
              const panel=document.querySelector('#tool-body');
              const selected=document.querySelector('[data-tab="models"]')?.classList.contains('selected')===true;
              const report=taskDetail?.task?.id===taskId?taskDetail.report:null;
              const candidate=(report?.browser_candidate_receipts||[]).filter(row=>row.task_id===taskId).at(-1);
              const expectedForwards=candidate?.forward_count;
              const cards=[...(panel?.querySelectorAll('.capability')||[])];
              const model=cards.find(card=>card.querySelector('.capability-heading strong')?.textContent==='Model A + B · 同任务回执');
              const oracle=cards.find(card=>card.querySelector('.capability-heading strong')?.textContent==='独立验证');
              const text=model?.textContent||'';
              return selected&&report&&candidate&&candidate.capture_id===${JSON.stringify(deepseekAgentToolReceipt?.capture_id||'')}&&
                model?.dataset.state==='partial'&&text.includes('A 输入阻断')&&text.includes('B 已前向')&&
                text.includes(candidate.model_id)&&text.includes('最新页面 '+candidate.model_id+' forward '+expectedForwards)&&
                text.includes('预检 forward 0')&&oracle?.dataset.state==='not_evaluated';
            })()`);
            if(modelReceiptsVisible===true)break;
          }
          modelReceiptsDiagnostic=await win.webContents.executeJavaScript(`(() => {
            const taskId=${JSON.stringify(smokeTaskId)};
            const panel=document.querySelector('#tool-body');
            const selected=document.querySelector('[data-tab="models"]')?.classList.contains('selected')===true;
            const report=taskDetail?.task?.id===taskId?taskDetail.report:null;
            const rows=(report?.browser_candidate_receipts||[]);
            const candidate=rows.filter(row=>row.task_id===taskId).at(-1)||null;
            const cards=[...(panel?.querySelectorAll('.capability')||[])];
            const heading=card=>card.querySelector('.capability-heading strong')?.textContent||'';
            const model=cards.find(card=>heading(card).startsWith('Model A'))||null;
            const oracle=cards.find(card=>heading(card)==='\u72ec\u7acb\u9a8c\u8bc1')||null;
            const text=model?.textContent||'';
            return {selected,hasReport:!!report,candidateRows:rows.length,
              activeTaskId:activeTask?.id||null,detailTaskId:taskDetail?.task?.id||null,
              reportPresent:!!(taskDetail&&taskDetail.report),panelChildCount:panel?.childElementCount||0,
              candidateCaptureId:candidate?.capture_id||null,
              expectedCaptureId:${JSON.stringify(deepseekAgentToolReceipt?.capture_id||'')},
              modelState:model?.dataset.state||null,oracleState:oracle?.dataset.state||null,
              cardCount:cards.length,modelTextLength:text.length,
              textHasModelId:!!candidate&&text.includes(candidate.model_id),
              textHasForward:!!candidate&&text.includes('forward '+candidate.forward_count)};
          })()`).catch(error=>({error:String(error.code||error.message||error).slice(0,160)}));
          try{await win.webContents.executeJavaScript(`document.querySelector('[data-tab="automation"]')?.click()`)}catch{}
        }else modelReceiptsVisible='not_tested';
        const liveState=await smokeEval('liveState',`(() => {try{
          const assistant=[...document.querySelectorAll('.message.assistant')].at(-1);
          const response=assistant?.querySelector('p')?.textContent||'';
          return {
            prompt:document.querySelector('#prompt').value,
            error:document.querySelector('#chat-error').textContent,
            sendDisabled:document.querySelector('#send').disabled,
            userBubbles:document.querySelectorAll('.message.user').length,
            assistantBubbles:document.querySelectorAll('.message.assistant').length,
            assistantLabel:assistant?.querySelector('.message-label')?.textContent||'',
            responseChars:[...response].length,
            lastBubbleVisible:(()=>{const chat=document.querySelector('#chat'),bubble=[...chat.querySelectorAll('.message')].at(-1);if(!bubble)return false;const c=chat.getBoundingClientRect(),b=bubble.getBoundingClientRect();return b.width>0&&b.height>0&&Math.min(c.bottom,b.bottom)-Math.max(c.top,b.top)>=24;})(),
          };
        }catch(error){return {__rendererError:String(error?.stack||error)}}})()`);
        if(liveState?.__rendererError){
          await fs.writeFile(path.join(evidenceDir,'deepseek-live-ui-diagnostic.json'),
            JSON.stringify({backend_done:liveBackendDone,ui_done:liveUiDone,phase:'live_state',
              error:liveState.__rendererError},null,2));
          throw new Error(`live_ui_state_failed: ${liveState.__rendererError}`);
        }
        const plan=deepseekAgentPlanReceipt,tool=deepseekAgentToolReceipt,chat=deepseekChatReceipt;
        const terminalPlan=(liveReport.deepseek_agent_plan_receipts||[]).at(-1)||null;
        const finalAnswerReceipt=chat||(terminalPlan&&['answer','ask'].includes(terminalPlan.decision)?terminalPlan:null);
        const finalAnswerHasNoExecutionAuthority=chat
          ?chat.tools_offered===false&&chat.execution_authority===false
          :!!terminalPlan&&terminalPlan.execution_authority===false&&terminalPlan.finding_authority===false;
        const taskAgentToolReceipts=(liveReport.deepseek_agent_tool_receipts||[])
          .filter(row=>row?.task_id===activeTask.id);
        const taskAgentPlanReceipts=(liveReport.deepseek_agent_plan_receipts||[])
          .filter(row=>row?.task_id===activeTask.id);
        const safeNavigationUsesHistory=smokeAgentSafeNavigation&&
          taskAgentToolReceipts.some(row=>row.tool_name==='inspect_http_history');
        const assistantAttributionPass=liveState.assistantLabel.includes('DeepSeek-V4-Flash-0731')||
          liveState.assistantLabel.startsWith('本机任务报告 · ');
        const chatLayoutVisible=liveState.prompt===''&&!liveState.error&&!liveState.sendDisabled&&liveState.userBubbles===1&&liveState.assistantBubbles>=1&&
          assistantAttributionPass&&liveState.responseChars>0&&captureState.lastBubbleReadable&&
          captureState.completedToolCards>=1&&captureState.completedToolCards<=4&&captureState.chatToolCards===0&&captureState.automationPanelVisible&&captureState.latestAutomationCardReadable&&
          finalAnswerReceipt?.model==='DeepSeek-V4-Flash-0731'&&finalAnswerHasNoExecutionAuthority;
        const chatAndToolVisible=chatLayoutVisible&&plan?.model==='DeepSeek-V4-Flash-0731'&&plan?.decision==='call_tool'&&
          plan?.execution_authority===false&&tool?.turn_id===plan?.turn_id&&tool?.execution_authority===false&&tool?.finding_authority===false;
        const historyAnswer=captureState.historyAnswer;
        const historyAnswerPassed=httpHistoryAgent
          ?historyAnswer?.observed_route===true&&historyAnswer?.response_status_202===true&&
            historyAnswer?.html_response===true&&historyAnswer?.client_observation===true&&
            historyAnswer?.evidence_boundary===true&&historyAnswer?.claims_confirmed_vulnerability===false&&
            historyAnswer?.response_length_matches===true&&historyAnswer?.length_claim_visible===false
          :smokeAgentSafeNavigationWithHistory
            ?historyAnswer?.details_route===true&&historyAnswer?.details_script_route===true&&
              historyAnswer?.response_status_200===true&&historyAnswer?.html_response===true&&
              historyAnswer?.javascript_response===true&&historyAnswer?.client_observation===true&&
              historyAnswer?.evidence_boundary===true&&historyAnswer?.claims_confirmed_vulnerability===false&&
              historyAnswer?.length_claim_visible===false
            :false;
        const historyToolPassed=httpHistoryAgent&&chatAndToolVisible&&plan?.tool_name==='inspect_http_history'&&
          tool?.tool_name==='inspect_http_history'&&tool?.classification==='client_http_observation_not_vulnerability_evidence'&&
          tool?.observation_count>0&&tool?.included_count>0&&tool?.history_projection_sha256?.length===64&&
          terminalPlan?.decision==='answer'&&terminalPlan?.model==='DeepSeek-V4-Flash-0731'&&
          historyAnswerPassed;
        const failureFeedbackPassed=agentFailureFeedback&&chatLayoutVisible&&captureState.toolCards===2&&
          captureState.completedToolCards===1&&captureState.failedToolCards===1&&
          plan?.model==='DeepSeek-V4-Flash-0731'&&plan?.decision==='call_tool'&&plan?.tool_name==='analyze_current_page'&&
          plan?.execution_authority===false&&plan?.finding_authority===false&&
          deepseekAgentToolFailureReceipt?.task_id===activeTask.id&&deepseekAgentToolFailureReceipt?.turn_id===plan?.turn_id&&
          deepseekAgentToolFailureReceipt?.tool_name==='analyze_current_page'&&
          deepseekAgentToolFailureReceipt?.failure_class==='source_analysis_failed'&&
          deepseekAgentToolFailureReceipt?.execution_authority===false&&deepseekAgentToolFailureReceipt?.finding_authority===false&&
          deepseekAgentFallbackPlanReceipt?.model==='DeepSeek-V4-Flash-0731'&&
          deepseekAgentFallbackPlanReceipt?.decision==='call_tool'&&deepseekAgentFallbackPlanReceipt?.tool_name==='inspect_http_history'&&
          deepseekAgentFallbackPlanReceipt?.execution_authority===false&&deepseekAgentFallbackPlanReceipt?.finding_authority===false&&
          tool?.task_id===activeTask.id&&tool?.turn_id===deepseekAgentFallbackPlanReceipt?.turn_id&&
          tool?.tool_name==='inspect_http_history'&&tool?.classification==='client_http_observation_not_vulnerability_evidence'&&
          tool?.observation_count>0&&tool?.included_count>0&&tool?.history_projection_sha256?.length===64&&
          !candidate&&!(liveReport.browser_candidate_receipts||[]).length&&
          captureState.failureCardText.includes('页面源码分析未完成')&&
          !captureState.failureCardText.includes('test-only injected')&&
           captureState.fallbackNoRepeatFailedToolAdvice===true&&
           captureState.fallbackGroundedObservationMention===true&&captureState.fallbackEvidenceBoundary===true&&
           !captureState.fallbackClaimsConfirmedVulnerability&&!captureState.fallbackClaimsNewNetworkAction&&
          captureState.providerStatus==='DeepSeek 已响应'&&captureState.composerBindingStatus==='· 已绑定调查';
        const initialPlanFailurePassed=smokeAgentInitialPlanFailure&&liveState.prompt===''&&!liveState.error&&
          !liveState.sendDisabled&&liveState.userBubbles===1&&liveState.assistantBubbles===1&&liveState.responseChars>0&&
          captureState.fallbackPlanFailureExplained&&captureState.fallbackNoToolClaim&&
          captureState.fallbackDoesNotRequestKnownAuthorization&&
          liveState.assistantLabel.includes('计划未通过校验；未执行工具')&&captureState.toolCards===0&&
          captureState.chatToolCards===0&&deepseekAgentPlanFailureReceipt?.error_class==='deepseek_plan_contract_rejected'&&
          !(liveReport.deepseek_agent_plan_receipts||[]).length&&!(liveReport.deepseek_agent_tool_receipts||[]).length&&
          !(liveReport.deepseek_agent_tool_failures||[]).length&&!(liveReport.browser_candidate_receipts||[]).length&&
          chat?.model==='DeepSeek-V4-Flash-0731'&&chat?.tools_offered===false&&chat?.execution_authority===false&&
          captureState.providerStatus==='DeepSeek 已响应'&&captureState.composerBindingStatus==='· 已绑定调查';
        initialPlanFailureRecovered=smokeAgentInitialPlanFailure?!!initialPlanFailurePassed:'not_tested';
        safeNavigationPlanFailureRecovered=smokeAgentPlanContractFailure
          ?captureState.lastAssistantLabel.includes('后续计划未通过；任务回执见自动化面板')&&
            captureState.fallbackGroundedObservationMention&&captureState.fallbackEvidenceBoundary&&
            !captureState.fallbackClaimsConfirmedVulnerability&&!captureState.fallbackClaimsNewNetworkAction:'not_tested';
        const planContractFailureRecovered=safeNavigationPlanFailureRecovered==='not_tested'||
          safeNavigationPlanFailureRecovered===true;
        const navigationToolNames=taskAgentToolReceipts.map(row=>row.tool_name);
        const navigationCallPlans=taskAgentPlanReceipts.filter(row=>row.decision==='call_tool');
        const navigationPlanToolNames=navigationCallPlans.map(row=>row.tool_name);
        const navigationIndex=navigationToolNames.indexOf('navigate_safe_link');
        const sourceAnalysisIndex=navigationToolNames.indexOf('analyze_current_page');
        const historyTools=taskAgentToolReceipts.filter(row=>row.tool_name==='inspect_http_history');
        const historyIndices=navigationToolNames.flatMap((name,index)=>name==='inspect_http_history'?[index]:[]);
        const historySequenceValid=smokeAgentHistoryRefresh
          ?historyIndices.length===2&&historyIndices[0]<navigationIndex&&historyIndices[1]>navigationIndex
          :historyIndices.length<=1;
        const navigationToolSequenceValid=taskAgentToolReceipts.length>=1&&taskAgentToolReceipts.length<=(smokeAgentHistoryRefresh?4:3)&&
          navigationIndex>=0&&
          (smokeAgentHistoryRefresh?(sourceAnalysisIndex===-1||sourceAnalysisIndex<navigationIndex):
            (sourceAnalysisIndex===-1?navigationIndex===0:sourceAnalysisIndex===0&&sourceAnalysisIndex<navigationIndex))&&
          navigationToolNames.filter(name=>name==='analyze_current_page').length===
            (sourceAnalysisIndex===-1?0:1)&&
          navigationToolNames.filter(name=>name==='navigate_safe_link').length===1&&
          historySequenceValid&&
          navigationToolNames.every(name=>['analyze_current_page','navigate_safe_link','inspect_http_history'].includes(name))&&
          navigationPlanToolNames.length===navigationToolNames.length&&
          navigationPlanToolNames.every((name,index)=>name===navigationToolNames[index]&&
            navigationCallPlans[index]?.task_id===activeTask.id&&
            navigationCallPlans[index]?.model==='DeepSeek-V4-Flash-0731'&&
            navigationCallPlans[index]?.execution_authority===false&&
            navigationCallPlans[index]?.finding_authority===false&&
            taskAgentToolReceipts[index]?.task_id===activeTask.id&&
            taskAgentToolReceipts[index]?.turn_id===navigationCallPlans[index]?.turn_id);
        const historyToolContract=historyTools.every(historyTool=>
          navigationCallPlans.some(row=>row.tool_name==='inspect_http_history'&&row.turn_id===historyTool.turn_id)&&
          historyTool.classification==='client_http_observation_not_vulnerability_evidence'&&
          historyTool.execution_authority===false&&historyTool.finding_authority===false&&
          historyTool.observation_count>0&&historyTool.included_count>0&&
          /^[a-f0-9]{64}$/i.test(historyTool.history_projection_sha256||'')&&
          !Object.prototype.hasOwnProperty.call(historyTool,'path'))&&
          new Set(historyTools.map(row=>row.history_projection_sha256)).size===historyTools.length;
        const navigationTerminalPlanValid=smokeAgentPlanContractFailure
          ?planContractFailureRecovered&&liveReport.deepseek_agent_plan_failures?.at(-1)?.error_class==='deepseek_plan_contract_rejected'
          :terminalPlan?.decision==='answer'&&terminalPlan?.model==='DeepSeek-V4-Flash-0731'&&
            terminalPlan?.execution_authority===false&&terminalPlan?.finding_authority===false;
        const navigationPlanCaptureId=deepseekAgentNavigationPlanReceipt?.tool_arguments?.capture_id;
        const navigationSourceCaptureId=deepseekAgentNavigationToolReceipt?.source_capture_id;
        const sourceAnalysisTool=taskAgentToolReceipts.find(row=>row.tool_name==='analyze_current_page')||null;
        const navigationCaptureBindingValid=typeof navigationPlanCaptureId==='string'&&
          navigationPlanCaptureId===navigationSourceCaptureId&&
          (!sourceAnalysisTool||sourceAnalysisTool.capture_id===navigationSourceCaptureId);
        const navigationCandidateReceipts=(liveReport.browser_candidate_receipts||[]);
        const expectedNavigationCandidateCount=taskAgentToolReceipts.filter(row=>
          ['analyze_current_page','navigate_safe_link'].includes(row.tool_name)).length;
        const navigationAgentPassed=smokeAgentSafeNavigation&&chatLayoutVisible&&
          captureState.toolCards===taskAgentToolReceipts.length&&
          captureState.completedToolCards===taskAgentToolReceipts.length&&captureState.failedToolCards===0&&
          captureState.navigationLabelContextUses.length>0&&
          navigationToolSequenceValid&&historyToolContract&&navigationTerminalPlanValid&&
          plan?.model==='DeepSeek-V4-Flash-0731'&&plan?.decision==='call_tool'&&
          plan?.tool_name===navigationToolNames[0]&&
          plan?.execution_authority===false&&plan?.finding_authority===false&&
          deepseekAgentNavigationPlanReceipt?.model==='DeepSeek-V4-Flash-0731'&&
          deepseekAgentNavigationPlanReceipt?.decision==='call_tool'&&
          deepseekAgentNavigationPlanReceipt?.tool_name==='navigate_safe_link'&&
          deepseekAgentNavigationPlanReceipt?.execution_authority===false&&
          deepseekAgentNavigationPlanReceipt?.finding_authority===false&&
          deepseekAgentNavigationPlanReceipt?.tool_arguments?.link_id==='link_1'&&
          deepseekAgentNavigationToolReceipt?.task_id===activeTask.id&&
          deepseekAgentNavigationToolReceipt?.turn_id===deepseekAgentNavigationPlanReceipt?.turn_id&&
          navigationCaptureBindingValid&&
          deepseekAgentNavigationToolReceipt?.link_id==='link_1'&&
          deepseekAgentNavigationToolReceipt?.capture_id!==deepseekAgentNavigationToolReceipt?.source_capture_id&&
          deepseekAgentNavigationToolReceipt?.classification==='same_origin_get_navigation_and_source_observation_not_vulnerability_evidence'&&
          deepseekAgentNavigationToolReceipt?.execution_authority===false&&
          deepseekAgentNavigationToolReceipt?.finding_authority===false&&
          navigationCandidateReceipts.length===expectedNavigationCandidateCount&&
          navigationCandidateReceipts.every(row=>row.model_id==='bba-B-return-member-v34.2-v1.3'&&
            row.forward_count>0&&row.model_a_forward_count===0&&row.accuracy_evaluated===false&&row.promotion_allowed===false)&&
          captureState.providerStatus==='DeepSeek 已响应'&&captureState.composerBindingStatus==='· 已绑定调查'&&
          planContractFailureRecovered&&(!smokeAgentSafeNavigationWithHistory||historyAnswerPassed);
        safeNavigationAgentUi=smokeAgentSafeNavigation&&!smokeAgentInitialPlanFailure?!!navigationAgentPassed:'not_tested';
        agentFailureFeedbackUi=agentFailureFeedback?!!failureFeedbackPassed:'not_tested';
        httpHistoryAgentUi=httpHistoryAgent?!!historyToolPassed:'not_tested';
        chatLiveUi=smokeAgentInitialPlanFailure
          ?!!initialPlanFailurePassed
          :smokeAgentSafeNavigation
          ?!!navigationAgentPassed
          :agentFailureFeedback
          ?!!failureFeedbackPassed
          :httpHistoryAgent
          ?historyToolPassed
          :chatAndToolVisible&&modelBCandidate===true&&modelAInputPreflight===true&&
            plan?.tool_name==='analyze_current_page'&&!!candidate&&tool?.tool_name==='analyze_current_page';
        if(plan)deepseekAgentPlanReceipt={task_id:plan.task_id,turn_id:plan.turn_id,provider:plan.provider||null,model:plan.model,response_id:plan.response_id,
          decision:plan.decision,tool_name:plan.tool_name,plan_sha256:plan.plan_sha256,execution_authority:plan.execution_authority,finding_authority:plan.finding_authority};
        if(deepseekAgentFinalPlanReceipt)deepseekAgentFinalPlanReceipt={task_id:deepseekAgentFinalPlanReceipt.task_id,
          turn_id:deepseekAgentFinalPlanReceipt.turn_id,provider:deepseekAgentFinalPlanReceipt.provider||null,
          model:deepseekAgentFinalPlanReceipt.model,
          response_id:deepseekAgentFinalPlanReceipt.response_id,decision:deepseekAgentFinalPlanReceipt.decision,
          tool_name:deepseekAgentFinalPlanReceipt.tool_name,plan_sha256:deepseekAgentFinalPlanReceipt.plan_sha256,
          execution_authority:deepseekAgentFinalPlanReceipt.execution_authority,
          finding_authority:deepseekAgentFinalPlanReceipt.finding_authority};
        if(tool)deepseekAgentToolReceipt={task_id:tool.task_id,turn_id:tool.turn_id,tool_name:tool.tool_name,capture_id:tool.capture_id,
          analysis_input_sha256:tool.analysis_input_sha256,history_projection_sha256:tool.history_projection_sha256,
          observation_count:tool.observation_count,included_count:tool.included_count,
          classification:tool.classification,execution_authority:tool.execution_authority,finding_authority:tool.finding_authority};
        if(deepseekAgentFallbackPlanReceipt)deepseekAgentFallbackPlanReceipt={task_id:deepseekAgentFallbackPlanReceipt.task_id,
          turn_id:deepseekAgentFallbackPlanReceipt.turn_id,model:deepseekAgentFallbackPlanReceipt.model,
          response_id:deepseekAgentFallbackPlanReceipt.response_id,decision:deepseekAgentFallbackPlanReceipt.decision,
          tool_name:deepseekAgentFallbackPlanReceipt.tool_name,plan_sha256:deepseekAgentFallbackPlanReceipt.plan_sha256,
          execution_authority:deepseekAgentFallbackPlanReceipt.execution_authority,
          finding_authority:deepseekAgentFallbackPlanReceipt.finding_authority};
        if(deepseekAgentNavigationPlanReceipt)deepseekAgentNavigationPlanReceipt={task_id:deepseekAgentNavigationPlanReceipt.task_id,
          turn_id:deepseekAgentNavigationPlanReceipt.turn_id,model:deepseekAgentNavigationPlanReceipt.model,
          response_id:deepseekAgentNavigationPlanReceipt.response_id,decision:deepseekAgentNavigationPlanReceipt.decision,
          tool_name:deepseekAgentNavigationPlanReceipt.tool_name,tool_arguments:deepseekAgentNavigationPlanReceipt.tool_arguments,
          plan_sha256:deepseekAgentNavigationPlanReceipt.plan_sha256,
          execution_authority:deepseekAgentNavigationPlanReceipt.execution_authority,
          finding_authority:deepseekAgentNavigationPlanReceipt.finding_authority};
        if(deepseekAgentToolFailureReceipt)deepseekAgentToolFailureReceipt={task_id:deepseekAgentToolFailureReceipt.task_id,
          turn_id:deepseekAgentToolFailureReceipt.turn_id,tool_name:deepseekAgentToolFailureReceipt.tool_name,
          failure_class:deepseekAgentToolFailureReceipt.failure_class,
          execution_authority:deepseekAgentToolFailureReceipt.execution_authority,
          finding_authority:deepseekAgentToolFailureReceipt.finding_authority};
        if(deepseekAgentNavigationToolReceipt)deepseekAgentNavigationToolReceipt={task_id:deepseekAgentNavigationToolReceipt.task_id,
          turn_id:deepseekAgentNavigationToolReceipt.turn_id,tool_name:deepseekAgentNavigationToolReceipt.tool_name,
          source_capture_id:deepseekAgentNavigationToolReceipt.source_capture_id,link_id:deepseekAgentNavigationToolReceipt.link_id,
          capture_id:deepseekAgentNavigationToolReceipt.capture_id,analysis_input_sha256:deepseekAgentNavigationToolReceipt.analysis_input_sha256,
          source_input_sha256:deepseekAgentNavigationToolReceipt.source_input_sha256,
          classification:deepseekAgentNavigationToolReceipt.classification,
          execution_authority:deepseekAgentNavigationToolReceipt.execution_authority,
          finding_authority:deepseekAgentNavigationToolReceipt.finding_authority};
        if(chat)deepseekChatReceipt={task_id:chat.task_id,model:chat.model,response_id:chat.response_id,finish_reason:chat.finish_reason,
          request_sha256:chat.request_sha256,task_context_sha256:chat.task_context_sha256,response_sha256:chat.response_sha256,
          response_chars:chat.response_chars,tools_offered:chat.tools_offered,execution_authority:chat.execution_authority,finding_authority:chat.finding_authority};
        deepseekChatUiState=captureState;
        browserSourceAnalysis=httpHistoryAgent?'not_tested':captureState.sourceScripts>0&&!!captureState.sourceCaptureId;
        sourceGraph=httpHistoryAgent?'not_tested':captureState.sourceGraphNodes>0;
        if(!chatLiveUi)console.error('DeepSeek live agent UI did not complete the task-bound read-only tool flow:',{liveState,captureState,plan:!!plan,tool:!!tool,chat:!!chat});
        await new Promise(resolve=>setTimeout(resolve,800));
        await fs.mkdir(evidenceDir,{recursive:true});
        try{
          if(!screenshotDisabled)await fs.writeFile(path.join(evidenceDir,'deepseek-chat-renderer.png'),(await captureSmokeScreenshot(win)).toPNG());
          const sources=screenshotDisabled?[]:await getDesktopCaptureSources({types:['window'],thumbnailSize:{width:1920,height:1200}});
          const own=sources.find(source=>source.name==='BlackboxAnalyze');
          if(own){await fs.writeFile(path.join(evidenceDir,'deepseek-chat-window.png'),own.thumbnail.toPNG());deepseekChatWindowCaptured=true;}
        }catch(error){captureErrors.push({target:'deepseek-chat-window',error:String(error.code||error.message||error).slice(0,160)});}
        try{
          await win.webContents.executeJavaScript(`(() => {switchTab('automation');const panel=document.querySelector('#tool-body'),cards=[...panel.querySelectorAll('.tool-card')],card=panel?.querySelector(${JSON.stringify(agentFailureFeedback?'.tool-card.failed':'.tool-card.completed')})||cards.at(-1);if(!panel||!card)return false;card.scrollIntoView({block:'nearest'});return true})()`);
          await new Promise(resolve=>setTimeout(resolve,220));
          const sources=screenshotDisabled?[]:await getDesktopCaptureSources({types:['window'],thumbnailSize:{width:1920,height:1200}});
          const own=sources.find(source=>source.name==='BlackboxAnalyze');
          if(own){await fs.writeFile(path.join(evidenceDir,'deepseek-agent-tool-window.png'),own.thumbnail.toPNG());deepseekAgentToolWindowCaptured=true;}
        }catch(error){captureErrors.push({target:'deepseek-agent-tool-window',error:String(error.code||error.message||error).slice(0,160)});}
      }
      await win.webContents.executeJavaScript(`document.querySelector('[data-tab="network"]').click()`);
      if(process.env.BBA_SMOKE_TASKS==='1'){
        const detailRow=rows.find(row=>new URL(row.url).pathname==='/observed');
        if(detailRow){
          const rowId=JSON.stringify(String(detailRow.id));
          httpHistoryDetailChecks.observed_request=await win.webContents.executeJavaScript(`(() => {
            const row=[...document.querySelectorAll('#tool-body tr[data-id]')].find(item=>item.dataset.id===${rowId});
            if(!row)return false;row.click();
            const body=document.querySelector('#tool-body');
            return !!body.querySelector('.http-request-detail') && body.querySelectorAll('.http-header-section').length===2 &&
              body.textContent.includes('请求头')&&body.textContent.includes('响应头')&&body.textContent.includes('[redacted]')&&
              body.textContent.includes('正文未观测')&& !body.textContent.includes('fixture-secret') && !body.textContent.includes('alice@example.test');
          })()`);
          httpHistoryDetail=httpHistoryDetailChecks.observed_request;
        }else{httpHistoryDetail=false;httpHistoryDetailChecks.observed_request=false;}
        if(process.env.BBA_SMOKE_BROWSER_ACTION_TRACE==='1'){
          const formRow=rows.find(row=>new URL(row.url).pathname==='/form-submit');
          const upstreamFailureRow=rows.find(row=>new URL(row.url).pathname==='/transport-fail');
          if(!formRow||!upstreamFailureRow)httpHistoryDetail=false;
          else{
            await win.webContents.executeJavaScript("document.querySelector('.http-back')?.click()");
            const formId=JSON.stringify(String(formRow.id)),upstreamFailureId=JSON.stringify(String(upstreamFailureRow.id));
            let detailRowsReady=false;
            for(let i=0;i<30;i++){
              detailRowsReady=await win.webContents.executeJavaScript(`(() => {const ids=[...document.querySelectorAll('#tool-body tr[data-id]')].map(row=>row.dataset.id);return ids.includes(${formId})&&ids.includes(${upstreamFailureId})})()`);
              if(detailRowsReady)break;
              await new Promise(resolve=>setTimeout(resolve,50));
            }
            httpHistoryDetailChecks.form_row_rendered=await win.webContents.executeJavaScript(`!![...document.querySelectorAll('#tool-body tr[data-id]')].find(item=>item.dataset.id===${formId})`);
            httpHistoryDetailChecks.upstream_failure_row_rendered=await win.webContents.executeJavaScript(`!![...document.querySelectorAll('#tool-body tr[data-id]')].find(item=>item.dataset.id===${upstreamFailureId})`);
            httpHistoryDetailChecks.request_shape=await win.webContents.executeJavaScript(`(() => {
              const row=[...document.querySelectorAll('#tool-body tr[data-id]')].find(item=>item.dataset.id===${formId});
              if(!row)return false;row.click();const body=document.querySelector('#tool-body');
              return body.textContent.includes('请求正文形状')&&body.textContent.includes('URL 编码表单')&&
                body.textContent.includes('表单键值对')&&body.textContent.includes('表单 URL 编码')&&
                body.textContent.includes('参数角色：表单字段')&&!body.textContent.includes('private_field')&&
                !body.textContent.includes('fixture-form-private-value')&&
                body.textContent.includes('正文、表单键和值及文件路径不保存');
            })()`);
            if(httpHistoryDetailChecks.request_shape){
              try{await new Promise(resolve=>setTimeout(resolve,150));if(!screenshotDisabled)await fs.writeFile(path.join(evidenceDir,'http-request-shape-detail.png'),(await captureSmokeScreenshot(win)).toPNG());}
              catch(error){captureErrors.push({target:'http-request-shape-detail',error:String(error.code||error.message||error).slice(0,120)});}
            }
            await win.webContents.executeJavaScript("document.querySelector('.http-back')?.click()");
            for(let i=0;i<30;i++){
              httpHistoryDetailChecks.upstream_failure_row_rendered=await win.webContents.executeJavaScript(`!![...document.querySelectorAll('#tool-body tr[data-id]')].find(item=>item.dataset.id===${upstreamFailureId})`);
              if(httpHistoryDetailChecks.upstream_failure_row_rendered)break;
              await new Promise(resolve=>setTimeout(resolve,50));
            }
            httpHistoryDetailChecks.upstream_502=upstreamFailureRow.status===502&&upstreamFailureRow.transport_error_class===undefined;
            httpHistoryDetailChecks.not_mislabeled_transport_error=await win.webContents.executeJavaScript(`(() => {
              const row=[...document.querySelectorAll('#tool-body tr[data-id]')].find(item=>item.dataset.id===${upstreamFailureId});
              if(!row)return false;row.click();const body=document.querySelector('#tool-body');
              return body.querySelector('.http-status')?.textContent==='502'&&
                body.querySelector('.http-transport-note')===null;
            })()`);
            if(httpHistoryDetailChecks.upstream_502&&httpHistoryDetailChecks.not_mislabeled_transport_error){
              try{await new Promise(resolve=>setTimeout(resolve,150));if(!screenshotDisabled)await fs.writeFile(path.join(evidenceDir,'http-upstream-502-detail.png'),(await captureSmokeScreenshot(win)).toPNG());}
              catch(error){captureErrors.push({target:'http-upstream-502-detail',error:String(error.code||error.message||error).slice(0,120)});}
            }
            httpHistoryDetail=httpHistoryDetail&&httpHistoryDetailChecks.request_shape&&
              httpHistoryDetailChecks.upstream_failure_row_rendered&&httpHistoryDetailChecks.upstream_502&&
              httpHistoryDetailChecks.not_mislabeled_transport_error;
          }
        }
      }
      const dir = evidenceDir; await fs.mkdir(dir, { recursive: true });
        if(process.env.BBA_SMOKE_FOREGROUND_CAPTURE==='1'){
          win.show();win.focus();view.webContents.focus();
          for(let i=0;i<20;i++){
            const foreground=await win.webContents.executeJavaScript(`document.visibilityState==='visible'`).catch(()=>false);
            if(foreground&&win.isFocused())break;
            await new Promise(resolve=>setTimeout(resolve,50));
          }
        }
        let browserViewDiagnostics=null;
        try{
          const page=await view.webContents.executeJavaScript(`(() => {const body=document.body,rect=body?.getBoundingClientRect();return {readyState:document.readyState,title:document.title,
            bodyHasContent:!!body?.textContent?.trim(),bodyWidth:rect?.width??0,bodyHeight:rect?.height??0,
            bodyBackground:body?getComputedStyle(body).backgroundColor:'unavailable',visibilityState:document.visibilityState}})()`);
          const slot=await win.webContents.executeJavaScript(`(() => {const el=document.querySelector('#browser-slot'),r=el.getBoundingClientRect(),w=document.querySelector('#target-webview'),b=w?.getBoundingClientRect();return {opened,stopped,slot:{x:r.x,y:r.y,width:r.width,height:r.height},placeholderHidden:document.querySelector('#browser-placeholder').hidden,webview:{exists:!!w,visible:!!w&&getComputedStyle(w).display!=='none'&&b.width>0&&b.height>0,bounds:b?{x:b.x,y:b.y,width:b.width,height:b.height}:null,guestId:w?.getWebContentsId?.()??null}}})()`);
          browserViewDiagnostics={visible:view.getVisible(),windowVisible:win.isVisible(),windowFocused:win.isFocused(),windowMinimized:win.isMinimized(),bounds:slot.webview.bounds,url:view.webContents.getURL(),
            isLoading:view.webContents.isLoadingMainFrame(),web_contents_focused:view.webContents.isFocused(),page,slot,last_bounds_request:lastBrowserBoundsRequest};
        }catch(error){browserViewDiagnostics={state:'unavailable',error:String(error.code||error.message||error).slice(0,120)};}
        const taskProxyRequired=process.env.BBA_SMOKE_TASKS==='1';
        const proxySnapshot=targetProxy?.getSnapshot?.()||null;
        const taskProxyPassed=!taskProxyRequired||Boolean(targetProxyConfigured&&proxySnapshot?.state==='ready'&&
          proxySnapshot.origin===activeTask?.target_origin&&proxySnapshot.forwarded_requests>0&&
          smokeTaskObservedFixtureRequestCount>0);
        const taskLocalProxy={passed:taskProxyRequired?taskProxyPassed:'not_required',
          state:proxySnapshot?.state||(taskProxyRequired?'unavailable':'not_required'),
          task_id:browserTaskId||null,target_origin:proxySnapshot?.origin||null,
          session_proxy_configured:targetProxyConfigured,
          local_bind_host:proxySnapshot?.local_bind_host||null,local_port:proxySnapshot?.local_port||null,
          transport_mode:proxySnapshot?.transport_mode||null,
          forwarded_requests:proxySnapshot?.forwarded_requests||0,
          rejected_requests:proxySnapshot?.rejected_requests||0,
          connect_requests:proxySnapshot?.connect_requests||0,
          connect_scope_rejections:proxySnapshot?.connect_scope_rejections||0,
          connect_readiness_rejections:proxySnapshot?.connect_readiness_rejections||0,
          upstream_errors:proxySnapshot?.upstream_errors||0,
          https_tunnels_opened:proxySnapshot?.https_tunnels_opened||0,
          fixture_observed_request_count:smokeTaskObservedFixtureRequestCount};
        let taskProxyUi='not_tested',taskProxyUiCapture=false;
        if(taskProxyRequired){
          try{
            taskProxyUi=await win.webContents.executeJavaScript(`(() => {switchTab('intercept');const card=document.querySelector('.task-proxy-status');return {state:card?.dataset.state||'missing',text:card?.textContent||'',configured:taskProxyState.session_proxy_configured===true}})()`);
            await new Promise(resolve=>setTimeout(resolve,120));
            await fs.mkdir(evidenceDir,{recursive:true});
            if(!screenshotDisabled){await fs.writeFile(path.join(evidenceDir,'task-proxy-status.png'),(await captureSmokeScreenshot(win)).toPNG());
            taskProxyUiCapture=true;}
            await win.webContents.executeJavaScript("switchTab('network')");
          }catch(error){captureErrors.push({target:'task-proxy-status',error:String(error.code||error.message||error).slice(0,120)});}
        }
        const taskProxyUiPass=!taskProxyRequired||(taskProxyUi?.state==='ready'&&taskProxyUi?.configured===true&&
          taskProxyUi?.text.includes('已接管浏览器会话')&&taskProxyUi?.text.includes('HTTP 转发')&&(screenshotDisabled||taskProxyUiCapture));
        const existingReportExportPass=smokeExistingReportTaskId?existingReportExport===true:existingReportExport==='not_tested';
        const interceptionPass=browserInterceptionSmoke==='not_tested'||browserInterceptionSmoke.passed===true;
        const actionTracePass=process.env.BBA_SMOKE_BROWSER_ACTION_TRACE==='1'?browserActionTrace===true:browserActionTrace==='not_tested';
        const formDocumentBindingPass=process.env.BBA_SMOKE_FORM_DOCUMENT_BINDING==='1'?formDocumentBinding===true:formDocumentBinding==='not_tested';
        const agentFailureFeedbackPass=process.env.BBA_SMOKE_AGENT_FAILURE_FEEDBACK==='1'?agentFailureFeedbackUi===true:agentFailureFeedbackUi==='not_tested';
        const finalTaskReportExportPass=process.env.BBA_SMOKE_TASK_REPORT_EXPORT_FINAL==='1'?taskReportFinalExport===true:taskReportFinalExport==='not_tested';
        const modelPanelPass=smokeHttpHistoryAgent
          ?modelBCandidate==='not_tested'&&modelAInputPreflight==='not_tested'&&modelBForwards===0
          :smokeAgentInitialPlanFailure?initialPlanFailureRecovered===true:
            (smokeAgentSafeNavigation||modelBCandidate===true)?modelReceiptsVisible===true:modelPanelVisible;
        const postFormInterceptionLane=process.env.BBA_SMOKE_INTERCEPT_POST_FORM_EDIT==='1';
        const taskReportExportOnly=process.env.BBA_SMOKE_TASK_REPORT_EXPORT_ONLY==='1';
        const basePassed = taskReportExportOnly
          ?process.env.BBA_SMOKE_TASK_REPORT_EXPORT_FORMAT==='html'&&taskReportExport===true&&
            taskReportFinalExport==='not_tested'&&existingReportExport==='not_tested'
          : postFormInterceptionLane
          ?title === 'Desktop local smoke' && isolation.require === 'undefined' && isolation.bridge === 'undefined' &&
            clicked === '点击已生效' && rows.some(r => r.status === 200) && blockedExternal && pauseControl.passed &&
            browserInterceptionSmoke?.passed===true && taskProxyPassed && taskProxyUiPass && taskPanel===true && browserObservation===true && taskReportExport===true &&
            modelBForwards===0
            :title === 'Desktop local smoke' && isolation.require === 'undefined' && isolation.bridge === 'undefined' && clicked === '点击已生效' && rows.some(r => r.status === 200) && blockedExternal && pauseControl.passed && modelPanelPass && interceptionPass && taskProxyPassed && taskProxyUiPass && taskPanel !== false && browserObservation !== false && browserPageRequestBinding!==false && browserPageResponseBinding!==false && actionTracePass && formDocumentBindingPass && httpHistoryPrivacy !== false && httpHistoryDetail !== false && taskEventStream !== false && taskEventStreamResumed !== false && browserSourceAnalysis!==false && sourceGraph!==false && sourcePanelSummary!==false && modelBCandidate!==false && chatFailureUi!==false && chatLiveUi!==false && agentFailureFeedbackPass && taskReportExport!==false && existingReportExportPass && finalTaskReportExportPass;
        const smokeReport={screenshot_capture_requested:!screenshotDisabled,screenshot_capture_api_calls:screenshotCaptureApiCalls,screenshots_disabled:screenshotDisabled,passed:basePassed,evaluation_scope:taskReportExportOnly?'task_report_html_export_only':postFormInterceptionLane?'task_bound_post_form_interception_report':'full_desktop_smoke',renderedChromiumPass:process.env.BBA_SMOKE_REQUIRE_RENDERED_CHROMIUM==='1'?'pending':'not_required',smoke_run_id:process.env.BBA_SMOKE_RUN_ID||null,task_id:smokeTaskId,interception_task_id:smokeInterceptionTaskId,title,isolation,clicked,blockedExternal,pausedRequestBlocked,pauseControl,modelsVisible,modelPanelVisible,modelReceiptsVisible,modelPanelPass,browser_interception:browserInterceptionSmoke,task_local_proxy:taskLocalProxy,task_proxy_ui:taskProxyUi,task_proxy_ui_capture:taskProxyUiCapture,taskPanel,browserObservation,browserPageRequestBinding,browserPageResponseBinding,browserActionTrace,httpHistoryPrivacy,httpHistoryDetail,taskEventStream,taskEventStreamResumed,browserSourceAnalysis,sourceGraph,sourcePanelSummary,chatFailureUi,chatLiveUi,httpHistoryAgentUi,httpHistoryAgentAnswer:deepseekChatUiState?.historyAnswer||'not_tested',agentFailureFeedbackUi,chromiumCaptured,browserViewDiagnostics,deepseekChatReceipt,deepseekAgentPlanReceipt,deepseekAgentFinalPlanReceipt,deepseekAgentFallbackPlanReceipt,deepseekAgentToolReceipt,deepseekAgentToolFailureReceipt,deepseekChatUiState,deepseekChatWindowCaptured,deepseekAgentToolWindowCaptured,
          requests:rows.map(publicNetworkRecord),modelBCandidate,modelAInputPreflight,modelReceiptsDiagnostic,formDocumentBinding,taskReportExport,taskReportFinalExport,taskReportFinalExportFailure,httpHistoryDetailChecks,
         safeNavigationAgent:smokeAgentSafeNavigation,safeNavigationAgentUi,
         safeNavigationPlanFailureRecovered,
         initialPlanFailureRecovered,deepseekAgentPlanFailureReceipt,
         deepseekAgentNavigationPlanReceipt,deepseekAgentNavigationToolReceipt,
         existingReportExport,
         model_forwards:modelBForwards,model_a_forwards:0,accuracy_evaluated:false};
       try{if(!screenshotDisabled)await fs.writeFile(path.join(dir,'workbench.png'),(await captureSmokeScreenshot(win)).toPNG());}
       catch(error){captureErrors.push({target:'workbench',error:String(error.code||error.message||error).slice(0,160)});}
       try{if(!screenshotDisabled){await fs.writeFile(path.join(dir,'chromium.png'),(await captureSmokeScreenshot(view.webContents)).toPNG());chromiumCaptured=true;}}
       catch(error){captureErrors.push({target:'chromium',error:String(error.code||error.message||error).slice(0,160)});}
       try{
         const sources=screenshotDisabled?[]:await getDesktopCaptureSources({types:['window'],thumbnailSize:{width:1920,height:1200}});
         const own=sources.find(s=>s.id===win.getMediaSourceId());
         if(own){await fs.writeFile(path.join(dir,'desktop-window.png'),own.thumbnail.toPNG());desktopWindowCaptured=true;}
       }catch(error){captureErrors.push({target:'desktop-window',error:String(error.code||error.message||error).slice(0,160)});}
      const renderedChromiumPass=process.env.BBA_SMOKE_REQUIRE_RENDERED_CHROMIUM==='1'
        ?browserViewDiagnostics?.visible===true&&browserViewDiagnostics?.windowVisible===true&&
         browserViewDiagnostics?.page?.visibilityState==='visible'&&browserViewDiagnostics?.page?.bodyHasContent===true&&
         browserViewDiagnostics?.slot?.webview?.visible===true&&browserViewDiagnostics?.bounds?.width>0&&browserViewDiagnostics?.bounds?.height>0&&desktopWindowCaptured
        :true;
       smokeReport.chromiumCaptured = chromiumCaptured;
       smokeReport.task_window_captured = taskWindowCaptured;
      smokeReport.desktop_window_captured = desktopWindowCaptured;
       smokeReport.renderedChromiumPass=process.env.BBA_SMOKE_REQUIRE_RENDERED_CHROMIUM==='1'?renderedChromiumPass:'not_required';
       smokeReport.passed=basePassed&&renderedChromiumPass;
       smokeReport.capture_errors=captureErrors;
        smokeReport.screenshot_capture_api_calls=screenshotCaptureApiCalls;
       await fs.writeFile(path.join(dir,'smoke.json'),JSON.stringify(smokeReport,null,2));
      process.exitCode = smokeReport.passed ? 0 : 1;
    } catch (e) {
      traceSmokeStartup('smoke_failed',{error:String(e?.stack||e?.message||e).slice(0,1200)});
      console.error(e); process.exitCode = 1;
    }
    finally {
      fixture.close();win.close();
      const proxy=targetProxy;targetProxy=null;targetProxyConfigured=false;
      try{await proxy?.close();}catch{}
      app.exit(process.exitCode||0);
    }
  } else if (mcpBrowser) {
    browserMcpBridge=await startBrowserMcp();
    log('DOM 优先浏览器 MCP 已就绪；仅限应用授权的本机靶场，未使用截图');
  } else if (process.env.BBA_SIMPLE_UI === '1') {
    // The compact UI has no browser slot, so it cannot answer the
    // browser-view-ready handshake. Auto-restoring a task would create a webview
    // nobody can attach to, time out after 8s, and kill the app. Start clean
    // instead; the operator opens a task explicitly.
    traceSmokeStartup('simple_ui_skips_task_restore');
  } else { void restoreLastTask().catch(()=>{}); }
}).catch(error=>{
  // A rejected startup promise otherwise leaves the BrowserWindow and Electron
  // event loop alive with no usable workbench. Fail closed and surface the
  // startup cause to the caller (including isolated E2E runs).
  traceSmokeStartup('startup_failed',{error:String(error?.stack||error).slice(0,1200)});
  console.error('Desktop startup failed:',error?.stack||error);
  process.exitCode=1;
  app.exit(1);
});
let rlhfServerProc = null;
let rlhfStudioWindow = null;

async function ensureRlhfBackendRunning() {
  const healthUrl = 'http://127.0.0.1:8870/api/rlhf/meta';
  try {
    const res = await fetch(healthUrl, { signal: AbortSignal.timeout(1200) });
    if (res.ok) return true;
  } catch {}

  let stderrTail = '';
  let exitedCode = null;
  if (!rlhfServerProc || rlhfServerProc.killed) {
    const { spawn } = require('node:child_process');
    const dataDir = app.isPackaged
      ? path.join(app.getPath('userData'), 'rlhf_platform')
      : path.join(REPO_ROOT, 'artifacts', 'rlhf_platform');
    const bootCode =
      'import os, sys; '
      + '[sys.path.insert(0, p) for p in reversed([os.getcwd()] + [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]) if p and p not in sys.path]; '
      + 'from app.rlhf_platform import run_server; run_server(8870)';
    rlhfServerProc = spawn(TASK_PYTHON, ['-c', bootCode], {
      cwd: REPO_ROOT,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: {
        ...process.env,
        PYTHONPATH: REPO_ROOT,
        PYTHONIOENCODING: 'utf-8',
        PYTHONUNBUFFERED: '1',
        BBA_RLHF_DB_PATH: path.join(dataDir, 'annotations.db'),
      },
    });
    rlhfServerProc.stderr?.on('data', chunk => {
      stderrTail = (stderrTail + String(chunk)).slice(-800);
    });
    rlhfServerProc.on('exit', code => {
      exitedCode = code;
      rlhfServerProc = null;
    });
  }

  for (let i = 0; i < 30; i++) {
    if (exitedCode !== null) {
      throw new Error(`RLHF backend exited (${exitedCode}): ${stderrTail.trim() || 'no stderr'}`);
    }
    try {
      const res = await fetch(healthUrl, { signal: AbortSignal.timeout(800) });
      if (res.ok) return true;
    } catch {}
    await new Promise(r => setTimeout(r, 400));
  }
  throw new Error(`RLHF backend (:8870) failed to start${stderrTail ? `: ${stderrTail.trim()}` : ''}`);
}

async function openRlhfStudioWindow() {
  await ensureRlhfBackendRunning();
  if (rlhfStudioWindow && !rlhfStudioWindow.isDestroyed()) {
    if (rlhfStudioWindow.isMinimized()) rlhfStudioWindow.restore();
    rlhfStudioWindow.show();
    rlhfStudioWindow.focus();
    return { ok: true, url: rlhfStudioWindow.webContents.getURL() };
  }

  let targetUrl = 'http://127.0.0.1:8870/rlhf';
  try {
    const nextRes = await fetch('http://127.0.0.1:3100', { signal: AbortSignal.timeout(800) });
    if (nextRes.ok) targetUrl = 'http://127.0.0.1:3100';
  } catch {}

  rlhfStudioWindow = new BrowserWindow({
    width: 1420,
    height: 900,
    minWidth: 1024,
    minHeight: 680,
    title: 'Blackbox Analyze · DPO / RLHF 训练与蒸馏工作台',
    backgroundColor: '#050811',
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  rlhfStudioWindow.on('closed', () => { rlhfStudioWindow = null; });
  await rlhfStudioWindow.loadURL(targetUrl);
  rlhfStudioWindow.show();
  rlhfStudioWindow.focus();
  return { ok: true, url: targetUrl };
}

let shuttingDown = false;
function cleanupAllRuntimeHandles() {
  if (rlhfServerProc && !rlhfServerProc.killed) {
    try { rlhfServerProc.kill(); } catch {}
    rlhfServerProc = null;
  }
  stopManagedSseStream();
  stopManagedHeartbeat();
  void flushManagedAuditQueue();
  if (managedSession?.token && managedSession?.serverUrl) {
    void managedAuthClient.logout({ serverUrl: managedSession.serverUrl, token: managedSession.token }).catch(() => {});
  }
  if (adminControlServer) {
    void adminControlServer.stop().catch(() => {});
    adminControlServer = null;
  }
  if (dshBridge) {
    const bridge = dshBridge;
    dshBridge = null;
    try { void bridge.close().catch(() => {}); } catch {}
  }
  stopTaskEventStream();
  stopInterruptedRecoveryWatch();
  try { auditPipe?.stop(); } catch { /* already gone */ }
  try { sessionExportEndpoint?.stop().catch(() => {}); } catch { /* already gone */ }
  const proxy = targetProxy; targetProxy = null; targetProxyConfigured = false;
  try { void proxy?.close().catch(() => {}); } catch {}
}

function shutdownAndExit(exitCode = 0) {
  if (shuttingDown) return;
  shuttingDown = true;
  try { tray?.destroy(); tray = null; } catch {}
  cleanupAllRuntimeHandles();
  if (browserMcpBridge && !browserMcpClosing) {
    browserMcpClosing = true;
    const bridge = browserMcpBridge; browserMcpBridge = null;
    try { void bridge.close().catch(() => {}); } catch {}
  }
  try {
    if (view && !view.webContents.isDestroyed()) view.webContents.close();
  } catch {}
  try {
    if (win && !win.isDestroyed()) win.destroy();
  } catch {}
  const timer = setTimeout(() => {
    try { app.exit(exitCode); } catch { process.exit(exitCode); }
  }, 350);
  if (typeof timer.unref === 'function') timer.unref();
  try { app.quit(); } catch {}
}

app.on('before-quit', event => {
  if (browserMcpBridge && !browserMcpClosing) {
    event.preventDefault();
    browserMcpClosing = true;
    const bridge = browserMcpBridge; browserMcpBridge = null;
    cleanupAllRuntimeHandles();
    void bridge.close().catch(() => {}).finally(() => shutdownAndExit(0));
    return;
  }
  cleanupAllRuntimeHandles();
});
// The session-chain probe opens and closes its own windows mid-run, so the
// ordinary "last window closed => quit" rule would end the process (exit 0) before
// it writes a verdict — which is exactly how the packaged probe failed silently.
// Closing the window keeps the app alive in the tray: an investigation run and the
// kernel process should not die because the operator tidied their desktop. Quitting
// happens from the tray menu or the app menu, never from the close button.
app.on('window-all-closed', () => {
  if (sessionChainMode) return;
  if (appEdition === 'admin' || (appEdition === 'managed' && !managedSession)) {
    app.quit();
  }
});

// The tray is how a resident app is reachable again after the window is closed.
// Without it, hiding on close would strand the process with no way back.
let tray = null;
function ensureTray() {
  if (tray || sessionChainMode) return tray;
  try {
    const image = nativeImage.createFromPath(path.join(__dirname, 'build', 'tray.png'));
    tray = new Tray(image.isEmpty() ? nativeImage.createEmpty() : image);
    tray.setToolTip('Blackbox Analyze');
    tray.setContextMenu(Menu.buildFromTemplate([
      { label: '打开工作台', click: () => showWindow() },
      { type: 'separator' },
      { label: '退出', click: () => { shutdownAndExit(0); } },
    ]));
    tray.on('click', () => showWindow());
  } catch (error) {
    console.error('[tray] unavailable:', String(error?.message || error).slice(0, 160));
  }
  return tray;
}

function showWindow() {
  if (!win || win.isDestroyed()) return;
  if (win.isMinimized()) win.restore();
  win.show();
  win.focus();
}

// Closing hides; the process and the kernel keep running.
function hideToTray() {
  if (!win || win.isDestroyed()) return;
  win.hide();
  ensureTray();
}
