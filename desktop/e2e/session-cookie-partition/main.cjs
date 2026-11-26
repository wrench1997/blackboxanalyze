'use strict';

// Decisive check for "the imported session really reaches the browser".
//
// The Python contract proves that the *right cookies* were decrypted and scoped.
// It cannot prove that Chromium then stores and sends them, which is the actual
// product claim.  So this probe:
//
//   1. writes one origin cookie into a real task partition, through the same
//      `installSessionCookies` the app uses;
//   2. opens a window bound to that partition and navigates to a loopback
//      fixture;
//   3. asks the fixture, server-side, whether it saw the cookie — the browser's
//      own request is the evidence;
//   4. repeats with a *different* task partition, which must NOT see it;
//   5. rewrites nothing: the cookie value is random per run, compared only
//      inside this process, and never written to the report.
//
// Only loopback traffic is generated.  No screenshot is taken: the evidence is
// the HTTP request the fixture received.

const { app, BrowserWindow, session } = require('electron');
const { randomBytes, randomUUID } = require('node:crypto');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { installSessionCookies, countOriginCookies } = require('../../session-cookie-install.cjs');
const { taskPartition } = require('../../task-browser-session.cjs');

// Ports the desktop already treats as authorized local fixtures.
const FIXTURE_PORTS = [19793, 19791, 18762, 18761];

const COOKIE_NAME = 'bba_session_probe';
const COOKIE_VALUE = randomBytes(18).toString('hex');
const FOREIGN_NAME = 'bba_foreign_probe';
const FOREIGN_VALUE = randomBytes(18).toString('hex');

// Electron's Windows-style `--` delimiter ends up in argv, so skip it rather
// than mistaking it for the result path.  (Getting this wrong once created a
// directory named `out.json`, which is why the parse is explicit.)
const argv = process.argv[2] === '--' ? process.argv.slice(3) : process.argv.slice(2);
const resultPath = argv[0];
const profilePath = argv[1];
if (typeof resultPath !== 'string' || !resultPath ||
    typeof profilePath !== 'string' || !profilePath) {
  process.stderr.write('e2e_arguments_invalid\n');
  process.exit(2);
}

let server = null;
let port = null;
let windows = [];
// Server-side ledger: which request carried which probe cookie.
const seen = [];

const failures = [];
function check(name, condition) {
  if (!condition) failures.push(name);
  return condition;
}

async function listenOnAllowedPort(httpServer) {
  for (const candidate of FIXTURE_PORTS) {
    const bound = await new Promise(resolve => {
      const onError = () => { httpServer.off('listening', onListening); resolve(false); };
      const onListening = () => { httpServer.off('error', onError); resolve(true); };
      httpServer.once('error', onError);
      httpServer.once('listening', onListening);
      httpServer.listen({ host: '127.0.0.1', port: candidate, exclusive: true });
    });
    if (bound) return candidate;
  }
  throw new Error('no_authorized_fixture_port_available');
}

function closeServer() {
  return new Promise(resolve => {
    if (!server?.listening) return resolve();
    server.close(() => resolve());
  });
}

function parseCookies(header) {
  const out = new Map();
  for (const part of String(header || '').split(';')) {
    const index = part.indexOf('=');
    if (index <= 0) continue;
    out.set(part.slice(0, index).trim(), part.slice(index + 1).trim());
  }
  return out;
}

/**
 * Open a window in `partition`, navigate to the fixture, and let the fixture
 * decide what was sent.  Returns nothing: the server ledger is the evidence.
 */
async function visit(partition, tag) {
  const win = new BrowserWindow({
    show: false,
    webPreferences: {
      partition,
      nodeIntegration: false,
      contextIsolation: true,
      sandbox: true,
      offscreen: false,
    },
  });
  windows.push(win);
  const loaded = new Promise(resolve => {
    let settled = false;
    const done = value => { if (!settled) { settled = true; resolve(value); } };
    win.webContents.once('did-finish-load', () => done(true));
    win.webContents.once('did-fail-load', (_event, code, description) =>
      done({ error: `${code}:${description}` }));
    setTimeout(() => done({ error: 'load_timeout' }), 15000);
  });
  try {
    await win.loadURL(`${originOf()}/probe?role=${encodeURIComponent(tag)}`);
  } catch (error) {
    return { tag, navigation: String(error?.message || 'load_failed') };
  }
  const outcome = await loaded;
  if (outcome !== true) return { tag, navigation: outcome?.error || 'load_failed' };
  return { tag, navigation: 'loaded' };
}

function originOf() {
  return `http://127.0.0.1:${port}`;
}

async function main() {
  server = http.createServer((request, response) => {
    const url = new URL(request.url, originOf());
    if (url.pathname !== '/probe') {
      response.writeHead(404, { 'content-type': 'text/plain', 'cache-control': 'no-store' });
      response.end('not found');
      return;
    }
    const cookies = parseCookies(request.headers.cookie);
    seen.push({
      role: url.searchParams.get('role') || '',
      carried_probe: cookies.has(COOKIE_NAME),
      // The comparison happens here and only a boolean leaves this scope.
      value_matches: cookies.get(COOKIE_NAME) === COOKIE_VALUE,
      carried_foreign: cookies.has(FOREIGN_NAME),
    });
    response.writeHead(200, { 'content-type': 'text/plain', 'cache-control': 'no-store' });
    response.end('ok');
  });
  port = await listenOnAllowedPort(server);
  const origin = originOf();

  const taskA = randomUUID();
  const taskB = randomUUID();
  const partitionA = taskPartition(taskA);
  const partitionB = taskPartition(taskB);
  check('partitions_are_distinct', partitionA !== partitionB);

  // 1. install into task A's real partition
  const sessionA = session.fromPartition(partitionA);
  const write = await installSessionCookies(sessionA.cookies, origin, [
    { name: COOKIE_NAME, value: COOKIE_VALUE, domain: '127.0.0.1', path: '/' },
    { name: FOREIGN_NAME, value: FOREIGN_VALUE, domain: 'evil.test', path: '/' },
  ]);
  check('one_cookie_written', write.installed === 1);
  check('foreign_cookie_refused',
    write.rows.some(row => row.name_class === 'rejected_domain_outside_origin'));
  check('write_report_has_no_value', !JSON.stringify(write).includes(COOKIE_VALUE));
  check('write_report_has_no_foreign_domain', !JSON.stringify(write).includes('evil.test'));

  // 2. the count read back from the partition
  const countA = await countOriginCookies(sessionA.cookies, origin);
  check('readback_matches_install', countA === write.installed);

  // 3. task B's partition must be untouched
  const countB = await countOriginCookies(session.fromPartition(partitionB).cookies, origin);
  check('other_partition_is_clean', countB === 0);

  // 4. the browser itself proves the cookie is live, and only in task A
  const visitA = await visit(partitionA, 'task-a');
  const visitB = await visit(partitionB, 'task-b');
  check('task_a_navigation_loaded', visitA.navigation === 'loaded');
  check('task_b_navigation_loaded', visitB.navigation === 'loaded');

  const rowA = seen.find(row => row.role === 'task-a');
  const rowB = seen.find(row => row.role === 'task-b');
  check('task_a_request_carried_probe', Boolean(rowA?.carried_probe));
  check('task_a_request_carried_the_installed_value', Boolean(rowA?.value_matches));
  check('task_b_request_carried_nothing', rowB ? rowB.carried_probe === false : false);
  check('foreign_cookie_never_sent', seen.every(row => row.carried_foreign === false));

  // 5. removing the session is possible without touching the other task
  await sessionA.clearStorageData({ origin, storages: ['cookies'] });
  const afterClearA = await countOriginCookies(sessionA.cookies, origin);
  check('task_a_session_cleared', afterClearA === 0);

  const report = {
    status: failures.length ? 'failed' : 'passed',
    ...(failures.length ? { failures } : {}),
    executor: 'Electron session.fromPartition + taskPartition naming',
    target_scope: 'authorized_127.0.0.1_fixture_only',
    origin_scheme: 'http',
    distinct_task_partitions: partitionA !== partitionB,
    cookie_written_into_task_partition: write.installed === 1,
    cookies_rejected_for_foreign_domain:
      write.rows.filter(row => row.name_class === 'rejected_domain_outside_origin').length,
    readback_cookie_count: countA,
    other_task_partition_cookie_count: countB,
    browser_request_carried_cookie: Boolean(rowA?.carried_probe),
    browser_request_value_verified: Boolean(rowA?.value_matches),
    clean_partition_request_carried_nothing: rowB ? rowB.carried_probe === false : null,
    foreign_cookie_sent_anywhere: seen.some(row => row.carried_foreign),
    cleared_task_partition_cookie_count: afterClearA,
    navigations: { task_a: visitA.navigation, task_b: visitB.navigation },
    request_count: seen.length,
    cookie_value_persisted: false,
    cookie_name_persisted: false,
    screenshot_requested: false,
    screenshot_capture_api_calls: 0,
    screenshot_artifact_count: 0,
    external_target_contacted: false,
  };

  fs.writeFileSync(resultPath, JSON.stringify(report, null, 2));
  for (const win of windows) { try { win.destroy(); } catch {} }
  windows = [];
  await closeServer();
  server = null;
  app.exit(report.status === 'passed' ? 0 : 1);
}

// userData must be redirected before the app becomes ready, so the disposable
// profile is the one Chromium actually uses.  Creating windows before `ready`
// would abort the process with no report, hence the explicit wait below.
fs.mkdirSync(profilePath, { recursive: true });
app.setPath('userData', profilePath);

app.whenReady().then(main).catch(async error => {
  try {
    fs.writeFileSync(resultPath, JSON.stringify({
      status: 'failed',
      failure_class: String(error?.message || 'e2e_failed').slice(0, 200),
      checks_that_failed: failures,
      cookie_value_persisted: false,
      cookie_name_persisted: false,
      screenshot_requested: false,
    }, null, 2));
  } catch {}
  for (const win of windows) { try { win.destroy(); } catch {} }
  try { await closeServer(); } catch {}
  app.exit(1);
});
