'use strict';

// Does an imported session survive the whole chain, from the API to the wire?
//
// Every link already has its own evidence, but the links have never been joined:
//
//   * `tests/test_audit_task_session_api.py` proves the API scopes cookies and
//     records the event, and stops there;
//   * `session-cookie-partition-e2e.cjs` proves Chromium stores and sends a
//     cookie in a task partition, but it *generates* that cookie locally and
//     never touches the API;
//   * `tests/test_auth_axis_projection.py` proves the auth axis reaches the
//     report, fed by an audit record built inside the test.
//
// So nothing yet proves the composed claim: what the API hands back is what the
// browser sends, and what the report then says about it.  That is the claim the
// product makes, and it is what this probe checks.
//
// It talks to a real task API over loopback HTTP, so the task id, the session
// event and the report are the server's, not a fixture's.  The cookie value is
// random per run and is compared only inside this process; the report records
// whether it leaked, never the value itself.  No screenshots: the evidence is
// (a) the fixture's own request ledger and (b) the API's report.

const { app, BrowserWindow, session } = require('electron');
const { randomBytes } = require('node:crypto');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { installSessionCookies } = require('./session-cookie-install.cjs');
const { taskPartition } = require('./task-browser-session.cjs');

// Ports the desktop already treats as authorized local fixtures.  Binding one
// of these is what lets the API create the task without a scope contract.
const FIXTURE_PORTS = [19793, 19791, 18762, 18761];

const COOKIE_NAME = 'bba_chain_session';
const COOKIE_VALUE = randomBytes(16).toString('hex');
const FOREIGN_VALUE = randomBytes(16).toString('hex');

// Usable from two places, and it must be the *same* code in both: the standalone
// probe app (`desktop/e2e/session-chain`) and the packaged workbench invoked with
// `--e2e-session-chain`.  A package that ran a different copy would prove nothing
// about what ships.
//
// `userDataDir` is optional: the packaged caller has to set it before `ready`,
// because `app.setPath` afterwards is too late.
async function runSessionChainProbe(options = {}) {
  apiBase = options.apiBase;
  resultPath = options.resultPath;
  const userDataDir = options.userDataDir;
  if (typeof apiBase !== 'string' || !/^http:\/\/127\.0\.0\.1:\d+$/.test(apiBase) ||
      typeof resultPath !== 'string' || !resultPath) {
    throw new Error('e2e_arguments_invalid');
  }
  if (typeof userDataDir === 'string' && userDataDir && !app.isReady()) {
    app.setPath('userData', userDataDir);
  }
  if (!app.isReady()) app.disableHardwareAcceleration();
  fs.mkdirSync(app.getPath('userData'), { recursive: true });
  report.api_base = apiBase;

  // Electron quits by default once the last window closes.  `visit()` destroys
  // its window before the chain finishes, so without this the process exits 0
  // mid-run and never writes a verdict (which is how the first attempt failed).
  app.on('window-all-closed', () => { /* stay alive for the rest of the chain */ });

  await app.whenReady();
  try {
    await main();
  } catch (error) {
    report.status = 'failed';
    report.failure_class = String(error?.message || error).slice(0, 200);
  }
  write();
  try { server?.close(); } catch { /* noop */ }
  return report;
}

module.exports = { runSessionChainProbe };

const failures = [];
// `api_base` is filled in by `runSessionChainProbe`: referencing `apiBase` here
// would hit its temporal dead zone (the `let` below has not run yet) and throw at
// module load — which on Windows surfaces as a modal error dialog, i.e. a hang.
const report = { schema: 'bba-session-chain-e2e-v1', api_base: null, checks: {}, failures };

function check(name, condition, detail) {
  report.checks[name] = condition === true;
  if (condition !== true) failures.push(detail === undefined ? name : `${name}:${detail}`);
  return condition === true;
}

// ---------------------------------------------------------------------------
// the two things this probe observes: the API's answers and the wire
// ---------------------------------------------------------------------------

function api(method, pathname, body) {
  return new Promise((resolve, reject) => {
    const payload = body === undefined ? null : Buffer.from(JSON.stringify(body), 'utf8');
    const url = new URL(pathname, apiBase);
    const request = http.request({
      host: url.hostname, port: url.port, path: url.pathname, method,
      headers: payload ? { 'content-type': 'application/json',
        'content-length': String(payload.length) } : {},
      timeout: 20000,
    }, response => {
      const chunks = [];
      response.on('data', chunk => chunks.push(chunk));
      response.on('end', () => {
        const text = Buffer.concat(chunks).toString('utf8');
        let parsed = null;
        try { parsed = JSON.parse(text); } catch { /* keep null */ }
        resolve({ status: response.statusCode, body: parsed, text });
      });
    });
    request.on('timeout', () => request.destroy(new Error('api_timeout')));
    request.on('error', reject);
    if (payload) request.write(payload);
    request.end();
  });
}

let server = null;
let port = null;
let fixtureOrigin = null;
const ledger = [];
// Assigned by `runSessionChainProbe`; kept module-level so `main()` and `api()`
// can use them without threading the values through every call.
let apiBase = null;
let resultPath = null;

function startFixture() {
  server = http.createServer((request, response) => {
    ledger.push({ url: request.url, cookie: String(request.headers.cookie || '') });
    response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
    response.end('<!doctype html><title>session chain</title><h1>ok</h1>');
  });
  return listenOnAllowedPort(server).then(chosen => {
    port = chosen;
    fixtureOrigin = `http://127.0.0.1:${chosen}`;
  });
}

function listenOnAllowedPort(httpServer) {
  return FIXTURE_PORTS.reduce((chain, candidate) => chain.then(found => {
    if (found) return found;
    return new Promise(resolve => {
      const onError = () => { httpServer.off('listening', onListening); resolve(null); };
      const onListening = () => { httpServer.off('error', onError); resolve(candidate); };
      httpServer.once('error', onError);
      httpServer.once('listening', onListening);
      httpServer.listen({ host: '127.0.0.1', port: candidate, exclusive: true });
    });
  }), Promise.resolve(null)).then(found => {
    if (found === null) throw new Error('no_authorized_fixture_port_available');
    return found;
  });
}

function parseCookieHeader(header) {
  const out = new Map();
  for (const part of String(header || '').split(';')) {
    const index = part.indexOf('=');
    if (index <= 0) continue;
    out.set(part.slice(0, index).trim(), part.slice(index + 1).trim());
  }
  return out;
}

function visitedSince(mark) {
  return ledger.slice(mark).filter(row => row.url === '/');
}

/**
 * Open a window in `partition`, load the fixture, and let the fixture's own
 * ledger decide whether the cookie was sent.
 */
function visit(partition) {
  const mark = ledger.length;
  const win = new BrowserWindow({
    show: false,
    webPreferences: { partition, nodeIntegration: false, contextIsolation: true, sandbox: true },
  });
  return new Promise(resolve => {
    let settled = false;
    const done = value => { if (!settled) { settled = true; resolve(value); } };
    win.webContents.once('did-finish-load', () => done(true));
    win.webContents.once('did-fail-load', () => done(false));
    setTimeout(() => done(false), 20000);
    win.loadURL(fixtureOrigin + '/').catch(() => done(false));
  }).then(loaded => {
    try { win.destroy(); } catch { /* already gone */ }
    const rows = visitedSince(mark);
    return { loaded, rows, cookies: rows.map(row => parseCookieHeader(row.cookie)) };
  });
}

// ---------------------------------------------------------------------------

async function main() {
  await startFixture();
  report.fixture_origin = fixtureOrigin;

  // 1. the API creates the task; the fixture port is why no scope contract is
  //    needed, and the origin is the server's own value, not ours.
  const created = await api('POST', '/api/audit/tasks', { target_url: fixtureOrigin });
  const task = created.body;
  if (!check('api_created_task', created.status === 202 && typeof task?.id === 'string',
      `${created.status}:${String(created.text).slice(0, 120)}`)) throw new Error('no_task');
  report.task_id = task.id;
  report.task_origin = task.target_origin;

  // 2. import a session through the API.  This is the step the desktop performs
  //    when the user pastes or imports a login.
  const imported = await api('POST', `/api/audit/tasks/${task.id}/session/import`, {
    mode: 'cookie_jar', consent: true,
    cookies: [{ name: COOKIE_NAME, value: COOKIE_VALUE, domain: '127.0.0.1' }],
  });
  const body = imported.body || {};
  check('import_succeeded', imported.status === 200,
    `${imported.status}:${String(imported.text).slice(0, 160)}`);
  check('import_returned_the_cookie',
    Array.isArray(body.cookies) && body.cookies.length === 1 &&
    body.cookies[0]?.value === COOKIE_VALUE, JSON.stringify(body.cookies?.length ?? null));
  check('import_recorded_the_event', body.recorded_event?.kind === 'session_import_observed',
    String(body.recorded_event?.kind));
  check('import_classified_as_authenticated',
    body.audit?.auth?.session_role_class === 'authenticated',
    String(body.audit?.auth?.session_role_class));

  // 3. install exactly what the API returned into the task's own partition.
  const partition = taskPartition(task.id);
  // `installSessionCookies` takes a `session.cookies` store, not the session.
  const installed = await installSessionCookies(
    session.fromPartition(partition).cookies, fixtureOrigin, body.cookies || []);
  check('installed_into_task_partition', installed.installed === 1 && installed.skipped === 0,
    `installed=${installed.installed} skipped=${installed.skipped}`);

  // 4. the browser's own request is the evidence.
  const first = await visit(partition);
  check('fixture_page_loaded', first.loaded);
  const sent = first.cookies.map(jar => jar.get(COOKIE_NAME)).filter(Boolean);
  check('browser_sent_the_imported_cookie', sent.includes(COOKIE_VALUE),
    `requests=${first.rows.length} sent=${sent.length}`);

  // 5. the report the user reads must agree, and must not carry the secret.
  const reported = await api('GET', `/api/audit/tasks/${task.id}/report`);
  const projection = reported.body?.session_import;
  report.report_state = projection?.state ?? null;
  check('report_authenticated', projection?.state === 'observed_authenticated',
    String(projection?.state));
  check('report_role_matches', projection?.session_role_class === 'authenticated',
    String(projection?.session_role_class));
  check('report_cookie_count_matches', projection?.imported_cookie_count === 1,
    String(projection?.imported_cookie_count));
  check('report_names_the_heuristic',
    projection?.classification_basis === 'cookie_name_shape_heuristic_v1');
  const serialised = JSON.stringify(reported.body || {});
  check('report_carries_no_cookie_value', !serialised.includes(COOKIE_VALUE));
  check('report_carries_no_cookie_name', !serialised.includes(COOKIE_NAME));

  // 6. negative control: a cookie for another host is refused outright, not
  //    turned into a silent no-op, and nothing is recorded for that task.
  const other = await api('POST', '/api/audit/tasks', { target_url: fixtureOrigin });
  const otherTask = other.body;
  if (!check('api_created_second_task', other.status === 202 &&
      typeof otherTask?.id === 'string', String(other.status))) throw new Error('no_second_task');
  const foreign = await api('POST', `/api/audit/tasks/${otherTask.id}/session/import`, {
    mode: 'cookie_jar', consent: true,
    cookies: [{ name: COOKIE_NAME, value: FOREIGN_VALUE, domain: 'example.com' }],
  });
  report.foreign_status = foreign.status;
  report.foreign_code = String(foreign.body?.detail ?? '');
  check('api_refuses_the_foreign_cookie', foreign.status === 400 &&
    report.foreign_code === 'no_cookie_applies_to_origin',
    `${foreign.status}:${report.foreign_code}`);
  const foreignReport = await api('GET', `/api/audit/tasks/${otherTask.id}/report`);
  check('refused_import_records_nothing',
    foreignReport.body?.session_import?.state === 'not_observed',
    String(foreignReport.body?.session_import?.state));

  // 7. in-app login: the mode the product actually recommends.  Nothing is read
  //    at import time, so the model must be told "observed, still anonymous" —
  //    and then, once the user logs in inside the task partition, the same
  //    observation must be refreshable.  Without the refresh the model would sit
  //    at anonymous forever while the browser is fully logged in.
  const inapp = await api('POST', '/api/audit/tasks', { target_url: fixtureOrigin });
  const inappTask = inapp.body;
  if (!check('api_created_in_app_task', inapp.status === 202 &&
      typeof inappTask?.id === 'string', String(inapp.status))) throw new Error('no_in_app_task');
  const declared = await api('POST', `/api/audit/tasks/${inappTask.id}/session/import`, {
    mode: 'in_app_login',
  });
  check('in_app_login_import_accepted', declared.status === 200,
    `${declared.status}:${String(declared.text).slice(0, 120)}`);
  check('in_app_login_reads_nothing',
    Array.isArray(declared.body?.cookies) && declared.body.cookies.length === 0);
  const beforeReport = await api('GET', `/api/audit/tasks/${inappTask.id}/report`);
  const before = beforeReport.body?.session_import;
  report.in_app_login_before = before?.state ?? null;
  check('in_app_login_starts_unauthenticated',
    before?.state === 'observed_unauthenticated' &&
    before?.model_context_effect === 'auth_axis_observed_no_session',
    `${before?.state}:${before?.model_context_effect}`);

  // The user logs in inside the task's own browser: this is the partition
  // acquiring a session cookie, exactly as a real login would.
  const inappPartition = taskPartition(inappTask.id);
  const loggedIn = await installSessionCookies(
    session.fromPartition(inappPartition).cookies, fixtureOrigin,
    [{ name: COOKIE_NAME, value: COOKIE_VALUE, domain: '127.0.0.1' }]);
  check('task_partition_holds_the_login', loggedIn.installed === 1);
  const inappVisit = await visit(inappPartition);
  check('task_partition_is_logged_in_on_the_wire',
    inappVisit.cookies.map(jar => jar.get(COOKIE_NAME)).includes(COOKIE_VALUE),
    `requests=${inappVisit.rows.length}`);

  // Read the partition back and report it.  This is the step a real desktop
  // would perform on the user's behalf; names and values stay in this process
  // except for the loopback hand-off, and only the projection is persisted.
  const observedCookies = await session.fromPartition(inappPartition).cookies
    .get({ url: fixtureOrigin + '/' });
  report.partition_cookie_count = observedCookies.length;
  const refreshed = await api('POST', `/api/audit/tasks/${inappTask.id}/session/import`, {
    mode: 'in_app_login', consent: true,
    cookies: observedCookies.map(cookie => ({
      name: cookie.name, value: cookie.value, domain: cookie.domain,
      path: cookie.path, secure: cookie.secure, http_only: cookie.httpOnly,
      same_site: cookie.sameSite,
    })),
  });
  report.refresh_status = refreshed.status;
  check('partition_observation_accepted', refreshed.status === 200,
    `${refreshed.status}:${String(refreshed.text).slice(0, 120)}`);
  const afterReport = await api('GET', `/api/audit/tasks/${inappTask.id}/report`);
  const after = afterReport.body?.session_import;
  report.in_app_login_after = after?.state ?? null;
  check('logged_in_partition_becomes_authenticated',
    after?.state === 'observed_authenticated' && after?.model_context_effect === 'auth_axis_observed',
    `${after?.state}:${after?.model_context_effect}`);
  check('refreshed_reports_the_role', after?.session_role_class === 'authenticated',
    String(after?.session_role_class));
  check('refreshed_report_carries_no_cookie_value',
    !JSON.stringify(afterReport.body || {}).includes(COOKIE_VALUE));

  report.status = failures.length ? 'failed' : 'passed';
}

function write() {
  try { fs.writeFileSync(resultPath, JSON.stringify(report, null, 2)); } catch { /* noop */ }
}
